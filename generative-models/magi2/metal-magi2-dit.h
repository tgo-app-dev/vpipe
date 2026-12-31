#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_METAL_MAGI2_DIT_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_METAL_MAGI2_DIT_H

// MAGI-2-preview's preview-stage DiT (sand-ai/MAGI-2-preview, `preview/`;
// Apache-2.0), written from the release's inference/model/magi2_preview.py
// and its data proxy -- read, not run. And MAGI-2 itself (sand-ai/MAGI-2,
// the 482B base model; MAGI Model Community License), Config::base, from
// SandAI-org/MAGI-2's inference/model/magi2.py and data_proxy.py: the same
// stack with its own checkpoint names and these differences --
//   norms     the weight as stored (the preview's w + 1);
//   mHC       an unweighted norm and one f32 projection + bias; res starts
//             as its ROW softmax + eps; pre / post / res rounded to bf16;
//   attention GQA, a f32 gate projection, sinks [heads];
//   rope      FOUR axes -- a text-order position first, then t, h, w --
//             hidden / n_q / 8 bands each (12: dims [0, 96) of 128);
//   MoE       split to `mid` (8192) before 16 heads of 512, top 8;
//             experts OUTPUT-MAJOR (W_gate_up [E, 2f, d], W_down [E, d, f]);
//   swiglu7   over [gate | up] halves everywhere (the preview interleaves);
//   time      a diffusion time per latent frame (image-to-video holds frame
//             0 clean at 0) and the audio's own.
//
// ONE packed sequence a forward: the video latent's tokens, the audio
// latent's, the prompt's text features, and for image-to-video an image's
// latent tokens behind a special token pooled from the prompt. Each token
// is embedded by its modality's f32 linear into 4 streams x hidden (the
// hyper-connections' residual), the first 64 channels then REPLACED by a
// sinusoid of the token's timestep (t * 1000; clean conditioning t = 0).
//
// 40 layers, each two sublayers wrapped in a hyper-connection over the 4
// streams (a norm over the whole row, a f32 projection to pre / post /
// res coefficients -- sigmoid, 2 sigmoid, Sinkhorn): attention (per-head
// sigmoid gate, q / k RMSNorm, an element-wise Fourier rope, one sink a
// head) and an MLP -- swiglu7 in the four "mm" layers, a multi-head MoE
// (12 heads of 256, 256 experts each, top 6) with shared and
// modality-specific experts in the rest. In the mm layers every norm and
// linear is per MODALITY (video, audio, text). A f32 head per output
// modality reads the whole 4-stream row.
//
// TOKEN ORDER. The release permutes tokens by modality for its grouped
// linears and back for attention; attention over one sample is
// permutation-invariant (no mask, a coordinate per token), so this lays
// the sequence out grouped once and never permutes:
//   [video | image tokens] [audio] [text | special tokens]
// -- three contiguous modality spans.

#include <array>
#include <optional>
#include <span>

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/shared/sol-attention.h"
#include "generative-models/shared/spark-attention.h"
#include "generative-models/tensor-parallel.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class MetalSageAttention;
class MetalSolAttention;
class MetalSparkAttention;
class TpOverlap;
class WeightSet;
class WiredPool;
namespace magi2 {
class Gemms;
struct Proj;
}  // namespace magi2

class MetalMagi2Dit {
 public:
  struct Config {
    int hidden = 3072;
    int head_dim = 128;
    int n_q = 24, n_kv = 24;
    int streams = 4;
    int video_c = 48, audio_c = 64, text_c = 5120;
    int time_dim = 64;
    // The multi-head MoE: the row cut into moe_heads of hidden / moe_heads,
    // each routed to top_k of moe_experts (sigmoid scores, the EMA bias for
    // the choice, probs renormalized x route_scale).
    int moe_heads = 12, moe_experts = 256, top_k = 6;
    float route_scale = 4.9f;
    int expert_inter = 1280, shared_inter = 1280, ms_inter = 1280;
    // The routed experts as a MODEL-QUANTIZE PACK stores them (magi2::
    // pack_of: affine codes along each tensor's last axis, bf16 scales and
    // biases at group 64): 0 bf16, 4 or 8 -- run by the expert kernels'
    // packed twins, which widen each weight to bf16 as they read it.
    int expert_bits = 0;
    // MAGI-2's routed experts as an INT8 CONVROT pack (magi2-quantize.h:
    // ComfyUI's int8_tensorwise, codes + a row's f32 scale, rotated over
    // groups of this many inputs): 0 bf16. Each head group is widened to
    // bf16 on the GPU (i8_convrot_dequant, the host decode to the bit)
    // into a staging set, and the bf16 expert kernels run on it -- half
    // the bytes read off the drive and held.
    int expert_convrot = 0;
    // ...or as a COMFYUI 4-bit pack (the community packs of MAGI-2):
    // kExpertW4A4 (convrot_w4a4: signed nibbles + a row's f32 scale,
    // rotated, expert_convrot its group), kExpertW4A8 (asym_w4a8_int8:
    // codebook nibbles, E4M3 relative scales a expert_qgroup, a row's
    // scale, rotated), kExpertNvfp4 (nvfp4: E2M1 nibbles, E4M3 block
    // scales, an expert's f32 scale_2). Widened to bf16 a head group at a
    // time (shared/fp8-expand.h) as the int8 pack is. kExpertBf16 for
    // bf16, kExpertI8 for the int8 ConvRot pack.
    static constexpr int kExpertBf16 = 0, kExpertI8 = 1, kExpertW4A4 = 2,
                         kExpertW4A8 = 3, kExpertNvfp4 = 4;
    int expert_q = 0;
    int expert_qgroup = 16;
    // NVFP4 experts in ModelOpt's spelling (no record: the even column's
    // nibble low, the block scales row by row) rather than ComfyUI's
    // (high nibble, cuBLAS's tiles); scale_2 one for the tensor where
    // expert_nv_scale1, else one an expert. And an int8 pack with no
    // rotation (plain W8A8: int8_tensorwise without convrot) carries
    // expert_convrot 1 -- the widening's group of one.
    bool expert_nv_modelopt = false;
    bool expert_nv_scale1 = false;
    // Nibble codes: a tensor's last axis stored at half its width.
    bool expert_nibbles() const noexcept { return expert_q >= kExpertW4A4; }
    int mlp_inter = 8192;
    // MAGI-2 (sand-ai/MAGI-2) rather than the preview: see the head of the
    // file. `mid` is the width the MoE projects to before its heads (0:
    // hidden); the clock's units are its data proxy's.
    bool base = false;
    int mid = 0;
    // The release's configs/magi2.json (43.066 a second, where its code's
    // default is 44100 / 1024); a config.json beside the weights wins.
    double audio_fps = 43.066;
    float time_pos_fps = 5.0f;
    // A RANK's MoE heads (tensor parallel, rank_local): `moe_heads` and
    // `mid` are its own -- heads [moe_head0, moe_head0 + moe_heads) of
    // the checkpoint's `moe_heads_all`, every expert of each -- so the
    // routing, the expert kernels and the head groups run as a whole
    // model's. 0: the config is the checkpoint's own.
    int moe_heads_all = 0;
    int moe_head0 = 0;
    int moe_heads_total() const noexcept
    {
      return moe_heads_all > 0 ? moe_heads_all : moe_heads;
    }
    int moe_mid() const noexcept { return mid > 0 ? mid : hidden; }
    int moe_dh() const noexcept { return moe_mid() / moe_heads; }
    // The checkpoint's split width (the rank's is moe_mid()).
    int moe_mid_total() const noexcept
    {
      return moe_heads_all > 0 ? moe_dh() * moe_heads_all : moe_mid();
    }
    // The rope's rotated half-width: 3 axes x head_dim / 8 (the preview),
    // 4 axes x hidden / n_q / 8 (MAGI-2).
    int rope_r() const noexcept
    {
      return base ? 4 * (hidden / n_q / 8) : 3 * head_dim / 8;
    }
    // The layers this model runs, in order -- the checkpoint's indices
    // (all of them, or a subset a test names) -- and their kinds.
    std::vector<int> layers;
    std::vector<char> mm, moe;
    int sk_iters = 20;
    float sk_eps = 1e-12f;
    float eps = 1e-6f;
    // EXPERT RESIDENCY. A MoE layer's routed experts (W_gate, W_up, W_down:
    // 5.6 GB a layer at the release's shapes) are the model -- 202.5 of
    // its 212 GB. Everything else (~10 GB) is held; of the experts, the
    // first `resident_moe` MoE layers are held too -- read uncached, and
    // each admitted through the session's wired pool, past which it
    // streams -- and the rest STREAM through two slots, each read issued
    // under the previous layer's GPU work (pread, F_NOCACHE). -1: every
    // MoE layer the pool admits held.
    int resident_moe = -1;
    // THE READ-AHEAD RING: the slots a streamed unit (a layer, or MAGI-2's
    // group of heads) is read into, at least 2. Unit q fills slot q % K
    // once unit q - K has run, so up to K - 1 units are read ahead of the
    // GPU -- deep enough, a whole layer's reads run under the layer
    // before's attention. At most two reads are on the drive at once, in
    // order.
    int stream_slots = 2;
    // ACCELERATION (magi2-accel.h). The int8 tier the block projections
    // run, as the engine settled it (magi2::effective_i8_tier: -1 off, 0
    // accurate, 1 fast, 2 token, 3 token_plain) -- a holding tier converts
    // them at load; the routed experts keep their own bf16 kernel -- and
    // whether its split-K tuner runs; SageAttention on the matrix-core
    // attention (its sinks kept).
    int i8_tier = -1;
    bool autotune = true;
    // ...on EVERY row (accel::kI8GemmAllRows). False, the default: the
    // audio's and the prompt's rows (and the special token's) run their
    // block projections in 16 bits -- a few hundred of the video's
    // hundred thousand -- the video's (and an image's) in int8. On a
    // holding tier their weight is the held layout widened back
    // (magi2::Gemms::proj16). The routed experts take every row either way.
    bool i8_all_rows = false;
    sage::Config sage;
    // SOL-ATTN (sol-attention.h) on the preview's attention: its key
    // blocks routed exact or summarised, the audio and text rows exact
    // (its kv sink), the per-head sinks taken at its merge; Sage on its
    // exact half where both are on. Disabled: dense, as before.
    sol::Config sol;
    // ...its threshold a STEP (accel::kSolTauSteps): entry i for preview
    // step i (Sample::step), the last past the list; empty, sol.tau.
    std::vector<float> sol_tau_steps;
    // ...and its leading preview STEPS left dense (accel::kSolDenseSteps;
    // the steps that settle a clip's layout).
    int sol_dense_steps = 0;
    // SPARK-ATTN (spark-attention.h), Sol's alternative (not both): the
    // video rows its sparse segment, the audio and text rows exact keys
    // and dense queries, the per-head sinks at its merge and dense rows;
    // K / V repeated to the query heads (Spark reads one K/V head a
    // query head). Its leading steps dense by sol_dense_steps.
    spark::Config spark;
    // TENSOR PARALLEL (tensor-parallel.h): this model as one RANK of a DiT
    // split across hosts. Its heads are the attention's (n_heads n_q), its
    // feed-forward counts MoE HEADS (n_ffn moe_heads): the rank holds its
    // query heads of every q | k | v, gate and sink and their columns of
    // the output projection; its MoE heads [ffn0, ffn1) -- their rows of
    // split_linear, their router, their experts whole, their columns of
    // merge_linear -- run as a whole model's (rank_local); and of the
    // shared, modality and mm-layer MLPs the rows at the same fraction
    // (Share). Norms, the hyper-connections, embedders and heads run whole
    // on every rank. Each sublayer's output is a PARTIAL sum,
    // added to the other ranks' (begin_tp_generation's channel) before
    // its hyper-connection takes it: twice a layer. Inactive: the whole
    // model.
    TpShare tp;
  };

  // A RANK'S WIDTHS (Config::tp; the whole model when it is inactive):
  // query heads [h0, h1) and their kv heads [kv0, kv1); MoE heads
  // [mh0, mh1) of the checkpoint's, each with every one of its experts --
  // the MoE split as the attention is, a head's routing and experts its
  // own, so the heads run apart and one sum after merge_linear (as after
  // the attention's output projection) joins them; and the dense widths
  // at the same fraction f of the MoE heads, cut at f * W / heads -- the
  // shared and modality-specific experts' [sh0, sh1) and [ms0, ms1), the
  // mm layers' MLP [mlp0, mlp1). The ranks' shares tile every width.
  struct Share {
    int h0 = 0, h1 = 0, kv0 = 0, kv1 = 0;
    int mh0 = 0, mh1 = 0;
    int sh0 = 0, sh1 = 0, ms0 = 0, ms1 = 0, mlp0 = 0, mlp1 = 0;
    int heads() const noexcept { return h1 - h0; }
    int kv() const noexcept { return kv1 - kv0; }
    int moe_heads() const noexcept { return mh1 - mh0; }
    int shared() const noexcept { return sh1 - sh0; }
    int ms() const noexcept { return ms1 - ms0; }
    int mlp() const noexcept { return mlp1 - mlp0; }
  };
  // False, with `err`, for a share this config cannot take: its widths
  // are not the model's (n_heads n_q, n_ffn the MoE heads), a range is
  // empty, or a query-head range splits a kv group.
  static bool share_of(const Config& c, Share* out, std::string* err);
  // A RANK's config as it runs (Config::moe_heads_all): its MoE heads and
  // split width its share's. The config as given where it is no rank, has
  // no MoE, is already local, or its share does not fit (share_of, at
  // load, says why). Idempotent; every static figure below and load()
  // take a config through it.
  static Config rank_local(const Config& c);

  // The routed experts of one MoE layer, in bytes (all three tensors --
  // a pack's scales and biases with its codes).
  std::uint64_t expert_layer_bytes() const noexcept { return _expert_bytes; }
  // ...off the headers, for MoE layer `idx` of `ws` (0 if it has none);
  // with `c`, as its rank holds them (Config::tp: its MoE heads' experts,
  // each part -- a pack's codes, scales, biases -- that share).
  static std::uint64_t expert_layer_bytes(WeightSet& ws, int idx);
  static std::uint64_t expert_layer_bytes(WeightSet& ws, int idx,
                                          const Config& c);
  // One streamed slot of layer `idx`'s experts as the load makes it: a
  // group of `hg` MoE heads' share of each tensor (a part every share
  // holds -- W4A8's codebook, one NVFP4 scale_2 -- whole), each part from
  // its 256-byte boundary; the whole layer where hg covers every head.
  static std::uint64_t slot_bytes(WeightSet& ws, int idx, const Config& c,
                                  int hg);
  // Whether `c` holds its routed experts in INT8 (the lossy int8 tiers,
  // bf16 or 8-bit experts, a hidden width of 128s; a rank too, its own
  // heads' experts whole;
  // VPIPE_MAGI2_I8_EXPERTS=0 / 1 the A/B), and a held layer's bytes so:
  // the codes transposed and a float scale an output column.
  // matrix_cores: the Mac's (a plan from its effective tier: >= 0).
  static bool i8_experts(const Config& c, bool matrix_cores);
  // ...and whether they rotate x and the gate / up inputs (fast, token).
  static bool i8_rotated(const Config& c);
  static std::uint64_t i8_expert_layer_bytes(const Config& c);
  // MAGI-2'S experts in INT8 (W8A8 on the matrix cores, int8 ConvRot
  // weights: an int8 ConvRot pack's codes as stored, a bf16 checkpoint's
  // converted on the GPU -- held layers at load, a streamed head group as
  // it is read): the lossy int8 tiers (fast, token, token_plain), widths
  // of whole 256s (a rank too). VPIPE_MAGI2_I8_EXPERTS=0 / 1 the A/B.
  // matrix_cores: the Mac's (a plan from its effective tier: >= 0).
  static bool om_i8_experts(const Config& c, bool matrix_cores);
  // ...a layer's experts in that layout: each tensor's codes (a byte a
  // weight) and, from a 256-byte boundary, a float a row.
  static std::uint64_t om_i8_layer_bytes(WeightSet& ws, int idx,
                                         const Config& c);
  // The STAGING SET a head group's experts are made in before the bf16
  // or int8 kernels read it: an int8 ConvRot pack's group widened to
  // bf16, or (om_i8_experts) a bf16 group converted to int8; 0 where the
  // kernels read the slot as it is.
  static std::uint64_t staging_bytes(WeightSet& ws, int idx,
                                     const Config& c);
  // What the model holds: every weight buffer -- the trunk, the held
  // experts, the two expert slots -- the scratch apart.
  std::size_t resident_bytes() const;
  // Gives the forward's scratch back between generations.
  void release_scratch();

  // Called with (layers done, layers) as a forward's layers finish on the
  // GPU -- at each streamed layer's wait, and once at the end -- so a bar
  // moves inside a step; false STOPS the forward (forward() then returns
  // false with an empty error).
  void set_block_progress(std::function<bool(int done, int total)> fn)
  {
    _block_cb = std::move(fn);
  }

  // ---- the plan, before anything loads ------------------------------
  // The trunk as the load holds it (everything but the routed experts),
  // the block projections at the layout c.i8_tier holds them in.
  static std::size_t trunk_bytes(WeightSet& ws, const Config& c);
  // The forward's scratch for a batch of `batch` samples of n tokens,
  // each with `inputs` input elements (video, images, audio and text
  // rows) -- what ensure_scratch_ and the batch's own buffers allocate --
  // and with c's acceleration: the int8 context's grow-only scratch at
  // c.i8_tier and SageAttention's prologue where it runs on a box with
  // (`matrix_cores`) or without them.
  static std::size_t scratch_bytes(const Config& c, int n, int batch,
                                   int inputs, bool matrix_cores = true);
  // WHICH of `moe_layers` MoE layers (in order) the load holds when
  // Config::resident_moe asks for `resident` (-1: all): spread through the
  // stack -- MoE layer j where j resident mod moe_layers < resident, the
  // first and then every moe_layers / resident-th -- so each held layer
  // gives the drive a layer's time to read the ring ahead between
  // streamed ones (VPIPE_MAGI2_SPREAD_HELD=0: the first `resident`). The
  // wired pool may still stream a picked layer (and every one after it).
  static std::vector<bool> held_moe_pick(int moe_layers, int resident);
  // MoE layers held / streamed.
  int moe_held() const noexcept { return _moe_held; }
  // ...the checkpoint indices of the MoE layers held.
  std::vector<int> held_moe_layers() const;
  int moe_streamed() const noexcept { return _moe_streamed; }
  // The M5 routes: matmul2d GEMMs, the matrix-core attention.
  // VPIPE_MAGI2_NO_MMA2 / VPIPE_MAGI2_NO_NAX_ATTN are the A/Bs.
  bool uses_mma() const noexcept;
  bool uses_nax_attention() const noexcept { return _nax; }
  // The acceleration this load runs: the int8 tier (-1 off) and its GEMMs
  // on the int8 route / dense since load; SageAttention, and its attention
  // calls with the int8 QK alone / with the P*V too since load.
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  long dense_gemms() const noexcept;
  bool sage_on() const noexcept { return _sage != nullptr; }
  // Sol-Attn loaded, its routed calls since load, and the share of the
  // routed key blocks kept exact by the last forward (0 before one).
  bool sol_on() const noexcept { return _sol != nullptr; }
  long sol_calls() const noexcept { return _n_sol; }
  bool spark_on() const noexcept { return _spark != nullptr; }
  long spark_calls() const noexcept { return _n_spark; }
  double sol_kept() const noexcept { return _sol_kept; }
  // ...the query block Sol routes at (64 on the matrix cores, 32 on steel).
  int sol_query_block() const;
  // ...and the exact kernel's key tile its kept count is in (32 / 16).
  int sol_key_unit() const;
  long sage_calls() const noexcept { return _n_sage; }
  // Bands of rows normed or gated INSIDE the int8 quantizer (magi2.metal's
  // fused quantizers; a holding tier, VPIPE_MAGI2_FUSE_QUANT=0 the A/B),
  // since load.
  long fused_quant_calls() const noexcept { return _n_fq; }
  long sage_pv8_calls() const noexcept { return _n_sage_pv8; }
  // The routed experts on the matrix cores (magi2_nax.metal; M5 and an
  // expert width of whole 64s; VPIPE_MAGI2_NO_NAX_MOE=1 the A/B), and its
  // dispatches since load.
  bool uses_nax_experts() const noexcept { return _nax_moe; }
  bool uses_i8_experts() const noexcept { return _i8_moe || _om_i8; }
  // The last forward's sections under VPIPE_MAGI2_DIT_PROFILE: each one's
  // milliseconds and the FLOPs it counted (empty without the profile).
  struct ProfSection {
    std::string name;
    double ms = 0.0, flops = 0.0;
  };
  const std::vector<ProfSection>& last_profile() const noexcept
  {
    return _prof;
  }
  bool i8_experts_rotated() const noexcept { return _i8_moe && _i8_rot; }
  long nax_expert_dispatches() const noexcept { return _n_moe_nax; }
  long i8_expert_dispatches() const noexcept { return _n_moe_i8; }
  // The f32 GEMMs (phi, the router's gate) on the matrix cores
  // (magi2_g32_nax.metal; VPIPE_MAGI2_G32_F32=1 the A/B), and their
  // dispatches since load.
  bool uses_nax_f32_gemms() const noexcept { return _g3; }
  long nax_f32_gemm_dispatches() const noexcept { return _n_g3; }
  // Times a forward handed the GPU its encoded work before waiting on an
  // experts' read not yet in (read_ok): a streamed forward's, for a test.
  long early_submits() const noexcept { return _early_submits; }
  // Tests: each experts' read held back so long -- a drive slower than the
  // GPU, so the early submit is taken (the small golden's reads are in
  // before they are waited on).
  void set_read_delay_for_test(int ms) noexcept { _read_delay_ms = ms; }
  // A held MoE layer's expert bytes as held (int8, or as read).
  std::uint64_t held_expert_layer_bytes() const noexcept
  {
    return _i8_moe ? i8_expert_layer_bytes(_cfg) : _expert_bytes;
  }
  // ...and without matrix cores the STAGED simdgroup kernel (the weights
  // through threadgroup memory; VPIPE_MAGI2_MOE_SG=1 the first one).
  bool uses_staged_experts() const noexcept { return _tg_moe; }
  // A model-quantize pack's block projections widened to bf16 per call
  // (those no int8 tier holds), since load.
  long widened_projections() const noexcept;

  // The GPU arithmetic forward() credits to the achieved-FLOP/s meter
  // (common/perf-flops.h), counted as it is encoded and credited as each
  // command buffer retires (a flush at every layer and before every
  // commit): every projection and f32 linear as 2MNK -- embedders,
  // hyper-connection dots, routers, heads included -- the attention at
  // n x n pairs a head (with SageAttention, as the dense attention it
  // stands for), and each routed expert pick as its three [256 x
  // expert_inter] products. A RANK counts its own MoE heads' picks.
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }

  // Every shape off the tensors; the release's constants (top_k, the route
  // scale, Sinkhorn's iterations) are not in the file. `subset` names the
  // layers to run (empty: all, in order).
  static bool config_from_weights(WeightSet& ws, Config* out,
                                  std::string* err,
                                  const std::vector<int>& subset = {});

  static std::unique_ptr<MetalMagi2Dit>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);

  ~MetalMagi2Dit();
  MetalMagi2Dit(const MetalMagi2Dit&) = delete;
  MetalMagi2Dit& operator=(const MetalMagi2Dit&) = delete;

  // One image of image-to-video: its VAE latent [C, 1, h, w] and the
  // special token pooled from the prompt (text_c f32).
  struct Image {
    const float* latent = nullptr;
    int h = 0, w = 0;
    const float* special = nullptr;
  };

  // One forward's input, host f32. The text features are the conditioner's
  // [text_len, text_c]; `t` the step's normalized timestep (the scheduler's
  // integer timestep / 1000), every video and audio token's.
  struct Sample {
    int T = 0, H = 0, W = 0;
    const float* video = nullptr;    // [video_c, T, H, W]
    int audio_len = 0;
    const float* audio = nullptr;    // [audio_len, audio_c]
    int text_len = 0;
    const float* text = nullptr;     // [text_len, text_c]
    std::vector<Image> images;
    float t = 0.0f;
    // The sampling step (0-based; -1 unknown): sage_pv8_from_step's clock.
    int step = -1;
    // MAGI-2 (Config::base): each latent frame's diffusion time [T] (empty:
    // t for all), the audio's (< 0: t), and the clip's frame rate and the
    // VAE's temporal stride, which place the latents on the time axis.
    std::vector<float> frame_t;
    float t_audio = -1.0f;
    float fps = 25.0f;
    int stride = 4;
    // MAGI-2's REFERENCES (data_proxy.py's References, in each kind's slot
    // order): clean rows at t 0 beside the clip, placed after it on the
    // time axis. A picture is a one-frame latent; a clip a [video_c, t, h,
    // w] latent at 12.5 fps; a soundtrack [n, audio_c] rows, `parent` the
    // index of the clip it is the own track of (sharing its slot), or -1
    // for a standalone one.
    struct RefLatent {
      const float* latent = nullptr;   // [video_c, t, h, w]
      int t = 1, h = 0, w = 0;
    };
    struct RefAudio {
      const float* rows = nullptr;     // [n, audio_c]
      int n = 0;
      int parent = -1;
    };
    std::vector<RefAudio> ref_audios;
    std::vector<RefLatent> ref_images, ref_videos;
    // The rows they add, by span (video: pictures + clips; audio).
    int ref_video_rows() const noexcept
    {
      int r = 0;
      for (const RefLatent& v : ref_images) { r += v.t * v.h * v.w; }
      for (const RefLatent& v : ref_videos) { r += v.t * v.h * v.w; }
      return r;
    }
    int ref_audio_rows() const noexcept
    {
      int r = 0;
      for (const RefAudio& a : ref_audios) { r += a.n; }
      return r;
    }
  };
  // The reference clips' frame rate (references.py REFERENCE_VIDEO_FPS).
  static constexpr double kRefVideoFps = 12.5;

  // TESTS: the MoE picks of layer `idx` given -- [tokens, heads, top_k]
  // head-local experts in this model's token order -- so a comparison
  // with a reference does not turn on a near tie. Cleared by an empty
  // vector.
  void force_routes(int idx, std::vector<int> picks);
  // TESTS: keep each MoE layer's picks of the next forwards ([tokens,
  // heads, top_k] head-local experts, this model's token order).
  void keep_routes(bool on) { _keep_routes = on; }
  std::vector<int> routes(int idx) const;

  // The velocity: video [video_c, T, H, W], audio [audio_len, audio_c].
  bool forward(const Sample& s, std::vector<float>* vel_video,
               std::vector<float>* vel_audio, std::string* err);
  // A BATCH -- a CFG step's conditional and unconditional passes -- run
  // layer by layer, every sample through a layer before the next one, so
  // a streamed layer's experts are read ONCE for the batch. Each sample
  // keeps its own residual stream; the rest of the scratch is shared.
  bool forward(const std::vector<const Sample*>& batch,
               std::vector<std::vector<float>>* vel_video,
               std::vector<std::vector<float>>* vel_audio, std::string* err);

  const Config& config() const noexcept { return _cfg; }

  // ---- tensor parallel (Config::tp) ------------------------------------
  // A RANK's link to the others for ONE generation -- a clip -- as
  // MiniMax H3's (tensor-parallel.h): opened before its first forward,
  // let go when it ends, however it ends; the exchange count new each
  // clip. `stop` is the run's, which the channel polls while it waits.
  bool begin_tp_generation(std::shared_ptr<TpChannel> ch,
                           std::function<bool()> stop, std::string* err);
  void end_tp_generation();
  // Exchanges since load, and whether the last forward overlapped a
  // sample's exchanges with the next sample's work (a batch of two or
  // more; VPIPE_MAGI2_TP_LAG=0 runs them in line, the same arithmetic).
  std::uint64_t tp_exchanges() const noexcept { return _tp_exchanges; }
  // This clip's exchanges so far (a later model on the same channel
  // counts on from it).
  std::uint64_t tp_seq() const noexcept { return _tp_seq; }
  bool tp_overlapped() const noexcept { return _tp_lagged; }
  // The rank's exchange buffers for a batch of `batch` samples of n tokens
  // (in scratch_bytes on a rank).
  static std::size_t tp_exchange_bytes(const Config& c, int n, int batch);

  // ---- the sequence (host; public for tests) ----------------------------
  //
  // The rope table of a sample in this model's token order: per token the
  // f32 sin and cos [head_dim * 3 / 8] the release's element-wise Fourier
  // embedding gives (coordinates (t, h, w), the size and reference size
  // per axis, h and w centred), and the token count of each span.
  struct Layout {
    int n = 0;                 // tokens
    int nv = 0;                // video span: generated + image tokens
    int na = 0;                // audio span
    int nt = 0;                // text span: prompt + special tokens
    std::vector<float> sin, cos;   // [n, R]
    std::vector<float> coords;     // [n, cdim], the release's columns
    int cdim = 9;
  };
  static Layout layout(const Sample& s, const std::vector<float>& bands);
  // ...MAGI-2's (data_proxy.py): [video | ref pictures | ref clips]
  // [audio | ref soundtracks] [text], 4-axis coords [n, 10] -- a
  // text-order position, then (t, h, w), size, ref -- the video's latents
  // and the audio rows placed on one time axis, each reference slot after
  // the clip, a second apart (_coords).
  static Layout layout_base(const Sample& s, const Config& c,
                            const std::vector<float>& bands);
  // MAGI-2's rope bands: 1 / 10000^(i / B), B = hidden / n_q / 8.
  static std::vector<float> base_bands(const Config& c);
  // The heads a streamed slot holds for a layer of `layer_bytes` experts
  // (VPIPE_MAGI2_HEAD_GROUP pins it): every head of a layer while a slot
  // pair stays under 8 GB, else the most a 2 GB slot holds. The preview:
  // every head.
  static int stream_heads(const Config& c, std::uint64_t layer_bytes);
  // The heads a streamed slot holds (0: nothing streams).
  int streamed_head_group() const noexcept
  {
    return _moe_streamed > 0 ? _hg : 0;
  }
  // sinusoidal_embedding_1d(dim, t): (t * 1000) times the frequencies,
  // cos | sin, in f32 as torch does it.
  static std::vector<float> time_embedding(float t, int dim);

 private:
  MetalMagi2Dit() = default;
  struct Layer;
  struct Scratch;
  bool load_(std::string* err);
  // MAGI-2: heads [h0, h0 + hn) of a layer's experts into a slot.
  bool read_experts_heads_(int idx, int h0, int hn,
                           metal_compute::SharedBuffer dst[3]) const;
  // MAGI-2's streamed experts: the heads a slot holds (the layer's count:
  // whole layers, as the preview streams).
  int _hg = 0;
  static bool config_from_base_(WeightSet& ws, Config c, Config* out,
                                std::string* err,
                                const std::vector<int>& subset);
  bool ensure_scratch_(int n, std::string* err);
  bool load_sage_(std::string* err);

  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  Config _cfg;
  std::vector<Layer> _layers;
  std::unique_ptr<Scratch> _s;
  std::vector<float> _bands;
  metal_compute::SharedBuffer _emb_w[3], _emb_b[3];   // video audio text
  metal_compute::SharedBuffer _out_w[2];              // video audio, folded
  struct Kernels;
  std::unique_ptr<Kernels> _k;
  std::unique_ptr<magi2::Gemms> _g;
  std::unique_ptr<MetalSageAttention> _sage;
  std::unique_ptr<MetalSolAttention> _sol;
  std::unique_ptr<MetalSparkAttention> _spark;
  metal_compute::SharedBuffer _spark_kv;      // K / V repeated to the query heads
  long _n_spark = 0;
  SolFlops _sol_flops;
  long _n_sol = 0;
  long _n_fq = 0;     // bands quantized by a fused norm / gate
  long long _sol_routed = 0;   // the forward's routed key blocks, summed
  double _sol_kept = 0.0;
  bool _nax = false, _sage_wanted = false, _nax_moe = false;
  bool _g3 = false;   // the f32 GEMMs on the matrix cores (three parts)
  bool _tg_moe = false;
  bool _i8_moe = false;   // the held experts in int8
  bool _i8_rot = false;   // ...x and gate / up turned (i8_rotated)
  long _n_sage = 0, _n_sage_pv8 = 0, _n_moe_nax = 0, _n_moe_i8 = 0;
  long _n_g3 = 0;
  long _early_submits = 0;
  int _read_delay_ms = 0;
  // The int8 conversion's staging set and stream, during the load only.
  metal_compute::SharedBuffer _xstage[3];
  std::optional<metal_compute::CommandStream> _xcs;
  metal_compute::CommandStream _stream;
  GpuFlopsTally _flops;   // see gpu_flops()
  // The streamed experts' ring (Config::stream_slots): [slot][W_gate,
  // W_up, W_down].
  std::vector<std::array<metal_compute::SharedBuffer, 3>> _slot;
  // An int8 ConvRot pack (Config::expert_convrot): a whole layer's codes'
  // bytes and where its scales start, a tensor each; and the staging set
  // a head group is widened into.
  std::uint64_t _xc_len[3] = {0, 0, 0}, _xs_at[3] = {0, 0, 0};
  // ...every part's place in a whole layer's buffer and its bytes a MoE
  // head (a WHOLE part's: all of it), for the 4-bit packs' widening.
  std::uint64_t _xp_at[3][4] = {}, _xp_head[3][4] = {};
  bool _xp_whole[3][4] = {};
  int _xp_n[3] = {0, 0, 0};
  std::array<metal_compute::SharedBuffer, 3> _xwide;
  // MAGI-2's experts in int8 (om_i8_experts): a whole layer's codes'
  // bytes a tensor, and a streamed bf16 group's int8 staging set.
  bool _om_i8 = false;
  // W_down rotated over every 64, gate|up in 64-column tiles
  // (VPIPE_MAGI2_OM_DOWN64=1, the experiment; a bf16 checkpoint's experts).
  bool _down64 = false;
  std::vector<ProfSection> _prof;
  std::uint64_t _oc_len[3] = {0, 0, 0};
  std::array<metal_compute::SharedBuffer, 3> _xi8;
  // Where an expert tensor's parts lie in its buffer (and slot): its codes
  // at 0, a pack's scales and biases at sc_at / bi_at -- the same for
  // every MoE layer (their shapes are checked equal).
  std::uint64_t _x_sc[3] = {0, 0, 0}, _x_bi[3] = {0, 0, 0};
  std::vector<std::pair<int, metal_compute::SharedBuffer>> _forced;
  bool _keep_routes = false;
  std::vector<std::pair<int, std::vector<int>>> _kept;
  std::uint64_t _expert_bytes = 0;
  std::function<bool(int, int)> _block_cb;
  int _moe_held = 0, _moe_streamed = 0;
  // The held experts' wired pool, and whether a layer may still be
  // admitted (false from the first refusal on).
  std::unique_ptr<WiredPool> _wire;
  bool _admit = true;
  // This rank's widths (the whole model's when not split).
  Share _sh;
  // A rank's reads of its experts: of each of the three tensors, the
  // share's run of every head's experts, into `dst` (a layer's three).
  bool read_experts_(int idx, metal_compute::SharedBuffer dst[3]) const;
  // A bf16 expert tensor's `rows` rows of K (at src_off) converted into
  // MAGI-2's int8 ConvRot layout: codes at dst_off, a float a row at
  // scale_at (magi2_om_w_i8cr).
  void encode_om_convert_(metal_compute::ComputeEncoder& enc,
                          const metal_compute::SharedBuffer& src,
                          std::size_t src_off,
                          const metal_compute::SharedBuffer& dst,
                          std::size_t dst_off, std::uint64_t scale_at,
                          std::uint64_t rows, int K, bool r64 = false) const;
  // ...the clip's channel and its exchanges: a partial and the others'
  // sum a lane, one lane a sample of the batch (kTpLanes at most), kept
  // at one address until forgotten (TpChannel::forget).
  static constexpr int kTpLanes = 4;
  std::shared_ptr<TpChannel> _tp_ch;
  std::unique_ptr<TpOverlap> _tp_pipe;
  std::uint64_t _tp_seq = 0;
  // The generation's ranks agreed they run one checkpoint (its first
  // forward's first exchange), and this one's identity (0: not yet read).
  bool _tp_agreed = false;
  std::uint64_t _ckpt_id = 0;
  std::uint64_t _tp_exchanges = 0;
  bool _tp_lagged = false;
  metal_compute::SharedBuffer _tp_part[kTpLanes], _tp_recv[kTpLanes];
  bool tp_buffer_(metal_compute::SharedBuffer& b, std::size_t bytes);
};

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_METAL_MAGI2_DIT_H
