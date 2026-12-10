#ifndef GENERATIVE_MODELS_IDEOGRAM46_METAL_IDEOGRAM46_TRANSFORMER_H
#define GENERATIVE_MODELS_IDEOGRAM46_METAL_IDEOGRAM46_TRANSFORMER_H

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/ideogram46/ideogram46-layout.h"
#include "generative-models/shared/ane-ffn.h"
#include "generative-models/shared/block-residency.h"
#include "generative-models/shared/block-slots.h"
#include "generative-models/shared/dit-block-progress.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/shared/runtime-lora.h"
#include "generative-models/shared/wired-pool.h"
#include "generative-models/tensor-parallel.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;
class MetalLlamaWeights;
class TpOverlap;

// Ideogram 4.6's DiT (Ideogram46Transformer2DModel; ideogram-ai,
// Ideogram-4.6-dev), on metal-compute.
//
// ONE STACK over ONE SEQUENCE, [text | references | image]
// (ideogram46-layout.h), every row through every block:
//
//   embed     text rows: llm_cond_proj(rms(llm_features, 1e-6)) -- the 13
//             encoder taps, hidden-major, 53248 wide on the release;
//             reference rows: ref_latent_proj(4x4-patched latents, 512);
//             image rows: input_proj(2x2-patched latents, 128); each + its
//             bias; then two learned indicator rows a row: the image
//             indicator's row 1 on image rows and row 0 elsewhere, the
//             reference indicator's row 1 on reference rows and row 0
//             elsewhere.
//   time      sinusoid(1e4 * bf16(t)) -- SIN FIRST, frequencies over
//             half - 1 -- -> mlp_in -> SiLU -> mlp_out = t_cond;
//             ada = SiLU(adaln_proj(t_cond)), every block's input
//   blocks    Z-Image's sandwich: rms(h) * (1 + scale) -> q / k / v (no
//             bias) -> per-head q / k RMSNorm -> 3-axis mrope on HALVES
//             (NeoX rotate_half, not interleaved pairs) -> attention ->
//             to_out -> rms -> tanh(gate) residual; the same for a SwiGLU
//             feed-forward. The modulation is adaln_modulation(ada) + its
//             bias, chunks (scale_msa | gate_msa | scale_mlp | gate_mlp),
//             with no further SiLU.
//   final     LayerNorm (no affine, eps 1e-6) * (1 + final_mod(SiLU(ada))),
//             a Linear + bias, over the image rows: [img, 128].
//
// THE TIME IS t AS THE RELEASE STEPS IT: 0 is noise, 1 the picture
// (ideogram46::schedule). Not a sigma.
//
// HEAD DIM 256. The attention is token-major (no transposes): the steel
// flash kernel at bd256 off matrix cores, its NAX twin on them. SAGE
// (Config::sage: the int8 QK, and with pv8 the int8 P*V) runs on the
// NAX twin, its prologue through MetalSageAttention's head-dim-256
// quantizers (a host whose library predates them keeps the attention
// dense, said). Sol has no 256 entry and is not offered.
//
// ATTENTION IS DENSE over every row: one generation is one segment (the
// reference's segment mask only separates packed batch items).
//
// STREAMING. The 34 blocks are one uniform stack; the model-level tensors
// (the 53248-wide conditioning projection among them, 0.5 GB) are the
// trunk, held in both modes.
//
// SPLIT ACROSS MACHINES (Config::tp, tensor-parallel.h): a RANK holds
// its share of every block -- its heads' rows of to_q / to_k / to_v and
// columns of to_out.0, its feed-forward rows of w1 / w3 and columns of
// w2 -- and runs the whole model's every other op: the trunk, the
// modulation, the norms. The sandwich norms read a sublayer's WHOLE
// output, so a partial is completed by the others' sum before its
// post-norm and tanh gate: two exchanges a block (a band, where the
// share carries a floor), Z-Image's scheme.
class MetalIdeogram46Transformer {
 public:
  struct Config {
    int hidden = 4608;
    int n_heads = 18;
    int head_dim = 256;
    int n_layers = 34;
    int ffn = 12288;
    int in_channels = ideogram46::kTokenDim;          // 128
    int ref_in_channels = ideogram46::kRefTokenDim;   // 512
    int adaln_dim = 512;
    int llm_dim = 53248;
    float rope_theta = 5.0e6f;
    int mrope_section[3] = {24, 20, 20};
    float norm_eps = 1e-5f;

    // ---- acceleration -------------------------------------------------
    // int8 GEMMs (M5), and their tier (I8GemmContext::Tier): 0 accurate
    // (every projection quantized per call at groups of 64), 1 fast (a
    // block's seven sequence projections HELD as rotated int8 at a
    // coarse group), 2 token (per channel x per token, both operands
    // Hadamard-256 rotated), 3 token unrotated. The modulation and the
    // model-level linears stay on the accurate route. VPIPE_I8_TIER /
    // VPIPE_I8_TOKEN_ROT override.
    bool i8_gemm = false;
    int i8_tier = 0;
    bool autotune = true;
    // A w4 pack's block projections on the fast / token tiers: HOLD
    // their int8 layout (twice their bytes) or keep the pack and convert
    // it before each GEMM into one scratch (false; a streamed block
    // always does). The engine's call: generate-image sets it where the
    // box has room.
    bool i8_hold_w4 = false;
    // SageAttention on the matrix cores: every block's attention from
    // sage.dense_layers on, its QK in int8 (and its P*V with sage.pv8).
    // VPIPE_IDEOGRAM46_SAGE overrides `enabled`.
    sage::Config sage;

    // ---- the ANE (shared/ane-ffn.h; the M4 series) ---------------------
    // The feed-forward's tail rows on the Neural Engine while the GPU
    // runs the head rows: ONE runtime-weight SwiGLU module (w1, w3, w2
    // staged per block under the attention). Off on a rank, and the
    // int8 holding tiers (fast / token) turn off beside it -- their
    // layout is not one the stager reads. VPIPE_IDEOGRAM46_ANE overrides.
    bool ane_ffn = false;
    // The ANE's share of the rows in [0,1] (accel-keys.h kAneRows): 0
    // balances from the two engines' rates, a share set is pinned.
    // VPIPE_IDEOGRAM46_ANE_ROWS overrides.
    float ane_rows = 0.0f;
    int ane_layers = 0;   // 0 = every block, else the first N
    // q / k / v on the ANE too: a SECOND module, one matmul hidden ->
    // 3 * hidden with the three weights stacked in its slot, split by
    // rows like the feed-forward and sharing its worker. Only with
    // ane_ffn. VPIPE_IDEOGRAM46_ANE_QKV overrides.
    bool ane_qkv = false;
    // The modules in ROTATED INT8 (W8A8; AneFeedForward::Options::int8):
    // generate-image's `ane_int8`. LOSSY -- the GPU token tier's
    // arithmetic on the ANE's rows; a module that cannot take it keeps
    // fp16 and says so. ...unrotated with ane_int8_plain.
    bool ane_int8 = false;
    bool ane_int8_plain = false;

    // ---- tensor parallel (tensor-parallel.h) ---------------------------
    // Active (ranks > 1): this model is ONE RANK of a DiT split across
    // machines. It holds its heads' share of every block's attention
    // (to_q / to_k / to_v by their rows, to_out.0 by its columns) and its
    // feed-forward rows (w1 and w3 by their rows, w2 by its columns); the
    // modulation, the norms and the model-level linears whole. TWO
    // exchanges a block (two a band where the share carries a floor,
    // tp_extra::kMinBandRows), each completing a sublayer's partial
    // before its sandwich norm. Cut as stored (bf16, F32 narrowed, an
    // affine pack in whole groups; only its rows read where a cut is by
    // rows), then laid out for the int8 tier asked within its own
    // columns. A runtime adapter binds at the checkpoint's widths and is
    // cut alike (its B by the share's rows, its A by the share's
    // columns). A rank streams its share then keeps it on the per-block
    // path (no slot pair).
    TpShare tp;

    // config.json of a checkpoint dir (or its transformer/); false when
    // it is not this class.
    static bool read_dims(const std::string& dir, Config* out);
  };

  struct Request {
    // [layout->text, llm_dim] bf16: the encoder's 13 taps, hidden-major
    // (feature h * 13 + tap), one row per text token.
    const metal_compute::SharedBuffer* llm = nullptr;
    // [layout->img_rows(), in_channels] bf16: the noisy latent's tokens.
    const metal_compute::SharedBuffer* img = nullptr;
    // [layout->ref_rows, ref_in_channels] bf16; null without references.
    const metal_compute::SharedBuffer* ref = nullptr;
    const ideogram46::Layout* layout = nullptr;
    float t = 0.0f;   // 0 = noise, 1 = picture
    // Tests: handed an intermediate (bf16 elements) by name -- "t_cond",
    // "adaln", "h0" (the embedded rows), "h1" (after block 0). Each tap
    // commits and waits, so a run with one is not a timing run.
    std::function<void(const char* name, const std::uint16_t* data,
                       std::size_t elems)>
        trace;
  };

  struct LoraSpec {
    std::string path;
    float scale = 1.0f;
  };
  static constexpr int kMaxLoraSlots = genai::lora::Stack::kMax;

  ~MetalIdeogram46Transformer();

  static std::unique_ptr<MetalIdeogram46Transformer>
  load(const std::string& model_dir, metal_compute::MetalCompute* mc,
       const Config& cfg, bool stream_blocks = false,
       const std::vector<LoraSpec>& loras = {});
  static std::unique_ptr<MetalIdeogram46Transformer>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, bool stream_blocks = false,
       const std::vector<LoraSpec>& loras = {});

  // The velocity at the image rows, bf16 [img_rows, in_channels]; empty
  // with *err set on failure, empty with *err EMPTY on a stop.
  metal_compute::SharedBuffer forward(const Request& req,
                                      std::string* err = nullptr);

  const Config& config() const { return _cfg; }

  void set_lora_scale(int slot, float s);
  int lora_modules(int slot) const;

  void set_stream_stop(std::function<bool()> stop)
  {
    // A rank's channel polls the same stop while it waits on the others
    // (a plugin's: nothing it is handed may throw back into here).
    if (_tp_ch) {
      try {
        _tp_ch->set_stop(stop);
      } catch (...) {
      }
    }
    _stream_stop = std::move(stop);
  }
  // A RANK's link to the others for ONE PICTURE (TpChannel): opened by
  // the stage before the first forward, let go after the last however
  // the picture ends; the exchange count new with it. False, with
  // `err`, on a model that is not a rank or a channel that cannot run.
  bool begin_tp_generation(std::shared_ptr<TpChannel> ch, std::string* err);
  void end_tp_generation();
  // The exchange buffers a rank holds now (made at a forward, given back
  // by end_tp_generation): tests read them against the booking.
  std::size_t tp_exchange_bytes() const
  {
    std::size_t n = 0;
    for (const auto& b : _tp_part) { n += b.byte_size(); }
    for (const auto& b : _tp_recv) { n += b.byte_size(); }
    return n;
  }
  void set_block_progress(DitBlockProgressFn fn)
  {
    _block_progress = std::move(fn);
  }
  void set_residency_reserve(std::size_t bytes) { _resid.set_reserve(bytes); }
  void set_residency_schedule(int steps);
  std::size_t resident_block_bytes() const { return _resid.bytes(); }
  int resident_block_count() const { return _resid.count(); }
  std::size_t release_idle_slots()
  {
    return _slots.release_if_saturated(_blocks);
  }
  std::size_t release_resident_blocks(std::size_t bytes);
  std::uint64_t resident_bytes() const;
  void release_forward_scratch();
  int slot_relayouts() const { return _slots.relaid(); }

  // The runtime adapters' [rows, summed rank] bf16 scratch a forward of
  // `rows` makes (grow-only: the applier keeps the widest it made). Not
  // in forward_scratch_bytes, which a plan asks before any adapter opens.
  std::size_t lora_scratch_bytes(int rows) const
  {
    return rows > 0 ? (std::size_t)rows * (std::size_t)_lora_rank_total * 2
                    : 0;
  }
  bool uses_mma2() const { return _use_mma2; }
  bool uses_attn_nax() const { return _use_attn_nax; }
  bool uses_i8_gemm() const { return (bool)_i8; }
  // Sage (the int8 QK, and the P*V with sage.pv8): whether it loaded,
  // how many of the last forward's attentions it ran, and its scratch.
  bool uses_sage_attn() const { return (bool)_sage; }
  int sage_attentions() const { return _sage_calls; }
  bool sage_pv8() const { return _sage && _sage->pv8_for(_cfg.sage); }
  int sage_scratch_builds() const {
    return _sage ? _sage->scratch_builds() : 0;
  }
  std::size_t sage_scratch_held() const {
    return _sage ? _sage->private_held() : 0;
  }
  // Whether the block projections take the fast / token layout.
  bool uses_fast_tier() const { return _fast; }
  // GEMMs the last forward ran on the int8 route (engagement, for tests):
  // every int8 GEMM, and of them the ones on the fast / token layout.
  int i8_gemms() const { return _i8_gemms; }
  int fast_gemms() const { return _fast_gemms; }
  // Projections held in the fast / token layout (or a w4 pack's converted
  // per call) at `bits` (8: a w8 pack's or a dense weight's).
  int fast_weights(int bits) const;
  bool streams_blocks() const { return _stream_blocks; }
  int quant_bits() const { return _quant_bits; }
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }

  // ---- the ANE tiers (Config::ane_ffn / ane_qkv) ----------------------
  // Armed: the module built at the first forward that asked for it (the
  // row count is known only then). Attempted: asked, armed or not.
  bool ane_armed() const noexcept { return _ane != nullptr; }
  bool ane_attempted() const noexcept { return _ane_tried; }
  bool ane_qkv_armed() const noexcept { return _ane_qkv != nullptr; }
  // How many of the armed modules run int8: rotated per token, or with
  // `plain` unrotated.
  int ane_int8_modules(bool plain = false) const noexcept
  {
    auto is = [plain](const AneFeedForward* a) {
      return a != nullptr && a->int8() && a->int8_plain() == plain ? 1 : 0;
    };
    return is(_ane.get()) + is(_ane_qkv.get());
  }
  // Whether a tier LOST rows on some block and has stayed on the GPU
  // since (AneFeedForward::gpu_only): those rows were recomputed on the
  // GPU, and no later block split.
  bool ane_gpu_only() const noexcept
  {
    return _ane != nullptr && _ane->gpu_only();
  }
  bool ane_qkv_gpu_only() const noexcept
  {
    return _ane_qkv != nullptr && _ane_qkv->gpu_only();
  }
  // Blocks a tier split / probed in the last forward (each module's).
  int ane_splits() const noexcept { return _ane_splits; }
  int ane_qkv_splits() const noexcept { return _ane_qkv_splits; }
  // What CoreML holds for the tiers Config asks (both modules: one
  // claimed at zero is memory no plan can see), at a `seq`-row forward.
  static std::size_t ane_runtime_bytes(const Config& c, int seq) noexcept;
  // The sequence a picture implies: one row a 16x16 pixel cell, plus a
  // prompt this cannot know.
  static int ane_plan_seq(int width, int height) noexcept;
  // What the ARMED modules hold at a `seq`-row forward: the plan's
  // claim revised to it once the first forward has built them (0 where
  // neither armed).
  std::size_t ane_held_bytes(int seq) const noexcept;

  // ---- memory figures (static: a plan asks before anything loads) ----
  // Trunk + a slot pair: what a streamed DiT holds at the least.
  static std::size_t streaming_floor_bytes(const std::string& dir);
  // A RANK's holding (c.tp active) off the headers: the trunk and every
  // block's share in the layout its tier holds; `floor` the trunk and two
  // blocks' shares. 0 for a model that is not a rank.
  static std::size_t tp_held_bytes(const std::string& dir, const Config& c,
                                   metal_compute::MetalCompute* mc,
                                   std::size_t* floor = nullptr);
  // One forward's activations at `rows` total rows of which `text_rows`
  // are text and `img_rows` image: every buffer forward() allocates,
  // plus the dequant scratch for a pack (`packed`) and, on matrix cores
  // with int8 on, the int8 context's bound.
  static std::size_t forward_scratch_bytes(const Config& c, int rows,
                                           int text_rows, int img_rows,
                                           bool packed, bool matrix_cores);

 private:
  MetalIdeogram46Transformer() = default;

  enum class Retain { Cached, Streamed };

  // A projection: dense (w) or an affine pack (codes / scales / qbias at
  // `bits`, group _quant_group).
  struct QWeight {
    metal_compute::SharedBuffer w;
    metal_compute::SharedBuffer codes, scales, qbias;
    bool quantized = false;
    int bits = 0;
    // THE FAST / TOKEN TIER's layout (I8GemmContext::gemm_fast) when
    // gc > 0: `codes` int8 [N, K] in the group-rotated basis, `cscales`
    // [N, K/gc] (f32 [N] at kTokenGroup). A streamed slot also keeps the
    // pack's raw scales / qbias, which post_refill converts from. n / k
    // are the weight's shape, which a refill needs and the buffers do
    // not say.
    int gc = 0;
    int n = 0, k = 0;
    metal_compute::SharedBuffer cscales;
    // A w4 pack's weight kept AS STORED and converted per GEMM
    // (fast_operand_); false for a layout held (Config::i8_hold_w4).
    bool pc = false;
    // A DENSE checkpoint's weight in a STREAMED slot: `w` keeps the bf16
    // a refill lands and post_refill quantizes it into codes / cscales,
    // as a preloaded block's entry was built. A promotion keeps only the
    // layout.
    bool ds = false;
    bool empty() const { return w.empty() && codes.empty(); }
  };
  struct Block {
    QWeight qw, kw, vw, ow, w1, w3, w2, ada;
    metal_compute::SharedBuffer ada_b, nq, nk, an1, an2, fn1, fn2;
  };
  struct BlockLora {
    lora::Factors q, k, v, o, w1, w3, w2, ada;
  };
  // The model-level linears an adapter may also train (peft's suffix
  // match reaches final_layer.adaln_modulation with the blocks'; an
  // all-linear target reaches the rest).
  struct TopLora {
    lora::Factors llm, ref, in, t_in, t_out, ada_proj, fin_ada, fin_lin;
  };

  std::string prefix_(int L) const;
  metal_compute::SharedBuffer to_elt_(WeightSet& ws, const std::string& name,
                                      Retain r);
  QWeight load_qw_(WeightSet& ws, const std::string& name, Retain r,
                   bool fast = false);
  bool load_block_(WeightSet& ws, int L, Block& b, Retain r);
  // A RANK's block: its share of the seven projections (tp_qw_), the
  // norms and modulation whole.
  bool load_tp_block_(WeightSet& ws, int L, Block& b, Retain r,
                      std::string* err);
  QWeight tp_qw_(WeightSet& ws, const std::string& name, int N,
                 const std::vector<std::pair<int, int>>& rows, int k0,
                 int k1, std::string* err);
  static std::size_t tp_block_bytes_(const MetalLlamaWeights& src,
                                     const Config& c,
                                     const I8GemmContext* fast,
                                     const std::string& pfx);
  bool tp_buffer_(metal_compute::SharedBuffer& b, std::size_t bytes);
  // A rank's share of every bound adapter's block factors.
  bool tp_cut_lora_(std::string* err);
  bool load_fixed_(WeightSet& ws);
  void each_block_tensor_(int L, Block& b,
                          const BlockSlots<Block>::TensorFn& fn) const;
  bool clone_block_(const Block& s, Block& d, bool copy) const;
  bool keep_block_(Block& b) const;
  std::size_t kept_block_bytes_(const Block& b) const;
  // The fast tier's conversions and operands (as Z-Image's).
  bool encode_fast_(metal_compute::ComputeEncoder& e, QWeight& w) const;
  bool fast_(QWeight& w) const;
  bool fast_operand_(metal_compute::ComputeEncoder& enc, const QWeight& w,
                     const metal_compute::SharedBuffer** codes,
                     const metal_compute::SharedBuffer** scales) const;
  // A fast-layout weight back to dense [N, K] in _w_deq, for the routes
  // that do not read the layout (under the int8 floor).
  bool fast_dense_(metal_compute::ComputeEncoder& enc, const QWeight& w,
                   int N, int K) const;
  // ONE rotated quantizer pass over `x` for several fast GEMMs reading
  // it (q|k|v, gate|up). False with nothing encoded where any output
  // declines (an adapter on it, a weight off the layout, a shape).
  struct FastOut {
    const QWeight* w;
    const metal_compute::SharedBuffer* y;
    std::size_t ye;
    int n;
    bool adapted;
  };
  bool fast_shared_(metal_compute::ComputeEncoder& enc,
                    const metal_compute::SharedBuffer& x, std::size_t xe,
                    int M, int K, std::initializer_list<FastOut> outs);
  metal_compute::SharedBuffer rebuild_one_(const std::string& nm,
                                           Placement how);
  bool fill_narrow_(const std::string& nm,
                    const metal_compute::SharedBuffer& dst);
  bool same_layout_(int L, const Block& b) const;
  void configure_slots_();
  static std::size_t qw_bytes_(const QWeight& w);
  static std::size_t block_bytes_(const Block& b);
  std::size_t checkpoint_block_bytes_() const;

  std::size_t wire_block_(Block& b, bool on);
  std::size_t wire_fixed_(bool on);
  std::size_t wire_retry_slack_() const;
  std::size_t evict_tail_block_();
  void resident_pages_(std::size_t* examined, std::size_t* incore,
                       std::size_t* paged_out) const;

  // `bias` (or null): added to the f32 product before its one rounding,
  // as the reference's biased linear does, on the routes that can (the
  // matmul2d bias tiles); the int8 route adds it after.
  bool gemm_mma_(metal_compute::ComputeEncoder& enc,
                 const metal_compute::SharedBuffer& x, std::size_t xe,
                 const QWeight& w, const metal_compute::SharedBuffer& y,
                 std::size_t ye, int M, int N, int K,
                 const metal_compute::SharedBuffer* bias = nullptr) const;

  bool bind_loras_(const std::vector<LoraSpec>& loras);
  lora::Stack lora_for_(int L, lora::Factors BlockLora::* which) const;
  lora::Stack lora_top_(lora::Factors TopLora::* which) const;

  std::vector<float> time_proj_(float t) const;

  // The ANE tiers (see Config::ane_ffn).
  static int ane_chunk_rows() noexcept;
  bool ane_setup_(int seq);
  bool ane_eligible_(int L, const Block& b) const;
  void ane_stage_(int L, const Block& b);
  bool ane_qkv_setup_(int seq);
  bool ane_qkv_eligible_(int L, const Block& b) const;
  void ane_qkv_stage_(int L, const Block& b);

  metal_compute::MetalCompute* _mc = nullptr;
  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  bool _stream_blocks = false;
  int _quant_bits = 0;     // 0 dense, else the block packs' width
  int _quant_group = 64;
  bool _src_f32 = false;

  // Model-level (the trunk).
  QWeight _in_proj, _ref_proj, _llm_proj, _t_in, _t_out, _ada_proj,
      _final_ada, _final_lin;
  metal_compute::SharedBuffer _in_proj_b, _ref_proj_b, _llm_proj_b,
      _llm_norm, _t_in_b, _t_out_b, _ada_proj_b, _final_ada_b, _final_lin_b,
      _img_ind, _ref_ind;

  std::vector<Block> _blocks;
  BlockSlots<Block> _slots;
  BlockResidency _resid;
  WiredPool _wire;
  std::size_t _wire_block_hint = 0;
  mutable std::vector<std::uint8_t> _narrow_scratch;

  std::function<bool()> _stream_stop;
  DitBlockProgressFn _block_progress;
  // A held stack commits nothing between blocks, so a stop could only be
  // seen at the next forward: with a stop installed it drains every few.
  static constexpr int kStopDrainBlocks = 4;

  metal_compute::ComputeLibrary _lib_gemm, _lib_elt, _lib_rms, _lib_rope,
      _lib_attn, _lib_attn_nax, _lib_mma, _lib_dequant, _lib_qmm;
  // The time path's one-row linears with their bias added before the
  // ONE rounding, as torch's addmm does (a product rounded and then a bias
  // added rounds twice: t_cond 1.4x the reference's bf16 distance).
  metal_compute::ComputeFunction _fn_gemm_bias;
  metal_compute::ComputeFunction _fn_gemm_t, _fn_gemm_bm64, _fn_gemm_bm64bn64,
      _fn_ln_plain, _fn_adaln, _fn_adaln4, _fn_gated_tanh, _fn_gated_tanh4,
      _fn_swiglu, _fn_swiglu4, _fn_residual, _fn_residual4, _fn_bias_add,
      _fn_copy_rows, _fn_silu, _fn_rms, _fn_rms_rope, _fn_dequant4,
      _fn_dequant8, _fn_qmm4, _fn_qmm8, _fn_gemm_mma, _fn_gemm_mma_deep,
      _fn_gemm_mma_tn2, _fn_gemm_mma_b, _fn_gemm_mma_deep_b;
  std::map<unsigned, metal_compute::ComputeFunction> _attn_fn;
  bool _steel_attn_ok = false;
  bool _use_mma2 = false;
  bool _use_attn_nax = false;
  int _gemm_tile = 2;
  static constexpr int kMmaMinM = 64;
  // A pack's projection dequantized ahead of matmul2d: one buffer, grown
  // to the widest projection it has seen.
  mutable metal_compute::SharedBuffer _w_deq;
  std::unique_ptr<I8GemmContext> _i8;
  mutable int _i8_gemms = 0;
  mutable int _fast_gemms = 0;
  // The block projections on the fast / token layout (see Config).
  bool _fast = false;
  // A streamed block's conversions after its refill, one command buffer
  // a block on the reader thread's own stream.
  mutable metal_compute::CommandStream _cvt_stream;
  // A fast GEMM declined after its shared input was quantized: the
  // forward reports it rather than leave a hole.
  bool _fast_failed = false;
  // Sage: the prologue's driver (null when off or unavailable), and the
  // attentions the last forward ran on it. Under kSageMinRows the
  // prologue costs more than it saves, and the attention stays dense.
  std::unique_ptr<MetalSageAttention> _sage;
  int _sage_calls = 0;
  std::unique_ptr<AneFeedForward> _ane, _ane_qkv;
  bool _ane_tried = false, _ane_qkv_tried = false;
  int _ane_splits = 0, _ane_qkv_splits = 0;
  static constexpr int kSageMinRows = 512;

  lora::Applier _lora;
  std::vector<BlockLora> _lora_mod[kMaxLoraSlots];
  TopLora _lora_top[kMaxLoraSlots];
  float _lora_scale[kMaxLoraSlots] = {};
  int _lora_bound[kMaxLoraSlots] = {};
  int _lora_rank_prefix[kMaxLoraSlots] = {};
  int _lora_rank_total = 0;
  int _lora_slots = 0;
  mutable std::size_t _lora_scratch_rows = 0;

  // A rank's channel for the picture, the worker that carries its
  // exchanges under the GPU's work, the exchange count, and the exchange
  // buffers: a partial and the others' sum a lane (four banded, one
  // whole), grown at a forward to its widest band.
  std::shared_ptr<TpChannel> _tp_ch;
  std::unique_ptr<TpOverlap> _tp_pipe;
  std::uint64_t _tp_seq = 0;
  metal_compute::SharedBuffer _tp_part[4], _tp_recv[4];

  GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
