#ifndef VPIPE_GENERATIVE_MODELS_METAL_QWEN_MODEL_H
#define VPIPE_GENERATIVE_MODELS_METAL_QWEN_MODEL_H

// MetalQwenModel -- procedural Qwen3.5 forward pass on the metal-compute
// framework (no MLX in the forward), the Qwen counterpart of
// MetalLlamaModel. Qwen3.5 is a HYBRID transformer: layers with
// L % full_attn_interval == (full_attn_interval-1) are full attention
// (GQA, head_dim 256, QK-norm, partial RoPE, output gate); the rest are
// gated-DeltaNet (GDN) linear-attention layers (depthwise conv1d + SiLU,
// q/k L2-norm, delta-rule recurrence over a per-context ssm_state,
// gated-RMSNorm output). MLP is plain SwiGLU on every layer. Embeddings
// are 4-bit affine quantized and (4B) tied to lm_head.
//
// v1: correctness-first decode (n=1) -- prefill loops forward() over the
// prompt. Reuses MetalLlamaWeights (name-agnostic loader), MetalTokenMuxer
// (quantized embed gather), and ContextManager configured with its
// metal-compute backend (Spec::metal != nullptr -> paged KV + GDN
// conv/ssm state in SharedBuffers). Every kernel it calls is independently
// oracle-verified in tests/unit-tests/metal-compute-llm-ops.cc.

#include "generative-models/shared/gguf-file.h"
#include "generative-models/context-manager.h"   // ContextId, ContextManager
#include "generative-models/metal-token-muxer.h"
#include "generative-models/model-exec.h"         // GpuSamplerParams
#include "generative-models/shared/kernel-autotune.h"  // TuningReport
#include "generative-models/shared/mma-splitk.h"        // MmaSplitK
#include "generative-models/shared/kernel-sets/decode-gqa-attn-set.h"
#include "generative-models/shared/kernel-sets/prefill-gqa-attn-set.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/event.h"
#include "apple-silicon/metal-compute/shared-buffer.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <deque>
#include <unordered_map>
#include <vector>

namespace vpipe::metal_compute { class MetalCompute; class ComputeEncoder; }
namespace vpipe { class SessionContextIntf; }

namespace vpipe::genai {

struct ModelConfig;
class I8GemmContext;   // fwd (shared/i8-gemm.h)
class WeightSet;       // generative-models/weight-set.h
class MetalDFlashDrafter;   // shared/dflash-drafter.h
class DFlashTarget;         // shared/dflash-drafter.h
class MetalLlamaWeights;   // llama3/metal-llama-weights.h
class MoeExpertCache;      // moe-expert-cache.h
class SafetensorsRanges;   // safetensors-ranges.h
class WiredPool;           // shared/wired-pool.h
namespace host_handshake { class Heartbeat; }   // gpu-host-handshake.h

// k-quant family of a NATIVE GGUF weight (no requant). kNone => the weight
// is on the affine (safetensors / gemma-style) path. The metal forward
// dispatches the matching qmv (decode) / dequant-to-f16 + dense GEMM
// (prefill) per tensor; q4_K and q5_K share get_scale_min_k4, q6_K is its
// own block format. See gguf-convert GgufQwen35Converter. kNVFP4 is a
// ModelOpt NVFP4 linear served in k-quant form (generative-models/shared/
// nvfp4.h): 256-input super-blocks of E2M1 codes, E4M3 block scales and
// the tensor's f32 scale -- the same qmv / dequant-and-GEMM route.
enum class KQ : std::uint8_t { kNone = 0, kQ4K, kQ5K, kQ6K, kNVFP4 };

// Streaming / stop / position control for MetalQwenModel::mtp_decode. All
// fields optional; the defaults reproduce the original generate-to-budget,
// sequential-rope, no-stop behavior used by the perf smoke test. (Defined at
// namespace scope, not nested, so it can serve as a `= {}` default argument.)
struct MtpDecodeCtl {
  // RoPE position of `first_token` (the first decoded token). -1 => the
  // sequential text path (rope == KV slot). >= 0 => the mROPE-advanced
  // position after a multimodal prefill: the verify offsets every token's rope
  // by the SAME (rope_first - seq_len) delta so MTP reproduces the serial
  // decode path's positions (and stays token-exact vs it).
  int rope_first = -1;
  // End-of-turn predicate. When an accepted token satisfies it, generation
  // stops and that token is NOT kept/streamed (its speculative KV/GDN is rolled
  // back), exactly matching the serial stop-token loop. Empty => the decode
  // never stops on a token (budget / abort only).
  std::function<bool(std::int32_t)> is_stop;
  // Per-round callback with this round's newly accepted (non-stop) token ids,
  // for streaming. Return false to abort after the round. Empty => run to
  // budget. The span is valid only for the duration of the call.
  std::function<bool(std::span<const std::int32_t>)> on_round;
  // Set true iff a stop token (is_stop) ended generation (vs budget/abort).
  bool* hit_stop = nullptr;
  // Draft tokens offered to the verifier, every round (the first has
  // none): `accepted` of them kept -- an acceptance rate.
  long* drafted = nullptr;
  // Sampler for the VERIFY (speculative sampling). greedy (default) accepts a
  // draft iff it == argmax(P); a non-greedy sampler accepts iff it == a token
  // SAMPLED from P at that position (per-position seed). Either way every
  // committed token IS the verifier's pick from the correctly-conditioned P, so
  // the output distribution is exactly autoregressive sampling from the main
  // model -- the drafter (MTP head, still argmax) only affects acceptance rate,
  // not the tokens. Repetition / presence PENALTIES apply too: each verified
  // position samples against the seen-set pdecode would hold at that step
  // (`prime`, every token kept before, the drafts up to it), so penalised
  // sampling stays token-exact with pdecode_begin(prime) as well.
  GpuSamplerParams sampler{};
  // The prompt the penalty seen-set starts from (pdecode_begin's `prompt`);
  // first_token is added to it. Unused without penalties.
  std::span<const std::int32_t> prime;
  // The verifier's pick after the last kept token -- the next round's
  // anchor, or the stop token that ended the decode -- set after every
  // round that kept a token. A caller resuming a decode round by round
  // (a multi-client stage interleaving its turns) passes it as the next
  // call's first token.
  std::int32_t* next_token = nullptr;
};

class MetalQwenModel {
public:
  ~MetalQwenModel();   // out-of-line (unique_ptr members of fwd types)

  struct Config {
    int   n_layers   = 32;
    int   hidden     = 2560;
    int   n_heads    = 16;
    int   n_kv_heads = 4;
    int   head_dim   = 256;
    int   ffn_inner  = 9216;
    int   vocab      = 248320;
    float rope_theta = 1.0e7f;
    float rms_eps    = 1e-6f;
    int   rotary_dim = 64;     // floor(head_dim * partial_rotary_factor)
    int   full_attn_interval = 4;   // L % interval == interval-1 -> full
    // Gated-DeltaNet dims (shared by 4B and 9B).
    int   gdn_conv_kernel = 4;
    int   gdn_conv_dim    = 8192;   // 2*key_dim + value_dim
    int   gdn_k_heads     = 16;
    int   gdn_v_heads     = 32;
    int   gdn_k_dim       = 128;
    int   gdn_v_dim       = 128;
    bool  tie_embeddings  = true;
    // Mixture-of-Experts (Qwen3.5-MoE). n_experts > 0 replaces every
    // layer's dense MLP with a SparseMoeBlock: softmax router (mlp.gate,
    // w8) over all n_experts -> top_k -> score-weighted sum of the
    // selected experts' MLPs (mlp.switch_mlp, batched 3D w4, inner=
    // moe_inner) + a sigmoid-gated always-on shared expert
    // (mlp.shared_expert, dense w4, inner=moe_shared_inner). The
    // GDN+full-attn backbone is unchanged. 0 for dense / non-MoE models.
    int   n_experts        = 0;       // total experts (256)
    int   top_k            = 0;       // num_experts_per_tok (8)
    int   moe_inner        = 0;       // per-expert intermediate (512)
    int   moe_shared_inner = 0;       // shared-expert intermediate (512)
    bool  moe_norm_topk    = true;    // renorm top-k weights
    bool  is_moe() const { return n_experts > 0; }
    // Element/compute dtype: false = f16 (default), true = bf16. bf16
    // loads the *_bf16 kernel metallibs and keeps the checkpoint's bf16
    // scales/norms/conv raw (no load-time conversion).
    bool  use_bf16    = false;
    // Whether the kernel tuners MEASURE -- the decode and prefill
    // attention sets, the batched-GEMV ladder, the int8 split (the accel
    // key `autotune`, accel-keys.h). False takes the choice believed
    // fastest on this GPU, timing nothing and reading no kept answer:
    // what a generating model's backbone (a TTS, a song's, a conditioning
    // encoder) is given for a run that must repeat. A chat keeps it.
    bool  autotune    = true;
    // A SEPARATE MTP drafter's directory (LoadSpec::mtp_dir): its
    // model.safetensors carries the head under bare names (fc, layers.0,
    // norm, pre_fc_norm_*), its norms TRUE weights, its fc quantized.
    // Probed before the model's own head.
    std::string mtp_dir;
    // A STANDALONE MTP head GGUF laid over a qwen4exp GGUF's own
    // (gguf_qwen4exp_take_head): the weights opened with it, and the
    // expert reader reads the head's experts from it. "" none.
    std::string gguf_head;
    // Quantization bit-width of the linear weights: 4 (Qwen3.5/Llama), 8
    // (Qwen3-ASR) or 2 (the ternary packs, group 128). Selects the
    // affine_qmv/affine_qmm_steel w4g64 / w8g64 / w2g128 kernel entry
    // points and the packed-weight row stride.
    int   quant_bits  = 4;
    // ... and the group the affine scales cover: 64, or 128 at 2 bits.
    int   quant_group = 64;
    // Dense mode: every layer is full-attention (no gated-DeltaNet
    // layers). Used by the Qwen3-ASR text decoder, a plain Qwen3 dense
    // transformer.
    bool  dense       = false;
    // Whether the RAW (unquantized, dense) checkpoint stores zero-centered
    // RMSNorm weights -- i.e. the model applies (1+weight) and vpipe must add
    // 1.0 to every loaded norm at bind. True for the raw-HF Qwen3.5 family
    // (the default). FALSE for plain-Qwen3 backbones that use standard
    // RMSNorm (weight*h directly, ones-init), e.g. MOSS-TTS-Local-v1.5's
    // dense Qwen3 backbone -- adding 1 there corrupts the logits. Only
    // consulted on the dense (raw bf16/f16) path; quantized loads fold the
    // offset at quantize time, so this has no effect there.
    bool  zero_centered_norm = true;
    // Whether q_proj carries a per-head output gate (Qwen3.5: q_proj
    // emits 2*qd, the second half gates the attention output).
    // Qwen3-ASR has no gate (q_proj emits qd).
    bool  attn_output_gate = true;
    // Whether q/k carry a per-head RMSNorm (Qwen3 / Qwen3-VL). Qwen2.5-VL
    // (the Qwen-Image-Edit text encoder) has NONE -- skip the load + the
    // per-head norm in the forward, and RoPE runs unfused. Dense path only.
    bool  qk_norm = true;
    // Whether q/k/v projections carry a bias (Qwen2 / Qwen2.5-VL). Qwen3 has
    // no attention bias. When set, the fused q|k|v bias is added after the
    // projection GEMM (before the head split). Dense f16 path only.
    bool  attention_bias = false;
    // Backbone-only load: skip the token-embedding muxer + lm_head (and the
    // tied/affine embed table). For host-fed-embedding models that supply
    // their own embeddings and output heads (MOSS-TTS: 33 bf16 code/text
    // heads + 32 audio-code embeddings on top of a dense Qwen3 backbone).
    // forward_embeddings_hidden() is the only forward path in this mode.
    bool  backbone_only = false;
    // Streaming-calibration load (MoE only): skip the per-layer weight load in
    // load() entirely (leave _layers sized + is_full set, weights EMPTY) so the
    // 35B never resides whole. calib_build_layer/calib_run_layer/
    // calib_free_layer then stream ONE layer at a time over a held residual.
    // Implies backbone_only behaviour (no lm_head). No effect on any non-calib
    // forward (the per-layer weights are simply never populated).
    bool  calib_stream = false;
    // Memory-bounded PREFILL streaming: don't preload the transformer
    // layers -- retain the weight set and build/free each layer inside
    // the prefill loop, so ~one layer is resident instead of the whole
    // stack. Built by the SAME per-layer loader a preloading load runs
    // (build_layer_), so a streamed model is bit-identical to a resident
    // one; the cost is one commit+wait per layer plus re-reading the
    // checkpoint on every chunk.
    //
    // For a model that only ever PREFILLS -- a diffusion text encoder
    // reading an intermediate hidden state, which is the whole reason
    // this exists. Decode would re-read the stack per token, so it is
    // refused rather than served slowly (see forward_chunk_/decode).
    //
    // `pin_frac` (streaming only): when > 0, pin a LEADING prefix of
    // layers resident so pinned + running stays within that fraction of
    // physical RAM. Pinned layers are read once and reused by every
    // prefill; only the tail streams. 0 => pure streaming.
    //
    // THE FALLBACK, not the path. A backbone stream_decode can serve
    // (streams_raw) takes that instead even for a prefill-only caller --
    // its resident set grows by measurement and gives layers back under
    // pressure, where a prefix is sized once from a fraction of RAM and
    // can neither -- and ignores both fields. What still reads them is
    // what that path does not build: attention biases (Qwen2.5-VL), packs
    // other than a uniform w8, and a gated-DeltaNet hybrid's pack (a
    // hybrid streams bf16 only).
    bool   stream_layers = false;
    double pin_frac      = 0.0;
    // IN-MEMORY QUANTIZATION of a raw checkpoint. 8 quantizes every
    // projection of an UNQUANTIZED (raw HF float) checkpoint to affine w8
    // group 64 as the layer is built, and the model then runs the affine
    // path an 8-bit pack takes -- at ~53% of the bf16 bytes, which for an
    // autoregressive backbone is the difference between fitting in RAM
    // and paging. 0 keeps a raw checkpoint dense. No effect on a
    // checkpoint that is already quantized, nor without raw_layers()
    // eligibility (dense full-attention, backbone_only, bf16, plain
    // RMSNorm, q/k norms, no attention bias).
    int    load_quant_bits = 0;
    // DECODE-CAPABLE layer streaming, for the same eligible backbones
    // and, in bf16, the gated-DeltaNet hybrids (Qwen3.5: both kinds of
    // layer refill one slot pair, laid out as a pool that serves either):
    // a streamed layer keeps its raw checkpoint tensors in one of two
    // pread-refilled slots (shared/block-slots.h) and is rebuilt -- w8
    // or bf16, exactly as a resident layer is -- inside the command
    // buffer that runs it, so streamed and resident output are
    // byte-identical. The resident set grows by measurement
    // (shared/block-residency.h) and is wired into the pool. Serves both
    // forward_embeddings_hidden and decode_embedding_hidden, and every
    // taps forward (the conditioning encoders'); pin_frac is not used.
    // Takes the place of stream_layers when it engages, so a caller that
    // can take either asks for both and gets this where streams_raw()
    // says so.
    bool   stream_decode = false;
    // MIXTURE-OF-EXPERTS: hold the ROUTED experts in a cache of about this
    // many bytes (generative-models/moe-expert-cache.h) instead of resident.
    // Everything else loads as usual and is wired; an expert is read from
    // disk when a step routes to it and it is not cached, and the cache
    // keeps the experts selected most often. 0 (the default) = every
    // expert resident. The engine decides (expert_cache_plan); the output
    // is the resident model's, byte for byte.
    std::size_t expert_cache_bytes = 0;
    // QWEN3.8-FLASH-NEXT: hold the n-gram PLE table (tens of GB) in memory,
    // filled on a thread of its own after the load, its rows then read
    // from there rather than from disk at every prompt (a shard at a time:
    // a row of a shard not yet in memory is read from disk as without it).
    // The host's choice (load_spec::kNgramResident) where the model, every
    // expert and the table fit (lm_ngram_resident); the same rows either
    // way, bit for bit.
    bool ple_resident = false;
    // Weight-name root prepended before "model." / "lm_head." Qwen3.5-VL
    // nests the LM under "language_model."; Qwen3-ASR is at the root ("").
    std::string weight_prefix = "language_model.";
    // Segment between weight_prefix and "layers."/"embed_tokens"/"norm".
    // Default "model." gives the HF "<prefix>model.layers.N" convention.
    // MOSS-TTS-Local-v1.5 nests the backbone under "transformer." with NO
    // "model." segment, so it sets weight_prefix="transformer." + model_seg="".
    std::string model_seg = "model.";
    int   max_seq     = 512;
    int   page_tokens = 256;
    int   max_pages   = 0;
    // mROPE section split (T/H/W) over rotary_dim/2 pairs; default
    // Qwen3.5 [11,11,10]. Only used by the multimodal (image) prefill.
    std::vector<int> mrope_section = {11, 11, 10};
    // mROPE axis layout. Qwen3-VL (interleaved, mlx apply_interleaved_mrope):
    // T everywhere, H at 1+3k, W at 2+3k. Qwen2.5-VL (sectioned, classic HF
    // apply_multimodal_rotary_pos_emb): contiguous blocks [T..|H..|W..].
    bool  mrope_interleaved = true;
    // YaRN RoPE (Ministral-3): with rope_yarn_factor > 1 the inv_freq
    // table blends interpolated (/factor) and extrapolated frequencies
    // across the [beta_fast, beta_slow] correction band of the ORIGINAL
    // context, exactly as HF's _compute_yarn_parameters (truncate) and
    // mlx-lm's YarnRoPE build it. Its attention factor (mscale over
    // mscale_all_dim) must be 1 -- Ministral's is -- and load() refuses
    // anything else rather than run without the cos/sin scale.
    float rope_yarn_factor      = 1.0f;
    int   rope_yarn_orig_ctx    = 0;
    float rope_yarn_beta_fast   = 32.0f;
    float rope_yarn_beta_slow   = 1.0f;
    float rope_yarn_attn_factor = 1.0f;
    // Llama-4 attention temperature (Ministral-3): queries scaled by
    // 1 + beta * log(1 + floor(pos / orig)) after their RoPE, at each
    // row's own position (rope_partial_qscale_f16). Exactly 1 below
    // `orig`. beta 0 = off.
    float attn_temp_beta = 0.0f;
    int   attn_temp_orig = 0;

    // ---- Hyper-connections (Qwen3.8-Flash-Next, model_type qwen4_exp) --
    // hc_count > 1: no pre-norms and no residual adds -- the residual is
    // hc_count streams of `hidden` ([rows, hc_count*hidden]), every
    // sublayer reads a mix of them and writes into each at its own
    // injection weight, and a final mixer collapses them for the head
    // (metal-qwen-hc.cc). hc_lowrank is the input mixer's rank.
    int   hc_count   = 1;
    int   hc_lowrank = 0;
    // The family's name in the load's lines: "Qwen3.8-Flash-Next"
    // (qwen4_exp) or "Qwen4" (qwen4_moe) -- one architecture.
    std::string hc_family = "Qwen3.8-Flash-Next";
    bool  hc() const { return hc_count > 1; }
    // The group every non-expert affine projection is re-encoded at (as
    // w8): 64 where every such group the checkpoint uses is a multiple of
    // 64 (oQ5e: 64 / 128), else 32 (MLX's 4-bit packs). Either is
    // lossless; the experts and the n-gram table keep their own.
    int   hc_group = 64;
    // The gated-DeltaNet output norm's gate: silu (Qwen3.5) or sigmoid
    // (qwen4_exp's output_gate_type).
    bool  gdn_gate_sigmoid = false;
    // Per-layer n-gram embedding (PLE): the 0-based layer that adds it
    // (-1 none), the largest n-gram and hashed heads per order, the
    // embedding width (every head's slice concatenated), the dilated
    // depthwise conv's kernel (its dilation is ple_ngram), and the EOS id
    // the hashed token history restarts at.
    int   ple_layer = -1;
    int   ple_ngram = 3;
    int   ple_heads_per_ngram = 8;
    int   ple_dim = 0;
    int   ple_conv_kernel = 4;
    int   ple_eos = -1;
    // ...and what its hash tables are built from where a pack does not
    // store them (MLX's of Qwen4): the config's seed and per-head base.
    std::int64_t ple_seed = 1234, ple_vocab_base = 10000000;
    // The QSA token indexer on the full-attention layers: query heads,
    // head dim, token budget and block (compress) ratio. 0 heads = none.
    // Attention is dense while a query sees <= budget + ratio - 1 tokens.
    int   qsa_heads = 0, qsa_head_dim = 0, qsa_budget = 0, qsa_ratio = 0;

    // ---- A LOOPED stack (ACE-Music's language model) -----------------
    // The visits a forward runs, in order: visit v runs physical layer
    // visits[v] with a K/V or DeltaNet state of its own (the context
    // manager keeps one layer of state a VISIT). Empty: every physical
    // layer once. A loop runs the plain prefill and decode paths only
    // (forward_embeddings_hidden*, decode_embedding_hidden); load()
    // refuses it beside streaming, calibration, experts, hyper-
    // connections and an MTP head, and the batched and speculative
    // entry points refuse a looped model.
    std::vector<int> visits;
    bool looped() const { return !visits.empty(); }
    int n_visits() const {
      return visits.empty() ? n_layers : (int)visits.size();
    }
    int visit_layer(int v) const {
      return visits.empty() ? v : visits[(std::size_t)v];
    }
    // The DeltaNet q / k L2 norm with its eps on the SUM of squares, as
    // the reference (transformers, fla) writes it, rather than MLX's form
    // on the mean (see _gdn_qk_eps). A 2-bit stack takes it regardless.
    bool  gdn_l2_sum_eps = false;

    int key_dim()   const { return gdn_k_heads * gdn_k_dim; }   // 2048
    int value_dim() const { return gdn_v_heads * gdn_v_dim; }   // 4096
    int qd()        const { return n_heads * head_dim; }        // 4096
    int kd()        const { return n_kv_heads * head_dim; }     // 1024
    bool is_full_attn(int L) const {
      return (L % full_attn_interval) == (full_attn_interval - 1);
    }
    // Dense models have no linear-attention layers -- every layer is
    // full attention.
    bool layer_is_full(int L) const { return dense || is_full_attn(L); }
  };

  static std::unique_ptr<MetalQwenModel> load(
      const std::string& model_dir,
      metal_compute::MetalCompute* mc,
      const Config& cfg);

  // Prefer this overload: the set is the manager's shared,
  // reference-counted view of the checkpoint, so a second stage naming
  // this same directory joins it instead of loading the weights again.
  // The reads themselves are owned copies -- mapping was measured to
  // cost MORE here, because load_mapped wraps the whole shard and this
  // model converts most tensors anyway, so it would pay both bills.
  static std::unique_ptr<MetalQwenModel> load(
      std::shared_ptr<WeightSet> ws,
      metal_compute::MetalCompute* mc,
      const Config& cfg);

  // Derive the shape-affecting Config from a parsed ModelConfig
  // (config.json). The single source of truth for mapping the HF
  // config onto this backend, shared by the production loader and the
  // tests so any model in the family (4B/9B/...) self-configures
  // instead of relying on the 4B-shaped struct defaults. Does NOT set
  // the runtime-policy fields (use_bf16, page_tokens, max_pages); the
  // caller layers those on top.
  static Config config_from(const ModelConfig& c);

  ContextManager* context_manager() { return _ctx.get(); }
  // Called before visit v's input norm on EVERY visit, inside the
  // forward's own command buffer: `x` holds the forward's n rows of the
  // residual stream from byte `xoff`, the first at sequence position
  // pos0 (its K/V slot). A looped stack's boundary (ACE-Music) rewrites
  // the rows in place there. Prefill and decode alike.
  using VisitHook = std::function<void(
      metal_compute::ComputeEncoder& enc, int v,
      const metal_compute::SharedBuffer& x, std::size_t xoff, int n,
      int pos0)>;
  void set_visit_hook(VisitHook h) { _visit_hook = std::move(h); }
  // A looped stack's speculative verify (ACE-Music's DSpark): `n` <= 8
  // rows of `x` (the caller's embeddings, written by `prologue` or
  // before) at the context's next positions, every row a decode row bit
  // for bit -- dense projections the one-row GEMV a row, affine ones the
  // verify's (decode's kernels) -- the GDN states through the context's
  // ring (on, depth >= n: ContextManager::gdn_ring_begin), so a partial
  // accept rolls back by the cursor; the final-normed rows [n, H] to
  // `hidden_rows`, inside the same command buffer. False on failure.
  bool verify_rows_hidden(
      ContextId cid, const metal_compute::SharedBuffer& x, int n,
      const std::function<void(metal_compute::ComputeEncoder&)>& prologue,
      const std::function<void(metal_compute::ComputeEncoder&,
                               const metal_compute::SharedBuffer&)>&
          hidden_rows);
  // VPIPE_MTP_VPROFILE: the verifies' ms in the stack, the hidden-rows
  // callback (or the model's head) and the rest since the last call, and
  // their count; zeroed by the call.
  void take_verify_profile(double ms[3], long* n);
  // What the model keeps beside a context's KV (the MTP head's own KV on a
  // hyper-connection model), given back when the context is released.
  void forget_context(ContextId cid);
  // The model's own root context (the one the cid-less forward()/prefill()/
  // decode_pipelined() overloads drive). Exposed so tests can branch() it.
  ContextId root_context() const { return _cid; }
  // Decode one token. rope_pos < 0 uses the KV slot position (text); a
  // non-negative value overrides the full-attn RoPE position (post-image
  // decode, where mROPE positions diverge from KV slots).
  std::vector<float> forward(ContextId cid, std::int32_t token_id,
                             int rope_pos = -1);
  std::vector<float> forward(std::int32_t token_id) {
    return forward(_cid, token_id);
  }
  // Qwen3-VL deepstack injection; defined below, next to the taps forward
  // that introduced it.
  struct DeepstackInject;

  // Multimodal prefill: pre-spliced embeddings (text + image) as
  // [n*hidden] row-major f32, and 3-axis mROPE position_ids as [3*n]
  // (row 0=T, 1=H, 2=W). Returns [vocab] logits at the last position.
  std::vector<float> prefill_multimodal(
      ContextId cid, const std::vector<float>& embeddings,
      const std::vector<std::int32_t>& position_ids);

  // Prefill a pre-assembled [n*hidden] row-major f32 embedding stream
  // (e.g. text rows spliced with audio-encoder rows for Qwen3-ASR) using
  // plain 1-D RoPE at sequential positions. Returns [vocab] logits at
  // the last position. Empty on failure.
  std::vector<float> prefill_embeddings(
      ContextId cid, const std::vector<float>& embeddings, int n);

  // Per-token text embeddings [n*hidden] f32 (quantized embed gather),
  // for assembling the multimodal spliced embedding stream (text rows
  // here, image rows from the vision encoder).
  std::vector<float> embed_text(const std::vector<std::int32_t>& ids);

  // ---- Native-f16 zero-copy splice ---------------------------------
  // Text embeddings for `ids` as a [k*hidden] SharedBuffer in the
  // compute dtype (f16) -- the embed-table gather WITHOUT the host-f32
  // readback embed_text() does. Empty on failure.
  metal_compute::SharedBuffer
  embed_text_buf(const std::vector<std::int32_t>& ids);

  // prefill_multimodal / prefill_embeddings, but taking a pre-assembled
  // [n*hidden] SharedBuffer already in the compute dtype (f16) -- skips
  // the host-f32 -> GPU upload + cast. Returns [vocab] logits at the
  // last position; empty on failure.
  // `deepstack` (Qwen3-VL) injects the tower's per-layer features into the
  // image rows exactly as forward_embeddings_taps does -- the stock Qwen3-VL
  // forward applies them, so a multimodal GENERATION (a family's content
  // screen judging an edit) needs them to match the reference's
  // .generate().
  std::vector<float> prefill_multimodal_buf(
      ContextId cid, metal_compute::SharedBuffer&& x,
      const std::vector<std::int32_t>& position_ids, int n,
      const DeepstackInject* deepstack = nullptr);
  std::vector<float> prefill_embeddings_buf(
      ContextId cid, metal_compute::SharedBuffer&& x, int n);
  // A hyper-connection model's spliced prefill (an image or video turn):
  // the rows `emb` [n, hidden] (host f32: text embeddings and the tower's
  // rows) WITH the token ids they stand for -- each media row its
  // placeholder's -- which the n-gram PLE hashes, and the 3-axis mROPE
  // positions [3 * n] (empty: 1-D). Returns the last row's logits.
  // `all_logits` (tests): every row's logits [n * vocab].
  std::vector<float> prefill_hc_spliced(
      ContextId cid, const std::vector<float>& emb,
      const std::vector<std::int32_t>& ids,
      const std::vector<std::int32_t>& position_ids, int n,
      std::vector<float>* all_logits = nullptr);

  // Backbone forward over a pre-assembled [n*hidden] f16 embedding stream
  // that returns the LAST position's FINAL-NORMED hidden as a [hidden]-row
  // f16 SharedBuffer (GPU-resident) instead of lm_head logits -- the seam
  // for models that own their output heads (MOSS-TTS applies 33 code/text
  // heads to this hidden). Appends to cid's paged KV exactly like prefill,
  // so calling it with n=1 per step IS the decode loop. Empty on failure.
  metal_compute::SharedBuffer
  forward_embeddings_hidden(ContextId cid,
                            const metal_compute::SharedBuffer& x, int n);
  // The same forward, returning EVERY position's final-normed hidden
  // ([n, hidden], compute dtype) -- for a model whose own heads run over
  // the whole prompt (Fish Audio Drama 3's codebook tower keeps K/V for
  // every row). Empty on failure.
  metal_compute::SharedBuffer
  forward_embeddings_hidden_all(ContextId cid,
                                const metal_compute::SharedBuffer& x, int n);

  // Backbone forward over a pre-assembled [n*hidden] compute-dtype embedding
  // stream that captures the per-layer hidden states (the un-normed residual
  // after each requested 0-indexed layer) instead of logits -- the seam for
  // the Krea-2 text encoder, which conditions the DiT on a stack of tapped
  // Qwen3-VL layers. Returns a [tap_layers.size()*n*hidden] compute-dtype
  // SharedBuffer laid out [tap_slot][pos][hidden] (slot j = tap_layers[j]).
  // Plain 1-D RoPE at sequential positions; skips the lm_head. Empty on
  // failure. HF output_hidden_states[k] == the tap after layer k-1.
  // key_valid_len > 0 applies a PREFIX KEY-MASK (full-attn layers): every query
  // attends only to keys with position < key_valid_len. Used by the diffusion
  // text encoder to match HF's attention_mask over a right-padded prompt (the
  // real prefix attends causally; padding tokens attend ONLY to the prefix).
  // Qwen3-VL deepstack injection: after LM layer `layers[i]`, ADD `feats[i]`
  // (bf16 [rows, hidden]) to the hidden states of the `rows` CONTIGUOUS image
  // tokens starting at `row0`. The image tokens are contiguous in the grounded
  // template (<|vision_start|> [image_pad x rows] <|vision_end|>), so this is a
  // slice add. `feats` are the vision tower's deepstack features converted to
  // bf16. Empty/null => no injection (all other callers unaffected).
  struct DeepstackInject {
    // Borrowed (non-owning) pointers to bf16 [rows,H] features, one per layer;
    // SharedBuffer is move-only so the caller keeps ownership.
    std::vector<const metal_compute::SharedBuffer*> feats;
    std::vector<int> layers;                          // LM layers to inject after
    int row0 = 0;                                     // first image-token row
    int rows = 0;                                     // # image tokens (== feat rows)
    // MULTI-REFERENCE prompts whose vision blocks are separated by text (e.g.
    // Qwen-Image-Edit's "Picture 1: <block>Picture 2: <block>") put the image
    // tokens in DISJOINT runs, so one (row0, rows) span cannot address them.
    // Each Seg is {first row in x, row count, first row in the feature buffer};
    // the features stay CONCATENATED across references in prompt order. EMPTY
    // (the default) keeps the single contiguous (row0, rows) above, so every
    // existing single-reference caller is unaffected.
    struct Seg { int row0 = 0; int rows = 0; int feat_row = 0; };
    std::vector<Seg> segs;
  };

  metal_compute::SharedBuffer
  forward_embeddings_taps(ContextId cid, const metal_compute::SharedBuffer& x,
                          int n, const std::vector<int>& tap_layers,
                          int key_valid_len = 0,
                          const DeepstackInject* deepstack = nullptr);

  // forward_embeddings_taps for a BATCH of text sequences, LAYER-MAJOR:
  // every sequence runs through a layer before any runs the next. A model
  // whose layers stream (Config::stream_layers) then reads each layer from
  // disk ONCE for the whole batch, where one sequence at a time re-reads
  // the stack per sequence -- which is what a dataset's captions cost a
  // box that cannot hold its encoder. Each sequence gets its own context,
  // so nothing attends across sequences. `xs[b]` (bf16 [ns[b], H]) is
  // consumed as that sequence's residual stream, exactly as
  // forward_embeddings_taps consumes its `x`. Returns one taps buffer per
  // sequence ([tap][pos][hidden]), each equal to what
  // forward_embeddings_taps returns for that sequence alone; empty on
  // failure. Plain RoPE at sequential positions, no deepstack.
  std::vector<metal_compute::SharedBuffer>
  forward_embeddings_taps_batch(
      const std::vector<metal_compute::SharedBuffer*>& xs,
      const std::vector<int>& ns, const std::vector<int>& tap_layers,
      int key_valid_len = 0);

  // Like forward_embeddings_taps but with 3-axis mROPE (position_ids [3*n],
  // row 0=T,1=H,2=W) for a text+vision-spliced multimodal sequence -- the
  // image-aware conditioning tap (Qwen-Image-Edit last-hidden, or Krea-2's
  // 12-layer grounded tap). `deepstack` (Qwen3-VL) injects vision features at
  // the image rows after early layers, exactly as the non-mROPE variant.
  metal_compute::SharedBuffer
  forward_embeddings_taps_mrope(ContextId cid,
                                const metal_compute::SharedBuffer& x, int n,
                                const std::vector<std::int32_t>& position_ids,
                                const std::vector<int>& tap_layers,
                                int key_valid_len = 0,
                                const DeepstackInject* deepstack = nullptr);

  // ---- On-device AWQ calibration ------------------------------------------
  // Accumulate per-input-channel running |x| abs-max for the qkv / gate-up /
  // down Linear inputs across every prefill chunk run while enabled. The taps
  // sit in the verified forward (guarded; no effect when off) -- so this is
  // the model's REAL activation distribution, streamed layer-by-layer. While
  // enabled, forward_embeddings_hidden runs the full MLP on every layer (no
  // last-layer prune) so the deepest layer's stats cover all positions. Used
  // to replace the offline HF calib script; feeds ModelQuantizer's AWQ folds.
  // Dense full-attention models only (the v1.5 backbone); GDN/MoE not tapped.
  void calib_begin();
  void calib_end() { _calib_on = false; }
  bool calibrating() const { return _calib_on; }

  // Prefill-streaming state (Config::stream_layers): whether the layer
  // stack streams, and how many leading layers are pinned resident. For
  // logging the RAM-for-speed decision, and for the test that runs one
  // prompt both ways.
  bool streaming_layers() const { return _stream_layers; }
  int  pinned_layers()    const { return _pinned_layers; }
  // The routed-expert cache (Config::expert_cache_bytes), null when every
  // expert is resident: its hit rate, its reads.
  const MoeExpertCache* expert_cache() const { return _xc.get(); }
  // Whether the cache's per-layer turn rides the handshake inside the
  // running command buffers (gpu-host-handshake.h) on this box, not a
  // commit and wait a layer.
  bool expert_handshake() const { return _xhs_ok; }
  // What that handshake holds for a MoE beside its contexts (0 for a dense
  // model): the control words, the mailboxes, a turn's input rows. Each
  // context it decodes also keeps its linear-layer state in THREE slots
  // (the GDN ring: read, written, spare) -- the caller books those with
  // the state, as run_bytes does.
  static std::size_t handshake_bytes(const Config& c);
  // Debug: the next forward that takes the handshake abandons its turn
  // `turn` (the GPU runs on stale slots; the forward is then redone with
  // commits). Forwards redone so far.
  void xhs_drop_next(int turn) { _xhs_drop = turn; }
  // Debug: every n-th turn served abandoned, across forwards (0: none).
  void xhs_drop_every(int n) { _xhs_drop_every = n; }
  int xhs_redos() const { return _xhs_redos; }
  // A checkpoint's routed-expert bytes AS HELD (0 for a dense model): what
  // a cache stands in for. The rest is everything else the model holds.
  static std::size_t routed_expert_bytes(const MetalLlamaWeights& wts,
                                         const Config& c);
  // The same where a llama.cpp GGUF's experts run in their own blocks
  // (_x_native): as the cache's slots hold them -- each layer's gate, up
  // and down slabs as wide as the widest layer's, every expert of every
  // layer the file has. 0 where they do not (routed_expert_bytes then:
  // the converted view's). routed_expert_bytes stays what is taken off
  // the view's whole to find the rest.
  static std::size_t gguf_native_expert_bytes(const std::string& dir,
                                              const Config& c);
  // A checkpoint's bytes the model never holds resident: Qwen3.8-Flash-
  // Next's n-gram PLE table (read by row). 0 for every other model.
  // Beside routed_expert_bytes, what sizes the cache and the claim's
  // floor.
  static std::size_t unheld_bytes(const MetalLlamaWeights& wts,
                                  const Config& c);
  // A llama.cpp GGUF's n-gram table (per_layer_token_embd, its own file
  // beside the model's), which the converted view does not present -- so
  // it is in neither the view's tensors nor unheld_bytes: what holding it
  // in memory (ngram_resident) costs. 0 where `dir` is no such GGUF.
  static std::size_t gguf_ngram_table_bytes(const std::string& dir);
  // A hyper-connection model's n-gram hash tables (multipliers, head
  // vocabularies, their offsets) as the reference builds them -- what a
  // pack that does not store them (MLX's of Qwen4) is read with.
  static void ple_hash_tables(const Config& c,
                              std::vector<std::int64_t>& mult,
                              std::vector<std::int64_t>& sizes,
                              std::vector<std::int64_t>& offsets);
  // What a checkpoint's held bytes grow by on the way in: a hyper-
  // connection model re-encodes its non-expert affine projections to w8
  // at its group, so a 4-bit pack's hold ~1.8x their size on disk. 0 for
  // every other model. Beside the two above, what sizes the cache and the
  // claim's floor.
  static std::size_t held_growth_bytes(const MetalLlamaWeights& wts,
                                       const Config& c);
  // How many bytes of cache to give the routed experts of a checkpoint
  // with `experts` of them in a model holding `rest` besides, on a box
  // that may spend `budget` on the whole of it: 0 when all of it fits (keep
  // every expert), else what is left after `rest` -- at least one layer's
  // worth of transient slots plus as many resident as there is room for.
  // `layer_expert_bytes` is one layer's experts.
  static std::size_t expert_cache_plan(std::size_t budget, std::size_t rest,
                                       std::size_t experts,
                                       std::size_t layer_expert_bytes);
  // The same decision for an LM loaded on its own (the model manager's
  // LoadedLanguageModel): the box's RAM (VPIPE_RAM_LIMIT_MB honoured), the
  // models the manager holds or has declared beside this one with the
  // activation scratch the plan holds, the irreversible headroom, and
  // `scratch` (this model's K/V and activations). 0 for a dense model, or
  // a MoE that fits. `limit` (bytes, 0 none): the most the model may hold
  // in all, `scratch` in it (load_spec::kMemoryLimitMb). `cache` (bytes, 0
  // none): the cache the host asks for (load_spec::kExpertCacheMb) -- at
  // most that. Asked for, it may pass the irreversible headroom Auto keeps
  // (a size chosen is the chooser's trade): it is sized in the larger of
  // Auto's budget and what `mc`'s GPU keeps resident beside the plan and
  // the run (with no `mc`, Auto's budget), then the limit.
  static std::size_t lm_expert_cache_bytes(
      const SessionContextIntf* session, const std::string& dir,
      const Config& c, std::size_t scratch, std::size_t limit = 0,
      std::size_t cache = 0,
      const metal_compute::MetalCompute* mc = nullptr);
  // Whether a host asking for the n-gram table in memory (load_spec::
  // kNgramResident) gets it: where the model with EVERY expert resident
  // and the table fits what lm_expert_cache_bytes sizes the model in --
  // the box beside the manager's other models and scratch, the
  // irreversible headroom, `limit` and a `cache` asked for (which must
  // hold every expert). The experts come first: on a box that must cache
  // them, the table stays on disk. False for every model without one.
  static bool lm_ngram_resident(const SessionContextIntf* session,
                                const std::string& dir, const Config& c,
                                std::size_t scratch, std::size_t limit = 0,
                                std::size_t cache = 0);
  // Bytes of the n-gram table held in memory so far (0 when it is read
  // from disk), and whether its fill is done -- for the plan and tests.
  std::size_t ple_resident_bytes() const;
  bool ple_resident_done() const;
  // The whole table's bytes when it is held in memory (Config::
  // ple_resident), however far its fill has got; 0 when it is read from
  // disk. The load returns before the fill is done, and on another
  // thread, so what the load allocated leaves this out.
  std::size_t ple_table_bytes() const;
  // How many leading layers a prefill-streamed load of `c` over `wts`
  // pins (0 unless it streams with a pin_frac, and 0 where streams_raw()
  // -- residency replaces the prefix there) -- the rule load() takes,
  // for a caller that must know before it builds (a model kept warm is
  // only the one asked for if it pinned as many).
  static int pinned_layer_count(const MetalLlamaWeights& wts,
                                const Config& c);
  // Whether a load of `c` over `wts` streams its layers through the
  // raw-source slots (Config::stream_decode engaged): a raw float stack
  // of an eligible backbone, a uniform affine w8 pack of one, or an NVFP4
  // one (its served super-blocks built per refill). The rule load()
  // takes, for a caller that must know before it builds -- which floor to
  // declare, whether a pin is asked for at all.
  static bool streams_raw(const MetalLlamaWeights& wts, const Config& c);
  // What an NVFP4 Qwen stack (ModelOpt's or ComfyUI's: a language model,
  // or a conditioning encoder's text stack) holds once loaded natively:
  // every NVFP4 linear as its served super-blocks (148 bytes a 256 inputs
  // against the file's 144), an int8 / FP8 tensor beside them in the
  // compute dtype, the rest as stored. 0 for any other checkpoint --
  // the figure dir_weights_bytes books such a checkpoint at. `stored`,
  // when given: the same tensors' bytes on disk.
  static std::size_t nvfp4_held_bytes(const MetalLlamaWeights& wts,
                                      std::size_t* stored = nullptr);
  // The LEAST a layer-streaming load holds, from the checkpoint alone:
  // everything outside the stack under `layer_stem` ("model.layers.")
  // plus what is in flight -- the raw-source slot pair (a layer's
  // sources and the products built beside them, twice) where the stack
  // is one stream_decode serves, else two of the widest layer (the
  // prefill path builds one and frees it). The figure a streamable
  // claim promises; 0 when nothing is under the stem.
  static std::size_t stream_floor_bytes(const MetalLlamaWeights& wts,
                                        const std::string& layer_stem);

  // ---- Raw-source layers (Config::load_quant_bits / stream_decode) -------
  // Whether the layers are built by this model (in-memory w8 or bf16
  // streaming from a raw checkpoint, or a streamed affine w8 pack),
  // whether a raw checkpoint was quantized on the way in, whether the
  // source is a pack, and whether layers stream through decode.
  bool raw_layers()        const { return _raw; }
  bool quantized_on_load() const { return _raw_quant && !_raw_pack; }
  bool streams_pack()      const { return _raw_pack; }
  bool streams_nvfp4()     const { return _raw_nv; }
  bool streams_decode()    const;
  // Residency, as the block-streaming DiTs take it (docs/MODEL-MEMORY.md
  // mechanisms 6 and 7). The reserve is what must stay clear for whatever
  // runs after this model's forward and has not allocated yet; growth is
  // off until one is set, and 0 is a real answer. The schedule sizes the
  // growth rate from how many forwards the run will make.
  void set_residency_reserve(std::size_t bytes);
  void set_residency_schedule(int forwards);
  std::size_t release_resident_layers(std::size_t bytes);
  int  resident_layer_count() const;
  // Give the slot pair back when every layer the last forward ran is
  // resident -- two layers a preload never held. For a caller about to
  // leave the model idle (kept warm); a forward does it at its top. An
  // eviction later builds the pair again. Returns the bytes given back.
  std::size_t release_idle_slots();
  // Wire what this model keeps into the pool: the checkpoint's cached
  // trunk first, then (preloaded) every layer. For the OWNER to call once
  // it has loaded its own tensors from the same checkpoint -- a MOSS
  // model's embedding tables and heads are that trunk, and they load
  // after this model does. Streaming models also re-wire the trunk at
  // the top of every forward.
  void wire_resident();
  // Take ownership of a buffer the OWNER built and reads on every token --
  // a MOSS model's w8 embedding table and text head, which are transforms
  // of the checkpoint and so are not the set's to wire. It is wired with
  // the trunk (ahead of any layer) and lives as long as this model; the
  // reference stays valid for that long. NOT counted in resident_bytes():
  // the owner already books what it built.
  metal_compute::SharedBuffer& adopt_trunk(metal_compute::SharedBuffer b);
  // The backbone weight bytes this model holds NOW: every built layer
  // (all of them, preloaded; the promoted ones, streaming), the two
  // streaming slots and the final norm. K/V is not included.
  std::uint64_t resident_bytes() const;
  // Every routed expert in the cache's pools at the slot of its key, read
  // at load (MoeExpertCache::fill_in_place): a step resolves nothing.
  bool experts_in_place() const { return _x_ident; }
  // A digest of every weight buffer the model holds, one per buffer in a
  // fixed order (each layer's, then the embedding, head and final norm;
  // an empty buffer digests as 0): two loads of one checkpoint must agree
  // entry for entry, and the first that does not names the buffer. A
  // diagnostic -- it reads every byte, ~1 s for 36 GB.
  std::vector<std::uint64_t> weight_digests() const;
  // The speculative verify's scratch, pooled for the model's life once a
  // drafter runs: what it grows to for rounds of at most `rows` rows
  // (every slot at its widest, the long-context attention's partials
  // and `mtp_head`'s rows included) -- for a plan made before the model
  // loads -- and what it holds now. `*conditional`: the share only some
  // rounds take (that attention, a sampled round's rows, the fused
  // in_proj of a uniform or k-quant model).
  static std::size_t verify_scratch_bytes(const Config& c, int rows,
                                          bool mtp_head,
                                          std::size_t* conditional = nullptr);
  // A hyper-connection model's (Qwen3.8-Flash-Next's) run beyond its
  // weights, for a plan made before it loads: one forward's activations
  // at a prefill piece's rows (hc_piece_rows, or the prompt's when
  // shorter), the K/V of `ctx_tokens` (its full layers, the QSA key
  // layers, the MTP head's), and a context's recurrent state in the three
  // ring slots a speculative decode keeps. 0 for any other model.
  static std::size_t hc_run_bytes(const Config& c, std::int64_t ctx_tokens);
  // The most rows a hyper-connection prefill runs a piece: each piece
  // reads every routed expert it picks that the cache lacks, so fewer,
  // wider pieces read less -- 8192 where a forward's activations at that
  // many rows fit a twelfth of the box (its believed RAM), else 4096,
  // else 2048.
  static int hc_piece_rows(const Config& c);
  // One forward's activations at `n` rows (the part of hc_run_bytes that
  // grows with them).
  static std::size_t hc_forward_bytes(const Config& c, std::size_t n);
  // Any model's working memory beside its weights, for the LM stages'
  // plan (lm_run_bytes): a prompt of up to max_seq rows of `kv_tokens`, its
  // embeddings (the muxer's and the copy) and a prefill piece through
  // forward_chunk_ (its buffers, element by element; the whole prompt in
  // one with `one_pass` -- an MTP seed, a DFlash drafter's taps; the
  // matrix-core MLP's gate|up with `matrix_cores`; `plain_mlp`: a dense,
  // mixed or k-quant checkpoint's second MLP buffer), the dequantized-
  // weight scratch, the paged K/V of `kv_tokens` at the capacity the
  // pool's doubling reaches (one layer's old pool beside the new while it
  // copies), `contexts` contexts' recurrent state and the decode scratch.
  // A hyper-connection model's is hc_run_bytes, its other contexts' state
  // beside it. `prompt_rows` > 0: the longest prompt a context prefills,
  // where that is less than the K/V -- several contexts each prefilled
  // on its own (MiniMax-Music3's prompt and its guidance twin); else the
  // prompt is the K/V's tokens up to max_seq. `dense`: the stack's
  // projections are dense as loaded (uses_dense(); before a load,
  // dense_checkpoint()) -- read where they lie, so the dequant scratch is
  // only the band tuner's probe, on matrix cores past kMmaBand rows; a
  // quantized or mixed stack books it at the widest projection it unpacks.
  // `i8`: the stage asked for the int8 prefill GEMMs (i8_prefill; taken
  // on matrix cores only) at `i8_tier` (i8_prefill_tier::Tier; token, the
  // default) -- its I8GemmContext's grow-only scratch at a prefill piece
  // (a hyper-connection model's: hc_i8_bytes).
  static std::size_t run_bytes(const Config& c, std::int64_t kv_tokens,
                               int contexts, bool one_pass, bool plain_mlp,
                               bool matrix_cores,
                               std::int64_t prompt_rows = 0,
                               bool dense = false, bool i8 = false,
                               int i8_tier = 2, int ring_contexts = -1);
  // What a model's int8 prefill holds at `rows` rows, its activations at
  // most `k_act` deep and its widest projection [n_w, k_w]: on the
  // ACCURATE tier its I8GemmContext's (forward_bytes_bound: the codes, the
  // weight a call requantizes, the split tuner's output and its planes);
  // on fast / token the activation codes, the narrow planes, and the
  // weight's layout converted per call (i8_fast_*_) -- no requant, no
  // tuner, no deep-K planes: every projection of the Qwen family meets the
  // token kernels' shape (K % 256, N % 4), so none falls to that route.
  static std::size_t i8_prefill_bytes(int rows, std::size_t k_act,
                                      std::size_t n_w, std::size_t k_w,
                                      int i8_tier);
  // ...a hyper-connection model's, at a prefill piece: the activations at
  // the hyper-connections' S x H, its widest dense projection.
  static std::size_t hc_i8_bytes(const Config& c, int i8_tier = 2);
  // Whether a checkpoint's stack loads DENSE, before it loads: the
  // loader's probe on one layer (`layers_stem` + "0."), its down
  // projection a plain float `.weight` with no affine `.scales` (or a raw
  // MoE's fused experts likewise). Anything else -- GGUF k-quants, NVFP4,
  // int8 / FP8 tensors a loader may decode, a pack -- answers false, which
  // books the dequant scratch. A caller that builds the stack w8 in memory
  // (Config::load_quant_bits) asks for false itself.
  static bool dense_checkpoint(const MetalLlamaWeights& wts,
                               const std::string& layers_stem);
  std::size_t verify_scratch_held() const;

  // Sizes of a raw-source backbone, from the checkpoint alone -- for a
  // stage that has to plan before anything loads. `layer_prefix` is the
  // stem before the layer index ("language_model.layers."); `quant_bits`
  // 8 builds w8, 0 keeps bf16. An affine w8 group-64 pack is sized too
  // (`pack`): its layers stream as they sit, whatever `quant_bits` says.
  // Zeros when the layers are neither raw nor such a pack.
  struct RawSizes {
    int         n_layers = 0;
    std::size_t raw      = 0;   // on-disk bytes of all layers
    std::size_t built    = 0;   // what all layers hold once built
    std::size_t layer    = 0;   // what the WIDEST layer holds built
    std::size_t slot     = 0;   // one streaming slot: sources + products
    bool        pack     = false;   // the layers are already affine w8
    bool        nv       = false;   // the layers are NVFP4, served
  };
  static RawSizes raw_sizes(const MetalLlamaWeights& wts,
                            const std::string& layer_prefix, int n_layers,
                            int quant_bits);
  // [n_layers][channels] abs-max (hidden for qkv/gateup, ffn_inner for down).
  const std::vector<std::vector<float>>& calib_qkv()    const { return _calib_qkv; }
  const std::vector<std::vector<float>>& calib_gateup() const { return _calib_gu; }
  const std::vector<std::vector<float>>& calib_down()   const { return _calib_dn; }

  // ---- Streaming per-layer MoE calibration (calib_stream load) ------------
  // The memory-safe layer-by-layer calibration forward: the MoE counterpart of
  // the calib_begin()/forward_embeddings_hidden() full-model path. The model is
  // loaded with Config::calib_stream so _layers carry no weights; the streaming
  // orchestrator (collect_backbone_calibration_streaming) then, for each layer
  // L: calib_build_layer (load ONLY layer L's weights into _layers[L]),
  // calib_run_layer (run layer L's forward over the held residual stream,
  // advancing it in place + tapping the per-input-channel |activation| incl.
  // PER-EXPERT gate/up + down stats), calib_free_layer (drop _layers[L]). Peak
  // resident stays ~one layer's weights. calib_begin_streaming sizes the
  // accumulators; the per-expert stats are exposed below.
  void calib_begin_streaming();
  bool calib_build_layer(const class MetalLlamaWeights& wts, int L,
                         std::uint64_t* bytes_out, std::string* err);
  // resid[s] is sequence s's [seq_lens[s]*hidden] f16 residual stream, advanced
  // in place by layer L. Reuses _ctx for the (transient, per-seq) KV / GDN
  // conv+ssm state. Taps into the accumulators. Returns false + *err on failure.
  bool calib_run_layer(int L, std::vector<metal_compute::SharedBuffer>& resid,
                       const std::vector<int>& seq_lens, std::string* err);
  void calib_free_layer(int L);
  // [n_layers][n_experts*hidden] per-expert routed gate/up input abs-max and
  // [n_layers][n_experts*moe_inner] per-expert down input abs-max.
  const std::vector<std::vector<float>>& calib_expert_gateup() const {
    return _calib_eg;
  }
  const std::vector<std::vector<float>>& calib_expert_down() const {
    return _calib_ed;
  }

  // OPTIMIZED single-token decode from a pre-computed [hidden] embedding row
  // (the MOSS-TTS summed embedding), in the compute dtype. Reuses the
  // pre-allocated decode scratch + qmv kernels (the encode_decode_step_
  // machinery) instead of forward_embeddings_hidden's prefill GEMM at M=1.
  // Appends one position to cid's paged KV and leaves the final-normed hidden
  // in the returned [hidden] buffer (a pointer to internal scratch, valid
  // until the NEXT decode call on this model). nullptr on failure. rope_pos<0
  // uses the KV slot position.
  // `post_hidden` (optional): appended to the SAME command buffer after the
  // final norm leaves the hidden in the returned buffer, so a caller can fuse
  // its own dispatches (MOSS-TTS' output heads) into the decode -- one
  // commit+wait instead of two. It receives the encoder + the [hidden] buffer.
  const metal_compute::SharedBuffer*
  decode_embedding_hidden(
      ContextId cid, const metal_compute::SharedBuffer& emb, int rope_pos = -1,
      const std::function<void(metal_compute::ComputeEncoder&,
                               const metal_compute::SharedBuffer&)>*
          post_hidden = nullptr);

  // ---- Fused whole-frame decode support (MOSS-TTS-Realtime depth loop) ----
  // The decode-input residual buffer (compute dtype [hidden]). A caller fusing
  // many decode steps into ONE command buffer writes the next step's input
  // here -- e.g. an embed-gather kernel targeting this buffer -- instead of the
  // host copy decode_embedding_hidden does, then calls encode_decode_prewritten,
  // so the whole frame stays on-GPU in a single command buffer. Allocates the
  // decode scratch on first call; empty on failure.
  metal_compute::SharedBuffer& decode_input_buffer();
  // Encode ONE decode step into a caller-owned encoder WITHOUT committing,
  // reading decode_input_buffer() AS-IS (the caller already populated it this
  // step -- host memcpy or a prior GPU dispatch in the same buffer). Appends a
  // KV slot and returns the final-normed hidden (&_d_hn, valid until the next
  // step/commit). The caller owns the command buffer + commit, so multiple
  // steps + custom dispatches (heads, on-GPU sample, embed-gather) fuse into
  // one buffer. nullptr on failure. rope_pos<0 uses the KV slot position.
  const metal_compute::SharedBuffer*
  encode_decode_prewritten(metal_compute::ComputeEncoder& enc, ContextId cid,
                           int rope_pos = -1);
  // Prefill the prompt by looping forward() over the ids (v1 has no
  // batched GEMM path yet); returns the [vocab] logits at the last
  // position. Empty on failure.
  std::vector<float> prefill(ContextId cid,
                             const std::vector<std::int32_t>& ids);
  // Every row's logits ([n * vocab]) of a prefill: teacher forcing and
  // evaluation. Hyper-connection models only for now (empty otherwise).
  // `mtp_logits`, when given and the model carries an MTP head, receives
  // the head's logits for each (row t, token t + 1) pair it primes its KV
  // with ([(n - 1) * vocab]; row t predicts token t + 2).
  std::vector<float> prefill_all_logits(
      ContextId cid, const std::vector<std::int32_t>& ids,
      std::vector<float>* mtp_logits = nullptr);
  std::vector<float> prefill(const std::vector<std::int32_t>& ids) {
    return prefill(_cid, ids);
  }
  std::int32_t forward_argmax(std::int32_t token_id);

  // Greedy fast decode: one command buffer that gathers the input token's
  // embedding in-stream (no separate muxer command buffer + host memcpy),
  // runs the decode step, and computes the argmax on-GPU -- returning a
  // single token id WITHOUT pulling the full [vocab] logits to host or
  // scanning them. Same forward math as forward(); byte-identical argmax
  // (argmax_f16 casts to f32 + tie-breaks by lowest index). For greedy
  // callers that don't need last logits (sampling still uses forward()).
  // Returns INT32_MIN (before touching any state) if the embed/argmax
  // kernels are unavailable, so the caller can fall back; -1 on a genuine
  // (post-append) error.
  std::int32_t decode_step_fast(ContextId cid, std::int32_t token_id,
                                int rope_pos = -1);

  // Pipelined decode (the Qwen counterpart of MetalLlamaModel::
  // decode_pipelined). Generates `n_steps` tokens from `first_token`,
  // appending to `cid` (paged KV for full-attn layers, in-place conv/ssm
  // state for GDN layers). The next-token->embedding feedback stays
  // GPU-resident: a per-step kernel writes the next id (greedy argmax, or
  // temperature+top-p sampling) into a buffer the embed gather reads back,
  // so the token never round-trips to the host. Per-token command buffers
  // are committed without waiting and chained by a GPU event (the event
  // also orders the in-place GDN state updates + reused scratch across
  // buffers). `temperature <= 0` => greedy. Fills `out_ids` (size
  // n_steps). Text decode only (1-D rope at sequential positions);
  // returns false on append failure. Greedy output matches a
  // forward_argmax() loop.
  bool decode_pipelined(ContextId cid, std::int32_t first_token,
                        int n_steps, std::vector<std::int32_t>& out_ids,
                        float temperature = 0.0f, float top_p = 1.0f,
                        std::uint64_t seed = 0);
  bool decode_pipelined(std::int32_t first_token, int n_steps,
                        std::vector<std::int32_t>& out_ids,
                        float temperature = 0.0f, float top_p = 1.0f,
                        std::uint64_t seed = 0) {
    return decode_pipelined(_cid, first_token, n_steps, out_ids,
                            temperature, top_p, seed);
  }

  // ---- Per-token streaming pipelined decode -------------------------
  // The streaming counterpart of decode_pipelined: instead of generating
  // a fixed N tokens behind a single wait, it exposes the GPU-resident
  // chain one token at a time so the caller can stream / stop-check /
  // abort, while still overlapping the host's per-token work with the
  // GPU's next forward. See ModelExec::pdecode_* for the contract.
  // Keyed by ContextId so concurrent contexts on a shared model don't
  // collide. begin returns false if the embed/argmax/sample kernels are
  // unavailable.
  bool pdecode_begin(ContextId cid, std::int32_t first_token,
                     std::span<const std::int32_t> prompt,
                     const GpuSamplerParams& sp, int max_tokens,
                     int rope_first = -1);
  bool pdecode_commit(ContextId cid);
  std::int32_t pdecode_next(ContextId cid);
  void pdecode_end(ContextId cid);

  // One synchronous batched decode step over the N active branches `cids`:
  // append in_tokens[i] to branch i's K/V at its own position, run a SINGLE
  // forward (projection / MLP / lm_head matmuls batched across all N; RoPE +
  // attention + GDN state per branch), and fill `out_logits` with the N rows
  // of [vocab] f32 logits (row-major, size N*vocab). Branches need NOT share
  // a seq_len. `rope_pos` overrides the RoPE position per branch (post-image
  // mROPE); pass an EMPTY span for plain text decode (rope == KV slot). The
  // caller samples each row and feeds the chosen token back as the next
  // step's in_token, dropping a branch from `cids` once it stops. Returns
  // false if the batched kernels are unavailable or an append fails.
  bool decode_batched_step(std::span<const ContextId>      cids,
                           std::span<const std::int32_t>   in_tokens,
                           std::span<const std::int32_t>   rope_pos,
                           std::vector<float>&             out_logits);

  // The batched counterpart of decode_embedding_hidden: each of the N
  // contexts `cids` appends ONE position whose input row is row i of
  // `emb` ([N, hidden], compute dtype), in one forward that reads every
  // projection once for all N, and the N FINAL-NORMED hiddens come back
  // in the returned [N, hidden] buffer (internal scratch, valid until the
  // next batched call). No lm_head runs: the caller owns its heads, and
  // `post_hidden` is appended to the same command buffer for them. Plain
  // sequential RoPE (the KV slot position). Quantized stacks only (a
  // dense one has no batched projections); nullptr otherwise or on
  // failure.
  const metal_compute::SharedBuffer* decode_batched_embedding_hidden(
      std::span<const ContextId> cids, const metal_compute::SharedBuffer& emb,
      const std::function<void(metal_compute::ComputeEncoder&,
                               const metal_compute::SharedBuffer&)>*
          post_hidden = nullptr);

  // Self-contained greedy batched decode (synchronous), built on
  // decode_batched_step: generate `n_steps` argmax tokens for each branch.
  // out[b] = the per-step argmax ids. Verified token-exact vs serial
  // decode_step_fast, including branches at DIFFERENT seq_lens.
  std::vector<std::vector<std::int32_t>> decode_batched_argmax(
      std::span<const ContextId> cids,
      std::span<const std::int32_t> first_tokens, int n_steps);

  // ---- Batched pipelined decode (bdecode_*) --------------------------
  // The N-branch counterpart of pdecode_*: the per-branch sampled tokens
  // stay GPU-resident -- a per-step kernel writes each branch's next id
  // into gen_ids, which the NEXT step's batched embed gathers, so logits
  // never round-trip to the host. Per-token command buffers are committed
  // without waiting and chained by a GPU event so the host's per-token
  // stop-check overlaps the GPU's next forward, AND the per-branch GPU
  // sampler replaces the [N, vocab] host pull. Constant-N: all branches
  // are carried until the caller ends the session; a branch that has
  // stopped on the host is simply not collected (its matmuls cost nothing
  // extra -- the weight read is amortised across N regardless). Greedy
  // (sp.greedy) is token-exact vs decode_batched_argmax. `cids` are this
  // model's contexts; `rope_pos[i] >= 0` overrides branch i's RoPE anchor
  // (post-image mROPE), empty span / <0 => sequential text decode.
  bool bdecode_begin(std::span<const ContextId> cids,
                     std::span<const std::int32_t> first_tokens,
                     const GpuSamplerParams& sp, int max_tokens,
                     std::span<const std::int32_t> rope_pos = {});
  bool bdecode_commit();
  bool bdecode_next(std::vector<std::int32_t>& out_tokens);
  void bdecode_end();

  const Config& config() const { return _cfg; }

  // The QSA selects a few rows ran in two phases (tests).
  long qsa_two_phase_selects() const { return _qsa_two; }
  // ---- MTP speculative decode (Multi-Token Prediction) ----------------
  // Whether a bundled MTP head (mtp.safetensors: one full-attn decoder layer
  // + the eh-fusion `fc` and pre-norms) was loaded AND this model's layout
  // can run it. Drives the spec-decode fast path; false => callers use the
  // plain serial decode. mtp_decode verifies on the de-fused mixed-affine,
  // k-quant and dense layouts only: a UNIFORM affine model (mlx-community's
  // plain 4-bit) with a head beside it -- one lent from its OptiQ pack --
  // loads the head, but mtp_decode refuses it, and reporting it usable sent
  // text-chat down a path that emitted nothing past the first token.
  bool has_mtp() const noexcept
  {
    return (_mtp.ok && (_mixed || _kquant || _dense)) || _hc_mtp != nullptr;
  }

  // Speculative greedy decode with the MTP head as the drafter and THIS model
  // as the verifier. Generates up to `n_steps` tokens from `first_token`
  // (whose prefill must have just run on `cid`, leaving the last hidden in
  // _mtp_h), appending accepted tokens to `cid`. Each round the MTP head
  // drafts `draft_len` tokens, the main model verifies all of them in a chain
  // of forwards, the longest greedy-matching prefix is accepted, and the
  // rejected speculative tail is rolled back (paged KV via kv_rollback + GDN
  // recurrent ring via gdn_ring_rollback -- the depth>1 pdecode machinery).
  // GREEDY output is token-exact vs a forward_argmax loop (verification makes
  // the drafter's quality affect only speed, never the tokens). Fills
  // `out_ids` (<= n_steps). `accepted_out` (optional) returns the total
  // drafted-token acceptances for an acceptance-rate report. Returns false if
  // the MTP head / decode scratch is unavailable.
  // draft_len: 1 = depth-1 (default, fastest here -- 1.14x; the MTP head runs
  // ONCE in the fused verify), >=2 = depth-2 (chains a 2nd MTP application; more
  // tokens/round but net SLOWER on this model -- a 2nd full-vocab lm_head/round
  // outweighs the gain).
  // `ctl` adds optional streaming (on_round), early stop (is_stop), and the
  // post-multimodal rope anchor (rope_first); the defaults preserve the
  // generate-to-budget, sequential-rope behavior. `out_ids` excludes any stop
  // token (its KV is rolled back so the context ends at the last kept token).
  bool mtp_decode(ContextId cid, std::int32_t first_token, int n_steps,
                  std::vector<std::int32_t>& out_ids, int draft_len = 1,
                  long* accepted_out = nullptr, long* rounds_out = nullptr,
                  const MtpDecodeCtl& ctl = {});

  // Teacher-forced MTP depth-1 draft accuracy on a FIXED token sequence (a
  // diagnostic to size MTP draft quality vs a reference WITHOUT the free-run
  // stream-divergence confound). `cont` is walked verbatim through the base
  // model on `cid` (already prefilled with the prefix); at each position i the
  // MTP head is conditioned on the TRUE next token cont[i+1] and its draft is
  // checked against cont[i+2]. `chunk` is the per-verify width (2 mirrors the
  // depth-1 decode's MTP attention window). Prints + returns the hit/total.
  bool mtp_teacher_force(ContextId cid, const std::vector<std::int32_t>& cont,
                         int chunk, long* d1_hits, long* d1_total);

  // ---- DFlash block-drafter speculative decode --------------------------
  // A DFlash / DFlash 2 drafter (shared/dflash-drafter.h) borrows this
  // model's embedding and lm_head and conditions on the residual stream at
  // its target_layer_ids. Once attached, every TEXT prefill taps those
  // layers and feeds the drafter's context cache, and dflash_decode()
  // drafts a block per round, verifies it in one forward, and keeps the
  // longest prefix the verifier agrees with. Runs on every layout this
  // model loads (uniform affine, mixed, k-quant, dense) -- unlike MTP it
  // does not ask for the de-fused layout. Detach with nullptr.
  bool attach_dflash(std::unique_ptr<MetalDFlashDrafter> drafter,
                     std::string* err = nullptr);
  bool has_dflash() const noexcept { return _dflash != nullptr; }
  // Conversations the DFlash drafter keeps a cache for beside the one
  // it follows (MetalDFlashDrafter::select_context), and the bytes of
  // one such cache (0: no drafter).
  void set_dflash_contexts(int n);
  // `cid`'s speculative shadow slots given back (ContextManager::
  // gdn_ring_free).
  void trim_context(ContextId cid);
  std::size_t dflash_context_bytes() const;
  // The split-K verify / batched-decode GEMV tiles (see _ks_verify), on
  // or off for this model -- e.g. a test pinning the row-identical
  // ladder to prove the speculative loop exact against serial decode.
  // A no-op where the tiles did not load (8-bit, k-quant).
  // Decode's GEMVs follow the verify's: on the one-row split-K tile while
  // the verify runs split-K, so a speculative decode and the plain one
  // compute every row alike (see _decode_ks).
  void set_qmv_ksplit(bool verify, bool batched) noexcept
  {
    _ks_verify = verify && _ks_loaded;
    _ks_batched = batched && _ks_loaded;
    _decode_ks = _ks_verify && _ks1_ok;
  }
  // Split-K GEMV dispatches encoded so far: a test's proof the tier ran.
  std::uint64_t qmv_ksplit_dispatches() const noexcept
  {
    return _ks_dispatches;
  }
  // Test hook: a hash of each logits row the greedy decode step
  // (decode_step_fast) and the speculative verify compute, by context and
  // position. A verify's later row at a position replaces its earlier
  // one, so a speculative decode leaves the rows it committed (all but
  // its last round's rejected tail): the plain decode's byte for byte, or
  // a near-tie somewhere can turn. Off until set; setting it clears them.
  void set_row_hashes(bool on);
  std::uint64_t row_hash(ContextId cid, int pos) const;   // 0: none
  const MetalDFlashDrafter* dflash() const noexcept { return _dflash.get(); }
  // The attached drafter and this model's embedding + head as the drafter
  // sees them -- for a test that drives ingest / draft by hand. Null when
  // nothing is attached.
  MetalDFlashDrafter* dflash_mut() noexcept { return _dflash.get(); }
  DFlashTarget* dflash_target() noexcept;

  // Counters of one speculative decode.
  struct SpecStats {
    long   rounds   = 0;    // verify forwards
    long   drafted  = 0;    // draft tokens offered to the verifier
    long   accepted = 0;    // of those, kept
    double gpu_ms   = 0.0;  // wall time of the round command buffers
  };

  // Speculative decode with the DFlash drafter: the dflash counterpart of
  // mtp_decode, same contract (first_token not yet appended; out_ids
  // includes it and excludes a stop token; greedy is token-exact vs a
  // greedy loop, a sampler vs decode_pipelined with the same seed and
  // prime, penalties included). `block` overrides the drafter's trained
  // block size (2 .. its block_size; 0 = trained). False when no drafter
  // is attached or a round failed before anything was kept.
  bool dflash_decode(ContextId cid, std::int32_t first_token, int n_steps,
                     std::vector<std::int32_t>& out_ids,
                     const MtpDecodeCtl& ctl = {}, int block = 0,
                     SpecStats* stats = nullptr);

  // SPECULATIVE ROUNDS OF SEVERAL CONTEXTS (a hyper-connection model with
  // a DFlash drafter; spec-batch-ext.h): every context's block drafted in
  // one command buffer (hc_draft_many), every context's anchor + drafts
  // verified in ONE forward, a segment each, each row a decode row
  // (hc_verify_many: the verifier's argmax at every row, or every row's
  // logits), then each context's agreeing prefix kept -- the rest rolled
  // back, its linear layers' state replayed to the kept rows, the kept
  // rows' taps to the drafter (hc_commit_many, one buffer for all).
  struct HcDraftReq {
    ContextId cid;
    std::int32_t anchor = -1;
    int L = 0;                          // the anchor + L - 1 drafts
    std::vector<std::int32_t>* drafts = nullptr;
  };
  bool hc_draft_many(std::span<const HcDraftReq> reqs);
  // Where the last hc_draft_many left request i's candidates (DFlash 2):
  // the drafter's candidate row of its first draft position, or -1 where
  // a later request's draft overwrote them (a forward each).
  // The decode set's partials a forward keeps (hc_run_bytes books them):
  // rows at kMaxSplit splits -- a decode row and a verify's 8; a batched
  // forward's rows go in runs that fit (DecodeGqaAttnSet::dispatch_many).
  static constexpr int kSetRows = 9;
  int hc_draft_cand_row(std::size_t i) const {
    return i < _hcd_cand.size() ? _hcd_cand[i] : -1;
  }
  // DRAFT TREES: `parents` (empty: every segment a chain) gives each row's
  // parent within its segment (a segment's first row, its anchor, -1; a
  // parent before its row) -- each row verified as the DECODE row at its
  // depth: its position, its linear layers' state, conv windows and
  // n-gram history, its keys (and QSA's pooled keys) its path's. A tree's
  // segment is at most 8 rows. Commit one with hc_commit_paths.
  bool hc_verify_many(std::span<const ContextId> cids,
                      std::span<const int> seg_rows,
                      std::span<const std::int32_t> ids,
                      std::vector<std::int32_t>* picks,
                      std::vector<float>* logits,
                      std::span<const int> parents = {});
  // Whether this model can verify trees (their kernels loaded).
  bool hc_tree_ready() const;
  // paths[i]: segment i's kept rows in order (its anchor, row 0, first;
  // each the one before's child): their K/V, QSA keys, verify caches and
  // taps moved into the rows from the segment's first on, the rest given
  // back -- then as hc_commit_many with keep = the path's length.
  bool hc_commit_paths(std::span<const std::vector<int>> paths,
                       bool defer = false);
  // keep[i]: segment i's rows kept (0 .. its rows; 0 gives them all back).
  // `defer`: the replays and the drafter's reads of the kept rows are
  // encoded at the head of the next hc_draft_many's buffer (one
  // submission a round less); anything else first calls hc_settle().
  bool hc_commit_many(std::span<const int> keep, bool defer = false);
  bool hc_settle();
  bool hc_round_pending() const noexcept { return !_hcr.cids.empty(); }
  bool hc_settle_pending() const noexcept { return _hcr.settling; }
  // THE DRAFTS A CONTEXT A ROUND, shared out of the verify's rows by what
  // each context's drafts are worth: a draft at position k is kept only
  // when the k before it are, with the chance each context's record says
  // (its kept share by position, decayed; a prior until it has one). A
  // row goes where that chance is highest, while it is at least
  // `min_reach` -- a poorly drafted conversation verifies little, a well
  // drafted one much.
  struct HcDraftShare {
    static constexpr int kPos = 16;
    struct Rec { double reached[kPos] = {}, kept[kPos] = {}; };
    std::unordered_map<std::uint32_t, Rec> rec;
    double prior = 0.6;
    double chance(std::uint32_t key, int k) const;   // draft k kept, given k-1
    // nd[i]: drafts for context i (at most maxd[i]) within `rows`
    // (each context's anchor counted).
    void plan(std::span<const ContextId> cids, std::span<const int> maxd,
              int rows, double min_reach, std::vector<int>& nd) const;
    void note(ContextId cid, int drafted, int kept);
    void forget(ContextId cid) { rec.erase(cid.v); }
  };
  // The most rows a batched forward takes (each a decode row).
  static constexpr int kHcBatchRows = 32;

  // Toggle the shared-prefix batched decode attention at runtime (default set
  // at load from VPIPE_QWEN_SHARED_ATTN + kernel availability). For A/B tests
  // and benchmarks that compare the shared-prefix path against per-branch.
  void set_shared_attn(bool on) noexcept { _shared_attn = on; }
  // Leviathan-Chen rejection sampling (with residual correction) for the MTP
  // verify, instead of the default deterministic-seed exact-match acceptance.
  // Opt-in: it raises SAMPLING (temp>0) acceptance but is NOT token-exact vs
  // the serial sampler. Depth-1 + pure-temperature only (else falls back).
  void set_leviathan(bool on) noexcept { _leviathan = on; }
  bool leviathan() const noexcept { return _leviathan; }
  // Run the L-C nucleus + accept/residual on the GPU (lc_sample / lc_accept)
  // instead of the host CPU grind. Opt-in (also VPIPE_MTP_GPU_LC); no-op unless
  // leviathan() is on.
  void set_lc_gpu(bool on) noexcept { _lc_gpu = on; }
  bool lc_gpu() const noexcept { return _lc_gpu; }
  bool shared_attn() const noexcept { return _shared_attn; }
  // MTP prefix seed (decode- vs prefill-throughput tradeoff): when on,
  // prefill() captures the per-position post-norm hiddens + ids so mtp_decode
  // can seed the drafter's KV with the prompt (higher draft acceptance, small
  // extra prefill cost). DEFAULT OFF -- a stage opts in (text-chat) or leaves
  // it off (realtime-vqa). VPIPE_MTP_NO_SEED hard-disables regardless.
  void set_mtp_prefix_seed(bool on) noexcept { _mtp_seed_enabled = on; }
  // Told after each piece of a prefill read in pieces (prefill-
  // progress.h): the tokens read so far of the call's. Empty: none.
  void set_prefill_progress(std::function<void(int, int)> fn)
  {
    _prefill_progress = std::move(fn);
  }
  bool mtp_prefix_seed() const noexcept { return _mtp_seed_enabled; }

  // M5 matrix-core fast-path engagement -- for perf-GUARD tests, NOT timing.
  // A silent fallback off these paths (a broken kernel load, or a gate
  // condition an M4-side change accidentally widened) is ~2-2.5x slower at
  // prefill/decode but stays TOKEN-EXACT, so token-exact tests can't catch it,
  // and a perf-floor test would flake on the M5's thermal throttling (cold
  // ~1240 tok/s prefill drops to ~520 hot). These let a guard assert the fast
  // path is SELECTED, independent of timing:
  //   uses_matrix_cores -- matmul2d prefill GEMM + dequant (_use_mma; M5 only,
  //                        4-bit weights). Off => steel quantized GEMM.
  //   mma_flash_attn    -- head_dim-256 matmul2d flash prefill attention.
  //   gqa_flash_decode  -- GQA flash-decode kernel (each kv-head read once for
  //                        all G query heads; default on for full-attn models).
  bool uses_matrix_cores() const noexcept { return _use_mma; }
  // MoE prefill on the matrix cores, for the same kind of guard: the routed
  // experts' grouped GEMMs dispatched on their NAX twins, and the shared
  // expert's on dequant + matmul2d, since load (each counts its GEMMs).
  std::uint64_t moe_nax_gemms() const noexcept { return _moe_nax_gemms; }
  std::uint64_t moe_shared_mma_gemms() const noexcept
  { return _moe_shared_mma_gemms; }
  // ...and over 64-row work items (two sorted tiles of one expert), the
  // hyper-connection blocks a prefill fused on the matrix units (hc_pre's
  // three launches), and the QSA prefill attention on two simdgroups a row.
  std::uint64_t moe_nax64_gemms() const noexcept { return _moe_nax64_gemms; }
  std::uint64_t hc_fused_blocks() const noexcept { return _hc_fused_blocks; }
  std::uint64_t qsa_nax2_layers() const noexcept { return _qsa_nax2_layers; }
  // The prefill-attention kernel set: the member serving an n-row fresh
  // prompt ("legacy" when the set does not serve it -- a 128-wide head
  // under 1536 rows or before its first such prefill, or a head dim it has
  // no members for), and whether a named member ("nax" on the M5) is
  // loaded at all.
  const char* prefill_attention_kernel(int n) const;
  bool prefill_attention_has(std::string_view member) const
  { return _prefill_set.has(member); }
  bool mma_flash_attn() const noexcept { return _fn_sdpa_mma.valid(); }
  bool gqa_flash_decode() const noexcept { return _gqa_vec; }
  // Dynamic-int8 accelerated PREFILL GEMMs (see shared/i8-gemm.h): LOSSY
  // (int8 quantization, ~1e-2 per GEMM -- NOT token-exact), strictly
  // opt-in. Decode is untouched (M=1 never qualifies). VPIPE_I8_GEMM
  // overrides. Wired from the stage config via the exec.
  void set_i8_gemm(bool on);
  // Which int8 it runs (i8_prefill_tier::Tier: accurate, fast, token,
  // token_plain): the fast and token layouts converted from each weight
  // at its call (i8_fast_*_). VPIPE_I8_TIER / VPIPE_I8_TOKEN_ROT override.
  void set_i8_tier(int tier);
  int i8_tier() const noexcept { return _i8_tier; }
  bool i8_gemm_enabled() const noexcept { return _i8 != nullptr; }
  // GEMMs the int8 tier actually took since load -- engagement, which an
  // enabled tier does not imply: it declines every shape under its M / K
  // floors (1024 rows; a decode step is one).
  std::uint64_t i8_gemm_count() const noexcept { return _i8_count; }
  // Projections a decode's or a verify's few rows ran on the matrix units
  // (hc_nax_rows_) since load.
  std::uint64_t nax_rows_count() const noexcept { return _nax_rows_count; }
  // Mixed-precision affine (OptiQ) de-fused per-tensor path engaged (some
  // 4-bit, some 8-bit linears). For the token-exact OptiQ guard test.
  bool uses_mixed_precision() const noexcept { return _mixed; }
  // Native k-quant (GGUF) path engaged (per-tensor q4_K/q5_K/q6_K blocks).
  bool uses_kquant() const noexcept { return _kquant; }
  // Unquantized (dense f16/bf16) linears: no affine GEMV tiers apply.
  bool uses_dense() const noexcept { return _dense; }

private:
  MetalQwenModel() = default;

  // Allocate the reused decode scratch buffers (lazy, first decode).
  bool ensure_decode_scratch_();

  // Lazily allocate the two-stage-argmax + histogram-sampler scratch (mirrors
  // MetalGemmaModel::ensure_scratch_'s _d_argmax_part/_d_smp_*). Allocated ONCE
  // and reused across every decode path (single-stream, pdecode, batched,
  // MTP/verify): the serial command encoder serialises the WAR hazard on the
  // shared scratch, so no per-branch copy is needed. Independent of
  // ensure_decode_scratch_/ensure_bscratch_ so the MTP heads (which use their
  // own vlogits) get it too.
  bool ensure_sampler_scratch_();

  // Two-stage parallel argmax (argmax_partial -> argmax_combine) over
  // logits[logits_off .. +vocab], lowest-index tie-break, writing the id to
  // out[out_off]. Falls back to the single-tg _fn_argmax (VPIPE_QWEN_ARGMAX1=1
  // or missing kernels/scratch). Token/bit-exact vs the single-tg path.
  void encode_argmax_(metal_compute::ComputeEncoder& enc,
                      const metal_compute::SharedBuffer& logits,
                      std::size_t logits_off,
                      const metal_compute::SharedBuffer& out,
                      std::size_t out_off, int vocab);

  // Histogram multi-tg sampler core (sample_*_f16) over logits[logits_off ..],
  // writing the chosen id to out[out_off] and updating seen[seen_off..].
  // Deterministic (integer-atomic histogram). Falls back to the single-tg
  // _fn_sample (VPIPE_QWEN_SAMPLE1=1 or missing kernels/scratch).
  void encode_sample_core_(metal_compute::ComputeEncoder& enc,
                           const metal_compute::SharedBuffer& logits,
                           std::size_t logits_off,
                           const metal_compute::SharedBuffer& out,
                           std::size_t out_off,
                           const metal_compute::SharedBuffer& sample_ws,
                           std::size_t ws_off,
                           const metal_compute::SharedBuffer& seen,
                           std::size_t seen_off, const GpuSamplerParams& sp,
                           std::uint32_t step_seed, int vocab);

  // Encode one decode token's layer stack + final norm + lm_head into
  // `enc`, reading the residual stream `_d_x` (the caller fills it with
  // the token embedding -- host memcpy in forward(), in-stream gather in
  // decode_pipelined()) and writing `_d_logits`. `pgtab`@`pgtab_off` is
  // the page table for the full-attn layers (a per-step slice in the
  // pipelined path, _pgtab in forward()).
  // return_hidden (MOSS-TTS): stop after the final norm leaves the normed
  // hidden in _d_hn; skip the lm_head (backbone_only models have no lm_head).
  void encode_decode_step_(
      metal_compute::ComputeEncoder& enc, ContextId cid, int pos, int rpos,
      std::size_t page_off, int n_pages,
      const ContextManager::AppendSlot& slot,
      const metal_compute::SharedBuffer& pgtab, std::size_t pgtab_off,
      bool return_hidden = false,
      metal_compute::CommandStream* stream = nullptr);
  // ...its layers (encode_decode_step_ is the handshake's run around it).
  void encode_decode_step_body_(
      metal_compute::ComputeEncoder& enc, ContextId cid, int pos, int rpos,
      std::size_t page_off, int n_pages,
      const ContextManager::AppendSlot& slot,
      const metal_compute::SharedBuffer& pgtab, std::size_t pgtab_off,
      bool return_hidden, metal_compute::CommandStream* stream);

  // Encode the next-token pick (greedy argmax or full GPU sampler) into
  // `enc`: reads `logits`, writes the chosen id to out_id[out_off], and
  // (sampled path) updates `seen`. Shared by decode_pipelined and the
  // per-token pdecode_* path.
  void encode_sample_(metal_compute::ComputeEncoder& enc,
                      const metal_compute::SharedBuffer& logits,
                      const metal_compute::SharedBuffer& out_id,
                      std::size_t out_off, const GpuSamplerParams& sp,
                      std::uint32_t step_seed,
                      const metal_compute::SharedBuffer& sample_ws,
                      const metal_compute::SharedBuffer& seen);

  // Per-context streaming-pipeline decode state (pdecode_*).
  // Run-ahead pipeline (mirrors MetalGemmaModel::PDecode): up to `depth`
  // command buffers in flight so the CPU encodes token N+1 while the GPU
  // runs token N. depth=1 (the DEFAULT) reproduces the original single-in-
  // flight behavior exactly. depth>1 run-ahead commits a token's KV (paged)
  // before the host has seen it -> pdecode_end rolls back the speculative tail
  // via ContextManager::kv_rollback PLUS the GDN recurrent (ssm/conv) ring
  // (gdn_ring_rollback + gdn_ring_end). depth>1 is correct + rollback-safe and
  // pdecode_supports_runahead() is true, but measured ~0 win for Qwen3.5-4B
  // (the encode bubble is tiny vs the GPU step), so it stays OPT-IN via
  // VPIPE_QWEN_PDECODE_DEPTH (kept for lower variance + the MTP foundation).
  struct PDecode {
    metal_compute::SharedBuffer gen_ids;     // [cap] int32 GPU chain
    metal_compute::SharedBuffer seen;        // [vocab] uint8 (sampled)
    metal_compute::SharedBuffer sample_ws;   // [vocab] f16 (sampled)
    metal_compute::SharedBuffer pgt;         // [max_pages*3] int32 slice
    metal_compute::CommandStream stream;
    metal_compute::Event ev;
    struct InFlight {
      metal_compute::CommandStream::Fence fence;
      int idx = -1;                          // gen_ids slot it writes
    };
    std::deque<InFlight> ring;               // FIFO of in-flight steps
    GpuSamplerParams sp;
    ContextId cid;
    int           rope_base  = -1;  // mROPE pos of first decode token
    int           kv_base    = 0;   // KV seq_len at begin (rope anchor)
    int           cap        = 0;   // gen_ids slot capacity
    int           produced   = 0;   // gen_ids[0..produced-1] finalised
    int           committed  = 0;   // next out_idx to assign
    int           depth      = 1;   // run-ahead pipeline depth
    std::uint64_t gpu_step   = 0;   // event signal counter
  };
  std::unordered_map<std::uint32_t, PDecode> _pdec;

  // Shared batched forward over a pre-filled [n, hidden] residual stream
  // x. When mrope_cos/mrope_sin are non-null the full-attn layers use
  // table-driven mROPE; otherwise scalar partial-RoPE at the KV offset.
  // verify_all (MTP batched verify): instead of the last-position logits,
  // compute the greedy argmax at EVERY position (the per-position next-token
  // predictions, into *preds_out, size n) and run the final-layer MLP for all
  // rows (no last-position prune). The pre-final-norm hidden of every position
  // is left in `x` (the residual stream) for the caller to read. The returned
  // vector is empty in verify mode (the per-position logits aren't pulled).
  // return_hidden (MOSS-TTS): skip lm_head; final-norm the last position
  // into *hidden_out (a moved-out [n*hidden] f16 SharedBuffer, last row at
  // [0:hidden]) and return empty. Mutually exclusive with verify_all.
  // allhidden_out (MTP prefix seed): in the normal prefill path (no verify_all,
  // no return_hidden), ALSO final-norm ALL n positions into a moved-out [n,H]
  // f16 SharedBuffer -- the per-position post-norm hiddens the MTP drafter
  // conditions on. The normal logit return is unaffected. Only the mixed /
  // k-quant paths (the MTP-capable ones) compute the full last-layer residual
  // for every position, so the capture is valid exactly where an MTP head can
  // consume it.
  // tap_layers / taps_out (Krea-2 text encoder): snapshot the un-normed
  // residual stream after each 0-indexed layer L listed in *tap_layers into
  // *taps_out at slot offset j*n*H (j = index into tap_layers) -- the
  // per-layer hidden states a downstream consumer conditions on (matches HF
  // output_hidden_states[L+1]). *taps_out must be a [tap_layers->size()*n*H]
  // compute-dtype buffer. No effect when either is null. `tap_row0` > 0
  // taps only rows [tap_row0, n) -- the DFlash drafter's window of a long
  // prefill -- and *taps_out is then [size][n - tap_row0][H].
  // A prefill IN WINDOWS (forward_embeddings_taps_batch): one call runs
  // the layers [begin, end) of one sequence, the next continues where it
  // stopped -- the residual stream is the caller's `x`, updated in place.
  // The first window reserves the sequence's KV slots and records them
  // here; later windows reuse them. The CALLER holds streamed layers
  // resident across a window.
  struct PrefillChunk {
    std::size_t page_off;
    int slot;
    int src_off;
    int cnt;
  };
  struct PrefillWindow {
    int begin = 0;
    int end = 0;
    bool reserved = false;
    std::vector<PrefillChunk> chunks;
    int q_offset = 0;
  };

  // A long plain prefill in balanced pieces of at most prefill_piece_()
  // rows, each run against the K/V the pieces before it wrote -- the
  // mid-context path a second chat turn takes. Bounds the transient
  // activations (Ministral-3's MLP alone is ~96 KB a row) by the piece,
  // not the prompt. The last piece's logits.
  std::vector<float> forward_pieces_(ContextId cid,
                                     const metal_compute::SharedBuffer& x,
                                     int n);
  static int prefill_piece_();
  // A hyper-connection prefill of n rows: its pieces' rows (balanced, at
  // most hc_piece_rows).
  int hc_piece_(int n) const;
  // Whether the prefill-attention set serves an n-row chunk: every 256-
  // wide one; a 128-wide one from 1536 rows on 64-aligned pages, tuned by
  // tune_prefill_set_ at the first such chunk rather than at load.
  bool prefill_set_serves_(int n) const;
  void tune_prefill_set_(int n);
  std::vector<float> forward_chunk_(
      ContextId cid, const metal_compute::SharedBuffer& x, int n,
      const metal_compute::SharedBuffer* mrope_cos,
      const metal_compute::SharedBuffer* mrope_sin,
      bool verify_all = false, std::vector<std::int32_t>* preds_out = nullptr,
      bool return_hidden = false,
      metal_compute::SharedBuffer* hidden_out = nullptr,
      metal_compute::SharedBuffer* allhidden_out = nullptr,
      const std::vector<int>* tap_layers = nullptr,
      metal_compute::SharedBuffer* taps_out = nullptr,
      int key_valid_len = 0, int stop_after_layer = -1,
      const DeepstackInject* deepstack = nullptr,
      PrefillWindow* win = nullptr, int tap_row0 = 0);


  // ---- Batched (N-branch parallel) decode --------------------------
  // VQA fanout: N branched contexts that share a prefix each decode one
  // token per step IN LOCKSTEP (all at the same seq_len). The weight-bound
  // matmuls (q/k/v/o proj, MLP, lm_head) run ONCE over the [N, hidden]
  // stack (steel GEMM M=N), amortising the DRAM-bound weight reads across
  // all N branches; only the per-branch parts (KV write + paged SDPA on
  // full-attn layers, conv1d + ssm recurrence on GDN layers) loop over N.
  // Reused [N]-wide scratch + per-branch page tables, sized for the batch.
  struct BScratch {
    int n = 0;                                   // batch size it was sized for
    metal_compute::SharedBuffer x, hn, qfull, q3, gate3, kbuf, vbuf, at, ao,
        mixqkv, zbuf, abuf, bbuf, convout, gbuf, betabuf, ygdn, normout, sg,
        upb,   // mixed-precision MLP: de-fused up_proj (gate -> sg, up -> upb)
        logits;
    // MoE batched scratch (N branches; npair = N*top_k). Mirrors the prefill
    // MoE temps. Allocated only when _cfg.is_moe().
    metal_compute::SharedBuffer moe_logits, moe_eid, moe_w, moe_act, moe_part,
        moe_out, moe_ssg, moe_sout, moe_gate;
    metal_compute::SharedBuffer pgt;             // [N * max_pages * 3] int32
    metal_compute::SharedBuffer tok_in;          // [N] int32 (embed gather in)
    metal_compute::SharedBuffer argmax_id;       // [N] int32 (greedy out)
    // Shared-prefix attention partials (phase A -> phase B), f32:
    //   shacc [N, Hq, D] un-normalized O, shm/shl [N, Hq] online-softmax m/l.
    metal_compute::SharedBuffer shacc, shm, shl;
  };
  bool ensure_bscratch_(BScratch& bs, int n);
  BScratch _bdec;   // cached batched-decode scratch (reused across steps)

  struct Layer;     // defined below; fwd-declared for encode_moe_mlp_ (ref arg)
  // One hyper-connection gated residual (Qwen4ExpTextGatedResidual): its
  // grouped norm (f32, 1 + w, [hc*H]), the input mixer's down projection
  // ([lowrank, hc*H]) and up projection ([hc*H, lowrank]), and the
  // injection weights ([hc, hc*H]; empty on the final mixer), all w8g64.
  struct HcBlock {
    metal_compute::SharedBuffer norm;
    // down, and with `inject` the injection's S rows after its R: one
    // [R + S, S*H] projection (one GEMV a decode step, one GEMM a prefill).
    metal_compute::SharedBuffer dw, ds, db;
    metal_compute::SharedBuffer uw, us, ub;
    bool inject = false;
  };

  // Size-based quantized-matmul entrance: y[M,Nout] = x[M,K] @ dequant(w)^T,
  // picking the kernel by the row count M (what MLX's quantized_matmul does
  // internally; the raw metal path needs it explicit). M==1 -> qmv (matvec);
  // 2 <= M <= kQmvBatchMaxRows -> batched GEMV (qmv bandwidth, weights read
  // once across the rows, MAXM=2 + grid.z tiling); larger M -> steel GEMM.
  // 8-bit weights have no batched-GEMV -> qmv (M==1) / steel. This is THE
  // place the batched decode adapts to the (shrinking) active branch count.
  static constexpr int kQmvBatchMaxRows = 8;
  // The verify's long-context attention, all its rows in one dispatch,
  // takes up to this many key splits (its partials are pooled at it).
  static constexpr int kVerifyRowsAttnSplits = DecodeGqaAttnSet::kMaxSplit;
  // MoE grouped-GEMM GEMV->steel crossover, by ROUTING DENSITY: the steel
  // tier's 32-row tiles from kMoeSteelDensity routed rows an expert on
  // average (moe_steel_). MEASURED on the M4 Pro, Qwen3.6-35B-A3B (256
  // experts, top-8), prefill tok/s GEMV / steel: 96 tokens 476 / 454, 128
  // 502 / 522, 256 544 / 677, 512 562 / 802, 768 558 / 841 -- below ~4
  // rows an expert a tile is mostly padding. (MLX takes its sorted
  // gather_qmm at the same density.) The same rule with the expert cache:
  // a cached model must take the resident one's tiers to stay bit-
  // identical to it. Its price in bf16 is the staged weights' rounding --
  // on Qwen3.8-Flash-Next's image turns 0.2138 -> 0.2268 and 0.1060 ->
  // 0.1114 from fp32 (its reference's own bf16 0.2869 / 0.1105).
  // VPIPE_QWEN_MOE_STEEL_MIN=<rows> pins a row line (0: the rule).
  int _moe_steel_min = 0;
  static constexpr int kMoeSteelDensity = 4;
  bool moe_steel_(int rows) const
  {
    if (_moe_steel_min > 0) { return rows >= _moe_steel_min; }
    return (long long)rows * _cfg.top_k >=
           (long long)kMoeSteelDensity * _cfg.n_experts;
  }
  // Grouped-prefill scratch (counting sort by expert + segmented MAXM-batched
  // expert GEMV). When passed to encode_moe_mlp_ the expert compute reads each
  // expert's weight once per MAXM-row tile instead of once per routed token.
  struct MoeGrouped {
    const metal_compute::SharedBuffer *hist = nullptr, *boff = nullptr,
        *curs = nullptr, *t2e = nullptr, *ntile = nullptr, *srow = nullptr,
        *sdst = nullptr, *gact = nullptr, *gdout = nullptr;
    // The matrix-core twins' 64-row work items (maxtiles ints; the steel
    // tier on an M5).
    const metal_compute::SharedBuffer* items = nullptr;
    int npad = 0, maxtiles = 0, maxm = 4;
    // steel: matrix-tiled grouped GEMM (BM=maxm=32 tiles) for large prefill;
    // else the bandwidth GEMV grouping (maxm=2). The steel tier fuses the
    // row-gather into the gate|up load and the scatter into the down store.
    bool steel = false;
    // Timing-only ablation toggles (VPIPE_MOE_ABL=sort,gs,gemm,shared): skip a
    // component to measure its prefill cost. Output is garbage -- bench only.
    bool abl_sort = false, abl_gs = false, abl_gemm = false, abl_shared = false;
  };
  // Mixture-of-Experts MLP for M rows (Qwen3.5-MoE), shared by the batched
  // decode path (M=N branches). Router(w8) -> per-row top-k route -> expert
  // gate|up+SwiGLU -> down -> weighted combine + sigmoid-gated shared expert;
  // finalize adds both into the residual x (in-place). M==1 uses the qmv
  // router/shared, M>1 the steel GEMM. All buffers caller-owned. When `grp` is
  // non-null the expert compute uses the grouped (sorted) path.
  int moe_rows_at_once_(const Layer& ly) const;
  bool _moe_drows = false;   // (moe_rows_at_once_: decode rows running)
  void encode_moe_mlp_(metal_compute::ComputeEncoder& enc, const Layer& ly,
                       int M, const metal_compute::SharedBuffer& x,
                       const metal_compute::SharedBuffer& hn,
                       const metal_compute::SharedBuffer& logits,
                       const metal_compute::SharedBuffer& eid,
                       const metal_compute::SharedBuffer& w,
                       const metal_compute::SharedBuffer& act,
                       const metal_compute::SharedBuffer& part,
                       const metal_compute::SharedBuffer& moe_out,
                       const metal_compute::SharedBuffer& ssg,
                       const metal_compute::SharedBuffer& sout,
                       const metal_compute::SharedBuffer& gate,
                       const MoeGrouped* grp = nullptr);
  void qmm_auto_(metal_compute::ComputeEncoder& enc, int m,
                 const metal_compute::SharedBuffer& w,
                 const metal_compute::SharedBuffer& s,
                 const metal_compute::SharedBuffer& b,
                 const metal_compute::SharedBuffer& xin,
                 const metal_compute::SharedBuffer& y, int Kk, int Nout);
  // Fused SwiGLU MLP variant (gate/up interleaved -> y[M, Nout/2]); same
  // size-based selection over _fn_qmv_swiglu / _fn_qmv_batch_swiglu /
  // _fn_qmm_swiglu. `Nout` is the fused width (2*ffn).
  void qmm_auto_swiglu_(metal_compute::ComputeEncoder& enc, int m,
                        const metal_compute::SharedBuffer& w,
                        const metal_compute::SharedBuffer& s,
                        const metal_compute::SharedBuffer& b,
                        const metal_compute::SharedBuffer& xin,
                        const metal_compute::SharedBuffer& y, int Kk, int Nout);

  // GPU per-branch sampler over the [N, vocab] `bs.logits`: loops the
  // single-row argmax / sample_topp kernels, writing each branch's chosen
  // id into gen_ids row `out_idx` (gen_ids is [cap][N] step-major). Reuses
  // _fn_argmax / _fn_sample with per-row buffer offsets; per-branch seed so
  // branches don't sample in lock-step.
  void encode_sample_batched_(metal_compute::ComputeEncoder& enc,
                              const metal_compute::SharedBuffer& gen_ids,
                              int out_idx, int n,
                              const GpuSamplerParams& sp,
                              std::uint32_t step_seed);

  // Per-session batched pipelined-decode state (bdecode_*). One session at
  // a time (the realtime-vqa stage decodes one scene's branches), so this
  // is a single member rather than a per-cid map like _pdec.
  // Run-ahead ring (mirrors PDecode): up to `depth` committed steps in
  // flight, so the CPU encode of step N+1 AND the host's emit/stop-check
  // both overlap the GPU's step N. Unlike the serial pdecode, depth>1 needs
  // NO rollback machinery (no GDN ring, no kv_rollback): constant-N bdecode
  // already over-advances stopped branches' KV/GDN by design and bdecode_end
  // never rolls back -- a speculative uncollected tail is the same kind of
  // discard. Collected rows stay byte-identical: the GPU event chain orders
  // the steps and the embed gather reads gen_ids on-device.
  // VPIPE_QWEN_BDECODE_DEPTH overrides (default 2, 1 = the old lockstep).
  struct BDecode {
    std::vector<ContextId>      cids;        // the N branch contexts
    std::vector<int>            rope_base;   // mROPE anchor / -1 sequential
    std::vector<int>            kv_base;     // KV seq_len at begin per branch
    metal_compute::SharedBuffer gen_ids;     // [cap][N] int32 GPU chain
    metal_compute::SharedBuffer seen;        // [N][vocab] uint8 (sampled)
    metal_compute::SharedBuffer sample_ws;   // [N][vocab] f16 (sampled)
    metal_compute::CommandStream stream;
    metal_compute::Event ev;
    struct InFlight {
      metal_compute::CommandStream::Fence fence;
      int idx = -1;                          // gen_ids step row it writes
    };
    std::deque<InFlight> ring;               // FIFO of in-flight steps
    GpuSamplerParams sp;
    int           n             = 0;
    int           cap           = 0;   // gen_ids step capacity
    int           produced      = 0;   // step rows drained via next()
    int           committed     = 0;   // next step row to assign
    int           depth         = 1;   // run-ahead pipeline depth
    std::uint64_t gpu_step      = 0;
    bool          active        = false;
  };
  BDecode _bdec_sess;

  // Encode one N-branch decode step into `enc`: reads the [N, hidden]
  // residual `bs.x` (the caller fills it via the embed gather), writes the
  // per-branch K/V + advances GDN state, and writes [N, vocab] into
  // `bs.logits`. All metadata is PER-BRANCH (size N) -- branches need NOT
  // be at the same seq_len: the projection / MLP / lm_head matmuls are
  // position-independent and batch across the whole active set, while RoPE
  // (rope_pos_v[i]) and the paged attention (slots[i].position + its own
  // page table) run per branch. `rope_pos_v` overrides the RoPE position
  // (post-image mROPE); pass slots[i].position for plain text decode.
  // `shared_pages` (>0) is the number of leading page-table entries the N
  // branches share (identical page ids); when set and N>1 and head_dim==256,
  // the full-attn layers read that shared prefix once (phase A) and merge each
  // branch's private pages (phase B). 0 => the per-branch SDPA path.
  // `head` false leaves the N final-normed hiddens in bs.hn and runs no
  // lm_head (decode_batched_embedding_hidden).
  void encode_batched_step_(
      metal_compute::ComputeEncoder& enc, BScratch& bs,
      std::span<const ContextId> cids,
      const std::vector<ContextManager::AppendSlot>& slots,
      const std::vector<std::size_t>& page_offs,
      const std::vector<int>& n_pages_v,
      const std::vector<int>& rope_pos_v,
      int shared_pages, bool head = true);
  void encode_batched_step_body_(
      metal_compute::ComputeEncoder& enc, BScratch& bs,
      std::span<const ContextId> cids,
      const std::vector<ContextManager::AppendSlot>& slots,
      const std::vector<std::size_t>& page_offs,
      const std::vector<int>& n_pages_v,
      const std::vector<int>& rope_pos_v,
      int shared_pages, bool head);

  struct Layer {
    bool is_full = false;
    // A hyper-connection layer's projections kept as a 4-bit pack stores
    // them (hc_w4_set_): what hc_layout() reports.
    bool hc_p4 = false;
    metal_compute::SharedBuffer in_ln, post_ln;
    // Full-attention weights (is_full).
    metal_compute::SharedBuffer qw, qs, qb;   // q_proj (2*qd out, gated)
    metal_compute::SharedBuffer kw, ks, kb, vw, vs, vb, ow, os, ob;
    metal_compute::SharedBuffer q_norm, k_norm;     // [head_dim]
    metal_compute::SharedBuffer qkv_bias;   // fused q|k|v bias [qdo+2*kd] (Qwen2.5)
    // Gated-DeltaNet weights (!is_full).
    metal_compute::SharedBuffer iqw, iqs, iqb;   // in_proj_qkv -> conv_dim
    metal_compute::SharedBuffer izw, izs, izb;   // in_proj_z   -> value_dim
    metal_compute::SharedBuffer ibw, ibs, ibb;   // in_proj_b   -> v_heads
    metal_compute::SharedBuffer iaw, ias, iab;   // in_proj_a   -> v_heads
    metal_compute::SharedBuffer gow, gos, gob;   // out_proj (value_dim -> hidden)
    metal_compute::SharedBuffer conv_w;          // [conv_dim, conv_kernel] f16
    metal_compute::SharedBuffer A_log, dt_bias;  // [v_heads] f32
    metal_compute::SharedBuffer gdn_norm;        // [v_head_dim] gated-rms weight
    // MLP (every layer): fused interleaved gate/up + down.
    metal_compute::SharedBuffer guw, gus, gub, dw, ds, db;

    // ---- Mixture-of-Experts weights (Qwen3.5-MoE, iff _cfg.is_moe()) ------
    // Replaces the dense MLP above. Router (mlp.gate): w8 affine [E, H].
    // Experts (mlp.switch_mlp): batched 3D w4 affine -- gate|up fused
    // interleaved [E, 2*moe_inner, H], down [E, H, moe_inner]. Shared expert
    // (mlp.shared_expert): dense w4 gate|up interleaved [2*shared_inner, H] +
    // down [H, shared_inner], sigmoid-gated by mlp.shared_expert_gate
    // (w8 [1, H]). All affine group_size 64.
    metal_compute::SharedBuffer rgw, rgs, rgb;     // router gate (w8) [E,H]
    metal_compute::SharedBuffer eguw, egus, egub;  // experts gate|up (w4) [E,2I,H]
    // De-fused routed up-proj [E,I,H]: built ONLY when this layer's gate and
    // up widths disagree AND the model chose the de-fused strategy (see
    // `moe_unfused`); then eguw/egus/egub hold gate alone (also [E,I,H]).
    metal_compute::SharedBuffer euw, eus, eub;
    metal_compute::SharedBuffer edw, eds, edb;     // experts down (w4) [E,H,I]
    metal_compute::SharedBuffer sguw, sgus, sgub;  // shared gate|up (w4) [2S,H]
    metal_compute::SharedBuffer sdw, sds, sdb;     // shared down (w4) [H,S]
    metal_compute::SharedBuffer segw, segs, segb;  // shared_expert_gate (w8) [1,H]

    // ---- Mixed-precision affine (OptiQ) -------------------------------
    // Heterogeneous per-tensor bit-width (4 or 8 affine) across one model
    // (mlx-optiq sensitivity quant). Used iff the model is _mixed; the
    // fused affine buffers (qw|k|v, iqw, guw-interleaved) are NOT built
    // then. Each projection keeps its own triple + bit width and dispatches
    // per-tensor, exactly like the heterogeneous k-quant path above:
    //   full-attn: q->qw, k->kw, v->vw, o->ow  (each its own triple)
    //   GDN:       qkv->iqw, z->izw, a->iaw, b->ibw, out->gow
    //   MLP:       gate->guw, up->uw (added here), down->dw
    metal_compute::SharedBuffer uw, us, ub;   // up_proj (mixed only)
    // Per-projection affine bit width (4 or 8). Default 4; set at load.
    int q_bits = 4, k_bits = 4, v_bits = 4, o_bits = 4;
    int qkv_bits = 4, z_bits = 4, a_bits = 4, b_bits = 4, gout_bits = 4;
    int gate_bits = 4, up_bits = 4, down_bits = 4;
    // Mixed-precision MLP fusion: when gate_bits==up_bits==4 the gate|up are
    // interleaved into guw (like the uniform path) and the fused swiglu qmv /
    // qmm kernels run, recovering the fusion the per-tensor de-fused path
    // would drop (28/32 OptiQ layers). down stays per-tensor (own bits). The
    // 4 genuinely mixed-bit gate/up layers keep the de-fused path (uw built).
    bool mlp_fused = false;
    // Mixed-precision QKV fusion: when a full-attn layer's q/k/v are uniform at
    // the base width, they are fused into one q|k|v GEMM (like the non-mixed
    // path) and the forward's fused branch (gated on !qkv_fused) dispatches it
    // with the base-width qmv/qmm. Genuinely mixed layers keep qkv_fused=false
    // (kw/vw built). o_proj is always per-tensor (own o_bits).
    bool qkv_fused = false;
    // Routed-expert (MoE switch_mlp) quant width: 4 or 8. Selects the w4/w8
    // gather + grouped expert kernels at dispatch (router stays w8).
    // Per-LAYER, not global: OptiQ varies the expert width across layers.
    int eg_bits = 4;   // gate|up (the interleaved slab), or gate alone when
                       // de-fused
    int eu_bits = 4;   // up alone, de-fused layers only
    int ed_bits = 4;   // down (its own tensor, so always its own width)
    int se_bits = 4;   // shared expert gate|up (interleaved, so they agree)
    int sd_bits = 4;   // shared expert down (its own tensor, own dispatch)
    int r_bits = 8;    // router (mlp.gate); w8 in every pack seen so far
    // The routed experts' affine group (64, or 32 in MLX's 4-bit packs of
    // Qwen3.8-Flash-Next): with the widths it picks their kernels
    // (expert_fns_).
    int e_group = 64;
    // Set when gate and up disagree in width: they cannot share one
    // interleaved slab, so each keeps its own [E, I, H] slab at its NATIVE
    // width and the mixed-width fused kernel widens in registers. Costs no
    // extra DRAM traffic and no scratch -- unlike widening w4->w8 at load,
    // which would double that tensor's per-token read.
    bool moe_split = false;
    // Unquantized routed experts read as Hugging Face stores them (Qwen4's
    // release): eguw = experts.gate_up_proj [E, 2I, H] with the gate rows
    // first and the up rows after (SPLIT, not interleaved), edw =
    // experts.down_proj [E, H, I], both in the compute dtype; the widths
    // read 16 and the group 0 (the ExpertFns entry of dense_moe_gather_*
    // / dense_grouped_*).
    bool e_dense = false;

    // ---- Native k-quant (GGUF) weights (used iff the model is _kquant) --
    // Heterogeneous per-tensor quant (Q4_K_M mixes q4/q5/q6), so each
    // projection keeps its own raw block buffer + family tag. q+k fuse
    // (both q4_K); v / o / in_proj parts / mlp are separate. a+b are tiny
    // Q8_0 -> dequant'd to f16 at load (kqab) so they ride a plain f16 GEMV.
    metal_compute::SharedBuffer kqk;     // q|k fused raw  [kqk_n, H]
    metal_compute::SharedBuffer kqv;     // v_proj raw     [kd, H]
    metal_compute::SharedBuffer kqo;     // o_proj raw     [H, qd]
    metal_compute::SharedBuffer kqkv;    // in_proj_qkv    [Cd, H]
    metal_compute::SharedBuffer kqz;     // in_proj_z      [vald, H]
    metal_compute::SharedBuffer kqab;    // a|b f16        [2*Hv, H]
    metal_compute::SharedBuffer kqout;   // out_proj       [H, vald]
    metal_compute::SharedBuffer kqgate;  // mlp gate       [ffn, H]
    metal_compute::SharedBuffer kqup;    // mlp up         [ffn, H]
    metal_compute::SharedBuffer kqdown;  // mlp down       [H, ffn]
    KQ kqk_t = KQ::kNone, kqv_t = KQ::kNone, kqo_t = KQ::kNone,
       kqkv_t = KQ::kNone, kqz_t = KQ::kNone, kqout_t = KQ::kNone,
       kqgate_t = KQ::kNone, kqup_t = KQ::kNone, kqdown_t = KQ::kNone;
    int kqk_n = 0;   // rows in the fused q|k buffer (2*qd + kd)
    // NVFP4 with an AWQ pre_quant_scale on o_proj: f32 [qd], applied to
    // the attention output before the projection (scale_cols_). The MLP
    // down projection's is folded into up_proj's rows at load.
    metal_compute::SharedBuffer o_pq;

    // ---- Q4_K -> affine-g32 decode repack (VPIPE_QWEN_Q4K_AFFINE) -------
    // The native qmv_q4k is ~1.9x slower than the affine qmv (its hierarchical
    // scale unpack is the bottleneck). When enabled, Q4_K MLP gate/up are
    // losslessly repacked at load to the affine-4bit-g32 form (scale=d*sub,
    // bias=-dmin*min) and decode dispatches affine_qmv_w4g32. The raw kq*
    // buffers are kept (prefill's dequant->GEMM still reads them).
    metal_compute::SharedBuffer gate_aw, gate_as, gate_ab;   // MLP gate affine
    metal_compute::SharedBuffer up_aw, up_as, up_ab;         // MLP up affine
    bool ffn_q4k_aff = false;
    metal_compute::SharedBuffer qk_aw, qk_as, qk_ab;   // fused q|k affine
    metal_compute::SharedBuffer o_aw, o_as, o_ab;      // attn o_proj affine
    bool qk_q4k_aff = false, o_q4k_aff = false;

    // ---- Hyper-connections (_cfg.hc()) --------------------------------
    // The gated residual around the attention / linear-attention sublayer
    // and around the MoE (HcBlock, below). in_ln / post_ln are unused.
    HcBlock hc_attn, hc_mlp;
    // The QSA indexer (full layers): its q|k projection [(heads + 1) * d,
    // H] (w8g64) and the two head norms (f32, 1 + w).
    metal_compute::SharedBuffer ixw, ixs, ixb, ix_qn, ix_kn;
  };

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;

  metal_compute::ComputeLibrary _lib_qmv, _lib_qmm, _lib_rms, _lib_elt,
      _lib_rope, _lib_sdpa, _lib_gdn, _lib_gdn_nax,
      // Matrix-core (M5+) prefill GEMM: dequant 4-bit weight -> bf16/f16
      // scratch, then dense matmul2d on the hardware matrix units; plus the
      // matrix-core flash attention (head_dim 256).
      _lib_dequant, _lib_dense_mma, _lib_sdpa_mma,
      // Matrix-core (M5+) MoE grouped expert GEMMs (NAX twins of the steel
      // grouped kernels; affine_qmm_grouped_nax.metal).
      _lib_moe_nax,
      // Native k-quant (GGUF): plain dense f16 GEMM/GEMV (dense_gemm.metal),
      // M4-capable -- the prefill stage of kqmm_ after the typed dequant.
      // On M5 dense_gemm_ instead routes the dequant'd GEMM onto the
      // matmul2d matrix units (_fn_dense_mma*, via _use_mma); this steel
      // GEMM is then the M4 / small-M (< _mma_min_m) fallback.
      _lib_dense, _lib_dense_decode,
      // MLX steel register-resident flash attention (attn_steel, half-only):
      // the bd256 instantiation drives Qwen full-attn FRESH prefill (contiguous
      // K/V). Invalid for bf16 models -> the paged path stays the fallback.
      _lib_attn, _lib_attn_nax;   // _lib_attn_nax: M5 NAX (prefill set)
  metal_compute::ComputeFunction _fn_qmv, _fn_qmv_add, _fn_qmv_swiglu, _fn_qmm,
      _fn_qmm_swiglu,
      // Q4_K->affine-g32 decode repack: the affine 4-bit g32 qmv (+fused-add)
      // that consumes the repacked MLP gate/up, and the GPU repack kernel.
      _fn_qmv_w4g32, _fn_qmv_w4g32_add, _fn_repack_q4k,
      // Mixed-precision affine (OptiQ): the 8-bit counterparts of qmv/qmv_add/
      // qmm + the 8-bit dequant (affine_dequant_w8g64) + the 8-bit batched-GEMV
      // (affine_qmv_batch_w8g64, weight read once across MAXM=2 rows -- lets the
      // MTP verify batch its 8-bit tensors at qmv bandwidth instead of steel).
      // Loaded only when _mixed so a tensor at either bit width dispatches its
      // matching kernel (the 4-bit set above + these). _fn_dequant (w4) shared.
      _fn_qmv8, _fn_qmv8_add, _fn_qmm8, _fn_dequant8, _fn_qmv8_batch,
      _fn_requant_w8w4,
      _fn_transpose,
      _fn_rms, _fn_swiglu, _fn_residual, _fn_rope_partial, _fn_rope_qscale,
      _fn_rms_rope,
      _fn_mul_sigmoid, _fn_bias_add,
      _fn_head_slice, _fn_sdpa_paged, _fn_sdpa_paged_kvl,
      // A few rows' paged attention, each row's keys split across 16
      // simdgroups (Qwen3.8-Flash-Next's decode and verify).
      _fn_sdpa_paged_split,
      _fn_sdpa_paged_mb256, _fn_sdpa_paged_mb,
      _fn_sdpa_paged_qtile,
      // simdgroup_matrix key-split flash prefill (head_dim 256, drop-in for
      // qtile): runs on M4 (no matrix cores), unlike the matmul2d _fn_sdpa_mma.
      _fn_sdpa_paged_flash, _fn_sdpa_paged_mma, _fn_kv_write_paged,
      // MLX steel register-softmax flash with a paged K/V tg loader (mid-
      // context prefill, q_offset>0 -- no de-paged kfull scratch). No function
      // constants (bounds/causal handled in-kernel) -> a plain cached function.
      _fn_steel_paged, _fn_steel_paged128,
      // Shared-prefix batched decode attention (head_dim 256): phase A reads
      // the N branches' shared prefix once, phase B merges per-branch private.
      _fn_sdpa_shared_mb256, _fn_sdpa_merge_mb256,
      // Flash-decode-GQA serial attention (head_dim <= 256): read each KV
      // head ONCE for all Hq/Hkv query heads (phase A) + position-split merge
      // (phase B), vs mb256/mb128's GQA-redundant per-q-head re-scan.
      _fn_sdpa_gqa, _fn_sdpa_gqa_vec, _fn_sdpa_gqa_kbl, _fn_sdpa_gqa_kbl128,
      _fn_sdpa_gqa_vec1, _fn_sdpa_gqa_vec2, _fn_sdpa_gqa_merge2,
      _fn_sdpa_gqa_merge,
      _fn_gdn_step, _fn_gdn_step_ndv4, _fn_gdn_step_ndv2, _fn_gdn_chunk16,
      _fn_gdn_conv1d,
      _fn_gdn_g_beta, _fn_mrope,
      _fn_gdn_qk_norm, _fn_gdn_gated_rms,
      // batched-decode GEMV (4-bit, MAXM=2; N>2 tiles along grid.z)
      _fn_qmv_batch, _fn_qmv_batch_swiglu,
      // MAXM=4 twins: the MTP verify at draft depth>=2 (n=3..4) reads each
      // weight ONCE instead of the MAXM=2 form's 2 grid.z tiles (the depth-2
      // cliff). Bit-identical per row; gated to the verify path (see _qmv4_*).
      _fn_qmv_batch4, _fn_qmv8_batch4, _fn_qmv_batch4_swiglu,
      // MAXM=8 grouped-x tall tile (xp2) for m=7..8 (see _qmv8_enabled),
      // its fused-swiglu twin, and the w8 twin (OptiQ mixed verify).
      _fn_qmv_batch8_xp, _fn_qmv_batch8_xp_swiglu, _fn_qmv8_batch8_xp,
      // Matrix-core prefill: 4-bit -> dense expand + dense matmul2d GEMM,
      // the interleaved-gate/up SwiGLU combine for the matrix-core MLP, and
      // the matrix-core flash attention (head_dim 256, drop-in for qtile).
      _fn_dequant, _fn_dense_mma, _fn_dense_mma_deep, _fn_swiglu_inter,
      _fn_sdpa_mma,        // head_dim 256 (Qwen3.5)
      _fn_sdpa_mma_d128,   // head_dim 128 (Llama-3 / Qwen3-VL text encoder)
      _fn_embed, _fn_argmax, _fn_sample,   // pipelined-decode kernels
      // Unquantized dense f16 in-stream embed gather (raw-HF path): row gather
      // from the [vocab, H] f16 table for decode_step_fast (the muxer covers
      // forward/prefill via its dense-table ctor).
      _fn_embed_dense,
      // Two-stage parallel argmax + histogram multi-tg sampler (the defaults;
      // _fn_argmax/_fn_sample are the VPIPE_QWEN_ARGMAX1/SAMPLE1 single-tg
      // fallbacks). Same kernels as Gemma's llm_elementwise.metal.
      _fn_argmax_partial, _fn_argmax_combine,
      _fn_smp_max_partial, _fn_smp_max_combine,
      _fn_smp_zhist_partial, _fn_smp_zhist_combine,
      _fn_smp_thresh, _fn_smp_pick_partial, _fn_smp_pick_combine,
      // A DFlash verify's penalty seen-sets from its ids (VerifyOpts).
      _fn_seen_rows,
      // On-GPU Leviathan-Chen MTP correction (lc_sample / lc_accept): the
      // nucleus + accept/residual that the host L-C path used to grind over the
      // full vocab on the CPU, done one-threadgroup-per-row on the GPU.
      _fn_lc_sample, _fn_lc_accept, _fn_lc_sample_batch,
      // Native k-quant (GGUF): per-family qmv (decode) + dequant-to-f16
      // (prefill) + plain dense f16 GEMV/GEMM + q6_K embed gather/lm_head.
      _fn_qmv_q4k, _fn_qmv_q5k, _fn_qmv_q6k, _fn_embed_q6k, _fn_embed_q4k,
      // Batched k-quant GEMV (compile-time MAXM=2, weight read once across the
      // 2-row tile, grid.z tiles larger M): the MTP verify's weight-bound matmul.
      _fn_qmv_q4k_batch, _fn_qmv_q5k_batch, _fn_qmv_q6k_batch,
      // MAXM=4 twins (depth-2 verify n=3..4 in one tile -> weight read ONCE vs
      // the MAXM=2 form's 2 grid.z tiles; the k-quant depth-2 cliff). _qmv4_*.
      _fn_qmv_q4k_batch4, _fn_qmv_q5k_batch4, _fn_qmv_q6k_batch4,
      _fn_dequant_q4k, _fn_dequant_q5k, _fn_dequant_q6k, _fn_copy,
      // NVFP4 (KQ::kNVFP4): its qmv, the batched pair, its dequant.
      _fn_qmv_nvfp4, _fn_qmv_nvfp4_batch, _fn_qmv_nvfp4_batch4,
      _fn_dequant_nvfp4, _fn_scale_cols,
      _fn_dequant_w4g32,   // affine g32 prefill dequant (Q4_K->affine repack)
      // Mixture-of-Experts (Qwen3.5-MoE): on-GPU router (softmax+top-k+renorm),
      // gathered expert gate|up+SwiGLU and down GEMVs (index a 3D expert slab),
      // the shared-expert sigmoid gate (w8 dot), and the combine/finalize.
      _fn_moe_route, _fn_moe_gather_swiglu, _fn_moe_gather_down,
      _fn_moe_gate, _fn_moe_combine, _fn_moe_finalize,
      _fn_moe_finalize_combined,
      // Grouped prefill (counting-sort + segmented MAXM-batched expert GEMV):
      // reads each expert's weight once per tile instead of once per token.
      _fn_moe_grouped_swiglu, _fn_moe_grouped_down, _fn_moe_ifill,
      _fn_moe_hist, _fn_moe_sort_setup, _fn_moe_scatter, _fn_moe_scatter_back,
      _fn_moe_tile_items,   // the NAX twins' 64-row items over the tiles
      // Steel (matrix-tiled) grouped expert GEMM + the sorted-row gather.
      _fn_moe_qmm_grouped, _fn_moe_qmm_grouped_swiglu,
      // 8-bit twins of the routed-expert kernels above (selected at dispatch
      // when the experts are w8-quantized; router/shared gates stay w8).
      _fn_moe_gather_swiglu_w8, _fn_moe_gather_down_w8,
      // Mixed-width fused expert SwiGLU (gate/up at different widths, each
      // read natively), + the w8 shared-expert SwiGLU twins (the shared
      // expert carries its OWN width, which OptiQ can set above the global).
      _fn_moe_gather_swiglu_g4u8, _fn_moe_gather_swiglu_g8u4,
      _fn_qmv_swiglu8, _fn_qmm_swiglu8,
      _fn_moe_grouped_swiglu_w8, _fn_moe_grouped_down_w8,
      _fn_moe_qmm_grouped_w8, _fn_moe_qmm_grouped_swiglu_w8,
      // 5-bit twins of the six routed-expert kernels (MLX affine w5 g64:
      // Qwen3.8-Flash-Next's oQ packs). Loaded when the experts are w5.
      _fn_moe_gather_swiglu_w5, _fn_moe_gather_down_w5,
      _fn_moe_grouped_swiglu_w5, _fn_moe_grouped_down_w5,
      _fn_moe_qmm_grouped_w5, _fn_moe_qmm_grouped_swiglu_w5,
      // The steel grouped GEMMs' matrix-core twins, per width (same buffers,
      // same sorted tiles; invalid where the GPU has no matrix cores).
      _fn_moe_nax_swiglu_w4, _fn_moe_nax_swiglu_w5, _fn_moe_nax_swiglu_w8,
      _fn_moe_nax_down_w4, _fn_moe_nax_down_w5, _fn_moe_nax_down_w8,
      // Hyper-connections + the n-gram PLE (qwen4_hc.metal) and the MoE
      // output written rather than added (metal-qwen-hc.cc).
      _fn_hc_rms, _fn_hc_act, _fn_hc_mix, _fn_hc_inject, _fn_hc_tile,
      _fn_hc_rms8,   // a prefill's rows, 8 values a load
      _fn_hc_act_fused,   // the down | inject output split and activated
      // A prefill's block on the matrix units in three launches: the norm
      // with the pending injection and the inject projection (qwen4_hc.metal
      // hc_group_rms8_pre_f16), then the down GEMM with silu and the up
      // GEMM with the stream mix in their stores (dense_gemm_mma.metal).
      _fn_hc_rms8_pre, _fn_hc_down_silu, _fn_hc_up_mix,
      // A decode's and a verify's mixer block in two launches, a row a
      // grid slice: [RPS / HPS 1, 2, 4] (qwen4_hc.metal hcf_*).
      _fn_hcf_pre[3], _fn_hcf_up[3],
      // ...the same by half runs and row pairs (hc_pre_half_m1 / _m2,
      // hc_up_all_m2): the rows' arithmetic to the bit, fewer launches'
      // worth of work a row.
      _fn_hcf_pre_half[2], _fn_hcf_up_all,
      // ...the same four for DENSE blocks (a bf16 release's
      // hyper-connections, Qwen4's: hc_*_dense*), the width's own (H 2048
      // `_b4`; the up launches read H at run time).
      _fn_hcf_pre_d[3], _fn_hcf_up_d[3], _fn_hcf_pre_half_d[2],
      _fn_hcf_up_all_d,
      // ...and its MoE in two launches after the routing (affine_qmv.metal
      // affine_moe_*_fused_w5g64: w5 experts, a w8 shared expert; the down
      // launch by units, affine_moe_down_units_w5g64, where it loads).
      _fn_moe_up_fused, _fn_moe_down_fused, _fn_moe_down_units,
      // ...and its GDN layers between the projections in two (the conv, the
      // q / k norms, g / beta; the step, its norm and gate).
      _fn_gdn_prework, _fn_gdn_step_ng,
      // their batched-step twins (a row a context)
      _fn_gdn_prework_ctx, _fn_gdn_step_ng_ctx,
      // ...and its full-attention rows into the attention, and back.
      _fn_hc_attn_prework, _fn_hc_attn_post,
      // The GDN conv a (token, channel) a thread, then its state tail.
      _fn_gdn_conv1d_rows, _fn_gdn_conv1d_tail,
      // A verify's rows on the GDN ring in one conv and one step, each
      // row's state to its slot.
      _fn_gdn_conv1d_ring, _fn_gdn_step_ring,
      _fn_hc_stream_mean,   // a DFlash drafter's tap: the streams' mean
      _fn_moe_finalize_set, _fn_ple_gate, _fn_ple_conv, _fn_ple_state,
      // ...the n-gram rows hashed and gathered on the GPU (optional).
      _fn_ple_rows_gpu, _fn_ple_ids_note,
      _fn_hc_qmv8_b4,
      // The mixers' 10240-wide projections, split along K (affine_qmv.metal
      // qmv_splitk_w8_impl): 8 runs a row for many outputs, 16 for few.
      _fn_hc_qmv8_sk8, _fn_hc_qmv8_sk16,
      // A verify's few router rows in one dispatch (dense_gemm.metal).
      _fn_hc_dense_gemv_rows,
      // The QSA token indexer (qwen4_hc.metal).
      _fn_qsa_store, _fn_qsa_pool, _fn_qsa_query, _fn_qsa_score,
      _fn_qsa_select, _fn_qsa_attn,
      _fn_qsa_attn_split,   // a threadgroup a (head, row): 21x past 2051
      _fn_qsa_attn_part, _fn_qsa_attn_comb,   // ...its keys in chunks
      _fn_qsa_attn_mma,     // a prefill's rows: a kv head's q-heads as tiles
      _fn_qsa_score_mma,    // a prefill's rows' block scores as tiles
      _fn_qsa_score_simd,   // a few rows': a simdgroup a (block, row)
      _fn_qsa_topk_chunk, _fn_qsa_topk_merge,   // ...their two-phase select
      _fn_qsa_attn_nax,     // ... on the matrix units (M5, sdpa_mma.metal)
      _fn_qsa_attn_nax2,    // ... two simdgroups a row, for occupancy
      // A draft tree's verify rows (qwen4_hc.metal's _tree twins) and
      // its commit's moves.
      _fn_qsa_store_tree, _fn_qsa_pool_tree, _fn_qsa_score_simd_tree,
      _fn_qsa_attn_part_tree, _fn_qsa_attn_split_tree, _fn_ple_conv_tree,
      _fn_hc_kv_move, _fn_hc_row_move,
      _fn_gdn_prework_tree, _fn_gdn_step_ng_tree,
      // Dense f16 MoE gather GEMVs (raw-HF bf16 MoE): the dense twins of the
      // affine gather_swiglu / gather_down / moe_gate above.
      _fn_moe_gather_swiglu_dense, _fn_moe_gather_down_dense,
      _fn_moe_gate_dense,
      // Block-FP8 routed experts (_fp8_experts) and the interleaved SwiGLU
      // the dense shared expert's many-row GEMM feeds.
      _fn_moe_gather_swiglu_fp8, _fn_moe_gather_down_fp8, _fn_swiglu_il,
      // ...and their grouped steel GEMMs, the prefill's (each expert's
      // weight read once a tile, not once a routed row).
      _fn_moe_qmm_grouped_swiglu_fp8, _fn_moe_qmm_grouped_fp8,
      _fn_dense_gemv, _fn_dense_gemm;
  // Decode full-attn switches to the multi-simdgroup paged kernel once
  // the context reaches this length (scalar wins at short ctx).
  int _sdpa_mb_min = 128;
  // Shared-prefix batched decode attention (head_dim 256): when the N
  // branches of a batched step share a prefix, read it ONCE (phase A) then
  // merge each branch's private pages (phase B), instead of N per-branch
  // SDPAs each re-reading the shared K/V. Default on; VPIPE_QWEN_SHARED_ATTN
  // =0 forces the per-branch path (A/B + safety). Requires the shared/merge
  // kernels to have loaded.
  bool _shared_attn = true;
  // Flash-decode-GQA serial attention (head_dim 256, GQA G=Hq/Hkv<=4). When
  // on, serial decode full-attn reads each KV head ONCE for all G query
  // heads (sdpa_paged_gqa_mb256 + sdpa_gqa_merge) instead of mb256's
  // per-q-head re-scan (G x the KV bandwidth). _gqa_split position-slices the
  // scan across Hkv*split single-simdgroup threadgroups for occupancy.
  // Capability-gated at load (D==256, G<=4, kernels valid);
  // VPIPE_QWEN_GQA_ATTN=0/1 overrides, VPIPE_QWEN_GQA_SPLIT sets the split.
  bool _gqa_attn = false;
  // Latency-optimal decode form: per-head simdgroup with UK key-unroll + vec4
  // (sdpa_paged_gqa_vec) -- ~2x the all-G mb256 form (head_dim % 128 == 0).
  // VPIPE_GQA_NO_VEC=1 forces the all-G kernel (A/B).
  bool _gqa_vec = true;
  bool _gqa_blk = false;   // key-across-lanes block decode (head_dim 256;
                           // default ON when available, VPIPE_GQA_BLK=0 opts out)
  int  _gqa_split = 32;
  bool _gqa_split_fixed = false;   // true if VPIPE_GQA_SPLIT pinned it
  // Context-adaptive flash-decode split: the optimal #position-splits grows
  // with KV length (~pos/128 per the gqa_decode_micro sweep: 16@2k, 64@8k,
  // 128@16k, 256@32k). A fixed 32 was 15-20% off at 16k-32k. Pinned by env.
  int gqa_split_for(int pos) const {
    if (_gqa_split_fixed) { return _gqa_split; }
    const int s = (pos + 127) / 128;
    return s < 16 ? 16 : (s > 256 ? 256 : s);
  }
  // Adaptive batched GEMV: read each weight ONCE per MAXM rows vs the MAXM=2
  // form's ceil(m/2) grid.z tiles. qmm_auto_ et al. pick MAXM by row count m:
  // m in 3..4 -> MAXM=4 (one tile), else m>1 -> MAXM=2, else m==1 -> plain qmv.
  // MAXM=4 is the MTP verify's depth-2 cliff win (n=3..4, the >L2 lm_head).
  // m=5..6 (realtime-vqa batched decode) STAYS on MAXM=2. The REGISTER-
  // resident MAXM=8 form blows the register budget (occupancy collapse,
  // ~4x slower at m=5..8) and must not come back; m=7..8 instead uses the
  // GROUPED-x xp2 kernel (affine_qmv_batch8_xp2_w4g64: weight packs hoisted
  // to registers, x register-resident 2 rows at a time) -- one weight read
  // for 8 rows at a ~43 GB/s pass vs MAXM=2's ~129, a measured ~1.3x win on
  // the >=14MB matrices whose grid.z re-reads are NOT cache-served (the
  // qmv_batch_bandwidth_sweep audit; o-proj-size matrices ARE SLC-served and
  // neutral). Bit-identical per row. _qmv4_enabled gates the MAXM=4 tier
  // (VPIPE_MTP_QMV4); _qmv8_enabled gates the xp2 tier (VPIPE_QMV_XP8),
  // affine-4bit only.
  bool _qmv4_enabled = false;
  bool _qmv8_enabled = false;
  // m=5..6 heterogeneous 2-read plan: one MAXM=4 tile (rows 0..3) + one
  // MAXM=2 tile (rows 4..m-1) instead of the homogeneous 3-tile MAXM=2
  // plan's 3 weight reads -- ~1.17x on the >=14MB matrices, bit-identical
  // per row (each row runs a verified kernel). VPIPE_QMV_MIX56=0 reverts.
  bool _qmv_mix56 = false;
  // ---- Per-machine batched-GEMV LADDER (probed at first decode) -------
  // Every tile kernel is bit-identical per row, so the per-m plan is a
  // pure PERF choice, and plan costs are ADDITIVE in tile times (the
  // encoder serializes dispatches; measured within 1% on M5). Probing
  // just THREE single-tile times -- T2 (MAXM=2), T4 (xp4), T8 (xp2) --
  // on real gate|up weights CYCLED ACROSS LAYERS (so every dispatch is
  // DRAM-cold regardless of the machine's SLC size) therefore resolves
  // the whole ladder per machine: bigger-SLC / more-core chips (M4 Pro /
  // Max / Ultra) that re-serve tile re-reads or under-fill the tall
  // one-read kernels get their own crossovers instead of this M5's.
  // Static defaults (= the M5-measured ladder) apply when the probe is
  // skipped (VPIPE_QMV_AUTOTUNE=0, MoE/mixed/k-quant, missing kernels).
  enum class QmvPlan : std::uint8_t {
    kTile2,   // MAXM=2, grid.z = ceil(m/2)
    kXp4,     // xp4 tiles, grid.z = ceil(m/4)
    kXp8,     // one xp2/xh16 tall tile
    kMix4R,   // xp4 head (rows 0..3) + MAXM=2 tail (rows 4..m-1)
  };
  QmvPlan _qmv_plan[kQmvBatchMaxRows + 1] = {};
  bool _qmv_plan_probed = false;
  // Split-K GEMV tiles (affine_qmv_ks<r>_w4g64 + SwiGLU twins, indexed by
  // the tile's row count 2/3/4/6): KP=2 simdgroups each reduce half of K
  // over 4 output columns, with x kept in its storage type, so 4 rows
  // read a weight about as fast as one row does -- where the ladder
  // above pays ~1.7x (M4 Pro, 27B lm_head: 3.20 vs 5.40 ms at m=4). The
  // rows sum in another order: NOT bit-identical to the single-row qmv
  // (within an ulp), so a greedy run can split a near-tie with serial.
  // They engage by CALLER -- the speculative verify (MTP, DFlash) and
  // batched decode, both by default; never the single-row decode.
  // VPIPE_QMV_KSPLIT=0 off, 1 verify only, 2 verify + batched decode
  // (default); set_qmv_ksplit() overrides.
  enum class KsScope : std::uint8_t { kNone, kVerify, kBatched };
  metal_compute::ComputeFunction _fn_qmv_ks[9], _fn_qmv_ks_swiglu[9];
  // The 8-bit twins (affine_qmv_ks<r>_w8g64): a mixed (OptiQ) model's
  // 8-bit tensors -- 43% of the 27B's bytes -- verified on the batch
  // tiles at 170-590 GB/s on an M5 Ultra where its 4-bit ones ran split-K
  // at ~1 TB/s (DFlash's 8-row round 80 ms, 37 of them those GEMVs).
  metal_compute::ComputeFunction _fn_qmv8_ks[9];
  // y = r + x @ W^T twins of both (affine_qmv_ks<r>_add_w{4,8}g64): a
  // verify folds each layer's two residual adds into its GEMVs.
  metal_compute::ComputeFunction _fn_qmv_ks_add[9], _fn_qmv8_ks_add[9];
  bool _ks_loaded = false, _ks_verify = false, _ks_batched = false;
  bool _ks8_loaded = false, _ks_add_loaded = false;
  // Decode's affine GEMVs on the ONE-row split-K tile (affine_qmv_ks1_*):
  // 4 output columns a threadgroup, K split over two simdgroups -- 4x the
  // threadgroups of the 8-row qmv_fast tile, which an M5 Ultra's 80 cores
  // need for the narrow projections; and a row's arithmetic is the split-K
  // verify's, so decode and verify agree byte for byte.
  // [0] plain, [1] residual-add, by width (4, 8); and the 4-bit SwiGLU.
  // VPIPE_QWEN_DECODE_KS=0: decode on qmv_fast whatever the verify runs.
  metal_compute::ComputeFunction _fn_ks1[2][2], _fn_ks1_swiglu;
  bool _decode_ks = false, _ks1_ok = false;
  // 7..8 rows: one 8-row tile (VPIPE_QMV_KS_TALL=1) or two 4-row tiles
  // (the default: 32 accumulators a thread cost the tall one occupancy).
  bool _ks_tall = false;
  KsScope _ks_scope = KsScope::kNone;
  mutable std::uint64_t _ks_dispatches = 0;
  // Marks which caller is encoding for the span of one encode.
  class KsScopeGuard {
  public:
    KsScopeGuard(MetalQwenModel& m, KsScope s) : _m(m), _prev(m._ks_scope)
    {
      m._ks_scope = s;
    }
    ~KsScopeGuard() { _m._ks_scope = _prev; }
    KsScopeGuard(const KsScopeGuard&) = delete;
    KsScopeGuard& operator=(const KsScopeGuard&) = delete;

  private:
    MetalQwenModel& _m;
    KsScope _prev;
  };
  bool ks_dispatch_(metal_compute::ComputeEncoder& enc, int m,
                    const metal_compute::SharedBuffer& w,
                    const metal_compute::SharedBuffer& s,
                    const metal_compute::SharedBuffer& b,
                    const metal_compute::SharedBuffer& xin,
                    const metal_compute::SharedBuffer& y,
                    int Kk, int Nout, bool swiglu, int bits = 4,
                    const metal_compute::SharedBuffer* radd = nullptr) const;
  void qmv_ladder_defaults_();
  void autotune_qmv_ladder_();
  // Matrix-core prefill path (M5+). Set at load when the GPU has matrix
  // cores (MetalCompute::supports_matrix_cores()) and both the dequant +
  // dense matmul2d kernels validated. When on, prefill projections with
  // enough rows route through dequant-once + dense matmul2d (the matrix
  // units) instead of the steel quantized GEMM; decode + small M stay on
  // the existing paths. Off -> behaviour is byte-identical to before.
  bool _use_mma = false;
  // The MoE matrix-core routes are available (moe_nax_gemms /
  // moe_shared_mma_gemms count them); VPIPE_QWEN_MOE_NAX=0 keeps a forward
  // on steel (the A/B, read per forward).
  bool _moe_nax = false;
  std::uint64_t _moe_nax_gemms = 0, _moe_shared_mma_gemms = 0;
  std::uint64_t _moe_nax64_gemms = 0, _hc_fused_blocks = 0;
  std::uint64_t _qsa_nax2_layers = 0;
  // A section profile's mark (VPIPE_QWEN_HC_PROFILE=2): encode_moe_mlp_
  // calls it after the routing (0), the routed experts (1) and the shared
  // expert with the combine (2). Null otherwise.
  const std::function<void(int)>* _moe_prof = nullptr;
  // ...and, under it, a few-row forward's picks: pairs and DISTINCT
  // experts a layer, by row count (how many of a verify's pairs share an
  // expert -- what grouping them could save).
  double _moe_prof_pairs[kHcBatchRows + 1] = {};
  double _moe_prof_distinct[kHcBatchRows + 1] = {};
  // Dynamic-int8 accelerated prefill GEMMs (set_i8_gemm); null when off.
  std::unique_ptr<I8GemmContext> _i8;
  std::uint64_t _i8_count = 0;
  int _i8_want = -1;   // the last set_i8_gemm's `on` (-1: none yet)
  int _i8_tier = 0;    // set_i8_tier's (i8_prefill_tier::Tier)
  // Split-K for the very deep down_proj contraction (Qwen3.6-27B, K=17408).
  // Inert on every other checkpoint -- it keys on the exact depth.
  MmaSplitK _splitk;
  // Min rows (M) to prefer the matrix-core GEMM. Below this the steel
  // path's lower fixed cost + no dequant pass wins. Override with
  // VPIPE_QWEN_MMA_MIN_M.
  //
  // Stays 64. Raising it to 128 (one full BM tile) looks right from the block
  // bench -- at M=64 the 128-row tile is half empty and the matrix-core rate
  // halves, so steel wins 1.27-1.39x on the LARGE OptiQ blocks -- but that is
  // only true where the dequant pass is big relative to the GEMM. Measured end
  // to end on Qwen3.5-4B-OptiQ at a 96-token prefill, 128 costs 29%: 515 ->
  // 365 tok/s. The block bench and the model disagree because the block bench
  // was swept at the 27B/31B shapes, whose weights are 4-9x larger.
  int _mma_min_m = 64;
  // Min prefill length (n) to prefer the matrix-core flash attention over
  // the scalar query-tiled kernel (attention is tiny below this; matmul2d
  // tile overhead isn't repaid). Override with VPIPE_QWEN_MMA_ATTN_MIN_N.
  int _mma_attn_min_n = 384;
  // Prefer the simdgroup_matrix key-split flash prefill kernel over the scalar
  // qtile on the non-matrix-core (M4) path. Default on when the kernel loads;
  // VPIPE_QWEN_NO_FLASH=1 forces qtile (A/B + safety).
  bool _flash_attn = true;
  // Reusable dequant scratch for the matrix-core GEMM weight (grown to the
  // largest projection N*K seen). One projection at a time, so a single
  // buffer suffices; measured: the dequant pass overlaps surrounding work
  // and is ~0% of prefill (VPIPE_QWEN_MMA_NODQ A/B), so no double-buffer.
  metal_compute::SharedBuffer _w_deq;
  // The fast / token tiers' weight layout, converted per call
  // (i8_fast_*_): codes [N, K] and scales, grown to the widest weight.
  metal_compute::SharedBuffer _i8f_codes, _i8f_scales;
  // Diagnostic (VPIPE_QWEN_MMA_NODQ=1): skip the dequant dispatch in the
  // matrix-core GEMM path -> dense GEMM runs on STALE weights (garbage
  // output) but identical GPU work minus the dequant. A/B vs the normal
  // path isolates the dequant share of prefill. Never set in production.
  bool _skip_dequant = false;
  // Diagnostic (VPIPE_QWEN_GDN_V1=1): force the per-dv recurrent GDN step
  // even in prefill (instead of the ndv4 variant). A/B for the GDN speedup.
  bool _gdn_force_v1 = false;
  // Decode category profiler: enabled at load by VPIPE_QWEN_CATPROF. Only
  // then does encode_decode_step_ read VPIPE_QWEN_DUP_CAT per step (so a
  // within-process profiler can toggle the duplicated category between
  // passes); production never pays the per-step getenv.
  bool _catprof = false;

  // x[r, c] *= s[c] for `rows` rows of `cols` (s f32): an NVFP4
  // projection's AWQ scale on its input (Layer::o_pq).
  void scale_cols_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& x, std::size_t xoff,
                   const metal_compute::SharedBuffer& s, int cols, int rows);

  // ---- Native k-quant (GGUF) decode/prefill dispatch ------------------
  // Decode (M=1): one qmv per typed weight into an output offset.
  void kqmv_(metal_compute::ComputeEncoder& enc, KQ type,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer& x, std::size_t xoff,
             const metal_compute::SharedBuffer& y, std::size_t yoff,
             int K, int N);
  // Batched multi-row decode (the MTP verify draft window): y[m, yoff + 0:N] =
  // dequant(w[N,K]) @ x[m,0:K] with the raw k-quant weight read ONCE across each
  // 2-row tile (compile-time MAXM=2; grid.z tiles ceil(M/2)). At depth-1 (M=2)
  // a 2-token verify costs ~1 decode step. Output rows are `ystride` apart
  // (ystride==N is contiguous [M,N]; a wider stride writes a column slice of a
  // fused buffer at `yoff`). Falls back to looped single-row qmv when the
  // batched kernel is unavailable or VPIPE_GGUF_MTP_LOOPED_GEMV is set; M==1 ->
  // plain qmv.
  void kqmv_batch_(metal_compute::ComputeEncoder& enc, KQ type,
                   const metal_compute::SharedBuffer& w,
                   const metal_compute::SharedBuffer& x,
                   const metal_compute::SharedBuffer& y, int K, int N, int M,
                   int ystride, int yoff);
  // Prefill (M rows): dequant the k-quant weight into the reusable f16
  // scratch _w_deq, then a dense f16 GEMM y[M,N] = x[M,K] @ wdeq[N,K]^T.
  void kqmm_(metal_compute::ComputeEncoder& enc, KQ type,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer& x,
             const metal_compute::SharedBuffer& y, int K, int N, int M);
  // Fused-prefill primitives: dequant a k-quant part (or copy an f16 part)
  // into the shared scratch _w_deq at an element offset, then one dense GEMM
  // covers the whole [Ntot, K] -- the heterogeneous types vanish post-dequant.
  void kdequant_(metal_compute::ComputeEncoder& enc, KQ type,
                 const metal_compute::SharedBuffer& w, std::size_t dst_off,
                 int count);
  void kcopy_(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& src, std::size_t dst_off,
              int count);
  // f16 GEMV / GEMM (the dequant'd a/b path + the kqmm_ dense stage).
  void dense_gemv_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& w,
                   const metal_compute::SharedBuffer& x, std::size_t xoff,
                   const metal_compute::SharedBuffer& y, std::size_t yoff,
                   int K, int N);
  void dense_gemm_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& w,
                   const metal_compute::SharedBuffer& x,
                   const metal_compute::SharedBuffer& y, int K, int N, int M);
  // The int8 FAST / TOKEN tiers on a prefill GEMM (the context's tier
  // not accurate): the weight converted into the tier's layout in
  // _i8f_codes / _i8f_scales -- from a dense weight in the element type,
  // or straight from a group-64 affine pack's codes -- then the tier's
  // GEMM. False, nothing encoded, where the tier or the shape declines.
  bool i8_fast_dense_(metal_compute::ComputeEncoder& enc,
                      const metal_compute::SharedBuffer& w,
                      const metal_compute::SharedBuffer& x,
                      const metal_compute::SharedBuffer& y, int K, int N,
                      int M);
  bool i8_fast_affine_(metal_compute::ComputeEncoder& enc,
                       const metal_compute::SharedBuffer& w,
                       const metal_compute::SharedBuffer& s,
                       const metal_compute::SharedBuffer& b, int bits,
                       const metal_compute::SharedBuffer& x,
                       const metal_compute::SharedBuffer& y, int K, int N,
                       int M);
  bool i8_fast_scratch_(int N, int K, int gc);
  // Prism rotation of `rows` rows of width K (element offsets; x == y in
  // place unless `grouped`): y = H (s . x), or x = s . (H y) with
  // `inverse`; `grouped` reads a GDN output tiled -> grouped first.
  void prism_rows_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& x, std::size_t xoff,
                   const metal_compute::SharedBuffer& y, std::size_t yoff,
                   int rows, int K, bool inverse = false,
                   bool grouped = false) const;
  const metal_compute::SharedBuffer* prism_signs_(int K) const;
  // Raw k-quant embed gather: out[t,:] = dequant(_embed_q6k[ids[t], :]).
  // Picks the Q4_K / Q6_K gather kernel by _embed_kqt (the _embed_q6k buffer
  // holds the raw table for either family).
  void embed_q6k_(metal_compute::ComputeEncoder& enc,
                  const metal_compute::SharedBuffer& ids, std::size_t ioff,
                  const metal_compute::SharedBuffer& out, int n);
  // The token embedding of `n` ids (int32 at byte `ids_off`) into `out`
  // [n, hidden], encoded into the caller's encoder -- the muxer's table
  // and kernel, so the same rows as its fetch_text, without a command
  // buffer (and a queue) of its own. False, nothing encoded, where the
  // kernel did not load.
  bool encode_embed_ids_(metal_compute::ComputeEncoder& enc,
                         const metal_compute::SharedBuffer& ids,
                         std::size_t ids_off,
                         const metal_compute::SharedBuffer& out, int n);
  bool embed_in_stream_ok_() const;
  // The rows a prefill's matmul2d GEMM takes in one dispatch at a piece of
  // `n` rows; 0 the whole piece. Measured per box by tune_mma_band_ (its
  // own command streams: call it with no encoder open).
  int mma_band_rows_(int n) const;
  void tune_mma_band_(int n);
  // THE PREFILL'S DELTANET STEP, by the box: dv rows a simdgroup (ndv 4
  // or 2; the kernels bit-identical to each other and to v1). Few cores
  // want 4 (k / q read once for four rows); many want 2, twice the
  // simdgroups -- MEASURED one layer at 4096 rows, M4 Pro ndv4 1.47x v1
  // (ndv2 1.25x), M5 Ultra ndv2 1.33x (ndv4 1.01x). Timed once a session
  // at the first prefill past 512 rows (tune_gdn_ndv_; own command
  // streams, no encoder open), 4 untuned. VPIPE_QWEN_GDN_NDV=2|4 pins.
  void tune_gdn_ndv_(int n);
  const metal_compute::ComputeFunction& gdn_step_fn_(bool gdn4) const
  {
    return !gdn4 ? _fn_gdn_step
                 : (_gdn_ndv == 2 ? _fn_gdn_step_ndv2 : _fn_gdn_step_ndv4);
  }
  unsigned gdn_step_ys_(bool gdn4, int Dv) const
  {
    return !gdn4 ? (unsigned)Dv
                 : (unsigned)(Dv / (_gdn_ndv == 2 ? 2 : 4));
  }
  // THE PREFILL'S DELTANET RECURRENCE IN CHUNKS on the matrix cores
  // (gdn_chunk_nax.metal: MLX's gated_delta_fused_nax, 16 rows a chunk,
  // the WY inverse and the output's products split hi + lo so the f32
  // operands keep their bits). A piece of at least _gdn_chunk_min rows
  // takes it (VPIPE_QWEN_GDN_CHUNK_MIN; 0 never); a verify's or a replay's
  // rows never do -- they must be decode rows, and the chunked form is the
  // recurrence's algebra, not its rounding. Not on an M4: MLX's 8-row
  // simdgroup-matrix twin (qwen3_5_gated_delta_chunk8_f16) measured 1.45x
  // SLOWER there than ndv4.
  bool gdn_chunked_(int n) const
  {
    return _fn_gdn_chunk16.valid() && _gdn_chunk_min > 0 &&
           n >= _gdn_chunk_min;
  }
  int _gdn_chunk_min = 64;
  int _gdn_ndv = 4;         // tune_gdn_ndv_'s answer
  bool _gdn_ndv_tuned = false;
  static constexpr int kMmaBand = 4096;
  // tune_mma_band_'s answers by row bucket (up to 6144, past it): -1 not
  // measured, 0 whole, else the band.
  int _mma_band[2] = {-1, -1};

  // ---- Mixed-precision affine (OptiQ) dispatch ------------------------
  // Dequant ONE affine projection part (`bits` 4 or 8, group 64) into the
  // shared f16 scratch _w_deq at element offset `dst_off`, for a fused
  // prefill GEMM (heterogeneous-bit parts share one f16 scratch, then a
  // single dense_gemm_ -- the affine twin of kdequant_).
  void adequant_(metal_compute::ComputeEncoder& enc,
                 const metal_compute::SharedBuffer& w,
                 const metal_compute::SharedBuffer& s,
                 const metal_compute::SharedBuffer& b, int bits,
                 std::size_t dst_off, int N, int K);
  // Prefill a single affine projection (M rows): adequant the whole weight
  // into _w_deq then a dense f16 GEMM (matrix-core on M5). The affine twin
  // of kqmm_; used for the standalone o/out/down/gate/up projections.
  void aqmm_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer& s,
             const metal_compute::SharedBuffer& b, int bits,
             const metal_compute::SharedBuffer& x,
             const metal_compute::SharedBuffer& y, int K, int N, int M);
  // Affine-4bit-g32 prefill twins (the Q4_K->affine repack path): dequant the
  // repacked weight into _w_deq (at dst_off for the fused q|k|v path), and the
  // standalone projection prefill (adequant_g32 + dense GEMM).
  void adequant_g32_(metal_compute::ComputeEncoder& enc,
                     const metal_compute::SharedBuffer& w,
                     const metal_compute::SharedBuffer& s,
                     const metal_compute::SharedBuffer& b,
                     std::size_t dst_off, int N, int K);
  void aqmm_g32_(metal_compute::ComputeEncoder& enc,
                 const metal_compute::SharedBuffer& w,
                 const metal_compute::SharedBuffer& s,
                 const metal_compute::SharedBuffer& b,
                 const metal_compute::SharedBuffer& x,
                 const metal_compute::SharedBuffer& y, int K, int N, int M);
  // Batched (multi-branch) decode over a repacked Q4_K projection: loops the
  // affine g32 qmv per branch row (mirrors kqmv_batch_'s looped fallback).
  void amv_g32_batch_(metal_compute::ComputeEncoder& enc,
                      const metal_compute::SharedBuffer& w,
                      const metal_compute::SharedBuffer& s,
                      const metal_compute::SharedBuffer& b,
                      const metal_compute::SharedBuffer& x,
                      const metal_compute::SharedBuffer& y, int K, int N,
                      int M, int ystride, int yoff);

  // ---- MTP head (Multi-Token Prediction drafter) ----------------------
  // A bundled mtp.safetensors: the eh-fusion `fc` ([H, 2H], dense f16) +
  // pre-fc norms for the embedding and the carried hidden, ONE full-attention
  // decoder layer (same shape as a main full-attn layer; 4-bit affine), and a
  // final norm before the SHARED lm_head. Drives mtp_decode's drafter:
  //   combined = fc( [ norm_e(embed(tok)) | norm_h(h_prev) ] )   ([2H] -> [H])
  //   h_mtp    = mtp_layer(combined)         (own KV; local per-round positions)
  //   draft    = argmax(lm_head(mtp_norm(h_mtp)))
  // The MTP layer attends in its OWN small paged context (_mtp_ctx, reset each
  // round), so it never perturbs the main model's KV. All linears here are
  // 4-bit affine (uniform) regardless of the main model's mixed precision.
  struct MtpHead {
    // Its context's one page, in tokens: the prompt it is seeded with (at
    // most the newest three quarters of a page) and the decode after it.
    // 2048 had left a 4k prompt's seed 16 slots of room, so a few rounds
    // in, the overflow wiped it -- prompt and all -- and the head drafted
    // from the decode alone. 4 KB a token on the 27B (32 MB).
    static constexpr int kCtxTokens = 8192;
    bool ok = false;
    Layer lyr;                                 // the full-attn decoder layer
    // The eh-fusion fc, [H, 2H], split at load into its embedding/hidden
    // halves (each [H, H], contiguous): combined = fc_e @ norm_e(emb) +
    // fc_h @ norm_h(hidden). Splitting avoids interleaving the two normed
    // inputs into a [n, 2H] buffer (rms can't write a strided sub-row).
    // Dense (fc_e, fc_h), or -- an affine drafter's, fc_bits its width --
    // the halves' codes, scales and biases (fc_e*, fc_h*); mtp_fc_ runs
    // either.
    metal_compute::SharedBuffer fc_e, fc_h;
    metal_compute::SharedBuffer fc_ew, fc_es, fc_eb, fc_hw, fc_hs, fc_hb;
    int fc_bits = 0;
    // Matrix cores: the head's width's dequant (affine_dequant_w<bits>g64)
    // for the prompt seed's thousands of rows (head_qmm_).
    metal_compute::ComputeFunction deq;
    metal_compute::SharedBuffer prenorm_e;     // pre_fc_norm_embedding [H]
    metal_compute::SharedBuffer prenorm_h;     // pre_fc_norm_hidden    [H]
    metal_compute::SharedBuffer final_norm;    // mtp.norm [H]
    std::unique_ptr<ContextManager> ctx;       // 1 full-attn layer
    ContextId cid;
    metal_compute::SharedBuffer pgt;           // MTP-ctx page table
    // Optional 4-bit affine DRAFT lm_head (group 64), requantized at load from
    // the 8-bit tied embed. Read by the MTP draft's vocab GEMV ONLY (the
    // verifier keeps the 8-bit head), halving its bandwidth -- the draft is
    // verify-corrected so the output stays exact. Empty => use the 8-bit head.
    metal_compute::SharedBuffer dlm_w, dlm_s, dlm_b;
    bool draft_head = false;
  };
  MtpHead _mtp;
  // Last-position pre-final-norm hidden of the most recent prefill / verify
  // forward [H] -- the main-model hidden the MTP drafter consumes.
  metal_compute::SharedBuffer _mtp_h;
  std::function<void(int, int)> _prefill_progress;
  // MTP prefix seed (opt-in, _mtp_seed_enabled): the last text prefill's
  // per-position POST-final-norm main hiddens [s, H] (f16) + its token ids, so
  // mtp_decode can populate the MTP head's self-attention KV with the prompt
  // before drafting -- the drafter then attends over the whole prompt, not just
  // the decode tail (closes the draft-accept gap vs a full-history runtime).
  // Captured by prefill() when enabled; set _valid; mtp_seed_prefix_ consumes
  // them (without clearing, so repeated decodes from one prefill seed
  // identically). Empty / !_valid (multimodal prefill, no MTP head, seed
  // disabled, or VPIPE_MTP_NO_SEED) => no seed.
  metal_compute::SharedBuffer _mtp_prefix_h;
  std::vector<std::int32_t> _mtp_prefix_ids;
  int _mtp_prefix_len = 0;
  bool _mtp_prefix_valid = false;
  // Gate for capture+seed (set_mtp_prefix_seed). Default OFF: prefill pays
  // nothing unless a stage opts in; realtime-vqa keeps it off.
  bool _mtp_seed_enabled = false;

  // Per-(linear/GDN layer) cache of the verify's GDN recurrent-step INPUTS:
  // the conv input qkv [maxK, Cd] (f16) and g / beta [maxK, Hv] (f32). The
  // main batched verify writes these (free -- it just retargets the GDN scratch
  // to per-layer buffers), so a partial accept can re-advance ONLY the GDN
  // recurrent state (conv1d -> qk_norm -> gdn_step over the kept tokens, from
  // the round's S0 snapshot) instead of re-forwarding the whole main model.
  // Indexed in linear-layer order (same order as the snapshot's glayers).
  // Allocated once per mtp_decode and reused across rounds.
  struct GdnVerifyCache {
    std::vector<int>                         layers;
    // `qkv` holds each row's pre-conv qkv, or -- `full`, the forward ran
    // the fused layer (qwen3_5_gdn_prework / step_norm_gate) -- the in-
    // projection's whole row (qkv | z | a | b), so the replay runs those
    // same two kernels on the same bytes.
    std::vector<metal_compute::SharedBuffer> qkv, gbuf, betabuf;
    bool                                     full = false;
  };

  // What the DFlash decode adds to mtp_verify_chunk_.
  struct VerifyOpts {
    // Encoded FIRST in the verify's encoder, before the layer stack: the
    // previous round's GDN replay, the drafter's ingest + draft, and the
    // embed gather that fills `x` from the drafted ids -- so a whole round
    // is one command buffer.
    std::function<void(metal_compute::ComputeEncoder&)> prologue;
    // Snapshot the residual stream after each of these layers into `taps`
    // [tap_layers.size()][n][H], layer-major (HF hidden_states[L + 1]).
    const std::vector<int>*            tap_layers = nullptr;
    const metal_compute::SharedBuffer* taps = nullptr;
    // GDN batched over the n rows, reading ring slot 0 and writing slot 1,
    // with the step inputs captured into the gcache for a replay of the
    // kept prefix (encode_gdn_replay2_). Needs the ring on (depth >= 1).
    bool gdn_ring2 = false;
    // Penalised sampling: the per-position seen-sets [n][vocab], written
    // on the GPU by the prologue (seen_rows_from_ids), in place of the
    // host's _mtp_seen_rows.
    const metal_compute::SharedBuffer* seen_rows = nullptr;
    // The MTP head's THIRD chained application (depth 3, with mtp_preds2):
    // its drafts at each row. Not under Leviathan-Chen (no third q).
    std::vector<std::int32_t>* mtp_preds3 = nullptr;
    // A backbone's own head (ACE-Music's stage rows): the final-normed
    // rows [n, H] handed here, in the verify's encoder, in place of the
    // model's head, sampling and MTP head (preds come back empty).
    std::function<void(metal_compute::ComputeEncoder&,
                       const metal_compute::SharedBuffer&)>
        hidden_rows;
  };

  // Re-advance every GDN layer from ring slot 0 to slot 1 over the first
  // `keep` rows of the last verify's captured inputs (gc): the partial-
  // accept half of VerifyOpts::gdn_ring2, encoded into the caller's
  // encoder. Same kernels, same inputs -> the state a keep-row verify
  // would have left. The caller advances the ring cursor afterwards.
  void encode_gdn_replay2_(metal_compute::ComputeEncoder& enc, ContextId cid,
                           int keep, const GdnVerifyCache& gc);
  // The speculative verify's scratch, kept across calls: slot `slot`, at
  // least `bytes`. A fresh set every round left an M5 Ultra's GPU idle
  // ~5.5 ms before the round's first command buffer could start (the
  // driver mapping and zeroing their pages), against ~35 ms of work. A
  // verify waits for its buffers before it returns, so the next one finds
  // them idle. Slots 0..39 and 42.. the verify's, 40..41 the replay's it
  // encodes.
  const metal_compute::SharedBuffer& verify_scratch_(std::size_t slot,
                                                     std::size_t bytes);
  std::deque<metal_compute::SharedBuffer> _vscratch;
  metal_compute::SharedBuffer _vnone;   // the empty one a slot not used binds
  // The verify's clocks, per model (two models verify on two threads).
  struct VerifyStats {
    // VPIPE_MTP_VPROFILE: main forward / verifier head / MTP head, each
    // segment committed, waited for and timed.
    double vp_main = 0.0, vp_vhead = 0.0, vp_mtp = 0.0;
    long   vp_n = 0;
    // VPIPE_DFLASH_PROFILE: scratch made, encoded, committed + waited.
    double alloc = 0.0, enc = 0.0, wait = 0.0;
    long   n = 0;
    // VPIPE_MC_GPU_TIME=2: each verify's entry and its wait's return, on
    // CommandStream::host_seconds' clock; the newest kMaxMarks kept.
    static constexpr std::size_t kMaxMarks = 65536;
    std::vector<std::pair<double, double>> marks;
  };
  VerifyStats _vstats;
  // The verifier's lm_head is being encoded (VPIPE_VERIFY_SKIP: "head").
  bool _vs_head = false;
  // set_row_hashes: the hashes, and the verifier's rows copied before the
  // MTP head reuses its logits buffer.
  bool _row_hash_on = false;
  std::unordered_map<std::uint64_t, std::uint64_t> _row_hashes;
  metal_compute::SharedBuffer _row_hash_buf;
  void note_row_hash_(ContextId cid, int pos, const void* row,
                      std::size_t bytes);
  // The speculative loops' command stream (one queue), kept across
  // rounds: on a NEW queue the driver spent ~5.5 ms on a round's first
  // command buffer before the GPU could start it (an M5 Ultra; ~0.05 ms
  // on the buffers after it), the GPU idle meanwhile -- every round, as
  // the verify made a stream a call. The synchronous decode steps take
  // it too (decode_step_fast, forward, decode_batched_step), which made a
  // queue a token. Each user commits and waits before the next encodes,
  // so they never share an open buffer.
  metal_compute::CommandStream& spec_stream_();
  // The RMSNorm kernel for a row of Hd at these byte offsets: the vector
  // one (rms_norm_vec_f16) for a hidden-size row -- 1024 <= Hd <= 8192,
  // Hd % 4 == 0, 8-byte aligned -- else rms_norm_fast_f16 (a head's, which
  // must match decode's rms_rope). Every norm of the model's goes through
  // here, so decode, verify and prefill reduce alike.
  // VPIPE_QWEN_RMS_VEC=0: always the scalar one.
  const metal_compute::ComputeFunction& rms_fn_(int Hd, std::size_t xoff,
                                                std::size_t yoff) const;
  metal_compute::ComputeFunction _fn_rms_vec;
  metal_compute::CommandStream _spec_stream;
  // The GDN q|k L2 norms of `heads` q heads at qoff and as many k heads
  // right after them (koff), in place: one fused dispatch
  // (qwen3_5_gdn_qk_norm, as decode runs it) where k follows q, else the
  // two weighted RMS norms. Every multi-row GDN path calls this -- the
  // verify and both replays -- so a replayed state is the verify's.
  void encode_gdn_qk_norm_(metal_compute::ComputeEncoder& enc,
                           const metal_compute::SharedBuffer& buf,
                           std::size_t qoff, std::size_t koff,
                           int heads) const;

  // ---- DFlash state ----
  // The adaptive round length (dflash_decode with block 0): what a round
  // of each candidate length COSTS on this machine (an EMA of its wall
  // time) against what it YIELDS (the acceptance of draft i given every
  // draft before it accepted), picking the length with the most tokens a
  // millisecond. Kept across decodes; reset on attach. Verifying a row
  // costs nearly a decode step on a GPU without matrix cores and a
  // fraction of one with them, so the answer is the machine's, not the
  // drafter's.
  struct DFlashTuner {
    std::vector<int>    cand;      // candidate lengths, ascending
    std::vector<double> cost;      // EMA ms a round, per candidate
    std::vector<int>    seen;      // rounds measured, per candidate
    std::vector<long>   reach;     // per draft position i (index i)
    std::vector<long>   hit;
    long                rounds = 0;
    int                 last = -1; // candidate index of the last pick
    void reset(int trained);
    int  pick(int budget);         // a length <= budget, >= 1
    void record(int L, double ms, int run);
    double expect(int L) const;    // tokens a round of length L yields
  };
  DFlashTuner _dflash_tuner;
  std::unique_ptr<MetalDFlashDrafter> _dflash;
  // A hyper-connection model's drafter taps (attach_dflash): layer L's
  // output averaged over its streams (Qwen3.8-Flash-Next's DFlash 2, its
  // capture as sglang's patch reads it), or the MIXED ROW layer L + 1's
  // attention reads (Qwen4's: the published drafter accepts more on it).
  bool _dflash_tap_mixed = false;
  // ...and the study's other rows (VPIPE_DFLASH_TAP): 2 the mixed row
  // layer L's MoE reads, 3 the one its attention reads.
  int _dflash_tap_mode = 0;
  // The target context the drafter's context cache describes; a prefill
  // or decode on another context resets it.
  ContextId _dflash_cid{};
  class DFlashHooks;                       // DFlashTarget over this model
  std::unique_ptr<DFlashHooks> _dflash_hooks;
  // Prefill rows worth tapping for the drafter: its widest window (every
  // row when a layer attends the full context).
  int dflash_tap_rows_(int n) const;
  // Point the drafter at `cid` (its own cache brought back); `fresh`:
  // the context starts over, so whatever the drafter kept of it goes.
  void dflash_bind_ctx_(ContextId cid, bool fresh = false);
  // An embedding / multimodal prefill on `cid`, which the drafter does
  // not tap: resets it when the prefill starts a fresh context.
  void dflash_untapped_(ContextId cid);

  // (The sibling mtp.safetensors is loaded inline in load(), reusing the same
  // weight reader + 4-bit qtri/fuse/interleave helpers as the main layers.)
  // Reset the MTP head's local KV context (a fresh drafting window per verify).
  void mtp_ctx_reset_();
  // Seed the MTP head's KV from the captured prefix (the last prefill's
  // positions): condition position t on (post-norm hidden_t, embed of the token
  // at t+1; the last seeded position uses `first_token`, the decode's first
  // token). KV-only (no attention/draft -- the written K/V is a pure projection
  // of each position's input, so it is bit-identical to running the full MTP
  // step), one command buffer. The caller resets the MTP ctx first. Tail-caps
  // to the MTP page (RoPE attention is shift-invariant, so a tail seeded at
  // slots 0.. keeps every relative distance). Returns the number of positions
  // seeded (0 if no prefix was captured). Called at mtp_decode start (persist).
  int mtp_seed_prefix_(std::int32_t first_token);

  // Direct quantized batched matmul y[m,N] = x[m,K] @ dequant_bits(w)^T,
  // reading the quantized weight ONCE across the m rows -- NO f16 dequant
  // scratch (unlike the prefill forward_chunk_, whose dequant-to-f16 moves ~9x
  // the bandwidth, ruinous at the tiny m of a speculative verify). 4-bit:
  // qmm_auto_ (qmv_batch MAXM=2 / qmv / steel by m). 8-bit: qmv (m==1) / steel
  // (_fn_qmm8; no 8-bit batched-GEMV). The MTP batched-verify chokepoint.
  void vqmm_(metal_compute::ComputeEncoder& enc, int m,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer& s,
             const metal_compute::SharedBuffer& b, int bits,
             const metal_compute::SharedBuffer& xin,
             const metal_compute::SharedBuffer& y, int K, int N);
  // An affine MTP-head projection over m rows: vqmm_, or -- from
  // _mma_min_m rows on matrix cores, the prompt seed's -- dequantized into
  // _w_deq for the dense matmul2d, as the prefill's projections are.
  void head_qmm_(metal_compute::ComputeEncoder& enc, int m,
                 const metal_compute::SharedBuffer& w,
                 const metal_compute::SharedBuffer& s,
                 const metal_compute::SharedBuffer& b, int bits,
                 const metal_compute::SharedBuffer& xin,
                 const metal_compute::SharedBuffer& y, int K, int N);
  // The MTP head's fc over m rows: fc_e @ ne into `out`, fc_h @ nh into
  // `tmp` (the caller adds them). Dense halves on dense_gemm_, affine ones
  // on head_qmm_.
  void mtp_fc_(metal_compute::ComputeEncoder& enc, int m,
               const metal_compute::SharedBuffer& ne,
               const metal_compute::SharedBuffer& nh,
               const metal_compute::SharedBuffer& out,
               const metal_compute::SharedBuffer& tmp);
  // Single-token flash-decode attention via the MLX sdpa_vector 2-pass kernels
  // (vec2 pass-1 + coalesced merge2), shared by the single-token decode, the
  // MTP per-draft verify loop, and the batched per-branch fallback. Writes the
  // [Hq,D] attention for query `q`+qoff (at global position `pos`) into
  // `out`+outoff via the shared _d_gqa_oacc/m/l scratch (serial per call).
  // Split = MLX block count (must be %32 for merge2).
  static int gqa_vec2_split(int pos) { return pos <= 8192 ? 128 : 256; }
  // env (VPIPE_QWEN_GQA_VEC2) override else the per-regime autotune for `pos`.
  bool gqa_vec2_on(int D, int pos) const;
  // Tuned #position-splits for `pos`'s regime (the GQA split coefficient is
  // autotuned jointly with the kernel); falls back to the heuristic on override.
  int  gqa_decode_split(int D, int pos) const;
  void encode_gqa_vec2_(metal_compute::ComputeEncoder& enc,
      const metal_compute::SharedBuffer& q, std::size_t qoff,
      const metal_compute::SharedBuffer& kp,
      const metal_compute::SharedBuffer& vp,
      const metal_compute::SharedBuffer& out, std::size_t outoff,
      int pos, float scale, int D, int Hq, int Hkv,
      int page_tokens, int n_pages,
      const metal_compute::SharedBuffer& pgtab, std::size_t pgoff);
  // The decode GQA attention KERNEL SET (vec2/kbl, paged, f16/bf16): owns its
  // member kernels + partial scratch, autotunes kernel+split per machine/regime
  // at load, and exposes the unified dispatch() the decode sites tap into. The
  // model no longer carries the kernel selection / autotune / dispatch itself.
  DecodeGqaAttnSet _decode_set;
  // The prefill GQA attention set (steel/flash/qtile/scalar/mma): picks the
  // member per query-count regime at load (discovers the steel/flash crossover
  // per GPU). The prefill site taps its dispatch().
  PrefillGqaAttnSet _prefill_set;
  // Debug-log (via the session delegate) the resolved decode-attn kernel per
  // regime at load. No-op without a session or a vec2/kbl-capable model.
  void log_decode_attn_choice_() const;
  // MTP batched verify (direct-quantized), with the MTP head FUSED in. One
  // forward over the n drafts: the main model's weight-bound matmuls run as
  // direct quantized batched-GEMV (vqmm_), causal multi-token attention, and
  // batched GDN (in-place; the caller snapshots/restores it for partial-accept
  // rollback). Fills `preds` (the main model's per-position greedy argmax) and
  // leaves each position's pre-final-norm hidden in `x`. When `mtp_preds` is
  // non-null the MTP head ALSO runs in the SAME command buffer -- it consumes
  // each position's main hidden + the embedding of that position's main pred
  // and emits the next-next-token draft (the "verify is a decode step that
  // also drafts" fusion, so no separate mtp_draft_ forward is needed). Returns
  // false on append failure. Mixed-precision only (the de-fused weights).
  // mtp_preds2 (optional, depth-2): chain a SECOND MTP application from the
  // depth-1 MTP hidden + draft, in the SAME command buffer (a second window
  // appended to the MTP ctx). Fills the depth-2 next-next-next-token drafts.
  // `rope_delta` is added to the main model's RoPE position (the verify token's
  // KV slot) so a post-multimodal decode uses the mROPE-advanced position while
  // attention masking still keys off the true KV slot; 0 for sequential text.
  // `sp` drives the per-position decision (greedy argmax or, for speculative
  // sampling, a sampled token); when sampling, position k is seeded by its
  // absolute KV slot via `seed_slot0` (the seq_len at decode start) so it is
  // byte-identical to decode_pipelined's per-step seed for that slot.
  bool mtp_verify_chunk_(ContextId cid, const metal_compute::SharedBuffer& x,
                         int n, std::vector<std::int32_t>* preds,
                         std::vector<std::int32_t>* mtp_preds = nullptr,
                         std::vector<std::int32_t>* mtp_preds2 = nullptr,
                         int rope_delta = 0, const GpuSamplerParams& sp = {},
                         int seed_slot0 = 0, GdnVerifyCache* gcache = nullptr,
                         bool lc_mode = false, bool gdn_ring = false,
                         const metal_compute::SharedBuffer* mtp_cond = nullptr,
                         const std::function<
                             void(metal_compute::ComputeEncoder&)>&
                             pre_commit = {},
                         const VerifyOpts* vo = nullptr);

  // Partial-accept GDN rollback. With every linear layer's conv/ssm recurrent
  // state restored to the round's S0 snapshot, replay conv1d -> qk_norm ->
  // gdn_step for the first `keep` tokens from the verify's cached GDN inputs
  // (gc), advancing each layer's state to S_keep. Reuses the exact GDN kernels
  // on the exact inputs, so the recurrent state is bit-identical to a fresh
  // keep-token forward (token-exact). GDN-only -- no attention / projections /
  // lm_head -- so it replaces the full main-model re-forward the partial accept
  // used to pay.
  void gdn_replay_(ContextId cid, int keep, const GdnVerifyCache& gc);

  // ---- Per-layer weight builder (shared by load() and streaming) -------
  // The dtype / fuse / interleave helpers that turn one layer's checkpoint
  // tensors into the buffer layout a Layer holds. Defined in the .cc.
  //
  // It is an OBJECT rather than a block of lambdas inside load() for one
  // reason: with Config::stream_layers, layers are built from the PREFILL
  // forward, long after load() has returned -- and the point of streaming
  // is that a streamed layer is built by the same code as a resident one.
  // Two loaders kept in lockstep by hand is exactly how a checkpoint gets
  // read one way in one mode and another way in the other.
  struct LayerLoad;
  friend struct LayerLoad;
  // Retained only while streaming (it holds the loader's context); a
  // preloading load drops it once the stack is built.
  std::unique_ptr<LayerLoad> _lload;
  bool build_layer_(int L);      // build _layers[L] from the weight set
  void free_layer_(int L);       // drop its buffers, keeping is_full
  // False on a layer-streamed model, reporting the reason once: the decode
  // encoders read the layer stack directly, and only the pinned prefix is
  // built. load() already refuses stream_layers for anything with an
  // lm_head; this closes the backbone-only-but-decoding hole (MOSS-style
  // host-fed decode) loudly rather than with zeros.
  bool stream_decode_ok_();
  bool _stream_layers = false;
  int  _pinned_layers = 0;       // leading layers kept resident
  bool _stream_decode_warned = false;   // decode-on-streamed, reported once

  // Raw-source layers (metal-qwen-raw-layers.cc). RawLayer is one layer's
  // raw checkpoint tensors plus the products built from them; RawStream
  // owns the slots, the residency policy and the wired-pool window.
  struct RawLayer;
  struct RawStream;
  struct HybLayout;
  struct NvLayout;
  friend struct RawStream;
  std::unique_ptr<RawStream> _rs;
  bool _raw = false;
  bool _raw_quant = false;
  bool _raw_pack = false;    // the source is an affine w8g64 pack
  bool _raw_nv = false;      // the source is NVFP4, served per build
  static bool raw_eligible_(const Config& c);
  // An NVFP4 dense stack's slot layout (metal-qwen-raw-layers.h), off the
  // checkpoint alone: false unless every layer under `layer_prefix` holds
  // its seven projections in NVFP4 of one spelling throughout, each a
  // multiple of 256 inputs, an AWQ scale on o_proj / down_proj at most.
  static bool nv_layout_(const MetalLlamaWeights& wts,
                         const std::string& layer_prefix, int n_layers,
                         NvLayout* out);
  // An NVFP4 `c` the raw path serves over `wts`: a layout whose shapes
  // are the config's.
  static bool nv_servable_(const MetalLlamaWeights& wts, const Config& c);
  // Whether `wts` stores the stack of `c` in NVFP4 (its first MLP gate).
  static bool nvfp4_stack_(const MetalLlamaWeights& wts, const Config& c);
  // An affine w8 group-64 pack whose layers a RawStream can stream: every
  // projection a (u32 codes, scales, biases) triple of one width that a
  // refill can place, and a hidden size whose rows copy in 32-bit words.
  static bool pack_streamable_(const MetalLlamaWeights& wts, const Config& c);
  // A HYBRID stack's slot layout (metal-qwen-raw-layers.h), off the
  // checkpoint alone: false unless every layer under `layer_prefix` is a
  // gated-DeltaNet or a full-attention one in float, at least one of each
  // kind's tensors in place, its small tensors one shape throughout.
  static bool hyb_layout_(const MetalLlamaWeights& wts,
                          const std::string& layer_prefix, int n_layers,
                          HybLayout* out);
  // A hybrid `c` the raw path serves over `wts`: a layout, with the
  // config's layer kinds and fused widths.
  static bool hyb_servable_(const MetalLlamaWeights& wts, const Config& c);
  metal_compute::SharedBuffer raw_read_(const std::string& name);
  // A raw tensor as the resident load DERIVES it: widened to f32 (A_log,
  // dt_bias), or a zero-centred norm with its 1 folded in.
  metal_compute::SharedBuffer raw_read_f32_(const std::string& name);
  void raw_fold_one_(metal_compute::SharedBuffer& b);
  // Buffers adopt_trunk() took. A deque, so a reference handed out stays
  // valid as more arrive.
  std::deque<metal_compute::SharedBuffer> _trunk_extra;

  std::vector<Layer> _layers;
  metal_compute::SharedBuffer _embed_w, _embed_s, _embed_b;   // tied lm_head
  metal_compute::SharedBuffer _lm_w, _lm_s, _lm_b;            // untied (9B)
  metal_compute::SharedBuffer _final_ln;
  metal_compute::SharedBuffer _inv_freq;                      // [rotary_dim/2]
  // Constant weight vectors [gdn_k_dim] for the GDN q/k RMS-no-weight via
  // rms_norm_f16: q uses inv_scale^2, k uses inv_scale (inv_scale=1/sqrt(Dk)).
  metal_compute::SharedBuffer _gdn_qscale, _gdn_kscale;
  bool _tied = true;
  // Native k-quant (GGUF Q4_K_M etc.): heterogeneous per-tensor quant
  // (q4_K/q5_K/q6_K), no requant. Set at load when the weights are a
  // qwen35 GGUF; selects the kqmv_/kqmm_ dispatch + the q6_K embed/lm_head.
  bool _kquant = false;
  // GDN value-head order. llama.cpp writes every v-head-indexed GDN tensor
  // (the v slice of in_proj_qkv, in_proj_z, in_proj_a/b, A_log, dt_bias,
  // the v slice of conv1d, and out_proj's input columns) STRIDED --
  // v-head j*Hk+k belongs to key head k -- where HF/safetensors groups
  // them contiguously (v-head k*(Hv/Hk)+j belongs to key head k). The GDN
  // step kernel takes a negative Hk to switch to the strided mapping, so
  // a GGUF is consumed in its own order rather than repacked.
  //
  // This is a property of the FILE FORMAT, not of the quantization: it
  // holds for a k-quant GGUF and an all-Q8_0 one alike, and the Q8_0 one
  // is repacked to affine so it is not `_kquant`. Keying the flag off
  // _kquant (as this did) therefore ran an all-Q8_0 checkpoint's strided
  // weights through the contiguous mapping -- every v-head paired with
  // the wrong key head. MEASURED on Qwen3.8-27B Q8_0: layer-0 residual
  // 0.196 rel vs the same model quantized from HF, against 0.011 for the
  // Q4_K_M sibling that got the strided flag.
  bool _gdn_strided_v = false;
  // A ModelOpt NVFP4 checkpoint run natively: every NVFP4 linear (the
  // projections, the untied head) on the k-quant route as KQ::kNVFP4, the
  // rest as the HF checkpoint holds it -- a bf16 token table gathered
  // dense (_kq_embed_dense), zero-centred norms given their +1, the GDN in
  // its own (contiguous) value order. Set with _kquant.
  // VPIPE_NVFP4_DENSE=1 runs the same checkpoint on the dense path instead,
  // every NVFP4 weight dequantized to the compute dtype at load: the
  // reference the native route is held to (3.5x the memory).
  bool _nvfp4 = false;
  // The k-quant route's token table is dense f16 (NVFP4's bf16 one), not a
  // raw k-quant table: gathered by embed_gather_f16.
  bool _kq_embed_dense = false;
  // The gated-DeltaNet q / k normalization's eps, inside rsqrt(sum / Dk +
  // eps) (MLX's rms form; the reference's l2norm adds its eps to the SUM).
  float _gdn_qk_eps = 1e-6f;
  VisitHook _visit_hook;   // set_visit_hook
  // PRISM HADAMARD v1 (Ternary-Bonsai 2's GGUF; GgufQwen35Converter's
  // prism.hadamard.* tensors): every ternary projection was trained on a
  // ROTATED input, x' = H (s . x) -- H the normalized Sylvester Hadamard
  // per block of 1024 of the input, s per-width signs -- and the token
  // table holds the inverse, h = s . (H z). So each such projection's
  // input is rotated first (prism_rows_; f32 inside, one rounding), the
  // gathered text rows are taken back, and a GDN layer's dense a|b
  // (which read the plain input in the file) are rotated ONCE at load so
  // the whole in_proj reads one rotated row. _prism_grouped: the
  // out_proj kept the training's grouped v-head order while the rest of
  // the file is tiled (gdn_v_grouped), so its input is permuted as it is
  // rotated.
  bool _prism = false;
  bool _prism_grouped = false;
  std::vector<std::pair<int, metal_compute::SharedBuffer>> _prism_signs;
  metal_compute::ComputeFunction _fn_prism;
  // A GDN layer whose in_proj a|b are DENSE beside an affine q|k|v|z (the
  // ternary GGUF: alpha / beta stored bf16): iqw holds q|k|v|z (Cd + vald
  // rows), kqab the dense a|b [2 Hv, H].
  bool _ab_dense = false;
  // q6_K decode qmv tuning: the loaded qmv_q6k_v2 variant's NSG (simdgroups/
  // threadgroup) and rows-per-threadgroup (RPS*NSG). Tuned to r2n8 (nsg=8,
  // rpt=16); fallbacks set nsg=2/rpt=8. Used by kqmv_'s q6_K dispatch.
  int _q6k_nsg = 2;
  int _q6k_rpt = 8;
  // Mixed-precision affine (mlx-optiq): some linear weights are 4-bit, some
  // 8-bit, in one checkpoint (per-tensor sensitivity quant). Set at load by
  // probing the on-disk packed-weight shapes; selects the per-tensor
  // de-fused affine dispatch (Layer.*_bits + the separate triples) instead
  // of the fused single-bit-width path. Mutually exclusive with _kquant.
  bool _mixed = false;
  // Unquantized dense f16 (raw-HF bf16 checkpoint, narrowed to the compute
  // element at load): each linear is a plain [N,K] f16 weight in the same
  // fused/interleaved *w slot, with its *s/*b triples left EMPTY. The forward
  // dispatches the dense GEMM/GEMV when the scales buffer is empty. Mutually
  // exclusive with _kquant / _mixed / is_moe().
  bool _dense = false;
  // A _dense MoE whose ROUTED experts are block-FP8 per expert -- E4M3 codes
  // with one f32 scale per 128x128 block, under mlp.experts.<e>.{gate,up,
  // down}_proj.weight + .weight_scale_inv (Fish Audio Drama 3). The slabs
  // keep the codes (eguw [E,2I,H] gate/up rows interleaved, edw [E,H,I]) and
  // egus / eds the block scales (x256, see dense_moe_gather_swiglu_fp8);
  // everything else in the layer is the plain dense path's.
  bool _fp8_experts = false;
  // Config::expert_cache_bytes engaged: the routed experts live in _xc
  // (slots of the same layout as the resident slabs, which stay empty),
  // read through _xranges (an MLX checkpoint's stacked tensors) or the
  // per-expert tensors; the rest of the model wired through _xwire.
  bool _xstream = false;
  int _x_gb = 4, _x_db = 4;          // affine gate|up / down widths
  int _x_group = 64;                 // ...and their group
  // A llama.cpp GGUF's own files (Qwen3.8-Flash-Next, `qwen4exp`): the
  // routed experts and the n-gram table are read from them by pread, the
  // experts converted to the cache's affine layout as they fill
  // (gguf-qwen4exp.h). Declared ahead of the cache and the PLE so it
  // outlives their readers.
  struct GgufSrc {
    std::optional<GgufFile> g;
    std::vector<int> fd, fd_nc;   // a file each; the second F_NOCACHE
    ~GgufSrc();
  };
  std::unique_ptr<GgufSrc> _gguf_src;
  GgufSrc* gguf_src_(std::string* err);
  // A GGUF's routed experts IN THEIR OWN BLOCKS (qwen_moe_native.metal,
  // ops/ggml_native.h): the cache's slots hold each expert's gate, up and
  // down slabs as the file has them (parts 0, 1, 2, _x_cw[k] bytes a slot),
  // each layer's ggml types in _x_types. VPIPE_QWEN_GGUF_NATIVE=0: widened
  // to affine codes as they are read, as before.
  bool _x_native = false;
  // UNQUANTIZED routed experts (Qwen4's release, Layer::e_dense): the
  // cache's slots hold an expert's split gate|up and its down as the file
  // stores them (parts 0 and 1), read in the compute dtype.
  bool _x_dense = false;
  std::vector<std::array<std::uint32_t, 3>> _x_types;
  long _x_cw[3] = {0, 0, 0};
  metal_compute::SharedBuffer _x_native_tab;
  metal_compute::ComputeFunction _fn_xn_sw, _fn_xn_dn, _fn_xn_gs, _fn_xn_gd;
  // ...a decode step's and a verify's MoE in two launches over them
  // (qwen_native_moe_up_fused / _down_fused), the block types pinned as
  // function constants: one pair a (gate, up, down) type triple, key
  // gate | up << 8 | down << 16.
  metal_compute::ComputeLibrary _lib_xn;
  // ...and a prefill's grouped GEMMs on the matrix cores
  // (qwen_moe_native_nax: 64-row items, the types pinned likewise; null
  // off matrix cores or where one did not build).
  metal_compute::ComputeLibrary _lib_xn_nax;
  struct XnFused {
    metal_compute::ComputeFunction up, down;
    metal_compute::ComputeFunction nax_up, nax_down;
  };
  std::unordered_map<std::uint32_t, XnFused> _xn_fused;
  // Whether every routed-expert stack of the GGUF at `dir` is one the
  // native kernels read (and the shapes they take); its types by layer.
  static bool gguf_native_experts_(
      const std::string& dir, int layers, int H, int I,
      std::vector<std::array<std::uint32_t, 3>>* types,
      const std::string& head = {});
  std::unique_ptr<MoeExpertCache> _xc;
  // EVERY EXPERT IN PLACE (MoeExpertCache::fill_in_place): layer L's
  // experts at slot L * n_experts of each pool, so a step binds the pools
  // there (_x_views[L * parts + k]) and the routes' ids are the slots --
  // no turn, no read-ahead, no handshake.
  bool _x_ident = false;
  std::vector<metal_compute::SharedBuffer> _x_views;
  std::unique_ptr<SafetensorsRanges> _xranges;
  std::unique_ptr<WiredPool> _xwire;
  // The buffers _xwire charged to the pool, by contents: unwired through it
  // as the model goes. (The rest of what is wired came with the load, and
  // is the model manager's to give back.)
  std::unordered_set<const void*> _x_wired;
  // Every buffer wire_for_experts_ wires, the cache's pools last.
  void each_expert_wire_(
      const std::function<void(metal_compute::SharedBuffer&)>& fn);
  // READING AHEAD (a decode step, a verify's few rows): the next layer's
  // router logits over this layer's input, a row each, and the experts
  // they rank highest -- up to _x_ahead a row, which the cache reads
  // behind this step (0: off).
  metal_compute::SharedBuffer _x_pred_logits;
  std::vector<std::int32_t> _x_rank, _x_ord;
  int _x_ahead = 0;
  bool _xc_failed = false;
  static int x_ahead_rows_();
  // The host's part of a cached layer's turn: the next layer's likeliest
  // experts ranked off its router's logits (`pred`, [M, E] in the compute
  // dtype; aw a row), then the cache's resolve of the M * top_k picks
  // `ids` into `slots` (in place allowed). `why` set: the turn failed
  // before it (reported, the slots zeroed: in bounds).
  void x_resolve_(int Lx, int M, int aw, const std::int32_t* ids,
                  const std::uint16_t* pred, std::int32_t* slots,
                  std::string why);
  // THE CACHE'S TURN AS A HANDSHAKE (gpu-host-handshake.h): a decode
  // step's or a few rows' (a batched step, a verify) per-layer resolve
  // INSIDE the running command buffers -- the picks and the next layer's
  // router logits out through a mailbox, the slots back into the ids, the
  // layer's buffer committed, the host answering at most kXhsAhead turns
  // behind what it has encoded -- not a commit and wait a layer. A forward
  // opens a run (xhs_begin_) and drains it at its end (xhs_end_); one the
  // GPU gave up a wait in is REDONE with commits from the state it found:
  // its linear layers' state written out of place (xhs_ring_), its input
  // rows saved (xhs_rows_). VPIPE_QWEN_HANDSHAKE=0 is the A/B.
  struct XhsTurn {
    int L, M, aw;
    std::uint32_t seq;
  };
  struct XhsRun {
    MetalQwenModel* m = nullptr;
    std::vector<XhsTurn> turns;
    std::size_t served = 0;
    bool lost = false, open = false;
    // a run left open (a forward that failed half-way) lets every wait
    // pass and stops the heartbeat
    ~XhsRun();
  };
  static constexpr int kXhsRows = 8;
  static constexpr std::size_t kXhsAhead = 4;
  bool _xhs_ok = false;
  std::uint32_t _xhs_spins = 0;
  metal_compute::ComputeFunction _fn_xhs;
  // the control words, the mailboxes out / in, a forward's input rows
  metal_compute::SharedBuffer _xhs_f, _xhs_bo, _xhs_bi, _xhs_x0;
  std::unique_ptr<host_handshake::Heartbeat> _xhs_beat;
  XhsRun* _xhs_run = nullptr;   // the open run (encode_moe_mlp_'s)
  bool _xhs_redo = false;       // a redo's forward: commits as before
  int _xhs_drop = -1, _xhs_drop_every = 0;
  std::uint64_t _xhs_turns = 0;   // served, for _xhs_drop_every
  int _xhs_redos = 0;
  bool setup_handshake_(std::string* err);
  bool xhs_begin_(XhsRun& r, int rows);
  void xhs_turn_(metal_compute::ComputeEncoder& enc, int Lx, int M, int aw,
                 const metal_compute::SharedBuffer& eid);
  void xhs_serve_(XhsRun& r, std::size_t upto);
  bool xhs_end_(XhsRun& r);
  void xhs_abandon_(XhsRun& r);
  // A context's linear-layer state out of place for one forward: 0 when
  // it already is (the caller's GDN ring) or there is none, 1 when the
  // ring was turned on here (xhs_ring_off_ after the forward: `keep` the
  // state it wrote, else the one it found), -1 when it could not be.
  int xhs_ring_(ContextManager& cx, ContextId cid);
  void xhs_ring_off_(ContextManager& cx, ContextId cid, bool keep);
  // rows [rows, H] of `x` copied to _xhs_x0 (or back)
  void xhs_rows_(metal_compute::ComputeEncoder& enc,
                 const metal_compute::SharedBuffer& x, int rows,
                 bool restore);
  bool setup_expert_cache_(std::string* err);
  void wire_for_experts_();
  // ...or whose routed experts are GPTQ int4 per expert (qweight + scales,
  // symmetric, group 128: fishaudio/drama-3-int4), converted at load to the
  // affine w4 g64 slabs, so they take the affine MoE kernels (gather and
  // grouped) inside an otherwise dense model.
  bool _gptq_experts = false;
  // Rows from which a block-FP8 MoE takes the grouped steel GEMMs rather
  // than the per-pair gather (VPIPE_QWEN_MOE_FP8_GROUPED_MIN).
  int _fp8_grouped_min = 96;
  // MOSS-TTS text artifact: an AFFINE backbone whose embed/tied-lm_head were
  // kept bf16 on disk (no .scales). The embed table + tied lm_head bind via
  // the dense f16 path (muxer gather + dense GEMV head) so the full-precision
  // head is not double-quantized, while the backbone stays affine. The
  // backbone linears still dispatch the affine kernels (this flag is NOT
  // _dense). Mutually exclusive with _dense / _kquant.
  bool _dense_embed = false;
  // On-device AWQ calibration accumulators (per-layer per-channel |x| abs-max).
  bool _calib_on = false;
  std::vector<std::vector<float>> _calib_qkv, _calib_gu, _calib_dn;
  // Streaming per-expert accumulators: [n_layers][n_experts*hidden] routed
  // gate/up input abs-max, [n_layers][n_experts*moe_inner] down input abs-max.
  std::vector<std::vector<float>> _calib_eg, _calib_ed;
  // Affine bit width of the (tied) embed table / lm_head. OptiQ keeps these
  // at 8-bit; the muxer gather + lm_head qmv pick the matching kernel.
  int  _embed_bits = 4;
  int  _lm_bits = 4;
  bool _embed_is_q6k = false;               // raw k-quant embed table present
  metal_compute::SharedBuffer _embed_q6k;   // raw k-quant embed table (Q6_K
                                            // tied, or Q4_K when untied)
  KQ _embed_kqt = KQ::kQ6K;                  // embed table k-quant family
  // Untied k-quant lm_head (GGUF output.weight; Q6_K on the 27B). When _tied
  // the lm_head matvec reuses _embed_q6k / _embed_kqt instead.
  metal_compute::SharedBuffer _lm_q6k;
  KQ _lm_kqt = KQ::kNone;
  // The lm_head raw table + family: the separate output.weight when untied,
  // else the (tied) embed table. Used by the k-quant lm_head matvec sites.
  const metal_compute::SharedBuffer& lm_head_kq_() const {
    return _tied ? _embed_q6k : _lm_q6k;
  }
  KQ lm_head_kqt_() const { return _tied ? _embed_kqt : _lm_kqt; }
  // Per-pair mROPE axis lookup [rotary_dim/2] (0=T,1=H,2=W); built from
  // mrope_section at load. Empty -> all-T (plain 1D).
  std::vector<std::uint8_t> _mrope_axis;

  std::unique_ptr<MetalTokenMuxer>     _muxer;
  std::unique_ptr<ContextManager> _ctx;
  ContextId                            _cid;

  metal_compute::SharedBuffer _pgtab;

  // Reused decode scratch (shared by forward() + decode_pipelined();
  // allocated lazily by ensure_decode_scratch_()). One token's worth.
  bool _dec_ready = false;
  metal_compute::SharedBuffer _d_x, _d_hn, _d_logits, _d_qfull, _d_kbuf,
      _d_vbuf, _d_q3, _d_gate3, _d_attn, _d_mixqkv, _d_zbuf, _d_abuf,
      _d_bbuf, _d_convout, _d_gbuf, _d_betabuf, _d_ygdn, _d_normout, _d_sg,
      // k-quant decode: [H] temp for qmv-then-residual-add (o/out/down),
      // and [ffn] up-proj temp (gate/up run as two qmv then swiglu).
      _d_radd, _d_up;
  // MoE decode scratch (allocated only when _cfg.is_moe()). logits [E];
  // routed ids [top_k] (int) + weights [top_k]; expert act [top_k*moe_inner];
  // down partials [top_k*H]; combined [H]; shared-expert swiglu [shared_inner]
  // + down [H]; sigmoid gate [1].
  metal_compute::SharedBuffer _d_moe_logits, _d_moe_ids, _d_moe_w,
      _d_moe_act, _d_moe_part, _d_moe_out, _d_moe_ssg, _d_moe_sout, _d_moe_gate;
  // Single-zero pair_eid for the dense-MoE shared-expert gather (the shared
  // expert is one slab -> "expert 0", top_k=1). Allocated lazily in load.
  metal_compute::SharedBuffer _moe_zero_eid;
  // 1-int scratch for decode_step_fast: input token id (in-stream embed)
  // and on-GPU argmax output.
  metal_compute::SharedBuffer _d_tok_in, _d_argmax_id;
  // Two-stage-argmax + histogram-sampler scratch (mirrors Gemma). Allocated
  // ONCE by ensure_sampler_scratch_() and reused across every decode path
  // (serial encoder serialises the WAR hazard). kArgmaxM/kSampM = stage-1 tgs,
  // kSampB = histogram bins (MUST match sample_*_f16 in llm_elementwise.metal).
  bool _smp_scratch_ready = false;
  static constexpr int kArgmaxM = 64;
  static constexpr int kSampM = 64;
  static constexpr int kSampB = 1024;
  metal_compute::SharedBuffer _d_argmax_part;
  metal_compute::SharedBuffer _hc_pick;   // HcRun::pick's id
  // forward_hc_'s own scratch, a slot a call, kept between forwards.
  std::vector<metal_compute::SharedBuffer> _hc_scratch;
  metal_compute::SharedBuffer _d_smp_maxpart, _d_smp_hpart, _d_smp_hist,
      _d_smp_maxl, _d_smp_wt, _d_smp_pickpart;
  // Flash-decode-GQA partials (f32): un-normalized O [Hq,split,D], m/l
  // [Hq,split]. Allocated only when _gqa_attn (D==256). Reused across layers.
  metal_compute::SharedBuffer _d_gqa_oacc, _d_gqa_m, _d_gqa_l;
  // Leviathan-Chen MTP sampling: opt-in (set_leviathan / VPIPE_MTP_LEVIATHAN).
  // _lc_vlogits / _lc_mlogits hold the verify's full verifier / MTP-head logits
  // [n,vocab] (copied off the reused vlogits) so mtp_decode can do the ratio
  // test + residual/bonus sampling on the host (UMA). Default exact-match.
  bool _leviathan = false;
  // Persistent MTP self-attention KV: keep the 1-layer MTP head's K/V over the
  // committed decode positions (vs the per-round wipe in mtp_ctx_reset_) so each
  // draft attends over the decode history -- measured +0.25 depth-1 draft
  // accuracy (0.63->0.88) on a fixed sequence, the whole vpipe->reference gap.
  // Set per-decode from VPIPE_MTP_NO_PERSIST in mtp_decode (default ON).
  bool _mtp_persist = false;
  // HOW DEEP mtp_decode chains the head a round -- 1 to 3 applications,
  // the next round's drafts -- measured on the run and kept across
  // decodes: a round's ms at each depth (steady rounds only, those whose
  // verify had that depth's drafts) and each draft position's kept share
  // (halved every kHalve rounds). A block of kBlock rounds in every kEvery
  // runs another depth, so every one stays measured -- and the depth
  // past the best, never measured, gets its block as soon as the best has
  // been.
  struct MtpDepthChoice {
    static constexpr int kMax = 3;
    static constexpr int kEvery = 64;
    static constexpr int kBlock = 3;
    static constexpr int kHalve = 512;
    double ms[kMax + 1] = {};
    int nms[kMax + 1] = {};
    // steady rounds seen at each depth: the first is not timed (its new
    // row count's first dispatches cost more than every later one's)
    int seen[kMax + 1] = {};
    double reached[kMax] = {}, kept[kMax] = {};
    std::uint64_t rounds = 0;
    // an exploring block under way: its depth and the rounds left of it
    int explore_depth = 0, explore_left = 0;
    // The depth of most tokens a ms, at most `cap`.
    int best(int cap) const;
    // This round's depth, at most `cap`: the best, or another inside an
    // exploring block (counts the round).
    int next(int cap);
    // A finished round: `rows` verified (drafts + 1), `depth` chained,
    // `run` = 1 + the drafts the verifier agreed with, `ms` its time.
    void note(int rows, int depth, int run, double ms);
  };
  MtpDepthChoice _mtp_dc;
  // Penalised speculative sampling: the verify's per-position seen-sets
  // ([n, vocab] uint8), set by mtp_decode for one verify; empty otherwise.
  std::vector<std::uint8_t> _mtp_seen_rows;
  // _lc_mlogits2 holds the SECOND chained MTP-head application's logits (the
  // depth-2 draft q2); _lc_mlogits is the first (q1), _lc_vlogits the verifier.
  metal_compute::SharedBuffer _lc_vlogits, _lc_mlogits, _lc_mlogits2;
  // On-GPU L-C (set_lc_gpu / VPIPE_MTP_GPU_LC). _lc_ws_p / _lc_ws_q are the
  // per-row [vocab] weight scratch the nucleus stage caches into (reused across
  // the round's serial dispatches); _lc_qcarry / _lc_qcarry2 hold the carried
  // drafter logit rows for the pending d1 / d2 (copied out before the verify
  // overwrites _lc_mlogits next round); _lc_out is the small [<=16] token-id
  // readback. Lazily allocated on first GPU-L-C decode.
  bool _lc_gpu = false;
  metal_compute::SharedBuffer _lc_ws_p, _lc_ws_q, _lc_qcarry, _lc_qcarry2,
                              _lc_out;
  // Batched-sample (lc_sample_batch_f16) extras: _lc_ws_p is sized [K*vocab]
  // for the K concurrent rows; _lc_seed_in holds the per-row 32-bit seeds.
  metal_compute::SharedBuffer _lc_seed_in;

  // ---- Qwen3.8-Flash-Next: hyper-connections (metal-qwen-hc.cc) ------
  // Every hyper-connection model's forward -- prefill, decode, verify --
  // is forward_hc_: one n-row pass, the layer kinds and the MoE block the
  // Qwen3.5 code's, the residual hc_count streams wide.
  metal_compute::ComputeLibrary _lib_hc;
  HcBlock _hc_mix;                       // the final mixer (no injection)
  // The n-gram PLE block on layer _cfg.ple_layer: key|value fused
  // [hc*H + H, ple_dim] (w8g64), the three grouped norms (f32 1 + w), the
  // dilated depthwise conv [hc*H, K]. The table (51B parameters) is read
  // by ROW from its shards, through the page cache; the hash is the
  // checkpoint's own (multipliers, per-head primes and offsets).
  struct Ple {
    metal_compute::SharedBuffer kvw, kvs, kvb;   // key|value, w8g64
    metal_compute::SharedBuffer nk, nq, nc;      // f32, 1 + w
    metal_compute::SharedBuffer conv;            // [hc*H, K] compute dtype
    std::vector<std::int64_t> mult;              // per n-gram position
    std::vector<std::int64_t> sizes, offsets;    // per hashed head
    std::unique_ptr<SafetensorsRanges> rows;     // the table, cached reads
    std::unique_ptr<SafetensorsRanges> rows_nc;  // ...and uncached
    std::string shard;                 // "<..>.shards." -- then i + ".weight"
    // each table shard's tensors' names (codes, scales, biases)
    std::vector<std::string> wname, sname, bname;
    std::size_t lookups = 0, distinct = 0;     // the last call's
    std::int64_t shard_rows = 0;       // rows per table shard
    // ...or, shards of unequal sizes (MLX's packs of Qwen4: a shard a
    // hashed head, its prime many rows), each shard's first row
    std::vector<std::int64_t> shard_start;
    int head_dim = 0;                  // values a row (ple_dim / heads)
    int bits = 0, group = 0;           // the table's affine layout (bits
                                       // 0: unquantized, dense_dtype)
    std::string dense_dtype;
    std::size_t row_w = 0, row_s = 0;  // a row's code / scale bytes
    // A GGUF's table (per_layer_token_embd, one tensor): the rows' ggml
    // block type (-1: not a GGUF) and where they lie, read by pread
    // through the cached / uncached descriptor and decoded per row.
    int g_type = -1;
    int g_fd = -1, g_fd_nc = -1;
    std::uint64_t g_off = 0;
    // ...and in memory (Config::ple_resident): res_w's chunks hold
    // `g_res_rows` rows each (the last fewer), chunk c's first row
    // `g_res_lead[c]` bytes in (each chunk read on the 4 KB grid, so the
    // uncached read goes straight in); res_ready counts chunks.
    std::int64_t g_res_rows = 0;
    std::vector<std::size_t> g_res_lead;
    bool scales_bf16 = true;
    float scale = 1.0f;                // ngram_embedding.weight_scale
    int hist = 0;                      // conv history rows ((K-1) * dil)
    // Byte offsets in the PLE layer's conv state, past its own GDN rows:
    // the conv history [hist, hc*H], then the last two token ids (+1; 0 =
    // none, which reads as EOS).
    std::size_t hist_off = 0, ids_off = 0;
    // The table in memory (Config::ple_resident): the shards' codes,
    // scales and biases as stored, CHUNKS of `res_spc*` shards back to
    // back (each chunk the weight set's derived entry, so the manager sees
    // it), filled in shard order by `res_fill`; the rows of shards below
    // `res_ready` read from here -- by the host, and by the GPU's row
    // gather once every shard is in (hc_dev_ids_ok_: one kernel binds
    // every chunk, which 128 shard buffers would not fit). Shards of
    // unequal sizes (`res_even` false) go one a chunk, each its own size,
    // and the GPU's gather is not taken.
    static constexpr int kResChunksW = 8, kResChunksS = 4;
    int res_spc_w = 0, res_spc_s = 0;            // shards a chunk
    std::size_t shard_wb = 0, shard_sb = 0;      // a shard's code / scale
    bool res_even = true;
    std::vector<metal_compute::SharedBuffer> res_w, res_s, res_b;
    std::atomic<int> res_ready{0};
    std::atomic<std::size_t> res_bytes{0};       // the chunks built so far
    std::atomic<bool> res_stop{false};
    std::thread res_fill;
    ~Ple();   // stops and joins res_fill
  };
  std::unique_ptr<Ple> _ple;
  // Fill _ple's table in memory (the res_fill thread's body); a GGUF's
  // one tensor through ple_fill_gguf_.
  void ple_fill_();
  bool ple_fill_gguf_(std::size_t* bytes);
  // Build layer L of a hyper-connection model / its model-level tensors
  // (final mixer, PLE); every non-expert projection re-encoded to w8g64.
  bool build_layer_hc_(int L, std::string* err);
  bool load_hc_globals_(std::string* err);
  // The n-row forward. `ids` always (the PLE hashes them; the embedding
  // gathers them unless `embeds` [n, H] is given). rope_pos >= 0 places a
  // one-row step at that RoPE position (post-image decode). Returns the
  // last row's logits; `all_logits` (when set) receives every row's.
  // What a speculative verify keeps of its forward, for a partial accept:
  // every gated-DeltaNet layer's step inputs (encode_gdn_replay2_ re-runs
  // the kept prefix from them), the PLE's normed rows (its conv history
  // likewise), and the residual streams after the last layer (the MTP
  // head's input). The GDN state is read from ring slot 0 and written to
  // slot 1 when this is given.
  struct HcVerify {
    GdnVerifyCache gdn;
    metal_compute::SharedBuffer gvn;     // [n, hc*H]
    bool ring = false;                   // bind ring slots 0 -> 1
  };
  // What a forward runs beside the plain pass over the model's stack.
  // A prefill piece's n-gram rows, read AHEAD under the piece before it
  // (forward_hc_'s HcRun::ple_ahead): the ids they are for, the two tokens
  // before them, and the read's state. Waits for its read when destroyed.
  struct HcPleAhead {
    std::vector<std::int32_t> ids;
    std::int64_t h0 = 0, h1 = 0;
    metal_compute::SharedBuffer rows;
    std::string err;
    bool ok = false;
    void* group = nullptr;            // the read's dispatch group
    void wait();
    ~HcPleAhead() { wait(); }
  };
  static bool hc_ple_ahead_();
  struct HcRun {
    HcVerify* verify = nullptr;
    // A prefill's n-gram rows read ahead: in, the rows of this forward's
    // ids where `ple_ahead` holds them (else read here, as ever); out, the
    // rows of `ple_next` (the next piece's ids) read into it once this
    // forward's own are in.
    HcPleAhead* ple_ahead = nullptr;
    std::span<const std::int32_t> ple_next;
    // The residual streams before the final mixer, copied out [n, hc*H]
    // (what the MTP head reads).
    metal_compute::SharedBuffer* resid = nullptr;
    // The MTP head IN PLACE OF the stack: its streams are fc_hidden of
    // these normed streams [n, hc*H] plus fc_embedding of the normed
    // embedding of `ids` (the NEXT tokens), its KV the head's own context
    // (`cid` names it there).
    const metal_compute::SharedBuffer* mtp_in = nullptr;
    // No final mixer or head: a pass that only fills the KV.
    bool no_head = false;
    // Every row's logits kept in _hc_logits (a verify's picks), not read
    // back.
    bool all_rows = false;
    // With mROPE tables: the rows' 3-axis positions, axis-major [3][n] --
    // the QSA indexer ropes its queries and its blocks' keys at them.
    const std::int32_t* mrope_pos = nullptr;
    // A DFlash drafter's taps: after each of these layers, the residual
    // streams' MEAN over the hc_count streams (what DFlash 2 for this
    // model was trained on: a completed layer's output, stream-averaged),
    // rows [tap_row0, n) into `taps` [tap_layers->size()][n - tap_row0][H]
    // layer-major, in the compute dtype.
    const std::vector<int>* tap_layers = nullptr;
    const metal_compute::SharedBuffer* taps = nullptr;
    int tap_row0 = 0;
    // The last row's argmax (the host's: the lowest index of the largest)
    // picked on the GPU and written here, in place of its logits read back
    // (an MTP draft's: 248320 of them converted for one id).
    std::int32_t* pick = nullptr;
    // Encoded after the head, before the forward's one wait: a verify's
    // picks at every row (argmax, or a sample), which a command buffer of
    // their own, committed and waited for, cost each round.
    std::function<void(metal_compute::ComputeEncoder&)> tail;
    // The rows' ids ON THE GPU (int32 [n] at offset 0; `ids` gives their
    // count alone, its values unread): the embedding gathered and the
    // n-gram rows hashed and gathered there (hc_dev_ids_ok_), so a verify
    // need not read its drafts back before it is encoded.
    const metal_compute::SharedBuffer* dev_ids = nullptr;
    // A BATCHED DECODE STEP: row i is ONE decode row of context
    // seg_cids[i] (forward_hc_'s `cid` unread), at its own position
    // (seg_rope[i] when given, else its KV slot). What is a context's
    // own -- its linear layers' state, PLE history, page table, QSA keys
    // -- runs a context at a time in the one command buffer; the rest
    // reads the weights once for every row. At most kHcBatchRows rows;
    // none of the fields above with it. Every row's logits returned.
    std::span<const ContextId> seg_cids;
    std::span<const std::int32_t> seg_rope;
    // SEGMENTS OF SEVERAL ROWS (a speculative round across contexts):
    // segment i is seg_rows[i] consecutive rows of context seg_cids[i] --
    // its anchor and drafts, a verify's rows each a decode row at its
    // position -- and seg_verify[i] (when given) keeps what a replay of
    // its kept prefix reads, its linear layers through ring slots 0 -> 1.
    // Empty: a row a segment. seg_rope stays a row each. With them, taps
    // (from row 0) and all_rows + tail may ride too.
    std::span<const int> seg_rows;
    std::span<HcVerify* const> seg_verify;
    // DRAFT TREES (hc_verify_many's `parents`): each row's parent within
    // its segment; empty, every segment a chain.
    std::span<const int> seg_parent;
  };
  // The verify hc_verify_many left for hc_commit_many.
  struct HcRound {
    std::vector<ContextId> cids;
    std::vector<int> rows, row0, pos0;
    std::vector<std::int32_t> ids;
    std::vector<HcVerify> verify;
    metal_compute::SharedBuffer taps, picks;
    int n = 0;
    std::vector<int> keep;      // committed, its GPU work owed (settling)
    bool settling = false;
    std::vector<int> parent;    // a tree's rows' parents (empty: chains)
    // A tree's commit: each segment's moves into place (hc_settle_encode_
    // encodes them first) -- pool rows (element offsets) and row indices
    // -- at offsets of their own in `moves`.
    struct Moves {
      int kv_off = -1, kv_n = 0;        // (dst, src) pairs, ints
      int row_off = -1, row_n = 0;      // segment-local rows
      int tap_off = -1, tap_n = 0;      // rows of the taps
    };
    std::vector<Moves> mv;
    metal_compute::SharedBuffer moves;
  };
  HcRound _hcr;
  void hc_settle_encode_(metal_compute::ComputeEncoder& enc);
  void hc_encode_path_moves_(metal_compute::ComputeEncoder& enc, int g);
  void hc_settle_finish_(bool ok);
  std::vector<metal_compute::SharedBuffer> _hcd_blk;   // hc_draft_many's
  metal_compute::SharedBuffer _hcd_out, _hcd_cat;
  std::vector<int> _hcd_cand;   // hc_draft_many's candidate rows
  // A tree verify's tables (forward_hc_): [rows][17] the attention's
  // (depth, each ancestor's pool offset), [rows][12] the linear layers' and
  // the n-gram conv's (depth, each ancestor's row, the state snapshot to
  // keep and to read), and the snapshots [4 a tree][Hv Dv Dk] f32.
  metal_compute::SharedBuffer _hc_ttab, _hc_gtab, _hc_snap;
  // Batched decode's page tables, a context a region (forward_hc_).
  metal_compute::SharedBuffer _hc_bpgt;
  // DFlash rounds run as one submission (their verify's ids on the GPU)
  // since the load -- for tests.
  std::uint64_t _hc_dev_rounds = 0;

public:
  std::uint64_t hc_dev_rounds() const noexcept { return _hc_dev_rounds; }
private:
  // Whether a forward may take HcRun::dev_ids: asked for
  // (VPIPE_QWEN_PLE_GPU=1), the embedding gathers in the stream, and the
  // n-gram table is in memory, whole, in chunks the GPU's gather binds.
  // OFF BY DEFAULT: see dflash_decode_hc_.
  bool hc_dev_ids_ok_() const;
  // The n-gram rows of the n ids at `ids` (GPU), the two before them from
  // the PLE state `st_in`, into `out` [n, ple_dim]; their last two ids
  // into `st_out` -- the host's ple_rows_ / ple_note_ on the GPU.
  void encode_ple_rows_gpu_(metal_compute::ComputeEncoder& enc,
                            const metal_compute::SharedBuffer& ids, int n,
                            const metal_compute::SharedBuffer& st_in,
                            const metal_compute::SharedBuffer& st_out,
                            const metal_compute::SharedBuffer& out);
  std::vector<float> forward_hc_(ContextId cid,
                                 std::span<const std::int32_t> ids,
                                 const metal_compute::SharedBuffer* embeds,
                                 const metal_compute::SharedBuffer* mrope_cos,
                                 const metal_compute::SharedBuffer* mrope_sin,
                                 int rope_pos,
                                 std::vector<float>* all_logits,
                                 const HcRun* run = nullptr);
  // ---- The Lightning MTP head (mtp.*), the hyper-connection drafter ----
  // fc_embedding(norm(embed(next))) added to fc_hidden of each normed
  // residual stream (the main model's, before its final mixer), then ONE
  // hyper-connection full-attention layer with its own 512 experts and
  // QSA indexer, its own final mixer, and the shared lm_head. Its KV holds
  // a pair (residual at main position q, token q + 1) for every committed
  // q, at head position q -- primed with the prompt as it prefills.
  struct HcMtp {
    Layer ly;
    HcBlock mix;
    // fc_embedding, fc_hidden: w8 at the model's group, or dense
    metal_compute::SharedBuffer few, fes, feb;
    metal_compute::SharedBuffer fhw, fhs, fhb;
    metal_compute::SharedBuffer ne, nh;          // pre-fc norms, f32 1 + w
    std::unique_ptr<ContextManager> ctx;         // the head's KV + QSA keys
    // Per main context: the head's context, which pairs every main
    // position but the last, whose residual waits in `pending` for the
    // token that follows it. `main_len` is the main length that holds for
    // (-1: none -- the next decode starts the head empty).
    struct Seq {
      ContextId cid;
      metal_compute::SharedBuffer pending;       // [hc*H]
      int main_len = -1;
    };
    std::unordered_map<std::uint32_t, Seq> seqs;
  };
  std::unique_ptr<HcMtp> _hc_mtp;
  // The head load() will build (decided before the layers, so the expert
  // cache -- which takes its experts as its last layer -- can be set up
  // and filled beside them).
  bool _hc_mtp_planned = false;
  // Load mtp.* when the checkpoint carries it (false only on a failure).
  bool load_hc_mtp_(std::string* err);
  // A layer of the hyper-connection kind, from the tensors under `p`.
  bool build_hc_layer_(const std::string& p, bool full, Layer& ly,
                       std::string* err);
  // The head's sequence for main context `cid`, (re)started empty when it
  // no longer matches `main_len` rows of the main context.
  HcMtp::Seq& hc_mtp_seq_(ContextId cid, int main_len);
  // Fold `n` rows of main residuals (`resid`, [n, hc*H] from row r0) with
  // the tokens that follow them into the head's KV for `cid`, keeping the
  // last row's residual pending; `ids` are the rows' OWN tokens. Called
  // after a prefill (the prompt's pairs) with the main length after it.
  bool hc_mtp_prime_(ContextId cid, const metal_compute::SharedBuffer& resid,
                     std::span<const std::int32_t> ids, int main_len,
                     std::vector<float>* logits);
  // A verify's partial accept: every gated-DeltaNet layer re-advanced from
  // ring slot 0 to slot 1 over the first `keep` rows of its captured
  // inputs, with forward_hc_'s own kernels, and the PLE's history and last
  // two ids likewise (`ids`: the verify's tokens).
  void encode_hc_replay_(metal_compute::ComputeEncoder& enc, ContextId cid,
                         int keep, const HcVerify& hv,
                         std::span<const std::int32_t> ids);
  bool mtp_decode_hc_(ContextId cid, std::int32_t first_token, int n_steps,
                      std::vector<std::int32_t>& out_ids, long* accepted_out,
                      long* rounds_out, const MtpDecodeCtl& ctl);
  // HOW MANY DRAFTS A ROUND mtp_decode_hc_ verifies, measured on the run
  // and kept across decodes: a verify's ms by its rows (a plain step's,
  // and the others as their RATIO to it -- the two move together as the
  // expert cache warms), a head pass's, and each draft position's kept
  // share (halved every kHalve rounds).
  struct HcDraftChoice {
    static constexpr int kMax = 3;          // drafts a round, at most
    static constexpr int kRows = 9;         // verify rows measured (copy's)
    static constexpr int kExplore = 8;      // one round in this many tries
    static constexpr int kHalve = 512;
    double v[kRows + 1] = {};               // [1] ms; [r] ratio to [1]
    int nv[kRows + 1] = {};
    double d = 0.0;                         // a head pass's ms
    int nd = 0;
    double reached[kMax] = {}, kept[kMax] = {};
    std::uint64_t rounds = 0;
    // A verify of `rows` rows in ms (interpolated where unmeasured).
    double verify_ms(int rows) const;
    // The drafts of most tokens a ms, 0 to k_max.
    int best(int k_max) const;
  };
  HcDraftChoice _hc_dc;
  // HOW MANY OF A DFLASH 2 BLOCK'S DRAFTS A ROUND VERIFIES (adaptive
  // dflash_decode_hc_): the whole trained block is drafted, then the
  // prefix of most tokens a ms is verified -- each draft's chance its
  // position's kept share at its confidence's bin (the selector's softmax
  // share of its choice), a verify of r rows its measured cost. A MoE
  // target's every verified row routes its own experts, so a row the
  // verifier rejects is read for nothing. Kept across decodes.
  struct HcDFlashChoice {
    static constexpr int kRows = 16;        // verify rows, at most
    static constexpr int kBins = 10;
    static constexpr int kExplore = 8;      // one round in this many
    static constexpr int kHalve = 512;      // rounds, calibration halves
    double ms[kRows + 1] = {};              // a verify of r rows (EMA)
    int nms[kRows + 1] = {};
    double draft = 0.0;                     // a round's draft (EMA)
    int ndraft = 0;
    double reached[kRows * kBins] = {}, kept[kRows * kBins] = {};
    std::uint64_t rounds = 0;
    // A verify of r rows in ms: measured, else interpolated between
    // measured counts, else from the nearest at a prior slope.
    double cost(int r) const;
    // The kept share of a draft at block row `at` (1..) and confidence c.
    double share(int at, float c) const;
    // The rows to verify (1 = the anchor alone) of L drafted, by the
    // drafts' confidences conf[0 .. L - 2]: the most tokens a ms over
    // the whole round, its draft included (every round pays it).
    int rows(const float* conf, int L) const;
  };
  HcDFlashChoice _hc_dfc;
  // dflash_decode for a hyper-connection model: a round drafts on the GPU,
  // reads the drafts back (forward_hc_ takes host ids -- the PLE reads its
  // n-gram rows by them), verifies with forward_hc_ tapping the drafter's
  // layers, and leaves the next round's buffer the GDN / PLE replay of a
  // partial accept and the kept rows' taps.
  bool dflash_decode_hc_(ContextId cid, std::int32_t first_token,
                         int n_steps, std::vector<std::int32_t>& out_ids,
                         const MtpDecodeCtl& ctl, int block,
                         SpecStats* stats);
  // A hyper-connection prefill's DFlash taps, piece by piece: the rows the
  // drafter's widest window sees (the last dflash_tap_rows_(n) of n), each
  // piece's share tapped as it runs (hc_taps_piece_ sets `run`) and fed to
  // the drafter at its positions after it (hc_taps_ingest_).
  struct HcTaps {
    int n = 0, trows = 0, pos0 = 0;
    const std::vector<int>* layers = nullptr;
    metal_compute::SharedBuffer buf;
  };
  HcTaps hc_taps_begin_(ContextId cid, int n, int piece);
  void hc_taps_piece_(const HcTaps& t, int i0, int m, HcRun& run) const;
  bool hc_taps_ingest_(const HcTaps& t, int i0, int m, const HcRun& run);
  // A prefill from embeddings alone (multimodal splices, host-fed rows)
  // has no token ids for the n-gram PLE to hash: refused, said once.
  // Returns false (the caller returns no logits).
  bool hc_refuse_embeddings_();
  // An affine tensor's code width from its packed columns and input K.
  int affine_bits_of_(const std::string& base, int K) const;
  int affine_group_of_(const std::string& base, int K) const;
public:
  // A hyper-connection model's weight layout as loaded, one line ("" for
  // any other model): the projections' group, the router, the experts'
  // format, the shared expert, whether the decode's fused MoE launch
  // serves it, and the MTP head's where it differs. Logged at load; the
  // flavor tests assert it.
  std::string hc_layout() const;
private:
  // A hyper-connection model's token table or head [vocab, hidden]: w8 at
  // its group, as its projections (lossless); dense where the pack left it
  // unquantized (`s` empty); the HEAD of a 4-bit group-64 pack as stored
  // (hc_w4_set_).
  bool load_hc_table_(const std::string& base, metal_compute::SharedBuffer& w,
                      metal_compute::SharedBuffer& s,
                      metal_compute::SharedBuffer& b, std::string* err,
                      bool head = false);
  // What a zero-centred norm's stored weight is offset by: 1 (stored as
  // w, the reference's 1 + w applied), or 0 where the pack stores 1 + w
  // (MLX's packs of Qwen4) -- told once a model by its q / k norms.
  float hc_norm_add_();
  std::once_flag _hc_norm_once;
  // The decode / prefill attention sets' kernels chosen, their tuners run
  // (prepare_attn_sets_): once a model, the first caller's thread doing
  // it while any other waits. load() starts it beside the layer reads.
  void prepare_attn_sets_();
  std::once_flag _attn_sets_once;
  float _hc_norm_add = 1.0f;
  // Whether the head was kept as a 4-bit pack stores it (hc_w4_set_).
  bool _hc_head_p4 = false;
  // Whether a 4-bit group-64 pack's projections `bases` (one, or a set
  // fused by rows) are kept as stored -- 4-bit codes the forward's generic
  // GEMV reads (`mm`: affine_qmv_w4g64 and twins) -- rather than
  // re-encoded to w8: q|k|v, o, the indexer's, the GDN in- and out-
  // projections and the head. The loader and held_growth_bytes ask it.
  static bool hc_w4_set_(const MetalLlamaWeights& src,
                         const std::vector<std::string>& bases, int K,
                         int G);
  // The 4-bit kernels for them (bound where a hyper-connection model
  // loads): the one-row GEMV (a few rows a threadgroup column each, as
  // the w8 one), the batched GEMV for the head's few rows, the dequant
  // for a prefill's matrix-core GEMM, the steel GEMM.
  metal_compute::ComputeFunction _fn_hc_qmv4, _fn_hc_qmv4_b4,
      _fn_hc_dequant4, _fn_hc_qmm4;
  // y[rows, N] = x[rows, K] @ W^T for a w4g64 projection (hc_w4_set_),
  // as forward_hc_'s `mm` runs a w8 one; the DFlash drafter's head too.
  void hc_mm4_(metal_compute::ComputeEncoder& enc,
               const metal_compute::SharedBuffer& w,
               const metal_compute::SharedBuffer& s,
               const metal_compute::SharedBuffer& b,
               const metal_compute::SharedBuffer& xin,
               const metal_compute::SharedBuffer& yo, int K, int N,
               int rows);
  // A DECODE STEP'S ROW AND A VERIFY'S FEW ROWS ON THE MATRIX UNITS
  // (qmv_nax_rows.metal, M5): y[rows, N] = x[rows, K] W^T for 1..16 rows
  // of a projection (w4 g64 or w8 at the model's group; dense only under
  // VPIPE_QWEN_NAX_DENSE=1, slower than its 32-wide GEMVs in a decode's
  // long command buffers) in one pass, the rows a padded 16-row tile --
  // one row and eight the same matrix work. Every projection forward_hc_
  // runs on so few rows asks it first (`mm`, hc_mm4_, the head, the
  // DFlash drafter's head), so a decode row and a verify row take the
  // same kernel: a row's sums do not depend on the rows beside it. Bound
  // where the GPU has matrix units; VPIPE_QWEN_NAX_ROWS=0 keeps the ALU
  // GEMVs (an A/B). False where it does not apply (the caller's route
  // then).
  bool hc_nax_rows_(metal_compute::ComputeEncoder& enc,
                    const metal_compute::SharedBuffer& w,
                    const metal_compute::SharedBuffer& s,
                    const metal_compute::SharedBuffer& b,
                    const metal_compute::SharedBuffer& xin,
                    const metal_compute::SharedBuffer& yo, int K, int N,
                    int rows, int dense = -1);
  // Loads the kernels above (qmv_nax_rows: one library only their users
  // load); false where the GPU has no matrix units or one is missing.
  bool load_nax_rows_(const std::string& sfx);
  // A LOOPED STACK'S FEW ROWS ON THE MATRIX UNITS (ACE-Music's LM): its
  // decode step and its verify (verify_rows_hidden) run every projection
  // of a visit through hc_nax_rows_ alike -- q|k|v, o, the DeltaNet's in
  // and out, gate|up (then swiglu_interleaved), down -- so a verify row
  // is a decode row. A projection whose residual decode folded into the
  // GEMV lands in a scratch and is added (_fn_residual), in both. Bits of
  // _loop_nax: kLnQkv .. kLnDown (VPIPE_QWEN_LOOP_NAX=<mask>, read at
  // load; default all for affine). A dense stack only under
  // VPIPE_QWEN_LOOP_NAX_DENSE=1 (see hc_nax_rows_'s note). `rows` 1..8.
  enum : unsigned {
    kLnQkv = 1, kLnO = 2, kLnGdnIn = 4, kLnGdnOut = 8, kLnUp = 16,
    kLnDown = 32
  };
  bool loop_nax_(metal_compute::ComputeEncoder& enc, unsigned which,
                 const metal_compute::SharedBuffer& w,
                 const metal_compute::SharedBuffer& s,
                 const metal_compute::SharedBuffer& b,
                 const metal_compute::SharedBuffer& xin,
                 const metal_compute::SharedBuffer& yo, int K, int N,
                 int rows);
  unsigned _loop_nax = 0;
  bool _loop_nax_dense = false;
  // gate|up's interleaved rows before the SwiGLU: [8, 2 ffn]
  metal_compute::SharedBuffer _loop_gu;
 public:
  // Projections a looped stack ran on the matrix units (tests).
  std::uint64_t loop_nax_count() const noexcept { return _loop_nax_count; }
  // The few-row matrix-unit GEMV (qmv_nax_rows) at offsets, for a
  // caller's own head: bits 4 / 8 (affine, `group` 64 or 32 for 8) or 0
  // (dense). False where it does not run here (no matrix units, a shape
  // it does not take); the caller then runs its own kernel.
  bool encode_nax_rows(metal_compute::ComputeEncoder& enc, int bits,
                       int group, const metal_compute::SharedBuffer& w,
                       std::size_t woff,
                       const metal_compute::SharedBuffer& s,
                       const metal_compute::SharedBuffer& b,
                       std::size_t sboff,
                       const metal_compute::SharedBuffer& xin,
                       std::size_t xoff,
                       const metal_compute::SharedBuffer& yo,
                       std::size_t yoff, int K, int N, int rows);
  // Whether a looped stack's projections take the matrix units.
  bool loop_nax_on() const noexcept { return _loop_nax != 0; }
 private:
  std::uint64_t _loop_nax_count = 0;
  // [format: w4g64, w8g64, w8g32, dense (128 of K a step)][K split: 1,
  // 2, 4, 8 simdgroups][rows 1..8, 9..16]
  metal_compute::ComputeLibrary _lib_nax_rows;
  metal_compute::ComputeFunction _fn_nax_rows[4][4][2];
  // 17..32 rows (two fragments over one weight load); invalid: chunks
  metal_compute::ComputeFunction _fn_nax_rows32[4][4];
  bool _nax_rows = false;
  std::uint64_t _nax_rows_count = 0;   // dispatches taken (tests)
  // Whether a [N, K] affine weight is held as 4-bit codes (hc_w4_set_)
  // rather than w8 -- told by its bytes.
  static bool hc_is_w4_(const metal_compute::SharedBuffer& w,
                        const metal_compute::SharedBuffer& s, int K, int N)
  {
    return !s.empty() && w.byte_size() == (std::size_t)N * K / 2;
  }

  // ---- Routed-expert kernels by format --------------------------------
  // One routed-expert format's kernels (width, group): the pair gathers,
  // the grouped GEMVs and steel GEMMs, and their NAX twins (null where
  // none: group 32). The group-64 widths 4 / 5 / 8 name the handles
  // above, so a model on them dispatches as it always did; the others
  // load on first use (ensure_expert_fns_, at layer build) and are owned
  // here. The hyper-connection decode's fused MoE launch is keyed by the
  // shared expert's group too (fused_moe_fns_).
  struct ExpertFns {
    const metal_compute::ComputeFunction* gather_swiglu = nullptr;
    const metal_compute::ComputeFunction* gather_down = nullptr;
    const metal_compute::ComputeFunction* grouped_swiglu = nullptr;
    const metal_compute::ComputeFunction* grouped_down = nullptr;
    const metal_compute::ComputeFunction* qmm_swiglu = nullptr;
    const metal_compute::ComputeFunction* qmm_down = nullptr;
    const metal_compute::ComputeFunction* nax_swiglu = nullptr;
    const metal_compute::ComputeFunction* nax_down = nullptr;
    // ... over 64-row work items (two tiles of one expert)
    const metal_compute::ComputeFunction* nax64_swiglu = nullptr;
    const metal_compute::ComputeFunction* nax64_down = nullptr;
    // A decode step's and a verify's MoE in two launches over unquantized
    // experts and a dense shared expert (dense_moe_up_fused / _down_fused;
    // the affine formats' are FusedMoeFns).
    const metal_compute::ComputeFunction* fused_up = nullptr;
    const metal_compute::ComputeFunction* fused_down = nullptr;
  };
  struct FusedMoeFns {
    const metal_compute::ComputeFunction* up = nullptr;
    const metal_compute::ComputeFunction* down = nullptr;
    // The down launch by 32-code units (affine_moe_down_units_*); null
    // where it did not load (an older metallib): `down` then.
    const metal_compute::ComputeFunction* down_units = nullptr;
  };
  // A verify's rows through the GQA decode set (forward_hc_): their
  // partials [rows, Hq, 256, D] and m / l, grown to the most rows asked.
  metal_compute::SharedBuffer _hc_set_o, _hc_set_m, _hc_set_l;
  // Unquantized projections (Qwen4's release) take the 32-values-a-lane
  // GEMV for a decode row AND a verify's rows (forward_hc_ decides once).
  bool _gemv32_decided = false;
  std::unordered_map<int, ExpertFns> _xfns;       // width * 1000 + group
  std::recursive_mutex _xfns_mu;   // ensure_expert_fns_ (layers built at once)
  std::unordered_map<int, FusedMoeFns> _xfused;   // see fused_moe_fns_
  std::deque<metal_compute::ComputeFunction> _xfn_own;
  // Null when the format has no kernels (a width the gathers do not take).
  const ExpertFns* expert_fns_(int bits, int group) const;
  bool ensure_expert_fns_(int bits, int group);
  void attach_nax64_fns_(int bits, int group, ExpertFns& f);
  const FusedMoeFns* fused_moe_fns_(int bits, int group, int sgroup) const;
  // forward_hc_'s head output ([rows, vocab], compute dtype) -- kept for
  // the GPU sampler of a decode step -- and the once-per-model warning that
  // the QSA indexer is not run.
  metal_compute::SharedBuffer _hc_logits;
  // The mROPE axis of each rotary pair ([rotary_dim / 2] int32, the
  // interleaved sections) for the QSA kernels.
  metal_compute::SharedBuffer _hc_axis;
  bool _hc_qsa_warned = false;
  bool _hc_embed_warned = false;
  double _hc_prof[4] = {0, 0, 0, 0};    // VPIPE_QWEN_HC_PROFILE
  long _qsa_two = 0;                    // two-phase QSA selects run
  long _hc_prof_n = 0;
  double _hc_vprof[4] = {0, 0, 0, 0};   // ...a verify's few rows
  long _hc_vprof_n = 0;
  // The PLE rows [n, ple_dim] (compute dtype) of `ids`, continuing the
  // context's hashed history (and advancing it).
  bool ple_embed_(const metal_compute::SharedBuffer* state_in,
                  const metal_compute::SharedBuffer* state_out,
                  std::span<const std::int32_t> ids,
                  metal_compute::SharedBuffer& out, std::string* err);
  // Its parts: the context's last two tokens (EOS for none), the rows of
  // `ids` after them (no state touched -- what a read ahead runs), and
  // the last two tokens after `ids` noted in the state.
  bool ple_prev_(const metal_compute::SharedBuffer* state_in,
                 const metal_compute::SharedBuffer* state_out,
                 std::int64_t* h0, std::int64_t* h1, std::string* err) const;
  // `parent` (a draft tree's rows: each row's parent among `ids`, -1 for
  // one after the history): row t hashed after its own path, not the rows
  // before it.
  bool ple_rows_(std::int64_t h0, std::int64_t h1,
                 std::span<const std::int32_t> ids,
                 metal_compute::SharedBuffer& out, std::string* err,
                 std::span<const int> parent = {});
  void ple_note_(const metal_compute::SharedBuffer* state_out,
                 std::int64_t h0, std::int64_t h1,
                 std::span<const std::int32_t> ids) const;

  // The checkpoint, held for this model's whole life. The weights are
  // owned copies rather than views, so this is the reference count that
  // keeps the set (and the manager's record of it) alive, not a
  // lifetime dependency of the buffers.
  std::shared_ptr<WeightSet> _ws;
};

}  // namespace vpipe::genai

#endif
