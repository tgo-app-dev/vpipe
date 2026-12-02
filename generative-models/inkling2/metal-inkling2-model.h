#ifndef VPIPE_GENERATIVE_MODELS_INKLING2_METAL_INKLING2_MODEL_H
#define VPIPE_GENERATIVE_MODELS_INKLING2_METAL_INKLING2_MODEL_H

// MetalInkling2Model -- Thinking Machines' Inkling 2 (Inkling-2-Mini:
// llama.cpp arch `inkling2_loop`) from a GGUF, on metal-compute, no MLX.
//
// A 24-layer MoE decoder whose middle layers [loop_start, loop_end) run
// `passes` times with shared weights (48 layer visits for Mini). What
// makes it unlike the other decoders here (reference: transformers'
// modeling_inkling2_loop.py; the GGUF layout llama.cpp's):
//   * no RoPE: each attention adds a RELATIVE BIAS TABLE per query and
//     head over the last `extent` distances (a per-token 16-dim state
//     against a learned bank), and a per-query SINK logit;
//   * queries and keys L2-clipped, values RMS-normalised, the keys and
//     values through a causal short conv (4 taps; the full-attention
//     layers add per-head per-token taps); queries and the relative state
//     scaled up logarithmically past `ls_floor` in the full layers;
//   * every layer's attention and MoE outputs through a short conv with a
//     residual; the residual stream restarts every `block` layers, the
//     earlier blocks mixed back in by a DEPTH ATTENTION (learned queries
//     over the RMS-normalised block states) at each layer's inputs;
//   * the loop's later passes restart from the prelude's output and take
//     MESSAGES from the previous pass (a depth attention over its last
//     block and output) through a gate at the q / k / v / MoE inputs;
//   * routed experts only (sigmoid router, a selection bias, top-k), a
//     softcapped SwiGLU, NVFP4 / k-quant experts read in their own blocks;
//   * the embedding RMS-normed, the logits softcapped.
//
// Every projection and expert is read as the GGUF stores it (ggml's
// blocks, ops/ggml_native.h): a few rows by the native GEMV, a prefill's
// by widening the weight into a scratch for the dense GEMM. Activations
// f16 into each GEMM, the residual and block states f32.
//
// K/V and conv state: the model's own ContextManager, one attention layer
// a VISIT (0 .. visits-1, paged; a sliding visit windowed at read time)
// and one linear layer a visit (visits .. 2 visits - 1) whose conv state
// holds the visit's k | v | attention-output | MoE-output inputs.

#include "generative-models/context-manager.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"

#include <cstdint>
#include <array>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vpipe { class SessionContextIntf; }
namespace vpipe::metal_compute { class MetalCompute; class ComputeEncoder; }

namespace vpipe::genai {

class GgufFile;
class WeightSet;

class MetalInkling2Model {
public:
  struct Config {
    int   n_layers     = 24;
    int   hidden       = 2304;
    int   n_heads      = 24;
    int   n_kv_heads   = 8;
    int   head_dim     = 128;
    int   n_experts    = 128;
    int   top_k        = 8;
    int   expert_inner = 1152;
    int   loop_start   = 6;
    int   loop_end     = 18;
    int   passes       = 3;
    int   gate_rank    = 64;
    int   vocab        = 200058;   // the tokenizer's (logit rows)
    int   window       = 1024;     // sliding layers
    int   extent       = 1024;     // the full layers' relative bias
    int   d_rel        = 16;
    int   conv_k       = 4;
    int   block        = 6;        // layers a residual block
    float route_scale  = 8.0f;
    float gate_cap     = 4.0f;     // SITU's beta
    float up_cap       = 25.0f;    // SITU's linear beta
    float logit_cap    = 30.0f;
    float qk_clip      = 22.627417f;
    float rel_clip     = 8.0f;
    float ls_alpha     = 0.1f;
    int   ls_floor     = 8192;
    float eps          = 1e-6f;
    std::vector<bool> sliding;     // [n_layers]
    int   max_seq      = 1 << 20;  // per-context cap
    int   page_tokens  = 256;
    int   max_pages    = 0;        // 0: the manager derives it

    int qd() const { return n_heads * head_dim; }
    int kd() const { return n_kv_heads * head_dim; }
    int loop_layers() const { return loop_end - loop_start; }
    int visits() const { return n_layers + (passes - 1) * loop_layers(); }
    // a visit's conv state: k | v | attention output | MoE output
    int conv_dim() const { return 2 * kd() + 2 * hidden; }

    // From an `inkling2_loop` GGUF's metadata; false with `err` on
    // anything this port does not run.
    static bool from_gguf(const GgufFile& g, Config* out, std::string* err);
  };

  // A visit's physical layer and pass.
  struct Visit {
    int layer = 0;
    int pass = 0;
  };
  static std::vector<Visit> visits_of(const Config& c);

  // `ws` is the manager's set over the GGUF file (every tensor as stored,
  // shared/gguf-inkling2.h); the model KEEPS it. `gguf_path` the file.
  static std::unique_ptr<MetalInkling2Model> load(
      std::shared_ptr<WeightSet> ws, const std::string& gguf_path,
      metal_compute::MetalCompute* mc, const Config& cfg,
      std::string* err = nullptr);
  ~MetalInkling2Model();

  // Rows a forward takes at most; a longer prompt runs in pieces.
  static constexpr int kPieceRows = 1024;

  // Its working memory beside the weights: a prefill piece's buffers
  // (kPieceRows rows), the logits, the paged K/V of `kv_tokens` at the
  // capacity the pool's doubling reaches, and `contexts` contexts' conv
  // state.
  static std::size_t run_bytes(const Config& c, std::int64_t kv_tokens,
                               int contexts);

  ContextManager* context_manager() { return _ctx.get(); }
  const Config& config() const { return _cfg; }

  // One forward over SEGMENTS (a context and its next rows, appended in
  // order). `ids` token ids, or `emb` [total, hidden] f32 rows used as
  // the inputs as they are (text rows the caller embedded with
  // embed_rows -- the table's rows already normed -- and a vision tower's
  // rows). Logits [k, vocab] f32 (softcapped) for rows [logits_from,
  // total) into `logits` when non-null. `visit_in` (tests, DSpark): the
  // input of every visit and the final norm's output of every row,
  // [visits + 1][total * hidden] f32.
  struct Segment {
    ContextId cid;
    int       row0 = 0;
    int       n    = 0;
  };
  bool forward(std::span<const Segment> segs,
               std::span<const std::int32_t> ids,
               const std::vector<float>* emb, int logits_from,
               std::vector<float>* logits,
               std::vector<std::vector<float>>* visit_in = nullptr);

  // A prompt of any length into `cid`, in pieces of kPieceRows; the last
  // row's logits to `logits`. `emb` as forward().
  bool prefill(ContextId cid, std::span<const std::int32_t> ids,
               const std::vector<float>* emb, std::vector<float>* logits);

  // The embedding rows of `ids` as the model's input: RMS-normed table
  // rows, host f32 [n, hidden].
  std::vector<float> embed_rows(std::span<const std::int32_t> ids);

  // Bytes of K/V and conv state held now.
  std::size_t kv_bytes() const;

  // What the weights hold (every tensor of the file, as stored).
  std::size_t weight_bytes() const { return _weight_bytes; }

  bool uses_matrix_cores() const noexcept { return _use_mma2; }

  // ---- DSpark: Inkling 2's block drafter (llama.cpp's `dflash` arch,
  // a dspark-*.gguf beside the model) -------------------------------------
  // Attached, every forward injects its rows' features (the inputs of the
  // drafter's target visits and the final norm's output, f32) into the
  // drafter's context of each context that has one -- a context started
  // from position 0 from then on -- as llama.cpp injects every token the
  // target processes. The token table and head are the model's own.
  static bool is_dspark_gguf(const std::string& path);
  // A dspark GGUF beside `model` (its file or directory); empty if none.
  static std::string find_dspark(const std::string& model);
  bool attach_dspark(std::shared_ptr<WeightSet> ws, const std::string& gguf,
                     std::string* err);
  void detach_dspark();
  bool has_dspark() const noexcept { return _dsp != nullptr; }
  // The trained block: the anchor and at most block - 1 drafts.
  int dspark_block() const noexcept;
  std::size_t dspark_weight_bytes() const noexcept;
  // The drafter's context of `cid` reaches its last position.
  bool dspark_ready(ContextId cid) const;
  // `n` drafts (<= block - 1) after `anchor`, the token at the context's
  // next position. `cols` (tests): the drafts' biased logits [n, vocab].
  bool dspark_draft(ContextId cid, std::int32_t anchor, int n,
                    std::vector<std::int32_t>* drafts,
                    std::vector<float>* cols = nullptr);
  // A verify: `ids` (<= 8: the anchor and its drafts) through `cid` as
  // a forward of decode rows, the conv states after each row kept apart;
  // every row's logits. Then commit_verify keeps the first `keep` rows.
  bool verify(ContextId cid, std::span<const std::int32_t> ids,
              std::vector<float>* logits);
  bool commit_verify(ContextId cid, int rows, int keep);
  // Forget the drafter's context of `cid` (its context released).
  void drop_dspark_context(ContextId cid);
  // What a context's drafter context holds at `tokens` (the plan's).
  static std::size_t dspark_context_bytes(std::int64_t tokens);
  // What the drafters' contexts hold now.
  std::size_t dspark_kv_bytes() const;
  // What the drafter runs in beside its weights: the draft's buffers, the
  // verify's ring, a piece's features, `contexts` contexts' drafter K/V
  // of `kv_tokens` (the plan's).
  static std::size_t dspark_run_bytes(const Config& c, std::int64_t kv_tokens,
                                      int contexts);

  // Tests: one visit's intermediates by name (host f32, as the buffers
  // hold them) on the next forwards; null turns it off.
  using DebugTaps = std::vector<std::pair<std::string, std::vector<float>>>;
  void set_debug_taps(DebugTaps* taps, int visit) noexcept
  {
    _dbg = taps;
    _dbg_visit = visit;
  }

private:
  MetalInkling2Model() = default;

  // A projection as the file stores it: ggml type, N rows of K; its
  // kernels specialized to the type (function constant 0).
  struct Lin {
    std::uint32_t type = 0;
    int N = 0, K = 0;
    metal_compute::SharedBuffer w;
    metal_compute::ComputeFunction gemv[4], gemv32[4], deq;
    bool valid() const { return !w.empty(); }
  };
  // An expert stack: n experts of `rows` rows of K, `stride` bytes apart,
  // with the stack's per-expert scale (NVFP4) or none; its kernels
  // specialized to the type.
  struct Experts {
    std::uint32_t type = 0;
    int rows = 0, K = 0;
    std::int64_t stride = 0;
    metal_compute::SharedBuffer w, scale;
    // a few rows' gathers: a pair at a time (a decode), over the pairs
    // in expert order (a verify: ink_router_order's); the same sums. `f` the
    // features (outputs) a simdgroup. NVFP4 stacks take their own.
    metal_compute::ComputeFunction gather, gather_ord, grouped;
    // a prefill piece's grouped GEMMs on the matrix cores (invalid: the
    // simdgroup ones)
    metal_compute::ComputeFunction grouped_nax, grouped_nax64;
    int f = 0;
    bool nv = false;
  };
  struct Layer {
    bool sliding = true;
    Lin wq, wk, wv, wo, wgate, wrel, wsink, wkc, wvc;
    metal_compute::SharedBuffer q_clip, rel_clip, rel_bias;
    metal_compute::SharedBuffer k_conv, v_conv, attn_post_conv,
        ffn_post_conv;
    metal_compute::SharedBuffer attn_norm, q_norm, k_norm, v_norm,
        ffn_norm;
    metal_compute::SharedBuffer attn_query, ffn_query;   // f32 [nq, H]
    metal_compute::SharedBuffer router_bias;             // f32
    Experts gate_up, down;
    // the loop's gates ({q, k, v, ffn}): D [rank, 2H], F / G [H, rank],
    // f32; and its message queries [4, H]
    Lin ctrl_down[4], ctrl_forget[4], ctrl_gain[4];
    // a few rows' gate: the down projection with the norms folded in, the
    // forget / gain projections with the mix (invalid: the general path)
    metal_compute::ComputeFunction ctl_down[4], ctl_out[4];
    metal_compute::SharedBuffer msg_query;
    Lin router_lin;                                      // the router, f32
  };

  struct Scratch {
    int rows = 0, logit_rows = 0, segs = 0, splits = 0;
    // f32 [rows, H]: the stream and the block states
    metal_compute::SharedBuffer h, resid, b0, b6, b12, b12p, outp, b18;
    metal_compute::SharedBuffer mixo, msg, ctl;   // f32 [rows, 4, H]
    metal_compute::SharedBuffer xcat, cg, cf, cgg; // the message gate (T)
    metal_compute::SharedBuffer rlog;             // router logits f32
    // T
    metal_compute::SharedBuffer xq, xk, xv, q, gate, k, v, rel, sink, dk,
        dv, qa, kn, vn, o, ao, yn, moe;
    metal_compute::SharedBuffer table;            // f32 [rows, nh, ext]
    metal_compute::SharedBuffer apart;            // attention splits
    metal_compute::SharedBuffer idx, wt;          // router
    metal_compute::SharedBuffer act, part;        // experts (pairs)
    metal_compute::SharedBuffer porder;           // pairs by expert
    metal_compute::SharedBuffer hist, boff, curs, t2e, ntile, srow, sdst,
        gact, items;                              // grouped
    metal_compute::SharedBuffer ids, pos, rinfo, pgt;
    metal_compute::SharedBuffer deq;              // a widened weight
    metal_compute::SharedBuffer lrows, lmix, lg;  // the logits' rows
  };
  bool ensure_scratch_(int rows, int logit_rows, int segs, int splits);

  // A projection of ggml `type`, N rows of K, over `w`: its kernels
  // specialized to the type (gemv[0] invalid when one did not build).
  Lin specialize_(std::uint32_t type, int N, int K,
                  metal_compute::SharedBuffer w) const;
  // y[M, N] (T) = x[M, K] (T) . W^T: a few rows by the native GEMV, more
  // by widening W into the scratch for the dense GEMM. Row strides: x K,
  // y N (contiguous).
  void lin_(metal_compute::ComputeEncoder& enc, const Lin& w,
            const metal_compute::SharedBuffer& x, std::size_t xoff,
            const metal_compute::SharedBuffer& y, std::size_t yoff, int M);
  // y[M, N] = x[M, K] . w[N, K]^T, dense T.
  void gemm_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x, std::size_t xoff,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer& y, std::size_t yoff, int M,
             int N, int K);

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<ContextManager> _ctx;
  std::vector<Layer> _layers;
  Lin _embed, _output;
  metal_compute::SharedBuffer _embed_norm, _output_norm, _output_query;
  metal_compute::SharedBuffer _tab;     // ggml_native's IQ tables
  std::size_t _weight_bytes = 0;

  metal_compute::ComputeLibrary _lib, _lib_elt, _lib_dense, _lib_mma,
      _lib_nax;
  // a prefill piece's attention on the matrix cores (invalid: ink_attn)
  metal_compute::ComputeFunction _fn_attn_nax;
  // the grouped GEMMs' 64-row work items (moe_tile_items_i32)
  metal_compute::ComputeFunction _fn_items;
  metal_compute::ComputeFunction _fn_embed, _fn_rms, _fn_mix, _fn_qr, _fn_kv,
      _fn_conv_state, _fn_post_conv, _fn_attn, _fn_attn_merge, _fn_gate,
      _fn_router, _fn_ctrl_prep, _fn_ctrl_mix, _fn_combine, _fn_copy,
      _fn_fill, _fn_kv_write, _fn_hist, _fn_router_order,
      _fn_sort_setup, _fn_scatter, _fn_gemm, _fn_gemm32, _fn_mma,
      _fn_mma_deep;
  bool _use_mma2 = false;
  Scratch _s;
  // one command queue for every forward, draft and commit: a new queue's
  // first commit costs 1-2 ms (the forward waits each one out)
  metal_compute::CommandStream _cs;
  metal_compute::CommandStream& stream_();
  DebugTaps* _dbg = nullptr;
  int _dbg_visit = -1;

  // ---- DSpark ------------------------------------------------------
  struct DsLayer {
    bool sliding = false;
    // f32
    metal_compute::SharedBuffer attn_norm, q_norm, k_norm, ffn_norm,
        ctx_mix, ctx_norm, k_ctx_norm;
    Lin q, k, v, o, gate, up, down, k_ctx, v_ctx;
  };
  struct Dspark {
    int layers = 0, H = 0, nh = 0, nkv = 0, D = 0, window = 0, block = 0;
    int ffn = 0, R = 0, vocab = 0;
    float theta = 0.0f, eps = 0.0f, cap = 0.0f;
    std::vector<int> taps;     // the target visits (the last: the norm)
    std::vector<DsLayer> L;
    // f32: the anchor's norm, the output norm, the mask rows [B-1, H],
    // the Markov context mix and norm, the projections' biases
    metal_compute::SharedBuffer tok_norm, out_norm, mask, mctx_mix,
        mctx_norm, jbias, w2bias;
    metal_compute::SharedBuffer w1;     // BF16 [vocab, R]: rows by id
    Lin joint, w2;
    std::shared_ptr<WeightSet> ws;
    std::size_t bytes = 0;
    // the draft's buffers (block rows)
    metal_compute::SharedBuffer x, y, q, k, v, qn, kn, ao, o, g, u, a, hid,
        base, bias, cols, joint_in, jo, state, markov, prev, drafts, ids,
        part, one;
  };
  struct DsCtx {
    int P = 0;           // positions injected
    int cap = 0;         // the full layers' capacity (positions)
    std::vector<metal_compute::SharedBuffer> k, v;   // a layer's
    metal_compute::SharedBuffer frnn;   // f32 [8, H]: f_rnn of a forward's
    int frnn_pos0 = -1, frnn_n = 0;     // last rows
  };
  std::unique_ptr<Dspark> _dsp;
  std::unordered_map<std::uint32_t, DsCtx> _dctx;
  // threads a row kernel takes (ink_rms / ink_mix / ink_ctrl_prep: four
  // channels a thread)
  unsigned _rt = 256;
  // the grouped few-row GEMV (ink_gemvs1 / 2 / 4 / 8) a weight type
  std::map<std::uint32_t, std::array<metal_compute::ComputeFunction, 4>>
      _gemvs;
  int _ring_rows = 0;    // a verify's rows: conv states to the ring
  metal_compute::SharedBuffer _cring;   // half [8][visits][K-1][conv_dim]
  metal_compute::SharedBuffer _taps, _dmix, _dy, _dk, _dv;
  int _taps_rows = 0;
  metal_compute::ComputeFunction _fn_dsp_mix, _fn_dsp_heads, _fn_dsp_attn,
      _fn_dsp_merge, _fn_dsp_add, _fn_dsp_swiglu, _fn_dsp_joint,
      _fn_dsp_gru, _fn_dsp_pick, _fn_conv_ring, _fn_copy_words;

  // The forward's DSpark part: its contexts' drafter contexts grown to
  // hold the rows (old buffers kept alive in `keep` until the forward
  // ends), and after the stack the rows' features into them.
  bool dsp_prepare_(std::span<const Segment> segs, std::span<const int> p0,
                    std::vector<metal_compute::SharedBuffer>* keep);
  void dsp_tap_(metal_compute::ComputeEncoder& enc, int k, int total);
  void dsp_inject_(metal_compute::ComputeEncoder& enc,
                   std::span<const Segment> segs, std::span<const int> p0,
                   int total);
  // y[M, N] (f32) = x . W^T for M <= 8, scaled by 1, uncapped.
  void lin32_(metal_compute::ComputeEncoder& enc, const Lin& w,
              const metal_compute::SharedBuffer& x, std::size_t xoff,
              const metal_compute::SharedBuffer& y, std::size_t yoff, int M);
};

}  // namespace vpipe::genai

#endif
