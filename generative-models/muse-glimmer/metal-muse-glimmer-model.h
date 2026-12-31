#ifndef VPIPE_GENERATIVE_MODELS_MUSE_GLIMMER_METAL_MUSE_GLIMMER_MODEL_H
#define VPIPE_GENERATIVE_MODELS_MUSE_GLIMMER_METAL_MUSE_GLIMMER_MODEL_H

// MetalMuseGlimmerModel -- Meta Superintelligence Labs' Muse Glimmer 1.5
// (30B, llama.cpp arch `muse-glimmer`) from a GGUF, on metal-compute, no
// MLX. The reference is transformers' modeling_muse_glimmer.py.
//
// A dense decoder of 52 layers at 6656, GQA 32 / 2 heads of 128, SwiGLU
// 19968. What sets it apart:
//   * three SLIDING layers (the last 2048 keys, RoPE theta 5e5) then one
//     GLOBAL layer with no positional encoding at all, repeating;
//   * the token rows RMS-normed without a weight before the first layer;
//   * per-head RMS norms of q and k (q times qk_scale_factor 3.87);
//   * the attention output gated by sigmoid(gate_proj(normed input));
//   * sandwich norms: the attention's and the MLP's outputs RMS-normed
//     (eps 1e-8) before each residual add;
//   * the logits scaled (0.196) and softcapped at 20.
//
// Every projection is read as the GGUF stores it (ggml's blocks,
// ops/ggml_native.h): a few rows by the native GEMV -- a row's sum the
// same however many rows run, so a verify's rows are decode rows bit for
// bit -- a prefill's by widening the weight into a scratch for the dense
// GEMM. The residual f32, the activations f16.
//
// K/V: every layer in the paged pool of the model's own ContextManager
// (branches share pages), the sliding layers windowed at read time: a
// decode row by shifting the page table and its position by the window's
// start, a prefill by attn_steel_paged's WIN twin.
//
// DFlash 2: a drafter (shared/dflash-drafter.h, llama.cpp's dflash GGUF)
// conditioned on the residual after layers 1 / 13 / 25 / 37 / 49, drafting
// with this model's raw token rows and raw head.

#include "generative-models/context-manager.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/i8-gemm.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"

#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace vpipe::metal_compute { class MetalCompute; class ComputeEncoder; }

namespace vpipe::genai {

class GgufFile;
class WeightSet;
class MetalDFlashDrafter;
class DFlashTarget;

class MetalMuseGlimmerModel {
public:
  struct Config {
    int   n_layers   = 52;
    int   hidden     = 6656;
    int   n_heads    = 32;
    int   n_kv_heads = 2;
    int   head_dim   = 128;
    int   ffn        = 19968;
    int   vocab      = 202048;
    int   window     = 2048;      // sliding layers
    float theta      = 5.0e5f;
    float eps        = 1e-5f;     // the input / q / k / final norms
    float post_eps   = 1e-8f;     // the sandwich norms
    float logit_scale = 0.19611613f;
    float logit_cap   = 20.0f;
    std::vector<bool> sliding;    // [n_layers]
    int   max_seq     = 1 << 20;  // per-context cap
    int   page_tokens = 256;
    int   max_pages   = 0;        // 0: the manager derives it

    int qd() const { return n_heads * head_dim; }
    int kd() const { return n_kv_heads * head_dim; }

    // From a `muse-glimmer` GGUF's metadata; false with `err` on anything
    // this port does not run.
    static bool from_gguf(const GgufFile& g, Config* out, std::string* err);
  };

  // True iff `path` (a .gguf, or a folder find_gguf_in_dir reads) is a
  // `muse-glimmer` GGUF.
  static bool is_muse_gguf(const std::string& path);
  // What the model holds of the GGUF's tensors: each as stored, but a
  // Q4_K projection repacked (q4u: 4.625 bits a weight against the
  // file's 4.5; the token table, gathered a row at a time, stays as
  // stored). The plan's figure for the weights; load() holds it.
  static std::size_t held_bytes(const GgufFile& g);
  // A q4u projection's bytes: N row records of K.
  static std::size_t q4u_bytes(int N, int K);
  // A DFlash 2 drafter's GGUF for `path`: `path` itself when it is one,
  // else one in it (a folder) or beside it (a file), else in the dflash/
  // folder there (unsloth's repository keeps its Q8_0 one there); a Q8_0
  // first. Empty when there is none.
  static std::string find_drafter(const std::string& path);

  // `ws` is the manager's set over the GGUF file (every tensor as stored,
  // shared/gguf-inkling2.h's converter); the model KEEPS it.
  static std::unique_ptr<MetalMuseGlimmerModel> load(
      std::shared_ptr<WeightSet> ws, const std::string& gguf_path,
      metal_compute::MetalCompute* mc, const Config& cfg,
      std::string* err = nullptr);
  ~MetalMuseGlimmerModel();

  // Rows a forward takes at most; a longer prompt runs in pieces.
  static constexpr int kPieceRows = 2048;
  // Rows the native GEMV kernel takes at once.
  static constexpr int kGemvRows = 8;
  // A forward of at most this many rows runs every row as a decode step
  // does (the GEMV in pieces of kGemvRows, the attention a row at a
  // time): a verify's block of up to 16 rows is its decode rows bit for
  // bit.
  static constexpr int kFewRows = 16;
  // ...and a forward of several SEGMENTS (a batched round's turns, each
  // at most kFewRows rows) up to this many rows in all: the projections'
  // decode-row kernels in pieces of kFewRows, the attention a segment at
  // a time -- each row still its decode row.
  static constexpr int kVerifyRows = 32;

  // Its working memory beside the weights: a prefill piece's buffers, the
  // widened weight, the logits rows, the paged K/V of `kv_tokens` at the
  // capacity the pool's doubling reaches (the plan's figure).
  // `i8` / `i8_tier` the stage's int8 prefill and its tier
  // (i8-prefill-tier.h): its activation codes, and on fast / token the
  // widest weight converted per call.
  // `draft_taps`: an attached DFlash drafter's tapped layers (the
  // features a forward keeps for it, a piece's rows of each).
  static std::size_t run_bytes(const Config& c, std::int64_t kv_tokens,
                               int contexts, bool i8 = false,
                               int i8_tier = 2, int draft_taps = 0);

  // The int8 prefill GEMMs (LOSSY; matrix-core GPUs, from the context's
  // row floor): on, and its tier (i8_prefill_tier: accurate per call,
  // fast, token -- rotated -- or token_plain; a weight is widened, then
  // put into the tier's layout per call). Decode and a verify never.
  void set_i8_gemm(bool on);
  void set_i8_tier(int tier);

  ContextManager* context_manager() { return _ctx.get(); }
  // int8 GEMMs the prefills ran (a test's engagement count)
  long i8_gemms() const { return _i8_gemms; }
  const Config& config() const { return _cfg; }

  // One forward over SEGMENTS (a context and its next rows, appended in
  // order). `ids` token ids, or `emb` [total, hidden] f32 rows used as the
  // inputs as they are (text rows from embed_rows -- already normed -- and
  // a vision tower's rows). Logits [k, vocab] f32 (scaled and softcapped)
  // for rows [logits_from, total) into `logits` when non-null. Segments
  // of at most kFewRows rows run each row as a decode step does.
  // `capture` (tests): the residual after every layer [n_layers][total *
  // hidden] f32.
  // The FLOPs every forward so far counted (credited to the meter as its
  // buffers retire).
  std::uint64_t flops_counted() const noexcept { return _tally.flushed(); }

  struct Segment {
    ContextId cid;
    int       row0 = 0;
    int       n    = 0;
  };
  bool forward(std::span<const Segment> segs,
               std::span<const std::int32_t> ids,
               const std::vector<float>* emb, int logits_from,
               std::vector<float>* logits,
               std::vector<std::vector<float>>* capture = nullptr);

  // A prompt of any length into `cid`, in pieces of kPieceRows; the last
  // row's logits to `logits`. `emb` as forward().
  bool prefill(ContextId cid, std::span<const std::int32_t> ids,
               const std::vector<float>* emb, std::vector<float>* logits);

  // The model's input rows of `ids`: RMS-normed table rows, f32 [n, H].
  std::vector<float> embed_rows(std::span<const std::int32_t> ids);

  // Bytes of K/V held now.
  std::size_t kv_bytes() const;
  // What the weights hold (every tensor read, as stored).
  std::size_t weight_bytes() const { return _weight_bytes; }
  bool uses_matrix_cores() const noexcept { return _use_mma2; }

  // ---- DFlash 2 -------------------------------------------------------
  // Attached, every forward writes its rows' residual after the drafter's
  // target layers (f16) to the tap buffer, and every forward but a verify
  // ingests them into the drafter's context -- of ONE context: the one a
  // prefill from position 0 started, until another does.
  bool attach_drafter(std::unique_ptr<MetalDFlashDrafter> d,
                      std::string* err);
  void detach_drafter();
  bool has_drafter() const noexcept { return _dfl != nullptr; }
  MetalDFlashDrafter* drafter() noexcept { return _dfl.get(); }
  // The drafter follows `cid` to its last position.
  bool drafter_ready(ContextId cid) const;
  // Drafts `L - 1` tokens after `anchor` (the token at the context's next
  // position, not yet in it) into `drafts`.
  bool draft(ContextId cid, std::int32_t anchor, int L,
             std::vector<std::int32_t>* drafts);
  // A verify: `ids` (the anchor and its drafts) through `cid` as decode
  // rows, every row's logits; the drafter is not fed. Then commit_verify
  // keeps the first `keep` rows (K/V rolled back past them) and feeds the
  // drafter those.
  bool verify(ContextId cid, std::span<const std::int32_t> ids,
              std::vector<float>* logits);
  bool commit_verify(ContextId cid, int rows, int keep);
  // SEVERAL CONTEXTS AT ONCE (a host decoding many clients): every
  // context's draft in one command buffer, the drafter switched to each
  // conversation's own cache in turn; then one forward() over their
  // segments verifies them all (each row a decode row), and commit_at
  // keeps a segment's first `keep` rows -- `row0` its first row among the
  // forward's `tap_rows`.
  struct DraftReq {
    ContextId                  cid;
    std::int32_t               anchor = -1;
    int                        L = 0;          // anchor + drafts
    std::vector<std::int32_t>* drafts = nullptr;
  };
  bool draft_many(std::span<const DraftReq> reqs);
  // Where the last draft_many left request i's candidates (DFlash 2):
  // the drafter's candidate row of its first draft position (last_cand_*
  // / last_selector_hidden rows), or -1 where a later request's draft
  // overwrote them (a forward each).
  int draft_cand_row(std::size_t i) const {
    return i < _draft_cand.size() ? _draft_cand[i] : -1;
  }
  // forward() without feeding the drafter (commit_at feeds what is kept)
  bool verify_many(std::span<const Segment> segs,
                   std::span<const std::int32_t> ids,
                   std::vector<float>* logits);
  bool commit_at(ContextId cid, int tap_rows, int row0, int rows, int keep);
  // DRAFT TREES: a segment's rows may form a tree -- parent[row0 + r] the
  // row (within its segment) row r follows, -1 its first (the anchor), a
  // parent before its child. Each row runs as the decode row at its DEPTH
  // does, reading its ancestors' keys (sdpa_paged_gqa_kbl128_g16_tree), so
  // a kept row's bits are the decode's. Few rows only (a segment's at most
  // kFewRows); false (nothing appended) otherwise. commit_path then keeps
  // `path` (a segment's rows in order, path[0] == 0, each a child of the
  // one before): their K/V and taps moved to the first path.size() slots,
  // the rest rolled back, the drafter fed as commit_at feeds it.
  bool verify_tree(std::span<const Segment> segs,
                   std::span<const std::int32_t> ids,
                   std::span<const int> parent,
                   std::vector<float>* logits);
  bool commit_path(ContextId cid, int tap_rows, int row0, int rows,
                   std::span<const int> path);
  // A context released: the drafter forgets it if it followed it.
  void drop_context(ContextId cid);

  // Bench: ms of `iters` GEMVs of layer 0's ffn_gate (which 0), ffn_down
  // (1) or q (2) over R rows, in one command buffer.
  double bench_gemv(int which, int R, int iters);

  // Tests: the raw (unnormed) token rows and raw head, as the drafter
  // sees them.
  DFlashTarget* dflash_target() noexcept;

private:
  MetalMuseGlimmerModel() = default;
  class Hooks;

  // A projection as the file stores it: ggml type, N rows of K; its
  // kernels specialized to the type (function constant 0). A Q4_K one
  // is held repacked (`q4u`, ops/muse_glimmer.metal) and runs the q4u
  // kernels, which take no constant.
  GpuFlopsTally _tally;
  // _tally flushed on `stream`, the drafter's encoded work with it
  void flush_flops_(metal_compute::CommandStream& stream);
  struct Lin {
    std::uint32_t type = 0;
    int N = 0, K = 0;
    bool q4u = false;
    metal_compute::SharedBuffer w;
    metal_compute::ComputeFunction gemv[4], gemv32[4], deq;
    bool valid() const { return !w.empty(); }
  };
  struct Layer {
    bool sliding = true;
    Lin wq, wk, wv, wg, wo, ffn_gate, ffn_up, ffn_down;
    // f32
    metal_compute::SharedBuffer attn_norm, post_attn_norm, ffn_norm,
        post_ffn_norm, q_norm, k_norm;
  };
  struct Scratch {
    int rows = 0, logit_rows = 0, segs = 0;
    metal_compute::SharedBuffer x;              // f32 [rows, H]
    metal_compute::SharedBuffer hn, o;          // T [rows, H]
    metal_compute::SharedBuffer q, g, at, og;   // T [rows, qd]
    metal_compute::SharedBuffer k, v;           // T [rows, kd]
    metal_compute::SharedBuffer qh, ah, kh, vh; // T heads
    metal_compute::SharedBuffer fg, fu;         // T [rows, F]
    metal_compute::SharedBuffer ids, pos, pgt;
    metal_compute::SharedBuffer tree, moves;    // int [rows][17], [2 rows]
    metal_compute::SharedBuffer tmoves;         // the taps' moves
    metal_compute::SharedBuffer oacc, m, l;     // decode attention parts
    metal_compute::SharedBuffer deq;            // a widened weight
    metal_compute::SharedBuffer lrows, lg;      // the logits' rows
    metal_compute::SharedBuffer taps;           // T [nT, rows, H]
  };
  bool ensure_scratch_(int rows, int logit_rows, int segs,
                       int tbl_pages = 1);

  Lin specialize_(std::uint32_t type, int N, int K,
                  metal_compute::SharedBuffer w) const;
  // y[M, N] (T) = x[M, K] (T) . W^T: a few rows by the native GEMV, more
  // by widening W into the scratch for the dense GEMM.
  void lin_(metal_compute::ComputeEncoder& enc, const Lin& w,
            const metal_compute::SharedBuffer& x, std::size_t xoff,
            const metal_compute::SharedBuffer& y, std::size_t yoff, int M);
  // The native GEMV over up to kFewRows rows, kGemvRows at a time
  // (ld = K / N): T or f32 out,
  // times `scale`, capped at `cap`.
  void gemv_(metal_compute::ComputeEncoder& enc, const Lin& w,
             const metal_compute::SharedBuffer& x, std::size_t xoff,
             const metal_compute::SharedBuffer& y, std::size_t yoff, int M,
             bool f32, float scale, float cap);
  // The q4u GEMV over up to kFewRows rows (one dispatch, its tiles along
  // z); SWIGLU form: y = silu(x W_gate^T) * (x W_up^T).
  void q4u_gemv_(metal_compute::ComputeEncoder& enc, const Lin& w,
                 const metal_compute::SharedBuffer& x, std::size_t xoff,
                 const metal_compute::SharedBuffer& y, std::size_t yoff,
                 int M, bool f32, float scale, float cap);
  void q4u_swiglu_(metal_compute::ComputeEncoder& enc, const Lin& gate,
                   const Lin& up, const metal_compute::SharedBuffer& x,
                   const metal_compute::SharedBuffer& y, int M);
  void gemm_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x, std::size_t xoff,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer& y, std::size_t yoff, int M,
             int N, int K);
  // raw rows (T) of the ids at `ids_off` (drafter)
  void encode_embed_raw_(metal_compute::ComputeEncoder& enc,
                         const metal_compute::SharedBuffer& ids,
                         std::size_t ids_off,
                         const metal_compute::SharedBuffer& out, int n);
  // raw logits (T, [n, vocab]) of rows x (T, [n, H])
  void encode_head_raw_(metal_compute::ComputeEncoder& enc,
                        const metal_compute::SharedBuffer& x,
                        std::size_t x_off,
                        const metal_compute::SharedBuffer& logits, int n);
  bool forward_(std::span<const Segment> segs,
                std::span<const std::int32_t> ids,
                const std::vector<float>* emb, int logits_from,
                std::vector<float>* logits,
                std::vector<std::vector<float>>* capture, bool ingest);
  metal_compute::CommandStream& stream_();

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<ContextManager> _ctx;
  std::vector<Layer> _layers;
  Lin _embed, _output;
  metal_compute::SharedBuffer _output_norm, _tab, _invf;
  std::size_t _weight_bytes = 0;

  metal_compute::ComputeLibrary _lib, _lib_elt, _lib_dense, _lib_mma,
      _lib_sdpa, _lib_attn;
  metal_compute::ComputeFunction _fn_embed, _fn_rms, _fn_post_add,
      _fn_post_add_rms, _fn_heads, _fn_gate, _fn_swiglu, _fn_to_elt,
      _fn_kv_write, _fn_dec_attn, _fn_dec_kbl, _fn_dec_kbl_tree,
      _fn_kv_move, _fn_row_move, _fn_dec_merge, _fn_attn,
      _fn_attn_win, _fn_gemm, _fn_gemm32, _fn_mma, _fn_mma_deep,
      _fn_mma_tn2, _fn_q4u_pack, _fn_q4u_deq;
  std::unique_ptr<I8GemmContext> _i8;
  int _i8_want = -1, _i8_tier = 2;
  long _i8_gemms = 0;
  metal_compute::SharedBuffer _i8f_codes, _i8f_scales;
  bool i8_gemm_(metal_compute::ComputeEncoder& enc,
                const metal_compute::SharedBuffer& x, std::size_t xoff,
                const metal_compute::SharedBuffer& wd,
                const metal_compute::SharedBuffer& y, std::size_t yoff,
                int M, int N, int K);
  // the q4u rows on the matrix units (qmv_nax_rows.metal): [SK index]
  // [rows 1-8 / 9-16] [elt / f32 out]; SK 1, 2, 4, 8, 16
  metal_compute::ComputeLibrary _lib_nax;
  metal_compute::ComputeFunction _fn_nq[5][2][2];
  // a Q6_K linear's rows on the matrix units, its blocks read in place
  // (beside the q4u ones: decode and verify rows alike); [sk][r16][f32].
  // VPIPE_MUSE_NAX_Q6K=0 keeps the ALU GEMV (the A/B)
  metal_compute::ComputeFunction _fn_nq6[5][2][2];
  bool nax_rows_() const;
  // true where the Q6_K rows ran on the matrix units
  bool nax_q6k_gemv_(metal_compute::ComputeEncoder& enc, const Lin& w,
                     const metal_compute::SharedBuffer& x, std::size_t xoff,
                     const metal_compute::SharedBuffer& y, std::size_t yoff,
                     int M, bool f32, float scale, float cap);
  void nax_gemv_(metal_compute::ComputeEncoder& enc, const Lin& w,
                 const metal_compute::SharedBuffer& x, std::size_t xoff,
                 const metal_compute::SharedBuffer& y, std::size_t yoff,
                 int M, bool f32, float scale, float cap);
  // the q4u GEMV's tiles (1, 2, 4 rows): T out, f32 out, SwiGLU
  metal_compute::ComputeFunction _fn_q4u[3], _fn_q4u32[3], _fn_q4u_sw[3];
  bool _use_mma2 = false;
  unsigned _rt = 256;   // threads a row kernel takes
  Scratch _s;
  metal_compute::CommandStream _cs;

  // ---- DFlash -------------------------------------------------------
  std::unique_ptr<MetalDFlashDrafter> _dfl;
  std::unique_ptr<Hooks> _hooks;
  std::vector<int> _tap_layers;   // the residual after these layers
  // The context whose cache the drafter holds now; the drafter keeps
  // the other conversations' aside (select_context). Known: the
  // contexts whose positions it has been fed.
  ContextId _dfl_cid{};
  std::set<std::uint64_t> _dfl_known;
  void dfl_select_(ContextId cid, bool fresh);
  int _tap_rows = 0;              // rows the last forward tapped
  // A verify's kept rows not yet fed to the drafter: encoded into the next
  // command buffer (a draft's or a forward's, ahead of anything that
  // writes the taps) rather than one of its own and a wait
  struct Owed {
    ContextId cid;
    int tap_rows = 0, row0 = 0, keep = 0, pos = 0;
  };
  std::vector<Owed> _ing;
  void flush_ingest_(metal_compute::ComputeEncoder& enc);
  metal_compute::SharedBuffer _dids, _dout;   // a draft's ids
  int _q6k_seen = 0, _q6k_nax = 0;   // (VPIPE_MUSE_PROFILE's counts)
  bool _few = false;   // (forward_: every row a decode row; lin_ reads)
  std::vector<int> _tree_par;   // verify_tree's parents (empty: a chain)
  std::vector<int> _draft_cand;   // draft_many's candidate rows
  std::vector<metal_compute::SharedBuffer> _dids_many;   // draft_many's
  metal_compute::SharedBuffer _dcat;   // draft_many's blocks in one forward
};

}  // namespace vpipe::genai

#endif
