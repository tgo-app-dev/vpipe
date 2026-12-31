#ifndef GENERATIVE_MODELS_SHARED_METAL_SPARK_ATTENTION_H
#define GENERATIVE_MODELS_SHARED_METAL_SPARK_ATTENTION_H

// Spark-Attn on the metal-compute backend. The method, and the CPU
// oracle these kernels are checked against, are in spark-attention.h.
//
// THE SHAPE OF A CALL. Reblocking, routing and the anchor summaries are
// this file's kernels (spark_attn.metal); the attention itself is the
// tree's own flash kernel, as Sol's is:
//
//   spark_m2 / spark_ridge / spark_norm     the metric, per side
//   spark_init + per level spark_fit / spark_split   the two orders
//   spark_gather x3                          permuted Q, K|V, dense Q
//   spark_means / spark_anchor / spark_reweight      the summaries
//   spark_route                              top-k as steel's CSR + flags
//   attn_steel[_nax] (has_mask + has_block_mask + export_ml)
//                                            the summary half: keys AK,
//                                            values AV, an additive per-
//                                            key bias LM, the kept
//                                            blocks masked out
//   attn_steel[_nax] (has_spans + export_ml) the exact half
//   sol_merge_ml_mma                         the two softmaxes, one output
//   attn_steel[_nax]                         the dense rows
//   spark_scatter x2                         back to the caller's rows
//
// One encoder, no host round trip: the orders and the routing never leave
// the GPU.
//
// MHA only (kv_heads == heads): every model it serves today is.

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/spark-attention.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class MetalSparkAttention {
 public:
  // Null (with `err` set) when a kernel does not validate -- a host whose
  // libraries predate Spark among them.
  static std::unique_ptr<MetalSparkAttention>
  load(metal_compute::MetalCompute* mc, bool bf16, std::string* err);

  // Whether a geometry can run: a segment of at least two whole blocks
  // and at most the routing kernel's key blocks, head dim 64 or 128.
  static bool supports(int tokens, int seg0, int n, int d,
                       std::string* why = nullptr);

  // Scratch one call allocates at this geometry, every share of key
  // blocks kept included. Exact for THIS segment `n`, and NOT monotone in
  // it: the rows outside the segment (dense) shrink as it grows. A
  // caller that knows only a range books the larger of its two ends.
  static std::size_t scratch_bytes(int heads, int tokens, int n, int d,
                                   bool nax);

  // One call: q/k/v/out head-major [H, tokens, D] in the element type;
  // the sparse segment is rows [seg0, seg0 + n). Everything else is
  // exact keys and dense queries.
  bool encode(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& q,
              const metal_compute::SharedBuffer& k,
              const metal_compute::SharedBuffer& v,
              metal_compute::SharedBuffer& out, int heads, int tokens,
              int d, int seg0, int n, float scale,
              const spark::Config& cfg, std::string* err);

  // A RECTANGULAR CALL: queries that are not its keys. One side's rows
  // per head (`tokens`, the buffer's extent) and its sparse segment
  // [seg0, seg0 + n). The query rows outside their segment (and its
  // remainder) are dense over every key; the key rows outside theirs (and
  // its remainder) exact for every sparse query -- the square call's two
  // rules, each on its own side. MiniMax-H3's video attention map runs
  // one per run of frames: the run's queries against the keys the map
  // lets them attend, gathered.
  struct Side {
    int tokens = 0;
    int seg0 = 0;
    int n = 0;
  };
  static bool supports_rect(const Side& q, const Side& k, int d,
                            std::string* why = nullptr);
  // Whether this host's library carries the rectangular kernels
  // (spark_route_rect, spark_means_side): optional contract entries.
  bool rect_available() const {
    return _fn_route_rect.valid() && _fn_means_side.valid();
  }
  // Scratch a rectangular call holds at this geometry (every share kept).
  // The large buffers only GROW across rect calls, so a caller running
  // several geometries books the largest of each term -- rect_scratch_max.
  static std::size_t rect_scratch_bytes(int heads, const Side& q,
                                        const Side& k, int d, bool nax);
  // ...and for several calls sharing one object: each grow-only buffer at
  // the largest any call needs, plus every call's own host state.
  static std::size_t rect_scratch_max(
      int heads, const std::vector<std::pair<Side, Side>>& calls, int d,
      bool nax);
  // Grows the scratch for a call of this geometry ahead of encoding, so a
  // command buffer holding several calls holds one set of buffers rather
  // than every size it grew through.
  bool reserve_rect(int heads, const Side& q, const Side& k, int d,
                    std::string* err);
  // q/out [H, q.tokens, D], k/v [H, k.tokens, D], head-major.
  //
  // SEVERAL GEOMETRIES IN ONE COMMAND BUFFER: the buffers the HOST writes
  // (the tree's nodes, the steel parameters) are kept per geometry and
  // written once, so calls of different shapes encoded back to back each
  // read their own at run time; the GPU-written scratch is shared, which
  // the encoder's serial order makes safe.
  bool encode_rect(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& q,
                   const metal_compute::SharedBuffer& k,
                   const metal_compute::SharedBuffer& v,
                   metal_compute::SharedBuffer& out, int heads, int d,
                   const Side& qs, const Side& ks, float scale,
                   const spark::Config& cfg, std::string* err);

  // SAGE ON THE EXACT HALF (int8 QK, and with cfg.pv8 the int8 P*V), as
  // Sol composes it: the prologue runs inside encode() over Spark's own
  // regrouped Q / K / V, K quantized RAW (MetalSolAttention::compose's
  // argument holds here too: the row's softmax is split across two
  // halves, so K's mean does not cancel). Borrowed for the following
  // encodes; nullptr (the default) the f16 exact half. Matrix cores only;
  // a prologue that refuses leaves the half f16 and sage_engaged() false.
  void set_sage(const MetalSageAttention* sage, const sage::Config& cfg);
  bool sage_engaged() const noexcept { return _sage_on; }

  // PER-HEAD SINK LOGITS ([H], the element type; borrowed for the
  // following encodes, nullptr none): each query row's softmax carries
  // one more term, exp(sink), with no value -- in the merge of the two
  // halves (Sol's sink merge) and in the dense rows' steel kernel.
  // Optional: a host whose Sol has no sink merge leaves
  // sinks_available() false and an encode with sinks is refused.
  void set_sinks(const metal_compute::SharedBuffer* sinks) noexcept {
    _sinks = sinks;
  }
  bool sinks_available() const noexcept { return _fn_merge_sinks.valid(); }

  // THE ORDERS the last encode built, read back after its command buffer
  // ran: [H, n] each, segment-local ([placed | remainder]). For tests.
  // The last call's orders (a rectangular one's: q [H, q.n], k [H, k.n]).
  spark::Orders orders() const;

  // What the last encode routed (closed-form: every query block keeps
  // the same count).
  long long exact_blocks() const { return _exact; }
  long long total_blocks() const { return _total; }

  bool uses_matrix_cores() const { return _nax; }
  std::size_t resident_bytes() const;
  // Gives back the scratch (a model held warm between graphs).
  void release_scratch();

 private:
  MetalSparkAttention() = default;
  bool ensure_scratch_(int heads, int tokens, int n, int d, std::string*);
  // The rectangular call's per-geometry host state, and its grow-only
  // scratch.
  struct RectState {
    std::vector<int> qlevel, klevel;   // level offsets into `nodes`
    std::vector<int> qcount, kcount;   // nodes per level
    std::vector<int> qblocks0, kblocks0;   // the first node's blocks
    int max_nodes = 1;
    metal_compute::SharedBuffer nodes, p_exact, p_approx, p_dense, p_mask,
        p_span, p_bounds;
    metal_compute::ComputeFunction exact, approx, dense;
    metal_compute::ComputeFunction exact_sage[2];
    bool aq_ex = false, ak_ex = false;
  };
  RectState* rect_state_(int heads, const Side& qs, const Side& ks, int d,
                         float scale, float ratio, std::string* err);
  bool ensure_rect_scratch_(int heads, const Side& qs, const Side& ks,
                            int d, std::string* err);
  bool ensure_steel_(std::string* err);
  const metal_compute::ComputeFunction& exact_fn_(int sage_mode,
                                                  std::string* err);
  metal_compute::ComputeFunction
  steel_(const metal_compute::FunctionConstants& fc) const;

  metal_compute::MetalCompute* _mc = nullptr;
  bool _bf16 = true;
  bool _nax = false;
  int  _bq = 32, _bk = 16;
  metal_compute::ComputeLibrary _lib, _lib_sol, _lib_steel, _lib_nax;
  metal_compute::ComputeFunction _fn_m2, _fn_ridge, _fn_norm, _fn_init,
      _fn_fit, _fn_split, _fn_gather, _fn_means, _fn_anchor, _fn_reweight,
      _fn_route, _fn_scatter, _fn_merge, _fn_merge_sinks;
  metal_compute::ComputeFunction _fn_route_rect, _fn_means_side;
  metal_compute::ComputeFunction _fn_exact, _fn_approx, _fn_dense,
      _fn_dense_sinks;
  const metal_compute::SharedBuffer* _sinks = nullptr;
  // The exact half with Sage's QK (1) and its P*V too (2).
  metal_compute::ComputeFunction _fn_exact_sage[2];
  MetalSageAttention* _sage = nullptr;
  sage::Config _sage_cfg{};
  bool _sage_on = false;

  // Geometry of the scratch below.
  int _heads = 0, _tokens = 0, _n = 0, _d = 0, _nb = 0, _kk = -1;
  int _steel_key[4] = {-1, -1, -1, -1};
  std::vector<std::vector<spark::Node>> _plan;
  std::vector<int> _level_off;
  int _max_nodes = 0;
  int _nqs = 0, _len = 0;
  long long _exact = 0, _total = 0;

  metal_compute::SharedBuffer _m2, _n2, _keys, _order, _tmp, _nodes, _u;
  metal_compute::SharedBuffer _qp, _kp, _vp, _qd, _od;
  metal_compute::SharedBuffer _qc, _kc, _anchor, _ak, _av, _bias;
  metal_compute::SharedBuffer _qb_off, _qb_blk, _flags;
  metal_compute::SharedBuffer _o_e, _m_e, _l_e, _o_a, _m_a, _l_a;
  metal_compute::SharedBuffer _p_exact, _p_approx, _p_dense, _p_mask,
      _p_span, _p_bounds;
  // Rectangular: the states by geometry, and the scratch's capacity (the
  // large buffers above, grown to the largest call; 0 = square-owned).
  std::vector<std::pair<std::vector<std::int64_t>,
                        std::unique_ptr<RectState>>> _rect_states;
  bool _rect_owned = false;
  int _rq_n = 0, _rk_n = 0;   // the last rectangular call's sides
};

}  // namespace genai
}  // namespace vpipe

#endif  // GENERATIVE_MODELS_SHARED_METAL_SPARK_ATTENTION_H
