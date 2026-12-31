#include "generative-models/shared/metal-spark-attention.h"

#include "generative-models/shared/metal-sol-attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::FunctionConstants;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

constexpr int kSteelBQ = 32, kSteelBK = 16;   // attn_steel
constexpr int kNaxBQ = 64, kNaxBK = 32;       // attn_steel_nax
constexpr int kMaxNB = 6144;                  // spark_route's SPARK_MAX_NB
constexpr unsigned kInitThreads = 1024;
constexpr unsigned kRouteThreads = 256;

// AttnParams as the vendored Metal header lays it out (see
// metal-sol-attention.cc).
struct AttnP {
  int B, H, D, qL, kL, gqa;
  float scale;
  int NQ, NK, NQa, NKa, qL_rem, kL_rem, qL_off;
  std::int64_t Qs[3], Ks[3], Vs[3], Os[3];
};

void
fill_params(AttnP* p, int heads, int d, int ql, int kl, int bq, int bk,
            float scale)
{
  std::memset(p, 0, sizeof(*p));
  p->B = 1; p->H = heads; p->D = d; p->qL = ql; p->kL = kl; p->gqa = 1;
  p->scale = scale;
  p->NQ = (ql + bq - 1) / bq;
  p->NK = (kl + bk - 1) / bk;
  p->NQa = ql / bq;
  p->NKa = kl / bk;
  p->qL_rem = ql - p->NQa * bq;
  p->kL_rem = kl - p->NKa * bk;
  const std::int64_t q[3] = {(std::int64_t)heads * ql * d,
                             (std::int64_t)ql * d, d};
  const std::int64_t k[3] = {(std::int64_t)heads * kl * d,
                             (std::int64_t)kl * d, d};
  for (int i = 0; i < 3; ++i) {
    p->Qs[i] = q[i]; p->Os[i] = q[i]; p->Ks[i] = k[i]; p->Vs[i] = k[i];
  }
}

// Split threadgroup for a node of `len` rows: about eight rows a thread.
unsigned
split_threads(int len)
{
  unsigned t = 64;
  while (t < 1024u && (int)t * 8 < len) { t *= 2; }
  return t;
}

struct Geometry {
  int nb, placed, rem, td, nqs, per, len, kk;
};

Geometry
geometry(int tokens, int n, int bq, int bk, float ratio)
{
  Geometry g;
  g.nb = n / spark::kBlock;
  g.placed = g.nb * spark::kBlock;
  g.rem = n - g.placed;
  g.td = tokens - g.placed;
  g.nqs = g.nb * (spark::kBlock / bq);
  g.per = spark::kBlock / bk;
  g.kk = spark::topk_count(ratio, g.nb);
  const int sink0 = g.placed / bk, sink1 = (tokens + bk - 1) / bk;
  g.len = g.kk * g.per + (sink1 - sink0);
  return g;
}

// A rectangular call's geometry: each side its own blocks.
struct GeoR {
  int nbq, pq, tdq, nqs, nbk, pk, per, kk, len, sink0, sink1;
};

GeoR
geometry_rect(const MetalSparkAttention::Side& qs,
              const MetalSparkAttention::Side& ks, int bq, int bk,
              float ratio)
{
  GeoR g;
  g.nbq = qs.n / spark::kBlock;
  g.pq = g.nbq * spark::kBlock;
  g.tdq = qs.tokens - g.pq;
  g.nqs = g.nbq * (spark::kBlock / bq);
  g.nbk = ks.n / spark::kBlock;
  g.pk = g.nbk * spark::kBlock;
  g.per = spark::kBlock / bk;
  g.kk = spark::topk_count(ratio, g.nbk);
  g.sink0 = g.pk / bk;
  g.sink1 = (ks.tokens + bk - 1) / bk;
  g.len = g.kk * g.per + (g.sink1 - g.sink0);
  return g;
}

std::size_t
pg_(std::size_t x)
{
  constexpr std::size_t kPage = 16384;
  return (std::max<std::size_t>(x, 16) + kPage - 1) / kPage * kPage;
}

// The rectangular call's grow-only buffers, in one list: each entry the
// bytes that buffer needs for this call (every share kept).
std::vector<std::size_t>
rect_terms(int heads, const MetalSparkAttention::Side& qs,
           const MetalSparkAttention::Side& ks, int d, int bq, int bk)
{
  const GeoR g = geometry_rect(qs, ks, bq, bk, 1.0f);
  const std::size_t H = (std::size_t)heads, D = (std::size_t)d, e = 2;
  int max_nodes = 1;
  for (int nb : {g.nbq, g.nbk}) {
    for (const auto& l : spark::plan_tree(nb)) {
      max_nodes = std::max(max_nodes, (int)l.size());
    }
  }
  const std::size_t nn = (std::size_t)qs.n + (std::size_t)ks.n;
  return {
      2 * H * D * D * 4,                                  // m2
      H * nn * 4, H * nn * 4, H * nn * 4, H * nn * 4,     // n2 keys ord tmp
      H * (std::size_t)max_nodes * D * 4,                 // u
      H * (std::size_t)g.pq * D * e,                      // qp
      H * (std::size_t)ks.tokens * D * e,                 // kp
      H * (std::size_t)ks.tokens * D * e,                 // vp
      H * (std::size_t)g.tdq * D * e,                     // qd
      H * (std::size_t)g.tdq * D * e,                     // od
      H * (std::size_t)g.nbq * D * 4,                     // qc
      H * (std::size_t)g.nbk * D * 4,                     // kc
      H * D * 4,                                          // anchor
      H * (std::size_t)g.nbk * D * e,                     // ak
      H * (std::size_t)g.nbk * D * e,                     // av
      H * (std::size_t)g.nbk * e,                         // bias
      H * (std::size_t)(g.nqs + 1) * 4,                   // qb_off
      H * (std::size_t)g.nqs * g.len * 4,                 // qb_blk
      H * (std::size_t)g.nqs * g.nbk,                     // flags
      H * (std::size_t)g.pq * D * e,                      // o_e
      H * (std::size_t)g.pq * D * e,                      // o_a
      H * (std::size_t)g.pq * 4, H * (std::size_t)g.pq * 4,   // m_e l_e
      H * (std::size_t)g.pq * 4, H * (std::size_t)g.pq * 4,   // m_a l_a
  };
}

// A call's own host state: the two trees' nodes and seven small buffers.
std::size_t
rect_state_bytes(const MetalSparkAttention::Side& qs,
                 const MetalSparkAttention::Side& ks)
{
  std::size_t nodes = 0;
  for (int nb : {qs.n / spark::kBlock, ks.n / spark::kBlock}) {
    for (const auto& l : spark::plan_tree(nb)) { nodes += l.size(); }
  }
  return pg_(nodes * 3 * 4) + 6 * pg_(0);
}

}  // namespace

std::unique_ptr<MetalSparkAttention>
MetalSparkAttention::load(MetalCompute* mc, bool bf16, std::string* err)
{
  auto fail = [&](const char* m) {
    if (err != nullptr) { *err = m; }
    return std::unique_ptr<MetalSparkAttention>();
  };
  if (mc == nullptr) { return fail("no metal-compute backend"); }
  auto s = std::unique_ptr<MetalSparkAttention>(new MetalSparkAttention());
  s->_mc = mc;
  s->_bf16 = bf16;
  s->_lib = mc->load_library(bf16 ? "spark_attn_bf16" : "spark_attn");
  s->_lib_sol = mc->load_library(bf16 ? "sol_attn_mma_bf16" : "sol_attn_mma");
  s->_lib_steel = mc->load_library("attn_steel");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_SPARK_NO_NAX") == nullptr) {
    s->_lib_nax = mc->load_library("attn_steel_nax");
    s->_nax = s->_lib_nax.valid();
  }
  s->_bq = s->_nax ? kNaxBQ : kSteelBQ;
  s->_bk = s->_nax ? kNaxBK : kSteelBK;
  if (!s->_lib.valid() || !s->_lib_sol.valid() || !s->_lib_steel.valid()) {
    return fail("spark_attn needs its kernels, Sol's merge and the steel "
                "attention library");
  }
  s->_fn_m2 = s->_lib.function("spark_m2");
  s->_fn_ridge = s->_lib.function("spark_ridge");
  s->_fn_norm = s->_lib.function("spark_norm");
  s->_fn_init = s->_lib.function("spark_init");
  s->_fn_fit = s->_lib.function("spark_fit");
  s->_fn_split = s->_lib.function("spark_split");
  s->_fn_gather = s->_lib.function("spark_gather");
  s->_fn_means = s->_lib.function("spark_means");
  s->_fn_anchor = s->_lib.function("spark_anchor");
  s->_fn_reweight = s->_lib.function("spark_reweight");
  s->_fn_route = s->_lib.function("spark_route");
  s->_fn_scatter = s->_lib.function("spark_scatter");
  s->_fn_merge = s->_lib_sol.function("sol_merge_ml_mma");
  // Optional (sinks_available()).
  s->_fn_merge_sinks = s->_lib_sol.function("sol_merge_ml_sinks_mma");
  // Optional (rect_available()): a host older than them leaves both
  // invalid, and encode_rect refuses.
  s->_fn_route_rect = s->_lib.function("spark_route_rect");
  s->_fn_means_side = s->_lib.function("spark_means_side");
  for (const auto* f :
       {&s->_fn_m2, &s->_fn_ridge, &s->_fn_norm, &s->_fn_init, &s->_fn_fit,
        &s->_fn_split, &s->_fn_gather, &s->_fn_means, &s->_fn_anchor,
        &s->_fn_reweight, &s->_fn_route, &s->_fn_scatter, &s->_fn_merge}) {
    if (!f->valid()) { return fail("spark_attn kernels did not validate"); }
  }
  return s;
}

bool
MetalSparkAttention::supports(int tokens, int seg0, int n, int d,
                              std::string* why)
{
  auto no = [&](const char* m) {
    if (why != nullptr) { *why = m; }
    return false;
  };
  if (d != 64 && d != 128) { return no("head dim 64 or 128"); }
  if (seg0 < 0 || n < 2 * spark::kBlock || seg0 + n > tokens) {
    return no("a sparse segment of at least two whole 64-row blocks");
  }
  if (n / spark::kBlock > kMaxNB) {
    return no("more key blocks than the routing kernel holds");
  }
  return true;
}

std::size_t
MetalSparkAttention::scratch_bytes(int heads, int tokens, int n, int d,
                                   bool nax)
{
  const Geometry g = geometry(tokens, n, nax ? kNaxBQ : kSteelBQ,
                              nax ? kNaxBK : kSteelBK, 1.0f);
  // `len` at the largest share a call can keep (all of it), so the
  // figure bounds every ratio.
  const std::size_t H = (std::size_t)heads, D = (std::size_t)d;
  const std::size_t e = 2;   // f16 / bf16
  int max_nodes = 0;
  for (const auto& l : spark::plan_tree(g.nb)) {
    max_nodes = std::max(max_nodes, (int)l.size());
  }
  // Buffer by buffer as ensure_scratch_ makes them, each in whole 16 KB
  // pages (what the device takes; the parameter buffers, a page each, are
  // an upper bound -- the small ones come out of a shared heap).
  auto pg = [](std::size_t x) {
    constexpr std::size_t kPage = 16384;
    return (std::max<std::size_t>(x, 16) + kPage - 1) / kPage * kPage;
  };
  const std::size_t nn = (std::size_t)n;
  const std::size_t P = (std::size_t)g.placed, NB = (std::size_t)g.nb;
  const std::size_t TD = (std::size_t)g.td;   // rows outside: dense
  std::size_t b = 0;
  b += pg(2 * H * D * D * 4);                           // m2
  b += 4 * pg(2 * H * nn * 4);                          // n2 keys order tmp
  b += pg(2 * NB * 3 * 4);                              // nodes (bounded)
  b += pg(2 * H * (std::size_t)std::max(max_nodes, 1) * D * 4);   // u
  b += pg(H * P * D * e);                               // qp
  b += 2 * pg(H * (std::size_t)tokens * D * e);         // kp, vp
  b += 2 * pg(H * TD * D * e);                          // qd, od
  b += 2 * pg(H * NB * D * 4) + pg(H * D * 4);          // qc, kc, anchor
  b += 2 * pg(H * NB * D * e) + pg(H * NB * e);         // ak, av, bias
  b += pg(H * (std::size_t)(g.nqs + 1) * 4);            // qb_off
  b += pg(H * (std::size_t)g.nqs * g.len * 4);          // qb_blk
  b += pg(H * (std::size_t)g.nqs * NB);                 // flags
  b += 2 * pg(H * P * D * e);                           // o_e, o_a
  b += 4 * pg(H * P * 4);                               // m/l, e/a
  b += 6 * pg(0);                                       // the parameters
  return b;
}

bool
MetalSparkAttention::ensure_scratch_(int heads, int tokens, int n, int d,
                                     std::string* err)
{
  if (!_rect_owned && _heads == heads && _tokens == tokens && _n == n &&
      _d == d && !_qp.empty()) {
    return true;
  }
  release_scratch();
  _rect_owned = false;
  const Geometry g = geometry(tokens, n, _bq, _bk, 1.0f);
  _plan = spark::plan_tree(g.nb);
  _level_off.clear();
  std::vector<int> flat;
  _max_nodes = 1;
  for (const auto& l : _plan) {
    _level_off.push_back((int)(flat.size() / 3));
    for (const spark::Node& nd : l) {
      flat.push_back(nd.start); flat.push_back(nd.blocks);
      flat.push_back(nd.left);
    }
    _max_nodes = std::max(_max_nodes, (int)l.size());
  }
  const std::size_t H = (std::size_t)heads, D = (std::size_t)d;
  const std::size_t e = 2;
  auto mk = [&](std::size_t bytes) {
    return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  };
  _m2 = mk(2 * H * D * D * 4);
  _n2 = mk(2 * H * n * 4);
  _keys = mk(2 * H * n * 4);
  _order = mk(2 * H * n * 4);
  _tmp = mk(2 * H * n * 4);
  _nodes = mk(flat.size() * 4);
  if (!flat.empty() && !_nodes.empty()) {
    std::memcpy(_nodes.contents(), flat.data(), flat.size() * 4);
  }
  _u = mk(2 * H * (std::size_t)_max_nodes * D * 4);
  _qp = mk(H * g.placed * D * e);
  _kp = mk(H * tokens * D * e);
  _vp = mk(H * tokens * D * e);
  _qd = mk(H * (std::size_t)g.td * D * e);
  _od = mk(H * (std::size_t)g.td * D * e);
  _qc = mk(H * g.nb * D * 4);
  _kc = mk(H * g.nb * D * 4);
  _anchor = mk(H * D * 4);
  _ak = mk(H * g.nb * D * e);
  _av = mk(H * g.nb * D * e);
  _bias = mk(H * g.nb * e);
  _qb_off = mk(H * (std::size_t)(g.nqs + 1) * 4);
  _qb_blk = mk(H * (std::size_t)g.nqs * g.len * 4);
  _flags = mk(H * (std::size_t)g.nqs * g.nb);
  _o_e = mk(H * g.placed * D * e);
  _o_a = mk(H * g.placed * D * e);
  _m_e = mk(H * g.placed * 4);
  _l_e = mk(H * g.placed * 4);
  _m_a = mk(H * g.placed * 4);
  _l_a = mk(H * g.placed * 4);
  _p_exact = mk(sizeof(AttnP));
  _p_approx = mk(sizeof(AttnP));
  _p_dense = mk(sizeof(AttnP));
  _p_mask = mk(3 * sizeof(std::int64_t));
  _p_span = mk(5 * sizeof(int));
  _p_bounds = mk(2 * sizeof(int));
  for (const SharedBuffer* b :
       {&_m2, &_n2, &_keys, &_order, &_tmp, &_nodes, &_u, &_qp, &_kp, &_vp,
        &_qd, &_od, &_qc, &_kc, &_anchor, &_ak, &_av, &_bias, &_qb_off,
        &_qb_blk, &_flags, &_o_e, &_o_a, &_m_e, &_l_e, &_m_a, &_l_a,
        &_p_exact, &_p_approx, &_p_dense, &_p_mask, &_p_span, &_p_bounds}) {
    if (b->empty()) {
      release_scratch();
      if (err != nullptr) { *err = "spark_attn scratch allocation failed"; }
      return false;
    }
  }
  _heads = heads; _tokens = tokens; _n = n; _d = d; _nb = g.nb;
  _nqs = g.nqs;
  _kk = -1;
  return true;
}

metal_compute::ComputeFunction
MetalSparkAttention::steel_(const FunctionConstants& fc) const
{
  const bool d64 = _d == 64;
  if (_nax) {
    return _lib_nax.function(
        d64 ? (_bf16 ? "attn_steel_nax_h_bd64_bf16" : "attn_steel_nax_h_bd64")
            : (_bf16 ? "attn_steel_nax_h_bd128_bf16"
                     : "attn_steel_nax_h_bd128"),
        fc);
  }
  return _lib_steel.function(
      d64 ? (_bf16 ? "attn_steel_h_bd64_bf16" : "attn_steel_h_bd64")
          : (_bf16 ? "attn_steel_h_bd128_bf16" : "attn_steel_h_bd128"),
      fc);
}

bool
MetalSparkAttention::ensure_steel_(std::string* err)
{
  const Geometry g = geometry(_tokens, _n, _bq, _bk, 1.0f);
  if (_steel_key[0] == _tokens && _steel_key[1] == _n &&
      _steel_key[2] == _d && _fn_exact.valid()) {
    return true;
  }
  FunctionConstants fe;
  fe.set_bool(200, (g.placed % 64) == 0)
      .set_bool(201, (_tokens % 32) == 0)
      .set_bool(300, false).set_bool(301, false).set_bool(302, false)
      .set_bool(303, true).set_bool(304, true);
  _fn_exact = steel_(fe);
  _fn_exact_sage[0] = metal_compute::ComputeFunction{};
  _fn_exact_sage[1] = metal_compute::ComputeFunction{};
  FunctionConstants fa;
  fa.set_bool(200, (g.placed % 64) == 0)
      .set_bool(201, (g.nb % 32) == 0)
      .set_bool(300, true).set_bool(301, false).set_bool(302, false)
      .set_bool(303, false).set_bool(304, true).set_bool(305, true);
  _fn_approx = steel_(fa);
  FunctionConstants fd;
  fd.set_bool(200, (g.td % 64) == 0)
      .set_bool(201, (_tokens % 32) == 0)
      .set_bool(300, false).set_bool(301, false).set_bool(302, false);
  _fn_dense = steel_(fd);
  FunctionConstants fds;
  fds.set_bool(200, (g.td % 64) == 0)
      .set_bool(201, (_tokens % 32) == 0)
      .set_bool(300, false).set_bool(301, false).set_bool(302, true);
  _fn_dense_sinks = steel_(fds);
  if (!_fn_exact.valid() || !_fn_approx.valid() || !_fn_dense.valid()) {
    if (err != nullptr) { *err = "spark_attn: steel did not specialise"; }
    return false;
  }
  _steel_key[0] = _tokens; _steel_key[1] = _n; _steel_key[2] = _d;
  return true;
}

void
MetalSparkAttention::set_sage(const MetalSageAttention* sage,
                              const sage::Config& cfg)
{
  _sage = const_cast<MetalSageAttention*>(sage);
  _sage_cfg = cfg;
}

const metal_compute::ComputeFunction&
MetalSparkAttention::exact_fn_(int sage_mode, std::string* err)
{
  if (sage_mode == 0) { return _fn_exact; }
  metal_compute::ComputeFunction& f = _fn_exact_sage[sage_mode - 1];
  if (!f.valid()) {
    const Geometry g = geometry(_tokens, _n, _bq, _bk, 1.0f);
    FunctionConstants fe;
    fe.set_bool(200, (g.placed % 64) == 0)
        .set_bool(201, (_tokens % 32) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(303, true).set_bool(304, true)
        .set_bool(sage::kQkInt8Constant, true);
    MetalSageAttention::pv8_constants(fe, sage_mode == 2);
    f = steel_(fe);
    if (!f.valid() && err != nullptr) {
      *err = "spark_attn: the int8 exact half did not specialise";
    }
  }
  return f;
}

bool
MetalSparkAttention::encode(ComputeEncoder& enc, const SharedBuffer& q,
                            const SharedBuffer& k, const SharedBuffer& v,
                            SharedBuffer& out, int heads, int tokens, int d,
                            int seg0, int n, float scale,
                            const spark::Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  std::string why;
  if (heads <= 0 || !supports(tokens, seg0, n, d, &why)) {
    return fail("spark_attn: " + why);
  }
  if (_sinks != nullptr && !sinks_available()) {
    return fail("spark_attn: this host's Sol has no sink merge "
                "(sol_merge_ml_sinks_mma) -- a sink logit is refused");
  }
  if (!ensure_scratch_(heads, tokens, n, d, err)) { return false; }
  if (!ensure_steel_(err)) { return false; }
  if (_sinks != nullptr && !_fn_dense_sinks.valid()) {
    return fail("spark_attn: the dense rows' sink kernel did not "
                "specialise");
  }
  const Geometry g = geometry(tokens, n, _bq, _bk, cfg.topk_ratio);
  const int H = heads, D = d, P = g.placed, NB = g.nb, R = g.rem;
  const int reblock = cfg.reblock ? 1 : 0;
  // The CSR's row length moves with the ratio; the scratch was sized for
  // the largest.
  _len = g.len;
  _kk = g.kk;
  _exact = (long long)H * NB * g.kk;
  _total = (long long)H * NB * NB;

  // Params.
  fill_params(static_cast<AttnP*>(_p_exact.contents()), H, D, P, tokens,
              _bq, _bk, scale);
  fill_params(static_cast<AttnP*>(_p_approx.contents()), H, D, P, NB, _bq,
              _bk, scale);
  {
    auto* pa = static_cast<AttnP*>(_p_approx.contents());
    pa->NQ = g.nqs;   // the block mask's row count (steel query blocks)
  }
  fill_params(static_cast<AttnP*>(_p_dense.contents()), H, D, g.td, tokens,
              _bq, _bk, scale);
  {
    auto* m = static_cast<std::int64_t*>(_p_mask.contents());
    m[0] = (std::int64_t)H * NB; m[1] = NB; m[2] = 0;   // a row per head
    int* sp = static_cast<int*>(_p_span.contents());
    sp[0] = sp[1] = sp[2] = sp[3] = 0;
    sp[4] = g.nqs + 1;
    std::memset(_p_bounds.contents(), 0, _p_bounds.byte_size());
  }

  const unsigned uD = (unsigned)D, uH = (unsigned)H;
  // A PROFILING CUT (VPIPE_SPARK_STOP=<stage>): encode up to that stage
  // only -- 1 metric, 2 init, 3 tree, 4 gathers, 5 summaries, 6 route,
  // 7 summary half, 8 exact half, 9 merge, 10 dense rows. The output is
  // then garbage; a stopwatch over successive cuts is the profile.
  int stop = 99;
  if (const char* e = std::getenv("VPIPE_SPARK_STOP")) {
    stop = std::atoi(e);
  }
  // 1. the metric and the norms.
  if (reblock) {
    const int nbs = NB;
    enc.set_function(_fn_m2);
    enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, _m2);
    enc.set_constant(3, tokens); enc.set_constant(4, D);
    enc.set_constant(5, seg0); enc.set_constant(6, nbs);
    enc.set_constant(7, H);
    enc.dispatch({uD * uD, uH, 2}, {uD, 1, 1});
    enc.set_function(_fn_ridge);
    enc.set_buffer(0, _m2); enc.set_constant(1, D);
    enc.set_constant(2, cfg.ridge); enc.set_constant(3, H);
    enc.dispatch({uD, uH, 2}, {uD, 1, 1});
    enc.set_function(_fn_norm);
    enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, _m2);
    enc.set_buffer(3, _n2);
    enc.set_constant(4, tokens); enc.set_constant(5, D);
    enc.set_constant(6, seg0); enc.set_constant(7, n);
    enc.set_constant(8, H);
    enc.dispatch({uD * (unsigned)((n + 7) / 8), uH, 2}, {uD, 1, 1});
  }
  if (stop <= 1) { return true; }
  // 2. the starting orders.
  enc.set_function(_fn_init);
  enc.set_buffer(0, _n2); enc.set_buffer(1, _keys);
  enc.set_buffer(2, _order); enc.set_buffer(3, _tmp);
  enc.set_constant(4, n); enc.set_constant(5, R);
  enc.set_constant(6, reblock); enc.set_constant(7, H);
  enc.dispatch({kInitThreads, uH, 2}, {kInitThreads, 1, 1});
  if (stop <= 2) { return true; }
  // 3. the tree, level by level.
  if (reblock) {
    const int lmk = cfg.landmarks, iters = cfg.iterations;
    for (std::size_t l = 0; l < _plan.size(); ++l) {
      const int nodes = (int)_plan[l].size();
      const std::size_t noff = (std::size_t)_level_off[l] * 3 * 4;
      enc.set_function(_fn_fit);
      enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, _m2);
      enc.set_buffer(3, _order); enc.set_buffer(4, _nodes, noff);
      enc.set_buffer(5, _u);
      enc.set_constant(6, tokens); enc.set_constant(7, D);
      enc.set_constant(8, seg0); enc.set_constant(9, n);
      enc.set_constant(10, H); enc.set_constant(11, _max_nodes);
      enc.set_constant(12, lmk); enc.set_constant(13, iters);
      enc.dispatch({uD * (unsigned)nodes, uH, 2}, {uD, 1, 1});
      const unsigned st = split_threads(_plan[l][0].blocks * spark::kBlock);
      enc.set_function(_fn_split);
      enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, _n2);
      enc.set_buffer(3, _order); enc.set_buffer(4, _tmp);
      enc.set_buffer(5, _keys); enc.set_buffer(6, _nodes, noff);
      enc.set_buffer(7, _u);
      enc.set_constant(8, tokens); enc.set_constant(9, D);
      enc.set_constant(10, seg0); enc.set_constant(11, n);
      enc.set_constant(12, H); enc.set_constant(13, _max_nodes);
      enc.dispatch({st * (unsigned)nodes, uH, 2}, {st, 1, 1});
    }
  }
  if (stop <= 3) { return true; }
  // 4. the permuted operands.
  const std::size_t side = (std::size_t)H * n * 4;   // order[1] offset
  auto gather = [&](const SharedBuffer& a, const SharedBuffer& b,
                    SharedBuffer& da, SharedBuffer& db, std::size_t ooff,
                    int rows, int mode) {
    if (rows <= 0) { return; }
    enc.set_function(_fn_gather);
    enc.set_buffer(0, a); enc.set_buffer(1, b);
    enc.set_buffer(2, da); enc.set_buffer(3, db);
    enc.set_buffer(4, _order, ooff);
    enc.set_constant(5, tokens); enc.set_constant(6, D);
    enc.set_constant(7, seg0); enc.set_constant(8, n);
    enc.set_constant(9, rows); enc.set_constant(10, mode);
    enc.dispatch({(unsigned)((rows + 63) / 64) * 64u, uH, 1}, {64, 1, 1});
  };
  gather(q, q, _qp, _qp, 0, P, 0);
  gather(k, v, _kp, _vp, side, tokens, 1);
  gather(q, q, _qd, _qd, 0, g.td, 2);
  // Sage's prologue over the regrouped operands the exact half reads.
  int sage_mode = 0;
  _sage_on = false;
  if (_sage != nullptr && _nax && stop > 4) {
    const sage::Config sc = MetalSolAttention::compose(_sage_cfg);
    const bool pv8 = _sage->pv8_for(sc);
    const MetalSageAttention::Operand qo{&_qp, 0, D, P * D};
    const MetalSageAttention::Operand ko{&_kp, 0, D, tokens * D};
    const MetalSageAttention::Operand vo{&_vp, 0, D, tokens * D};
    std::string serr;
    if (_sage->prepare(enc, qo, ko, H, H, P, tokens, D, _bq, _bk, sc, &serr,
                       pv8 ? &vo : nullptr) &&
        (!pv8 || _sage->pv8_ready())) {
      sage_mode = pv8 ? 2 : 1;
    }
  }
  if (stop <= 4) { return true; }
  // 5. the summaries.
  const int plain = cfg.reweight ? 0 : 1;
  enc.set_function(_fn_means);
  enc.set_buffer(0, _qp); enc.set_buffer(1, _kp); enc.set_buffer(2, _vp);
  enc.set_buffer(3, _qc); enc.set_buffer(4, _kc);
  enc.set_buffer(5, _ak); enc.set_buffer(6, _av); enc.set_buffer(7, _bias);
  enc.set_constant(8, D); enc.set_constant(9, P);
  enc.set_constant(10, tokens); enc.set_constant(11, NB);
  enc.set_constant(12, plain);
  enc.dispatch({uD * (unsigned)NB, uH, 1}, {uD, 1, 1});
  if (cfg.reweight) {
    enc.set_function(_fn_anchor);
    enc.set_buffer(0, _qc); enc.set_buffer(1, _anchor);
    enc.set_constant(2, D); enc.set_constant(3, NB);
    enc.dispatch({uD, uH, 1}, {uD, 1, 1});
    enc.set_function(_fn_reweight);
    enc.set_buffer(0, _kp); enc.set_buffer(1, _vp);
    enc.set_buffer(2, _anchor); enc.set_buffer(3, _ak);
    enc.set_buffer(4, _av); enc.set_buffer(5, _bias);
    enc.set_constant(6, D); enc.set_constant(7, tokens);
    enc.set_constant(8, NB); enc.set_constant(9, scale);
    enc.dispatch({64u * (unsigned)NB, uH, 1}, {64, 1, 1});
  }
  if (stop <= 5) { return true; }
  // 6. the routing.
  {
    const int nsq = spark::kBlock / _bq;
    const int sink0 = P / _bk, sink1 = (tokens + _bk - 1) / _bk;
    enc.set_function(_fn_route);
    enc.set_buffer(0, _qc); enc.set_buffer(1, _kc);
    enc.set_buffer(2, _qb_off); enc.set_buffer(3, _qb_blk);
    enc.set_buffer(4, _flags);
    enc.set_constant(5, D); enc.set_constant(6, NB);
    enc.set_constant(7, g.kk); enc.set_constant(8, nsq);
    enc.set_constant(9, g.per); enc.set_constant(10, sink0);
    enc.set_constant(11, sink1);
    enc.dispatch({kRouteThreads * (unsigned)NB, uH, 1},
                 {kRouteThreads, 1, 1});
  }
  const unsigned nq_steel = (unsigned)g.nqs;
  if (stop <= 6) { return true; }
  // 7. the summary half.
  enc.set_function(_fn_approx);
  enc.set_buffer(0, _qp); enc.set_buffer(1, _ak); enc.set_buffer(2, _av);
  enc.set_buffer(3, _o_a); enc.set_buffer(4, _p_approx);
  enc.set_buffer(5, _p_mask); enc.set_buffer(6, _bias);
  enc.set_buffer(12, _m_a); enc.set_buffer(13, _l_a);
  enc.set_buffer(14, _flags);
  enc.dispatch({32u * nq_steel, 4u * uH, 1}, {32, 4, 1});
  if (stop <= 7) { return true; }
  // 8. the exact half.
  {
    std::string serr;
    const metal_compute::ComputeFunction& fx = exact_fn_(sage_mode, &serr);
    if (!fx.valid()) { return fail(serr); }
    enc.set_function(fx);
  }
  enc.set_buffer(0, _qp); enc.set_buffer(1, _kp); enc.set_buffer(2, _vp);
  enc.set_buffer(3, _o_e); enc.set_buffer(4, _p_exact);
  enc.set_buffer(8, _qb_off); enc.set_buffer(9, _qb_blk);
  enc.set_buffer(10, _p_span); enc.set_buffer(11, _p_bounds);
  enc.set_buffer(12, _m_e); enc.set_buffer(13, _l_e);
  if (sage_mode != 0) { _sage->bind(enc); _sage_on = true; }
  enc.dispatch({32u * nq_steel, 4u * uH, 1}, {32, 4, 1});
  if (stop <= 8) { return true; }
  // 9. the merge, into the (dead) permuted queries.
  {
    const float bonus = 0.0f;
    enc.set_function(_sinks != nullptr ? _fn_merge_sinks : _fn_merge);
    enc.set_buffer(0, _o_e); enc.set_buffer(1, _m_e); enc.set_buffer(2, _l_e);
    enc.set_buffer(3, _o_a); enc.set_buffer(4, _m_a); enc.set_buffer(5, _l_a);
    enc.set_buffer(6, _qp);
    enc.set_constant(7, P); enc.set_constant(8, D);
    enc.set_constant(9, bonus); enc.set_constant(10, P);
    if (_sinks != nullptr) { enc.set_buffer(11, *_sinks); }
    enc.dispatch({uD, uH, (unsigned)P}, {uD, 1, 1});
  }
  if (stop <= 9) { return true; }
  // 10. the dense rows.
  if (g.td > 0) {
    const unsigned nqd = (unsigned)((g.td + _bq - 1) / _bq);
    enc.set_function(_sinks != nullptr ? _fn_dense_sinks : _fn_dense);
    enc.set_buffer(0, _qd); enc.set_buffer(1, k); enc.set_buffer(2, v);
    enc.set_buffer(3, _od); enc.set_buffer(4, _p_dense);
    if (_sinks != nullptr) { enc.set_buffer(7, *_sinks); }
    enc.dispatch({32u * nqd, 4u * uH, 1}, {32, 4, 1});
  }
  if (stop <= 10) { return true; }
  // 11. back to the caller's rows.
  auto scatter = [&](const SharedBuffer& src, int rows, int mode) {
    if (rows <= 0) { return; }
    enc.set_function(_fn_scatter);
    enc.set_buffer(0, src); enc.set_buffer(1, out);
    enc.set_buffer(2, _order, 0);
    enc.set_constant(3, tokens); enc.set_constant(4, D);
    enc.set_constant(5, seg0); enc.set_constant(6, n);
    enc.set_constant(7, rows); enc.set_constant(8, mode);
    enc.set_constant(9, tokens);
    enc.dispatch({(unsigned)((rows + 63) / 64) * 64u, uH, 1}, {64, 1, 1});
  };
  scatter(_qp, P, 0);
  scatter(_od, g.td, 1);
  return true;
}

bool
MetalSparkAttention::supports_rect(const Side& q, const Side& k, int d,
                                   std::string* why)
{
  auto no = [&](const char* m) {
    if (why != nullptr) { *why = m; }
    return false;
  };
  if (d != 64 && d != 128) { return no("head dim 64 or 128"); }
  if (q.seg0 < 0 || q.n < spark::kBlock || q.seg0 + q.n > q.tokens) {
    return no("a query segment of at least one whole 64-row block");
  }
  if (k.seg0 < 0 || k.n < 2 * spark::kBlock || k.seg0 + k.n > k.tokens) {
    return no("a key segment of at least two whole 64-row blocks");
  }
  if (k.n / spark::kBlock > kMaxNB) {
    return no("more key blocks than the routing kernel holds");
  }
  return true;
}

std::size_t
MetalSparkAttention::rect_scratch_bytes(int heads, const Side& q,
                                        const Side& k, int d, bool nax)
{
  return rect_scratch_max(heads, {{q, k}}, d, nax);
}

std::size_t
MetalSparkAttention::rect_scratch_max(
    int heads, const std::vector<std::pair<Side, Side>>& calls, int d,
    bool nax)
{
  const int bq = nax ? kNaxBQ : kSteelBQ, bk = nax ? kNaxBK : kSteelBK;
  std::vector<std::size_t> most;
  std::size_t states = 0;
  for (const auto& c : calls) {
    const std::vector<std::size_t> t =
        rect_terms(heads, c.first, c.second, d, bq, bk);
    if (most.size() < t.size()) { most.resize(t.size(), 0); }
    for (std::size_t i = 0; i < t.size(); ++i) {
      most[i] = std::max(most[i], t[i]);
    }
    states += rect_state_bytes(c.first, c.second);
  }
  std::size_t b = states;
  for (std::size_t x : most) { b += pg_(x); }
  return b;
}

bool
MetalSparkAttention::ensure_rect_scratch_(int heads, const Side& qs,
                                          const Side& ks, int d,
                                          std::string* err)
{
  // Square-owned buffers are another geometry's exact sizes: start over.
  if (!_rect_owned) {
    release_scratch();
    _rect_owned = true;
  }
  const std::vector<std::size_t> t = rect_terms(heads, qs, ks, d, _bq, _bk);
  SharedBuffer* bufs[] = {&_m2, &_n2, &_keys, &_order, &_tmp, &_u, &_qp,
                          &_kp, &_vp, &_qd, &_od, &_qc, &_kc, &_anchor, &_ak,
                          &_av, &_bias, &_qb_off, &_qb_blk, &_flags, &_o_e,
                          &_o_a, &_m_e, &_l_e, &_m_a, &_l_a};
  static_assert(sizeof(bufs) / sizeof(bufs[0]) == 26, "rect_terms' order");
  for (std::size_t i = 0; i < t.size(); ++i) {
    const std::size_t need = std::max<std::size_t>(t[i], 16);
    if (bufs[i]->empty() || bufs[i]->byte_size() < need) {
      *bufs[i] = _mc->make_shared_buffer(need);
      if (bufs[i]->empty()) {
        release_scratch();
        if (err != nullptr) { *err = "spark_attn scratch allocation failed"; }
        return false;
      }
    }
  }
  _heads = heads; _d = d;
  return true;
}

bool
MetalSparkAttention::reserve_rect(int heads, const Side& q, const Side& k,
                                  int d, std::string* err)
{
  return ensure_rect_scratch_(heads, q, k, d, err);
}

MetalSparkAttention::RectState*
MetalSparkAttention::rect_state_(int heads, const Side& qs, const Side& ks,
                                 int d, float scale, float ratio,
                                 std::string* err)
{
  float sc = scale, rt = ratio;
  std::int32_t sb = 0, rb = 0;
  std::memcpy(&sb, &sc, 4);
  std::memcpy(&rb, &rt, 4);
  const std::vector<std::int64_t> key = {heads, d, qs.tokens, qs.seg0, qs.n,
                                         ks.tokens, ks.seg0, ks.n, sb, rb,
                                         _bq};
  for (auto& e : _rect_states) {
    if (e.first == key) { return e.second.get(); }
  }
  auto st = std::make_unique<RectState>();
  const GeoR g = geometry_rect(qs, ks, _bq, _bk, ratio);
  const int H = heads, D = d;
  // The two trees, the query side's levels first.
  std::vector<int> flat;
  for (int side = 0; side < 2; ++side) {
    const auto plan = spark::plan_tree(side == 0 ? g.nbq : g.nbk);
    for (const auto& l : plan) {
      (side == 0 ? st->qlevel : st->klevel).push_back((int)(flat.size() / 3));
      (side == 0 ? st->qcount : st->kcount).push_back((int)l.size());
      (side == 0 ? st->qblocks0 : st->kblocks0).push_back(l[0].blocks);
      for (const spark::Node& nd : l) {
        flat.push_back(nd.start); flat.push_back(nd.blocks);
        flat.push_back(nd.left);
      }
      st->max_nodes = std::max(st->max_nodes, (int)l.size());
    }
  }
  auto mk = [&](std::size_t bytes) {
    return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  };
  st->nodes = mk(flat.size() * 4);
  st->p_exact = mk(sizeof(AttnP));
  st->p_approx = mk(sizeof(AttnP));
  st->p_dense = mk(sizeof(AttnP));
  st->p_mask = mk(3 * sizeof(std::int64_t));
  st->p_span = mk(5 * sizeof(int));
  st->p_bounds = mk(2 * sizeof(int));
  for (const SharedBuffer* b : {&st->nodes, &st->p_exact, &st->p_approx,
                                &st->p_dense, &st->p_mask, &st->p_span,
                                &st->p_bounds}) {
    if (b->empty()) {
      if (err != nullptr) { *err = "spark_attn: state allocation failed"; }
      return nullptr;
    }
  }
  if (!flat.empty()) {
    std::memcpy(st->nodes.contents(), flat.data(), flat.size() * 4);
  }
  // Written ONCE: every call of this geometry reads the same values.
  fill_params(static_cast<AttnP*>(st->p_exact.contents()), H, D, g.pq,
              ks.tokens, _bq, _bk, scale);
  fill_params(static_cast<AttnP*>(st->p_approx.contents()), H, D, g.pq,
              g.nbk, _bq, _bk, scale);
  static_cast<AttnP*>(st->p_approx.contents())->NQ = g.nqs;
  fill_params(static_cast<AttnP*>(st->p_dense.contents()), H, D,
              std::max(g.tdq, 1), ks.tokens, _bq, _bk, scale);
  {
    auto* m = static_cast<std::int64_t*>(st->p_mask.contents());
    m[0] = (std::int64_t)H * g.nbk; m[1] = g.nbk; m[2] = 0;
    int* sp = static_cast<int*>(st->p_span.contents());
    sp[0] = sp[1] = sp[2] = sp[3] = 0;
    sp[4] = g.nqs + 1;
    std::memset(st->p_bounds.contents(), 0, st->p_bounds.byte_size());
  }
  // The steel halves, specialised for these extents.
  st->aq_ex = (g.pq % 64) == 0;
  st->ak_ex = (ks.tokens % 32) == 0;
  FunctionConstants fe;
  fe.set_bool(200, st->aq_ex).set_bool(201, st->ak_ex)
      .set_bool(300, false).set_bool(301, false).set_bool(302, false)
      .set_bool(303, true).set_bool(304, true);
  st->exact = steel_(fe);
  FunctionConstants fa;
  fa.set_bool(200, (g.pq % 64) == 0)
      .set_bool(201, (g.nbk % 32) == 0)
      .set_bool(300, true).set_bool(301, false).set_bool(302, false)
      .set_bool(303, false).set_bool(304, true).set_bool(305, true);
  st->approx = steel_(fa);
  if (g.tdq > 0) {
    FunctionConstants fd;
    fd.set_bool(200, (g.tdq % 64) == 0)
        .set_bool(201, (ks.tokens % 32) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false);
    st->dense = steel_(fd);
  }
  if (!st->exact.valid() || !st->approx.valid() ||
      (g.tdq > 0 && !st->dense.valid())) {
    if (err != nullptr) { *err = "spark_attn: steel did not specialise"; }
    return nullptr;
  }
  _rect_states.emplace_back(key, std::move(st));
  return _rect_states.back().second.get();
}

bool
MetalSparkAttention::encode_rect(ComputeEncoder& enc, const SharedBuffer& q,
                                 const SharedBuffer& k, const SharedBuffer& v,
                                 SharedBuffer& out, int heads, int d,
                                 const Side& qs, const Side& ks, float scale,
                                 const spark::Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!rect_available()) {
    return fail("spark_attn: this host's library has no rectangular call "
                "(spark_route_rect)");
  }
  std::string why;
  if (heads <= 0 || !supports_rect(qs, ks, d, &why)) {
    return fail("spark_attn: " + why);
  }
  if (!ensure_rect_scratch_(heads, qs, ks, d, err)) { return false; }
  RectState* st = rect_state_(heads, qs, ks, d, scale, cfg.topk_ratio, err);
  if (st == nullptr) { return false; }
  const GeoR g = geometry_rect(qs, ks, _bq, _bk, cfg.topk_ratio);
  const int H = heads, D = d;
  const int reblock = cfg.reblock ? 1 : 0;
  _rq_n = qs.n;
  _rk_n = ks.n;
  _exact = (long long)H * g.nbq * g.kk;
  _total = (long long)H * g.nbq * g.nbk;
  const unsigned uD = (unsigned)D, uH = (unsigned)H;
  // The k side's slices of the per-side arrays, in bytes.
  const std::size_t kside = (std::size_t)H * qs.n * 4;
  const std::size_t m2k = (std::size_t)H * D * D * 4;
  // 1. the metric and the norms, a side a dispatch: each kernel's side 0
  //    is the one it computes, so the other side is bound into its slots.
  if (reblock) {
    // Slot 0, the queries' metric: the KEYS' second moment.
    enc.set_function(_fn_m2);
    enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, _m2);
    enc.set_constant(3, ks.tokens); enc.set_constant(4, D);
    enc.set_constant(5, ks.seg0); enc.set_constant(6, g.nbk);
    enc.set_constant(7, H);
    enc.dispatch({uD * uD, uH, 1}, {uD, 1, 1});
    // Slot 1, the keys' metric: the QUERIES' second moment.
    enc.set_buffer(0, k); enc.set_buffer(1, q); enc.set_buffer(2, _m2, m2k);
    enc.set_constant(3, qs.tokens); enc.set_constant(5, qs.seg0);
    enc.set_constant(6, g.nbq);
    enc.dispatch({uD * uD, uH, 1}, {uD, 1, 1});
    enc.set_function(_fn_ridge);
    enc.set_buffer(0, _m2); enc.set_constant(1, D);
    enc.set_constant(2, cfg.ridge); enc.set_constant(3, H);
    enc.dispatch({uD, uH, 2}, {uD, 1, 1});
    for (int side = 0; side < 2; ++side) {
      const Side& sd = side == 0 ? qs : ks;
      enc.set_function(_fn_norm);
      enc.set_buffer(0, side == 0 ? q : k); enc.set_buffer(1, k);
      enc.set_buffer(2, _m2, side == 0 ? 0 : m2k);
      enc.set_buffer(3, _n2, side == 0 ? 0 : kside);
      enc.set_constant(4, sd.tokens); enc.set_constant(5, D);
      enc.set_constant(6, sd.seg0); enc.set_constant(7, sd.n);
      enc.set_constant(8, H);
      enc.dispatch({uD * (unsigned)((sd.n + 7) / 8), uH, 1}, {uD, 1, 1});
    }
  }
  // 2. the starting orders.
  for (int side = 0; side < 2; ++side) {
    const Side& sd = side == 0 ? qs : ks;
    const std::size_t off = side == 0 ? 0 : kside;
    enc.set_function(_fn_init);
    enc.set_buffer(0, _n2, off); enc.set_buffer(1, _keys, off);
    enc.set_buffer(2, _order, off); enc.set_buffer(3, _tmp, off);
    enc.set_constant(4, sd.n);
    enc.set_constant(5, sd.n - (sd.n / spark::kBlock) * spark::kBlock);
    enc.set_constant(6, reblock); enc.set_constant(7, H);
    enc.dispatch({kInitThreads, uH, 1}, {kInitThreads, 1, 1});
  }
  // 3. the trees, a side and a level at a time.
  if (reblock) {
    const int lmk = cfg.landmarks, iters = cfg.iterations;
    for (int side = 0; side < 2; ++side) {
      const Side& sd = side == 0 ? qs : ks;
      const SharedBuffer& x = side == 0 ? q : k;
      const std::size_t off = side == 0 ? 0 : kside;
      const std::vector<int>& lv = side == 0 ? st->qlevel : st->klevel;
      const std::vector<int>& cnt = side == 0 ? st->qcount : st->kcount;
      const std::vector<int>& b0 = side == 0 ? st->qblocks0 : st->kblocks0;
      for (std::size_t l = 0; l < lv.size(); ++l) {
        const unsigned nodes = (unsigned)cnt[l];
        const std::size_t noff = (std::size_t)lv[l] * 3 * 4;
        enc.set_function(_fn_fit);
        enc.set_buffer(0, x); enc.set_buffer(1, x);
        enc.set_buffer(2, _m2, side == 0 ? 0 : m2k);
        enc.set_buffer(3, _order, off); enc.set_buffer(4, st->nodes, noff);
        enc.set_buffer(5, _u);
        enc.set_constant(6, sd.tokens); enc.set_constant(7, D);
        enc.set_constant(8, sd.seg0); enc.set_constant(9, sd.n);
        enc.set_constant(10, H); enc.set_constant(11, st->max_nodes);
        enc.set_constant(12, lmk); enc.set_constant(13, iters);
        enc.dispatch({uD * nodes, uH, 1}, {uD, 1, 1});
        const unsigned tsp = split_threads(b0[l] * spark::kBlock);
        enc.set_function(_fn_split);
        enc.set_buffer(0, x); enc.set_buffer(1, x);
        enc.set_buffer(2, _n2, off);
        enc.set_buffer(3, _order, off); enc.set_buffer(4, _tmp, off);
        enc.set_buffer(5, _keys, off); enc.set_buffer(6, st->nodes, noff);
        enc.set_buffer(7, _u);
        enc.set_constant(8, sd.tokens); enc.set_constant(9, D);
        enc.set_constant(10, sd.seg0); enc.set_constant(11, sd.n);
        enc.set_constant(12, H); enc.set_constant(13, st->max_nodes);
        enc.dispatch({tsp * nodes, uH, 1}, {tsp, 1, 1});
      }
    }
  }
  // 4. the permuted operands.
  auto gather = [&](const SharedBuffer& a, const SharedBuffer& b,
                    SharedBuffer& da, SharedBuffer& db, std::size_t ooff,
                    const Side& sd, int rows, int mode) {
    if (rows <= 0) { return; }
    enc.set_function(_fn_gather);
    enc.set_buffer(0, a); enc.set_buffer(1, b);
    enc.set_buffer(2, da); enc.set_buffer(3, db);
    enc.set_buffer(4, _order, ooff);
    enc.set_constant(5, sd.tokens); enc.set_constant(6, D);
    enc.set_constant(7, sd.seg0); enc.set_constant(8, sd.n);
    enc.set_constant(9, rows); enc.set_constant(10, mode);
    enc.dispatch({(unsigned)((rows + 63) / 64) * 64u, uH, 1}, {64, 1, 1});
  };
  gather(q, q, _qp, _qp, 0, qs, g.pq, 0);
  gather(k, v, _kp, _vp, kside, ks, ks.tokens, 1);
  gather(q, q, _qd, _qd, 0, qs, g.tdq, 2);
  int sage_mode = 0;
  _sage_on = false;
  if (_sage != nullptr && _nax) {
    const sage::Config sc = MetalSolAttention::compose(_sage_cfg);
    const bool pv8 = _sage->pv8_for(sc);
    const MetalSageAttention::Operand qo{&_qp, 0, D, g.pq * D};
    const MetalSageAttention::Operand ko{&_kp, 0, D, ks.tokens * D};
    const MetalSageAttention::Operand vo{&_vp, 0, D, ks.tokens * D};
    std::string serr;
    if (_sage->prepare(enc, qo, ko, H, H, g.pq, ks.tokens, D, _bq, _bk, sc,
                       &serr, pv8 ? &vo : nullptr) &&
        (!pv8 || _sage->pv8_ready())) {
      sage_mode = pv8 ? 2 : 1;
    }
  }
  // 5. the summaries: each side's block means, then the anchor and the
  //    reweighted keys.
  const int plain = cfg.reweight ? 0 : 1;
  enc.set_function(_fn_means_side);
  enc.set_buffer(0, _qp); enc.set_buffer(1, _qp); enc.set_buffer(2, _qc);
  enc.set_buffer(3, _ak); enc.set_buffer(4, _av); enc.set_buffer(5, _bias);
  enc.set_constant(6, D); enc.set_constant(7, g.pq);
  enc.set_constant(8, g.nbq); enc.set_constant(9, 0);
  enc.set_constant(10, plain);
  enc.dispatch({uD * (unsigned)g.nbq, uH, 1}, {uD, 1, 1});
  enc.set_buffer(0, _kp); enc.set_buffer(1, _vp); enc.set_buffer(2, _kc);
  enc.set_constant(7, ks.tokens); enc.set_constant(8, g.nbk);
  enc.set_constant(9, 1);
  enc.dispatch({uD * (unsigned)g.nbk, uH, 1}, {uD, 1, 1});
  if (cfg.reweight) {
    enc.set_function(_fn_anchor);
    enc.set_buffer(0, _qc); enc.set_buffer(1, _anchor);
    enc.set_constant(2, D); enc.set_constant(3, g.nbq);
    enc.dispatch({uD, uH, 1}, {uD, 1, 1});
    enc.set_function(_fn_reweight);
    enc.set_buffer(0, _kp); enc.set_buffer(1, _vp);
    enc.set_buffer(2, _anchor); enc.set_buffer(3, _ak);
    enc.set_buffer(4, _av); enc.set_buffer(5, _bias);
    enc.set_constant(6, D); enc.set_constant(7, ks.tokens);
    enc.set_constant(8, g.nbk); enc.set_constant(9, scale);
    enc.dispatch({64u * (unsigned)g.nbk, uH, 1}, {64, 1, 1});
  }
  // 6. the routing, query blocks against key blocks.
  enc.set_function(_fn_route_rect);
  enc.set_buffer(0, _qc); enc.set_buffer(1, _kc);
  enc.set_buffer(2, _qb_off); enc.set_buffer(3, _qb_blk);
  enc.set_buffer(4, _flags);
  enc.set_constant(5, D); enc.set_constant(6, g.nbq);
  enc.set_constant(7, g.nbk); enc.set_constant(8, g.kk);
  enc.set_constant(9, spark::kBlock / _bq); enc.set_constant(10, g.per);
  enc.set_constant(11, g.sink0); enc.set_constant(12, g.sink1);
  enc.dispatch({kRouteThreads * (unsigned)g.nbq, uH, 1},
               {kRouteThreads, 1, 1});
  const unsigned nq_steel = (unsigned)g.nqs;
  // 7. the summary half.
  enc.set_function(st->approx);
  enc.set_buffer(0, _qp); enc.set_buffer(1, _ak); enc.set_buffer(2, _av);
  enc.set_buffer(3, _o_a); enc.set_buffer(4, st->p_approx);
  enc.set_buffer(5, st->p_mask); enc.set_buffer(6, _bias);
  enc.set_buffer(12, _m_a); enc.set_buffer(13, _l_a);
  enc.set_buffer(14, _flags);
  enc.dispatch({32u * nq_steel, 4u * uH, 1}, {32, 4, 1});
  // 8. the exact half.
  if (sage_mode != 0) {
    metal_compute::ComputeFunction& f = st->exact_sage[sage_mode - 1];
    if (!f.valid()) {
      FunctionConstants fe;
      fe.set_bool(200, st->aq_ex).set_bool(201, st->ak_ex)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false)
          .set_bool(303, true).set_bool(304, true)
          .set_bool(sage::kQkInt8Constant, true);
      MetalSageAttention::pv8_constants(fe, sage_mode == 2);
      f = steel_(fe);
    }
    if (!f.valid()) {
      return fail("spark_attn: the int8 exact half did not specialise");
    }
    enc.set_function(f);
  } else {
    enc.set_function(st->exact);
  }
  enc.set_buffer(0, _qp); enc.set_buffer(1, _kp); enc.set_buffer(2, _vp);
  enc.set_buffer(3, _o_e); enc.set_buffer(4, st->p_exact);
  enc.set_buffer(8, _qb_off); enc.set_buffer(9, _qb_blk);
  enc.set_buffer(10, st->p_span); enc.set_buffer(11, st->p_bounds);
  enc.set_buffer(12, _m_e); enc.set_buffer(13, _l_e);
  if (sage_mode != 0) { _sage->bind(enc); _sage_on = true; }
  enc.dispatch({32u * nq_steel, 4u * uH, 1}, {32, 4, 1});
  // 9. the merge, into the (dead) permuted queries.
  {
    const float bonus = 0.0f;
    enc.set_function(_fn_merge);
    enc.set_buffer(0, _o_e); enc.set_buffer(1, _m_e); enc.set_buffer(2, _l_e);
    enc.set_buffer(3, _o_a); enc.set_buffer(4, _m_a); enc.set_buffer(5, _l_a);
    enc.set_buffer(6, _qp);
    enc.set_constant(7, g.pq); enc.set_constant(8, D);
    enc.set_constant(9, bonus); enc.set_constant(10, g.pq);
    enc.dispatch({uD, uH, (unsigned)g.pq}, {uD, 1, 1});
  }
  // 10. the dense rows: the query rows outside the segment and its
  //     remainder, over every key.
  if (g.tdq > 0) {
    const unsigned nqd = (unsigned)((g.tdq + _bq - 1) / _bq);
    enc.set_function(st->dense);
    enc.set_buffer(0, _qd); enc.set_buffer(1, k); enc.set_buffer(2, v);
    enc.set_buffer(3, _od); enc.set_buffer(4, st->p_dense);
    enc.dispatch({32u * nqd, 4u * uH, 1}, {32, 4, 1});
  }
  // 11. back to the caller's rows.
  auto scatter = [&](const SharedBuffer& src, int rows, int mode) {
    if (rows <= 0) { return; }
    enc.set_function(_fn_scatter);
    enc.set_buffer(0, src); enc.set_buffer(1, out);
    enc.set_buffer(2, _order, 0);
    enc.set_constant(3, qs.tokens); enc.set_constant(4, D);
    enc.set_constant(5, qs.seg0); enc.set_constant(6, qs.n);
    enc.set_constant(7, rows); enc.set_constant(8, mode);
    enc.set_constant(9, qs.tokens);
    enc.dispatch({(unsigned)((rows + 63) / 64) * 64u, uH, 1}, {64, 1, 1});
  };
  scatter(_qp, g.pq, 0);
  scatter(_od, g.tdq, 1);
  return true;
}

spark::Orders
MetalSparkAttention::orders() const
{
  spark::Orders o;
  if (_rect_owned) {   // the last rectangular call's: q [H, nq], k [H, nk]
    if (_order.empty() || _rq_n <= 0) { return o; }
    const std::size_t qn = (std::size_t)_heads * _rq_n;
    const std::size_t kn = (std::size_t)_heads * _rk_n;
    const int* p = static_cast<const int*>(_order.contents());
    o.q.assign(p, p + qn);
    o.k.assign(p + qn, p + qn + kn);
    return o;
  }
  if (_order.empty() || _n <= 0) { return o; }
  const std::size_t hn = (std::size_t)_heads * _n;
  const int* p = static_cast<const int*>(_order.contents());
  o.q.assign(p, p + hn);
  o.k.assign(p + hn, p + 2 * hn);
  return o;
}

std::size_t
MetalSparkAttention::resident_bytes() const
{
  std::size_t b = 0;
  for (const SharedBuffer* s :
       {&_m2, &_n2, &_keys, &_order, &_tmp, &_nodes, &_u, &_qp, &_kp, &_vp,
        &_qd, &_od, &_qc, &_kc, &_anchor, &_ak, &_av, &_bias, &_qb_off,
        &_qb_blk, &_flags, &_o_e, &_o_a, &_m_e, &_l_e, &_m_a, &_l_a,
        &_p_exact, &_p_approx, &_p_dense, &_p_mask, &_p_span, &_p_bounds}) {
    b += s->byte_size();
  }
  for (const auto& e : _rect_states) {
    const RectState& r = *e.second;
    for (const SharedBuffer* s : {&r.nodes, &r.p_exact, &r.p_approx,
                                  &r.p_dense, &r.p_mask, &r.p_span,
                                  &r.p_bounds}) {
      b += s->byte_size();
    }
  }
  return b;
}

void
MetalSparkAttention::release_scratch()
{
  for (SharedBuffer* s :
       {&_m2, &_n2, &_keys, &_order, &_tmp, &_nodes, &_u, &_qp, &_kp, &_vp,
        &_qd, &_od, &_qc, &_kc, &_anchor, &_ak, &_av, &_bias, &_qb_off,
        &_qb_blk, &_flags, &_o_e, &_o_a, &_m_e, &_l_e, &_m_a, &_l_a,
        &_p_exact, &_p_approx, &_p_dense, &_p_mask, &_p_span, &_p_bounds}) {
    *s = SharedBuffer{};
  }
  _heads = _tokens = _n = _d = 0;
  _rect_states.clear();
  _rect_owned = false;
}

}  // namespace genai
}  // namespace vpipe
