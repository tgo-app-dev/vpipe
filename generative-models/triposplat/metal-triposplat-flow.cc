#define ACCELERATE_NEW_LAPACK
#include "generative-models/triposplat/metal-triposplat-flow.h"

#include "apple-silicon/metal-compute/compute-library.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/weight-set.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::FunctionConstants;
using metal_compute::SharedBuffer;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

// attn_steel.metal's parameter block.
struct SteelAttnParams {
  int B, H, D;
  int qL, kL;
  int gqa_factor;
  float scale;
  int NQ, NK;
  int NQ_aligned, NK_aligned;
  int qL_rem, kL_rem, qL_off;
  std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
};

// y = W x + b, W [n, k] row-major, in f32.
void
linear_(const std::vector<float>& W, const std::vector<float>& b,
        const float* x, int k, int n, float* y)
{
  std::memcpy(y, b.data(), (std::size_t)n * 4);
  cblas_sgemv(CblasRowMajor, CblasNoTrans, n, k, 1.0f, W.data(), k, x, 1,
              1.0f, y, 1);
}

float
silu_(float z)
{
  return z / (1.0f + std::exp(-z));
}

float
gelu_tanh_(float v)
{
  const float in = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + std::tanh(in));
}

// torch's SobolEngine (aten/src/ATen/native/SobolEngineOps.cpp): the
// first three dimensions' direction numbers (Joe-Kuo, as torch's table
// starts), MAXBIT 30.
constexpr int kMaxBit = 30;

void
sobol_state_(std::int64_t st[3][kMaxBit])
{
  // Dimension 0: all ones. 1: poly 3 (x + 1), m 1, init {1}. 2: poly 7
  // (x^2 + x + 1), m 2, init {1, 3}.
  const std::int64_t poly[3] = {1, 3, 7};
  const std::int64_t init[3][2] = {{1, 0}, {1, 0}, {1, 3}};
  for (int m = 0; m < kMaxBit; ++m) { st[0][m] = 1; }
  for (int d = 1; d < 3; ++d) {
    const std::int64_t p = poly[d];
    int m = 0;
    for (std::int64_t q = p; q > 1; q >>= 1) { ++m; }
    for (int i = 0; i < m; ++i) { st[d][i] = init[d][i]; }
    for (int j = m; j < kMaxBit; ++j) {
      std::int64_t newv = st[d][j - m];
      std::int64_t pow2 = 1;
      for (int k = 0; k < m; ++k) {
        pow2 <<= 1;
        if ((p >> (m - 1 - k)) & 1) { newv ^= pow2 * st[d][j - k - 1]; }
      }
      st[d][j] = newv;
    }
  }
  for (int d = 0; d < 3; ++d) {
    for (int m = 0; m < kMaxBit; ++m) {
      st[d][m] <<= (kMaxBit - 1 - m);
    }
  }
}

}  // namespace

std::vector<float>
MetalTripoSplatFlow::sobol_points(int n)
{
  std::int64_t st[3][kMaxBit];
  sobol_state_(st);
  // _scramble: a CPU generator seeded 123; randint(2) is the low bit of
  // each mt19937 draw -- the shift's bits [3, 30] first, then the lower
  // triangular matrices [3, 30, 30] (row-major).
  std::mt19937 g(123u);
  std::int64_t shift[3] = {0, 0, 0};
  for (int d = 0; d < 3; ++d) {
    for (int j = 0; j < kMaxBit; ++j) {
      shift[d] |= (std::int64_t)(g() % 2u) << j;
    }
  }
  int ltm[3][kMaxBit][kMaxBit];
  for (int d = 0; d < 3; ++d) {
    for (int r = 0; r < kMaxBit; ++r) {
      for (int c = 0; c < kMaxBit; ++c) {
        const int bit = (int)(g() % 2u);
        ltm[d][r][c] = c < r ? bit : (c == r ? 1 : 0);
      }
    }
  }
  for (int d = 0; d < 3; ++d) {
    std::int64_t dots[kMaxBit];
    for (int r = 0; r < kMaxBit; ++r) {
      std::int64_t v = 0;
      for (int c = 0; c < kMaxBit; ++c) {
        v += (std::int64_t)ltm[d][r][c] << (kMaxBit - 1 - c);
      }
      dots[r] = v;
    }
    for (int j = 0; j < kMaxBit; ++j) {
      const std::int64_t vdj = st[d][j];
      std::int64_t t2 = 0, l = 1;
      for (int p = kMaxBit - 1; p >= 0; --p) {
        const int t1 = __builtin_popcountll((unsigned long long)(dots[p] &
                                                                 vdj)) & 1;
        t2 += t1 * l;
        l <<= 1;
      }
      st[d][j] = t2;
    }
  }
  std::vector<float> out((std::size_t)n * 3);
  std::int64_t quasi[3] = {shift[0], shift[1], shift[2]};
  const double recip = 1.0 / (double)(1 << kMaxBit);
  for (int d = 0; d < 3; ++d) { out[(std::size_t)d] = (float)(quasi[d] *
                                                              recip); }
  for (int i = 1; i < n; ++i) {
    // The draw after point i - 1: the rightmost zero bit of i - 1.
    std::uint64_t num = (std::uint64_t)(i - 1);
    int l = 0;
    while (num & 1u) { num >>= 1; ++l; }
    for (int d = 0; d < 3; ++d) {
      quasi[d] ^= st[d][l];
      out[(std::size_t)i * 3 + d] = (float)(quasi[d] * recip);
    }
  }
  return out;
}

bool
MetalTripoSplatFlow::config_from_weights(const WeightSet& ws, Config* out,
                                         std::string* err)
{
  const auto& src = ws.src();
  const auto* in = src.info("input_layer.weight");
  const auto* c1 = src.info("cond_embedder.weight");
  const auto* c2 = src.info("cond_embedder2.weight");
  const auto* qg = src.info("blocks.0.attn.q_norm.gamma");
  const auto* m0 = src.info("blocks.0.mlp.mlp.0.weight");
  const auto* co = src.info("cam_out_layer.weight");
  if (in == nullptr || c1 == nullptr || c2 == nullptr || qg == nullptr ||
      m0 == nullptr || co == nullptr || in->shape.size() != 2 ||
      c1->shape.size() != 2 || c2->shape.size() != 2 ||
      qg->shape.size() != 2 || m0->shape.size() != 2 ||
      co->shape.size() != 2) {
    return fail_(err, fmt("triposplat: {} holds no TripoSplat flow model",
                          ws.dir())());
  }
  Config c;
  c.dim = (int)in->shape[0];
  c.in_ch = (int)in->shape[1];
  c.cond1 = (int)c1->shape[1];
  c.cond2 = (int)c2->shape[1];
  c.heads = (int)qg->shape[0];
  c.ffn = (int)m0->shape[0];
  c.cam_ch = (int)co->shape[0];
  c.blocks = 0;
  while (ws.has(fmt("blocks.{}.attn.qkv.weight", c.blocks)())) {
    ++c.blocks;
  }
  c.refiners = 0;
  while (ws.has(fmt("noise_refiner.{}.attn.qkv.weight", c.refiners)())) {
    ++c.refiners;
  }
  const bool ok = qg->shape[1] == 64 && c.heads * 64 == c.dim &&
                  c.blocks > 0 && c.refiners > 0 && c.cam_ch > 0 &&
                  c.cam_ch <= 32 && c.in_ch <= 32 &&
                  ws.has("repo_layers.0.final_map.weight") &&
                  ws.has("context_refiner.0.norm1.weight") &&
                  ws.has("shift_table");
  if (!ok) {
    return fail_(err, fmt("triposplat: {} is not the flow model this port "
                          "runs (heads of 64, RePo rotary, a camera token, "
                          "shift tables)", ws.dir())());
  }
  *out = c;
  return true;
}

MetalTripoSplatFlow::~MetalTripoSplatFlow() = default;

bool
MetalTripoSplatFlow::load_block_(WeightSet& w, const std::string& p,
                                 bool modulated, const std::string& rp,
                                 Block* b, std::string* err)
{
  const int D = _cfg.dim, F = _cfg.ffn, H = _cfg.heads;
  const std::string key = "triposplat-flow/";
  bool ok = true;
  auto proj = [&](const std::string& n, int N, int K) {
    relayvsr::Proj pr = _ops->load_proj(w, p + n + ".weight", p + n + ".bias",
                                        N, K, key, true, nullptr, true, err);
    if (!pr.valid()) {
      ok = false;
      if (err != nullptr && err->empty()) {
        *err = fmt("triposplat: tensor '{}{}.weight' missing", p, n)();
      }
    }
    return pr;
  };
  auto f32v = [&](const std::string& n) {
    std::vector<float> v;
    if (!relayvsr::read_f32(w, _mc, n, &v)) {
      ok = false;
      fail_(err, fmt("triposplat: tensor '{}' missing", n)());
    }
    return v;
  };
  auto f32 = [&](const std::string& n) {
    return relayvsr::upload_f32(_mc, f32v(n));
  };
  b->qkv = proj("attn.qkv", 3 * D, D);
  b->out = proj("attn.out", D, D);
  b->m0 = proj("mlp.mlp.0", F, D);
  b->m2 = proj("mlp.mlp.2", D, F);
  b->qg = f32(p + "attn.q_norm.gamma");
  b->kg = f32(p + "attn.k_norm.gamma");
  if (modulated) {
    b->shift = f32v(p + "shift_table");
  } else {
    b->n1w = f32(p + "norm1.weight");
    b->n1b = f32(p + "norm1.bias");
    b->n2w = f32(p + "norm2.weight");
    b->n2b = f32(p + "norm2.bias");
  }
  Repo& r = b->repo;
  r.nw = f32(rp + "norm.weight");
  r.nb = f32(rp + "norm.bias");
  std::vector<float> g = f32v(rp + "gate_map.weight");
  std::vector<float> c = f32v(rp + "content_map.weight");
  std::vector<float> fm = f32v(rp + "final_map.weight");
  std::vector<float> f0 = f32v(rp + "freqs_0");
  std::vector<float> f1 = f32v(rp + "freqs_1");
  std::vector<float> f2 = f32v(rp + "freqs_2");
  if (!ok) { return false; }
  if (g.size() != (std::size_t)128 * D || c.size() != g.size() ||
      fm.size() != (std::size_t)3 * H * 128 ||
      f0.size() + f1.size() + f2.size() != 32 || f0.size() != 10 ||
      f1.size() != 10) {
    return fail_(err, fmt("triposplat: {} is not a RePo layer of 128 / "
                          "20 / 20 / 24", rp)());
  }
  g.insert(g.end(), c.begin(), c.end());
  r.gc = relayvsr::upload_elt(_mc, g, false);
  r.fm = relayvsr::upload_elt(_mc, fm, false);
  std::vector<float> fr = f0;
  fr.insert(fr.end(), f1.begin(), f1.end());
  fr.insert(fr.end(), f2.begin(), f2.end());
  r.freq = relayvsr::upload_f32(_mc, fr);
  return true;
}

std::unique_ptr<MetalTripoSplatFlow>
MetalTripoSplatFlow::load(std::shared_ptr<WeightSet> ws,
                          metal_compute::MetalCompute* mc, const Config& cfg,
                          std::string* err)
{
  std::unique_ptr<MetalTripoSplatFlow> m(new MetalTripoSplatFlow());
  m->_cfg = cfg;
  m->_ws = ws;
  m->_mc = mc;
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  if (cfg.i8_tier >= 0 && !m->_ops->set_i8(cfg.i8_tier, cfg.autotune)) {
    m->_cfg.i8_tier = -1;
  }
  m->_lib = mc->load_library("triposplat");
  m->_lib_t2 = mc->load_library("trellis2");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_TRIPOSPLAT_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  const std::pair<metal_compute::ComputeFunction*, const char*> fns[] = {
      {&m->_fn_qk, "ts_qk_rope_norm"}, {&m->_fn_gated, "ts_gated"},
      {&m->_fn_fill, "ts_fill_rows"}};
  for (const auto& [fn, name] : fns) {
    *fn = m->_lib.function(name);
    if (!fn->valid()) {
      fail_(err, fmt("triposplat: kernel '{}' did not load", name)());
      return nullptr;
    }
  }
  const std::pair<metal_compute::ComputeFunction*, const char*> t2[] = {
      {&m->_fn_ln, "t2_ln"},           {&m->_fn_res, "t2_residual"},
      {&m->_fn_act, "t2_act"},         {&m->_fn_in, "t2_linear_in"},
      {&m->_fn_out, "t2_ln_linear_out"}, {&m->_fn_add, "t2_add"},
      {&m->_fn_copy, "t2_copy_cols"}};
  for (const auto& [fn, name] : t2) {
    *fn = m->_lib_t2.function(name);
    if (!fn->valid()) {
      fail_(err, fmt("triposplat: kernel '{}' did not load", name)());
      return nullptr;
    }
  }
  for (int i = 0; i < 4; ++i) {
    FunctionConstants fc;
    fc.set_bool(200, (i & 2) != 0).set_bool(201, (i & 1) != 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, false);
    MetalSageAttention::pv8_constants(fc, false);
    m->_fn_attn[i] = m->_lib_attn.function(
        m->_nax ? "attn_steel_nax_h_bd64" : "attn_steel_h_bd64", fc);
    if (!m->_fn_attn[i].valid()) {
      fail_(err, "triposplat: the head-64 attention did not load");
      return nullptr;
    }
  }
  WeightSet& w = *ws;
  bool ok = true;
  auto f32v = [&](const std::string& n, std::vector<float>* v) {
    if (!relayvsr::read_f32(w, mc, n, v)) {
      ok = false;
      fail_(err, fmt("triposplat: tensor '{}' missing", n)());
    }
  };
  auto elt = [&](const std::string& n) {
    SharedBuffer b = relayvsr::tensor_elt(w, mc, n, false,
                                          "triposplat-flow/");
    if (b.empty()) {
      ok = false;
      fail_(err, fmt("triposplat: tensor '{}' missing", n)());
    }
    return b;
  };
  f32v("t_embedder.mlp.0.weight", &m->_te0_w);
  f32v("t_embedder.mlp.0.bias", &m->_te0_b);
  f32v("t_embedder.mlp.2.weight", &m->_te2_w);
  f32v("t_embedder.mlp.2.bias", &m->_te2_b);
  f32v("adaLN_modulation.1.weight", &m->_ada_w);
  f32v("adaLN_modulation.1.bias", &m->_ada_b);
  f32v("shift_table", &m->_shift_tab);
  f32v("out_layer.weight", &m->_out_w);
  f32v("out_layer.bias", &m->_out_b);
  f32v("cam_out_layer.weight", &m->_cam_w);
  f32v("cam_out_layer.bias", &m->_cam_b);
  f32v("cam_refiner.mlp.0.weight", &m->_cr0_w);
  f32v("cam_refiner.mlp.0.bias", &m->_cr0_b);
  f32v("cam_refiner.mlp.2.weight", &m->_cr2_w);
  f32v("cam_refiner.mlp.2.bias", &m->_cr2_b);
  std::vector<float> v;
  f32v("input_layer.weight", &v);
  m->_in_w = relayvsr::upload_f32(mc, v);
  f32v("input_layer.bias", &v);
  m->_in_b = relayvsr::upload_f32(mc, v);
  m->_c1_w = elt("cond_embedder.weight");
  m->_c1_b = elt("cond_embedder.bias");
  m->_c2_w = elt("cond_embedder2.weight");
  m->_c2_b = elt("cond_embedder2.bias");
  if (!ok) { return nullptr; }
  // The latent tokens' position embedding (PcdAbsolutePositionEmbedder,
  // max_res 16): per axis 170 frequencies, 2^0..2^15 then 154 spread over
  // [0, 16), sin then cos; four zero columns pad it to the width. f32,
  // then the dtype.
  {
    const int D = cfg.dim, fd = D / 3 / 2;
    std::vector<float> fr((std::size_t)fd);
    const int rd = std::max(0, fd - 16);
    for (int i = 0; i < fd; ++i) {
      const float e = i < 16 ? (float)i
                             : (float)(i - 16) / (float)std::max(rd, 1) *
                                   16.0f;
      fr[(std::size_t)i] = std::pow(2.0f, e);
    }
    const std::vector<float> pts = sobol_points(cfg.tokens);
    std::vector<float> pe((std::size_t)cfg.tokens * D, 0.0f);
    const float two_pi = 2.0f * (float)M_PI;
    for (int t = 0; t < cfg.tokens; ++t) {
      float* r = pe.data() + (std::size_t)t * D;
      for (int a = 0; a < 3; ++a) {
        const float x = pts[(std::size_t)t * 3 + a];
        for (int i = 0; i < fd; ++i) {
          const float ang = x * fr[(std::size_t)i] * two_pi;
          r[a * 2 * fd + i] = std::sin(ang);
          r[a * 2 * fd + fd + i] = std::cos(ang);
        }
      }
    }
    m->_pe = relayvsr::upload_elt(mc, pe, false);
  }
  auto load_list = [&](const char* base, const char* repo, bool mod, int n,
                       std::vector<Block>* out) {
    out->resize((std::size_t)n);
    for (int i = 0; i < n && ok; ++i) {
      ok = m->load_block_(w, fmt("{}.{}.", base, i)(), mod,
                          fmt("{}.{}.", repo, i)(),
                          &(*out)[(std::size_t)i], err);
    }
  };
  load_list("noise_refiner", "noise_repo_layers", true, cfg.refiners,
            &m->_noise);
  load_list("context_refiner", "context_repo_layers", false, cfg.refiners,
            &m->_ctx);
  load_list("blocks", "repo_layers", true, cfg.blocks, &m->_joint);
  if (!ok) { return nullptr; }
  const std::size_t D = (std::size_t)cfg.dim;
  m->_mods = mc->make_shared_buffer(
      (std::size_t)(cfg.blocks + cfg.refiners) * 6 * D * 4);
  m->_ow = mc->make_shared_buffer((std::size_t)cfg.in_ch * D * 4);
  m->_ob = mc->make_shared_buffer((std::size_t)cfg.in_ch * 4);
  m->_cw = mc->make_shared_buffer((std::size_t)cfg.cam_ch * D * 4);
  m->_cb = mc->make_shared_buffer((std::size_t)cfg.cam_ch * 4);
  m->_ops->set_flops(&m->_flops);
  m->_stream = mc->make_command_stream();
  return m;
}

void
MetalTripoSplatFlow::ensure_scratch_(int n)
{
  if (n <= _cap) { return; }
  const std::size_t D = (std::size_t)_cfg.dim, N = (std::size_t)n;
  auto mk = [&](std::size_t bytes) { return _mc->make_shared_buffer(bytes); };
  _h = mk(N * D * 2);
  _y = mk(N * D * 2);
  _qkv = mk(N * 3 * D * 2);
  _q = mk(N * D * 2);
  _k = mk(N * D * 2);
  _a = mk(N * D * 2);
  _o = mk(N * D * 2);
  _t = mk(N * (std::size_t)_cfg.ffn * 2);
  _gc = mk(N * 256 * 2);
  _g = mk(N * 128 * 2);
  _delta = mk(N * (std::size_t)(3 * _cfg.heads) * 2);
  _xin = mk((std::size_t)_cfg.tokens * (std::size_t)_cfg.in_ch * 4);
  _vout = mk((std::size_t)_cfg.tokens * (std::size_t)_cfg.in_ch * 4);
  _cout = mk((std::size_t)_cfg.cam_ch * 4);
  _cap = n;
}

bool
MetalTripoSplatFlow::reserve_accel_(int n, std::string* err)
{
  _ops->tune_pending();
  const int tier = _ops->i8_tier();
  if (tier >= 0) {
    const int F = _cfg.ffn, D = _cfg.dim;
    const bool per_call = tier == 0;
    if (!_ops->reserve_i8(n, F, per_call ? F : 0, per_call ? D : 0)) {
      return fail_(err, "triposplat: the int8 context's scratch did not "
                        "allocate");
    }
  }
  return true;
}

void
MetalTripoSplatFlow::block_(ComputeEncoder& enc, const Block& b, int n,
                            const SharedBuffer* mod, std::size_t mo)
{
  const int D = _cfg.dim, H = _cfg.heads, F = _cfg.ffn;
  const std::size_t ND = (std::size_t)n * D;
  const relayvsr::Ops& op = *_ops;
  auto ln = [&](const SharedBuffer& src, int chunk, const SharedBuffer* w,
                const SharedBuffer* bb, float eps) {
    enc.set_function(_fn_ln);
    enc.set_buffer(0, src);
    if (w != nullptr) {
      enc.set_buffer(1, *w);
      enc.set_buffer(2, *bb);
    } else {
      // scale at chunk + 1, shift at chunk
      enc.set_buffer(1, *mod, (mo + (std::size_t)(chunk + 1) * D) * 4);
      enc.set_buffer(2, *mod, (mo + (std::size_t)chunk * D) * 4);
    }
    enc.set_buffer(3, _y);
    enc.set_constant(4, D);
    enc.set_constant(5, eps);
    enc.set_constant(6, w != nullptr ? 1 : 2);
    enc.set_constant(7, 0);
    enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
  };
  auto residual = [&](int chunk) {
    enc.set_function(_fn_res);
    enc.set_buffer(0, _h);
    if (mod != nullptr) {
      enc.set_buffer(1, *mod, (mo + (std::size_t)chunk * D) * 4);
    } else {
      enc.set_buffer(1, _o);   // unread
    }
    enc.set_buffer(2, _o);
    enc.set_constant(3, D);
    enc.set_constant(4, (unsigned)ND);
    enc.set_constant(5, mod != nullptr ? 1 : 0);
    enc.dispatch({(unsigned)ND, 1, 1}, {256, 1, 1});
  };
  // The attention: LayerNorm (modulated, or the block's own affine).
  if (mod != nullptr) {
    ln(_h, 0, nullptr, nullptr, 1e-6f);
  } else {
    ln(_h, 0, &b.n1w, &b.n1b, 1e-6f);
  }
  op.proj(enc, _y, 0, b.qkv, _qkv, 0, n);
  // The RePo offsets off the block's input.
  ln(_h, 0, &b.repo.nw, &b.repo.nb, 1e-5f);
  op.gemm(enc, _y, 0, b.repo.gc, nullptr, _gc, 0, n, 256, D);
  enc.set_function(_fn_gated);
  enc.set_buffer(0, _gc); enc.set_buffer(1, _g);
  enc.set_constant(2, 128);
  enc.set_constant(3, (unsigned)((std::size_t)n * 128));
  enc.dispatch({(unsigned)(n * 128), 1, 1}, {256, 1, 1});
  op.gemm(enc, _g, 0, b.repo.fm, nullptr, _delta, 0, n, 3 * H, 128);
  for (int w = 0; w < 2; ++w) {
    enc.set_function(_fn_qk);
    enc.set_buffer(0, _qkv, (std::size_t)w * D * 2);
    enc.set_buffer(1, w == 0 ? _q : _k);
    enc.set_buffer(2, w == 0 ? b.qg : b.kg);
    enc.set_buffer(3, _delta);
    enc.set_buffer(4, b.repo.freq);
    enc.set_constant(5, 3 * D); enc.set_constant(6, D);
    enc.set_constant(7, 1); enc.set_constant(8, H);
    enc.dispatch({32, (unsigned)n, (unsigned)H}, {32, 1, 1});
  }
  {
    const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
    SteelAttnParams p{};
    p.B = 1;
    p.H = H;
    p.D = 64;
    p.qL = n;
    p.kL = n;
    p.gqa_factor = 1;
    p.scale = 0.125f;
    p.NQ = (n + bq - 1) / bq;
    p.NK = (n + bk - 1) / bk;
    p.NQ_aligned = n / bq;
    p.NK_aligned = n / bk;
    p.qL_rem = n - p.NQ_aligned * bq;
    p.kL_rem = n - p.NK_aligned * bk;
    for (auto* st : {p.Q_strides, p.K_strides, p.O_strides}) {
      st[0] = (std::int64_t)n * D;
      st[1] = 64;
      st[2] = D;
    }
    p.V_strides[0] = (std::int64_t)n * 3 * D;
    p.V_strides[1] = 64;
    p.V_strides[2] = 3 * D;
    const int fi = (n % bq == 0 ? 2 : 0) + (n % bk == 0 ? 1 : 0);
    enc.set_function(_fn_attn[fi]);
    enc.set_buffer(0, _q, 0);
    enc.set_buffer(1, _k, 0);
    enc.set_buffer(2, _qkv, (std::size_t)2 * D * 2);
    enc.set_buffer(3, _a, 0);
    enc.set_constant_bytes(4, &p, sizeof p);
    enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u}, {32, 4, 1});
  }
  op.proj(enc, _a, 0, b.out, _o, 0, n);
  residual(2);
  // The MLP.
  if (mod != nullptr) {
    ln(_h, 3, nullptr, nullptr, 1e-6f);
  } else {
    ln(_h, 0, &b.n2w, &b.n2b, 1e-6f);
  }
  op.proj(enc, _y, 0, b.m0, _t, 0, n);
  enc.set_function(_fn_act);
  enc.set_buffer(0, _t);
  enc.set_constant(1, (unsigned)((std::size_t)n * F));
  enc.set_constant(2, 0);
  enc.dispatch({(unsigned)((std::size_t)n * F), 1, 1}, {256, 1, 1});
  op.proj(enc, _t, 0, b.m2, _o, 0, n);
  residual(5);
  // The FLOPs the GEMMs above (proj() and gemm() count their own when a
  // tally is set) leave out: the attention.
  _flops.attention(H, (long long)n * n, 64);
}

bool
MetalTripoSplatFlow::set_cond(const std::vector<float>& f1,
                              const std::vector<float>& f2, int ctx,
                              std::string* err)
{
  const int D = _cfg.dim;
  if ((int)f1.size() != ctx * _cfg.cond1 ||
      (int)f2.size() != ctx * _cfg.cond2 || ctx <= 0) {
    return fail_(err, "triposplat: the picture's tokens are not [ctx, "
                      "1280] and [ctx, 128]");
  }
  release_cond();
  ensure_scratch_(_cfg.tokens + ctx + 1);
  SharedBuffer a = relayvsr::upload_elt(_mc, f1, false);
  SharedBuffer b = relayvsr::upload_elt(_mc, f2, false);
  _flops.begin();
  for (int sign = 0; sign < 2; ++sign) {
    // The zero condition: the embedders' biases, one row.
    const int n = sign == 0 ? ctx : 1;
    ComputeEncoder enc = _stream.begin_compute();
    if (sign == 0) {
      _ops->gemm(enc, a, 0, _c1_w, &_c1_b, _h, 0, n, D, _cfg.cond1);
      _ops->gemm(enc, b, 0, _c2_w, &_c2_b, _o, 0, n, D, _cfg.cond2);
    } else {
      std::vector<float> z1((std::size_t)_cfg.cond1, 0.0f);
      std::vector<float> z2((std::size_t)_cfg.cond2, 0.0f);
      SharedBuffer za = relayvsr::upload_elt(_mc, z1, false);
      SharedBuffer zb = relayvsr::upload_elt(_mc, z2, false);
      _ops->gemm(enc, za, 0, _c1_w, &_c1_b, _h, 0, 1, D, _cfg.cond1);
      _ops->gemm(enc, zb, 0, _c2_w, &_c2_b, _o, 0, 1, D, _cfg.cond2);
    }
    enc.set_function(_fn_add);
    enc.set_buffer(0, _h); enc.set_buffer(1, _o);
    enc.set_constant(2, D);
    enc.set_constant(3, (unsigned)((std::size_t)n * D));
    enc.set_constant(4, 0);
    enc.dispatch({(unsigned)(n * D), 1, 1}, {256, 1, 1});
    for (const Block& blk : _ctx) { block_(enc, blk, n, nullptr, 0); }
    enc.end();
    _flops.flush(_stream);
    std::string ge;
    if (!_stream.commit().wait_ok(&ge)) {
      return fail_(err, "triposplat: the picture's refiners failed: " + ge);
    }
    SharedBuffer& dst = sign == 0 ? _cpos : _cneg;
    dst = _mc->make_shared_buffer((std::size_t)n * D * 2);
    std::memcpy(dst.contents(), _h.contents(), (std::size_t)n * D * 2);
  }
  _ctx_tokens = ctx;
  return true;
}

void
MetalTripoSplatFlow::release_cond()
{
  _cpos = SharedBuffer{};
  _cneg = SharedBuffer{};
  _ctx_tokens = 0;
}

bool
MetalTripoSplatFlow::forward(const std::vector<float>& x,
                             const std::vector<float>& cam, double t,
                             bool neg, std::vector<float>* vout,
                             std::vector<float>* vcam, std::string* err)
{
  const int D = _cfg.dim, nx = _cfg.tokens, ctx = _ctx_tokens;
  const int n = nx + ctx + 1;
  if ((int)x.size() != nx * _cfg.in_ch || (int)cam.size() != _cfg.cam_ch) {
    return fail_(err, "triposplat: the input is not [8192, 16] and [5]");
  }
  if (ctx == 0) {
    return fail_(err, "triposplat: a forward before set_cond");
  }
  ensure_scratch_(n);
  if (!reserve_accel_(n, err)) { return false; }
  std::memcpy(_xin.contents(), x.data(), x.size() * 4);
  // The time embedding, the shared modulation and each block's (its shift
  // table added); the output layers with their modulation (the time
  // embedding beside the model's shift table) folded in; the camera
  // token's refiner. All f32.
  std::vector<float> temb((std::size_t)D);
  {
    std::vector<float> e(256), h1((std::size_t)D), tm((std::size_t)6 * D);
    const float ts = (float)(1000.0 * t);
    for (int i = 0; i < 128; ++i) {
      const float fr = std::exp(-std::log(10000.0f) * (float)i / 128.0f);
      const float a = ts * fr;
      e[(std::size_t)i] = std::cos(a);
      e[(std::size_t)(128 + i)] = std::sin(a);
    }
    linear_(_te0_w, _te0_b, e.data(), 256, D, h1.data());
    for (auto& z : h1) { z = silu_(z); }
    linear_(_te2_w, _te2_b, h1.data(), D, D, temb.data());
    std::vector<float> st = temb;
    for (auto& z : st) { z = silu_(z); }
    linear_(_ada_w, _ada_b, st.data(), D, 6 * D, tm.data());
    auto* mp = (float*)_mods.contents();
    int slot = 0;
    for (const auto* list : {&_noise, &_joint}) {
      for (const Block& b : *list) {
        for (int k = 0; k < 6 * D; ++k) {
          mp[(std::size_t)slot * 6 * D + k] = tm[(std::size_t)k] +
                                              b.shift[(std::size_t)k];
        }
        ++slot;
      }
    }
    // x (1 + scale) + shift, then W + b: W (1 + scale) and W shift + b.
    auto fold = [&](const std::vector<float>& W, const std::vector<float>& B,
                    int co, SharedBuffer& wo, SharedBuffer& bo) {
      auto* w = (float*)wo.contents();
      auto* bb = (float*)bo.contents();
      for (int r = 0; r < co; ++r) {
        double acc = B[(std::size_t)r];
        for (int c = 0; c < D; ++c) {
          const float sh = _shift_tab[(std::size_t)c] + temb[(std::size_t)c];
          const float sc = _shift_tab[(std::size_t)(D + c)] +
                           temb[(std::size_t)c];
          const float wv = W[(std::size_t)r * D + c];
          w[(std::size_t)r * D + c] = wv * (1.0f + sc);
          acc += (double)wv * sh;
        }
        bb[r] = (float)acc;
      }
    };
    fold(_out_w, _out_b, _cfg.in_ch, _ow, _ob);
    fold(_cam_w, _cam_b, _cfg.cam_ch, _cw, _cb);
    std::vector<float> c1((std::size_t)D), c2((std::size_t)D);
    linear_(_cr0_w, _cr0_b, cam.data(), _cfg.cam_ch, D, c1.data());
    for (auto& z : c1) { z = gelu_tanh_(z); }
    linear_(_cr2_w, _cr2_b, c1.data(), D, D, c2.data());
    auto* hp = (std::uint16_t*)_h.contents();
    for (int c = 0; c < D; ++c) {
      hp[(std::size_t)(n - 1) * D + c] = relayvsr::to_f16(c2[(std::size_t)c]);
    }
  }
  const relayvsr::Ops& op = *_ops;
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_in);
    enc.set_buffer(0, _xin); enc.set_buffer(1, _in_w);
    enc.set_buffer(2, _in_b); enc.set_buffer(3, _h);
    enc.set_constant(4, _cfg.in_ch); enc.set_constant(5, D);
    enc.set_constant(6, nx);
    enc.dispatch({(unsigned)D, (unsigned)nx, 1}, {64, 1, 1});
    _flops.gemm(nx, D, _cfg.in_ch);
    enc.set_function(_fn_add);
    enc.set_buffer(0, _h); enc.set_buffer(1, _pe);
    enc.set_constant(2, D);
    enc.set_constant(3, (unsigned)((std::size_t)nx * D));
    enc.set_constant(4, 0);
    enc.dispatch({(unsigned)(nx * D), 1, 1}, {256, 1, 1});
    int slot = 0;
    for (const Block& b : _noise) {
      block_(enc, b, nx, &_mods, (std::size_t)slot * 6 * D);
      ++slot;
    }
    // The picture's refined tokens after the latent's.
    const std::size_t at = (std::size_t)nx * D * 2;
    if (!neg) {
      enc.set_function(_fn_copy);
      enc.set_buffer(0, _cpos); enc.set_buffer(1, _h, at);
      enc.set_constant(2, D); enc.set_constant(3, 0);
      enc.set_constant(4, D); enc.set_constant(5, ctx);
      enc.dispatch({(unsigned)D, (unsigned)ctx, 1}, {64, 1, 1});
    } else {
      enc.set_function(_fn_fill);
      enc.set_buffer(0, _cneg); enc.set_buffer(1, _h);
      enc.set_constant(2, D); enc.set_constant(3, nx);
      enc.set_constant(4, (unsigned)((std::size_t)ctx * D));
      enc.dispatch({(unsigned)(ctx * D), 1, 1}, {256, 1, 1});
    }
    enc.end();
    _flops.flush(_stream);
    (void)_stream.commit();
    for (const Block& b : _joint) {
      ComputeEncoder e2 = _stream.begin_compute();
      block_(e2, b, n, &_mods, (std::size_t)slot * 6 * D);
      ++slot;
      e2.end();
      _flops.flush(_stream);
      (void)_stream.commit();
    }
  }
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_out);
    enc.set_buffer(0, _h); enc.set_buffer(1, _ow);
    enc.set_buffer(2, _ob); enc.set_buffer(3, _vout);
    enc.set_constant(4, D); enc.set_constant(5, _cfg.in_ch);
    enc.set_constant(6, nx);
    enc.dispatch({(unsigned)nx * 32u, 1, 1}, {256, 1, 1});
    enc.set_function(_fn_out);
    enc.set_buffer(0, _h, (std::size_t)(n - 1) * D * 2);
    enc.set_buffer(1, _cw); enc.set_buffer(2, _cb);
    enc.set_buffer(3, _cout);
    enc.set_constant(4, D); enc.set_constant(5, _cfg.cam_ch);
    enc.set_constant(6, 1);
    enc.dispatch({32u, 1, 1}, {32, 1, 1});
    _flops.gemm(nx + 1, _cfg.in_ch, D);
    enc.end();
  }
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, "triposplat: a forward failed: " + ge);
  }
  (void)op;
  const auto* vp = (const float*)_vout.contents();
  vout->assign(vp, vp + (std::size_t)nx * _cfg.in_ch);
  const auto* cp = (const float*)_cout.contents();
  vcam->assign(cp, cp + _cfg.cam_ch);
  return true;
}

void
MetalTripoSplatFlow::release_scratch()
{
  _h = SharedBuffer{};
  _y = SharedBuffer{};
  _qkv = SharedBuffer{};
  _q = SharedBuffer{};
  _k = SharedBuffer{};
  _a = SharedBuffer{};
  _o = SharedBuffer{};
  _t = SharedBuffer{};
  _gc = SharedBuffer{};
  _g = SharedBuffer{};
  _delta = SharedBuffer{};
  _xin = SharedBuffer{};
  _vout = SharedBuffer{};
  _cout = SharedBuffer{};
  _cap = 0;
}

std::uint64_t
MetalTripoSplatFlow::held_bytes() const
{
  std::uint64_t s = 0;
  for (const auto* list : {&_noise, &_ctx, &_joint}) {
    for (const Block& b : *list) {
      for (const relayvsr::Proj* p : {&b.qkv, &b.out, &b.m0, &b.m2}) {
        s += p->bytes();
      }
      for (const SharedBuffer* p :
           {&b.qg, &b.kg, &b.n1w, &b.n1b, &b.n2w, &b.n2b, &b.repo.nw,
            &b.repo.nb, &b.repo.gc, &b.repo.fm, &b.repo.freq}) {
        s += p->byte_size();
      }
    }
  }
  for (const SharedBuffer* p :
       {&_in_w, &_in_b, &_c1_w, &_c1_b, &_c2_w, &_c2_b, &_pe, &_mods, &_ow,
        &_ob, &_cw, &_cb}) {
    s += p->byte_size();
  }
  return s;
}

std::uint64_t
MetalTripoSplatFlow::weight_bytes(const Config& c)
{
  using U = std::uint64_t;
  const int Di = c.dim, Fi = c.ffn, tier = c.i8_tier;
  const U D = (U)Di, F = (U)Fi, H = (U)c.heads;
  const U proj = relayvsr::proj_bytes(3 * Di, Di, tier) +
                 relayvsr::proj_bytes(Di, Di, tier) +
                 relayvsr::proj_bytes(Fi, Di, tier) +
                 relayvsr::proj_bytes(Di, Fi, tier) +
                 2 * (3 * D + D + F + D);
  // q / k gammas, the RePo layer (norm f32, gate | content and the final
  // map f16, 32 frequencies f32); the context refiners' four norms.
  const U repo = 2 * D * 4 + 256 * D * 2 + 3 * H * 128 * 2 + 32 * 4;
  const U blk = proj + 2 * D * 4 + repo;
  const U n = (U)(c.blocks + 2 * c.refiners);
  return n * blk + (U)c.refiners * 4 * D * 4 +
         D * ((U)c.in_ch + 1) * 4 +
         (D * ((U)c.cond1 + (U)c.cond2) + 2 * D) * 2 +
         (U)c.tokens * D * 2 + (U)(c.blocks + c.refiners) * 6 * D * 4 +
         ((U)c.in_ch + (U)c.cam_ch) * (D + 1) * 4;
}

std::uint64_t
MetalTripoSplatFlow::scratch_bytes(const Config& c, int ctx)
{
  using U = std::uint64_t;
  const U D = (U)c.dim, N = (U)(c.tokens + ctx + 1);
  U b = N * (D * 2 * 8 + (U)c.ffn * 2 + 256 * 2 + 128 * 2 +
             (U)(3 * c.heads) * 2) +
        (U)c.tokens * (U)c.in_ch * 4 * 2 + (U)c.cam_ch * 4;
  // The held condition (both signs), and set_cond's uploads.
  b += ((U)ctx + 1) * D * 2 + (U)ctx * ((U)c.cond1 + (U)c.cond2) * 2;
  if (c.i8_tier >= 0) {
    const int Di = c.dim, Fi = c.ffn;
    b += relayvsr::Ops::i8_scratch_bytes(
        c.i8_tier, c.autotune, (int)N,
        {{3 * Di, Di}, {Di, Di}, {Fi, Di}, {Di, Fi}});
  }
  return b;
}

}  // namespace genai
}  // namespace vpipe
