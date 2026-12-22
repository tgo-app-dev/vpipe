#define ACCELERATE_NEW_LAPACK
#include "generative-models/triposplat/metal-triposplat-decoder.h"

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
softplus_(float x)
{
  // torch's softplus (beta 1, threshold 20).
  return x > 20.0f ? x : std::log1p(std::exp(x));
}

// PcdAbsolutePositionEmbedderV2 (max_res 10): per axis 170 frequencies
// 2^linspace(0, 10), angle x f pi, sin then cos; zero columns to the
// width. f32, rounded to f16.
void
pe_v2_(const std::vector<float>& pts, int n, int D, std::uint16_t* out)
{
  const int fd = D / 3 / 2;
  std::vector<float> fr((std::size_t)fd);
  for (int i = 0; i < fd; ++i) {
    // torch.linspace(0, 10, fd): start + i * step, the second half from
    // the end (ATen's two-sided form).
    const float step = 10.0f / (float)(fd - 1);
    const float v = i < fd / 2 ? (float)i * step
                               : 10.0f - (float)(fd - 1 - i) * step;
    fr[(std::size_t)i] = std::pow(2.0f, v);
  }
  const float pi = (float)M_PI;
  for (int t = 0; t < n; ++t) {
    std::uint16_t* r = out + (std::size_t)t * D;
    std::fill(r, r + D, (std::uint16_t)0);
    for (int a = 0; a < 3; ++a) {
      const float x = pts[(std::size_t)t * 3 + a];
      for (int i = 0; i < fd; ++i) {
        const float ang = x * fr[(std::size_t)i] * pi;
        r[a * 2 * fd + i] = relayvsr::to_f16(std::sin(ang));
        r[a * 2 * fd + fd + i] = relayvsr::to_f16(std::cos(ang));
      }
    }
  }
}

}  // namespace

bool
MetalTripoSplatDecoder::config_from_weights(const WeightSet& ws, Config* out,
                                            std::string* err)
{
  const auto& src = ws.src();
  const auto* in = src.info("gs.input_layer.weight");
  const auto* kv = src.info("gs.blocks.0.cross_attn.to_kv.weight");
  const auto* qg = src.info("gs.blocks.0.self_attn.q_rms_norm.gamma");
  const auto* m0 = src.info("gs.blocks.0.mlp.mlp.0.weight");
  const auto* op = src.info("gs.out_proj.weight");
  const auto* pt = src.info("gs.points_offset_perturbation");
  if (in == nullptr || kv == nullptr || qg == nullptr || m0 == nullptr ||
      op == nullptr || pt == nullptr || kv->shape.size() != 2 ||
      qg->shape.size() != 2 || m0->shape.size() != 2 ||
      op->shape.size() != 2 || pt->shape.size() != 2 ||
      !ws.has("octree.out_proj.weight")) {
    return fail_(err, fmt("triposplat: {} holds no TripoSplat Gaussian "
                          "decoder", ws.dir())());
  }
  Config c;
  c.dim = (int)in->shape[0];
  c.lat_ch = (int)kv->shape[1];
  c.heads = (int)qg->shape[0];
  c.ffn = (int)m0->shape[0];
  c.per_point = (int)pt->shape[0];
  c.octree_blocks = 0;
  while (ws.has(fmt("octree.blocks.{}.mlp.mlp.0.weight",
                    c.octree_blocks)())) {
    ++c.octree_blocks;
  }
  c.gs_blocks = 0;
  while (ws.has(fmt("gs.blocks.{}.mlp.mlp.0.weight", c.gs_blocks)())) {
    ++c.gs_blocks;
  }
  const bool ok = qg->shape[1] == 64 && c.heads * 64 == c.dim &&
                  op->shape[0] == (std::int64_t)c.per_point * 15 &&
                  c.octree_blocks > 0 && c.gs_blocks > 0;
  if (!ok) {
    return fail_(err, fmt("triposplat: {} is not the Gaussian decoder this "
                          "port runs (heads of 64, 15 values a Gaussian)",
                          ws.dir())());
  }
  *out = c;
  return true;
}

MetalTripoSplatDecoder::~MetalTripoSplatDecoder() = default;

bool
MetalTripoSplatDecoder::load_cross_(WeightSet& w, const std::string& p,
                                    Cross* c, std::string* err)
{
  const int D = _cfg.dim;
  bool ok = true;
  const std::string key = "triposplat-dec/";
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
  auto elt = [&](const std::string& n) {
    SharedBuffer b = relayvsr::tensor_elt(w, _mc, n, false, key);
    if (b.empty()) {
      ok = false;
      fail_(err, fmt("triposplat: tensor '{}' missing", n)());
    }
    return b;
  };
  auto f32 = [&](const std::string& n) {
    std::vector<float> v;
    if (!relayvsr::read_f32(w, _mc, n, &v)) {
      ok = false;
      fail_(err, fmt("triposplat: tensor '{}' missing", n)());
    }
    return relayvsr::upload_f32(_mc, v);
  };
  c->q = proj("to_q", D, D);
  c->o = proj("to_out", D, D);
  c->kv_w = elt(p + "to_kv.weight");
  c->kv_b = elt(p + "to_kv.bias");
  c->qg = f32(p + "q_rms_norm.gamma");
  c->kg = f32(p + "k_rms_norm.gamma");
  return ok;
}

std::unique_ptr<MetalTripoSplatDecoder>
MetalTripoSplatDecoder::load(std::shared_ptr<WeightSet> ws,
                             metal_compute::MetalCompute* mc,
                             const Config& cfg, std::string* err)
{
  std::unique_ptr<MetalTripoSplatDecoder> m(new MetalTripoSplatDecoder());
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
  // The steel attention on every GPU. The matrix cores' flash kernel
  // (attn_steel_nax) feeds its f32 probabilities into the P.V product,
  // which the matrix units read at 16 bits without rounding to nearest:
  // MEASURED on the M5 Ultra, the Gaussian features' typical row 1.20x
  // the reference's fp16 distance with it, 1.00x without (the matmul2d
  // GEMMs alone: 1.00x). VPIPE_TRIPOSPLAT_DECODER_NAX_ATTN=1 the A/B.
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_TRIPOSPLAT_DECODER_NAX_ATTN") != nullptr &&
      std::getenv("VPIPE_TRIPOSPLAT_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  m->_fn_qk = m->_lib.function("ts_qk_rope_norm");
  const std::pair<metal_compute::ComputeFunction*, const char*> t2[] = {
      {&m->_fn_ln, "t2_ln"},             {&m->_fn_res, "t2_residual"},
      {&m->_fn_act, "t2_act"},           {&m->_fn_in, "t2_linear_in"},
      {&m->_fn_out, "t2_ln_linear_out"}, {&m->_fn_add, "t2_add"}};
  for (const auto& [fn, name] : t2) {
    *fn = m->_lib_t2.function(name);
    if (!fn->valid()) {
      fail_(err, fmt("triposplat: kernel '{}' did not load", name)());
      return nullptr;
    }
  }
  if (!m->_fn_qk.valid()) {
    fail_(err, "triposplat: kernel 'ts_qk_rope_norm' did not load");
    return nullptr;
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
  const int D = cfg.dim, F = cfg.ffn;
  const std::string key = "triposplat-dec/";
  auto proj = [&](const std::string& p, int N, int K) {
    relayvsr::Proj pr = m->_ops->load_proj(w, p + ".weight", p + ".bias", N,
                                           K, key, true, nullptr, true, err);
    if (!pr.valid()) {
      ok = false;
      if (err != nullptr && err->empty()) {
        *err = fmt("triposplat: tensor '{}.weight' missing", p)();
      }
    }
    return pr;
  };
  auto f32v = [&](const std::string& n, std::vector<float>* v) {
    if (!relayvsr::read_f32(w, mc, n, v)) {
      ok = false;
      fail_(err, fmt("triposplat: tensor '{}' missing", n)());
    }
  };
  auto f32 = [&](const std::string& n) {
    std::vector<float> v;
    f32v(n, &v);
    return relayvsr::upload_f32(mc, v);
  };
  m->_o_in_w = f32("octree.in_proj.weight");
  m->_o_in_b = f32("octree.in_proj.bias");
  m->_o_input = proj("octree.input_layer", D, D);
  f32v("octree.l_embedder.mlp.0.weight", &m->_le0_w);
  f32v("octree.l_embedder.mlp.0.bias", &m->_le0_b);
  f32v("octree.l_embedder.mlp.2.weight", &m->_le2_w);
  f32v("octree.l_embedder.mlp.2.bias", &m->_le2_b);
  f32v("octree.adaLN_modulation.1.weight", &m->_oada_w);
  f32v("octree.adaLN_modulation.1.bias", &m->_oada_b);
  m->_o_out_w = f32("octree.out_proj.weight");
  m->_o_out_b = f32("octree.out_proj.bias");
  m->_ob.resize((std::size_t)cfg.octree_blocks);
  for (int i = 0; i < cfg.octree_blocks && ok; ++i) {
    const std::string p = fmt("octree.blocks.{}.", i)();
    OBlock& b = m->_ob[(std::size_t)i];
    ok = m->load_cross_(w, p + "cross_attn.", &b.ca, err);
    b.m0 = proj(p + "mlp.mlp.0", F, D);
    b.m2 = proj(p + "mlp.mlp.2", D, F);
  }
  m->_g_in_w = f32("gs.in_proj.weight");
  m->_g_in_b = f32("gs.in_proj.bias");
  m->_g_input = proj("gs.input_layer", D, D);
  m->_g_out = proj("gs.out_proj", cfg.per_point * 15, D);
  f32v("gs.points_offset_perturbation", &m->_perturb);
  {
    std::vector<float> b;
    f32v("gs.base_offset_scale", &b);
    m->_base_offset = b.empty() ? 0.0f : b[0];
  }
  m->_gb.resize((std::size_t)cfg.gs_blocks);
  for (int i = 0; i < cfg.gs_blocks && ok; ++i) {
    const std::string p = fmt("gs.blocks.{}.", i)();
    GBlock& b = m->_gb[(std::size_t)i];
    b.qkv = proj(p + "self_attn.to_qkv", 3 * D, D);
    b.so = proj(p + "self_attn.to_out", D, D);
    b.sqg = f32(p + "self_attn.q_rms_norm.gamma");
    b.skg = f32(p + "self_attn.k_rms_norm.gamma");
    b.n2w = f32(p + "norm2.weight");
    b.n2b = f32(p + "norm2.bias");
    if (ok) { ok = m->load_cross_(w, p + "cross_attn.", &b.ca, err); }
    b.m0 = proj(p + "mlp.mlp.0", F, D);
    b.m2 = proj(p + "mlp.mlp.2", D, F);
  }
  if (!ok) { return nullptr; }
  if (m->_perturb.size() != (std::size_t)cfg.per_point * 3) {
    fail_(err, "triposplat: the decoder's perturbation is not [32, 3]");
    return nullptr;
  }
  m->_omod = mc->make_shared_buffer((std::size_t)6 * D * 4);
  m->_ops->set_flops(&m->_flops);
  m->_stream = mc->make_command_stream();
  return m;
}

bool
MetalTripoSplatDecoder::set_latent(const std::vector<float>& lat, int tokens,
                                   std::string* err)
{
  if ((int)lat.size() != tokens * _cfg.lat_ch || tokens <= 0) {
    return fail_(err, "triposplat: the latent is not [tokens, 16]");
  }
  // The latent itself (its keys / values are made a block at a time, a
  // forward: 16 deep, they cost less than holding them).
  _xin = relayvsr::upload_elt(_mc, lat, false);
  _lat_tokens = tokens;
  return true;
}

void
MetalTripoSplatDecoder::release_latent()
{
  _xin = SharedBuffer{};
  _lat_tokens = 0;
}

void
MetalTripoSplatDecoder::ensure_scratch_(int n)
{
  const int T = std::max(n, _lat_tokens);
  if (T <= _cap) { return; }
  const std::size_t D = (std::size_t)_cfg.dim, N = (std::size_t)T;
  auto mk = [&](std::size_t bytes) { return _mc->make_shared_buffer(bytes); };
  _h = mk(N * D * 2);
  _y = mk(N * D * 2);
  _qkv = mk(N * 3 * D * 2);   // a block's q|k|v, or the latent's k|v
  _q = mk(N * D * 2);
  _k = mk(N * D * 2);
  _a = mk(N * D * 2);
  _o = mk(N * D * 2);
  _t = mk(N * (std::size_t)_cfg.ffn * 2);
  _pe = mk(N * D * 2);
  _lout = mk(N * 8 * 4);
  _feat = mk(N * (std::size_t)_cfg.per_point * 15 * 2);
  _cap = T;
}

void
MetalTripoSplatDecoder::attn_(ComputeEncoder& enc, const SharedBuffer& q,
                              std::size_t q_ld, const SharedBuffer& k,
                              const SharedBuffer& v, std::size_t v_off,
                              std::size_t kv_ld, int n, int kn)
{
  const int H = _cfg.heads, D = _cfg.dim;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
  SteelAttnParams p{};
  p.B = 1;
  p.H = H;
  p.D = 64;
  p.qL = n;
  p.kL = kn;
  p.gqa_factor = 1;
  p.scale = 0.125f;
  p.NQ = (n + bq - 1) / bq;
  p.NK = (kn + bk - 1) / bk;
  p.NQ_aligned = n / bq;
  p.NK_aligned = kn / bk;
  p.qL_rem = n - p.NQ_aligned * bq;
  p.kL_rem = kn - p.NK_aligned * bk;
  p.Q_strides[0] = (std::int64_t)n * (std::int64_t)q_ld;
  p.Q_strides[1] = 64;
  p.Q_strides[2] = (std::int64_t)q_ld;
  p.K_strides[0] = (std::int64_t)kn * D;
  p.K_strides[1] = 64;
  p.K_strides[2] = D;
  p.V_strides[0] = (std::int64_t)kn * (std::int64_t)kv_ld;
  p.V_strides[1] = 64;
  p.V_strides[2] = (std::int64_t)kv_ld;
  p.O_strides[0] = (std::int64_t)n * D;
  p.O_strides[1] = 64;
  p.O_strides[2] = D;
  const int fi = (n % bq == 0 ? 2 : 0) + (kn % bk == 0 ? 1 : 0);
  enc.set_function(_fn_attn[fi]);
  enc.set_buffer(0, q, 0);
  enc.set_buffer(1, k, 0);
  enc.set_buffer(2, v, v_off);
  enc.set_buffer(3, _a, 0);
  enc.set_constant_bytes(4, &p, sizeof p);
  enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u}, {32, 4, 1});
  _flops.attention(H, (long long)n * kn, 64);
}

void
MetalTripoSplatDecoder::cross_(ComputeEncoder& enc, const Cross& c, int n)
{
  const int D = _cfg.dim, H = _cfg.heads, T = _lat_tokens;
  const relayvsr::Ops& op = *_ops;
  // The latent's keys and values (k normed into _k, v read in place).
  op.gemm(enc, _xin, 0, c.kv_w, &c.kv_b, _qkv, 0, T, 2 * D, _cfg.lat_ch);
  enc.set_function(_fn_qk);
  enc.set_buffer(0, _qkv); enc.set_buffer(1, _k);
  enc.set_buffer(2, c.kg); enc.set_buffer(3, _qkv);
  enc.set_buffer(4, c.kg);
  enc.set_constant(5, 2 * D); enc.set_constant(6, D);
  enc.set_constant(7, 0); enc.set_constant(8, H);
  enc.dispatch({32, (unsigned)T, (unsigned)H}, {32, 1, 1});
  op.proj(enc, _y, 0, c.q, _q, 0, n);
  enc.set_function(_fn_qk);
  enc.set_buffer(0, _q); enc.set_buffer(1, _q);
  enc.set_buffer(2, c.qg); enc.set_buffer(3, _q);
  enc.set_buffer(4, c.qg);
  enc.set_constant(5, D); enc.set_constant(6, D);
  enc.set_constant(7, 0); enc.set_constant(8, H);
  enc.dispatch({32, (unsigned)n, (unsigned)H}, {32, 1, 1});
  attn_(enc, _q, (std::size_t)D, _k, _qkv, (std::size_t)D * 2,
        (std::size_t)2 * D, n, T);
  op.proj(enc, _a, 0, c.o, _o, 0, n);
}

void
MetalTripoSplatDecoder::embed_(ComputeEncoder& enc,
                               const std::vector<float>& pts, int n,
                               bool octree)
{
  const int D = _cfg.dim;
  // in_proj (f32 in, rounded) + the position embedding, then the input
  // layer.
  SharedBuffer x = relayvsr::upload_f32(_mc, pts);
  pe_v2_(pts, n, D, (std::uint16_t*)_pe.contents());
  enc.set_function(_fn_in);
  enc.set_buffer(0, x);
  enc.set_buffer(1, octree ? _o_in_w : _g_in_w);
  enc.set_buffer(2, octree ? _o_in_b : _g_in_b);
  enc.set_buffer(3, _y);
  enc.set_constant(4, 3); enc.set_constant(5, D);
  enc.set_constant(6, n);
  enc.dispatch({(unsigned)D, (unsigned)n, 1}, {64, 1, 1});
  enc.set_function(_fn_add);
  enc.set_buffer(0, _y); enc.set_buffer(1, _pe);
  enc.set_constant(2, D);
  enc.set_constant(3, (unsigned)((std::size_t)n * D));
  enc.set_constant(4, 0);
  enc.dispatch({(unsigned)(n * D), 1, 1}, {256, 1, 1});
  _ops->proj(enc, _y, 0, octree ? _o_input : _g_input, _h, 0, n);
  _flops.gemm(n, D, 3);
}

bool
MetalTripoSplatDecoder::octree_logits(const std::vector<float>& parents,
                                      int res, std::vector<float>* logits,
                                      std::string* err)
{
  const int n = (int)(parents.size() / 3), D = _cfg.dim, F = _cfg.ffn;
  if (_lat_tokens == 0) {
    return fail_(err, "triposplat: the octree before set_latent");
  }
  if (n <= 0) { return fail_(err, "triposplat: no parents"); }
  ensure_scratch_(n);
  // The level's embedding and the shared modulation, f32.
  {
    std::vector<float> e(256), h1((std::size_t)D), le((std::size_t)D);
    for (int i = 0; i < 128; ++i) {
      const float fr = std::exp(-std::log(1024.0f) * (float)i / 128.0f);
      const float a = (float)res * fr * 2.0f * (float)M_PI;
      e[(std::size_t)i] = std::cos(a);
      e[(std::size_t)(128 + i)] = std::sin(a);
    }
    linear_(_le0_w, _le0_b, e.data(), 256, D, h1.data());
    for (auto& z : h1) { z = silu_(z); }
    linear_(_le2_w, _le2_b, h1.data(), D, D, le.data());
    for (auto& z : le) { z = silu_(z); }
    linear_(_oada_w, _oada_b, le.data(), D, 6 * D, (float*)_omod.contents());
  }
  const std::size_t ND = (std::size_t)n * D;
  const relayvsr::Ops& op = *_ops;
  _flops.begin();
  ComputeEncoder enc = _stream.begin_compute();
  embed_(enc, parents, n, true);
  auto ln = [&](int chunk) {
    enc.set_function(_fn_ln);
    enc.set_buffer(0, _h);
    enc.set_buffer(1, _omod, (std::size_t)(chunk + 1) * D * 4);
    enc.set_buffer(2, _omod, (std::size_t)chunk * D * 4);
    enc.set_buffer(3, _y);
    enc.set_constant(4, D); enc.set_constant(5, 1e-6f);
    enc.set_constant(6, 2); enc.set_constant(7, 0);
    enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
  };
  auto residual = [&](int chunk) {
    enc.set_function(_fn_res);
    enc.set_buffer(0, _h);
    enc.set_buffer(1, _omod, (std::size_t)chunk * D * 4);
    enc.set_buffer(2, _o);
    enc.set_constant(3, D);
    enc.set_constant(4, (unsigned)ND);
    enc.set_constant(5, 1);
    enc.dispatch({(unsigned)ND, 1, 1}, {256, 1, 1});
  };
  for (const OBlock& b : _ob) {
    ln(0);
    cross_(enc, b.ca, n);
    residual(2);
    ln(3);
    op.proj(enc, _y, 0, b.m0, _t, 0, n);
    enc.set_function(_fn_act);
    enc.set_buffer(0, _t);
    enc.set_constant(1, (unsigned)((std::size_t)n * F));
    enc.set_constant(2, 0);
    enc.dispatch({(unsigned)((std::size_t)n * F), 1, 1}, {256, 1, 1});
    op.proj(enc, _t, 0, b.m2, _o, 0, n);
    residual(5);
  }
  enc.set_function(_fn_out);
  enc.set_buffer(0, _h); enc.set_buffer(1, _o_out_w);
  enc.set_buffer(2, _o_out_b); enc.set_buffer(3, _lout);
  enc.set_constant(4, D); enc.set_constant(5, 8);
  enc.set_constant(6, n);
  enc.dispatch({(unsigned)n * 32u, 1, 1}, {256, 1, 1});
  _flops.gemm(n, 8, D);
  enc.end();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, "triposplat: the octree model failed: " + ge);
  }
  const auto* lp = (const float*)_lout.contents();
  logits->assign(lp, lp + (std::size_t)n * 8);
  return true;
}

bool
MetalTripoSplatDecoder::gaussian_features(const std::vector<float>& points,
                                          std::vector<float>* feats,
                                          std::string* err)
{
  const int n = (int)(points.size() / 3), D = _cfg.dim, F = _cfg.ffn;
  const int H = _cfg.heads, Co = _cfg.per_point * 15;
  if (_lat_tokens == 0) {
    return fail_(err, "triposplat: the Gaussians before set_latent");
  }
  if (n <= 0) { return fail_(err, "triposplat: no points"); }
  ensure_scratch_(n);
  const std::size_t ND = (std::size_t)n * D;
  const relayvsr::Ops& op = *_ops;
  auto ln = [&](ComputeEncoder& enc, const SharedBuffer* w,
                const SharedBuffer* b, float eps) {
    enc.set_function(_fn_ln);
    enc.set_buffer(0, _h);
    enc.set_buffer(1, w != nullptr ? *w : _h);
    enc.set_buffer(2, b != nullptr ? *b : _h);
    enc.set_buffer(3, _y);
    enc.set_constant(4, D); enc.set_constant(5, eps);
    enc.set_constant(6, w != nullptr ? 1 : 0); enc.set_constant(7, 0);
    enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
  };
  auto residual = [&](ComputeEncoder& enc) {
    enc.set_function(_fn_res);
    enc.set_buffer(0, _h); enc.set_buffer(1, _o); enc.set_buffer(2, _o);
    enc.set_constant(3, D);
    enc.set_constant(4, (unsigned)ND);
    enc.set_constant(5, 0);
    enc.dispatch({(unsigned)ND, 1, 1}, {256, 1, 1});
  };
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    embed_(enc, points, n, false);
    enc.end();
    _flops.flush(_stream);
    (void)_stream.commit();
  }
  for (const GBlock& b : _gb) {
    ComputeEncoder enc = _stream.begin_compute();
    ln(enc, nullptr, nullptr, 1e-6f);
    op.proj(enc, _y, 0, b.qkv, _qkv, 0, n);
    for (int w = 0; w < 2; ++w) {
      enc.set_function(_fn_qk);
      enc.set_buffer(0, _qkv, (std::size_t)w * D * 2);
      enc.set_buffer(1, w == 0 ? _q : _k);
      enc.set_buffer(2, w == 0 ? b.sqg : b.skg);
      enc.set_buffer(3, _qkv);
      enc.set_buffer(4, b.sqg);
      enc.set_constant(5, 3 * D); enc.set_constant(6, D);
      enc.set_constant(7, 0); enc.set_constant(8, H);
      enc.dispatch({32, (unsigned)n, (unsigned)H}, {32, 1, 1});
    }
    attn_(enc, _q, (std::size_t)D, _k, _qkv, (std::size_t)2 * D * 2,
          (std::size_t)3 * D, n, n);
    op.proj(enc, _a, 0, b.so, _o, 0, n);
    residual(enc);
    ln(enc, &b.n2w, &b.n2b, 1e-6f);
    cross_(enc, b.ca, n);
    residual(enc);
    ln(enc, nullptr, nullptr, 1e-6f);
    op.proj(enc, _y, 0, b.m0, _t, 0, n);
    enc.set_function(_fn_act);
    enc.set_buffer(0, _t);
    enc.set_constant(1, (unsigned)((std::size_t)n * F));
    enc.set_constant(2, 0);
    enc.dispatch({(unsigned)((std::size_t)n * F), 1, 1}, {256, 1, 1});
    op.proj(enc, _t, 0, b.m2, _o, 0, n);
    residual(enc);
    enc.end();
    _flops.flush(_stream);
    (void)_stream.commit();
  }
  {
    ComputeEncoder enc = _stream.begin_compute();
    ln(enc, nullptr, nullptr, 1e-5f);
    op.proj(enc, _y, 0, _g_out, _feat, 0, n);
    enc.end();
  }
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, "triposplat: the Gaussian decoder failed: " + ge);
  }
  feats->resize((std::size_t)n * Co);
  const auto* fp = (const std::uint16_t*)_feat.contents();
  for (std::size_t i = 0; i < feats->size(); ++i) {
    (*feats)[i] = relayvsr::from_f16(fp[i]);
  }
  return true;
}

void
MetalTripoSplatDecoder::systematic(const float* probs, int count, float u,
                                   int* counts)
{
  float p[8];
  float s = 0.0f;
  for (int c = 0; c < 8; ++c) {
    p[c] = std::max(probs[c], 0.0f);
    s += p[c];
  }
  const float div = std::max(s, 1.0f);
  for (int c = 0; c < 8; ++c) { p[c] /= div; }
  // torch's CPU cumsum accumulates a float row in double; clamp(max =
  // 1 - 1e-12) is clamp(max = 1) in float.
  float cdf[8];
  double acc = 0.0;
  for (int c = 0; c < 8; ++c) {
    acc += (double)p[c];
    cdf[c] = std::min((float)acc, 1.0f);
  }
  for (int c = 0; c < 8; ++c) { counts[c] = 0; }
  const float u0 = u / (float)count;
  for (int k = 0; k < count; ++k) {
    float us = u0 + (float)k / (float)count;
    us = std::min(us, 1.0f);
    int idx = 0;
    while (idx < 8 && cdf[idx] < us) { ++idx; }
    counts[std::min(idx, 7)] += 1;
  }
}

bool
MetalTripoSplatDecoder::sample_points(int n, const Uniform& uniform,
                                      std::vector<float>* points,
                                      std::string* err,
                                      const LevelProbs& probs_fn)
{
  if (n <= 0) { return fail_(err, "triposplat: no points to place"); }
  std::vector<std::int32_t> cells = {0, 0, 0};
  std::vector<int> counts = {n};
  std::vector<float> parents, probs, logits;
  for (int lv = 1; lv <= _cfg.levels; ++lv) {
    const int res_p = 1 << (lv - 1), res = 1 << lv;
    const std::size_t L = counts.size();
    parents.resize(L * 3);
    for (std::size_t i = 0; i < L * 3; ++i) {
      parents[i] = ((float)cells[i] + 0.5f) / (float)res_p;
    }
    if (probs_fn) {
      if (!probs_fn(parents, res, &probs, err)) { return false; }
    } else {
      if (!octree_logits(parents, res, &logits, err)) { return false; }
      probs.resize(L * 8);
      for (std::size_t r = 0; r < L; ++r) {
        const float* lg = logits.data() + r * 8;
        float mx = lg[0];
        for (int c = 1; c < 8; ++c) { mx = std::max(mx, lg[c]); }
        float s = 0.0f;
        for (int c = 0; c < 8; ++c) {
          probs[r * 8 + c] = std::exp(lg[c] - mx);
          s += probs[r * 8 + c];
        }
        for (int c = 0; c < 8; ++c) { probs[r * 8 + c] /= s; }
      }
    }
    std::vector<std::int32_t> nc;
    std::vector<int> ncount;
    nc.reserve(L * 3 * 2);
    for (std::size_t r = 0; r < L; ++r) {
      int ch[8];
      systematic(probs.data() + r * 8, counts[r], uniform(), ch);
      for (int c = 0; c < 8; ++c) {
        if (ch[c] == 0) { continue; }
        nc.push_back(cells[r * 3 + 0] * 2 + (c & 1));
        nc.push_back(cells[r * 3 + 1] * 2 + ((c >> 1) & 1));
        nc.push_back(cells[r * 3 + 2] * 2 + ((c >> 2) & 1));
        ncount.push_back(ch[c]);
      }
    }
    cells = std::move(nc);
    counts = std::move(ncount);
  }
  const int res = 1 << _cfg.levels;
  points->clear();
  points->reserve((std::size_t)n * 3);
  for (std::size_t r = 0; r < counts.size(); ++r) {
    for (int k = 0; k < counts[r]; ++k) {
      for (int a = 0; a < 3; ++a) {
        points->push_back((float)cells[r * 3 + a]);
      }
    }
  }
  for (float& p : *points) { p = (p + uniform()) / (float)res; }
  return true;
}

void
MetalTripoSplatDecoder::assemble(const std::vector<float>& points,
                                 const std::vector<float>& feats,
                                 Gaussians* out) const
{
  const int G = _cfg.per_point, W = G * 15;
  const std::size_t P = points.size() / 3, N = P * (std::size_t)G;
  out->xyz.resize(N * 3);
  out->scale.resize(N * 3);
  out->rot.resize(N * 4);
  out->opacity.resize(N);
  out->dc.resize(N * 3);
  // The biases as torch makes them in f32: inverse softplus of the scale
  // bias, the logit of the opacity's.
  const float sb = _cfg.scaling_bias;
  const float scale_bias = sb + std::log(-std::expm1(-sb));
  const float ob = _cfg.opacity_bias;
  const float opacity_bias = std::log(ob / (1.0f - ob));
  const float k2 = _cfg.kernel * _cfg.kernel;
  const int r_xyz = 0, r_dc = 3 * G, r_sc = 6 * G, r_rot = 9 * G,
            r_op = 13 * G, r_off = 14 * G;
  for (std::size_t p = 0; p < P; ++p) {
    const float* f = feats.data() + p * (std::size_t)W;
    for (int g = 0; g < G; ++g) {
      const std::size_t i = p * (std::size_t)G + (std::size_t)g;
      const float os = softplus_(f[r_off + g] + _base_offset);
      for (int a = 0; a < 3; ++a) {
        const float off = std::tanh(f[r_xyz + 3 * g + a] +
                                    _perturb[(std::size_t)(3 * g + a)]) *
                          0.5f * _cfg.perturb_size * os;
        out->xyz[i * 3 + a] = off + points[p * 3 + a] - 0.5f;
        out->dc[i * 3 + a] = f[r_dc + 3 * g + a];
        const float s = softplus_(f[r_sc + 3 * g + a] + scale_bias);
        out->scale[i * 3 + a] = std::sqrt(s * s + k2);
      }
      for (int a = 0; a < 4; ++a) {
        out->rot[i * 4 + a] = f[r_rot + 4 * g + a] * _cfg.rot_lr +
                              (a == 0 ? 1.0f : 0.0f);
      }
      const float o = f[r_op + g] + opacity_bias;
      out->opacity[i] = 1.0f / (1.0f + std::exp(-o));
    }
  }
}

void
MetalTripoSplatDecoder::release_scratch()
{
  _h = SharedBuffer{};
  _y = SharedBuffer{};
  _qkv = SharedBuffer{};
  _q = SharedBuffer{};
  _k = SharedBuffer{};
  _a = SharedBuffer{};
  _o = SharedBuffer{};
  _t = SharedBuffer{};
  _pe = SharedBuffer{};
  _lout = SharedBuffer{};
  _feat = SharedBuffer{};
  _cap = 0;
}

std::uint64_t
MetalTripoSplatDecoder::held_bytes() const
{
  std::uint64_t s = 0;
  auto cross = [&](const Cross& c) {
    s += c.q.bytes() + c.o.bytes() + c.kv_w.byte_size() + c.kv_b.byte_size() +
         c.qg.byte_size() + c.kg.byte_size();
  };
  for (const OBlock& b : _ob) {
    cross(b.ca);
    s += b.m0.bytes() + b.m2.bytes();
  }
  for (const GBlock& b : _gb) {
    cross(b.ca);
    s += b.qkv.bytes() + b.so.bytes() + b.m0.bytes() + b.m2.bytes() +
         b.sqg.byte_size() + b.skg.byte_size() + b.n2w.byte_size() +
         b.n2b.byte_size();
  }
  for (const SharedBuffer* p : {&_o_in_w, &_o_in_b, &_o_out_w, &_o_out_b,
                                &_omod, &_g_in_w, &_g_in_b}) {
    s += p->byte_size();
  }
  return s + _o_input.bytes() + _g_input.bytes() + _g_out.bytes();
}

std::uint64_t
MetalTripoSplatDecoder::weight_bytes(const Config& c)
{
  using U = std::uint64_t;
  const int Di = c.dim, Fi = c.ffn, tier = c.i8_tier;
  const U D = (U)Di, H = (U)c.heads;
  const U cross = 2 * relayvsr::proj_bytes(Di, Di, tier) + 2 * 2 * D +
                  (2 * D * (U)c.lat_ch + 2 * D) * 2 + 2 * H * 64 * 4;
  const U mlp = relayvsr::proj_bytes(Fi, Di, tier) +
                relayvsr::proj_bytes(Di, Fi, tier) + 2 * ((U)Fi + D);
  const U oblk = cross + mlp;
  const U gblk = cross + mlp + relayvsr::proj_bytes(3 * Di, Di, tier) +
                 relayvsr::proj_bytes(Di, Di, tier) + 2 * (3 * D + D) +
                 2 * H * 64 * 4 + 2 * D * 4;
  const U Co = (U)c.per_point * 15;
  return (U)c.octree_blocks * oblk + (U)c.gs_blocks * gblk +
         2 * (relayvsr::proj_bytes(Di, Di, tier) + 2 * D) +
         relayvsr::proj_bytes((int)Co, Di, tier) + 2 * Co +
         2 * (4 * D * 4) + (8 * D + 8) * 4 + 6 * D * 4;
}

std::uint64_t
MetalTripoSplatDecoder::scratch_bytes(const Config& c, int points,
                                      int tokens)
{
  using U = std::uint64_t;
  const U D = (U)c.dim, N = (U)std::max(points, tokens);
  const U Co = (U)c.per_point * 15;
  U b = N * (D * 2 * 9 + (U)c.ffn * 2 + 8 * 4 + Co * 2) +
        (U)tokens * (U)c.lat_ch * 2;
  // The host's points and features (f32), and the Gaussians assembled
  // from them (14 floats each).
  b += (U)points * (3 * 4 + Co * 4) + (U)points * (U)c.per_point * 14 * 4;
  if (c.i8_tier >= 0) {
    const int Di = c.dim, Fi = c.ffn;
    b += relayvsr::Ops::i8_scratch_bytes(
        c.i8_tier, c.autotune, (int)N,
        {{3 * Di, Di}, {Di, Di}, {Fi, Di}, {Di, Fi}, {(int)Co, Di}});
  }
  return b;
}

}  // namespace genai
}  // namespace vpipe
