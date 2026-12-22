#define ACCELERATE_NEW_LAPACK
#include "generative-models/trellis2/metal-trellis2-dit.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;
namespace fs = std::filesystem;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

FlexData
get_(const FlexData& o, std::string_view k)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return FlexData(); }
  return o.as_object().at(k);
}

float
bf_(float v)
{
  return relayvsr::round_elt(v, true);
}

// y = W x + b, W [n, k] row-major, in f32 (the reference's f32 linears).
void
linear_(const std::vector<float>& W, const std::vector<float>& b,
        const float* x, int k, int n, float* y)
{
  std::memcpy(y, b.data(), (std::size_t)n * 4);
  cblas_sgemv(CblasRowMajor, CblasNoTrans, n, k, 1.0f, W.data(), k, x, 1,
              1.0f, y, 1);
}

}  // namespace

bool
MetalTrellis2Dit::config_from_file(const std::string& file, Config* out,
                                   std::string* err)
{
  const fs::path j = fs::path(file).replace_extension(".json");
  std::ifstream f(j);
  if (!f) {
    return fail_(err, fmt("trellis2: no {} beside {}", j.string(), file)());
  }
  std::stringstream ss;
  ss << f.rdbuf();
  const FlexData d = FlexData::from_json(ss.str());
  const std::string name(get_(d, "name").as_string(""));
  const FlexData a = get_(d, "args");
  if (name != "SparseStructureFlowModel" && name != "SLatFlowModel" &&
      name != "ElasticSLatFlowModel") {
    return fail_(err, fmt("trellis2: {} is a '{}', not a flow model",
                          j.string(), name)());
  }
  Config c;
  c.res = (int)get_(a, "resolution").as_int(0);
  c.in_ch = (int)get_(a, "in_channels").as_int(0);
  c.out_ch = (int)get_(a, "out_channels").as_int(0);
  c.dim = (int)get_(a, "model_channels").as_int(0);
  c.cond = (int)get_(a, "cond_channels").as_int(0);
  c.blocks = (int)get_(a, "num_blocks").as_int(0);
  c.heads = (int)get_(a, "num_heads").as_int(0);
  c.ffn = (int)(c.dim * get_(a, "mlp_ratio").as_real(4.0));
  // Pixal3D: "proj" adds a per-block projection of each token's own
  // feature (proj_in_channels wide; the condition's width when unsaid).
  const std::string mode(get_(a, "image_attn_mode").as_string("cross"));
  if (mode == "proj") {
    c.proj_in = (int)get_(a, "proj_in_channels").as_int(c.cond);
  } else if (mode != "cross") {
    return fail_(err, fmt("trellis2: {} takes image_attn_mode '{}', which "
                          "this port does not run (cross, proj)",
                          j.string(), mode)());
  }
  const bool ok = c.dim == 1536 && c.heads == 12 && c.cond == 1024 &&
                  c.in_ch > 0 && c.in_ch <= 64 && c.out_ch > 0 &&
                  c.out_ch <= 32 && c.blocks > 0 && c.proj_in >= 0 &&
                  c.proj_in % 8 == 0 &&
                  get_(a, "pe_mode").as_string("") == "rope" &&
                  get_(a, "share_mod").as_bool(false) &&
                  get_(a, "qk_rms_norm").as_bool(false) &&
                  get_(a, "qk_rms_norm_cross").as_bool(false);
  if (!ok) {
    return fail_(err, fmt("trellis2: {} is a flow model this port does not "
                          "run (it takes 1536 wide, 12 heads, rope, a "
                          "shared modulation and q / k norms)",
                          j.string())());
  }
  *out = c;
  return true;
}

MetalTrellis2Dit::~MetalTrellis2Dit() = default;

std::unique_ptr<MetalTrellis2Dit>
MetalTrellis2Dit::load(std::shared_ptr<WeightSet> ws,
                       metal_compute::MetalCompute* mc, const Config& cfg,
                       std::string* err)
{
  std::unique_ptr<MetalTrellis2Dit> m(new MetalTrellis2Dit());
  m->_cfg = cfg;
  m->_ws = ws;
  m->_mc = mc;
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/true, err)) { return nullptr; }
  // The int8 tier settled before the first projection loads: a tier that
  // holds the layout converts each as it loads.
  if (cfg.i8_tier >= 0 && !m->_ops->set_i8(cfg.i8_tier, cfg.autotune)) {
    m->_cfg.i8_tier = -1;
  }
  if (!m->_ops->matrix_cores()) { m->_cfg.sage = 0; }
  m->_lib = mc->load_library("trellis2_bf16");
  const std::pair<metal_compute::ComputeFunction*, const char*> fns[] = {
      {&m->_fn_ln, "t2_ln"},      {&m->_fn_res, "t2_residual"},
      {&m->_fn_act, "t2_act"},    {&m->_fn_in, "t2_linear_in"},
      {&m->_fn_out, "t2_ln_linear_out"}, {&m->_fn_qk, "t2_qk_norm"},
      {&m->_fn_copy, "t2_copy_cols"}, {&m->_fn_add, "t2_add"}};
  for (const auto& [fn, name] : fns) {
    *fn = m->_lib.function(name);
    if (!fn->valid()) {
      fail_(err, fmt("trellis2: kernel '{}' did not load", name)());
      return nullptr;
    }
  }
  WeightSet& w = *ws;
  bool ok = true;
  const std::string key = "trellis2-dit/";
  auto elt = [&](const std::string& n) {
    SharedBuffer b = relayvsr::tensor_elt(w, mc, n, true, key);
    if (b.empty()) {
      ok = false;
      fail_(err, fmt("trellis2: tensor '{}' missing", n)());
    }
    return b;
  };
  auto f32 = [&](const std::string& n, std::vector<float>* v) {
    if (!relayvsr::read_f32(w, mc, n, v)) {
      ok = false;
      fail_(err, fmt("trellis2: tensor '{}' missing", n)());
    }
  };
  f32("t_embedder.mlp.0.weight", &m->_te0_w);
  f32("t_embedder.mlp.0.bias", &m->_te0_b);
  f32("t_embedder.mlp.2.weight", &m->_te2_w);
  f32("t_embedder.mlp.2.bias", &m->_te2_b);
  f32("adaLN_modulation.1.weight", &m->_ada_w);
  f32("adaLN_modulation.1.bias", &m->_ada_b);
  std::vector<float> v;
  f32("input_layer.weight", &v);
  m->_in_w = relayvsr::upload_f32(mc, v);
  f32("input_layer.bias", &v);
  m->_in_b = relayvsr::upload_f32(mc, v);
  f32("out_layer.weight", &v);
  m->_out_w = relayvsr::upload_f32(mc, v);
  f32("out_layer.bias", &v);
  m->_out_b = relayvsr::upload_f32(mc, v);
  {
    // RotaryPositionEmbedder's 21 frequencies, as torch makes them.
    std::vector<float> fr(21);
    for (int i = 0; i < 21; ++i) {
      fr[(std::size_t)i] = 1.0f / std::pow(10000.0f, (float)i / 21.0f);
    }
    m->_freq = relayvsr::upload_f32(mc, fr);
  }
  m->_b.resize((std::size_t)cfg.blocks);
  for (int i = 0; i < cfg.blocks && ok; ++i) {
    const std::string p = fmt("blocks.{}.", i)();
    Block& b = m->_b[(std::size_t)i];
    const int D = cfg.dim, F = cfg.ffn;
    auto proj = [&](const std::string& n, int N, int K) {
      relayvsr::Proj pr = m->_ops->load_proj(w, p + n + ".weight",
                                             p + n + ".bias", N, K, key,
                                             true, nullptr, true, err);
      if (!pr.valid()) {
        ok = false;
        if (err != nullptr && err->empty()) {
          *err = fmt("trellis2: tensor '{}{}.weight' missing", p, n)();
        }
      }
      return pr;
    };
    // Pixal3D's cross attention sits inside its ProjectAttention.
    const std::string ca = cfg.proj_in > 0 ? "cross_attn.cross_attn_block."
                                           : "cross_attn.";
    auto gamma = [&](const std::string& n) {
      f32(p + n, &v);
      return relayvsr::upload_f32(mc, v);
    };
    b.qkv = proj("self_attn.to_qkv", 3 * D, D);
    b.so = proj("self_attn.to_out", D, D);
    b.q = proj(ca + "to_q", D, D);
    b.kv_w = elt(p + ca + "to_kv.weight");
    b.kv_b = elt(p + ca + "to_kv.bias");
    b.co = proj(ca + "to_out", D, D);
    b.m0 = proj("mlp.mlp.0", F, D);
    b.m2 = proj("mlp.mlp.2", D, F);
    if (cfg.proj_in > 0) {
      b.pl = proj("cross_attn.proj_linear", D, cfg.proj_in);
      b.pl_b = elt(p + "cross_attn.proj_linear.bias");
    }
    b.sq_g = gamma("self_attn.q_rms_norm.gamma");
    b.sk_g = gamma("self_attn.k_rms_norm.gamma");
    b.cq_g = gamma(ca + "q_rms_norm.gamma");
    b.ck_g = gamma(ca + "k_rms_norm.gamma");
    f32(p + "norm2.weight", &v);
    b.n2_w = relayvsr::upload_f32(mc, v);
    f32(p + "norm2.bias", &v);
    b.n2_b = relayvsr::upload_f32(mc, v);
    f32(p + "modulation", &b.mod);
    // The zero condition's key (the bias, normed per head as the kernel
    // would) and value (the bias), one row each.
    std::vector<float> kb, g;
    f32(p + ca + "to_kv.bias", &kb);
    f32(p + ca + "k_rms_norm.gamma", &g);
    if (!ok) { break; }
    // The bias as the blocks hold it (bf16; an F32 checkpoint's rounded).
    for (float& z : kb) { z = bf_(z); }
    std::vector<float> nk((std::size_t)D), nv((std::size_t)D);
    for (int h = 0; h < cfg.heads; ++h) {
      double ss = 0;
      for (int e = 0; e < 128; ++e) {
        const float x = kb[(std::size_t)(h * 128 + e)];
        ss += (double)x * x;
      }
      const float inv = 1.0f / std::max((float)std::sqrt(ss), 1e-12f);
      for (int e = 0; e < 128; ++e) {
        const std::size_t at = (std::size_t)(h * 128 + e);
        nk[at] = kb[at] * inv * g[at] * std::sqrt(128.0f);
      }
    }
    for (int e = 0; e < D; ++e) {
      nv[(std::size_t)e] = kb[(std::size_t)(D + e)];
    }
    b.nk = relayvsr::upload_elt(mc, nk, true);
    b.nv = relayvsr::upload_elt(mc, nv, true);
  }
  if (!ok) { return nullptr; }
  m->_mods = mc->make_shared_buffer((std::size_t)cfg.blocks * 6 * cfg.dim * 4);
  m->_stream = mc->make_command_stream();
  return m;
}

bool
MetalTrellis2Dit::set_cond(const std::vector<float>& cond, int tokens,
                           std::string* err)
{
  const int D = _cfg.dim, Cc = _cfg.cond;
  if ((int)cond.size() != tokens * Cc) {
    return fail_(err, "trellis2: the condition is not [tokens, 1024]");
  }
  release_cond();
  SharedBuffer c = relayvsr::upload_elt(_mc, cond, true);
  SharedBuffer kv = _mc->make_shared_buffer((std::size_t)tokens * 2 * D * 2);
  const relayvsr::Ops& op = *_ops;
  for (int i = 0; i < _cfg.blocks; ++i) {
    Block& b = _b[(std::size_t)i];
    b.ck = _mc->make_shared_buffer((std::size_t)tokens * D * 2);
    b.cv = _mc->make_shared_buffer((std::size_t)tokens * D * 2);
    ComputeEncoder enc = _stream.begin_compute();
    op.gemm(enc, c, 0, b.kv_w, &b.kv_b, kv, 0, tokens, 2 * D, Cc);
    enc.set_function(_fn_qk);
    enc.set_buffer(0, kv); enc.set_buffer(1, b.ck);
    enc.set_buffer(2, b.ck_g); enc.set_buffer(3, kv);
    enc.set_buffer(4, _freq);
    enc.set_constant(5, 2 * D); enc.set_constant(6, D);
    enc.set_constant(7, 0);
    enc.dispatch({32, (unsigned)tokens, (unsigned)_cfg.heads}, {32, 1, 1});
    enc.set_function(_fn_copy);
    enc.set_buffer(0, kv); enc.set_buffer(1, b.cv);
    enc.set_constant(2, 2 * D); enc.set_constant(3, D);
    enc.set_constant(4, D); enc.set_constant(5, tokens);
    enc.dispatch({(unsigned)D, (unsigned)tokens, 1}, {64, 1, 1});
    enc.end();
    _flops.gemm(tokens, 2 * D, Cc);
    _flops.flush(_stream);
    std::string ge;
    // One block at a time: the kv scratch is reused.
    if (!_stream.commit().wait_ok(&ge)) {
      return fail_(err, "trellis2: the condition's keys failed: " + ge);
    }
  }
  _cond_tokens = tokens;
  return true;
}

void
MetalTrellis2Dit::release_cond()
{
  for (Block& b : _b) {
    b.ck = SharedBuffer{};
    b.cv = SharedBuffer{};
  }
  _cond_tokens = 0;
  _proj = SharedBuffer{};
  _proj_tokens = 0;
}

bool
MetalTrellis2Dit::set_proj(const std::vector<float>& feats, int tokens,
                           std::string* err)
{
  if (_cfg.proj_in <= 0) {
    return fail_(err, "trellis2: this model takes no projected features");
  }
  if ((std::size_t)tokens * _cfg.proj_in != feats.size()) {
    return fail_(err, "trellis2: the projected features are not "
                      "[tokens, proj_in]");
  }
  _proj = SharedBuffer{};
  // manual_cast to the blocks' dtype, as the reference casts them.
  _proj = relayvsr::upload_elt(_mc, feats, true);
  _proj_tokens = tokens;
  return true;
}

void
MetalTrellis2Dit::ensure_scratch_(int n)
{
  if (n <= _cap) { return; }
  const std::size_t D = (std::size_t)_cfg.dim, N = (std::size_t)n;
  auto mk = [&](std::size_t bytes) { return _mc->make_shared_buffer(bytes); };
  _h = mk(N * D * 2);
  _y = mk(N * D * 2);
  _qkv = mk(N * 3 * D * 2);
  _q = mk(N * D * 2);
  _k = mk(N * D * 2);
  _v = mk(N * D * 2);
  _a = mk(N * D * 2);
  _o = mk(N * D * 2);
  _t = mk(N * (std::size_t)_cfg.ffn * 2);
  _xin = mk(N * (std::size_t)_cfg.in_ch * 4);
  _coords = mk(N * 3 * 4);
  _vout = mk(N * (std::size_t)_cfg.out_ch * 4);
  if (_cfg.proj_in > 0) { _p = mk(N * D * 2); }
  _cap = n;
}

bool
MetalTrellis2Dit::reserve_accel_(int n, std::string* err)
{
  // With no encoder open: the accurate tier's split-K tuning of the shapes
  // it met, then the int8 context's and Sage's scratch at this forward's
  // largest shapes, made once -- grown under one command buffer, every
  // smaller copy would be held until it completes.
  _ops->tune_pending();
  const int tier = _ops->i8_tier();
  if (tier >= 0) {
    // The activation at the deepest projection (the MLP's second, F
    // deep); a per-call weight only on the accurate tier, at the widest.
    const int F = _cfg.ffn, D = _cfg.dim;
    const bool per_call = tier == 0;
    if (!_ops->reserve_i8(n, F, per_call ? F : 0, per_call ? D : 0)) {
      return fail_(err, "trellis2: the int8 context's scratch did not "
                        "allocate");
    }
  }
  if (_cfg.sage > 0) {
    (void)_ops->reserve_cross_int8(_cfg.heads, n,
                                   std::max(n, _cond_tokens), _cfg.sage);
  }
  return true;
}

bool
MetalTrellis2Dit::forward(const std::vector<float>& x,
                          const std::vector<std::int32_t>& xyz, double t,
                          bool neg, std::vector<float>* vout,
                          std::string* err)
{
  const int n = (int)(xyz.size() / 3);
  const int D = _cfg.dim, H = _cfg.heads, F = _cfg.ffn;
  if ((int)x.size() != n * _cfg.in_ch) {
    return fail_(err, "trellis2: the input is not [tokens, in_channels]");
  }
  if (!neg && _cond_tokens == 0) {
    return fail_(err, "trellis2: a forward before set_cond");
  }
  if (_cfg.proj_in > 0 && !neg && _proj_tokens != n) {
    return fail_(err, "trellis2: a forward on tokens without their "
                      "projected features (set_proj)");
  }
  ensure_scratch_(n);
  if (!reserve_accel_(n, err)) { return false; }
  std::memcpy(_xin.contents(), x.data(), x.size() * 4);
  std::memcpy(_coords.contents(), xyz.data(), xyz.size() * 4);
  // The time embedding and the shared modulation, f32, then each block's
  // own vector added in bf16 (the reference's (modulation + mod).type()).
  {
    std::vector<float> e(256), h1((std::size_t)D), h2((std::size_t)D),
        mod((std::size_t)6 * D);
    for (int i = 0; i < 128; ++i) {
      const float fr = std::exp(-std::log(10000.0f) * (float)i / 128.0f);
      const float a = (float)(t * 1000.0) * fr;
      e[(std::size_t)i] = std::cos(a);
      e[(std::size_t)(128 + i)] = std::sin(a);
    }
    linear_(_te0_w, _te0_b, e.data(), 256, D, h1.data());
    for (auto& z : h1) { z = z / (1.0f + std::exp(-z)); }
    linear_(_te2_w, _te2_b, h1.data(), D, D, h2.data());
    for (auto& z : h2) { z = z / (1.0f + std::exp(-z)); }
    linear_(_ada_w, _ada_b, h2.data(), D, 6 * D, mod.data());
    auto* mp = (float*)_mods.contents();
    for (int i = 0; i < _cfg.blocks; ++i) {
      const auto& bm = _b[(std::size_t)i].mod;
      for (int k = 0; k < 6 * D; ++k) {
        // The parameter is f32 (an F32 checkpoint's own value), the
        // embedding bf16: an f32 sum, rounded.
        mp[(std::size_t)i * 6 * D + k] = bf_(bm[(std::size_t)k] +
                                             bf_(mod[(std::size_t)k]));
      }
    }
  }
  const relayvsr::Ops& op = *_ops;
  const std::size_t ND = (std::size_t)n * D;
  auto ln = [&](ComputeEncoder& enc, std::size_t moff, const SharedBuffer* w,
                const SharedBuffer* b) {
    enc.set_function(_fn_ln);
    enc.set_buffer(0, _h);
    if (w != nullptr) {
      enc.set_buffer(1, *w);
      enc.set_buffer(2, *b);
    } else {
      // scale at chunk 1 / 4, shift at chunk 0 / 3
      enc.set_buffer(1, _mods, (moff + (std::size_t)D) * 4);
      enc.set_buffer(2, _mods, moff * 4);
    }
    enc.set_buffer(3, _y);
    enc.set_constant(4, D);
    enc.set_constant(5, 1e-6f);
    enc.set_constant(6, w != nullptr ? 1 : 2);
    enc.set_constant(7, 0);
    enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
  };
  auto residual = [&](ComputeEncoder& enc, const SharedBuffer& sub,
                      std::size_t goff, bool gated) {
    enc.set_function(_fn_res);
    enc.set_buffer(0, _h);
    enc.set_buffer(1, _mods, goff * 4);
    enc.set_buffer(2, sub);
    enc.set_constant(3, D);
    enc.set_constant(4, (unsigned)ND);
    enc.set_constant(5, gated ? 1 : 0);
    enc.dispatch({(unsigned)ND, 1, 1}, {256, 1, 1});
  };
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_in);
    enc.set_buffer(0, _xin); enc.set_buffer(1, _in_w);
    enc.set_buffer(2, _in_b); enc.set_buffer(3, _h);
    enc.set_constant(4, _cfg.in_ch); enc.set_constant(5, D);
    enc.set_constant(6, n);
    enc.dispatch({(unsigned)D, (unsigned)n, 1}, {64, 1, 1});
    _flops.gemm(n, D, _cfg.in_ch);
    enc.end();
  }
  for (int i = 0; i < _cfg.blocks; ++i) {
    const Block& b = _b[(std::size_t)i];
    const std::size_t mo = (std::size_t)i * 6 * D;
    ComputeEncoder enc = _stream.begin_compute();
    // Self-attention.
    ln(enc, mo, nullptr, nullptr);
    op.proj(enc, _y, 0, b.qkv, _qkv, 0, n);
    for (int w = 0; w < 2; ++w) {
      enc.set_function(_fn_qk);
      enc.set_buffer(0, _qkv, (std::size_t)w * D * 2);
      enc.set_buffer(1, w == 0 ? _q : _k);
      enc.set_buffer(2, w == 0 ? b.sq_g : b.sk_g);
      enc.set_buffer(3, _coords);
      enc.set_buffer(4, _freq);
      enc.set_constant(5, 3 * D); enc.set_constant(6, D);
      enc.set_constant(7, 1);
      enc.dispatch({32, (unsigned)n, (unsigned)H}, {32, 1, 1});
    }
    enc.set_function(_fn_copy);
    enc.set_buffer(0, _qkv); enc.set_buffer(1, _v);
    enc.set_constant(2, 3 * D); enc.set_constant(3, 2 * D);
    enc.set_constant(4, D); enc.set_constant(5, n);
    enc.dispatch({(unsigned)D, (unsigned)n, 1}, {64, 1, 1});
    op.cross_attention(enc, _q, n, _k, _v, n, _a, H, _cfg.sage);
    op.proj(enc, _a, 0, b.so, _o, 0, n);
    residual(enc, _o, mo + 2 * (std::size_t)D, true);
    // Cross-attention.
    ln(enc, 0, &b.n2_w, &b.n2_b);
    op.proj(enc, _y, 0, b.q, _q, 0, n);
    enc.set_function(_fn_qk);
    enc.set_buffer(0, _q); enc.set_buffer(1, _q);
    enc.set_buffer(2, b.cq_g); enc.set_buffer(3, _coords);
    enc.set_buffer(4, _freq);
    enc.set_constant(5, D); enc.set_constant(6, D);
    enc.set_constant(7, 0);
    enc.dispatch({32, (unsigned)n, (unsigned)H}, {32, 1, 1});
    const int kn = neg ? 1 : _cond_tokens;
    // The zero condition's one key: the attention IS its value, exactly,
    // in the element type -- nothing for the int8 to quantize.
    op.cross_attention(enc, _q, n, neg ? b.nk : b.ck, neg ? b.nv : b.cv, kn,
                       _a, H, neg ? 0 : _cfg.sage);
    op.proj(enc, _a, 0, b.co, _o, 0, n);
    if (_cfg.proj_in > 0) {
      // Pixal3D: + proj_linear(the token's feature); the zero condition's
      // is the bias alone. One rounding of the sum, then the residual.
      if (!neg) { op.proj(enc, _proj, 0, b.pl, _p, 0, n); }
      enc.set_function(_fn_add);
      enc.set_buffer(0, _o);
      enc.set_buffer(1, neg ? b.pl_b : _p);
      enc.set_constant(2, D);
      enc.set_constant(3, (unsigned)ND);
      enc.set_constant(4, neg ? 1 : 0);
      enc.dispatch({(unsigned)ND, 1, 1}, {256, 1, 1});
      if (!neg) { _flops.gemm(n, D, _cfg.proj_in); }
    }
    residual(enc, _o, 0, false);
    // The MLP.
    ln(enc, mo + 3 * (std::size_t)D, nullptr, nullptr);
    op.proj(enc, _y, 0, b.m0, _t, 0, n);
    enc.set_function(_fn_act);
    enc.set_buffer(0, _t);
    enc.set_constant(1, (unsigned)((std::size_t)n * F));
    enc.set_constant(2, 0);
    enc.dispatch({(unsigned)((std::size_t)n * F), 1, 1}, {256, 1, 1});
    op.proj(enc, _t, 0, b.m2, _o, 0, n);
    residual(enc, _o, mo + 5 * (std::size_t)D, true);
    enc.end();
    _flops.gemm(n, 3 * D, D);
    _flops.gemm(n, D, D);
    _flops.gemm(n, D, D);
    _flops.gemm(n, D, D);
    _flops.gemm(n, F, D);
    _flops.gemm(n, D, F);
    _flops.attention(H, (long long)n * n, 128);
    _flops.attention(H, (long long)n * kn, 128);
    _flops.flush(_stream);
    (void)_stream.commit();
  }
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_out);
    enc.set_buffer(0, _h); enc.set_buffer(1, _out_w);
    enc.set_buffer(2, _out_b); enc.set_buffer(3, _vout);
    enc.set_constant(4, D); enc.set_constant(5, _cfg.out_ch);
    enc.set_constant(6, n);
    enc.dispatch({(unsigned)n * 32u, 1, 1}, {256, 1, 1});
    _flops.gemm(n, _cfg.out_ch, D);
    enc.end();
  }
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, "trellis2: a forward failed: " + ge);
  }
  const auto* vp = (const float*)_vout.contents();
  vout->assign(vp, vp + (std::size_t)n * _cfg.out_ch);
  return true;
}

std::uint64_t
MetalTrellis2Dit::held_bytes() const
{
  std::uint64_t s = 0;
  for (const Block& b : _b) {
    for (const relayvsr::Proj* p : {&b.qkv, &b.so, &b.q, &b.co, &b.m0,
                                    &b.m2, &b.pl}) {
      s += p->bytes();
    }
    for (const SharedBuffer* p :
         {&b.kv_w, &b.kv_b, &b.sq_g, &b.sk_g, &b.cq_g, &b.ck_g, &b.n2_w,
          &b.n2_b, &b.nk, &b.nv, &b.ck, &b.cv, &b.pl_b}) {
      s += p->byte_size();
    }
  }
  s += _in_w.byte_size() + _in_b.byte_size() + _out_w.byte_size() +
       _out_b.byte_size() + _mods.byte_size() + _freq.byte_size() +
       _proj.byte_size();
  return s;
}

std::uint64_t
MetalTrellis2Dit::weight_bytes(const Config& c)
{
  using U = std::uint64_t;
  const int Di = c.dim, Fi = c.ffn;
  const U D = (U)Di, F = (U)Fi;
  // The projections as the tier holds them (relayvsr::proj_bytes), each
  // bias bf16.
  const int tier = c.i8_tier;
  const U proj = relayvsr::proj_bytes(3 * Di, Di, tier) +
                 3 * relayvsr::proj_bytes(Di, Di, tier) +
                 relayvsr::proj_bytes(Fi, Di, tier) +
                 relayvsr::proj_bytes(Di, Fi, tier) +
                 2 * (3 * D + 3 * D + F + D);
  // The condition's key / value projection (bf16), the four norms' gammas
  // (f32 [H, 128]), norm2 (f32), the zero condition's key and value;
  // Pixal3D's proj_linear as the tier holds it and its bias again (bf16,
  // the zero condition's).
  U rest = 2 * (2 * D * (U)c.cond + 2 * D) + 4 * D * 4 + 2 * D * 4 +
           2 * D * 2;
  if (c.proj_in > 0) {
    rest += relayvsr::proj_bytes(Di, c.proj_in, tier) + 2 * D + 2 * D;
  }
  return (U)c.blocks * (proj + rest) + (U)c.blocks * 6 * D * 4 +
         D * ((U)c.in_ch + (U)c.out_ch + 1) * 4 + (U)c.out_ch * 4 + 21 * 4;
}

std::uint64_t
MetalTrellis2Dit::scratch_bytes(const Config& c, std::uint64_t tokens,
                                std::uint64_t cond_tokens)
{
  using U = std::uint64_t;
  const U D = (U)c.dim;
  U b = tokens * (D * 2 * 10 + (U)c.ffn * 2 +
                  ((U)c.in_ch + (U)c.out_ch + 3) * 4);
  if (c.proj_in > 0) {
    // proj_linear's output, and the projected features set_proj holds.
    b += tokens * (D * 2 + (U)c.proj_in * 2);
  }
  const int M = (int)tokens;
  if (c.i8_tier >= 0) {
    const int Di = c.dim, Fi = c.ffn;
    b += relayvsr::Ops::i8_scratch_bytes(
        c.i8_tier, c.autotune, M,
        {{3 * Di, Di}, {Di, Di}, {Di, Di}, {Di, Di}, {Fi, Di}, {Di, Fi},
         {Di, std::max(c.proj_in, 1)}});
  }
  if (c.sage > 0) {
    b += relayvsr::Ops::cross_int8_bytes(
        c.heads, M, (int)std::max<U>(tokens, cond_tokens), c.sage);
  }
  return b;
}

std::uint64_t
MetalTrellis2Dit::cond_bytes(const Config& c, std::uint64_t cond_tokens)
{
  const std::uint64_t D = (std::uint64_t)c.dim;
  return (std::uint64_t)c.blocks * cond_tokens * D * 2 * 2 +
         cond_tokens * (D * 2 * 2 + (std::uint64_t)c.cond * 2);
}

}  // namespace genai
}  // namespace vpipe
