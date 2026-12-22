#include "generative-models/trellis2/metal-dinov3.h"

#include "apple-silicon/metal-compute/compute-library.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::FunctionConstants;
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

}  // namespace

bool
MetalDinov3::config_from_dir(const std::string& dir, Config* out,
                             std::string* err)
{
  std::ifstream f(fs::path(dir) / "config.json");
  if (!f) { return fail_(err, fmt("dinov3: no config.json in {}", dir)()); }
  std::stringstream ss;
  ss << f.rdbuf();
  const FlexData d = FlexData::from_json(ss.str());
  Config c;
  c.dim = (int)get_(d, "hidden_size").as_int(0);
  c.layers = (int)get_(d, "num_hidden_layers").as_int(0);
  c.heads = (int)get_(d, "num_attention_heads").as_int(0);
  c.ffn = (int)get_(d, "intermediate_size").as_int(0);
  c.registers = (int)get_(d, "num_register_tokens").as_int(0);
  c.eps = (float)get_(d, "layer_norm_eps").as_real(1e-5);
  c.rope_theta = (float)get_(d, "rope_theta").as_real(100.0);
  const bool ok =
      get_(d, "model_type").as_string("") == "dinov3_vit" &&
      c.heads > 0 && c.dim == c.heads * 64 &&
      get_(d, "patch_size").as_int(0) == 16 &&
      !get_(d, "use_gated_mlp").as_bool(false) &&
      get_(d, "hidden_act").as_string("") == "gelu" &&
      !get_(d, "key_bias").as_bool(false) &&
      get_(d, "query_bias").as_bool(true) &&
      get_(d, "value_bias").as_bool(true);
  if (!ok) {
    return fail_(err, fmt("dinov3: {} is not a DINOv3 ViT this port runs "
                          "(patch 16, heads of 64, a GELU MLP)", dir)());
  }
  *out = c;
  return true;
}

bool
MetalDinov3::config_from_weights(const WeightSet& ws, Config* out,
                                 std::string* err)
{
  const auto& src = ws.src();
  const auto* cls = src.info("embeddings.cls_token");
  const auto* reg = src.info("embeddings.register_tokens");
  const auto* up = src.info("layer.0.mlp.up_proj.weight");
  const auto* pe = src.info("embeddings.patch_embeddings.weight");
  if (cls == nullptr || up == nullptr || pe == nullptr ||
      cls->shape.empty() || up->shape.size() != 2 || pe->shape.size() != 4) {
    return fail_(err, fmt("dinov3: {} holds no DINOv3 ViT (transformers' "
                          "names)", ws.dir())());
  }
  Config c;
  c.dim = (int)cls->shape.back();
  c.heads = c.dim / 64;
  c.ffn = (int)up->shape[0];
  c.registers = reg != nullptr && reg->shape.size() == 3
                    ? (int)reg->shape[1] : 0;
  c.gated = ws.has("layer.0.mlp.gate_proj.weight");
  c.layers = 0;
  while (ws.has(fmt("layer.{}.norm1.weight", c.layers)())) { ++c.layers; }
  const bool ok = c.dim % 64 == 0 && c.layers > 0 && pe->shape[2] == 16 &&
                  pe->shape[3] == 16 && (int)up->shape[1] == c.dim &&
                  !ws.has("layer.0.attention.k_proj.bias") &&
                  ws.has("layer.0.attention.q_proj.bias");
  if (!ok) {
    return fail_(err, fmt("dinov3: {} is not a DINOv3 ViT this port runs "
                          "(patch 16, heads of 64, no key bias)",
                          ws.dir())());
  }
  *out = c;
  return true;
}

MetalDinov3::~MetalDinov3() = default;

std::unique_ptr<MetalDinov3>
MetalDinov3::load(std::shared_ptr<WeightSet> ws,
                  metal_compute::MetalCompute* mc, const Config& cfg,
                  std::string* err)
{
  std::unique_ptr<MetalDinov3> m(new MetalDinov3());
  m->_cfg = cfg;
  m->_ws = ws;
  m->_mc = mc;
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, false, err)) { return nullptr; }
  m->_lib = mc->load_library("trellis2");
  m->_lib_elt = mc->load_library("llm_elementwise");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_TRELLIS2_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  m->_fn_ln = m->_lib.function("t2_ln32");
  m->_fn_res = m->_lib.function("t2_res32");
  m->_fn_rope = m->_lib.function("t2_dino_rope");
  m->_fn_gelu = m->_lib_elt.function("gelu_erf_f16");
  m->_fn_swiglu = m->_lib.function("t2_swiglu");
  m->_fn_ln16 = m->_lib.function("t2_ln");
  for (int i = 0; i < 4; ++i) {
    FunctionConstants fc;
    fc.set_bool(200, (i & 2) != 0).set_bool(201, (i & 1) != 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, false);
    MetalSageAttention::pv8_constants(fc, false);
    m->_fn_attn[i] = m->_lib_attn.function(
        m->_nax ? "attn_steel_nax_h_bd64" : "attn_steel_h_bd64", fc);
    if (!m->_fn_attn[i].valid()) {
      fail_(err, "dinov3: the head-64 attention did not load");
      return nullptr;
    }
  }
  if (!m->_fn_ln.valid() || !m->_fn_res.valid() || !m->_fn_rope.valid() ||
      !m->_fn_gelu.valid() || !m->_fn_swiglu.valid() ||
      !m->_fn_ln16.valid()) {
    fail_(err, "dinov3: a kernel did not load");
    return nullptr;
  }
  WeightSet& w = *ws;
  bool ok = true;
  const std::string key = "dinov3/f16/";
  auto f32v = [&](const std::string& n) {
    std::vector<float> v;
    if (!relayvsr::read_f32(w, mc, n, &v)) {
      ok = false;
      fail_(err, fmt("dinov3: tensor '{}' missing", n)());
    }
    return v;
  };
  auto f32 = [&](const std::string& n) {
    return relayvsr::upload_f32(mc, f32v(n));
  };
  auto elt = [&](const std::string& n) {
    SharedBuffer b = relayvsr::tensor_elt(w, mc, n, false, key);
    if (b.empty()) {
      ok = false;
      fail_(err, fmt("dinov3: tensor '{}' missing", n)());
    }
    return b;
  };
  const int D = cfg.dim;
  // The patch conv as a GEMM over (c, ky, kx) patches.
  m->_patch_w = elt("embeddings.patch_embeddings.weight");
  m->_patch_b = elt("embeddings.patch_embeddings.bias");
  m->_cls = f32v("embeddings.cls_token");
  m->_reg = f32v("embeddings.register_tokens");
  m->_l.resize((std::size_t)cfg.layers);
  for (int i = 0; i < cfg.layers && ok; ++i) {
    const std::string p = fmt("layer.{}.", i)();
    Layer& l = m->_l[(std::size_t)i];
    // q | k | v fused, the key's absent bias zero.
    std::vector<float> wq = f32v(p + "attention.q_proj.weight");
    std::vector<float> wk = f32v(p + "attention.k_proj.weight");
    std::vector<float> wv = f32v(p + "attention.v_proj.weight");
    std::vector<float> bq = f32v(p + "attention.q_proj.bias");
    std::vector<float> bv = f32v(p + "attention.v_proj.bias");
    if (!ok) { break; }
    std::vector<float> wf;
    wf.reserve(wq.size() * 3);
    wf.insert(wf.end(), wq.begin(), wq.end());
    wf.insert(wf.end(), wk.begin(), wk.end());
    wf.insert(wf.end(), wv.begin(), wv.end());
    std::vector<float> bf((std::size_t)3 * D, 0.0f);
    std::copy(bq.begin(), bq.end(), bf.begin());
    std::copy(bv.begin(), bv.end(), bf.begin() + 2 * D);
    l.qkv_w = relayvsr::upload_elt(mc, wf, false);
    l.qkv_b = relayvsr::upload_elt(mc, bf, false);
    l.o_w = elt(p + "attention.o_proj.weight");
    l.o_b = elt(p + "attention.o_proj.bias");
    if (cfg.gated) {
      // gate | up, one GEMM.
      std::vector<float> g = f32v(p + "mlp.gate_proj.weight");
      std::vector<float> u = f32v(p + "mlp.up_proj.weight");
      std::vector<float> gb = f32v(p + "mlp.gate_proj.bias");
      std::vector<float> ub = f32v(p + "mlp.up_proj.bias");
      if (!ok) { break; }
      g.insert(g.end(), u.begin(), u.end());
      gb.insert(gb.end(), ub.begin(), ub.end());
      l.up_w = relayvsr::upload_elt(mc, g, false);
      l.up_b = relayvsr::upload_elt(mc, gb, false);
    } else {
      l.up_w = elt(p + "mlp.up_proj.weight");
      l.up_b = elt(p + "mlp.up_proj.bias");
    }
    l.dn_w = elt(p + "mlp.down_proj.weight");
    l.dn_b = elt(p + "mlp.down_proj.bias");
    l.n1_w = f32(p + "norm1.weight");
    l.n1_b = f32(p + "norm1.bias");
    l.n2_w = f32(p + "norm2.weight");
    l.n2_b = f32(p + "norm2.bias");
    l.ls1 = f32(p + "layer_scale1.lambda1");
    l.ls2 = f32(p + "layer_scale2.lambda1");
  }
  if (ok && cfg.final_norm) {
    m->_norm_w = f32("norm.weight");
    m->_norm_b = f32("norm.bias");
  }
  if (!ok) { return nullptr; }
  m->_stream = mc->make_command_stream();
  return m;
}

bool
MetalDinov3::features(const std::vector<float>& px, int size,
                      std::vector<float>* out, std::string* err)
{
  const int D = _cfg.dim, H = _cfg.heads, F = _cfg.ffn;
  if (size % 16 != 0 || (int)px.size() != 3 * size * size) {
    return fail_(err, "dinov3: the picture is not [3, size, size] in 16s");
  }
  const int g = size / 16, P = g * g, pre = 1 + _cfg.registers;
  const int T = pre + P;
  auto mk = [&](std::size_t b) { return _mc->make_shared_buffer(b); };
  // The patches (c, ky, kx), f16.
  SharedBuffer pat = mk((std::size_t)P * 768 * 2);
  {
    auto* d = (std::uint16_t*)pat.contents();
    for (int py = 0; py < g; ++py) {
      for (int pxi = 0; pxi < g; ++pxi) {
        std::uint16_t* r = d + (std::size_t)(py * g + pxi) * 768;
        for (int c = 0; c < 3; ++c) {
          for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
              r[(c * 16 + y) * 16 + x] = relayvsr::to_f16(
                  px[((std::size_t)c * size + py * 16 + y) * size + pxi * 16 +
                     x]);
            }
          }
        }
      }
    }
  }
  SharedBuffer pe = mk((std::size_t)P * D * 2);
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    _ops->gemm(enc, pat, 0, _patch_w, &_patch_b, pe, 0, P, D, 768);
    _flops.gemm(P, D, 768);
    enc.end();
    _flops.flush(_stream);
    std::string ge;
    if (!_stream.commit().wait_ok(&ge)) {
      return fail_(err, "dinov3: the patch embedding failed: " + ge);
    }
  }
  SharedBuffer x = mk((std::size_t)T * D * 4);
  {
    auto* xs = (float*)x.contents();
    std::copy(_cls.begin(), _cls.end(), xs);
    std::copy(_reg.begin(), _reg.end(), xs + D);
    const auto* ps = (const std::uint16_t*)pe.contents();
    for (std::size_t i = 0; i < (std::size_t)P * D; ++i) {
      xs[(std::size_t)pre * D + i] = relayvsr::from_f16(ps[i]);
    }
  }
  // The rotary table: patch centres in [-1, 1], 2 pi c f, rows then columns.
  SharedBuffer tab = mk((std::size_t)P * 32 * 4);
  {
    auto* t = (float*)tab.contents();
    float inv[16];
    for (int j = 0; j < 16; ++j) {
      inv[j] = 1.0f / std::pow(_cfg.rope_theta, (float)(4 * j) / 64.0f);
    }
    for (int py = 0; py < g; ++py) {
      for (int pxi = 0; pxi < g; ++pxi) {
        const float cy = 2.0f * ((py + 0.5f) / (float)g) - 1.0f;
        const float cx = 2.0f * ((pxi + 0.5f) / (float)g) - 1.0f;
        float* r = t + (std::size_t)(py * g + pxi) * 32;
        for (int j = 0; j < 16; ++j) {
          r[j] = 2.0f * (float)std::numbers::pi * cy * inv[j];
          r[16 + j] = 2.0f * (float)std::numbers::pi * cx * inv[j];
        }
      }
    }
  }
  SharedBuffer y = mk((std::size_t)T * D * 2), qkv = mk((std::size_t)T * 3 *
                                                          D * 2);
  SharedBuffer a = mk((std::size_t)T * D * 2), o = mk((std::size_t)T * D * 2);
  const int G = _cfg.gated ? 2 : 1;
  SharedBuffer u = mk((std::size_t)T * G * F * 2);
  SharedBuffer ug;
  if (_cfg.gated) { ug = mk((std::size_t)T * F * 2); }
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
  SteelAttnParams p{};
  p.B = 1;
  p.H = H;
  p.D = 64;
  p.qL = T;
  p.kL = T;
  p.gqa_factor = 1;
  p.scale = 0.125f;
  p.NQ = (T + bq - 1) / bq;
  p.NK = (T + bk - 1) / bk;
  p.NQ_aligned = T / bq;
  p.NK_aligned = T / bk;
  p.qL_rem = T - p.NQ_aligned * bq;
  p.kL_rem = T - p.NK_aligned * bk;
  for (auto* st : {p.Q_strides, p.K_strides, p.V_strides}) {
    st[0] = (std::int64_t)T * 3 * D;
    st[1] = 64;
    st[2] = 3 * D;
  }
  p.O_strides[0] = (std::int64_t)T * D;
  p.O_strides[1] = 64;
  p.O_strides[2] = D;
  const int fi = (T % bq == 0 ? 2 : 0) + (T % bk == 0 ? 1 : 0);
  auto ln = [&](ComputeEncoder& enc, const SharedBuffer* w,
                const SharedBuffer* b) {
    enc.set_function(_fn_ln);
    enc.set_buffer(0, x);
    enc.set_buffer(1, w != nullptr ? *w : x);
    enc.set_buffer(2, b != nullptr ? *b : x);
    enc.set_buffer(3, y);
    enc.set_constant(4, D);
    enc.set_constant(5, _cfg.eps);
    enc.set_constant(6, w != nullptr ? 1 : 0);
    enc.dispatch({256, (unsigned)T, 1}, {256, 1, 1});
  };
  auto res = [&](ComputeEncoder& enc, const SharedBuffer& ls,
                 const SharedBuffer& sub) {
    enc.set_function(_fn_res);
    enc.set_buffer(0, x); enc.set_buffer(1, ls); enc.set_buffer(2, sub);
    enc.set_constant(3, D);
    enc.set_constant(4, (unsigned)((std::size_t)T * D));
    enc.dispatch({(unsigned)((std::size_t)T * D), 1, 1}, {256, 1, 1});
  };
  for (const Layer& l : _l) {
    ComputeEncoder enc = _stream.begin_compute();
    ln(enc, &l.n1_w, &l.n1_b);
    _ops->gemm(enc, y, 0, l.qkv_w, &l.qkv_b, qkv, 0, T, 3 * D, D);
    enc.set_function(_fn_rope);
    enc.set_buffer(0, qkv); enc.set_buffer(1, tab);
    enc.set_constant(2, D); enc.set_constant(3, pre);
    enc.dispatch({32, (unsigned)P, (unsigned)(2 * H)}, {32, 1, 1});
    enc.set_function(_fn_attn[fi]);
    enc.set_buffer(0, qkv, 0);
    enc.set_buffer(1, qkv, (std::size_t)D * 2);
    enc.set_buffer(2, qkv, (std::size_t)2 * D * 2);
    enc.set_buffer(3, a, 0);
    enc.set_constant_bytes(4, &p, sizeof p);
    enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u}, {32, 4, 1});
    _ops->gemm(enc, a, 0, l.o_w, &l.o_b, o, 0, T, D, D);
    res(enc, l.ls1, o);
    ln(enc, &l.n2_w, &l.n2_b);
    _ops->gemm(enc, y, 0, l.up_w, &l.up_b, u, 0, T, G * F, D);
    if (_cfg.gated) {
      enc.set_function(_fn_swiglu);
      enc.set_buffer(0, u); enc.set_buffer(1, ug);
      enc.set_constant(2, F);
      enc.set_constant(3, (unsigned)((std::size_t)T * F));
      enc.dispatch({(unsigned)(T * F), 1, 1}, {256, 1, 1});
    } else {
      enc.set_function(_fn_gelu);
      enc.set_buffer(0, u); enc.set_buffer(1, u);
      enc.set_constant(2, T * F);
      enc.dispatch({(unsigned)(T * F), 1, 1}, {256, 1, 1});
    }
    _ops->gemm(enc, _cfg.gated ? ug : u, 0, l.dn_w, &l.dn_b, o, 0, T, D, F);
    res(enc, l.ls2, o);
    enc.end();
    _flops.gemm(T, 3 * D, D);
    _flops.gemm(T, D, D);
    _flops.gemm(T, G * F, D);
    _flops.gemm(T, D, F);
    _flops.attention(H, (long long)T * T, 64);
    _flops.flush(_stream);
    (void)_stream.commit();
  }
  // F.layer_norm without the affine, f32 out -- after the model's own
  // norm (affine, rounded to the dtype) where final_norm.
  SharedBuffer of = mk((std::size_t)T * D * 2);
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_ln);
    enc.set_buffer(0, x);
    enc.set_buffer(1, _cfg.final_norm ? _norm_w : x);
    enc.set_buffer(2, _cfg.final_norm ? _norm_b : x);
    enc.set_buffer(3, _cfg.final_norm ? y : of);
    enc.set_constant(4, D); enc.set_constant(5, _cfg.eps);
    enc.set_constant(6, _cfg.final_norm ? 1 : 0);
    enc.dispatch({256, (unsigned)T, 1}, {256, 1, 1});
    if (_cfg.final_norm) {
      enc.set_function(_fn_ln16);
      enc.set_buffer(0, y); enc.set_buffer(1, y); enc.set_buffer(2, y);
      enc.set_buffer(3, of);
      enc.set_constant(4, D); enc.set_constant(5, 1e-5f);
      enc.set_constant(6, 0); enc.set_constant(7, 0);
      enc.dispatch({256, (unsigned)T, 1}, {256, 1, 1});
    }
    enc.end();
  }
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, "dinov3: a block failed: " + ge);
  }
  out->resize((std::size_t)T * D);
  const auto* s = (const std::uint16_t*)of.contents();
  for (std::size_t i = 0; i < out->size(); ++i) {
    (*out)[i] = relayvsr::from_f16(s[i]);
  }
  return true;
}

std::uint64_t
MetalDinov3::held_bytes() const
{
  std::uint64_t s = _patch_w.byte_size() + _patch_b.byte_size();
  for (const Layer& l : _l) {
    for (const SharedBuffer* b :
         {&l.qkv_w, &l.qkv_b, &l.o_w, &l.o_b, &l.up_w, &l.up_b, &l.dn_w,
          &l.dn_b, &l.n1_w, &l.n1_b, &l.n2_w, &l.n2_b, &l.ls1, &l.ls2}) {
      s += b->byte_size();
    }
  }
  return s + _norm_w.byte_size() + _norm_b.byte_size();
}

std::uint64_t
MetalDinov3::weight_bytes(const Config& c)
{
  const std::uint64_t D = (std::uint64_t)c.dim, F = (std::uint64_t)c.ffn;
  const std::uint64_t G = c.gated ? 2 : 1;
  return (std::uint64_t)c.layers *
             ((4 * D * D + (G + 1) * D * F + 5 * D + G * F) * 2 +
              6 * D * 4) +
         (D * 768 + D) * 2 + (c.final_norm ? 2 * D * 4 : 0);
}

std::uint64_t
MetalDinov3::scratch_bytes(const Config& c, int size)
{
  const std::uint64_t T = 1 + (std::uint64_t)c.registers +
                          (std::uint64_t)(size / 16) * (size / 16);
  const std::uint64_t D = (std::uint64_t)c.dim;
  const std::uint64_t G = c.gated ? 3 : 1;   // gate | up, then silu(g) u
  return T * (D * 4 + D * 2 * 7 + G * (std::uint64_t)c.ffn * 2 + 32 * 4) +
         T * 768 * 2;
}

}  // namespace genai
}  // namespace vpipe
