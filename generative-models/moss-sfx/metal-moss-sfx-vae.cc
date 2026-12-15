#include "generative-models/moss-sfx/metal-moss-sfx-vae.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "generative-models/moss-sfx/moss-sfx-protocol.h"
#include "generative-models/shared/mma-tile.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace vpipe::genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

constexpr const char* kKey = "moss-sfx-vae/f16|";
constexpr int kDilations[3] = {1, 3, 9};
constexpr std::size_t kColCap = (std::size_t)16 << 20;
// decoder.model: input conv, five blocks, snake, output conv.
constexpr int kBlocks = 5;

bool
read_f32_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
          std::vector<float>* out)
{
  const auto* info = ws.src().info(nm);
  if (info == nullptr || info->dtype != "F32") { return false; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  SharedBuffer raw = ws.read(nm, mc, WeightSet::Residency::Copied);
  if (raw.empty() || raw.byte_size() < n * 4) { return false; }
  out->assign(static_cast<const float*>(raw.contents()),
              static_cast<const float*>(raw.contents()) + n);
  return true;
}

SharedBuffer
f16_of_(WeightSet& ws, MetalCompute* mc, const std::string& nm)
{
  if (ws.src().info(nm) == nullptr) { return {}; }
  return ws.derived(std::string(kKey) + nm, [&]() -> SharedBuffer {
    std::vector<float> v;
    if (!read_f32_(ws, mc, nm, &v)) { return {}; }
    SharedBuffer out = mc->make_shared_buffer(v.size() * 2);
    if (out.empty()) { return {}; }
    auto* d = static_cast<_Float16*>(out.contents());
    for (std::size_t i = 0; i < v.size(); ++i) { d[i] = (_Float16)v[i]; }
    return out;
  });
}

}  // namespace

MetalMossSfxVae::~MetalMossSfxVae() = default;

std::size_t
MetalMossSfxVae::plan_scratch_bytes(int frames)
{
  if (frames < 1) { frames = 1; }
  // Widths of the published decoder, after the 2048-wide input conv.
  int L = frames;
  int cin = 2048;
  std::size_t act = (std::size_t)frames * 2048;
  std::size_t pre = 0;
  const int rates[kBlocks] = {8, 5, 4, 3, 2};
  for (int r : rates) {
    const int cout = cin / 2;
    pre = std::max(pre, (std::size_t)L * (2 * r) * (std::size_t)cout);
    L *= r;
    act = std::max(act, (std::size_t)L * (std::size_t)cout);
    cin = cout;
  }
  return (3 * act + pre) * 2 + kColCap * 2;
}

int
MetalMossSfxVae::natural_length(int frames) const
{
  return frames > 0 ? frames * _hop : 0;
}

std::size_t
MetalMossSfxVae::resident_bytes() const
{
  std::size_t b = _post.w.byte_size() + _conv_in.w.byte_size() +
                  _conv_out.w.byte_size();
  for (const Block& k : _blocks) {
    b += k.up.w.byte_size();
    for (const ResUnit& u : k.res) {
      b += u.c1.w.byte_size() + u.c2.w.byte_size();
    }
  }
  return b;
}

std::unique_ptr<MetalMossSfxVae>
MetalMossSfxVae::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                      std::string* err)
{
  if (ws == nullptr || mc == nullptr) {
    if (err != nullptr) { *err = "no checkpoint or no metal device"; }
    return nullptr;
  }
  auto m = std::unique_ptr<MetalMossSfxVae>(new MetalMossSfxVae());
  if (!m->init_(ws, mc, err)) { return nullptr; }
  return m;
}

MetalMossSfxVae::Conv
MetalMossSfxVae::conv_(WeightSet& ws, const std::string& nm,
                       bool transposed, int dilation, int stride)
{
  Conv c;
  const bool wn = ws.src().info(nm + ".weight_v") != nullptr;
  const std::string wname = wn ? (nm + ".weight_v") : (nm + ".weight");
  const auto* info = ws.src().info(wname);
  if (info == nullptr || info->shape.size() != 3) { return c; }
  const int d0 = (int)info->shape[0];
  const int d1 = (int)info->shape[1];
  const int k = (int)info->shape[2];
  c.cin = transposed ? d0 : d1;
  c.cout = transposed ? d1 : d0;
  c.k = k;
  c.dilation = dilation;
  c.stride = stride;
  c.pad = transposed ? (stride + 1) / 2 : dilation * (k - 1) / 2;
  c.b = f16_of_(ws, _mc, nm + ".bias");

  const std::string key =
      std::string(kKey) + (transposed ? "ct|" : "c|") + nm;
  c.w = ws.derived(key, [&]() -> SharedBuffer {
    std::vector<float> v, g;
    if (!read_f32_(ws, _mc, wname, &v)) { return {}; }
    if (wn && !read_f32_(ws, _mc, nm + ".weight_g", &g)) { return {}; }
    const std::size_t n = (std::size_t)d0 * d1 * k;
    if (v.size() < n) { return {}; }
    std::vector<float> scale((std::size_t)d0, 1.0f);
    if (wn) {
      if (g.size() < (std::size_t)d0) { return {}; }
      for (int i = 0; i < d0; ++i) {
        double sq = 0.0;
        const float* row = v.data() + (std::size_t)i * d1 * k;
        for (std::size_t j = 0; j < (std::size_t)d1 * k; ++j) {
          sq += (double)row[j] * (double)row[j];
        }
        const double nrm = std::sqrt(sq);
        scale[(std::size_t)i] =
            nrm > 0.0 ? (float)((double)g[(std::size_t)i] / nrm) : 0.0f;
      }
    }
    SharedBuffer out = _mc->make_shared_buffer(n * 2);
    if (out.empty()) { return {}; }
    auto* d = static_cast<_Float16*>(out.contents());
    if (!transposed) {
      for (int co = 0; co < d0; ++co) {
        for (int ci = 0; ci < d1; ++ci) {
          for (int kk = 0; kk < k; ++kk) {
            d[((std::size_t)co * k + kk) * d1 + ci] =
                (_Float16)(v[((std::size_t)co * d1 + ci) * k + kk] *
                           scale[(std::size_t)co]);
          }
        }
      }
    } else {
      for (int ci = 0; ci < d0; ++ci) {
        for (int co = 0; co < d1; ++co) {
          for (int kk = 0; kk < k; ++kk) {
            d[((std::size_t)kk * d1 + co) * d0 + ci] =
                (_Float16)(v[((std::size_t)ci * d1 + co) * k + kk] *
                           scale[(std::size_t)ci]);
          }
        }
      }
    }
    return out;
  });
  return c;
}

MetalMossSfxVae::Snake
MetalMossSfxVae::snake_(WeightSet& ws, const std::string& nm)
{
  Snake s;
  std::vector<float> a;
  if (!read_f32_(ws, _mc, nm + ".alpha", &a) || a.empty()) { return s; }
  s.c = (int)a.size();
  s.ealpha = ws.derived(std::string(kKey) + "da|" + nm,
                        [&]() -> SharedBuffer {
    SharedBuffer o = _mc->make_shared_buffer(a.size() * 4);
    if (o.empty()) { return {}; }
    std::memcpy(o.contents(), a.data(), a.size() * 4);
    return o;
  });
  s.rbeta = ws.derived(std::string(kKey) + "dr|" + nm,
                       [&]() -> SharedBuffer {
    SharedBuffer o = _mc->make_shared_buffer(a.size() * 4);
    if (o.empty()) { return {}; }
    auto* d = static_cast<float*>(o.contents());
    for (std::size_t i = 0; i < a.size(); ++i) {
      d[i] = 1.0f / (a[i] + 1e-9f);
    }
    return o;
  });
  if (s.rbeta.empty()) { s.ealpha = {}; }
  return s;
}

bool
MetalMossSfxVae::init_(const std::shared_ptr<WeightSet>& ws,
                       MetalCompute* mc, std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  _ws = ws;
  _mc = mc;
  WeightSet& w = *ws;

  _post = conv_(w, "post_quant_conv", false, 1, 1);
  if (_post.empty() || _post.k != 1 || _post.cin != kLatentDim ||
      _post.cout != kLatentDim) {
    return fail("post_quant_conv missing or not 128x128x1");
  }
  _conv_in = conv_(w, "decoder.model.0", false, 1, 1);
  if (_conv_in.empty() || _conv_in.cin != kLatentDim ||
      _conv_in.cout != 2048 || _conv_in.k != 7) {
    return fail("decoder.model.0 is not the 128->2048 input conv");
  }
  _blocks.resize(kBlocks);
  int width = 2048;
  _hop = 1;
  for (int bi = 0; bi < kBlocks; ++bi) {
    const std::string p =
        "decoder.model." + std::to_string(bi + 1) + ".block.";
    Block& b = _blocks[(std::size_t)bi];
    b.act = snake_(w, p + "0");
    // Stride is k/2. Pad is ceil(stride/2); length is Tin * stride
    // because output_padding is stride % 2 (the oobleck formula is
    // one sample short on the odd strides).
    const auto* up = w.src().info(p + "1.weight_v");
    if (up == nullptr || up->shape.size() != 3) {
      return fail(p + "1 missing");
    }
    const int k = (int)up->shape[2];
    if (k < 2 || (k % 2) != 0) {
      return fail(p + "1 kernel is not 2 * stride");
    }
    b.rate = k / 2;
    b.up = conv_(w, p + "1", true, 1, b.rate);
    if (b.act.empty() || b.up.empty() || b.up.cin != width ||
        b.up.cout != width / 2 || b.up.k != k) {
      return fail("decoder block " + std::to_string(bi + 1) +
                  " is incomplete");
    }
    width /= 2;
    _hop *= b.rate;
    for (int j = 0; j < 3; ++j) {
      const std::string r = p + std::to_string(2 + j) + ".block.";
      ResUnit& u = b.res[j];
      u.a1 = snake_(w, r + "0");
      u.c1 = conv_(w, r + "1", false, kDilations[j], 1);
      u.a2 = snake_(w, r + "2");
      u.c2 = conv_(w, r + "3", false, 1, 1);
      if (u.a1.empty() || u.c1.empty() || u.a2.empty() || u.c2.empty() ||
          u.c1.k != 7 || u.c2.k != 1) {
        return fail("residual unit " + r + " is incomplete");
      }
    }
  }
  if (_hop != moss_sfx::kDefaultHop || width != 64) {
    return fail("decoder hop is not 960");
  }
  _act_out = snake_(w, "decoder.model.6");
  _conv_out = conv_(w, "decoder.model.7", false, 1, 1);
  if (_act_out.empty() || _act_out.c != 64 || _conv_out.empty() ||
      _conv_out.cin != 64 || _conv_out.cout != 1 || _conv_out.k != 7) {
    return fail("decoder.model.6/7 is not the 64->1 output");
  }

  _lib_gemm = mc->load_library("dense_gemm");
  _lib_elt = mc->load_library("llm_elementwise");
  _lib_avae = mc->load_library("audio_vae_1d");
  _fn_gemm = _lib_gemm.function("dense_gemm_t_bm64_f16");
  _fn_im2col = _lib_avae.function("im2col_1d_tc_f16");
  _fn_col2im = _lib_avae.function("col2im_1d_tc_f16");
  _fn_snake = _lib_avae.function("snake_beta_f16");
  _fn_add = _lib_elt.function("residual_add_f16");
  if (!_fn_gemm.valid() || !_fn_im2col.valid() || !_fn_col2im.valid() ||
      !_fn_snake.valid() || !_fn_add.valid()) {
    return fail("a DAC kernel did not resolve");
  }
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_MOSS_SFX_NO_MMA2") == nullptr) {
    _lib_mma = mc->load_library("dense_gemm_mma");
    _fn_mma = _lib_mma.function("dense_gemm_mma_t_n128_f16");
    _fn_mma_deep = _lib_mma.function("dense_gemm_mma_t_n128x256_f16");
    _fn_bias_rows = _lib_elt.function("bias_add_rows_f16");
    _use_mma = _fn_mma.valid() && _fn_mma_deep.valid() &&
               _fn_bias_rows.valid();
  }
  return true;
}

bool
MetalMossSfxVae::ensure_(int frames)
{
  if (frames <= _scratch_T) { return true; }
  std::size_t act = (std::size_t)frames * _conv_in.cout;
  std::size_t pre = 0;
  int L = frames;
  for (const Block& b : _blocks) {
    pre = std::max(pre, (std::size_t)L * b.up.k * b.up.cout);
    L *= b.rate;
    act = std::max(act, (std::size_t)L * b.up.cout);
  }
  _a = _mc->make_shared_buffer(act * 2);
  _b = _mc->make_shared_buffer(act * 2);
  _c = _mc->make_shared_buffer(act * 2);
  _pre = _mc->make_shared_buffer(pre * 2);
  if (_col.empty()) {
    _col_cap = kColCap;
    _col = _mc->make_shared_buffer(_col_cap * 2);
  }
  if (_a.empty() || _b.empty() || _c.empty() || _pre.empty() ||
      _col.empty()) {
    _scratch_T = 0;
    return false;
  }
  _scratch_T = frames;
  return true;
}

bool
MetalMossSfxVae::gemm_mma_(ComputeEncoder& enc, const SharedBuffer& x,
                           const SharedBuffer& w,
                           const SharedBuffer* bias, const SharedBuffer& y,
                           std::size_t ye, int M, int N, int K)
{
  if (!_use_mma || M < _mma_min_m || N < _mma_min_n) { return false; }
  if (M > mma_row_band(N, K)) { return false; }
  const bool wide = mma_use_wide_tile(N, K);
  const int RN = wide ? 256 : 128;
  enc.set_function(wide ? _fn_mma_deep : _fn_mma);
  enc.set_buffer(0, x);
  enc.set_buffer(1, w);
  enc.set_buffer(2, w);
  enc.set_buffer(3, y, ye * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, 0);
  enc.dispatch({(unsigned)(((N + RN - 1) / RN) * 256),
                (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
  if (bias != nullptr) {
    const std::uint32_t total = (std::uint32_t)((std::size_t)M * N);
    enc.set_function(_fn_bias_rows);
    enc.set_buffer(0, y, ye * 2);
    enc.set_buffer(1, *bias);
    enc.set_constant(2, N);
    enc.set_constant(3, total);
    enc.dispatch({total, 1, 1}, {256, 1, 1});
  }
  ++_mma_gemms;
  return true;
}

void
MetalMossSfxVae::gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                       const SharedBuffer& w, const SharedBuffer* bias,
                       const SharedBuffer& y, std::size_t ye, int M, int N,
                       int K)
{
  _flops.gemm(M, N, K);
  if (gemm_mma_(enc, x, w, bias, y, ye, M, N, K)) { return; }
  enc.set_function(_fn_gemm);
  enc.set_buffer(0, x);
  enc.set_buffer(1, w);
  enc.set_buffer(2, bias != nullptr ? *bias : w);
  enc.set_buffer(3, y, ye * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, bias != nullptr ? 1 : 0);
  enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                (unsigned)(((M + 63) / 64) * 2), 2}, {32, 2, 2});
}

void
MetalMossSfxVae::conv_run_(ComputeEncoder& enc, const Conv& c,
                           const SharedBuffer& in, const SharedBuffer& out,
                           int T)
{
  const SharedBuffer* bias = c.b.empty() ? nullptr : &c.b;
  if (c.k == 1) {
    gemm_(enc, in, c.w, bias, out, 0, T, c.cout, c.cin);
    return;
  }
  const std::size_t per_row = (std::size_t)c.k * c.cin;
  std::size_t band = std::max<std::size_t>(_col_cap / per_row, 1);
  band = std::min(band, (std::size_t)T);
  for (std::size_t r0 = 0; r0 < (std::size_t)T; r0 += band) {
    const int n = (int)std::min(band, (std::size_t)T - r0);
    enc.set_function(_fn_im2col);
    enc.set_buffer(0, in);
    enc.set_buffer(1, _col);
    enc.set_constant(2, T);
    enc.set_constant(3, c.cin);
    enc.set_constant(4, c.k);
    enc.set_constant(5, c.dilation);
    enc.set_constant(6, c.pad);
    enc.set_constant(7, 1);
    enc.set_constant(8, T);
    enc.set_constant(9, (int)r0);
    enc.set_constant(10, n);
    enc.dispatch({(unsigned)per_row, (unsigned)n, 1}, {64, 1, 1});
    gemm_(enc, _col, c.w, bias, out, r0 * (std::size_t)c.cout, n, c.cout,
          (int)per_row);
  }
}

void
MetalMossSfxVae::snake_run_(ComputeEncoder& enc, const Snake& s,
                            const SharedBuffer& in, const SharedBuffer& out,
                            int T)
{
  const int C = s.c;
  const unsigned tx = (unsigned)std::min(C, 32);
  const unsigned ty = std::max(1u, 256u / tx);
  enc.set_function(_fn_snake);
  enc.set_buffer(0, in);
  enc.set_buffer(1, s.ealpha);
  enc.set_buffer(2, s.rbeta);
  enc.set_buffer(3, out);
  enc.set_constant(4, C);
  enc.set_constant(5, T * C);
  enc.dispatch({(unsigned)C, (unsigned)T, 1}, {tx, ty, 1});
}

bool
MetalMossSfxVae::decode(const float* z, int frames, int samples,
                        std::vector<float>* pcm, const ProgressFn& progress,
                        std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (z == nullptr || pcm == nullptr || frames <= 0) {
    return fail("empty latent");
  }
  if (progress && !progress(0, 1)) {
    if (err != nullptr) { err->clear(); }
    return false;
  }
  if (!ensure_(frames)) { return fail("VAE scratch allocation failed"); }
  {
    auto* d = static_cast<_Float16*>(_b.contents());
    for (int t = 0; t < frames; ++t) {
      for (int ch = 0; ch < kLatentDim; ++ch) {
        d[(std::size_t)t * kLatentDim + ch] =
            (_Float16)z[(std::size_t)ch * frames + t];
      }
    }
  }
  _flops.begin();
  CommandStream s = _mc->make_command_stream();
  int L = frames;
  {
    ComputeEncoder enc = s.begin_compute();
    conv_run_(enc, _post, _b, _c, L);
    conv_run_(enc, _conv_in, _c, _a, L);
    for (const Block& b : _blocks) {
      const Conv& u = b.up;
      snake_run_(enc, b.act, _a, _b, L);
      gemm_(enc, _b, u.w, nullptr, _pre, 0, L, u.k * u.cout, u.cin);
      const int Lo = L * b.rate;
      const unsigned tx = (unsigned)std::min(u.cout, 32);
      const unsigned ty = std::max(1u, 256u / tx);
      enc.set_function(_fn_col2im);
      enc.set_buffer(0, _pre);
      enc.set_buffer(1, u.b.empty() ? _pre : u.b);
      enc.set_buffer(2, _a);
      enc.set_constant(3, L);
      enc.set_constant(4, u.cout);
      enc.set_constant(5, u.k);
      enc.set_constant(6, b.rate);
      enc.set_constant(7, u.pad);
      enc.set_constant(8, Lo);
      enc.set_constant(9, u.b.empty() ? 0 : 1);
      enc.dispatch({(unsigned)u.cout, (unsigned)Lo, 1}, {tx, ty, 1});
      L = Lo;
      const int n = L * u.cout;
      for (const ResUnit& r : b.res) {
        snake_run_(enc, r.a1, _a, _b, L);
        conv_run_(enc, r.c1, _b, _c, L);
        snake_run_(enc, r.a2, _c, _b, L);
        conv_run_(enc, r.c2, _b, _c, L);
        enc.set_function(_fn_add);
        enc.set_buffer(0, _a);
        enc.set_buffer(1, _c);
        enc.set_buffer(2, _a);
        enc.set_constant(3, n);
        enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
      }
    }
    snake_run_(enc, _act_out, _a, _b, L);
    conv_run_(enc, _conv_out, _b, _c, L);
  }
  std::string gerr;
  _flops.flush(s);
  if (!s.commit().wait_ok(&gerr)) {
    return fail(gerr.empty() ? "VAE decode failed" : gerr);
  }
  if (L != frames * _hop) { return fail("VAE length is not frames * hop"); }
  int keep = L;
  if (samples > 0 && samples < keep) { keep = samples; }
  pcm->resize((std::size_t)keep);
  const auto* src = static_cast<const _Float16*>(_c.contents());
  for (int i = 0; i < keep; ++i) {
    (*pcm)[(std::size_t)i] = std::tanh((float)src[i]);
  }
  if (progress && !progress(1, 1)) {
    if (err != nullptr) { err->clear(); }
    return false;
  }
  return true;
}

}  // namespace vpipe::genai
