#include "generative-models/magi2/magi2-ear.h"

#include "apple-silicon/metal-compute/metal-compute.h"

#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <cmath>
#include <cstring>

namespace vpipe {
namespace genai {
namespace magi2 {
namespace {

using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

constexpr int kD = 64, kHeads = 2, kHd = 32, kFf = 256;

// A tensor's values as f32 on the host (F32 as stored; F16 / BF16 widened).
bool
host_f32(WeightSet& ws, MetalCompute* mc, const std::string& n,
         std::size_t want, std::vector<float>* out)
{
  const auto* ti = ws.src().info(n);
  if (ti == nullptr) { return false; }
  SharedBuffer b = ws.read(n, mc, WeightSet::Residency::Copied);
  if (b.empty()) { return false; }
  out->clear();
  if (ti->dtype == "F32") {
    out->resize(b.byte_size() / 4);
    std::memcpy(out->data(), b.contents(), out->size() * 4);
  } else if (ti->dtype == "F16") {
    const auto* p = (const _Float16*)b.contents();
    out->resize(b.byte_size() / 2);
    for (std::size_t i = 0; i < out->size(); ++i) { (*out)[i] = p[i]; }
  } else if (ti->dtype == "BF16") {
    const auto* p = (const std::uint16_t*)b.contents();
    out->resize(b.byte_size() / 2);
    for (std::size_t i = 0; i < out->size(); ++i) {
      const std::uint32_t u = (std::uint32_t)p[i] << 16;
      std::memcpy(&(*out)[i], &u, 4);
    }
  } else {
    return false;
  }
  return want == 0 || out->size() == want;
}

// y [rows, n] = x [rows, k] W^T (W [n, k]) (+ b).
void
linear(const float* x, int rows, int k, const float* W, int n,
       const float* b, float* y)
{
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + (std::size_t)r * k;
    for (int j = 0; j < n; ++j) {
      const float* w = W + (std::size_t)j * k;
      float s = 0.0f;
      for (int i = 0; i < k; ++i) { s += xr[i] * w[i]; }
      y[(std::size_t)r * n + j] = b != nullptr ? s + b[j] : s;
    }
  }
}

// torch's layer_norm over the last 64, eps 1e-5.
void
layer_norm(const float* x, int rows, const float* g, const float* b,
           float* y)
{
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + (std::size_t)r * kD;
    double m = 0.0, v = 0.0;
    for (int i = 0; i < kD; ++i) { m += xr[i]; }
    m /= kD;
    for (int i = 0; i < kD; ++i) { v += (xr[i] - m) * (xr[i] - m); }
    v /= kD;
    const float rs = (float)(1.0 / std::sqrt(v + 1e-5));
    for (int i = 0; i < kD; ++i) {
      y[(std::size_t)r * kD + i] =
          ((xr[i] - (float)m) * rs) * g[i] + b[i];
    }
  }
}

float
h16(float v)
{
  return (float)(_Float16)v;
}

}  // namespace

MetalOobleckDecoder::Config
EarDecoder::oobleck_config()
{
  MetalOobleckDecoder::Config c;
  c.layout = MetalOobleckDecoder::Layout::kOobleck;
  c.latent_dim = kLatentDim;
  c.channels = 128;
  c.c_mults = {1, 2, 4, 8, 16};
  c.strides = {2, 4, 4, 4, 8};
  c.out_channels = 2;
  c.sample_rate = kSampleRate;
  c.final_tanh = false;
  c.prefix.clear();
  return c;
}

std::unique_ptr<EarDecoder>
EarDecoder::load(std::shared_ptr<WeightSet> ws, const std::string& stats,
                 MetalCompute* mc, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<EarDecoder> {
    if (err != nullptr) { *err = "EAR VAE: " + m; }
    return nullptr;
  };
  if (ws == nullptr) { return fail("no checkpoint"); }
  std::unique_ptr<EarDecoder> e(new EarDecoder());
  e->_ws = ws;
  std::string de;
  e->_d = MetalOobleckDecoder::load(ws, mc, oobleck_config(), &de);
  if (!e->_d) { return fail("the decoder: " + de); }
  WeightSet& w = *ws;
  for (int li = 0; li < 2; ++li) {
    const std::string p = fmt("transformers.layers.{}.", li)();
    Layer& L = e->_l[li];
    if (!host_f32(w, mc, p + "pre_norm.gamma", kD, &L.pre_g) ||
        !host_f32(w, mc, p + "pre_norm.beta", kD, &L.pre_b) ||
        !host_f32(w, mc, p + "self_attn.to_qkv.weight", 3 * kD * kD,
                  &L.qkv) ||
        !host_f32(w, mc, p + "self_attn.to_out.weight", kD * kD, &L.out) ||
        !host_f32(w, mc, p + "ff_norm.gamma", kD, &L.ff_g) ||
        !host_f32(w, mc, p + "ff_norm.beta", kD, &L.ff_b) ||
        !host_f32(w, mc, p + "ff.ff.0.proj.weight", 2 * kFf * kD, &L.up_w) ||
        !host_f32(w, mc, p + "ff.ff.0.proj.bias", 2 * kFf, &L.up_b) ||
        !host_f32(w, mc, p + "ff.ff.2.weight", kD * kFf, &L.down_w) ||
        !host_f32(w, mc, p + "ff.ff.2.bias", kD, &L.down_b)) {
      return fail(fmt("the transformer's layer {}", li)());
    }
  }
  if (!host_f32(w, mc, "transformers.rotary_pos_emb.inv_freq", kHd / 2,
                &e->_inv_freq)) {
    return fail("the transformer's rotary table");
  }
  auto st = WeightSet::open(stats, nullptr);
  if (st == nullptr || !host_f32(*st, mc, "mean", kD, &e->_mean) ||
      !host_f32(*st, mc, "std", kD, &e->_std)) {
    return fail("the latent statistics '" + stats + "'");
  }
  return e;
}

std::size_t
EarDecoder::held_bytes(const MetalLlamaWeights& src)
{
  std::size_t t = MetalOobleckDecoder::held_bytes(src, oobleck_config());
  for (const std::string& n : src.tensor_names()) {
    if (n.rfind("transformers.", 0) != 0) { continue; }
    if (const auto* ti = src.info(n)) {
      std::size_t el = 1;
      for (auto d : ti->shape) { el *= (std::size_t)d; }
      t += el * 4;
    }
  }
  return t + 2 * kD * 4;   // the latent statistics
}

std::vector<float>
EarDecoder::transform(const float* lat, int A) const
{
  std::vector<float> x((std::size_t)A * kD);
  for (int r = 0; r < A; ++r) {
    for (int c = 0; c < kD; ++c) {
      x[(std::size_t)r * kD + c] =
          lat[(std::size_t)r * kD + c] * _std[c] + _mean[c];
    }
  }
  // Rotary: position i's angles i * inv_freq, twice (rotate-half pairs
  // (j, j + 16) over the whole head of 32).
  std::vector<float> cs((std::size_t)A * (kHd / 2)),
      sn((std::size_t)A * (kHd / 2));
  for (int i = 0; i < A; ++i) {
    for (int j = 0; j < kHd / 2; ++j) {
      const float a = (float)i * _inv_freq[j];
      cs[(std::size_t)i * (kHd / 2) + j] = std::cos(a);
      sn[(std::size_t)i * (kHd / 2) + j] = std::sin(a);
    }
  }
  std::vector<float> h((std::size_t)A * kD), qkv((std::size_t)A * 3 * kD),
      o((std::size_t)A * kD), t((std::size_t)A * kD),
      up((std::size_t)A * 2 * kFf), act((std::size_t)A * kFf),
      sc((std::size_t)A);
  const float scale = 1.0f / std::sqrt((float)kHd);
  for (const Layer& L : _l) {
    layer_norm(x.data(), A, L.pre_g.data(), L.pre_b.data(), h.data());
    linear(h.data(), A, kD, L.qkv.data(), 3 * kD, nullptr, qkv.data());
    // q / k rotated in f32, then q, k, v in f16 (FlashAttention's).
    for (int r = 0; r < A; ++r) {
      float* row = &qkv[(std::size_t)r * 3 * kD];
      for (int part = 0; part < 2; ++part) {
        for (int hd = 0; hd < kHeads; ++hd) {
          float* v = row + part * kD + hd * kHd;
          float tmp[kHd];
          for (int j = 0; j < kHd / 2; ++j) {
            const float c = cs[(std::size_t)r * (kHd / 2) + j];
            const float s = sn[(std::size_t)r * (kHd / 2) + j];
            tmp[j] = v[j] * c + (-v[j + kHd / 2]) * s;
            tmp[j + kHd / 2] = v[j + kHd / 2] * c + v[j] * s;
          }
          std::memcpy(v, tmp, sizeof tmp);
        }
      }
      for (int i = 0; i < 3 * kD; ++i) { row[i] = h16(row[i]); }
    }
    for (int hd = 0; hd < kHeads; ++hd) {
      for (int q = 0; q < A; ++q) {
        const float* qv = &qkv[(std::size_t)q * 3 * kD + hd * kHd];
        float mx = -INFINITY;
        for (int k = 0; k < A; ++k) {
          const float* kv = &qkv[(std::size_t)k * 3 * kD + kD + hd * kHd];
          float s = 0.0f;
          for (int d = 0; d < kHd; ++d) { s += qv[d] * kv[d]; }
          sc[k] = s * scale;
          mx = std::max(mx, sc[k]);
        }
        float sum = 0.0f;
        for (int k = 0; k < A; ++k) {
          sc[k] = std::exp(sc[k] - mx);
          sum += sc[k];
        }
        float acc[kHd] = {};
        for (int k = 0; k < A; ++k) {
          const float* vv =
              &qkv[(std::size_t)k * 3 * kD + 2 * kD + hd * kHd];
          const float p = sc[k] / sum;
          for (int d = 0; d < kHd; ++d) { acc[d] += p * vv[d]; }
        }
        for (int d = 0; d < kHd; ++d) {
          o[(std::size_t)q * kD + hd * kHd + d] = h16(acc[d]);
        }
      }
    }
    linear(o.data(), A, kD, L.out.data(), kD, nullptr, t.data());
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] += t[i]; }
    layer_norm(x.data(), A, L.ff_g.data(), L.ff_b.data(), h.data());
    linear(h.data(), A, kD, L.up_w.data(), 2 * kFf, L.up_b.data(),
           up.data());
    for (int r = 0; r < A; ++r) {
      for (int j = 0; j < kFf; ++j) {
        const float u = up[(std::size_t)r * 2 * kFf + j];
        const float g = up[(std::size_t)r * 2 * kFf + kFf + j];
        act[(std::size_t)r * kFf + j] = u * (g / (1.0f + std::exp(-g)));
      }
    }
    linear(act.data(), A, kFf, L.down_w.data(), kD, L.down_b.data(),
           t.data());
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] += t[i]; }
  }
  return x;
}

bool
EarDecoder::decode(const float* lat, int A, std::vector<float>* pcm,
                   const MetalOobleckDecoder::ProgressFn& progress,
                   std::string* err)
{
  if (A <= 0) {
    if (err != nullptr) { *err = "EAR VAE: no latents"; }
    return false;
  }
  const std::vector<float> x = transform(lat, A);
  // Channel-major [64, A] for the decoder.
  std::vector<float> z((std::size_t)kD * A);
  for (int r = 0; r < A; ++r) {
    for (int c = 0; c < kD; ++c) {
      z[(std::size_t)c * A + r] = x[(std::size_t)r * kD + c];
    }
  }
  // Whole, as the release decodes it (its edges the clip's own).
  _d->set_core_frames(A);
  return _d->decode(z.data(), A, pcm, /*clamp=*/false, progress, err);
}

std::size_t
EarDecoder::resident_bytes() const
{
  std::size_t t = _d ? _d->resident_bytes() : 0;
  for (const Layer& L : _l) {
    for (const auto* v : {&L.pre_g, &L.pre_b, &L.qkv, &L.out, &L.ff_g,
                          &L.ff_b, &L.up_w, &L.up_b, &L.down_w,
                          &L.down_b}) {
      t += v->size() * 4;
    }
  }
  return t + (_inv_freq.size() + _mean.size() + _std.size()) * 4;
}

// ---- the encoder (host, f32) -------------------------------------------------

namespace {

constexpr int kEncChannels = 128;
constexpr int kEncStrides[5] = {2, 4, 4, 4, 8};
constexpr int kEncDil[3] = {1, 3, 9};
constexpr std::size_t kEncColBudget = std::size_t(64) << 20;   // bytes

template <typename F>
void
par(std::size_t n, F f)
{
  if (n == 0) { return; }
  if (n == 1) {
    f(std::size_t(0));
    return;
  }
  dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { f(i); });
}

// A host array in a Metal shared buffer (given back to the system when it
// goes, not kept in the heap's footprint).
struct HostBuf {
  SharedBuffer b;
  float* p = nullptr;
  std::size_t n = 0;
  bool ensure(MetalCompute* mc, std::size_t want)
  {
    if (n >= want && p != nullptr) { return true; }
    b = mc->make_shared_buffer(std::max<std::size_t>(want, 64) * 4);
    p = b.empty() ? nullptr : (float*)b.contents();
    n = p != nullptr ? want : 0;
    return p != nullptr;
  }
};

}  // namespace

struct EarEncoder::Impl {
  struct Conv {
    HostBuf w, b;                      // w [cout, cin * k] in (cin, k)
    int cin = 0, cout = 0, k = 1;
  };
  struct Snake {
    std::vector<float> ea, rb;         // e^alpha, 1 / (e^beta + 1e-9)
  };
  struct Unit {
    Snake act;                         // applied twice (one module)
    Conv c1, c2;
  };
  struct Block {
    Unit u[3];
    Snake act;
    Conv down;
    int stride = 1;
  };
  MetalCompute* mc = nullptr;
  Conv in, out;
  Block blocks[5];
  Snake act;
  std::vector<float> mean, std;
  HostBuf x, y, z, col;
};

EarEncoder::~EarEncoder() = default;

namespace {

bool
load_conv(WeightSet& w, MetalCompute* mc, const std::string& p,
          EarEncoder::Impl::Conv* c)
{
  std::vector<float> v, g, b;
  const auto* ti = w.src().info(p + ".weight_v");
  if (ti == nullptr || ti->shape.size() != 3) { return false; }
  c->cout = (int)ti->shape[0];
  c->cin = (int)ti->shape[1];
  c->k = (int)ti->shape[2];
  const std::size_t row = (std::size_t)c->cin * c->k;
  if (!host_f32(w, mc, p + ".weight_v", row * c->cout, &v) ||
      !host_f32(w, mc, p + ".weight_g", (std::size_t)c->cout, &g) ||
      !host_f32(w, mc, p + ".bias", (std::size_t)c->cout, &b)) {
    return false;
  }
  if (!c->w.ensure(mc, row * c->cout) || !c->b.ensure(mc, c->cout)) {
    return false;
  }
  // Weight norm over every dimension but the first: w = g v / ||v||,
  // in f32 as torch's _weight_norm computes it ([cout, cin, k] as stored:
  // the GEMM's row is (cin, k)).
  for (int o = 0; o < c->cout; ++o) {
    const float* vr = v.data() + (std::size_t)o * row;
    float sq = 0.0f;
    for (std::size_t j = 0; j < row; ++j) { sq += vr[j] * vr[j]; }
    const float sc = g[(std::size_t)o] / std::sqrt(sq);
    for (std::size_t j = 0; j < row; ++j) {
      c->w.p[(std::size_t)o * row + j] = vr[j] * sc;
    }
    c->b.p[o] = b[(std::size_t)o];
  }
  return true;
}

bool
load_snake(WeightSet& w, MetalCompute* mc, const std::string& p, int ch,
           EarEncoder::Impl::Snake* s)
{
  std::vector<float> a, b;
  if (!host_f32(w, mc, p + ".alpha", (std::size_t)ch, &a) ||
      !host_f32(w, mc, p + ".beta", (std::size_t)ch, &b)) {
    return false;
  }
  s->ea.resize((std::size_t)ch);
  s->rb.resize((std::size_t)ch);
  for (int i = 0; i < ch; ++i) {
    s->ea[(std::size_t)i] = std::exp(a[(std::size_t)i]);
    s->rb[(std::size_t)i] = 1.0f / (std::exp(b[(std::size_t)i]) + 1e-9f);
  }
  return true;
}

// y [cout, lout] = conv1d(x [cin, lin]) + bias, zero padding `pad`.
bool
enc_conv(EarEncoder::Impl& P, const EarEncoder::Impl::Conv& c,
         const float* x, int lin, int stride, int pad, int dil, float* y,
         int* lout_out)
{
  const int lout = (lin + 2 * pad - dil * (c.k - 1) - 1) / stride + 1;
  *lout_out = lout;
  if (lout <= 0) { return true; }
  const int K = c.cin * c.k;
  if (c.k == 1 && stride == 1 && pad == 0) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c.cout, lout,
                c.cin, 1.0f, c.w.p, c.cin, x, lin, 0.0f, y, lout);
  } else {
    const int tile = (int)std::max<std::size_t>(
        1, std::min<std::size_t>((std::size_t)lout,
                                 kEncColBudget / ((std::size_t)K * 4)));
    if (!P.col.ensure(P.mc, (std::size_t)K * tile)) { return false; }
    for (int t0 = 0; t0 < lout; t0 += tile) {
      const int nt = std::min(tile, lout - t0);
      float* col = P.col.p;
      par((std::size_t)c.cin, [&](std::size_t ci) {
        const float* xr = x + ci * (std::size_t)lin;
        for (int k = 0; k < c.k; ++k) {
          float* cr = col + (ci * c.k + (std::size_t)k) * nt;
          for (int j = 0; j < nt; ++j) {
            const int s = (t0 + j) * stride + k * dil - pad;
            cr[j] = s >= 0 && s < lin ? xr[s] : 0.0f;
          }
        }
      });
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c.cout, nt, K,
                  1.0f, c.w.p, K, col, nt, 0.0f, y + t0, lout);
    }
  }
  par((std::size_t)c.cout, [&](std::size_t o) {
    float* r = y + o * (std::size_t)lout;
    const float b = c.b.p[o];
    for (int j = 0; j < lout; ++j) { r[j] += b; }
  });
  return true;
}

// y = x + sin(x e^alpha)^2 / (e^beta + 1e-9), channel-major [c, l].
void
enc_snake(const EarEncoder::Impl::Snake& s, const float* x, float* y, int c,
          int l)
{
  par((std::size_t)c, [&](std::size_t ch) {
    const float a = s.ea[ch], inv = s.rb[ch];
    const float* xr = x + ch * (std::size_t)l;
    float* yr = y + ch * (std::size_t)l;
    float t[1024];
    for (int j0 = 0; j0 < l; j0 += 1024) {
      const int n = std::min(1024, l - j0);
      for (int j = 0; j < n; ++j) { t[j] = xr[j0 + j] * a; }
      vvsinf(t, t, &n);
      for (int j = 0; j < n; ++j) {
        yr[j0 + j] = xr[j0 + j] + inv * (t[j] * t[j]);
      }
    }
  });
}

}  // namespace

std::unique_ptr<EarEncoder>
EarEncoder::load(std::shared_ptr<WeightSet> ws, const std::string& stats,
                 MetalCompute* mc, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<EarEncoder> {
    if (err != nullptr) { *err = "EAR VAE encoder: " + m; }
    return nullptr;
  };
  if (ws == nullptr || mc == nullptr) { return fail("no checkpoint"); }
  std::unique_ptr<EarEncoder> e(new EarEncoder());
  e->_ws = ws;
  e->_p = std::make_unique<Impl>();
  Impl& P = *e->_p;
  P.mc = mc;
  WeightSet& w = *ws;
  const std::string ep = "encoder.layers.";
  if (!load_conv(w, mc, ep + "0", &P.in) || P.in.cin != 2 ||
      P.in.cout != kEncChannels) {
    return fail(ep + "0");
  }
  int width = kEncChannels;
  for (int bi = 0; bi < 5; ++bi) {
    Impl::Block& b = P.blocks[bi];
    const std::string p = ep + std::to_string(bi + 1) + ".layers.";
    b.stride = kEncStrides[bi];
    for (int j = 0; j < 3; ++j) {
      const std::string r = p + std::to_string(j) + ".layers.";
      if (!load_snake(w, mc, r + "0", width, &b.u[j].act) ||
          !load_conv(w, mc, r + "1", &b.u[j].c1) ||
          !load_conv(w, mc, r + "3", &b.u[j].c2) ||
          b.u[j].c1.cin != width || b.u[j].c2.cout != width) {
        return fail("residual unit " + r);
      }
    }
    if (!load_snake(w, mc, p + "3", width, &b.act) ||
        !load_conv(w, mc, p + "4", &b.down) || b.down.cin != width ||
        b.down.k != 2 * b.stride) {
      return fail("block " + std::to_string(bi + 1));
    }
    width = b.down.cout;
  }
  if (!load_snake(w, mc, ep + "6", width, &P.act) ||
      !load_conv(w, mc, ep + "7", &P.out) || P.out.cin != width ||
      P.out.cout != 2 * kLatentDim) {
    return fail("the output stage");
  }
  auto st = WeightSet::open(stats, nullptr);
  if (st == nullptr || !host_f32(*st, mc, "mean", kD, &P.mean) ||
      !host_f32(*st, mc, "std", kD, &P.std)) {
    return fail("the latent statistics '" + stats + "'");
  }
  return e;
}

std::size_t
EarEncoder::held_bytes(const MetalLlamaWeights& src)
{
  std::size_t t = 0;
  for (const std::string& n : src.tensor_names()) {
    if (n.rfind("encoder.layers.", 0) != 0) { continue; }
    const bool g = n.size() > 9 && n.compare(n.size() - 9, 9, ".weight_g") ==
                                       0;
    // The second activation of a residual unit is its first, loaded once.
    const bool dup = n.find(".layers.2.alpha") != std::string::npos ||
                     n.find(".layers.2.beta") != std::string::npos;
    if (g || dup) { continue; }
    if (const auto* ti = src.info(n)) {
      std::size_t el = 1;
      for (auto d : ti->shape) { el *= (std::size_t)d; }
      t += el * 4;
    }
  }
  return t + 2 * kLatentDim * 4;
}

std::size_t
EarEncoder::resident_bytes() const
{
  std::size_t t = 0;
  auto conv = [&](const Impl::Conv& c) {
    t += c.w.b.byte_size() + c.b.b.byte_size();
  };
  auto snake = [&](const Impl::Snake& s) {
    t += (s.ea.size() + s.rb.size()) * 4;
  };
  conv(_p->in);
  conv(_p->out);
  snake(_p->act);
  for (const Impl::Block& b : _p->blocks) {
    for (const Impl::Unit& u : b.u) {
      snake(u.act);
      conv(u.c1);
      conv(u.c2);
    }
    snake(b.act);
    conv(b.down);
  }
  return t + (_p->mean.size() + _p->std.size()) * 4;
}

int
EarEncoder::encoded_frames(int samples)
{
  int T = samples;
  for (int s : kEncStrides) {
    const int k = 2 * s, pad = (s + 1) / 2;
    T = T + 2 * pad >= k ? (T + 2 * pad - k) / s + 1 : 0;
  }
  return T;
}

std::size_t
EarEncoder::encode_bytes(int samples)
{
  // The widest activation: the input conv's 128 channels at the full
  // length, or a later stage's (width doubling as the length falls by its
  // stride, or more); three of them, the band and the outputs.
  std::size_t act = (std::size_t)samples * kEncChannels + 4096;
  int T = samples, width = kEncChannels;
  for (int bi = 0; bi < 5; ++bi) {
    const int s = kEncStrides[bi];
    T = (T + 2 * ((s + 1) / 2) - 2 * s) / s + 1;
    width = bi == 0 ? kEncChannels : width * 2;
    act = std::max(act, (std::size_t)std::max(T, 0) * width + 4096);
  }
  const int frames = std::max(encoded_frames(samples), 0);
  const std::size_t page = 16384;
  auto pg = [&](std::size_t b) { return (b + page - 1) / page * page; };
  return 3 * pg(act * 4) + pg(kEncColBudget) +
         (std::size_t)frames * (2 * kLatentDim + kLatentDim) * 4;
}

bool
EarEncoder::encode(const float* pcm, int samples, std::vector<float>* lat,
                   std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "EAR VAE encoder: " + m; }
    return false;
  };
  if (pcm == nullptr || samples <= 0) { return fail("no samples"); }
  const int frames = encoded_frames(samples);
  if (frames <= 0) { return fail("too short to encode"); }
  Impl& P = *_p;
  std::size_t act = (std::size_t)samples * kEncChannels + 4096;
  {
    int T = samples;
    for (const Impl::Block& b : P.blocks) {
      T = (T + 2 * ((b.stride + 1) / 2) - b.down.k) / b.stride + 1;
      act = std::max(act, (std::size_t)T * b.down.cout + 4096);
    }
  }
  if (!P.x.ensure(P.mc, act) || !P.y.ensure(P.mc, act) ||
      !P.z.ensure(P.mc, act)) {
    return fail("no room for the activations");
  }
  float *x = P.x.p, *y = P.y.p, *z = P.z.p;
  int l = samples, lo = 0;
  if (!enc_conv(P, P.in, pcm, l, 1, 3, 1, x, &lo)) { return fail("conv"); }
  int c = kEncChannels;
  for (const Impl::Block& b : P.blocks) {
    for (int j = 0; j < 3; ++j) {
      const Impl::Unit& u = b.u[j];
      const int d = kEncDil[j];
      enc_snake(u.act, x, y, c, l);
      if (!enc_conv(P, u.c1, y, l, 1, 3 * d, d, z, &lo)) {
        return fail("conv");
      }
      enc_snake(u.act, z, z, c, l);
      if (!enc_conv(P, u.c2, z, l, 1, 0, 1, y, &lo)) { return fail("conv"); }
      const std::size_t e = (std::size_t)c * l;
      par((e + 65535) / 65536, [&](std::size_t q) {
        const std::size_t a = q * 65536, b2 = std::min(e, a + 65536);
        for (std::size_t i = a; i < b2; ++i) { x[i] += y[i]; }
      });
    }
    enc_snake(b.act, x, y, c, l);
    const int s = b.stride;
    if (!enc_conv(P, b.down, y, l, s, (s + 1) / 2, 1, x, &lo)) {
      return fail("conv");
    }
    l = lo;
    c = b.down.cout;
  }
  enc_snake(P.act, x, y, c, l);
  if (!enc_conv(P, P.out, y, l, 1, 1, 1, z, &lo)) { return fail("conv"); }
  // The posterior's mean (the first 64 channels), normalized, frame-major.
  lat->resize((std::size_t)l * kLatentDim);
  for (int ch = 0; ch < kLatentDim; ++ch) {
    const float m = P.mean[(std::size_t)ch], sd = P.std[(std::size_t)ch];
    for (int t = 0; t < l; ++t) {
      (*lat)[(std::size_t)t * kLatentDim + ch] =
          (z[(std::size_t)ch * l + t] - m) / sd;
    }
  }
  return true;
}

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
