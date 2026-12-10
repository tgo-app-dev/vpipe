#include "generative-models/vidu-s3/vidu-s3-audio.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace vpipe {
namespace genai {

using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

constexpr int kHead = 8000;          // 1/6 s of silence ahead of the body
constexpr int kHop = 960;            // samples a DAC latent / speech token
constexpr int kChunk = 24000;        // the body is whole 0.5 s
constexpr int kWindow = 25;          // DAC tokens a window
constexpr int kOverlap = 5;          // tokens of context each side
constexpr std::size_t kColBudget = std::size_t(64) << 20;   // bytes
constexpr std::size_t kScoreBudget = std::size_t(64) << 20;

// A host array in a Metal shared buffer (freed to the system, not kept in
// the heap's footprint).
struct HBuf {
  SharedBuffer b;
  float* p = nullptr;
  std::size_t n = 0;
};

bool
hbuf_(MetalCompute* mc, std::size_t n, HBuf* h)
{
  if (h->n >= n && h->p != nullptr) { return true; }
  h->b = mc->make_shared_buffer(std::max<std::size_t>(n, 64) * 4);
  h->p = h->b.empty() ? nullptr : (float*)h->b.contents();
  h->n = h->p != nullptr ? n : 0;
  return h->p != nullptr;
}

template <typename F>
void
par_(std::size_t n, F f)
{
  if (n == 0) { return; }
  if (n == 1) {
    f(std::size_t(0));
    return;
  }
  dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { f(i); });
}

float
gelu_(float x)
{
  return x * 0.5f * (1.0f + std::erf(x * (float)M_SQRT1_2));
}

// A Conv1d's weight (weight-normed or plain) [cout, cin * k] row-major.
struct Conv1 {
  int cin = 0, cout = 0, k = 1;
  HBuf w, b;
};

// The DAC encoder.
struct Dac {
  Conv1 conv0;
  struct Unit {
    HBuf a1, a2;   // snake alphas
    Conv1 c1, c2;
    int dil = 1;
  };
  struct Block {
    Unit u[3];
    HBuf a;
    Conv1 down;
    int stride = 1;
  };
  std::vector<Block> blocks;
  HBuf a_last;
  Conv1 last, proj;
  std::vector<float> mean, std;
  int dmodel = 0, width = 0;
};

// wav2vec2-base.
struct W2v {
  Conv1 conv[7];
  int kern[7] = {}, stride[7] = {};
  HBuf gn_w, gn_b;               // conv0's GroupNorm (a group a channel)
  HBuf fp_ln_w, fp_ln_b;         // feature projection LayerNorm (512)
  HBuf fp_w, fp_b;               // 768 x 512
  HBuf pos_w;                    // [16][48][128 * 48] (k major, then i)
  HBuf pos_b;
  int pos_k = 128, pos_g = 16;
  HBuf enc_ln_w, enc_ln_b;
  struct Layer {
    HBuf qkv_w, qkv_b;           // [2304, 768]
    HBuf o_w, o_b;
    HBuf ln1_w, ln1_b;
    HBuf f1_w, f1_b, f2_w, f2_b;
    HBuf ln2_w, ln2_b;
  };
  std::vector<Layer> layers;
  int hidden = 768, heads = 12, ffn = 3072;
};

}  // namespace

struct ViduS3AudioEncoder::Impl {
  MetalCompute* mc = nullptr;
  bool has_dac = false, has_w2v = false;
  Dac dac;
  W2v w2v;
  std::uint64_t held = 0;
  // Working buffers, grown as needed.
  HBuf x, y, z, col, s0, s1, s2, s3;
};

namespace {

struct Loader {
  WeightSet& ws;
  MetalCompute* mc;
  std::string err;
  std::uint64_t bytes = 0;

  bool raw(const std::string& n, relayvsr::RawTensor* t)
  {
    if (!relayvsr::read_raw(ws, mc, n, t)) {
      if (err.empty()) { err = fmt("vidu-s3 audio: '{}' did not read", n)(); }
      return false;
    }
    return true;
  }

  bool has(const std::string& n) { return ws.has(n); }

  bool vec(const std::string& n, std::size_t want, HBuf* h)
  {
    relayvsr::RawTensor t;
    if (!raw(n, &t)) { return false; }
    if (t.n != want) {
      if (err.empty()) {
        err = fmt("vidu-s3 audio: '{}' holds {} values, not {}", n, t.n,
                  want)();
      }
      return false;
    }
    if (!hbuf_(mc, want, h)) { return oom_(); }
    for (std::size_t i = 0; i < want; ++i) { h->p[i] = t.at(i); }
    bytes += h->b.byte_size();
    return true;
  }

  bool oom_()
  {
    if (err.empty()) { err = "vidu-s3 audio: out of memory"; }
    return false;
  }

  // A Conv1d: `pre`.weight, or weight_g / weight_v, or parametrizations'
  // original0 / original1 (w = g v / |v| over each output channel).
  bool conv(const std::string& pre, int cin, int cout, int k, bool bias,
            Conv1* c)
  {
    c->cin = cin;
    c->cout = cout;
    c->k = k;
    const std::size_t row = (std::size_t)cin * k;
    if (!hbuf_(mc, (std::size_t)cout * row, &c->w)) { return oom_(); }
    std::string gk, vk;
    if (has(pre + ".parametrizations.weight.original0")) {
      gk = pre + ".parametrizations.weight.original0";
      vk = pre + ".parametrizations.weight.original1";
    } else if (has(pre + ".weight_g")) {
      gk = pre + ".weight_g";
      vk = pre + ".weight_v";
    }
    relayvsr::RawTensor v, g;
    if (!raw(gk.empty() ? pre + ".weight" : vk, &v)) { return false; }
    if (v.n != (std::size_t)cout * row) {
      if (err.empty()) {
        err = fmt("vidu-s3 audio: '{}' is not a {}x{}x{} convolution", pre,
                  cout, cin, k)();
      }
      return false;
    }
    if (!gk.empty()) {
      if (!raw(gk, &g)) { return false; }
      if (g.n != (std::size_t)cout) {
        if (err.empty()) {
          err = fmt("vidu-s3 audio: '{}' is not one gain a channel", gk)();
        }
        return false;
      }
    }
    for (int o = 0; o < cout; ++o) {
      double nrm = 1.0, gain = 1.0;
      if (!gk.empty()) {
        double s = 0.0;
        for (std::size_t q = 0; q < row; ++q) {
          const double e = v.at((std::size_t)o * row + q);
          s += e * e;
        }
        nrm = std::sqrt(s);
        gain = g.at((std::size_t)o);
      }
      for (std::size_t q = 0; q < row; ++q) {
        const double e = v.at((std::size_t)o * row + q);
        c->w.p[(std::size_t)o * row + q] = (float)(gain * e / nrm);
      }
    }
    bytes += c->w.b.byte_size();
    if (bias) { return vec(pre + ".bias", (std::size_t)cout, &c->b); }
    return true;
  }
};

bool
load_dac_(Loader& L, const std::string& dir, Dac* d)
{
  std::ifstream f(std::filesystem::path(dir) / "config.json");
  if (!f) {
    L.err = "vidu-s3 audio: no config.json beside the DAC weights";
    return false;
  }
  const FlexData cfg = FlexData::from_json(f);
  if (!cfg.is_object()) {
    L.err = "vidu-s3 audio: the DAC config does not parse";
    return false;
  }
  const auto o = cfg.as_object();
  for (const char* k : {"encoder", "latents_mean", "latents_var"}) {
    if (!o.contains(k)) {
      L.err = fmt("vidu-s3 audio: the DAC config has no '{}'", k)();
      return false;
    }
  }
  const FlexData enc = o.at("encoder");
  const auto eo = enc.as_object();
  for (const char* k : {"latent_dim", "d_model", "strides"}) {
    if (!eo.contains(k)) {
      L.err = fmt("vidu-s3 audio: the DAC encoder config has no '{}'", k)();
      return false;
    }
  }
  const int sr = o.contains("sample_rate") ? (int)o.at("sample_rate").as_int()
                                           : 48000;
  const int ratio = o.contains("downsampling_ratio")
                        ? (int)o.at("downsampling_ratio").as_int()
                        : 960;
  const int io = o.contains("io_channels") ? (int)o.at("io_channels").as_int()
                                           : 2;
  const int latent = (int)eo.at("latent_dim").as_int();
  d->dmodel = (int)eo.at("d_model").as_int();
  std::vector<int> strides;
  {
    const FlexData s = eo.at("strides");
    for (const auto& v : s.as_array()) { strides.push_back((int)v.as_int()); }
  }
  int prod = 1;
  for (const int s : strides) { prod *= s; }
  if (sr != 48000 || ratio != kHop || prod != kHop || io != 2 ||
      latent != 2 * ViduS3AudioEncoder::kDacDim) {
    L.err = "vidu-s3 audio: the DAC is not the 48 kHz / 960 stereo encoder "
            "to 2 x 64 latents the avatar is conditioned on";
    return false;
  }
  const bool norm = o.contains("norm_latents") &&
                    o.at("norm_latents").as_bool();
  if (!norm) {
    L.err = "vidu-s3 audio: the DAC config does not normalize its latents";
    return false;
  }
  for (const char* k : {"latents_mean", "latents_var"}) {
    const FlexData a = o.at(k);
    std::vector<float>& dst = k[8] == 'm' ? d->mean : d->std;
    for (const auto& v : a.as_array()) {
      const float x = (float)v.as_real();
      dst.push_back(k[8] == 'm' ? x : std::sqrt(x));
    }
    if ((int)dst.size() != ViduS3AudioEncoder::kDacDim) {
      L.err = fmt("vidu-s3 audio: {} is not 64 values", k)();
      return false;
    }
  }
  const std::string e = "encoder.encoder.block.";
  int dm = d->dmodel;
  if (!L.conv(e + "0", 2, dm, 7, true, &d->conv0)) { return false; }
  d->blocks.resize(strides.size());
  for (std::size_t i = 0; i < strides.size(); ++i) {
    Dac::Block& b = d->blocks[i];
    b.stride = strides[i];
    const int half = dm;
    dm *= 2;
    const std::string p = fmt("{}{}.block.", e, i + 1)();
    const int dils[3] = {1, 3, 9};
    for (int j = 0; j < 3; ++j) {
      Dac::Unit& u = b.u[j];
      u.dil = dils[j];
      const std::string q = fmt("{}{}.block.", p, j)();
      if (!L.vec(q + "0.alpha", (std::size_t)half, &u.a1) ||
          !L.conv(q + "1", half, half, 7, true, &u.c1) ||
          !L.vec(q + "2.alpha", (std::size_t)half, &u.a2) ||
          !L.conv(q + "3", half, half, 1, true, &u.c2)) {
        return false;
      }
    }
    if (!L.vec(p + "3.alpha", (std::size_t)half, &b.a) ||
        !L.conv(p + "4", half, dm, 2 * b.stride, true, &b.down)) {
      return false;
    }
  }
  d->width = dm;
  const std::size_t n = strides.size() + 1;
  if (!L.vec(fmt("{}{}.alpha", e, n)(), (std::size_t)dm, &d->a_last) ||
      !L.conv(fmt("{}{}", e, n + 1)(), dm, dm, 3, true, &d->last)) {
    return false;
  }
  // proj_out is a plain 1x1 Conv1d.
  return L.conv("encoder.proj_out", dm, latent, 1, true, &d->proj);
}

bool
load_w2v_(Loader& L, W2v* w)
{
  const std::string p = "wav2vec2.";
  const int ks[7] = {10, 3, 3, 3, 3, 2, 2};
  const int ss[7] = {5, 2, 2, 2, 2, 2, 2};
  for (int i = 0; i < 7; ++i) {
    w->kern[i] = ks[i];
    w->stride[i] = ss[i];
    if (!L.conv(fmt("{}feature_extractor.conv_layers.{}.conv", p, i)(),
                i == 0 ? 1 : 512, 512, ks[i], false, &w->conv[i])) {
      return false;
    }
  }
  const std::string gn = p + "feature_extractor.conv_layers.0.layer_norm.";
  const std::string fp = p + "feature_projection.";
  if (!L.vec(gn + "weight", 512, &w->gn_w) ||
      !L.vec(gn + "bias", 512, &w->gn_b) ||
      !L.vec(fp + "layer_norm.weight", 512, &w->fp_ln_w) ||
      !L.vec(fp + "layer_norm.bias", 512, &w->fp_ln_b) ||
      !L.vec(fp + "projection.weight", 768 * 512, &w->fp_w) ||
      !L.vec(fp + "projection.bias", 768, &w->fp_b)) {
    return false;
  }
  // The positional convolution: weight_norm over dim 2 (a gain a tap),
  // 16 groups of 48; held [group][out][tap * 48 + in].
  {
    const std::string pc = p + "encoder.pos_conv_embed.conv.";
    relayvsr::RawTensor g, v;
    if (!L.raw(pc + "weight_g", &g) || !L.raw(pc + "weight_v", &v)) {
      return false;
    }
    const int K = w->pos_k, G = w->pos_g, C = 768, cg = C / G;
    if (g.n != (std::size_t)K || v.n != (std::size_t)C * cg * K) {
      L.err = "vidu-s3 audio: wav2vec2's positional convolution is not "
              "768 x 48 x 128";
      return false;
    }
    std::vector<double> nrm((std::size_t)K, 0.0);
    for (std::size_t q = 0; q < v.n; ++q) {
      const double e = v.at(q);
      nrm[q % K] += e * e;
    }
    if (!hbuf_(L.mc, (std::size_t)C * cg * K, &w->pos_w)) {
      return L.oom_();
    }
    for (int o = 0; o < C; ++o) {
      for (int i = 0; i < cg; ++i) {
        for (int k = 0; k < K; ++k) {
          const double e = v.at(((std::size_t)o * cg + i) * K + k);
          w->pos_w.p[(std::size_t)o * cg * K + (std::size_t)k * cg + i] =
              (float)(g.at((std::size_t)k) * e / std::sqrt(nrm[k]));
        }
      }
    }
    L.bytes += w->pos_w.b.byte_size();
    if (!L.vec(pc + "bias", 768, &w->pos_b)) { return false; }
  }
  if (!L.vec(p + "encoder.layer_norm.weight", 768, &w->enc_ln_w) ||
      !L.vec(p + "encoder.layer_norm.bias", 768, &w->enc_ln_b)) {
    return false;
  }
  for (int l = 0;; ++l) {
    const std::string q = fmt("{}encoder.layers.{}.", p, l)();
    if (!L.has(q + "attention.q_proj.weight")) { break; }
    W2v::Layer ly;
    const int H = 768;
    if (!hbuf_(L.mc, (std::size_t)3 * H * H, &ly.qkv_w) ||
        !hbuf_(L.mc, (std::size_t)3 * H, &ly.qkv_b)) {
      return L.oom_();
    }
    const char* nm[3] = {"q_proj", "k_proj", "v_proj"};
    for (int j = 0; j < 3; ++j) {
      HBuf tw, tb;
      if (!L.vec(fmt("{}attention.{}.weight", q, nm[j])(),
                 (std::size_t)H * H, &tw) ||
          !L.vec(fmt("{}attention.{}.bias", q, nm[j])(), (std::size_t)H,
                 &tb)) {
        return false;
      }
      L.bytes -= tw.b.byte_size() + tb.b.byte_size();
      std::memcpy(ly.qkv_w.p + (std::size_t)j * H * H, tw.p,
                  (std::size_t)H * H * 4);
      std::memcpy(ly.qkv_b.p + (std::size_t)j * H, tb.p, (std::size_t)H * 4);
    }
    L.bytes += ly.qkv_w.b.byte_size() + ly.qkv_b.b.byte_size();
    if (!L.vec(q + "attention.out_proj.weight", (std::size_t)H * H,
               &ly.o_w) ||
        !L.vec(q + "attention.out_proj.bias", (std::size_t)H, &ly.o_b) ||
        !L.vec(q + "layer_norm.weight", (std::size_t)H, &ly.ln1_w) ||
        !L.vec(q + "layer_norm.bias", (std::size_t)H, &ly.ln1_b) ||
        !L.vec(q + "feed_forward.intermediate_dense.weight",
               (std::size_t)3072 * H, &ly.f1_w) ||
        !L.vec(q + "feed_forward.intermediate_dense.bias", 3072, &ly.f1_b) ||
        !L.vec(q + "feed_forward.output_dense.weight", (std::size_t)H * 3072,
               &ly.f2_w) ||
        !L.vec(q + "feed_forward.output_dense.bias", (std::size_t)H,
               &ly.f2_b) ||
        !L.vec(q + "final_layer_norm.weight", (std::size_t)H, &ly.ln2_w) ||
        !L.vec(q + "final_layer_norm.bias", (std::size_t)H, &ly.ln2_b)) {
      return false;
    }
    w->layers.push_back(std::move(ly));
  }
  if (w->layers.size() != 12) {
    L.err = fmt("vidu-s3 audio: wav2vec2 has {} layers, not base's 12",
                w->layers.size())();
    return false;
  }
  return true;
}

// ---- host ops ---------------------------------------------------------------

// y [cout, lout] = conv1d(x [cin, lin]) (+ bias), zero padding `pad`.
bool
conv1d_(ViduS3AudioEncoder::Impl& P, const Conv1& c, const float* x,
        int lin, int stride, int pad, int dil, float* y, int* lout_out)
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
                                 kColBudget / ((std::size_t)K * 4)));
    if (!hbuf_(P.mc, (std::size_t)K * tile, &P.col)) { return false; }
    for (int t0 = 0; t0 < lout; t0 += tile) {
      const int nt = std::min(tile, lout - t0);
      float* col = P.col.p;
      par_((std::size_t)c.cin, [&](std::size_t ci) {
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
  if (c.b.p != nullptr) {
    par_((std::size_t)c.cout, [&](std::size_t o) {
      float* r = y + o * (std::size_t)lout;
      const float b = c.b.p[o];
      for (int j = 0; j < lout; ++j) { r[j] += b; }
    });
  }
  return true;
}

// x [c, l] := snake(x) in place (or into y).
void
snake_(const HBuf& alpha, const float* x, float* y, int c, int l)
{
  par_((std::size_t)c, [&](std::size_t ch) {
    const float a = alpha.p[ch];
    const float inv = 1.0f / (a + 1e-9f);
    const float* xr = x + ch * (std::size_t)l;
    float* yr = y + ch * (std::size_t)l;
    float t[1024];
    for (int j0 = 0; j0 < l; j0 += 1024) {
      const int n = std::min(1024, l - j0);
      for (int j = 0; j < n; ++j) { t[j] = a * xr[j0 + j]; }
      vvsinf(t, t, &n);
      for (int j = 0; j < n; ++j) {
        yr[j0 + j] = xr[j0 + j] + inv * (t[j] * t[j]);
      }
    }
  });
}

// One DAC encode of planar [2, n] (n a multiple of 960); out [64, n/960].
bool
dac_once_(ViduS3AudioEncoder::Impl& P, const float* pcm, int n, float* out)
{
  const Dac& D = P.dac;
  const std::size_t most = (std::size_t)D.dmodel * n + 4096;
  if (!hbuf_(P.mc, most, &P.x) || !hbuf_(P.mc, most, &P.y) ||
      !hbuf_(P.mc, most, &P.z)) {
    return false;
  }
  float *x = P.x.p, *y = P.y.p, *z = P.z.p;
  int l = n, lo = 0;
  if (!conv1d_(P, D.conv0, pcm, l, 1, 3, 1, x, &lo)) { return false; }
  int c = D.dmodel;
  for (const Dac::Block& b : D.blocks) {
    for (const Dac::Unit& u : b.u) {
      snake_(u.a1, x, y, c, l);
      if (!conv1d_(P, u.c1, y, l, 1, 3 * u.dil, u.dil, z, &lo)) {
        return false;
      }
      snake_(u.a2, z, z, c, l);
      if (!conv1d_(P, u.c2, z, l, 1, 0, 1, y, &lo)) { return false; }
      const std::size_t e = (std::size_t)c * l;
      par_((e + 65535) / 65536, [&](std::size_t q) {
        const std::size_t a = q * 65536, b2 = std::min(e, a + 65536);
        for (std::size_t i = a; i < b2; ++i) { x[i] += y[i]; }
      });
    }
    snake_(b.a, x, y, c, l);
    const int s = b.stride;
    if (!conv1d_(P, b.down, y, l, s, (s + 1) / 2, 1, x, &lo)) {
      return false;
    }
    l = lo;
    c *= 2;
  }
  snake_(D.a_last, x, y, c, l);
  if (!conv1d_(P, D.last, y, l, 1, 1, 1, x, &lo) ||
      !conv1d_(P, D.proj, x, l, 1, 0, 1, y, &lo)) {
    return false;
  }
  // The first 64 rows, normalized.
  const int Z = ViduS3AudioEncoder::kDacDim;
  for (int ch = 0; ch < Z; ++ch) {
    for (int j = 0; j < l; ++j) {
      out[(std::size_t)ch * l + j] =
          (y[(std::size_t)ch * l + j] - D.mean[ch]) / D.std[ch];
    }
  }
  return true;
}

void
layer_norm_rows_(float* x, int rows, int c, const float* w, const float* b)
{
  par_((std::size_t)rows, [&](std::size_t r) {
    float* xr = x + r * (std::size_t)c;
    double m = 0.0;
    for (int j = 0; j < c; ++j) { m += xr[j]; }
    m /= c;
    double v = 0.0;
    for (int j = 0; j < c; ++j) {
      const double d = xr[j] - m;
      v += d * d;
    }
    v /= c;
    const float mf = (float)m;
    const float rs = (float)(1.0 / std::sqrt(v + 1e-5));
    for (int j = 0; j < c; ++j) { xr[j] = (xr[j] - mf) * rs * w[j] + b[j]; }
  });
}

// y [rows, n] = x [rows, k] W^T + b.
void
linear_(const float* x, int rows, int k, const HBuf& w, const HBuf& b,
        int n, float* y)
{
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, n, k, 1.0f, x,
              k, w.p, k, 0.0f, y, n);
  par_((std::size_t)rows, [&](std::size_t r) {
    float* yr = y + r * (std::size_t)n;
    for (int j = 0; j < n; ++j) { yr[j] += b.p[j]; }
  });
}

int
w2v_len_(int n, const W2v& w)
{
  for (int i = 0; i < 7; ++i) { n = (n - w.kern[i]) / w.stride[i] + 1; }
  return std::max(n, 0);
}

// The release's windowed-sinc 48 kHz -> 16 kHz (orig 3, new 1, rolloff
// 0.99, width 6): the kernel computed in f32 as torch computes it.
void
sinc_down3_(const float* x, int n, std::vector<float>* out)
{
  constexpr int kW = 19;   // ceil(6 * 3 / 0.99)
  constexpr int kTaps = 2 * kW + 3;
  float ker[kTaps];
  const float pi = (float)M_PI;
  for (int i = 0; i < kTaps; ++i) {
    float t = (float)(i - kW) / 3.0f;
    t = t * 0.99f;
    t = std::min(6.0f, std::max(-6.0f, t));
    float win = std::cos(t * pi / 6.0f / 2.0f);
    win = win * win;
    t = t * pi;
    const float k = t == 0.0f ? 1.0f : std::sin(t) / t;
    ker[i] = k * win * (float)(0.99 / 3.0);
  }
  const int m = (n + 2) / 3;
  out->assign((std::size_t)m, 0.0f);
  for (int j = 0; j < m; ++j) {
    double s = 0.0;
    for (int k = 0; k < kTaps; ++k) {
      const int q = 3 * j + k - kW;
      if (q >= 0 && q < n) { s += (double)x[q] * ker[k]; }
    }
    (*out)[(std::size_t)j] = (float)s;
  }
}

}  // namespace

ViduS3AudioEncoder::~ViduS3AudioEncoder() = default;

int
ViduS3AudioEncoder::tokens(double duration)
{
  return kHead / kHop + (int)std::llround(duration * 2.0) * (kChunk / kHop);
}

std::unique_ptr<ViduS3AudioEncoder>
ViduS3AudioEncoder::load(std::shared_ptr<WeightSet> dac,
                         const std::string& dac_dir,
                         std::shared_ptr<WeightSet> w2v, MetalCompute* mc,
                         std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return std::unique_ptr<ViduS3AudioEncoder>{};
  };
  if (mc == nullptr || (!dac && !w2v)) {
    return fail("vidu-s3 audio: no weights");
  }
  std::unique_ptr<ViduS3AudioEncoder> m(new ViduS3AudioEncoder());
  m->_dac_ws = dac;
  m->_w2v_ws = w2v;
  m->_p = std::make_unique<Impl>();
  Impl& P = *m->_p;
  P.mc = mc;
  if (dac) {
    Loader L{*dac, mc, {}, 0};
    if (!load_dac_(L, dac_dir, &P.dac)) { return fail(L.err); }
    P.held += L.bytes;
    P.has_dac = true;
  }
  if (w2v) {
    Loader L{*w2v, mc, {}, 0};
    if (!load_w2v_(L, &P.w2v)) { return fail(L.err); }
    P.held += L.bytes;
    P.has_w2v = true;
  }
  return m;
}

std::uint64_t
ViduS3AudioEncoder::held_bytes() const noexcept
{
  return _p->held;
}

bool
ViduS3AudioEncoder::dac_encode(const float* pcm, int n,
                               std::vector<float>* out, std::string* err)
{
  Impl& P = *_p;
  if (!P.has_dac || n <= 0 || n % kHop != 0) {
    if (err != nullptr) {
      *err = "vidu-s3 audio: no DAC, or not a whole number of latents";
    }
    return false;
  }
  out->assign((std::size_t)kDacDim * (n / kHop), 0.0f);
  if (!dac_once_(P, pcm, n, out->data())) {
    if (err != nullptr) { *err = "vidu-s3 audio: out of memory"; }
    return false;
  }
  return true;
}

bool
ViduS3AudioEncoder::speech(const float* pcm, int n, std::vector<float>* out,
                           std::string* err)
{
  Impl& P = *_p;
  const W2v& W = P.w2v;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!P.has_w2v || n <= 0) { return fail("vidu-s3 audio: no wav2vec2"); }
  const int target = std::max(1, (int)std::lround((double)n / 48000.0 * 50));
  // Mono, 16 kHz, padded for the conv stack to give `target` frames.
  std::vector<float> mono((std::size_t)n), a;
  for (int i = 0; i < n; ++i) {
    mono[(std::size_t)i] = (pcm[i] + pcm[(std::size_t)n + i]) / 2.0f;
  }
  sinc_down3_(mono.data(), n, &a);
  {
    int cur = w2v_len_((int)a.size(), W);
    if (cur < target) {
      int lo = (int)a.size();
      int hi = lo + (target - cur) * W.stride[0];
      while (w2v_len_(hi, W) < target) { hi += W.stride[0]; }
      while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (w2v_len_(mid, W) >= target) {
          hi = mid;
        } else {
          lo = mid;
        }
      }
      a.resize((std::size_t)hi, 0.0f);
    }
  }
  // Zero mean, unit variance (the feature extractor).
  {
    double m = 0.0;
    for (const float v : a) { m += v; }
    m /= (double)a.size();
    double var = 0.0;
    for (const float v : a) { var += ((double)v - m) * ((double)v - m); }
    var /= (double)a.size();
    const float mf = (float)m;
    const float d = std::sqrt((float)var + 1e-7f);
    for (float& v : a) { v = (v - mf) / d; }
  }
  // The conv stack, [512, t] channel-major.
  int l = (int)a.size(), lo = 0;
  const std::size_t most = (std::size_t)512 * (l / 5 + 2);
  if (!hbuf_(P.mc, most, &P.x) || !hbuf_(P.mc, most, &P.y)) {
    return fail("vidu-s3 audio: out of memory");
  }
  float *x = P.x.p, *y = P.y.p;
  if (!conv1d_(P, W.conv[0], a.data(), l, W.stride[0], 0, 1, x, &lo)) {
    return fail("vidu-s3 audio: out of memory");
  }
  l = lo;
  par_(512, [&](std::size_t ch) {
    float* r = x + ch * (std::size_t)l;
    double m = 0.0;
    for (int j = 0; j < l; ++j) { m += r[j]; }
    m /= l;
    double v = 0.0;
    for (int j = 0; j < l; ++j) { v += (r[j] - m) * (r[j] - m); }
    v /= l;
    const float mf = (float)m, rs = (float)(1.0 / std::sqrt(v + 1e-5));
    const float g = W.gn_w.p[ch], b = W.gn_b.p[ch];
    for (int j = 0; j < l; ++j) { r[j] = gelu_((r[j] - mf) * rs * g + b); }
  });
  for (int i = 1; i < 7; ++i) {
    if (!conv1d_(P, W.conv[i], x, l, W.stride[i], 0, 1, y, &lo)) {
      return fail("vidu-s3 audio: out of memory");
    }
    l = lo;
    const std::size_t e = (std::size_t)512 * l;
    par_((e + 65535) / 65536, [&](std::size_t q) {
      const std::size_t a0 = q * 65536, b0 = std::min(e, a0 + 65536);
      for (std::size_t j = a0; j < b0; ++j) { y[j] = gelu_(y[j]); }
    });
    std::swap(x, y);
  }
  const int T = l, H = W.hidden;
  if (T < target) {
    return fail(fmt("vidu-s3 audio: wav2vec2 made {} frames < {}", T,
                    target)());
  }
  // Rows: LayerNorm(512) -> 768.
  if (!hbuf_(P.mc, (std::size_t)T * 512, &P.s0) ||
      !hbuf_(P.mc, (std::size_t)T * H, &P.s1) ||
      !hbuf_(P.mc, (std::size_t)T * 3 * H, &P.s2) ||
      !hbuf_(P.mc, (std::size_t)T * W.ffn, &P.s3)) {
    return fail("vidu-s3 audio: out of memory");
  }
  float* rows = P.s0.p;
  vDSP_mtrans(x, 1, rows, 1, (vDSP_Length)T, 512);
  layer_norm_rows_(rows, T, 512, W.fp_ln_w.p, W.fp_ln_b.p);
  float* h = P.s1.p;
  linear_(rows, T, 512, W.fp_w, W.fp_b, H, h);
  // + gelu(grouped positional conv), LayerNorm.
  {
    const int G = W.pos_g, cg = H / G, K = W.pos_k, KK = K * cg;
    float* pos = P.s3.p;   // [T, H]
    const int tile = (int)std::max<std::size_t>(
        1, std::min<std::size_t>((std::size_t)T,
                                 kColBudget / ((std::size_t)KK * 4)));
    if (!hbuf_(P.mc, (std::size_t)KK * tile, &P.col)) {
      return fail("vidu-s3 audio: out of memory");
    }
    for (int g = 0; g < G; ++g) {
      for (int t0 = 0; t0 < T; t0 += tile) {
        const int nt = std::min(tile, T - t0);
        float* col = P.col.p;
        par_((std::size_t)nt, [&](std::size_t j) {
          float* cr = col + j * (std::size_t)KK;
          for (int k = 0; k < K; ++k) {
            const int s = t0 + (int)j + k - K / 2;
            float* d = cr + (std::size_t)k * cg;
            if (s >= 0 && s < T) {
              std::memcpy(d, h + (std::size_t)s * H + (std::size_t)g * cg,
                          (std::size_t)cg * 4);
            } else {
              std::memset(d, 0, (std::size_t)cg * 4);
            }
          }
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nt, cg, KK,
                    1.0f, col, KK, W.pos_w.p + (std::size_t)g * cg * KK, KK,
                    0.0f, pos + (std::size_t)t0 * H + (std::size_t)g * cg, H);
      }
    }
    par_((std::size_t)T, [&](std::size_t t) {
      float* hr = h + t * (std::size_t)H;
      const float* pr = pos + t * (std::size_t)H;
      for (int j = 0; j < H; ++j) { hr[j] += gelu_(pr[j] + W.pos_b.p[j]); }
    });
    layer_norm_rows_(h, T, H, W.enc_ln_w.p, W.enc_ln_b.p);
  }
  // The post-norm layers.
  const int nh = W.heads, D = H / nh;
  const float scale = 1.0f / std::sqrt((float)D);
  const int band = (int)std::max<std::size_t>(
      1, std::min<std::size_t>((std::size_t)T,
                               kScoreBudget / ((std::size_t)T * 4)));
  if (!hbuf_(P.mc, (std::size_t)band * T, &P.col) ||
      !hbuf_(P.mc, (std::size_t)T * H, &P.z)) {
    return fail("vidu-s3 audio: out of memory");
  }
  float* qkv = P.s2.p;
  float* att = P.z.p;
  float* ff = P.s3.p;
  for (const W2v::Layer& ly : W.layers) {
    linear_(h, T, H, ly.qkv_w, ly.qkv_b, 3 * H, qkv);
    for (int hd = 0; hd < nh; ++hd) {
      const float* q = qkv + (std::size_t)hd * D;
      const float* k = qkv + (std::size_t)H + (std::size_t)hd * D;
      const float* v = qkv + (std::size_t)2 * H + (std::size_t)hd * D;
      for (int r0 = 0; r0 < T; r0 += band) {
        const int nr = std::min(band, T - r0);
        float* S = P.col.p;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nr, T, D, scale,
                    q + (std::size_t)r0 * 3 * H, 3 * H, k, 3 * H, 0.0f, S,
                    T);
        par_((std::size_t)nr, [&](std::size_t r) {
          float* sr = S + r * (std::size_t)T;
          float mx = sr[0];
          for (int j = 1; j < T; ++j) { mx = std::max(mx, sr[j]); }
          double sum = 0.0;
          for (int j = 0; j < T; ++j) {
            sr[j] = std::exp(sr[j] - mx);
            sum += sr[j];
          }
          const float inv = (float)(1.0 / sum);
          for (int j = 0; j < T; ++j) { sr[j] *= inv; }
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nr, D, T,
                    1.0f, S, T, v, 3 * H, 0.0f,
                    att + (std::size_t)r0 * H + (std::size_t)hd * D, H);
      }
    }
    linear_(att, T, H, ly.o_w, ly.o_b, H, qkv);
    par_((std::size_t)T, [&](std::size_t t) {
      float* hr = h + t * (std::size_t)H;
      const float* ar = qkv + t * (std::size_t)H;
      for (int j = 0; j < H; ++j) { hr[j] += ar[j]; }
    });
    layer_norm_rows_(h, T, H, ly.ln1_w.p, ly.ln1_b.p);
    linear_(h, T, H, ly.f1_w, ly.f1_b, W.ffn, ff);
    const std::size_t e = (std::size_t)T * W.ffn;
    par_((e + 65535) / 65536, [&](std::size_t q) {
      const std::size_t a0 = q * 65536, b0 = std::min(e, a0 + 65536);
      for (std::size_t j = a0; j < b0; ++j) { ff[j] = gelu_(ff[j]); }
    });
    linear_(ff, T, W.ffn, ly.f2_w, ly.f2_b, H, qkv);
    par_((std::size_t)T, [&](std::size_t t) {
      float* hr = h + t * (std::size_t)H;
      const float* ar = qkv + t * (std::size_t)H;
      for (int j = 0; j < H; ++j) { hr[j] += ar[j]; }
    });
    layer_norm_rows_(h, T, H, ly.ln2_w.p, ly.ln2_b.p);
  }
  // [768, target]: the first `target` rows, channel-major.
  out->assign((std::size_t)H * target, 0.0f);
  for (int t = 0; t < target; ++t) {
    for (int j = 0; j < H; ++j) {
      (*out)[(std::size_t)j * target + t] = h[(std::size_t)t * H + j];
    }
  }
  return true;
}

bool
ViduS3AudioEncoder::encode(const float* pcm, int n, double duration,
                           std::vector<float>* dac,
                           std::vector<float>* speech_out, std::string* err)
{
  Impl& P = *_p;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!P.has_dac || !P.has_w2v) {
    return fail("vidu-s3 audio: the DAC and wav2vec2 are both needed");
  }
  const double halves = duration * 2.0;
  if (duration <= 0.0 || std::fabs(halves - std::round(halves)) > 1e-6) {
    return fail("vidu-s3 audio: the duration is not whole half seconds");
  }
  // [head | body], the body the clip cut or padded to whole 0.5 s, clamped.
  const int body = (int)std::llround(halves) * kChunk;
  const int total = kHead + body;
  std::vector<float> all((std::size_t)2 * total, 0.0f);
  for (int ch = 0; ch < 2; ++ch) {
    const int m = std::min(n, body);
    for (int i = 0; i < m; ++i) {
      all[(std::size_t)ch * total + kHead + i] =
          std::min(1.0f, std::max(-1.0f, pcm[(std::size_t)ch * n + i]));
    }
  }
  const int T = tokens(duration);
  dac->assign((std::size_t)kDacDim * T, 0.0f);
  std::vector<float> win, lat;
  auto put = [&](const std::vector<float>& l, int len, int from, int to,
                 int n_take) {
    for (int c = 0; c < kDacDim; ++c) {
      for (int j = 0; j < n_take; ++j) {
        (*dac)[(std::size_t)c * T + to + j] =
            l[(std::size_t)c * len + from + j];
      }
    }
  };
  // The head alone.
  {
    win.assign((std::size_t)2 * kHead, 0.0f);
    // 8000 samples are not whole latents: the encoder's strides floor it
    // to 8 (as the release's does).
    const Dac& D = P.dac;
    (void)D;
    lat.assign((std::size_t)kDacDim * (kHead / kHop), 0.0f);
    if (!dac_once_(P, win.data(), kHead, lat.data())) {
      return fail("vidu-s3 audio: out of memory");
    }
    put(lat, kHead / kHop, 0, 0, kHead / kHop);
  }
  // The body, a window at a time.
  const int btok = body / kHop;
  for (int start = 0; start < btok; start += kWindow) {
    const int stop = std::min(btok, start + kWindow);
    const int left = std::max(0, (start - kOverlap) * kHop);
    const int right = std::min(body, (stop + kOverlap) * kHop);
    const int len = right - left;
    win.assign((std::size_t)2 * len, 0.0f);
    for (int ch = 0; ch < 2; ++ch) {
      std::memcpy(win.data() + (std::size_t)ch * len,
                  all.data() + (std::size_t)ch * total + kHead + left,
                  (std::size_t)len * 4);
    }
    const int lt = len / kHop;
    lat.assign((std::size_t)kDacDim * lt, 0.0f);
    if (!dac_once_(P, win.data(), len, lat.data())) {
      return fail("vidu-s3 audio: out of memory");
    }
    put(lat, lt, start - left / kHop, kHead / kHop + start, stop - start);
  }
  std::vector<float> sp;
  if (!speech(all.data(), total, &sp, err)) { return false; }
  if ((int)(sp.size() / kSpeechDim) != T) {
    return fail(fmt("vidu-s3 audio: {} speech rows for {} latents",
                    sp.size() / kSpeechDim, T)());
  }
  *speech_out = std::move(sp);
  return true;
}

std::uint64_t
ViduS3AudioEncoder::working_bytes(double duration)
{
  // DAC: three [128, window] planes and the column tile; wav2vec2: the
  // conv stack's two [512, t] planes (t ~ samples / 5 at 16 kHz), the
  // rows ([T, 512], [T, 768], [T, 2304], [T, 3072], [T, 768]), the score
  // band; the host copies of the clip.
  const double total = kHead + std::ceil(duration * 2.0) * kChunk;
  const double win = (kWindow + 2 * kOverlap) * kHop;
  const double dac = 3.0 * 128 * win * 4;
  const double n16 = total / 3.0;
  const double conv = 2.0 * 512 * (n16 / 5 + 2) * 4;
  const double T = total / kHop + 2;
  const double rows = T * (512 + 768 + 2304 + 3072 + 768) * 4;
  const double band =
      std::min<double>(kScoreBudget, std::max(1.0, T) * T * 4);
  const double host = total * 4 * (2 + 1 + 1.0 / 3 * 2);
  return (std::uint64_t)(dac + conv + rows + std::max<double>(kColBudget,
                                                              band) +
                         host);
}

}  // namespace genai
}  // namespace vpipe
