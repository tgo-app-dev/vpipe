#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/vpipe-format.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/vidu-s3/vidu-s3-profile.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace vpipe {
namespace genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::ComputeLibrary;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

// Wan2.2's latent statistics (wan2_2.py), kept as the release keeps them:
// bf16, the inverse std computed from the rounded std and rounded again.
constexpr float kWanMean[48] = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f,  0.1838f,
    0.1557f,  -0.1382f, 0.0542f,  0.2813f,  0.0891f,  0.1570f,  -0.0098f,
    0.0375f,  -0.1825f, -0.2246f, -0.1207f, -0.0698f, 0.5109f,  0.2665f,
    -0.2108f, -0.2158f, 0.2502f,  -0.2055f, -0.0322f, 0.1109f,  0.1567f,
    -0.0729f, 0.0899f,  -0.2799f, -0.1230f, -0.0313f, -0.1649f, 0.0117f,
    0.0723f,  -0.2839f, -0.2083f, -0.0520f, 0.3748f,  0.0152f,  0.1957f,
    0.1433f,  -0.2944f, 0.3573f,  -0.0548f, -0.1681f, -0.0667f};
constexpr float kWanStd[48] = {
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
    0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
    0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
    0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
    0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f};

float
bf16r_(float f)
{
  return relayvsr::from_bf16(relayvsr::to_bf16(f));
}

// `f32`: the statistics in f32, the inverse std 1 / std in f32 -- how
// MAGI-2's release (vae2_2.py run in float32) whitens.
double
wan_mean_(int c, bool f32 = false)
{
  return f32 ? (double)kWanMean[c] : (double)bf16r_(kWanMean[c]);
}

double
wan_inv_(int c, bool f32 = false)
{
  return f32 ? (double)(1.0f / kWanStd[c])
             : (double)bf16r_(1.0f / bf16r_(kWanStd[c]));
}

// ---- the kernels' parameter blocks (vidu_vae.metal) ----

struct ConvP {
  int ti, hi, wi, to, ho, wo, cin, cout, xs, kt, kh, kw, ts, ss, tp, sp,
      up, nc, k, kp, m, add, ilv, bias;
};

struct RmsP {
  int rows, c, silu, out_half;
};

struct PatchP {
  int n, h, w, ts, t0;
};

struct ShortP {
  int ti, hi, wi, cin, to, ho, wo, cout, ft, fs, tpad, drop;
};

struct KeepP {
  int  nk, n;
  long fsz;
};

struct KvP {
  int n, c, np;
};

struct SmP {
  int   n;
  float scale;
};

constexpr std::size_t kScoreBudget = std::size_t(256) << 20;

int
round64_(int v)
{
  return (v + 63) / 64 * 64;
}

// ---- the network, shapes first ---------------------------------------------

struct Conv {
  int cin = 0, cout = 0, kt = 1, kh = 1, kw = 1, kp = 0;
  int cache = -1;   // the carried-frames slot of a causal convolution
  SharedBuffer w, b;
};

struct Res {
  int cin = 0, cout = 0;
  Conv sc, c1, c2;
  SharedBuffer g1, g2;
  bool has_sc() const noexcept { return cin != cout; }
};

struct Attn {
  int c = 0;
  SharedBuffer g;
  Conv qkv, proj;
};

struct EncStage {
  int cin = 0, cout = 0;
  bool down = false, tdown = false;
  Res res[2];
  Conv dconv, tconv;
};

struct DecStage {
  int cin = 0, cout = 0;
  bool up = false, tup = false;
  Res res[3];
  Conv uconv, tconv;
};

struct Encoder {
  int dim = 0, ncache = 0;
  Conv conv1;
  EncStage st[4];
  Res m0, m2;
  Attn attn;
  SharedBuffer head_g;
  Conv head;   // head.2, conv1[:48] and the whitening, folded
};

struct Decoder {
  int base = 0, ncache = 0;
  Conv conv2;   // the un-whitening folded in
  Conv conv1;
  Res m0, m2;
  Attn attn;
  DecStage st[4];
  SharedBuffer head_g;
  Conv head;
};

void
shape_(Conv* c, int cin, int cout, int kt, int kh, int kw, int* ncache)
{
  c->cin = cin;
  c->cout = cout;
  c->kt = kt;
  c->kh = kh;
  c->kw = kw;
  c->kp = round64_(kt * kh * kw * cin);
  if (ncache != nullptr) { c->cache = (*ncache)++; }
}

void
res_shape_(Res* r, int cin, int cout, int* ncache)
{
  r->cin = cin;
  r->cout = cout;
  if (cin != cout) { shape_(&r->sc, cin, cout, 1, 1, 1, nullptr); }
  shape_(&r->c1, cin, cout, 3, 3, 3, ncache);
  shape_(&r->c2, cout, cout, 3, 3, 3, ncache);
}

void
attn_shape_(Attn* a, int c)
{
  a->c = c;
  shape_(&a->qkv, c, 3 * c, 1, 1, 1, nullptr);
  shape_(&a->proj, c, c, 1, 1, 1, nullptr);
}

Encoder
make_encoder_(int d)
{
  Encoder e;
  e.dim = d;
  const int dims[5] = {d, d, 2 * d, 4 * d, 4 * d};
  shape_(&e.conv1, 12, d, 3, 3, 3, &e.ncache);
  for (int i = 0; i < 4; ++i) {
    EncStage& s = e.st[i];
    s.cin = dims[i];
    s.cout = dims[i + 1];
    s.down = i < 3;
    s.tdown = i == 1 || i == 2;
    res_shape_(&s.res[0], s.cin, s.cout, &e.ncache);
    res_shape_(&s.res[1], s.cout, s.cout, &e.ncache);
    if (s.down) { shape_(&s.dconv, s.cout, s.cout, 1, 3, 3, nullptr); }
    if (s.tdown) { shape_(&s.tconv, s.cout, s.cout, 3, 1, 1, &e.ncache); }
  }
  res_shape_(&e.m0, 4 * d, 4 * d, &e.ncache);
  attn_shape_(&e.attn, 4 * d);
  res_shape_(&e.m2, 4 * d, 4 * d, &e.ncache);
  shape_(&e.head, 4 * d, MetalViduS3Vae::kLatent, 3, 3, 3, &e.ncache);
  return e;
}

Decoder
make_decoder_(int base)
{
  Decoder d;
  d.base = base;
  const int dims[5] = {4 * base, 4 * base, 4 * base, 2 * base, base};
  const int Z = MetalViduS3Vae::kLatent;
  shape_(&d.conv2, Z, Z, 1, 1, 1, nullptr);
  shape_(&d.conv1, Z, dims[0], 3, 3, 3, &d.ncache);
  res_shape_(&d.m0, dims[0], dims[0], &d.ncache);
  attn_shape_(&d.attn, dims[0]);
  res_shape_(&d.m2, dims[0], dims[0], &d.ncache);
  for (int i = 0; i < 4; ++i) {
    DecStage& s = d.st[i];
    s.cin = dims[i];
    s.cout = dims[i + 1];
    s.up = i < 3;
    s.tup = i < 2;
    res_shape_(&s.res[0], s.cin, s.cout, &d.ncache);
    res_shape_(&s.res[1], s.cout, s.cout, &d.ncache);
    res_shape_(&s.res[2], s.cout, s.cout, &d.ncache);
    if (s.up) { shape_(&s.uconv, s.cout, s.cout, 1, 3, 3, nullptr); }
    if (s.tup) {
      shape_(&s.tconv, s.cout, 2 * s.cout, 3, 1, 1, &d.ncache);
    }
  }
  shape_(&d.head, base, 12, 3, 3, 3, &d.ncache);
  return d;
}

// ---- reading the weights ----------------------------------------------------

using KeyFn = std::function<std::string(const std::string&)>;

struct Reader {
  WeightSet& ws;
  MetalCompute* mc;
  KeyFn key;
  std::string err;
  std::uint64_t bytes = 0;

  bool raw(const std::string& nm, relayvsr::RawTensor* t)
  {
    if (!relayvsr::read_raw(ws, mc, key(nm), t)) {
      if (err.empty()) {
        err = fmt("vidu-s3 vae: '{}' did not read", key(nm))();
      }
      return false;
    }
    return true;
  }

  SharedBuffer vec(const std::string& nm, int n)
  {
    relayvsr::RawTensor t;
    if (!raw(nm, &t)) { return SharedBuffer{}; }
    if ((int)t.n != n) {
      if (err.empty()) {
        err = fmt("vidu-s3 vae: '{}' holds {} values, not {}", key(nm), t.n,
                  n)();
      }
      return SharedBuffer{};
    }
    std::vector<float> v(t.n);
    for (std::size_t i = 0; i < t.n; ++i) { v[i] = t.at(i); }
    SharedBuffer b = relayvsr::upload_f32(mc, v);
    bytes += b.byte_size();
    return b;
  }

  // A convolution's weight [cout, cin, (kt,) kh, kw] -> half [cout, kp],
  // column ((dt * kh + dy) * kw + dx) * cin + c; through `fold` (row o of
  // the folded weight from the file's rows) when given.
  bool conv(const std::string& nm, Conv* c)
  {
    relayvsr::RawTensor t;
    if (!raw(nm + ".weight", &t)) { return false; }
    const auto& s = t.shape;
    const int taps = c->kt * c->kh * c->kw;
    std::size_t want = (std::size_t)c->cout * c->cin * taps;
    if (s.empty() || (int)s[0] != c->cout || s.size() < 2 ||
        (int)s[1] != c->cin || t.n != want) {
      if (err.empty()) {
        err = fmt("vidu-s3 vae: '{}' is not a {}x{}x{}x{}x{} convolution",
                  key(nm + ".weight"), c->cout, c->cin, c->kt, c->kh,
                  c->kw)();
      }
      return false;
    }
    std::vector<double> w(want);
    for (std::size_t i = 0; i < want; ++i) { w[i] = t.at(i); }
    std::vector<double> b;
    {
      relayvsr::RawTensor bt;
      if (!raw(nm + ".bias", &bt) || (int)bt.n != c->cout) {
        if (err.empty()) {
          err = fmt("vidu-s3 vae: '{}.bias' is not {} values",
                    key(nm), c->cout)();
        }
        return false;
      }
      b.resize(bt.n);
      for (std::size_t i = 0; i < bt.n; ++i) { b[i] = bt.at(i); }
    }
    return put(c, w, b);
  }

  // `w` [cout, cin, taps] in the file's order, `b` [cout].
  bool put(Conv* c, const std::vector<double>& w,
           const std::vector<double>& b)
  {
    const int taps = c->kt * c->kh * c->kw;
    c->w = mc->make_shared_buffer((std::size_t)c->cout * c->kp * 2);
    if (c->w.empty()) {
      if (err.empty()) { err = "vidu-s3 vae: out of memory"; }
      return false;
    }
    auto* d = (std::uint16_t*)c->w.contents();
    std::memset(d, 0, (std::size_t)c->cout * c->kp * 2);
    for (int o = 0; o < c->cout; ++o) {
      for (int ci = 0; ci < c->cin; ++ci) {
        for (int tap = 0; tap < taps; ++tap) {
          const double v =
              w[((std::size_t)o * c->cin + ci) * taps + (std::size_t)tap];
          d[(std::size_t)o * c->kp + (std::size_t)tap * c->cin + ci] =
              relayvsr::to_f16((float)v);
        }
      }
    }
    std::vector<float> bf(b.begin(), b.end());
    c->b = relayvsr::upload_f32(mc, bf);
    bytes += c->w.byte_size() + c->b.byte_size();
    return !c->b.empty();
  }

  bool res(const std::string& nm, Res* r)
  {
    if (r->has_sc() && !conv(nm + ".shortcut", &r->sc)) { return false; }
    r->g1 = vec(nm + ".residual.0.gamma", r->cin);
    r->g2 = vec(nm + ".residual.3.gamma", r->cout);
    return !r->g1.empty() && !r->g2.empty() &&
           conv(nm + ".residual.2", &r->c1) &&
           conv(nm + ".residual.6", &r->c2);
  }

  bool attn(const std::string& nm, Attn* a)
  {
    a->g = vec(nm + ".norm.gamma", a->c);
    return !a->g.empty() && conv(nm + ".to_qkv", &a->qkv) &&
           conv(nm + ".proj", &a->proj);
  }
};

bool
read_encoder_(Reader& R, Encoder* e, bool f32_stats)
{
  if (!R.conv("encoder.conv1", &e->conv1)) { return false; }
  for (int i = 0; i < 4; ++i) {
    EncStage& s = e->st[i];
    const std::string p = fmt("encoder.downsamples.{}.downsamples.", i)();
    if (!R.res(p + "0", &s.res[0]) || !R.res(p + "1", &s.res[1])) {
      return false;
    }
    if (s.down && !R.conv(p + "2.resample.1", &s.dconv)) { return false; }
    if (s.tdown && !R.conv(p + "2.time_conv", &s.tconv)) { return false; }
  }
  if (!R.res("encoder.middle.0", &e->m0) ||
      !R.attn("encoder.middle.1", &e->attn) ||
      !R.res("encoder.middle.2", &e->m2)) {
    return false;
  }
  e->head_g = R.vec("encoder.head.0.gamma", 4 * e->dim);
  if (e->head_g.empty()) { return false; }
  // head.2 [96, 4d, 3, 3, 3] then conv1 [96, 96, 1, 1, 1], the first 48
  // rows (mu), then (mu - mean) * inv: one convolution, folded in double.
  relayvsr::RawTensor hw, hb, cw, cb;
  if (!R.raw("encoder.head.2.weight", &hw) ||
      !R.raw("encoder.head.2.bias", &hb) || !R.raw("conv1.weight", &cw) ||
      !R.raw("conv1.bias", &cb)) {
    return false;
  }
  const int Z = MetalViduS3Vae::kLatent, Z2 = 2 * Z;
  const std::size_t row = (std::size_t)4 * e->dim * 27;
  if (hw.n != (std::size_t)Z2 * row || hb.n != (std::size_t)Z2 ||
      cw.n != (std::size_t)Z2 * Z2 || cb.n != (std::size_t)Z2) {
    R.err = "vidu-s3 vae: the encoder's head is not 96 channels into a "
            "96 x 96 conv1";
    return false;
  }
  std::vector<double> w((std::size_t)Z * row, 0.0), b((std::size_t)Z);
  for (int o = 0; o < Z; ++o) {
    const double inv = wan_inv_(o, f32_stats);
    double bb = cb.at((std::size_t)o);
    double* wr = w.data() + (std::size_t)o * row;
    for (int j = 0; j < Z2; ++j) {
      const double c = cw.at((std::size_t)o * Z2 + j);
      bb += c * hb.at((std::size_t)j);
      const std::size_t src = (std::size_t)j * row;
      for (std::size_t q = 0; q < row; ++q) { wr[q] += c * hw.at(src + q); }
    }
    for (std::size_t q = 0; q < row; ++q) { wr[q] *= inv; }
    b[(std::size_t)o] = (bb - wan_mean_(o, f32_stats)) * inv;
  }
  return R.put(&e->head, w, b);
}

bool
read_decoder_(Reader& R, Decoder* d)
{
  // conv2 [48, 48] over z / inv + mean: W / inv by column, + W mean.
  relayvsr::RawTensor cw, cb;
  const int Z = MetalViduS3Vae::kLatent;
  if (!R.raw("conv2.weight", &cw) || !R.raw("conv2.bias", &cb)) {
    return false;
  }
  if (cw.n != (std::size_t)Z * Z || cb.n != (std::size_t)Z) {
    R.err = "vidu-s3 vae: the decoder's conv2 is not 48 x 48";
    return false;
  }
  {
    std::vector<double> w((std::size_t)Z * Z), b((std::size_t)Z);
    for (int o = 0; o < Z; ++o) {
      double bb = cb.at((std::size_t)o);
      for (int j = 0; j < Z; ++j) {
        const double c = cw.at((std::size_t)o * Z + j);
        w[(std::size_t)o * Z + j] = c / wan_inv_(j);
        bb += c * wan_mean_(j);
      }
      b[(std::size_t)o] = bb;
    }
    if (!R.put(&d->conv2, w, b)) { return false; }
  }
  if (!R.conv("decoder.conv1", &d->conv1) ||
      !R.res("decoder.middle.0", &d->m0) ||
      !R.attn("decoder.middle.1", &d->attn) ||
      !R.res("decoder.middle.2", &d->m2)) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    DecStage& s = d->st[i];
    const std::string p = fmt("decoder.upsamples.{}.upsamples.", i)();
    for (int j = 0; j < 3; ++j) {
      if (!R.res(p + std::to_string(j), &s.res[j])) { return false; }
    }
    if (s.up && !R.conv(p + "3.resample.1", &s.uconv)) { return false; }
    if (s.tup && !R.conv(p + "3.time_conv", &s.tconv)) { return false; }
  }
  d->head_g = R.vec("decoder.head.0.gamma", d->base);
  return !d->head_g.empty() && R.conv("decoder.head.2", &d->head);
}

// What Reader holds for a model of these shapes (the conv weights at
// kp halves a row, f32 biases, norms and gammas): load()'s figure.
std::uint64_t
conv_bytes_(const Conv& c)
{
  return (std::uint64_t)c.cout * (std::uint64_t)c.kp * 2 +
         (std::uint64_t)c.cout * 4;
}

std::uint64_t
res_bytes_(const Res& r)
{
  std::uint64_t b = conv_bytes_(r.c1) + conv_bytes_(r.c2) +
                    (std::uint64_t)(r.cin + r.cout) * 4;
  if (r.has_sc()) { b += conv_bytes_(r.sc); }
  return b;
}

std::uint64_t
attn_bytes_(const Attn& a)
{
  return conv_bytes_(a.qkv) + conv_bytes_(a.proj) + (std::uint64_t)a.c * 4;
}

std::uint64_t
encoder_bytes_(const Encoder& e)
{
  std::uint64_t b = conv_bytes_(e.conv1);
  for (const EncStage& s : e.st) {
    b += res_bytes_(s.res[0]) + res_bytes_(s.res[1]);
    if (s.down) { b += conv_bytes_(s.dconv); }
    if (s.tdown) { b += conv_bytes_(s.tconv); }
  }
  b += res_bytes_(e.m0) + attn_bytes_(e.attn) + res_bytes_(e.m2);
  b += (std::uint64_t)4 * e.dim * 4 + conv_bytes_(e.head);
  return b;
}

std::uint64_t
decoder_bytes_(const Decoder& d)
{
  std::uint64_t b = conv_bytes_(d.conv2) + conv_bytes_(d.conv1) +
                    res_bytes_(d.m0) + attn_bytes_(d.attn) +
                    res_bytes_(d.m2);
  for (const DecStage& s : d.st) {
    for (const Res& r : s.res) { b += res_bytes_(r); }
    if (s.up) { b += conv_bytes_(s.uconv); }
    if (s.tup) { b += conv_bytes_(s.tconv); }
  }
  b += (std::uint64_t)d.base * 4 + conv_bytes_(d.head);
  return b;
}

// The LightVAE file's EMA spelling of a student name.
std::string
ema_key_(const std::string& nm)
{
  std::string k = "ae.student." + nm, o = "model_ema.";
  for (const char ch : k) {
    if (ch != '.') { o.push_back(ch); }
  }
  return o;
}

}  // namespace

// ---- a session and one pass of it -----------------------------------------

struct VaeSession {
  bool open = false, first = true;
  int H = 0, W = 0;        // pixels
  int h = 0, w = 0;        // latents
  int max_n = 4;           // frames a chunk (encoder: 1 for a picture)
  std::vector<std::size_t> need, cneed;
  std::vector<SharedBuffer> slots, caches;
  // Frames each cache holds that are the clip's; the rest of it is the
  // zero padding a causal convolution starts on (what a FLOP count leaves
  // out: a causal conv counts its live temporal taps).
  std::vector<int> real;
  SharedBuffer in, out;
  std::uint64_t bytes() const noexcept
  {
    std::uint64_t s = in.byte_size() + out.byte_size();
    for (const auto& b : slots) { s += b.byte_size(); }
    for (const auto& b : caches) { s += b.byte_size(); }
    return s;
  }
};

namespace {
enum { kVConv3, kVConvT, kVConv1, kVConvUp, kVConvDown, kVAttn, kVNorm,
       kVOther, kVN };
const char* const kVName[kVN] = {"conv3x3x3", "conv-time", "conv1x1",
                                 "conv-up", "conv-down", "attention",
                                 "norms", "other"};
}  // namespace

struct MetalViduS3Vae::Impl {
  MetalCompute* mc = nullptr;
  CommandStream stream;
  ComputeLibrary lib;
  ComputeFunction conv_f, conv_h, rms, patch, unpatch, avgdown, dupup;
  ComputeFunction keep_f, keep_h, kv, softmax;
  // The convolution on the matrix cores (vidu_vae_nax: 64 x 64 tiles on
  // 128 threads, as steel's), where the GPU has them. VPIPE_VIDU_VAE_NO_NAX
  // =1 the A/B.
  ComputeLibrary lib_n;
  ComputeFunction nconv_f, nconv_h;
  bool nax = false;
  long long nax_convs = 0;
  SharedBuffer dummy;
  bool has_enc = false, has_dec = false;
  Encoder enc;
  Decoder dec;
  std::uint64_t held = 0;
  VaeSession es, ds;
  GpuFlopsTally flops;
  // VPIPE_VIDU_PROFILE: each session's passes charged to one profile.
  vidu_s3::SectionProfile eprof{kVName, kVN}, dprof{kVName, kVN};
};

namespace {

struct Act {
  int slot = -1;
  const SharedBuffer* ext = nullptr;   // an I/O buffer, not a slot
  int t = 0, h = 0, w = 0, c = 0;
  bool half = false;
  std::size_t elems() const noexcept
  {
    return (std::size_t)t * h * w * c;
  }
};

// One encode or decode pass over a chunk. `dry`: nothing is encoded; the
// slots' and carried frames' sizes are recorded instead (the same take /
// give sequence as the real pass, so a real pass fits what a dry one
// planned).
class Pass {
 public:
  Pass(MetalViduS3Vae::Impl* P, VaeSession& S, bool dry)
      : _P(P), _S(S), _dry(dry)
  {
    if (!_dry) {
      _P->flops.begin();
      _enc = _P->stream.begin_compute();
      _prof = &S == &P->es ? &P->eprof : &P->dprof;
      _prof->resume(_P->flops);
    }
  }

  bool ok() const noexcept { return _err.empty(); }
  const std::string& err() const noexcept { return _err; }

  void mark(int b)
  {
    if (_prof != nullptr && vidu_s3::SectionProfile::on()) {
      _prof->mark(b, _enc, _P->stream, _P->flops);
    }
  }
  bool dry() const noexcept { return _dry; }

  bool finish(std::string* err)
  {
    if (_dry) { return ok() || fail_(err); }
    _enc.end();
    _P->flops.flush(_P->stream);
    std::string ge;
    if (!_P->stream.commit().wait_ok(&ge) && _err.empty()) {
      _err = fmt("vidu-s3 vae: the GPU failed: {}", ge)();
    }
    return ok() || fail_(err);
  }

  void error(const std::string& m)
  {
    if (_err.empty()) { _err = m; }
  }

  Act act(int t, int h, int w, int c, bool half)
  {
    Act a;
    a.t = t;
    a.h = h;
    a.w = w;
    a.c = c;
    a.half = half;
    a.slot = take_(a.elems() * (half ? 2 : 4));
    return a;
  }

  Act io(const SharedBuffer& b, int t, int h, int w, int c)
  {
    Act a;
    a.ext = &b;
    a.t = t;
    a.h = h;
    a.w = w;
    a.c = c;
    return a;
  }

  void give(const Act& a)
  {
    if (a.slot >= 0) { _busy[(std::size_t)a.slot] = 0; }
  }

  const SharedBuffer& buf(const Act& a) const
  {
    if (a.ext != nullptr) { return *a.ext; }
    if (_dry || a.slot < 0) { return _P_dummy_(); }
    return _S.slots[(std::size_t)a.slot];
  }

  // ---- convolutions ----

  // A causal 3x3x3 (or 3x1x1) convolution over [two carried frames | x];
  // the carried frames are then x's last two. `ilv`: the 2C-channel output
  // laid out as 2T frames of C (the temporal upsample).
  Act cconv(const Conv& cv, const Act& x, const Act* add, bool ilv = false)
  {
    check_in_(cv, x);
    const std::size_t fsz = (std::size_t)x.h * x.w * x.c;
    const SharedBuffer& cache = cache_(cv.cache, 2 * fsz * 2);
    Act y = ilv ? act(2 * x.t, x.h, x.w, cv.cout / 2, false)
                : act(x.t, x.h, x.w, cv.cout, false);
    ConvP p = base_(cv, x, x.t, x.h, x.w);
    p.ti = 2 + x.t;
    p.nc = 2;
    p.sp = cv.kh / 2;
    p.ilv = ilv ? 1 : 0;
    conv_(cv, x, cache, p, y, add, live_(cv, p));
    keep(cv.cache, x, 2);
    return y;
  }

  Act conv1x1(const Conv& cv, const Act& x, const Act* add)
  {
    check_in_(cv, x);
    Act y = act(x.t, x.h, x.w, cv.cout, false);
    conv_(cv, x, _P_dummy_(), base_(cv, x, x.t, x.h, x.w), y, add);
    return y;
  }

  // ZeroPad2d((0, 1, 0, 1)) then a 3x3 stride-2 convolution, per frame.
  Act conv_down(const Conv& cv, const Act& x)
  {
    check_in_(cv, x);
    Act y = act(x.t, x.h / 2, x.w / 2, cv.cout, false);
    ConvP p = base_(cv, x, x.t, x.h / 2, x.w / 2);
    p.ss = 2;
    conv_(cv, x, _P_dummy_(), p, y, nullptr);
    return y;
  }

  // Nearest 2x then a 3x3 convolution, per frame.
  Act conv_up(const Conv& cv, const Act& x)
  {
    check_in_(cv, x);
    Act y = act(x.t, 2 * x.h, 2 * x.w, cv.cout, false);
    ConvP p = base_(cv, x, x.t, 2 * x.h, 2 * x.w);
    p.sp = 1;
    p.up = 1;
    conv_(cv, x, _P_dummy_(), p, y, nullptr);
    return y;
  }

  // The temporal downsample: a 3x1x1 stride-2 convolution over [the last
  // frame carried | x]; then x's last frame is carried.
  Act time_down(const Conv& cv, const Act& x)
  {
    check_in_(cv, x);
    const std::size_t fsz = (std::size_t)x.h * x.w * x.c;
    const SharedBuffer& cache = cache_(cv.cache, fsz * 2);
    const int to = (1 + x.t - 3) / 2 + 1;
    Act y = act(to, x.h, x.w, cv.cout, false);
    ConvP p = base_(cv, x, to, x.h, x.w);
    p.ti = 1 + x.t;
    p.nc = 1;
    p.ts = 2;
    conv_(cv, x, cache, p, y, nullptr, live_(cv, p));
    keep(cv.cache, x, 1);
    return y;
  }

  // The carried frames := the last nk of [carried | x].
  void keep(int idx, const Act& x, int nk)
  {
    const std::size_t fsz = (std::size_t)x.h * x.w * x.c;
    const SharedBuffer& cache = cache_(idx, (std::size_t)nk * fsz * 2);
    if (_dry) { return; }
    if ((std::size_t)idx >= _S.real.size()) {
      _S.real.resize((std::size_t)idx + 1, 0);
    }
    int& r = _S.real[(std::size_t)idx];
    r = std::min(nk, r + x.t);
    const KeepP kp{nk, x.t, (long)fsz};
    _enc.set_function(x.half ? _P->keep_h : _P->keep_f);
    _enc.set_buffer(0, buf(x));
    _enc.set_buffer(1, cache);
    _enc.set_constant(2, kp);
    _enc.dispatch({(unsigned)fsz, 1, 1}, {256, 1, 1});
    mark(kVOther);
  }

  // ---- the rest ----

  Act rms(const Act& x, const SharedBuffer& g, bool silu, bool half)
  {
    Act y = act(x.t, x.h, x.w, x.c, half);
    if (_dry) { return y; }
    const int rows = x.t * x.h * x.w;
    const RmsP p{rows, x.c, silu ? 1 : 0, half ? 1 : 0};
    _enc.set_function(_P->rms);
    _enc.set_buffer(0, buf(x));
    _enc.set_buffer(1, g);
    _enc.set_buffer(2, half ? buf(y) : _P_dummy_());
    _enc.set_buffer(3, half ? _P_dummy_() : buf(y));
    _enc.set_constant(4, p);
    _enc.dispatch({(unsigned)rows * 32u, 1, 1}, {256, 1, 1});
    mark(kVNorm);
    return y;
  }

  Act res(const Res& R, const Act& x)
  {
    Act sc;
    if (R.has_sc()) { sc = conv1x1(R.sc, x, nullptr); }
    Act a = rms(x, R.g1, true, true);
    Act y = cconv(R.c1, a, nullptr);
    give(a);
    Act b = rms(y, R.g2, true, true);
    give(y);
    Act o = cconv(R.c2, b, R.has_sc() ? &sc : &x);
    give(b);
    give(sc);
    return o;
  }

  // One head over each frame's pixels: softmax(q k^T / sqrt(C)) v, the
  // scores in row bands under kScoreBudget, then proj + x.
  Act attention(const Attn& A, const Act& x)
  {
    const int C = x.c, N = x.h * x.w, np = round64_(N);
    if (C % 64 != 0) {
      error("vidu-s3 vae: the attention's width is not a multiple of 64");
      return x;
    }
    Act a = rms(x, A.g, false, true);
    Act qkv = conv1x1(A.qkv, a, nullptr);
    give(a);
    Act o = act(x.t, x.h, x.w, C, false);
    int band = (int)std::min<std::size_t>(
        (std::size_t)N, kScoreBudget / ((std::size_t)N * 4));
    band = std::max(64, band / 64 * 64);
    band = std::min(band, N);
    const int ks = take_((std::size_t)N * C * 2);
    const int vs = take_((std::size_t)C * np * 2);
    const int ss = take_((std::size_t)band * N * 4);
    if (!_dry) {
      const SharedBuffer& K = _S.slots[(std::size_t)ks];
      const SharedBuffer& V = _S.slots[(std::size_t)vs];
      const SharedBuffer& Sc = _S.slots[(std::size_t)ss];
      const float scale = 1.0f / std::sqrt((float)C);
      for (int f = 0; f < x.t; ++f) {
        const std::size_t q0 = (std::size_t)f * N * 3 * C * 4;
        const KvP kp{N, C, np};
        _enc.set_function(_P->kv);
        _enc.set_buffer(0, buf(qkv), q0);
        _enc.set_buffer(1, K);
        _enc.set_buffer(2, V);
        _enc.set_constant(3, kp);
        _enc.dispatch({(unsigned)np * (unsigned)C, 1, 1}, {256, 1, 1});
        for (int r0 = 0; r0 < N; r0 += band) {
          const int rows = std::min(band, N - r0);
          ConvP s{};
          s.ti = s.to = 1;
          s.hi = s.ho = rows;
          s.wi = s.wo = 1;
          s.cin = C;
          s.cout = N;
          s.xs = 3 * C;
          s.kt = s.kh = s.kw = s.ts = s.ss = 1;
          s.k = C;
          s.kp = C;
          s.m = rows;
          gemm_(buf(qkv), q0 + (std::size_t)r0 * 3 * C * 4, false, K, s, Sc,
                0);
          const SmP sp{N, scale};
          _enc.set_function(_P->softmax);
          _enc.set_buffer(0, Sc);
          _enc.set_constant(1, sp);
          _enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
          ConvP v = s;
          v.cin = N;
          v.cout = C;
          v.xs = N;
          v.k = N;
          v.kp = np;
          gemm_(Sc, 0, false, V, v, buf(o),
                ((std::size_t)f * N + r0) * C * 4);
          mark(kVAttn);
        }
      }
    }
    _busy[(std::size_t)ks] = _busy[(std::size_t)vs] = 0;
    _busy[(std::size_t)ss] = 0;
    give(qkv);
    Act y = conv1x1(A.proj, o, &x);
    give(o);
    return y;
  }

  // y += AvgDown3D(xin) (zero frames in front to whole ft).
  void avgdown_add(const Act& xin, const Act& y, int ft, int fs)
  {
    const int tpad = (ft - xin.t % ft) % ft;
    if (y.t != (xin.t + tpad) / ft || y.h * fs != xin.h ||
        y.w * fs != xin.w || (xin.c * ft * fs * fs) % y.c != 0) {
      error("vidu-s3 vae: an AvgDown3D shortcut does not fit its stage");
      return;
    }
    if (_dry) { return; }
    const ShortP p{xin.t, xin.h, xin.w, xin.c, y.t, y.h, y.w, y.c,
                   ft,    fs,    tpad,  0};
    shortcut_(_P->avgdown, xin, y, p);
    mark(kVOther);
  }

  // y += DupUp3D(xin), its first `drop` frames left out.
  void dupup_add(const Act& xin, const Act& y, int ft, int fs, int drop)
  {
    if (y.t != xin.t * ft - drop || y.h != xin.h * fs ||
        y.w != xin.w * fs || (y.c * ft * fs * fs) % xin.c != 0) {
      error("vidu-s3 vae: a DupUp3D shortcut does not fit its stage");
      return;
    }
    if (_dry) { return; }
    const ShortP p{xin.t, xin.h, xin.w, xin.c, y.t, y.h, y.w, y.c,
                   ft,    fs,    0,     drop};
    shortcut_(_P->dupup, xin, y, p);
    mark(kVOther);
  }

  void patchify(const SharedBuffer& src, int n, const Act& y)
  {
    if (_dry) { return; }
    const PatchP p{n, y.h, y.w, n, 0};
    _enc.set_function(_P->patch);
    _enc.set_buffer(0, src);
    _enc.set_buffer(1, buf(y));
    _enc.set_constant(2, p);
    _enc.dispatch({(unsigned)y.elems(), 1, 1}, {256, 1, 1});
    mark(kVOther);
  }

  void unpatchify(const Act& x, const SharedBuffer& dst)
  {
    if (_dry) { return; }
    const PatchP p{x.t, x.h, x.w, x.t, 0};
    _enc.set_function(_P->unpatch);
    _enc.set_buffer(0, buf(x));
    _enc.set_buffer(1, dst);
    _enc.set_constant(2, p);
    _enc.dispatch({(unsigned)(3u * (unsigned)x.t * 4u * (unsigned)x.h *
                              (unsigned)x.w), 1, 1},
                  {256, 1, 1});
    mark(kVOther);
  }

  void hold(const Act& a)
  {
    if (a.slot >= 0) { _busy[(std::size_t)a.slot] = 1; }
  }

 private:
  const SharedBuffer& _P_dummy_() const { return _P->dummy; }

  bool fail_(std::string* err) const
  {
    if (err != nullptr) { *err = _err; }
    return false;
  }

  int take_(std::size_t bytes)
  {
    for (std::size_t i = 0;; ++i) {
      if (i == _busy.size()) { _busy.push_back(0); }
      if (_busy[i] != 0) { continue; }
      _busy[i] = 1;
      if (_dry) {
        if (_S.need.size() <= i) { _S.need.resize(i + 1, 0); }
        _S.need[i] = std::max(_S.need[i], bytes);
      } else if (i >= _S.slots.size() || _S.slots[i].byte_size() < bytes) {
        error("vidu-s3 vae: a pass outgrew its plan");
      }
      return (int)i;
    }
  }

  const SharedBuffer& cache_(int idx, std::size_t bytes)
  {
    if (idx < 0) {
      error("vidu-s3 vae: a causal convolution has no carried frames");
      return _P_dummy_();
    }
    if (_dry) {
      if (_S.cneed.size() <= (std::size_t)idx) {
        _S.cneed.resize((std::size_t)idx + 1, 0);
      }
      _S.cneed[(std::size_t)idx] =
          std::max(_S.cneed[(std::size_t)idx], bytes);
      return _P_dummy_();
    }
    if ((std::size_t)idx >= _S.caches.size() ||
        _S.caches[(std::size_t)idx].byte_size() < bytes) {
      error("vidu-s3 vae: carried frames outgrew their plan");
      return _P_dummy_();
    }
    return _S.caches[(std::size_t)idx];
  }

  void check_in_(const Conv& cv, const Act& x)
  {
    if (cv.cin != x.c) {
      error(fmt("vidu-s3 vae: a {}-channel convolution given {} channels",
                cv.cin, x.c)());
    }
  }

  ConvP base_(const Conv& cv, const Act& x, int to, int ho, int wo) const
  {
    ConvP p{};
    p.ti = x.t;
    p.hi = x.h;
    p.wi = x.w;
    p.to = to;
    p.ho = ho;
    p.wo = wo;
    p.cin = x.c;
    p.cout = cv.cout;
    p.xs = x.c;
    p.kt = cv.kt;
    p.kh = cv.kh;
    p.kw = cv.kw;
    p.ts = 1;
    p.ss = 1;
    p.k = cv.kt * cv.kh * cv.kw * cv.cin;
    p.kp = cv.kp;
    p.m = to * ho * wo;
    p.bias = 1;
    return p;
  }

  // The (output frame, temporal tap) pairs of a causal convolution over
  // [p.nc carried | p.ti - p.nc frames] that read the clip, not the
  // padding: output o reads o * ts .. o * ts + kt - 1.
  long long live_(const Conv& cv, const ConvP& p) const
  {
    const std::size_t i = (std::size_t)cv.cache;
    const int r = cv.cache >= 0 && i < _S.real.size() ? _S.real[i] : 0;
    long long n = 0;
    for (int o = 0; o < p.to; ++o) {
      for (int j = o * p.ts; j < o * p.ts + p.kt; ++j) {
        n += j >= p.nc - r ? 1 : 0;
      }
    }
    return n;
  }

  // `live`: the causal pairs that read the clip (live_), -1 for every tap.
  void conv_(const Conv& cv, const Act& x, const SharedBuffer& xc, ConvP p,
             const Act& y, const Act* add, long long live = -1)
  {
    if (_dry || !ok()) { return; }
    if (live < 0) {
      _P->flops.gemm(p.m, p.cout, p.k);
    } else {
      _P->flops.gemm(live * p.ho * p.wo, p.cout, (long long)p.k / p.kt);
    }
    p.add = add != nullptr ? 1 : 0;
    // A causal convolution's leading temporal taps that read only the
    // zero frames ahead of the clip, for every output (a session's first
    // chunk: two of three), are not run: the weights from tap d on, the
    // input read d frames later (tp - d), K shortened by those taps --
    // where they are whole 64-deep blocks, so every block left is the one
    // it was and the sums the same bits (a zero block adds +0).
    // VPIPE_VIDU_VAE_ALL_TAPS=1 runs them.
    std::size_t woff = 0;
    if (live >= 0 && std::getenv("VPIPE_VIDU_VAE_ALL_TAPS") == nullptr) {
      const std::size_t i = (std::size_t)cv.cache;
      const int r = cv.cache >= 0 && i < _S.real.size() ? _S.real[i] : 0;
      const int tk = p.kh * p.kw * p.cin;
      int d = std::clamp(p.nc - r - (p.to - 1) * p.ts, 0, p.kt - 1);
      while (d > 0 && (d * tk) % 64 != 0) { --d; }
      if (d > 0) {
        woff = (std::size_t)d * tk * 2;
        p.kt -= d;
        p.tp -= d;
        p.k -= d * tk;
      }
    }
    set_conv_(x.half);
    _enc.set_buffer(0, buf(x));
    _enc.set_buffer(1, xc);
    _enc.set_buffer(2, cv.w, woff);
    _enc.set_buffer(3, cv.b);
    _enc.set_buffer(4, add != nullptr ? buf(*add) : _P_dummy_());
    _enc.set_buffer(5, buf(y));
    _enc.set_constant(6, p);
    dispatch_conv_(cv.cout, p.m);
    mark(p.up ? kVConvUp : p.ss == 2 ? kVConvDown
         : p.kh == 3 ? kVConv3 : p.kt > 1 ? kVConvT : kVConv1);
  }

  void gemm_(const SharedBuffer& x, std::size_t xoff, bool xhalf,
             const SharedBuffer& w, ConvP p, const SharedBuffer& y,
             std::size_t yoff)
  {
    _P->flops.gemm(p.m, p.cout, p.k);
    set_conv_(xhalf);
    _enc.set_buffer(0, x, xoff);
    _enc.set_buffer(1, _P_dummy_());
    _enc.set_buffer(2, w);
    _enc.set_buffer(3, _P_dummy_());
    _enc.set_buffer(4, _P_dummy_());
    _enc.set_buffer(5, y, yoff);
    _enc.set_constant(6, p);
    dispatch_conv_(p.cout, p.m);
  }

  // The implicit GEMM: on the matrix cores where loaded, else steel's.
  void set_conv_(bool half)
  {
    if (_P->nax) {
      ++_P->nax_convs;
      _enc.set_function(half ? _P->nconv_h : _P->nconv_f);
    } else {
      _enc.set_function(half ? _P->conv_h : _P->conv_f);
    }
  }
  void dispatch_conv_(int cout, int m)
  {
    _enc.dispatch({(unsigned)((cout + 63) / 64) * 128u,
                   (unsigned)((m + 63) / 64), 1},
                  {128, 1, 1});
  }

  void shortcut_(const ComputeFunction& fn, const Act& xin, const Act& y,
                 const ShortP& p)
  {
    _enc.set_function(fn);
    _enc.set_buffer(0, buf(xin));
    _enc.set_buffer(1, buf(y));
    _enc.set_constant(2, p);
    _enc.dispatch({(unsigned)y.elems(), 1, 1}, {256, 1, 1});
  }

  MetalViduS3Vae::Impl* _P;
  VaeSession& _S;
  bool _dry;
  vidu_s3::SectionProfile* _prof = nullptr;
  ComputeEncoder _enc;
  std::vector<char> _busy;
  std::string _err;
};

// The encoder over one chunk: S.in holds its n frames planar [3, n, H, W];
// returns the latent's Act ([1, h, w, 48], held).
Act
encode_pass_(Pass& R, const Encoder& E, VaeSession& S, int n, bool first)
{
  Act px = R.act(n, S.H / 2, S.W / 2, 12, false);
  R.patchify(S.in, n, px);
  Act h = R.cconv(E.conv1, px, nullptr);
  R.give(px);
  for (int i = 0; i < 4; ++i) {
    const EncStage& st = E.st[i];
    const Act xin = h;
    for (int j = 0; j < 2; ++j) {
      Act nh = R.res(st.res[j], h);
      if (j > 0) { R.give(h); }
      h = nh;
    }
    if (st.down) {
      Act r = R.conv_down(st.dconv, h);
      R.give(h);
      if (st.tdown && first) {
        R.keep(st.tconv.cache, r, 1);
        h = r;
      } else if (st.tdown) {
        h = R.time_down(st.tconv, r);
        R.give(r);
      } else {
        h = r;
      }
    }
    R.avgdown_add(xin, h, st.tdown ? 2 : 1, st.down ? 2 : 1);
    R.give(xin);
  }
  Act a = R.res(E.m0, h);
  R.give(h);
  Act b = R.attention(E.attn, a);
  R.give(a);
  Act c = R.res(E.m2, b);
  R.give(b);
  Act hn = R.rms(c, E.head_g, true, true);
  R.give(c);
  Act z = R.cconv(E.head, hn, nullptr);
  R.give(hn);
  return z;
}

// The decoder over one latent frame (S.in, [h, w, 48]); the frames go to
// S.out planar [3, n, 16 h, 16 w]. Returns n.
int
decode_pass_(Pass& R, const Decoder& D, VaeSession& S, bool first)
{
  const Act zin = R.io(S.in, 1, S.h, S.w, MetalViduS3Vae::kLatent);
  Act x = R.conv1x1(D.conv2, zin, nullptr);
  Act h = R.cconv(D.conv1, x, nullptr);
  R.give(x);
  {
    Act a = R.res(D.m0, h);
    R.give(h);
    Act b = R.attention(D.attn, a);
    R.give(a);
    h = R.res(D.m2, b);
    R.give(b);
  }
  for (int i = 0; i < 4; ++i) {
    const DecStage& st = D.st[i];
    const Act xin = h;
    for (int j = 0; j < 3; ++j) {
      Act nh = R.res(st.res[j], h);
      if (j > 0) { R.give(h); }
      h = nh;
    }
    if (st.up) {
      Act u = h;
      if (st.tup && !first) {
        u = R.cconv(st.tconv, h, nullptr, true);
        R.give(h);
      }
      Act r = R.conv_up(st.uconv, u);
      R.give(u);
      const int ft = st.tup ? 2 : 1;
      R.dupup_add(xin, r, ft, 2, first ? ft - 1 : 0);
      h = r;
    }
    R.give(xin);
  }
  Act hn = R.rms(h, D.head_g, true, true);
  R.give(h);
  Act o = R.cconv(D.head, hn, nullptr);
  R.give(hn);
  R.unpatchify(o, S.out);
  R.give(o);
  return o.t;
}

// Plans a session (dry passes, first chunk and later ones) and sizes its
// slots and carried frames; `alloc` makes them.
bool
plan_(MetalViduS3Vae::Impl* P, VaeSession& S, bool encoder,
      const Encoder* E, const Decoder* D, std::string* err)
{
  S.need.clear();
  S.cneed.clear();
  for (int k = 0; k < 2; ++k) {
    const bool first = k == 0;
    if (!first && encoder && S.max_n == 1) { break; }
    Pass R(P, S, true);
    if (encoder) {
      encode_pass_(R, *E, S, first ? 1 : 4, first);
    } else {
      decode_pass_(R, *D, S, first);
    }
    if (!R.finish(err)) { return false; }
  }
  return true;
}

std::uint64_t
planned_bytes_(const VaeSession& S)
{
  std::uint64_t s = 0;
  for (const auto b : S.need) { s += b; }
  for (const auto b : S.cneed) { s += b; }
  return s;
}

bool
alloc_slots_(MetalCompute* mc, VaeSession& S, std::string* err)
{
  if (S.slots.size() == S.need.size()) { return true; }
  S.slots.clear();
  for (const auto b : S.need) {
    S.slots.push_back(mc->make_shared_buffer(std::max<std::size_t>(b, 256)));
    if (S.slots.back().empty()) {
      if (err != nullptr) { *err = "vidu-s3 vae: out of memory"; }
      return false;
    }
  }
  return true;
}

bool
alloc_caches_(MetalCompute* mc, VaeSession& S, std::string* err)
{
  S.caches.clear();
  for (const auto b : S.cneed) {
    SharedBuffer c = mc->make_shared_buffer(std::max<std::size_t>(b, 256));
    if (c.empty()) {
      if (err != nullptr) { *err = "vidu-s3 vae: out of memory"; }
      return false;
    }
    std::memset(c.contents(), 0, c.byte_size());
    S.caches.push_back(std::move(c));
  }
  return true;
}

}  // namespace

MetalViduS3Vae::~MetalViduS3Vae() = default;

std::unique_ptr<MetalViduS3Vae>
MetalViduS3Vae::load(std::shared_ptr<WeightSet> enc,
                     std::shared_ptr<WeightSet> dec, MetalCompute* mc,
                     std::string* err, bool f32_stats)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr && err->empty()) { *err = m; }
    return std::unique_ptr<MetalViduS3Vae>{};
  };
  if (mc == nullptr || (!enc && !dec)) {
    return fail("vidu-s3 vae: no weights");
  }
  std::unique_ptr<MetalViduS3Vae> m(new MetalViduS3Vae());
  m->_enc_ws = enc;
  m->_dec_ws = dec;
  m->_mc = mc;
  m->_p = std::make_unique<Impl>();
  Impl& P = *m->_p;
  P.mc = mc;
  P.lib = mc->load_library("vidu_vae");
  struct Need {
    ComputeFunction* fn;
    const char* name;
  };
  const Need need[] = {
      {&P.conv_f, "vidu_vconv_f32"},  {&P.conv_h, "vidu_vconv_h"},
      {&P.rms, "vidu_vrms"},          {&P.patch, "vidu_patchify"},
      {&P.unpatch, "vidu_unpatchify"}, {&P.avgdown, "vidu_avgdown_add"},
      {&P.dupup, "vidu_dupup_add"},   {&P.keep_f, "vidu_keep_f32"},
      {&P.keep_h, "vidu_keep_h"},     {&P.kv, "vidu_attn_kv"},
      {&P.softmax, "vidu_softmax_rows"},
  };
  for (const auto& n : need) {
    *n.fn = P.lib.function(n.name);
    if (!n.fn->valid()) {
      return fail(fmt("vidu-s3 vae: the kernel '{}' did not load",
                      n.name)());
    }
  }
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_VIDU_VAE_NO_NAX") == nullptr) {
    P.lib_n = mc->load_library("vidu_vae_nax");
    P.nconv_f = P.lib_n.function("vidu_vconv_nax_f32");
    P.nconv_h = P.lib_n.function("vidu_vconv_nax_h");
    P.nax = P.nconv_f.valid() && P.nconv_h.valid();
  }
  P.dummy = mc->make_shared_buffer(256);
  P.stream = mc->make_command_stream();
  if (enc) {
    // The encoder's width from its first convolution.
    const auto* i = enc->src().info("encoder.conv1.weight");
    if (i == nullptr || i->shape.size() != 5 || i->shape[1] != 12) {
      return fail("vidu-s3 vae: no Wan2.2 encoder (encoder.conv1 over 12 "
                  "channels) in the encoder's file");
    }
    P.enc = make_encoder_((int)i->shape[0]);
    Reader R{*enc, mc, [](const std::string& n) { return n; }, {}, 0};
    if (!read_encoder_(R, &P.enc, f32_stats)) { return fail(R.err); }
    P.held += R.bytes;
    P.has_enc = true;
  }
  if (dec) {
    const auto* i = dec->src().info(ema_key_("decoder.head.2.weight"));
    if (i == nullptr || i->shape.size() != 5 || i->shape[0] != 12) {
      return fail("vidu-s3 vae: no LightVAE decoder (decoder.head.2 to 12 "
                  "channels, EMA weights) in the decoder's file");
    }
    P.dec = make_decoder_((int)i->shape[1]);
    Reader R{*dec, mc, ema_key_, {}, 0};
    if (!read_decoder_(R, &P.dec)) { return fail(R.err); }
    P.held += R.bytes;
    P.has_dec = true;
  }
  return m;
}

std::uint64_t
MetalViduS3Vae::weight_bytes(const std::string& enc_file,
                             const std::string& dec_file, std::string* err)
{
  std::uint64_t b = 0;
  if (!enc_file.empty()) {
    auto ws = WeightSet::open(enc_file, nullptr);
    const auto* i =
        ws ? ws->src().info("encoder.conv1.weight") : nullptr;
    if (i == nullptr || i->shape.size() != 5 || i->shape[1] != 12) {
      if (err != nullptr) {
        *err = fmt("vidu-s3 vae: '{}' holds no Wan2.2 encoder", enc_file)();
      }
      return 0;
    }
    b += encoder_bytes_(make_encoder_((int)i->shape[0]));
  }
  if (!dec_file.empty()) {
    auto ws = WeightSet::open(dec_file, nullptr);
    const auto* i =
        ws ? ws->src().info(ema_key_("decoder.head.2.weight")) : nullptr;
    if (i == nullptr || i->shape.size() != 5 || i->shape[0] != 12) {
      if (err != nullptr) {
        *err = fmt("vidu-s3 vae: '{}' holds no LightVAE decoder",
                   dec_file)();
      }
      return 0;
    }
    b += decoder_bytes_(make_decoder_((int)i->shape[1]));
  }
  return b;
}

bool
MetalViduS3Vae::can_encode() const noexcept
{
  return _p->has_enc;
}

bool
MetalViduS3Vae::can_decode() const noexcept
{
  return _p->has_dec;
}

std::uint64_t
MetalViduS3Vae::held_bytes() const noexcept
{
  return _p->held;
}

std::uint64_t
MetalViduS3Vae::flops_counted() const noexcept
{
  return _p ? _p->flops.flushed() : 0;
}

long long
MetalViduS3Vae::matrix_core_convs() const noexcept
{
  return _p ? _p->nax_convs : 0;
}

std::uint64_t
MetalViduS3Vae::scratch_bytes() const noexcept
{
  return _p->es.bytes() + _p->ds.bytes();
}

void
MetalViduS3Vae::release_scratch()
{
  _p->es.slots.clear();
  _p->ds.slots.clear();
  if (!_p->es.open) {
    _p->es.caches.clear();
    _p->es.in = SharedBuffer{};
  }
  if (!_p->ds.open) {
    _p->ds.caches.clear();
    _p->ds.in = SharedBuffer{};
    _p->ds.out = SharedBuffer{};
  }
}

namespace {

bool
encode_begin_(MetalViduS3Vae::Impl& P, int H, int W, int max_n,
              std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!P.has_enc) { return fail("vidu-s3 vae: no encoder loaded"); }
  if (H <= 0 || W <= 0 || H % 16 != 0 || W % 16 != 0) {
    return fail(fmt("vidu-s3 vae: {}x{} is not a whole number of 16-pixel "
                    "cells", W, H)());
  }
  VaeSession& S = P.es;
  S = VaeSession{};
  S.H = H;
  S.W = W;
  S.h = H / 16;
  S.w = W / 16;
  S.max_n = max_n;
  if (!plan_(&P, S, true, &P.enc, nullptr, err) ||
      !alloc_slots_(P.mc, S, err) || !alloc_caches_(P.mc, S, err)) {
    S = VaeSession{};
    return false;
  }
  S.in = P.mc->make_shared_buffer((std::size_t)3 * max_n * H * W * 4);
  if (S.in.empty()) {
    S = VaeSession{};
    return fail("vidu-s3 vae: out of memory");
  }
  S.open = true;
  S.first = true;
  return true;
}

}  // namespace

bool
MetalViduS3Vae::encode_begin(int H, int W, std::string* err)
{
  return encode_begin_(*_p, H, W, 4, err);
}

bool
MetalViduS3Vae::encode_chunk(const float* frames, int n, float* out,
                             std::string* err)
{
  Impl& P = *_p;
  VaeSession& S = P.es;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!S.open) { return fail("vidu-s3 vae: no encode session"); }
  const int want = S.first ? 1 : 4;
  if (n != want || frames == nullptr || out == nullptr) {
    return fail(fmt("vidu-s3 vae: an encode chunk is {} frame(s) here, "
                    "not {}", want, n)());
  }
  if (!alloc_slots_(P.mc, S, err)) { return false; }
  std::memcpy(S.in.contents(), frames, (std::size_t)3 * n * S.H * S.W * 4);
  Pass R(&P, S, false);
  const Act z = encode_pass_(R, P.enc, S, n, S.first);
  if (!R.finish(err)) { return false; }
  // [h * w, 48] -> planar [48, h, w].
  const auto* zs = (const float*)S.slots[(std::size_t)z.slot].contents();
  const int hw = S.h * S.w;
  for (int p = 0; p < hw; ++p) {
    for (int c = 0; c < kLatent; ++c) {
      out[(std::size_t)c * hw + p] = zs[(std::size_t)p * kLatent + c];
    }
  }
  S.first = false;
  return true;
}

void
MetalViduS3Vae::encode_end()
{
  if (vidu_s3::SectionProfile::on() && _p->eprof.marks() > 0) {
    std::fprintf(stderr, "%s\n",
                 _p->eprof.line(fmt("vidu-s3 vae encode profile: {} x {}",
                                    _p->es.W, _p->es.H)()).c_str());
    _p->eprof.start(_p->flops);
  }
  _p->es = VaeSession{};
}

bool
MetalViduS3Vae::encode_image(const float* rgb, int H, int W, float* out,
                             std::string* err)
{
  if (!encode_begin_(*_p, H, W, 1, err)) { return false; }
  const bool ok = encode_chunk(rgb, 1, out, err);
  encode_end();
  return ok;
}

bool
MetalViduS3Vae::decode_begin(int h, int w, std::string* err)
{
  Impl& P = *_p;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!P.has_dec) { return fail("vidu-s3 vae: no decoder loaded"); }
  if (h <= 0 || w <= 0) { return fail("vidu-s3 vae: an empty latent"); }
  VaeSession& S = P.ds;
  S = VaeSession{};
  S.h = h;
  S.w = w;
  S.H = 16 * h;
  S.W = 16 * w;
  if (!plan_(&P, S, false, nullptr, &P.dec, err) ||
      !alloc_slots_(P.mc, S, err) || !alloc_caches_(P.mc, S, err)) {
    S = VaeSession{};
    return false;
  }
  S.in = P.mc->make_shared_buffer((std::size_t)kLatent * h * w * 4);
  S.out = P.mc->make_shared_buffer((std::size_t)3 * 4 * S.H * S.W * 4);
  if (S.in.empty() || S.out.empty()) {
    S = VaeSession{};
    return fail("vidu-s3 vae: out of memory");
  }
  S.open = true;
  S.first = true;
  return true;
}

bool
MetalViduS3Vae::decode_frame(const float* z, float* out, int* frames,
                             std::string* err)
{
  Impl& P = *_p;
  VaeSession& S = P.ds;
  if (!S.open || z == nullptr || out == nullptr) {
    if (err != nullptr) { *err = "vidu-s3 vae: no decode session"; }
    return false;
  }
  if (!alloc_slots_(P.mc, S, err)) { return false; }
  const int hw = S.h * S.w;
  auto* zi = (float*)S.in.contents();
  for (int c = 0; c < kLatent; ++c) {
    for (int p = 0; p < hw; ++p) {
      zi[(std::size_t)p * kLatent + c] = z[(std::size_t)c * hw + p];
    }
  }
  Pass R(&P, S, false);
  const int n = decode_pass_(R, P.dec, S, S.first);
  if (!R.finish(err)) { return false; }
  std::memcpy(out, S.out.contents(), (std::size_t)3 * n * S.H * S.W * 4);
  if (frames != nullptr) { *frames = n; }
  S.first = false;
  return true;
}

void
MetalViduS3Vae::decode_end()
{
  if (vidu_s3::SectionProfile::on() && _p->dprof.marks() > 0) {
    std::fprintf(stderr, "%s\n",
                 _p->dprof.line(fmt("vidu-s3 vae decode profile: {} x {}",
                                    _p->ds.W, _p->ds.H)()).c_str());
    _p->dprof.start(_p->flops);
  }
  _p->ds = VaeSession{};
}

std::uint64_t
MetalViduS3Vae::encode_scratch_bytes(int H, int W)
{
  Impl P;
  P.enc = make_encoder_(160);
  VaeSession& S = P.es;
  S.H = H;
  S.W = W;
  S.h = H / 16;
  S.w = W / 16;
  if (!plan_(&P, S, true, &P.enc, nullptr, nullptr)) { return 0; }
  return planned_bytes_(S) + (std::uint64_t)3 * 4 * H * W * 4;
}

std::uint64_t
MetalViduS3Vae::decode_scratch_bytes(int h, int w)
{
  Impl P;
  P.dec = make_decoder_(64);
  VaeSession& S = P.ds;
  S.h = h;
  S.w = w;
  S.H = 16 * h;
  S.W = 16 * w;
  if (!plan_(&P, S, false, nullptr, &P.dec, nullptr)) { return 0; }
  return planned_bytes_(S) + (std::uint64_t)kLatent * h * w * 4 +
         (std::uint64_t)3 * 4 * S.H * S.W * 4;
}

}  // namespace genai
}  // namespace vpipe
