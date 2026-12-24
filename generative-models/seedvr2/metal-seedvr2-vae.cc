#include "generative-models/seedvr2/metal-seedvr2-vae.h"

#include "apple-silicon/metal-compute/kernel-contract.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::FunctionConstants;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

constexpr const char* kKey = "seedvr2-vae/";
constexpr int kLatent = 16;

// vidu_vae.metal's parameter block (ViduVconvParams).
struct ConvP {
  int ti, hi, wi, to, ho, wo, cin, cout, xs, kt, kh, kw, ts, ss, tp, sp,
      up, nc, k, kp, m, add, ilv, bias;
};

int
round64(int v)
{
  return (v + 63) / 64 * 64;
}

std::uint64_t
pages(std::uint64_t b)
{
  return (b + 16383) / 16384 * 16384;
}

}  // namespace

struct MetalSeedVr2Vae::Conv {
  SharedBuffer w, b;   // half [cout, kp]; f32 [cout]
  int cin = 0, cout = 0, kt = 1, kh = 1, kw = 1, kp = 0;
  // A causal conv's taps summed over time, half [cout, kpf]: what it is on
  // a clip of one frame, whose window holds that frame three times.
  SharedBuffer wf;
  int kpf = 0;
  int ts = 1, ss = 1, sp = 0;
  bool causal() const noexcept { return kt == 3; }
};

struct MetalSeedVr2Vae::Norm {
  SharedBuffer g, b;   // f32 [c]
  int c = 0;
};

struct MetalSeedVr2Vae::Res {
  Norm n1, n2;
  Conv c1, c2, sc;
  bool has_sc = false;
  int cin = 0, cout = 0;
};

struct MetalSeedVr2Vae::Attn {
  Norm gn;
  Conv qkv, out;
  int c = 0;
};

struct MetalSeedVr2Vae::Net {
  bool encoder = true;
  Conv in, out;
  struct Level {
    std::vector<Res> res;
    bool down = false, tdown = false;   // encoder
    int tr = 0;                         // decoder: 0 none, 1 space, 2 both
    Conv conv, up;                      // the (down / up) conv, the 1x1
    int c = 0;                          // the level's widest channels
  } lv[4];
  Res m0, m1;
  Attn at;
  Norm nout;
  int cmid = 512;
};

MetalSeedVr2Vae::~MetalSeedVr2Vae() = default;

bool
MetalSeedVr2Vae::uses_matrix_cores() const noexcept
{
  return _nax;
}

std::uint64_t
MetalSeedVr2Vae::weight_bytes(bool encoder, bool decoder)
{
  // A 3x3x3 conv's weights at half, k padded to 64, + an f32 bias.
  auto cv = [](int cin, int cout, int taps) {
    std::uint64_t b = pages((std::uint64_t)cout * round64(taps * cin) * 2) +
                      pages((std::uint64_t)cout * 4);
    if (taps == 27) {
      b += pages((std::uint64_t)cout * round64(9 * cin) * 2);
    }
    return b;
  };
  auto nm = [](int c) { return 2 * pages((std::uint64_t)c * 4); };
  auto res = [&](int a, int b) {
    std::uint64_t r = nm(a) + nm(b) + cv(a, b, 27) + cv(b, b, 27);
    if (a != b) { r += cv(a, b, 1); }
    return r;
  };
  const int ch[4] = {128, 256, 512, 512};
  std::uint64_t mid = 2 * res(512, 512) + nm(512) + cv(512, 1536, 1) +
                      cv(512, 512, 1);
  std::uint64_t e = 0, d = 0;
  if (encoder) {
    e += cv(3, 128, 27) + mid + nm(512) + cv(512, 32, 27);
    int prev = 128;
    for (int i = 0; i < 4; ++i) {
      e += res(prev, ch[i]) + res(ch[i], ch[i]);
      prev = ch[i];
      if (i < 3) { e += cv(ch[i], ch[i], i == 0 ? 9 : 27); }
    }
  }
  if (decoder) {
    d += cv(16, 512, 27) + mid + nm(128) + cv(128, 3, 27);
    int prev = 512;
    for (int i = 0; i < 4; ++i) {
      const int c = ch[3 - i];
      d += res(prev, c) + 2 * res(c, c);
      prev = c;
      if (i < 3) {
        const int tr = i < 2 ? 2 : 1;
        d += cv(c, c * 4 * tr, 1) + cv(c, c, 27);
      }
    }
  }
  return e + d;
}

std::unique_ptr<MetalSeedVr2Vae>
MetalSeedVr2Vae::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                      bool encoder, bool decoder, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalSeedVr2Vae> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("no weights or backend"); }
  auto m = std::unique_ptr<MetalSeedVr2Vae>(new MetalSeedVr2Vae());
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_lib = mc->load_library("seedvr2_vae");
  m->_lib_v = mc->load_library("vidu_vae");
  const std::pair<metal_compute::ComputeFunction*, const char*> fns[] = {
      {&m->_fn_part, "sv2v_gn_part"},     {&m->_fn_stat, "sv2v_gn_stat"},
      {&m->_fn_apply, "sv2v_gn_apply"},   {&m->_fn_window, "sv2v_window"},
      {&m->_fn_half, "sv2v_to_half"},     {&m->_fn_shuffle, "sv2v_shuffle"},
      {&m->_fn_split, "sv2v_split_qkv"},  {&m->_fn_in, "sv2v_frame_in"},
      {&m->_fn_out, "sv2v_frame_out"}};
  for (const auto& [fn, nm] : fns) {
    *fn = m->_lib.function(nm);
    if (!fn->valid()) {
      return fail(fmt("seedvr2 vae: kernel '{}' did not load", nm)());
    }
  }
  m->_fn_conv_f = m->_lib_v.function("vidu_vconv_f32");
  m->_fn_conv_h = m->_lib_v.function("vidu_vconv_h");
  if (!m->_fn_conv_f.valid() || !m->_fn_conv_h.valid()) {
    return fail("seedvr2 vae: the implicit-GEMM convolution did not load");
  }
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_SEEDVR2_VAE_NO_NAX") == nullptr) {
    m->_lib_vn = mc->load_library("vidu_vae_nax");
    auto f = m->_lib_vn.function("vidu_vconv_nax_f32");
    auto h = m->_lib_vn.function("vidu_vconv_nax_h");
    if (f.valid() && h.valid()) {
      m->_fn_conv_f = std::move(f);
      m->_fn_conv_h = std::move(h);
      m->_nax = true;
    }
  }
  // The mid attention: one head of 512. On matrix cores MLX's head-dim
  // split flash kernel (two pipelines by 32-token alignment), else the
  // 32-query matmul2d tile -- the FLUX.2 VAE's recipe at D = 512.
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_SEEDVR2_VAE_NO_SPLIT_ATTN") == nullptr) {
    namespace mcc = metal_compute::contract;
    m->_lib_attn = mc->load_library("attn_steel_nax");
    for (int a = 0; a < 2; ++a) {
      FunctionConstants fc;
      fc.set_bool(mcc::kAttnAlignQ, a != 0)
          .set_bool(mcc::kAttnAlignK, a != 0)
          .set_bool(mcc::kAttnHasMask, false)
          .set_bool(mcc::kAttnCausal, false)
          .set_bool(mcc::kAttnSinks, false);
      m->_fn_attn_split[a] =
          m->_lib_attn.function("attn_steel_nax_dsplit_h_bd512", fc);
    }
    m->_split = m->_fn_attn_split[0].valid() && m->_fn_attn_split[1].valid();
  }
  if (!m->_split) {
    m->_lib_attn = mc->load_library("sdpa_mma");
    m->_fn_attn = m->_lib_attn.function("sdpa_full_mma2_d512_q32_f16");
    if (!m->_fn_attn.valid()) {
      return fail("seedvr2 vae: the mid attention did not load");
    }
  }
  m->_dummy = mc->make_shared_buffer(256);
  m->_stream = mc->make_command_stream();
  if (encoder && !m->load_net_(true, err)) { return nullptr; }
  if (decoder && !m->load_net_(false, err)) { return nullptr; }
  return m;
}

bool
MetalSeedVr2Vae::load_net_(bool enc, std::string* err)
{
  WeightSet& ws = *_ws;
  MetalCompute* mc = _mc;
  const std::string pre = enc ? "encoder." : "decoder.";
  std::string bad;
  auto host = [&](const std::string& n, std::vector<float>* v,
                  std::vector<std::int64_t>* shape) {
    const auto* i = ws.src().info(n);
    if (i == nullptr || !relayvsr::read_f32(ws, mc, n, v)) {
      if (bad.empty()) { bad = n; }
      return false;
    }
    if (shape != nullptr) { *shape = i->shape; }
    return true;
  };
  auto f32 = [&](const std::string& n, SharedBuffer* out) {
    *out = ws.derived(kKey + n, [&]() -> SharedBuffer {
      std::vector<float> v;
      if (!host(n, &v, nullptr)) { return {}; }
      return relayvsr::upload_f32(mc, v);
    });
    if (out->empty()) { if (bad.empty()) { bad = n; } return false; }
    _held += pages(out->byte_size());
    return true;
  };
  // A convolution's weight as Vidu's GEMM reads it: half [cout, kp],
  // column ((dt kh + dy) kw + dx) cin + c, zero past the taps. `rows`
  // concatenates several [cout, cin] linears (the attention's q | k | v).
  auto conv = [&](const std::vector<std::string>& names, Conv* c) {
    std::vector<std::int64_t> sh;
    {
      std::vector<float> probe;
      if (!host(names[0] + ".weight", &probe, &sh)) { return false; }
    }
    c->cin = (int)sh[1];
    c->kt = sh.size() == 5 ? (int)sh[2] : 1;
    c->kh = sh.size() == 5 ? (int)sh[3] : 1;
    c->kw = sh.size() == 5 ? (int)sh[4] : 1;
    const int one = (int)sh[0];
    c->cout = one * (int)names.size();
    const int k = c->kt * c->kh * c->kw * c->cin;
    c->kp = round64(k);
    std::string key = kKey;
    for (const auto& n : names) { key += n + "|"; }
    c->w = ws.derived(key + "w", [&]() -> SharedBuffer {
      std::vector<__fp16> w((std::size_t)c->cout * c->kp, (__fp16)0.0f);
      for (std::size_t r = 0; r < names.size(); ++r) {
        std::vector<float> v;
        if (!host(names[r] + ".weight", &v, nullptr)) { return {}; }
        for (int o = 0; o < one; ++o) {
          for (int ci = 0; ci < c->cin; ++ci) {
            for (int dt = 0; dt < c->kt; ++dt) {
              for (int dy = 0; dy < c->kh; ++dy) {
                for (int dx = 0; dx < c->kw; ++dx) {
                  const std::size_t s =
                      ((((std::size_t)o * c->cin + ci) * c->kt + dt) *
                           c->kh + dy) * c->kw + dx;
                  const std::size_t col =
                      (((std::size_t)dt * c->kh + dy) * c->kw + dx) *
                          c->cin + ci;
                  w[((std::size_t)r * one + o) * c->kp + col] =
                      (__fp16)v[s];
                }
              }
            }
          }
        }
      }
      SharedBuffer b = mc->make_shared_buffer(w.size() * 2);
      if (!b.empty()) { std::memcpy(b.contents(), w.data(), w.size() * 2); }
      return b;
    });
    c->b = ws.derived(key + "b", [&]() -> SharedBuffer {
      std::vector<float> all;
      for (const auto& n : names) {
        std::vector<float> v;
        if (!host(n + ".bias", &v, nullptr)) { return {}; }
        all.insert(all.end(), v.begin(), v.end());
      }
      return relayvsr::upload_f32(mc, all);
    });
    if (c->w.empty() || c->b.empty()) { return false; }
    _held += pages(c->w.byte_size()) + pages(c->b.byte_size());
    if (c->kt == 3) {
      // Summed over time in f32, rounded once.
      c->kpf = round64(c->kh * c->kw * c->cin);
      c->wf = ws.derived(key + "wf", [&]() -> SharedBuffer {
        std::vector<float> v;
        if (!host(names[0] + ".weight", &v, nullptr)) { return {}; }
        std::vector<__fp16> w((std::size_t)c->cout * c->kpf, (__fp16)0.0f);
        const int taps = c->kh * c->kw;
        for (int o = 0; o < c->cout; ++o) {
          for (int ci = 0; ci < c->cin; ++ci) {
            for (int t = 0; t < taps; ++t) {
              float sum = 0.0f;
              for (int dt = 0; dt < 3; ++dt) {
                sum += v[(((std::size_t)o * c->cin + ci) * 3 + dt) * taps + t];
              }
              w[(std::size_t)o * c->kpf + (std::size_t)t * c->cin + ci] =
                  (__fp16)sum;
            }
          }
        }
        SharedBuffer b = mc->make_shared_buffer(w.size() * 2);
        if (!b.empty()) { std::memcpy(b.contents(), w.data(), w.size() * 2); }
        return b;
      });
      if (c->wf.empty()) { return false; }
      _held += pages(c->wf.byte_size());
    }
    return true;
  };
  auto norm = [&](const std::string& p, Norm* n) {
    std::vector<std::int64_t> sh;
    std::vector<float> v;
    if (!host(p + ".weight", &v, &sh)) { return false; }
    n->c = (int)sh[0];
    return f32(p + ".weight", &n->g) && f32(p + ".bias", &n->b);
  };
  auto res = [&](const std::string& p, Res* r) {
    if (!norm(p + ".norm1", &r->n1) || !norm(p + ".norm2", &r->n2) ||
        !conv({p + ".conv1"}, &r->c1) || !conv({p + ".conv2"}, &r->c2)) {
      return false;
    }
    r->c1.sp = r->c2.sp = 1;
    r->cin = r->c1.cin;
    r->cout = r->c2.cout;
    r->has_sc = ws.src().info(p + ".conv_shortcut.weight") != nullptr;
    if (r->has_sc && !conv({p + ".conv_shortcut"}, &r->sc)) { return false; }
    return true;
  };
  auto attn = [&](const std::string& p, Attn* a) {
    if (!norm(p + ".group_norm", &a->gn) ||
        !conv({p + ".to_q", p + ".to_k", p + ".to_v"}, &a->qkv) ||
        !conv({p + ".to_out.0"}, &a->out)) {
      return false;
    }
    a->c = a->gn.c;
    return a->c == 512;
  };
  auto n = std::make_unique<Net>();
  n->encoder = enc;
  bool ok = conv({pre + "conv_in"}, &n->in) &&
            conv({pre + "conv_out"}, &n->out) &&
            norm(pre + "conv_norm_out", &n->nout) &&
            res(pre + "mid_block.resnets.0", &n->m0) &&
            res(pre + "mid_block.resnets.1", &n->m1) &&
            attn(pre + "mid_block.attentions.0", &n->at);
  n->in.sp = n->out.sp = 1;
  for (int i = 0; ok && i < 4; ++i) {
    Net::Level& L = n->lv[i];
    const std::string b = pre + (enc ? "down_blocks." : "up_blocks.") +
                          std::to_string(i) + ".";
    for (int r = 0; r < (enc ? 2 : 3); ++r) {
      L.res.emplace_back();
      ok = ok && res(b + "resnets." + std::to_string(r), &L.res.back());
    }
    if (!ok) { break; }
    L.c = std::max(L.res.front().cin, L.res.back().cout);
    if (enc && ws.src().info(b + "downsamplers.0.conv.weight") != nullptr) {
      L.down = true;
      ok = conv({b + "downsamplers.0.conv"}, &L.conv);
      L.tdown = L.conv.kt == 3;
      L.conv.ss = 2;
      L.conv.ts = L.tdown ? 2 : 1;
      L.conv.sp = 0;   // F.pad (0, 1, 0, 1): read as zero past the edge
    }
    if (!enc &&
        ws.src().info(b + "upsamplers.0.upscale_conv.weight") != nullptr) {
      ok = conv({b + "upsamplers.0.upscale_conv"}, &L.up) &&
           conv({b + "upsamplers.0.conv"}, &L.conv);
      L.conv.sp = 1;
      L.tr = L.up.cout / (4 * L.conv.cin);
      ok = ok && (L.tr == 1 || L.tr == 2) &&
           L.up.cout == 4 * L.tr * L.conv.cin;
    }
  }
  if (!ok) {
    if (err != nullptr) {
      *err = fmt("seedvr2 vae: the {} did not load ({})",
                 enc ? "encoder" : "decoder", bad.empty() ? "shapes" : bad)();
    }
    return false;
  }
  if (n->out.cout != (enc ? 2 * kLatent : 3) ||
      n->in.cin != (enc ? 3 : kLatent)) {
    if (err != nullptr) {
      *err = "seedvr2 vae: not SeedVR2's 16-latent RGB autoencoder";
    }
    return false;
  }
  (enc ? _enc : _dec) = std::move(n);
  return true;
}

// ---- one encode / decode ---------------------------------------------------

struct MetalSeedVr2Vae::Run {
  MetalSeedVr2Vae& v;
  ComputeEncoder enc;
  bool single = false;   // a one-frame clip: no window outlives its frame
  // A causal convolution's three-frame window and where it stands.
  struct Win {
    SharedBuffer own;
    SharedBuffer* b = nullptr;
    int fill = 0;        // stride-2: frames held (1 or 2) since the last
    bool started = false;
  };
  std::map<const Conv*, Win> wins;
  // The activations: the VAE's, shared by every session (they run one at
  // a time), so tiles of one frame reuse one set.
  std::map<std::string, SharedBuffer>& bufs;
  std::string err;

  explicit Run(MetalSeedVr2Vae& m) : v(m), bufs(m._bufs) {}

  SharedBuffer&
  buf(const std::string& name, std::uint64_t bytes)
  {
    SharedBuffer& b = bufs[name];
    if (b.empty() || b.byte_size() < bytes) {
      b = SharedBuffer();
      b = v._mc->make_shared_buffer(std::max<std::uint64_t>(bytes, 256));
      if (b.empty() && err.empty()) { err = "out of memory"; }
    }
    return b;
  }

  // The window of `c` at a frame of n pixels: its own for a clip, one
  // shared per level for a single frame.
  Win&
  win(const Conv& c, int level, std::uint64_t n)
  {
    const std::uint64_t bytes =
        (single ? 1 : 3) * n * (std::uint64_t)c.cin * 2;
    if (single) {
      Win& w = wins[(const Conv*)(std::uintptr_t)(level + 1)];
      w.started = false;
      w.fill = 0;
      w.b = &buf("win" + std::to_string(level), bytes);
      return w;
    }
    Win& w = wins[&c];
    if (w.own.empty()) {
      w.own = v._mc->make_shared_buffer(bytes);
      if (w.own.empty() && err.empty()) { err = "out of memory"; }
    }
    w.b = &w.own;
    return w;
  }

  // Slot s of a window; a one-frame clip's window is its one frame.
  std::size_t slot_off(const Conv& c, std::uint64_t n, int s) const
  {
    return single ? 0 : (std::size_t)s * n * (std::size_t)c.cin * 2;
  }

  void
  window_op(const Conv& c, Win& w, std::uint64_t n, int mode)
  {
    const unsigned e = (unsigned)(n * (std::uint64_t)c.cin);
    enc.set_function(v._fn_window);
    enc.set_buffer(0, *w.b);
    enc.set_constant(1, e);
    enc.set_constant(2, mode);
    enc.dispatch({e, 1, 1}, {256, 1, 1});
  }

  void
  conv_(const Conv& c, const SharedBuffer& x, bool xhalf,
        const SharedBuffer& xc, int nc, int hi, int wi, int ho, int wo,
        const SharedBuffer& y, const SharedBuffer* add, bool fold = false)
  {
    ConvP p{};
    p.ti = nc > 0 ? nc : 1;
    p.hi = hi; p.wi = wi;
    p.to = 1; p.ho = ho; p.wo = wo;
    p.cin = c.cin; p.cout = c.cout; p.xs = c.cin;
    p.kt = c.kt; p.kh = c.kh; p.kw = c.kw;
    p.ts = 1; p.ss = c.ss; p.tp = 0; p.sp = c.sp;
    p.up = 0; p.nc = nc;
    p.k = c.kt * c.kh * c.kw * c.cin;
    p.kp = c.kp;
    if (fold) {
      // Over the frame itself, with the time-summed taps.
      p.kt = 1;
      p.k = c.kh * c.kw * c.cin;
      p.kp = c.kpf;
      p.nc = 0;
      p.ti = 1;
    }
    p.m = ho * wo;
    p.add = add != nullptr ? 1 : 0;
    p.ilv = 0;
    p.bias = 1;
    v._flops.gemm(p.m, p.cout, p.k);
    enc.set_function(xhalf ? v._fn_conv_h : v._fn_conv_f);
    enc.set_buffer(0, x);
    enc.set_buffer(1, xc);
    enc.set_buffer(2, fold ? c.wf : c.w);
    enc.set_buffer(3, c.b);
    enc.set_buffer(4, add != nullptr ? *add : v._dummy);
    enc.set_buffer(5, y);
    enc.set_constant(6, p);
    enc.dispatch({(unsigned)((c.cout + 63) / 64) * 128u,
                  (unsigned)((p.m + 63) / 64), 1},
                 {128, 1, 1});
  }

  // A 1 x 1 (or k x 1 x 1 spatial) convolution of one frame.
  void
  direct(const Conv& c, const SharedBuffer& x, bool xhalf, int hi, int wi,
         const SharedBuffer& y, const SharedBuffer* add = nullptr)
  {
    const int ho = c.ss == 2 ? hi / 2 : hi, wo = c.ss == 2 ? wi / 2 : wi;
    conv_(c, x, xhalf, v._dummy, 0, hi, wi, ho, wo, y, add);
  }

  // A stride-1 causal convolution over its window, the current frame in
  // slot 2 (written by the caller).
  void
  causal(const Conv& c, Win& w, int hi, int wi, const SharedBuffer& y,
         const SharedBuffer* add = nullptr)
  {
    const std::uint64_t n = (std::uint64_t)hi * wi;
    if (single) {
      conv_(c, *w.b, true, v._dummy, 0, hi, wi, hi, wi, y, add, true);
      return;
    }
    if (!w.started) {
      window_op(c, w, n, 0);
      w.started = true;
    }
    conv_(c, *w.b, true, *w.b, 3, hi, wi, hi, wi, y, add);
    window_op(c, w, n, 1);
  }

  // GroupNorm of an f32 frame [n, C], into half at (yh, off) or f32 yf.
  void
  gn(const SharedBuffer& x, std::uint64_t n, const Norm& nm, bool silu,
     const SharedBuffer* yh, std::size_t off, const SharedBuffer* yf)
  {
    const int C = nm.c;
    const int chunks = (int)((n + 255) / 256);
    SharedBuffer& part = buf("gn.part", (std::uint64_t)chunks * 32 * 4);
    SharedBuffer& st = buf("gn.stat", 64 * 4);
    const float cnt = (float)((double)n * (C / 32));
    const float eps = 1e-6f;
    for (int mode = 0; mode < 2; ++mode) {
      enc.set_function(v._fn_part);
      enc.set_buffer(0, x);
      enc.set_buffer(1, part);
      enc.set_buffer(2, st);
      enc.set_constant(3, (int)n);
      enc.set_constant(4, C);
      enc.set_constant(5, mode);
      enc.dispatch({(unsigned)(256 * chunks), 1, 1}, {256, 1, 1});
      enc.set_function(v._fn_stat);
      enc.set_buffer(0, part);
      enc.set_buffer(1, st, (std::size_t)mode * 32 * 4);
      enc.set_constant(2, chunks);
      enc.set_constant(3, cnt);
      enc.set_constant(4, eps);
      enc.set_constant(5, mode);
      enc.dispatch({32u * 256u, 1, 1}, {256, 1, 1});
    }
    const unsigned tot = (unsigned)(n * (std::uint64_t)C);
    enc.set_function(v._fn_apply);
    enc.set_buffer(0, x);
    enc.set_buffer(1, st);
    enc.set_buffer(2, st, 32 * 4);
    enc.set_buffer(3, nm.g);
    enc.set_buffer(4, nm.b);
    enc.set_buffer(5, yh != nullptr ? *yh : v._dummy, yh ? off : 0);
    enc.set_buffer(6, yf != nullptr ? *yf : v._dummy);
    enc.set_constant(7, C);
    enc.set_constant(8, silu ? 1 : 0);
    enc.set_constant(9, yh != nullptr ? 1 : 0);
    enc.set_constant(10, tot);
    enc.dispatch({tot, 1, 1}, {256, 1, 1});
  }

  void
  to_half(const SharedBuffer& x, std::uint64_t e, const SharedBuffer& y,
          std::size_t off)
  {
    enc.set_function(v._fn_half);
    enc.set_buffer(0, x);
    enc.set_buffer(1, y, off);
    enc.set_constant(2, (unsigned)e);
    enc.dispatch({(unsigned)e, 1, 1}, {256, 1, 1});
  }

  // A resnet on one frame at a level: x -> y (both f32 [n, C]).
  void
  res(const Res& r, int level, int h, int w, const SharedBuffer& x,
      const SharedBuffer& y)
  {
    const std::uint64_t n = (std::uint64_t)h * w;
    const std::string L = std::to_string(level);
    SharedBuffer& hb = buf("H" + L, n * (std::uint64_t)r.cout * 4);
    Win& w1 = win(r.c1, level, n);
    gn(x, n, r.n1, true, w1.b, slot_off(r.c1, n, 2), nullptr);
    causal(r.c1, w1, h, w, hb);
    Win& w2 = win(r.c2, level, n);
    gn(hb, n, r.n2, true, w2.b, slot_off(r.c2, n, 2), nullptr);
    const SharedBuffer* add = &x;
    if (r.has_sc) {
      SharedBuffer& sb = buf("S" + L, n * (std::uint64_t)r.cout * 4);
      direct(r.sc, x, false, h, w, sb);
      add = &sb;
    }
    causal(r.c2, w2, h, w, y, add);
  }

  // The mid attention on one frame: x -> y.
  void
  attn(const Attn& a, int h, int w, const SharedBuffer& x,
       const SharedBuffer& y)
  {
    const std::uint64_t n = (std::uint64_t)h * w;
    const int C = a.c;
    SharedBuffer& nb = buf("A.n", n * C * 2);
    SharedBuffer& qkv = buf("A.qkv", n * 3 * C * 4);
    SharedBuffer& q = buf("A.q", n * C * 2);
    SharedBuffer& k = buf("A.k", n * C * 2);
    SharedBuffer& vv = buf("A.v", n * C * 2);
    SharedBuffer& o = buf("A.o", n * C * 2);
    gn(x, n, a.gn, false, &nb, 0, nullptr);
    direct(a.qkv, nb, true, h, w, qkv);
    enc.set_function(v._fn_split);
    enc.set_buffer(0, qkv);
    enc.set_buffer(1, q);
    enc.set_buffer(2, k);
    enc.set_buffer(3, vv);
    enc.set_constant(4, C);
    enc.set_constant(5, (int)n);
    enc.dispatch({(unsigned)C, (unsigned)n, 1}, {256, 1, 1});
    const float scale = 1.0f / std::sqrt((float)C);
    const int hw = (int)n;
    v._flops.attention(1, (long long)n * (long long)n, C);
    if (v._split) {
      constexpr int kT = 32;
      metal_compute::contract::SteelAttnParams p{};
      p.B = 1; p.H = 1; p.D = C;
      p.qL = hw; p.kL = hw; p.gqa_factor = 1;
      p.scale = scale;
      p.NQ = (hw + kT - 1) / kT;
      p.NK = p.NQ;
      p.NQ_aligned = hw / kT;
      p.NK_aligned = p.NQ_aligned;
      p.qL_rem = hw - p.NQ_aligned * kT;
      p.kL_rem = p.qL_rem;
      p.qL_off = 0;
      for (int i = 0; i < 2; ++i) { p.Q_strides[i] = (std::int64_t)hw * C; }
      p.Q_strides[2] = C;
      for (int i = 0; i < 3; ++i) {
        p.K_strides[i] = p.V_strides[i] = p.O_strides[i] = p.Q_strides[i];
      }
      enc.set_function(v._fn_attn_split[p.qL_rem == 0 ? 1 : 0]);
      enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, vv);
      enc.set_buffer(3, o);
      enc.set_constant(4, p);
      enc.dispatch({32u * (unsigned)p.NQ, 2u, 4u}, {32u, 2u, 4u});
    } else {
      enc.set_function(v._fn_attn);
      enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, vv);
      enc.set_buffer(3, o);
      enc.set_constant(4, scale); enc.set_constant(5, hw);
      enc.set_constant(6, C); enc.set_constant(7, 1); enc.set_constant(8, 1);
      enc.set_constant(9, hw); enc.set_constant(10, hw);
      const unsigned nt = 8u * 32u;
      enc.dispatch({nt, 1, (unsigned)((hw + 31) / 32)}, {nt, 1, 1});
    }
    direct(a.out, o, true, h, w, y, &x);
  }

  // The mid block at the latent level: x -> x (through b).
  void
  mid(const Net& net, int h, int w, const SharedBuffer& x,
      const SharedBuffer& b)
  {
    res(net.m0, 9, h, w, x, b);
    attn(net.at, h, w, b, x);
    res(net.m1, 9, h, w, x, b);
  }
};

void
MetalSeedVr2Vae::release_scratch()
{
  _bufs.clear();
}

// ---- sessions ---------------------------------------------------------------

struct MetalSeedVr2Vae::Session {
  explicit Session(MetalSeedVr2Vae& m) : r(m) {}
  Run r;
  bool encoder = true;
  int H = 0, W = 0;          // pixels
  int frames = 0;            // pushed
  int latents = 0;           // made (encode) / pushed (decode)
  SharedBuffer* in = nullptr;    // one frame or latent, staged
  SharedBuffer* lat = nullptr;   // encode: one latent out
  std::vector<SharedBuffer*> outs;   // decode: up to 4 frames out
};

MetalSeedVr2Vae::SessionPtr::SessionPtr() = default;
MetalSeedVr2Vae::SessionPtr::~SessionPtr() = default;
MetalSeedVr2Vae::SessionPtr::SessionPtr(SessionPtr&&) noexcept = default;
MetalSeedVr2Vae::SessionPtr&
MetalSeedVr2Vae::SessionPtr::operator=(SessionPtr&&) noexcept = default;

MetalSeedVr2Vae::SessionPtr
MetalSeedVr2Vae::begin(bool encoder, int H, int W, bool single,
                       std::string* err)
{
  SessionPtr sp;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "seedvr2 vae: " + m; }
    return SessionPtr{};
  };
  if (encoder ? !_enc : !_dec) {
    return fail(encoder ? "no encoder loaded" : "no decoder loaded");
  }
  if (H % 16 != 0 || W % 16 != 0 || H < 16 || W < 16) {
    return fail(fmt("a clip is a multiple of 16 a side (got {} x {})", W,
                    H)());
  }
  sp.s = std::make_unique<Session>(*this);
  Session& s = *sp.s;
  s.encoder = encoder;
  s.H = H;
  s.W = W;
  s.r.single = single;
  const int h = H / 8, w = W / 8;
  s.in = &s.r.buf("io.in", encoder ? (std::uint64_t)3 * H * W * 4
                                     : (std::uint64_t)kLatent * h * w * 4);
  if (encoder) {
    s.lat = &s.r.buf("io.lat", (std::uint64_t)kLatent * h * w * 4);
  } else {
    for (int k = 0; k < 4; ++k) {
      s.outs.push_back(&s.r.buf("io.out" + std::to_string(k),
                                (std::uint64_t)3 * H * W * 4));
    }
  }
  // The GroupNorm's partials at the frame's largest plane, made now: grown
  // mid-buffer, a smaller one bound earlier in it would be let go.
  s.r.buf("gn.part", (((std::uint64_t)H * W + 255) / 256) * 32 * 4);
  s.r.buf("gn.stat", 64 * 4);
  if (!s.r.err.empty()) { return fail(s.r.err); }
  _flops.begin();
  return sp;
}

bool
MetalSeedVr2Vae::encode_push(SessionPtr& sp, const float* px,
                             float* latent, bool* emitted, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "seedvr2 vae: " + m; }
    return false;
  };
  *emitted = false;
  if (!sp.s || !sp.s->encoder) { return fail("not an encode session"); }
  Session& s = *sp.s;
  Run& r = s.r;
  if (r.single && s.frames > 0) {
    return fail("a one-frame session takes one frame");
  }
  const Net& net = *_enc;
  std::memcpy(s.in->contents(), px, (std::size_t)3 * s.H * s.W * 4);
  r.enc = _stream.begin_compute();
  int h = s.H, w = s.W;
  std::uint64_t n = (std::uint64_t)h * w;
  Run::Win& wi = r.win(net.in, 0, n);
  r.enc.set_function(_fn_in);
  r.enc.set_buffer(0, *s.in);
  r.enc.set_buffer(1, *wi.b, r.slot_off(net.in, n, 2));
  r.enc.set_constant(2, 3);
  r.enc.set_constant(3, 1);
  r.enc.set_constant(4, h);
  r.enc.set_constant(5, w);
  r.enc.set_constant(6, 0);
  r.enc.set_constant(7, 1.0f);
  r.enc.dispatch({3u, (unsigned)w, (unsigned)h}, {4, 8, 8});
  SharedBuffer* cur = &r.buf("X0", n * 128 * 4);
  r.causal(net.in, wi, h, w, *cur);
  bool emit = true;
  for (int i = 0; i < 4 && emit; ++i) {
    const Net::Level& L = net.lv[i];
    const std::string Ls = std::to_string(i);
    n = (std::uint64_t)h * w;
    SharedBuffer* a = &r.buf("A" + Ls, n * L.c * 4);
    SharedBuffer* b = &r.buf("B" + Ls, n * L.c * 4);
    r.res(L.res[0], i, h, w, *cur, *a);
    r.res(L.res[1], i, h, w, *a, *b);
    cur = b;
    if (!L.down) { continue; }
    const int h2 = h / 2, w2 = w / 2;
    const std::uint64_t n2 = (std::uint64_t)h2 * w2;
    SharedBuffer& out =
        r.buf("X" + std::to_string(i + 1), n2 * L.conv.cout * 4);
    if (!L.tdown) {
      r.direct(L.conv, *cur, false, h, w, out);
    } else {
      // The stride-2 causal convolution: it emits at the stream's first
      // frame and then every second one, keeping one frame between.
      Run::Win& wd = r.win(L.conv, i, n);
      const int slot = !wd.started ? 2 : wd.fill;   // 1, then 2
      r.to_half(*cur, n * L.conv.cin, *wd.b,
                r.slot_off(L.conv, n, slot));
      bool now = false;
      if (!wd.started) {
        if (!r.single) { r.window_op(L.conv, wd, n, 0); }
        wd.started = true;
        now = true;
      } else if (slot == 2) {
        now = true;
      }
      if (now && r.single) {
        r.conv_(L.conv, *wd.b, true, _dummy, 0, h, w, h2, w2, out, nullptr,
                true);
        wd.fill = 1;
      } else if (now) {
        r.conv_(L.conv, *wd.b, true, *wd.b, 3, h, w, h2, w2, out, nullptr);
        if (!r.single) { r.window_op(L.conv, wd, n, 2); }
        wd.fill = 1;
      } else {
        wd.fill = 2;
        emit = false;
      }
    }
    cur = &out;
    h = h2;
    w = w2;
  }
  if (emit) {
    n = (std::uint64_t)h * w;
    SharedBuffer& mb = r.buf("M", n * 512 * 4);
    r.mid(net, h, w, *cur, mb);
    Run::Win& wo = r.win(net.out, 4, n);
    r.gn(mb, n, net.nout, true, wo.b, r.slot_off(net.out, n, 2),
         nullptr);
    SharedBuffer& y = r.buf("Y", n * 32 * 4);
    r.causal(net.out, wo, h, w, y);
    r.enc.set_function(_fn_out);
    r.enc.set_buffer(0, y);
    r.enc.set_buffer(1, *s.lat);
    r.enc.set_constant(2, kLatent);
    r.enc.set_constant(3, 2 * kLatent);
    r.enc.set_constant(4, 1);
    r.enc.set_constant(5, h);
    r.enc.set_constant(6, w);
    r.enc.set_constant(7, 0);
    r.enc.set_constant(8, kScale);
    r.enc.dispatch({(unsigned)w, (unsigned)h, (unsigned)kLatent},
                   {8, 8, 4});
  }
  r.enc.end();
  _flops.flush(_stream);
  if (!r.err.empty()) { return fail(r.err); }
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail("the encode failed: " + ge);
  }
  ++s.frames;
  if (emit) {
    std::memcpy(latent, s.lat->contents(),
                (std::size_t)kLatent * (s.H / 8) * (s.W / 8) * 4);
    ++s.latents;
    *emitted = true;
  }
  return true;
}

bool
MetalSeedVr2Vae::decode_push(SessionPtr& sp, const float* latent,
                             const FrameOut& out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "seedvr2 vae: " + m; }
    return false;
  };
  if (!sp.s || sp.s->encoder) { return fail("not a decode session"); }
  Session& s = *sp.s;
  Run& r = s.r;
  if (r.single && s.latents > 0) {
    return fail("a one-frame session takes one latent");
  }
  const Net& net = *_dec;
  const int h = s.H / 8, w = s.W / 8;
  const bool first = s.latents == 0;
  std::memcpy(s.in->contents(), latent, (std::size_t)kLatent * h * w * 4);
  int made = 0;
  r.enc = _stream.begin_compute();
  std::uint64_t n = (std::uint64_t)h * w;
  Run::Win& wi = r.win(net.in, 0, n);
  r.enc.set_function(_fn_in);
  r.enc.set_buffer(0, *s.in);
  r.enc.set_buffer(1, *wi.b, r.slot_off(net.in, n, 2));
  r.enc.set_constant(2, kLatent);
  r.enc.set_constant(3, 1);
  r.enc.set_constant(4, h);
  r.enc.set_constant(5, w);
  r.enc.set_constant(6, 0);
  r.enc.set_constant(7, 1.0f / kScale);
  r.enc.dispatch({(unsigned)kLatent, (unsigned)w, (unsigned)h}, {16, 4, 4});
  SharedBuffer& x0 = r.buf("D.x", n * 512 * 4);
  SharedBuffer& m = r.buf("D.m", n * 512 * 4);
  r.causal(net.in, wi, h, w, x0);
  r.mid(net, h, w, x0, m);
  // The up path, depth first: a level's frame through its resnets, then
  // each frame its upsample makes through the levels below.
  std::function<void(int, const SharedBuffer&, int, int)> up =
      [&](int i, const SharedBuffer& x, int hh, int ww) {
        const Net::Level& L = net.lv[i];
        const std::string Ls = std::to_string(i);
        const std::uint64_t nn = (std::uint64_t)hh * ww;
        SharedBuffer& a = r.buf("dA" + Ls, nn * L.c * 4);
        SharedBuffer& b = r.buf("dB" + Ls, nn * L.c * 4);
        const SharedBuffer* cur = &x;
        for (std::size_t k = 0; k < L.res.size(); ++k) {
          const SharedBuffer& dst = (k % 2 == 0) ? a : b;
          r.res(L.res[k], i, hh, ww, *cur, dst);
          cur = &dst;
        }
        if (L.tr == 0) {
          // The tail: GroupNorm + SiLU, conv_out, the frame out.
          Run::Win& wo = r.win(net.out, 4, nn);
          r.gn(*cur, nn, net.nout, true, wo.b,
               r.slot_off(net.out, nn, 2), nullptr);
          SharedBuffer& y = r.buf("dY", nn * 3 * 4);
          r.causal(net.out, wo, hh, ww, y);
          r.enc.set_function(_fn_out);
          r.enc.set_buffer(0, y);
          r.enc.set_buffer(1, *s.outs[(std::size_t)made]);
          r.enc.set_constant(2, 3);
          r.enc.set_constant(3, 3);
          r.enc.set_constant(4, 1);
          r.enc.set_constant(5, hh);
          r.enc.set_constant(6, ww);
          r.enc.set_constant(7, 0);
          r.enc.set_constant(8, 1.0f);
          r.enc.dispatch({(unsigned)ww, (unsigned)hh, 3u}, {16, 16, 1});
          ++made;
          return;
        }
        const int c = L.conv.cin;
        SharedBuffer& u =
            r.buf("dU" + Ls, nn * (std::uint64_t)L.up.cout * 4);
        r.direct(L.up, *cur, false, hh, ww, u);
        const int h2 = 2 * hh, w2 = 2 * ww;
        const std::uint64_t n2 = (std::uint64_t)h2 * w2;
        SharedBuffer& nx = r.buf("dX" + std::to_string(i + 1),
                                 n2 * (std::uint64_t)L.conv.cout * 4);
        for (int sub = 0; sub < L.tr; ++sub) {
          // The clip's first latent doubles to ONE frame: the reference
          // drops the second of the pair.
          if (L.tr == 2 && first && sub == 1) { continue; }
          Run::Win& wu = r.win(L.conv, i + 1, n2);
          r.enc.set_function(_fn_shuffle);
          r.enc.set_buffer(0, u);
          r.enc.set_buffer(1, *wu.b, r.slot_off(L.conv, n2, 2));
          r.enc.set_constant(2, hh);
          r.enc.set_constant(3, ww);
          r.enc.set_constant(4, c);
          r.enc.set_constant(5, L.tr);
          r.enc.set_constant(6, sub);
          r.enc.dispatch({(unsigned)c, (unsigned)w2, (unsigned)h2},
                         {64, 2, 2});
          r.causal(L.conv, wu, h2, w2, nx);
          up(i + 1, nx, h2, w2);
        }
      };
  up(0, m, h, w);
  r.enc.end();
  _flops.flush(_stream);
  if (!r.err.empty()) { return fail(r.err); }
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail("the decode failed: " + ge);
  }
  ++s.latents;
  for (int k = 0; k < made; ++k) {
    if (!out(s.frames++, (const float*)s.outs[(std::size_t)k]->contents())) {
      return true;
    }
  }
  return true;
}

bool
MetalSeedVr2Vae::encode(int frames, int H, int W, const FrameIn& frame,
                        SharedBuffer* latent, std::string* err)
{
  if (frames < 1 || (frames - 1) % 4 != 0) {
    if (err != nullptr) {
      *err = fmt("seedvr2 vae: an encode takes 1 + 4n frames (got {})",
                 frames)();
    }
    return false;
  }
  SessionPtr sp = begin(true, H, W, frames == 1, err);
  if (!sp) { return false; }
  const int Tl = (frames - 1) / 4 + 1, h8 = H / 8, w8 = W / 8;
  const std::size_t plane = (std::size_t)h8 * w8;
  const std::uint64_t lbytes = (std::uint64_t)kLatent * Tl * plane * 4;
  if (latent->empty() || latent->byte_size() < lbytes) {
    *latent = _mc->make_shared_buffer(lbytes);
    if (latent->empty()) {
      if (err != nullptr) { *err = "seedvr2 vae: out of memory"; }
      return false;
    }
  }
  std::vector<float> px((std::size_t)3 * H * W), one(kLatent * plane);
  int tl = 0;
  for (int t = 0; t < frames; ++t) {
    if (!frame(t, px.data())) {
      if (err != nullptr) {
        *err = fmt("seedvr2 vae: frame {} was not given", t)();
      }
      return false;
    }
    bool emitted = false;
    if (!encode_push(sp, px.data(), one.data(), &emitted, err)) {
      return false;
    }
    if (!emitted) { continue; }
    float* dst = (float*)latent->contents();
    for (int c = 0; c < kLatent; ++c) {
      std::memcpy(dst + ((std::size_t)c * Tl + tl) * plane,
                  one.data() + (std::size_t)c * plane, plane * 4);
    }
    ++tl;
  }
  return tl == Tl;
}

bool
MetalSeedVr2Vae::decode(const SharedBuffer& latent, int T, int h, int w,
                        const FrameOut& out, std::string* err)
{
  if (T < 1 ||
      latent.byte_size() < (std::uint64_t)kLatent * T * h * w * 4) {
    if (err != nullptr) {
      *err = "seedvr2 vae: the latent is not f32 [16, T, h, w]";
    }
    return false;
  }
  SessionPtr sp = begin(false, 8 * h, 8 * w, T == 1, err);
  if (!sp) { return false; }
  const std::size_t plane = (std::size_t)h * w;
  std::vector<float> one(kLatent * plane);
  const float* src = (const float*)latent.contents();
  bool go = true;
  for (int t = 0; t < T && go; ++t) {
    for (int c = 0; c < kLatent; ++c) {
      std::memcpy(one.data() + (std::size_t)c * plane,
                  src + ((std::size_t)c * T + t) * plane, plane * 4);
    }
    if (!decode_push(sp,
                     one.data(),
                     [&](int k, const float* f) { return go = out(k, f); },
                     err)) {
      return false;
    }
  }
  return true;
}

// ---- what a run holds -------------------------------------------------------

namespace {

// The working set of one frame's pass at a level, by the buffers Run
// makes (names are the Run's): the activations (A, B, H, S, ...), the
// GroupNorm's partials, and the causal windows -- one shared per level
// for a single frame, else one per causal convolution, every one kept.
struct Tally {
  std::map<std::string, std::uint64_t> bufs;
  std::uint64_t wins = 0;
  void buf(const std::string& n, std::uint64_t b)
  {
    auto& v = bufs[n];
    v = std::max(v, pages(b));
  }
  std::uint64_t total() const
  {
    std::uint64_t t = wins;
    for (const auto& [n, b] : bufs) { t += b; }
    return t;
  }
};

// A causal window of `c` channels at n pixels: one shared per level for a
// single frame (one slot), else every conv's own (three).
void
tally_win(Tally& t, bool single, const std::string& name, std::uint64_t n,
          int c)
{
  if (single) {
    t.buf(name, n * c * 2);
  } else {
    t.wins += pages(3 * n * c * 2);
  }
}

void
tally_res(Tally& t, bool single, int level, std::uint64_t n, int cin,
          int cout)
{
  const std::string L = std::to_string(level);
  t.buf("H" + L, n * cout * 4);
  if (cin != cout) { t.buf("S" + L, n * cout * 4); }
  t.buf("gn.part", ((n + 255) / 256) * 32 * 4);
  const std::uint64_t w1 = pages(3 * n * cin * 2), w2 = pages(3 * n * cout * 2);
  if (single) {
    t.buf("win" + L, n * std::max(cin, cout) * 2);
  } else {
    t.wins += w1 + w2;
  }
}

void
tally_mid(Tally& t, bool single, std::uint64_t n)
{
  tally_res(t, single, 9, n, 512, 512);
  tally_res(t, single, 9, n, 512, 512);
  t.buf("A.n", n * 512 * 2);
  t.buf("A.qkv", n * 3 * 512 * 4);
  for (const char* k : {"A.q", "A.k", "A.v", "A.o"}) {
    t.buf(k, n * 512 * 2);
  }
}

}  // namespace

std::uint64_t
MetalSeedVr2Vae::encode_bytes(int frames, int H, int W)
{
  std::uint64_t b = 0, w = 0;
  encode_parts(frames, H, W, &b, &w);
  return b + w;
}

std::uint64_t
MetalSeedVr2Vae::decode_bytes(int T, int h, int w)
{
  std::uint64_t b = 0, wi = 0;
  decode_parts(T, h, w, &b, &wi);
  return b + wi;
}

void
MetalSeedVr2Vae::encode_parts(int frames, int H, int W, std::uint64_t* bufs,
                              std::uint64_t* wins)
{
  const bool single = frames <= 1;
  Tally t;
  const int ch[4] = {128, 256, 512, 512};
  std::uint64_t n = (std::uint64_t)H * W;
  t.buf("io.in", 3 * n * 4);
  t.buf("io.lat", (n / 64) * kLatent * 4);
  // conv_in's window (3 channels), its output.
  tally_win(t, single, "win0", n, 3);
  t.buf("X0", n * 128 * 4);
  int prev = 128;
  for (int i = 0; i < 4; ++i) {
    const std::string Ls = std::to_string(i);
    const int c = ch[i];
    t.buf("A" + Ls, n * std::max(prev, c) * 4);
    t.buf("B" + Ls, n * std::max(prev, c) * 4);
    tally_res(t, single, i, n, prev, c);
    tally_res(t, single, i, n, c, c);
    prev = c;
    if (i < 3) {
      t.buf("X" + std::to_string(i + 1), (n / 4) * c * 4);
      if (i >= 1) {
        if (single) {
          t.buf("win" + Ls, n * c * 2);
        } else {
          t.wins += pages(3 * n * c * 2);
        }
      }
      n /= 4;
    }
  }
  tally_mid(t, single, n);
  t.buf("M", n * 512 * 4);
  t.buf("Y", n * 32 * 4);
  tally_win(t, single, "win4", n, 512);
  t.buf("gn.stat", 256);
  *wins = t.wins;
  t.wins = 0;
  *bufs = t.total();
}

void
MetalSeedVr2Vae::decode_parts(int T, int h, int w, std::uint64_t* bufs,
                              std::uint64_t* wins)
{
  const bool single = T <= 1;
  Tally t;
  std::uint64_t n = (std::uint64_t)h * w;
  t.buf("io.in", n * kLatent * 4);
  t.buf("io.outs", 4 * pages((std::uint64_t)3 * 64 * n * 4));
  tally_win(t, single, "win0", n, kLatent);
  t.buf("D.x", n * 512 * 4);
  t.buf("D.m", n * 512 * 4);
  tally_mid(t, single, n);
  const int ch[4] = {512, 512, 256, 128};
  int prev = 512;
  for (int i = 0; i < 4; ++i) {
    const std::string Ls = std::to_string(i);
    const int c = ch[i];
    t.buf("dA" + Ls, n * std::max(prev, c) * 4);
    t.buf("dB" + Ls, n * std::max(prev, c) * 4);
    tally_res(t, single, i, n, prev, c);
    tally_res(t, single, i, n, c, c);
    tally_res(t, single, i, n, c, c);
    prev = c;
    if (i < 3) {
      const int tr = i < 2 ? 2 : 1;
      t.buf("dU" + Ls, n * 4 * tr * c * 4);
      n *= 4;
      t.buf("dX" + std::to_string(i + 1), n * c * 4);
      if (single) {
        t.buf("win" + std::to_string(i + 1), n * c * 2);
      } else {
        t.wins += pages(3 * n * c * 2);
      }
    }
  }
  t.buf("dY", n * 3 * 4);
  tally_win(t, single, "win4", n, 128);
  t.buf("gn.stat", 256);
  *wins = t.wins;
  t.wins = 0;
  *bufs = t.total();
}

}  // namespace genai
}  // namespace vpipe
