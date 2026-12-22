#include "generative-models/triposplat/triposplat-pipeline.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/flux2/metal-flux2-vae.h"
#include "generative-models/pil-resize.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/trellis2/metal-dinov3.h"
#include "generative-models/triposplat/metal-triposplat-flow.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using metal_compute::SharedBuffer;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

constexpr int kCanvas = 1024;
constexpr const char* kFlowRel = "diffusion_models/triposplat_fp16.safetensors";
constexpr const char* kDecRel =
    "vae/triposplat_vae_decoder_fp16.safetensors";
constexpr const char* kDinoRel = "clip_vision/dino_v3_vit_h.safetensors";
constexpr const char* kVaeRel = "vae/flux2-vae.safetensors";

// Pillow's MULDIV255 / DIV255.
inline int
muldiv255_(int a, int b)
{
  const int t = a * b + 128;
  return ((t >> 8) + t) >> 8;
}

// Image.resize of an "RGBA" picture with LANCZOS: through "RGBa" (each
// colour premultiplied by its alpha, MULDIV255), resampled, back to
// "RGBA" (255 c / a, truncated; untouched where a is 0 or 255). Planar
// [4, sh, sw] -> [4, dh, dw]. The same size is a copy.
void
resize_rgba_(const std::vector<std::uint8_t>& src, int sh, int sw,
             std::vector<std::uint8_t>* dst, int dh, int dw)
{
  const std::size_t sp = (std::size_t)sh * sw, dp = (std::size_t)dh * dw;
  if (sh == dh && sw == dw) {
    *dst = src;
    return;
  }
  std::vector<std::uint8_t> pre(src.size());
  for (std::size_t i = 0; i < sp; ++i) {
    const int a = src[3 * sp + i];
    for (int c = 0; c < 3; ++c) {
      pre[c * sp + i] = (std::uint8_t)muldiv255_(src[c * sp + i], a);
    }
    pre[3 * sp + i] = (std::uint8_t)a;
  }
  dst->assign(4 * dp, 0);
  pil_resize_u8(pre.data(), 4, sh, sw, dst->data(), dh, dw,
                PilFilter::kLanczos);
  for (std::size_t i = 0; i < dp; ++i) {
    const int a = (*dst)[3 * dp + i];
    if (a == 0 || a == 255) { continue; }
    for (int c = 0; c < 3; ++c) {
      const int v = 255 * (int)(*dst)[c * dp + i] / a;
      (*dst)[c * dp + i] = (std::uint8_t)std::min(v, 255);
    }
  }
}

std::string
resolve_part_(const std::string& named, const std::string& root,
              const char* rel)
{
  if (!named.empty()) {
    std::error_code ec;
    if (fs::is_regular_file(named, ec)) { return named; }
    const fs::path f = fs::path(named) / fs::path(rel).filename();
    if (fs::is_regular_file(f, ec)) { return f.string(); }
    const fs::path g = fs::path(named) / rel;
    if (fs::is_regular_file(g, ec)) { return g.string(); }
    return {};
  }
  const fs::path f = fs::path(root) / rel;
  std::error_code ec;
  return fs::is_regular_file(f, ec) ? f.string() : std::string();
}

// The repository a path names: itself, or the folder two levels above
// one of its files (diffusion_models/x.safetensors).
std::string
root_of_(const std::string& path)
{
  std::error_code ec;
  fs::path p(path);
  if (fs::is_regular_file(p, ec)) { p = p.parent_path().parent_path(); }
  return p.string();
}

}  // namespace

bool
TripoSplatParams::from_flex(const FlexData& cfg, TripoSplatParams* out,
                            std::string* err)
{
  TripoSplatParams p;
  if (cfg.is_null()) {
    *out = p;
    return true;
  }
  if (!cfg.is_object()) {
    return fail_(err, "triposplat: the model config is not an object");
  }
  auto o = cfg.as_object();
  auto num = [&](const char* k, double lo, double hi, double* v) {
    if (!o.contains(k)) { return true; }
    const FlexData x = o.at(k);
    if (!x.is_int() && !x.is_uint() && !x.is_real()) {
      return fail_(err, fmt("triposplat: '{}' is not a number", k)());
    }
    const double d = x.as_real(0.0);
    if (!(d >= lo && d <= hi)) {
      return fail_(err, fmt("triposplat: '{}' must be in [{}, {}], got {}",
                            k, lo, hi, d)());
    }
    *v = d;
    return true;
  };
  auto str = [&](const char* k, std::string* v) {
    if (!o.contains(k)) { return true; }
    if (!o.at(k).is_string()) {
      return fail_(err, fmt("triposplat: '{}' is not a string", k)());
    }
    *v = std::string(o.at(k).as_string());
    return true;
  };
  double steps = p.steps, gs = p.gaussians, er = p.erode;
  if (!num("steps", 1, 200, &steps) ||
      !num("guidance_scale", 1, 20, &p.guidance) ||
      !num("shift", 0.1, 20, &p.shift) ||
      !num("gaussians", TripoSplat::kMinGaussians,
           TripoSplat::kMaxGaussians, &gs) ||
      !num("erode_radius", 0, 8, &er) ||
      !str("image_encoder", &p.image_encoder) || !str("vae", &p.vae)) {
    return false;
  }
  p.steps = (int)steps;
  p.gaussians = (int)gs;
  p.erode = (int)er;
  if ((double)p.steps != steps || (double)p.erode != er ||
      (double)p.gaussians != gs) {
    return fail_(err, "triposplat: steps, gaussians and erode_radius are "
                      "whole numbers");
  }
  *out = p;
  return true;
}

bool
TripoSplat::recognizes(const std::string& path)
{
  std::error_code ec;
  const fs::path root = root_of_(path);
  return fs::is_regular_file(root / kFlowRel, ec) &&
         fs::is_regular_file(root / kDecRel, ec);
}

bool
TripoSplat::resolve(const std::string& root_in, const std::string& dino,
                    const std::string& vae, Paths* out, std::string* err)
{
  Paths p;
  p.root = root_of_(root_in);
  p.flow = resolve_part_({}, p.root, kFlowRel);
  p.decoder = resolve_part_({}, p.root, kDecRel);
  p.dino = resolve_part_(dino, p.root, kDinoRel);
  p.vae = resolve_part_(vae, p.root, kVaeRel);
  if (p.flow.empty() || p.decoder.empty()) {
    return fail_(err, fmt("triposplat: {} holds no {} and {} (VAST-AI/"
                          "TripoSplat's layout)", p.root, kFlowRel,
                          kDecRel)());
  }
  if (p.dino.empty()) {
    return fail_(err, fmt("triposplat: no image encoder ({}{})",
                          dino.empty() ? p.root + "/" : dino + ": ",
                          kDinoRel)());
  }
  if (p.vae.empty()) {
    return fail_(err, fmt("triposplat: no FLUX.2 VAE ({}{})",
                          vae.empty() ? p.root + "/" : vae + ": ",
                          kVaeRel)());
  }
  *out = p;
  return true;
}

bool
TripoSplat::gaussian_count(int n, int* out, std::string* err)
{
  if (n < kMinGaussians || n > kMaxGaussians) {
    return fail_(err, fmt("triposplat: gaussians must be in [{}, {}], got "
                          "{}", kMinGaussians, kMaxGaussians, n)());
  }
  *out = (int)std::nearbyint((double)n / 32.0) * 32;
  return true;
}

std::vector<double>
TripoSplat::schedule(int steps, double shift)
{
  std::vector<double> t((std::size_t)steps + 1);
  const double step = -1.0 / (double)steps;
  for (int i = 0; i <= steps; ++i) {
    // numpy's linspace: arange * step + start, the last point exact.
    const double l = i == steps ? 0.0 : (double)i * step + 1.0;
    t[(std::size_t)i] = shift * l / (1.0 + (shift - 1.0) * l);
  }
  return t;
}

TripoSplat::~TripoSplat() = default;

std::unique_ptr<TripoSplat>
TripoSplat::open(const Paths& paths, metal_compute::MetalCompute* mc,
                 const SessionContextIntf* session, int i8_tier,
                 bool autotune, std::string* err)
{
  std::unique_ptr<TripoSplat> m(new TripoSplat());
  m->_paths = paths;
  m->_mc = mc;
  m->_session = session;
  {
    auto ws = open_weight_set(paths.dino, session);
    if (!ws) {
      fail_(err, "triposplat: the image encoder did not open: " + paths.dino);
      return nullptr;
    }
    MetalDinov3::Config c;
    if (!MetalDinov3::config_from_weights(*ws, &c, err)) { return nullptr; }
    c.final_norm = true;
    m->_dino = MetalDinov3::load(ws, mc, c, err);
    if (!m->_dino) { return nullptr; }
  }
  {
    auto ws = open_weight_set(paths.vae, session);
    if (!ws) {
      fail_(err, "triposplat: the VAE did not open: " + paths.vae);
      return nullptr;
    }
    // FLUX.2's AutoencoderKLFlux2 as published; the whitening's eps the
    // reference's BatchNorm1d (1e-5).
    MetalFlux2Vae::Config c;
    c.bn_eps = 1e-5f;
    c.autotune = autotune;
    m->_vae = MetalFlux2Vae::load(ws, mc, c, /*with_encoder=*/true);
    if (!m->_vae) {
      fail_(err, "triposplat: the FLUX.2 VAE did not load: " + paths.vae);
      return nullptr;
    }
  }
  {
    auto ws = open_weight_set(paths.flow, session);
    MetalTripoSplatFlow::Config c;
    if (!ws || !MetalTripoSplatFlow::config_from_weights(*ws, &c, err)) {
      if (err != nullptr && err->empty()) {
        *err = "triposplat: the flow model did not open: " + paths.flow;
      }
      return nullptr;
    }
    c.i8_tier = i8_tier;
    c.autotune = autotune;
    m->_flow = MetalTripoSplatFlow::load(ws, mc, c, err);
    if (!m->_flow) { return nullptr; }
  }
  {
    auto ws = open_weight_set(paths.decoder, session);
    MetalTripoSplatDecoder::Config c;
    if (!ws || !MetalTripoSplatDecoder::config_from_weights(*ws, &c, err)) {
      if (err != nullptr && err->empty()) {
        *err = "triposplat: the decoder did not open: " + paths.decoder;
      }
      return nullptr;
    }
    c.i8_tier = i8_tier;
    c.autotune = autotune;
    m->_dec = MetalTripoSplatDecoder::load(ws, mc, c, err);
    if (!m->_dec) { return nullptr; }
  }
  return m;
}

std::vector<std::pair<std::string, std::uint64_t>>
TripoSplat::holdings() const
{
  std::vector<std::pair<std::string, std::uint64_t>> h;
  std::error_code ec;
  h.emplace_back(_paths.dino, _dino ? _dino->held_bytes() : 0);
  h.emplace_back(_paths.vae, _vae ? (std::uint64_t)fs::file_size(
                                        _paths.vae, ec) : 0);
  h.emplace_back(_paths.flow, _flow ? _flow->held_bytes() : 0);
  h.emplace_back(_paths.decoder, _dec ? _dec->held_bytes() : 0);
  return h;
}

bool
TripoSplat::plan_weights(
    const Paths& p, int i8_tier,
    std::vector<std::pair<std::string, std::uint64_t>>* out,
    std::string* err)
{
  (void)err;
  out->clear();
  MetalDinov3::Config dc;
  dc.dim = 1280;
  dc.layers = 32;
  dc.heads = 20;
  dc.ffn = 5120;
  dc.gated = true;
  dc.final_norm = true;
  out->emplace_back(p.dino, MetalDinov3::weight_bytes(dc));
  // The VAE as its file (f32): the f16 halves, and on matrix cores each
  // 3x3 conv's hardware twin beside them.
  std::error_code ec;
  const auto vsz = fs::file_size(p.vae, ec);
  out->emplace_back(p.vae, ec ? 0 : (std::uint64_t)vsz);
  MetalTripoSplatFlow::Config fc;
  fc.i8_tier = i8_tier;
  out->emplace_back(p.flow, MetalTripoSplatFlow::weight_bytes(fc));
  MetalTripoSplatDecoder::Config ec2;
  ec2.i8_tier = i8_tier;
  out->emplace_back(p.decoder, MetalTripoSplatDecoder::weight_bytes(ec2));
  return true;
}

std::uint64_t
TripoSplat::run_bytes(int gaussians, int i8_tier, bool autotune)
{
  using U = std::uint64_t;
  const int ctx = 1 + 4 + (kCanvas / 16) * (kCanvas / 16);
  MetalDinov3::Config dc;
  dc.dim = 1280;
  dc.layers = 32;
  dc.heads = 20;
  dc.ffn = 5120;
  dc.gated = true;
  dc.final_norm = true;
  MetalFlux2Vae::Config vc;
  // The host's: the canvas, the tokens and the VAE's noise, then the
  // Gaussians -- the decoder's features (14 floats a Gaussian) and the
  // Gaussians assembled from them (as many), both alive in assemble().
  const U host_in = (U)kCanvas * kCanvas * (3 * 4 + 3) +   // pixels
                    (U)ctx * (1280 + 128) * 4 +            // the tokens
                    (U)32 * 128 * 128 * 4 +                // its noise
                    (U)std::max(gaussians, 0) * 14 * 4 * 2;
  const U encode = std::max<U>(
      MetalDinov3::scratch_bytes(dc, kCanvas),
      (U)MetalFlux2Vae::encode_peak_bytes(vc, kCanvas, kCanvas, true,
                                          false) +
          (U)3 * kCanvas * kCanvas * 2);
  MetalTripoSplatFlow::Config fc;
  fc.i8_tier = i8_tier;
  fc.autotune = autotune;
  // The sampler's host state: the latent, its velocity twice and the
  // guided one.
  const U flow = MetalTripoSplatFlow::scratch_bytes(fc, ctx) +
                 (U)fc.tokens * (U)fc.in_ch * 4 * 4;
  MetalTripoSplatDecoder::Config ec;
  ec.i8_tier = i8_tier;
  ec.autotune = autotune;
  const int pts = std::max(1, gaussians / ec.per_point);
  const U dec = MetalTripoSplatDecoder::scratch_bytes(ec, pts, fc.tokens);
  return std::max({encode, flow, dec}) + host_in;
}

bool
TripoSplat::preprocess(const std::uint8_t* rgba, int h, int w, int erode,
                       std::vector<std::uint8_t>* rgb, std::string* err)
{
  if (h <= 0 || w <= 0) { return fail_(err, "triposplat: an empty picture"); }
  std::vector<std::uint8_t> src(rgba, rgba + (std::size_t)4 * h * w);
  // Its shorter side to the canvas (Python's round, half to even).
  const double s = (double)kCanvas / (double)std::min(w, h);
  const int nw = std::max(1, (int)std::nearbyint((double)w * s));
  const int nh = std::max(1, (int)std::nearbyint((double)h * s));
  std::vector<std::uint8_t> im;
  resize_rgba_(src, h, w, &im, nh, nw);
  const std::size_t P = (std::size_t)nh * nw;
  std::uint8_t* alpha = im.data() + 3 * P;
  if (*std::min_element(alpha, alpha + P) == 255) {
    return fail_(err, "triposplat: the picture has no transparency -- "
                      "background removal is not part of this stage (cut "
                      "the object out first: an RGBA picture, or a mask)");
  }
  if (erode > 0) {
    // ImageFilter.MinFilter(2 r + 1): the edges replicated.
    std::vector<std::uint8_t> a(alpha, alpha + P);
    const int r = erode;
    for (int y = 0; y < nh; ++y) {
      for (int x = 0; x < nw; ++x) {
        int mn = 255;
        for (int dy = -r; dy <= r; ++dy) {
          const int yy = std::clamp(y + dy, 0, nh - 1);
          for (int dx = -r; dx <= r; ++dx) {
            const int xx = std::clamp(x + dx, 0, nw - 1);
            mn = std::min(mn, (int)a[(std::size_t)yy * nw + xx]);
          }
        }
        alpha[(std::size_t)y * nw + x] = (std::uint8_t)mn;
      }
    }
  }
  int x0 = nw, y0 = nh, x1 = -1, y1 = -1;
  for (int y = 0; y < nh; ++y) {
    for (int x = 0; x < nw; ++x) {
      if (alpha[(std::size_t)y * nw + x] == 0) { continue; }
      x0 = std::min(x0, x);
      x1 = std::max(x1, x);
      y0 = std::min(y0, y);
      y1 = std::max(y1, y);
    }
  }
  if (x1 < 0) {
    return fail_(err, "triposplat: the picture is fully transparent");
  }
  const double cx = (x0 + x1) / 2.0, cy = (y0 + y1) / 2.0;
  const double half = std::max(x1 - x0, y1 - y0) / 2.0 * 1.2;
  // int() truncates toward zero.
  const int bx0 = (int)(cx - half), by0 = (int)(cy - half);
  const int bx1 = (int)(cx + half), by1 = (int)(cy + half);
  const int cw = bx1 - bx0, ch = by1 - by0;
  if (cw <= 0 || ch <= 0) {
    return fail_(err, "triposplat: the object's box is empty");
  }
  // The crop, zero (transparent) outside the picture.
  std::vector<std::uint8_t> crop((std::size_t)4 * cw * ch, 0);
  const std::size_t CP = (std::size_t)cw * ch;
  for (int y = 0; y < ch; ++y) {
    const int sy = by0 + y;
    if (sy < 0 || sy >= nh) { continue; }
    for (int x = 0; x < cw; ++x) {
      const int sx = bx0 + x;
      if (sx < 0 || sx >= nw) { continue; }
      for (int c = 0; c < 4; ++c) {
        crop[c * CP + (std::size_t)y * cw + x] =
            im[c * P + (std::size_t)sy * nw + sx];
      }
    }
  }
  std::vector<std::uint8_t> sq;
  resize_rgba_(crop, ch, cw, &sq, kCanvas, kCanvas);
  // Pasted on black through its alpha: DIV255(c a).
  const std::size_t Q = (std::size_t)kCanvas * kCanvas;
  rgb->assign(3 * Q, 0);
  for (std::size_t i = 0; i < Q; ++i) {
    const int a = sq[3 * Q + i];
    for (int c = 0; c < 3; ++c) {
      (*rgb)[c * Q + i] = (std::uint8_t)muldiv255_(sq[c * Q + i], a);
    }
  }
  return true;
}

bool
TripoSplat::encode(const std::vector<std::uint8_t>& rgb,
                   const std::vector<float>& noise, std::vector<float>* f1,
                   std::vector<float>* f2, std::string* err)
{
  const std::size_t Q = (std::size_t)kCanvas * kCanvas;
  if (rgb.size() != 3 * Q || noise.size() != (std::size_t)32 * 128 * 128) {
    return fail_(err, "triposplat: the prepared picture is not [3, 1024, "
                      "1024] or the noise not [32, 128, 128]");
  }
  // DINOv3: ToTensor, then ImageNet's mean / std.
  {
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> px(3 * Q);
    for (int c = 0; c < 3; ++c) {
      for (std::size_t i = 0; i < Q; ++i) {
        px[c * Q + i] = ((float)rgb[c * Q + i] / 255.0f - mean[c]) / stdv[c];
      }
    }
    if (!_dino->features(px, kCanvas, f1, err)) { return false; }
  }
  // The VAE: the picture in [-1, 1], its posterior sampled with `noise`.
  {
    SharedBuffer img = _mc->make_shared_buffer(3 * Q * 2);
    auto* d = (std::uint16_t*)img.contents();
    for (std::size_t i = 0; i < 3 * Q; ++i) {
      d[i] = relayvsr::to_f16((float)rgb[i] / 255.0f * 2.0f - 1.0f);
    }
    SharedBuffer lat = _vae->encode(img, kCanvas, kCanvas, noise.data());
    if (lat.empty()) { return fail_(err, "triposplat: the VAE failed"); }
    // [128, 64, 64] channel-first -> tokens [5 + 4096, 128], five zero
    // rows first (the DINOv3 tokens' class and registers).
    const int g = kCanvas / 16, C = 128;
    f2->assign((std::size_t)(5 + g * g) * C, 0.0f);
    const auto* s = (const std::uint16_t*)lat.contents();
    for (int c = 0; c < C; ++c) {
      for (int i = 0; i < g * g; ++i) {
        (*f2)[(std::size_t)(5 + i) * C + c] =
            relayvsr::from_f16(s[(std::size_t)c * g * g + i]);
      }
    }
  }
  return true;
}

bool
TripoSplat::sample(const std::vector<float>& noise_lat,
                   const std::vector<float>& noise_cam, const Options& o,
                   std::vector<float>* lat, std::vector<float>* cam,
                   std::string* err,
                   const std::function<void(double, const char*)>& progress,
                   const std::function<bool()>& stop)
{
  const std::vector<double> ts = schedule(o.steps, o.shift);
  *lat = noise_lat;
  *cam = noise_cam;
  std::vector<float> v, vc, nv, nvc;
  const bool cfg = o.guidance > 1.0;
  const float g = (float)o.guidance, g1 = (float)(o.guidance - 1.0);
  for (int i = 0; i < o.steps; ++i) {
    if (stop && stop()) {
      if (err != nullptr) { err->clear(); }
      return false;
    }
    const double t = ts[(std::size_t)i], tp = ts[(std::size_t)i + 1];
    if (!_flow->forward(*lat, *cam, t, false, &v, &vc, err)) { return false; }
    if (cfg) {
      if (stop && stop()) {
        if (err != nullptr) { err->clear(); }
        return false;
      }
      if (!_flow->forward(*lat, *cam, t, true, &nv, &nvc, err)) {
        return false;
      }
      for (std::size_t k = 0; k < v.size(); ++k) {
        v[k] = g * v[k] - g1 * nv[k];
      }
      for (std::size_t k = 0; k < vc.size(); ++k) {
        vc[k] = g * vc[k] - g1 * nvc[k];
      }
    }
    const float dt = (float)(t - tp);
    for (std::size_t k = 0; k < lat->size(); ++k) {
      (*lat)[k] -= v[k] * dt;
    }
    for (std::size_t k = 0; k < cam->size(); ++k) {
      (*cam)[k] -= vc[k] * dt;
    }
    if (progress) {
      progress((double)(i + 1) / (double)o.steps, "sampling");
    }
  }
  return true;
}

bool
TripoSplat::run(const std::uint8_t* rgba, int h, int w, const Options& o,
                Result* out, std::string* err,
                const std::function<void(double, const char*)>& progress,
                const std::function<bool()>& stop)
{
  using clock = std::chrono::steady_clock;
  int count = 0;
  if (!gaussian_count(o.gaussians, &count, err)) { return false; }
  if (o.steps <= 0) { return fail_(err, "triposplat: steps must be > 0"); }
  *out = Result{};
  auto phase = [&](const char* name, clock::time_point t0, double f0,
                   double f1) {
    out->phases.push_back(
        {name, std::chrono::duration<double>(clock::now() - t0).count(),
         f1 - f0});
  };
  auto report = [&](double lo, double hi) {
    return [&, lo, hi](double f, const char* what) {
      if (progress) { progress(lo + (hi - lo) * f, what); }
    };
  };
  if (!preprocess(rgba, h, w, o.erode, &out->prepared, err)) { return false; }
  // The noise, drawn as the reference draws it from one generator: the
  // VAE's posterior, the latent, the camera.
  TorchCpuRandn gen(o.seed);
  const std::vector<float> n_vae = gen.randn((std::size_t)32 * 128 * 128);
  const MetalTripoSplatFlow::Config& fc = _flow->config();
  const std::vector<float> n_lat =
      gen.randn((std::size_t)fc.tokens * fc.in_ch);
  const std::vector<float> n_cam = gen.randn_serial((std::size_t)fc.cam_ch);
  auto t0 = clock::now();
  double fl0 = _dino->flops_counted() + (double)_vae->gpu_flops().flushed();
  std::vector<float> f1, f2;
  if (progress) { progress(0.0, "encoding"); }
  if (!encode(out->prepared, n_vae, &f1, &f2, err)) { return false; }
  double fl1 = _dino->flops_counted() + (double)_vae->gpu_flops().flushed();
  phase("encode", t0, fl0, fl1);
  if (stop && stop()) {
    if (err != nullptr) { err->clear(); }
    return false;
  }
  t0 = clock::now();
  fl0 = _flow->flops_counted();
  const int ctx = (int)(f1.size() / (std::size_t)fc.cond1);
  if (!_flow->set_cond(f1, f2, ctx, err)) { return false; }
  std::vector<float> lat;
  const bool ok = sample(n_lat, n_cam, o, &lat, &out->camera, err,
                         report(0.05, 0.85), stop);
  _flow->release_cond();
  _flow->release_scratch();
  if (!ok) { return false; }
  phase("flow", t0, fl0, _flow->flops_counted());
  t0 = clock::now();
  fl0 = _dec->flops_counted();
  if (progress) { progress(0.85, "decoding"); }
  if (!_dec->set_latent(lat, fc.tokens, err)) { return false; }
  std::mt19937_64 rng(o.seed ^ 0x7269706f53706c61ull);
  auto uniform = [&rng]() {
    return (float)((double)(rng() >> 40) * (1.0 / 16777216.0));
  };
  std::vector<float> pts, feats;
  const int n_pts = count / _dec->config().per_point;
  bool dok = _dec->sample_points(n_pts, uniform, &pts, err) &&
             _dec->gaussian_features(pts, &feats, err);
  _dec->release_latent();
  _dec->release_scratch();
  if (!dok) { return false; }
  _dec->assemble(pts, feats, &out->gaussians);
  phase("decode", t0, fl0, _dec->flops_counted());
  for (const Result::Phase& p : out->phases) { out->flops += p.flops; }
  out->i8_gemms = _flow->i8_gemms() + _dec->i8_gemms();
  if (progress) { progress(1.0, "done"); }
  return true;
}

}  // namespace genai
}  // namespace vpipe
