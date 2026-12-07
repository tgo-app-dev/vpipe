#include "generative-models/kandinsky-sr/kandinsky-sr.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/flux2/metal-flux2-vae.h"
#include "generative-models/weight-set.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace kandinsky_sr {

namespace {

FlexData
read_json_(const fs::path& p)
{
  std::ifstream in(p);
  if (!in) { return {}; }
  FlexData fd = FlexData::from_json(in);
  return fd.is_object() ? fd : FlexData{};
}

// torch's cubic convolution coefficients at offset t, A = -0.75
// (UpSample.h get_cubic_upsample_coefficients).
void
cubic_coeffs_(float t, float w[4])
{
#pragma clang fp contract(off)
  const float A = -0.75f;
  auto c1 = [A](float x) {
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
  };
  auto c2 = [A](float x) {
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
  };
  w[0] = c2(t + 1.0f);
  w[1] = c1(t);
  w[2] = c1(1.0f - t);
  w[3] = c2((1.0f - t) + 1.0f);
}

struct Taps {
  std::vector<int> idx;     // [n, 4], clamped
  std::vector<float> w;     // [n, 4]
};

Taps
taps_(int in, int out)
{
#pragma clang fp contract(off)
  Taps t;
  t.idx.resize((std::size_t)out * 4);
  t.w.resize((std::size_t)out * 4);
  const float scale = (float)in / (float)out;
  for (int o = 0; o < out; ++o) {
    const float real = scale * ((float)o + 0.5f) - 0.5f;
    const float fl = std::floor(real);
    const int i0 = (int)fl;
    cubic_coeffs_(real - fl, &t.w[(std::size_t)o * 4]);
    for (int k = 0; k < 4; ++k) {
      t.idx[(std::size_t)o * 4 + (std::size_t)k] =
          std::min(std::max(i0 - 1 + k, 0), in - 1);
    }
  }
  return t;
}

}  // namespace

bool
is_root(const std::string& path)
{
  std::error_code ec;
  const fs::path r(path);
  if (!fs::is_directory(r, ec)) { return false; }
  const FlexData mi = read_json_(r / "model_index.json");
  if (!mi.is_object()) { return false; }
  const auto o = mi.as_object();
  return o.contains("_class_name") &&
         std::string(o.at("_class_name").as_string("")) ==
             "KandinskyImageSRPipeline" &&
         fs::is_directory(r / "transformer", ec) &&
         fs::is_directory(r / "vae", ec);
}

bool
resolve(const std::string& path, Files* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!is_root(path)) {
    return fail(fmt("'{}' is not a Kandinsky ImageSR bundle (a directory "
                    "holding model_index.json -- KandinskyImageSRPipeline "
                    "-- with transformer/ and vae/)", path)());
  }
  out->root = path;
  out->transformer = (fs::path(path) / "transformer").string();
  out->vae = (fs::path(path) / "vae").string();
  return true;
}

bool
read_bundle(const std::string& root, Bundle* out, std::string* err)
{
  const FlexData mi = read_json_(fs::path(root) / "model_index.json");
  if (!mi.is_object()) {
    if (err != nullptr) {
      *err = fmt("no readable model_index.json under '{}'", root)();
    }
    return false;
  }
  const auto o = mi.as_object();
  Bundle b;
  if (o.contains("upscale_factors") && o.at("upscale_factors").is_array()) {
    b.factors.clear();
    const FlexData f = o.at("upscale_factors");
    for (const auto& v : f.as_array()) {
      b.factors.push_back((int)v.as_real(0.0));
    }
  }
  if (o.contains("one_step_t_by_factor") &&
      o.at("one_step_t_by_factor").is_object()) {
    const FlexData d = o.at("one_step_t_by_factor");
    for (const auto& [k, v] : d.as_object()) {
      b.default_t[std::atoi(std::string(k).c_str())] =
          (float)v.as_real(0.0);
    }
  }
  if (o.contains("tile_size")) {
    b.tile = (int)o.at("tile_size").as_real(b.tile);
  }
  if (o.contains("overlap")) {
    b.overlap = (float)o.at("overlap").as_real(b.overlap);
  }
  *out = b;
  return true;
}

bool
creativity_timestep(const Bundle& b, int factor, int level, float* t)
{
  static const float kX1[9] = {0.005f, 0.015f, 0.025f, 0.035f, 0.05f,
                               0.07f,  0.086f, 0.10f,  0.118f};
  static const float kX1Legacy[9] = {0.005f, 0.01f, 0.015f, 0.02f, 0.025f,
                                     0.035f, 0.05f, 0.07f,  0.10f};
  static const float kX2[9] = {0.07f, 0.086f, 0.118f, 0.134f, 0.15f,
                               0.18f, 0.21f,  0.27f,  0.30f};
  static const float kX4[9] = {0.17f,  0.1885f, 0.207f, 0.2255f, 0.244f,
                               0.278f, 0.312f,  0.346f, 0.38f};
  if (level < 0 || level > 8) { return false; }
  const float* row = nullptr;
  if (factor == 1) {
    // The first x1 bundle recorded its default (0.035) before the presets
    // were recalibrated, and keeps its own row.
    const auto it = b.default_t.find(1);
    row = it != b.default_t.end() && std::fabs(it->second - 0.035f) < 1e-6f
              ? kX1Legacy
              : kX1;
  } else if (factor == 2) {
    row = kX2;
  } else if (factor == 4) {
    row = kX4;
  } else {
    return false;
  }
  *t = row[level];
  return true;
}

std::vector<int>
tile_positions(int length, int tile, int stride)
{
  if (length <= tile) { return {0}; }
  std::vector<int> p;
  for (int i = 0; i < length - tile; i += stride) { p.push_back(i); }
  if (p.back() + tile < length) { p.push_back(length - tile); }
  return p;
}

Plan
plan(int h, int w, int factor, int tile, float overlap)
{
  Plan p;
  p.factor = factor;
  p.tile = tile;
  p.lq_tile = tile / factor;
  // Python's int(lq_tile * (1.0 - overlap)), in double.
  p.stride = std::max(1, (int)((double)p.lq_tile * (1.0 - (double)overlap)));
  p.h = h;
  p.w = w;
  p.ph = std::max(h, p.lq_tile);
  p.pw = std::max(w, p.lq_tile);
  p.tops = tile_positions(p.ph, p.lq_tile, p.stride);
  p.lefts = tile_positions(p.pw, p.lq_tile, p.stride);
  return p;
}

void
bicubic_tile(const float* src, int sh, int sw, int y0, int x0, int s,
             float* dst, int T)
{
#pragma clang fp contract(off)
  const std::size_t plane = (std::size_t)T * T;
  if (s == T) {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < T; ++y) {
        const float* r = src + ((std::size_t)c * sh + (std::size_t)(y0 + y)) *
                                   (std::size_t)sw + (std::size_t)x0;
        float* d = dst + c * plane + (std::size_t)y * T;
        for (int x = 0; x < T; ++x) {
          d[x] = std::min(std::max(r[x], 0.0f), 1.0f);
        }
      }
    }
    return;
  }
  const Taps ty = taps_(s, T), tx = taps_(s, T);
  const Taps* pty = &ty;
  const Taps* ptx = &tx;
  // A row of output per job: each output is the four rows' x-sums, each
  // weighted by its y-tap and added in turn (torch's Interpolate<2>).
  dispatch_apply((std::size_t)3 * T,
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(std::size_t job) {
#pragma clang fp contract(off)
    const int c = (int)(job / (std::size_t)T), y = (int)(job % (std::size_t)T);
    const float* base = src + (std::size_t)c * sh * sw;
    const int* yi = &pty->idx[(std::size_t)y * 4];
    const float* yw = &pty->w[(std::size_t)y * 4];
    float* d = dst + c * plane + (std::size_t)y * T;
    for (int x = 0; x < T; ++x) {
      const int* xi = &ptx->idx[(std::size_t)x * 4];
      const float* xw = &ptx->w[(std::size_t)x * 4];
      float out = 0.0f;
      for (int j = 0; j < 4; ++j) {
        const float* r = base + (std::size_t)(y0 + yi[j]) * sw + x0;
        float t = r[xi[0]] * xw[0];
        for (int i = 1; i < 4; ++i) { t += r[xi[i]] * xw[i]; }
        out = j == 0 ? t * yw[0] : out + t * yw[j];
      }
      d[x] = std::min(std::max(out, 0.0f), 1.0f);
    }
  });
}

std::vector<float>
window(int n, bool lo, bool hi)
{
#pragma clang fp contract(off)
  std::vector<float> w((std::size_t)n);
  const float two_pi = (float)(2.0 * M_PI);
  for (int i = 0; i < n; ++i) {
    const float a = two_pi * (float)i / (float)n;
    w[(std::size_t)i] = 0.5f - 0.5f * (float)std::cos((double)a);
  }
  if (lo) {
    for (int i = 0; i < n / 2; ++i) { w[(std::size_t)i] = 1.0f; }
  }
  if (hi) {
    for (int i = n / 2; i < n; ++i) { w[(std::size_t)i] = 1.0f; }
  }
  return w;
}

std::uint64_t
Canvas::bytes(const Plan& p)
{
  const std::uint64_t px =
      (std::uint64_t)p.ph * p.factor * (std::uint64_t)p.pw * p.factor;
  return px * 16u;
}

std::uint64_t
host_bytes(const Plan& p)
{
  // The picture as the stage hands it over, and beside it, where it is
  // smaller than one tile, upscale()'s padded copy; a tile in and out; a
  // tile's two bicubic tap tables (4 indices and 4 weights an output row
  // or column) and its two blend windows; the canvas.
  const bool padded = p.ph != p.h || p.pw != p.w;
  const std::uint64_t T = (std::uint64_t)p.tile;
  return (std::uint64_t)3 * p.h * p.w * 4u +
         (padded ? (std::uint64_t)3 * p.ph * p.pw * 4u : 0u) +
         2u * 3u * T * T * 4u + 2u * T * 8u * 4u + 2u * T * 4u +
         Canvas::bytes(p);
}

bool
upscale(const float* in, const Plan& p, const TileFn& fn, Canvas* out)
{
#pragma clang fp contract(off)
  const int T = p.tile, f = p.factor;
  const int H = p.ph * f, W = p.pw * f;
  // The picture padded to one tile, replicating its last row and column
  // (F.pad(mode="replicate")): only where it is smaller than one.
  std::vector<float> padded;
  const float* src = in;
  if (p.ph != p.h || p.pw != p.w) {
    padded.resize((std::size_t)3 * p.ph * p.pw);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < p.ph; ++y) {
        const int sy = std::min(y, p.h - 1);
        for (int x = 0; x < p.pw; ++x) {
          const int sx = std::min(x, p.w - 1);
          padded[((std::size_t)c * p.ph + y) * p.pw + x] =
              in[((std::size_t)c * p.h + sy) * p.w + sx];
        }
      }
    }
    src = padded.data();
  }
  out->h = p.out_h();
  out->w = p.out_w();
  out->rgb.assign((std::size_t)3 * H * W, 0.0f);
  out->wsum.assign((std::size_t)H * W, 0.0f);
  std::vector<float> tin((std::size_t)3 * T * T), tout(tin.size());
  const int rows = (int)p.tops.size(), cols = (int)p.lefts.size();
  const int count = rows * cols;
  int index = 0;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c, ++index) {
      const int top = p.tops[(std::size_t)r], left = p.lefts[(std::size_t)c];
      bicubic_tile(src, p.ph, p.pw, top, left, p.lq_tile, tin.data(), T);
      if (!fn(index, count, tin.data(), tout.data())) { return false; }
      const std::vector<float> wy = window(T, r == 0, r == rows - 1);
      const std::vector<float> wx = window(T, c == 0, c == cols - 1);
      const int th = top * f, tw = left * f;
      for (int y = 0; y < T; ++y) {
        const std::size_t o = (std::size_t)(th + y) * W + (std::size_t)tw;
        for (int x = 0; x < T; ++x) {
          const float win = wy[(std::size_t)y] * wx[(std::size_t)x];
          for (int ch = 0; ch < 3; ++ch) {
            out->rgb[(std::size_t)ch * H * W + o + (std::size_t)x] +=
                tout[((std::size_t)ch * T + y) * T + (std::size_t)x] * win;
          }
          out->wsum[o + (std::size_t)x] += win;
        }
      }
    }
  }
  // Normalized and cut to the picture, IN PLACE: each kept row moves to an
  // index no later than its own, so a forward copy never reads what it
  // already wrote.
  const int oh = out->h, ow = out->w;
  for (int ch = 0; ch < 3; ++ch) {
    for (int y = 0; y < oh; ++y) {
      const float* s = &out->rgb[((std::size_t)ch * H + y) * W];
      const float* ws = &out->wsum[(std::size_t)y * W];
      float* d = &out->rgb[((std::size_t)ch * oh + y) * ow];
      for (int x = 0; x < ow; ++x) {
        d[x] = s[x] / std::max(ws[x], 1e-6f);
      }
    }
  }
  out->rgb.resize((std::size_t)3 * oh * ow);
  std::vector<float>().swap(out->wsum);
  return true;
}

}  // namespace kandinsky_sr

KandinskySr::~KandinskySr() = default;

bool
KandinskySr::configs(const kandinsky_sr::Files& f,
                     MetalKandinskySrDit::Config* dit, std::string* err)
{
  return MetalKandinskySrDit::config_from_dir(f.transformer, dit, err);
}

std::uint64_t
KandinskySr::tile_bytes(const MetalKandinskySrDit::Config& dit)
{
  const std::uint64_t T = (std::uint64_t)dit.tile * 8u;
  const std::uint64_t lat =
      (std::uint64_t)dit.in_ch * dit.tile * (std::uint64_t)dit.tile;
  // The pixels up (f16) and the decoded tile (f16), the encoded latent
  // (f16), lq and x0 (f32) and x0 for the decoder (f16), and the
  // transformer's forward.
  return 3u * T * T * 2u * 2u + lat * (2u + 4u + 4u + 2u) +
         MetalKandinskySrDit::scratch_bytes(dit);
}

std::unique_ptr<KandinskySr>
KandinskySr::load(std::shared_ptr<WeightSet> ws_dit,
                  std::shared_ptr<WeightSet> ws_vae, MetalCompute* mc,
                  const MetalKandinskySrDit::Config& dit, bool autotune,
                  std::string* err, int vae_i8_tier)
{
  auto m = std::unique_ptr<KandinskySr>(new KandinskySr());
  m->_mc = mc;
  m->_dit = MetalKandinskySrDit::load(std::move(ws_dit), mc, dit, err);
  if (!m->_dit) { return nullptr; }
  MetalFlux2Vae::Config vc;
  vc.autotune = autotune;
  // FLUX.1's VAE as the pipeline whitens it: z * scaling_factor, the
  // shift its config.json states left out.
  vc.apply_shift = false;
  m->_vae = MetalFlux2Vae::load(std::move(ws_vae), mc, vc,
                                /*with_encoder=*/true);
  if (!m->_vae || !m->_vae->has_encoder()) {
    if (err != nullptr) {
      *err = "kandinsky-image-sr: the VAE (vae/) did not load";
    }
    return nullptr;
  }
  const auto& c = m->_vae->config();
  if (c.patch != 1 || c.latent_channels != dit.in_ch ||
      c.scaling_factor == 0.0f) {
    if (err != nullptr) {
      *err = fmt("kandinsky-image-sr: the VAE is not FLUX.1's plain "
                 "AutoencoderKL ({} latent channels, patch {}, scaling "
                 "factor {})", c.latent_channels, c.patch,
                 c.scaling_factor)();
    }
    return nullptr;
  }
  // THE VAE DECODER ON int8, asked apart from the transformer's tier: a
  // codec is the last step before the pixels, and on a restoration (x1,
  // where the transformer moves the picture least) its int8 costs more
  // than the transformer's. The ENCODE stays f16: its int8 route cost the
  // pictures far more than its speed is worth. MEASURED on the M5 Ultra,
  // a 1024 px tile on 'accurate': encode 131 -> 108 ms, decode 260 ->
  // 199 ms; the e2e golden's pictures (x1 / x2 / x4, dB from fp32) with
  // the transformer on int8 54.2 / 45.9 / 39.8, + the decode 46.9 / 43.4
  // / 38.9, + the encode too 41.3 / 36.7 / 32.1 -- the reference's own
  // bf16 50.3 / 40.3 / 34.6. VPIPE_KANDINSKY_SR_VAE_I8: 0 keeps the VAE
  // f16, 2 takes the encode too (the A/Bs).
  const char* vi8 = std::getenv("VPIPE_KANDINSKY_SR_VAE_I8");
  const int vmode = vi8 != nullptr ? std::atoi(vi8) : 1;
  if (vae_i8_tier >= 0 && vmode != 0) {
    MetalFlux2Vae::Accel a;
    a.i8_gemm = true;
    a.i8_tier = vae_i8_tier;
    a.encode = vmode == 2;
    m->_vae->set_accel(a);
  }
  return m;
}

bool
KandinskySr::tile(const float* in, float* out, int ti, std::string* err,
                  const std::function<bool(int, int)>& after_block)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  using Clk = std::chrono::steady_clock;
  auto ms = [](Clk::time_point a, Clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  _times = {};
  const Clk::time_point t0 = Clk::now();
  const int T = tile_pixels(), L = _dit->config().tile;
  const int C = _dit->config().in_ch;
  const std::size_t px = (std::size_t)3 * T * T;
  const std::size_t lat = (std::size_t)C * L * L;
  if (_img.empty()) { _img = _mc->make_shared_buffer(px * 2); }
  if (_lq.empty()) { _lq = _mc->make_shared_buffer(lat * 4); }
  if (_img.empty() || _lq.empty()) {
    return fail("kandinsky-image-sr: the tile's buffers did not allocate");
  }
  {
    // The pipeline's (pixels * 2 - 1), in the VAE's dtype.
    auto* d = (_Float16*)_img.contents();
    for (std::size_t i = 0; i < px; ++i) {
      d[i] = (_Float16)(in[i] * 2.0f - 1.0f);
    }
  }
  const Clk::time_point t1 = Clk::now();
  const SharedBuffer z = _vae->encode(_img, T, T);
  const Clk::time_point t2 = Clk::now();
  if (z.empty() || z.byte_size() < lat * 2) {
    return fail("kandinsky-image-sr: the VAE encode failed");
  }
  {
    const auto* s = (const _Float16*)z.contents();
    auto* d = (float*)_lq.contents();
    for (std::size_t i = 0; i < lat; ++i) { d[i] = (float)s[i]; }
  }
  const Clk::time_point t3 = Clk::now();
  if (!_dit->forward(_lq, ti, &_x0, &_x0h, err, after_block)) {
    return false;
  }
  const Clk::time_point t4 = Clk::now();
  std::string verr;
  const SharedBuffer dec = _vae->decode(_x0h, L, L, &verr);
  const Clk::time_point t5 = Clk::now();
  if (dec.empty() || dec.byte_size() < px * 2) {
    return fail("kandinsky-image-sr: the VAE decode failed" +
                (verr.empty() ? std::string() : ": " + verr));
  }
  const auto* s = (const _Float16*)dec.contents();
  for (std::size_t i = 0; i < px; ++i) {
    const float v = std::min(std::max((float)s[i], -1.0f), 1.0f);
    out[i] = (v + 1.0f) * 0.5f;
  }
  const Clk::time_point t6 = Clk::now();
  _times.in = ms(t0, t1);
  _times.encode = ms(t1, t2);
  _times.latent = ms(t2, t3);
  _times.dit = ms(t3, t4);
  _times.decode = ms(t4, t5);
  _times.out = ms(t5, t6);
  return true;
}

}  // namespace genai
}  // namespace vpipe
