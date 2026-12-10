#include "generative-models/vidu-s3/vidu-s3-media.h"

#include "common/vpipe-format.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

// The release's arithmetic is numpy's and torch's, one operation at a
// time: no contraction into fused multiply-adds.
#pragma clang fp contract(off)

namespace vpipe {
namespace genai {
namespace vidu_s3 {

namespace fs = std::filesystem;

// ---- the release's layout --------------------------------------------------

bool
is_vidu_s3(const std::string& dir, std::string* task, std::string* variant)
{
  std::error_code ec;
  const fs::path idx = fs::path(dir) / "model_index.json";
  if (!fs::is_regular_file(idx, ec)) { return false; }
  std::ifstream in(idx);
  if (!in) { return false; }
  FlexData fd = FlexData::from_json(in);
  if (!fd.is_object()) { return false; }
  auto o = fd.as_object();
  auto str = [&](const char* k) {
    return o.contains(k) && o.at(k).is_string()
               ? std::string(o.at(k).as_string(""))
               : std::string();
  };
  const std::string cls = str("_class_name");
  if (cls == "ViduS3Pipeline") {
    if (task != nullptr) { task->clear(); }
    if (variant != nullptr) { variant->clear(); }
    return true;
  }
  if (cls != "ViduS3AvatarTask" && cls != "ViduS3EditingTask") {
    return false;
  }
  if (task != nullptr) {
    *task = cls == "ViduS3AvatarTask" ? "avatar" : "editing";
  }
  if (variant != nullptr) { *variant = str("variant"); }
  return true;
}

// ---- sizes ----------------------------------------------------------------

namespace {

struct Preset {
  const char* name;
  int side;
};
constexpr Preset kPresets[] = {
    {"384", 384},  {"512", 512},  {"768", 768},  {"360p", 480},
    {"480p", 640}, {"540p", 720}, {"720p", 960}, {"1080p", 1440},
};

}  // namespace

int
resolution_side(const std::string& preset)
{
  for (const Preset& p : kPresets) {
    if (preset == p.name) { return p.side; }
  }
  return 0;
}

const char*
resolution_presets()
{
  return "384,512,768,360p,480p,540p,720p,1080p";
}

long long
py_round(double x)
{
  const double f = std::floor(x);
  const double d = x - f;
  if (d > 0.5) { return (long long)f + 1; }
  if (d < 0.5) { return (long long)f; }
  return ((long long)f % 2 == 0) ? (long long)f : (long long)f + 1;
}

void
avatar_resolution(int side, int w, int h, int* out_h, int* out_w)
{
  const double ratio = (double)w / (double)h;
  const double hh = std::sqrt((double)side * side / ratio);
  const double ww = hh * ratio;
  *out_h = (int)std::max(16LL, py_round(hh / 16.0) * 16);
  *out_w = (int)std::max(16LL, py_round(ww / 16.0) * 16);
}

void
model_resolution(int w, int h, int side, int* out_h, int* out_w)
{
  const double r = std::sqrt((double)side * side / (double)((double)w * h));
  *out_h = (int)std::max(1LL, py_round((double)h * r / 16.0)) * 16;
  *out_w = (int)std::max(1LL, py_round((double)w * r / 16.0)) * 16;
}

void
editing_resolution(int side, int w, int h, int* out_h, int* out_w)
{
  const double s = std::sqrt((double)side * side / (double)((double)w * h));
  *out_h = (int)std::max(1LL, (long long)((double)h * s / 16.0)) * 16;
  *out_w = (int)std::max(1LL, (long long)((double)w * s / 16.0)) * 16;
}

int
frames_for_duration(double duration)
{
  if (!std::isfinite(duration)) { return 0; }
  const long long f = py_round(duration * 24.0);
  if (f <= 0 || f % 12 != 0) { return 0; }
  return (int)f + 1;
}

int
avatar_chunks(double duration)
{
  return 1 + (int)py_round(duration * 2.0);
}

int
editing_inference_frames(int n)
{
  int f = std::max(9, n);
  f += ((1 - f) % 4 + 4) % 4;
  return f;
}

std::vector<float>
schedule_times(bool avatar)
{
  if (avatar) { return {0.0f, 0.75f, 0.953125f, 1.0f}; }
  return {0.0f, 0.75f, 1.0f};
}

// ---- pictures -------------------------------------------------------------

namespace {

// Pillow's filters (libImaging/Resample.c).
double
pil_bilinear_(double x)
{
  x = std::fabs(x);
  return x < 1.0 ? 1.0 - x : 0.0;
}

double
pil_bicubic_(double x)
{
  constexpr double a = -0.5;
  x = std::fabs(x);
  if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
  if (x < 2.0) { return (((x - 5.0) * x + 8.0) * x - 4.0) * a; }
  return 0.0;
}

constexpr int kPrecisionBits = 32 - 8 - 2;

struct PilTaps {
  std::vector<int> lo, n;        // each output's first input and its count
  std::vector<std::int32_t> k;   // [out][ksize]
  int ksize = 0;
};

// precompute_coeffs + normalize_coeffs_8bpc.
PilTaps
pil_taps_(int in_size, int out_size, PilFilter f)
{
  const double fsupport = f == PilFilter::kBilinear ? 1.0 : 2.0;
  PilTaps t;
  const double scale = (double)in_size / (double)out_size;
  const double fscale = std::max(scale, 1.0);
  const double support = fsupport * fscale;
  t.ksize = (int)std::ceil(support) * 2 + 1;
  t.lo.resize((std::size_t)out_size);
  t.n.resize((std::size_t)out_size);
  t.k.assign((std::size_t)out_size * t.ksize, 0);
  std::vector<double> w((std::size_t)t.ksize);
  const double ss = 1.0 / fscale;
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    int xmin = (int)(center - support + 0.5);
    if (xmin < 0) { xmin = 0; }
    int xmax = (int)(center + support + 0.5);
    if (xmax > in_size) { xmax = in_size; }
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      const double a = (x + xmin - center + 0.5) * ss;
      const double v =
          f == PilFilter::kBilinear ? pil_bilinear_(a) : pil_bicubic_(a);
      w[(std::size_t)x] = v;
      ww += v;
    }
    for (int x = 0; x < xmax; ++x) {
      double v = ww != 0.0 ? w[(std::size_t)x] / ww : w[(std::size_t)x];
      v *= (double)(1 << kPrecisionBits);
      t.k[(std::size_t)xx * t.ksize + x] =
          (std::int32_t)(v < 0 ? std::trunc(-0.5 + v) : std::trunc(0.5 + v));
    }
    t.lo[(std::size_t)xx] = xmin;
    t.n[(std::size_t)xx] = xmax;
  }
  return t;
}

inline std::uint8_t
clip8_(std::int32_t v)
{
  v >>= kPrecisionBits;
  return (std::uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

}  // namespace

void
pil_resize_u8(const std::uint8_t* src, int C, int sh, int sw,
              std::uint8_t* dst, int dh, int dw, PilFilter f)
{
  constexpr std::int32_t kHalf = 1 << (kPrecisionBits - 1);
  std::vector<std::uint8_t> mid;
  const std::uint8_t* h = src;
  if (dw != sw) {
    const PilTaps tx = pil_taps_(sw, dw, f);
    mid.resize((std::size_t)C * sh * dw);
    for (int r = 0; r < C * sh; ++r) {
      const std::uint8_t* in = src + (std::size_t)r * sw;
      std::uint8_t* out = mid.data() + (std::size_t)r * dw;
      for (int x = 0; x < dw; ++x) {
        const std::int32_t* k = &tx.k[(std::size_t)x * tx.ksize];
        const int lo = tx.lo[(std::size_t)x], n = tx.n[(std::size_t)x];
        std::int32_t acc = kHalf;
        for (int t = 0; t < n; ++t) {
          acc += (std::int32_t)in[lo + t] * k[t];
        }
        out[x] = clip8_(acc);
      }
    }
    h = mid.data();
  }
  if (dh == sh) {
    std::memcpy(dst, h, (std::size_t)C * dh * dw);
    return;
  }
  const PilTaps ty = pil_taps_(sh, dh, f);
  for (int r = 0; r < C * dh; ++r) {
    const int c = r / dh, y = r % dh;
    const std::uint8_t* in = h + (std::size_t)c * sh * dw;
    std::uint8_t* out = dst + (std::size_t)r * dw;
    const std::int32_t* k = &ty.k[(std::size_t)y * ty.ksize];
    const int lo = ty.lo[(std::size_t)y], n = ty.n[(std::size_t)y];
    for (int x = 0; x < dw; ++x) {
      std::int32_t acc = kHalf;
      for (int t = 0; t < n; ++t) {
        acc += (std::int32_t)in[(std::size_t)(lo + t) * dw + x] * k[t];
      }
      out[x] = clip8_(acc);
    }
  }
}

void
u8_to_unit(const std::uint8_t* src, std::size_t n, float* dst)
{
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = (float)src[i] / 127.5f - 1.0f;
  }
}

void
exif_transpose(std::vector<std::uint8_t>* px, int C, int* h, int* w,
               int orientation)
{
  if (orientation < 2 || orientation > 8) { return; }
  const int H = *h, W = *w;
  const bool swap = orientation >= 5;
  const int OH = swap ? W : H, OW = swap ? H : W;
  std::vector<std::uint8_t> out((std::size_t)C * OH * OW);
  for (int c = 0; c < C; ++c) {
    const std::uint8_t* in = px->data() + (std::size_t)c * H * W;
    std::uint8_t* o = out.data() + (std::size_t)c * OH * OW;
    for (int y = 0; y < OH; ++y) {
      for (int x = 0; x < OW; ++x) {
        int sy = y, sx = x;
        switch (orientation) {
          case 2: sx = W - 1 - x; break;                    // mirror
          case 3: sy = H - 1 - y; sx = W - 1 - x; break;    // 180
          case 4: sy = H - 1 - y; break;                    // flip
          case 5: sy = x; sx = y; break;                    // transpose
          case 6: sy = H - 1 - x; sx = y; break;            // 90 cw
          case 7: sy = H - 1 - x; sx = W - 1 - y; break;    // transverse
          case 8: sy = x; sx = W - 1 - y; break;            // 90 ccw
          default: break;
        }
        o[(std::size_t)y * OW + x] = in[(std::size_t)sy * W + sx];
      }
    }
  }
  *px = std::move(out);
  *h = OH;
  *w = OW;
}

void
composite_on_white(const std::uint8_t* rgba, int h, int w,
                   std::uint8_t* rgb)
{
  // Pillow's paste with an L mask: BLEND(mask, in1 = white, in2 = src),
  // DIV255(in1 (255 - m) + in2 m) with its +128 rounding.
  const std::size_t hw = (std::size_t)h * w;
  const std::uint8_t* a = rgba + 3 * hw;
  for (int c = 0; c < 3; ++c) {
    const std::uint8_t* s = rgba + (std::size_t)c * hw;
    std::uint8_t* d = rgb + (std::size_t)c * hw;
    for (std::size_t i = 0; i < hw; ++i) {
      const unsigned m = a[i];
      const unsigned tmp = 255u * (255u - m) + (unsigned)s[i] * m + 128u;
      d[i] = (std::uint8_t)(((tmp >> 8) + tmp) >> 8);
    }
  }
}

namespace {

// torch's antialiased linear taps (aten UpSampleKernel.cpp
// _compute_indices_min_size_weights_aa) in f32.
struct AaTaps {
  std::vector<int> lo, n;
  std::vector<float> k;
  int ksize = 0;
};

AaTaps
aa_taps_(int in_size, int out_size)
{
  AaTaps t;
  const float scale = (float)in_size / (float)out_size;
  const float support = scale >= 1.0f ? (float)(1.0 * (double)scale) : 1.0f;
  t.ksize = (int)std::ceil(support) * 2 + 1;
  t.lo.resize((std::size_t)out_size);
  t.n.resize((std::size_t)out_size);
  t.k.assign((std::size_t)out_size * t.ksize, 0.0f);
  // aten's mixed precisions: the taps' arguments formed in double from
  // float pieces, each stored back to float where aten stores it.
  const float invscale =
      scale >= 1.0f ? (float)(1.0 / (double)scale) : 1.0f;
  for (int i = 0; i < out_size; ++i) {
    const float center = (float)((double)scale * ((double)i + 0.5));
    const long long xmin = std::max(
        (long long)((double)(center - support) + 0.5), 0LL);
    const long long xsize =
        std::min((long long)((double)(center + support) + 0.5),
                 (long long)in_size) - xmin;
    float* w = &t.k[(std::size_t)i * t.ksize];
    float total = 0.0f;
    const int n = (int)std::min<long long>(xsize, t.ksize);
    for (int j = 0; j < n; ++j) {
      const float d = (float)(j + xmin) - center;
      float x = (float)(((double)d + 0.5) * (double)invscale);
      x = std::fabs(x);
      const float v = x < 1.0f ? 1.0f - x : 0.0f;
      w[j] = v;
      total += v;
    }
    if (total != 0.0f) {
      for (int j = 0; j < n; ++j) { w[j] /= total; }
    }
    t.lo[(std::size_t)i] = (int)xmin;
    t.n[(std::size_t)i] = n;
  }
  return t;
}

}  // namespace

void
torch_bilinear_aa(const std::uint8_t* src, int C, int sh, int sw,
                  float* dst, int dh, int dw)
{
  // Width first, then height (aten's separable order); each pass only
  // where its size changes. The sum starts at the first tap's product and
  // takes the rest by fused multiply-adds, as aten's kernel compiles
  // (bit for bit against torch 2.14).
  std::vector<float> a((std::size_t)C * sh * sw);
  for (std::size_t i = 0; i < a.size(); ++i) { a[i] = (float)src[i]; }
  if (dw != sw) {
    const AaTaps tx = aa_taps_(sw, dw);
    std::vector<float> b((std::size_t)C * sh * dw);
    for (int r = 0; r < C * sh; ++r) {
      const float* in = a.data() + (std::size_t)r * sw;
      float* out = b.data() + (std::size_t)r * dw;
      for (int x = 0; x < dw; ++x) {
        const float* k = &tx.k[(std::size_t)x * tx.ksize];
        const int lo = tx.lo[(std::size_t)x], n = tx.n[(std::size_t)x];
        float acc = in[lo] * k[0];
        for (int j = 1; j < n; ++j) {
          acc = std::fma(in[lo + j], k[j], acc);
        }
        out[x] = acc;
      }
    }
    a = std::move(b);
  }
  if (dh != sh) {
    const AaTaps ty = aa_taps_(sh, dh);
    std::vector<float> b((std::size_t)C * dh * dw);
    for (int c = 0; c < C; ++c) {
      const float* in = a.data() + (std::size_t)c * sh * dw;
      for (int y = 0; y < dh; ++y) {
        const float* k = &ty.k[(std::size_t)y * ty.ksize];
        const int lo = ty.lo[(std::size_t)y], n = ty.n[(std::size_t)y];
        float* out = b.data() + ((std::size_t)c * dh + y) * dw;
        for (int x = 0; x < dw; ++x) {
          float acc = in[(std::size_t)lo * dw + x] * k[0];
          for (int j = 1; j < n; ++j) {
            acc = std::fma(in[(std::size_t)(lo + j) * dw + x], k[j], acc);
          }
          out[x] = acc;
        }
      }
    }
    a = std::move(b);
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    dst[i] = a[i] / 127.5f - 1.0f;
  }
}

// ---- 24 fps ---------------------------------------------------------------

std::vector<int>
fps24_frames(int n, double fps, int limit)
{
  std::vector<int> out;
  if (n <= 0 || !(fps > 0.0)) { return out; }
  // A slot a hair under an integer is that integer: the frame times are
  // whole multiples of 1 / fps that a double cannot always state.
  auto slot = [fps](long long i) {
    return (long long)std::ceil((double)i * 24.0 / fps - 1e-9);
  };
  const long long end = slot(n);
  int src = 0;
  for (long long k = 0; k < end; ++k) {
    while (src + 1 < n && slot(src + 1) <= k) { ++src; }
    out.push_back(src);
    if (limit > 0 && (int)out.size() >= limit) { break; }
  }
  return out;
}

// ---- sound ----------------------------------------------------------------

std::vector<float>
resample_to_48k(const float* pcm, int C, std::int64_t n, int rate,
                std::int64_t* out_n)
{
  constexpr int kRate = 48000;
  // Mono doubled; past two the first two (_fit_audio).
  auto ch = [&](int c) { return pcm + (std::size_t)(C == 1 ? 0 : c) * n; };
  if (rate == kRate || n <= 0) {
    *out_n = n;
    std::vector<float> o((std::size_t)2 * std::max<std::int64_t>(n, 0));
    for (int c = 0; c < 2 && n > 0; ++c) {
      std::memcpy(o.data() + (std::size_t)c * n, ch(c), (std::size_t)n * 4);
    }
    return o;
  }
  const std::int64_t m = (std::int64_t)py_round((double)n * kRate / rate);
  *out_n = m;
  std::vector<float> o((std::size_t)2 * std::max<std::int64_t>(m, 0));
  // aten upsample_linear1d, align_corners False: src = scale (i + 0.5) -
  // 0.5, clamped at 0; the scale in f32.
  const float scale = (float)n / (float)m;
  for (int c = 0; c < 2; ++c) {
    const float* x = ch(c);
    float* y = o.data() + (std::size_t)c * m;
    for (std::int64_t i = 0; i < m; ++i) {
      // The index in double, rounded once; the blend l1 x1 then one fused
      // multiply-add -- what aten's CPU kernel compiles to (measured: these
      // reproduce torch 2.14's output bit for bit, the separate products
      // do not).
      float r = (float)((double)scale * ((double)i + 0.5) - 0.5);
      if (r < 0.0f) { r = 0.0f; }
      const std::int64_t i0 = std::min((std::int64_t)std::floor(r), n - 1);
      const std::int64_t i1 = i0 < n - 1 ? i0 + 1 : i0;
      const float l1 = std::min(std::max(r - (float)i0, 0.0f), 1.0f);
      const float l0 = 1.0f - l1;
      const float t1 = l1 * x[i1];
      y[i] = std::fma(l0, x[i0], t1);
    }
  }
  return o;
}

std::vector<float>
avatar_output_audio(const float* pcm48, std::int64_t n, int frames)
{
  constexpr std::int64_t kLead = 2000;   // one frame at 24 fps
  const std::int64_t m = (std::int64_t)frames * kLead;
  std::vector<float> o((std::size_t)2 * m, 0.0f);
  const std::int64_t take = std::max<std::int64_t>(
      0, std::min<std::int64_t>(n, m - kLead));
  for (int c = 0; c < 2; ++c) {
    std::memcpy(o.data() + (std::size_t)c * m + kLead,
                pcm48 + (std::size_t)c * n, (std::size_t)take * 4);
  }
  return o;
}

void
unit_to_u8(const float* src, std::size_t n, std::uint8_t* dst)
{
  for (std::size_t i = 0; i < n; ++i) {
    const float v = std::min(1.0f, std::max(-1.0f, src[i]));
    dst[i] = (std::uint8_t)std::nearbyint((v + 1.0f) * 127.5f);
  }
}

// ---- the watermark --------------------------------------------------------

namespace {

// White (or black) text into an 8-bit coverage mask [mh, mw], the line's
// origin at (x, y) in Core Graphics' bottom-up coordinates.
void
draw_mask_(CTLineRef line, int mw, int mh, double x, double y,
           std::vector<std::uint8_t>* out)
{
  out->assign((std::size_t)mw * mh, 0);
  CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
  CGContextRef cx = CGBitmapContextCreate(
      out->data(), (std::size_t)mw, (std::size_t)mh, 8, (std::size_t)mw,
      gray, (CGBitmapInfo)kCGImageAlphaNone);
  CGColorSpaceRelease(gray);
  if (cx == nullptr) { return; }
  CGContextSetShouldAntialias(cx, true);
  CGContextSetAllowsFontSmoothing(cx, false);
  CGContextSetGrayFillColor(cx, 1.0, 1.0);
  CGContextSetTextPosition(cx, x, y);
  CTLineDraw(line, cx);
  CGContextFlush(cx);
  CGContextRelease(cx);
}

}  // namespace

bool
parse_watermark_corner(const std::string& s, WatermarkOptions::Corner* out)
{
  using C = WatermarkOptions::Corner;
  if (s == "bottom_right") { *out = C::kBottomRight; return true; }
  if (s == "bottom_left") { *out = C::kBottomLeft; return true; }
  if (s == "top_right") { *out = C::kTopRight; return true; }
  if (s == "top_left") { *out = C::kTopLeft; return true; }
  return false;
}

const char*
watermark_corners()
{
  return "bottom_right,bottom_left,top_right,top_left";
}

bool
watermark_options_valid(const WatermarkOptions& o, std::string* err)
{
  auto fail = [err](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (o.text.find_first_not_of(" \t") == std::string::npos) {
    return fail("watermark_text is empty (watermark false draws none)");
  }
  if (o.text.find_first_of("\r\n") != std::string::npos) {
    return fail("watermark_text must be one line");
  }
  CFStringRef t = CFStringCreateWithBytes(
      nullptr, (const UInt8*)o.text.data(), (CFIndex)o.text.size(),
      kCFStringEncodingUTF8, false);
  if (t == nullptr) { return fail("watermark_text is not UTF-8"); }
  CFRelease(t);
  if (o.size < 0 || o.size > 4096) {
    return fail("watermark_size must be 0 (the release's) or 1..4096");
  }
  if (o.margin < 0) { return fail("watermark_margin must not be negative"); }
  if (!(o.opacity > 0.0 && o.opacity <= 1.0)) {
    return fail("watermark_opacity must be over 0 and at most 1");
  }
  return true;
}

void
Watermark::set_options(WatermarkOptions o)
{
  _o = std::move(o);
  _h = _w = 0;
  _ok = false;
}

bool
Watermark::make_(int h, int w)
{
  _h = h;
  _w = w;
  _ok = false;
  _err.clear();
  if (!watermark_options_valid(_o, &_err)) { return false; }
  // drawtext's colours, as av_parse_color stores them (255 x the alpha,
  // truncated): white@0.15 38, black@0.10 25 at the release's.
  _ta = (int)(255.0 * _o.opacity);
  _sa = (int)(255.0 * (_o.opacity * 2.0 / 3.0));
  const double size =
      _o.size > 0 ? (double)_o.size : (double)std::max(18, w / 32);
  CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica"), size, nullptr);
  if (font == nullptr) {
    _err = "no Helvetica font to draw the watermark with";
    return false;
  }
  CFStringRef text = CFStringCreateWithBytes(
      nullptr, (const UInt8*)_o.text.data(), (CFIndex)_o.text.size(),
      kCFStringEncodingUTF8, false);
  if (text == nullptr) {
    CFRelease(font);
    _err = "the watermark's text is not UTF-8";
    return false;
  }
  const void* keys[] = {kCTFontAttributeName,
                        kCTForegroundColorFromContextAttributeName};
  const void* vals[] = {font, kCFBooleanTrue};
  CFDictionaryRef attrs = CFDictionaryCreate(
      nullptr, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks,
      &kCFTypeDictionaryValueCallBacks);
  CFAttributedStringRef str = CFAttributedStringCreate(nullptr, text, attrs);
  CTLineRef line = CTLineCreateWithAttributedString(str);
  CFRelease(str);
  CFRelease(attrs);
  CFRelease(text);
  CFRelease(font);
  if (line == nullptr) {
    _err = "the watermark's text did not lay out";
    return false;
  }
  // ffmpeg's tw / th: the text's box; at the release's corner x = w - tw -
  // 10, y = h - th - 10 its top left.
  const CGRect b =
      CTLineGetBoundsWithOptions(line, kCTLineBoundsUseGlyphPathBounds);
  const int tw = (int)std::ceil(b.size.width);
  const int th = (int)std::ceil(b.size.height);
  const int m = _o.margin;
  using C = WatermarkOptions::Corner;
  const bool right = _o.corner == C::kBottomRight || _o.corner == C::kTopRight;
  const bool bottom =
      _o.corner == C::kBottomRight || _o.corner == C::kBottomLeft;
  _x0 = right ? w - tw - m : m;
  _y0 = bottom ? h - th - m : m;
  _mw = tw + 2;       // and the shadow, one pixel right and down
  _mh = th + 2;
  if (tw <= 0 || th <= 0 || _x0 < 0 || _y0 < 0 || _x0 + tw > w ||
      _y0 + th > h) {
    CFRelease(line);
    _err = fmt("the watermark '{}' at {} px (a {}x{} box) does not fit a "
               "{}x{} frame {} px in from its edges",
               _o.text, (int)size, tw, th, w, h, m)();
    return false;
  }
  // The box's top at mask row 0: its bottom at bottom-up y = mh - th.
  const double ox = -b.origin.x, oy = (double)(_mh - th) - b.origin.y;
  draw_mask_(line, _mw, _mh, ox, oy, &_text);
  draw_mask_(line, _mw, _mh, ox + 1.0, oy - 1.0, &_shadow);
  CFRelease(line);
  _ok = true;
  return true;
}

bool
Watermark::fits(int h, int w)
{
  if (h != _h || w != _w) { make_(h, w); }
  return _ok;
}

bool
Watermark::apply(std::uint8_t* rgb, int h, int w)
{
  if (!fits(h, w)) { return false; }
  const std::size_t hw = (std::size_t)h * w;
  // The shadow first, then the text, each blended by its coverage; what
  // lies past the frame (a margin under 2) is cut.
  const float sa = (float)_sa / 255.0f, ta = (float)_ta / 255.0f;
  for (int y = 0; y < _mh; ++y) {
    const int fy = _y0 + y;
    if (fy >= h) { break; }
    for (int x = 0; x < _mw; ++x) {
      const int fx = _x0 + x;
      if (fx >= w) { break; }
      const std::size_t mi = (std::size_t)y * _mw + x;
      const float s = sa * (float)_shadow[mi] / 255.0f;
      const float t = ta * (float)_text[mi] / 255.0f;
      if (s == 0.0f && t == 0.0f) { continue; }
      const std::size_t pi = (std::size_t)fy * w + fx;
      for (int c = 0; c < 3; ++c) {
        float v = (float)rgb[(std::size_t)c * hw + pi];
        v = v * (1.0f - s);
        v = v + (255.0f - v) * t;
        rgb[(std::size_t)c * hw + pi] =
            (std::uint8_t)std::min(255.0f, std::nearbyint(v));
      }
    }
  }
  return true;
}

// ---- timelines ------------------------------------------------------------

namespace {

// Python's repr of a float: the shortest digits that read back, fixed
// from 1e-4 up to 1e16, else scientific with a two-digit exponent.
std::string
py_float_(double v)
{
  if (std::isnan(v)) { return "NaN"; }
  if (std::isinf(v)) { return v > 0 ? "Infinity" : "-Infinity"; }
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof buf, v,
                         std::chars_format::scientific);
  std::string s(buf, r.ptr);
  const std::size_t e = s.find('e');
  std::string mant = s.substr(0, e);
  const int exp = std::stoi(s.substr(e + 1));
  bool neg = false;
  if (!mant.empty() && mant[0] == '-') {
    neg = true;
    mant.erase(0, 1);
  }
  std::string digits;
  for (char c : mant) {
    if (c != '.') { digits.push_back(c); }
  }
  std::string out;
  if (exp >= -4 && exp < 16) {
    if (exp >= 0) {
      if ((int)digits.size() <= exp + 1) {
        out = digits + std::string((std::size_t)(exp + 1) - digits.size(),
                                   '0') + ".0";
      } else {
        out = digits.substr(0, (std::size_t)exp + 1) + "." +
              digits.substr((std::size_t)exp + 1);
      }
    } else {
      out = "0." + std::string((std::size_t)(-exp - 1), '0') + digits;
    }
  } else {
    out = digits.substr(0, 1);
    if (digits.size() > 1) { out += "." + digits.substr(1); }
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", exp < 0 ? '-' : '+',
                  exp < 0 ? -exp : exp);
    out += eb;
  }
  return neg ? "-" + out : out;
}

void
py_string_(std::string_view s, std::string* o)
{
  o->push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': *o += "\\\""; break;
      case '\\': *o += "\\\\"; break;
      case '\n': *o += "\\n"; break;
      case '\r': *o += "\\r"; break;
      case '\t': *o += "\\t"; break;
      case '\b': *o += "\\b"; break;
      case '\f': *o += "\\f"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          *o += b;
        } else {
          o->push_back((char)c);
        }
    }
  }
  o->push_back('"');
}

void
py_json_(const FlexData& v, std::string* o)
{
  if (v.is_null()) { *o += "null"; return; }
  if (v.is_bool()) { *o += v.get_bool() ? "true" : "false"; return; }
  if (v.is_int()) { *o += std::to_string(v.get_int()); return; }
  if (v.is_uint()) { *o += std::to_string(v.get_uint()); return; }
  if (v.is_real()) { *o += py_float_(v.get_real()); return; }
  if (v.is_string()) { py_string_(v.get_string(), o); return; }
  if (v.is_array()) {
    *o += "[";
    bool first = true;
    for (const FlexData e : v.as_array()) {
      if (!first) { *o += ", "; }
      first = false;
      py_json_(e, o);
    }
    *o += "]";
    return;
  }
  if (v.is_object()) {
    *o += "{";
    bool first = true;
    for (const auto& [k, e] : v.as_object()) {
      if (!first) { *o += ", "; }
      first = false;
      py_string_(k, o);
      *o += ": ";
      py_json_(e, o);
    }
    *o += "}";
    return;
  }
  *o += "null";
}

std::string
strip_(const std::string& s)
{
  const char* ws = " \t\n\r\v\f";
  const std::size_t a = s.find_first_not_of(ws);
  if (a == std::string::npos) { return std::string(); }
  const std::size_t b = s.find_last_not_of(ws);
  return s.substr(a, b - a + 1);
}

// Python's float(): a number, or a string that spells one.
bool
py_number_(const FlexData& v, double* out)
{
  if (v.is_int()) { *out = (double)v.get_int(); return true; }
  if (v.is_uint()) { *out = (double)v.get_uint(); return true; }
  if (v.is_real()) { *out = v.get_real(); return true; }
  if (v.is_bool()) { *out = v.get_bool() ? 1.0 : 0.0; return true; }
  if (v.is_string()) {
    const std::string s = strip_(std::string(v.get_string()));
    if (s.empty()) { return false; }
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (end == nullptr || *end != '\0') { return false; }
    *out = d;
    return true;
  }
  return false;
}

// str(text): a string as it is, anything else as JSON.
std::string
py_str_(const FlexData& v)
{
  if (v.is_string()) { return std::string(v.get_string()); }
  return python_json(v);
}

bool
has_(const FlexData::ConstObjectView& o, std::string_view k)
{
  return o.contains(k);
}

}  // namespace

std::string
python_json(const FlexData& v)
{
  std::string o;
  py_json_(v, &o);
  return o;
}

bool
parse_prompt_timeline(const std::string& prompt, double duration,
                      std::vector<PromptSegment>* out, std::string* err)
{
  const std::string text = strip_(prompt);
  if (text.empty() || (text[0] != '[' && text[0] != '{')) {
    FlexData s = FlexData::make_string(text);
    return parse_prompt_timeline(s, duration, out, err);
  }
  FlexData v;
  try {
    v = FlexData::from_json(text);
  } catch (const std::exception&) {
    *err = "prompt is not valid timeline JSON";
    return false;
  }
  return parse_prompt_timeline(v, duration, out, err);
}

bool
parse_prompt_timeline(const FlexData& data, double duration,
                      std::vector<PromptSegment>* out, std::string* err)
{
  out->clear();
  const double dflt = duration > 0.0 ? duration : 1.0;
  std::vector<PromptSegment> segs;
  if (data.is_string()) {
    segs.push_back({0.0, dflt, std::string(data.get_string())});
  } else {
    FlexData list = FlexData::make_array();
    if (data.is_object()) {
      const auto o = data.as_object();
      if (!has_(o, "time_range") &&
          !(has_(o, "start") && has_(o, "end") && has_(o, "prompt"))) {
        segs.push_back({0.0, dflt, python_json(data)});
      } else {
        list.as_array().push_back(data);
      }
    } else if (data.is_array()) {
      list = data;
    }
    if (segs.empty()) {
      if (!list.is_array() || list.as_array().empty()) {
        *err = "prompt timeline must be a non-empty JSON list";
        return false;
      }
      int index = 0;
      for (const FlexData item : list.as_array()) {
        double a = 0.0, b = 0.0;
        std::string t;
        bool ok = true;
        if (item.is_object()) {
          const auto o = item.as_object();
          if (has_(o, "start") && has_(o, "end") && has_(o, "prompt")) {
            ok = py_number_(o.at("start"), &a) &&
                 py_number_(o.at("end"), &b);
            t = py_str_(o.at("prompt"));
          } else if (has_(o, "time_range")) {
            const FlexData tr = o.at("time_range");
            ok = tr.is_array() && tr.as_array().size() == 2 &&
                 py_number_(tr.as_array().at(0), &a) &&
                 py_number_(tr.as_array().at(1), &b);
            FlexData rest = FlexData::make_object();
            for (const auto& [k, e] : o) {
              if (k != "time_range") { rest.as_object().insert(k, e); }
            }
            const auto ro = rest.as_object();
            t = ro.size() == 1 && has_(ro, "prompt")
                    ? py_str_(ro.at("prompt"))
                    : python_json(rest);
          } else {
            *err = "prompt timeline item " + std::to_string(index) +
                   " needs start/end/prompt or time_range";
            return false;
          }
        } else if (item.is_array() && item.as_array().size() == 3) {
          const auto arr = item.as_array();
          ok = py_number_(arr.at(0), &a) && py_number_(arr.at(1), &b);
          t = py_str_(arr.at(2));
        } else {
          *err = "prompt timeline item " + std::to_string(index) +
                 " has unsupported shape";
          return false;
        }
        if (!ok) {
          *err = "prompt timeline item " + std::to_string(index) +
                 " has a time that is not a number";
          return false;
        }
        segs.push_back({a, b, std::move(t)});
        ++index;
      }
    }
  }
  // _validate.
  bool have_prev = false;
  double prev_end = 0.0;
  for (std::size_t i = 0; i < segs.size(); ++i) {
    const PromptSegment& s = segs[i];
    const std::string at = "prompt timeline item " + std::to_string(i);
    if (!std::isfinite(s.start) || !std::isfinite(s.end)) {
      *err = at + " has non-finite times";
      return false;
    }
    if (s.start < 0.0 || s.end <= s.start) {
      *err = at + " has invalid range [" + py_float_(s.start) + ", " +
             py_float_(s.end) + "]";
      return false;
    }
    if (have_prev && s.start < prev_end - 1e-6) {
      *err = at + " overlaps the previous segment";
      return false;
    }
    have_prev = true;
    prev_end = s.end;
  }
  if (duration > 0.0) {
    if (segs.back().end < duration) { segs.back().end = duration; }
    for (PromptSegment& s : segs) {
      if (s.start < duration) {
        s.end = std::min(s.end, duration);
        out->push_back(std::move(s));
      }
    }
    if (out->empty()) {
      *err = "prompt timeline has no segment within " +
             py_float_(duration) + "s";
      return false;
    }
  } else if (duration < 0.0 || duration != duration) {
    *err = "duration must be positive";
    return false;
  } else {
    *out = std::move(segs);
  }
  return true;
}

bool
parse_reference_timeline(const FlexData& v, const std::string& base_dir,
                         double duration, std::vector<ReferenceChange>* out,
                         std::string* err)
{
  out->clear();
  if (!v.is_array()) {
    *err = "Avatar reference timeline must be a JSON array";
    return false;
  }
  double prev = -1.0;
  int index = 0;
  for (const FlexData item : v.as_array()) {
    const std::string at = "Avatar reference timeline entry " +
                           std::to_string(index);
    if (!item.is_object() || item.as_object().size() != 2 ||
        !item.as_object().contains("start") ||
        !item.as_object().contains("images")) {
      *err = at + " needs start and images";
      return false;
    }
    const auto o = item.as_object();
    const FlexData st = o.at("start");
    const FlexData im = o.at("images");
    double start = 0.0;
    if (st.is_int()) {
      start = (double)st.get_int();
    } else if (st.is_uint()) {
      start = (double)st.get_uint();
    } else if (st.is_real()) {
      start = st.get_real();
    } else {
      start = std::nan("");
    }
    if (!std::isfinite(start) || start < 0.0 || start <= prev) {
      *err = at + " must have a nonnegative, increasing start time";
      return false;
    }
    bool ok = im.is_array() && im.as_array().size() <= 3;
    if (ok) {
      for (const FlexData p : im.as_array()) {
        if (!p.is_string() || strip_(std::string(p.get_string())).empty()) {
          ok = false;
        }
      }
    }
    if (!ok) {
      *err = at + " needs up to three image paths";
      return false;
    }
    prev = start;
    if (start < duration) {
      ReferenceChange ch;
      ch.start = start;
      for (const FlexData p : im.as_array()) {
        fs::path path(std::string(p.get_string()));
        if (path.is_relative() && !base_dir.empty()) {
          path = fs::path(base_dir) / path;
        }
        std::error_code ec;
        fs::path abs = fs::weakly_canonical(fs::absolute(path, ec), ec);
        if (ec || !fs::is_regular_file(abs, ec)) {
          *err = "Avatar reference image not found: " + abs.string();
          return false;
        }
        ch.images.push_back(abs.string());
      }
      out->push_back(std::move(ch));
    }
    ++index;
  }
  return true;
}

}  // namespace vidu_s3
}  // namespace genai
}  // namespace vpipe
