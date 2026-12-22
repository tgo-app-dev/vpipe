#include "generative-models/pil-resize.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace vpipe::genai {

namespace {

constexpr int kPrecisionBits = 32 - 8 - 2;

struct PilTaps {
  std::vector<int> lo, n;       // each output's first input and its count
  std::vector<std::int32_t> k;  // [out][ksize]
  int ksize = 0;
};

double
pil_bicubic_(double x)
{
  constexpr double a = -0.5;
  x = std::fabs(x);
  if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
  if (x < 2.0) { return (((x - 5.0) * x + 8.0) * x - 4.0) * a; }
  return 0.0;
}

// Resample.c's sinc_filter / lanczos_filter, support 3.
double
pil_sinc_(double x)
{
  if (x == 0.0) { return 1.0; }
  x = x * M_PI;
  return std::sin(x) / x;
}

double
pil_lanczos_(double x)
{
  if (-3.0 <= x && x < 3.0) { return pil_sinc_(x) * pil_sinc_(x / 3); }
  return 0.0;
}

// Resample.c's bilinear_filter, support 1.
double
pil_bilinear_(double x)
{
  if (x < 0.0) { x = -x; }
  if (x < 1.0) { return 1.0 - x; }
  return 0.0;
}

PilTaps
pil_taps_(int in_size, int out_size, PilFilter f)
{
  PilTaps t;
  double (*filter)(double) = f == PilFilter::kLanczos   ? pil_lanczos_
                             : f == PilFilter::kBilinear ? pil_bilinear_
                                                         : pil_bicubic_;
  const double fsupport = f == PilFilter::kLanczos    ? 3.0
                          : f == PilFilter::kBilinear ? 1.0
                                                      : 2.0;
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
      const double v = filter((x + xmin - center + 0.5) * ss);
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

}  // namespace

void
pil_resize_bicubic_u8(const std::uint8_t* src, int channels, int sh, int sw,
                      std::uint8_t* dst, int dh, int dw, int threads)
{
  pil_resize_u8(src, channels, sh, sw, dst, dh, dw, PilFilter::kBicubic,
                threads);
}

void
pil_resize_nearest_u8(const std::uint8_t* src, int channels, int sh, int sw,
                      std::uint8_t* dst, int dh, int dw)
{
  if (src == nullptr || dst == nullptr || channels <= 0 || sh <= 0 ||
      sw <= 0 || dh <= 0 || dw <= 0) {
    return;
  }
  // _imaging.c's _resize hands NEAREST to ImagingTransform as an affine
  // scale; Geometry.c's ImagingScaleAffine walks the source position
  // from a pixel's centre, a[0] added in double each step, truncated.
  const double ax = (double)sw / dw, ay = (double)sh / dh;
  std::vector<int> xi((std::size_t)dw);
  double xo = 0.0 + ax * 0.5;
  for (int x = 0; x < dw; ++x) {
    xi[(std::size_t)x] = std::min(xo < 0.0 ? 0 : (int)xo, sw - 1);
    xo += ax;
  }
  double yo = 0.0 + ay * 0.5;
  for (int y = 0; y < dh; ++y) {
    const int yi = std::min(yo < 0.0 ? 0 : (int)yo, sh - 1);
    yo += ay;
    for (int c = 0; c < channels; ++c) {
      const std::uint8_t* in = src + ((std::size_t)c * sh + yi) * sw;
      std::uint8_t* out = dst + ((std::size_t)c * dh + y) * dw;
      for (int x = 0; x < dw; ++x) { out[x] = in[xi[(std::size_t)x]]; }
    }
  }
}

void
pil_resize_u8(const std::uint8_t* src, int channels, int sh, int sw,
              std::uint8_t* dst, int dh, int dw, PilFilter filter,
              int threads)
{
  if (src == nullptr || dst == nullptr || channels <= 0 || sh <= 0 ||
      sw <= 0 || dh <= 0 || dw <= 0) {
    return;
  }
  auto clip8 = [](std::int32_t v) -> std::uint8_t {
    v >>= kPrecisionBits;
    return (std::uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
  };
  constexpr std::int32_t kHalf = 1 << (kPrecisionBits - 1);
  const int nt = threads > 0 ? threads
                             : (int)std::clamp<unsigned>(
                                   std::thread::hardware_concurrency(), 1u,
                                   8u);
  auto rows = [nt](int n, const auto& body) {
    if (nt == 1 || n < 64) { body(0, n); return; }
    std::vector<std::thread> ts;
    const int step = (n + nt - 1) / nt;
    for (int a0 = 0; a0 < n; a0 += step) {
      ts.emplace_back([&, a0] { body(a0, std::min(n, a0 + step)); });
    }
    for (auto& t : ts) { t.join(); }
  };
  const int C = channels;
  // horizontal: [C][sh][sw] -> [C][sh][dw], skipped at the same width
  std::vector<std::uint8_t> mid;
  const std::uint8_t* h = src;
  if (dw != sw) {
    const PilTaps tx = pil_taps_(sw, dw, filter);
    mid.resize((std::size_t)C * sh * dw);
    rows(C * sh, [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        const std::uint8_t* in = src + (std::size_t)r * sw;
        std::uint8_t* out = mid.data() + (std::size_t)r * dw;
        for (int x = 0; x < dw; ++x) {
          const std::int32_t* k = &tx.k[(std::size_t)x * tx.ksize];
          const int lo = tx.lo[(std::size_t)x], n = tx.n[(std::size_t)x];
          std::int32_t acc = kHalf;
          for (int t = 0; t < n; ++t) {
            acc += (std::int32_t)in[lo + t] * k[t];
          }
          out[x] = clip8(acc);
        }
      }
    });
    h = mid.data();
  }
  // vertical: [C][sh][dw] -> [C][dh][dw], skipped at the same height
  if (dh == sh) {
    std::memcpy(dst, h, (std::size_t)C * dh * dw);
    return;
  }
  const PilTaps ty = pil_taps_(sh, dh, filter);
  rows(C * dh, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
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
        out[x] = clip8(acc);
      }
    }
  });
}

}  // namespace vpipe::genai
