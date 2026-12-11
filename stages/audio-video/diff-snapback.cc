#include "stages/audio-video/diff-snapback.h"

#include "generative-models/pil-resize.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>

// The reference is numpy and OpenCV: a product and a sum stay two
// roundings unless the reference fused them, and where it did this file
// says so with fmaf. Nothing is contracted behind the code's back.
#pragma clang fp contract(off)

namespace vpipe::snapback {

namespace {

void
parallel_rows(int h, int threads, const std::function<void(int, int)>& fn)
{
  int nt = threads > 0
               ? threads
               : (int)std::max(1u, std::thread::hardware_concurrency());
  nt = std::max(1, std::min(nt, h / 16));
  if (nt <= 1) {
    fn(0, h);
    return;
  }
  std::vector<std::thread> ts;
  ts.reserve(nt);
  for (int t = 0; t < nt; ++t) {
    const int y0 = (int)((long long)h * t / nt);
    const int y1 = (int)((long long)h * (t + 1) / nt);
    ts.emplace_back([&fn, y0, y1] { fn(y0, y1); });
  }
  for (auto& t : ts) { t.join(); }
}

// OpenCV's BORDER_REFLECT_101 (gfedcb|abcdefgh|gfedcba), for any reach.
inline int
reflect101(int p, int len)
{
  if (len == 1) { return 0; }
  while (p < 0 || p >= len) {
    p = p < 0 ? -p : 2 * (len - 1) - p;
  }
  return p;
}

}  // namespace

// ---- the blur: GaussianBlur(d, (0, 0), sigma) on float32 ---------------
//
// sepFilter2D: the row filter first (RowFilter + RowVec_32f: the
// leftmost tap's product, then one fused multiply-add a tap, left to
// right), then the column filter (SymmColumnFilter + SymmColumnVec_32f:
// the centre's product, then a fused multiply-add of each mirrored
// pair's SUM, nearest first).
void
gaussian_blur(const float* src, float* tmp, float* dst, int w, int h,
              const std::vector<float>& k, int threads)
{
  const int n = (int)k.size();
  const int r = n / 2;
  parallel_rows(h, threads, [&](int y0, int y1) {
    std::vector<float> ext((size_t)w + 2 * (size_t)r);
    for (int y = y0; y < y1; ++y) {
      const float* row = src + (size_t)y * w;
      for (int x = -r; x < w + r; ++x) {
        ext[(size_t)(x + r)] = row[reflect101(x, w)];
      }
      float* o = tmp + (size_t)y * w;
      for (int x = 0; x < w; ++x) {
        const float* s = ext.data() + x;
        float acc = s[0] * k[0];
        for (int j = 1; j < n; ++j) { acc = fmaf(s[j], k[(size_t)j], acc); }
        o[x] = acc;
      }
    }
  });
  parallel_rows(h, threads, [&](int y0, int y1) {
    std::vector<const float*> rows((size_t)n);
    for (int y = y0; y < y1; ++y) {
      for (int j = -r; j <= r; ++j) {
        rows[(size_t)(j + r)] = tmp + (size_t)reflect101(y + j, h) * w;
      }
      const float* const* c = rows.data() + r;
      const float* kc = k.data() + r;
      float* o = dst + (size_t)y * w;
      for (int x = 0; x < w; ++x) {
        float acc = fmaf(c[0][x], kc[0], 0.0f);
        for (int j = 1; j <= r; ++j) {
          acc = fmaf(c[j][x] + c[-j][x], kc[j], acc);
        }
        o[x] = acc;
      }
    }
  });
}

namespace {

// ---- distanceTransform(src, DIST_L2, 5): the 5x5 chamfer ----------------
//
// OpenCV 5.1's distanceTransform_5x5: fixed point at 16 bits, steps 1,
// 1.4 and 2.1969 (getDistanceTransformMask), a forward and a backward
// pass over a frame two pixels wide held at DIST_MAX = UINT_MAX - the
// long step, the forward pass clamped to it, scaled to float. Zero
// pixels of `nonzero` (the core) are distance 0; with no core at all
// every pixel reads DIST_MAX (65533.8).
void
distance_5x5(const std::uint8_t* core, int w, int h, std::uint32_t* temp,
             float* dist)
{
  constexpr int kShift = 16;
  constexpr int kBorder = 2;
  const unsigned hv = (unsigned)lrintf(1.0f * (float)(1 << kShift));
  const unsigned dg = (unsigned)lrintf(1.4f * (float)(1 << kShift));
  const unsigned lg = (unsigned)lrintf(2.1969f * (float)(1 << kShift));
  const unsigned kInit = UINT_MAX - lg;   // DIST_MAX
  const unsigned kMax = kInit;
  const float scale = 1.0f / (float)(1 << kShift);
  const int step = w + 2 * kBorder;

  for (int i = 0; i < kBorder; ++i) {
    std::fill(temp + (size_t)i * step, temp + (size_t)(i + 1) * step,
              kInit);
    std::fill(temp + (size_t)(h + kBorder + i) * step,
              temp + (size_t)(h + kBorder + i + 1) * step, kInit);
  }
  std::uint32_t* t = temp + (size_t)kBorder * step + kBorder;
  for (int y = 0; y < h; ++y, t += step) {
    for (int j = 0; j < kBorder; ++j) { t[-j - 1] = t[w + j] = kInit; }
    const std::uint8_t* s = core + (size_t)y * w;
    for (int x = 0; x < w; ++x) {
      if (s[x]) {   // a core pixel: distance 0 (src was 1 - core)
        t[x] = 0;
        continue;
      }
      unsigned m = t[x - 2 * step - 1] + lg;
      m = std::min(m, t[x - 2 * step + 1] + lg);
      m = std::min(m, t[x - step - 2] + lg);
      m = std::min(m, t[x - step - 1] + dg);
      m = std::min(m, t[x - step] + hv);
      m = std::min(m, t[x - step + 1] + dg);
      m = std::min(m, t[x - step + 2] + lg);
      m = std::min(m, t[x - 1] + hv);
      t[x] = std::min(m, kMax);
    }
  }
  for (int y = h - 1; y >= 0; --y) {
    t -= step;
    float* d = dist + (size_t)y * w;
    for (int x = w - 1; x >= 0; --x) {
      unsigned m = t[x];
      if (m > hv) {
        m = std::min(m, t[x + 2 * step + 1] + lg);
        m = std::min(m, t[x + 2 * step - 1] + lg);
        m = std::min(m, t[x + step + 2] + lg);
        m = std::min(m, t[x + step + 1] + dg);
        m = std::min(m, t[x + step] + hv);
        m = std::min(m, t[x + step - 1] + dg);
        m = std::min(m, t[x + step - 2] + lg);
        m = std::min(m, t[x + 1] + hv);
        t[x] = m;
      }
      m = std::min(m, kMax);
      d[x] = (float)m * scale;
    }
  }
}

// ---- LAB: cvtColor's float path (OpenCV 5.1 color_lab.cpp) ------------
//
// RGB TO LAB of a picture in [0, 1] is NOT the formula: for sRGB with the
// default white point OpenCV INTERPOLATES a table -- the colour scaled to
// 14-bit integers, a 33^3 grid of L*a*b* in 14-bit fixed point, the
// eight corners weighted in 1/16ths of a cell, rounded. The grid's nodes
// are built in IEEE arithmetic (SoftFloat) from its own constants, with
// its own cube root (a rational polynomial, TRUNCATED to float), so they
// are reproduced here op for op. Everything after the table is integer,
// and the float result is exact.
//
// LAB TO RGB is arithmetic, done 8 pixels at a time (NEON: two vectors
// of 4) with reciprocals and fused multiply-adds, and the last width % 8
// pixels of a row by a scalar loop that divides; then the inverse sRGB
// curve as a cubic spline over 1024 intervals.
constexpr int kLutShift = 5;
constexpr int kLutDim = (1 << kLutShift) + 1;   // 33
constexpr int kLabShift = 14;
constexpr int kLabBase = 1 << kLabShift;
constexpr int kTriShift = 8 - kLutShift + 1;     // 4
constexpr int kTriBase = 1 << kTriShift;         // 16
constexpr int kGammaTab = 1024;

double
from_bits_(std::uint64_t u)
{
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

const double*
srgb_to_xyz_()
{
  static const double m[9] = {
      from_bits_(0x3fda65a14488c60d), from_bits_(0x3fd6e297396d0918),
      from_bits_(0x3fc71819d2391d58), from_bits_(0x3fcb38cda6e75ff6),
      from_bits_(0x3fe6e297396d0918), from_bits_(0x3fb279aae6c8f755),
      from_bits_(0x3f93cc4ac6cdaf4b), from_bits_(0x3fbe836eb4e98138),
      from_bits_(0x3fee68427418d691)};
  return m;
}

const double*
xyz_to_srgb_()
{
  static const double m[9] = {
      from_bits_(0x4009ec804102ff8f), from_bits_(0xbff8982a9930be0e),
      from_bits_(0xbfdfe7ff583a53b9), from_bits_(0xbfef042528ae74f3),
      from_bits_(0x3ffe040f23897204), from_bits_(0x3fa546d3f9e7b80b),
      from_bits_(0x3fac7de5082cf52c), from_bits_(0xbfca1e14bdfd2631),
      from_bits_(0x3ff0eabef06b3786)};
  return m;
}

const double*
d65_()
{
  static const double w[3] = {from_bits_(0x3fee6a22b3892ee8), 1.0,
                              from_bits_(0x3ff16b8950763a19)};
  return w;
}

// softfloat's f32_cbrt: a quartic rational in double over the mantissa
// brought to [0.125, 1), its fraction TRUNCATED to float's.
float
cv_cbrt_(float xf)
{
  std::uint32_t xv;
  std::memcpy(&xv, &xf, 4);
  if ((xv & 0x7FFFFFFFu) == 0) { return 0.0f; }
  const std::uint32_t s = xv >> 31;
  int ex = (int)((xv >> 23) & 0xFF) - 127;
  int shx = ex % 3;
  shx -= shx >= 0 ? 3 : 0;
  ex = (ex - shx) / 3 - 1;
  const std::uint64_t fu = ((std::uint64_t)(shx + 1023) << 52) +
                           ((std::uint64_t)(xv & 0x7FFFFFu) << 29);
  double fr;
  std::memcpy(&fr, &fu, 8);
  const double A1 = from_bits_(0x4046a09e6653ba70);
  const double A2 = from_bits_(0x406808f46c6116e0);
  const double A3 = from_bits_(0x405dca97439cae14);
  const double A4 = from_bits_(0x402add70d2827500);
  const double A5 = from_bits_(0x3fc4f15f83f55d2d);
  const double A6 = from_bits_(0x402d9e20660edb21);
  const double A7 = from_bits_(0x4062ff15c0285815);
  const double A8 = from_bits_(0x406510d06a8112ce);
  const double A9 = from_bits_(0x4040fecbc9e2c375);
  fr = ((((A1 * fr + A2) * fr + A3) * fr + A4) * fr + A5) /
       ((((A6 * fr + A7) * fr + A8) * fr + A9) * fr + 1.0);
  std::uint64_t fb;
  std::memcpy(&fb, &fr, 8);
  const std::uint32_t yv = (s << 31) + ((std::uint32_t)(ex + 127) << 23) +
                           (std::uint32_t)((fb & 0xFFFFFFFFFFFFFull) >> 29);
  float y;
  std::memcpy(&y, &yv, 4);
  return y;
}

// applyGamma / applyInvGamma: the sRGB curve in double, rounded to float.
float
apply_gamma_(float xf)
{
  const double x = xf;
  if (x <= 809.0 / 20000.0) { return (float)(x / (323.0 / 25.0)); }
  const double sh = 11.0 / 200.0;
  return (float)std::pow((x + sh) / (1.0 + sh), 12.0 / 5.0);
}

float
apply_inv_gamma_(float xf)
{
  const double x = xf;
  if (x <= 7827.0 / 2500000.0) { return (float)(x * (323.0 / 25.0)); }
  const double sh = 11.0 / 200.0;
  return (float)(std::pow(x, 1.0 / (12.0 / 5.0)) * (1.0 + sh) - sh);
}

// splineBuild, in float (SoftFloat: every op rounded on its own).
void
spline_build(const float* f, int n, float* tab)
{
  float cn = 0.0f;
  tab[0] = tab[1] = 0.0f;
  for (int i = 1; i < n; ++i) {
    const float t = ((f[i + 1] - f[i] * 2.0f) + f[i - 1]) * 3.0f;
    const float l = 1.0f / (4.0f - tab[(i - 1) * 4]);
    tab[i * 4] = l;
    tab[i * 4 + 1] = (t - tab[(i - 1) * 4 + 1]) * l;
  }
  for (int j = 0; j < n; ++j) {
    const int i = n - j - 1;
    const float c = tab[i * 4 + 1] - tab[i * 4] * cn;
    const float b = (f[i + 1] - f[i]) - (cn + c * 2.0f) / 3.0f;
    const float d = (cn - c) / 3.0f;
    tab[i * 4] = f[i];
    tab[i * 4 + 1] = b;
    tab[i * 4 + 2] = c;
    tab[i * 4 + 3] = d;
    cn = c;
  }
}

// The vector splineInterpolate (the scalar one compiles to the same
// fused chain).
inline float
spline(float x, const float* tab, int n)
{
  int ix = (int)x;
  ix = std::min(std::max(ix, 0), n - 1);
  const float xx = x - (float)ix;
  const float* t = tab + ix * 4;
  return fmaf(fmaf(fmaf(t[3], xx, t[2]), xx, t[1]), xx, t[0]);
}

struct LabTables {
  // The grid, [b][g][r] node-major as OpenCV keys it (its first channel
  // is BLUE for an RGB picture): L, a, b in 14-bit fixed point.
  std::vector<std::int16_t> grid;
  float inv_gamma[kGammaTab * 4];
  float bw[9];   // XYZ (white-scaled) -> RGB, row = output channel

  LabTables()
  {
    const double* M = srgb_to_xyz_();
    const double* W = d65_();
    const double sw[3] = {1.0 / W[0], 1.0, 1.0 / W[2]};
    // scaledCoeffs, blue first (initLUTforLABLUVs16).
    float S[9];
    for (int i = 0; i < 3; ++i) {
      S[i * 3 + 0] = (float)(M[i * 3 + 2] * sw[i]);
      S[i * 3 + 1] = (float)(M[i * 3 + 1] * sw[i]);
      S[i * 3 + 2] = (float)(M[i * 3 + 0] * sw[i]);
    }
    float gt[kLutDim];
    for (int k = 0; k < kLutDim; ++k) {
      gt[k] = apply_gamma_((float)k / (float)(kLutDim - 1));
    }
    const float lthresh = 216.0f / 24389.0f;
    const float lscale = 841.0f / 108.0f;
    const float lbias = 16.0f / 116.0f;
    const float f9033 = 24389.0f / 27.0f;
    const float lbase = (float)kLabBase;
    grid.resize((size_t)kLutDim * kLutDim * kLutDim * 3);
    for (int p = 0; p < kLutDim; ++p) {
      for (int q = 0; q < kLutDim; ++q) {
        for (int r = 0; r < kLutDim; ++r) {
          const float R = gt[p], G = gt[q], B = gt[r];
          const float X = (R * S[0] + G * S[1]) + B * S[2];
          const float Y = (R * S[3] + G * S[4]) + B * S[5];
          const float Z = (R * S[6] + G * S[7]) + B * S[8];
          const float FX = X > lthresh ? cv_cbrt_(X) : fmaf(X, lscale, lbias);
          const float FY = Y > lthresh ? cv_cbrt_(Y) : fmaf(Y, lscale, lbias);
          const float FZ = Z > lthresh ? cv_cbrt_(Z) : fmaf(Z, lscale, lbias);
          const float L = Y > lthresh ? 116.0f * FY - 16.0f : f9033 * Y;
          const float a = 500.0f * (FX - FY);
          const float b = 200.0f * (FY - FZ);
          std::int16_t* g = grid.data() +
                            (((size_t)p * kLutDim + q) * kLutDim + r) * 3;
          g[0] = (std::int16_t)lrintf((lbase * L) / 100.0f);
          g[1] = (std::int16_t)lrintf((lbase * (a + 128.0f)) / 256.0f);
          g[2] = (std::int16_t)lrintf((lbase * (b + 128.0f)) / 256.0f);
        }
      }
    }

    std::vector<float> ig(kGammaTab + 1);
    const float scale = 1.0f / (float)kGammaTab;
    for (int i = 0; i <= kGammaTab; ++i) {
      ig[(size_t)i] = apply_inv_gamma_(scale * (float)i);
    }
    spline_build(ig.data(), kGammaTab, inv_gamma);

    const double* Mi = xyz_to_srgb_();
    for (int i = 0; i < 3; ++i) {
      for (int k = 0; k < 3; ++k) {
        bw[i * 3 + k] = (float)(Mi[i * 3 + k] * W[k]);
      }
    }
  }

  const std::int16_t*
  node(int p, int q, int r) const
  {
    p = std::min(p, kLutDim - 1);
    q = std::min(q, kLutDim - 1);
    r = std::min(r, kLutDim - 1);
    return grid.data() + (((size_t)p * kLutDim + q) * kLutDim + r) * 3;
  }
};

const LabTables&
lab_tables()
{
  static const LabTables t;
  return t;
}

// An 8-bit colour to L*a*b*: k / 255 in float, x 2^14 rounded to even,
// the cell's eight nodes weighted, rounded; then exact float scalings.
inline void
to_lab_unit(const LabTables& T, float rf, float gf, float bf, float lab[3])
{
  auto clip = [](float v) { return v < 0.0f ? 0.0f : v <= 1.0f ? v : 1.0f; };
  // OpenCV's first channel is blue.
  const int c[3] = {(int)lrintf(clip(bf) * (float)kLabBase),
                    (int)lrintf(clip(gf) * (float)kLabBase),
                    (int)lrintf(clip(rf) * (float)kLabBase)};
  const int t[3] = {c[0] >> (kLabShift - kLutShift),
                    c[1] >> (kLabShift - kLutShift),
                    c[2] >> (kLabShift - kLutShift)};
  const int f[3] = {(c[0] >> (kLabShift - 8 - 1)) & (kTriBase - 1),
                    (c[1] >> (kLabShift - 8 - 1)) & (kTriBase - 1),
                    (c[2] >> (kLabShift - 8 - 1)) & (kTriBase - 1)};
  int acc[3] = {0, 0, 0};
  for (int k = 0; k < 8; ++k) {
    const int dp = (k >> 2) & 1, dq = (k >> 1) & 1, dr = k & 1;
    const int w = (dp ? f[0] : kTriBase - f[0]) *
                  (dq ? f[1] : kTriBase - f[1]) *
                  (dr ? f[2] : kTriBase - f[2]);
    const std::int16_t* v = T.node(t[0] + dp, t[1] + dq, t[2] + dr);
    for (int j = 0; j < 3; ++j) { acc[j] += (int)v[j] * w; }
  }
  constexpr int sh = kTriShift * 3;
  for (int j = 0; j < 3; ++j) { acc[j] = (acc[j] + (1 << (sh - 1))) >> sh; }
  lab[0] = ((float)acc[0] * 1.0f / (float)kLabBase) * 100.0f;
  lab[1] = ((float)acc[1] * 1.0f / (float)kLabBase) * 256.0f - 128.0f;
  lab[2] = ((float)acc[2] * 1.0f / (float)kLabBase) * 256.0f - 128.0f;
}

inline void
to_lab(const LabTables& T, std::uint8_t r8, std::uint8_t g8,
       std::uint8_t b8, float lab[3])
{
  to_lab_unit(T, (float)r8 / 255.0f, (float)g8 / 255.0f,
              (float)b8 / 255.0f, lab);
}

// Lab2RGBfloat, the vector body (8 pixels a step on NEON).
inline void
from_lab_vec(const LabTables& T, const float lab[3], float rgb[3])
{
  const float li = lab[0], ai = lab[1], bi = lab[2];
  const float v16_116 = 16.0f / 116.0f;
  float y, fy;
  if (li <= 8.0f) {
    y = li * (1.f / 903.3f);
    fy = fmaf(7.787f, y, v16_116);
  } else {
    fy = (li + 16.0f) * (1.f / 116.0f);
    y = (fy * fy) * fy;
  }
  float fxz[2] = {fmaf(ai, 1.f / 500.f, fy), fmaf(bi, -1.f / 200.f, fy)};
  const float fthresh = 6.0f / 29.0f;
  for (float& f : fxz) {
    f = f <= fthresh ? (f - v16_116) * (1.f / 7.787f) : (f * f) * f;
  }
  const float x = fxz[0], z = fxz[1];
  const float* c = T.bw;
  for (int i = 0; i < 3; ++i) {
    float o = fmaf(c[i * 3], x, fmaf(c[i * 3 + 1], y, c[i * 3 + 2] * z));
    o = std::max(0.0f, std::min(o, 1.0f));
    rgb[i] = spline(o * (float)kGammaTab, T.inv_gamma, kGammaTab);
  }
}

// Lab2RGBfloat, the scalar loop a row's last width % 8 pixels take; its
// products and sums contracted as clang contracts them.
inline void
from_lab_tail(const LabTables& T, const float lab[3], float rgb[3])
{
  const float li = lab[0], ai = lab[1], bi = lab[2];
  float y, fy;
  if (li <= 8.0f) {
    y = li / 903.3f;
    fy = fmaf(7.787f, y, 16.0f / 116.0f);
  } else {
    fy = (li + 16.0f) / 116.0f;
    y = (fy * fy) * fy;
  }
  float fxz[2] = {ai / 500.0f + fy, fy - bi / 200.0f};
  const float fthresh = 6.0f / 29.0f;
  for (float& f : fxz) {
    f = f <= fthresh ? (f - 16.0f / 116.0f) / 7.787f : (f * f) * f;
  }
  const float x = fxz[0], z = fxz[1];
  const float* c = T.bw;
  for (int i = 0; i < 3; ++i) {
    float o = fmaf(c[i * 3 + 2], z, fmaf(c[i * 3], x, c[i * 3 + 1] * y));
    o = o < 0.0f ? 0.0f : o <= 1.0f ? o : 1.0f;
    rgb[i] = spline(o * (float)kGammaTab, T.inv_gamma, kGammaTab);
  }
}

// numpy's float32 pairwise sum (loops_utils.h.src) of S series at once:
// element i of every series from one `at(i, v)` call. The series share
// one tree, the tree a sum over each alone would build, and `depth`
// levels of it run their halves on threads of their own -- each subtree
// sums what it would sum in line, so the result is the same.
template <int S, typename At>
void
pairwise(std::size_t i0, std::size_t n, const At& at, float out[S],
         int depth)
{
  float v[S];
  if (n < 8) {
    for (int s = 0; s < S; ++s) { out[s] = 0.0f; }
    for (std::size_t i = 0; i < n; ++i) {
      at(i0 + i, v);
      for (int s = 0; s < S; ++s) { out[s] += v[s]; }
    }
    return;
  }
  if (n <= 128) {
    float r[S][8];
    for (int j = 0; j < 8; ++j) {
      at(i0 + (std::size_t)j, v);
      for (int s = 0; s < S; ++s) { r[s][j] = v[s]; }
    }
    std::size_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (int j = 0; j < 8; ++j) {
        at(i0 + i + (std::size_t)j, v);
        for (int s = 0; s < S; ++s) { r[s][j] += v[s]; }
      }
    }
    for (int s = 0; s < S; ++s) {
      out[s] = ((r[s][0] + r[s][1]) + (r[s][2] + r[s][3])) +
               ((r[s][4] + r[s][5]) + (r[s][6] + r[s][7]));
    }
    for (; i < n; ++i) {
      at(i0 + i, v);
      for (int s = 0; s < S; ++s) { out[s] += v[s]; }
    }
    return;
  }
  std::size_t n2 = n / 2;
  n2 -= n2 % 8;
  float a[S], b[S];
  if (depth > 0 && n > 4096) {
    std::thread t([&] { pairwise<S>(i0, n2, at, a, depth - 1); });
    pairwise<S>(i0 + n2, n - n2, at, b, depth - 1);
    t.join();
  } else {
    pairwise<S>(i0, n2, at, a, 0);
    pairwise<S>(i0 + n2, n - n2, at, b, 0);
  }
  for (int s = 0; s < S; ++s) { out[s] = a[s] + b[s]; }
}

}  // namespace

int
gaussian_ksize(double sigma)
{
  return (int)lrint(sigma * 4 * 2 + 1) | 1;
}

std::vector<float>
gaussian_kernel(int n, double sigma)
{
  // getGaussianKernelBitExact (in double), then rounded to float.
  const double sx = sigma > 0 ? sigma : std::fma((double)n, 0.15, 0.35);
  const double scale2 = (-0.5 * 0.25) / (sx * sx);
  const int half = (n - 1) / 2;
  std::vector<double> v((size_t)half + 1);
  double sum = 0.0;
  for (int i = 0, x = 1 - n; i < half; ++i, x += 2) {
    const double t = std::exp((double)(x * x) * scale2);
    v[(size_t)i] = t;
    sum += t;
  }
  sum *= 2.0;
  sum += 1.0;
  if ((n & 1) == 0) { sum += 1.0; }
  const double mul = 1.0 / sum;
  std::vector<float> k((size_t)n);
  for (int i = 0; i < half; ++i) {
    const float t = (float)(v[(size_t)i] * mul);
    k[(size_t)i] = t;
    k[(size_t)(n - 1 - i)] = t;
  }
  if (n & 1) { k[(size_t)half] = (float)mul; }
  return k;
}

void
rgb_to_lab(const std::uint8_t rgb[3], float lab[3])
{
  to_lab(lab_tables(), rgb[0], rgb[1], rgb[2], lab);
}

void
unit_rgb_to_lab(const float rgb[3], float lab[3])
{
  to_lab_unit(lab_tables(), rgb[0], rgb[1], rgb[2], lab);
}

void
lab_to_rgb(const float lab[3], float rgb[3], bool row_tail)
{
  if (row_tail) {
    from_lab_tail(lab_tables(), lab, rgb);
  } else {
    from_lab_vec(lab_tables(), lab, rgb);
  }
}

void
fit_reference(const std::uint8_t* ref, int rh, int rw, int h, int w,
              std::uint8_t* out)
{
  if (rh == h && rw == w) {
    std::memcpy(out, ref, (std::size_t)3 * h * w);
    return;
  }
  genai::pil_resize_u8(ref, 3, rh, rw, out, h, w, genai::PilFilter::kLanczos);
}

void
fit_mask(const std::uint8_t* mask, int c, int mh, int mw, int h, int w,
         std::uint8_t* out)
{
  const std::size_t n = (std::size_t)mh * mw;
  std::vector<std::uint8_t> l;
  const std::uint8_t* lum = mask;
  if (c >= 3) {
    // Convert.c's rgb2l / rgba2l: ITU-R 601 luma in 16-bit fixed point,
    // rounded; an alpha channel is not read.
    l.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint32_t v = mask[i] * 19595u + mask[n + i] * 38470u +
                              mask[2 * n + i] * 7471u + 0x8000u;
      l[i] = (std::uint8_t)(v >> 16);
    }
    lum = l.data();
  }
  if (mh == h && mw == w) {
    std::memcpy(out, lum, n);
    return;
  }
  genai::pil_resize_nearest_u8(lum, 1, mh, mw, out, h, w);
}

std::size_t
work_bytes(int w, int h, const Params& p, int threads)
{
  const std::size_t hw = (std::size_t)w * (std::size_t)h;
  int nt = threads > 0
               ? threads
               : (int)std::max(1u, std::thread::hardware_concurrency());
  nt = std::max(1, std::min(nt, h / 16));
  const std::size_t n = p.blur > 0 ? (std::size_t)gaussian_ksize(p.blur) : 0;
  // While blurring: d and the row pass (float each), each thread's
  // reflected row and row pointers, the taps; the core after it.
  const std::size_t blur = hw * (4 + 4 + 1) + n * 4 +
                           (std::size_t)nt * (((std::size_t)w + n) * 4 +
                                              n * sizeof(void*));
  // Then, d gone: the alpha (the row pass's buffer), the core, the
  // chamfer frame (4 bytes a pixel and a 2-pixel border), and over the
  // ring the ring and its pixel list (4 bytes each, at most every one).
  const std::size_t frame = ((std::size_t)w + 4) * ((std::size_t)h + 4) * 4;
  const int half = std::max((int)std::nearbyint((double)p.feather), 1);
  const std::size_t ring = p.shade_match
                               ? hw * (1 + 4) + (std::size_t)(2 * half + 1) *
                                                    sizeof(int)
                               : 0;
  return std::max(blur, hw * (4 + 1) + frame + ring);
}

Summary
apply(const std::uint8_t* out, const std::uint8_t* ref,
      const std::uint8_t* mask, int w, int h, const Params& p,
      std::uint8_t* res, Trace* trace, int threads,
      const std::uint8_t* change_ref)
{
  const std::size_t hw = (std::size_t)w * (std::size_t)h;
  const std::uint8_t* o[3] = {out, out + hw, out + 2 * hw};
  const std::uint8_t* rf[3] = {ref, ref + hw, ref + 2 * hw};
  const std::uint8_t* cb = change_ref != nullptr ? change_ref : ref;
  const std::uint8_t* cr[3] = {cb, cb + hw, cb + 2 * hw};

  // ---- the difference, blurred ----------------------------------------
  // np.abs(out - cref).mean(-1): three exact integers summed in float32,
  // then divided by the count -- an intp, so in DOUBLE, then stored back.
  std::vector<float> d(hw), tmp(hw);
  parallel_rows(h, threads, [&](int y0, int y1) {
    for (std::size_t i = (std::size_t)y0 * w; i < (std::size_t)y1 * w; ++i) {
      int s = 0;
      for (int c = 0; c < 3; ++c) { s += std::abs((int)o[c][i] - cr[c][i]); }
      d[i] = (float)((double)(float)s / 3.0);
    }
  });
  if (trace != nullptr) { trace->d = d; }
  if (p.blur > 0) {
    const auto k = gaussian_kernel(gaussian_ksize(p.blur), p.blur);
    gaussian_blur(d.data(), tmp.data(), d.data(), w, h, k, threads);
  }
  if (trace != nullptr) { trace->blurred = d; }

  // ---- the core and its distance --------------------------------------
  std::vector<std::uint8_t> core(hw);
  std::size_t core_n = 0;
  for (std::size_t i = 0; i < hw; ++i) {
    const bool c = d[i] >= p.threshold || (mask != nullptr && mask[i] > 127);
    core[i] = c ? 1 : 0;
    core_n += c ? 1 : 0;
  }
  if (trace != nullptr) { trace->core = core; }
  std::vector<float>().swap(d);

  std::vector<std::uint32_t> frame(((std::size_t)w + 4) * ((std::size_t)h + 4));
  float* alpha = tmp.data();
  if (p.feather > 0) {
    distance_5x5(core.data(), w, h, frame.data(), alpha);
    if (trace != nullptr) { trace->dist = tmp; }
    for (std::size_t i = 0; i < hw; ++i) {
      float a = 1.0f - alpha[i] / p.feather;
      a = std::min(std::max(a, 0.0f), 1.0f);
      alpha[i] = (a * a) * (3.0f - 2.0f * a);
    }
  } else {
    for (std::size_t i = 0; i < hw; ++i) { alpha[i] = (float)core[i]; }
  }
  if (trace != nullptr) { trace->alpha = tmp; }

  // ---- the shade match over the ring ----------------------------------
  Summary summary;
  summary.core_pixels = core_n;
  const LabTables& T = lab_tables();
  bool shade = false;
  float shift[3] = {0.0f, 0.0f, 0.0f};
  if (p.shade_match && core_n > 0) {
    const int half = std::max((int)std::nearbyint((double)p.feather), 1);
    // getStructuringElement(MORPH_ELLIPSE, (2 half + 1)^2): each row's
    // half width, cvRound(c sqrt((r^2 - dy^2) / r^2)).
    std::vector<int> span((size_t)(2 * half + 1));
    const double inv_r2 = 1.0 / ((double)half * half);
    for (int dy = -half; dy <= half; ++dy) {
      span[(size_t)(dy + half)] = (int)lrint(
          half * std::sqrt((double)(half * half - dy * dy) * inv_r2));
    }
    // Per row, the distance along the row to the nearest core pixel
    // (capped past the widest span), held where the chamfer frame was.
    std::uint32_t* hd = frame.data();
    const std::uint32_t far = (std::uint32_t)half + 1;
    parallel_rows(h, threads, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        const std::uint8_t* c = core.data() + (size_t)y * w;
        std::uint32_t* row = hd + (size_t)y * w;
        std::uint32_t run = far;
        for (int x = 0; x < w; ++x) {
          run = c[x] ? 0 : std::min(run + 1, far);
          row[x] = run;
        }
        run = far;
        for (int x = w - 1; x >= 0; --x) {
          run = c[x] ? 0 : std::min(run + 1, far);
          row[x] = std::min(row[x], run);
        }
      }
    });
    std::vector<std::uint8_t> ring(hw, 0);
    parallel_rows(h, threads, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        std::uint8_t* acc = ring.data() + (size_t)y * w;
        for (int dy = -half; dy <= half; ++dy) {
          const int sy = y + dy;
          if (sy < 0 || sy >= h) { continue; }
          const std::uint32_t lim = (std::uint32_t)span[(size_t)(dy + half)];
          const std::uint32_t* row = hd + (size_t)sy * w;
          for (int x = 0; x < w; ++x) { acc[x] |= row[x] <= lim ? 1 : 0; }
        }
        const std::uint8_t* c = core.data() + (size_t)y * w;
        for (int x = 0; x < w; ++x) { acc[x] &= c[x] ? 0 : 1; }
      }
    });
    std::size_t ring_n = 0;
    for (std::size_t i = 0; i < hw; ++i) { ring_n += ring[i]; }
    std::vector<std::uint32_t> idx;
    idx.reserve(ring_n);
    for (std::size_t i = 0; i < hw; ++i) {
      if (ring[i]) { idx.push_back((std::uint32_t)i); }
    }
    summary.ring_pixels = ring_n;
    if (trace != nullptr) {
      trace->ring = std::move(ring);
      trace->ring_pixels = idx.size();
    }
    std::vector<std::uint8_t>().swap(ring);
    if (idx.size() > 50) {
      // Six means over the ring in numpy's order: L, a, b of the output
      // and of the reference.
      auto at = [&](std::size_t i, float v[6]) {
        const std::uint32_t px = idx[i];
        to_lab(T, o[0][px], o[1][px], o[2][px], v);
        to_lab(T, rf[0][px], rf[1][px], rf[2][px], v + 3);
      };
      const int nt = threads > 0
                         ? threads
                         : (int)std::thread::hardware_concurrency();
      int depth = 0;
      while ((1 << depth) < nt && depth < 5) { ++depth; }
      float sums[6];
      pairwise<6>(0, idx.size(), at, sums, depth);
      const double n = (double)idx.size();
      for (int c = 0; c < 3; ++c) {
        const float lo = (float)((double)sums[c] / n);
        const float lr = (float)((double)sums[3 + c] / n);
        shift[c] = lr - lo;
      }
      shade = true;
    }
  }
  std::copy(shift, shift + 3, summary.shift);
  summary.shaded = shade;
  if (trace != nullptr) {
    std::copy(shift, shift + 3, trace->shift);
    trace->shaded_applied = shade;
    trace->shaded.assign(3 * hw, 0);
  }

  // ---- the composite ---------------------------------------------------
  // cvtColor converts a row at a time, 8 pixels a step, the rest alone.
  const int vec_w = w - w % 8;
  // res = ref (1 - a) + out a in float32, clipped, truncated to 8 bits;
  // `out` shifted in LAB first where the ring asked for it, its float
  // RGB * 255 rounded half to even.
  parallel_rows(h, threads, [&](int y0, int y1) {
    for (std::size_t i = (std::size_t)y0 * w; i < (std::size_t)y1 * w; ++i) {
      float ov[3] = {(float)o[0][i], (float)o[1][i], (float)o[2][i]};
      if (shade) {
        float lab[3], rgb[3];
        to_lab(T, o[0][i], o[1][i], o[2][i], lab);
        for (int c = 0; c < 3; ++c) { lab[c] += shift[c]; }
        if ((int)(i % (std::size_t)w) < vec_w) {
          from_lab_vec(T, lab, rgb);
        } else {
          from_lab_tail(T, lab, rgb);
        }
        for (int c = 0; c < 3; ++c) {
          const float v = std::min(std::max(rgb[c], 0.0f), 1.0f) * 255.0f;
          ov[c] = std::nearbyint(v);
        }
      }
      if (trace != nullptr) {
        for (int c = 0; c < 3; ++c) {
          trace->shaded[(size_t)c * hw + i] = (std::uint8_t)ov[c];
        }
      }
      const float a = alpha[i];
      const float na = 1.0f - a;
      for (int c = 0; c < 3; ++c) {
        float v = (float)rf[c][i] * na + ov[c] * a;
        v = std::min(std::max(v, 0.0f), 255.0f);
        res[(size_t)c * hw + i] = (std::uint8_t)v;
      }
    }
  });
  return summary;
}

}  // namespace vpipe::snapback
