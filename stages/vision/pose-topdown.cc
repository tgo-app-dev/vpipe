#include "stages/vision/pose-topdown.h"

#include "stages/audio-video/diff-snapback.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <thread>
#include <utility>

// The references are numpy and OpenCV: a product and a sum stay two
// roundings unless the reference fused them, and where it did this file
// says so with fmaf / fma. Nothing is contracted behind the code's back.
#pragma clang fp contract(off)

namespace vpipe::pose {

namespace {

void
parallel(int n, int threads, int grain,
         const std::function<void(int, int, int)>& fn)
{
  int nt = threads > 0
               ? threads
               : (int)std::max(1u, std::thread::hardware_concurrency());
  nt = std::max(1, std::min(nt, n / std::max(1, grain)));
  if (nt <= 1) {
    fn(0, 0, n);
    return;
  }
  std::vector<std::thread> ts;
  ts.reserve(nt);
  for (int t = 0; t < nt; ++t) {
    const int a = (int)((long long)n * t / nt);
    const int b = (int)((long long)n * (t + 1) / nt);
    ts.emplace_back([&fn, t, a, b] { fn(t, a, b); });
  }
  for (auto& t : ts) { t.join(); }
}

int
threads_for(int threads)
{
  return threads > 0
             ? threads
             : (int)std::max(1u, std::thread::hardware_concurrency());
}

}  // namespace

// ---- the crop -----------------------------------------------------------

Crop
udp_crop(const Box& box, int in_w, int in_h, float padding)
{
  Crop c;
  c.in_w = in_w;
  c.in_h = in_h;
  // bbox_xyxy2cs: float32 arrays.
  c.center[0] = (box.x2 + box.x1) * 0.5f;
  c.center[1] = (box.y2 + box.y1) * 0.5f;
  float bw = (box.x2 - box.x1) * padding;
  float bh = (box.y2 - box.y1) * padding;
  // _fix_aspect_ratio: aspect w / h a Python float, the arrays float32.
  const float ar = (float)((double)in_w / (double)in_h);
  if (bw > bh * ar) {
    c.scale[0] = bw;
    c.scale[1] = bw / ar;
  } else {
    c.scale[0] = bh * ar;
    c.scale[1] = bh;
  }
  // get_udp_warp_matrix(center, scale, 0, (in_w, in_h)).
  const double isz0 = (double)(c.center[0] * 2.0f);
  const double isz1 = (double)(c.center[1] * 2.0f);
  const double s0 = c.scale[0], s1 = c.scale[1];
  const double sx = (double)(in_w - 1) / s0;
  const double sy = (double)(in_h - 1) / s1;
  c.warp[0] = (float)sx;
  c.warp[1] = 0.0f;
  c.warp[2] = (float)(sx * (-0.5 * isz0 + 0.5 * s0));
  c.warp[3] = 0.0f;
  c.warp[4] = (float)sy;
  c.warp[5] = (float)(sy * (-0.5 * isz1 + 0.5 * s1));
  return c;
}

namespace {

// cv::LU over [m, m] in double (OpenCV's LUImpl), b solved in place.
void
lu_solve_(double* A, int m, double* b)
{
  for (int i = 0; i < m; ++i) {
    int k = i;
    for (int j = i + 1; j < m; ++j) {
      if (std::fabs(A[j * m + i]) > std::fabs(A[k * m + i])) { k = j; }
    }
    if (k != i) {
      for (int j = i; j < m; ++j) { std::swap(A[i * m + j], A[k * m + j]); }
      std::swap(b[i], b[k]);
    }
    const double d = -1.0 / A[i * m + i];
    for (int j = i + 1; j < m; ++j) {
      const double alpha = A[j * m + i] * d;
      for (int c = i + 1; c < m; ++c) {
        A[j * m + c] = std::fma(alpha, A[i * m + c], A[j * m + c]);
      }
      b[j] = std::fma(alpha, b[i], b[j]);
    }
  }
  for (int i = m - 1; i >= 0; --i) {
    double s = b[i];
    for (int c = i + 1; c < m; ++c) { s = std::fma(-A[i * m + c], b[c], s); }
    b[i] = s / A[i * m + i];
  }
}

}  // namespace

Crop
topdown_crop(const Box& box, int in_w, int in_h, float padding)
{
  // The centre and scale as udp_crop's (bbox_xyxy2cs, the aspect fix).
  Crop c = udp_crop(box, in_w, in_h, padding);
  // get_warp_matrix: float32 points.
  float src[6], dst[6];
  src[0] = c.center[0];
  src[1] = c.center[1];
  src[2] = c.center[0] + c.scale[0] * -0.5f;
  src[3] = c.center[1] + 0.0f;
  const float d0 = src[0] - src[2], d1 = src[1] - src[3];
  src[4] = src[2] + -d1;
  src[5] = src[3] + d0;
  // dst[1] is a float64 sum (numpy's Python floats) stored as float32.
  dst[0] = (float)in_w * 0.5f;
  dst[1] = (float)in_h * 0.5f;
  dst[2] = (float)((double)in_w * 0.5 + (double)in_w * -0.5);
  dst[3] = (float)((double)in_h * 0.5 + 0.0);
  const float e0 = dst[0] - dst[2], e1 = dst[1] - dst[3];
  dst[4] = dst[2] + -e1;
  dst[5] = dst[3] + e0;
  // getAffineTransform: rows (x, y, 1, 0, 0, 0) and (0, 0, 0, x, y, 1).
  double a[36] = {}, b[6];
  for (int i = 0; i < 3; ++i) {
    const int j = i * 12, k = i * 12 + 6;
    a[j] = a[k + 3] = src[2 * i];
    a[j + 1] = a[k + 4] = src[2 * i + 1];
    a[j + 2] = a[k + 5] = 1.0;
    b[2 * i] = dst[2 * i];
    b[2 * i + 1] = dst[2 * i + 1];
  }
  lu_solve_(a, 6, b);
  for (int i = 0; i < 6; ++i) { c.warp[i] = (float)b[i]; }
  // The double matrix kept for the warp's inversion, as OpenCV inverts
  // the double M getAffineTransform returned.
  for (int i = 0; i < 6; ++i) { c.warp_d[i] = b[i]; }
  c.has_warp_d = true;
  return c;
}

void
inverse_warp(const Crop& crop, float m[6])
{
  // invertAffineTransform, in double.
  double M[6];
  for (int i = 0; i < 6; ++i) {
    M[i] = crop.has_warp_d ? crop.warp_d[i] : (double)crop.warp[i];
  }
  double D = M[0] * M[4] - M[1] * M[3];
  D = D != 0.0 ? 1.0 / D : 0.0;
  const double A11 = M[4] * D, A22 = M[0] * D;
  M[0] = A11;
  M[1] *= -D;
  M[3] *= -D;
  M[4] = A22;
  const double b1 = -M[0] * M[2] - M[1] * M[5];
  const double b2 = -M[3] * M[2] - M[4] * M[5];
  M[2] = b1;
  M[5] = b2;
  // warpAffineLinearInvoker: the matrix in float.
  for (int i = 0; i < 6; ++i) { m[i] = (float)M[i]; }
}

void
warp_linear_u8(const std::uint8_t* src, int w, int h, int channels,
               std::size_t row, std::size_t planes, const Crop& crop,
               std::uint8_t* dst, int threads)
{
  float m[6];
  inverse_warp(crop, m);
  const int ow = crop.in_w, oh = crop.in_h;
  const std::size_t oplane = (std::size_t)ow * (std::size_t)oh;
  parallel(oh, threads, 16, [&](int, int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const float fy = (float)y;
      // `y * M[1] + M[2]` in OpenCV's source, contracted to a fused
      // multiply-add by the compiler that built the reference's wheel:
      // the unfused form put 19 of 2.36 M bytes one level off.
      const float mx = std::fma(fy, m[1], m[2]);
      const float my = std::fma(fy, m[4], m[5]);
      for (int x = 0; x < ow; ++x) {
        const float fx = (float)x;
        float sxf = std::fma(m[0], fx, mx);
        float syf = std::fma(m[3], fx, my);
        const int ix = (int)std::floor(sxf);
        const int iy = (int)std::floor(syf);
        const float alpha = sxf - (float)ix;
        const float beta = syf - (float)iy;
        const bool x0 = (unsigned)ix < (unsigned)w;
        const bool x1 = (unsigned)(ix + 1) < (unsigned)w;
        const bool y0in = (unsigned)iy < (unsigned)h;
        const bool y1in = (unsigned)(iy + 1) < (unsigned)h;
        for (int c = 0; c < channels; ++c) {
          const std::uint8_t* p = src + (std::size_t)c * planes;
          auto at = [&](bool okx, bool oky, int xx, int yy) -> float {
            return okx && oky
                       ? (float)p[(std::size_t)yy * row + (std::size_t)xx]
                       : 0.0f;
          };
          float f00 = at(x0, y0in, ix, iy);
          float f01 = at(x1, y0in, ix + 1, iy);
          float f10 = at(x0, y1in, ix, iy + 1);
          float f11 = at(x1, y1in, ix + 1, iy + 1);
          f00 = std::fma(alpha, f01 - f00, f00);
          f10 = std::fma(alpha, f11 - f10, f10);
          f00 = std::fma(beta, f10 - f00, f00);
          long v = std::lrintf(f00);
          v = std::min(255L, std::max(0L, v));
          dst[(std::size_t)c * oplane + (std::size_t)y * ow + x] =
              (std::uint8_t)v;
        }
      }
    }
  });
}

// ---- the decode ---------------------------------------------------------

namespace {

constexpr int kBlur = 11;
constexpr int kBorder = (kBlur - 1) / 2;

}  // namespace

std::size_t
decode_udp_bytes(int k, int hh, int hw, int threads)
{
  const int nt = std::max(1, std::min(threads_for(threads), k));
  const std::size_t pad =
      (std::size_t)(hh + 2 * kBorder) * (std::size_t)(hw + 2 * kBorder);
  return (std::size_t)nt * pad * 2 * sizeof(float) +
         (std::size_t)k * (sizeof(Keypoint) + 3 * sizeof(float));
}

std::vector<Keypoint>
decode_udp(float* heat, int K, int H, int W, const Crop& crop, int threads)
{
  const std::size_t plane = (std::size_t)H * (std::size_t)W;
  std::vector<float> lx(K), ly(K), val(K);
  // get_heatmap_maximum: the first maximum, -1 where it is <= 0.
  for (int k = 0; k < K; ++k) {
    const float* h = heat + (std::size_t)k * plane;
    std::size_t best = 0;
    for (std::size_t i = 1; i < plane; ++i) {
      if (h[i] > h[best]) { best = i; }
    }
    val[k] = h[best];
    lx[k] = (float)(best % (std::size_t)W);
    ly[k] = (float)(best / (std::size_t)W);
    if (!(val[k] > 0.0f)) {
      lx[k] = -1.0f;
      ly[k] = -1.0f;
    }
  }
  // gaussian_blur: each map zero-padded by the kernel's reach, blurred
  // (cv2.GaussianBlur, sigma from the size: 2.0, BORDER_REFLECT_101 at
  // the padded edges), cut back, rescaled to its own maximum; then
  // clip(1e-3, 50) and log.
  const std::vector<float> kern = snapback::gaussian_kernel(kBlur, 0.0);
  const int PH = H + 2 * kBorder, PW = W + 2 * kBorder;
  const std::size_t pplane = (std::size_t)PH * (std::size_t)PW;
  const int nt = std::max(1, std::min(threads_for(threads), K));
  std::vector<std::vector<float>> bufs(nt);
  parallel(K, nt, 1, [&](int t, int k0, int k1) {
    std::vector<float>& b = bufs[t];
    b.assign(pplane * 2, 0.0f);
    float* pad = b.data();
    float* tmp = pad + pplane;
    for (int k = k0; k < k1; ++k) {
      float* h = heat + (std::size_t)k * plane;
      float origin_max = h[0];
      for (std::size_t i = 1; i < plane; ++i) {
        origin_max = std::max(origin_max, h[i]);
      }
      std::fill(pad, pad + pplane, 0.0f);
      for (int y = 0; y < H; ++y) {
        std::copy(h + (std::size_t)y * W, h + (std::size_t)(y + 1) * W,
                  pad + (std::size_t)(y + kBorder) * PW + kBorder);
      }
      snapback::gaussian_blur(pad, tmp, pad, PW, PH, kern, 1);
      for (int y = 0; y < H; ++y) {
        std::copy(pad + (std::size_t)(y + kBorder) * PW + kBorder,
                  pad + (std::size_t)(y + kBorder) * PW + kBorder + W,
                  h + (std::size_t)y * W);
      }
      float mx = h[0];
      for (std::size_t i = 1; i < plane; ++i) { mx = std::max(mx, h[i]); }
      const float f = origin_max / mx;
      for (std::size_t i = 0; i < plane; ++i) {
        float v = h[i] * f;
        v = std::min(50.0f, std::max(1e-3f, v));
        h[i] = std::log(v);
      }
    }
    std::vector<float>().swap(b);
  });
  // refine_keypoints_dark_udp: the derivatives off the edge-padded maps,
  // addressed as numpy does -- one flat index over every padded map, a
  // negative one counted from the end -- then one Newton step, the
  // Hessian in float64.
  const long long PW2 = W + 2, PH2 = H + 2;
  const long long total = (long long)K * PW2 * PH2;
  auto at = [&](long long g) -> float {
    if (g < 0) { g += total; }
    const long long kk = g / (PW2 * PH2);
    const long long r = g % (PW2 * PH2);
    const int py = (int)(r / PW2) - 1, px = (int)(r % PW2) - 1;
    const int yy = std::min(H - 1, std::max(0, py));
    const int xx = std::min(W - 1, std::max(0, px));
    return heat[(std::size_t)kk * plane + (std::size_t)yy * W + xx];
  };
  std::vector<Keypoint> out(K);
  const double iw = crop.in_w, ih = crop.in_h;
  for (int k = 0; k < K; ++k) {
    const long long index = (long long)(lx[k] + 1.0f) +
                            (long long)(ly[k] + 1.0f) * PW2 +
                            PW2 * PH2 * (long long)k;
    const float i_ = at(index);
    const float ix1 = at(index + 1);
    const float iy1 = at(index + W + 2);
    const float ix1y1 = at(index + W + 3);
    const float ix1_y1_ = at(index - W - 3);
    const float ix1_ = at(index - 1);
    const float iy1_ = at(index - 2 - W);
    const float dx = 0.5f * (ix1 - ix1_);
    const float dy = 0.5f * (iy1 - iy1_);
    const float dxx = ix1 - 2.0f * i_ + ix1_;
    const float dyy = iy1 - 2.0f * i_ + iy1_;
    const float dxy =
        0.5f * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_);
    const double eps = (double)std::numeric_limits<float>::epsilon();
    // np.linalg.inv: LAPACK's LU with partial pivoting on [[a, b], [c,
    // d]], solved against the identity.
    const double a = (double)dxx + eps, b = dxy, c = dxy,
                 d = (double)dyy + eps;
    double inv[4];
    if (std::fabs(c) > std::fabs(a)) {
      const double l = a / c;
      const double u22 = b - l * d;
      // rows swapped: [[c, d], [a, b]] = L U, L = [[1, 0], [l, 1]],
      // U = [[c, d], [0, u22]]; columns of the inverse solve A x = e_j.
      for (int j = 0; j < 2; ++j) {
        const double e0 = j == 0 ? 1.0 : 0.0, e1 = j == 0 ? 0.0 : 1.0;
        const double z0 = e1, z1 = e0 - l * z0;
        const double x1v = z1 / u22;
        const double x0v = (z0 - d * x1v) / c;
        inv[0 + j] = x0v;
        inv[2 + j] = x1v;
      }
    } else {
      const double l = c / a;
      const double u22 = d - l * b;
      for (int j = 0; j < 2; ++j) {
        const double e0 = j == 0 ? 1.0 : 0.0, e1 = j == 0 ? 0.0 : 1.0;
        const double z0 = e0, z1 = e1 - l * z0;
        const double x1v = z1 / u22;
        const double x0v = (z0 - b * x1v) / a;
        inv[0 + j] = x0v;
        inv[2 + j] = x1v;
      }
    }
    const double ddx = inv[0] * (double)dx + inv[1] * (double)dy;
    const double ddy = inv[2] * (double)dx + inv[3] * (double)dy;
    const float kx = (float)((double)lx[k] - ddx);
    const float ky = (float)((double)ly[k] - ddy);
    double px = (double)kx / (double)(W - 1) * iw;
    double py = (double)ky / (double)(H - 1) * ih;
    const double s0 = crop.scale[0], s1 = crop.scale[1];
    px = px / iw * s0 + (double)crop.center[0] - 0.5 * s0;
    py = py / ih * s1 + (double)crop.center[1] - 0.5 * s1;
    out[k] = Keypoint{(float)px, (float)py, val[k]};
  }
  return out;
}

}  // namespace vpipe::pose
