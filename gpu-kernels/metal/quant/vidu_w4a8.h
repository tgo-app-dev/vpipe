// Vidu-S3 Pro's W4A8 / W8A8 GEMMs: what the simdgroup kernels
// (vidu_w4a8.metal) and their matrix-core twins (vidu_w4a8_nax.metal)
// share -- the parameter blocks, the epilogue's GELU and the fold of a
// segment's int32 sum -- so the two compute the same values from the same
// expressions. See vidu_w4a8.metal for the format.

#pragma once

#include <metal_stdlib>

// ---- the W4A8 GEMM -----------------------------------------------------
//
// y[m, n] = sum over segments s of (float(sum_k q[m, s, k] w_s[n, k]) *
// rs[m, s]) * cs_s[n]. Weight row n of segment s for expert e lives at
//   s * w_s + (n / nr) * w_r + e * w_e + (n % nr) * (ks / 2)  bytes,
// its scales at the same arithmetic over g_* (row ks / 16 bytes) and its
// channel scale at s * c_s + (n / nr) * c_r + e * c_e + n % nr floats.
// Grouped: threadgroup row-tile t is expert tile2e[t] (bm rows each, the
// sorted pairs' MAXM = BM), skipped when negative; pad rows carry scale 0.
struct ViduGemmParams {
  int  m;
  int  n;
  int  ks;     // padded K a segment
  int  nseg;
  int  nr;     // weight rows a rank block
  long ldy;    // output row stride, elements
  long w_s, w_r, w_e;   // bytes
  long g_s, g_r, g_e;   // bytes
  long c_s, c_r, c_e;   // floats
  int  grouped;
  int  epi;    // 0 store, 1 gelu (erf) after the rounding
};

// Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7): Metal has no erf.
inline float vidu_erf_(float x) {
  const float s = x < 0.0f ? -1.0f : 1.0f;
  const float a = metal::fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * a);
  const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t)
                            + 1.421413741f) * t - 0.284496736f) * t
                          + 0.254829592f) * t * metal::exp(-a * a);
  return s * y;
}

// A segment's int32 sum folded into the f32 total: (acc * row scale) *
// channel scale, then added -- each product and the add rounded on its
// own, in that order (the build is fast-math: unpinned, the compiler may
// fuse the add or regroup the products, and the two kernels could differ).
inline float vidu_fold_(float sum, int acc, float r, float c) {
#pragma clang fp contract(off) reassociate(off)
  return sum + ((float)acc * r) * c;
}

// The stored value: rounded once to the element type, the GELU after it.
template <typename T>
inline T vidu_epi_(float v, int epi) {
  T o = (T)v;
  if (epi == 1) {
    const float a = (float)o;
    o = (T)(0.5f * a * (1.0f + vidu_erf_(a * 0.7071067811865476f)));
  }
  return o;
}

// ---- the refiner's groupwise W8A8 GEMM -------------------------------
//
//   0:q char [m, k] 1:qs f32 [m, k / g] 2:w char [n, k] 3:ws f32
//   [n, k / g] 4:y 5:params
struct ViduI8GemmParams {
  int  m;
  int  n;
  int  k;      // a multiple of g
  int  g;      // a multiple of 64
  long ldy;
};
