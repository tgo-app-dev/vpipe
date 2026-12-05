// dense_rows.h -- the dense (16-bit) GEMV rows the plain GEMVs, the
// unquantized experts' pair gathers (dense_gemm.metal) and Qwen4's fused
// decode launches (dense_decode.metal) share, so a row is one routine's
// arithmetic whichever library runs it. Needs VPIPE_ELT.

#ifndef VPIPE_GEMM_DENSE_ROWS_H
#define VPIPE_GEMM_DENSE_ROWS_H

#ifndef DG_SIMD_SIZE
#define DG_SIMD_SIZE 32
#endif

template <typename T, int RPS, int VPT, int NSG>
METAL_FUNC void dense_gemv_t_impl(
    const device T*     x,
    const device T*     W,
    device T*           y,
    const constant int& K,
    const constant int& N,
    uint3 tid,
    uint  simd_gid,
    uint  simd_lid) {
  typedef float U;
  constexpr int block_size = VPT * DG_SIMD_SIZE;
  thread U x_thread[VPT];
  U result[RPS] = {0};

  const int out_row = tid.y * (NSG * RPS) + simd_gid * RPS;
  W += (int64_t)out_row * K + simd_lid * VPT;
  x += simd_lid * VPT;
  y += out_row;

  for (int k = 0; k < K; k += block_size) {
    const int v = K - (k + (int)simd_lid * VPT);   // valid els this lane
    if (v >= VPT) {
#pragma clang loop unroll(full)
      for (int i = 0; i < VPT; i++) { x_thread[i] = (U)x[i]; }
      for (int row = 0; row < RPS; row++) {
        const device T* wl = W + (int64_t)row * K;
        U acc = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < VPT; i++) { acc += x_thread[i] * (U)wl[i]; }
        result[row] += acc;
      }
    } else if (v > 0) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = (i < v) ? (U)x[i] : (U)0;
      }
      for (int row = 0; row < RPS; row++) {
        const device T* wl = W + (int64_t)row * K;
        U acc = 0;
        for (int i = 0; i < v; i++) { acc += x_thread[i] * (U)wl[i]; }
        result[row] += acc;
      }
    }
    W += block_size;
    x += block_size;
  }
  for (int row = 0; row < RPS; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && (out_row + row) < N) { y[row] = (T)r; }
  }
}

// A pair's rows of the split gate|up (gate rows [0, I), up rows [I, 2I))
// for threadgroup row block `ty`: features f0, f0 + 1 of y_row (silu(gate)
// * up), VPT values a lane: 8 in the pair gather (dense_gemm.metal), 32
// in the decode's fused launch (dense_moe_up_fused: a 1024-wide step; the
// M5 Ultra's decode GEMVs ran 1.2-2.7x the 8-value form at Qwen4's
// widths).
template <int VPT>
METAL_FUNC void dense_swiglu_split_rows_(
    const device VPIPE_ELT* we, const device VPIPE_ELT* xr,
    device VPIPE_ELT* y_row, int K, int N, int ty, uint simd_gid,
    uint simd_lid)
{
  constexpr int NSG = 2, RPS = 4;
  constexpr int block_size = VPT * DG_SIMD_SIZE;
  typedef float U;
  const int I = N / 2;
  // interleaved rows (g0, u0, g1, u1) of features f0, f0 + 1
  const int out_row = ty * (NSG * RPS) + (int)simd_gid * RPS;
  const int f0 = out_row >> 1;
  const device VPIPE_ELT* wr[RPS] = {
      we + (int64_t)f0 * K, we + (int64_t)(I + f0) * K,
      we + (int64_t)(f0 + 1) * K, we + (int64_t)(I + f0 + 1) * K};
  const int lo = (int)simd_lid * VPT;
  const device VPIPE_ELT* xl = xr + lo;
  thread U x_thread[VPT];
  U result[RPS] = {0};
  for (int k = 0; k < K; k += block_size) {
    const int v = K - (k + lo);
    if (v >= VPT) {
#pragma clang loop unroll(full)
      for (int i = 0; i < VPT; i++) { x_thread[i] = (U)xl[i]; }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* r = wr[row] + k + lo;
        U acc = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < VPT; i++) { acc += x_thread[i] * (U)r[i]; }
        result[row] += acc;
      }
    } else if (v > 0) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = (i < v) ? (U)xl[i] : (U)0;
      }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* r = wr[row] + k + lo;
        U acc = 0;
        for (int i = 0; i < v; i++) { acc += x_thread[i] * (U)r[i]; }
        result[row] += acc;
      }
    }
    xl += block_size;
  }
  for (int row = 0; row < RPS; row++) { result[row] = simd_sum(result[row]); }
  if (simd_lid == 0) {
    device VPIPE_ELT* yo = y_row + f0;
    const U g0 = result[0], u0 = result[1], g1 = result[2], u1 = result[3];
    yo[0] = (VPIPE_ELT)((g0 / (1.0f + metal::exp(-g0))) * u0);
    yo[1] = (VPIPE_ELT)((g1 / (1.0f + metal::exp(-g1))) * u1);
  }
}

// The shared expert's rows (gate|up interleaved: row 2g gate g, 2g + 1 up
// g) for row block `ty`, dense_moe_gather_swiglu_f16's arithmetic.
METAL_FUNC void dense_swiglu_il_rows_(
    const device VPIPE_ELT* we, const device VPIPE_ELT* xr,
    device VPIPE_ELT* y_row, int K, int ty, uint simd_gid, uint simd_lid)
{
  constexpr int VPT = 32, NSG = 2, RPS = 4;
  constexpr int block_size = VPT * DG_SIMD_SIZE;
  typedef float U;
  const int out_row = ty * (NSG * RPS) + (int)simd_gid * RPS;
  const device VPIPE_ELT* wl = we + (int64_t)out_row * K + simd_lid * VPT;
  const device VPIPE_ELT* xl = xr + simd_lid * VPT;
  thread U x_thread[VPT];
  U result[RPS] = {0};
  for (int k = 0; k < K; k += block_size) {
    const int v = K - (k + (int)simd_lid * VPT);
    if (v >= VPT) {
#pragma clang loop unroll(full)
      for (int i = 0; i < VPT; i++) { x_thread[i] = (U)xl[i]; }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wr = wl + (int64_t)row * K;
        U acc = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < VPT; i++) { acc += x_thread[i] * (U)wr[i]; }
        result[row] += acc;
      }
    } else if (v > 0) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = (i < v) ? (U)xl[i] : (U)0;
      }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wr = wl + (int64_t)row * K;
        U acc = 0;
        for (int i = 0; i < v; i++) { acc += x_thread[i] * (U)wr[i]; }
        result[row] += acc;
      }
    }
    wl += block_size;
    xl += block_size;
  }
  for (int row = 0; row < RPS; row++) { result[row] = simd_sum(result[row]); }
  if (simd_lid == 0) {
    device VPIPE_ELT* yo = y_row + (out_row >> 1);
    const U g0 = result[0], u0 = result[1], g1 = result[2], u1 = result[3];
    yo[0] = (VPIPE_ELT)((g0 / (1.0f + metal::exp(-g0))) * u0);
    yo[1] = (VPIPE_ELT)((g1 / (1.0f + metal::exp(-g1))) * u1);
  }
}

// Four rows from out_row of a dense [N, K] matrix against x (one
// simdgroup's share of dense_gemv_t_impl at RPS 4; 16 values a lane for
// the down projections' K 512: one step, every lane busy), rounded as it
// stores them.
template <int VPT>
METAL_FUNC void dense_rows4_(
    const device VPIPE_ELT* W, const device VPIPE_ELT* x, int K,
    int out_row, uint simd_lid, thread VPIPE_ELT* out)
{
  constexpr int RPS = 4;
  constexpr int block_size = VPT * DG_SIMD_SIZE;
  typedef float U;
  thread U x_thread[VPT];
  U result[RPS] = {0};
  W += (int64_t)out_row * K + simd_lid * VPT;
  x += simd_lid * VPT;
  for (int k = 0; k < K; k += block_size) {
    const int v = K - (k + (int)simd_lid * VPT);
    if (v >= VPT) {
#pragma clang loop unroll(full)
      for (int i = 0; i < VPT; i++) { x_thread[i] = (U)x[i]; }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wl = W + (int64_t)row * K;
        U acc = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < VPT; i++) { acc += x_thread[i] * (U)wl[i]; }
        result[row] += acc;
      }
    } else if (v > 0) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = (i < v) ? (U)x[i] : (U)0;
      }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wl = W + (int64_t)row * K;
        U acc = 0;
        for (int i = 0; i < v; i++) { acc += x_thread[i] * (U)wl[i]; }
        result[row] += acc;
      }
    }
    W += block_size;
    x += block_size;
  }
  for (int row = 0; row < RPS; row++) {
    out[row] = (VPIPE_ELT)simd_sum(result[row]);
  }
}

#endif  // VPIPE_GEMM_DENSE_ROWS_H
