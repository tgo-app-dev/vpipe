// magi2_g32_nax.metal -- MAGI-2-preview's F32 GEMMS (the hyper-
// connections' phi, the router's gate) on the M5's matrix cores: the twin
// of magi2.metal's magi2_gemm32_a16 for those calls. Its own library
// (magi2_g32_nax_bf16): every model on matrix cores runs it, a pack's
// too, and none of them pays for the expert kernels beside it.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

#if defined(__HAVE_TENSOR__)

#include "mlx/backend/metal/kernels/steel/attn/nax.h"

using mlx::steel::BaseNAXFrag;

// THE F32 GEMMS (the hyper-connections' phi, the router's gate) on the
// matrix cores: C[m, n] = sum_k A[m, k] B[n, k], A in the element type,
// B f32 -- each of its values split as it is read into three bf16 parts
// (hi = bf16(b), mid = bf16(b - hi), lo = bf16(b - hi - mid)), every
// bf16 x bf16 product exact in the f32 accumulator: as accurate as the
// f32 GEMM (magi2_gemm32_a16), not its bits. No bias, no row scale.
// 4 simdgroups, each 32 rows x 32 columns (a B fragment for both of its
// row fragments); K a multiple of 16.
//   0:A 1:B 2:C 3:M 4:N 5:K 6:lda 7:ldb 8:ldc 9:az 10:bz 11:cz
//   (offsets in elements, per z)
//   grid (ceil(N / 32) * 128, ceil(M / 128), Z), threadgroup (128, 1, 1)
kernel void magi2_gemm32_nax3(
    const device elt*   A   [[buffer(0)]],
    const device float* B   [[buffer(1)]],
    device float*       C   [[buffer(2)]],
    constant int&       M   [[buffer(3)]],
    constant int&       N   [[buffer(4)]],
    constant int&       K   [[buffer(5)]],
    constant int&       lda [[buffer(6)]],
    constant int&       ldb [[buffer(7)]],
    constant int&       ldc [[buffer(8)]],
    constant long&      az  [[buffer(9)]],
    constant long&      bz  [[buffer(10)]],
    constant long&      cz  [[buffer(11)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
  using Frag = BaseNAXFrag;
  using fe = Frag::dtype_frag_t<elt>;
  using ff = Frag::dtype_frag_t<float>;
  const int n0 = (int)tg.x * 32;
  const int m0 = (int)tg.y * 128 + 32 * (int)sgid;
  if (m0 >= M) { return; }
  A += (long)tg.z * az;
  B += (long)tg.z * bz;
  C += (long)tg.z * cz;
  const short2 sc = Frag::get_coord();     // (fn, fm)
  // This thread's four rows of A (fm, fm + 8, + 16, + 24) and the B rows
  // (n) of its eight columns.
  int ar[4];
  bool ain[4];
  const device elt* ap[4];
  STEEL_PRAGMA_UNROLL
  for (short q = 0; q < 4; ++q) {
    ar[q] = m0 + sc.y + 8 * q;
    ain[q] = ar[q] < M;
    ap[q] = A + (long)min(ar[q], M - 1) * lda + sc.x;
  }
  bool bin[8];
  const device float* bp[8];
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < 8; ++j) {
    const int n = n0 + sc.x + (j & 3) + 16 * (j >> 2);
    bin[j] = n < N;
    bp[j] = B + (long)min(n, N - 1) * ldb + sc.y;
  }
  ff c[2][2];
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < 2; ++r) {
    c[r][0] = ff(0.0f);
    c[r][1] = ff(0.0f);
  }
  STEEL_PRAGMA_NO_UNROLL
  for (int k = 0; k < K; k += 16) {
    fe a[2];
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; ++r) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; ++i) {
        const short q = 2 * r + i;
        const vec<elt, 4> v = ain[q]
                                  ? *(const device vec<elt, 4>*)(ap[q] + k)
                                  : vec<elt, 4>(0);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 4; ++e) { a[r][4 * i + e] = v[e]; }
      }
    }
    // B as a K x 32 tile: element (i, e) of column fragment f at row
    // k + fm + 8 i, column n0 + fn + e + 16 f.
    fe bh[2], bm[2], bl[2];
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; ++f) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; ++i) {
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 4; ++e) {
          const short j = 4 * f + e;
          const float v = bin[j] ? bp[j][k + 8 * i] : 0.0f;
          const elt h = (elt)v;
          const float r1 = v - (float)h;
          const elt m = (elt)r1;
          bh[f][4 * i + e] = h;
          bm[f][4 * i + e] = m;
          bl[f][4 * i + e] = (elt)(r1 - (float)m);
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; ++r) {
      Frag::template mma<float, elt, elt>(c[r][0], c[r][1], a[r],
                                          metal::false_type{}, bh[0], bh[1],
                                          metal::false_type{});
      Frag::template mma<float, elt, elt>(c[r][0], c[r][1], a[r],
                                          metal::false_type{}, bm[0], bm[1],
                                          metal::false_type{});
      Frag::template mma<float, elt, elt>(c[r][0], c[r][1], a[r],
                                          metal::false_type{}, bl[0], bl[1],
                                          metal::false_type{});
    }
  }
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < 2; ++r) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; ++i) {
      const short q = 2 * r + i;
      if (!ain[q]) { continue; }
      device float* o = C + (long)ar[q] * ldc;
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < 4; ++e) {
        const int n = n0 + sc.x + e;
        if (n < N) { o[n] = c[r][0][4 * i + e]; }
        if (n + 16 < N) { o[n + 16] = c[r][1][4 * i + e]; }
      }
    }
  }
}

#else

// Tensor ops unavailable for this target: a stub so the metallib builds.
// The loader binds it only on a GPU with matrix cores.
kernel void magi2_gemm32_nax3(device float* C [[buffer(2)]],
                              uint tid [[thread_position_in_grid]])
{
  (void)C;
  (void)tid;
}

#endif
