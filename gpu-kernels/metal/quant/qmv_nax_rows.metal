// qmv_nax_rows.metal -- a decode step's row and a verify's few rows (1-16)
// of a projection on the M5's matrix units: y[rows, N] = x[rows, K] W^T.
//
// The rows are the left operand of a 16 x 32 x 16 matmul2d, padded to 16
// with zeros, so one row and sixteen cost the SAME matrix work -- what a
// verify's extra rows cost on the ALU GEMVs (a row's FMAs, ~1.4 ms a row
// at eight) mostly goes away. A row's sums do not depend on the other
// rows (the matrix unit computes each output on its own; the K order, the
// split and the epilogue are fixed by the shape alone), so a verify row is
// still a decode row when the decode runs this kernel too.
//
// The weight is the right operand, read transposed ([N, K] row-major):
// a thread's fragment holds rows n (fm, fm + 8) at four K columns. K is
// PERMUTED inside each step (one quantization group): a thread reads its
// G/4 consecutive K values of a row as one load and the steps' fragment
// columns take them in the order the codes unpack (pairs of nibbles or
// bytes into two halves at once); x is read in the same order, so each
// product pairs the same k. Codes go in as exact halves (1024 + q, the
// 1024 taken off), the group's sums scaled once: s (x . q) + b sum(x),
// f32 -- the one-row qmv's arithmetic. A dense weight goes in as stored.
//
// Buffers: 0 w (uint32 codes, or the dense elt weight), 1 scales,
// 2 biases (unread when dense), 3 x [rows, K] elt, 4 y [rows, N] elt;
// constants 5 K, 6 N, 7 rows (1..16).
// Entry points qmv_nax_<format>_s<SK> (rows 1..8) and _r16 (9..16).
// Dispatch: {32 SK, ceil(N / 32), 1} threads, tg {32 SK, 1, 1}: a
// threadgroup a tile of 32 outputs, its SK simdgroups strided over K's
// steps, their partials added in order. Requires K % G == 0 and
// N % 16 == 0. Built only for the tensor-capable target. (Measured on an
// M5 Ultra: two tiles a simdgroup, and the codes dequantized into the
// operand in place of the group's scaled sums, both no faster.)

#include <metal_stdlib>

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif

#if defined(__HAVE_TENSOR__)

#include "mlx/backend/metal/kernels/steel/attn/nax.h"

namespace {

typedef VPIPE_ELT elt;
using mlx::steel::BaseNAXFrag;
using Frag = BaseNAXFrag;
using ff = Frag::dtype_frag_t<float>;

// Two codes in a word's 16-bit halves -> two exact halves.
inline half2
pair_(uint p)
{
  return as_type<half2>(p | 0x64006400u) - half2(1024.0h);
}

// The fragment columns of step j take the thread's local K indices
// L(j, c): the order its codes unpack in. B bits (4, 8; 16 = dense elt),
// G the group (one step).
template <int B, int G>
inline int
lk_(int j, int c)
{
  if (B == 16) { return 4 * j + c; }
  if (B == 4 && G == 64) {            // w0 / w1 shifted 4j: j, j+4 | 8+j..
    return (c & 2) * 4 + j + (c & 1) * 4;
  }
  if (B == 4 && G == 32) {            // one word: 2j, 2j+4 | 2j+1, 2j+5
    return 2 * j + (c >> 1) + (c & 1) * 4;
  }
  if (B == 8 && G == 64) {            // j = 2a + s: words 2a, 2a+1, byte s
    const int a = j >> 1, s = j & 1;
    return 8 * a + 4 * (c >> 1) + s + (c & 1) * 2;
  }
  // B == 8, G == 32: words 0, 1, byte s = j
  return 4 * (c >> 1) + j + (c & 1) * 2;
}

// One tile of 32 outputs (nb ..) over K, rows 1..8 (R16 false) or 9..16:
// B bits (4 / 8 affine at group G; 16 the dense elt weight).
template <int B, int G, int SK, bool R16>
METAL_FUNC void
rows_impl(const device uint* wq, const device elt* scales,
          const device elt* biases, const device elt* x, device elt* y,
          const int K, const int N, const int rows, const uint tgn,
          const uint sgid, const uint lane, threadgroup float* red)
{
  constexpr bool kDense = B == 16;
  using mt = typename metal::conditional<kDense, elt, half>::type;
  using fm8 = vec<mt, 8>;
  constexpr int KT = G / 4;           // K values a thread a step
  constexpr int NJ = G / 16;          // matmuls a step
  constexpr int NW = kDense ? 1 : G * B / 128;   // code words a row a step
  constexpr int WPS = kDense ? G : G * B / 32;   // words (values) a step
  const short2 sc = Frag::get_coord();
  const int fn = sc.x, fr = sc.y, qd = fn / 4;
  const int nb = (int)tgn * 32;
  const bool v0 = fr < rows, v1 = R16 && fr + 8 < rows;
  const device elt* x0 = x + (uint)((v0 ? fr : 0) * K + KT * qd);
  const device elt* x1 = x + (uint)((v1 ? fr + 8 : 0) * K + KT * qd);
  const int gpr = K / G;
  // This thread's weight rows (h, i) -> nb + 16 h + fr + 8 i as 32-bit
  // offsets (the host keeps N K under 2^31): the row's first word (or
  // value) of this thread's K columns. 64-bit index arithmetic a row a
  // step had cost 2.6x.
  uint woff[2][2];
  STEEL_PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      const uint r = (uint)min(nb + 16 * h + fr + 8 * i, N - 1);
      woff[h][i] = kDense ? r * (uint)K + (uint)(KT * qd)
                          : r * (uint)(K * B / 32) + (uint)(KT * qd * B / 32);
    }
  }
  // ...and the scales' rows of the outputs this thread holds (columns
  // nb + 16 h + fn + c)
  uint eoff[2];
  STEEL_PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    eoff[h] = (uint)min(nb + 16 * h + fn, N - 4) * (uint)gpr;
  }
  ff acc[2] = {ff(0.0f), ff(0.0f)};
  const int nsteps = K / G;
  for (int st = (int)sgid; st < nsteps; st += SK) {
    const int kof = st * G;
    // x: this thread's KT values of its rows, as the matmul's type, and
    // (affine) their sum over the group: the four lanes of a row
    mt xa[KT], xb[KT];
    float xs0 = 0.0f, xs1 = 0.0f;
    STEEL_PRAGMA_UNROLL
    for (int u = 0; u < KT; u += 8) {
      const vec<elt, 8> a = v0 ? *(const device vec<elt, 8>*)(x0 + kof + u)
                               : vec<elt, 8>(0);
      const vec<elt, 8> b = v1 ? *(const device vec<elt, 8>*)(x1 + kof + u)
                               : vec<elt, 8>(0);
      STEEL_PRAGMA_UNROLL
      for (int e = 0; e < 8; ++e) {
        xa[u + e] = (mt)a[e];
        xb[u + e] = (mt)b[e];
        if (!kDense) {
          xs0 += (float)xa[u + e];
          if (R16) { xs1 += (float)xb[u + e]; }
        }
      }
    }
    if (!kDense) {
      // (lane bits 0 and 3 tell a row's four lanes apart)
      xs0 += simd_shuffle_xor(xs0, 1);
      xs0 += simd_shuffle_xor(xs0, 8);
      if (R16) {
        xs1 += simd_shuffle_xor(xs1, 1);
        xs1 += simd_shuffle_xor(xs1, 8);
      }
    }
    ff cg[2] = {ff(0.0f), ff(0.0f)};
    // the weight rows' codes (or values) for this step
    uint wv[2][2][NW];
    vec<elt, 8> dv[2][2][kDense ? KT / 8 : 1];
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 2; ++i) {
        const uint wo = woff[h][i] + (uint)(st * WPS);
        if constexpr (kDense) {
          const device elt* p = (const device elt*)wq + wo;
          STEEL_PRAGMA_UNROLL
          for (int u = 0; u < KT / 8; ++u) {
            dv[h][i][u] = *(const device vec<elt, 8>*)(p + 8 * u);
          }
        } else {
          const device uint* p = wq + wo;
          if constexpr (NW == 4) {
            const uint4 v = *(const device uint4*)p;
            wv[h][i][0] = v.x; wv[h][i][1] = v.y;
            wv[h][i][2] = v.z; wv[h][i][3] = v.w;
          } else if constexpr (NW == 2) {
            const uint2 v = *(const device uint2*)p;
            wv[h][i][0] = v.x; wv[h][i][1] = v.y;
          } else {
            wv[h][i][0] = p[0];
          }
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < NJ; ++j) {
      fm8 a;
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) {
        a[c] = xa[lk_<B, G>(j, c)];
        a[4 + c] = xb[lk_<B, G>(j, c)];
      }
      fm8 bf[2];
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < 2; ++i) {
          if constexpr (kDense) {
            STEEL_PRAGMA_UNROLL
            for (int c = 0; c < 4; ++c) {
              const int l = lk_<B, G>(j, c);
              bf[h][4 * i + c] = (mt)dv[h][i][l / 8][l % 8];
            }
          } else {
            uint p0, p1;
            if (B == 4 && G == 64) {
              p0 = (wv[h][i][0] >> (4 * j)) & 0x000F000Fu;
              p1 = (wv[h][i][NW > 1 ? 1 : 0] >> (4 * j)) & 0x000F000Fu;
            } else if (B == 4) {
              p0 = (wv[h][i][0] >> (8 * j)) & 0x000F000Fu;
              p1 = (wv[h][i][0] >> (8 * j + 4)) & 0x000F000Fu;
            } else if (G == 64) {
              const int aw = 2 * (j >> 1), s = j & 1;
              p0 = (wv[h][i][aw] >> (8 * s)) & 0x00FF00FFu;
              p1 = (wv[h][i][NW > 1 ? aw + 1 : 0] >> (8 * s)) &
                   0x00FF00FFu;
            } else {
              p0 = (wv[h][i][0] >> (8 * j)) & 0x00FF00FFu;
              p1 = (wv[h][i][NW > 1 ? 1 : 0] >> (8 * j)) & 0x00FF00FFu;
            }
            const half2 e0 = pair_(p0), e1 = pair_(p1);
            bf[h][4 * i + 0] = e0.x;
            bf[h][4 * i + 1] = e0.y;
            bf[h][4 * i + 2] = e1.x;
            bf[h][4 * i + 3] = e1.y;
          }
        }
      }
      if constexpr (kDense) {
        Frag::template mma<float, mt, mt>(acc[0], acc[1], a,
                                          metal::false_type{}, bf[0], bf[1],
                                          metal::true_type{});
      } else {
        Frag::template mma<float, mt, mt>(cg[0], cg[1], a,
                                          metal::false_type{}, bf[0], bf[1],
                                          metal::true_type{});
      }
    }
    if (!kDense) {
      // s (x . q) + b sum(x), this step's group
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          const uint gi = eoff[h] + (uint)(c * gpr + st);
          const float sv = (float)scales[gi], bv = (float)biases[gi];
          acc[h][c] = fma(sv, cg[h][c], fma(bv, xs0, acc[h][c]));
          if (R16) {
            acc[h][4 + c] =
                fma(sv, cg[h][4 + c], fma(bv, xs1, acc[h][4 + c]));
          }
        }
      }
    }
  }
  // the simdgroups' partials, added in order
  if (SK > 1) {
    if (sgid > 0) {
      threadgroup float* r = red + (sgid - 1) * (16 * 32);
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < 8; ++e) {
          r[(h * 8 + e) * 32 + lane] = acc[h][e];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid > 0) { return; }
    for (int s = 1; s < SK; ++s) {
      const threadgroup float* r = red + (s - 1) * (16 * 32);
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < 8; ++e) {
          acc[h][e] += r[(h * 8 + e) * 32 + lane];
        }
      }
    }
  }
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 2; ++i) {
    const int m = fr + 8 * i;
    if (m >= rows) { continue; }
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int n0 = nb + 16 * h + fn;
      if (n0 >= N) { continue; }
      vec<elt, 4> o;
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) { o[c] = (elt)acc[h][4 * i + c]; }
      *(device vec<elt, 4>*)(y + (long)m * N + n0) = o;
    }
  }
}

}  // namespace

#define QMV_NAX_ROWS(NAME, B, G, SK, R16)                                    \
  kernel void NAME(const device uint* w [[buffer(0)]],                       \
                   const device elt* scales [[buffer(1)]],                   \
                   const device elt* biases [[buffer(2)]],                   \
                   const device elt* x [[buffer(3)]],                        \
                   device elt* y [[buffer(4)]],                              \
                   constant int& K [[buffer(5)]],                            \
                   constant int& N [[buffer(6)]],                            \
                   constant int& rows [[buffer(7)]],                         \
                   uint3 tgid [[threadgroup_position_in_grid]],              \
                   uint sgid [[simdgroup_index_in_threadgroup]],             \
                   uint lane [[thread_index_in_simdgroup]])                  \
  {                                                                          \
    threadgroup float red[SK > 1 ? (SK - 1) * 16 * 32 : 1];                  \
    rows_impl<B, G, SK, R16>(w, scales, biases, x, y, K, N, rows, tgid.y,    \
                             sgid, lane, red);                               \
  }

#define QMV_NAX_ROWS_SET(FMT, B, G)                                          \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s1, B, G, 1, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s2, B, G, 2, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s4, B, G, 4, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s8, B, G, 8, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s1_r16, B, G, 1, true)                        \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s2_r16, B, G, 2, true)                        \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s4_r16, B, G, 4, true)                        \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s8_r16, B, G, 8, true)

QMV_NAX_ROWS_SET(w4g64, 4, 64)
QMV_NAX_ROWS_SET(w8g64, 8, 64)
QMV_NAX_ROWS_SET(w8g32, 8, 32)
QMV_NAX_ROWS_SET(dense, 16, 64)
// ...a dense row 32 values a thread a step (128 of K): inside a decode's
// long command buffers 16-byte loads ran 30% slower (the 8-wide GEMVs'
// trap); profiled a section at a time the two are the same
QMV_NAX_ROWS_SET(dense128, 16, 128)

#endif  // __HAVE_TENSOR__
