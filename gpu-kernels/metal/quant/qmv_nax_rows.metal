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
// constants 5 K, 6 N, 7 rows (1..32).
// Entry points qmv_nax_<format>_s<SK> (rows 1..8), _r16 (9..16) and
// _r32 (17..32: two fragments over the same weight loads).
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
// Q4U: the weight is Muse Glimmer's q4u (ops/muse_glimmer.metal: a row
// record [codes K/2 | uchar2 (scale, min) a group of 32 | half2 (d,
// dmin) a 256 | pad to 16 bytes]; the codes are w4g32's), the group's
// scale d sc and bias -dmin m formed in f32 from the record; scales /
// biases unread. OT the output type: elt, or float with y = scale * sum
// tanh-capped at cap > 0 (a head's logits).
template <int B, int G, int SK, bool R16, bool Q4U = false,
          typename OT = elt>
METAL_FUNC void
rows_impl(const device uint* wq, const device elt* scales,
          const device elt* biases, const device elt* x, device OT* y,
          const int K, const int N, const int rows, const uint tgn,
          const uint sgid, const uint lane, threadgroup float* red,
          const float oscale = 1.0f, const float ocap = 0.0f)
{
  static_assert(!Q4U || (B == 4 && G == 32), "q4u is w4g32's codes");
  // a q4u row record's words, and where its scales and d's start (bytes)
  const uint rec = (uint)((K / 2 + K / 16 + K / 64 + 15) / 16 * 16);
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
                   : Q4U  ? r * (rec / 4) + (uint)(KT * qd * B / 32)
                          : r * (uint)(K * B / 32) + (uint)(KT * qd * B / 32);
    }
  }
  // ...and the scales' rows of the outputs this thread holds (columns
  // nb + 16 h + fn + c)
  uint eoff[2];
  STEEL_PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    eoff[h] = Q4U ? (uint)min(nb + 16 * h + fn, N - 4) * rec
                  : (uint)min(nb + 16 * h + fn, N - 4) * (uint)gpr;
  }
  const device uchar* wb = (const device uchar*)wq;
  ff acc[2] = {ff(0.0f), ff(0.0f)};
  const int nsteps = K / G;
  // q4u: a simdgroup takes QSPB consecutive steps in turn (its rows'
  // QSPB scales and mins one load a row, d / dmin one), else a step.
  // MEASURED on an M5 Ultra (Muse Glimmer's decode step, 16 simdgroups):
  // 1 step 27.8 ms, 2 25.9, 4 27.0, 8 35.2 (a super-block's 8 leave
  // simdgroups idle: K 6656 is 26 of them)
#ifndef QMV_NAX_QSPB
#define QMV_NAX_QSPB 2
#endif
  constexpr int SPB = Q4U ? QMV_NAX_QSPB : 1;
  uint smw[2][4][SPB > 1 ? SPB / 2 : 1];
  half2 dds[2][4];
  for (int st0 = (int)sgid * SPB; st0 < nsteps; st0 += SK * SPB) {
  if constexpr (Q4U) {
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) {
        const device uchar* row = wb + eoff[h] + (uint)c * rec;
        const device uchar* sp = row + K / 2 + st0 * 2;
        if constexpr (SPB == 8) {
          const uint4 q = *(const device uint4*)sp;
          smw[h][c][0] = q.x; smw[h][c][1] = q.y;
          smw[h][c][2] = q.z; smw[h][c][3] = q.w;
        } else if constexpr (SPB == 4) {
          const uint2 q = *(const device uint2*)sp;
          smw[h][c][0] = q.x; smw[h][c][1] = q.y;
        } else if constexpr (SPB == 2) {
          smw[h][c][0] = *(const device uint*)sp;
        }
        dds[h][c] =
            ((const device half2*)(row + K / 2 + K / 16))[st0 / 8];
      }
    }
  }
  STEEL_PRAGMA_UNROLL
  for (int sj = 0; sj < SPB; ++sj) {
    const int st = st0 + sj;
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
          float sv, bv;
          if constexpr (Q4U) {
            const half2 d = SPB > 1 ? dds[h][c]
                : ((const device half2*)(wb + eoff[h] + (uint)c * rec +
                                         K / 2 + K / 16))[st / 8];
            uint g2;
            if constexpr (SPB > 1) {
              g2 = (smw[h][c][sj / 2] >> (16 * (sj & 1))) & 0xFFFFu;
            } else {
              g2 = ((const device ushort*)(wb + eoff[h] + (uint)c * rec +
                                           K / 2))[st];
            }
            sv = float(d.x) * float(g2 & 0xFFu);
            bv = -float(d.y) * float(g2 >> 8);
          } else {
            const uint gi = eoff[h] + (uint)(c * gpr + st);
            sv = (float)scales[gi];
            bv = (float)biases[gi];
          }
          acc[h][c] = fma(sv, cg[h][c], fma(bv, xs0, acc[h][c]));
          if (R16) {
            acc[h][4 + c] =
                fma(sv, cg[h][4 + c], fma(bv, xs1, acc[h][4 + c]));
          }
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
      vec<OT, 4> o;
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) {
        float v = acc[h][4 * i + c];
        if (!is_same<OT, elt>::value) {
          v *= oscale;
          if (ocap > 0.0f) { v = ocap * precise::tanh(v / ocap); }
        }
        o[c] = (OT)v;
      }
      *(device vec<OT, 4>*)(y + (long)m * N + n0) = o;
    }
  }
}

// 17..32 rows: rows_impl's tile with TWO 16-row fragments (rows 0..15,
// 16..31) over the same weight loads and operands -- each row's matmul,
// group sums and epilogue the ones rows_impl gives it (a row's sums its
// own: the matrix unit computes each output row on its own), so a row is
// the same alone or among 32. Affine (B 4 / 8) and dense only.
template <int B, int G, int SK>
METAL_FUNC void
rows32_impl(const device uint* wq, const device elt* scales,
            const device elt* biases, const device elt* x, device elt* y,
            const int K, const int N, const int rows, const uint tgn,
            const uint sgid, const uint lane, threadgroup float* red)
{
  constexpr bool kDense = B == 16;
  using mt = typename metal::conditional<kDense, elt, half>::type;
  using fm8 = vec<mt, 8>;
  constexpr int KT = G / 4;
  constexpr int NJ = G / 16;
  constexpr int NW = kDense ? 1 : G * B / 128;
  constexpr int WPS = kDense ? G : G * B / 32;
  const short2 sc = Frag::get_coord();
  const int fn = sc.x, fr = sc.y, qd = fn / 4;
  const int nb = (int)tgn * 32;
  // this thread's rows: fragment F, half i -> 16 F + fr + 8 i
  bool vr[2][2];
  const device elt* xp[2][2];
  STEEL_PRAGMA_UNROLL
  for (int F = 0; F < 2; ++F) {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      const int m = 16 * F + fr + 8 * i;
      vr[F][i] = m < rows;
      xp[F][i] = x + (uint)((vr[F][i] ? m : 0) * K + KT * qd);
    }
  }
  const int gpr = K / G;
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
  uint eoff[2];
  STEEL_PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    eoff[h] = (uint)min(nb + 16 * h + fn, N - 4) * (uint)gpr;
  }
  ff acc[2][2] = {{ff(0.0f), ff(0.0f)}, {ff(0.0f), ff(0.0f)}};
  const int nsteps = K / G;
  for (int st = (int)sgid; st < nsteps; st += SK) {
    const int kof = st * G;
    mt xv[2][2][KT];
    float xs[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    STEEL_PRAGMA_UNROLL
    for (int F = 0; F < 2; ++F) {
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 2; ++i) {
        STEEL_PRAGMA_UNROLL
        for (int u = 0; u < KT; u += 8) {
          const vec<elt, 8> a =
              vr[F][i] ? *(const device vec<elt, 8>*)(xp[F][i] + kof + u)
                       : vec<elt, 8>(0);
          STEEL_PRAGMA_UNROLL
          for (int e = 0; e < 8; ++e) {
            xv[F][i][u + e] = (mt)a[e];
            if (!kDense) { xs[F][i] += (float)xv[F][i][u + e]; }
          }
        }
        if (!kDense) {
          xs[F][i] += simd_shuffle_xor(xs[F][i], 1);
          xs[F][i] += simd_shuffle_xor(xs[F][i], 8);
        }
      }
    }
    ff cg[2][2] = {{ff(0.0f), ff(0.0f)}, {ff(0.0f), ff(0.0f)}};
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
      STEEL_PRAGMA_UNROLL
      for (int F = 0; F < 2; ++F) {
        fm8 a;
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          a[c] = xv[F][0][lk_<B, G>(j, c)];
          a[4 + c] = xv[F][1][lk_<B, G>(j, c)];
        }
        if constexpr (kDense) {
          Frag::template mma<float, mt, mt>(acc[F][0], acc[F][1], a,
                                            metal::false_type{}, bf[0],
                                            bf[1], metal::true_type{});
        } else {
          Frag::template mma<float, mt, mt>(cg[F][0], cg[F][1], a,
                                            metal::false_type{}, bf[0],
                                            bf[1], metal::true_type{});
        }
      }
    }
    if (!kDense) {
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          const uint gi = eoff[h] + (uint)(c * gpr + st);
          const float sv = (float)scales[gi];
          const float bv = (float)biases[gi];
          STEEL_PRAGMA_UNROLL
          for (int F = 0; F < 2; ++F) {
            acc[F][h][c] =
                fma(sv, cg[F][h][c], fma(bv, xs[F][0], acc[F][h][c]));
            acc[F][h][4 + c] =
                fma(sv, cg[F][h][4 + c], fma(bv, xs[F][1], acc[F][h][4 + c]));
          }
        }
      }
    }
  }
  // the simdgroups' partials, added in order (each fragment's own region)
  if (SK > 1) {
    if (sgid > 0) {
      STEEL_PRAGMA_UNROLL
      for (int F = 0; F < 2; ++F) {
        threadgroup float* r = red + ((sgid - 1) * 2 + F) * (16 * 32);
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          STEEL_PRAGMA_UNROLL
          for (int e = 0; e < 8; ++e) {
            r[(h * 8 + e) * 32 + lane] = acc[F][h][e];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid > 0) { return; }
    for (int s = 1; s < SK; ++s) {
      STEEL_PRAGMA_UNROLL
      for (int F = 0; F < 2; ++F) {
        const threadgroup float* r = red + ((s - 1) * 2 + F) * (16 * 32);
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          STEEL_PRAGMA_UNROLL
          for (int e = 0; e < 8; ++e) {
            acc[F][h][e] += r[(h * 8 + e) * 32 + lane];
          }
        }
      }
    }
  }
  STEEL_PRAGMA_UNROLL
  for (int F = 0; F < 2; ++F) {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      const int m = 16 * F + fr + 8 * i;
      if (m >= rows) { continue; }
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        const int n0 = nb + 16 * h + fn;
        if (n0 >= N) { continue; }
        vec<elt, 4> o;
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) { o[c] = (elt)acc[F][h][4 * i + c]; }
        *(device vec<elt, 4>*)(y + (long)m * N + n0) = o;
      }
    }
  }
}

// q4u, a GROUP a thread (the "wide" form): a super-step is 128 of K, four
// groups of 32; thread qd (of a fragment row's four) owns group 4 S + qd
// whole -- one 16-byte load of its row's codes, its (scale, min), its
// (d, dmin) -- and dequantizes it into the right operand (w = d sc q -
// dmin m in f32, rounded once to half), so the matmul accumulates the
// output straight: no per-group epilogue, no x sums. The per-group form
// (rows_impl's Q4U path) loads 4 bytes a row a group a thread with the
// scales apart. MEASURED on an M5 Ultra (Muse Glimmer's gate / down / q
// at one row): per-group 780 / 780 / 540-620 GB/s, this 750-830 / 820 /
// 700-720, the ALU tile 900 / 840 / 850; the decode step 24.6 -> 23.5 ms.
// WHY IT STOPS SHORT OF THE ALU TILE: the fragment gives a simdgroup 32
// weight rows, four threads a row, so it reads each row in 64-byte
// pieces; with the codes tiled 32 rows x 128 of K contiguous the same
// kernel ran 870-985 GB/s, the matmul replaced by a plain sum no faster
// than with it (the matrix units are not the limit), and with N 4096 (q)
// 128 tiles do not fill the GPU at all. Also measured and dropped: two
// groups a thread (a full line a row: slower, registers), a register
// double buffer of the next super-step (10-40% slower), a tree reduction
// of the splits (a tie), the dequant in half (as fast; the logits 2x
// further from the reference: the group's scale rounded before the fma).
template <int SK, bool R16, typename OT = elt>
METAL_FUNC void
q4w_impl(const device uint* wq, const device elt* x, device OT* y,
         const int K, const int N, const int rows, const uint tgn,
         const uint sgid, const uint lane, threadgroup float* red,
         const float oscale = 1.0f, const float ocap = 0.0f)
{
  using fm8 = vec<half, 8>;
  const uint rec = (uint)((K / 2 + K / 16 + K / 64 + 15) / 16 * 16);
  const short2 sc = Frag::get_coord();
  const int fn = sc.x, fr = sc.y, qd = fn / 4;
  const int nb = (int)tgn * 32;
  const bool v0 = fr < rows, v1 = R16 && fr + 8 < rows;
  const device elt* x0 = x + (uint)((v0 ? fr : 0) * K + 32 * qd);
  const device elt* x1 = x + (uint)((v1 ? fr + 8 : 0) * K + 32 * qd);
  const device uchar* wb = (const device uchar*)wq;
  // this thread's weight rows' records (h, i -> nb + 16 h + fr + 8 i)
  const device uchar* rw[2][2];
  STEEL_PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      const uint r = (uint)min(nb + 16 * h + fr + 8 * i, N - 1);
      rw[h][i] = wb + r * rec;
    }
  }
  ff acc[2] = {ff(0.0f), ff(0.0f)};
  const int nss = K / 128;
  for (int ss = (int)sgid; ss < nss; ss += SK) {
    const int g = 4 * ss + qd;              // this thread's group
    vec<elt, 8> xa[4], xb[4];
    STEEL_PRAGMA_UNROLL
    for (int u = 0; u < 4; ++u) {
      xa[u] = v0 ? *(const device vec<elt, 8>*)(x0 + 128 * ss + 8 * u)
                 : vec<elt, 8>(0);
      xb[u] = v1 ? *(const device vec<elt, 8>*)(x1 + 128 * ss + 8 * u)
                 : vec<elt, 8>(0);
    }
    uint4 cw[2][2];
    float2 sb[2][2];                        // (d sc, -dmin m)
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 2; ++i) {
        const device uchar* row = rw[h][i];
        cw[h][i] = *(const device uint4*)(row + 16 * g);
        const uchar2 m = ((const device uchar2*)(row + K / 2))[g];
        const half2 d = ((const device half2*)(row + K / 2 + K / 16))[g / 8];
        sb[h][i] = float2(float(d.x) * float(m.x), -float(d.y) * float(m.y));
      }
    }
    // word u of the group: mma 2u takes nibbles {0, 4, 1, 5}, 2u + 1
    // {2, 6, 3, 7} (the pair trick's order); x likewise
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) {
      const int u = j >> 1, o = (j & 1) * 2;
      fm8 a;
      a[0] = (half)xa[u][o + 0]; a[1] = (half)xa[u][o + 4];
      a[2] = (half)xa[u][o + 1]; a[3] = (half)xa[u][o + 5];
      a[4] = (half)xb[u][o + 0]; a[5] = (half)xb[u][o + 4];
      a[6] = (half)xb[u][o + 1]; a[7] = (half)xb[u][o + 5];
      fm8 bf[2];
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < 2; ++i) {
          const uint w = cw[h][i][u];
          const float2 s2 = float2(sb[h][i].x), b2 = float2(sb[h][i].y);
          const float2 q0 = float2(pair_((w >> (4 * o)) & 0x000F000Fu));
          const float2 q1 = float2(pair_((w >> (4 * o + 4)) & 0x000F000Fu));
          const half2 e0 = half2(fma(q0, s2, b2));
          const half2 e1 = half2(fma(q1, s2, b2));
          bf[h][4 * i + 0] = e0.x;
          bf[h][4 * i + 1] = e0.y;
          bf[h][4 * i + 2] = e1.x;
          bf[h][4 * i + 3] = e1.y;
        }
      }
      Frag::template mma<float, half, half>(acc[0], acc[1], a,
                                            metal::false_type{}, bf[0],
                                            bf[1], metal::true_type{});
    }
  }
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
      vec<OT, 4> o;
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) {
        float v = acc[h][4 * i + c];
        if (!is_same<OT, elt>::value) {
          v *= oscale;
          if (ocap > 0.0f) { v = ocap * precise::tanh(v / ocap); }
        }
        o[c] = (OT)v;
      }
      *(device vec<OT, 4>*)(y + (long)m * N + n0) = o;
    }
  }
}

// Q6_K in place (GGUF's 210-byte blocks: ql[128], qh[64], 16 int8
// scales, f16 d), q4w_impl's tile: a thread's group g = 4 ss + qd is
// quarter qd of half ss & 1 of block ss / 2 -- its 32 low nibbles the
// nibble qd >> 1 of 32 contiguous ql bytes, its high pairs bits 2 qd of
// the half's 32 qh bytes, scales sc[2 qd], sc[2 qd + 1] a 16 each. A
// weight (d sc) q in f32, rounded once into the operand. Rows' bytes
// are 2-aligned (210 a block), so the loads are packed ushort4s.
template <int SK, bool R16, typename OT = elt>
METAL_FUNC void
q6k_impl(const device uchar* wb, const device elt* x, device OT* y,
         const int K, const int N, const int rows, const uint tgn,
         const uint sgid, const uint lane, threadgroup float* red,
         const float oscale = 1.0f, const float ocap = 0.0f)
{
  using fm8 = vec<half, 8>;
  const uint rowb = (uint)(K / 256) * 210u;
  const short2 sc = Frag::get_coord();
  const int fn = sc.x, fr = sc.y, qd = fn / 4;
  const int nb = (int)tgn * 32;
  const bool v0 = fr < rows, v1 = R16 && fr + 8 < rows;
  const device elt* x0 = x + (uint)((v0 ? fr : 0) * K + 32 * qd);
  const device elt* x1 = x + (uint)((v1 ? fr + 8 : 0) * K + 32 * qd);
  const device uchar* rw[2][2];
  STEEL_PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      const uint r = (uint)min(nb + 16 * h + fr + 8 * i, N - 1);
      rw[h][i] = wb + r * rowb;
    }
  }
  const uint lo_sh = (uint)(qd >> 1) * 4u;      // the low nibble's shift
  const uint hi_sh = (uint)qd * 2u;             // the high pair's
  ff acc[2] = {ff(0.0f), ff(0.0f)};
  const int nss = K / 128;
  for (int ss = (int)sgid; ss < nss; ss += SK) {
    const uint bo = (uint)(ss >> 1) * 210u, hn = (uint)(ss & 1);
    const uint qlo = bo + 64u * hn + 32u * (uint)(qd & 1);
    const uint qho = bo + 128u + 32u * hn;
    vec<elt, 8> xa[4], xb[4];
    STEEL_PRAGMA_UNROLL
    for (int u = 0; u < 4; ++u) {
      xa[u] = v0 ? *(const device vec<elt, 8>*)(x0 + 128 * ss + 8 * u)
                 : vec<elt, 8>(0);
      xb[u] = v1 ? *(const device vec<elt, 8>*)(x1 + 128 * ss + 8 * u)
                 : vec<elt, 8>(0);
    }
    float ds[2][2][2];                          // (row, 16-half)
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 2; ++i) {
        const device uchar* blk = rw[h][i];
        const float d = float(*(const device half*)(blk + bo + 208u));
        const char2 s2 = *(const device packed_char2*)(
            blk + bo + 192u + 8u * hn + 2u * (uint)qd);
        ds[h][i][0] = d * float(s2.x);
        ds[h][i][1] = d * float(s2.y);
      }
    }
    STEEL_PRAGMA_UNROLL
    for (int u = 0; u < 4; ++u) {
      // this thread's values 8u .. 8u + 7 of its group, a row at a time:
      // codes a byte each, (lo | hi << 4) - 32
      uint cw[2][2][2];
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < 2; ++i) {
          const device uchar* blk = rw[h][i];
          const ushort4 l4 = ushort4(
              *(const device packed_ushort4*)(blk + qlo + 8u * (uint)u));
          const ushort4 h4 = ushort4(
              *(const device packed_ushort4*)(blk + qho + 8u * (uint)u));
          const uint l0 = uint(l4.x) | (uint(l4.y) << 16);
          const uint l1 = uint(l4.z) | (uint(l4.w) << 16);
          const uint h0 = uint(h4.x) | (uint(h4.y) << 16);
          const uint h1 = uint(h4.z) | (uint(h4.w) << 16);
          cw[h][i][0] = ((l0 >> lo_sh) & 0x0F0F0F0Fu) |
                        (((h0 >> hi_sh) & 0x03030303u) << 4);
          cw[h][i][1] = ((l1 >> lo_sh) & 0x0F0F0F0Fu) |
                        (((h1 >> hi_sh) & 0x03030303u) << 4);
        }
      }
      STEEL_PRAGMA_UNROLL
      for (int jj = 0; jj < 2; ++jj) {
        const int e0 = 4 * jj;
        fm8 a;
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          a[c] = (half)xa[u][e0 + c];
          a[4 + c] = (half)xb[u][e0 + c];
        }
        fm8 bf[2];
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          STEEL_PRAGMA_UNROLL
          for (int i = 0; i < 2; ++i) {
            const uint w = cw[h][i][jj];
            const float s = ds[h][i][u >> 1];
            STEEL_PRAGMA_UNROLL
            for (int c = 0; c < 4; ++c) {
              const int q = int((w >> (8 * c)) & 0xFFu) - 32;
              bf[h][4 * i + c] = (half)(s * float(q));
            }
          }
        }
        Frag::template mma<float, half, half>(acc[0], acc[1], a,
                                              metal::false_type{}, bf[0],
                                              bf[1], metal::true_type{});
      }
    }
  }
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
      vec<OT, 4> o;
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) {
        float v = acc[h][4 * i + c];
        if (!is_same<OT, elt>::value) {
          v *= oscale;
          if (ocap > 0.0f) { v = ocap * precise::tanh(v / ocap); }
        }
        o[c] = (OT)v;
      }
      *(device vec<OT, 4>*)(y + (long)m * N + n0) = o;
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

#define QMV_NAX_ROWS32(NAME, B, G, SK)                                       \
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
    threadgroup float red[SK > 1 ? (SK - 1) * 2 * 16 * 32 : 1];              \
    rows32_impl<B, G, SK>(w, scales, biases, x, y, K, N, rows, tgid.y,       \
                          sgid, lane, red);                                  \
  }

#define QMV_NAX_ROWS_SET(FMT, B, G)                                          \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s1, B, G, 1, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s2, B, G, 2, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s4, B, G, 4, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s8, B, G, 8, false)                           \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s1_r16, B, G, 1, true)                        \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s2_r16, B, G, 2, true)                        \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s4_r16, B, G, 4, true)                        \
  QMV_NAX_ROWS(qmv_nax_##FMT##_s8_r16, B, G, 8, true)                        \
  QMV_NAX_ROWS32(qmv_nax_##FMT##_s1_r32, B, G, 1)                            \
  QMV_NAX_ROWS32(qmv_nax_##FMT##_s2_r32, B, G, 2)                            \
  QMV_NAX_ROWS32(qmv_nax_##FMT##_s4_r32, B, G, 4)                            \
  QMV_NAX_ROWS32(qmv_nax_##FMT##_s8_r32, B, G, 8)

QMV_NAX_ROWS_SET(w4g64, 4, 64)
QMV_NAX_ROWS_SET(w4g32, 4, 32)
QMV_NAX_ROWS_SET(w8g64, 8, 64)
QMV_NAX_ROWS_SET(w8g32, 8, 32)
QMV_NAX_ROWS_SET(dense, 16, 64)

// Muse Glimmer's q4u (row records; see rows_impl): elt out, and f32 out
// with the head's scale and cap (buffers 8, 9).
#define QMV_NAX_Q4U(NAME, SK, R16, OT)                                       \
  kernel void NAME(const device uint* w [[buffer(0)]],                       \
                   const device elt* scales [[buffer(1)]],                   \
                   const device elt* biases [[buffer(2)]],                   \
                   const device elt* x [[buffer(3)]],                        \
                   device OT* y [[buffer(4)]],                               \
                   constant int& K [[buffer(5)]],                            \
                   constant int& N [[buffer(6)]],                            \
                   constant int& rows [[buffer(7)]],                         \
                   constant float& oscale [[buffer(8)]],                     \
                   constant float& ocap [[buffer(9)]],                       \
                   uint3 tgid [[threadgroup_position_in_grid]],              \
                   uint sgid [[simdgroup_index_in_threadgroup]],             \
                   uint lane [[thread_index_in_simdgroup]])                  \
  {                                                                          \
    threadgroup float red[SK > 1 ? (SK - 1) * 16 * 32 : 1];                  \
    rows_impl<4, 32, SK, R16, true, OT>(w, scales, biases, x, y, K, N, rows, \
                                        tgid.y, sgid, lane, red, oscale,     \
                                        ocap);                               \
  }
#define QMV_NAX_Q4U_SET(SK)                                                  \
  QMV_NAX_Q4U(qmv_nax_q4u_s##SK, SK, false, elt)                             \
  QMV_NAX_Q4U(qmv_nax_q4u_s##SK##_r16, SK, true, elt)                        \
  QMV_NAX_Q4U(qmv_nax_q4u_s##SK##_f32, SK, false, float)                     \
  QMV_NAX_Q4U(qmv_nax_q4u_s##SK##_r16_f32, SK, true, float)
QMV_NAX_Q4U_SET(1)
QMV_NAX_Q4U_SET(2)
QMV_NAX_Q4U_SET(4)
QMV_NAX_Q4U_SET(8)
QMV_NAX_Q4U_SET(16)

// ...the wide form (q4w_impl): a group a thread, dequantized into the
// operand; requires K % 128 == 0
#define QMV_NAX_Q4W(NAME, SK, R16, OT)                                       \
  kernel void NAME(const device uint* w [[buffer(0)]],                       \
                   const device elt* scales [[buffer(1)]],                   \
                   const device elt* biases [[buffer(2)]],                   \
                   const device elt* x [[buffer(3)]],                        \
                   device OT* y [[buffer(4)]],                               \
                   constant int& K [[buffer(5)]],                            \
                   constant int& N [[buffer(6)]],                            \
                   constant int& rows [[buffer(7)]],                         \
                   constant float& oscale [[buffer(8)]],                     \
                   constant float& ocap [[buffer(9)]],                       \
                   uint3 tgid [[threadgroup_position_in_grid]],              \
                   uint sgid [[simdgroup_index_in_threadgroup]],             \
                   uint lane [[thread_index_in_simdgroup]])                  \
  {                                                                          \
    (void)scales; (void)biases;                                              \
    threadgroup float red[SK > 1 ? (SK - 1) * 16 * 32 : 1];                  \
    q4w_impl<SK, R16, OT>(w, x, y, K, N, rows, tgid.y, sgid, lane, red,      \
                              oscale, ocap);                                 \
  }
#define QMV_NAX_Q4W_SET(SK)                                                  \
  QMV_NAX_Q4W(qmv_nax_q4w_s##SK, SK, false, elt)                             \
  QMV_NAX_Q4W(qmv_nax_q4w_s##SK##_r16, SK, true, elt)                        \
  QMV_NAX_Q4W(qmv_nax_q4w_s##SK##_f32, SK, false, float)                     \
  QMV_NAX_Q4W(qmv_nax_q4w_s##SK##_r16_f32, SK, true, float)
#define QMV_NAX_Q6K(NAME, SK, R16, OT)                                       \
  kernel void NAME(const device uchar* w [[buffer(0)]],                      \
                   const device elt* x [[buffer(3)]],                        \
                   device OT* y [[buffer(4)]],                               \
                   constant int& K [[buffer(5)]],                            \
                   constant int& N [[buffer(6)]],                            \
                   constant int& rows [[buffer(7)]],                         \
                   constant float& oscale [[buffer(8)]],                     \
                   constant float& ocap [[buffer(9)]],                       \
                   uint3 tgid [[threadgroup_position_in_grid]],              \
                   uint sgid [[simdgroup_index_in_threadgroup]],             \
                   uint lane [[thread_index_in_simdgroup]])                  \
  {                                                                          \
    threadgroup float red[SK > 1 ? (SK - 1) * 16 * 32 : 1];                  \
    q6k_impl<SK, R16, OT>(w, x, y, K, N, rows, tgid.y, sgid, lane, red,      \
                          oscale, ocap);                                     \
  }
#define QMV_NAX_Q6K_SET(SK)                                                  \
  QMV_NAX_Q6K(qmv_nax_q6k_s##SK, SK, false, elt)                             \
  QMV_NAX_Q6K(qmv_nax_q6k_s##SK##_r16, SK, true, elt)                        \
  QMV_NAX_Q6K(qmv_nax_q6k_s##SK##_f32, SK, false, float)                     \
  QMV_NAX_Q6K(qmv_nax_q6k_s##SK##_r16_f32, SK, true, float)
QMV_NAX_Q6K_SET(1)
QMV_NAX_Q6K_SET(2)
QMV_NAX_Q6K_SET(4)
QMV_NAX_Q6K_SET(8)
QMV_NAX_Q6K_SET(16)
QMV_NAX_Q4W_SET(1)
QMV_NAX_Q4W_SET(2)
QMV_NAX_Q4W_SET(4)
QMV_NAX_Q4W_SET(8)
QMV_NAX_Q4W_SET(16)
// ...a dense row 32 values a thread a step (128 of K): inside a decode's
// long command buffers 16-byte loads ran 30% slower (the 8-wide GEMVs'
// trap); profiled a section at a time the two are the same
QMV_NAX_ROWS_SET(dense128, 16, 128)

#endif  // __HAVE_TENSOR__
