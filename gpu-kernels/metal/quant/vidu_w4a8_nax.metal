// Vidu-S3 Pro's W4A8 and W8A8 GEMMs on the matrix cores (M5 and later):
// the twins of vidu_w4a8.metal's simdgroup kernels, BIT-IDENTICAL to them.
//
// Both sums are int32 sums of int8 products, and an int32 sum does not
// care in which order its terms come: the matrix unit's int8 x int8 ->
// int32 multiply-accumulate gives the same integer the simdgroup kernels
// build in f32 (exact below 2^24, flushed into int32). Everything after it
// -- the segment folds, the group folds, the rounding, the GELU -- is the
// same expression in the same order (quant/vidu_w4a8.h).
//
// THE OPERAND PATH is the token tier's register kernel's (gemm_i8pt_*,
// gemm/dense_gemm_mma.metal): each simdgroup owns 32 x 32 of the output
// as 2 x 2 16x16 int32 fragments and loads its operands straight from
// device memory, K PERMUTED inside each 64-deep step so a lane's four
// fragments' values for one row are 16 contiguous bytes (logical column
// (kk, 4q + j) is physical 16q + 4kk + j -- both operands alike, which is
// all an int8 dot needs). For W4A8 those 16 physical columns of step t
// are 16 bytes of the row's packed codes (one nibble each: bytes
// (t / 2) * 64 + 16q .., the low nibble on even steps) and ONE group of
// 16 under one u8 scale, so a lane widens its weight in registers: four
// words, a word's four bytes at once (sign-magnitude nibble times the
// scale, the low byte of the signed product -- the int8 cast the
// reference makes). The 4-bit weight is never stored wider.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef VPIPE_ELT
#define VPIPE_ELT bfloat
#endif

#include "quant/vidu_w4a8.h"

#if defined(__HAVE_TENSOR__)

// The lane's fragment coordinates (MLX's NAX layout): o.x its first
// column of 4 (0, 4, 8, 12), o.y its row of 8.
static inline short2 vnax_coord_(ushort lane) {
  const short qid = (short)(lane >> 2);
  return short2((short)(((qid & 2) | (lane & 1)) * 4),
                (short)((qid & 4) | ((lane >> 1) & 3)));
}

// Four stored bytes' nibbles (the high ones when `sh` is 4) as four int8
// codes: magnitude (bits 0-2) times the scale `g`, the low byte of the
// product negated where bit 3 is set -- byte by byte, no carries across.
static inline uint vnax_widen_(uint v, uint sh, uint g) {
  const uint nib = (v >> sh) & 0x0F0F0F0Fu;
  const uint mag = nib & 0x07070707u;
  const uint neg = (nib >> 3) & 0x01010101u;
  // Even and odd bytes in 16-bit lanes: a product is at most 7 * 255.
  const uint ev = (mag & 0x00FF00FFu) * g;
  const uint od = ((mag >> 8) & 0x00FF00FFu) * g;
  const uint p = (ev & 0x00FF00FFu) | ((od & 0x00FF00FFu) << 8);
  // -p mod 256 where neg: (p ^ 0xFF) + 1, the + 1 without a carry out.
  const uint x = p ^ (neg * 0xFFu);
  return ((x & 0x7F7F7F7Fu) + neg) ^ (x & 0x80808080u);
}

// One 64-deep step: the four 16-deep fragments, every (m, n pair) of the
// simdgroup's 2 x 2 block, one 16x32x16 int8 op each.
template <class Op>
static inline void vnax_step_(thread vec<int32_t, 8> (&acc)[2][2],
                              thread const int4 (&a)[2][2],
                              thread const int4 (&b)[2][2], thread Op& op)
{
#pragma clang loop unroll(full)
  for (int kk = 0; kk < 4; ++kk) {
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
      auto aT = op.template get_left_input_cooperative_tensor<
          int8_t, int8_t, int32_t>();
      auto bT = op.template get_right_input_cooperative_tensor<
          int8_t, int8_t, int32_t>();
      auto cT = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(aT)>,
          metal::remove_addrspace_t<decltype(bT)>, int32_t>();
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        const int r = i >> 2, j = i & 3;
        aT[i] = as_type<char4>(a[m][r][kk])[j];
        bT[i] = as_type<char4>(b[0][r][kk])[j];
        bT[8 + i] = as_type<char4>(b[1][r][kk])[j];
        cT[i] = acc[m][0][i];
        cT[8 + i] = acc[m][1][i];
      }
      op.run(aT, bT, cT);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        acc[m][0][i] = cT[i];
        acc[m][1][i] = cT[8 + i];
      }
    }
  }
}

// A row of codes: its 16 bytes of the step (zeros past the operand).
static inline int4 vnax_load_codes_(const device char* row, bool live)
{
  return live ? *reinterpret_cast<const device int4*>(row) : int4(0);
}

// ---- the W4A8 GEMM -----------------------------------------------------
//
// WM x WN simdgroups a threadgroup, each 32 x 32: a tile of 32 WM rows
// (the sorted experts' tile, grouped) by 32 WN columns.
//   0:q 1:rs 2:w 3:gs 4:cs 5:y 6:tile2e 7:params (vidu_w4a8_gemm_*'s)
//   dispatch {ceil(n / (32 WN)) * 32 WM WN, row tiles, 1} threads,
//   threadgroup {32 WM WN, 1, 1}
template <int WM, int WN>
static inline void vidu_w4a8_nax_impl(
    const device char* q, const device float* rs, const device uchar* w,
    const device uchar* gs, const device float* cs, device VPIPE_ELT* y,
    const device int* tile2e, constant ViduGemmParams& p, uint3 tgid,
    ushort sgid, ushort lane)
{
  constexpr int BM = 32 * WM, BN = 32 * WN;
  const int m0 = (int)tgid.y * BM, n0 = (int)tgid.x * BN;
  int e = 0;
  if (p.grouped) {
    e = tile2e[tgid.y];
    if (e < 0) { return; }
  } else if (m0 >= p.m) {
    return;
  }
  if (n0 >= p.n) { return; }
  const int sm0 = m0 + (int)(sgid / WN) * 32;
  const int sn0 = n0 + (int)(sgid % WN) * 32;
  const short2 o = vnax_coord_(lane);
  const long qld = (long)p.nseg * p.ks;
  const int kt = p.ks / 64;
  const int rowb = p.ks / 2, rowg = p.ks / 16;

  // This lane's operand rows: A rows m * 16 + r * 8 + o.y, B (weight)
  // rows likewise over the columns.
  bool alive[2][2], blive[2][2];
  long aoff[2][2], woff[2][2], goff[2][2];
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      const int row = sm0 + m * 16 + r * 8 + o.y;
      alive[m][r] = p.grouped || row < p.m;
      aoff[m][r] = (long)row * qld + o.x * 4;
      const int bn = sn0 + m * 16 + r * 8 + o.y;
      blive[m][r] = bn < p.n;
      const int rk = blive[m][r] ? bn / p.nr : 0;
      const int nl = blive[m][r] ? bn - rk * p.nr : 0;
      woff[m][r] = (long)rk * p.w_r + (long)e * p.w_e + (long)nl * rowb
                   + o.x * 4;
      goff[m][r] = (long)rk * p.g_r + (long)e * p.g_e + (long)nl * rowg
                   + o.x / 4;
    }
  }

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  float fsum[2][2][8];
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) { fsum[m][n][i] = 0.0f; }
    }
  }

#pragma clang loop unroll(disable)
  for (int s = 0; s < p.nseg; ++s) {
    vec<int32_t, 8> acc[2][2];
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
      acc[m][0] = vec<int32_t, 8>(0);
      acc[m][1] = vec<int32_t, 8>(0);
    }
    const device char* qs = q + (long)s * p.ks;
    const device uchar* ws = w + (long)s * p.w_s;
    const device uchar* gss = gs + (long)s * p.g_s;
    // MLX's NAX GEMM loop: 512-deep blocks, a barrier each to keep the
    // simdgroups sharing a row or column in step.
#pragma clang loop unroll(disable)
    for (int tb = 0; tb < kt; tb += 8) {
      threadgroup_barrier(mem_flags::mem_none);
      const int te = min(kt, tb + 8);
#pragma clang loop unroll(disable)
      for (int t = tb; t < te; ++t) {
        int4 a[2][2], b[2][2];
        const uint sh = (uint)(t & 1) * 4u;
        const long wb = (long)(t >> 1) * 64;
#pragma clang loop unroll(full)
        for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
          for (int r = 0; r < 2; ++r) {
            a[m][r] = vnax_load_codes_(qs + aoff[m][r] + t * 64,
                                       alive[m][r]);
            b[m][r] = int4(0);
            if (blive[m][r]) {
              const uint4 u = *reinterpret_cast<const device uint4*>(
                  ws + woff[m][r] + wb);
              const uint g = (uint)gss[goff[m][r] + t * 4];
              b[m][r] = as_type<int4>(uint4(
                  vnax_widen_(u.x, sh, g), vnax_widen_(u.y, sh, g),
                  vnax_widen_(u.z, sh, g), vnax_widen_(u.w, sh, g)));
            }
          }
        }
        vnax_step_(acc, a, b, op);
      }
    }
    // Fold this segment, as the simdgroup kernel does.
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
        const int row = sm0 + m * 16 + r * 8 + o.y;
        const float rr = alive[m][r] ? rs[(long)row * p.nseg + s] : 0.0f;
#pragma clang loop unroll(full)
        for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            const int nn = sn0 + n * 16 + o.x + c;
            if (nn >= p.n) { continue; }
            const int rk = nn / p.nr, nl = nn - rk * p.nr;
            const float cv = cs[(long)s * p.c_s + (long)rk * p.c_r
                                + (long)e * p.c_e + nl];
            thread float& f = fsum[m][n][r * 4 + c];
            f = vidu_fold_(f, acc[m][n][r * 4 + c], rr, cv);
          }
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      const int row = sm0 + m * 16 + r * 8 + o.y;
      if (!alive[m][r]) { continue; }
      device VPIPE_ELT* yr = y + (long)row * p.ldy;
#pragma clang loop unroll(full)
      for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          const int nn = sn0 + n * 16 + o.x + c;
          if (nn >= p.n) { continue; }
          yr[nn] = vidu_epi_<VPIPE_ELT>(fsum[m][n][r * 4 + c], p.epi);
        }
      }
    }
  }
}

#define VIDU_W4A8_NAX(NAME, WM, WN)                                       \
  [[kernel, max_total_threads_per_threadgroup(32 * WM * WN)]]            \
  void NAME(                                                             \
      const device char*  q      [[buffer(0)]],                          \
      const device float* rs     [[buffer(1)]],                          \
      const device uchar* w      [[buffer(2)]],                          \
      const device uchar* gs     [[buffer(3)]],                          \
      const device float* cs     [[buffer(4)]],                          \
      device VPIPE_ELT*   y      [[buffer(5)]],                          \
      const device int*   tile2e [[buffer(6)]],                          \
      constant ViduGemmParams& p [[buffer(7)]],                          \
      uint3 tgid  [[threadgroup_position_in_grid]],                      \
      ushort sgid [[simdgroup_index_in_threadgroup]],                    \
      ushort lane [[thread_index_in_simdgroup]])                         \
  {                                                                      \
    vidu_w4a8_nax_impl<WM, WN>(q, rs, w, gs, cs, y, tile2e, p, tgid,     \
                               sgid, lane);                              \
  }

// 32 x 128 (dense under 128 rows; the experts' 32-row tiles), 64 x 128
// (the experts' 64-row tiles), 128 x 64 (dense).
VIDU_W4A8_NAX(vidu_w4a8_nax_m32, 1, 4)
VIDU_W4A8_NAX(vidu_w4a8_nax_m64, 2, 4)
VIDU_W4A8_NAX(vidu_w4a8_nax_m128, 4, 2)

// ---- the W4A8 GEMM, second form -----------------------------------------
//
// vidu_w4a8_nax_*'s sums and fold (BIT-IDENTICAL: the int32 sums are
// exact, the fold the same expression in the same order), on the refiner
// kernel's loop: a full tile's body with no per-row tests (FM / FN), one
// base pointer a simdgroup (its 32 columns in one rank: nr % 32 == 0), each
// lane's 16 bytes of codes loaded ONCE for the two 64-deep steps they hold
// (low nibbles, then high), a segment's fold factors read before its
// multiplies. ks % 128 == 0. Buffers and params as vidu_w4a8_nax_*'s.
template <bool FM, bool FN>
static inline void vidu_w4a8_nax2_body(
    const device char* A, const device float* RS, const device uchar* W,
    const device uchar* G, const device float* CS, device VPIPE_ELT* Y,
    constant ViduGemmParams& p, int rows, int cols, ushort lane)
{
  const short2 o = vnax_coord_(lane);
  const int qld = p.nseg * p.ks;
  const int pairs = p.ks / 128;
  const int rowb = p.ks / 2, rowg = p.ks / 16;
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  int ao[2][2], bo[2][2], go[2][2];
  bool al[2][2], bl[2][2];
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      const int row = m * 16 + r * 8 + o.y;
      al[m][r] = FM || row < rows;
      bl[m][r] = FN || row < cols;
      ao[m][r] = row * qld + o.x * 4;
      bo[m][r] = row * rowb + o.x * 4;
      go[m][r] = row * rowg + o.x / 4;
    }
  }
  float f[2][2][8];
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) { f[m][n][i] = 0.0f; }
    }
  }
#pragma clang loop unroll(disable)
  for (int s = 0; s < p.nseg; ++s) {
    // This segment's fold factors first: in flight under its multiplies.
    float rr[2][2], cv[2][4];
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
        const int row = m * 16 + r * 8 + o.y;
        rr[m][r] = al[m][r] ? RS[row * p.nseg + s] : 0.0f;
      }
    }
    const device float* cs = CS + (long)s * p.c_s;
#pragma clang loop unroll(full)
    for (int n = 0; n < 2; ++n) {
      const int c0 = n * 16 + o.x;
#pragma clang loop unroll(full)
      for (int c = 0; c < 4; ++c) {
        cv[n][c] = FN || c0 + c < cols ? cs[c0 + c] : 0.0f;
      }
    }
    vec<int32_t, 8> acc[2][2];
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
      acc[m][0] = vec<int32_t, 8>(0);
      acc[m][1] = vec<int32_t, 8>(0);
    }
    const device char* qs = A + (long)s * p.ks;
    const device uchar* ws = W + (long)s * p.w_s;
    const device uchar* gss = G + (long)s * p.g_s;
#pragma clang loop unroll(disable)
    for (int tp = 0; tp < pairs; ++tp) {
      // A barrier every 512 of K keeps the simdgroups sharing a row or a
      // column in step.
      if ((tp & 3) == 0) { threadgroup_barrier(mem_flags::mem_none); }
      int4 a[2][2], b[2][2];
      uint4 u[2][2];
      uint g1[2][2];
#pragma clang loop unroll(full)
      for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
          a[m][r] = al[m][r] ? *reinterpret_cast<const device int4*>(
                                   qs + ao[m][r] + tp * 128)
                             : int4(0);
          u[m][r] = uint4(0);
          uint g0 = 0;
          g1[m][r] = 0;
          if (bl[m][r]) {
            u[m][r] = *reinterpret_cast<const device uint4*>(
                ws + bo[m][r] + tp * 64);
            g0 = (uint)gss[go[m][r] + tp * 8];
            g1[m][r] = (uint)gss[go[m][r] + tp * 8 + 4];
          }
          b[m][r] = as_type<int4>(uint4(
              vnax_widen_(u[m][r].x, 0u, g0), vnax_widen_(u[m][r].y, 0u, g0),
              vnax_widen_(u[m][r].z, 0u, g0),
              vnax_widen_(u[m][r].w, 0u, g0)));
        }
      }
      vnax_step_(acc, a, b, op);
#pragma clang loop unroll(full)
      for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
          a[m][r] = al[m][r] ? *reinterpret_cast<const device int4*>(
                                   qs + ao[m][r] + tp * 128 + 64)
                             : int4(0);
          const uint g = g1[m][r];
          b[m][r] = as_type<int4>(uint4(
              vnax_widen_(u[m][r].x, 4u, g), vnax_widen_(u[m][r].y, 4u, g),
              vnax_widen_(u[m][r].z, 4u, g), vnax_widen_(u[m][r].w, 4u, g)));
        }
      }
      vnax_step_(acc, a, b, op);
    }
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
        for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            thread float& v = f[m][n][r * 4 + c];
            v = vidu_fold_(v, acc[m][n][r * 4 + c], rr[m][r], cv[n][c]);
          }
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      const int row = m * 16 + r * 8 + o.y;
      if (!al[m][r]) { continue; }
      device VPIPE_ELT* yr = Y + (long)row * p.ldy;
#pragma clang loop unroll(full)
      for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          const int nn = n * 16 + o.x + c;
          if (FN || nn < cols) {
            yr[nn] = vidu_epi_<VPIPE_ELT>(f[m][n][r * 4 + c], p.epi);
          }
        }
      }
    }
  }
}

template <int WM, int WN>
static inline void vidu_w4a8_nax2_impl(
    const device char* q, const device float* rs, const device uchar* w,
    const device uchar* gs, const device float* cs, device VPIPE_ELT* y,
    const device int* tile2e, constant ViduGemmParams& p, uint3 tgid,
    ushort sgid, ushort lane)
{
  constexpr int BM = 32 * WM, BN = 32 * WN;
  const int m0 = (int)tgid.y * BM, n0 = (int)tgid.x * BN;
  int e = 0;
  if (p.grouped) {
    e = tile2e[tgid.y];
    if (e < 0) { return; }
  } else if (m0 >= p.m) {
    return;
  }
  if (n0 >= p.n) { return; }
  const int sm0 = m0 + (int)(sgid / WN) * 32;
  const int sn0 = n0 + (int)(sgid % WN) * 32;
  // A simdgroup wholly past the last row or column keeps running (with
  // nothing live): it must meet its threadgroup's barriers.
  const int rows = p.grouped ? 32 : min(32, p.m - sm0);
  const int cols = min(32, p.n - sn0);
  const int ar = rows > 0 ? sm0 : m0, bc = cols > 0 ? sn0 : n0;
  const int rk = bc / p.nr, nl0 = bc - rk * p.nr;
  const device char* A = q + (long)ar * p.nseg * p.ks;
  const device float* RS = rs + (long)ar * p.nseg;
  const device uchar* W =
      w + (long)rk * p.w_r + (long)e * p.w_e + (long)nl0 * (p.ks / 2);
  const device uchar* G =
      gs + (long)rk * p.g_r + (long)e * p.g_e + (long)nl0 * (p.ks / 16);
  const device float* CS = cs + (long)rk * p.c_r + (long)e * p.c_e + nl0;
  device VPIPE_ELT* Y = y + (long)ar * p.ldy + bc;
  const bool fm = p.grouped || ((int)tgid.y + 1) * BM <= p.m;
  const bool fn = ((int)tgid.x + 1) * BN <= p.n;
  if (fm && fn) {
    vidu_w4a8_nax2_body<true, true>(A, RS, W, G, CS, Y, p, rows, cols,
                                    lane);
  } else {
    vidu_w4a8_nax2_body<false, false>(A, RS, W, G, CS, Y, p, rows, cols,
                                      lane);
  }
}

#define VIDU_W4A8_NAX2(NAME, WM, WN)                                      \
  [[kernel, max_total_threads_per_threadgroup(32 * WM * WN)]]            \
  void NAME(                                                             \
      const device char*  q      [[buffer(0)]],                          \
      const device float* rs     [[buffer(1)]],                          \
      const device uchar* w      [[buffer(2)]],                          \
      const device uchar* gs     [[buffer(3)]],                          \
      const device float* cs     [[buffer(4)]],                          \
      device VPIPE_ELT*   y      [[buffer(5)]],                          \
      const device int*   tile2e [[buffer(6)]],                          \
      constant ViduGemmParams& p [[buffer(7)]],                          \
      uint3 tgid  [[threadgroup_position_in_grid]],                      \
      ushort sgid [[simdgroup_index_in_threadgroup]],                    \
      ushort lane [[thread_index_in_simdgroup]])                         \
  {                                                                      \
    vidu_w4a8_nax2_impl<WM, WN>(q, rs, w, gs, cs, y, tile2e, p, tgid,    \
                                sgid, lane);                             \
  }

// 32 x 64 and 64 x 64. MEASURED on the M5 Ultra (K 4096, 1024-6912 rows,
// N 4096-24576), TOP/s against the first form's 32 x 128 84-96: 32 x 64
// 132-142, 64 x 64 134-144, 32 x 128 126-133, 64 x 128 / 128 x 64 119-129.
VIDU_W4A8_NAX2(vidu_w4a8_nax2_m32n64, 1, 2)
VIDU_W4A8_NAX2(vidu_w4a8_nax2_m64, 2, 2)

// ---- the refiner's groupwise W8A8 GEMM ---------------------------------
//
// vidu_i8_gemm_*'s arithmetic: per group of g inputs (one or two 64-deep
// steps) an int32 dot, then acc = fma(float(dot), a_scale * w_scale, acc),
// group after group; acc rounded once -- so BIT-IDENTICAL to the
// simdgroup kernels. The scales are GROUP-MAJOR ([k / g, rows] from
// vidu_i8_quant_gm, [k / g, n] held so by the refiner): a lane's four
// columns of a group are one float4, its rows one stride apart. Each
// group's scales are read BEFORE its multiplies, so the loads are in
// flight under them, and the K loop is the token kernel's (gemm_i8pt_p:
// operands straight from device memory, a barrier every 512 of K to keep
// the simdgroups sharing a row or column in step). MEASURED, M5 Ultra,
// the refiner's four shapes at 32640 rows: 163-172 TOP/s at group 64,
// 179-191 at group 128, against 65-70 / 85-93 for the first kernel
// (scales [rows, k / g], loaded after the multiplies, 32 x 128 tiles) --
// whose group-64 fold was the refiner's cost. 64 x 64 tiles measured
// best (32 x 128 4-6% behind, 128 x 64 10-13%).
//   0:q 1:qs [k / g, m] 2:w 3:ws [k / g, n] 4:y 5:params
//   dispatch {ceil(n / 64) * 128, ceil(m / 64)}, tg {128}
template <bool FM, bool FN, class Op>
static inline void vi8_group_(thread vec<int32_t, 8> (&acc)[2][2],
                              const device char* A, const device char* B,
                              int K, int k0, int spg, int rows, int cols,
                              short2 o, thread Op& op)
{
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
    acc[m][0] = vec<int32_t, 8>(0);
    acc[m][1] = vec<int32_t, 8>(0);
  }
#pragma clang loop unroll(disable)
  for (int st = 0; st < spg; ++st) {
    const int k = k0 + st * 64;
    if ((k & 511) == 0) { threadgroup_barrier(mem_flags::mem_none); }
    int4 a[2][2], b[2][2];
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
        const int row = m * 16 + r * 8 + o.y;
        a[m][r] = int4(0);
        b[m][r] = int4(0);
        if (FM || row < rows) {
          a[m][r] = *reinterpret_cast<const device int4*>(
              A + (int64_t)row * K + o.x * 4 + k);
        }
        if (FN || row < cols) {
          b[m][r] = *reinterpret_cast<const device int4*>(
              B + (int64_t)row * K + o.x * 4 + k);
        }
      }
    }
    vnax_step_(acc, a, b, op);
  }
}

template <bool FM, bool FN>
static inline void vidu_i8_nax_body(
    const device char* A, const device char* B, const device float* QS,
    const device float* WS, device VPIPE_ELT* Y, int K, int g, long qld,
    long wld, long ldy, int rows, int cols, ushort lane)
{
  const short2 o = vnax_coord_(lane);
  const int spg = g / 64, ng = K / g;
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  float f[2][2][8];
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) { f[m][n][i] = 0.0f; }
    }
  }
#pragma clang loop unroll(disable)
  for (int gi = 0; gi < ng; ++gi) {
    // This group's scales first: in flight under its multiplies.
    const device float* qg = QS + (long)gi * qld;
    const device float* wg = WS + (long)gi * wld;
    float sa[4], sb[8];
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
        const int row = m * 16 + r * 8 + o.y;
        sa[m * 2 + r] = FM || row < rows ? qg[row] : 0.0f;
      }
    }
#pragma clang loop unroll(full)
    for (int n = 0; n < 2; ++n) {
      const int c0 = n * 16 + o.x;
      if (FN || c0 + 3 < cols) {
        const float4 v = *reinterpret_cast<const device float4*>(wg + c0);
        sb[n * 4 + 0] = v.x;
        sb[n * 4 + 1] = v.y;
        sb[n * 4 + 2] = v.z;
        sb[n * 4 + 3] = v.w;
      } else {
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          sb[n * 4 + c] = c0 + c < cols ? wg[c0 + c] : 0.0f;
        }
      }
    }
    vec<int32_t, 8> acc[2][2];
    vi8_group_<FM, FN>(acc, A, B, K, gi * g, spg, rows, cols, o, op);
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
        for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            const float sc = sa[m * 2 + r] * sb[n * 4 + c];
            thread float& v = f[m][n][r * 4 + c];
            v = metal::fma((float)acc[m][n][r * 4 + c], sc, v);
          }
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (int m = 0; m < 2; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      const int row = m * 16 + r * 8 + o.y;
      if (!FM && row >= rows) { continue; }
      device VPIPE_ELT* yr = Y + (long)row * ldy;
#pragma clang loop unroll(full)
      for (int n = 0; n < 2; ++n) {
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          const int nn = n * 16 + o.x + c;
          if (FN || nn < cols) { yr[nn] = (VPIPE_ELT)f[m][n][r * 4 + c]; }
        }
      }
    }
  }
}

template <int WM, int WN>
static inline void vidu_i8_nax_impl(
    const device char* q, const device float* qs, const device char* w,
    const device float* ws, device VPIPE_ELT* y,
    constant ViduI8GemmParams& p, uint3 tgid, ushort sgid, ushort lane)
{
  constexpr int BM = 32 * WM, BN = 32 * WN;
  const int m0 = (int)tgid.y * BM, n0 = (int)tgid.x * BN;
  if (m0 >= p.m || n0 >= p.n) { return; }
  const int sm0 = m0 + (int)(sgid / WN) * 32;
  const int sn0 = n0 + (int)(sgid % WN) * 32;
  // A simdgroup wholly past the last row or column keeps running (with
  // nothing live): it must meet its threadgroup's barriers.
  const int rows = min(32, p.m - sm0), cols = min(32, p.n - sn0);
  const device char* A = q + (int64_t)min(sm0, p.m - 1) * p.k;
  const device char* B = w + (int64_t)min(sn0, p.n - 1) * p.k;
  device VPIPE_ELT* Y = y + (long)sm0 * p.ldy + sn0;
  const bool fm = ((int)tgid.y + 1) * BM <= p.m;
  const bool fn = ((int)tgid.x + 1) * BN <= p.n;
  if (fm && fn) {
    vidu_i8_nax_body<true, true>(A, B, qs + sm0, ws + sn0, Y, p.k, p.g,
                                 p.m, p.n, p.ldy, rows, cols, lane);
  } else {
    vidu_i8_nax_body<false, false>(A, B, qs + sm0, ws + sn0, Y, p.k, p.g,
                                   p.m, p.n, p.ldy, rows, cols, lane);
  }
}

#define VIDU_I8_NAX(NAME, WM, WN)                                         \
  [[kernel, max_total_threads_per_threadgroup(32 * WM * WN)]]            \
  void NAME(                                                             \
      const device char*  q  [[buffer(0)]],                              \
      const device float* qs [[buffer(1)]],                              \
      const device char*  w  [[buffer(2)]],                              \
      const device float* ws [[buffer(3)]],                              \
      device VPIPE_ELT*   y  [[buffer(4)]],                              \
      constant ViduI8GemmParams& p [[buffer(5)]],                        \
      uint3 tgid  [[threadgroup_position_in_grid]],                      \
      ushort sgid [[simdgroup_index_in_threadgroup]],                    \
      ushort lane [[thread_index_in_simdgroup]])                         \
  {                                                                      \
    vidu_i8_nax_impl<WM, WN>(q, qs, w, ws, y, p, tgid, sgid, lane);      \
  }

VIDU_I8_NAX(vidu_i8_nax_m64, 2, 2)

// ---- the MoE router's logits -------------------------------------------
//
// Plane rk, [rows, E] f32 = feat[:, rk KR .. (rk + 1) KR) x gate[rk]^T:
// each rank's f32 dot of the GELU features with its gate rows -- the
// reference's F.linear(features.float(), gate.float()) a rank. The f32
// features come as three bf16 parts, hi + mid + lo (vidu_gelu_split: all
// 24 bits), the three products accumulated in one f32 tile; vidu_router_
// topk sums the planes in rank order as its all-reduce does. KR is the
// static contraction (1024, the release's).
//   0:hi [rows, R KR] 1:gate [R, E, KR] 2:planes f32 [R, rows, E]
//   3:F (R KR) 4:E 5:rows 6:mid | lo, each [rows, R KR]
//   dispatch {ceil(E / 64) * 128, ceil(rows / 64), R}, tg {128}
// MEASURED (router_picks_as_the_restatement, the forced weights from f64):
// hi alone ~1e-2, hi + lo 1.2e-5 (16 bits of the feature: ~3e-5 of a
// logit over 4096 terms), the one-kernel router's f32 1.0e-6; summing
// 32- to 256-deep pieces of the unit's accumulation in f32 changed nothing.
template <int KC>
static inline void vidu_router_logits_impl(
    const device VPIPE_ELT* x, const device VPIPE_ELT* gate,
    device float* y, int F, int N, int M, const device VPIPE_ELT* lo,
    uint3 tgid)
{
  using TX = tensor<device VPIPE_ELT, dextents<int32_t, 2>, tensor_inline>;
  using TF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
  const int rk = (int)tgid.z;
  const int m0 = (int)tgid.y * 64, n0 = (int)tgid.x * 64;
  if (m0 >= M || n0 >= N) { return; }
  TX tX(const_cast<device VPIPE_ELT*>(x), dextents<int32_t, 2>(F, M));
  TX tM(const_cast<device VPIPE_ELT*>(lo), dextents<int32_t, 2>(F, M));
  TX tL(const_cast<device VPIPE_ELT*>(lo) + (int64_t)F * M,
        dextents<int32_t, 2>(F, M));
  TX tW(const_cast<device VPIPE_ELT*>(gate) + (int64_t)rk * N * KC,
        dextents<int32_t, 2>(KC, N));
  TF tY(y + (int64_t)rk * M * N, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(
      64, 64, KC, /*transpose_left=*/false, /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mX = tX.slice(rk * KC, m0);
  auto mM = tM.slice(rk * KC, m0);
  auto mL = tL.slice(rk * KC, m0);
  auto mW = tW.slice(0, n0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(mX), decltype(mW), float>();
  for (auto it = cT.begin(); it != cT.end(); ++it) { *it = 0.0f; }
  op.run(mX, mW, cT);
  op.run(mM, mW, cT);
  op.run(mL, mW, cT);
  auto mY = tY.slice(n0, m0);
  cT.store(mY);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void vidu_router_logits_nax_k1024(
    const device VPIPE_ELT* x    [[buffer(0)]],
    const device VPIPE_ELT* gate [[buffer(1)]],
    device float*           y    [[buffer(2)]],
    constant int&           F    [[buffer(3)]],
    constant int&           N    [[buffer(4)]],
    constant int&           M    [[buffer(5)]],
    const device VPIPE_ELT* lo   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  vidu_router_logits_impl<1024>(x, gate, y, F, N, M, lo, tgid);
}

#endif  // __HAVE_TENSOR__
