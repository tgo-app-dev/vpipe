// Vidu-S3 Pro's W4A8 projections (generative-models/vidu-s3/): the
// activation quantizer and the GEMM, dense and grouped (routed experts).
//
// THE FORMAT (the release's quantized.py / triton_ops/w4a8.py, read as
// data): a weight row of K inputs is padded to Kp = ceil(K / 128) * 128
// and stored as Kp / 2 bytes, column k in byte (k / 128) * 64 + k % 64 --
// the LOW nibble for the first 64 columns of a 128-block, the HIGH for the
// next 64. A nibble is sign-magnitude (bit 3 the sign); its magnitude times
// the row's u8 scale of its 16 columns (gs [N, Kp / 16]) is the weight as
// an INT8 code (the release's scales keep it <= 127; it is cast to int8
// as the reference casts it, so a larger one would wrap identically). The
// activation is x * inv_smooth[k] in f32, quantized per row: scale =
// max(amax, 1e-8) * (1 / 127), q = rint(v / scale) (IEEE division, ties to
// even), clamped to +-127. out = (float(int32 sum) * row_scale) *
// channel_scale[n], rounded once to the element type.
//
// SEGMENTS: the release stores these checkpoints for 4-way tensor
// parallelism. A row-split projection's K is four slabs, each with its
// own weights, scales and smoothing; each rank quantizes ITS slab with its
// own row scale and the four partials are summed. Here a row carries one
// scale per segment and the GEMM sums the segments' f32 products before
// the one rounding (the release rounds each partial to bf16 and sums
// those). A column-split projection is one segment over the concatenated
// ranks; its rows are addressed through `nr` (the rows a rank holds) so a
// grouped weight stored [rank, expert, rows, bytes] is read in place.
//
// THE SIMDGROUP ROUTE (every GPU): the int8 codes are exact in half and a
// product of two exact in f32; the simdgroup MMA accumulates in f32, exact
// below 2^24, so the f32 tile is flushed into an int32 tile every 1024 of
// K (at most 1024 * 127 * 127 < 2^24). The sum is therefore the int32 sum
// the reference's int8 dot computes, bit for bit.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif
#define MLX_MTL_CONST static constant constexpr const
#define SIMD_SIZE 32

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT bfloat
#endif

typedef bfloat bfloat16_t;
#include "mlx/backend/metal/kernels/complex.h"
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"
#include "quant/vidu_w4a8.h"

// ---- activation quantizer -------------------------------------------
//
// One threadgroup a (row, segment). A row is read from x at row
// srow[row] (or row itself when srow is unused), its segment s from
// columns [s * ks_in, s * ks_in + k); the smoothing of expert e from
// inv + e * inv_e + s * inv_s. A row whose source or expert is negative
// (a pad slot of the sorted experts) quantizes to zeros with scale 0.
struct ViduQuantParams {
  int  rows;
  int  k;        // real inputs a segment (<= ks)
  int  ks;       // padded inputs a segment (a multiple of 128)
  int  nseg;
  long ldx;      // x's row stride, elements
  int  ks_in;    // x's columns a segment (segment s starts at s * ks_in)
  int  gather;   // 1: source row = srow[row]
  int  grouped;  // 1: expert = tile2e[row / maxm]
  int  maxm;
  long inv_e;    // inv_smooth's expert stride, floats
  long inv_s;    // ... segment stride, floats
};

constant constexpr float kViduInv127 = 0.007874015718698502f;  // f32(1/127)

kernel void vidu_w4a8_quant(
    const device VPIPE_ELT* x      [[buffer(0)]],
    const device float*     inv    [[buffer(1)]],
    device char*            q      [[buffer(2)]],  // [rows, nseg * ks]
    device float*           rs     [[buffer(3)]],  // [rows, nseg]
    const device int*       srow   [[buffer(4)]],
    const device int*       tile2e [[buffer(5)]],
    constant ViduQuantParams& p    [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  const uint tpg = tpg2.x;
  const int row = (int)tg.x, seg = (int)tg.y;
  if (row >= p.rows || seg >= p.nseg) { return; }
  device char* qr = q + (long)row * p.nseg * p.ks + (long)seg * p.ks;
  int src = row, e = 0;
  if (p.gather) { src = srow[row]; }
  if (p.grouped) { e = tile2e[row / p.maxm]; }
  if (src < 0 || e < 0) {
    for (int c = (int)tid; c < p.ks; c += (int)tpg) { qr[c] = 0; }
    if (tid == 0) { rs[(long)row * p.nseg + seg] = 0.0f; }
    return;
  }
  const device VPIPE_ELT* xr =
      x + (long)src * p.ldx + (long)seg * p.ks_in;
  const device float* ir = inv + (long)e * p.inv_e + (long)seg * p.inv_s;
  float amax = 0.0f;
  for (int c = (int)tid; c < p.k; c += (int)tpg) {
    amax = max(amax, fabs((float)xr[c] * ir[c]));
  }
  threadgroup float part[32];
  amax = simd_max(amax);
  if (lane == 0) { part[sgid] = amax; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nsg = (tpg + 31) / 32;
  if (sgid == 0) {
    float a = lane < nsg ? part[lane] : 0.0f;
    a = simd_max(a);
    if (lane == 0) { part[0] = a; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = max(part[0], 1.0e-8f) * kViduInv127;
  for (int c = (int)tid; c < p.ks; c += (int)tpg) {
    float v = 0.0f;
    if (c < p.k) {
      v = metal::rint(metal::precise::divide((float)xr[c] * ir[c], scale));
      v = clamp(v, -127.0f, 127.0f);
    }
    qr[c] = (char)(int)v;
  }
  if (tid == 0) { rs[(long)row * p.nseg + seg] = scale; }
}

// ---- GEMM ------------------------------------------------------------
//
// ViduGemmParams, the fold and the epilogue: quant/vidu_w4a8.h.

template <int BM, int BN, int WM, int WN>
METAL_FUNC void vidu_w4a8_gemm_impl(
    const device char*  q,
    const device float* rs,
    const device uchar* w,
    const device uchar* gs,
    const device float* cs,
    device VPIPE_ELT*   y,
    const device int*   tile2e,
    constant ViduGemmParams& p,
    threadgroup half*   Xs,
    threadgroup half*   Ws,
    uint3 tgp, uint lid, uint sgid, uint lane)
{
  // A 64-deep step is one nibble of 64 stored bytes: step t reads bytes
  // (t / 2) * 64 .. + 64 of the row, the low nibble on even steps.
  constexpr int BK = 64;
  constexpr int LD = BK + 8;
  constexpr int NT = WM * WN * 32;
  constexpr int FLUSH = 16;   // steps between int32 flushes (1024 of K)
  using mma_t = mlx::steel::BlockMMA<half, half, BM, BN, BK, WM, WN, false,
                                     true, LD, LD, float>;
  constexpr int TM = mma_t::TM, TN = mma_t::TN;
  const int m0 = (int)tgp.y * BM, n0 = (int)tgp.x * BN;
  int e = 0;
  if (p.grouped) {
    e = tile2e[tgp.y];
    if (e < 0) { return; }
  } else if (m0 >= p.m) {
    return;
  }
  if (n0 >= p.n) { return; }
  const long qld = (long)p.nseg * p.ks;
  const int kt = p.ks / BK;
  const int rowb = p.ks / 2, rowg = p.ks / 16;

  mma_t mma(sgid, lane);
  float fsum[TM * TN * 2];
  for (int i = 0; i < TM * TN * 2; ++i) { fsum[i] = 0.0f; }

  // A: BM rows x 64 codes; B: BN rows x 64 codes (64 bytes, one nibble).
  constexpr int APT = BM * BK / NT;
  constexpr int ATR = BK / APT;
  const int a_row = (int)lid / ATR, a_col = ((int)lid % ATR) * APT;
  constexpr int BPT = BN * BK / NT;
  constexpr int BTR = BK / BPT;
  const int b_row = (int)lid / BTR, b_col = ((int)lid % BTR) * BPT;
  const int bn = n0 + b_row;
  long wrow = 0, grow = 0;
  if (bn < p.n) {
    const int r = bn / p.nr, nl = bn - r * p.nr;
    wrow = (long)r * p.w_r + (long)e * p.w_e + (long)nl * rowb;
    grow = (long)r * p.g_r + (long)e * p.g_e + (long)nl * rowg;
  }

  for (int s = 0; s < p.nseg; ++s) {
    int iacc[TM * TN * 2];
    for (int i = 0; i < TM * TN * 2; ++i) { iacc[i] = 0; }
    for (int t = 0; t < kt; ++t) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        const int am = m0 + a_row;
        threadgroup half* xd = Xs + a_row * LD + a_col;
        if (p.grouped || am < p.m) {
          const device char* qs = q + (long)am * qld + (long)s * p.ks
                                  + t * BK + a_col;
          for (int j = 0; j < APT; j += 4) {
            const char4 v = *(const device char4*)(qs + j);
            xd[j + 0] = (half)v.x; xd[j + 1] = (half)v.y;
            xd[j + 2] = (half)v.z; xd[j + 3] = (half)v.w;
          }
        } else {
          for (int j = 0; j < APT; ++j) { xd[j] = 0.0h; }
        }
      }
      {
        threadgroup half* wd = Ws + b_row * LD + b_col;
        if (bn < p.n) {
          const int sh = (t & 1) * 4;
          const device uchar* wb = w + (long)s * p.w_s + wrow
                                   + (t >> 1) * 64 + b_col;
          // The 16 codes of a scale: step t covers groups 4t .. 4t + 3.
          const device uchar* gb = gs + (long)s * p.g_s + grow + t * 4;
          for (int j = 0; j < BPT; j += 4) {
            const uchar4 v = *(const device uchar4*)(wb + j);
            const int gv = (int)gb[(b_col + j) / 16];
            for (int u = 0; u < 4; ++u) {
              const int nib = ((int)v[u] >> sh) & 15;
              const int mag = (nib & 7) * gv;
              wd[j + u] = (half)(int)(char)((nib & 8) ? -mag : mag);
            }
          }
        } else {
          for (int j = 0; j < BPT; ++j) { wd[j] = 0.0h; }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma.mma(Xs, Ws);
      if ((t % FLUSH) == FLUSH - 1 || t == kt - 1) {
        for (int i = 0; i < TM; ++i) {
          for (int j = 0; j < TN; ++j) {
            thread auto& f = mma.Ctile.frag_at(i, j);
            iacc[(i * TN + j) * 2 + 0] += (int)f[0];
            iacc[(i * TN + j) * 2 + 1] += (int)f[1];
            f[0] = 0.0f;
            f[1] = 0.0f;
          }
        }
      }
    }
    // Fold this segment: (acc * row scale) * channel scale, in f32.
    for (int i = 0; i < TM; ++i) {
      const int mm = m0 + mma.sm + i * mma_t::TM_stride;
      const bool mok = p.grouped || mm < p.m;
      const float r = mok ? rs[(long)mm * p.nseg + s] : 0.0f;
      for (int j = 0; j < TN; ++j) {
        for (int u = 0; u < 2; ++u) {
          const int nn = n0 + mma.sn + j * mma_t::TN_stride + u;
          if (nn >= p.n) { continue; }
          const int rk = nn / p.nr, nl = nn - rk * p.nr;
          const float c = cs[(long)s * p.c_s + (long)rk * p.c_r
                             + (long)e * p.c_e + nl];
          thread float& f = fsum[(i * TN + j) * 2 + u];
          f = vidu_fold_(f, iacc[(i * TN + j) * 2 + u], r, c);
        }
      }
    }
  }

  for (int i = 0; i < TM; ++i) {
    const int mm = m0 + mma.sm + i * mma_t::TM_stride;
    if (!p.grouped && mm >= p.m) { continue; }
    for (int j = 0; j < TN; ++j) {
      for (int u = 0; u < 2; ++u) {
        const int nn = n0 + mma.sn + j * mma_t::TN_stride + u;
        if (nn >= p.n) { continue; }
        y[(long)mm * p.ldy + nn] =
            vidu_epi_<VPIPE_ELT>(fsum[(i * TN + j) * 2 + u], p.epi);
      }
    }
  }
}

#define VIDU_W4A8_GEMM(name, BM, BN, WM, WN)                               \
  kernel void name(                                                        \
      const device char*  q      [[buffer(0)]],                            \
      const device float* rs     [[buffer(1)]],                            \
      const device uchar* w      [[buffer(2)]],                            \
      const device uchar* gs     [[buffer(3)]],                            \
      const device float* cs     [[buffer(4)]],                            \
      device VPIPE_ELT*   y      [[buffer(5)]],                            \
      const device int*   tile2e [[buffer(6)]],                            \
      constant ViduGemmParams& p [[buffer(7)]],                            \
      uint3 tgp  [[threadgroup_position_in_grid]],                         \
      uint  lid  [[thread_index_in_threadgroup]],                          \
      uint  sgid [[simdgroup_index_in_threadgroup]],                       \
      uint  lane [[thread_index_in_simdgroup]])                            \
  {                                                                        \
    threadgroup half Xs[BM * (64 + 8)];                                   \
    threadgroup half Ws[BN * (64 + 8)];                                   \
    vidu_w4a8_gemm_impl<BM, BN, WM, WN>(q, rs, w, gs, cs, y, tile2e, p,    \
                                        Xs, Ws, tgp, lid, sgid, lane);     \
  }

VIDU_W4A8_GEMM(vidu_w4a8_gemm_m32, 32, 64, 2, 2)
VIDU_W4A8_GEMM(vidu_w4a8_gemm_m64, 64, 64, 2, 2)

// ======================================================================
// THE REFINER'S W8A8 (models/dense_refiner.py, triton_ops/int8.py and
// refiner_swiglu.py, read as data): int8 weights [N, K] with an f32 scale
// per (row, group of G inputs) -- G 64 for q | k | v, the output
// projection and fc2, 128 for fc1 -- and the input quantized per (row,
// group): scale = max(amax, 1e-6) * f32(1 / 127), q = rint(v / scale)
// (IEEE division, ties to even), clamped to +-127. The GEMM folds group
// after group, in order: acc = fma(f32(int dot of the group), a_scale *
// w_scale, acc) -- the int dot exact in the f32 MMA (G * 127 * 127 <
// 2^24), the scale product rounded once -- and rounds acc once to the
// element type.

// ---- the per-group activation quantizer -------------------------------
//
// One simdgroup a (row, group); a threadgroup 8 groups of a row. `swiglu`
// reads the row as [gate | up] (fc1's output, `f` columns each) and
// quantizes silu(gate) * up, in f32 (the release rounds it to bf16 first;
// this port keeps the f32 value -- its fp32 arithmetic).
//   0:x 1:q char [rows, k] 2:s f32 [rows, k / g] 3:params
//   grid (256 * ceil(k / g / 8), rows), threadgroup (256, 1)
struct ViduI8QuantParams {
  int  rows;
  int  k;        // inputs a row (the quantized width)
  int  g;        // the group: 32, 64 or 128
  long ldx;      // x's row stride, elements
  int  swiglu;   // 1: silu(x[c]) * x[f + c]
  int  f;
};

// GM: the scales written group-major, [k / g, rows] (the matrix-core
// GEMM's layout: a lane's rows of one group a stride apart, not k / g).
template <bool GM>
METAL_FUNC void vidu_i8_quant_impl(
    const device VPIPE_ELT* x, device char* q, device float* s,
    constant ViduI8QuantParams& p, uint2 tg, uint sgid, uint lane)
{
  const int ng = p.k / p.g;
  const int gi = (int)tg.x * 8 + (int)sgid, row = (int)tg.y;
  if (gi >= ng || row >= p.rows) { return; }
  const device VPIPE_ELT* xr = x + (long)row * p.ldx;
  const int per = p.g / 32;
  float v[4];
  float amax = 0.0f;
  for (int i = 0; i < per; ++i) {
    const int c = gi * p.g + (int)lane + 32 * i;
    float a = (float)xr[c];
    if (p.swiglu) {
      const float gate = a;
      const float up = (float)xr[p.f + c];
      a = metal::precise::divide(gate, 1.0f + metal::precise::exp(-gate))
          * up;
    }
    v[i] = a;
    amax = max(amax, fabs(a));
  }
  amax = simd_max(amax);
  const float scale = max(amax, 1.0e-6f) * kViduInv127;
  device char* qr = q + (long)row * p.k;
  for (int i = 0; i < per; ++i) {
    const int c = gi * p.g + (int)lane + 32 * i;
    const float r = clamp(metal::rint(metal::precise::divide(v[i], scale)),
                          -127.0f, 127.0f);
    qr[c] = (char)(int)r;
  }
  if (lane == 0) {
    s[GM ? (long)gi * p.rows + row : (long)row * ng + gi] = scale;
  }
}

#define VIDU_I8_QUANT(NAME, GM)                                           \
  kernel void NAME(                                                      \
      const device VPIPE_ELT* x [[buffer(0)]],                           \
      device char*            q [[buffer(1)]],                           \
      device float*           s [[buffer(2)]],                           \
      constant ViduI8QuantParams& p [[buffer(3)]],                       \
      uint2 tg   [[threadgroup_position_in_grid]],                       \
      uint  sgid [[simdgroup_index_in_threadgroup]],                     \
      uint  lane [[thread_index_in_simdgroup]])                          \
  {                                                                      \
    vidu_i8_quant_impl<GM>(x, q, s, p, tg, sgid, lane);                  \
  }
VIDU_I8_QUANT(vidu_i8_quant, false)
VIDU_I8_QUANT(vidu_i8_quant_gm, true)

// ---- the groupwise GEMM ------------------------------------------------
//
// y[m, n] = round(acc) over the K / G groups as above; the codes are
// exact in half, the simdgroup MMA sums a group's products in f32 exactly
// (G <= 512), and the fold runs after each group's last 64-deep step.
//   0:q char [m, k] 1:qs f32 [m, k / g] 2:w char [n, k] 3:ws f32
//   [n, k / g] 4:y 5:params   grid (ceil(n / BN), ceil(m / BM)) tiles
template <int BM, int BN, int WM, int WN>
METAL_FUNC void vidu_i8_gemm_impl(
    const device char*  q,
    const device float* qs,
    const device char*  w,
    const device float* ws,
    device VPIPE_ELT*   y,
    constant ViduI8GemmParams& p,
    threadgroup half*   Xs,
    threadgroup half*   Ws,
    uint3 tgp, uint lid, uint sgid, uint lane)
{
  constexpr int BK = 64;
  constexpr int LD = BK + 8;
  constexpr int NT = WM * WN * 32;
  using mma_t = mlx::steel::BlockMMA<half, half, BM, BN, BK, WM, WN, false,
                                     true, LD, LD, float>;
  constexpr int TM = mma_t::TM, TN = mma_t::TN;
  const int m0 = (int)tgp.y * BM, n0 = (int)tgp.x * BN;
  if (m0 >= p.m || n0 >= p.n) { return; }
  const int kt = p.k / BK, spg = p.g / BK, ng = p.k / p.g;

  mma_t mma(sgid, lane);
  float acc[TM * TN * 2];
  for (int i = 0; i < TM * TN * 2; ++i) { acc[i] = 0.0f; }

  constexpr int APT = BM * BK / NT;
  constexpr int ATR = BK / APT;
  const int a_row = (int)lid / ATR, a_col = ((int)lid % ATR) * APT;
  constexpr int BPT = BN * BK / NT;
  constexpr int BTR = BK / BPT;
  const int b_row = (int)lid / BTR, b_col = ((int)lid % BTR) * BPT;
  const int am = m0 + a_row, bn = n0 + b_row;

  for (int t = 0; t < kt; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup half* xd = Xs + a_row * LD + a_col;
      if (am < p.m) {
        const device char* qa = q + (long)am * p.k + t * BK + a_col;
        for (int j = 0; j < APT; j += 4) {
          const char4 v = *(const device char4*)(qa + j);
          xd[j + 0] = (half)v.x; xd[j + 1] = (half)v.y;
          xd[j + 2] = (half)v.z; xd[j + 3] = (half)v.w;
        }
      } else {
        for (int j = 0; j < APT; ++j) { xd[j] = 0.0h; }
      }
    }
    {
      threadgroup half* wd = Ws + b_row * LD + b_col;
      if (bn < p.n) {
        const device char* wb = w + (long)bn * p.k + t * BK + b_col;
        for (int j = 0; j < BPT; j += 4) {
          const char4 v = *(const device char4*)(wb + j);
          wd[j + 0] = (half)v.x; wd[j + 1] = (half)v.y;
          wd[j + 2] = (half)v.z; wd[j + 3] = (half)v.w;
        }
      } else {
        for (int j = 0; j < BPT; ++j) { wd[j] = 0.0h; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma.mma(Xs, Ws);
    if ((t + 1) % spg == 0) {
      const int gi = t / spg;
      for (int i = 0; i < TM; ++i) {
        const int mm = m0 + mma.sm + i * mma_t::TM_stride;
        const float a = mm < p.m ? qs[(long)mm * ng + gi] : 0.0f;
        for (int j = 0; j < TN; ++j) {
          thread auto& f = mma.Ctile.frag_at(i, j);
          for (int u = 0; u < 2; ++u) {
            const int nn = n0 + mma.sn + j * mma_t::TN_stride + u;
            const float b = nn < p.n ? ws[(long)nn * ng + gi] : 0.0f;
            const float sc = a * b;
            thread float& r = acc[(i * TN + j) * 2 + u];
            r = metal::fma((float)f[u], sc, r);
            f[u] = 0.0f;
          }
        }
      }
    }
  }

  for (int i = 0; i < TM; ++i) {
    const int mm = m0 + mma.sm + i * mma_t::TM_stride;
    if (mm >= p.m) { continue; }
    for (int j = 0; j < TN; ++j) {
      for (int u = 0; u < 2; ++u) {
        const int nn = n0 + mma.sn + j * mma_t::TN_stride + u;
        if (nn >= p.n) { continue; }
        y[(long)mm * p.ldy + nn] = (VPIPE_ELT)acc[(i * TN + j) * 2 + u];
      }
    }
  }
}

#define VIDU_I8_GEMM(name, BM, BN, WM, WN)                                 \
  kernel void name(                                                        \
      const device char*  q  [[buffer(0)]],                                \
      const device float* qs [[buffer(1)]],                                \
      const device char*  w  [[buffer(2)]],                                \
      const device float* ws [[buffer(3)]],                                \
      device VPIPE_ELT*   y  [[buffer(4)]],                                \
      constant ViduI8GemmParams& p [[buffer(5)]],                          \
      uint3 tgp  [[threadgroup_position_in_grid]],                         \
      uint  lid  [[thread_index_in_threadgroup]],                          \
      uint  sgid [[simdgroup_index_in_threadgroup]],                       \
      uint  lane [[thread_index_in_simdgroup]])                            \
  {                                                                        \
    threadgroup half Xs[BM * (64 + 8)];                                   \
    threadgroup half Ws[BN * (64 + 8)];                                   \
    vidu_i8_gemm_impl<BM, BN, WM, WN>(q, qs, w, ws, y, p, Xs, Ws, tgp,     \
                                      lid, sgid, lane);                    \
  }

VIDU_I8_GEMM(vidu_i8_gemm_m32, 32, 64, 2, 2)
VIDU_I8_GEMM(vidu_i8_gemm_m64, 64, 64, 2, 2)

// ======================================================================
// THE REFINER'S LATENT UPSCALER CONVOLUTIONS (modules/refiner.py
// LatentUpscaler, read as data): Conv3d(k 3, pad 1) and, per frame,
// Conv2d(k 3, pad 1) over f32 activations kept CHANNEL-LAST [T, H, W, C]
// -- an implicit GEMM: each operand element is read where it lies (zero
// past the frame or the clip; Conv3d pads time with zeros) and rounded
// to half for the MMA, the products summed in f32, the bias (and an
// optional addend) added in f32. Rounding both operands to half is what
// the release's convolutions get on its GPUs (cuDNN's TF32, ten mantissa
// bits) wherever the values are half-normal.
//   0:x f32 [T * H * W, cin] 1:w half [cout, kp] (k = ((dt * 3 + dy) *
//   3 + dx) * cin + c, zero-padded to kp) 2:b f32 [cout] 3:add f32
//   [m, cout] 4:y f32 [m, cout] 5:params
struct ViduConvParams {
  int t, h, w;
  int cin, cout;
  int kt;       // 3 (Conv3d) or 1 (Conv2d, per frame)
  int k;        // kt * 9 * cin
  int kp;       // k padded to a multiple of 64
  int m;        // t * h * w
  int add;      // 1: y += add
};

template <int BM, int BN, int WM, int WN>
METAL_FUNC void vidu_conv_impl(
    const device float* x,
    const device half*  w,
    const device float* b,
    const device float* add,
    device float*       y,
    constant ViduConvParams& p,
    threadgroup half*   Xs,
    threadgroup half*   Ws,
    uint3 tgp, uint lid, uint sgid, uint lane)
{
  constexpr int BK = 64;
  constexpr int LD = BK + 8;
  constexpr int NT = WM * WN * 32;
  using mma_t = mlx::steel::BlockMMA<half, half, BM, BN, BK, WM, WN, false,
                                     true, LD, LD, float>;
  constexpr int TM = mma_t::TM, TN = mma_t::TN;
  const int m0 = (int)tgp.y * BM, n0 = (int)tgp.x * BN;
  if (m0 >= p.m || n0 >= p.cout) { return; }
  const int kt = p.kp / BK;
  mma_t mma(sgid, lane);

  constexpr int APT = BM * BK / NT;
  constexpr int ATR = BK / APT;
  const int a_row = (int)lid / ATR, a_col = ((int)lid % ATR) * APT;
  constexpr int BPT = BN * BK / NT;
  constexpr int BTR = BK / BPT;
  const int b_row = (int)lid / BTR, b_col = ((int)lid % BTR) * BPT;
  const int am = m0 + a_row, bn = n0 + b_row;
  const int hw = p.h * p.w;
  const int at = am / hw, ay = (am % hw) / p.w, ax = am % p.w;

  for (int t = 0; t < kt; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup half* xd = Xs + a_row * LD + a_col;
      int k = t * BK + a_col;
      int tap = k / p.cin, c = k - tap * p.cin;
      for (int j = 0; j < APT; ++j, ++k) {
        float v = 0.0f;
        if (am < p.m && k < p.k) {
          const int dt = p.kt == 3 ? tap / 9 - 1 : 0;
          const int r9 = tap % 9;
          const int st = at + dt, sy = ay + r9 / 3 - 1, sx = ax + r9 % 3 - 1;
          if (st >= 0 && st < p.t && sy >= 0 && sy < p.h && sx >= 0 &&
              sx < p.w) {
            v = x[((long)(st * p.h + sy) * p.w + sx) * p.cin + c];
          }
        }
        xd[j] = (half)v;
        if (++c == p.cin) { c = 0; ++tap; }
      }
    }
    {
      threadgroup half* wd = Ws + b_row * LD + b_col;
      if (bn < p.cout) {
        const device half* wb = w + (long)bn * p.kp + t * BK + b_col;
        for (int j = 0; j < BPT; ++j) { wd[j] = wb[j]; }
      } else {
        for (int j = 0; j < BPT; ++j) { wd[j] = 0.0h; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma.mma(Xs, Ws);
  }

  for (int i = 0; i < TM; ++i) {
    const int mm = m0 + mma.sm + i * mma_t::TM_stride;
    if (mm >= p.m) { continue; }
    for (int j = 0; j < TN; ++j) {
      thread auto& f = mma.Ctile.frag_at(i, j);
      for (int u = 0; u < 2; ++u) {
        const int nn = n0 + mma.sn + j * mma_t::TN_stride + u;
        if (nn >= p.cout) { continue; }
        float v = (float)f[u] + b[nn];
        if (p.add) { v += add[(long)mm * p.cout + nn]; }
        y[(long)mm * p.cout + nn] = v;
      }
    }
  }
}

kernel void vidu_conv_m64(
    const device float* x   [[buffer(0)]],
    const device half*  w   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    const device float* add [[buffer(3)]],
    device float*       y   [[buffer(4)]],
    constant ViduConvParams& p [[buffer(5)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup half Xs[64 * (64 + 8)];
  threadgroup half Ws[64 * (64 + 8)];
  vidu_conv_impl<64, 64, 2, 2>(x, w, b, add, y, p, Xs, Ws, tgp, lid, sgid,
                               lane);
}
