// qwen_moe_native.metal -- a Qwen MoE's routed experts (Qwen3.8-Flash-
// Next's llama.cpp GGUFs) run from their own blocks, as the expert cache
// holds them: a slot's gate, up and down slabs as the file has them, each
// row's 32-value sub-blocks read by ops/ggml_native.h. The affine gathers'
// and grouped GEMMs' contracts (affine_qmv.metal, the steel grouped twins):
// act[p, I] = silu(gate . x) * (up . x), part[p, H] = down . act, unweighted
// (the combine weighs them), f32 sums rounded to the element type once.
//
// Element type: half by default, -DVPIPE_ELT=bfloat for the bf16 library.

#include <metal_stdlib>
using namespace metal;

#include "ops/ggml_native.h"
#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif
#define MLX_MTL_CONST static constant constexpr const
#define SIMD_SIZE 32
typedef bfloat bfloat16_t;
#include "mlx/backend/metal/kernels/complex.h"
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT T;

using namespace ggml_native;

inline float qn_dot32(thread const float* w, const device T* x)
{
  const device vec<T, 4>* xp = (const device vec<T, 4>*)x;
  float s = 0.0f;
  for (int q = 0; q < 8; ++q) {
    const float4 y = float4(xp[q]);
    s += dot(float4(w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]), y);
  }
  return s;
}

// ---- a decode's or a verify's pairs: one pair a threadgroup column, a lane
// a sub-block, 2 rows a simdgroup, 4 simdgroups.
// grid {32, ceil(I / 8) * 4, pairs}, tg {32, 4, 1}.
kernel void qwen_native_gather_swiglu(
    const device uchar* wg [[buffer(0)]],    // the pools: gate slabs
    const device uchar* wu [[buffer(1)]],    // up slabs
    const device ulong* tab [[buffer(2)]],
    const device T* x [[buffer(3)]],         // [M, H]
    device T* act [[buffer(4)]],             // [np, I]
    const device int* slot [[buffer(5)]],    // [np]
    constant int& H [[buffer(6)]], constant int& I [[buffer(7)]],
    constant int& topk [[buffer(8)]], constant uint& tg_ [[buffer(9)]],
    constant uint& tu [[buffer(10)]], constant long& cwg [[buffer(11)]],
    constant long& cwu [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int p = (int)tg.z;
  const long e = slot[p];
  const int f0 = ((int)tg.y * 4 + (int)sg) * 2;
  const long rg = row_bytes(tg_, H), ru = row_bytes(tu, H);
  const device T* xr = x + (long)(p / topk) * H;
  float g[2] = {0.0f, 0.0f}, u[2] = {0.0f, 0.0f};
  for (int sb = (int)lane; sb < H / 32; sb += 32) {
    for (int r = 0; r < 2; ++r) {
      const int f = f0 + r;
      if (f >= I) { break; }
      float w[32];
      w32(tg_, wg + e * cwg + f * rg, sb, tab, w);
      g[r] += qn_dot32(w, xr + sb * 32);
      w32(tu, wu + e * cwu + f * ru, sb, tab, w);
      u[r] += qn_dot32(w, xr + sb * 32);
    }
  }
  for (int r = 0; r < 2; ++r) {
    const float gg = simd_sum(g[r]), uu = simd_sum(u[r]);
    const int f = f0 + r;
    if (lane == 0 && f < I) {
      act[(long)p * I + f] = (T)((gg / (1.0f + exp(-gg))) * uu);
    }
  }
}

// grid {32, ceil(H / 8) * 4, pairs}, tg {32, 4, 1}.
kernel void qwen_native_gather_down(
    const device uchar* wd [[buffer(0)]],
    const device ulong* tab [[buffer(1)]],
    const device T* act [[buffer(2)]],       // [np, I]
    device T* part [[buffer(3)]],            // [np, H]
    const device int* slot [[buffer(4)]],
    constant int& I [[buffer(5)]], constant int& H [[buffer(6)]],
    constant uint& td [[buffer(7)]], constant long& cwd [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int p = (int)tg.z;
  const long e = slot[p];
  const int o0 = ((int)tg.y * 4 + (int)sg) * 2;
  const long rd = row_bytes(td, I);
  const device T* ar = act + (long)p * I;
  float a[2] = {0.0f, 0.0f};
  for (int sb = (int)lane; sb < I / 32; sb += 32) {
    for (int r = 0; r < 2; ++r) {
      const int o = o0 + r;
      if (o >= H) { break; }
      float w[32];
      w32(td, wd + e * cwd + o * rd, sb, tab, w);
      a[r] += qn_dot32(w, ar + sb * 32);
    }
  }
  for (int r = 0; r < 2; ++r) {
    const float s = simd_sum(a[r]);
    const int o = o0 + r;
    if (lane == 0 && o < H) { part[(long)p * H + o] = (T)s; }
  }
}

// ---- A DECODE STEP'S AND A VERIFY'S MoE IN TWO LAUNCHES (Qwen4's GGUFs:
// the routed experts in their own blocks, the shared expert and its gate
// re-encoded w8 at the model's group) -- the w8 packs' moe_up_fused_t /
// moe_down_fused_t shape (affine_qmv.metal). The block types are function
// constants 0 / 1 / 2 (gate, up, down) where the host pins them -- the
// reader's switch then folds to the one format (Inkling 2's lesson: its
// expert gathers 1.5x) -- else read from the arguments. A row's values
// are the same whatever the rows, so a verify's rows are a decode's.
constant uint kXg [[function_constant(0)]];
constant uint kXu [[function_constant(1)]];
constant uint kXd [[function_constant(2)]];
constant bool kXgSet = is_function_constant_defined(kXg);
constant bool kXuSet = is_function_constant_defined(kXu);
constant bool kXdSet = is_function_constant_defined(kXd);

// A w8 row's 32-value sub-block `sb` against x[32 sb ..]: codes [rows, K]
// a byte each, scales and biases [rows, K / G] in the element type.
inline float qn_aw8_dot32(const device uchar* w, const device T* sc,
                          const device T* bi, const int G, const int K,
                          const long row, const int sb, const device T* x)
{
  const device uchar4* q = (const device uchar4*)(w + row * K + sb * 32);
  const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + sb * 32);
  float qs = 0.0f, xs = 0.0f;
  for (int i = 0; i < 8; ++i) {
    const float4 y = float4(xp[i]);
    qs += dot(float4(q[i]), y);
    xs += y.x + y.y + y.z + y.w;
  }
  const long gi = row * (K / G) + (sb * 32) / G;
  return (float)sc[gi] * qs + (float)bi[gi] * xs;
}

// A ROW'S SUB-BLOCK AGAINST x, without widening it value by value: the
// formats Qwen4's GGUFs keep their experts in (Q4_K, Q5_K, Q6_K, IQ4_XS,
// Q8_0) read four codes a word, the sub-block's scale and min applied to
// the code dot and x's sum once. xv: x[32 sb ..] as eight float4, xs
// their sum. Other formats widen (w32) and dot. Other sums than w32 +
// qn_dot32 -- the same values to f32 rounding.
constant constexpr float kIq4nl[16] = {-127.0f, -104.0f, -83.0f, -65.0f,
                                       -49.0f, -35.0f, -22.0f, -10.0f,
                                       1.0f,   13.0f,  25.0f,  38.0f,
                                       53.0f,  69.0f,  89.0f,  113.0f};
inline float4 qn_u4(const uint w)
{
  return float4(as_type<uchar4>(w));
}
// 16 bytes at a 2-byte boundary (Q6_K's 210-byte blocks) / an 8-byte one
// (IQ4_XS's 136-byte blocks)
inline uint4 qn_ld16_a2(const device uchar* p)
{
  const device ushort* u = (const device ushort*)p;
  uint4 r;
  for (int k = 0; k < 4; ++k) {
    r[k] = uint(u[2 * k]) | (uint(u[2 * k + 1]) << 16);
  }
  return r;
}
inline uint4 qn_ld16_a8(const device uchar* p)
{
  const device uint2* u = (const device uint2*)p;
  const uint2 a = u[0], b = u[1];
  return uint4(a.x, a.y, b.x, b.y);
}
inline float qn_ndot32(const uint t, const device uchar* row, const int sub,
                       const device ulong* tab, const thread float4* xv,
                       const float xs)
{
  const int elems = block_elems(t);
  const device uchar* b = row + (long)(sub * 32 / elems) * block_bytes(t);
  const int ib = (sub * 32 % elems) / 32;
  switch (t) {
    case kQ8_0: {
      const device packed_char4* q = (const device packed_char4*)(b + 2);
      float a = 0.0f;
      for (int i = 0; i < 8; ++i) { a += dot(float4(char4(q[i])), xv[i]); }
      return f16_at(b) * a;
    }
    case kQ4_K: {
      float sc, mn;
      scale_min_k4(ib, b + 4, sc, mn);
      const device uint4* q = (const device uint4*)(b + 16 + 32 * (ib / 2));
      const uint sh = (ib % 2) * 4;
      float a = 0.0f;
      for (int h = 0; h < 2; ++h) {
        const uint4 w = q[h];
        a += dot(qn_u4((w.x >> sh) & 0x0F0F0F0Fu), xv[4 * h + 0]);
        a += dot(qn_u4((w.y >> sh) & 0x0F0F0F0Fu), xv[4 * h + 1]);
        a += dot(qn_u4((w.z >> sh) & 0x0F0F0F0Fu), xv[4 * h + 2]);
        a += dot(qn_u4((w.w >> sh) & 0x0F0F0F0Fu), xv[4 * h + 3]);
      }
      return f16_at(b) * sc * a - f16_at(b + 2) * mn * xs;
    }
    case kQ5_K: {
      float sc, mn;
      scale_min_k4(ib, b + 4, sc, mn);
      const device uint4* q = (const device uint4*)(b + 48 + 32 * (ib / 2));
      const device uint4* qh = (const device uint4*)(b + 16);
      const uint sh = (ib % 2) * 4;
      float a = 0.0f;
      for (int h = 0; h < 2; ++h) {
        const uint4 w = q[h], u = qh[h];
        a += dot(qn_u4(((w.x >> sh) & 0x0F0F0F0Fu) |
                       (((u.x >> ib) & 0x01010101u) << 4)), xv[4 * h + 0]);
        a += dot(qn_u4(((w.y >> sh) & 0x0F0F0F0Fu) |
                       (((u.y >> ib) & 0x01010101u) << 4)), xv[4 * h + 1]);
        a += dot(qn_u4(((w.z >> sh) & 0x0F0F0F0Fu) |
                       (((u.z >> ib) & 0x01010101u) << 4)), xv[4 * h + 2]);
        a += dot(qn_u4(((w.w >> sh) & 0x0F0F0F0Fu) |
                       (((u.w >> ib) & 0x01010101u) << 4)), xv[4 * h + 3]);
      }
      return f16_at(b) * sc * a - f16_at(b + 2) * mn * xs;
    }
    case kQ6_K: {
      // 210-byte blocks: two-byte aligned, so a word is read in halves
      const int n = ib / 4, q4 = ib % 4;
      const device uchar* ql = b + 64 * n + (q4 % 2 == 1 ? 32 : 0);
      const device uchar* qh = b + 128 + 32 * n;
      const device char* sc = (const device char*)(b + 192 + 8 * n);
      const uint sl = q4 < 2 ? 0u : 4u, shh = 2u * (uint)q4;
      float a[2] = {0.0f, 0.0f}, xh[2] = {0.0f, 0.0f};
      for (int h = 0; h < 2; ++h) {
        const uint4 w = qn_ld16_a2(ql + 16 * h);
        const uint4 u = qn_ld16_a2(qh + 16 * h);
        for (int k = 0; k < 4; ++k) {
          const float4 c = qn_u4(((w[k] >> sl) & 0x0F0F0F0Fu) |
                                 (((u[k] >> shh) & 0x03030303u) << 4));
          const float4 xk = xv[4 * h + k];
          a[h] += dot(c, xk);
          xh[h] += xk.x + xk.y + xk.z + xk.w;
        }
      }
      // code - 32: 32 times each half's x sum
      const float d = f16_at(b + 208);
      return d * (float(sc[2 * q4]) * (a[0] - 32.0f * xh[0]) +
                  float(sc[2 * q4 + 1]) * (a[1] - 32.0f * xh[1]));
    }
    case kIQ4_XS: {
      const uint sh = uint(b[2]) | (uint(b[3]) << 8);
      const int ls = int(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) |
                         (((sh >> (2 * ib)) & 3) << 4));
      const uint4 w = qn_ld16_a8(b + 8 + 16 * ib);
      float a = 0.0f;
      for (int k = 0; k < 4; ++k) {
        const uint wk = w[k];
        const float4 lo = float4(kIq4nl[wk & 0xF], kIq4nl[(wk >> 8) & 0xF],
                                 kIq4nl[(wk >> 16) & 0xF],
                                 kIq4nl[(wk >> 24) & 0xF]);
        const float4 hi = float4(kIq4nl[(wk >> 4) & 0xF],
                                 kIq4nl[(wk >> 12) & 0xF],
                                 kIq4nl[(wk >> 20) & 0xF],
                                 kIq4nl[(wk >> 28) & 0xF]);
        a += dot(lo, xv[k]) + dot(hi, xv[4 + k]);
      }
      return f16_at(b) * float(ls - 32) * a;
    }
    default: {
      float w[32];
      w32(t, row, sub, tab, w);
      float a = 0.0f;
      for (int i = 0; i < 8; ++i) {
        a += dot(float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]),
                 xv[i]);
      }
      return a;
    }
  }
}
// x[32 sb ..] into eight float4 and their sum
inline float qn_load_x32(const device T* x, thread float4* xv)
{
  const device vec<T, 4>* xp = (const device vec<T, 4>*)x;
  float s = 0.0f;
  for (int i = 0; i < 8; ++i) {
    xv[i] = float4(xp[i]);
    s += xv[i].x + xv[i].y + xv[i].z + xv[i].w;
  }
  return s;
}

// qn_aw8_dot32 over x already loaded (xv, its sum xs).
inline float qn_aw8_dotx(const device uchar* w, const device T* sc,
                         const device T* bi, const int G, const int K,
                         const long row, const int sb,
                         const thread float4* xv, const float xs)
{
  const device uint4* q = (const device uint4*)(w + row * K + sb * 32);
  float qs = 0.0f;
  for (int h = 0; h < 2; ++h) {
    const uint4 c = q[h];
    for (int k = 0; k < 4; ++k) { qs += dot(qn_u4(c[k]), xv[4 * h + k]); }
  }
  const long gi = row * (K / G) + (sb * 32) / G;
  return (float)sc[gi] * qs + (float)bi[gi] * xs;
}

// The gate | up launch: threadgroup column z < np runs pair z as
// qwen_native_gather_swiglu does (its rows' sums the same), np + m the
// shared expert of row m (gate | up interleaved: row 2 f gate f, 2 f + 1
// up f), np + M the shared gates (threadgroup row m, simdgroup 0).
// grid {32 (np + M + 1), 4 Y, 1}, tg {32, 4, 1}, Y = max(ceil(I / 8),
// ceil(Sh / 8), M).
kernel void qwen_native_moe_up_fused(
    const device uchar* wg [[buffer(0)]],
    const device uchar* wu [[buffer(1)]],
    const device ulong* tab [[buffer(2)]],
    const device T* x [[buffer(3)]],          // [M, H]
    device T* act [[buffer(4)]],              // [np, I]
    const device int* slot [[buffer(5)]],     // [np]
    constant int& H [[buffer(6)]], constant int& I [[buffer(7)]],
    constant int& topk [[buffer(8)]], constant uint& tg_ [[buffer(9)]],
    constant uint& tu_ [[buffer(10)]], constant long& cwg [[buffer(11)]],
    constant long& cwu [[buffer(12)]],
    const device uchar* sw [[buffer(13)]],    // shared gate | up [2 Sh, H]
    const device T* ss [[buffer(14)]],
    const device T* sbs [[buffer(15)]],
    device T* sy [[buffer(16)]],              // [M, Sh]
    constant int& Sh [[buffer(17)]],
    const device uchar* gw [[buffer(18)]],    // shared gate [1, H]
    const device T* gs [[buffer(19)]],
    const device T* gb [[buffer(20)]],
    device T* gout [[buffer(21)]],            // [M]
    constant int& M [[buffer(22)]], constant int& G [[buffer(23)]],
    constant int& grp [[buffer(24)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int np = M * topk;
  const int z = (int)tg.x;
  const int f0 = ((int)tg.y * 4 + (int)sg) * 2;
  if (z < np && grp != 0) {
    // BY EXPERT: the first pair of an expert runs every pair of it, up to
    // 8 at a time, each sub-block's weights read once for them (the later
    // pairs' columns exit) -- each pair's sums the ones above: the same
    // loads and adds in the same order.
    if (f0 >= I) { return; }
    const long e = slot[z];
    for (int q = 0; q < z; ++q) {
      if (slot[q] == e) { return; }
    }
    const uint tG = kXgSet ? kXg : tg_, tU = kXuSet ? kXu : tu_;
    const long rg = row_bytes(tG, H), ru = row_bytes(tU, H);
    int q = z;
    while (q < np) {
      int ps[8];
      int k = 0;
      for (; q < np && k < 8; ++q) {
        if (slot[q] == e) { ps[k++] = q; }
      }
      float g[8][2], u[8][2];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        g[i][0] = g[i][1] = u[i][0] = u[i][1] = 0.0f;
      }
      for (int sb = (int)lane; sb < H / 32; sb += 32) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i >= k) { break; }
          const device T* xr = x + (long)(ps[i] / topk) * H;
          float4 xv[8];
          const float xs = qn_load_x32(xr + sb * 32, xv);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int f = f0 + r;
            if (f >= I) { break; }
            g[i][r] += qn_ndot32(tG, wg + e * cwg + f * rg, sb, tab, xv, xs);
            u[i][r] += qn_ndot32(tU, wu + e * cwu + f * ru, sb, tab, xv, xs);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= k) { break; }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float gg = simd_sum(g[i][r]), uu = simd_sum(u[i][r]);
          const int f = f0 + r;
          if (lane == 0 && f < I) {
            act[(long)ps[i] * I + f] = (T)((gg / (1.0f + exp(-gg))) * uu);
          }
        }
      }
    }
    return;
  }
  if (z < np) {
    if (f0 >= I) { return; }
    const uint tG = kXgSet ? kXg : tg_, tU = kXuSet ? kXu : tu_;
    const long e = slot[z];
    const long rg = row_bytes(tG, H), ru = row_bytes(tU, H);
    const device T* xr = x + (long)(z / topk) * H;
    float g[2] = {0.0f, 0.0f}, u[2] = {0.0f, 0.0f};
    for (int sb = (int)lane; sb < H / 32; sb += 32) {
      float4 xv[8];
      const float xs = qn_load_x32(xr + sb * 32, xv);
      for (int r = 0; r < 2; ++r) {
        const int f = f0 + r;
        if (f >= I) { break; }
        g[r] += qn_ndot32(tG, wg + e * cwg + f * rg, sb, tab, xv, xs);
        u[r] += qn_ndot32(tU, wu + e * cwu + f * ru, sb, tab, xv, xs);
      }
    }
    for (int r = 0; r < 2; ++r) {
      const float gg = simd_sum(g[r]), uu = simd_sum(u[r]);
      const int f = f0 + r;
      if (lane == 0 && f < I) {
        act[(long)z * I + f] = (T)((gg / (1.0f + exp(-gg))) * uu);
      }
    }
  } else if (z < np + M) {
    if (f0 >= Sh) { return; }
    const int m = z - np;
    const device T* xr = x + (long)m * H;
    float g[2] = {0.0f, 0.0f}, u[2] = {0.0f, 0.0f};
    for (int sb = (int)lane; sb < H / 32; sb += 32) {
      float4 xv[8];
      const float xs = qn_load_x32(xr + sb * 32, xv);
      for (int r = 0; r < 2; ++r) {
        const int f = f0 + r;
        if (f >= Sh) { break; }
        g[r] += qn_aw8_dotx(sw, ss, sbs, G, H, 2 * f, sb, xv, xs);
        u[r] += qn_aw8_dotx(sw, ss, sbs, G, H, 2 * f + 1, sb, xv, xs);
      }
    }
    for (int r = 0; r < 2; ++r) {
      const float gg = simd_sum(g[r]), uu = simd_sum(u[r]);
      const int f = f0 + r;
      if (lane == 0 && f < Sh) {
        sy[(long)m * Sh + f] = (T)((gg / (1.0f + exp(-gg))) * uu);
      }
    }
  } else {
    if (sg != 0 || (int)tg.y >= M) { return; }
    const int m = (int)tg.y;
    float a = 0.0f;
    for (int sb = (int)lane; sb < H / 32; sb += 32) {
      a += qn_aw8_dot32(gw, gs, gb, G, H, 0, sb, x + (long)m * H);
    }
    a = simd_sum(a);
    if (lane == 0) { gout[m] = (T)(1.0f / (1.0f + exp(-a))); }
  }
}

// The down launch: threadgroup (m, y) -- output rows y 8 .. of row m.
// Simdgroups 2 j and 2 j + 1 run pair m topk + j's four rows each, 2 topk
// and 2 topk + 1 the shared expert's, a lane a (row, sub-block) of the
// four rows' -- every lane busy at a 512-wide down (16 sub-blocks a row;
// the gather's lane a sub-block left half of them idle) -- then eight
// threads combine as moe_finalize_set_f16 does: the routing weights over
// the rounded partials, then the gated shared expert. topk <= 15, H % 8
// == 0. grid {32 M, 2 (topk + 1) H / 8, 1}, tg {32, 2 (topk + 1), 1}.
kernel void qwen_native_moe_down_fused(
    const device uchar* wd [[buffer(0)]],
    const device ulong* tab [[buffer(1)]],
    const device T* act [[buffer(2)]],        // [np, I]
    const device int* slot [[buffer(3)]],     // [np]
    const device T* pw [[buffer(4)]],         // [np] routing weights
    const device uchar* sdw [[buffer(5)]],    // shared down [H, Sh]
    const device T* sds [[buffer(6)]],
    const device T* sdb [[buffer(7)]],
    const device T* sx [[buffer(8)]],         // [M, Sh]
    const device T* gate [[buffer(9)]],       // [M]
    device T* out [[buffer(10)]],             // [M, H]
    constant int& I [[buffer(11)]], constant int& H [[buffer(12)]],
    constant int& Sh [[buffer(13)]], constant int& topk [[buffer(14)]],
    constant uint& td_ [[buffer(15)]], constant long& cwd [[buffer(16)]],
    constant int& G [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[16][8];
  const int m = (int)tg.x;
  const int j = (int)sg / 2;
  const int o0 = (int)tg.y * 8 + ((int)sg % 2) * 4;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (j < topk) {
    const int p = m * topk + j;
    const long e = slot[p];
    const uint tD = kXdSet ? kXd : td_;
    const long rd = row_bytes(tD, I);
    const int nsb = I / 32;
    const device T* ar = act + (long)p * I;
    for (int it = (int)lane; it < 4 * nsb; it += 32) {
      const int r = it / nsb, sb = it % nsb;
      float4 xv[8];
      const float xs = qn_load_x32(ar + sb * 32, xv);
      const float v = qn_ndot32(tD, wd + e * cwd + (long)(o0 + r) * rd, sb,
                                tab, xv, xs);
      for (int q = 0; q < 4; ++q) { acc[q] += q == r ? v : 0.0f; }
    }
  } else {
    const int nsb = Sh / 32;
    const device T* xr = sx + (long)m * Sh;
    for (int it = (int)lane; it < 4 * nsb; it += 32) {
      const int r = it / nsb, sb = it % nsb;
      float4 xv[8];
      const float xs = qn_load_x32(xr + sb * 32, xv);
      const float v =
          qn_aw8_dotx(sdw, sds, sdb, G, Sh, o0 + r, sb, xv, xs);
      for (int q = 0; q < 4; ++q) { acc[q] += q == r ? v : 0.0f; }
    }
  }
  for (int q = 0; q < 4; ++q) { acc[q] = simd_sum(acc[q]); }
  if (lane == 0) {
    for (int q = 0; q < 4; ++q) {
      part[j][((int)sg % 2) * 4 + q] = (float)(T)acc[q];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= 8) { return; }
  const int base = m * topk;
  float a = 0.0f;
  for (int k = 0; k < topk; ++k) {
    a += (float)pw[base + k] * part[k][lane];
  }
  const float moe = (float)(T)a;
  const float g = (float)gate[m];
  out[(long)m * H + (long)tg.y * 8 + lane] =
      (T)(moe + (float)(T)(g * part[topk][lane]));
}

// ---- a prefill: the pairs sorted into 32-row tiles of one expert (t2e:
// the tile's slot, -1 past the last; srow / sdst: a row's input row and
// pair, -1 a pad), each tile's weights read once for its rows, on the
// steel BlockMMA (f32). A thread widens its own 8 of a row's 32 tile
// columns (w8): a sub-block's four threads each read a quarter of it.

// A 32 x 32 weight tile of rows y_col.. of a slab, in f32.
template <bool W8>
struct QnLoader {
  const short bi, bj;
  threadgroup float* dst;
  const device uchar* row;
  const uint t;
  const device ulong* tab;
  int k_off;
  METAL_FUNC QnLoader(const device uchar* slab, const int K, const uint t_,
                      const device ulong* tab_, const int y_col,
                      threadgroup float* dst_, ushort sg, ushort lane)
      : bi((short)((sg * 32 + lane) / 4)),
        bj((short)(8 * ((sg * 32 + lane) % 4))),
        dst(dst_ + bi * 36 + bj),
        row(slab + (long)(y_col + bi) * row_bytes(t_, K)), t(t_), tab(tab_),
        k_off(0) {}
  METAL_FUNC void load() const {
    if (W8) {
      float v[8];
      w8(t, row, k_off / 32, bj / 8, tab, v);
      for (short j = 0; j < 8; ++j) { dst[j] = v[j]; }
    } else {
      // (the bench's reference: the whole sub-block widened, 8 kept)
      float v[32];
      w32(t, row, k_off / 32, tab, v);
      for (short j = 0; j < 8; ++j) { dst[j] = v[bj + j]; }
    }
  }
  METAL_FUNC void next() { k_off += 32; }
};

// A 32 x 32 tile of input rows in f32: srow[base + r] (< 0 a zero row), or
// contiguous (srow null).
struct QnRowLoader {
  const short bi, bj;
  threadgroup float* dst;
  const device T* src;
  const int ld;
  int r;
  int k_off;
  METAL_FUNC QnRowLoader(const device T* src_, const int ld_,
                         const device int* srow, const int base,
                         threadgroup float* dst_, ushort sg, ushort lane)
      : bi((short)((sg * 32 + lane) / 4)),
        bj((short)(8 * ((sg * 32 + lane) % 4))),
        dst(dst_ + bi * 36 + bj), src(src_), ld(ld_), k_off(0) {
    r = srow != nullptr ? srow[base + bi] : base + bi;
  }
  METAL_FUNC void load() const {
    if (r < 0) {
      for (short j = 0; j < 8; ++j) { dst[j] = 0.0f; }
      return;
    }
    const device T* p = src + (long)r * ld + k_off + bj;
    for (short j = 0; j < 8; ++j) { dst[j] = (float)p[j]; }
  }
  METAL_FUNC void next() { k_off += 32; }
};

using qn_mma_t = mlx::steel::BlockMMA<float, float, 32, 32, 32, 2, 2, false,
                                      true, 36, 36, float>;

// gact[row, I] = silu(gate . x[srow]) * (up . x[srow]) over the tile's
// slot. threadgroups {I / 32, tiles}, tg {32, 2, 2}.
template <bool W8>
kernel void qwen_native_grouped_swiglu_(
    const device uchar* wg [[buffer(0)]],
    const device uchar* wu [[buffer(1)]],
    const device ulong* tab [[buffer(2)]],
    const device T* x [[buffer(3)]],         // [rows, H]
    device T* gact [[buffer(4)]],            // [npad, I]
    const device int* srow [[buffer(5)]],
    const device int* t2e [[buffer(6)]],
    constant int& H [[buffer(7)]], constant int& I [[buffer(8)]],
    constant uint& tg_ [[buffer(9)]], constant uint& tu [[buffer(10)]],
    constant long& cwg [[buffer(11)]], constant long& cwu [[buffer(12)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float Xs[32 * 36], Gs[32 * 36], Us[32 * 36];
  const int e = t2e[tid.y];
  if (e < 0) { return; }
  const int y_row = (int)tid.y * 32, y_col = (int)tid.x * 32;
  QnRowLoader lx(x, H, srow, y_row, Xs, sg, lane);
  QnLoader<W8> lg(wg + (long)e * cwg, H, tg_, tab, y_col, Gs, sg, lane);
  QnLoader<W8> lu(wu + (long)e * cwu, H, tu, tab, y_col, Us, sg, lane);
  qn_mma_t mg(sg, lane), mu(sg, lane);
  for (int k = 0; k < H; k += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lx.load();
    lg.load();
    lu.load();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mg.mma(Xs, Gs);
    mu.mma(Xs, Us);
    lx.next();
    lg.next();
    lu.next();
  }
  for (short ti = 0; ti < 2; ++ti) {
    const int row = y_row + mg.sm + ti * 16;
    for (short tj = 0; tj < 2; ++tj) {
      const int col = y_col + mg.sn + tj * 16;
      const thread auto& fg = mg.Ctile.frag_at(ti, tj);
      const thread auto& fu = mu.Ctile.frag_at(ti, tj);
      for (short c = 0; c < 2; ++c) {
        const float gg = fg[c], uu = fu[c];
        gact[(long)row * I + col + c] = (T)((gg / (1.0f + exp(-gg))) * uu);
      }
    }
  }
}

// part[sdst[row], H] = down . gact[row] over the tile's slot.
// threadgroups {H / 32, tiles}, tg {32, 2, 2}.
template <bool W8>
kernel void qwen_native_grouped_down_(
    const device uchar* wd [[buffer(0)]],
    const device ulong* tab [[buffer(1)]],
    const device T* gact [[buffer(2)]],      // [npad, I]
    device T* part [[buffer(3)]],            // [np, H]
    const device int* sdst [[buffer(4)]],
    const device int* t2e [[buffer(5)]],
    constant int& I [[buffer(6)]], constant int& H [[buffer(7)]],
    constant uint& td [[buffer(8)]], constant long& cwd [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float Xs[32 * 36], Ws[32 * 36];
  const int e = t2e[tid.y];
  if (e < 0) { return; }
  const int y_row = (int)tid.y * 32, y_col = (int)tid.x * 32;
  QnRowLoader lx(gact, I, nullptr, y_row, Xs, sg, lane);
  QnLoader<W8> lw(wd + (long)e * cwd, I, td, tab, y_col, Ws, sg, lane);
  qn_mma_t mm(sg, lane);
  for (int k = 0; k < I; k += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lx.load();
    lw.load();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm.mma(Xs, Ws);
    lx.next();
    lw.next();
  }
  for (short ti = 0; ti < 2; ++ti) {
    const int row = y_row + mm.sm + ti * 16;
    const int dr = sdst[row];
    if (dr < 0) { continue; }
    for (short tj = 0; tj < 2; ++tj) {
      const int col = y_col + mm.sn + tj * 16;
      const thread auto& f = mm.Ctile.frag_at(ti, tj);
      part[(long)dr * H + col] = (T)f[0];
      part[(long)dr * H + col + 1] = (T)f[1];
    }
  }
}

#define QN_GROUPED(SUF, W)                                                   \
  template [[host_name("qwen_native_grouped_swiglu" SUF)]] kernel void       \
  qwen_native_grouped_swiglu_<W>(                                            \
      const device uchar*, const device uchar*, const device ulong*,         \
      const device T*, device T*, const device int*, const device int*,      \
      constant int&, constant int&, constant uint&, constant uint&,          \
      constant long&, constant long&, uint3, uint, uint);                    \
  template [[host_name("qwen_native_grouped_down" SUF)]] kernel void         \
  qwen_native_grouped_down_<W>(                                              \
      const device uchar*, const device ulong*, const device T*, device T*,  \
      const device int*, const device int*, constant int&, constant int&,    \
      constant uint&, constant long&, uint3, uint, uint);
QN_GROUPED("", true)
QN_GROUPED("_w32", false)   // the bench's reference only
