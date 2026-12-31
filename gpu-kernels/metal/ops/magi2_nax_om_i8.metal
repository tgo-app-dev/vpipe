// magi2_nax_om_i8.metal -- MAGI-2's ROUTED EXPERTS IN INT8 (W8A8) on the
// M5's matrix cores, over int8 ConvRot weights: each weight row's codes q
// of the row rotated by the orthonormal regular Hadamard H over every 256
// inputs (H = H_un / 16, H_un the radix-4 butterfly of fp8::convrot_
// unrotate, symmetric), one f32 scale s a row -- ComfyUI's int8_tensorwise
// + convrot layout, as magi2::quantize_base_int8_convrot writes it and as
// magi2_om_w_i8cr below converts a bf16 weight on the GPU:
//   W x = s . q . (H x)            (H orthonormal and symmetric)
// So each activation row is turned by the same H, group by group, and
// quantized a scale a group of 256 (x' = H x = a8 . xs); the products run
// int8 x int8 into int32 a group, folded into f32 with the group's scale,
// and the weight's row scale applied at the end:
//   g / u [n] = s[n] . sum_groups xs[grp] . (q[n, grp] . a8[grp])
// h = swiglu7(g, u) is rounded to half, turned by H over each 256 of the
// hidden in threadgroup memory, quantized a scale a row a chunk, and the
// down product folds the same way. The output as magi2_moe_expert_om's:
// y times the pair's prob, f32 [npad, DH] at its slot.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

constant constexpr int kCrG = 256;   // the rotation's group

// One 256-group's radix-4 butterfly stage `st` on threadgroup floats: the
// four values at base + d st become s - 2 . the (3 - d)-th, s their sum.
inline void
cr_stage_(threadgroup float* v, int base, int st)
{
  const float a0 = v[base], a1 = v[base + st];
  const float a2 = v[base + 2 * st], a3 = v[base + 3 * st];
  const float s = a0 + a1 + a2 + a3;
  v[base] = s - 2.0f * a3;
  v[base + st] = s - 2.0f * a2;
  v[base + 2 * st] = s - 2.0f * a1;
  v[base + 3 * st] = s - 2.0f * a0;
}

// A bf16 WEIGHT [rows, K] (row-major, K a multiple of 256, at most 2048)
// to int8 ConvRot codes [rows, K] and a scale a row -- the pack writer's
// arithmetic (magi2-quantize.cc's convrot_quantize_row): each 256 of the
// row through H_un, / 16, the row's max / 127 its scale, rint.
//   0:W 1:Q 2:scale 3:K 4:rows   grid (256 * rows), threadgroup 256
// ...magi2_om_w_i8cr64: rotated over every 64 instead (H64 = the three
// radix-4 stages / 8) -- W_down for the 64-column gate|up tiles
// (VPIPE_MAGI2_OM_DOWN64=1, the experiment).
template <int RG>
METAL_FUNC void
om_w_i8cr_body(const device elt* W, device char* Q, device float* S,
               int K, int rows, uint row, uint t, uint sg, uint sl,
               threadgroup float* v, threadgroup float* part)
{
  if ((int)row >= rows) { return; }
  const device elt* w = W + (long)row * K;
  for (int i = (int)t; i < K; i += 256) { v[i] = (float)w[i]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int nb = K / 4;                    // butterflies a stage
  for (int st = 1; st < RG; st *= 4) {
    for (int b = (int)t; b < nb; b += 256) {
      const int g0 = (b / (RG / 4)) * RG, q = b % (RG / 4);
      cr_stage_(v + g0, (q / st) * st * 4 + q % st, st);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float m = 0.0f;
  for (int i = (int)t; i < K; i += 256) {
    v[i] *= RG == 256 ? 0.0625f : RG == 64 ? 0.125f : 0.25f;
    m = max(m, abs(v[i]));
  }
  m = simd_max(m);
  if (sl == 0) { part[sg] = m; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = 0.0f;
  for (int i = 0; i < 8; ++i) { m = max(m, part[i]); }
  const float s = m / 127.0f;
  const float inv = s > 0.0f ? 1.0f / s : 0.0f;
  device char* q = Q + (long)row * K;
  for (int i = (int)t; i < K; i += 256) {
    q[i] = (char)clamp(rint(v[i] * inv), -127.0f, 127.0f);
  }
  if (t == 0) { S[row] = s; }
}

#define MAGI2_OM_W_I8CR(NAME, RG)                                           \
  kernel void NAME(const device elt* W [[buffer(0)]],                       \
                   device char* Q [[buffer(1)]],                            \
                   device float* S [[buffer(2)]],                           \
                   constant int& K [[buffer(3)]],                           \
                   constant int& rows [[buffer(4)]],                        \
                   uint row [[threadgroup_position_in_grid]],               \
                   uint t [[thread_index_in_threadgroup]],                  \
                   uint sg [[simdgroup_index_in_threadgroup]],              \
                   uint sl [[thread_index_in_simdgroup]])                   \
  {                                                                         \
    threadgroup float v[2048];                                              \
    threadgroup float part[8];                                              \
    om_w_i8cr_body<RG>(W, Q, S, K, rows, row, t, sg, sl, v, part);          \
  }
MAGI2_OM_W_I8CR(magi2_om_w_i8cr, 256)
MAGI2_OM_W_I8CR(magi2_om_w_i8cr64, 64)

// ACTIVATIONS turned by H and quantized a scale a group of 256: `rows`
// rows of `gpr` groups each, a row `ld` elements apart (the split rows of
// a head group, at their place among every head's; or h, the experts'
// hidden rows in sorted order); X8 at the same offsets, xs a float a group
// at (row ld + col) / 256 (max |x'| / 127; a zero group a scale of 1).
//   0:X 1:X8 2:xs 3:gpr 4:ld 5:rows   grid (64 * rows * gpr), tg 64
template <typename T>
inline void
om_x_i8_body(const device T* X, device char* X8, device float* xs,
             uint gpr, uint ld, uint rows, uint g, uint t, uint sg, uint sl,
             threadgroup float* v, threadgroup float* part,
             const device int* tile2e = nullptr)
{
  const uint r = g / gpr, c = g % gpr;
  if (r >= rows) { return; }
  // h: rows of the sort's tiles no expert owns are passed over.
  if (tile2e != nullptr && tile2e[r / 32] < 0) { return; }
  const ulong off = (ulong)r * ld + (ulong)c * kCrG;
  const device T* x = X + off;
  for (int i = (int)t; i < kCrG; i += 64) { v[i] = (float)x[i]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int st = 1; st < kCrG; st *= 4) {
    cr_stage_(v, ((int)t / st) * st * 4 + (int)t % st, st);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float m = 0.0f;
  for (int i = (int)t; i < kCrG; i += 64) {
    v[i] *= 0.0625f;
    m = max(m, abs(v[i]));
  }
  m = simd_max(m);
  if (sl == 0) { part[sg] = m; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = max(part[0], part[1]);
  const float s = m > 0.0f ? m / 127.0f : 1.0f;
  const float inv = 1.0f / s;
  device char* o = X8 + off;
  for (int i = (int)t; i < kCrG; i += 64) {
    o[i] = (char)clamp(rint(v[i] * inv), -127.0f, 127.0f);
  }
  if (t == 0) { xs[off / kCrG] = s; }
}

#define MAGI2_OM_X_I8(NAME, T)                                             \
  kernel void NAME(const device T* X [[buffer(0)]],                       \
                   device char* X8 [[buffer(1)]],                         \
                   device float* xs [[buffer(2)]],                        \
                   constant uint& gpr [[buffer(3)]],                      \
                   constant uint& ld [[buffer(4)]],                       \
                   constant uint& rows [[buffer(5)]],                     \
                   uint g [[threadgroup_position_in_grid]],               \
                   uint t [[thread_index_in_threadgroup]],                \
                   uint sg [[simdgroup_index_in_threadgroup]],            \
                   uint sl [[thread_index_in_simdgroup]])                 \
  {                                                                       \
    threadgroup float v[kCrG];                                            \
    threadgroup float part[2];                                            \
    om_x_i8_body<T>(X, X8, xs, gpr, ld, rows, g, t, sg, sl, v, part);     \
  }
MAGI2_OM_X_I8(magi2_om_x_i8, elt)

// ...h, the experts' hidden rows in sorted order: 6:tile2e (a row's tile
// r / 32; one no expert owns skipped).
kernel void magi2_om_h_i8(const device half* X [[buffer(0)]],
                          device char* X8 [[buffer(1)]],
                          device float* xs [[buffer(2)]],
                          constant uint& gpr [[buffer(3)]],
                          constant uint& ld [[buffer(4)]],
                          constant uint& rows [[buffer(5)]],
                          const device int* tile2e [[buffer(6)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint sl [[thread_index_in_simdgroup]])
{
  threadgroup float v[kCrG];
  threadgroup float part[2];
  om_x_i8_body<half>(X, X8, xs, gpr, ld, rows, g, t, sg, sl, v, part,
                     tile2e);
}

#if defined(__HAVE_TENSOR__)

#include "mlx/backend/metal/kernels/steel/attn/nax.h"

namespace {

using mlx::steel::BaseNAXFrag;
using mlx::steel::Int;

constexpr constant int kOiTm = 32;          // the sort's tile
constexpr constant int kOiDe = 256;         // the hidden chunk (a group)
constexpr constant int kOiWn = 4;
constexpr constant int kOiHl = kOiDe + 8;   // h's rows (half)
constexpr constant int kOiQl = kOiDe + 16;  // its codes' rows

inline float
oi_swiglu7_(float g, float u)
{
  g = min(g, 7.0f);
  u = clamp(u, -7.0f, 7.0f);
  return g / (1.0f + exp(-1.702f * g)) * (u + 1.0f);
}

using f8 = BaseNAXFrag::dtype_frag_t<int8_t>;
using fi = BaseNAXFrag::dtype_frag_t<int32_t>;
using ff = BaseNAXFrag::dtype_frag_t<float>;

// An int8 fragment, row-major at `ld`: rows fm and fm + 8, four bytes.
template <typename P>
METAL_FUNC void
oi_load8_(thread f8& f, P src, int ld)
{
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const auto p = src + (sc.y + 8 * i) * ld + sc.x;
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < 4; ++c) { f[i * 4 + c] = (int8_t)p[c]; }
  }
}

// A weight fragment read TRANSPOSED (rows n0 + fm (+ 8) of codes [rows,
// cols], columns k0 + fn .. + 3): one 4-byte load a row.
METAL_FUNC void
oi_wfrag_(thread f8& f, const device int8_t* w, long n0, int k0, int cols)
{
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const char4 v = *(const device char4*)(
        w + (n0 + sc.y + 8 * i) * cols + k0 + sc.x);
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < 4; ++c) { f[i * 4 + c] = (int8_t)v[c]; }
  }
}

template <int DH>
METAL_FUNC void
expert_om_i8_body(const device int8_t* X8, const device float* xs,
                  const device int* srow, const device int* sdst,
                  const device float* prob, const device int* tile2e,
                  const device int8_t* Wgu, const device float* Sgu,
                  const device int8_t* Wd, const device float* Sd,
                  device float* Y, const int I, const int gh, const int oh,
                  uint tile, uint sgid, uint lid, threadgroup half* Hh,
                  threadgroup int8_t* Hq, threadgroup float* hsc)
{
  using Frag = BaseNAXFrag;
  constexpr int G = DH / kCrG;         // x's groups a row
  constexpr int YC = DH / kOiWn, YF = YC / 16;
  static_assert(YF % 2 == 0, "head width");
  const int e = tile2e[tile];
  if (e < 0) { return; }
  const int s_row = (int)tile * kOiTm;
  const short wm = (short)(sgid / kOiWn), wn = (short)(sgid % kOiWn);
  const int r16 = 16 * wm;
  const bool act = srow[s_row + r16] >= 0;
  const short2 sc = Frag::get_coord();
  const int s0 = s_row + r16 + sc.y, s1 = s0 + 8;
  auto xrow = [&](int slot) -> long {
    const int row = act ? srow[slot] : -1;
    if (row < 0) { return -1; }
    return oh > 0 ? (long)(row / gh) * oh + row % gh : (long)row;
  };
  const long xr0 = xrow(s0), xr1 = xrow(s1);
  const device int8_t* x0 = X8 + max(xr0, 0L) * DH + sc.x;
  const device int8_t* x1 = X8 + max(xr1, 0L) * DH + sc.x;
  const device int8_t* wgu = Wgu + (long)e * 2 * I * DH;
  const device float* sgu = Sgu + (long)e * 2 * I;
  const device int8_t* wd = Wd + (long)e * DH * I;
  const device float* sd = Sd + (long)e * DH;

  ff y[YF];
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < YF; ++j) { y[j] = ff(0.0f); }

  for (int c0 = 0; c0 < I; c0 += kOiDe) {
    // g and u: this simdgroup's 16 rows x 64 of the chunk's columns, 16
    // at a time (16 gate rows | 16 up rows a product).
    STEEL_PRAGMA_NO_UNROLL
    for (short sb = 0; sb < 4; ++sb) {
      const int cc = 64 * wn + 16 * sb;    // the chunk's column
      if (act) {
        const long ng = c0 + cc;
        ff gf = ff(0.0f), uf = ff(0.0f);
        STEEL_PRAGMA_UNROLL
        for (short grp = 0; grp < G; ++grp) {
          fi gi = fi(0), ui = fi(0);
          STEEL_PRAGMA_NO_UNROLL
          for (int k = kCrG * grp; k < kCrG * (grp + 1); k += 16) {
            f8 a;
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
              a[c] = xr0 >= 0 ? x0[k + c] : (int8_t)0;
              a[4 + c] = xr1 >= 0 ? x1[k + c] : (int8_t)0;
            }
            f8 bg, bu;
            oi_wfrag_(bg, wgu, ng, k, DH);
            oi_wfrag_(bu, wgu, (long)I + ng, k, DH);
            Frag::template mma<int32_t, int8_t, int8_t>(
                gi, ui, a, metal::false_type{}, bg, bu, metal::true_type{});
          }
          const float xa = xr0 >= 0 ? xs[xr0 * G + grp] : 0.0f;
          const float xb = xr1 >= 0 ? xs[xr1 * G + grp] : 0.0f;
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; ++c) {
            gf[c] += xa * (float)gi[c];
            uf[c] += xa * (float)ui[c];
            gf[4 + c] += xb * (float)gi[4 + c];
            uf[4 + c] += xb * (float)ui[4 + c];
          }
        }
        const float4 sg4 = *(const device float4*)(sgu + ng + sc.x);
        const float4 su4 = *(const device float4*)(sgu + I + ng + sc.x);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; ++i) {
          threadgroup half* hr = Hh + (r16 + sc.y + 8 * i) * kOiHl + cc + sc.x;
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; ++c) {
            hr[c] = (half)oi_swiglu7_(gf[i * 4 + c] * sg4[c],
                                      uf[i * 4 + c] * su4[c]);
          }
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; ++i) {
          threadgroup half* hr = Hh + (r16 + sc.y + 8 * i) * kOiHl + cc + sc.x;
          for (short c = 0; c < 4; ++c) { hr[c] = (half)0; }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // h turned by H over the chunk, row by row: each radix-4 stage halves
    // (four values summed), so the four stages leave H h = H_un h / 16.
    for (int st = 1; st < kCrG; st *= 4) {
      for (int b = (int)lid; b < kOiTm * (kCrG / 4); b += 256) {
        const int r = b / (kCrG / 4), q = b % (kCrG / 4);
        threadgroup half* v = Hh + r * kOiHl;
        const int base = (q / st) * st * 4 + q % st;
        const float a0 = v[base], a1 = v[base + st];
        const float a2 = v[base + 2 * st], a3 = v[base + 3 * st];
        const float s = a0 + a1 + a2 + a3;
        v[base] = (half)(0.5f * (s - 2.0f * a3));
        v[base + st] = (half)(0.5f * (s - 2.0f * a2));
        v[base + 2 * st] = (half)(0.5f * (s - 2.0f * a1));
        v[base + 3 * st] = (half)(0.5f * (s - 2.0f * a0));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A row's scale (its max / 127) and codes: a simdgroup 4 rows.
    STEEL_PRAGMA_NO_UNROLL
    for (short rr = 0; rr < 4; ++rr) {
      const int r = (int)sgid * 4 + rr;
      const ushort ln = (ushort)(lid % 32);
      float m = 0.0f;
      for (int i = ln; i < kCrG; i += 32) {
        m = max(m, abs((float)Hh[r * kOiHl + i]));
      }
      m = simd_max(m);
      const float s = m > 0.0f ? m / 127.0f : 1.0f;
      const float inv = 1.0f / s;
      for (int i = ln; i < kCrG; i += 32) {
        Hq[r * kOiQl + i] = (int8_t)clamp(
            rint((float)Hh[r * kOiHl + i] * inv), -127.0f, 127.0f);
      }
      if (ln == 0) { hsc[r] = s; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      const float ha = hsc[r16 + sc.y], hb = hsc[r16 + sc.y + 8];
      STEEL_PRAGMA_NO_UNROLL
      for (short j = 0; j < YF; j += 2) {
        fi y0 = fi(0), y1 = fi(0);
        const long n0 = (long)YC * wn + 16 * j;
        STEEL_PRAGMA_NO_UNROLL
        for (int k = 0; k < kOiDe; k += 16) {
          f8 a, b0, b1;
          oi_load8_(a, (const threadgroup int8_t*)Hq + r16 * kOiQl + k,
                    kOiQl);
          oi_wfrag_(b0, wd, n0, c0 + k, I);
          oi_wfrag_(b1, wd, n0 + 16, c0 + k, I);
          Frag::template mma<int32_t, int8_t, int8_t>(
              y0, y1, a, metal::false_type{}, b0, b1, metal::true_type{});
        }
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          y[j][c] += ha * (float)y0[c];
          y[j][4 + c] += hb * (float)y0[4 + c];
          y[j + 1][c] += ha * (float)y1[c];
          y[j + 1][4 + c] += hb * (float)y1[4 + c];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!act) { return; }
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const int slot = i == 0 ? s0 : s1;
    const int p = sdst[slot];
    if (p < 0) { continue; }
    const float pr = prob[p];
    device float* o = Y + (long)slot * DH + YC * wn + sc.x;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < YF; ++j) {
      const float4 s4 = *(const device float4*)(sd + YC * wn + 16 * j +
                                                sc.x);
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        o[16 * j + c] = y[j][i * 4 + c] * s4[c] * pr;
      }
    }
  }
}

// ---- THE SPLIT EXPERTS: two grouped int8 GEMMs (the token tier's operand
// path) with h turned and quantized between them ------------------------
//
// A work item (moe_tile_items: up to four sorted 32-row tiles of one
// expert) a threadgroup of 16 simdgroups: gate|up 8 down the item's rows
// (16 each) by 2 across (32 gate columns each, and their up); down 4 by 4
// (32 x 32 each). Each lane
// loads its operands straight from device memory, a fragment row's four
// 16-deep fragments of a 64-deep step one 16-byte load: K is PERMUTED
// inside each step (logical (kk, 4q + j) read from physical 16q + 4kk +
// j, the same for both operands; an int8 dot product does not care which
// order its terms come in) -- gemm_i8pt's path. The int32 sums are folded
// into f32 every 256 of K with the activation's group scale, the weight
// row's scale applied at the store.

// The lane's coordinate in a 16x16 fragment: four adjacent columns in each
// of two rows eight apart (BaseNAXFrag::get_coord).
static inline short2
oi_coord_(ushort lane)
{
  const short qid = (short)(lane >> 2);
  return short2((short)(((qid & 2) | (lane & 1)) * 4),
                (short)((qid & 4) | ((lane >> 1) & 3)));
}

// One 64-deep step: each of its four 16-deep fragments, every row frag
// and pair of column frags (b[2j], b[2j + 1]) one 16x32x16 op.
template <int TN, class Op>
static inline void
oi_step_(thread vec<int32_t, 8> (&acc)[TN], thread const int4 (&a)[2],
         thread const int4 (&b)[TN][2], thread Op& op)
{
  STEEL_PRAGMA_UNROLL
  for (int kk = 0; kk < 4; ++kk) {
    STEEL_PRAGMA_UNROLL
    for (int n = 0; n < TN; n += 2) {
      auto aT = op.template get_left_input_cooperative_tensor<
          int8_t, int8_t, int32_t>();
      auto bT = op.template get_right_input_cooperative_tensor<
          int8_t, int8_t, int32_t>();
      auto cT = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(aT)>,
          metal::remove_addrspace_t<decltype(bT)>, int32_t>();
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 8; ++i) {
        const int r = i >> 2, j = i & 3;
        aT[i] = as_type<char4>(a[r][kk])[j];
        bT[i] = as_type<char4>(b[n][r][kk])[j];
        bT[8 + i] = as_type<char4>(b[n + 1][r][kk])[j];
        cT[i] = acc[n][i];
        cT[8 + i] = acc[n + 1][i];
      }
      op.run(aT, bT, cT);
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 8; ++i) {
        acc[n][i] = cT[i];
        acc[n + 1][i] = cT[8 + i];
      }
    }
  }
}

// int32 sums folded into f32 at a group's end: row r's by its scale.
template <int TN>
static inline void
oi_fold_(thread float4 (&f)[TN][2], thread vec<int32_t, 8> (&acc)[TN],
         float s0, float s1)
{
  STEEL_PRAGMA_UNROLL
  for (int n = 0; n < TN; ++n) {
    f[n][0] += float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]) * s0;
    f[n][1] += float4(acc[n][4], acc[n][5], acc[n][6], acc[n][7]) * s1;
    acc[n] = vec<int32_t, 8>(0);
  }
}

// GATE | UP and SwiGLU: h [npad, I] (half, sorted order) of x8 rows
// gathered by srow (a head group's rows among every head's: gh, oh) and
// the expert's W_gate_up codes [2I, DH] (gate rows, then up), scales
// Sgu [2I] -- the gate and up of a column two accumulators of one op.
//   0:X8 1:xs 2:srow 3:tile2e 4:items 5:Wgu 6:Sgu 7:h 8:I 9:gh 10:oh
//   grid (I / 64 * 512, items), threadgroup 512 (an item up to 128 rows)
template <int DH>
METAL_FUNC void
om_gu_i8_body(const device int8_t* X8, const device float* xs,
              const device int* srow, const device int* tile2e,
              const device int* items, const device int8_t* Wgu,
              const device float* Sgu, device half* h, const int I,
              const int gh, const int oh, uint2 tg, uint sgid, ushort lane)
{
  constexpr int G = DH / kCrG;
  const int it = items[tg.y];
  if (it < 0) { return; }
  const int t = it >> 2, rows_in = ((it & 3) + 1) * kOiTm;
  const int e = tile2e[t];
  if (e < 0) { return; }
  const int wm = (int)sgid >> 1, wn = (int)sgid & 1;
  const int r16 = 16 * wm;
  if (r16 >= rows_in) { return; }
  const int slot0 = t * kOiTm + r16;
  const short2 o = oi_coord_(lane);
  long xr[2];
  float xsr[2][G];
  STEEL_PRAGMA_UNROLL
  for (int r = 0; r < 2; ++r) {
    const int row = srow[slot0 + r * 8 + o.y];
    xr[r] = row < 0 ? -1L
            : oh > 0 ? (long)(row / gh) * oh + row % gh
                     : (long)row;
    STEEL_PRAGMA_UNROLL
    for (int g = 0; g < G; ++g) {
      xsr[r][g] = xr[r] >= 0 ? xs[xr[r] * G + g] : 0.0f;
    }
  }
  // (Whole simdgroups only: the matmul is a simdgroup's.)
  if (!simd_any(xr[0] >= 0 || xr[1] >= 0)) { return; }
  const int n0 = (int)tg.x * 64 + 32 * wn;     // the gate column
  const device int8_t* wg = Wgu + (long)e * 2 * I * DH;
  // b[2j] the gate's column frag j, b[2j + 1] its up.
  const device int8_t* wrow[4][2];
  STEEL_PRAGMA_UNROLL
  for (int n = 0; n < 4; ++n) {
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const long wr = (long)((n & 1) ? I : 0) + n0 + (n >> 1) * 16 +
                      r * 8 + o.y;
      wrow[n][r] = wg + wr * DH + o.x * 4;
    }
  }
  const device int8_t* arow[2] = {X8 + max(xr[0], 0L) * DH + o.x * 4,
                                  X8 + max(xr[1], 0L) * DH + o.x * 4};
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  vec<int32_t, 8> acc[4];
  float4 f[4][2];
  STEEL_PRAGMA_UNROLL
  for (int n = 0; n < 4; ++n) {
    acc[n] = vec<int32_t, 8>(0);
    f[n][0] = f[n][1] = float4(0.0f);
  }
  STEEL_PRAGMA_UNROLL
  for (int g = 0; g < G; ++g) {
    STEEL_PRAGMA_NO_UNROLL
    for (int k = g * kCrG; k < (g + 1) * kCrG; k += 64) {
      int4 a[2], b[4][2];
      STEEL_PRAGMA_UNROLL
      for (int r = 0; r < 2; ++r) {
        a[r] = xr[r] >= 0 ? *(const device int4*)(arow[r] + k) : int4(0);
      }
      STEEL_PRAGMA_UNROLL
      for (int n = 0; n < 4; ++n) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          b[n][r] = *(const device int4*)(wrow[n][r] + k);
        }
      }
      oi_step_<4>(acc, a, b, op);
    }
    oi_fold_<4>(f, acc, xsr[0][g], xsr[1][g]);
  }
  STEEL_PRAGMA_UNROLL
  for (int j = 0; j < 2; ++j) {
    const int c0 = n0 + j * 16 + o.x;
    const float4 sg4 = *(const device float4*)(Sgu + (long)e * 2 * I + c0);
    const float4 su4 =
        *(const device float4*)(Sgu + (long)e * 2 * I + I + c0);
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const int slot = slot0 + r * 8 + o.y;
      half4 hv;
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) {
        hv[c] = xr[r] >= 0 ? (half)oi_swiglu7_(f[2 * j][r][c] * sg4[c],
                                                f[2 * j + 1][r][c] * su4[c])
                           : (half)0;
      }
      *(device half4*)(h + (long)slot * I + c0) = hv;
    }
  }
}

// DOWN: Y [npad, DH] f32 at each slot -- h8 [npad, I] by slot (its group
// scales hs [npad, I / 256]) and the expert's W_down codes [DH, I], scales
// Sd [DH] -- times the pair's prob; pads (sdst < 0) not written.
//   0:h8 1:hs 2:sdst 3:prob 4:tile2e 5:items 6:Wd 7:Sd 8:Y 9:I
//   grid (DH / 128 * 512, items), threadgroup 512
// The 256-point regular Hadamard (fp8::convrot_unrotate's radix-4 stages)
// of a row held 8 values a lane (index lane * 8 + j), / 16: its four
// stages on index bits (0,1), (2,3), (4,5), (6,7) -- local, local + lane
// bit 0, lane bits 1-2, lane bits 3-4.
static inline void
oi_fwht256_(thread float (&v)[8])
{
  STEEL_PRAGMA_UNROLL
  for (int q = 0; q < 2; ++q) {
    const float a0 = v[4 * q], a1 = v[4 * q + 1];
    const float a2 = v[4 * q + 2], a3 = v[4 * q + 3];
    const float sm = (a0 + a1) + (a2 + a3);
    v[4 * q] = sm - 2.0f * a3;
    v[4 * q + 1] = sm - 2.0f * a2;
    v[4 * q + 2] = sm - 2.0f * a1;
    v[4 * q + 3] = sm - 2.0f * a0;
  }
  {
    float p[4], po[4], fl[8];
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) { p[j] = v[j] + v[j + 4]; }
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) { po[j] = simd_shuffle_xor(p[j], 1); }
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) { fl[j] = simd_shuffle_xor(v[j ^ 4], 1); }
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) {
      v[j] = (p[j & 3] + po[j & 3]) - 2.0f * fl[j];
    }
  }
  STEEL_PRAGMA_UNROLL
  for (int st = 0; st < 2; ++st) {
    const ushort m1 = st == 0 ? 2 : 8, m2 = st == 0 ? 4 : 16;
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) {
      const float t = v[j] + simd_shuffle_xor(v[j], m1);
      const float sm = t + simd_shuffle_xor(t, m2);
      const float fl = simd_shuffle_xor(v[j], (ushort)(m1 | m2));
      v[j] = sm - 2.0f * fl;
    }
  }
  STEEL_PRAGMA_UNROLL
  for (int j = 0; j < 8; ++j) { v[j] *= 0.0625f; }
}

// GATE | UP, SwiGLU AND h's QUANTIZER in one: a threadgroup a work item
// (up to 128 rows, in halves of 64) by a 256-column group of the hidden,
// 16 simdgroups 4 down (16 rows) by 4 across (32 gate columns, and their
// up), two column passes. Each h row's 256 values (half) are staged in
// threadgroup memory, then a simdgroup takes 4 rows: turned by H, a
// scale (max / 127), the codes -- what magi2_om_h_i8 makes of h, from
// the same half values.
//   0:X8 1:xs 2:srow 3:tile2e 4:items 5:Wgu 6:Sgu 7:H8 [npad, I] 8:hs
//   [npad, I / 256] 9:I 10:gh 11:oh
//   grid (I / 256 * 512, items), threadgroup 512
template <int DH>
METAL_FUNC void
om_guh_i8_body(const device int8_t* X8, const device float* xs,
               const device int* srow, const device int* tile2e,
               const device int* items, const device int8_t* Wgu,
               const device float* Sgu, device int8_t* H8,
               device float* hs, const int I, const int gh, const int oh,
               uint2 tg, uint sgid, ushort lane, threadgroup half* Hs)
{
  constexpr int G = DH / kCrG;
  constexpr int kHl = kCrG;                  // Hs's rows
  const int it = items[tg.y];
  if (it < 0) { return; }                    // the whole threadgroup alike
  const int t = it >> 2, rows_in = ((it & 3) + 1) * kOiTm;
  const int e = tile2e[t];
  if (e < 0) { return; }
  const int wm = (int)sgid >> 2, wn = (int)sgid & 3;
  const short2 o = oi_coord_(lane);
  const int cg = (int)tg.x;                  // the 256-column group
  const device int8_t* wg = Wgu + (long)e * 2 * I * DH;
  const device float* sge = Sgu + (long)e * 2 * I;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  for (int rh = 0; rh < rows_in; rh += 64) {
    const int r16 = rh + 16 * wm;
    const int slot0 = t * kOiTm + r16;
    long xr[2] = {-1L, -1L};
    float xsr[2][G];
    if (r16 < rows_in) {
      STEEL_PRAGMA_UNROLL
      for (int r = 0; r < 2; ++r) {
        const int row = srow[slot0 + r * 8 + o.y];
        xr[r] = row < 0 ? -1L
                : oh > 0 ? (long)(row / gh) * oh + row % gh
                         : (long)row;
      }
    }
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      STEEL_PRAGMA_UNROLL
      for (int g = 0; g < G; ++g) {
        xsr[r][g] = xr[r] >= 0 ? xs[xr[r] * G + g] : 0.0f;
      }
    }
    const bool act = simd_any(xr[0] >= 0 || xr[1] >= 0);
    const device int8_t* arow[2] = {X8 + max(xr[0], 0L) * DH + o.x * 4,
                                    X8 + max(xr[1], 0L) * DH + o.x * 4};
    STEEL_PRAGMA_NO_UNROLL
    for (int cp = 0; cp < 2; ++cp) {
      const int cl = cp * 128 + 32 * wn;     // the group's column
      const int n0 = cg * kCrG + cl;         // the gate column
      vec<int32_t, 8> acc[4];
      float4 f[4][2];
      STEEL_PRAGMA_UNROLL
      for (int n = 0; n < 4; ++n) {
        acc[n] = vec<int32_t, 8>(0);
        f[n][0] = f[n][1] = float4(0.0f);
      }
      if (act) {
        const device int8_t* wrow[4][2];
        STEEL_PRAGMA_UNROLL
        for (int n = 0; n < 4; ++n) {
          STEEL_PRAGMA_UNROLL
          for (int r = 0; r < 2; ++r) {
            const long wr = (long)((n & 1) ? I : 0) + n0 + (n >> 1) * 16 +
                            r * 8 + o.y;
            wrow[n][r] = wg + wr * DH + o.x * 4;
          }
        }
        STEEL_PRAGMA_UNROLL
        for (int g = 0; g < G; ++g) {
          STEEL_PRAGMA_NO_UNROLL
          for (int k = g * kCrG; k < (g + 1) * kCrG; k += 64) {
            int4 a[2], b[4][2];
            STEEL_PRAGMA_UNROLL
            for (int r = 0; r < 2; ++r) {
              a[r] = xr[r] >= 0 ? *(const device int4*)(arow[r] + k)
                                : int4(0);
            }
            STEEL_PRAGMA_UNROLL
            for (int n = 0; n < 4; ++n) {
              STEEL_PRAGMA_UNROLL
              for (int r = 0; r < 2; ++r) {
                b[n][r] = *(const device int4*)(wrow[n][r] + k);
              }
            }
            oi_step_<4>(acc, a, b, op);
          }
          oi_fold_<4>(f, acc, xsr[0][g], xsr[1][g]);
        }
      }
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < 2; ++j) {
        const int c0 = n0 + j * 16 + o.x;
        const float4 sg4 = *(const device float4*)(sge + c0);
        const float4 su4 = *(const device float4*)(sge + I + c0);
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          half4 hv;
          STEEL_PRAGMA_UNROLL
          for (int c = 0; c < 4; ++c) {
            hv[c] = xr[r] >= 0
                        ? (half)oi_swiglu7_(f[2 * j][r][c] * sg4[c],
                                            f[2 * j + 1][r][c] * su4[c])
                        : (half)0;
          }
          *(threadgroup half4*)(Hs + (16 * wm + r * 8 + o.y) * kHl + cl +
                                j * 16 + o.x) = hv;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // h's rows turned and quantized: a simdgroup 4 rows.
    STEEL_PRAGMA_NO_UNROLL
    for (int rr = 0; rr < 4; ++rr) {
      const int rl = (int)sgid * 4 + rr;      // the half's row
      if (rh + rl >= rows_in) { continue; }
      const threadgroup half* hr = Hs + rl * kHl + lane * 8;
      const half4 h0 = *(const threadgroup half4*)hr;
      const half4 h1 = *(const threadgroup half4*)(hr + 4);
      float v[8] = {h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]};
      oi_fwht256_(v);
      float m = 0.0f;
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) { m = max(m, abs(v[j])); }
      m = simd_max(m);
      const float sc = m > 0.0f ? m / 127.0f : 1.0f;
      const float inv = 1.0f / sc;
      char4 q0, q1;
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) {
        q0[j] = (char)clamp(rint(v[j] * inv), -127.0f, 127.0f);
        q1[j] = (char)clamp(rint(v[4 + j] * inv), -127.0f, 127.0f);
      }
      const long slot = (long)t * kOiTm + rh + rl;
      device int8_t* dq = H8 + slot * I + cg * kCrG + lane * 8;
      *(device char4*)dq = q0;
      *(device char4*)(dq + 4) = q1;
      if (lane == 0) { hs[slot * (I / kCrG) + cg] = sc; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// THE 64-COLUMN TILES (VPIPE_MAGI2_OM_DOWN64=1, the experiment): W_down
// rotated over every 64 (magi2_om_w_i8cr64), so h is turned and quantized
// a scale a 64 and gate|up's threadgroup takes 64 hidden columns -- four
// times the threadgroups of the 256-column kernel, all of an item's rows
// (up to 128) in one pass: 16 simdgroups 8 down (16 rows) by 2 across (32
// gate columns, and their up), om_gu_i8's tile. A simdgroup then turns 8
// rows, two values a lane (index lane * 2 + j): H64's radix-4 stages on
// index bits (0,1) -- j and lane bit 0 -- (2,3) and (4,5), / 8.
static inline void
oi_fwht64_(thread float (&v)[2])
{
  {
    const float p = v[0] + v[1];
    const float sm = p + simd_shuffle_xor(p, 1);
    const float f0 = simd_shuffle_xor(v[1], 1);
    const float f1 = simd_shuffle_xor(v[0], 1);
    v[0] = sm - 2.0f * f0;
    v[1] = sm - 2.0f * f1;
  }
  STEEL_PRAGMA_UNROLL
  for (int st = 0; st < 2; ++st) {
    const ushort m1 = st == 0 ? 2 : 8, m2 = st == 0 ? 4 : 16;
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 2; ++j) {
      const float t = v[j] + simd_shuffle_xor(v[j], m1);
      const float sm = t + simd_shuffle_xor(t, m2);
      const float fl = simd_shuffle_xor(v[j], (ushort)(m1 | m2));
      v[j] = sm - 2.0f * fl;
    }
  }
  v[0] *= 0.125f;
  v[1] *= 0.125f;
}

//   0:X8 1:xs 2:srow 3:tile2e 4:items 5:Wgu 6:Sgu 7:H8 [npad, I] 8:hs
//   [npad, I / 64] 9:I 10:gh 11:oh
//   grid (I / 64 * 512, items), threadgroup 512
template <int DH>
METAL_FUNC void
om_guh64_i8_body(const device int8_t* X8, const device float* xs,
                 const device int* srow, const device int* tile2e,
                 const device int* items, const device int8_t* Wgu,
                 const device float* Sgu, device int8_t* H8,
                 device float* hs, const int I, const int gh, const int oh,
                 uint2 tg, uint sgid, ushort lane, threadgroup half* Hs)
{
  constexpr int G = DH / kCrG;
  constexpr int kHl = 64;
  const int it = items[tg.y];
  if (it < 0) { return; }
  const int t = it >> 2, rows_in = ((it & 3) + 1) * kOiTm;
  const int e = tile2e[t];
  if (e < 0) { return; }
  const int wm = (int)sgid >> 1, wn = (int)sgid & 1;
  const short2 o = oi_coord_(lane);
  const int cg = (int)tg.x;                  // the 64-column group
  const int r16 = 16 * wm;
  const int slot0 = t * kOiTm + r16;
  long xr[2] = {-1L, -1L};
  float xsr[2][G];
  if (r16 < rows_in) {
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const int row = srow[slot0 + r * 8 + o.y];
      xr[r] = row < 0 ? -1L
              : oh > 0 ? (long)(row / gh) * oh + row % gh
                       : (long)row;
    }
  }
  STEEL_PRAGMA_UNROLL
  for (int r = 0; r < 2; ++r) {
    STEEL_PRAGMA_UNROLL
    for (int g = 0; g < G; ++g) {
      xsr[r][g] = xr[r] >= 0 ? xs[xr[r] * G + g] : 0.0f;
    }
  }
  const int cl = 32 * wn;
  const int n0 = cg * 64 + cl;               // the gate column
  vec<int32_t, 8> acc[4];
  float4 f[4][2];
  STEEL_PRAGMA_UNROLL
  for (int n = 0; n < 4; ++n) {
    acc[n] = vec<int32_t, 8>(0);
    f[n][0] = f[n][1] = float4(0.0f);
  }
  if (simd_any(xr[0] >= 0 || xr[1] >= 0)) {
    const device int8_t* wg = Wgu + (long)e * 2 * I * DH;
    const device int8_t* wrow[4][2];
    STEEL_PRAGMA_UNROLL
    for (int n = 0; n < 4; ++n) {
      STEEL_PRAGMA_UNROLL
      for (int r = 0; r < 2; ++r) {
        const long wr = (long)((n & 1) ? I : 0) + n0 + (n >> 1) * 16 +
                        r * 8 + o.y;
        wrow[n][r] = wg + wr * DH + o.x * 4;
      }
    }
    const device int8_t* arow[2] = {X8 + max(xr[0], 0L) * DH + o.x * 4,
                                    X8 + max(xr[1], 0L) * DH + o.x * 4};
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    STEEL_PRAGMA_UNROLL
    for (int g = 0; g < G; ++g) {
      STEEL_PRAGMA_NO_UNROLL
      for (int k = g * kCrG; k < (g + 1) * kCrG; k += 64) {
        int4 a[2], b[4][2];
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          a[r] = xr[r] >= 0 ? *(const device int4*)(arow[r] + k) : int4(0);
        }
        STEEL_PRAGMA_UNROLL
        for (int n = 0; n < 4; ++n) {
          STEEL_PRAGMA_UNROLL
          for (int r = 0; r < 2; ++r) {
            b[n][r] = *(const device int4*)(wrow[n][r] + k);
          }
        }
        oi_step_<4>(acc, a, b, op);
      }
      oi_fold_<4>(f, acc, xsr[0][g], xsr[1][g]);
    }
  }
  if (r16 < rows_in) {
    const device float* sge = Sgu + (long)e * 2 * I;
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 2; ++j) {
      const int c0 = n0 + j * 16 + o.x;
      const float4 sg4 = *(const device float4*)(sge + c0);
      const float4 su4 = *(const device float4*)(sge + I + c0);
      STEEL_PRAGMA_UNROLL
      for (int r = 0; r < 2; ++r) {
        half4 hv;
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          hv[c] = xr[r] >= 0
                      ? (half)oi_swiglu7_(f[2 * j][r][c] * sg4[c],
                                          f[2 * j + 1][r][c] * su4[c])
                      : (half)0;
        }
        *(threadgroup half4*)(Hs + (r16 + r * 8 + o.y) * kHl + cl +
                              j * 16 + o.x) = hv;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // h's rows turned and quantized: a simdgroup 8 rows.
  STEEL_PRAGMA_NO_UNROLL
  for (int rr = 0; rr < 8; ++rr) {
    const int rl = (int)sgid * 8 + rr;
    if (rl >= rows_in) { break; }
    const half2 hh = *(const threadgroup half2*)(Hs + rl * kHl + lane * 2);
    float v[2] = {hh[0], hh[1]};
    oi_fwht64_(v);
    float m = max(abs(v[0]), abs(v[1]));
    m = simd_max(m);
    const float sc = m > 0.0f ? m / 127.0f : 1.0f;
    const float inv = 1.0f / sc;
    char2 q;
    q[0] = (char)clamp(rint(v[0] * inv), -127.0f, 127.0f);
    q[1] = (char)clamp(rint(v[1] * inv), -127.0f, 127.0f);
    const long slot = (long)t * kOiTm + rl;
    *(device char2*)(H8 + slot * I + cg * 64 + lane * 2) = q;
    if (lane == 0) { hs[slot * (I / 64) + cg] = sc; }
  }
}

template <int DH, int RG = kCrG>
METAL_FUNC void
om_down_i8_body(const device int8_t* H8, const device float* hs,
                const device int* sdst, const device float* prob,
                const device int* tile2e, const device int* items,
                const device int8_t* Wd, const device float* Sd,
                device float* Y, const int I, uint2 tg, uint sgid,
                ushort lane)
{
  // A simdgroup 32 rows (one sorted tile) x 32 columns: 2 x 4 simdgroups,
  // the threadgroup an item's 64 rows x 128 columns.
  const int it = items[tg.y];
  if (it < 0) { return; }
  const int t = it >> 2, rows_in = ((it & 3) + 1) * kOiTm;
  const int e = tile2e[t];
  if (e < 0) { return; }
  const int wm = (int)sgid >> 2, wn = (int)sgid & 3;   // 4 x 4
  const int r32 = 32 * wm;
  if (r32 >= rows_in) { return; }
  const int slot0 = t * kOiTm + r32;
  const short2 o = oi_coord_(lane);
  const int G = I / RG;
  int dst[2][2];
  bool any = false;
  STEEL_PRAGMA_UNROLL
  for (int m = 0; m < 2; ++m) {
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      dst[m][r] = sdst[slot0 + m * 16 + r * 8 + o.y];
      any = any || dst[m][r] >= 0;
    }
  }
  if (!simd_any(any)) { return; }
  const int n0 = (int)tg.x * 128 + 32 * wn;
  const device int8_t* wd = Wd + (long)e * DH * I;
  const device int8_t* wrow[2][2];
  const device int8_t* arow[2][2];
  const device float* hsr[2][2];
  STEEL_PRAGMA_UNROLL
  for (int n = 0; n < 2; ++n) {
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      wrow[n][r] = wd + (long)(n0 + n * 16 + r * 8 + o.y) * I + o.x * 4;
      const long slot = slot0 + n * 16 + r * 8 + o.y;
      arow[n][r] = H8 + slot * I + o.x * 4;
      hsr[n][r] = hs + slot * G;
    }
  }
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  vec<int32_t, 8> acc[2][2];
  float4 f[2][2][2];
  STEEL_PRAGMA_UNROLL
  for (int m = 0; m < 2; ++m) {
    STEEL_PRAGMA_UNROLL
    for (int n = 0; n < 2; ++n) {
      acc[m][n] = vec<int32_t, 8>(0);
      f[m][n][0] = f[m][n][1] = float4(0.0f);
    }
  }
  STEEL_PRAGMA_NO_UNROLL
  for (int g = 0; g < G; ++g) {
    STEEL_PRAGMA_NO_UNROLL
    for (int k = g * RG; k < (g + 1) * RG; k += 64) {
      int4 a[2][2], b[2][2];
      STEEL_PRAGMA_UNROLL
      for (int m = 0; m < 2; ++m) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          a[m][r] = *(const device int4*)(arow[m][r] + k);
          b[m][r] = *(const device int4*)(wrow[m][r] + k);
        }
      }
      STEEL_PRAGMA_UNROLL
      for (int m = 0; m < 2; ++m) { oi_step_<2>(acc[m], a[m], b, op); }
    }
    STEEL_PRAGMA_UNROLL
    for (int m = 0; m < 2; ++m) {
      oi_fold_<2>(f[m], acc[m], hsr[m][0][g], hsr[m][1][g]);
    }
  }
  STEEL_PRAGMA_UNROLL
  for (int m = 0; m < 2; ++m) {
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      if (dst[m][r] < 0) { continue; }
      const float pr = prob[dst[m][r]];
      const long slot = slot0 + m * 16 + r * 8 + o.y;
      STEEL_PRAGMA_UNROLL
      for (int n = 0; n < 2; ++n) {
        const int c0 = n0 + n * 16 + o.x;
        const float4 s4 = *(const device float4*)(Sd + (long)e * DH + c0);
        *(device float4*)(Y + slot * DH + c0) = f[m][n][r] * s4 * pr;
      }
    }
  }
}

}  // namespace

#define MAGI2_OM_SPLIT_I8(DH)                                               \
  kernel void magi2_om_gu_i8_##DH(                                          \
      const device int8_t* X8 [[buffer(0)]],                                \
      const device float* xs [[buffer(1)]],                                 \
      const device int* srow [[buffer(2)]],                                 \
      const device int* tile2e [[buffer(3)]],                               \
      const device int* items [[buffer(4)]],                                \
      const device int8_t* Wgu [[buffer(5)]],                               \
      const device float* Sgu [[buffer(6)]],                                \
      device half* h [[buffer(7)]],                                         \
      constant int& I [[buffer(8)]],                                        \
      constant int& gh [[buffer(9)]],                                       \
      constant int& oh [[buffer(10)]],                                      \
      uint2 tg [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                         \
      uint lane [[thread_index_in_simdgroup]])                              \
  {                                                                         \
    om_gu_i8_body<DH>(X8, xs, srow, tile2e, items, Wgu, Sgu, h, I, gh, oh,  \
                      tg, sgid, (ushort)lane);                                      \
  }                                                                         \
  kernel void magi2_om_down_i8_##DH(                                        \
      const device int8_t* H8 [[buffer(0)]],                                \
      const device float* hs [[buffer(1)]],                                 \
      const device int* sdst [[buffer(2)]],                                 \
      const device float* prob [[buffer(3)]],                               \
      const device int* tile2e [[buffer(4)]],                               \
      const device int* items [[buffer(5)]],                                \
      const device int8_t* Wd [[buffer(6)]],                                \
      const device float* Sd [[buffer(7)]],                                 \
      device float* Y [[buffer(8)]],                                        \
      constant int& I [[buffer(9)]],                                        \
      uint2 tg [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                         \
      uint lane [[thread_index_in_simdgroup]])                              \
  {                                                                         \
    om_down_i8_body<DH>(H8, hs, sdst, prob, tile2e, items, Wd, Sd, Y, I,    \
                        tg, sgid, (ushort)lane);                                    \
  }
MAGI2_OM_SPLIT_I8(256)
MAGI2_OM_SPLIT_I8(512)

#define MAGI2_OM_GUH_I8(DH)                                                 \
  kernel void magi2_om_guh_i8_##DH(                                         \
      const device int8_t* X8 [[buffer(0)]],                                \
      const device float* xs [[buffer(1)]],                                 \
      const device int* srow [[buffer(2)]],                                 \
      const device int* tile2e [[buffer(3)]],                               \
      const device int* items [[buffer(4)]],                                \
      const device int8_t* Wgu [[buffer(5)]],                               \
      const device float* Sgu [[buffer(6)]],                                \
      device int8_t* H8 [[buffer(7)]],                                      \
      device float* hs [[buffer(8)]],                                       \
      constant int& I [[buffer(9)]],                                        \
      constant int& gh [[buffer(10)]],                                      \
      constant int& oh [[buffer(11)]],                                      \
      uint2 tg [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                         \
      uint lane [[thread_index_in_simdgroup]])                              \
  {                                                                         \
    threadgroup half Hs[64 * kCrG];                                         \
    om_guh_i8_body<DH>(X8, xs, srow, tile2e, items, Wgu, Sgu, H8, hs, I,    \
                       gh, oh, tg, sgid, (ushort)lane, Hs);                 \
  }
MAGI2_OM_GUH_I8(256)
MAGI2_OM_GUH_I8(512)

#define MAGI2_OM_64_I8(DH)                                                  \
  kernel void magi2_om_guh64_i8_##DH(                                       \
      const device int8_t* X8 [[buffer(0)]],                                \
      const device float* xs [[buffer(1)]],                                 \
      const device int* srow [[buffer(2)]],                                 \
      const device int* tile2e [[buffer(3)]],                               \
      const device int* items [[buffer(4)]],                                \
      const device int8_t* Wgu [[buffer(5)]],                               \
      const device float* Sgu [[buffer(6)]],                                \
      device int8_t* H8 [[buffer(7)]],                                      \
      device float* hs [[buffer(8)]],                                       \
      constant int& I [[buffer(9)]],                                        \
      constant int& gh [[buffer(10)]],                                      \
      constant int& oh [[buffer(11)]],                                      \
      uint2 tg [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                         \
      uint lane [[thread_index_in_simdgroup]])                              \
  {                                                                         \
    threadgroup half Hs[128 * 64];                                          \
    om_guh64_i8_body<DH>(X8, xs, srow, tile2e, items, Wgu, Sgu, H8, hs, I,  \
                         gh, oh, tg, sgid, (ushort)lane, Hs);               \
  }                                                                         \
  kernel void magi2_om_down64_i8_##DH(                                      \
      const device int8_t* H8 [[buffer(0)]],                                \
      const device float* hs [[buffer(1)]],                                 \
      const device int* sdst [[buffer(2)]],                                 \
      const device float* prob [[buffer(3)]],                               \
      const device int* tile2e [[buffer(4)]],                               \
      const device int* items [[buffer(5)]],                                \
      const device int8_t* Wd [[buffer(6)]],                                \
      const device float* Sd [[buffer(7)]],                                 \
      device float* Y [[buffer(8)]],                                        \
      constant int& I [[buffer(9)]],                                        \
      uint2 tg [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                         \
      uint lane [[thread_index_in_simdgroup]])                              \
  {                                                                         \
    om_down_i8_body<DH, 64>(H8, hs, sdst, prob, tile2e, items, Wd, Sd, Y,   \
                            I, tg, sgid, (ushort)lane);                     \
  }
MAGI2_OM_64_I8(256)
MAGI2_OM_64_I8(512)

namespace {
}  // namespace

// The int8 experts."""

//   0:X8 1:srow 2:sdst 3:prob 4:tile2e 5:Wgu8 [E, 2I, DH] 6:Sgu [E, 2I]
//   7:Wd8 [E, DH, I] 8:Y 9:I 10:gh 11:oh 12:xs (a float a 256 of X8)
//   13:Sd [E, DH]
//   grid (256 * tiles), threadgroup 256. I % 256 == 0.
#define MAGI2_EXPERT_OM_I8(DH)                                              \
  kernel void magi2_moe_expert_om_i8_##DH(                                  \
      const device int8_t* X8 [[buffer(0)]],                                \
      const device int* srow [[buffer(1)]],                                 \
      const device int* sdst [[buffer(2)]],                                 \
      const device float* prob [[buffer(3)]],                               \
      const device int* tile2e [[buffer(4)]],                               \
      const device int8_t* Wgu [[buffer(5)]],                               \
      const device float* Sgu [[buffer(6)]],                                \
      const device int8_t* Wd [[buffer(7)]],                                \
      device float* Y [[buffer(8)]],                                        \
      constant int& I [[buffer(9)]],                                        \
      constant int& gh [[buffer(10)]],                                      \
      constant int& oh [[buffer(11)]],                                      \
      const device float* xs [[buffer(12)]],                                \
      const device float* Sd [[buffer(13)]],                                \
      uint tile [[threadgroup_position_in_grid]],                           \
      uint sgid [[simdgroup_index_in_threadgroup]],                         \
      uint lid [[thread_index_in_threadgroup]])                             \
  {                                                                         \
    threadgroup half Hh[kOiTm * kOiHl];                                     \
    threadgroup int8_t Hq[kOiTm * kOiQl];                                   \
    threadgroup float hsc[kOiTm];                                           \
    expert_om_i8_body<DH>(X8, xs, srow, sdst, prob, tile2e, Wgu, Sgu, Wd,   \
                          Sd, Y, I, gh, oh, tile, sgid, lid, Hh, Hq, hsc);  \
  }

MAGI2_EXPERT_OM_I8(256)
MAGI2_EXPERT_OM_I8(512)

#else

#define MAGI2_OM_SPLIT_STUB(NAME)                                           \
  kernel void NAME(device float* Y [[buffer(8)]],                           \
                   uint tid [[thread_position_in_grid]])                    \
  {                                                                         \
    (void)Y;                                                                \
    (void)tid;                                                              \
  }
MAGI2_OM_SPLIT_STUB(magi2_om_gu_i8_256)
MAGI2_OM_SPLIT_STUB(magi2_om_gu_i8_512)
MAGI2_OM_SPLIT_STUB(magi2_om_down_i8_256)
MAGI2_OM_SPLIT_STUB(magi2_om_down_i8_512)
MAGI2_OM_SPLIT_STUB(magi2_om_guh_i8_256)
MAGI2_OM_SPLIT_STUB(magi2_om_guh_i8_512)
MAGI2_OM_SPLIT_STUB(magi2_om_guh64_i8_256)
MAGI2_OM_SPLIT_STUB(magi2_om_guh64_i8_512)
MAGI2_OM_SPLIT_STUB(magi2_om_down64_i8_256)
MAGI2_OM_SPLIT_STUB(magi2_om_down64_i8_512)

kernel void magi2_moe_expert_om_i8_256(device float* Y [[buffer(8)]],
                                       uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}
kernel void magi2_moe_expert_om_i8_512(device float* Y [[buffer(8)]],
                                       uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}

#endif
