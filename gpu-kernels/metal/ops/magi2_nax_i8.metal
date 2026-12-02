// magi2_nax_i8.metal -- MAGI-2-preview's routed experts in INT8 on the
// matrix cores: W8A8, the weights symmetric int8 a scale an OUTPUT column
// (converted at load, from the bf16 weights or a model-quantize pack:
// magi2_expert_w_i8 / _rot), the activations int8 a scale a ROW -- each
// head's 256-wide row of x (magi2_expert_x_i8, before the experts), and
// each row's h every 128 of the hidden, in threadgroup memory. The rotated
// tiers (fast, token) turn x and the gate / up weights' input axis by one
// orthonormal 256-point Walsh-Hadamard transform (W x = (W H)(H x)):
// outlier channels spread before they are quantized; h is not turned.
// The products in int32 (the fragment MMA runs int8 at twice f16),
// scaled into f32: gate and up, swiglu7, down folded into f32 a pass --
// the bf16 kernel's tiles, sort and output (magi2_nax_experts.h).
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// The orthonormal 256-point Walsh-Hadamard transform of a row a
// simdgroup holds, element lane * 8 + i in v[i]: strides 1, 2, 4 in the
// lane, 8 ... 128 across lanes; then 1 / 16.
inline void
fwht256_(thread float (&v)[8], uint lane)
{
  // Every index a constant once unrolled: the register array never
  // spills to thread memory (as i8c_fwht's did).
  #pragma clang loop unroll(full)
  for (short h = 1; h < 8; h *= 2) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
      if ((i & h) == 0) {
        const float a = v[i], b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
    }
  }
  #pragma clang loop unroll(full)
  for (ushort m = 1; m < 32; m *= 2) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
      const float o = simd_shuffle_xor(v[i], m);
      v[i] = (lane & m) != 0 ? o - v[i] : v[i] + o;
    }
  }
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) { v[i] *= 0.0625f; }
}

// A row of x [rows, 256] to int8 with its scale (max |x| / 127; 0 rows a
// scale of 1). One simdgroup a row, 8 values a lane.
// rot: turned first by the transform (the rotated tiers).
//   0:X 1:X8 2:xs 3:rows 4:rot   grid (32, rows), threadgroup (32, 1)
kernel void magi2_expert_x_i8(
    const device elt* X  [[buffer(0)]],
    device char*      X8 [[buffer(1)]],
    device float*     xs [[buffer(2)]],
    constant int&     rows [[buffer(3)]],
    constant int&     rot  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
  const int r = (int)gid.y;
  if (r >= rows) { return; }
  const device elt* x = X + (long)r * 256 + lane * 8;
  float v[8];
  for (int i = 0; i < 8; ++i) { v[i] = (float)x[i]; }
  if (rot != 0) { fwht256_(v, lane); }
  float m = 0.0f;
  for (int i = 0; i < 8; ++i) { m = max(m, abs(v[i])); }
  m = simd_max(m);
  const float s = m > 0.0f ? m / 127.0f : 1.0f;
  const float inv = 1.0f / s;
  device char* o = X8 + (long)r * 256 + lane * 8;
  for (int i = 0; i < 8; ++i) {
    o[i] = (char)clamp(rint(v[i] * inv), -127.0f, 127.0f);
  }
  if (lane == 0) { xs[r] = s; }
}

// A weight [E, R, C] (row-major; R the input, C the output: Wg / Wu
// [E, 256, I], Wd [E, I, 256]) to int8 TRANSPOSED [E, C, R] -- the B
// operand's rows the output columns -- in 16 x 16 TILES, so a fragment is
// 256 contiguous bytes: an expert's tile (c / 16, r / 16) at
// ((c / 16) * (R / 16) + r / 16) * 256, in fragment order (frag_pos_) --
// with a scale a column (max |w| / 127). From bf16 (B 0) or a pack's
// affine codes of B bits along C in groups of 64 (scale s, bias z
// [E * R, C / 64]): 8
// only -- a 4-bit pack keeps its own kernel (int8 twice its bytes).
//   0:W (codes) 1:W8 2:ws 3:E 4:R 5:C 6:S 7:Z
//   grid (C, E), threadgroup (min(C, 256), 1); one thread a column.
// Where a 16 x 16 fragment's element (row, col) sits when the tile is
// stored in FRAGMENT ORDER: lane * 8 + i * 4 + c, the lane holding it by
// BaseNAXFrag::get_coord (fm = row % 8, i = row / 8; fn = col & ~3,
// c = col % 4) -- each lane's eight bytes one aligned 8-byte load.
inline int
frag_pos_(int row, int col)
{
  const int fm = row % 8, i = row / 8, f4 = col / 4, c = col % 4;
  const int lane = (f4 & 1) | ((fm & 1) << 1) | (((fm >> 1) & 1) << 2) |
                   ((f4 >> 1) << 3) | ((fm >> 2) << 4);
  return lane * 8 + i * 4 + c;
}

template <int B>
inline float
w_at_(const device uint* q, const device elt* w, const device elt* s,
      const device elt* z, long row, int col, int C)
{
  if (B == 0) { return (float)w[row * C + col]; }
  const int wpr = C * B / 32, gpr = C / 64;
  const uint word = B == 8 ? q[row * wpr + col / 4]
                           : q[row * wpr + col / 8] >> (4 * (col % 8));
  const uint code = B == 8 ? (word >> (8 * (col % 4))) & 0xFFu : word & 0xFu;
  // Rounded to the model's element as the bf16 kernel's WAff widens it:
  // a pack converts to its dequantized twin's codes and scales exactly.
  return (float)(elt)fma((float)s[row * gpr + col / 64], (float)code,
                         (float)z[row * gpr + col / 64]);
}

#define MAGI2_EXPERT_W_I8(NAME, B)                                         \
kernel void NAME(                                                          \
    const device uint* Q  [[buffer(0)]],                                   \
    device char*       W8 [[buffer(1)]],                                   \
    device float*      ws [[buffer(2)]],                                   \
    constant int&      E  [[buffer(3)]],                                   \
    constant int&      R  [[buffer(4)]],                                   \
    constant int&      C  [[buffer(5)]],                                   \
    const device elt*  S  [[buffer(6)]],                                   \
    const device elt*  Z  [[buffer(7)]],                                   \
    uint2 gid [[thread_position_in_grid]])                                 \
{                                                                          \
  const int col = (int)gid.x, e = (int)gid.y;                              \
  if (col >= C || e >= E) { return; }                                      \
  const device elt* W = (const device elt*)Q;                              \
  const long r0 = (long)e * R;                                             \
  float m = 0.0f;                                                          \
  for (int r = 0; r < R; ++r) {                                            \
    m = max(m, abs(w_at_<B>(Q, W, S, Z, r0 + r, col, C)));                 \
  }                                                                        \
  const float s = m > 0.0f ? m / 127.0f : 1.0f;                            \
  const float inv = 1.0f / s;                                              \
  device char* o = W8 + (long)e * C * R + (long)(col / 16) * R * 16;     \
  for (int r = 0; r < R; ++r) {                                            \
    o[(r / 16) * 256 + frag_pos_(col % 16, r % 16)] =                      \
        (char)clamp(rint(w_at_<B>(Q, W, S, Z, r0 + r, col, C) * inv),      \
                    -127.0f, 127.0f);                                      \
  }                                                                        \
  ws[(long)e * C + col] = s;                                               \
}
MAGI2_EXPERT_W_I8(magi2_expert_w_i8, 0)
MAGI2_EXPERT_W_I8(magi2_expert_w_i8_q8, 8)

// ...a gate or up weight (R = 256) TURNED first along its input axis by
// fwht256_'s transform, column by column: a threadgroup an expert's 16
// columns, the 256 x 16 block in threadgroup memory. Buffers as above.
//   grid (C / 16 * 256, E) threads, threadgroup (256, 1).
#define MAGI2_EXPERT_W_I8_ROT(NAME, B)                                     \
kernel void NAME(                                                          \
    const device uint* Q  [[buffer(0)]],                                   \
    device char*       W8 [[buffer(1)]],                                   \
    device float*      ws [[buffer(2)]],                                   \
    constant int&      E  [[buffer(3)]],                                   \
    constant int&      R  [[buffer(4)]],                                   \
    constant int&      C  [[buffer(5)]],                                   \
    const device elt*  S  [[buffer(6)]],                                   \
    const device elt*  Z  [[buffer(7)]],                                   \
    uint2 tgp [[threadgroup_position_in_grid]],                            \
    uint  t   [[thread_index_in_threadgroup]])                             \
{                                                                          \
  threadgroup float T[256 * 17];                                           \
  threadgroup float P[16 * 16];                                            \
  const int c0 = (int)tgp.x * 16, e = (int)tgp.y;                          \
  if (e >= E || R != 256) { return; }                                      \
  const device elt* W = (const device elt*)Q;                              \
  const long r0 = (long)e * R;                                             \
  for (int c = 0; c < 16; ++c) {                                           \
    T[t * 17 + c] = w_at_<B>(Q, W, S, Z, r0 + t, c0 + c, C);               \
  }                                                                        \
  for (int h = 1; h < 256; h *= 2) {                                       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    for (int q = 0; q < 8; ++q) {                                          \
      const int pidx = (int)t + 256 * q, c = pidx % 16, pr = pidx / 16;    \
      const int i = (pr / h) * 2 * h + pr % h, j = i + h;                  \
      const float a = T[i * 17 + c], b = T[j * 17 + c];                    \
      T[i * 17 + c] = a + b;                                               \
      T[j * 17 + c] = a - b;                                               \
    }                                                                      \
  }                                                                        \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  {                                                                        \
    const int c = (int)t % 16, rb = ((int)t / 16) * 16;                    \
    float m = 0.0f;                                                        \
    for (int r = rb; r < rb + 16; ++r) {                                   \
      m = max(m, abs(T[r * 17 + c]));                                      \
    }                                                                      \
    P[((int)t / 16) * 16 + c] = m;                                         \
  }                                                                        \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  if (t < 16) {                                                            \
    float m = 0.0f;                                                        \
    for (int k = 0; k < 16; ++k) { m = max(m, P[k * 16 + t]); }            \
    m *= 0.0625f;                                                          \
    const float sc = m > 0.0f ? m / 127.0f : 1.0f;                         \
    P[t] = sc;                                                             \
    ws[(long)e * C + c0 + t] = sc;                                         \
  }                                                                        \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  for (int c = 0; c < 16; ++c) {                                           \
    const int col = c0 + c;                                                \
    const float v = T[t * 17 + c] * 0.0625f / P[c];                        \
    device char* o = W8 + (long)e * C * R + (long)(col / 16) * R * 16;     \
    o[(t / 16) * 256 + frag_pos_(col % 16, (int)t % 16)] =                 \
        (char)clamp(rint(v), -127.0f, 127.0f);                             \
  }                                                                        \
}
MAGI2_EXPERT_W_I8_ROT(magi2_expert_w_i8_rot, 0)
MAGI2_EXPERT_W_I8_ROT(magi2_expert_w_i8_rot_q8, 8)

#if defined(__HAVE_TENSOR__)

#include "mlx/backend/metal/kernels/steel/attn/nax.h"

namespace {

using mlx::steel::BaseNAXFrag;
using mlx::steel::Int;

constexpr constant int kTm = 32;     // the sort's tile (kMaxm)
constexpr constant int kDh = 256;    // an expert head's width
constexpr constant int kDe = 64;     // the hidden chunk
constexpr constant int kWn = 2;
constexpr constant int kRows = 64;   // a work item's rows, at most
// Threadgroup rows of a chunk padded past its 64 bytes: a fragment's
// eight rows on eight banks, not two.
constexpr constant int kDp = 2 * kDe;  // a down pass's inputs
constexpr constant int kLd = kDp + 4;
constexpr constant int kLx = kDh + 4;   // ...and x's rows

// An int8 fragment (16 x 16, row-major at `ld`) in two 4-byte loads a
// lane: its rows fm and fm + 8, columns fn .. fn + 3 (get_coord) --
// BaseNAXFrag::load reads a byte at a time.
template <typename P>
METAL_FUNC void
load8_(thread BaseNAXFrag::dtype_frag_t<int8_t>& f, P src, int ld)
{
  const short2 sc = BaseNAXFrag::get_coord();
  const auto p = src + sc.y * ld + sc.x;
  const char4 a = *(reinterpret_cast<
      typename metal::conditional<
          metal::is_same_v<P, const threadgroup int8_t*>,
          const threadgroup char4*, const device char4*>::type>(p));
  const char4 b = *(reinterpret_cast<
      typename metal::conditional<
          metal::is_same_v<P, const threadgroup int8_t*>,
          const threadgroup char4*, const device char4*>::type>(p + 8 * ld));
  for (short c = 0; c < 4; ++c) {
    f[c] = (int8_t)a[c];
    f[4 + c] = (int8_t)b[c];
  }
}

// A weight fragment stored in fragment order (frag_pos_): one load a lane.
METAL_FUNC void
loadw_(thread BaseNAXFrag::dtype_frag_t<int8_t>& f, const device int8_t* t)
{
  f = *(const device BaseNAXFrag::dtype_frag_t<int8_t>*)(
      t + 8 * __metal_get_thread_index_in_simdgroup(ushort()));
}

inline float
swiglu7_(float g, float u)
{
  g = min(g, 7.0f);
  u = clamp(u, -7.0f, 7.0f);
  // The library's fast exp and divide (the build is -fno-fast-math): the
  // gate's sigmoid to a few ulp, ~7% of the kernel's time precise.
  return g * fast::divide(1.0f, 1.0f + fast::exp(-1.702f * g)) * (u + 1.0f);
}

}  // namespace

// The int8 experts: buffers as magi2_moe_expert_nax's, the operands int8.
//   0:X8 [rows, 256] 1:srow 2:sdst 3:prob 4:tile2e 5:Wg8 [E, I, 256]
//   6:Wu8 [E, I, 256] 7:Wd8 [E, 256, I] 8:Y 9:I 10:items 11:xs [rows]
//   12:sg [E, I] 13:su [E, I] 14:sd [E, 256]
//   dispatch as magi2_moe_expert_nax: 256 threads a work item.
kernel void magi2_moe_expert_nax_i8(
    const device int8_t*  X8     [[buffer(0)]],
    const device int*   srow   [[buffer(1)]],
    const device int*   sdst   [[buffer(2)]],
    const device float* prob   [[buffer(3)]],
    const device int*   tile2e [[buffer(4)]],
    const device int8_t*  Wg     [[buffer(5)]],
    const device int8_t*  Wu     [[buffer(6)]],
    const device int8_t*  Wd     [[buffer(7)]],
    device float*       Y      [[buffer(8)]],
    constant int&       I      [[buffer(9)]],
    const device int*   items  [[buffer(10)]],
    const device float* xs     [[buffer(11)]],
    const device float* sg     [[buffer(12)]],
    const device float* su     [[buffer(13)]],
    const device float* sd     [[buffer(14)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]])
{
  using Frag = BaseNAXFrag;
  using f8 = Frag::dtype_frag_t<int8_t>;
  using fi = Frag::dtype_frag_t<int32_t>;
  using ff = Frag::dtype_frag_t<float>;
  threadgroup int8_t Hq[kRows * kLd];    // h's chunk, int8
  // The item's rows of x, loaded once for every pass.
  threadgroup int8_t Xs[kRows * kLx];
  threadgroup float hm[kWn][kRows];      // a row's max, each half
  threadgroup float hsc[kRows];          // its scale a row

  const int it = items[tg];
  if (it < 0) { return; }                  // the whole threadgroup alike
  const int t = it >> 2, rows_in = ((it & 3) + 1) * kTm;
  const int e = tile2e[t];
  const int y_row = t * kTm;
  const short wm = (short)(sgid / kWn), wn = (short)(sgid % kWn);
  const int r16 = 16 * wm;
  const bool act = r16 < rows_in && srow[y_row + r16] >= 0;
  const short2 sc = Frag::get_coord();     // (fn, fm)
  const int s0 = y_row + r16 + sc.y, s1 = s0 + 8;
  const int xr0 = act ? srow[s0] : -1, xr1 = act ? srow[s1] : -1;
  const float xs0 = xr0 >= 0 ? xs[xr0] : 0.0f;
  const float xs1 = xr1 >= 0 ? xs[xr1] : 0.0f;
  const device int8_t* wg = Wg + (long)e * I * kDh;
  const device int8_t* wu = Wu + (long)e * I * kDh;
  const device int8_t* wd = Wd + (long)e * kDh * I;
  const device float* sge = sg + (long)e * I;
  const device float* sue = su + (long)e * I;
  const device float* sde = sd + (long)e * kDh;

  ff y[8];
  for (short j = 0; j < 8; ++j) { y[j] = ff(0.0f); }


  {
    // A thread a quarter of a row: 64 bytes.
    const int r = (int)lid >> 2, q = (int)lid & 3;
    const int slot = y_row + r;
    const int xr = r < rows_in ? srow[slot] : -1;
    threadgroup uint* dst = (threadgroup uint*)(Xs + r * kLx + 64 * q);
    const device uint4* src =
        (const device uint4*)(X8 + (long)max(xr, 0) * kDh + 64 * q);
    for (short v = 0; v < 4; ++v) {
      const uint4 w = xr >= 0 ? src[v] : uint4(0);
      dst[4 * v] = w.x;
      dst[4 * v + 1] = w.y;
      dst[4 * v + 2] = w.z;
      dst[4 * v + 3] = w.w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup int8_t* xt = (const threadgroup int8_t*)Xs + r16 * kLx;

  // A DOWN PASS EVERY TWO 64-wide chunks (128 inputs): its int32 sums
  // folded into f32 half as often. The first chunk's h waits in registers
  // until both rows' maxima are known: one scale a row for the 128.
  for (int c0 = 0; c0 < I; c0 += kDp) {
    ff hh[2][2];                           // [chunk][fragment]
    if (act) {
      float mrow[2] = {0.0f, 0.0f};
      STEEL_PRAGMA_UNROLL
      for (short hf = 0; hf < 2; ++hf) {
        fi g0 = fi(0), g1 = fi(0), u0 = fi(0), u1 = fi(0);
        const int nc = c0 + kDe * hf + 32 * wn;   // 32 columns
        #pragma clang loop unroll_count(4)
        for (int k = 0; k < kDh; k += 16) {
          f8 a;
          load8_(a, xt + k, kLx);
          f8 bg0, bg1, bu0, bu1;
          // B^T in tiles: columns nc / 16, inputs k / 16.
          const long tg0 = ((long)(nc / 16) * (kDh / 16) + k / 16) * 256;
          const long tg1 = tg0 + (kDh / 16) * 256;
          loadw_(bg0, wg + tg0);
          loadw_(bg1, wg + tg1);
          loadw_(bu0, wu + tg0);
          loadw_(bu1, wu + tg1);
          Frag::template mma<int32_t, int8_t, int8_t>(
              g0, g1, a, metal::false_type{}, bg0, bg1, metal::true_type{});
          Frag::template mma<int32_t, int8_t, int8_t>(
              u0, u1, a, metal::false_type{}, bu0, bu1, metal::true_type{});
        }
        // Scaled to f32 (the row's x scale by the column's), swiglu7 --
        // element i * 4 + c at row fm + i * 8, column fn + c; the lane's
        // four columns of each fragment one float4 a scale.
        const float4 ga = *(const device float4*)(sge + nc + sc.x);
        const float4 gb = *(const device float4*)(sge + nc + 16 + sc.x);
        const float4 ua = *(const device float4*)(sue + nc + sc.x);
        const float4 ub = *(const device float4*)(sue + nc + 16 + sc.x);
        for (short i = 0; i < 2; ++i) {
          const float xsr = i == 0 ? xs0 : xs1;
          for (short c = 0; c < 4; ++c) {
            const float va = swiglu7_((float)g0[i * 4 + c] * xsr * ga[c],
                                      (float)u0[i * 4 + c] * xsr * ua[c]);
            const float vb = swiglu7_((float)g1[i * 4 + c] * xsr * gb[c],
                                      (float)u1[i * 4 + c] * xsr * ub[c]);
            hh[hf][0][i * 4 + c] = va;
            hh[hf][1][i * 4 + c] = vb;
            mrow[i] = max(mrow[i], max(abs(va), abs(vb)));
          }
        }
      }
      // A row's max over this simdgroup's columns: the four lanes holding
      // a row differ in lane bits 0 and 3 (get_coord).
      for (short i = 0; i < 2; ++i) {
        float m = mrow[i];
        m = max(m, simd_shuffle_xor(m, 1));
        m = max(m, simd_shuffle_xor(m, 8));
        if (sc.x == 0) { hm[wn][r16 + sc.y + i * 8] = m; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each row's 128 to int8, a scale of its own (both halves' max).
    if (act) {
      for (short i = 0; i < 2; ++i) {
        const int r = r16 + sc.y + i * 8;
        const float m = max(hm[0][r], hm[1][r]);
        const float hs = m > 0.0f ? m / 127.0f : 1.0f;
        const float inv = 1.0f / hs;
        if (wn == 0 && sc.x == 0) { hsc[r] = hs; }
        for (short hf = 0; hf < 2; ++hf) {
          threadgroup int8_t* q = Hq + r * kLd + kDe * hf + 32 * wn + sc.x;
          for (short c = 0; c < 4; ++c) {
            q[c] = (int8_t)clamp(rint(hh[hf][0][i * 4 + c] * inv), -127.0f,
                                 127.0f);
            q[16 + c] = (int8_t)clamp(rint(hh[hf][1][i * 4 + c] * inv),
                                      -127.0f, 127.0f);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      // An output pair at a time: its int32 sum over the 128 folded into
      // y at once (16 ints live, not 64 -- registers, not spills).
      const float hs0 = hsc[r16 + sc.y], hs1 = hsc[r16 + sc.y + 8];
      // The rows' h once, all eight of its 16-wide steps.
      f8 a4[kDp / 16];
      for (short kk = 0; kk < kDp / 16; ++kk) {
        load8_(a4[kk], (const threadgroup int8_t*)Hq + r16 * kLd + 16 * kk,
               kLd);
      }
      for (short j = 0; j < 8; j += 2) {
        fi yi0 = fi(0), yi1 = fi(0);
        const int oc = 128 * wn + 16 * j;
        STEEL_PRAGMA_UNROLL
        for (short kk = 0; kk < kDp / 16; ++kk) {
          const int k = 16 * kk;
          const thread f8& a = a4[kk];
          f8 b0, b1;
          const long td0 = ((long)(oc / 16) * (I / 16) + (c0 + k) / 16) * 256;
          loadw_(b0, wd + td0);
          loadw_(b1, wd + td0 + (long)(I / 16) * 256);
          Frag::template mma<int32_t, int8_t, int8_t>(yi0, yi1, a,
                                                      metal::false_type{},
                                                      b0, b1,
                                                      metal::true_type{});
        }
        // The column's scale is the same for every chunk: at the end.
        for (short c = 0; c < 4; ++c) {
          y[j][c] += (float)yi0[c] * hs0;
          y[j][4 + c] += (float)yi0[4 + c] * hs1;
          y[j + 1][c] += (float)yi1[c] * hs0;
          y[j + 1][4 + c] += (float)yi1[4 + c] * hs1;
        }
      }
    }
    // No barrier here: the next pass writes hm after this one's second
    // barrier (its last read of hm), and Hq / hsc after its own first
    // (every simdgroup through this pass's down stage).
  }
  if (!act) { return; }

  // Out: y times the pair's prob at the slot's row, f32.
  for (short i = 0; i < 2; ++i) {
    const int slot = i == 0 ? s0 : s1;
    const int p = sdst[slot];
    if (p < 0) { continue; }
    const float pr = prob[p];
    device float* o = Y + (long)slot * kDh + 128 * wn + sc.x;
    for (short j = 0; j < 8; ++j) {
      for (short c = 0; c < 4; ++c) {
        o[16 * j + c] = y[j][i * 4 + c] * pr * sde[128 * wn + 16 * j + sc.x +
                                                   c];
      }
    }
  }
}

#else

kernel void magi2_moe_expert_nax_i8(device float* Y [[buffer(8)]],
                                    uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}

#endif
