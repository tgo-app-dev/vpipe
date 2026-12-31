// magi2_nax_om.metal -- MAGI-2's ROUTED EXPERTS on the M5's matrix cores
// (NAX), over the release's OUTPUT-MAJOR weights: W_gate_up [E, 2I, DH]
// (an expert's I gate rows, then its I up rows, each row DH inputs) and
// W_down [E, DH, I]. The twin of magi2.metal's magi2_moe_expert_om##DH:
// same buffers, same sorted 32-row tiles, same rounding points (g and u
// in f32, h rounded to the element type, y in f32) -- other sums' order.
//
// One threadgroup a 32-row tile of one expert, 8 simdgroups: WM = 2 down
// the rows (16 each), WN = 4 across. For a chunk of DE = 64 of the
// expert's hidden width, simdgroup (wm, wn) computes g AND u for its 16
// rows x 16 of the chunk's columns in ONE 16 x 32 x 16 product a K step
// (the right operand's 32 columns = 16 gate rows | the same 16 up rows,
// each read as a TRANSPOSED fragment: 4 consecutive inputs of a weight
// row, one 8-byte load), K = DH, A straight from X at the gathered rows;
// swiglu7 into the threadgroup's h [32, DE]; then, h whole, it adds its
// 16 rows x DH / 4 columns of y (K = DE, A from h, B the down rows
// transposed). y times the pair's prob, f32 [npad, DH] at its slot.
//   0:X 1:srow 2:sdst 3:prob 4:tile2e 5:Wgu 7:Wd 8:Y 9:I 10:gh 11:oh
//   (gh / oh: a group's rows (token, head of gh) read from X's (token,
//   head of oh); oh 0 as they are)
//   grid (256 * tiles), threadgroup 256. I % 64 == 0.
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

namespace {

using mlx::steel::BaseNAXFrag;
using mlx::steel::Int;

constexpr constant int kOmTm = 32;   // the sort's tile
constexpr constant int kOmDe = 64;   // the hidden chunk
constexpr constant int kOmWn = 4;
constexpr constant int kOmHld = kOmDe + 8;

inline float
om_swiglu7_(float g, float u)
{
  g = min(g, 7.0f);
  u = clamp(u, -7.0f, 7.0f);
  return g / (1.0f + exp(-1.702f * g)) * (u + 1.0f);
}

// A weight fragment read TRANSPOSED: rows n0 + fm (+ 8) of a row-major
// [rows, cols] matrix, columns k0 + fn .. + 3 -- the fragment of W^T's
// [k, n] block that matmul2d's transposed right operand takes.
template <typename Fe>
METAL_FUNC void
om_wfrag_(thread Fe& f, const device elt* w, long n0, int k0, int cols)
{
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const vec<elt, 4> v = *(const device vec<elt, 4>*)(
        w + (n0 + sc.y + 8 * i) * cols + k0 + sc.x);
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < 4; ++c) { f[i * 4 + c] = v[c]; }
  }
}

template <int DH>
METAL_FUNC void
expert_om_nax_body(const device elt* X, const device int* srow,
                   const device int* sdst, const device float* prob,
                   const device int* tile2e, const device elt* Wgu,
                   const device elt* Wd, device float* Y, const int I,
                   const int gh, const int oh, uint tile, uint sgid,
                   threadgroup elt* Hs)
{
  using Frag = BaseNAXFrag;
  using fe = Frag::dtype_frag_t<elt>;
  using ff = Frag::dtype_frag_t<float>;
  constexpr int YC = DH / kOmWn;       // y's columns a simdgroup
  constexpr int YF = YC / 16;          // ...in fragments
  static_assert(YF % 2 == 0, "head width");
  const int e = tile2e[tile];
  if (e < 0) { return; }               // the whole threadgroup alike
  const int s_row = (int)tile * kOmTm;
  const short wm = (short)(sgid / kOmWn), wn = (short)(sgid % kOmWn);
  const int r16 = 16 * wm;
  // A segment fills its slots from the first: a simdgroup whose first row
  // is a pad computes nothing (but keeps the barriers).
  const bool act = srow[s_row + r16] >= 0;
  const short2 sc = Frag::get_coord();     // (fn, fm)
  const int s0 = s_row + r16 + sc.y, s1 = s0 + 8;
  auto xrow = [&](int slot) -> long {
    const int row = act ? srow[slot] : -1;
    if (row < 0) { return -1; }
    return oh > 0 ? (long)(row / gh) * oh + row % gh : (long)row;
  };
  const long xr0 = xrow(s0), xr1 = xrow(s1);
  const device elt* x0 = X + max(xr0, 0L) * DH + sc.x;
  const device elt* x1 = X + max(xr1, 0L) * DH + sc.x;
  const device elt* wgu = Wgu + (long)e * 2 * I * DH;
  const device elt* wd = Wd + (long)e * DH * I;

  ff y[YF];
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < YF; ++j) { y[j] = ff(0.0f); }

  for (int c0 = 0; c0 < I; c0 += kOmDe) {
    if (act) {
      ff g = ff(0.0f), u = ff(0.0f);
      const long ng = c0 + 16 * wn;        // this simdgroup's gate rows
      STEEL_PRAGMA_NO_UNROLL
      for (int k = 0; k < DH; k += 16) {
        fe a;
        const vec<elt, 4> a0 = xr0 >= 0
                                   ? *(const device vec<elt, 4>*)(x0 + k)
                                   : vec<elt, 4>(0);
        const vec<elt, 4> a1 = xr1 >= 0
                                   ? *(const device vec<elt, 4>*)(x1 + k)
                                   : vec<elt, 4>(0);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          a[c] = a0[c];
          a[4 + c] = a1[c];
        }
        fe bg, bu;
        om_wfrag_(bg, wgu, ng, k, DH);
        om_wfrag_(bu, wgu, (long)I + ng, k, DH);
        Frag::template mma<float, elt, elt>(g, u, a, metal::false_type{},
                                            bg, bu, metal::true_type{});
      }
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; ++i) {
        threadgroup elt* hr =
            Hs + (r16 + sc.y + 8 * i) * kOmHld + 16 * wn + sc.x;
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          hr[c] = (elt)om_swiglu7_(g[i * 4 + c], u[i * 4 + c]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      STEEL_PRAGMA_NO_UNROLL
      for (int k = 0; k < kOmDe; k += 16) {
        fe a;
        Frag::load(a, (const threadgroup elt*)Hs + r16 * kOmHld + k,
                   kOmHld, Int<1>{});
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < YF; j += 2) {
          fe b0, b1;
          const long n0 = (long)YC * wn + 16 * j;
          om_wfrag_(b0, wd, n0, c0 + k, I);
          om_wfrag_(b1, wd, n0 + 16, c0 + k, I);
          Frag::template mma<float, elt, elt>(y[j], y[j + 1], a,
                                              metal::false_type{}, b0, b1,
                                              metal::true_type{});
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
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        o[16 * j + c] = y[j][i * 4 + c] * pr;
      }
    }
  }
}

}  // namespace

#define MAGI2_EXPERT_OM_NAX(DH)                                             \
  kernel void magi2_moe_expert_om_nax##DH(                                  \
      const device elt* X [[buffer(0)]],                                    \
      const device int* srow [[buffer(1)]],                                 \
      const device int* sdst [[buffer(2)]],                                 \
      const device float* prob [[buffer(3)]],                               \
      const device int* tile2e [[buffer(4)]],                               \
      const device elt* Wgu [[buffer(5)]],                                  \
      const device elt* Wd [[buffer(7)]],                                   \
      device float* Y [[buffer(8)]],                                        \
      constant int& I [[buffer(9)]],                                        \
      constant int& gh [[buffer(10)]],                                      \
      constant int& oh [[buffer(11)]],                                      \
      uint tile [[threadgroup_position_in_grid]],                           \
      uint sgid [[simdgroup_index_in_threadgroup]])                         \
  {                                                                         \
    threadgroup elt Hs[kOmTm * kOmHld];                                     \
    expert_om_nax_body<DH>(X, srow, sdst, prob, tile2e, Wgu, Wd, Y, I, gh,  \
                           oh, tile, sgid, Hs);                             \
  }

MAGI2_EXPERT_OM_NAX(256)
MAGI2_EXPERT_OM_NAX(512)

#else

// Tensor ops unavailable for this target: stubs so the metallib builds.
// The loader binds them only on a GPU with matrix cores.
kernel void magi2_moe_expert_om_nax256(device float* Y [[buffer(8)]],
                                       uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}
kernel void magi2_moe_expert_om_nax512(device float* Y [[buffer(8)]],
                                       uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}

#endif
