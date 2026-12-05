// qwen_moe_native_nax.metal -- a prefill's routed experts from a GGUF's
// own blocks on the M5 matrix cores: the twins of qwen_moe_native's
// qwen_native_grouped_swiglu / _down (the same sorted 32-row tiles, row
// gather, scatter store and buffers) as work items of up to 64 or 128
// rows of one expert (moe_tile_items_i32), the shape of
// affine_qmm_grouped_nax's nax64 kernels: a 64 x 64 weight tile staged in
// the element type, 4 x 2 simdgroups of NAXTile fragments, f32
// accumulators.
//
// A weight tile's 64 rows x 64 values are 256 sixteen-value pieces, one a
// thread, each widened in f32 as ggml_native.h's w32 widens it (Q4_K,
// Q5_K, Q6_K, IQ4_XS and Q8_0 four codes a word; the rest through w32)
// and rounded once to T. The gate | up launch stages the interleaved rows
// the SwiGLU store reads (row 2f gate f, 2f + 1 up f) from the two slabs;
// a simdgroup takes rows of one parity, so a layer whose gate and up are
// of different types diverges between simdgroups, not within one.
//
// The block types are function constants 0 / 1 / 2 (gate, up, down), so
// the widening's switch folds; unset, they are read from the arguments.
// Requires N % 64 == 0 and K % 64 == 0. Built only for the tensor-capable
// target (-std=metal4.0); bound only on a GPU with matrix cores.
// dispatch (threads): {N / 64 * 32, 8 * items, 1}, tg {32, 8, 1}.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT T;

#if defined(__HAVE_TENSOR__)

#include "mlx/backend/metal/kernels/steel/attn/nax.h"
#include "ops/ggml_native.h"

constant uint kXg [[function_constant(0)]];
constant uint kXu [[function_constant(1)]];
constant uint kXd [[function_constant(2)]];
constant bool kXgSet = is_function_constant_defined(kXg);
constant bool kXuSet = is_function_constant_defined(kXu);
constant bool kXdSet = is_function_constant_defined(kXd);

namespace {

using namespace ggml_native;
using mlx::steel::BaseNAXFrag;
using mlx::steel::NAXTile;
using mlx::steel::tile_matmad_nax;

constexpr constant int kBN = 64, kBK = 64;
constexpr constant int kWM = 4, kWN = 2;
constexpr constant int kBKp = kBK + 16 / sizeof(T);
constexpr constant float kIq4nl[16] = {-127.0f, -104.0f, -83.0f, -65.0f,
                                       -49.0f,  -35.0f,  -22.0f, -10.0f,
                                       1.0f,    13.0f,   25.0f,  38.0f,
                                       53.0f,   69.0f,   89.0f,  113.0f};

inline float4 u4f(const uint w) { return float4(as_type<uchar4>(w)); }
// 16 bytes at a 2-byte boundary (Q6_K's 210-byte blocks) / an 8-byte one
// (IQ4_XS's 136)
inline uint4 ld16_a2(const device uchar* p)
{
  const device ushort* u = (const device ushort*)p;
  uint4 r;
  for (int k = 0; k < 4; ++k) {
    r[k] = uint(u[2 * k]) | (uint(u[2 * k + 1]) << 16);
  }
  return r;
}
inline uint4 ld16_a8(const device uchar* p)
{
  const device uint2* u = (const device uint2*)p;
  const uint2 a = u[0], b = u[1];
  return uint4(a.x, a.y, b.x, b.y);
}

// Values 16 h .. 16 h + 15 of sub-block `sub` of a row of type t, each as
// w32 computes it.
inline void w16(const uint t, const device uchar* row, const int sub,
                const int h, const device ulong* tab, thread float* v)
{
  const int elems = block_elems(t);
  const device uchar* b = row + (long)(sub * 32 / elems) * block_bytes(t);
  const int ib = (sub * 32 % elems) / 32;
  switch (t) {
    case kQ8_0: {
      const float d = f16_at(b);
      const device packed_char4* q =
          (const device packed_char4*)(b + 2 + 16 * h);
      for (int i = 0; i < 4; ++i) {
        const char4 c = char4(q[i]);
        for (int k = 0; k < 4; ++k) { v[4 * i + k] = float(c[k]) * d; }
      }
      return;
    }
    case kQ4_K: {
      const float d = f16_at(b), mn = f16_at(b + 2);
      float s, m;
      scale_min_k4(ib, b + 4, s, m);
      const float d1 = d * s, m1 = mn * m;
      const uint4 w = *(const device uint4*)(b + 16 + 32 * (ib / 2) + 16 * h);
      const uint sh = (ib % 2) * 4;
      for (int k = 0; k < 4; ++k) {
        const float4 c = u4f((w[k] >> sh) & 0x0F0F0F0Fu);
        for (int j = 0; j < 4; ++j) { v[4 * k + j] = d1 * c[j] - m1; }
      }
      return;
    }
    case kQ5_K: {
      const float d = f16_at(b), mn = f16_at(b + 2);
      float s, m;
      scale_min_k4(ib, b + 4, s, m);
      const float d1 = d * s, m1 = mn * m;
      const uint4 w = *(const device uint4*)(b + 48 + 32 * (ib / 2) + 16 * h);
      const uint4 u = *(const device uint4*)(b + 16 + 16 * h);
      const uint sh = (ib % 2) * 4;
      for (int k = 0; k < 4; ++k) {
        const float4 c = u4f(((w[k] >> sh) & 0x0F0F0F0Fu) |
                             (((u[k] >> ib) & 0x01010101u) << 4));
        for (int j = 0; j < 4; ++j) { v[4 * k + j] = d1 * c[j] - m1; }
      }
      return;
    }
    case kQ6_K: {
      const float d = f16_at(b + 208);
      const int n = ib / 4, q4 = ib % 4;
      const uint4 w =
          ld16_a2(b + 64 * n + (q4 % 2 == 1 ? 32 : 0) + 16 * h);
      const uint4 u = ld16_a2(b + 128 + 32 * n + 16 * h);
      const device char* sc = (const device char*)(b + 192 + 8 * n);
      const float ds = d * float(sc[h + 2 * q4]);
      const uint sl = q4 < 2 ? 0u : 4u, shh = 2u * (uint)q4;
      for (int k = 0; k < 4; ++k) {
        const float4 c = u4f(((w[k] >> sl) & 0x0F0F0F0Fu) |
                             (((u[k] >> shh) & 0x03030303u) << 4));
        for (int j = 0; j < 4; ++j) { v[4 * k + j] = ds * (c[j] - 32.0f); }
      }
      return;
    }
    case kIQ4_XS: {
      const float d = f16_at(b);
      const uint sh = uint(b[2]) | (uint(b[3]) << 8);
      const int ls = int(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) |
                         (((sh >> (2 * ib)) & 3) << 4));
      const float dl = d * float(ls - 32);
      const uint4 w = ld16_a8(b + 8 + 16 * ib);
      const uint s4 = 4u * (uint)h;
      for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 4; ++j) {
          v[4 * k + j] = dl * kIq4nl[(w[k] >> (8 * j + s4)) & 0xFu];
        }
      }
      return;
    }
    default: {
      float a[32];
      w32(t, row, sub, tab, a);
      for (int j = 0; j < 16; ++j) { v[j] = a[16 * h + j]; }
      return;
    }
  }
}

template <bool kSwiglu, int kBM>
METAL_FUNC void
nax_impl(const device uchar* wa, const device uchar* wb, const uint ta,
           const uint tb, const long cwa, const long cwb,
           const device ulong* tab, const device T* x, device T* y,
           threadgroup T* Ws, const int K, const int N,
           const device int* tile2e, const device int* rows,
           const device int* items, uint3 tid, uint sgid, uint slid)
{
  constexpr short SM = kBM / kWM, SN = kBN / kWN, SK = 32;
  constexpr short TM = SM / 16, TN = SN / 16, TK = SK / 16;
  static_assert(TN % 2 == 0, "tile_matmad_nax wants even TN");

  const int it = items[tid.y];
  if (it < 0) { return; }
  const int tt = it >> 2, rows_in = ((it & 3) + 1) * 32;   // <= kBM
  const int e = tile2e[tt];
  const int y_row = tt * 32;                       // the sort's 32-row tile
  const int y_col = (int)tid.x * kBN;

  // This thread's piece of the weight tile: a row, a quarter of its 64
  // values a K step (sub-block p / 2, half p % 2). The SwiGLU's
  // interleaved rows: the first 128 threads the even (gate) rows.
  const uint t = sgid * 32 + slid;
  const int p = (int)(t & 3u);
  int rr;
  const device uchar* wrow;
  uint ty;
  if (kSwiglu) {
    const int par = (int)(t >> 7);
    rr = 2 * (int)((t & 127u) >> 2) + par;
    const int f = (y_col + rr) >> 1;
    ty = par != 0 ? tb : ta;
    wrow = (par != 0 ? wb + (long)e * cwb : wa + (long)e * cwa) +
           (long)f * row_bytes(ty, K);
  } else {
    rr = (int)(t >> 2);
    ty = ta;
    wrow = wa + (long)e * cwa + (long)(y_col + rr) * row_bytes(ta, K);
  }
  threadgroup T* wdst = Ws + rr * kBKp + 16 * p;

  const short tm = SM * (short)(sgid / kWN);
  const short tn = SN * (short)(sgid % kWN);
  const bool act = tm < rows_in && rows[y_row + tm] >= 0;
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* xr[TM][2];
  bool on[TM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < TM; ++i) {
    STEEL_PRAGMA_UNROLL
    for (short hh = 0; hh < 2; ++hh) {
      const int s = y_row + tm + i * 16 + sc.y + hh * 8;
      const int r = !act ? -1 : kSwiglu ? rows[s] : s;
      on[i][hh] = r >= 0;
      xr[i][hh] = x + (long)max(r, 0) * K + sc.x;
    }
  }

  NAXTile<float, TM, TN> Dt;
  Dt.clear();
  for (int k0 = 0; k0 < K; k0 += kBK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      float v[16];
      w16(ty, wrow, k0 / 32 + (p >> 1), p & 1, tab, v);
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < 16; j += 4) {
        *(threadgroup vec<T, 4>*)(wdst + j) =
            vec<T, 4>((T)v[j], (T)v[j + 1], (T)v[j + 2], (T)v[j + 3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      STEEL_PRAGMA_NO_UNROLL
      for (short kk = 0; kk < kBK; kk += SK) {
        NAXTile<T, TM, TK> At;
        NAXTile<T, TN, TK> Bt;
        volatile int compiler_barrier;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < TM; ++i) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < TK; ++j) {
            thread auto& f = At.frag_at(i, j);
            const int k = k0 + kk + j * 16;
            const vec<T, 4> a0 = on[i][0]
                ? *(const device vec<T, 4>*)(xr[i][0] + k) : vec<T, 4>(0);
            const vec<T, 4> a1 = on[i][1]
                ? *(const device vec<T, 4>*)(xr[i][1] + k) : vec<T, 4>(0);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
              f[c] = a0[c];
              f[4 + c] = a1[c];
            }
          }
        }
        Bt.template load<T, kBKp, 1>(Ws + tn * kBKp + kk);
        tile_matmad_nax(Dt, At, metal::bool_constant<false>{}, Bt,
                        metal::bool_constant<true>{});
        (void)compiler_barrier;
      }
    }
  }
  if (!act) { return; }

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < TM; ++i) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TN; ++j) {
      const thread auto& f = Dt.frag_at(i, j);
      const int col = y_col + tn + j * 16 + sc.x;
      STEEL_PRAGMA_UNROLL
      for (short hh = 0; hh < 2; ++hh) {
        const int slot = y_row + tm + i * 16 + sc.y + hh * 8;
        if (kSwiglu) {
          device T* o = y + (long)slot * (N / 2) + (col >> 1);
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; c += 2) {
            const float ga = f[hh * 4 + c], up = f[hh * 4 + c + 1];
            o[c >> 1] = (T)(ga / (1.0f + metal::exp(-ga)) * up);
          }
        } else {
          const int dr = rows[slot];
          if (dr < 0) { continue; }
          device T* o = y + (long)dr * N + col;
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; ++c) { o[c] = (T)f[hh * 4 + c]; }
        }
      }
    }
  }
}

}  // namespace

// gact[slot, I] = silu(gate . x[srow]) * (up . x[srow]) over the item's
// expert; part[sdst[slot], H] = down . gact[slot] over it. Items of up to
// BM / 32 tiles (moe_tile_items_i32's `per`).
#define QN_NAX(BM)                                                           \
  kernel void qwen_native_grouped_swiglu_nax##BM(                            \
      const device uchar* wg [[buffer(0)]],                                  \
      const device uchar* wu [[buffer(1)]],                                  \
      const device ulong* tab [[buffer(2)]],                                 \
      const device T* x [[buffer(3)]], device T* gact [[buffer(4)]],         \
      const device int* srow [[buffer(5)]],                                  \
      const device int* t2e [[buffer(6)]],                                   \
      const device int* items [[buffer(7)]],                                 \
      constant int& H [[buffer(8)]], constant int& I [[buffer(9)]],          \
      constant uint& tg_ [[buffer(10)]], constant uint& tu_ [[buffer(11)]],  \
      constant long& cwg [[buffer(12)]], constant long& cwu [[buffer(13)]],  \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                          \
      uint slid [[thread_index_in_simdgroup]])                               \
  {                                                                          \
    threadgroup T Ws[kBN * kBKp];                                            \
    nax_impl<true, BM>(wg, wu, kXgSet ? kXg : tg_, kXuSet ? kXu : tu_, cwg,  \
                       cwu, tab, x, gact, Ws, H, 2 * I, t2e, srow, items,    \
                       tid, sgid, slid);                                     \
  }                                                                          \
  kernel void qwen_native_grouped_down_nax##BM(                              \
      const device uchar* wd [[buffer(0)]],                                  \
      const device ulong* tab [[buffer(1)]],                                 \
      const device T* gact [[buffer(2)]], device T* part [[buffer(3)]],      \
      const device int* sdst [[buffer(4)]],                                  \
      const device int* t2e [[buffer(5)]],                                   \
      const device int* items [[buffer(6)]],                                 \
      constant int& I [[buffer(7)]], constant int& H [[buffer(8)]],          \
      constant uint& td_ [[buffer(9)]], constant long& cwd [[buffer(10)]],   \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                          \
      uint slid [[thread_index_in_simdgroup]])                               \
  {                                                                          \
    threadgroup T Ws[kBN * kBKp];                                            \
    nax_impl<false, BM>(wd, wd, kXdSet ? kXd : td_, 0u, cwd, 0, tab, gact,   \
                        part, Ws, I, H, t2e, sdst, items, tid, sgid, slid);  \
  }

QN_NAX(64)
QN_NAX(128)

#endif  // __HAVE_TENSOR__
