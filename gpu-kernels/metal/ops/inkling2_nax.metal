// inkling2_nax.metal -- Inkling 2's prefill on the matrix cores (NAX): the
// twins of inkling2.metal's ink_grouped_situ / ink_grouped_down (the
// routed experts over sorted 32-row tiles of one expert) and of ink_attn
// for a prefill piece's rows.
//
// The experts: deepseek_v41_nax.metal's shape (after MLX's
// affine_gather_qmm_rhs_nax) -- a 64 x 64 tile of the expert's weight
// widened into threadgroup memory by the GGUF block decode (ggml_native.h,
// the type a function constant as in inkling2.metal), 2 x 2 simdgroups
// each 16 x 32 of a 32 x 64 output tile, the K step as NAXTile fragments
// with f32 accumulators, each thread reading its two activation rows from
// device memory. The weights are staged in the element type: an NVFP4
// value (E2M1 x UE4M3) is exact there; the per-expert scale multiplies
// the f32 sums as the simdgroup kernels' does.
//
// The attention: a simdgroup takes 16 query rows of one head through the
// keys [lo, pos] their rows see, 32 a block from the context's paged pool:
// S = Q K^T on NAX fragments (f32), plus table[r, h, pos - k] where pos -
// k < ext, keys outside a row's [lo, pos] -inf; the online softmax in base
// 2 starting from the row's sink logit; P rounded to T before both its row
// sum and O += P V (the product reads its f32 operand at T's width, so the
// sum is of the weights it multiplies).
//
// Built only for the tensor-capable target (-std=metal4.0); bound only on
// a GPU with matrix cores.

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
#include "ggml_native.h"

namespace {

using mlx::steel::BaseNAXFrag;
using mlx::steel::NAXTile;
using mlx::steel::tile_matmad_nax;

constant uint kWType [[function_constant(0)]];
constant bool kWTypeSet = is_function_constant_defined(kWType);
inline uint ink_type(const uint t) { return kWTypeSet ? kWType : t; }

inline float ink_situ(float g, float u, float gc, float uc)
{
  return gc * precise::tanh(g / gc) * (1.0f / (1.0f + exp(-g))) *
         (uc * precise::tanh(u / uc));
}

constexpr constant int kBM = 32;     // = the sort's tile
constexpr constant int kBN = 64;
constexpr constant int kBK = 64;
constexpr constant int kBKp = kBK + 16 / sizeof(T);   // padded row
constexpr constant int kWN = 2;
constexpr constant short kSM = kBM / 2, kSN = kBN / kWN, kSK = 32;
constexpr constant short kTN = kSN / 16, kTK = kSK / 16;

// A 64 x 64 tile of an expert's rows (GGUF blocks of type t) into Ws as T:
// thread t takes row t / 2, the 32 values of sub-block 2 k + t % 2 of the
// K step k -- widened in f32, rounded once to T.
struct GgTile {
  const device uchar* row;
  const device ulong* tab;
  const uint type;
  threadgroup T* dst;
  int sub;
  METAL_FUNC GgTile(const device uchar* codes, const uint type_,
                    const device ulong* tab_, const int K, const int row0,
                    threadgroup T* Ws, uint t)
      : tab(tab_), type(type_), sub((int)(t & 1u)) {
    const int r = (int)(t >> 1);
    row = codes + (long)(row0 + r) * ggml_native::row_bytes(type_, K);
    dst = Ws + r * kBKp + 32 * (int)(t & 1u);
  }
  METAL_FUNC void load() const {
    float v[32];
    ggml_native::w32(type, row, sub, tab, v);
#pragma unroll
    for (int j = 0; j < 32; j += 4) {
      *(threadgroup vec<T, 4>*)(dst + j) =
          vec<T, 4>((T)v[j], (T)v[j + 1], (T)v[j + 2], (T)v[j + 3]);
    }
  }
  METAL_FUNC void next() { sub += 2; }   // a K step: 64 values
};

// This thread's two activation rows' K step into a fragment tile.
METAL_FUNC void
load_rows(thread NAXTile<T, 1, kTK>& At, const device T* x0,
          const device T* x1, const bool on0, const bool on1, const int k)
{
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < kTK; ++j) {
    thread auto& f = At.frag_at(0, j);
    const int kj = k + j * 16;
    const vec<T, 4> a0 = on0 ? *(const device vec<T, 4>*)(x0 + kj)
                             : vec<T, 4>(0);
    const vec<T, 4> a1 = on1 ? *(const device vec<T, 4>*)(x1 + kj)
                             : vec<T, 4>(0);
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < 4; ++c) {
      f[c] = a0[c];
      f[4 + c] = a1[c];
    }
  }
}

}  // namespace

// gact[row, f] = SITU(gate_f . x[srow[row]] * s, up_f . x[srow[row]] * s)
// for the tile's 32 sorted rows (srow < 0 a pad: zeros), gate rows [0, I)
// and up rows [I, 2I) of the expert's slab (cw bytes apart), s the
// expert's scale (has_scale) or 1. ink_grouped_situ's buffers. I % 64 ==
// 0, H % 64 == 0. dispatch (threads) {I / 64 * 32, tiles * 2, 2}, tg {32,
// 2, 2}.
kernel void ink_grouped_situ_nax(const device uchar* wgu [[buffer(0)]],
                                 const device ulong* tab [[buffer(1)]],
                                 const device T* x [[buffer(2)]],
                                 device T* gact [[buffer(3)]],
                                 const device int* srow [[buffer(4)]],
                                 const device int* t2e [[buffer(5)]],
                                 const device float* escale [[buffer(6)]],
                                 constant int& H [[buffer(7)]],
                                 constant int& I [[buffer(8)]],
                                 constant uint& t_ [[buffer(9)]],
                                 constant long& cw [[buffer(10)]],
                                 constant int& has_scale [[buffer(11)]],
                                 constant float& gc [[buffer(12)]],
                                 constant float& uc [[buffer(13)]],
                                 constant int& ldx [[buffer(14)]],
                                 uint3 tid [[threadgroup_position_in_grid]],
                                 uint sgid [[simdgroup_index_in_threadgroup]],
                                 uint t [[thread_index_in_threadgroup]])
{
  const int e = t2e[tid.y];
  if (e < 0) { return; }
  const uint tt = ink_type(t_);
  threadgroup T Wg[kBN * kBKp], Wu[kBN * kBKp];
  const int y_row = (int)tid.y * kBM, y_col = (int)tid.x * kBN;
  const device uchar* slab = wgu + (long)e * cw;
  GgTile lg(slab, tt, tab, H, y_col, Wg, t);
  GgTile lu(slab, tt, tab, H, I + y_col, Wu, t);
  const short tm = kSM * (short)(sgid / kWN);
  const short tn = kSN * (short)(sgid % kWN);
  const short2 sc = BaseNAXFrag::get_coord();
  const int s0 = y_row + tm + sc.y, s1 = s0 + 8;
  const int r0 = srow[s0], r1 = srow[s1];
  const device T* x0 = x + (long)max(r0, 0) * ldx + sc.x;
  const device T* x1 = x + (long)max(r1, 0) * ldx + sc.x;
  const bool on0 = r0 >= 0, on1 = r1 >= 0;
  NAXTile<float, 1, kTN> Dg, Du;
  Dg.clear();
  Du.clear();
  for (int k0 = 0; k0 < H; k0 += kBK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lg.load();
    lu.load();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_NO_UNROLL
    for (short kk = 0; kk < kBK; kk += kSK) {
      NAXTile<T, 1, kTK> At;
      NAXTile<T, kTN, kTK> Bg, Bu;
      volatile int compiler_barrier;
      load_rows(At, x0, x1, on0, on1, k0 + kk);
      Bg.template load<T, kBKp, 1>(Wg + tn * kBKp + kk);
      Bu.template load<T, kBKp, 1>(Wu + tn * kBKp + kk);
      tile_matmad_nax(Dg, At, metal::bool_constant<false>{}, Bg,
                      metal::bool_constant<true>{});
      tile_matmad_nax(Du, At, metal::bool_constant<false>{}, Bu,
                      metal::bool_constant<true>{});
      (void)compiler_barrier;
    }
    lg.next();
    lu.next();
  }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  // fragment element i: row (i / 4) * 8, column i % 4 of its fragment
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < kTN; ++j) {
    const thread auto& fg = Dg.frag_at(0, j);
    const thread auto& fu = Du.frag_at(0, j);
    const int col = y_col + tn + j * 16 + sc.x;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; ++i) {
      const int row = i == 0 ? s0 : s1;
      vec<T, 4> o;
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        o[c] = (T)ink_situ(fg[i * 4 + c] * s, fu[i * 4 + c] * s, gc, uc);
      }
      *(device vec<T, 4>*)(gact + (long)row * I + col) = o;
    }
  }
}

// part[sdst[row], o] = (down_o . gact[row]) * s, f32; pads store nothing.
// ink_grouped_down's buffers. dispatch (threads) {H / 64 * 32, tiles * 2,
// 2}, tg {32, 2, 2}.
kernel void ink_grouped_down_nax(const device uchar* wd [[buffer(0)]],
                                 const device ulong* tab [[buffer(1)]],
                                 const device T* gact [[buffer(2)]],
                                 device float* part [[buffer(3)]],
                                 const device int* sdst [[buffer(4)]],
                                 const device int* t2e [[buffer(5)]],
                                 const device float* escale [[buffer(6)]],
                                 constant int& I [[buffer(7)]],
                                 constant int& H [[buffer(8)]],
                                 constant uint& t_ [[buffer(9)]],
                                 constant long& cw [[buffer(10)]],
                                 constant int& has_scale [[buffer(11)]],
                                 uint3 tid [[threadgroup_position_in_grid]],
                                 uint sgid [[simdgroup_index_in_threadgroup]],
                                 uint t [[thread_index_in_threadgroup]])
{
  const int e = t2e[tid.y];
  if (e < 0) { return; }
  const uint tt = ink_type(t_);
  threadgroup T Ws[kBN * kBKp];
  const int y_row = (int)tid.y * kBM, y_col = (int)tid.x * kBN;
  GgTile lw(wd + (long)e * cw, tt, tab, I, y_col, Ws, t);
  const short tm = kSM * (short)(sgid / kWN);
  const short tn = kSN * (short)(sgid % kWN);
  const short2 sc = BaseNAXFrag::get_coord();
  const int s0 = y_row + tm + sc.y, s1 = s0 + 8;
  const device T* x0 = gact + (long)s0 * I + sc.x;
  const device T* x1 = gact + (long)s1 * I + sc.x;
  NAXTile<float, 1, kTN> D;
  D.clear();
  for (int k0 = 0; k0 < I; k0 += kBK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lw.load();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_NO_UNROLL
    for (short kk = 0; kk < kBK; kk += kSK) {
      NAXTile<T, 1, kTK> At;
      NAXTile<T, kTN, kTK> Bt;
      volatile int compiler_barrier;
      load_rows(At, x0, x1, true, true, k0 + kk);
      Bt.template load<T, kBKp, 1>(Ws + tn * kBKp + kk);
      tile_matmad_nax(D, At, metal::bool_constant<false>{}, Bt,
                      metal::bool_constant<true>{});
      (void)compiler_barrier;
    }
    lw.next();
  }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < kTN; ++j) {
    const thread auto& f = D.frag_at(0, j);
    const int col = y_col + tn + j * 16 + sc.x;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; ++i) {
      const int dr = sdst[i == 0 ? s0 : s1];
      if (dr < 0) { continue; }
      float4 o;
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) { o[c] = f[i * 4 + c] * s; }
      *(device float4*)(part + (long)dr * H + col) = o;
    }
  }
}

// The same over 64-row work items (moe_tile_items_i32: an item 4 t + n - 1
// for sorted tiles t .. t + n - 1 of one expert, n <= 2; -1 none): eight
// simdgroups, each 16 rows x 32 columns of a 64 x 64 output tile, share
// each widened weight tile (the decode once for 64 rows); a simdgroup past
// a one-tile item skips its products. A pair's sums are the 32-row
// kernels' to the bit. dispatch (threads) {N / 64 * 32, items * 8, 1}, tg
// {32, 8, 1}.
kernel void ink_grouped_situ_nax64(const device uchar* wgu [[buffer(0)]],
                                   const device ulong* tab [[buffer(1)]],
                                   const device T* x [[buffer(2)]],
                                   device T* gact [[buffer(3)]],
                                   const device int* srow [[buffer(4)]],
                                   const device int* t2e [[buffer(5)]],
                                   const device float* escale [[buffer(6)]],
                                   constant int& H [[buffer(7)]],
                                   constant int& I [[buffer(8)]],
                                   constant uint& t_ [[buffer(9)]],
                                   constant long& cw [[buffer(10)]],
                                   constant int& has_scale [[buffer(11)]],
                                   constant float& gc [[buffer(12)]],
                                   constant float& uc [[buffer(13)]],
                                   constant int& ldx [[buffer(14)]],
                                   const device int* items [[buffer(15)]],
                                   uint3 tid [[threadgroup_position_in_grid]],
                                   uint sgid [[simdgroup_index_in_threadgroup]],
                                   uint t [[thread_index_in_threadgroup]])
{
  const int it = items[tid.y];
  if (it < 0) { return; }
  const int tile0 = it >> 2, nt = (it & 3) + 1;
  const int e = t2e[tile0];
  if (e < 0) { return; }
  const uint tt = ink_type(t_);
  threadgroup T Wg[kBN * kBKp], Wu[kBN * kBKp];
  const int y_row = tile0 * kBM, y_col = (int)tid.x * kBN;
  const device uchar* slab = wgu + (long)e * cw;
  const bool loader = t < 128u;
  GgTile lg(slab, tt, tab, H, y_col, Wg, t & 127u);
  GgTile lu(slab, tt, tab, H, I + y_col, Wu, t & 127u);
  const short tm = kSM * (short)(sgid / kWN);
  const short tn = kSN * (short)(sgid % kWN);
  const bool act = tm < nt * kBM;
  const short2 sc = BaseNAXFrag::get_coord();
  const int s0 = y_row + tm + sc.y, s1 = s0 + 8;
  const int r0 = act ? srow[s0] : -1, r1 = act ? srow[s1] : -1;
  const device T* x0 = x + (long)max(r0, 0) * ldx + sc.x;
  const device T* x1 = x + (long)max(r1, 0) * ldx + sc.x;
  const bool on0 = r0 >= 0, on1 = r1 >= 0;
  NAXTile<float, 1, kTN> Dg, Du;
  Dg.clear();
  Du.clear();
  for (int k0 = 0; k0 < H; k0 += kBK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (loader) {
      lg.load();
      lu.load();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      STEEL_PRAGMA_NO_UNROLL
      for (short kk = 0; kk < kBK; kk += kSK) {
        NAXTile<T, 1, kTK> At;
        NAXTile<T, kTN, kTK> Bg, Bu;
        volatile int compiler_barrier;
        load_rows(At, x0, x1, on0, on1, k0 + kk);
        Bg.template load<T, kBKp, 1>(Wg + tn * kBKp + kk);
        Bu.template load<T, kBKp, 1>(Wu + tn * kBKp + kk);
        tile_matmad_nax(Dg, At, metal::bool_constant<false>{}, Bg,
                        metal::bool_constant<true>{});
        tile_matmad_nax(Du, At, metal::bool_constant<false>{}, Bu,
                        metal::bool_constant<true>{});
        (void)compiler_barrier;
      }
    }
    lg.next();
    lu.next();
  }
  if (!act) { return; }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < kTN; ++j) {
    const thread auto& fg = Dg.frag_at(0, j);
    const thread auto& fu = Du.frag_at(0, j);
    const int col = y_col + tn + j * 16 + sc.x;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; ++i) {
      const int row = i == 0 ? s0 : s1;
      vec<T, 4> o;
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        o[c] = (T)ink_situ(fg[i * 4 + c] * s, fu[i * 4 + c] * s, gc, uc);
      }
      *(device vec<T, 4>*)(gact + (long)row * I + col) = o;
    }
  }
}

kernel void ink_grouped_down_nax64(const device uchar* wd [[buffer(0)]],
                                   const device ulong* tab [[buffer(1)]],
                                   const device T* gact [[buffer(2)]],
                                   device float* part [[buffer(3)]],
                                   const device int* sdst [[buffer(4)]],
                                   const device int* t2e [[buffer(5)]],
                                   const device float* escale [[buffer(6)]],
                                   constant int& I [[buffer(7)]],
                                   constant int& H [[buffer(8)]],
                                   constant uint& t_ [[buffer(9)]],
                                   constant long& cw [[buffer(10)]],
                                   constant int& has_scale [[buffer(11)]],
                                   const device int* items [[buffer(12)]],
                                   uint3 tid [[threadgroup_position_in_grid]],
                                   uint sgid [[simdgroup_index_in_threadgroup]],
                                   uint t [[thread_index_in_threadgroup]])
{
  const int it = items[tid.y];
  if (it < 0) { return; }
  const int tile0 = it >> 2, nt = (it & 3) + 1;
  const int e = t2e[tile0];
  if (e < 0) { return; }
  const uint tt = ink_type(t_);
  threadgroup T Ws[kBN * kBKp];
  const int y_row = tile0 * kBM, y_col = (int)tid.x * kBN;
  const bool loader = t < 128u;
  GgTile lw(wd + (long)e * cw, tt, tab, I, y_col, Ws, t & 127u);
  const short tm = kSM * (short)(sgid / kWN);
  const short tn = kSN * (short)(sgid % kWN);
  const bool act = tm < nt * kBM;
  const short2 sc = BaseNAXFrag::get_coord();
  const int s0 = y_row + tm + sc.y, s1 = s0 + 8;
  const device T* x0 = gact + (long)s0 * I + sc.x;
  const device T* x1 = gact + (long)s1 * I + sc.x;
  NAXTile<float, 1, kTN> D;
  D.clear();
  for (int k0 = 0; k0 < I; k0 += kBK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (loader) { lw.load(); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      STEEL_PRAGMA_NO_UNROLL
      for (short kk = 0; kk < kBK; kk += kSK) {
        NAXTile<T, 1, kTK> At;
        NAXTile<T, kTN, kTK> Bt;
        volatile int compiler_barrier;
        load_rows(At, x0, x1, true, true, k0 + kk);
        Bt.template load<T, kBKp, 1>(Ws + tn * kBKp + kk);
        tile_matmad_nax(D, At, metal::bool_constant<false>{}, Bt,
                        metal::bool_constant<true>{});
        (void)compiler_barrier;
      }
    }
    lw.next();
  }
  if (!act) { return; }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < kTN; ++j) {
    const thread auto& f = D.frag_at(0, j);
    const int col = y_col + tn + j * 16 + sc.x;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; ++i) {
      const int dr = sdst[i == 0 ? s0 : s1];
      if (dr < 0) { continue; }
      float4 o;
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) { o[c] = f[i * 4 + c] * s; }
      *(device float4*)(part + (long)dr * H + col) = o;
    }
  }
}

// ---- the prefill's attention -----------------------------------------------
// ink_attn's buffers for rows of ONE segment (one page table): qa [rows,
// nh, 128] T, the paged K / V ([page][kv head][slot][128]), rinfo the
// rows' {po, n_pages, pos, lo, ...}, table [rows, nh, ext] f32, sinks
// [rows, ld_sink] T, o [rows, nh, 128] T. threadgroups {nh / 4,
// ceil(rows / 16)}, tg 128: simdgroup s head 4 tg.x + s.

// (outside the anonymous namespace: a kernel's argument types give it its
// linkage)
struct InkRow { int po, np, pos, lo, split, ns, pad0, pad1; };

namespace {

constexpr constant short kAU = 16;
constexpr constant int kAD = 128;
constexpr constant short kATK = 2, kATD = kAD / kAU;   // 32 keys, 8 frags
constexpr constant float kAMin = -3.0e38f;

}  // namespace

kernel void ink_attn_nax(const device T* qa [[buffer(0)]],
                         const device T* kpool [[buffer(1)]],
                         const device T* vpool [[buffer(2)]],
                         const device int* pgt [[buffer(3)]],
                         const device InkRow* rinfo [[buffer(4)]],
                         const device float* table [[buffer(5)]],
                         const device T* sinks [[buffer(6)]],
                         device T* o [[buffer(7)]],
                         constant int& nh [[buffer(8)]],
                         constant int& nkv [[buffer(9)]],
                         constant int& ext [[buffer(10)]],
                         constant int& page_tokens [[buffer(11)]],
                         constant long& page_stride [[buffer(12)]],
                         constant int& ld_sink [[buffer(13)]],
                         constant int& rows [[buffer(14)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sgid [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
  using stile_t = NAXTile<float, 1, kATK>;
  using otile_t = NAXTile<float, 1, kATD>;
  constexpr short kRPT = otile_t::kRowsPerThread;     // 2
  const int h = (int)tg.x * 4 + (int)sgid;
  if (h >= nh) { return; }
  const int kvh = h / (nh / nkv);
  const int r0 = (int)tg.y * 16;
  const int nrow = min(16, rows - r0);
  const short2 sc = BaseNAXFrag::get_coord();
  const short sm = sc.y, sn = sc.x;
  // this thread's two rows
  int rr[kRPT], pos[kRPT], lo[kRPT];
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < kRPT; ++r) {
    rr[r] = r0 + sm + r * 8;
    const bool on = rr[r] < rows;
    const InkRow ri = rinfo[on ? rr[r] : r0];
    pos[r] = on ? ri.pos : -1;
    lo[r] = ri.lo;
  }
  const InkRow first = rinfo[r0], last = rinfo[r0 + nrow - 1];
  const device int* pt = pgt + first.po;
  const int np = first.np;
  const int kmin = first.lo & ~31, kmax = last.pos;

  // Q, resident
  const device T* qp = qa + ((long)r0 * nh + h) * kAD;
  NAXTile<T, 1, 1> Qt[kATD];
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < kATD; ++id) {
    if (nrow >= 16) {
      Qt[id].load(qp + id * kAU, nh * kAD);
    } else {
      Qt[id].load_rows(qp + id * kAU, nh * kAD, (short)nrow);
    }
  }
  otile_t Ot;
  Ot.clear();
  metal::vec<float, kRPT> mx, sum;
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < kRPT; ++r) {
    mx[r] = rr[r] < rows
        ? M_LOG2E_F * float(sinks[(long)rr[r] * ld_sink + h]) : 0.0f;
    sum[r] = 1.0f;
  }
  // lane j's key of each block: its page by a cursor (binary search for
  // the first)
  int pi = 0;
  {
    const int k0 = kmin + (int)lane;
    int a = 0, b = np - 1;
    while (a < b) {
      const int mid = (a + b + 1) / 2;
      if (pt[mid * 3 + 2] <= k0) { a = mid; } else { b = mid - 1; }
    }
    pi = a;
  }
  for (int kb = kmin; kb <= kmax; kb += 32) {
    const int k = kb + (int)lane;
    uint off = 0xFFFFFFFFu;
    if (k <= kmax) {
      while (pi + 1 < np && k >= pt[pi * 3 + 2] + pt[pi * 3 + 1]) { ++pi; }
      off = (uint)((long)pt[pi * 3] * page_stride +
                   ((long)kvh * page_tokens + (k - pt[pi * 3 + 2])) * kAD);
    }
    // the four keys this thread's fragments hold: block rows f 16 + sm +
    // r 8
    uint koff[2][2];
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; ++f) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; ++r) {
        koff[f][r] = simd_shuffle(off, ushort(f * 16 + sm + r * 8));
      }
    }
    stile_t St;
    St.clear();
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < kATD; ++id) {
      const int c0 = id * kAU + sn;
      NAXTile<T, 2, 1> Kt;
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < 2; ++f) {
        thread auto& fr = Kt.frag_at(f, 0);
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const uint ko = koff[f][r];
          const vec<T, 4> v = ko != 0xFFFFFFFFu
              ? *(const device vec<T, 4>*)(kpool + ko + c0) : vec<T, 4>(0);
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; ++c) { fr[r * 4 + c] = v[c]; }
        }
      }
      stile_t::NAXFrag_t::mma(St.frag_at(0, 0), St.frag_at(0, 1),
                              Qt[id].frag_at(0, 0), metal::false_type{},
                              Kt.frag_at(0, 0), Kt.frag_at(1, 0),
                              metal::true_type{});
    }
    // scale, the relative bias, the rows' windows
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < kATK; ++ik) {
      thread auto& sf = St.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < kRPT; ++r) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          const int kk = kb + ik * 16 + sn + c;
          const int dist = pos[r] - kk;
          float v = kAMin;
          if (kk >= lo[r] && dist >= 0) {
            float b = 0.0f;
            if (dist < ext) {
              b = table[((long)rr[r] * nh + h) * ext + dist];
            }
            v = (sf[r * 4 + c] * rsqrt((float)kAD) + b) * M_LOG2E_F;
          }
          sf[r * 4 + c] = v;
        }
      }
    }
    // the online softmax
    metal::vec<float, kRPT> nmx = mx, fac;
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < kATK; ++ik) {
      const thread auto& sf = St.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < kRPT; ++r) {
        float m = max(max(sf[r * 4], sf[r * 4 + 1]),
                      max(sf[r * 4 + 2], sf[r * 4 + 3]));
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        nmx[r] = max(nmx[r], m);
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < kRPT; ++r) {
      fac[r] = fast::exp2(mx[r] - nmx[r]);
      mx[r] = nmx[r];
      sum[r] *= fac[r];
    }
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < kATK; ++ik) {
      thread auto& sf = St.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < kRPT; ++r) {
        float ps = 0.0f;
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          // the weight at T's width: what the product multiplies
          const float p = (float)(T)fast::exp2(sf[r * 4 + c] - nmx[r]);
          sf[r * 4 + c] = p;
          ps += p;
        }
        ps += simd_shuffle_xor(ps, ushort(1));
        ps += simd_shuffle_xor(ps, ushort(8));
        sum[r] += ps;
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < kATD; ++id) {
      thread auto& of = Ot.frag_at(0, id);
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < kRPT; ++r) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) { of[r * 4 + c] *= fac[r]; }
      }
    }
    // O += P V
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < kATD; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < kATK; ++ik) {
        NAXTile<T, 1, 2> Vt;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const uint ko = koff[ik][r];
          STEEL_PRAGMA_UNROLL
          for (short f = 0; f < 2; ++f) {
            const vec<T, 4> v = ko != 0xFFFFFFFFu
                ? *(const device vec<T, 4>*)(vpool + ko + (id + f) * kAU +
                                              sn)
                : vec<T, 4>(0);
            thread auto& fr = Vt.frag_at(0, f);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) { fr[r * 4 + c] = v[c]; }
          }
        }
        otile_t::NAXFrag_t::mma(Ot.frag_at(0, id), Ot.frag_at(0, id + 1),
                                St.frag_at(0, ik), metal::false_type{},
                                Vt.frag_at(0, 0), Vt.frag_at(0, 1),
                                metal::false_type{});
      }
    }
  }
  // normalize, store
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < kRPT; ++r) {
    if (rr[r] >= rows) { continue; }
    const float inv = 1.0f / sum[r];
    device T* orow = o + ((long)rr[r] * nh + h) * kAD;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < kATD; ++id) {
      const thread auto& of = Ot.frag_at(0, id);
      const int d = id * kAU + sn;
      *(device vec<T, 4>*)(orow + d) =
          vec<T, 4>((T)(of[r * 4] * inv), (T)(of[r * 4 + 1] * inv),
                    (T)(of[r * 4 + 2] * inv), (T)(of[r * 4 + 3] * inv));
    }
  }
}

#endif  // __HAVE_TENSOR__
