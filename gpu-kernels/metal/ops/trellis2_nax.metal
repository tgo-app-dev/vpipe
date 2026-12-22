// trellis2_nax.metal -- TRELLIS.2's submanifold sparse convolution on the
// matrix cores (M5): trellis2.metal's t2_spconv (y[N, Co] = gather(x)[N,
// 27 Ci] W[Co, 27 Ci]^T + b (+ res), voxel m's tap t reading row
// nb[m * 27 + t] of x, a zero row where it is negative) with its product
// by matmul2d over half operand tiles staged in threadgroup memory, f32
// sums, the store as t2_spconv's: + bias in f32, rounded, + the residual,
// rounded. The decoders run f16, so half only. A library of its own: only
// a decoder on a GPU with matrix cores loads it.
//
// The depth is the flattened (tap, channel) index, 64 a block: a block of
// a 32-channel conv spans two taps, an 8-channel one (the structure
// decoder's input) eight -- every channel count fills its blocks.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// trellis2.metal's, field for field.
struct T2ConvP {
  int N, Ci, Co, taps, has_res;
};

template <int BM, int BN, int NSG>
METAL_FUNC void t2_spconv_nax_impl(
    const device half*  x,
    const device int*   nb,
    const device half*  wt,
    const device float* bias,
    device half*        y,
    const device half*  res,
    constant T2ConvP&   p,
    threadgroup half*   smem,
    uint3 tgp, uint lid)
{
  constexpr int BK = 64, NT = NSG * 32;
  constexpr int APT = BM * BK / NT, ATR = BK / APT;
  constexpr int BPT = BN * BK / NT, BTR = BK / BPT;
  static_assert(APT % 4 == 0 && ATR * APT == BK, "operand split");
  static_assert(BPT % 4 == 0 && BTR * BPT == BK, "weight split");
  const int m0 = (int)tgp.y * BM, n0 = (int)tgp.x * BN;
  if (m0 >= p.N || n0 >= p.Co) { return; }
  const int K = p.taps * p.Ci;
  const int nkb = (K + BK - 1) / BK;
  const int a_row = (int)lid / ATR, a_col = ((int)lid % ATR) * APT;
  const int b_row = (int)lid / BTR, b_col = ((int)lid % BTR) * BPT;
  const int am = m0 + a_row, bn = n0 + b_row;
  const bool mok = am < p.N, nok = bn < p.Co;
  const device int* nbr = nb + (ulong)(mok ? am : 0) * (ulong)p.taps;
  const device half* wr = wt + (ulong)(nok ? bn : 0) * (ulong)K;
  // APT channels inside one tap, read four at a time.
  const bool xfast = (p.Ci % APT) == 0;
  const bool wfast = (K % 4) == 0;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, /*transpose_left=*/false, /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  using TT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  auto cT = op.template get_destination_cooperative_tensor<TT, TT, float>();
  for (auto it = cT.begin(); it != cT.end(); ++it) { *it = 0.0f; }

  threadgroup half* Xs = smem;
  threadgroup half* Ws = smem + BM * BK;
  for (int kb = 0; kb < nkb; ++kb) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int k0 = kb * BK + a_col;
    threadgroup half4* xd =
        reinterpret_cast<threadgroup half4*>(Xs + a_row * BK + a_col);
    if (xfast) {
      int src = -1, c0 = 0;
      if (mok && k0 < K) {
        const int tap = k0 / p.Ci;
        c0 = k0 - tap * p.Ci;
        src = nbr[tap];
      }
      if (src >= 0) {
        const device half4* s = reinterpret_cast<const device half4*>(
            x + (ulong)src * (ulong)p.Ci + c0);
        #pragma unroll
        for (int j = 0; j < APT / 4; ++j) { xd[j] = s[j]; }
      } else {
        #pragma unroll
        for (int j = 0; j < APT / 4; ++j) { xd[j] = half4(0.0h); }
      }
    } else {
      threadgroup half* xs = Xs + a_row * BK + a_col;
      int k = k0;
      int tap = k / p.Ci, c = k - tap * p.Ci;
      for (int j = 0; j < APT; ++j, ++k) {
        half v = 0.0h;
        if (mok && k < K) {
          const int src = nbr[tap];
          if (src >= 0) { v = x[(ulong)src * (ulong)p.Ci + c]; }
        }
        xs[j] = v;
        if (++c == p.Ci) { c = 0; ++tap; }
      }
    }
    const int kw = kb * BK + b_col;
    threadgroup half4* wd =
        reinterpret_cast<threadgroup half4*>(Ws + b_row * BK + b_col);
    if (nok && wfast && kw + BPT <= K) {
      const device half4* s =
          reinterpret_cast<const device half4*>(wr + kw);
      #pragma unroll
      for (int j = 0; j < BPT / 4; ++j) { wd[j] = s[j]; }
    } else {
      threadgroup half* ws = Ws + b_row * BK + b_col;
      for (int j = 0; j < BPT; ++j) {
        ws[j] = (nok && kw + j < K) ? wr[kw + j] : 0.0h;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TT tX(Xs, dextents<int32_t, 2>(BK, BM));
    TT tW(Ws, dextents<int32_t, 2>(BK, BN));
    op.run(tX, tW, cT);
  }

  // The f32 tile through threadgroup memory (over the operand tiles).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* Ys = reinterpret_cast<threadgroup float*>(smem);
  using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
  TS tYs(Ys, dextents<int32_t, 2>(BN, BM));
  cT.store(tYs);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = (int)lid; e < BM * BN; e += NT) {
    const int r = e / BN, c = e - r * BN;
    const int mm = m0 + r, cc = n0 + c;
    if (mm >= p.N || cc >= p.Co) { continue; }
    const ulong o = (ulong)mm * (ulong)p.Co + (ulong)cc;
    float v = Ys[e] + bias[cc];
    // The reference rounds the conv's output, then adds the residual.
    if (p.has_res) { v = float(half(v)) + float(res[o]); }
    y[o] = half(v);
  }
}

// The threadgroup memory: the operand tiles, then (aliased over them)
// the f32 tile. Grid (ceil(Co / BN) * 32 NSG, ceil(N / BM)).
#define T2_SPCONV_NAX(NAME, BM, BN, NSG)                                   \
  [[kernel, max_total_threads_per_threadgroup(32 * NSG)]]                  \
  void NAME(                                                               \
      const device half*  x    [[buffer(0)]],                              \
      const device int*   nb   [[buffer(1)]],                              \
      const device half*  wt   [[buffer(2)]],                              \
      const device float* bias [[buffer(3)]],                              \
      device half*        y    [[buffer(4)]],                              \
      const device half*  res  [[buffer(5)]],                              \
      constant T2ConvP&   p    [[buffer(6)]],                              \
      uint3 tgp [[threadgroup_position_in_grid]],                          \
      uint  lid [[thread_index_in_threadgroup]])                           \
  {                                                                        \
    constexpr int kOps = (BM + BN) * 64, kOut = BM * BN * 2;               \
    threadgroup half smem[kOps > kOut ? kOps : kOut];                      \
    t2_spconv_nax_impl<BM, BN, NSG>(x, nb, wt, bias, y, res, p, smem, tgp, \
                                    lid);                                  \
  }

T2_SPCONV_NAX(t2_spconv_nax, 64, 64, 4)
