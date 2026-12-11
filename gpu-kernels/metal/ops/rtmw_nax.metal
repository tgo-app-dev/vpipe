// rtmw_nax.metal -- RTMW's convolution on the matrix cores (M5 and
// later): rtmw.metal's rtmw_conv as an implicit GEMM whose product is
// matmul2d over half operand tiles staged in threadgroup memory, f32 sums,
// and rtmw_conv's epilogue (bias, SiLU / ReLU, residual) in f32 at the
// store. The depth is the flattened (tap, channel) index k = t Cin + c --
// the weight's own row layout -- so a 3-channel stem conv fills its blocks
// as a 1280-channel head conv does. A library of its own: only RTMW on a
// GPU with matrix cores loads it.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// rtmw.metal's, field for field.
struct RtConvP {
  int H, W, Cin, in_cs, in_co;
  int OH, OW, Cout, out_cs, out_co;
  int k, stride, act;
  int res_cs, res_co;
};

// Output pixel m of image z, channel n: sum over k < K = k k Cin of
// in[img, oy s + ky - k/2, ox s + kx - k/2, c] w[n, k] (zero outside),
// k = (ky k + kx) Cin + c.
//   0:in half NHWC (rows in_cs apart, channel in_co on)  1:w half [Cout, K]
//   2:bias f32  3:out half  4:res half  5:params
//   grid (ceil(Cout / 64) 128, ceil(OH OW / 64), images)  threadgroup 128
constant constexpr int kNxBM = 64, kNxBN = 64, kNxBK = 64, kNxSG = 4;
constant constexpr int kNxNT = kNxSG * 32;
// Each thread loads 32 depths of one operand row (two threads a row).
constant constexpr int kNxPT = kNxBM * kNxBK / kNxNT;

[[kernel, max_total_threads_per_threadgroup(128)]]
void rtmw_conv_nax(
    const device half*  in   [[buffer(0)]],
    const device half*  wt   [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device half*        out  [[buffer(3)]],
    const device half*  res  [[buffer(4)]],
    constant RtConvP&   p    [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  // The operand tiles, then (aliased over them) the f32 output tile.
  threadgroup half smem[kNxBM * kNxBN * 2];
  threadgroup half* Xs = smem;                     // [BM][BK]
  threadgroup half* Ws = smem + kNxBM * kNxBK;     // [BN][BK]
  const int m0 = (int)tg.y * kNxBM, n0 = (int)tg.x * kNxBN;
  const int img = (int)tg.z;
  const int npix = p.OH * p.OW;
  if (m0 >= npix || n0 >= p.Cout) { return; }
  const int pad = p.k / 2;
  const int K = p.k * p.k * p.Cin;
  const device half* inb =
      in + (ulong)img * (ulong)p.H * (ulong)p.W * (ulong)p.in_cs +
      (ulong)p.in_co;
  const int row = (int)lid >> 1, col = ((int)lid & 1) * kNxPT;
  const int m = m0 + row;
  const bool mok = m < npix;
  const int oy = mok ? m / p.OW : 0, ox = mok ? m - oy * p.OW : 0;
  const int nn = n0 + row;
  const bool nok = nn < p.Cout;
  const device half* wrow = wt + (ulong)(nok ? nn : 0) * (ulong)K;
  // Four channels at a time never straddle a tap and stay 8-byte aligned.
  const bool v4 = (p.Cin & 3) == 0 && (p.in_cs & 3) == 0 &&
                  (p.in_co & 3) == 0;

  constexpr auto desc = matmul2d_descriptor(
      kNxBM, kNxBN, kNxBK, /*transpose_left=*/false,
      /*transpose_right=*/true, /*relaxed_precision=*/false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<kNxSG>> op;
  using TT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  auto cT = op.template get_destination_cooperative_tensor<TT, TT, float>();
  for (auto it = cT.begin(); it != cT.end(); ++it) { *it = 0.0f; }

  const int nkb = (K + kNxBK - 1) / kNxBK;
  for (int kb = 0; kb < nkb; ++kb) {
    const int k0 = kb * kNxBK + col;
    half4 xr[kNxPT / 4], wr[kNxPT / 4];
    // The activations: this thread's 32 depths of its pixel's row.
    {
      int tap = k0 / p.Cin, c = k0 - tap * p.Cin;
      if (v4) {
        for (int j = 0; j < kNxPT / 4; ++j) {
          half4 v = half4(0.0h);
          if (mok && k0 + 4 * j < K) {
            const int ky = tap / p.k, kx = tap - ky * p.k;
            const int iy = oy * p.stride + ky - pad;
            const int ix = ox * p.stride + kx - pad;
            if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) {
              v = *reinterpret_cast<const device half4*>(
                  inb + ((ulong)iy * (ulong)p.W + (ulong)ix) *
                            (ulong)p.in_cs + (ulong)c);
            }
          }
          xr[j] = v;
          c += 4;
          if (c == p.Cin) { c = 0; ++tap; }
        }
      } else {
        for (int j = 0; j < kNxPT; ++j) {
          half v = 0.0h;
          if (mok && k0 + j < K) {
            const int ky = tap / p.k, kx = tap - ky * p.k;
            const int iy = oy * p.stride + ky - pad;
            const int ix = ox * p.stride + kx - pad;
            if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) {
              v = inb[((ulong)iy * (ulong)p.W + (ulong)ix) *
                          (ulong)p.in_cs + (ulong)c];
            }
          }
          xr[j / 4][j % 4] = v;
          if (++c == p.Cin) { c = 0; ++tap; }
        }
      }
    }
    // The weights: 32 consecutive depths of this thread's output channel.
    if (nok && v4 && k0 + kNxPT <= K) {
      const device half4* s =
          reinterpret_cast<const device half4*>(wrow + k0);
      for (int j = 0; j < kNxPT / 4; ++j) { wr[j] = s[j]; }
    } else {
      for (int j = 0; j < kNxPT; ++j) {
        wr[j / 4][j % 4] = (nok && k0 + j < K) ? wrow[k0 + j] : 0.0h;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half4* xd =
        reinterpret_cast<threadgroup half4*>(Xs + row * kNxBK + col);
    threadgroup half4* wd =
        reinterpret_cast<threadgroup half4*>(Ws + row * kNxBK + col);
    for (int j = 0; j < kNxPT / 4; ++j) {
      xd[j] = xr[j];
      wd[j] = wr[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TT tX(Xs, dextents<int32_t, 2>(kNxBK, kNxBM));
    TT tW(Ws, dextents<int32_t, 2>(kNxBK, kNxBN));
    op.run(tX, tW, cT);
  }

  // The f32 tile through threadgroup memory (over the operand tiles), then
  // rtmw_conv's epilogue.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* Ys = reinterpret_cast<threadgroup float*>(smem);
  using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
  TS tYs(Ys, dextents<int32_t, 2>(kNxBN, kNxBM));
  cT.store(tYs);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong obase = (ulong)img * (ulong)npix * (ulong)p.out_cs +
                      (ulong)p.out_co;
  const ulong rbase = (ulong)img * (ulong)npix * (ulong)p.res_cs +
                      (ulong)p.res_co;
  for (int e = (int)lid; e < kNxBM * kNxBN; e += kNxNT) {
    const int r = e / kNxBN, cc = e - r * kNxBN;
    const int mm = m0 + r, n = n0 + cc;
    if (mm >= npix || n >= p.Cout) { continue; }
    float v = Ys[e] + bias[n];
    if (p.act == 1) {
      v = v / (1.0f + exp(-v));
    } else if (p.act == 2) {
      v = max(v, 0.0f);
    }
    if (p.res_cs != 0) {
      v += float(res[rbase + (ulong)mm * (ulong)p.res_cs + (ulong)n]);
    }
    out[obase + (ulong)mm * (ulong)p.out_cs + (ulong)n] = half(v);
  }
}

// ---- the head's f32 GEMMs -------------------------------------------------

// rtmw.metal's, field for field.
struct RtMmP {
  int M, N, K;
  int lda, sbn, sbk, ldc, ldx;
  uint sa, sb, sc, sx;
  int epi;
  float scale;
};

// rtmw_mm on the matrix cores: C[b] = A[b] B[b]^T with rtmw_mm's
// epilogues, A [M, K] (rows lda apart), B's element (n, k) at n sbn +
// k sbk, f32 operands staged in threadgroup memory and f32 sums.
//   grid (ceil(N / 64) 128, ceil(M / 64), batch)  threadgroup 128
constant constexpr int kMmBK = 32;
constant constexpr int kMmPT = kNxBM * kMmBK / kNxNT;   // 16

[[kernel, max_total_threads_per_threadgroup(128)]]
void rtmw_mm_nax(
    const device float* A   [[buffer(0)]],
    const device float* B   [[buffer(1)]],
    device float*       C   [[buffer(2)]],
    const device float* X   [[buffer(3)]],
    const device float* vec [[buffer(4)]],
    constant RtMmP&     p   [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  threadgroup float smem[kNxBM * kNxBN];
  threadgroup float* As = smem;                    // [BM][BK]
  threadgroup float* Bs = smem + kNxBM * kMmBK;    // [BN][BK]
  const int m0 = (int)tg.y * kNxBM, n0 = (int)tg.x * kNxBN;
  const int b = (int)tg.z;
  if (m0 >= p.M || n0 >= p.N) { return; }
  const int row = (int)lid >> 1, col = ((int)lid & 1) * kMmPT;
  const int m = m0 + row, n = n0 + row;
  const bool mok = m < p.M, nok = n < p.N;
  const device float* arow =
      A + (ulong)b * p.sa + (ulong)(mok ? m : 0) * (ulong)p.lda;
  const device float* brow =
      B + (ulong)b * p.sb + (ulong)(nok ? n : 0) * (ulong)p.sbn;
  const bool av = (p.lda & 3) == 0 && (p.sa & 3) == 0;
  const bool bv = p.sbk == 1 && (p.sbn & 3) == 0 && (p.sb & 3) == 0;

  constexpr auto desc = matmul2d_descriptor(
      kNxBM, kNxBN, kMmBK, /*transpose_left=*/false,
      /*transpose_right=*/true, /*relaxed_precision=*/false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<kNxSG>> op;
  using TT = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
  auto cT = op.template get_destination_cooperative_tensor<TT, TT, float>();
  for (auto it = cT.begin(); it != cT.end(); ++it) { *it = 0.0f; }

  for (int k0 = 0; k0 < p.K; k0 += kMmBK) {
    const int k = k0 + col;
    float4 ar[kMmPT / 4], br[kMmPT / 4];
    if (mok && av && k + kMmPT <= p.K) {
      const device float4* s =
          reinterpret_cast<const device float4*>(arow + k);
      for (int j = 0; j < kMmPT / 4; ++j) { ar[j] = s[j]; }
    } else {
      for (int j = 0; j < kMmPT; ++j) {
        ar[j / 4][j % 4] = (mok && k + j < p.K) ? arow[k + j] : 0.0f;
      }
    }
    if (nok && bv && k + kMmPT <= p.K) {
      const device float4* s =
          reinterpret_cast<const device float4*>(brow + k);
      for (int j = 0; j < kMmPT / 4; ++j) { br[j] = s[j]; }
    } else {
      for (int j = 0; j < kMmPT; ++j) {
        br[j / 4][j % 4] = (nok && k + j < p.K)
                               ? brow[(ulong)(k + j) * (ulong)p.sbk]
                               : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4* ad =
        reinterpret_cast<threadgroup float4*>(As + row * kMmBK + col);
    threadgroup float4* bd =
        reinterpret_cast<threadgroup float4*>(Bs + row * kMmBK + col);
    for (int j = 0; j < kMmPT / 4; ++j) {
      ad[j] = ar[j];
      bd[j] = br[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TT tA(As, dextents<int32_t, 2>(kMmBK, kNxBM));
    TT tB(Bs, dextents<int32_t, 2>(kMmBK, kNxBN));
    op.run(tA, tB, cT);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  TT tC(smem, dextents<int32_t, 2>(kNxBN, kNxBM));
  cT.store(tC);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = (int)lid; e < kNxBM * kNxBN; e += kNxNT) {
    const int r = e / kNxBN, cc = e - r * kNxBN;
    const int mm = m0 + r, nn = n0 + cc;
    if (mm >= p.M || nn >= p.N) { continue; }
    float s = smem[e];
    const ulong xi = (ulong)b * p.sx + (ulong)mm * (ulong)p.ldx + (ulong)nn;
    if (p.epi == 1) {
      s = s / (1.0f + exp(-s));
    } else if (p.epi == 2) {
      const float q = max(s * p.scale, 0.0f);
      s = q * q;
    } else if (p.epi == 3) {
      s = s * X[xi];
    } else if (p.epi == 4) {
      s = s + vec[nn] * X[xi];
    }
    C[(ulong)b * p.sc + (ulong)mm * (ulong)p.ldc + (ulong)nn] = s;
  }
}
