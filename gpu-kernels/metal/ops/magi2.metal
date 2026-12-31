// magi2.metal -- MAGI-2-preview's own ops (generative-models/magi2/): the
// f32 GEMM its adapters, router and hyper-connections run in, the
// hyper-connection's pre and post steps, per-modality RMSNorm, q/k norm
// with the element-wise Fourier rope, the attention's sigmoid gate,
// swiglu7, and the multi-head MoE (route, fused grouped experts, combine).
// The bf16 linears and the attention are the shared kernels.
//
// Element (storage) type: half by default; -DVPIPE_ELT=bfloat for the bf16
// library (the one MAGI-2 runs). Math is f32 throughout; where the
// reference materializes a tensor in its dtype, so does this.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// ---- f32 GEMM ------------------------------------------------------------
//
// C[m, n] = rs[m] * sum_k A[m, k] B[n, k] + bias[n], all in f32 (A may be
// the element type, read and widened). Strided rows; a batch over z with
// per-z element offsets. rs (has_rs) and bias (has_bias) optional.
// Tiles 32 x 32, K in steps of 16, 4 simdgroups each a 16 x 16 quarter.
//   0:A 1:B 2:bias 3:rs 4:C 5:params
//   grid (ceil(N / 32) * 128, ceil(M / 32), Z), threadgroup (128, 1, 1)

struct Magi2G32 {
  int M, N, K;
  int lda, ldb, ldc;
  long az, bz, cz;      // element offsets per z
  int has_bias, has_rs;
};

template <typename TA>
static inline void
magi2_gemm32_impl(const device TA* A, const device float* B,
                  const device float* bias, const device float* rs,
                  device float* C, constant Magi2G32& p,
                  threadgroup float* As, threadgroup float* Bs,
                  threadgroup float* Cs, uint3 tg, uint lid, uint sg)
{
  constexpr int BM = 32, BN = 32, BK = 16;
  const int n0 = (int)tg.x * BN, m0 = (int)tg.y * BM;
  A += (long)tg.z * p.az;
  B += (long)tg.z * p.bz;
  C += (long)tg.z * p.cz;
  const int sm = (int)(sg >> 1) * 16, sn = (int)(sg & 1) * 16;
  simdgroup_matrix<float, 8, 8> acc[2][2];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  for (int k0 = 0; k0 < p.K; k0 += BK) {
    // 32 x 16 of A and of B: 512 values each over 128 threads.
    for (int i = (int)lid; i < BM * BK; i += 128) {
      const int r = i / BK, c = i % BK;
      const int m = m0 + r, k = k0 + c;
      As[r * BK + c] = (m < p.M && k < p.K)
                           ? (float)A[(long)m * p.lda + k] : 0.0f;
      const int n = n0 + r;
      Bs[r * BK + c] = (n < p.N && k < p.K)
                           ? B[(long)n * p.ldb + k] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_matrix<float, 8, 8> a[2], b[2];
      for (int i = 0; i < 2; ++i) {
        simdgroup_load(a[i], As + (sm + 8 * i) * BK + kk, BK);
        // B^T: the tile's rows are n, its columns k.
        simdgroup_load(b[i], Bs + (sn + 8 * i) * BK + kk, BK, ulong2(0, 0),
                       true);
      }
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      simdgroup_store(acc[i][j], Cs + (sm + 8 * i) * BN + sn + 8 * j, BN);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = (int)lid; i < BM * BN; i += 128) {
    const int r = i / BN, c = i % BN;
    const int m = m0 + r, n = n0 + c;
    if (m >= p.M || n >= p.N) { continue; }
    float v = Cs[i];
    if (p.has_rs != 0) { v *= rs[m]; }
    if (p.has_bias != 0) { v += bias[n]; }
    C[(long)m * p.ldc + n] = v;
  }
}

kernel void magi2_gemm32_a16(
    const device elt*     A    [[buffer(0)]],
    const device float*   B    [[buffer(1)]],
    const device float*   bias [[buffer(2)]],
    const device float*   rs   [[buffer(3)]],
    device float*         C    [[buffer(4)]],
    constant Magi2G32&    p    [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float As[32 * 16], Bs[32 * 16], Cs[32 * 32];
  magi2_gemm32_impl<elt>(A, B, bias, rs, C, p, As, Bs, Cs, tg, lid, sg);
}

kernel void magi2_gemm32_a32(
    const device float*   A    [[buffer(0)]],
    const device float*   B    [[buffer(1)]],
    const device float*   bias [[buffer(2)]],
    const device float*   rs   [[buffer(3)]],
    device float*         C    [[buffer(4)]],
    constant Magi2G32&    p    [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float As[32 * 16], Bs[32 * 16], Cs[32 * 32];
  magi2_gemm32_impl<float>(A, B, bias, rs, C, p, As, Bs, Cs, tg, lid, sg);
}

// ---- the pre-adapter's rows --------------------------------------------
//
// A span of the embedded sequence: f32 rows [rows, W] into the element-type
// residual, the first `tdim` channels REPLACED by the span's time embedding
// (the host's f32 vector, [tdim]: t * 1000, cos | sin).
//   0:X (f32) 1:S (elt) 2:temb 3:W 4:tdim
//   grid (W, rows)
kernel void magi2_embed_finish(
    const device float* X    [[buffer(0)]],
    device elt*         S    [[buffer(1)]],
    const device float* temb [[buffer(2)]],
    constant int&       W    [[buffer(3)]],
    constant int&       tdim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= W) { return; }
  const long i = (long)r * W + c;
  S[i] = (elt)(c < tdim ? temb[c] : X[i]);
}

// ---- hyper-connections ---------------------------------------------------
//
// The pre step of one sublayer, per token (a threadgroup a row): the row's
// RMS over all n x C of the streams, the raw phi projection D (the f32
// GEMM's, the norm weight folded into phi) scaled by it, the coefficients
//   pre  = sigmoid(a_pre * s * hf[0:n] + b_pre)
//   post = 2 sigmoid(a_post * s * hf[n:2n] + b_post)
//   res  = Sinkhorn(a_res * s * hf[2n:] + b_res), `iters` alternations of
//          column then row normalization (each sum + eps),
// s = 1 / sqrt(n C), written as post | res [rows, n + n n] f32, and the
// sublayer's input  y[c] = sum_i pre[i] x[i, c]  in the element type.
//   0:S [rows, n C] 1:D [rows, ldd] 2:coef [rows, n + n n] 3:Y [rows, C]
//   4:ab (f32: a_pre a_post a_res, b_pre[n], b_post[n], b_res[n n])
//   5:C 6:n 7:ldd 8:eps 9:iters 10:sk_eps
//   11:mode -- 0 the preview's (above); 1 MAGI-2's: res starts as its
//   ROW softmax + sk_eps (not exp of the whole matrix's max), and pre,
//   post and res are rounded to the element type, as its module does
//   (h.to(s.dtype)) -- a = 1 / s there, so a * s = 1.
//   grid (256 * rows), threadgroup 256
kernel void magi2_mhc_pre(
    const device elt*   S     [[buffer(0)]],
    const device float* D     [[buffer(1)]],
    device float*       coef  [[buffer(2)]],
    device elt*         Y     [[buffer(3)]],
    const device float* ab    [[buffer(4)]],
    constant int&       C     [[buffer(5)]],
    constant int&       n     [[buffer(6)]],
    constant int&       ldd   [[buffer(7)]],
    constant float&     eps   [[buffer(8)]],
    constant int&       iters [[buffer(9)]],
    constant float&     skeps [[buffer(10)]],
    constant int&       mode  [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float part[8];
  threadgroup float pre[4];
  // MAGI-2 rounds the coefficients to the stream's type.
  const bool rnd = mode == 1;
  const int W = n * C;
  const device elt* x = S + (long)row * W;
  float ss = 0.0f;
  for (int i = (int)lid; i < W; i += 256) {
    const float v = (float)x[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (sl == 0) { part[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Four streams (MAGI-2's): the coefficients on one simdgroup's lanes --
  // lane i the pre / post of stream i, lane 4 i + j res[i, j], each
  // Sinkhorn sum gathered from its four lanes -- in place of one thread
  // doing all of it while the row's others wait.
  if (n == 4 && sg == 0) {
    // Every sum in the serial path's order (bit for bit its result).
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += part[i]; }
    const float r = 1.0f / sqrt(t / (float)W + eps);
    const float sc = rnd ? 1.0f : 1.0f / sqrt((float)W);
    const device float* d = D + (long)row * ldd;
    const float a_pre = ab[0], a_post = ab[1], a_res = ab[2];
    const device float* b_pre = ab + 3;
    const device float* b_post = ab + 3 + n;
    const device float* b_res = ab + 3 + 2 * n;
    device float* cf = coef + (long)row * (n + n * n);
    if (sl < 4) {
      const float pv =
          1.0f / (1.0f + exp(-(a_pre * sc * (r * d[sl]) + b_pre[sl])));
      const float qv = 2.0f / (1.0f + exp(-(a_post * sc * (r * d[n + sl]) +
                                            b_post[sl])));
      pre[sl] = rnd ? (float)(elt)pv : pv;
      cf[sl] = rnd ? (float)(elt)qv : qv;
    }
    const bool in = sl < 16;
    float m = in ? a_res * sc * (r * d[2 * n + sl]) + b_res[sl] : -INFINITY;
    const ushort ci = (ushort)(sl & 3), ri = (ushort)(sl & ~3u);
    if (rnd) {
      // A row's softmax: its max and sum over its four lanes, in order.
      float rm = simd_shuffle(m, ri);
      rm = max(rm, simd_shuffle(m, (ushort)(ri + 1)));
      rm = max(rm, simd_shuffle(m, (ushort)(ri + 2)));
      rm = max(rm, simd_shuffle(m, (ushort)(ri + 3)));
      m = in ? exp(m - rm) : 0.0f;
      float rs0 = simd_shuffle(m, ri);
      rs0 += simd_shuffle(m, (ushort)(ri + 1));
      rs0 += simd_shuffle(m, (ushort)(ri + 2));
      rs0 += simd_shuffle(m, (ushort)(ri + 3));
      m = in ? m / rs0 + skeps : 0.0f;
    } else {
      const float mx = simd_max(m);
      m = in ? exp(m - mx) : 0.0f;
    }
    for (int it = 0; it < iters; ++it) {
      // columns: the sum over i of res[i, j], i in order
      float cs = simd_shuffle(m, ci);
      cs += simd_shuffle(m, (ushort)(4 + ci));
      cs += simd_shuffle(m, (ushort)(8 + ci));
      cs += simd_shuffle(m, (ushort)(12 + ci));
      m /= cs + skeps;
      // rows: the sum over j of res[i, j], j in order
      float rs = simd_shuffle(m, ri);
      rs += simd_shuffle(m, (ushort)(ri + 1));
      rs += simd_shuffle(m, (ushort)(ri + 2));
      rs += simd_shuffle(m, (ushort)(ri + 3));
      m /= rs + skeps;
    }
    if (in) { cf[n + sl] = rnd ? (float)(elt)m : m; }
  } else if (n != 4 && lid == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += part[i]; }
    const float r = 1.0f / sqrt(t / (float)W + eps);
    const float sc = rnd ? 1.0f : 1.0f / sqrt((float)W);
    const device float* d = D + (long)row * ldd;
    const float a_pre = ab[0], a_post = ab[1], a_res = ab[2];
    const device float* b_pre = ab + 3;
    const device float* b_post = ab + 3 + n;
    const device float* b_res = ab + 3 + 2 * n;
    device float* cf = coef + (long)row * (n + n * n);
    for (int i = 0; i < n; ++i) {
      const float pv =
          1.0f / (1.0f + exp(-(a_pre * sc * (r * d[i]) + b_pre[i])));
      const float qv = 2.0f / (1.0f + exp(-(a_post * sc * (r * d[n + i]) +
                                            b_post[i])));
      pre[i] = rnd ? (float)(elt)pv : pv;
      cf[i] = rnd ? (float)(elt)qv : qv;
    }
    float m[16];
    float mx = -INFINITY;
    for (int i = 0; i < n * n; ++i) {
      m[i] = a_res * sc * (r * d[2 * n + i]) + b_res[i];
      mx = max(mx, m[i]);
    }
    if (rnd) {
      for (int i = 0; i < n; ++i) {
        float rm = -INFINITY, rs0 = 0.0f;
        for (int j = 0; j < n; ++j) { rm = max(rm, m[i * n + j]); }
        for (int j = 0; j < n; ++j) {
          m[i * n + j] = exp(m[i * n + j] - rm);
          rs0 += m[i * n + j];
        }
        for (int j = 0; j < n; ++j) {
          m[i * n + j] = m[i * n + j] / rs0 + skeps;
        }
      }
    } else {
      for (int i = 0; i < n * n; ++i) { m[i] = exp(m[i] - mx); }
    }
    for (int it = 0; it < iters; ++it) {
      for (int j = 0; j < n; ++j) {          // columns: sum over i
        float s = 0.0f;
        for (int i = 0; i < n; ++i) { s += m[i * n + j]; }
        s += skeps;
        for (int i = 0; i < n; ++i) { m[i * n + j] /= s; }
      }
      for (int i = 0; i < n; ++i) {          // rows: sum over j
        float s = 0.0f;
        for (int j = 0; j < n; ++j) { s += m[i * n + j]; }
        s += skeps;
        for (int j = 0; j < n; ++j) { m[i * n + j] /= s; }
      }
    }
    for (int i = 0; i < n * n; ++i) {
      cf[n + i] = rnd ? (float)(elt)m[i] : m[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device elt* y = Y + (long)row * C;
  for (int c = (int)lid; c < C; c += 256) {
    float v = 0.0f;
    for (int i = 0; i < n; ++i) { v += pre[i] * (float)x[(long)i * C + c]; }
    y[c] = (elt)v;
  }
}

// The post step: x'[i, c] = sum_j res[i, j] x[j, c] + post[i] out[c], in
// place on the streams (a thread a channel of a row, all n streams).
//   0:S [rows, n C] 1:O [rows, C] 2:coef 3:C 4:n
//   grid (C, rows)
kernel void magi2_mhc_post(
    device elt*         S    [[buffer(0)]],
    const device elt*   O    [[buffer(1)]],
    const device float* coef [[buffer(2)]],
    constant int&       C    [[buffer(3)]],
    constant int&       n    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, row = (int)gid.y;
  if (c >= C) { return; }
  device elt* x = S + (long)row * n * C;
  const device float* cf = coef + (long)row * (n + n * n);
  const float o = (float)O[(long)row * C + c];
  float in[4];
  for (int j = 0; j < n; ++j) { in[j] = (float)x[(long)j * C + c]; }
  for (int i = 0; i < n; ++i) {
    float v = cf[i] * o;
    for (int j = 0; j < n; ++j) { v += cf[n + i * n + j] * in[j]; }
    x[(long)i * C + c] = (elt)v;
  }
}

// ---- RMSNorm, weight + 1 -------------------------------------------------
//
// A span of rows normalized over D in f32 and scaled by (w + woff), w the
// span's modality's f32 weight -- woff 1 the preview's (w + 1), 0
// MAGI-2's (the weight as stored). Out in the element type.
//   0:X 1:Y 2:w 3:D 4:eps 5:woff
//   grid (256 * rows), threadgroup 256
kernel void magi2_rms1(
    const device elt*   X   [[buffer(0)]],
    device elt*         Y   [[buffer(1)]],
    const device float* w   [[buffer(2)]],
    constant int&       D   [[buffer(3)]],
    constant float&     eps [[buffer(4)]],
    constant float&     woff [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float part[8];
  threadgroup float rr;
  const device elt* x = X + (long)row * D;
  float ss = 0.0f;
  for (int i = (int)lid; i < D; i += 256) {
    const float v = (float)x[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (sl == 0) { part[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += part[i]; }
    rr = 1.0f / sqrt(t / (float)D + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device elt* y = Y + (long)row * D;
  for (int i = (int)lid; i < D; i += 256) {
    y[i] = (elt)((float)x[i] * rr * (w[i] + woff));
  }
}

// Row sum of squares' inverse RMS: rs[row] = 1 / sqrt(mean(x^2) + eps).
//   0:X 1:rs 2:D 3:eps   grid (256 * rows), threadgroup 256
kernel void magi2_inv_rms(
    const device elt* X  [[buffer(0)]],
    device float*     rs [[buffer(1)]],
    constant int&     D  [[buffer(2)]],
    constant float&   eps [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float part[8];
  const device elt* x = X + (long)row * D;
  float ss = 0.0f;
  for (int i = (int)lid; i < D; i += 256) {
    const float v = (float)x[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (sl == 0) { part[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += part[i]; }
    rs[row] = 1.0f / sqrt(t / (float)D + eps);
  }
}

// ---- q / k norm and the element-wise rope --------------------------------
//
// In place on the q|k|v rows of a span: each of the n_q query and n_kv key
// heads (128 wide, at column h * 128 of the row) RMS-normalized in f32,
// scaled by (w + 1) (the span's modality's [128] weight), then dims [0, 2R)
// rotated in halves by the row's f32 sin / cos [R] (R = 48), the rest
// passed; rounded once to the element type. A simdgroup a (row, head).
//   0:QKV 1:sin 2:cos 3:wq 4:wk 5:ld 6:nq 7:nkv 8:R 9:eps 10:row0
//   11:woff (the norm's w + woff: 1 the preview's, 0 MAGI-2's)
//   grid (32 * (nq + nkv), rows), threadgroup (32, 1)
kernel void magi2_qk_rope(
    device elt*         QKV [[buffer(0)]],
    const device float* sn  [[buffer(1)]],
    const device float* cs  [[buffer(2)]],
    const device float* wq  [[buffer(3)]],
    const device float* wk  [[buffer(4)]],
    constant int&       ld  [[buffer(5)]],
    constant int&       nq  [[buffer(6)]],
    constant int&       nkv [[buffer(7)]],
    constant int&       R   [[buffer(8)]],
    constant float&     eps [[buffer(9)]],
    constant int&       row0 [[buffer(10)]],
    constant float&     woff [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]],
    uint  sl  [[thread_index_in_simdgroup]])
{
  threadgroup float hb[128];
  const int head = (int)gid.x / 32;
  const int row = (int)gid.y;
  const int grow = row0 + row;
  if (head >= nq + nkv) { return; }
  device elt* x = QKV + (long)grow * ld + head * 128;
  const device float* w = head < nq ? wq : wk;
  float v[4];
  float ss = 0.0f;
  for (int i = 0; i < 4; ++i) {
    v[i] = (float)x[sl + 32 * i];
    ss += v[i] * v[i];
  }
  ss = simd_sum(ss);
  const float r = 1.0f / sqrt(ss / 128.0f + eps);
  for (int i = 0; i < 4; ++i) {
    const int d = (int)sl + 32 * i;
    v[i] = v[i] * r * (w[d] + woff);
  }
  // Pairs (d, d + R) for d < R: lanes hold d = sl + 32 i; exchange through
  // threadgroup-free shuffles is awkward across i, so go through memory
  // the simdgroup owns: write the normed head, then rotate from it.
  for (int i = 0; i < 4; ++i) { hb[sl + 32 * i] = v[i]; }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const device float* sr = sn + (long)grow * R;
  const device float* cr = cs + (long)grow * R;
  for (int i = 0; i < 4; ++i) {
    const int d = (int)sl + 32 * i;
    float o;
    if (d < R) {
      o = hb[d] * cr[d] - hb[d + R] * sr[d];
    } else if (d < 2 * R) {
      o = hb[d] * cr[d - R] + hb[d - R] * sr[d - R];
    } else {
      o = hb[d];
    }
    x[d] = (elt)o;
  }
}

// ---- attention's gate ----------------------------------------------------
//
// O[r, h D + d] *= sigmoid(g[r, h]), g read where the projection wrote it
// (column goff of a row of ldg).
//   0:O 1:G 2:heads 3:D 4:ldg 5:goff
//   grid (heads * D, rows)
kernel void magi2_gate(
    device elt*       O    [[buffer(0)]],
    const device elt* G    [[buffer(1)]],
    constant int&     heads [[buffer(2)]],
    constant int&     D    [[buffer(3)]],
    constant int&     ldg  [[buffer(4)]],
    constant int&     goff [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= heads * D) { return; }
  const float g = (float)G[(long)r * ldg + goff + c / D];
  const long i = (long)r * heads * D + c;
  O[i] = (elt)((float)O[i] / (1.0f + exp(-g)));
}

// ...the gate read f32 (MAGI-2's: a f32 projection, never rounded).
//   0:O 1:G 2:heads 3:D 4:ldg 5:goff
kernel void magi2_gate_f32(
    device elt*         O    [[buffer(0)]],
    const device float* G    [[buffer(1)]],
    constant int&       heads [[buffer(2)]],
    constant int&       D    [[buffer(3)]],
    constant int&       ldg  [[buffer(4)]],
    constant int&       goff [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= heads * D) { return; }
  const float g = G[(long)r * ldg + goff + c / D];
  const long i = (long)r * heads * D + c;
  O[i] = (elt)((float)O[i] * (1.0f / (1.0f + exp(-g))));
}

// ---- swiglu7 ---------------------------------------------------------------
//
// [rows, 2 I] -> [rows, I]: gate = x[2 j] clamped above at 7, up =
// x[2 j + 1] clamped to [-7, 7]; gate sigmoid(1.702 gate) (up + 1).
// halves 1: gate = x[j], up = x[I + j] (MAGI-2's [gate | up]).
//   0:X 1:Y 2:I 3:halves   grid (I, rows)
#include "ops/magi2_experts.h"

kernel void magi2_swiglu7(
    const device elt* X [[buffer(0)]],
    device elt*       Y [[buffer(1)]],
    constant int&     I [[buffer(2)]],
    constant int&     halves [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int j = (int)gid.x, r = (int)gid.y;
  if (j >= I) { return; }
  const device elt* x = X + (long)r * 2 * I;
  const float g = (float)x[halves != 0 ? j : 2 * j];
  const float u = (float)x[halves != 0 ? I + j : 2 * j + 1];
  Y[(long)r * I + j] = (elt)magi2_swiglu7(g, u);
}

// ---- the multi-head MoE ----------------------------------------------------
//
// ROUTE: per (token, head) row of logits [E] (f32, the router GEMM's, at
// column head * E of a token's row of ldl), sigmoid scores; the top k of
// score + bias[head, e] (the EMA bias the release routes with); probs the
// chosen scores L1-normalized, times `scale`. Writes per pair p = (token *
// heads + head) * k + j the GLOBAL expert head * E + e and its prob. A
// simdgroup a row; E <= 32 * kMagi2MaxEpt.
//   0:L 1:bias 2:eid 3:prob 4:heads 5:E 6:topk 7:scale 8:ldl
//   (9-12 below) 13:ntok
//   grid (32 * heads, tokens rounded up to 8), threadgroup (32, 8)
constant constexpr int kMagi2MaxEpt = 16;

kernel void magi2_moe_topk(
    const device float* L     [[buffer(0)]],
    const device float* bias  [[buffer(1)]],
    device int*         eid   [[buffer(2)]],
    device float*       prob  [[buffer(3)]],
    constant int&       heads [[buffer(4)]],
    constant int&       E     [[buffer(5)]],
    constant int&       topk  [[buffer(6)]],
    constant float&     scale [[buffer(7)]],
    constant int&       ldl   [[buffer(8)]],
    // Tests: picks given, [tokens, heads, topk] head-local experts (the
    // probs still from this row's scores); has_forced 0 ignores it.
    const device int*   forced [[buffer(9)]],
    constant int&       has_forced [[buffer(10)]],
    // (11-12 unused: a rank holds whole MoE heads, every pick its own.)
    constant int&       ntok  [[buffer(13)]],
    // A GROUP of heads (MAGI-2 streams a layer's experts a few heads at a
    // time): the forced picks are [tokens, fheads, topk] and this
    // dispatch's head 0 is their head fh0. fheads 0: `heads`, fh0 0.
    constant int&       fheads [[buffer(14)]],
    constant int&       fh0   [[buffer(15)]],
    uint2 gid [[thread_position_in_grid]],
    uint  sl  [[thread_index_in_simdgroup]])
{
  const int head = (int)gid.x / 32;
  const int tok = (int)gid.y;
  if (head >= heads || tok >= ntok) { return; }
  const int ept = (E + 31) / 32;
  const device float* l = L + (long)tok * ldl + head * E;
  const device float* b = bias + head * E;
  // Every loop over the lane's experts to kMagi2MaxEpt, guarded: the
  // arrays stay in registers (a runtime bound or index puts them on the
  // stack).
  float sc[kMagi2MaxEpt], key[kMagi2MaxEpt];
  for (int i = 0; i < kMagi2MaxEpt; ++i) {
    const int e = (int)sl * ept + i;
    if (i < ept && e < E) {
      sc[i] = 1.0f / (1.0f + precise::exp(-l[e]));
      key[i] = sc[i] + b[e];
    } else {
      sc[i] = 0.0f;
      key[i] = -INFINITY;
    }
  }
  float sum = 0.0f;
  float chosen_sc[8];
  int chosen_e[8];
  for (int j = 0; j < topk; ++j) {
    // This lane's best; then the simdgroup's, lowest expert on a tie.
    float best = -INFINITY;
    int bi = -1;
    for (int i = 0; i < kMagi2MaxEpt; ++i) {
      if (i < ept && key[i] > best) { best = key[i]; bi = i; }
    }
    const float mx = simd_max(best);
    const int cand = (best == mx && bi >= 0) ? (int)sl * ept + bi : 1 << 30;
    int win = simd_min(cand);
    if (has_forced != 0) {
      const int fh = fheads > 0 ? fheads : heads;
      win = forced[((long)tok * fh + fh0 + head) * topk + j];
    }
    const int lane = win / ept;
    float wsc = 0.0f;
    if ((int)sl == lane) {
      const int wi = win % ept;
      for (int i = 0; i < kMagi2MaxEpt; ++i) {
        if (i == wi) {
          wsc = sc[i];
          key[i] = -INFINITY;
        }
      }
    }
    wsc = simd_broadcast(wsc, (ushort)lane);
    chosen_sc[j] = wsc;
    chosen_e[j] = win;
    sum += wsc;
  }
  if (sl == 0) {
    const float den = max(sum, 1e-12f);
    const long p0 = ((long)tok * heads + head) * topk;
    for (int j = 0; j < topk; ++j) {
      eid[p0 + j] = head * E + chosen_e[j];
      prob[p0 + j] = chosen_sc[j] / den * scale;
    }
  }
}

// pos[sdst[slot]] = slot -- each pair's slot in the sorted order.
//   0:sdst 1:pos 2:npad   grid (npad)
kernel void magi2_moe_invert(
    const device int* sdst [[buffer(0)]],
    device int*       pos  [[buffer(1)]],
    constant int&     npad [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= (uint)npad) { return; }
  const int p = sdst[gid];
  if (p >= 0) { pos[p] = (int)gid; }
}

// THE EXPERTS, fused: a tile of TM sorted slots of ONE expert (its rows of
// 256 gathered from X [rows, 256] by srow), through
//   g = x Wg[e], u = x Wu[e]         ([256, DE] each, f32 accumulation)
//   h = swiglu7(g, u)                (rounded to the element type)
//   y += h Wd[e]                     ([DE, 256])
// over the expert's width in chunks of DE, never materializing h beyond a
// chunk; y times the pair's prob, written f32 [npad, 256]. Weights as the
// release stores them: Wg / Wu [E, 256, I] and Wd [E, I, 256], row-major.
// 4 simdgroups; each owns 8 rows of g / u and 64 columns of y.
//   0:X 1:srow 2:sdst 3:prob 4:tile2e 5:Wg 6:Wu 7:Wd 8:Y 9:I
//   grid (128 * tiles), threadgroup 128
constant constexpr int kMagi2De = 32;

kernel void magi2_moe_expert(
    const device elt*   X      [[buffer(0)]],
    const device int*   srow   [[buffer(1)]],
    const device int*   sdst   [[buffer(2)]],
    const device float* prob   [[buffer(3)]],
    const device int*   tile2e [[buffer(4)]],
    const device elt*   Wg     [[buffer(5)]],
    const device elt*   Wu     [[buffer(6)]],
    const device elt*   Wd     [[buffer(7)]],
    device float*       Y      [[buffer(8)]],
    constant int&       I      [[buffer(9)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
  constexpr int TM = kMagi2Tm, DE = kMagi2De, DH = kMagi2Dh;
  const int e = tile2e[tile];
  if (e < 0) { return; }
  threadgroup elt Xs[TM * DH];
  threadgroup elt Hs[TM * DE];
  // Per simdgroup: g / u staging for the activation, then y's row bands.
  threadgroup float Ws[4][8 * 64];
  threadgroup float* ws = Ws[sg];
  const int s0 = (int)tile * TM;
  for (int i = (int)lid; i < TM * DH; i += 128) {
    const int r = i / DH, c = i % DH;
    const int row = srow[s0 + r];
    Xs[i] = row >= 0 ? X[(long)row * DH + c] : (elt)0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device elt* wg = Wg + (long)e * DH * I;
  const device elt* wu = Wu + (long)e * DH * I;
  const device elt* wd = Wd + (long)e * I * DH;
  simdgroup_matrix<float, 8, 8> y[4][8];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 8; ++j) {
      y[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  const int gr = (int)sg * 8;          // this simdgroup's rows of g / u
  const int yc = (int)sg * 64;         // and its columns of y
  for (int c0 = 0; c0 < I; c0 += DE) {
    simdgroup_matrix<float, 8, 8> g[4], u[4];
    for (int j = 0; j < 4; ++j) {
      g[j] = simdgroup_matrix<float, 8, 8>(0.0f);
      u[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int k = 0; k < DH; k += 8) {
      simdgroup_matrix<elt, 8, 8> a;
      simdgroup_load(a, Xs + gr * DH + k, DH);
      for (int j = 0; j < 4; ++j) {
        simdgroup_matrix<elt, 8, 8> bg, bu;
        simdgroup_load(bg, wg + (long)k * I + c0 + 8 * j, I);
        simdgroup_load(bu, wu + (long)k * I + c0 + 8 * j, I);
        simdgroup_multiply_accumulate(g[j], a, bg, g[j]);
        simdgroup_multiply_accumulate(u[j], a, bu, u[j]);
      }
    }
    // swiglu7 over this simdgroup's 8 x DE, through its own scratch.
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(g[j], ws, 8);
      simdgroup_store(u[j], ws + 64, 8);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int q = (int)(lid & 31); q < 64; q += 32) {
        const int r = q / 8, c = q % 8;
        Hs[(gr + r) * DE + 8 * j + c] =
            (elt)magi2_swiglu7(ws[q], ws[64 + q]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < DE; k += 8) {
      simdgroup_matrix<elt, 8, 8> a[4];
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(a[i], Hs + (8 * i) * DE + k, DE);
      }
      for (int j = 0; j < 8; ++j) {
        simdgroup_matrix<elt, 8, 8> b;
        simdgroup_load(b, wd + (long)(c0 + k) * DH + yc + 8 * j, DH);
        for (int i = 0; i < 4; ++i) {
          simdgroup_multiply_accumulate(y[i][j], a[i], b, y[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Out: each simdgroup its 32 x 64, a row band of 8 at a time.
  threadgroup float* ys = ws;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 8; ++j) {
      simdgroup_store(y[i][j], ys + 8 * j, 64);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = (int)(lid & 31); q < 8 * 64; q += 32) {
      const int r = q / 64, c = q % 64;
      const int slot = s0 + 8 * i + r;
      const int p = sdst[slot];
      if (p >= 0) {
        Y[(long)slot * DH + yc + c] = ys[q] * prob[p];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// THE EXPERTS, STAGED: magi2_moe_expert's tile, buffers and products, for
// a GPU without matrix cores -- the same 8-deep products accumulated in
// the same order, so its outputs are the kernel above's BIT FOR BIT. What
// the one above does not:
//   * every weight slice is STAGED in threadgroup memory by all 256
//     threads in coalesced 16-byte loads and shared by the 8 simdgroups
//     (above, each simdgroup loads its own 8 x 8 tiles straight from
//     device memory, 16 bytes a row at the expert's whole width as the
//     stride, and the four load the SAME gate / up tiles);
//   * 8 SIMDGROUPS: y's [32, 256] is 32 x 32 a simdgroup -- 32 floats a
//     thread, g / u's [32, 64] chunk 16 x 16 (16 more) -- where the one
//     above holds 64 + 16 on four; the gathered rows staged a K slice at a
//     time beside the weights' (16 KB of threadgroup memory a group);
//   * swiglu7 on the accumulators' registers (an 8 x 8 accumulator holds a
//     thread's row fm, columns fn and fn + 1: MLX's steel layout), written
//     straight into h.
// Per chunk of DE = 64 of the expert's width:
//   g, u [32, 64] = x [32, 256] Wg / Wu [256, 64]   K staged 32 at a time
//   h = swiglu7(g, u) (the element type)            into Hs
//   y [32, 256] += h Wd [64, 256]                   K staged 16 at a time
// MEASURED on the M4 Pro (magi2.preview_bench at 16 x 32 x 56, one MoE
// layer at the release's widths, a batch of two -- 8.2 TFLOP of experts):
// the kernel above 5.87 s; this 1.45-1.57 s (3.8-4.0x, ~5.5 TFLOP/s).
// Tried and dropped: the same staging on four simdgroups (y 64 floats a
// thread, the whole gathered rows staged: 31 KB) 4.93 s -- occupancy, not
// the loads, was the limit; 64-row work items on 16 simdgroups (the
// weights staged once for 64 rows) 1.97-2.05 s; K staged 16 / 8 deep
// (11 KB) a tie.
// Requires I % 64 == 0 (else the kernel above).
//   0:X 1:srow 2:sdst 3:prob 4:tile2e 5:Wg 6:Wu 7:Wd 8:Y 9:I
//   grid (256 * tiles), threadgroup 256

kernel void magi2_moe_expert_tg(
    const device elt*   X      [[buffer(0)]],
    const device int*   srow   [[buffer(1)]],
    const device int*   sdst   [[buffer(2)]],
    const device float* prob   [[buffer(3)]],
    const device int*   tile2e [[buffer(4)]],
    const device elt*   Wg     [[buffer(5)]],
    const device elt*   Wu     [[buffer(6)]],
    const device elt*   Wd     [[buffer(7)]],
    device float*       Y      [[buffer(8)]],
    constant int&       I      [[buffer(9)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sl   [[thread_index_in_simdgroup]])
{
  constexpr int ALD = kMagi2Ska + 8, HLD = kMagi2Se + 8;
  constexpr int BLA = kMagi2Se + 8, BLD = kMagi2Dh + 8;
  threadgroup elt As[kMagi2Tm * ALD];
  threadgroup elt Hs[kMagi2Tm * HLD];
  threadgroup elt Bs[2 * kMagi2Ska * BLA > kMagi2Skd * BLD
                         ? 2 * kMagi2Ska * BLA : kMagi2Skd * BLD];
  const Magi2WBf16 lg{Wg, I}, lu{Wu, I}, ld{Wd, kMagi2Dh};
  magi2_expert_tg_body(X, srow, sdst, prob, tile2e, lg, lu, ld, Y, I, tile,
                       lid, sg, sl, As, Hs, Bs);
}


// MAGI-2's routed experts (magi2_experts_om.h): output-major W_gate_up
// [E, 2I, DH] and W_down [E, DH, I], a head DH wide -- the staged body,
// DH / 32 simdgroups. Requires I % 64 == 0.
//   0:X 1:srow 2:sdst 3:prob 4:tile2e 5:Wgu 6:(unused) 7:Wd 8:Y 9:I
//   10:gh 11:oh -- a group of heads: rows (token, gh) read from X's
//   (token, oh) (oh 0: as they are)
//   grid (32 * (DH / 32) * tiles), threadgroup 32 * (DH / 32)
#include "ops/magi2_experts_om.h"

#define MAGI2_EXPERT_OM(DH)                                                 \
  kernel void magi2_moe_expert_om##DH(                                      \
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
      uint lid [[thread_position_in_threadgroup]],                          \
      uint sg [[simdgroup_index_in_threadgroup]],                           \
      uint sl [[thread_index_in_simdgroup]])                                \
  {                                                                         \
    constexpr int ALD = kMagi2Ska + 8, HLD = kMagi2Se + 8;                  \
    constexpr int BA = 2 * kMagi2Ska * (kMagi2Se + 8);                      \
    constexpr int BD = kMagi2OmSkd * (DH + 8);                              \
    threadgroup elt As[kMagi2Tm * ALD];                                     \
    threadgroup elt Hs[kMagi2Tm * HLD];                                     \
    threadgroup elt Bs[BA > BD ? BA : BD];                                  \
    magi2_expert_om_body<DH>(X, srow, sdst, prob, tile2e, Wgu, Wd, Y, I,    \
                             gh, oh, tile, lid, sg, sl, As, Hs, Bs);        \
  }

MAGI2_EXPERT_OM(256)
MAGI2_EXPERT_OM(512)

// COMBINE: out[row, d] = sum_j Y[pos[row * k + j], d] in pick order, f32,
// rounded once. Rows are (token, head) of dh.
//   0:Y 1:pos 2:out 3:topk 6:dh   grid (dh, rows)
kernel void magi2_moe_combine(
    const device float* Y    [[buffer(0)]],
    const device int*   pos  [[buffer(1)]],
    device elt*         out  [[buffer(2)]],
    constant int&       topk [[buffer(3)]],
    constant int&       dh   [[buffer(6)]],
    // A group of heads: rows are (token, gh heads), written at (token, oh0
    // + head) of oh heads a token. oh 0: each row where it is.
    constant int&       gh   [[buffer(7)]],
    constant int&       oh   [[buffer(8)]],
    constant int&       oh0  [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int d = (int)gid.x, row = (int)gid.y;
  if (d >= dh) { return; }
  const long orow =
      oh > 0 ? (long)(row / gh) * oh + oh0 + row % gh : (long)row;
  float v = 0.0f;
  for (int j = 0; j < topk; ++j) {
    const long p = (long)row * topk + j;
    v += Y[(long)pos[p] * dh + d];
  }
  out[orow * dh + d] = (elt)v;
}

// ---- element-wise ----------------------------------------------------------
//
// y = a + b, rounded once.   0:A 1:B 2:Y 3:n   grid (n)
kernel void magi2_add(
    const device elt* A [[buffer(0)]],
    const device elt* B [[buffer(1)]],
    device elt*       Y [[buffer(2)]],
    constant uint&    n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  Y[gid] = (elt)((float)A[gid] + (float)B[gid]);
}

// The same past 2^32 elements (a whole 1080p-and-larger window's
// activation): a 64-bit count over a 2-D grid of `row` elements a row --
// the 32-bit one above, given n mod 2^32, would add part of it, silently.
//   0:A 1:B 2:Y 3:n 4:row; grid (row, ceil(n / row))
kernel void magi2_add64(
    const device elt* A   [[buffer(0)]],
    const device elt* B   [[buffer(1)]],
    device elt*       Y   [[buffer(2)]],
    constant ulong&   n   [[buffer(3)]],
    constant uint&    row [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const ulong i = (ulong)gid.y * row + gid.x;
  if (gid.x >= row || i >= n) { return; }
  Y[i] = (elt)((float)A[i] + (float)B[i]);
}

// Y[v, c] += bias[c] for rows x C (grid: C x rows): a conv's bias after
// a GEMM that takes none (the matmul2d route). Indexed in 64 bits: a
// whole 1080p window's activation passes 2^31 elements.
kernel void magi2_bias_add(
    device elt*       Y    [[buffer(0)]],
    const device elt* bias [[buffer(1)]],
    constant uint&    C    [[buffer(2)]],
    constant uint&    rows [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= C || gid.y >= rows) { return; }
  const ulong i = (ulong)gid.y * C + gid.x;
  Y[i] = (elt)((float)Y[i] + (float)bias[gid.x]);
}

// ---- the turbo decoder (TurboV3-Wan22-TinyShallow) ------------------------
//
// Activations CHANNEL-LAST [T, H, W, C]. A conv is an im2col gather and the
// shared GEMM: the gather writes, for output voxels [v0, v0 + nv) of the
// window (voxel v = (t * H + h) * W + w), their taps' inputs tap-major --
// (dt, dh, dw), then the channel -- reading time CLAMPED to the window
// (the release pads time by repeating its edge frames) and space ZERO
// outside the picture.
//   0:X [T, H, W, C] 1:Y [nv, taps * C] 2:T 3:H 4:W 5:C 6:kt 7:kh 8:kw
//   9:v0 10:nv
//   grid (C, kt * kh * kw, nv)
kernel void magi2_im2col(
    const device elt* X  [[buffer(0)]],
    device elt*       Y  [[buffer(1)]],
    constant int&     T  [[buffer(2)]],
    constant int&     H  [[buffer(3)]],
    constant int&     W  [[buffer(4)]],
    constant int&     C  [[buffer(5)]],
    constant int&     kt [[buffer(6)]],
    constant int&     kh [[buffer(7)]],
    constant int&     kw [[buffer(8)]],
    constant long&    v0 [[buffer(9)]],
    constant int&     nv [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, tap = (int)gid.y, r = (int)gid.z;
  if (c >= C || r >= nv) { return; }
  const int taps = kt * kh * kw;
  const long v = v0 + r;
  const int w = (int)(v % W);
  const int h = (int)((v / W) % H);
  const int t = (int)(v / ((long)W * H));
  const int dt = tap / (kh * kw) - (kt - 1) / 2;
  const int dh = (tap / kw) % kh - (kh - 1) / 2;
  const int dw = tap % kw - (kw - 1) / 2;
  const int tt = clamp(t + dt, 0, T - 1);
  const int hh = h + dh, ww = w + dw;
  elt val = (elt)0.0f;
  if (hh >= 0 && hh < H && ww >= 0 && ww < W) {
    val = X[(((long)tt * H + hh) * W + ww) * C + c];
  }
  Y[(long)r * taps * C + (long)tap * C + c] = val;
}

// The same gather four channels a thread (8 bytes), on a 2-D grid with
// 32-bit index math: the 3-D grid above launched a threadgroup of C
// threads for every (tap, voxel), ~16 of a decode's 19 s (MEASURED, M4
// Pro, 25 frames at 384 x 480). C a multiple of 4; a band's voxels
// under 2^32. X is uint2, so its 32-bit index wraps only past 2^34
// elements -- beyond any window the turbo decoder's budget allows (its
// cap, kTileBudgetMax, VPIPE_MAGI2_TURBO_TILE_GB clamped to it too:
// act < budget / 6, ~5.3 Gi elements). A 64-bit read was not free in
// the gather (1080p, M5 Max: 10.0 s against 9.5, one run each).
//   0:X 1:Y 2:T 3:H 4:W 5:C 6:kt 7:kh 8:kw 9:v0 10:nv
//   grid (taps * C / 4, nv), threadgroup (256, 1, 1)
kernel void magi2_im2col4(
    const device uint2* X  [[buffer(0)]],
    device uint2*       Y  [[buffer(1)]],
    constant int&       T  [[buffer(2)]],
    constant int&       H  [[buffer(3)]],
    constant int&       W  [[buffer(4)]],
    constant int&       C  [[buffer(5)]],
    constant int&       kt [[buffer(6)]],
    constant int&       kh [[buffer(7)]],
    constant int&       kw [[buffer(8)]],
    constant long&      v0 [[buffer(9)]],
    constant int&       nv [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint C4 = (uint)C / 4u;
  const uint taps = (uint)(kt * kh * kw);
  if (gid.x >= taps * C4 || gid.y >= (uint)nv) { return; }
  const uint c4 = gid.x % C4, tap = gid.x / C4;
  const uint v = (uint)v0 + gid.y;
  const uint w = v % (uint)W;
  const uint h = (v / (uint)W) % (uint)H;
  const uint t = v / ((uint)W * (uint)H);
  const int dt = (int)(tap / (uint)(kh * kw)) - (kt - 1) / 2;
  const int dh = (int)((tap / (uint)kw) % (uint)kh) - (kh - 1) / 2;
  const int dw = (int)(tap % (uint)kw) - (kw - 1) / 2;
  const int tt = clamp((int)t + dt, 0, T - 1);
  const int hh = (int)h + dh, ww = (int)w + dw;
  uint2 val = uint2(0u, 0u);
  if (hh >= 0 && hh < H && ww >= 0 && ww < W) {
    val = X[(((uint)tt * (uint)H + (uint)hh) * (uint)W + (uint)ww) * C4 + c4];
  }
  Y[gid.y * taps * C4 + gid.x] = val;
}

// RMSNorm over the channels of each voxel, no affine (eps), then an
// activation: 0 none, 1 SiLU, 2 ReLU; f32 inside, rounded once. A
// simdgroup a voxel.   0:X 1:Y 2:C 3:eps 4:act   grid (32, voxels)
kernel void magi2_rms_act(
    const device elt* X   [[buffer(0)]],
    device elt*       Y   [[buffer(1)]],
    constant int&     C   [[buffer(2)]],
    constant float&   eps [[buffer(3)]],
    constant int&     act [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint  sl  [[thread_index_in_simdgroup]])
{
  const long v = gid.y;
  const device elt* x = X + v * C;
  float ss = 0.0f;
  for (int c = (int)sl; c < C; c += 32) {
    const float a = (float)x[c];
    ss += a * a;
  }
  ss = simd_sum(ss);
  const float r = 1.0f / sqrt(ss / (float)C + eps);
  device elt* y = Y + v * C;
  for (int c = (int)sl; c < C; c += 32) {
    float a = (float)x[c] * r;
    if (act == 1) { a = a / (1.0f + exp(-a)); }
    else if (act == 2) { a = max(a, 0.0f); }
    y[c] = (elt)a;
  }
}

// Nearest x2 in space, channel-last: [T, H, W, C] -> [T, 2H, 2W, C].
//   0:X 1:Y 2:H 3:W 4:C   grid (C, 2W * 2H, T)
kernel void magi2_up2(
    const device elt* X [[buffer(0)]],
    device elt*       Y [[buffer(1)]],
    constant int&     H [[buffer(2)]],
    constant int&     W [[buffer(3)]],
    constant int&     C [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y, t = (int)gid.z;
  if (c >= C || p >= 4 * H * W) { return; }
  const int oh = p / (2 * W), ow = p % (2 * W);
  Y[((long)t * 4 * H * W + p) * C + c] =
      X[(((long)t * H + oh / 2) * W + ow / 2) * C + c];
}

// The time upsampler's split: [t, HW, 2C] (channel n * C + c is frame
// 2 t + n's channel c) -> [2t - skip, HW, C], the first frame dropped when
// `skip` (the release's first window).
//   0:X 1:Y 2:HW 3:C 4:skip   grid (C, HW, 2t - skip)
kernel void magi2_time_split(
    const device elt* X    [[buffer(0)]],
    device elt*       Y    [[buffer(1)]],
    constant int&     HW   [[buffer(2)]],
    constant int&     C    [[buffer(3)]],
    constant int&     skip [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y, f = (int)gid.z;
  if (c >= C || p >= HW) { return; }
  const int src = f + skip;               // frame in the doubled stream
  const int t = src / 2, n = src % 2;
  Y[((long)f * HW + p) * C + c] =
      X[((long)t * HW + p) * 2 * C + n * C + c];
}

// The 2x2 unpatchify into planar f32 frames: channel c * 4 + b * 2 + a of
// [F, h, w, 4 C] is pixel (2 y + a, 2 x + b) of channel c.
//   0:X 1:Y [C, F, 2h, 2w] 2:h 3:w 4:C 5:F 6:f0 (first frame written)
//   7:Ftot   grid (2w, 2h, F)
kernel void magi2_unpatch(
    const device elt* X    [[buffer(0)]],
    device float*     Y    [[buffer(1)]],
    constant int&     h    [[buffer(2)]],
    constant int&     w    [[buffer(3)]],
    constant int&     C    [[buffer(4)]],
    constant int&     F    [[buffer(5)]],
    constant int&     f0   [[buffer(6)]],
    constant int&     Ftot [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int ox = (int)gid.x, oy = (int)gid.y, f = (int)gid.z;
  if (ox >= 2 * w || oy >= 2 * h || f >= F) { return; }
  const int x = ox / 2, b = ox % 2, y = oy / 2, a = oy % 2;
  const device elt* px = X + (((long)f * h + y) * w + x) * 4 * C;
  for (int c = 0; c < C; ++c) {
    Y[(((long)c * Ftot + f0 + f) * 2 * h + oy) * 2 * w + ox] =
        (float)px[c * 4 + b * 2 + a];
  }
}

// The latent into the window: [48, T, h, w] f32 planar -> channel-last
// element type, un-whitened z * std + mean (rounded to the element type,
// as the release's z.to(z_dtype)), frames [t0, t0 + n) of the latent.
//   0:Z 1:Y 2:mean 3:std 4:T 5:HW 6:C 7:t0   grid (C, HW, n)
kernel void magi2_latent_in(
    const device float* Z    [[buffer(0)]],
    device elt*         Y    [[buffer(1)]],
    const device float* mean [[buffer(2)]],
    const device float* sd   [[buffer(3)]],
    constant int&       T    [[buffer(4)]],
    constant int&       HW   [[buffer(5)]],
    constant int&       C    [[buffer(6)]],
    constant int&       t0   [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y, f = (int)gid.z;
  if (c >= C || p >= HW) { return; }
  const int t = min(t0 + f, T - 1);       // padding repeats the last
  const float z = (float)(elt)Z[((long)c * T + t) * HW + p];
  Y[((long)f * HW + p) * C + c] = (elt)(z / (1.0f / sd[c]) + mean[c]);
}

// ---- the refiner ----------------------------------------------------------
//
// Its residual stream is f32 (the release's bf16 stream turns f32 at
// layer 0's MLP add, bf16 + f32), so the norms read f32 rows and the
// sublayer outputs are added into f32.

// RMSNorm (weight + 1) of f32 rows, rounded once to the element type.
//   0:X f32 [rows, D] 1:Y elt 2:w f32 [D] 3:D 4:eps
//   grid (256 * rows), threadgroup 256
kernel void magi2_rms1_f32(
    const device float* X   [[buffer(0)]],
    device elt*         Y   [[buffer(1)]],
    const device float* w   [[buffer(2)]],
    constant int&       D   [[buffer(3)]],
    constant float&     eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float part[8];
  threadgroup float rr;
  const device float* x = X + (long)row * D;
  float ss = 0.0f;
  for (int i = (int)lid; i < D; i += 256) { ss += x[i] * x[i]; }
  ss = simd_sum(ss);
  if (sl == 0) { part[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += part[i]; }
    rr = 1.0f / sqrt(t / (float)D + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device elt* y = Y + (long)row * D;
  for (int i = (int)lid; i < D; i += 256) {
    y[i] = (elt)(x[i] * rr * (w[i] + 1.0f));
  }
}

// 1 / RMS of f32 rows (the head's norm, its weight folded into the head).
//   0:X f32 [rows, D] 1:rs f32 [rows] 2:D 3:eps
kernel void magi2_inv_rms_f32(
    const device float* X  [[buffer(0)]],
    device float*       rs [[buffer(1)]],
    constant int&       D  [[buffer(2)]],
    constant float&     eps [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float part[8];
  const device float* x = X + (long)row * D;
  float ss = 0.0f;
  for (int i = (int)lid; i < D; i += 256) { ss += x[i] * x[i]; }
  ss = simd_sum(ss);
  if (sl == 0) { part[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += part[i]; }
    rs[row] = 1.0f / sqrt(t / (float)D + eps);
  }
}

// X (f32) += Y (elt); with `rnd`, the sum rounded to the element type --
// the release's bf16 + bf16 at layer 0's attention add. Rows of D, Y's
// rows ldy apart.
//   0:X f32 [rows, D] 1:Y elt 2:D 3:ldy 4:rnd
//   grid (D, rows)
kernel void magi2_resid_add(
    device float*     X   [[buffer(0)]],
    const device elt* Y   [[buffer(1)]],
    constant int&     D   [[buffer(2)]],
    constant int&     ldy [[buffer(3)]],
    constant int&     rnd [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x;
  if (c >= D) { return; }
  const long i = (long)gid.y * D + c;
  const float s = X[i] + (float)Y[(long)gid.y * ldy + c];
  X[i] = rnd != 0 ? (float)(elt)s : s;
}

// In place: X = (float)(elt)X (the embedding into params_dtype).
//   0:X f32 [rows, D] 1:D   grid (D, rows)
kernel void magi2_round_f32(
    device float* X [[buffer(0)]],
    constant int& D [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
  if ((int)gid.x >= D) { return; }
  const long i = (long)gid.y * D + gid.x;
  X[i] = (float)(elt)X[i];
}

// ---- the routed experts' sort, its offsets and work items ----------------
//
// moe_sort_setup_i32 and moe_tile_items_i32 in one, on one threadgroup of
// 1024 threads: the preview's bins are its heads' experts together (3072),
// and the shared kernels walk them on one thread -- twice a chunk, 13
// chunks a layer at 1080p. Each thread takes a run of bins; their tile
// counts and their work items (`per` tiles at a time) are prefix-summed
// across the threadgroup, then each thread writes its bins' entries: the
// same boff, cursor, tile2e, items and tile count as the two kernels, in
// the same order. maxitems 0: no items (the simdgroup expert kernels).
//   0:hist [E] 1:boff [E] 2:tile2e [maxtiles] (pre-filled -1) 3:cursor [E]
//   4:ntiles [1] 5:items [maxitems] 6:E 7:MAXM 8:maxtiles 9:maxitems
//   10:per 11:ibins (items for the bins below it)
//   grid (1024), threadgroup 1024: exactly 32 simdgroups of 32
[[kernel, max_total_threads_per_threadgroup(1024)]]
void magi2_moe_sort_setup(
    const device int* hist     [[buffer(0)]],
    device int*       boff     [[buffer(1)]],
    device int*       tile2e   [[buffer(2)]],
    device int*       cursor   [[buffer(3)]],
    device int*       ntiles   [[buffer(4)]],
    device int*       items    [[buffer(5)]],
    constant int&     E        [[buffer(6)]],
    constant int&     MAXM     [[buffer(7)]],
    constant int&     maxtiles [[buffer(8)]],
    constant int&     maxitems [[buffer(9)]],
    constant int&     per      [[buffer(10)]],
    constant int&     ibins    [[buffer(11)]],
    uint lid [[thread_position_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup int tsum[32], isum[32];
  threadgroup int total_t, total_i;
  const int run = (E + 1023) / 1024;
  const int e0 = min((int)lid * run, E), e1 = min(e0 + run, E);
  int nt = 0, ni = 0;
  for (int e = e0; e < e1; ++e) {
    const int k = (hist[e] + MAXM - 1) / MAXM;
    nt += k;
    if (e < ibins) { ni += (k + per - 1) / per; }
  }
  // Exclusive prefix sums over the 1024 threads: in the simdgroup, then
  // over the 32 simdgroups' totals.
  const int pt = simd_prefix_exclusive_sum(nt);
  const int pi = simd_prefix_exclusive_sum(ni);
  if (sl == 31) {
    tsum[sg] = pt + nt;
    isum[sg] = pi + ni;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const int a = tsum[sl], b = isum[sl];
    const int xa = simd_prefix_exclusive_sum(a);
    const int xb = simd_prefix_exclusive_sum(b);
    tsum[sl] = xa;
    isum[sl] = xb;
    if (sl == 31) {
      total_t = xa + a;
      total_i = xb + b;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int t = tsum[sg] + pt, it = isum[sg] + pi;
  for (int e = e0; e < e1; ++e) {
    const int k = (hist[e] + MAXM - 1) / MAXM;
    boff[e] = t * MAXM;
    cursor[e] = 0;
    for (int j = 0; j < k; ++j) {
      if (t + j < maxtiles) { tile2e[t + j] = e; }
    }
    for (int j = 0; j < k && e < ibins && it < maxitems; j += per) {
      items[it++] = 4 * (t + j) + (min(per, k - j) - 1);
    }
    t += k;
  }
  if (lid == 0) { ntiles[0] = total_t; }
  for (int i = max(total_i, 0) + (int)lid; i < maxitems; i += 1024) {
    items[i] = -1;
  }
}


// HEADS REPEATED: dst [H, per] from src [Hs, per] (a head-major K or V of
// Hs heads), dst head h = src head h / group -- a grouped attention's K/V
// for a kernel that reads one K/V head a query head (Spark-Attn).
//   0:src 1:dst 2:per (ushort4s a head) 3:group   grid (per, H)
kernel void magi2_head_repeat(
    const device ushort4* src [[buffer(0)]],
    device ushort4*       dst [[buffer(1)]],
    constant uint&        per [[buffer(2)]],
    constant uint&        grp [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= per) { return; }
  dst[(ulong)gid.y * per + gid.x] = src[(ulong)(gid.y / grp) * per + gid.x];
}

// A plain copy of n 32-bit words (an expert group's f32 row scales moved
// into the int8 layout's scale slot, bits as they are). Grid {n}.
kernel void magi2_copy_u32(const device uint* src [[buffer(0)]],
                           device uint*       dst [[buffer(1)]],
                           const constant uint& n [[buffer(2)]],
                           uint i [[thread_position_in_grid]])
{
  if (i < n) { dst[i] = src[i]; }
}

// ---- a NORM or the attention's GATE fused into the int8 quantizer --------
//
// The rows a held int8 projection reads, built and quantized in one pass:
// what magi2_rms1 (MODE 0) or magi2_gate_f32 / magi2_gate (MODE 1 / 2)
// would write, rounded to the element type as they round it, then the
// held tier's activation quantizer over it -- I8GemmContext's, restated:
// the token tiers (TOK: one scale a row, f32) in 256-blocks, rotated by
// the orthonormal Walsh-Hadamard transform (ROT; quant_i8_tok_r) or not
// (quant_i8_tok); the fast tier at its group GC, rotated, one scale a
// group in the element type (quant_i8_row_gc<GC>_r). Each in the same
// order and arithmetic, so the codes are theirs BIT FOR BIT. MODE 0
// writes the normed row too (the dense consumers -- the gate's projection,
// the 16-bit rows -- read it); MODE 1 / 2 do not (the projection is the
// gated output's only reader).
//
// A threadgroup a row of the band, T = max(256, 32 S) threads: S
// simdgroups each own chunks of GC (8 / 16 / 32 contiguous values a
// lane), chunk b = sg + j S, j < 2. MODE 0 takes the row's inverse RMS
// first, on threads 0..255 exactly as magi2_rms1 does.
//   0:X (norm: the rows; gate: O) 1:Y (norm: the normed rows out) 2:w
//   (norm: f32 weights) / G (gate: [rows, ldg]) 3:Q 4:S 5:K 6:eps 7:woff
//   8:r0 (the band's first row, for the span) 9:s1 10:s2 (spans: a row's
//   weight slab 0 / 1 / 2 below s1 / s2 / past; wstride 0: one slab)
//   11:wstride 12:hd (gate: a head's width) 13:ldg 14:goff
//   grid (T, rows), threadgroup T
template <int PL, int H, int J = 0>
__attribute__((always_inline)) static inline void
m2_bfly_(thread float (&v)[PL])
{
  if constexpr (J < PL) {
    if constexpr ((J & H) == 0) {
      const float a = v[J], b = v[J + H];
      v[J] = a + b;
      v[J + H] = a - b;
    }
    m2_bfly_<PL, H, J + 1>(v);
  }
}

template <int PL, int HL, int H = 1>
__attribute__((always_inline)) static inline void
m2_bfly_stages_(thread float (&v)[PL])
{
  if constexpr (H < HL) {
    m2_bfly_<PL, H>(v);
    m2_bfly_stages_<PL, HL, 2 * H>(v);
  }
}

template <int PL, int J = 0>
__attribute__((always_inline)) static inline void
m2_xbfly_(thread float (&v)[PL], float sg, ushort m)
{
  if constexpr (J < PL) {
    v[J] = fma(sg, v[J], simd_shuffle_xor(v[J], m));
    m2_xbfly_<PL, J + 1>(v, sg, m);
  }
}

template <int PL, int ML, int M = 1>
__attribute__((always_inline)) static inline void
m2_xstages_(thread float (&v)[PL], uint lane)
{
  if constexpr (M < ML) {
    m2_xbfly_<PL>(v, (lane & (uint)M) != 0 ? -1.0f : 1.0f, (ushort)M);
    m2_xstages_<PL, ML, 2 * M>(v, lane);
  }
}

template <int PL, int J = 0>
__attribute__((always_inline)) static inline void
m2_scale_(thread float (&v)[PL], float n)
{
  if constexpr (J < PL) {
    v[J] *= n;
    m2_scale_<PL, J + 1>(v, n);
  }
}

// i8c_fwht<GC> (affine_dequant.metal), the same stages in the same order.
template <int GC>
__attribute__((always_inline)) static inline void
m2_fwht_(thread float (&v)[GC / 32], uint lane)
{
  constexpr int PL = GC / 32;
  constexpr int HL = GC < PL ? GC : PL;
  constexpr int ML = GC > PL ? GC / PL : 1;
  m2_bfly_stages_<PL, HL>(v);
  m2_xstages_<PL, ML>(v, lane);
  m2_scale_<PL>(v, rsqrt((float)GC));
}

template <int MODE, int GC, bool TOK, bool ROT>
static inline void
m2_fused_quant_(
    const device elt* X, device elt* Y, const device void* WG,
    device char* Q, device void* SC, int K, float eps, float woff, int r0,
    int s1, int s2, int wstride, int hd, int ldg, int goff, uint row,
    uint lid, uint T, uint sg, uint lane, threadgroup float* part,
    threadgroup float* rrs)
{
  constexpr int PL = GC / 32;
  constexpr int NB = 2;
  const int G = K / GC;
  const int S = min(32, G);
  const long base = (long)row * K;
  const device elt* x = X + base;
  // MODE 0: the inverse RMS as magi2_rms1 takes it (threads 0..255: a
  // thread's strided sum, each simdgroup's sum, the eight in order).
  float rr = 0.0f;
  const device float* w = nullptr;
  if (MODE == 0) {
    const int gr = r0 + (int)row;
    const int slab = wstride == 0 ? 0 : gr >= s2 ? 2 : gr >= s1 ? 1 : 0;
    w = (const device float*)WG + (long)slab * wstride;
    if (lid < 256) {
      float ss = 0.0f;
      for (int i = (int)lid; i < K; i += 256) {
        const float v = (float)x[i];
        ss += v * v;
      }
      ss = simd_sum(ss);
      if (lane == 0) { part[sg] = ss; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
      float t = 0.0f;
      for (int i = 0; i < 8; ++i) { t += part[i]; }
      rrs[0] = 1.0f / sqrt(t / (float)K + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rr = rrs[0];
  }
  float v[NB][PL];
  float am = 0.0f;
#pragma clang loop unroll(full)
  for (int j = 0; j < NB; ++j) {
    const int b = (int)sg + j * S;
#pragma clang loop unroll(full)
    for (int i = 0; i < PL; ++i) { v[j][i] = 0.0f; }
    if ((int)sg < S && b < G) {
      const int c0 = b * GC + (int)lane * PL;
#pragma clang loop unroll(full)
      for (int i = 0; i < PL; ++i) {
        const int c = c0 + i;
        elt e;
        if (MODE == 0) {
          e = (elt)((float)x[c] * rr * (w[c] + woff));
          Y[base + c] = e;
        } else if (MODE == 1) {
          const float g =
              ((const device float*)WG)[(long)row * ldg + goff + c / hd];
          e = (elt)((float)x[c] * (1.0f / (1.0f + exp(-g))));
        } else {
          const float g = (float)((const device elt*)WG)[(long)row * ldg +
                                                         goff + c / hd];
          e = (elt)((float)x[c] / (1.0f + exp(-g)));
        }
        v[j][i] = (float)e;
      }
      if (ROT) { m2_fwht_<GC>(v[j], lane); }
      if (TOK) {
#pragma clang loop unroll(full)
        for (int i = 0; i < PL; ++i) { am = max(am, fabs(v[j][i])); }
      } else {
        // The fast tier: a scale a group.
        float ga = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < PL; ++i) { ga = max(ga, fabs(v[j][i])); }
        ga = simd_max(ga);
        const float inv = ga > 0.0f ? 127.0f / ga : 0.0f;
        device char* qp = Q + base + c0;
#pragma clang loop unroll(full)
        for (int i = 0; i < PL; i += 4) {
          const int4 r = clamp(int4(rint(float4(v[j][i], v[j][i + 1],
                                                v[j][i + 2], v[j][i + 3]) *
                                         inv)),
                               int4(-127), int4(127));
          *reinterpret_cast<device char4*>(qp + i) = char4(r);
        }
        if (lane == 0) {
          ((device elt*)SC)[(long)row * G + b] = (elt)(ga * (1.0f / 127.0f));
        }
      }
    }
  }
  if (!TOK) { return; }
  // The token tiers: one scale over the row (i8pt_row_amax).
  am = simd_max(am);
  if (lane == 0) { part[8 + sg] = am; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nsg = (T + 31) / 32;
  am = lane < nsg ? part[8 + lane] : 0.0f;
  am = simd_max(am);
  const float inv = am > 0.0f ? 127.0f / am : 0.0f;
#pragma clang loop unroll(full)
  for (int j = 0; j < NB; ++j) {
    const int b = (int)sg + j * S;
    if ((int)sg < S && b < G) {
      device char* qp = Q + base + b * GC + (int)lane * PL;
#pragma clang loop unroll(full)
      for (int i = 0; i < PL; i += 4) {
        const int4 r = clamp(int4(rint(float4(v[j][i], v[j][i + 1],
                                              v[j][i + 2], v[j][i + 3]) *
                                       inv)),
                             int4(-127), int4(127));
        *reinterpret_cast<device char4*>(qp + i) = char4(r);
      }
    }
  }
  if (lid == 0) { ((device float*)SC)[row] = am * (1.0f / 127.0f); }
}

#define M2_FQ(NAME, MODE, GC, TOK, ROT)                                        \
  kernel void NAME(                                                            \
      const device elt* X [[buffer(0)]], device elt* Y [[buffer(1)]],          \
      const device void* WG [[buffer(2)]], device char* Q [[buffer(3)]],       \
      device void* SC [[buffer(4)]], constant int& K [[buffer(5)]],            \
      constant float& eps [[buffer(6)]], constant float& woff [[buffer(7)]],   \
      constant int& r0 [[buffer(8)]], constant int& s1 [[buffer(9)]],          \
      constant int& s2 [[buffer(10)]], constant int& wstride [[buffer(11)]],   \
      constant int& hd [[buffer(12)]], constant int& ldg [[buffer(13)]],       \
      constant int& goff [[buffer(14)]],                                       \
      uint2 tg [[threadgroup_position_in_grid]],                               \
      uint lid [[thread_index_in_threadgroup]],                                \
      uint2 T2 [[threads_per_threadgroup]],                                    \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint lane [[thread_index_in_simdgroup]])                                 \
  {                                                                            \
    threadgroup float part[8 + 32];                                            \
    threadgroup float rrs[1];                                                  \
    m2_fused_quant_<MODE, GC, TOK, ROT>(X, Y, WG, Q, SC, K, eps, woff, r0,     \
                                        s1, s2, wstride, hd, ldg, goff, tg.y,  \
                                        lid, T2.x, sg, lane, part, rrs);       \
  }

// The norm: token rotated / plain, fast at 256 / 512 / 1024.
M2_FQ(magi2_nq_tok_r, 0, 256, true, true)
M2_FQ(magi2_nq_tok, 0, 256, true, false)
M2_FQ(magi2_nq_gc256, 0, 256, false, true)
M2_FQ(magi2_nq_gc512, 0, 512, false, true)
M2_FQ(magi2_nq_gc1024, 0, 1024, false, true)
// The gate, f32 (MAGI-2's).
M2_FQ(magi2_gq32_tok_r, 1, 256, true, true)
M2_FQ(magi2_gq32_tok, 1, 256, true, false)
M2_FQ(magi2_gq32_gc256, 1, 256, false, true)
M2_FQ(magi2_gq32_gc512, 1, 512, false, true)
M2_FQ(magi2_gq32_gc1024, 1, 1024, false, true)
// The gate, in the element type (the preview's).
M2_FQ(magi2_gq_tok_r, 2, 256, true, true)
M2_FQ(magi2_gq_tok, 2, 256, true, false)
M2_FQ(magi2_gq_gc256, 2, 256, false, true)
M2_FQ(magi2_gq_gc512, 2, 512, false, true)
M2_FQ(magi2_gq_gc1024, 2, 1024, false, true)
