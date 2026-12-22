// trellis2.metal -- TRELLIS.2's own ops (generative-models/trellis2/): the
// submanifold sparse convolution as an implicit GEMM over a neighbour map,
// a channel's split into its eight children, the row LayerNorms (affine,
// modulated, fused SiLU), the flow models' f32 input and output layers, and
// the attention's q / k norm with the 3-D rotary embedding. The dense
// projections and the attention are shared kernels (relayvsr::Ops).
//
// Element (storage) type: half by default (the decoders run fp16); with
// -DVPIPE_ELT=bfloat the bf16 library (the flow models run bf16). Math is
// f32 throughout; where the reference rounds an intermediate to its dtype,
// so does this.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// ---- the sparse convolution ----------------------------------------------

// y[N, Co] = gather(x)[N, 27 Ci] W[Co, 27 Ci]^T + b (+ res): voxel m's tap
// t reads row nb[m * 27 + t] of x, a zero row where it is negative (the
// neighbour at coord + (t / 9 - 1, t / 3 % 3 - 1, t % 3 - 1) is not in the
// set). The weight is the checkpoint's [Co, 3, 3, 3, Ci] as it lies.
// Tiles of 64 voxels x 64 channels, 32 deep, eight simdgroups of 16 x 32.
struct T2ConvP {
  int N, Ci, Co, taps, has_res;
};

constant constexpr int kBM = 64, kBN = 64, kBK = 32;

kernel void t2_spconv(
    const device elt*   x    [[buffer(0)]],
    const device int*   nb   [[buffer(1)]],
    const device elt*   wt   [[buffer(2)]],
    const device float* bias [[buffer(3)]],
    device elt*         y    [[buffer(4)]],
    const device elt*   res  [[buffer(5)]],
    constant T2ConvP&   p    [[buffer(6)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float tm[kBM * kBN];
  threadgroup float* As = tm;
  threadgroup float* Bs = tm + kBM * kBK;
  const int m0 = (int)tg.y * kBM, n0 = (int)tg.x * kBN;
  const ulong ldw = (ulong)p.taps * (ulong)p.Ci;
  const int ar = (int)lid >> 2, ak = ((int)lid & 3) * 8;
  const int m = m0 + ar;
  const bool mok = m < p.N;
  const int bn = (int)lid >> 2, bk = ((int)lid & 3) * 8;
  const int nn = n0 + bn;
  const bool nok = nn < p.Co;
  const device elt* wrow = wt + (ulong)(nok ? nn : 0) * ldw;
  const bool vload = (p.Ci & 7) == 0;
  const int sr = (int)sg >> 1, sc = (int)sg & 1;
  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  for (int t = 0; t < p.taps; ++t) {
    const int src = mok ? nb[(ulong)m * (ulong)p.taps + (ulong)t] : -1;
    const bool pin = src >= 0;
    const device elt* ap = x + (ulong)(pin ? src : 0) * (ulong)p.Ci;
    const device elt* bp = wrow + (ulong)t * (ulong)p.Ci;
    for (int c0 = 0; c0 < p.Ci; c0 += kBK) {
      const int ca = c0 + ak;
      threadgroup float* ad = As + ar * kBK + ak;
      if (vload && ca + 8 <= p.Ci) {
        if (pin) {
          const float4 v0 = float4(*(const device vec<elt, 4>*)(ap + ca));
          const float4 v1 = float4(*(const device vec<elt, 4>*)(ap + ca + 4));
          ad[0] = v0.x; ad[1] = v0.y; ad[2] = v0.z; ad[3] = v0.w;
          ad[4] = v1.x; ad[5] = v1.y; ad[6] = v1.z; ad[7] = v1.w;
        } else {
          for (int q = 0; q < 8; ++q) { ad[q] = 0.0f; }
        }
      } else {
        for (int q = 0; q < 8; ++q) {
          ad[q] = (pin && ca + q < p.Ci) ? float(ap[ca + q]) : 0.0f;
        }
      }
      const int cb = c0 + bk;
      if (vload && cb + 8 <= p.Ci && nok) {
        const float4 v0 = float4(*(const device vec<elt, 4>*)(bp + cb));
        const float4 v1 = float4(*(const device vec<elt, 4>*)(bp + cb + 4));
        Bs[(bk + 0) * kBN + bn] = v0.x;
        Bs[(bk + 1) * kBN + bn] = v0.y;
        Bs[(bk + 2) * kBN + bn] = v0.z;
        Bs[(bk + 3) * kBN + bn] = v0.w;
        Bs[(bk + 4) * kBN + bn] = v1.x;
        Bs[(bk + 5) * kBN + bn] = v1.y;
        Bs[(bk + 6) * kBN + bn] = v1.z;
        Bs[(bk + 7) * kBN + bn] = v1.w;
      } else {
        for (int q = 0; q < 8; ++q) {
          Bs[(bk + q) * kBN + bn] =
              (nok && cb + q < p.Ci) ? float(bp[cb + q]) : 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kk = 0; kk < kBK; kk += 8) {
        simdgroup_float8x8 a[2], b[4];
        for (int i = 0; i < 2; ++i) {
          simdgroup_load(a[i], As + (sr * 16 + i * 8) * kBK + kk, kBK);
        }
        for (int j = 0; j < 4; ++j) {
          simdgroup_load(b[j], Bs + kk * kBN + sc * 32 + j * 8, kBN);
        }
        for (int i = 0; i < 2; ++i) {
          for (int j = 0; j < 4; ++j) {
            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(acc[i][j], tm + (sr * 16 + i * 8) * kBN + sc * 32 +
                                     j * 8, kBN);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = (int)lid; e < kBM * kBN; e += 256) {
    const int r = e / kBN, c = e % kBN;
    const int mm = m0 + r, cc = n0 + c;
    if (mm >= p.N || cc >= p.Co) { continue; }
    const ulong o = (ulong)mm * (ulong)p.Co + (ulong)cc;
    float v = tm[e] + bias[cc];
    // The reference rounds the conv's output, then adds the residual.
    if (p.has_res) { v = float(elt(v)) + float(res[o]); }
    y[o] = elt(v);
  }
}

// ---- channel to space ----------------------------------------------------

// Child j of parent idx[j] (child index sub[j], x the low bit) takes the
// sub-th Co-wide slice of the parent's conv1 output y[N, 8 Co]; its skip the
// same slice of the parent's input x[N, Ci] repeated r = 8 Co / Ci times a
// channel (SparseResBlockC2S3d: repeat_interleave, then the split).
//   0:y 1:x 2:idx 3:sub 4:h 5:skip 6:Co 7:Ci 8:M   grid (Co, M)
kernel void t2_c2s(
    const device elt* y    [[buffer(0)]],
    const device elt* x    [[buffer(1)]],
    const device int* idx  [[buffer(2)]],
    const device int* sub  [[buffer(3)]],
    device elt*       h    [[buffer(4)]],
    device elt*       skip [[buffer(5)]],
    constant int&     Co   [[buffer(6)]],
    constant int&     Ci   [[buffer(7)]],
    constant int&     M    [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, j = (int)gid.y;
  if (c >= Co || j >= M) { return; }
  const ulong par = (ulong)idx[j];
  const int s = sub[j];
  const ulong o = (ulong)j * (ulong)Co + (ulong)c;
  h[o] = y[par * (ulong)(8 * Co) + (ulong)(s * Co + c)];
  if (Ci > 0) {
    const int r = 8 * Co / Ci;
    skip[o] = x[par * (ulong)Ci + (ulong)((s * Co + c) / r)];
  }
}

// ---- row LayerNorms ------------------------------------------------------

// LayerNorm over each row of D channels in f32, then one of: the affine
// (w, b f32), the modulation ln * (1 + scale) + shift (f32 [D]), or nothing;
// then SiLU where `silu`; rounded once. `mode` 0 plain, 1 affine,
// 2 modulated. One threadgroup of 256 a row.
//   0:x 1:a 2:b 3:out 4:D 5:eps 6:mode 7:silu
kernel void t2_ln(
    const device elt*   x    [[buffer(0)]],
    const device float* a    [[buffer(1)]],
    const device float* b    [[buffer(2)]],
    device elt*         out  [[buffer(3)]],
    constant int&       D    [[buffer(4)]],
    constant float&     eps  [[buffer(5)]],
    constant int&       mode [[buffer(6)]],
    constant int&       silu [[buffer(7)]],
    uint3 tid  [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]],
    uint  sl   [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  const device elt* xr = x + (ulong)tid.y * (ulong)D;
  device elt* orow = out + (ulong)tid.y * (ulong)D;
  threadgroup float part[8];
  float s = 0.0f;
  for (int i = (int)ltid.x; i < D; i += 256) { s += (float)xr[i]; }
  s = simd_sum(s);
  if (sl == 0) { part[sg] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = sl < 8 ? part[sl] : 0.0f;
  const float mean = simd_sum(t) / (float)D;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (int i = (int)ltid.x; i < D; i += 256) {
    const float d = (float)xr[i] - mean;
    q += d * d;
  }
  q = simd_sum(q);
  if (sl == 0) { part[sg] = q; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  t = sl < 8 ? part[sl] : 0.0f;
  const float inv = rsqrt(simd_sum(t) / (float)D + eps);
  for (int i = (int)ltid.x; i < D; i += 256) {
    float v = ((float)xr[i] - mean) * inv;
    if (mode == 1) {
      v = v * a[i] + b[i];
    } else if (mode == 2) {
      // LayerNorm32 rounds to the dtype before the modulation.
      v = float(elt(v)) * (1.0f + a[i]) + b[i];
    }
    if (silu) {
      v = float(elt(v));
      v = v / (1.0f + exp(-v));
    }
    orow[i] = elt(v);
  }
}

// ---- elementwise ---------------------------------------------------------

// x += gate * sub (gate f32 [D], or none: x += sub), rounded once.
//   0:x 1:gate 2:sub 3:D 4:n 5:gated   grid (n)
kernel void t2_residual(
    device elt*         x     [[buffer(0)]],
    const device float* gate  [[buffer(1)]],
    const device elt*   sub   [[buffer(2)]],
    constant int&       D     [[buffer(3)]],
    constant uint&      n     [[buffer(4)]],
    constant int&       gated [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  // The reference rounds the gated product, then adds.
  const float s = gated ? float(elt(gate[gid % (uint)D] * (float)sub[gid]))
                        : (float)sub[gid];
  x[gid] = elt((float)x[gid] + s);
}

// x += y, rounded once; y a row broadcast over x's rows when `bcast`
// (Pixal3D's proj_linear of the zero condition: its bias).
//   0:x 1:y 2:D 3:n 4:bcast   grid (n)
kernel void t2_add(
    device elt*       x     [[buffer(0)]],
    const device elt* y     [[buffer(1)]],
    constant int&     D     [[buffer(2)]],
    constant uint&    n     [[buffer(3)]],
    constant int&     bcast [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float b = (float)y[bcast ? gid % (uint)D : gid];
  x[gid] = elt((float)x[gid] + b);
}

// In place: 0 GELU (tanh), 1 SiLU.   0:x 1:n 2:which   grid (n)
kernel void t2_act(
    device elt*    x     [[buffer(0)]],
    constant uint& n     [[buffer(1)]],
    constant int&  which [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = (float)x[gid];
  float r;
  if (which == 0) {
    const float in = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    r = 0.5f * v * (1.0f + precise::tanh(in));
  } else {
    r = v / (1.0f + exp(-v));
  }
  x[gid] = elt(r);
}

// ---- f32 input and output layers -----------------------------------------

// out[n, co] = elt(b[co] + sum_k x[n, k] W[co, k]) in f32 (the reference's
// input layers run f32, then cast). K <= 64.
//   0:x f32 1:W f32 2:b f32 3:out 4:K 5:Co 6:N   grid (Co, N)
kernel void t2_linear_in(
    const device float* x   [[buffer(0)]],
    const device float* W   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device elt*         out [[buffer(3)]],
    constant int&       K   [[buffer(4)]],
    constant int&       Co  [[buffer(5)]],
    constant int&       N   [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int co = (int)gid.x, n = (int)gid.y;
  if (co >= Co || n >= N) { return; }
  const device float* xr = x + (ulong)n * (ulong)K;
  const device float* wr = W + (ulong)co * (ulong)K;
  float s = b[co];
  for (int k = 0; k < K; ++k) { s = fma(xr[k], wr[k], s); }
  out[(ulong)n * (ulong)Co + (ulong)co] = elt(s);
}

// out[n] = W layer_norm(x[n]) + b, in f32 (no affine, eps 1e-5: the flow
// models' and decoders' final F.layer_norm and output layer, both f32).
// A simdgroup a row; Co <= 32.
//   0:x 1:W f32 [Co, C] 2:b f32 3:out f32 4:C 5:Co 6:N
kernel void t2_ln_linear_out(
    const device elt*   x   [[buffer(0)]],
    const device float* W   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant int&       C   [[buffer(4)]],
    constant int&       Co  [[buffer(5)]],
    constant int&       N   [[buffer(6)]],
    uint gid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int n = (int)(gid / 32u);
  if (n >= N) { return; }
  const device elt* xr = x + (ulong)n * (ulong)C;
  float s = 0.0f;
  for (int i = (int)lane; i < C; i += 32) { s += (float)xr[i]; }
  const float mean = simd_sum(s) / (float)C;
  float q = 0.0f;
  for (int i = (int)lane; i < C; i += 32) {
    const float d = (float)xr[i] - mean;
    q += d * d;
  }
  const float inv = rsqrt(simd_sum(q) / (float)C + 1e-5f);
  for (int co = 0; co < Co; ++co) {
    const device float* wr = W + (ulong)co * (ulong)C;
    float a = 0.0f;
    for (int i = (int)lane; i < C; i += 32) {
      a = fma(((float)xr[i] - mean) * inv, wr[i], a);
    }
    a = simd_sum(a);
    if (lane == 0) { out[(ulong)n * (ulong)Co + (ulong)co] = a + b[co]; }
  }
}

// ---- the attention's q / k -----------------------------------------------

// MultiHeadRMSNorm: x / max(|x|, 1e-12) * gamma * sqrt(128), rounded to the
// dtype; then, where `rope`, each ADJACENT pair i of the head rotated by
// the token's angle -- axis i / 21 (x, y, z) of its voxel coordinate times
// freq[i % 21], the 64th pair unrotated (RotaryPositionEmbedder) -- in f32
// and rounded again (the reference rounds after each).
// Reads row `tok` at src + tok * ld_in + head * 128, writes dst likewise
// with ld_out (in place where they are one buffer).
//   0:src 1:dst 2:gamma f32 [H, 128] (an nn.Parameter the blocks' cast
//   leaves f32) 3:coords int [N, 3] 4:freq f32 [21]
//   5:ld_in 6:ld_out 7:rope   grid (32, N, H), threadgroup (32, 1, 1)
kernel void t2_qk_norm(
    const device elt*   src    [[buffer(0)]],
    device elt*         dst    [[buffer(1)]],
    const device float* gamma  [[buffer(2)]],
    const device int*   coords [[buffer(3)]],
    const device float* freq   [[buffer(4)]],
    constant int&       ld_in  [[buffer(5)]],
    constant int&       ld_out [[buffer(6)]],
    constant int&       rope   [[buffer(7)]],
    uint3 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
  const ulong tok = gid.y, hh = gid.z;
  const ulong bi = tok * (ulong)ld_in + hh * 128u + (ulong)lane * 4u;
  const ulong bo = tok * (ulong)ld_out + hh * 128u + (ulong)lane * 4u;
  float v[4];
  float ss = 0.0f;
  for (int i = 0; i < 4; ++i) {
    v[i] = (float)src[bi + (ulong)i];
    ss += v[i] * v[i];
  }
  ss = simd_sum(ss);
  const float inv = 1.0f / max(sqrt(ss), 1e-12f);
  const float sq = sqrt(128.0f);
  for (int i = 0; i < 4; ++i) {
    v[i] = float(elt(v[i] * inv * gamma[hh * 128u + (ulong)lane * 4u
                                        + (ulong)i] * sq));
  }
  if (rope) {
    for (int p = 0; p < 2; ++p) {
      const int pair = (int)lane * 2 + p;
      if (pair >= 63) { continue; }
      const int axis = pair / 21;
      const float ang = (float)coords[tok * 3u + (ulong)axis] *
                        freq[pair % 21];
      const float c = precise::cos(ang), s = precise::sin(ang);
      const float a = v[2 * p], b = v[2 * p + 1];
      v[2 * p] = a * c - b * s;
      v[2 * p + 1] = a * s + b * c;
    }
  }
  for (int i = 0; i < 4; ++i) { dst[bo + (ulong)i] = elt(v[i]); }
}

// Rows of `src` (ld_in wide, from column c0) copied into a packed [N, C]
// `dst`: the self-attention's v out of the fused q|k|v.
//   0:src 1:dst 2:ld_in 3:c0 4:C 5:N   grid (C, N)
kernel void t2_copy_cols(
    const device elt* src   [[buffer(0)]],
    device elt*       dst   [[buffer(1)]],
    constant int&     ld_in [[buffer(2)]],
    constant int&     c0    [[buffer(3)]],
    constant int&     C     [[buffer(4)]],
    constant int&     N     [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  if ((int)gid.x >= C || (int)gid.y >= N) { return; }
  dst[(ulong)gid.y * (ulong)C + gid.x] =
      src[(ulong)gid.y * (ulong)ld_in + (ulong)c0 + gid.x];
}

// ---- the DINOv3 encoder (an f32 residual stream) -------------------------

// LayerNorm (affine f32, or none where `affine` is 0) of an f32 row into
// the element type.   0:x f32 1:w 2:b 3:out 4:D 5:eps 6:affine
kernel void t2_ln32(
    const device float* x      [[buffer(0)]],
    const device float* w      [[buffer(1)]],
    const device float* b      [[buffer(2)]],
    device elt*         out    [[buffer(3)]],
    constant int&       D      [[buffer(4)]],
    constant float&     eps    [[buffer(5)]],
    constant int&       affine [[buffer(6)]],
    uint3 tid  [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]],
    uint  sl   [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  const device float* xr = x + (ulong)tid.y * (ulong)D;
  device elt* orow = out + (ulong)tid.y * (ulong)D;
  threadgroup float part[8];
  float s = 0.0f;
  for (int i = (int)ltid.x; i < D; i += 256) { s += xr[i]; }
  s = simd_sum(s);
  if (sl == 0) { part[sg] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = sl < 8 ? part[sl] : 0.0f;
  const float mean = simd_sum(t) / (float)D;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (int i = (int)ltid.x; i < D; i += 256) {
    const float d = xr[i] - mean;
    q += d * d;
  }
  q = simd_sum(q);
  if (sl == 0) { part[sg] = q; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  t = sl < 8 ? part[sl] : 0.0f;
  const float inv = rsqrt(simd_sum(t) / (float)D + eps);
  for (int i = (int)ltid.x; i < D; i += 256) {
    float v = (xr[i] - mean) * inv;
    if (affine) { v = v * w[i] + b[i]; }
    orow[i] = elt(v);
  }
}

// x[n, c] += lambda[c] * sub[n, c], x f32 (a layer-scaled residual).
//   0:x 1:lambda 2:sub 3:D 4:n   grid (n)
kernel void t2_res32(
    device float*       x      [[buffer(0)]],
    const device float* lambda [[buffer(1)]],
    const device elt*   sub    [[buffer(2)]],
    constant int&       D      [[buffer(3)]],
    constant uint&      n      [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[gid] += lambda[gid % (uint)D] * (float)sub[gid];
}

// DINOv3's rotary embedding on the PATCH tokens of q and k (in a fused
// [T, 3 D] q|k|v, heads of 64): rotate_half pairs (i, i + 32) by the
// patch's angle i (tab f32 [P, 32]: 16 row frequencies, then 16 column),
// the first `prefix` tokens (cls, registers) untouched.
//   0:qkv 1:tab 2:D 3:prefix   grid (32, P, 2 H)
kernel void t2_dino_rope(
    device elt*         qkv    [[buffer(0)]],
    const device float* tab    [[buffer(1)]],
    constant int&       D      [[buffer(2)]],
    constant int&       prefix [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int i = (int)gid.x, p = (int)gid.y;
  const int H = D / 64;
  const int which = (int)gid.z / H, h = (int)gid.z % H;   // 0 q, 1 k
  const ulong base = (ulong)(p + prefix) * (ulong)(3 * D) +
                     (ulong)(which * D + h * 64);
  const float a = (float)qkv[base + (ulong)i];
  const float b = (float)qkv[base + (ulong)i + 32u];
  const float ang = tab[(ulong)p * 32u + (ulong)i];
  const float c = precise::cos(ang), s = precise::sin(ang);
  qkv[base + (ulong)i] = elt(a * c - b * s);
  qkv[base + (ulong)i + 32u] = elt(b * c + a * s);
}

// A gated MLP's middle (DINOv3's ViT-H+ "use_gated_mlp"): h = silu(g) * u
// over a fused [N, 2 F] GEMM output, g in columns [0, F), u in [F, 2 F).
// In f32, rounded once.   0:in 1:out 2:F 3:n (= N F)   grid (n)
kernel void t2_swiglu(
    const device elt* in  [[buffer(0)]],
    device elt*       out [[buffer(1)]],
    constant int&     F   [[buffer(2)]],
    constant uint&    n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const ulong r = gid / (uint)F, j = gid % (uint)F;
  const float g = (float)in[r * (ulong)(2 * F) + j];
  const float u = (float)in[r * (ulong)(2 * F) + (ulong)F + j];
  out[gid] = elt(g / (1.0f + exp(-g)) * u);
}
