// sapiens.metal -- Sapiens pose's own small ops (generative-models/
// sapiens/): the crop's patch rows, the token stream around a ViT block
// (its f32 residual, the LayerNorm, the residual add, the exact GELU), the
// heatmap head's InstanceNorm + SiLU, and the heatmaps out of the head's
// parity layout with the flip test's average. The GEMMs, the convolutions
// and the attention are shared kernels.
//
// Element (storage) type: half by default; -DVPIPE_ELT=bfloat for the bf16
// library. Math is f32 throughout; the residual stream is f32, every other
// activation the element type.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// ---- the crop -------------------------------------------------------------

// Crops, planar u8 [3, h, w] each, as the patch embedding's rows [T, 768]
// a picture, each 16 x 16 patch's pixels in (c, ky, kx) order -- the
// Conv2d(3, D, 16, 16, padding=2) weight's own, so the patch embedding is
// one GEMM. The picture is normalized as mmpose's data preprocessor does
// it, (x - mean) / std in 0..255 units, then ZERO-padded by 2 on every side
// (the conv's padding: patch (py, px) reads rows py * 16 - 2 + ky). Picture
// b is crop b / 2 mirrored when b is odd and `pairs` is set (the flip
// test), else crop b.
//   0:src 1:rows 2:h 3:w 4:gw 5:T 6:pairs   grid (768, T, images)
constant float kSpMean[3] = {123.675f, 116.28f, 103.53f};
constant float kSpStd[3]  = {58.395f, 57.12f, 57.375f};

kernel void sp_patch_rows(
    const device uchar* src   [[buffer(0)]],
    device elt*         rows  [[buffer(1)]],
    constant int&       h     [[buffer(2)]],
    constant int&       w     [[buffer(3)]],
    constant int&       gw    [[buffer(4)]],
    constant int&       T     [[buffer(5)]],
    constant int&       pairs [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int col = (int)gid.x, t = (int)gid.y, b = (int)gid.z;
  if (col >= 768 || t >= T) { return; }
  const int c = col >> 8, ky = (col >> 4) & 15, kx = col & 15;
  const int py = t / gw, px = t - py * gw;
  const int y = py * 16 + ky - 2, x = px * 16 + kx - 2;
  float v = 0.0f;
  if (y >= 0 && y < h && x >= 0 && x < w) {
    const int crop = pairs != 0 ? b >> 1 : b;
    const int xs = (pairs != 0 && (b & 1) != 0) ? w - 1 - x : x;
    const ulong plane = (ulong)h * (ulong)w;
    const float u = float(src[(ulong)crop * 3ul * plane + (ulong)c * plane +
                              (ulong)y * (ulong)w + (ulong)xs]);
    v = (u - kSpMean[c]) / kSpStd[c];
  }
  rows[((ulong)b * (ulong)T + (ulong)t) * 768ul + (ulong)col] = elt(v);
}

// ---- the token stream -----------------------------------------------------

// The stream [images, T, D] f32: the patch embedding's output (bias in) +
// the position embedding, in f32 (the reference adds an f32 parameter).
//   0:pe 1:pos f32[T, D] 2:x 3:D 4:T 5:images   grid (D, T, images)
kernel void sp_embed(
    const device elt*   pe  [[buffer(0)]],
    const device float* pos [[buffer(1)]],
    device float*       x   [[buffer(2)]],
    constant int&       D   [[buffer(3)]],
    constant int&       T   [[buffer(4)]],
    constant int&       B   [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, t = (int)gid.y, b = (int)gid.z;
  if (c >= D || t >= T || b >= B) { return; }
  const ulong i = ((ulong)b * (ulong)T + (ulong)t) * (ulong)D + (ulong)c;
  x[i] = float(pe[i]) + pos[(ulong)t * (ulong)D + (ulong)c];
}

// LayerNorm of f32 rows into the element type: (x - mean) / sqrt(var +
// eps) * w + b, the statistics two-pass in f32.
//   0:x 1:w f32[D] 2:b f32[D] 3:out 4:D 5:eps
//   threadgroups (1, rows), threadgroup (256)
kernel void sp_ln(
    const device float* x   [[buffer(0)]],
    const device float* w   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device elt*         out [[buffer(3)]],
    constant int&       D   [[buffer(4)]],
    constant float&     eps [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  sid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const device float* row = x + (ulong)tg.y * (ulong)D;
  float s = 0.0f;
  for (int c = (int)lid; c < D; c += 256) { s += row[c]; }
  s = simd_sum(s);
  if (lane == 0) { part[sid] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) { tot += part[i]; }
  const float mean = tot / (float)D;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (int c = (int)lid; c < D; c += 256) {
    const float d = row[c] - mean;
    q += d * d;
  }
  q = simd_sum(q);
  if (lane == 0) { part[sid] = q; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (int i = 0; i < 8; ++i) { var += part[i]; }
  const float rstd = rsqrt(var / (float)D + eps);
  device elt* o = out + (ulong)tg.y * (ulong)D;
  for (int c = (int)lid; c < D; c += 256) {
    o[c] = elt((row[c] - mean) * rstd * w[c] + b[c]);
  }
}

// THE RESIDUAL: x += y over [rows, D] (x f32, the sum in f32).
//   0:x 1:y 2:n   grid (n)
kernel void sp_add(
    device float*     x [[buffer(0)]],
    const device elt* y [[buffer(1)]],
    constant uint&    n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[gid] = x[gid] + float(y[gid]);
}

// The exact GELU, x Phi(x), over `n` elements in place (erf by Abramowitz
// and Stegun 7.1.26, |error| < 1.5e-7).
inline float sp_erf_(float x)
{
  const float p = 0.3275911f;
  const float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f,
              a4 = -1.453152027f, a5 = 1.061405429f;
  const float s = x < 0.0f ? -1.0f : 1.0f;
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + p * ax);
  const float y =
      1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t *
                 exp(-ax * ax);
  return s * y;
}

kernel void sp_gelu(
    device elt*    x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = float(x[gid]);
  x[gid] = elt(0.5f * v * (1.0f + sp_erf_(v * 0.7071067811865476f)));
}

// ---- the head's InstanceNorm + SiLU --------------------------------------
//
// Over a map [images, N, C] (a pixel a row; the order of the pixels within
// a picture does not matter, so the head's parity layout is read as is):
// per (picture, channel) the mean, then the biased variance about it, each
// summed in a FIXED order -- rows in chunks of 256, a chunk's partial in a
// threadgroup, the chunks in order -- then y = silu((x - mean) / sqrt(var
// + 1e-5)) in place (torch's InstanceNorm2d, non-affine).
//
// The partials: pass 0 sums x, pass 1 sums (x - mean)^2.
//   0:x 1:part f32[images, chunks, C] 2:stats f32[images, C, 2] 3:N 4:C
//   5:pass   threadgroups (C / 64, chunks, images), threadgroup (64, 4)
kernel void sp_in_partial(
    const device elt*   x     [[buffer(0)]],
    device float*       part  [[buffer(1)]],
    const device float* stats [[buffer(2)]],
    constant int&       N     [[buffer(3)]],
    constant int&       C     [[buffer(4)]],
    constant int&       pass  [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
  threadgroup float acc[4][64];
  const int c = (int)tg.x * 64 + (int)lid.x;
  const int chunk = (int)tg.y, b = (int)tg.z;
  const int chunks = (N + 255) / 256;
  float s = 0.0f;
  if (c < C) {
    const float mean = pass != 0 ? stats[((ulong)b * C + c) * 2ul] : 0.0f;
    const device elt* base = x + (ulong)b * (ulong)N * (ulong)C;
    const int r1 = min(N, (chunk + 1) * 256);
    for (int r = chunk * 256 + (int)lid.y; r < r1; r += 4) {
      const float v = float(base[(ulong)r * (ulong)C + (ulong)c]);
      if (pass != 0) {
        const float d = v - mean;
        s += d * d;
      } else {
        s += v;
      }
    }
  }
  acc[lid.y][lid.x] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid.y == 0 && c < C) {
    const float t = ((acc[0][lid.x] + acc[1][lid.x]) + acc[2][lid.x]) +
                    acc[3][lid.x];
    part[((ulong)b * (ulong)chunks + (ulong)chunk) * (ulong)C + (ulong)c] =
        t;
  }
}

// The chunks' partials summed in order: pass 0 the mean into stats[.., 0],
// pass 1 1 / sqrt(var + eps) into stats[.., 1].
//   0:part 1:stats 2:N 3:C 4:pass   grid (C, images)
kernel void sp_in_reduce(
    const device float* part  [[buffer(0)]],
    device float*       stats [[buffer(1)]],
    constant int&       N     [[buffer(2)]],
    constant int&       C     [[buffer(3)]],
    constant int&       pass  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, b = (int)gid.y;
  if (c >= C) { return; }
  const int chunks = (N + 255) / 256;
  float s = 0.0f;
  for (int k = 0; k < chunks; ++k) {
    s += part[((ulong)b * (ulong)chunks + (ulong)k) * (ulong)C + (ulong)c];
  }
  const ulong o = ((ulong)b * (ulong)C + (ulong)c) * 2ul;
  if (pass == 0) {
    stats[o] = s / (float)N;
  } else {
    stats[o + 1] = 1.0f / sqrt(s / (float)N + 1e-5f);
  }
}

//   0:x 1:stats 2:N 3:C 4:n (images * N * C)   grid (n)
kernel void sp_in_apply(
    device elt*         x     [[buffer(0)]],
    const device float* stats [[buffer(1)]],
    constant int&       N     [[buffer(2)]],
    constant int&       C     [[buffer(3)]],
    constant uint&      n     [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const uint c = gid % (uint)C;
  const uint b = gid / ((uint)N * (uint)C);
  const ulong o = ((ulong)b * (ulong)C + (ulong)c) * 2ul;
  const float v = (float(x[gid]) - stats[o]) * stats[o + 1];
  x[gid] = elt(v / (1.0f + exp(-v)));
}

// ---- the heatmaps ---------------------------------------------------------
//
// The final conv's output [images, N, K] lies in the head's PARITY layout:
// row (sy * W2 + sx) * 4 + dy * 2 + dx of a picture is pixel (2 sy + dy,
// 2 sx + dx) of the [2 H2, 2 W2] map (H2 x W2 the second deconv's input
// grid, itself the first deconv's parity map: the four-way sub index
// spans the LAST doubling only). This reads it as planar f32 heatmaps
// [crops, K, H, W]: with the flip test (pairs) crop p averages picture 2p
// with picture 2p + 1's keypoint flip[k] mirrored, (a + b) * 0.5 in f32,
// as the reference averages; without, crop p is picture p.
//   0:y 1:flip int[K] 2:out 3:K 4:H 5:W 6:pairs 7:hw (H * W)
//   grid (W, H, crops * K)
inline float sp_parity_at_(const device elt* y, int b, int k, int K, int py,
                           int px, int H, int W)
{
  const int W2 = W / 2;
  const int sy = py >> 1, dy = py & 1, sx = px >> 1, dx = px & 1;
  const ulong row = (ulong)b * (ulong)(H * W) +
                    (ulong)((sy * W2 + sx) * 4 + dy * 2 + dx);
  return float(y[row * (ulong)K + (ulong)k]);
}

kernel void sp_heatmaps(
    const device elt*  y     [[buffer(0)]],
    const device int*  flip  [[buffer(1)]],
    device float*      out   [[buffer(2)]],
    constant int&      K     [[buffer(3)]],
    constant int&      H     [[buffer(4)]],
    constant int&      W     [[buffer(5)]],
    constant int&      pairs [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int px = (int)gid.x, py = (int)gid.y;
  const int p = (int)gid.z / K, k = (int)gid.z - p * K;
  if (px >= W || py >= H) { return; }
  float v;
  if (pairs != 0) {
    const float a = sp_parity_at_(y, 2 * p, k, K, py, px, H, W);
    const float m = sp_parity_at_(y, 2 * p + 1, flip[k], K, py, W - 1 - px,
                                  H, W);
    v = (a + m) * 0.5f;
  } else {
    v = sp_parity_at_(y, p, k, K, py, px, H, W);
  }
  out[(((ulong)p * (ulong)K + (ulong)k) * (ulong)H + (ulong)py) * (ulong)W +
      (ulong)px] = v;
}

// A parity-layout map [N, C] of picture `b` (above) as planar f32 [C, H, W]
// (a test seam: the reference's layout).
//   0:y 1:out 2:C 3:H 4:W 5:b   grid (W, H, C)
kernel void sp_unshuffle(
    const device elt* y   [[buffer(0)]],
    device float*     out [[buffer(1)]],
    constant int&     C   [[buffer(2)]],
    constant int&     H   [[buffer(3)]],
    constant int&     W   [[buffer(4)]],
    constant int&     b   [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int px = (int)gid.x, py = (int)gid.y, c = (int)gid.z;
  if (px >= W || py >= H || c >= C) { return; }
  out[((ulong)c * (ulong)H + (ulong)py) * (ulong)W + (ulong)px] =
      sp_parity_at_(y, b, c, C, py, px, H, W);
}
