// personvit.metal -- PersonViT's own small ops (generative-models/
// personvit/): the crops' patch rows, the token stream around a ViT block
// (its f32 residual with the cls token and the position embedding, the
// LayerNorm, the residual add, the exact GELU) and the feature out of the
// final norm. The GEMMs and the attention are shared kernels.
//
// Element (storage) type: half. Math is f32 throughout; the residual
// stream is f32, every other activation the element type, the feature
// f32.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// ---- the crop -------------------------------------------------------------

// Crops, planar u8 [3, 256, 128] each, as the patch embedding's rows
// [128, 768] a picture, each 16 x 16 patch's pixels in (c, ky, kx) order --
// the Conv2d(3, D, 16, 16) weight's own, so the patch embedding is one
// GEMM. The picture is normalized as the release's test transform does it:
// ToTensor (u / 255) then Normalize(0.5, 0.5). Picture b is crop b / 2
// mirrored when b is odd and `pairs` is set (the flip test), else crop b.
//   0:src 1:rows 2:pairs   grid (768, 128, images)
kernel void pv_patch_rows(
    const device uchar* src   [[buffer(0)]],
    device elt*         rows  [[buffer(1)]],
    constant int&       pairs [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int col = (int)gid.x, t = (int)gid.y, b = (int)gid.z;
  if (col >= 768 || t >= 128) { return; }
  const int c = col >> 8, ky = (col >> 4) & 15, kx = col & 15;
  const int py = t >> 3, px = t & 7;
  const int y = py * 16 + ky, x = px * 16 + kx;
  const int crop = pairs != 0 ? b >> 1 : b;
  const int xs = (pairs != 0 && (b & 1) != 0) ? 127 - x : x;
  const ulong plane = 256ul * 128ul;
  const float u = float(src[(ulong)crop * 3ul * plane + (ulong)c * plane +
                            (ulong)y * 128ul + (ulong)xs]);
  const float v = (u / 255.0f - 0.5f) / 0.5f;
  rows[((ulong)b * 128ul + (ulong)t) * 768ul + (ulong)col] = elt(v);
}

// ---- the token stream -----------------------------------------------------

// The stream [images, 129, D] f32: row 0 the cls token, rows 1.. the patch
// embedding's output (bias in), each plus its position embedding, in f32.
//   0:pe [images, 128, D] 1:cls f32[D] 2:pos f32[129, D] 3:x 4:D 5:images
//   grid (D, 129, images)
kernel void pv_embed(
    const device elt*   pe  [[buffer(0)]],
    const device float* cls [[buffer(1)]],
    const device float* pos [[buffer(2)]],
    device float*       x   [[buffer(3)]],
    constant int&       D   [[buffer(4)]],
    constant int&       B   [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, t = (int)gid.y, b = (int)gid.z;
  if (c >= D || t >= 129 || b >= B) { return; }
  const float v = t == 0
      ? cls[c]
      : float(pe[((ulong)b * 128ul + (ulong)(t - 1)) * (ulong)D +
                 (ulong)c]);
  x[((ulong)b * 129ul + (ulong)t) * (ulong)D + (ulong)c] =
      v + pos[(ulong)t * (ulong)D + (ulong)c];
}

// LayerNorm of an f32 row: the mean, then the variance about it, two-pass
// in f32 over a threadgroup of 256; returns (mean, rstd).
inline float2 pv_stats_(const device float* row, int D, float eps,
                        uint lid, uint sid, uint lane,
                        threadgroup float* part)
{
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
  return float2(mean, rsqrt(var / (float)D + eps));
}

// LayerNorm of f32 rows into the element type.
//   0:x 1:w f32[D] 2:b f32[D] 3:out 4:D 5:eps
//   threadgroups (1, rows), threadgroup (256)
kernel void pv_ln(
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
  const float2 ms = pv_stats_(row, D, eps, lid, sid, lane, part);
  device elt* o = out + (ulong)tg.y * (ulong)D;
  for (int c = (int)lid; c < D; c += 256) {
    o[c] = elt((row[c] - ms.x) * ms.y * w[c] + b[c]);
  }
}

// THE FEATURE: the final LayerNorm of each image's cls row (row 0 of its
// 129) into f32 [images, D]; under the flip test (`pairs`) image pairs
// (crop, mirror) averaged into [crops, D].
//   0:x 1:w 2:b 3:out f32 4:D 5:eps 6:pairs
//   threadgroups (1, crops), threadgroup (256)
kernel void pv_feature(
    const device float* x     [[buffer(0)]],
    const device float* w     [[buffer(1)]],
    const device float* b     [[buffer(2)]],
    device float*       out   [[buffer(3)]],
    constant int&       D     [[buffer(4)]],
    constant float&     eps   [[buffer(5)]],
    constant int&       pairs [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  sid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const int n = pairs != 0 ? 2 : 1;
  const ulong img0 = (ulong)tg.y * (ulong)n;
  device float* o = out + (ulong)tg.y * (ulong)D;
  for (int k = 0; k < n; ++k) {
    const device float* row = x + (img0 + (ulong)k) * 129ul * (ulong)D;
    const float2 ms = pv_stats_(row, D, eps, lid, sid, lane, part);
    for (int c = (int)lid; c < D; c += 256) {
      const float v = (row[c] - ms.x) * ms.y * w[c] + b[c];
      if (n == 1) {
        o[c] = v;
      } else if (k == 0) {
        o[c] = 0.5f * v;
      } else {
        o[c] = o[c] + 0.5f * v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  }
}

// THE RESIDUAL: x += y over [rows, D] (x f32, the sum in f32).
//   0:x 1:y 2:n   grid (n)
kernel void pv_add(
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
inline float pv_erf_(float x)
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

kernel void pv_gelu(
    device elt*    x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = float(x[gid]);
  x[gid] = elt(0.5f * v * (1.0f + pv_erf_(v * 0.7071067811865476f)));
}
