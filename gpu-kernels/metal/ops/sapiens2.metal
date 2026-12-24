// sapiens2.metal -- Sapiens 2's own small ops (generative-models/
// sapiens2/): the crop's patch rows, the token stream around a block (its
// f32 residual, the RMSNorms, the per-head q / k norm with the 2-D RoPE
// the release computes in bf16, the attention's LayerScale, the SwiGLU),
// the normal head's picture in (resized and padded as the release does)
// and its normals out. The GEMMs, the convolutions, the attention and the
// heads' InstanceNorm / heatmaps (sapiens.metal) are shared kernels.
//
// Element (storage) type: half by default; -DVPIPE_ELT=bfloat for the bf16
// library. Math is f32; the residual stream is f32, every other
// activation the element type.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

constant float kS2Mean[3] = {123.675f, 116.28f, 103.53f};
constant float kS2Std[3]  = {58.395f, 57.12f, 57.375f};

// ---- the crop -------------------------------------------------------------

// Crops, planar u8 [3, h, w] each, as the patch embedding's rows [T, 768]
// a picture, each 16 x 16 patch's pixels in (c, ky, kx) order -- the
// Conv2d(3, D, 16, 16) weight's own (no padding: patch (py, px) reads rows
// py * 16 + ky), normalized (x - mean) / std in 0..255 units. Picture b is
// crop b / 2 mirrored when b is odd and `pairs` is set (the flip test),
// else crop b.
//   0:src 1:rows 2:h 3:w 4:gw 5:T 6:pairs   grid (768, T, images)
kernel void s2_patch_rows(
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
  const int y = py * 16 + ky, x = px * 16 + kx;
  const int crop = pairs != 0 ? b >> 1 : b;
  const int xs = (pairs != 0 && (b & 1) != 0) ? w - 1 - x : x;
  const ulong plane = (ulong)h * (ulong)w;
  const float u = float(src[(ulong)crop * 3ul * plane + (ulong)c * plane +
                            (ulong)y * (ulong)w + (ulong)xs]);
  rows[((ulong)b * (ulong)T + (ulong)t) * 768ul + (ulong)col] =
      elt((u - kS2Mean[c]) / kS2Std[c]);
}

// ---- the token stream -----------------------------------------------------

// The stream [images, P + T, D] f32: P prefix tokens (the cls token, then
// the storage tokens: f32 [P, D]) ahead of the patch embedding's output
// (bias in).
//   0:pe [images, T, D] 1:prefix f32[P, D] 2:x 3:D 4:T 5:P
//   grid (D, P + T, images)
kernel void s2_embed(
    const device elt*   pe     [[buffer(0)]],
    const device float* prefix [[buffer(1)]],
    device float*       x      [[buffer(2)]],
    constant int&       D      [[buffer(3)]],
    constant int&       T      [[buffer(4)]],
    constant int&       P      [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, t = (int)gid.y, b = (int)gid.z;
  if (c >= D || t >= P + T) { return; }
  const ulong o = ((ulong)b * (ulong)(P + T) + (ulong)t) * (ulong)D +
                  (ulong)c;
  x[o] = t < P ? prefix[(ulong)t * (ulong)D + (ulong)c]
               : float(pe[((ulong)b * (ulong)T + (ulong)(t - P)) *
                              (ulong)D + (ulong)c]);
}

// RMSNorm of f32 rows into the element type: x / sqrt(mean(x^2) + eps) w
// (torch's nn.RMSNorm in f32).
//   0:x 1:w f32[D] 2:out 3:D 4:eps   threadgroups (1, rows), (256)
kernel void s2_rms(
    const device float* x   [[buffer(0)]],
    const device float* w   [[buffer(1)]],
    device elt*         out [[buffer(2)]],
    constant int&       D   [[buffer(3)]],
    constant float&     eps [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sid  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const device float* row = x + (ulong)tg.y * (ulong)D;
  float s = 0.0f;
  for (int c = (int)lid; c < D; c += 256) { s += row[c] * row[c]; }
  s = simd_sum(s);
  if (lane == 0) { part[sid] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) { tot += part[i]; }
  const float r = rsqrt(tot / (float)D + eps);
  device elt* o = out + (ulong)tg.y * (ulong)D;
  for (int c = (int)lid; c < D; c += 256) { o[c] = elt(row[c] * r * w[c]); }
}

// bf16 round-to-nearest-even of an f32, as an f32 (torch's bf16 tensors
// hold each op's result rounded so).
inline float s2_bf16(float v)
{
  uint u = as_type<uint>(v);
  if ((u & 0x7f800000u) == 0x7f800000u) { return v; }   // inf / nan
  u += 0x7fffu + ((u >> 16) & 1u);
  return as_type<float>(u & 0xffff0000u);
}

// THE PER-HEAD q / k NORM AND THE ROPE, in place on q|k|v [rows, (Hq +
// 2 Hkv) hp] (each head at a stride of hp >= hd, its padding lanes zero):
// each q and k head of a token RMS-normed over its hd lanes (eps 1e-6, its
// weight f32 [hd]), then -- as the release does it -- rounded to bf16 and,
// for a patch token (t >= P), rotated in bf16: out = x cos + rot(x) sin,
// rot(x) = [-x2, x1] over the head's halves, each product and the sum
// rounded to bf16; a prefix token only rounded. The table f32 [T, hd]
// holds the bf16 cos then sin.
//   0:qkv 1:qw f32[hd] 2:kw f32[hd] 3:cos 4:sin 5:Hq 6:Hkv 7:hp 8:hd
//   9:Tok (P + T) 10:P
//   threadgroups (1, Hq + Hkv, rows), threadgroup (32): a simdgroup a head
kernel void s2_qk_norm_rope(
    device elt*         qkv [[buffer(0)]],
    const device float* qw  [[buffer(1)]],
    const device float* kw  [[buffer(2)]],
    const device float* cs  [[buffer(3)]],
    const device float* sn  [[buffer(4)]],
    constant int&       Hq  [[buffer(5)]],
    constant int&       Hkv [[buffer(6)]],
    constant int&       hp  [[buffer(7)]],
    constant int&       hd  [[buffer(8)]],
    constant int&       Tok [[buffer(9)]],
    constant int&       P   [[buffer(10)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
  const int head = (int)tg.y, row = (int)tg.z;
  const int t = row % Tok;
  const ulong rs = (ulong)(Hq + 2 * Hkv) * (ulong)hp;
  device elt* x = qkv + (ulong)row * rs + (ulong)head * (ulong)hp;
  const device float* w = head < Hq ? qw : kw;
  float v[4];
  float ss = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const int j = (int)lane + 32 * i;
    v[i] = j < hd ? float(x[j]) : 0.0f;
    ss += v[i] * v[i];
  }
  ss = simd_sum(ss);
  const float r = rsqrt(ss / (float)hd + 1e-6f);
  for (int i = 0; i < 4; ++i) {
    const int j = (int)lane + 32 * i;
    v[i] = j < hd ? s2_bf16(v[i] * r * w[j]) : 0.0f;
  }
  if (t < P) {
    for (int i = 0; i < 4; ++i) {
      const int j = (int)lane + 32 * i;
      if (j < hd) { x[j] = elt(v[i]); }
    }
    return;
  }
  // The rotation reads lane j's partner j +- hd / 2: through threadgroup
  // memory (hd <= 128).
  threadgroup float buf[128];
  for (int i = 0; i < 4; ++i) {
    const int j = (int)lane + 32 * i;
    if (j < hd) { buf[j] = v[i]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int half_ = hd / 2;
  const device float* c = cs + (ulong)(t - P) * (ulong)hd;
  const device float* s = sn + (ulong)(t - P) * (ulong)hd;
  for (int i = 0; i < 4; ++i) {
    const int j = (int)lane + 32 * i;
    if (j >= hd) { continue; }
    const float rot = j < half_ ? -buf[j + half_] : buf[j - half_];
    const float a = s2_bf16(v[i] * c[j]);
    const float b = s2_bf16(rot * s[j]);
    x[j] = elt(s2_bf16(a + b));
  }
}

// THE RESIDUAL: x += g y over [rows, D] (x f32; g f32 [D], the
// LayerScale, or null for none: the sum in f32).
//   0:x 1:y 2:g 3:n 4:D 5:has_g   grid (n)
kernel void s2_add(
    device float*       x     [[buffer(0)]],
    const device elt*   y     [[buffer(1)]],
    const device float* g     [[buffer(2)]],
    constant uint&      n     [[buffer(3)]],
    constant uint&      D     [[buffer(4)]],
    constant int&       has_g [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = float(y[gid]);
  x[gid] = x[gid] + (has_g != 0 ? v * g[gid % D] : v);
}

// THE SwiGLU: out[r, j] = silu(a[r, j]) * a[r, F + j] over a [rows, 2 F].
//   0:a 1:out 2:F 3:n (rows * F)   grid (n)
kernel void s2_swiglu(
    const device elt* a   [[buffer(0)]],
    device elt*       out [[buffer(1)]],
    constant uint&    F   [[buffer(2)]],
    constant uint&    n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const uint r = gid / F, j = gid - r * F;
  const ulong base = (ulong)r * 2ul * (ulong)F;
  const float u = float(a[base + j]), v = float(a[base + F + j]);
  out[gid] = elt(u / (1.0f + exp(-u)) * v);
}

// ---- the normal head's picture --------------------------------------------

// The picture, planar u8 [3, h, w] (rows `row` bytes apart), resized to
// rw x rh as cv2.resize(INTER_LINEAR) maps it (half-pixel centres, a
// coordinate before the first pixel or past the last clamped onto it) and
// laid at (left, top) of a zeroed oh x ow canvas, planar u8 -- the
// release's NormalResizePadImage. Rounded to the nearest byte.
//   0:src 1:dst 2:h 3:w 4:row 5:rh 6:rw 7:top 8:left 9:oh 10:ow
//   11:sx (w / rw) 12:sy (h / rh)   grid (ow, oh, 3)
kernel void s2_resize_pad(
    const device uchar* src  [[buffer(0)]],
    device uchar*       dst  [[buffer(1)]],
    constant int&       h    [[buffer(2)]],
    constant int&       w    [[buffer(3)]],
    constant int&       row  [[buffer(4)]],
    constant int&       rh   [[buffer(5)]],
    constant int&       rw   [[buffer(6)]],
    constant int&       top  [[buffer(7)]],
    constant int&       left [[buffer(8)]],
    constant int&       oh   [[buffer(9)]],
    constant int&       ow   [[buffer(10)]],
    constant float&     sx   [[buffer(11)]],
    constant float&     sy   [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int ox = (int)gid.x, oy = (int)gid.y, c = (int)gid.z;
  if (ox >= ow || oy >= oh) { return; }
  const ulong o = ((ulong)c * (ulong)oh + (ulong)oy) * (ulong)ow + (ulong)ox;
  const int dx = ox - left, dy = oy - top;
  if (dx < 0 || dy < 0 || dx >= rw || dy >= rh) {
    dst[o] = 0;
    return;
  }
  float fx = ((float)dx + 0.5f) * sx - 0.5f;
  float fy = ((float)dy + 0.5f) * sy - 0.5f;
  int x0 = (int)floor(fx), y0 = (int)floor(fy);
  fx -= (float)x0;
  fy -= (float)y0;
  if (x0 < 0) { x0 = 0; fx = 0.0f; }
  if (y0 < 0) { y0 = 0; fy = 0.0f; }
  if (x0 >= w - 1) { x0 = w - 1; fx = 0.0f; }
  if (y0 >= h - 1) { y0 = h - 1; fy = 0.0f; }
  const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
  const device uchar* p = src + (ulong)c * (ulong)h * (ulong)row;
  const float a = float(p[(ulong)y0 * row + x0]) * (1.0f - fx) +
                  float(p[(ulong)y0 * row + x1]) * fx;
  const float b = float(p[(ulong)y1 * row + x0]) * (1.0f - fx) +
                  float(p[(ulong)y1 * row + x1]) * fx;
  dst[o] = (uchar)clamp(rint(a * (1.0f - fy) + b * fy), 0.0f, 255.0f);
}

// ---- the normals ------------------------------------------------------------

// The head's last 1x1 conv (`C` channels to 3, f32 weight [3, C] and bias
// [3]) over a raster map [N, C], each pixel's vector made unit length (its
// norm clamped to 1e-8, as the release's demo divides), planar f32 [3, N].
//   0:x 1:w 2:b 3:out 4:N 5:C   grid (N)
kernel void s2_normal_out(
    const device elt*   x   [[buffer(0)]],
    const device float* w   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant int&       C   [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= N) { return; }
  const device elt* p = x + (ulong)gid * (ulong)C;
  float v0 = b[0], v1 = b[1], v2 = b[2];
  for (int c = 0; c < C; ++c) {
    const float u = float(p[c]);
    v0 += w[c] * u;
    v1 += w[C + c] * u;
    v2 += w[2 * C + c] * u;
  }
  const float r = 1.0f / max(sqrt(v0 * v0 + v1 * v1 + v2 * v2), 1e-8f);
  out[gid] = v0 * r;
  out[(ulong)N + gid] = v1 * r;
  out[2ul * (ulong)N + gid] = v2 * r;
}

// The normals [3, ih, iw] cut to the picture's rectangle (top, left, ch x
// cw: the canvas less its padding) and resized to the picture's h x w as
// torch's F.interpolate(bilinear, align_corners=False) does: planar f32
// [3, h, w], and -- where `color` is bound (has_color) -- the colour
// picture u8 [3, h, w] the release's demo writes, (n + 1) / 2 * 255
// truncated (x red, y green, z blue).
//   0:n 1:out 2:color 3:ih 4:iw 5:top 6:left 7:ch 8:cw 9:h 10:w
//   11:has_color   grid (w, h)
kernel void s2_normal_resize(
    const device float* n         [[buffer(0)]],
    device float*       out       [[buffer(1)]],
    device uchar*       color     [[buffer(2)]],
    constant int&       ih        [[buffer(3)]],
    constant int&       iw        [[buffer(4)]],
    constant int&       top       [[buffer(5)]],
    constant int&       left      [[buffer(6)]],
    constant int&       ch        [[buffer(7)]],
    constant int&       cw        [[buffer(8)]],
    constant int&       h         [[buffer(9)]],
    constant int&       w         [[buffer(10)]],
    constant int&       has_color [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y;
  if (x >= w || y >= h) { return; }
  const float scy = (float)ch / (float)h, scx = (float)cw / (float)w;
  const float fy = max(((float)y + 0.5f) * scy - 0.5f, 0.0f);
  const float fx = max(((float)x + 0.5f) * scx - 0.5f, 0.0f);
  const int y0 = min((int)fy, ch - 1), x0 = min((int)fx, cw - 1);
  const int y1 = min(y0 + 1, ch - 1), x1 = min(x0 + 1, cw - 1);
  const float ly = fy - (float)y0, lx = fx - (float)x0;
  const ulong plane = (ulong)ih * (ulong)iw;
  const ulong r0 = (ulong)(top + y0) * (ulong)iw + (ulong)left;
  const ulong r1 = (ulong)(top + y1) * (ulong)iw + (ulong)left;
  const ulong op = (ulong)h * (ulong)w;
  const ulong o = (ulong)y * (ulong)w + (ulong)x;
  for (int c = 0; c < 3; ++c) {
    const device float* p = n + (ulong)c * plane;
    const float v = (1.0f - ly) * ((1.0f - lx) * p[r0 + x0] + lx * p[r0 + x1]) +
                    ly * ((1.0f - lx) * p[r1 + x0] + lx * p[r1 + x1]);
    out[(ulong)c * op + o] = v;
    if (has_color != 0) {
      color[(ulong)c * op + o] =
          (uchar)clamp((v + 1.0f) * 0.5f * 255.0f, 0.0f, 255.0f);
    }
  }
}

// ---- the matte ------------------------------------------------------------

// The matting model's picture: planar u8 [3, h, w] (rows `row` bytes
// apart) stretched to oh x ow through cv2.resize's separable taps (see
// MetalSapiens2::matte_taps: area averaging or bilinear), each output
// pixel the weighted sum over its rows' weighted sums -- cv2's order,
// horizontal first -- rounded half to even onto a byte. The taps buffer
// holds the x / y offsets ([ow + 1], [oh + 1]), indices and weights, at
// the element offsets given.
//   0:src 1:dst 2:taps 3:h 4:row 5:oh 6:ow 7:xo 8:yo 9:xi 10:yi 11:xw
//   12:yw   grid (ow, oh, 3)
kernel void s2_resize_taps(
    const device uchar* src  [[buffer(0)]],
    device uchar*       dst  [[buffer(1)]],
    const device int*   taps [[buffer(2)]],
    constant int&       h    [[buffer(3)]],
    constant int&       row  [[buffer(4)]],
    constant int&       oh   [[buffer(5)]],
    constant int&       ow   [[buffer(6)]],
    constant int&       xo   [[buffer(7)]],
    constant int&       yo   [[buffer(8)]],
    constant int&       xi   [[buffer(9)]],
    constant int&       yi   [[buffer(10)]],
    constant int&       xw   [[buffer(11)]],
    constant int&       yw   [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int ox = (int)gid.x, oy = (int)gid.y, c = (int)gid.z;
  if (ox >= ow || oy >= oh) { return; }
  const device float* wt = (const device float*)taps;
  const device uchar* p = src + (ulong)c * (ulong)h * (ulong)row;
  const int x0 = taps[xo + ox], x1 = taps[xo + ox + 1];
  const int y0 = taps[yo + oy], y1 = taps[yo + oy + 1];
  float acc = 0.0f;
  for (int j = y0; j < y1; ++j) {
    const device uchar* r = p + (ulong)taps[yi + j] * (ulong)row;
    float s = 0.0f;
    for (int i = x0; i < x1; ++i) {
      s += float(r[taps[xi + i]]) * wt[xw + i];
    }
    acc += s * wt[yw + j];
  }
  const ulong o = ((ulong)c * (ulong)oh + (ulong)oy) * (ulong)ow + (ulong)ox;
  dst[o] = (uchar)clamp(rint(acc), 0.0f, 255.0f);
}

// The matting head's last 1x1 conv (`C` channels to 4, f32 weight [4, C]
// and bias [4]) over a raster map [N, C], then a sigmoid: planar f32
// [4, N] -- the colour premultiplied by alpha (R, G, B) and the alpha.
//   0:x 1:w 2:b 3:out 4:N 5:C   grid (N)
kernel void s2_matte_out(
    const device elt*   x   [[buffer(0)]],
    const device float* w   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant int&       C   [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= N) { return; }
  const device elt* p = x + (ulong)gid * (ulong)C;
  float v[4] = {b[0], b[1], b[2], b[3]};
  for (int c = 0; c < C; ++c) {
    const float u = float(p[c]);
    for (int k = 0; k < 4; ++k) { v[k] += w[k * C + c] * u; }
  }
  for (int k = 0; k < 4; ++k) {
    out[(ulong)k * (ulong)N + gid] = 1.0f / (1.0f + exp(-v[k]));
  }
}

// The matte's four planes [4, ih, iw] resized to the picture's h x w as
// torch's F.interpolate(bilinear, align_corners=False) does, then clipped
// to [0, 1] (vis_matting.py): planar f32 [4, h, w].
//   0:m 1:out 2:ih 3:iw 4:h 5:w   grid (w, h)
kernel void s2_matte_resize(
    const device float* m   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant int&       ih  [[buffer(2)]],
    constant int&       iw  [[buffer(3)]],
    constant int&       h   [[buffer(4)]],
    constant int&       w   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y;
  if (x >= w || y >= h) { return; }
  const float scy = (float)ih / (float)h, scx = (float)iw / (float)w;
  const float fy = max(((float)y + 0.5f) * scy - 0.5f, 0.0f);
  const float fx = max(((float)x + 0.5f) * scx - 0.5f, 0.0f);
  const int y0 = min((int)fy, ih - 1), x0 = min((int)fx, iw - 1);
  const int y1 = min(y0 + 1, ih - 1), x1 = min(x0 + 1, iw - 1);
  const float ly = fy - (float)y0, lx = fx - (float)x0;
  const ulong plane = (ulong)ih * (ulong)iw;
  const ulong r0 = (ulong)y0 * (ulong)iw, r1 = (ulong)y1 * (ulong)iw;
  const ulong op = (ulong)h * (ulong)w;
  const ulong o = (ulong)y * (ulong)w + (ulong)x;
  for (int c = 0; c < 4; ++c) {
    const device float* p = m + (ulong)c * plane;
    const float v = (1.0f - ly) * ((1.0f - lx) * p[r0 + x0] + lx * p[r0 + x1]) +
                    ly * ((1.0f - lx) * p[r1 + x0] + lx * p[r1 + x1]);
    out[(ulong)c * op + o] = clamp(v, 0.0f, 1.0f);
  }
}

// ---- the hardware convolution's maps ------------------------------------

// A PARITY map (a transposed conv's four output parities, or a conv's
// PixelShuffle(2) channels, each laid sub-position major: channel s * C +
// c, s = 2 i + j) [images, gh, gw, 4 C] laid out as the plain map
// [images, 2 gh, 2 gw, C] the hardware convolution reads: out pixel
// (2 y + i, 2 x + j) channel c = in pixel (y, x) channel (2 i + j) C + c.
//   0:in 1:out 2:gh 3:gw 4:C 5:images; grid (C, 4 gh gw, images)
kernel void s2_d2s(
    const device VPIPE_ELT* in  [[buffer(0)]],
    device VPIPE_ELT*       out [[buffer(1)]],
    constant int&      gh  [[buffer(2)]],
    constant int&      gw  [[buffer(3)]],
    constant int&      C   [[buffer(4)]],
    constant int&      images [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y, b = (int)gid.z;
  const int W2 = 2 * gw;
  if (c >= C || p >= 4 * gh * gw || b >= images) { return; }
  const int Y = p / W2, X = p % W2;
  const int y = Y >> 1, i = Y & 1, x = X >> 1, j = X & 1;
  const ulong per = (ulong)4 * (ulong)gh * (ulong)gw * (ulong)C;
  const ulong src = (ulong)b * per +
                    ((ulong)(y * gw + x) * 4u + (ulong)(2 * i + j)) *
                        (ulong)C + (ulong)c;
  const ulong dst = (ulong)b * per + (ulong)p * (ulong)C + (ulong)c;
  out[dst] = in[src];
}
