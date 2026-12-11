// depth_pro2.metal -- Depth Pro 2's own small ops (generative-models/
// depth-pro-2/): the picture's patch rows, the token stream around a
// DINOv3 block (its f32 residual, the LayerNorm, the rotary embedding,
// the layer-scaled residual add, SwiGLU), the cross-frame blocks' token
// moves and key / value ring, and the DPT decoder's and head's small
// passes. The GEMMs, the convolutions and the attention are shared
// kernels.
//
// Element (storage) type: half by default; -DVPIPE_ELT=bfloat for the bf16
// library. Math is f32 throughout. The residual stream is f32 (as the
// reference's is under autocast: the cls and register tokens are f32
// parameters, so the stream promotes), every other activation the element
// type.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// ---- the picture ----------------------------------------------------------

// A planar picture [3, h, w] as the patch embedding's rows [gh * gw, 768]
// in the element type: each 16 x 16 patch's pixels in (c, ky, kx) order,
// the Conv2d(3, D, 16, 16) weight's own, so the patch embedding is one
// GEMM. The picture is normalized as the reference's transform does --
// x / 255 for bytes, then (x - mean) / std with ImageNet's statistics --
// and padded on the right and bottom by REPLICATION to the grid (gh * 16,
// gw * 16), F.pad(mode="replicate").
//   0:src 1:rows 2:h 3:w 4:gw 5:mode (0 bytes, 1 0..1, 2 normalized)
//   grid (768, gh * gw)
constant float kDp2Mean[3] = {0.485f, 0.456f, 0.406f};
constant float kDp2Std[3]  = {0.229f, 0.224f, 0.225f};

template <typename S>
inline void dp2_patch_rows_impl_(
    const device S* src, device elt* rows, int h, int w, int gw, int mode,
    uint2 gid)
{
  const int col = (int)gid.x, t = (int)gid.y;
  const int c = col >> 8, ky = (col >> 4) & 15, kx = col & 15;
  const int py = t / gw, px = t - py * gw;
  const int y = min(py * 16 + ky, h - 1), x = min(px * 16 + kx, w - 1);
  float v = float(src[((ulong)c * (ulong)h + (ulong)y) * (ulong)w +
                      (ulong)x]);
  if (mode == 0) { v = v / 255.0f; }
  if (mode != 2) { v = (v - kDp2Mean[c]) / kDp2Std[c]; }
  rows[(ulong)t * 768ul + (ulong)col] = elt(v);
}

#define DP2_PATCH_ROWS(NAME, S)                                              \
  kernel void NAME(                                                          \
      const device S* src  [[buffer(0)]],                                    \
      device elt*     rows [[buffer(1)]],                                    \
      constant int&   h    [[buffer(2)]],                                    \
      constant int&   w    [[buffer(3)]],                                    \
      constant int&   gw   [[buffer(4)]],                                    \
      constant int&   mode [[buffer(5)]],                                    \
      constant int&   n    [[buffer(6)]],                                    \
      uint2 gid [[thread_position_in_grid]])                                 \
  {                                                                          \
    if ((int)gid.x >= 768 || (int)gid.y >= n) { return; }                    \
    dp2_patch_rows_impl_<S>(src, rows, h, w, gw, mode, gid);                 \
  }

DP2_PATCH_ROWS(dp2_patch_rows_u8, uchar)
DP2_PATCH_ROWS(dp2_patch_rows_f16, half)
DP2_PATCH_ROWS(dp2_patch_rows_f32, float)

// ---- the token stream -----------------------------------------------------

// The stream of F frames [F, 5 + T, D] f32: each frame's cls token, its
// four registers, then its T patch tokens (the patch embedding's output,
// rows f * T .. in `pe`).
//   0:pe 1:cls[D] 2:reg[4 D] 3:x 4:D 5:T 6:F  grid (D, 5 + T, F)
kernel void dp2_embed(
    const device elt*   pe  [[buffer(0)]],
    const device float* cls [[buffer(1)]],
    const device float* reg [[buffer(2)]],
    device float*       x   [[buffer(3)]],
    constant int&       D   [[buffer(4)]],
    constant int&       T   [[buffer(5)]],
    constant int&       F   [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y, f = (int)gid.z;
  if (c >= D || r >= 5 + T || f >= F) { return; }
  float v;
  if (r == 0) {
    v = cls[c];
  } else if (r < 5) {
    v = reg[(r - 1) * D + c];
  } else {
    v = float(pe[((ulong)f * (ulong)T + (ulong)(r - 5)) * (ulong)D +
                 (ulong)c]);
  }
  x[((ulong)f * (ulong)(5 + T) + (ulong)r) * (ulong)D + (ulong)c] = v;
}

// LayerNorm of f32 rows into the element type: (x - mean) / sqrt(var +
// eps) * w + b, the statistics two-pass in f32, as torch runs a LayerNorm
// under autocast (in float32).
//   0:x 1:w f32[D] 2:b f32[D] 3:out 4:D 5:eps
//   threadgroups (1, rows), threadgroup (256)
kernel void dp2_ln(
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

// THE ROTARY EMBEDDING on q and k, in place on a token-major q|k|v buffer
// [n, 3 D] of heads of 64 (DINOv3's RotaryEmbeddingDinoV3, applied as
// timm's apply_rot_embed_cat(half=True)): dims (j, j + 32) of a head turn
// by the token's angle j -- out_j = x_j cos - x_{j+32} sin, out_{j+32} =
// x_{j+32} cos + x_j sin -- in f32, rounded once. Row r of the buffer is
// sequence position r % per; positions under `npre` are the prefix tokens
// (not turned), the rest patch tokens whose grid index is (pos - npre) % T
// (a clip's sequence repeats the grid once a frame).
//   0:qkv 1:tab f32[T, 64] (cos 32 | sin 32) 2:D 3:T 4:per 5:npre 6:n
//   grid (32, 2 * heads, n)
kernel void dp2_rope(
    device elt*         qkv [[buffer(0)]],
    const device float* tab [[buffer(1)]],
    constant int&       D   [[buffer(2)]],
    constant int&       T   [[buffer(3)]],
    constant int&       per [[buffer(4)]],
    constant int&       npre [[buffer(5)]],
    constant int&       n   [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int j = (int)gid.x, hq = (int)gid.y, r = (int)gid.z;
  const int heads = D / 64;
  if (j >= 32 || hq >= 2 * heads || r >= n) { return; }
  const int pos = r % per;
  if (pos < npre) { return; }
  const int t = (pos - npre) % T;
  const int which = hq / heads, h = hq - which * heads;
  device elt* p = qkv + (ulong)r * (ulong)(3 * D) +
                  (ulong)(which * D + h * 64);
  const float c = tab[t * 64 + j], s = tab[t * 64 + 32 + j];
  const float x0 = float(p[j]), x1 = float(p[j + 32]);
  p[j] = elt(x0 * c - x1 * s);
  p[j + 32] = elt(x1 * c + x0 * s);
}

// THE LAYER-SCALED RESIDUAL: x += g * y over [rows, D], x f32, the product
// and the sum in f32 (the reference's gamma is an f32 parameter, so `x +
// gamma * y` promotes). Rows whose position r % per is under `skip` are
// left alone: a cross-frame block over one frame keeps its prefix tokens'
// input, which is what restoring them comes to.
//   0:x 1:g f32[D] 2:y 3:D 4:per 5:skip 6:rows   grid (D, rows)
kernel void dp2_gated_add(
    device float*       x    [[buffer(0)]],
    const device float* g    [[buffer(1)]],
    const device elt*   y    [[buffer(2)]],
    constant int&       D    [[buffer(3)]],
    constant int&       per  [[buffer(4)]],
    constant int&       skip [[buffer(5)]],
    constant int&       rows [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= rows || (r % per) < skip) { return; }
  const ulong i = (ulong)r * (ulong)D + (ulong)c;
  x[i] = x[i] + g[c] * float(y[i]);
}

// SwiGLU's middle: h = silu(a) * u over a GEMM's [M, 2 F] output, a in
// columns [0, F), u in [F, 2 F) -- timm's SwiGLU (fc1_g, fc1_x) with the
// two linears run as one. In f32, rounded once.
//   0:in 1:out 2:F 3:M   grid (F, M)
kernel void dp2_swiglu(
    const device elt* in  [[buffer(0)]],
    device elt*       out [[buffer(1)]],
    constant int&     F   [[buffer(2)]],
    constant int&     M   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int j = (int)gid.x, m = (int)gid.y;
  if (j >= F || m >= M) { return; }
  const device elt* row = in + (ulong)m * (ulong)(2 * F);
  const float a = float(row[j]), u = float(row[F + j]);
  out[(ulong)m * (ulong)F + (ulong)j] = elt(a / (1.0f + exp(-a)) * u);
}

// The exact GELU, x Phi(x), over `n` elements (erf by Abramowitz and
// Stegun 7.1.26, |error| < 1.5e-7).
//   0:x 1:out 2:n   grid (n)
inline float dp2_erf_(float x)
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
kernel void dp2_gelu(
    device elt*    x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = float(x[gid]);
  x[gid] = elt(0.5f * v * (1.0f + dp2_erf_(v * 0.7071067811865476f)));
}

// ---- the cross-frame blocks -----------------------------------------------

// A CLIP's cross-frame block attends one sequence: the five prefix tokens
// averaged over the F frames, then every frame's patches in turn
// ([5 + F T, D] f32). Gather builds it from the frames' streams, scatter
// puts the patches back (the prefix tokens keep their input).
//   gather  0:x 1:xs 2:D 3:T 4:F   grid (D, 5 + F T)
//   scatter 0:xs 1:x 2:D 3:T 4:F   grid (D, F T)
kernel void dp2_clip_gather(
    const device float* x  [[buffer(0)]],
    device float*       xs [[buffer(1)]],
    constant int&       D  [[buffer(2)]],
    constant int&       T  [[buffer(3)]],
    constant int&       F  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= 5 + F * T) { return; }
  const ulong per = (ulong)(5 + T);
  float v;
  if (r < 5) {
    float s = 0.0f;
    for (int f = 0; f < F; ++f) {
      s += x[((ulong)f * per + (ulong)r) * (ulong)D + (ulong)c];
    }
    v = s / (float)F;
  } else {
    const int f = (r - 5) / T, t = (r - 5) - f * T;
    v = x[((ulong)f * per + 5ul + (ulong)t) * (ulong)D + (ulong)c];
  }
  xs[(ulong)r * (ulong)D + (ulong)c] = v;
}
kernel void dp2_clip_scatter(
    const device float* xs [[buffer(0)]],
    device float*       x  [[buffer(1)]],
    constant int&       D  [[buffer(2)]],
    constant int&       T  [[buffer(3)]],
    constant int&       F  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= F * T) { return; }
  const int f = r / T, t = r - f * T;
  x[((ulong)f * (ulong)(5 + T) + 5ul + (ulong)t) * (ulong)D + (ulong)c] =
      xs[(5ul + (ulong)r) * (ulong)D + (ulong)c];
}

// UNBUFFERED mode's prefix ring: this frame's five prefix tokens `pre`
// stored at ring slot `slot` of [window, 5, D] f32, and `pooled` [5, D]
// the mean of the first `count` slots (the reference's KVCache:
// prefix[seen % window] = prefix; prefix[:min(seen + 1, window)].mean).
//   0:pre 1:ring 2:pooled 3:D 4:slot 5:count   grid (D, 5)
kernel void dp2_prefix_pool(
    const device float* pre    [[buffer(0)]],
    device float*       ring   [[buffer(1)]],
    device float*       pooled [[buffer(2)]],
    constant int&       D      [[buffer(3)]],
    constant int&       slot   [[buffer(4)]],
    constant int&       count  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, j = (int)gid.y;
  if (c >= D || j >= 5) { return; }
  const ulong o = (ulong)j * (ulong)D + (ulong)c;
  const float p = pre[o];
  ring[(ulong)slot * 5ul * (ulong)D + o] = p;
  float s = 0.0f;
  for (int i = 0; i < count; ++i) {
    s += i == slot ? p : ring[(ulong)i * 5ul * (ulong)D + o];
  }
  pooled[o] = s / (float)count;
}

// The k and v of a q|k|v buffer [n, 3 D] into a ring's rows [row0, row0 +
// n) of K [L, D] and V [L, D].
//   0:qkv 1:K 2:V 3:D 4:n 5:row0   grid (D, n)
kernel void dp2_kv_store(
    const device elt* qkv  [[buffer(0)]],
    device elt*       K    [[buffer(1)]],
    device elt*       V    [[buffer(2)]],
    constant int&     D    [[buffer(3)]],
    constant int&     n    [[buffer(4)]],
    constant int&     row0 [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= n) { return; }
  const device elt* s = qkv + (ulong)r * (ulong)(3 * D);
  const ulong o = (ulong)(row0 + r) * (ulong)D + (ulong)c;
  K[o] = s[D + c];
  V[o] = s[2 * D + c];
}

// The patch tokens of F frames' streams [F, per, D] f32 (rows npre ..
// npre + T of each) as [F T, D] in the element type: a tapped block's
// features for the reassembly.
//   0:x 1:out 2:D 3:T 4:per 5:npre 6:rows (F T)   grid (D, rows)
kernel void dp2_tap(
    const device float* x    [[buffer(0)]],
    device elt*         out  [[buffer(1)]],
    constant int&       D    [[buffer(2)]],
    constant int&       T    [[buffer(3)]],
    constant int&       per  [[buffer(4)]],
    constant int&       npre [[buffer(5)]],
    constant int&       rows [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= rows) { return; }
  const int f = r / T, t = r - f * T;
  out[(ulong)r * (ulong)D + (ulong)c] =
      elt(x[((ulong)f * (ulong)per + (ulong)(npre + t)) * (ulong)D +
            (ulong)c]);
}

// f32 rows [n, D] into columns [col0, col0 + D) of an f32 [n, ld] buffer:
// the focal estimator's taps, whole tokens side by side.
//   0:x 1:out 2:D 3:ld 4:col0 5:n   grid (D, n)
kernel void dp2_copy_cols_f32(
    const device float* x    [[buffer(0)]],
    device float*       out  [[buffer(1)]],
    constant int&       D    [[buffer(2)]],
    constant int&       ld   [[buffer(3)]],
    constant int&       col0 [[buffer(4)]],
    constant int&       n    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= n) { return; }
  out[(ulong)r * (ulong)ld + (ulong)(col0 + c)] =
      x[(ulong)r * (ulong)D + (ulong)c];
}

// ---- the decoder ----------------------------------------------------------

// relu, elementwise over n.   0:x 1:out 2:n   grid (n)
kernel void dp2_relu(
    const device elt* x   [[buffer(0)]],
    device elt*       out [[buffer(1)]],
    constant uint&    n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  out[gid] = max(x[gid], elt(0));
}

// A fusion with a skip, its first pass: v = x + s and r = relu(s) over a
// map [H W, C], where x is the previous fusion's output still SHUFFLED --
// a stride-2 transposed conv's GEMM rows [(H / 2) (W / 2), 4 C], row (y,
// x) holding pixels (2 y + dy, 2 x + dx) in (dy, dx, c) order.
//   0:y 1:s 2:v 3:r 4:C 5:H 6:W   grid (C, H W)
kernel void dp2_fuse_in(
    const device elt* y [[buffer(0)]],
    const device elt* s [[buffer(1)]],
    device elt*       v [[buffer(2)]],
    device elt*       r [[buffer(3)]],
    constant int&     C [[buffer(4)]],
    constant int&     H [[buffer(5)]],
    constant int&     W [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y;
  if (c >= C || p >= H * W) { return; }
  const int Y = p / W, X = p - Y * W;
  const int sy = Y >> 1, sx = X >> 1, sub = (Y & 1) * 2 + (X & 1);
  const float a = float(y[((ulong)sy * (ulong)(W / 2) + (ulong)sx) *
                              (ulong)(4 * C) + (ulong)(sub * C + c)]);
  const ulong o = (ulong)p * (ulong)C + (ulong)c;
  const float b = float(s[o]);
  v[o] = elt(a + b);
  r[o] = elt(max(b, 0.0f));
}

// THE HEAD'S LAST LAYER, cropped: inverse depth = relu(w . f + b) of each
// pixel's 32 features f [Hp Wp, 32], in f32, for the picture's own h x w
// (the padding dropped).
//   0:f 1:w f32[32] 2:b f32[1] 3:out f32[h w] 4:Wp 5:h 6:w   grid (w, h)
kernel void dp2_head_out(
    const device elt*   f   [[buffer(0)]],
    const device float* wt  [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant int&       Wp  [[buffer(4)]],
    constant int&       h   [[buffer(5)]],
    constant int&       w   [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y;
  if (x >= w || y >= h) { return; }
  const device elt* p = f + ((ulong)y * (ulong)Wp + (ulong)x) * 32ul;
  float s = b[0];
  for (int i = 0; i < 32; ++i) { s += wt[i] * float(p[i]); }
  out[(ulong)y * (ulong)w + (ulong)x] = max(s, 0.0f);
}

// ---- the pictures the stage writes ----------------------------------------

// Inverse depth `inv` [n] f32 as the reference's CLI shows it: the inverse
// METRIC depth k * inv (k = width / f_px; 1 without a focal length),
// colour-mapped by turbo from 0 to `scale` (planar u8 [3, n]: lut[clip(
// m * (256 / scale), 0, 255)]), and as gray 0..1 rounded to 16 bits
// (round(clip(m / scale, 0, 1) * 65535) / 65535, f32 [n]). `k`, `q` =
// 256 / scale and `scale` are f32, as numpy rounds a Python float.
//   0:inv 1:rgb 2:gray 3:lut u8[256 * 3] 4:k 5:q 6:scale 7:n   grid (n)
kernel void dp2_pictures(
    const device float* inv   [[buffer(0)]],
    device uchar*       rgb   [[buffer(1)]],
    device float*       gray  [[buffer(2)]],
    const device uchar* lut   [[buffer(3)]],
    constant float&     k     [[buffer(4)]],
    constant float&     q     [[buffer(5)]],
    constant float&     scale [[buffer(6)]],
    constant uint&      n     [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float m = inv[gid] * k;
  const float ci = clamp(m * q, 0.0f, 255.0f);
  const int i = (int)ci;
  rgb[gid] = lut[i * 3];
  rgb[(ulong)n + gid] = lut[i * 3 + 1];
  rgb[2ul * (ulong)n + gid] = lut[i * 3 + 2];
  const float g = clamp(m / scale, 0.0f, 1.0f) * 65535.0f;
  gray[gid] = rint(g) / 65535.0f;
}
