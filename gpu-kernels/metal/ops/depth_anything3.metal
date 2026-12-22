// depth_anything3.metal -- Depth Anything 3's own small ops (generative-
// models/depth-anything-3/): the picture's patch rows, the token stream
// around a DINOv2 block (its f32 residual, the LayerNorm, the per-head
// q / k norm with the 2-D rotary embedding, the layer-scaled residual,
// SwiGLU, GELU), the camera token and the taps, the DPT heads' small
// passes (the UV position embedding, bilinear with aligned corners, the
// fusions' adds, the last 1x1, the Gaussian head's first conv over the
// picture) and the camera encoder's attention across views. The GEMMs,
// the 3x3 convolutions and the blocks' attention are shared kernels.
//
// Element (storage) type: half by default. Math is f32 throughout; the
// residual stream and the taps are f32, every other activation the
// element type.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

constant float kDa3Mean[3] = {0.485f, 0.456f, 0.406f};
constant float kDa3Std[3]  = {0.229f, 0.224f, 0.225f};

// A picture's value at (c, y, x), ImageNet-normalized as the reference's
// processor does: x / 255 for bytes (ToTensor), then (x - mean) / std.
template <typename S>
inline float da3_px_(const device S* src, int c, int y, int x, int h, int w,
                     int bytes)
{
  float v = float(src[((ulong)c * (ulong)h + (ulong)y) * (ulong)w +
                      (ulong)x]);
  if (bytes != 0) { v = v / 255.0f; }
  return (v - kDa3Mean[c]) / kDa3Std[c];
}

// ---- the picture ----------------------------------------------------------

// A planar picture [3, h, w] (h, w multiples of 14) as the patch
// embedding's rows [gh * gw, 588] in the element type: each 14 x 14
// patch's pixels in (c, ky, kx) order, Conv2d(3, D, 14, 14)'s weight's
// own, so the embedding is one GEMM.
//   0:src 1:rows 2:h 3:w 4:gw 5:bytes 6:n   grid (588, n)
template <typename S>
inline void da3_patch_rows_impl_(const device S* src, device elt* rows,
                                 int h, int w, int gw, int bytes, uint2 gid)
{
  const int col = (int)gid.x, t = (int)gid.y;
  const int c = col / 196, r = col - c * 196;
  const int ky = r / 14, kx = r - ky * 14;
  const int py = t / gw, px = t - py * gw;
  rows[(ulong)t * 588ul + (ulong)col] =
      elt(da3_px_<S>(src, c, py * 14 + ky, px * 14 + kx, h, w, bytes));
}

#define DA3_PATCH_ROWS(NAME, S)                                              \
  kernel void NAME(                                                          \
      const device S* src   [[buffer(0)]],                                   \
      device elt*     rows  [[buffer(1)]],                                   \
      constant int&   h     [[buffer(2)]],                                   \
      constant int&   w     [[buffer(3)]],                                   \
      constant int&   gw    [[buffer(4)]],                                   \
      constant int&   bytes [[buffer(5)]],                                   \
      constant int&   n     [[buffer(6)]],                                   \
      uint2 gid [[thread_position_in_grid]])                                 \
  {                                                                          \
    if ((int)gid.x >= 588 || (int)gid.y >= n) { return; }                    \
    da3_patch_rows_impl_<S>(src, rows, h, w, gw, bytes, gid);                \
  }

DA3_PATCH_ROWS(da3_patch_rows_u8, uchar)
DA3_PATCH_ROWS(da3_patch_rows_f16, half)
DA3_PATCH_ROWS(da3_patch_rows_f32, float)

// ---- the token stream -----------------------------------------------------

// The stream of V views [V, 1 + T, D] f32: each view's cls token, then its
// T patch tokens (the patch embedding's rows v * T ..), each plus its row
// of the resampled position table [1 + T, D].
//   0:pe 1:cls[D] 2:pos 3:x 4:D 5:T 6:V   grid (D, 1 + T, V)
kernel void da3_embed(
    const device elt*   pe  [[buffer(0)]],
    const device float* cls [[buffer(1)]],
    const device float* pos [[buffer(2)]],
    device float*       x   [[buffer(3)]],
    constant int&       D   [[buffer(4)]],
    constant int&       T   [[buffer(5)]],
    constant int&       V   [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y, v = (int)gid.z;
  if (c >= D || r >= 1 + T || v >= V) { return; }
  const float b =
      r == 0 ? cls[c]
             : float(pe[((ulong)v * (ulong)T + (ulong)(r - 1)) * (ulong)D +
                        (ulong)c]);
  x[((ulong)v * (ulong)(1 + T) + (ulong)r) * (ulong)D + (ulong)c] =
      b + pos[(ulong)r * (ulong)D + (ulong)c];
}

// LayerNorm statistics of one f32 row (two-pass, threadgroup of 256).
inline float2 da3_ln_stats_(const device float* row, int D, float eps,
                            threadgroup float* part, uint lid, uint sid,
                            uint lane)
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

// LayerNorm of f32 rows into the element type, as torch runs one under
// autocast (in float32). Output row r reads input row (r / per) * L +
// first + r % per -- a view's patch rows, say; per == L, first 0: row r.
//   0:x 1:w f32[D] 2:b f32[D] 3:out 4:D 5:eps 6:per 7:L 8:first
//   threadgroups (1, rows), threadgroup (256)
kernel void da3_ln(
    const device float* x     [[buffer(0)]],
    const device float* w     [[buffer(1)]],
    const device float* b     [[buffer(2)]],
    device elt*         out   [[buffer(3)]],
    constant int&       D     [[buffer(4)]],
    constant float&     eps   [[buffer(5)]],
    constant int&       per   [[buffer(6)]],
    constant int&       L     [[buffer(7)]],
    constant int&       first [[buffer(8)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sid  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const int r = (int)tg.y;
  const int ir = (r / per) * L + first + r % per;
  const device float* row = x + (ulong)ir * (ulong)D;
  const float2 st = da3_ln_stats_(row, D, eps, part, lid, sid, lane);
  device elt* o = out + (ulong)r * (ulong)D;
  for (int c = (int)lid; c < D; c += 256) {
    o[c] = elt((row[c] - st.x) * st.y * w[c] + b[c]);
  }
}

// ...into f32, at columns [off, off + D) of rows `ld` wide: a tap's
// normalized half.
//   0:x 1:w 2:b 3:out 4:D 5:eps 6:per 7:L 8:first 9:ld 10:off
kernel void da3_ln32(
    const device float* x     [[buffer(0)]],
    const device float* w     [[buffer(1)]],
    const device float* b     [[buffer(2)]],
    device float*       out   [[buffer(3)]],
    constant int&       D     [[buffer(4)]],
    constant float&     eps   [[buffer(5)]],
    constant int&       per   [[buffer(6)]],
    constant int&       L     [[buffer(7)]],
    constant int&       first [[buffer(8)]],
    constant int&       ld    [[buffer(9)]],
    constant int&       off   [[buffer(10)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sid  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const int r = (int)tg.y;
  const int ir = (r / per) * L + first + r % per;
  const device float* row = x + (ulong)ir * (ulong)D;
  const float2 st = da3_ln_stats_(row, D, eps, part, lid, sid, lane);
  device float* o = out + (ulong)r * (ulong)ld + (ulong)off;
  for (int c = (int)lid; c < D; c += 256) {
    o[c] = (row[c] - st.x) * st.y * w[c] + b[c];
  }
}

// THE PER-HEAD Q / K NORM AND THE 2-D ROTARY EMBEDDING, in place on a
// token-major q|k|v buffer [n, 3 D] of heads of 64. With `norm`: a
// LayerNorm over the head's 64 (eps 1e-5, its weight and bias f32 [64])
// first. With `rope`: dims [0, 32) turned by the token's row position and
// [32, 64) by its column, each half NeoX-style (dims k and k + 16 by
// frequency k, inv_freq[k] = 100^(-2k / 32), host-made), in f32, rounded
// once. A view's rows are [cls, T patches] (row r is token r % L); cls
// sits at (0, 0), a patch at (row + 1, column + 1) -- or, in a cross-view
// block (`same`), every patch at (1, 1).
// With `tail` (NoPo4D's time token) the last row of each view is a
// special token at (0, 0) too.
//   0:qkv 1:qw 2:qb 3:kw 4:kb 5:invf f32[16] 6:D 7:L 8:gw 9:n 10:norm
//   11:rope 12:same   grid (32, 2 * heads, n), threadgroup (32)
kernel void da3_qk(
    device elt*         qkv  [[buffer(0)]],
    const device float* qw   [[buffer(1)]],
    const device float* qb   [[buffer(2)]],
    const device float* kw   [[buffer(3)]],
    const device float* kb   [[buffer(4)]],
    const device float* invf [[buffer(5)]],
    constant int&       D    [[buffer(6)]],
    constant int&       L    [[buffer(7)]],
    constant int&       gw   [[buffer(8)]],
    constant int&       n    [[buffer(9)]],
    constant int&       norm [[buffer(10)]],
    constant int&       rope [[buffer(11)]],
    constant int&       same [[buffer(12)]],
    constant int&       tail [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int lane = (int)gid.x, hq = (int)gid.y, r = (int)gid.z;
  const int heads = D / 64;
  if (hq >= 2 * heads || r >= n) { return; }
  const int which = hq / heads, h = hq - which * heads;
  device elt* p = qkv + (ulong)r * (ulong)(3 * D) +
                  (ulong)(which * D + h * 64);
  // This lane's pair: (k, k + 16) of the row half (lane < 16) or of the
  // column half (lane >= 16).
  const int half_ = lane >> 4, k = lane & 15;
  const int i0 = half_ * 32 + k, i1 = i0 + 16;
  float a = float(p[i0]), c = float(p[i1]);
  if (norm != 0) {
    const float mean = simd_sum(a + c) / 64.0f;
    const float da = a - mean, dc = c - mean;
    const float var = simd_sum(da * da + dc * dc) / 64.0f;
    const float rs = rsqrt(var + 1e-5f);
    const device float* nw = which == 0 ? qw : kw;
    const device float* nb = which == 0 ? qb : kb;
    a = da * rs * nw[i0] + nb[i0];
    c = dc * rs * nw[i1] + nb[i1];
  }
  if (rope != 0) {
    const int t = r % L;
    float pos;
    if (t == 0 || (tail != 0 && t == L - 1)) {
      pos = 0.0f;
    } else if (same != 0) {
      pos = 1.0f;
    } else {
      const int pt = t - 1, py = pt / gw, px = pt - py * gw;
      pos = (float)(half_ == 0 ? py + 1 : px + 1);
    }
    const float ang = pos * invf[k];
    const float cs = cos(ang), sn = sin(ang);
    const float na = a * cs - c * sn;
    const float nc = c * cs + a * sn;
    a = na;
    c = nc;
  }
  p[i0] = elt(a);
  p[i1] = elt(c);
}

// THE LAYER-SCALED RESIDUAL: x += g * y over [rows, D], x f32, in f32.
//   0:x 1:g f32[D] 2:y 3:D 4:rows   grid (D, rows)
kernel void da3_gated_add(
    device float*       x    [[buffer(0)]],
    const device float* g    [[buffer(1)]],
    const device elt*   y    [[buffer(2)]],
    constant int&       D    [[buffer(3)]],
    constant int&       rows [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= rows) { return; }
  const ulong i = (ulong)r * (ulong)D + (ulong)c;
  x[i] = x[i] + g[c] * float(y[i]);
}

// SwiGLU's middle: h = silu(a) * u over w12's [M, 2 F] output, a in
// columns [0, F), u in [F, 2 F) (DINOv2's SwiGLUFFNFused). In f32.
//   0:in 1:out 2:F 3:M   grid (F, M)
kernel void da3_swiglu(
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

// The exact GELU, x Phi(x), in place over `n` elements (erf by Abramowitz
// and Stegun 7.1.26, |error| < 1.5e-7).
inline float da3_erf_(float x)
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
inline float da3_gelu_(float v)
{
  return 0.5f * v * (1.0f + da3_erf_(v * 0.7071067811865476f));
}
kernel void da3_gelu(
    device elt*    x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[gid] = elt(da3_gelu_(float(x[gid])));
}

// Each view's cls token replaced: row 0 of view v of [V, L, D] := tok[v]
// (f32 [V, D]).
//   0:x 1:tok 2:D 3:L 4:V   grid (D, V)
kernel void da3_settok(
    device float*       x   [[buffer(0)]],
    const device float* tok [[buffer(1)]],
    constant int&       D   [[buffer(2)]],
    constant int&       L   [[buffer(3)]],
    constant int&       V   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, v = (int)gid.y;
  if (c >= D || v >= V) { return; }
  x[(ulong)v * (ulong)L * (ulong)D + (ulong)c] = tok[(ulong)v * (ulong)D +
                                                     (ulong)c];
}

// n floats copied.   0:src 1:dst 2:n   grid (n)
kernel void da3_copy_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  dst[gid] = src[gid];
}

// A tap's raw half: rows of the f32 stream [V, L, D] into columns [off,
// off + D) of an f32 buffer `ld` wide -- the patch rows ([V T, ld], cls
// 0) or the cls rows ([V, ld], cls 1); with `tail` the last row of each
// view (NoPo4D's time token) is not a patch.
//   0:src 1:out 2:D 3:L 4:ld 5:off 6:rows 7:cls 8:tail   grid (D, rows)
kernel void da3_tap_copy(
    const device float* src  [[buffer(0)]],
    device float*       out  [[buffer(1)]],
    constant int&       D    [[buffer(2)]],
    constant int&       L    [[buffer(3)]],
    constant int&       ld   [[buffer(4)]],
    constant int&       off  [[buffer(5)]],
    constant int&       rows [[buffer(6)]],
    constant int&       cls  [[buffer(7)]],
    constant int&       tail [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= rows) { return; }
  const int T = L - 1 - tail;
  const int ir = cls != 0 ? r * L : (r / T) * L + 1 + r % T;
  out[(ulong)r * (ulong)ld + (ulong)(off + c)] =
      src[(ulong)ir * (ulong)D + (ulong)c];
}

// f32 to the element type over n.   0:src 1:dst 2:n   grid (n)
kernel void da3_cast(
    const device float* src [[buffer(0)]],
    device elt*         dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  dst[gid] = elt(src[gid]);
}

// ---- the heads ------------------------------------------------------------

// torch.linspace(a, b, n)[i] in f32 as torch computes it: the first half
// from a, the second from b.
inline float da3_linspace_(float a, float b, int n, int i)
{
  if (n == 1) { return a; }
  const float step = (b - a) / (float)(n - 1);
  return i < n / 2 ? a + step * (float)i
                   : b - step * (float)(n - 1 - i);
}

// The DPT heads' UV POSITION EMBEDDING of a map (H rows, W columns, C
// channels) of a picture of aspect `aspect` (its width / height), times
// `ratio`: channel c < C/2 from the column's u, the rest from the row's v,
// each half [sin(p w_k), cos(p w_k)] with w_k = 100^(-k / (C / 4)) --
// create_uv_grid and position_grid_to_embed.
inline float da3_pe_(int y, int x, int c, int H, int W, int C, float aspect)
{
  const float diag = sqrt(aspect * aspect + 1.0f);
  const float sx = aspect / diag, sy = 1.0f / diag;
  const int half_ = C / 2, q = half_ / 2;
  const bool ucol = c < half_;
  const int cc = ucol ? c : c - half_;
  float p;
  if (ucol) {
    const float lx = -sx * (float)(W - 1) / (float)W;
    p = da3_linspace_(lx, -lx, W, x);
  } else {
    const float ly = -sy * (float)(H - 1) / (float)H;
    p = da3_linspace_(ly, -ly, H, y);
  }
  const int k = cc < q ? cc : cc - q;
  const float om = 1.0f / pow(100.0f, (float)k / (float)q);
  const float a = p * om;
  return cc < q ? sin(a) : cos(a);
}

//   0:x elt [H W, C] (in place) 1:H 2:W 3:C 4:aspect   grid (C, H W)
kernel void da3_pe_add(
    device elt*     x      [[buffer(0)]],
    constant int&   H      [[buffer(1)]],
    constant int&   W      [[buffer(2)]],
    constant int&   C      [[buffer(3)]],
    constant float& aspect [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y;
  if (c >= C || p >= H * W) { return; }
  const int y = p / W, xx = p - y * W;
  const ulong i = (ulong)p * (ulong)C + (ulong)c;
  x[i] = elt(float(x[i]) + 0.1f * da3_pe_(y, xx, c, H, W, C, aspect));
}

// BILINEAR WITH ALIGNED CORNERS from [H W, C] to [OH OW, C] (F.interpolate
// align_corners=True: source = destination (in - 1) / (out - 1)), plus an
// [OH OW, C] map `add` (has_add) and the UV embedding at 0.1 (pe), in f32,
// rounded once.
//   0:in 1:out 2:add 3:H 4:W 5:OH 6:OW 7:C 8:has_add 9:pe 10:aspect
//   grid (C, OH OW)
kernel void da3_resize(
    const device elt* in      [[buffer(0)]],
    device elt*       out     [[buffer(1)]],
    const device elt* add     [[buffer(2)]],
    constant int&     H       [[buffer(3)]],
    constant int&     W       [[buffer(4)]],
    constant int&     OH      [[buffer(5)]],
    constant int&     OW      [[buffer(6)]],
    constant int&     C       [[buffer(7)]],
    constant int&     has_add [[buffer(8)]],
    constant int&     pe      [[buffer(9)]],
    constant float&   aspect  [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y;
  if (c >= C || p >= OH * OW) { return; }
  const int oy = p / OW, ox = p - oy * OW;
  const float sy = OH > 1 ? (float)(H - 1) / (float)(OH - 1) : 0.0f;
  const float sx = OW > 1 ? (float)(W - 1) / (float)(OW - 1) : 0.0f;
  const float fy = sy * (float)oy, fx = sx * (float)ox;
  const int y0 = min((int)fy, H - 1), x0 = min((int)fx, W - 1);
  const int y1 = min(y0 + 1, H - 1), x1 = min(x0 + 1, W - 1);
  const float ly = fy - (float)y0, lx = fx - (float)x0;
  auto at = [&](int y, int x) {
    return float(in[((ulong)y * (ulong)W + (ulong)x) * (ulong)C +
                    (ulong)c]);
  };
  float v = (1.0f - ly) * ((1.0f - lx) * at(y0, x0) + lx * at(y0, x1)) +
            ly * ((1.0f - lx) * at(y1, x0) + lx * at(y1, x1));
  const ulong o = (ulong)p * (ulong)C + (ulong)c;
  if (has_add != 0) { v += float(add[o]); }
  if (pe != 0) { v += 0.1f * da3_pe_(oy, ox, c, OH, OW, C, aspect); }
  out[o] = elt(v);
}

// Elementwise over n:
//   op 0  out = a + b, out2 = relu(a + b)   (a fusion's sum and the
//         activation its residual unit reads)
//   op 1  out = relu(a)
//   op 2  out = a + b
//   0:a 1:b 2:out 3:out2 4:n 5:op   grid (n)
kernel void da3_elt(
    const device elt* a    [[buffer(0)]],
    const device elt* b    [[buffer(1)]],
    device elt*       out  [[buffer(2)]],
    device elt*       out2 [[buffer(3)]],
    constant uint&    n    [[buffer(4)]],
    constant int&     op   [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  if (op == 1) {
    out[gid] = max(a[gid], elt(0));
    return;
  }
  const elt v = elt(float(a[gid]) + float(b[gid]));
  out[gid] = v;
  if (op == 0) { out2[gid] = max(v, elt(0)); }
}

// A HEAD'S LAST 1x1: out [n, K] f32 = W f + b of each pixel's `fw`
// features f [n, fw] (W f32 [K, fw], b f32 [K]), in f32.
//   0:f 1:w 2:b 3:out 4:K 5:n 6:fw   grid (K, n)
kernel void da3_head_out(
    const device elt*   f   [[buffer(0)]],
    const device float* wt  [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant int&       K   [[buffer(4)]],
    constant int&       n   [[buffer(5)]],
    constant int&       fw  [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int k = (int)gid.x, p = (int)gid.y;
  if (k >= K || p >= n) { return; }
  const device elt* fp = f + (ulong)p * (ulong)fw;
  const device float* wk = wt + (ulong)k * (ulong)fw;
  float s = b[k];
  for (int i = 0; i < fw; ++i) { s += wk[i] * float(fp[i]); }
  out[(ulong)p * (ulong)K + (ulong)k] = s;
}

// THE GAUSSIAN HEAD'S FIRST CONV over the normalized picture: Conv2d(3,
// Cout, 3, pad 1) + bias, then GELU, into [h w, Cout] (weight f32
// [Cout, 3, 3, 3], bias f32 [Cout]).
//   0:src 1:w 2:b 3:out 4:h 5:w 6:Cout 7:bytes   grid (Cout, h w)
template <typename S>
inline void da3_merger_impl_(const device S* src, const device float* wt,
                             const device float* bias, device elt* out,
                             int h, int w, int Cout, int bytes, uint2 gid)
{
  const int co = (int)gid.x, p = (int)gid.y;
  const int y = p / w, x = p - y * w;
  float s = bias[co];
  for (int c = 0; c < 3; ++c) {
    for (int ky = 0; ky < 3; ++ky) {
      const int iy = y + ky - 1;
      if (iy < 0 || iy >= h) { continue; }
      for (int kx = 0; kx < 3; ++kx) {
        const int ix = x + kx - 1;
        if (ix < 0 || ix >= w) { continue; }
        s += wt[((co * 3 + c) * 3 + ky) * 3 + kx] *
             da3_px_<S>(src, c, iy, ix, h, w, bytes);
      }
    }
  }
  out[(ulong)p * (ulong)Cout + (ulong)co] = elt(da3_gelu_(s));
}

#define DA3_MERGER(NAME, S)                                                  \
  kernel void NAME(                                                          \
      const device S*     src   [[buffer(0)]],                               \
      const device float* wt    [[buffer(1)]],                               \
      const device float* bias  [[buffer(2)]],                               \
      device elt*         out   [[buffer(3)]],                               \
      constant int&       h     [[buffer(4)]],                               \
      constant int&       w     [[buffer(5)]],                               \
      constant int&       Cout  [[buffer(6)]],                               \
      constant int&       bytes [[buffer(7)]],                               \
      uint2 gid [[thread_position_in_grid]])                                 \
  {                                                                          \
    if ((int)gid.x >= Cout || (int)gid.y >= h * w) { return; }               \
    da3_merger_impl_<S>(src, wt, bias, out, h, w, Cout, bytes, gid);         \
  }

DA3_MERGER(da3_merger_u8, uchar)
DA3_MERGER(da3_merger_f16, half)
DA3_MERGER(da3_merger_f32, float)

// ---- the camera encoder ---------------------------------------------------

// ATTENTION ACROSS THE VIEWS' camera tokens: q, k, v of a q|k|v buffer
// [S, 3 D] in `heads` heads of D / heads, softmax(q k^T / sqrt(hd)) v
// into [S, D], in f32. One threadgroup of 32 a (query, head); S <= 1024.
//   0:qkv 1:out 2:D 3:heads 4:S   threadgroups (S, heads), threadgroup (32)
kernel void da3_small_attn(
    const device elt* qkv   [[buffer(0)]],
    device elt*       out   [[buffer(1)]],
    constant int&     D     [[buffer(2)]],
    constant int&     heads [[buffer(3)]],
    constant int&     S     [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float sc[1024];
  const int s = (int)tg.x, h = (int)tg.y;
  const int hd = D / heads;
  const float scale = rsqrt((float)hd);
  const device elt* q = qkv + (ulong)s * (ulong)(3 * D) + (ulong)(h * hd);
  float mx = -INFINITY;
  for (int j = (int)lane; j < S; j += 32) {
    const device elt* k =
        qkv + (ulong)j * (ulong)(3 * D) + (ulong)(D + h * hd);
    float d = 0.0f;
    for (int i = 0; i < hd; ++i) { d += float(q[i]) * float(k[i]); }
    d *= scale;
    sc[j] = d;
    mx = max(mx, d);
  }
  mx = simd_max(mx);
  float sum = 0.0f;
  for (int j = (int)lane; j < S; j += 32) {
    const float e = exp(sc[j] - mx);
    sc[j] = e;
    sum += e;
  }
  sum = simd_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = (int)lane; i < hd; i += 32) {
    float a = 0.0f;
    for (int j = 0; j < S; ++j) {
      a += sc[j] * float(qkv[(ulong)j * (ulong)(3 * D) +
                             (ulong)(2 * D + h * hd + i)]);
    }
    out[(ulong)s * (ulong)D + (ulong)(h * hd + i)] = elt(a / sum);
  }
}

// ---- NoPo4D -----------------------------------------------------------------

// THE TIME TOKEN: each view's rows [V, L, D] of the f32 stream copied into
// [V, L + 1, D] with row L := time[v] (f32 [V, D]) -- the time token sits
// LAST in a view here (the reference puts it second; every op after it is
// blind to a token's index: the rotary embedding reads a position, which
// is (0, 0) for it either way).
//   0:src 1:time 2:dst 3:D 4:L 5:V   grid (D, L + 1, V)
kernel void da3_widen(
    const device float* src  [[buffer(0)]],
    const device float* time [[buffer(1)]],
    device float*       dst  [[buffer(2)]],
    constant int&       D    [[buffer(3)]],
    constant int&       L    [[buffer(4)]],
    constant int&       V    [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, t = (int)gid.y, v = (int)gid.z;
  if (c >= D || t > L || v >= V) { return; }
  const float x = t < L ? src[((ulong)v * (ulong)L + (ulong)t) * (ulong)D +
                              (ulong)c]
                        : time[(ulong)v * (ulong)D + (ulong)c];
  dst[((ulong)v * (ulong)(L + 1) + (ulong)t) * (ulong)D + (ulong)c] = x;
}

// THE GAUSSIAN HEAD'S PICTURE SHORTCUT: Conv2d(3, Cout, 7, pad 3) + bias
// over the normalized picture, then ReLU, into [h w, Cout] (weight f32
// [Cout, 3, 7, 7], bias f32 [Cout]), in f32.
//   0:src 1:w 2:b 3:out 4:h 5:w 6:Cout 7:bytes   grid (Cout, h w)
template <typename S>
inline void n4_merger_impl_(const device S* src, const device float* wt,
                            const device float* bias, device elt* out,
                            int h, int w, int Cout, int bytes, uint2 gid)
{
  const int co = (int)gid.x, p = (int)gid.y;
  const int y = p / w, x = p - y * w;
  float s = bias[co];
  for (int c = 0; c < 3; ++c) {
    for (int ky = 0; ky < 7; ++ky) {
      const int iy = y + ky - 3;
      if (iy < 0 || iy >= h) { continue; }
      for (int kx = 0; kx < 7; ++kx) {
        const int ix = x + kx - 3;
        if (ix < 0 || ix >= w) { continue; }
        s += wt[((co * 3 + c) * 7 + ky) * 7 + kx] *
             da3_px_<S>(src, c, iy, ix, h, w, bytes);
      }
    }
  }
  out[(ulong)p * (ulong)Cout + (ulong)co] = elt(max(s, 0.0f));
}

#define N4_MERGER(NAME, S)                                                   \
  kernel void NAME(                                                          \
      const device S*     src   [[buffer(0)]],                               \
      const device float* wt    [[buffer(1)]],                               \
      const device float* bias  [[buffer(2)]],                               \
      device elt*         out   [[buffer(3)]],                               \
      constant int&       h     [[buffer(4)]],                               \
      constant int&       w     [[buffer(5)]],                               \
      constant int&       Cout  [[buffer(6)]],                               \
      constant int&       bytes [[buffer(7)]],                               \
      uint2 gid [[thread_position_in_grid]])                                 \
  {                                                                          \
    if ((int)gid.x >= Cout || (int)gid.y >= h * w) { return; }               \
    n4_merger_impl_<S>(src, wt, bias, out, h, w, Cout, bytes, gid);          \
  }

N4_MERGER(n4_merger_u8, uchar)
N4_MERGER(n4_merger_f16, half)
N4_MERGER(n4_merger_f32, float)

// THE MOTION ENCODER'S PAIR p of one tap: the C cameras' frame p (plus
// temporal embedding row 0) then their frame p + 1 (plus row 1) --
// [2, C, T, D] f32 out of the tap [C F, T, D] (camera-major views).
//   0:tap 1:te f32 [2, D] 2:x 3:D 4:T 5:C 6:F 7:p   grid (D, 2 C T)
kernel void n4_pair(
    const device float* tap [[buffer(0)]],
    const device float* te  [[buffer(1)]],
    device float*       x   [[buffer(2)]],
    constant int&       D   [[buffer(3)]],
    constant int&       T   [[buffer(4)]],
    constant int&       C   [[buffer(5)]],
    constant int&       F   [[buffer(6)]],
    constant int&       p   [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= 2 * C * T) { return; }
  const int half_ = r / (C * T), rr = r - half_ * C * T;
  const int cam = rr / T, t = rr - cam * T;
  const ulong v = (ulong)(cam * F + p + half_);
  x[(ulong)r * (ulong)D + (ulong)c] =
      tap[(v * (ulong)T + (ulong)t) * (ulong)D + (ulong)c] +
      te[(ulong)half_ * (ulong)D + (ulong)c];
}

// ...and back: pair p's first half to the forward tokens of frame p (in
// place over the tap: a later pair reads only later frames), its second
// to the backward tokens of frame p + 1. With `last`, the forward tokens
// of frame F - 1 and the backward tokens of frame 0 are zeroed.
//   0:x 1:fwd 2:bwd 3:D 4:T 5:C 6:F 7:p 8:last   grid (D, 2 C T)
kernel void n4_unpair(
    const device float* x    [[buffer(0)]],
    device float*       fwd  [[buffer(1)]],
    device float*       bwd  [[buffer(2)]],
    constant int&       D    [[buffer(3)]],
    constant int&       T    [[buffer(4)]],
    constant int&       C    [[buffer(5)]],
    constant int&       F    [[buffer(6)]],
    constant int&       p    [[buffer(7)]],
    constant int&       last [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= D || r >= 2 * C * T) { return; }
  const int half_ = r / (C * T), rr = r - half_ * C * T;
  const int cam = rr / T, t = rr - cam * T;
  const ulong o = (ulong)t * (ulong)D + (ulong)c;
  const float val = x[(ulong)r * (ulong)D + (ulong)c];
  if (half_ == 0) {
    fwd[(ulong)(cam * F + p) * (ulong)T * (ulong)D + o] = val;
    if (last != 0) {
      bwd[(ulong)(cam * F) * (ulong)T * (ulong)D + o] = 0.0f;
    }
  } else {
    bwd[(ulong)(cam * F + p + 1) * (ulong)T * (ulong)D + o] = val;
    if (last != 0) {
      fwd[(ulong)(cam * F + F - 1) * (ulong)T * (ulong)D + o] = 0.0f;
    }
  }
}
