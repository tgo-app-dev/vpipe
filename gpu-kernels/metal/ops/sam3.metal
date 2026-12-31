// sam3.metal -- SAM 3's own small ops (generative-models/sam3/): the
// ViT's patch rows and token stream (kept window-major), its axial rope,
// LayerNorm, the activations, the neck's transposed-conv scatter, the
// text embedding, a small attention (head dim 32 / 64, causal or a count
// of valid keys, the decoder's separable box bias), the decoder's box
// sine embedding, box-bias tables and box refinement, a few-column
// linear, the scoring, the pixel decoder's upsample-add and GroupNorm,
// and the masks out. The GEMMs, 3x3 convs and the big self-attentions
// are shared kernels.
//
// Storage f16; math f32; the residual streams f32.

#include <metal_stdlib>
using namespace metal;

typedef half elt;

constant int kGrid = 72;   // the patch grid
constant int kTokN = 72 * 72;
constant int kWin = 24;    // a window's side
constant int kWinTok = kWin * kWin;

// A window-major token's grid row and column.
inline int2 sam3_cell(int t)
{
  const int win = t / kWinTok, l = t - win * kWinTok;
  const int wy = win / 3, wx = win - wy * 3;
  const int ly = l / kWin, lx = l - ly * kWin;
  return int2(wx * kWin + lx, wy * kWin + ly);
}

// erf by Abramowitz and Stegun 7.1.26 (|error| < 1.5e-7): the exact
// GELU's x Phi(x).
inline float sam3_erf(float x)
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

// ---- the picture ----------------------------------------------------------

// The processor's pixel values f32 [3, 1008, 1008] as the patch
// embedding's rows [5184, 640], window-major, each 14 x 14 patch's pixels
// in (c, ky, kx) order (the Conv2d weight's own), columns 588.. zero.
//   0:pv 1:rows   grid (640, 5184)
kernel void sam3_patch_rows(
    const device float* pv   [[buffer(0)]],
    device elt*         rows [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int col = (int)gid.x, t = (int)gid.y;
  if (col >= 640 || t >= kGrid * kGrid) { return; }
  float v = 0.0f;
  if (col < 588) {
    const int c = col / 196, r = col - c * 196;
    const int ky = r / 14, kx = r - ky * 14;
    const int2 g = sam3_cell(t);
    const int y = g.y * 14 + ky, x = g.x * 14 + kx;
    v = pv[(ulong)c * 1008ul * 1008ul + (ulong)y * 1008ul + (ulong)x];
  }
  rows[(ulong)t * 640ul + (ulong)col] = elt(v);
}

// u8 [3, 1008, 1008] -> the processor's pixel values: x / 255 (its
// rescale factor), then (v - 0.5) / 0.5.
//   0:src 1:pv   grid (1008 * 1008 * 3)
kernel void sam3_pixels(
    const device uchar* src [[buffer(0)]],
    device float*       pv  [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= 3u * 1008u * 1008u) { return; }
  const float r = float(src[gid]) * 0.00392156862745098f;
  pv[gid] = (r - 0.5f) / 0.5f;
}

// The stream f32 [5184, D] = the patch embedding [5184, D] + the 24 x 24
// position table tiled (f32 [576, D]).
//   0:pe 1:pos 2:x 3:D   grid (D, 5184)
kernel void sam3_embed(
    const device elt*   pe  [[buffer(0)]],
    const device float* pos [[buffer(1)]],
    device float*       x   [[buffer(2)]],
    constant int&       D   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, t = (int)gid.y;
  if (c >= D || t >= kGrid * kGrid) { return; }
  const int2 g = sam3_cell(t);
  const int p = (g.y % kWin) * kWin + (g.x % kWin);
  x[(ulong)t * (ulong)D + (ulong)c] =
      float(pe[(ulong)t * (ulong)D + (ulong)c]) + pos[(ulong)p * (ulong)D +
                                                      (ulong)c];
}

// ---- the token stream -----------------------------------------------------

// LayerNorm of rows of D (x f32 or f16 by x32; y likewise), mean and
// variance in two passes, w / b f32.
//   0:x 1:w 2:b 3:y 4:D 5:eps 6:x32 7:y32   grid (256, rows) tg 256
kernel void sam3_ln(
    const device uchar* xb  [[buffer(0)]],
    const device float* w   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device uchar*       yb  [[buffer(3)]],
    constant int&       D   [[buffer(4)]],
    constant float&     eps [[buffer(5)]],
    constant int&       x32 [[buffer(6)]],
    constant int&       y32 [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sid  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const ulong r0 = (ulong)tg.y * (ulong)D;
  const device float* xf = (const device float*)xb + r0;
  const device elt* xh = (const device elt*)xb + r0;
  auto at = [&](int c) { return x32 != 0 ? xf[c] : float(xh[c]); };
  float s = 0.0f;
  for (int c = (int)lid; c < D; c += 256) { s += at(c); }
  s = simd_sum(s);
  if (lane == 0) { part[sid] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) { tot += part[i]; }
  const float mean = tot / (float)D;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (int c = (int)lid; c < D; c += 256) {
    const float d = at(c) - mean;
    q += d * d;
  }
  q = simd_sum(q);
  if (lane == 0) { part[sid] = q; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vt = 0.0f;
  for (int i = 0; i < 8; ++i) { vt += part[i]; }
  const float r = rsqrt(vt / (float)D + eps);
  device float* yf = (device float*)yb + r0;
  device elt* yh = (device elt*)yb + r0;
  for (int c = (int)lid; c < D; c += 256) {
    const float v = (at(c) - mean) * r * w[c] + b[c];
    if (y32 != 0) {
      yf[c] = v;
    } else {
      yh[c] = elt(v);
    }
  }
}

// The residual add and the next LayerNorm in one pass (the ViT's x f32
// += y f16, then y16 = ln(x)): each thread keeps its D / 256 values of
// the row in registers, so x is read once and written once. The same f32
// sum, mean and variance in the same order as sam3_add then sam3_ln --
// bit for bit. D <= 2048.
//   0:x 1:y 2:w 3:b 4:n 5:D 6:eps   grid (256, rows) tg 256
kernel void sam3_add_ln(
    device float*       x   [[buffer(0)]],
    const device elt*   y   [[buffer(1)]],
    const device float* w   [[buffer(2)]],
    const device float* b   [[buffer(3)]],
    device elt*         n   [[buffer(4)]],
    constant int&       D   [[buffer(5)]],
    constant float&     eps [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sid  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const ulong r0 = (ulong)tg.y * (ulong)D;
  device float* xr = x + r0;
  const device elt* yr = y + r0;
  float v[8];
  float s = 0.0f;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; ++k) {
    const int c = (int)lid + k * 256;
    if (c < D) {
      v[k] = xr[c] + float(yr[c]);
      xr[c] = v[k];
      s += v[k];
    } else {
      v[k] = 0.0f;
    }
  }
  s = simd_sum(s);
  if (lane == 0) { part[sid] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) { tot += part[i]; }
  const float mean = tot / (float)D;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; ++k) {
    const int c = (int)lid + k * 256;
    if (c < D) {
      const float d = v[k] - mean;
      q += d * d;
    }
  }
  q = simd_sum(q);
  if (lane == 0) { part[sid] = q; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vt = 0.0f;
  for (int i = 0; i < 8; ++i) { vt += part[i]; }
  const float r = rsqrt(vt / (float)D + eps);
  device elt* nr = n + r0;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; ++k) {
    const int c = (int)lid + k * 256;
    if (c < D) { nr[c] = elt((v[k] - mean) * r * w[c] + b[c]); }
  }
}

// The ViT's axial rope on q and k in place: rows of q|k|v [T, 3 D], 16
// heads of 64; pairs (2j, 2j + 1) rotated by the table's angle at the
// token's position -- `global` 0 its place in its window (table [576,
// 64]), 1 its grid cell row-major (table [5184, 64]). f32, rounded once.
//   0:qkv 1:cos 2:sin 3:D 4:global   grid (32, 2 * heads, T)
kernel void sam3_rope(
    device elt*         qkv    [[buffer(0)]],
    const device float* cs     [[buffer(1)]],
    const device float* sn     [[buffer(2)]],
    constant int&       D      [[buffer(3)]],
    constant int&       global [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int p = (int)gid.x, hh = (int)gid.y, t = (int)gid.z;
  const int heads = D / 64;
  if (p >= 32 || hh >= 2 * heads) { return; }
  int idx;
  if (global != 0) {
    const int2 g = sam3_cell(t);
    idx = g.y * kGrid + g.x;
  } else {
    idx = t % kWinTok;
  }
  const int which = hh / heads, h = hh - which * heads;
  device elt* v = qkv + (ulong)t * (ulong)(3 * D) + (ulong)(which * D) +
                  (ulong)(h * 64);
  const int i = 2 * p;
  const float x0 = float(v[i]), x1 = float(v[i + 1]);
  const float c0 = cs[idx * 64 + i], s0 = sn[idx * 64 + i];
  const float c1 = cs[idx * 64 + i + 1], s1 = sn[idx * 64 + i + 1];
  v[i] = elt(x0 * c0 - x1 * s0);
  v[i + 1] = elt(x1 * c1 + x0 * s1);
}

// x f32 += y (f16).
//   0:x 1:y 2:n   grid (n)
kernel void sam3_add(
    device float*     x [[buffer(0)]],
    const device elt* y [[buffer(1)]],
    constant uint&    n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[gid] += float(y[gid]);
}

// x f32 = y (f16).
//   0:y 1:x 2:n   grid (n)
kernel void sam3_widen(
    const device elt* y [[buffer(0)]],
    device float*     x [[buffer(1)]],
    constant uint&    n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[gid] = float(y[gid]);
}

// dst f32 = src f32.
//   0:src 1:dst 2:n   grid (n)
kernel void sam3_copy32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  dst[gid] = src[gid];
}

// out f16 = a (f32 when a32, else f16) + b (f16; none when hasb 0).
//   0:a 1:b 2:out 3:n 4:a32 5:hasb   grid (n)
kernel void sam3_cvt(
    const device uchar* ab   [[buffer(0)]],
    const device elt*   b    [[buffer(1)]],
    device elt*         out  [[buffer(2)]],
    constant uint&      n    [[buffer(3)]],
    constant int&       a32  [[buffer(4)]],
    constant int&       hasb [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  float v = a32 != 0 ? ((const device float*)ab)[gid]
                     : float(((const device elt*)ab)[gid]);
  if (hasb != 0) { v += float(b[gid]); }
  out[gid] = elt(v);
}

// y[r, c] += b[c] over the rows the grid spans (y and b at their
// offsets): the ANE's q / k / v rows, whose matmul takes no bias.
//   0:y 1:b 2:N 3:rows   grid (N, rows)
kernel void sam3_bias_rows(
    device elt*       y    [[buffer(0)]],
    const device elt* b    [[buffer(1)]],
    constant uint&    N    [[buffer(2)]],
    constant uint&    rows [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= N || gid.y >= rows) { return; }
  device elt* p = y + (ulong)gid.y * N + gid.x;
  *p = elt(float(*p) + float(b[gid.x]));
}

// In place: mode 0 GELU (exact, erf), 1 ReLU.
//   0:x 1:n 2:mode   grid (n)
kernel void sam3_act(
    device elt*    x    [[buffer(0)]],
    constant uint& n    [[buffer(1)]],
    constant int&  mode [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = float(x[gid]);
  float r;
  if (mode == 0) {
    r = 0.5f * v * (1.0f + sam3_erf(v * 0.70710678118654752f));
  } else {
    r = max(v, 0.0f);
  }
  x[gid] = elt(r);
}

// The window-major stream f32 [5184, D] row-major as f16 [72, 72, D].
//   0:x 1:out 2:D   grid (D, 5184)
kernel void sam3_raster(
    const device float* x   [[buffer(0)]],
    device elt*         out [[buffer(1)]],
    constant int&       D   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, t = (int)gid.y;
  if (c >= D || t >= kGrid * kGrid) { return; }
  const int2 g = sam3_cell(t);
  out[(ulong)(g.y * kGrid + g.x) * (ulong)D + (ulong)c] =
      elt(x[(ulong)t * (ulong)D + (ulong)c]);
}

// A transposed conv (2 x 2, stride 2) from its GEMM [H W, 4 Cout] (rows
// (a, b, co)) to [2H, 2W, Cout], + bias (f32), GELU when gelu.
//   0:y 1:b 2:out 3:H 4:W 5:C 6:gelu   grid (C, 2W, 2H)
kernel void sam3_deconv(
    const device elt*   y    [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device elt*         out  [[buffer(2)]],
    constant int&       H    [[buffer(3)]],
    constant int&       W    [[buffer(4)]],
    constant int&       C    [[buffer(5)]],
    constant int&       gelu [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, ox = (int)gid.y, oy = (int)gid.z;
  if (c >= C || ox >= 2 * W || oy >= 2 * H) { return; }
  const int iy = oy >> 1, ix = ox >> 1, a = oy & 1, b = ox & 1;
  float v = float(y[((ulong)iy * (ulong)W + (ulong)ix) * (ulong)(4 * C) +
                    (ulong)((a * 2 + b) * C + c)]) + bias[c];
  if (gelu != 0) {
    v = 0.5f * v * (1.0f + sam3_erf(v * 0.70710678118654752f));
  }
  out[((ulong)oy * (ulong)(2 * W) + (ulong)ox) * (ulong)C + (ulong)c] =
      elt(v);
}

// ---- text -----------------------------------------------------------------

// x f32 [32, D] = token table (f16) [id] + position (f32).
//   0:ids 1:tab 2:pos 3:x 4:D   grid (D, 32)
kernel void sam3_text_embed(
    const device int*   ids [[buffer(0)]],
    const device elt*   tab [[buffer(1)]],
    const device float* pos [[buffer(2)]],
    device float*       x   [[buffer(3)]],
    constant int&       D   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, t = (int)gid.y;
  if (c >= D || t >= 32) { return; }
  x[t * D + c] = float(tab[(ulong)ids[t] * (ulong)D + (ulong)c]) +
                 pos[t * D + c];
}

// ---- the small attention --------------------------------------------------

// One simdgroup a (query, head): each lane walks keys lane, lane + 32, ...
// with its own online softmax and output, merged across the lanes at the
// end. Keys j < nk count when j < valid (and j <= query under causal);
// bias 1 adds the decoder's box bias (query row r > 0: its box r - 1,
// key j at row j / 72, column j % 72; tables [Q, 72, heads] f32).
//   0:q 1:k 2:v 3:o 4:by 5:bx 6:qrow 7:krow 8:orow 9:nq 10:nk 11:valid
//   12:heads 13:causal 14:bias 15:scale
//   grid (32, nq, heads) tg (32, 4, 1)
template <int D>
inline void sam3_attn_impl(
    const device elt* q, const device elt* k, const device elt* v,
    device elt* o, const device float* by, const device float* bx,
    int qrow, int krow, int orow, int nq, int nk, int valid, int heads,
    int causal, int bias, float scale, uint3 gid, uint lane)
{
  const int r = (int)gid.y, h = (int)gid.z;
  if (r >= nq || h >= heads) { return; }
  float qv[D];
  const device elt* qp = q + (ulong)r * (ulong)qrow + (ulong)(h * D);
  for (int d = 0; d < D; ++d) { qv[d] = float(qp[d]) * scale; }
  float acc[D];
  for (int d = 0; d < D; ++d) { acc[d] = 0.0f; }
  float m = -INFINITY, l = 0.0f;
  int lim = min(nk, valid);
  if (causal != 0) { lim = min(lim, r + 1); }
  for (int j = (int)lane; j < lim; j += 32) {
    const device elt* kp = k + (ulong)j * (ulong)krow + (ulong)(h * D);
    float s = 0.0f;
    for (int d = 0; d < D; ++d) { s += qv[d] * float(kp[d]); }
    if (bias != 0 && r > 0) {
      const int ky = j / kGrid, kx = j - ky * kGrid;
      const ulong base = (ulong)(r - 1) * (ulong)kGrid;
      s += by[(base + (ulong)ky) * (ulong)heads + (ulong)h] +
           bx[(base + (ulong)kx) * (ulong)heads + (ulong)h];
    }
    const float mn = max(m, s);
    const float f = exp(m - mn), p = exp(s - mn);
    l = l * f + p;
    const device elt* vp = v + (ulong)j * (ulong)krow + (ulong)(h * D);
    for (int d = 0; d < D; ++d) { acc[d] = acc[d] * f + p * float(vp[d]); }
    m = mn;
  }
  const float M = simd_max(m);
  const float f = m == -INFINITY ? 0.0f : exp(m - M);
  const float L = simd_sum(l * f);
  device elt* op = o + (ulong)r * (ulong)orow + (ulong)(h * D);
  for (int d = 0; d < D; ++d) {
    const float s = simd_sum(acc[d] * f);
    if ((int)lane == (d & 31)) { op[d] = elt(s / L); }
  }
}

#define SAM3_ATTN(NAME, DIM)                                              \
  kernel void NAME(                                                       \
      const device elt* q [[buffer(0)]], const device elt* k [[buffer(1)]], \
      const device elt* v [[buffer(2)]], device elt* o [[buffer(3)]],     \
      const device float* by [[buffer(4)]],                               \
      const device float* bx [[buffer(5)]],                               \
      constant int& qrow [[buffer(6)]], constant int& krow [[buffer(7)]], \
      constant int& orow [[buffer(8)]], constant int& nq [[buffer(9)]],   \
      constant int& nk [[buffer(10)]], constant int& valid [[buffer(11)]], \
      constant int& heads [[buffer(12)]],                                 \
      constant int& causal [[buffer(13)]],                                \
      constant int& bias [[buffer(14)]],                                  \
      constant float& scale [[buffer(15)]],                               \
      uint3 gid [[thread_position_in_grid]],                              \
      uint lane [[thread_index_in_simdgroup]])                            \
  {                                                                       \
    sam3_attn_impl<DIM>(q, k, v, o, by, bx, qrow, krow, orow, nq, nk,     \
                        valid, heads, causal, bias, scale, gid, lane);    \
  }

SAM3_ATTN(sam3_attn16, 16)
SAM3_ATTN(sam3_attn32, 32)
SAM3_ATTN(sam3_attn64, 64)

// ---- the decoder ----------------------------------------------------------

// Each query's box (cxcywh, f32 [200, 4]) as its sine embedding f16
// [200, 512]: (y, x, w, h), 128 each, interleaved sin / cos of
// v 2 pi / 10000^(2 floor(k / 2) / 128).
//   0:ref 1:out 2:n   grid (512, n)
kernel void sam3_box_sine(
    const device float* ref [[buffer(0)]],
    device elt*         out [[buffer(1)]],
    constant int&       n   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, q = (int)gid.y;
  if (c >= 512 || q >= n) { return; }
  const int part = c >> 7, k = c & 127;
  // (y, x, w, h) <- box (cx, cy, w, h)
  const int src = part == 0 ? 1 : part == 1 ? 0 : part;
  const float e = (float)(2 * (k >> 1)) / 128.0f;
  const float dim_t = precise::pow(10000.0f, e);
  const float val = ref[q * 4 + src] * 6.283185307179586f / dim_t;
  out[q * 512 + c] = elt((k & 1) == 0 ? precise::sin(val)
                                      : precise::cos(val));
}

// The box-relative bias's tables: for each query and each grid row
// (axis 1) / column (axis 0), the two deltas to the box's edges, each
// sign(8 d) log2(|8 d| + 1) / 3, through the MLP 2 -> 256 (ReLU) -> 8.
// `mlp` f32 packed: W1 [256, 2], b1 [256], W2 [8, 256], b2 [8], x then y.
//   0:ref 1:mlpx 2:mlpy 3:bx 4:by 5:n   grid (72, n, 2)
kernel void sam3_rpb(
    const device float* ref  [[buffer(0)]],
    const device float* mlpx [[buffer(1)]],
    const device float* mlpy [[buffer(2)]],
    device float*       bx   [[buffer(3)]],
    device float*       by   [[buffer(4)]],
    constant int&       n    [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int i = (int)gid.x, q = (int)gid.y, axis = (int)gid.z;
  if (i >= kGrid || q >= n) { return; }
  const float cx = ref[q * 4], cy = ref[q * 4 + 1];
  const float bw = ref[q * 4 + 2], bh = ref[q * 4 + 3];
  float lo, hi;
  if (axis == 0) {
    lo = cx - 0.5f * bw;
    hi = cx + 0.5f * bw;
  } else {
    lo = cy - 0.5f * bh;
    hi = cy + 0.5f * bh;
  }
  const float coord = (float)i / (float)kGrid;
  float d[2] = {(coord - lo) * 8.0f, (coord - hi) * 8.0f};
  for (int j = 0; j < 2; ++j) {
    d[j] = sign(d[j]) * precise::log2(fabs(d[j]) + 1.0f) / 3.0f;
  }
  const device float* m = axis == 0 ? mlpx : mlpy;
  const device float* w1 = m;
  const device float* b1 = m + 512;
  const device float* w2 = m + 768;
  const device float* b2 = m + 768 + 2048;
  float out[8];
  for (int h = 0; h < 8; ++h) { out[h] = b2[h]; }
  for (int u = 0; u < 256; ++u) {
    const float hid = max(w1[u * 2] * d[0] + w1[u * 2 + 1] * d[1] + b1[u],
                          0.0f);
    for (int h = 0; h < 8; ++h) { out[h] += w2[h * 256 + u] * hid; }
  }
  device float* t = axis == 0 ? bx : by;
  for (int h = 0; h < 8; ++h) {
    t[((ulong)q * (ulong)kGrid + (ulong)i) * 8ul + (ulong)h] = out[h];
  }
}

// The boxes refined: ref = sigmoid(delta + inverse_sigmoid(ref)), the
// inverse clamped at 1e-3 as the release's.
//   0:ref 1:delta 2:n   grid (4, n)
kernel void sam3_refine(
    device float*       ref   [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    constant int&       n     [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
  if ((int)gid.y >= n || gid.x >= 4u) { return; }
  const int i = (int)gid.y * 4 + (int)gid.x;
  const float x = clamp(ref[i], 0.0f, 1.0f);
  const float inv = precise::log(max(x, 1e-3f) / max(1.0f - x, 1e-3f));
  const float z = delta[i] + inv;
  ref[i] = 1.0f / (1.0f + precise::exp(-z));
}

// y f32 [M, N] = x [M, K] (f32 when x32, else f16) W^T (f32 [N, K]) + b,
// ReLU when relu. A few columns or rows: one thread an output.
//   0:x 1:w 2:b 3:y 4:M 5:N 6:K 7:x32 8:relu   grid (N, M)
kernel void sam3_small_linear(
    const device uchar* xb   [[buffer(0)]],
    const device float* w    [[buffer(1)]],
    const device float* b    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant int&       M    [[buffer(4)]],
    constant int&       N    [[buffer(5)]],
    constant int&       K    [[buffer(6)]],
    constant int&       x32  [[buffer(7)]],
    constant int&       relu [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= N || r >= M) { return; }
  const device float* xf = (const device float*)xb + (ulong)r * (ulong)K;
  const device elt* xh = (const device elt*)xb + (ulong)r * (ulong)K;
  const device float* wr = w + (ulong)c * (ulong)K;
  float s = b[c];
  for (int k = 0; k < K; ++k) {
    s += (x32 != 0 ? xf[k] : float(xh[k])) * wr[k];
  }
  if (relu != 0) { s = max(s, 0.0f); }
  y[r * N + c] = s;
}

// The prompt's features (f16 [rows, D]) averaged over the first `valid`
// rows, f32 [D].
//   0:x 1:out 2:D 3:valid   grid (D)
kernel void sam3_pool(
    const device elt* x     [[buffer(0)]],
    device float*     out   [[buffer(1)]],
    constant int&     D     [[buffer(2)]],
    constant int&     valid [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if ((int)gid >= D) { return; }
  float s = 0.0f;
  for (int r = 0; r < valid; ++r) { s += float(x[r * D + (int)gid]); }
  out[gid] = s / (float)max(valid, 1);
}

// Each query's logit: its projection (f16 [n, D]) . the prompt's (f32
// [D]) / sqrt(D), clamped to +-12.
//   0:pq 1:pt 2:out 3:n 4:D   grid (32, n) tg (32, 1, 1)
kernel void sam3_score(
    const device elt*   pq  [[buffer(0)]],
    const device float* pt  [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant int&       n   [[buffer(3)]],
    constant int&       D   [[buffer(4)]],
    uint2 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
  const int q = (int)gid.y;
  if (q >= n) { return; }
  float s = 0.0f;
  for (int c = (int)lane; c < D; c += 32) {
    s += float(pq[q * D + c]) * pt[c];
  }
  s = simd_sum(s);
  if (lane == 0) {
    out[q] = clamp(s * rsqrt((float)D), -12.0f, 12.0f);
  }
}

// ---- the pixel decoder ----------------------------------------------------

// out [2h, 2w, C] = nearest 2x of prev [h, w, C] + feat [2h, 2w, C]; prev
// f32 when p32, else f16.
//   0:prev 1:feat 2:out 3:h 4:w 5:C 6:p32   grid (C, 2w, 2h)
kernel void sam3_up_add(
    const device uchar* pb   [[buffer(0)]],
    const device elt*   feat [[buffer(1)]],
    device elt*         out  [[buffer(2)]],
    constant int&       h    [[buffer(3)]],
    constant int&       w    [[buffer(4)]],
    constant int&       C    [[buffer(5)]],
    constant int&       p32  [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, x = (int)gid.y, y = (int)gid.z;
  if (c >= C || x >= 2 * w || y >= 2 * h) { return; }
  const ulong s = ((ulong)(y >> 1) * (ulong)w + (ulong)(x >> 1)) *
                      (ulong)C + (ulong)c;
  const float a = p32 != 0 ? ((const device float*)pb)[s]
                           : float(((const device elt*)pb)[s]);
  const ulong d = ((ulong)y * (ulong)(2 * w) + (ulong)x) * (ulong)C +
                  (ulong)c;
  out[d] = elt(a + float(feat[d]));
}

// GroupNorm's partials over x f16 [N, C] (G groups of C / G channels):
// mode 0 each (group, chunk)'s sum, mode 1 its sum of squared deviations
// from the group's mean (stats[g]).
//   0:x 1:stats 2:part 3:N 4:C 5:G 6:chunk 7:mode
//   grid (256, chunks, G) tg 256
kernel void sam3_gn_part(
    const device elt*   x     [[buffer(0)]],
    const device float* stats [[buffer(1)]],
    device float*       part  [[buffer(2)]],
    constant int&       N     [[buffer(3)]],
    constant int&       C     [[buffer(4)]],
    constant int&       G     [[buffer(5)]],
    constant int&       chunk [[buffer(6)]],
    constant int&       mode  [[buffer(7)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sid  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float red[8];
  const int g = (int)tg.z, ch = (int)tg.y, cg = C / G;
  const int r0 = ch * chunk, r1 = min(r0 + chunk, N);
  const float mean = mode != 0 ? stats[g * 2] : 0.0f;
  float s = 0.0f;
  const int n = (r1 - r0) * cg;
  for (int e = (int)lid; e < n; e += 256) {
    const int r = r0 + e / cg, c = g * cg + e % cg;
    const float v = float(x[(ulong)r * (ulong)C + (ulong)c]);
    s += mode != 0 ? (v - mean) * (v - mean) : v;
  }
  s = simd_sum(s);
  if (lane == 0) { red[sid] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += red[i]; }
    part[g * (int)((N + chunk - 1) / chunk) + ch] = t;
  }
}

// The partials reduced in order: mode 0 stats[g].x = the mean, mode 1
// stats[g].y = rsqrt(variance + eps).
//   0:part 1:stats 2:chunks 3:count 4:mode 5:eps   grid (G)
kernel void sam3_gn_stats(
    const device float* part   [[buffer(0)]],
    device float*       stats  [[buffer(1)]],
    constant int&       chunks [[buffer(2)]],
    constant float&     count  [[buffer(3)]],
    constant int&       mode   [[buffer(4)]],
    constant float&     eps    [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  const int g = (int)gid;
  float t = 0.0f;
  for (int i = 0; i < chunks; ++i) { t += part[g * chunks + i]; }
  if (mode == 0) {
    stats[g * 2] = t / count;
  } else {
    stats[g * 2 + 1] = rsqrt(t / count + eps);
  }
}

// GroupNorm applied in place, then ReLU.
//   0:x 1:stats 2:w 3:b 4:N 5:C 6:G   grid (C, N)
kernel void sam3_gn_apply(
    device elt*         x     [[buffer(0)]],
    const device float* stats [[buffer(1)]],
    const device float* w     [[buffer(2)]],
    const device float* b     [[buffer(3)]],
    constant int&       N     [[buffer(4)]],
    constant int&       C     [[buffer(5)]],
    constant int&       G     [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C || r >= N) { return; }
  const int g = c / (C / G);
  const ulong i = (ulong)r * (ulong)C + (ulong)c;
  const float v = (float(x[i]) - stats[g * 2]) * stats[g * 2 + 1] * w[c] +
                  b[c];
  x[i] = elt(max(v, 0.0f));
}

// ---- the masks ------------------------------------------------------------

// Mask logits [288 * 288, np] (pixel-major) -> probabilities f32 [n, h,
// w]: sigmoid at 288 x 288, then bilinear (align_corners False) to h x w.
// Plane i is query picks[i].
//   0:mlog 1:out 2:np 3:h 4:w 5:picks   grid (w, h, n)
kernel void sam3_mask_out(
    const device elt* mlog  [[buffer(0)]],
    device float*     out   [[buffer(1)]],
    constant int&     np    [[buffer(2)]],
    constant int&     h     [[buffer(3)]],
    constant int&     w     [[buffer(4)]],
    const device int* picks [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y, i = (int)gid.z;
  const int m = picks[i];
  if (x >= w || y >= h) { return; }
  const int S = 288;
  const float sx = (float)S / (float)w, sy = (float)S / (float)h;
  const float fx = max(sx * ((float)x + 0.5f) - 0.5f, 0.0f);
  const float fy = max(sy * ((float)y + 0.5f) - 0.5f, 0.0f);
  const int x0 = (int)fx, y0 = (int)fy;
  const int x1 = x0 + (x0 < S - 1 ? 1 : 0), y1 = y0 + (y0 < S - 1 ? 1 : 0);
  const float lx = fx - (float)x0, ly = fy - (float)y0;
  auto p = [&](int yy, int xx) {
    const float z = float(mlog[((ulong)yy * (ulong)S + (ulong)xx) *
                                   (ulong)np + (ulong)m]);
    return 1.0f / (1.0f + precise::exp(-z));
  };
  const float v = (1.0f - ly) * ((1.0f - lx) * p(y0, x0) + lx * p(y0, x1)) +
                  ly * ((1.0f - lx) * p(y1, x0) + lx * p(y1, x1));
  out[((ulong)i * (ulong)h + (ulong)y) * (ulong)w + (ulong)x] = v;
}

// ---- the geometry encoder (exemplar boxes) --------------------------------

// torchvision's roi_align (aligned False, sampling ratio adaptive, spatial
// scale 1) over the LayerNorm'd 72 x 72 map (f32 [5184, C] row-major),
// each box xyxy in the map's cells: rows f16 [n, C * 49], each box's
// features in (c, ph, pw) order -- the 7 x 7 conv's weight's own.
//   0:map 1:boxes 2:rows 3:n 4:C   grid (C, 49, n)
kernel void sam3_roi_align(
    const device float* map   [[buffer(0)]],
    const device float* boxes [[buffer(1)]],
    device elt*         rows  [[buffer(2)]],
    constant int&       n     [[buffer(3)]],
    constant int&       C     [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, bin = (int)gid.y, b = (int)gid.z;
  if (c >= C || bin >= 49 || b >= n) { return; }
  const int ph = bin / 7, pw = bin - ph * 7;
  const int H = kGrid, W = kGrid;
  const float x1 = boxes[b * 4], y1 = boxes[b * 4 + 1];
  const float x2 = boxes[b * 4 + 2], y2 = boxes[b * 4 + 3];
  const float rw = max(x2 - x1, 1.0f), rh = max(y2 - y1, 1.0f);
  const float bw = rw / 7.0f, bh = rh / 7.0f;
  const int gw = (int)ceil(rw / 7.0f), gh = (int)ceil(rh / 7.0f);
  const float count = (float)max(gw * gh, 1);
  float acc = 0.0f;
  for (int iy = 0; iy < gh; ++iy) {
    float y = y1 + (float)ph * bh + ((float)iy + 0.5f) * bh / (float)gh;
    for (int ix = 0; ix < gw; ++ix) {
      float x = x1 + (float)pw * bw + ((float)ix + 0.5f) * bw / (float)gw;
      if (y < -1.0f || y > (float)H || x < -1.0f || x > (float)W) {
        continue;
      }
      float yy = y <= 0.0f ? 0.0f : y, xx = x <= 0.0f ? 0.0f : x;
      int yl = (int)yy, xl = (int)xx, yh, xh;
      if (yl >= H - 1) {
        yh = yl = H - 1;
        yy = (float)yl;
      } else {
        yh = yl + 1;
      }
      if (xl >= W - 1) {
        xh = xl = W - 1;
        xx = (float)xl;
      } else {
        xh = xl + 1;
      }
      const float ly = yy - (float)yl, lx = xx - (float)xl;
      const float hy = 1.0f - ly, hx = 1.0f - lx;
      auto v = [&](int r, int q) {
        return map[((ulong)r * (ulong)W + (ulong)q) * (ulong)C + (ulong)c];
      };
      acc += hy * hx * v(yl, xl) + hy * lx * v(yl, xh) +
             ly * hx * v(yh, xl) + ly * lx * v(yh, xh);
    }
  }
  rows[((ulong)b * (ulong)C + (ulong)c) * 49ul + (ulong)bin] =
      elt(acc / count);
}

// The prompt tokens before final_proj: box b (b < n) its direct
// projection + pooled projection (f16) + position projection + its
// label's embedding; row n the CLS token. f16 out.
//   0:dir 1:pool 2:pos 3:labels 4:ltab 5:cls 6:out 7:n 8:C
//   grid (C, n + 1)
kernel void sam3_geo_sum(
    const device float* dir    [[buffer(0)]],
    const device elt*   pool   [[buffer(1)]],
    const device float* pos    [[buffer(2)]],
    const device int*   labels [[buffer(3)]],
    const device float* ltab   [[buffer(4)]],
    const device float* cls    [[buffer(5)]],
    device elt*         out    [[buffer(6)]],
    constant int&       n      [[buffer(7)]],
    constant int&       C      [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C || r > n) { return; }
  float v;
  if (r == n) {
    v = cls[c];
  } else {
    const int i = r * C + c;
    v = dir[i] + float(pool[i]) + pos[i] + ltab[labels[r] * C + c];
  }
  out[r * C + c] = elt(v);
}

// ---- the tracker ----------------------------------------------------------

// The memory attention's axial rope on adjacent pairs, in place: row r
// (from row0, `n` rows of 256) takes token (r mod 5184)'s angles (f32
// [5184, 128]: 64 for x, then 64 for y), each pair (2i, 2i + 1) turned
// in f32 and rounded once.
//   0:x 1:cs 2:sn 3:n   grid (128, n)
kernel void sam3_rope_pair(
    device elt*         x  [[buffer(0)]],
    const device float* cs [[buffer(1)]],
    const device float* sn [[buffer(2)]],
    constant int&       n  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int i = (int)gid.x, r = (int)gid.y;
  if (i >= 128 || r >= n) { return; }
  const int t = r % kTokN;
  const float c = cs[t * 128 + i], s = sn[t * 128 + i];
  device elt* p = x + (ulong)r * 256ul + (ulong)(2 * i);
  const float a = float(p[0]), b = float(p[1]);
  p[0] = elt(a * c - b * s);
  p[1] = elt(b * c + a * s);
}

// The mask a memory is encoded from: column `tok` of the decoder's
// logits (f32 [288 * 288, 4]; -1024 everywhere when `absent`) bilinear to
// 1008 x 1008 and that bilinear to 1152 x 1152 (both align_corners False,
// f32), then binarized (> 0) or sigmoid, x 20 - 10. f16 [1152 * 1152].
//   0:mlog 1:out 2:tok 3:absent 4:binary   grid (1152, 1152)
inline float sam3_lin_sample(float S, float D, int o, thread int& i0,
                             thread int& i1, thread float& l)
{
  const float f = max((S / D) * ((float)o + 0.5f) - 0.5f, 0.0f);
  i0 = (int)f;
  const int n = (int)S;
  i1 = i0 + (i0 < n - 1 ? 1 : 0);
  l = f - (float)i0;
  return f;
}

kernel void sam3_mem_mask(
    const device float* mlog [[buffer(0)]],
    device elt*       out    [[buffer(1)]],
    constant int&     tok    [[buffer(2)]],
    constant int&     absent [[buffer(3)]],
    constant int&     binary [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int X = (int)gid.x, Y = (int)gid.y;
  if (X >= 1152 || Y >= 1152) { return; }
  float v;
  if (absent != 0) {
    v = -1024.0f;
  } else {
    // 1152 <- 1008 <- 288
    auto hi = [&](int yy, int xx) {
      int a0, a1, b0, b1;
      float la, lb;
      sam3_lin_sample(288.0f, 1008.0f, yy, a0, a1, la);
      sam3_lin_sample(288.0f, 1008.0f, xx, b0, b1, lb);
      auto g = [&](int r, int c) {
        return float(mlog[((ulong)r * 288ul + (ulong)c) * 4ul + (ulong)tok]);
      };
      return (1.0f - la) * ((1.0f - lb) * g(a0, b0) + lb * g(a0, b1)) +
             la * ((1.0f - lb) * g(a1, b0) + lb * g(a1, b1));
    };
    int y0, y1, x0, x1;
    float ly, lx;
    sam3_lin_sample(1008.0f, 1152.0f, Y, y0, y1, ly);
    sam3_lin_sample(1008.0f, 1152.0f, X, x0, x1, lx);
    v = (1.0f - ly) * ((1.0f - lx) * hi(y0, x0) + lx * hi(y0, x1)) +
        ly * ((1.0f - lx) * hi(y1, x0) + lx * hi(y1, x1));
  }
  const float m = binary != 0 ? (v > 0.0f ? 1.0f : 0.0f)
                              : 1.0f / (1.0f + precise::exp(-v));
  out[(ulong)Y * 1152ul + (ulong)X] = elt(m * 20.0f - 10.0f);
}

// A 3x3 stride-2 conv (padding 1) over [H, W, Cin] into [H / 2, W / 2,
// Cout]; weights f32 [Cout, Cin, 3, 3] as torch stores them, bias f32.
//   0:x 1:w 2:b 3:y 4:H 5:W 6:Cin 7:Cout   grid (Cout, W / 2, H / 2)
kernel void sam3_conv3s2(
    const device elt*   x    [[buffer(0)]],
    const device float* w    [[buffer(1)]],
    const device float* b    [[buffer(2)]],
    device elt*         y    [[buffer(3)]],
    constant int&       H    [[buffer(4)]],
    constant int&       W    [[buffer(5)]],
    constant int&       Cin  [[buffer(6)]],
    constant int&       Cout [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int co = (int)gid.x, ox = (int)gid.y, oy = (int)gid.z;
  const int OH = H / 2, OW = W / 2;
  if (co >= Cout || ox >= OW || oy >= OH) { return; }
  float s = b[co];
  for (int ky = 0; ky < 3; ++ky) {
    const int iy = 2 * oy + ky - 1;
    if (iy < 0 || iy >= H) { continue; }
    for (int kx = 0; kx < 3; ++kx) {
      const int ix = 2 * ox + kx - 1;
      if (ix < 0 || ix >= W) { continue; }
      const device elt* xp = x + ((ulong)iy * (ulong)W + (ulong)ix) *
                                     (ulong)Cin;
      const device float* wp = w + (ulong)co * (ulong)(Cin * 9) +
                               (ulong)(ky * 3 + kx);
      for (int c = 0; c < Cin; ++c) { s += float(xp[c]) * wp[c * 9]; }
    }
  }
  y[((ulong)oy * (ulong)OW + (ulong)ox) * (ulong)Cout + (ulong)co] = elt(s);
}

// A depthwise 7x7 conv (padding 3) over [H, W, C]; weights f32 [C, 49].
//   0:x 1:w 2:b 3:y 4:H 5:W 6:C   grid (C, W, H)
kernel void sam3_dw7(
    const device elt*   x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* b [[buffer(2)]],
    device elt*         y [[buffer(3)]],
    constant int&       H [[buffer(4)]],
    constant int&       W [[buffer(5)]],
    constant int&       C [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, ox = (int)gid.y, oy = (int)gid.z;
  if (c >= C || ox >= W || oy >= H) { return; }
  float s = b[c];
  for (int ky = 0; ky < 7; ++ky) {
    const int iy = oy + ky - 3;
    if (iy < 0 || iy >= H) { continue; }
    for (int kx = 0; kx < 7; ++kx) {
      const int ix = ox + kx - 3;
      if (ix < 0 || ix >= W) { continue; }
      s += float(x[((ulong)iy * (ulong)W + (ulong)ix) * (ulong)C +
                   (ulong)c]) * w[c * 49 + ky * 7 + kx];
    }
  }
  y[((ulong)oy * (ulong)W + (ulong)ox) * (ulong)C + (ulong)c] = elt(s);
}

// x += scale[c] * y (f16 [n, C]).
//   0:x 1:y 2:scale 3:n 4:C   grid (C, n)
kernel void sam3_scale_add(
    device elt*         x     [[buffer(0)]],
    const device elt*   y     [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    constant int&       n     [[buffer(3)]],
    constant int&       C     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C || r >= n) { return; }
  const ulong i = (ulong)r * (ulong)C + (ulong)c;
  x[i] = elt(float(x[i]) + scale[c] * float(y[i]));
}

// out[r] = table[r mod period] + vec (f16 rows of C; vec f32 [C], or
// none when `has_vec` is 0): mode 0 f16 out, 1 f16 holding the value
// rounded to bf16, 2 f32 out.
//   0:table 1:vec 2:out 3:n 4:C 5:period 6:has_vec 7:mode   grid (C, n)
kernel void sam3_add_vec(
    const device elt*   table   [[buffer(0)]],
    const device float* vec     [[buffer(1)]],
    device uchar*       out     [[buffer(2)]],
    constant int&       n       [[buffer(3)]],
    constant int&       C       [[buffer(4)]],
    constant int&       period  [[buffer(5)]],
    constant int&       has_vec [[buffer(6)]],
    constant int&       mode    [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C || r >= n) { return; }
  float v = float(table[(ulong)(r % period) * (ulong)C + (ulong)c]);
  if (has_vec != 0) { v += vec[c]; }
  const ulong o = (ulong)r * (ulong)C + (ulong)c;
  if (mode == 2) {
    ((device float*)out)[o] = v;
    return;
  }
  if (mode == 1) {
    uint u = as_type<uint>(v);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    v = as_type<float>(u);
  }
  ((device elt*)out)[o] = elt(v);
}

// LayerNorm over a few channels (D <= 64) of f16 rows, one thread a row;
// then exact GELU when gelu.
//   0:x 1:w 2:b 3:y 4:n 5:D 6:eps 7:gelu   grid (n)
kernel void sam3_ln_small(
    const device elt*   x    [[buffer(0)]],
    const device float* w    [[buffer(1)]],
    const device float* b    [[buffer(2)]],
    device elt*         y    [[buffer(3)]],
    constant int&       n    [[buffer(4)]],
    constant int&       D    [[buffer(5)]],
    constant float&     eps  [[buffer(6)]],
    constant int&       gelu [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
  if ((int)gid >= n) { return; }
  const device elt* xp = x + (ulong)gid * (ulong)D;
  float m = 0.0f;
  for (int c = 0; c < D; ++c) { m += float(xp[c]); }
  m /= (float)D;
  float q = 0.0f;
  for (int c = 0; c < D; ++c) {
    const float d = float(xp[c]) - m;
    q += d * d;
  }
  const float rs = rsqrt(q / (float)D + eps);
  device elt* yp = y + (ulong)gid * (ulong)D;
  for (int c = 0; c < D; ++c) {
    float v = (float(xp[c]) - m) * rs * w[c] + b[c];
    if (gelu != 0) {
      v = 0.5f * v * (1.0f + sam3_erf(v * 0.70710678118654752f));
    }
    yp[c] = elt(v);
  }
}

// The single-mask token's stability: how many of column `tok`'s logits
// (f32 [n, 4]) exceed +delta and -delta. counts uint [2], zeroed first.
//   0:mlog 1:counts 2:n 3:tok 4:delta   grid (n)
kernel void sam3_stability(
    const device float*    mlog   [[buffer(0)]],
    device atomic_uint*    counts [[buffer(1)]],
    constant int&          n      [[buffer(2)]],
    constant int&          tok    [[buffer(3)]],
    constant float&        delta  [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
  float v = -INFINITY;
  if ((int)gid < n) { v = float(mlog[(ulong)gid * 4ul + (ulong)tok]); }
  const uint a = simd_sum(v > delta ? 1u : 0u);
  const uint u = simd_sum(v > -delta ? 1u : 0u);
  if (lane == 0) {
    atomic_fetch_add_explicit(&counts[0], a, memory_order_relaxed);
    atomic_fetch_add_explicit(&counts[1], u, memory_order_relaxed);
  }
}

// A tracked object's mask to the picture: column `tok` of the logits
// (f32 [288 * 288, 4]; -1024 when `absent`) bilinear to h x w (the
// processor's post_process_masks), then sigmoid -- > 0.5 exactly where
// the reference's logit is > 0. f32 [h, w] at plane `plane`.
//   0:mlog 1:out 2:tok 3:absent 4:h 5:w 6:plane   grid (w, h)
kernel void sam3_track_out(
    const device float* mlog [[buffer(0)]],
    device float*     out    [[buffer(1)]],
    constant int&     tok    [[buffer(2)]],
    constant int&     absent [[buffer(3)]],
    constant int&     h      [[buffer(4)]],
    constant int&     w      [[buffer(5)]],
    constant int&     plane  [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y;
  if (x >= w || y >= h) { return; }
  float v = -1024.0f;
  if (absent == 0) {
    int y0, y1, x0, x1;
    float ly, lx;
    sam3_lin_sample(288.0f, (float)h, y, y0, y1, ly);
    sam3_lin_sample(288.0f, (float)w, x, x0, x1, lx);
    auto g = [&](int r, int c) {
      return float(mlog[((ulong)r * 288ul + (ulong)c) * 4ul + (ulong)tok]);
    };
    v = (1.0f - ly) * ((1.0f - lx) * g(y0, x0) + lx * g(y0, x1)) +
        ly * ((1.0f - lx) * g(y1, x0) + lx * g(y1, x1));
  }
  out[((ulong)plane * (ulong)h + (ulong)y) * (ulong)w + (ulong)x] =
      1.0f / (1.0f + precise::exp(-v));
}

// y f32 = a (f16) + alpha b (f32).
//   0:a 1:b 2:y 3:n 4:alpha   grid (n)
kernel void sam3_axpy(
    const device elt*   a     [[buffer(0)]],
    const device float* b     [[buffer(1)]],
    device float*       y     [[buffer(2)]],
    constant uint&      n     [[buffer(3)]],
    constant float&     alpha [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  y[gid] = float(a[gid]) + alpha * b[gid];
}

// ---- text tracking ---------------------------------------------------------

// A 288 x 288 mask logit plane (f32) read bilinearly at (yy, xx) of a
// side-S grid (align_corners false).
static inline float sam3_plane_at(const device float* p, float S, int yy,
                                  int xx)
{
  int y0, y1, x0, x1;
  float ly, lx;
  sam3_lin_sample(288.0f, S, yy, y0, y1, ly);
  sam3_lin_sample(288.0f, S, xx, x0, x1, lx);
  auto g = [&](int r, int c) { return p[(ulong)r * 288ul + (ulong)c]; };
  return (1.0f - ly) * ((1.0f - lx) * g(y0, x0) + lx * g(y0, x1)) +
         ly * ((1.0f - lx) * g(y1, x0) + lx * g(y1, x1));
}

// The memory encoder's input from a 288 logit plane: resized straight to
// 1152, sigmoid, * 20 - 10.
//   0:plane 1:out   grid (1152, 1152)
kernel void sam3_mem_mask288(
    const device float* plane [[buffer(0)]],
    device elt*         out   [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int X = (int)gid.x, Y = (int)gid.y;
  if (X >= 1152 || Y >= 1152) { return; }
  const float v = sam3_plane_at(plane, 1152.0f, Y, X);
  const float m = 1.0f / (1.0f + precise::exp(-v));
  out[(ulong)Y * 1152ul + (ulong)X] = elt(m * 20.0f - 10.0f);
}

// A binary 288 mask (0 / 1) as the tracker takes a mask input: resized to
// 1008, fractional at its edges (the session holds it in floats).
static inline float sam3_in1008(const device float* b, int yy, int xx)
{
  return sam3_plane_at(b, 1008.0f, yy, xx);
}

// Its memory input: +-10 at 1008, resized to 1152, binarized, * 20 - 10.
//   0:b 1:out   grid (1152, 1152)
kernel void sam3_mask_in_mem(
    const device float* b   [[buffer(0)]],
    device elt*         out [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int X = (int)gid.x, Y = (int)gid.y;
  if (X >= 1152 || Y >= 1152) { return; }
  int y0, y1, x0, x1;
  float ly, lx;
  sam3_lin_sample(1008.0f, 1152.0f, Y, y0, y1, ly);
  sam3_lin_sample(1008.0f, 1152.0f, X, x0, x1, lx);
  auto g = [&](int r, int c) { return sam3_in1008(b, r, c) * 20.0f - 10.0f; };
  const float v = (1.0f - ly) * ((1.0f - lx) * g(y0, x0) + lx * g(y0, x1)) +
                  ly * ((1.0f - lx) * g(y1, x0) + lx * g(y1, x1));
  out[(ulong)Y * 1152ul + (ulong)X] = elt(v > 0.0f ? 10.0f : -10.0f);
}

// mask_downsample: a 4x4 stride-4 conv (1 -> 1) over the 1008 mask.
//   0:b 1:w (16) 2:bias 3:out f32 [252, 252]   grid (252, 252)
kernel void sam3_mask_ds(
    const device float* b    [[buffer(0)]],
    const device float* w    [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device float*       out  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int X = (int)gid.x, Y = (int)gid.y;
  if (X >= 252 || Y >= 252) { return; }
  float a = bias[0];
  for (int ky = 0; ky < 4; ++ky) {
    for (int kx = 0; kx < 4; ++kx) {
      a += w[ky * 4 + kx] * sam3_in1008(b, 4 * Y + ky, 4 * X + kx);
    }
  }
  out[(ulong)Y * 252ul + (ulong)X] = a;
}

static inline float sam3_gelu_erf(float x)
{
  return 0.5f * x * (1.0f + sam3_erf(x * 0.7071067811865476f));
}

// The prompt encoder's mask embedding, its convs: the 252 plane resized to
// 288, conv 2x2/2 (1 -> 4), LN, GELU, conv 2x2/2 (4 -> 16), LN, GELU --
// the 16 channels a 72 x 72 position.
//   0:ds 1:w1 [4,1,2,2] 2:b1 3:ln1w 4:ln1b 5:w2 [16,4,2,2] 6:b2 7:ln2w
//   8:ln2b 9:out f32 [5184, 16]   grid (72, 72)
kernel void sam3_mask_embed_a(
    const device float* ds   [[buffer(0)]],
    const device float* w1   [[buffer(1)]],
    const device float* b1   [[buffer(2)]],
    const device float* l1w  [[buffer(3)]],
    const device float* l1b  [[buffer(4)]],
    const device float* w2   [[buffer(5)]],
    const device float* b2   [[buffer(6)]],
    const device float* l2w  [[buffer(7)]],
    const device float* l2b  [[buffer(8)]],
    device float*       out  [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int X = (int)gid.x, Y = (int)gid.y;
  if (X >= 72 || Y >= 72) { return; }
  auto at288 = [&](int yy, int xx) {
    int y0, y1, x0, x1;
    float ly, lx;
    sam3_lin_sample(252.0f, 288.0f, yy, y0, y1, ly);
    sam3_lin_sample(252.0f, 288.0f, xx, x0, x1, lx);
    auto g = [&](int r, int c) { return ds[(ulong)r * 252ul + (ulong)c]; };
    return (1.0f - ly) * ((1.0f - lx) * g(y0, x0) + lx * g(y0, x1)) +
           ly * ((1.0f - lx) * g(y1, x0) + lx * g(y1, x1));
  };
  float acc[16];
  for (int o = 0; o < 16; ++o) { acc[o] = b2[o]; }
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      const int u = 2 * Y + dy, v = 2 * X + dx;   // the 144 grid
      float h[4];
      for (int c = 0; c < 4; ++c) {
        float a = b1[c];
        for (int ey = 0; ey < 2; ++ey) {
          for (int ex = 0; ex < 2; ++ex) {
            a += w1[c * 4 + ey * 2 + ex] * at288(2 * u + ey, 2 * v + ex);
          }
        }
        h[c] = a;
      }
      float mu = 0.0f, var = 0.0f;
      for (int c = 0; c < 4; ++c) { mu += h[c]; }
      mu *= 0.25f;
      for (int c = 0; c < 4; ++c) { var += (h[c] - mu) * (h[c] - mu); }
      var *= 0.25f;
      const float r = 1.0f / precise::sqrt(var + 1e-6f);
      for (int c = 0; c < 4; ++c) {
        h[c] = sam3_gelu_erf((h[c] - mu) * r * l1w[c] + l1b[c]);
      }
      for (int o = 0; o < 16; ++o) {
        for (int c = 0; c < 4; ++c) {
          acc[o] += w2[((o * 4 + c) * 2 + dy) * 2 + dx] * h[c];
        }
      }
    }
  }
  float mu = 0.0f, var = 0.0f;
  for (int o = 0; o < 16; ++o) { mu += acc[o]; }
  mu *= 1.0f / 16.0f;
  for (int o = 0; o < 16; ++o) { var += (acc[o] - mu) * (acc[o] - mu); }
  var *= 1.0f / 16.0f;
  const float r = 1.0f / precise::sqrt(var + 1e-6f);
  const ulong base = ((ulong)Y * 72ul + (ulong)X) * 16ul;
  for (int o = 0; o < 16; ++o) {
    out[base + (ulong)o] = sam3_gelu_erf((acc[o] - mu) * r * l2w[o] + l2b[o]);
  }
}

// ... its 1x1 conv (16 -> 256), added to the frame's features: the mask
// decoder's image input, f32.
//   0:h16 1:w3 [256,16] 2:b3 3:feat (elt [5184, 256]) 4:out f32
//   grid (256, 5184)
kernel void sam3_mask_embed_b(
    const device float* h16  [[buffer(0)]],
    const device float* w3   [[buffer(1)]],
    const device float* b3   [[buffer(2)]],
    const device elt*   feat [[buffer(3)]],
    device float*       out  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, p = (int)gid.y;
  if (c >= 256 || p >= 5184) { return; }
  float a = b3[c];
  for (int k = 0; k < 16; ++k) {
    a += w3[c * 16 + k] * h16[(ulong)p * 16ul + (ulong)k];
  }
  const ulong o = (ulong)p * 256ul + (ulong)c;
  out[o] = float(feat[o]) + a;
}

// Logit planes [m, 288, 288] to binary f32 masks [m, h, w] (bilinear,
// > 0).
//   0:planes 1:out 2:h 3:w   grid (w, h, m)
kernel void sam3_plane_out(
    const device float* planes [[buffer(0)]],
    device float*       out    [[buffer(1)]],
    constant int&       h      [[buffer(2)]],
    constant int&       w      [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y, i = (int)gid.z;
  if (x >= w || y >= h) { return; }
  int y0, y1, x0, x1;
  float ly, lx;
  sam3_lin_sample(288.0f, (float)h, y, y0, y1, ly);
  sam3_lin_sample(288.0f, (float)w, x, x0, x1, lx);
  const device float* p = planes + (ulong)i * 82944ul;
  auto g = [&](int r, int c) { return p[(ulong)r * 288ul + (ulong)c]; };
  const float v = (1.0f - ly) * ((1.0f - lx) * g(y0, x0) + lx * g(y0, x1)) +
                  ly * ((1.0f - lx) * g(y1, x0) + lx * g(y1, x1));
  out[((ulong)i * (ulong)h + (ulong)y) * (ulong)w + (ulong)x] =
      v > 0.0f ? 1.0f : 0.0f;
}
