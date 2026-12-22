// pixal3d.metal -- Pixal3D's image condition (generative-models/pixal3d/):
// NAF's image encoder around the shared convolutions (its first 3-channel
// convs, GroupNorm + SiLU with the reflect padding its 3x3 convs read, the
// pooling and the rotary embedding of its queries), and the sampler that
// lifts each voxel into a view: the DINOv3 patch map read bilinearly at the
// voxel's projection, and NAF's upsampled map at the same point, each of
// the four pixels the bilinear tap reads computed on the spot by NAF's
// neighbourhood attention (the reference builds the whole upsampled map --
// 1024^2 x 1024 f32 at the texture stage -- and samples it).
//
// NAF (valeoai/NAF, Apache-2.0): queries are the encoded picture at the
// output size with a 2-D rotary embedding (4 heads of 64), keys the same
// pooled to the feature grid, values the features; each output pixel
// attends the 9 x 9 keys around its own cell of the grid, the window kept
// inside (natten's dilated neighbourhood with the keys and values nearest-
// upsampled, which is exactly that).
//
// Layouts: maps channel-last. f16 for the encoder's activations (the
// shared convs run f16), f32 everywhere after.

#include <metal_stdlib>
using namespace metal;

// ---- the encoder ----------------------------------------------------------

inline int
px_reflect(int i, int n)
{
  i = i < 0 ? -i : i;
  return i >= n ? 2 * (n - 1) - i : i;
}

// Both branches' first conv on the planar f32 picture [3, S, S]: the
// encoder's 1x1 and the sem encoder's 3x3 (reflect padded), 128 out each,
// into channel-last f16 maps: out1 [S*S, 128], out3 the inside of an
// [(S + 2)^2, 128] one (the sem branch's padded maps).
//   0:img 1:w1 f32 [128, 3] 2:b1 3:w3 f32 [128, 3, 3, 3] 4:b3 5:out1
//   6:out3 7:S   grid (128, S, S)
kernel void px_first_conv(
    const device float* img  [[buffer(0)]],
    const device float* w1   [[buffer(1)]],
    const device float* b1   [[buffer(2)]],
    const device float* w3   [[buffer(3)]],
    const device float* b3   [[buffer(4)]],
    device half*        out1 [[buffer(5)]],
    device half*        out3 [[buffer(6)]],
    constant int&       S    [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, y = (int)gid.y, x = (int)gid.z;
  if (c >= 128 || y >= S || x >= S) { return; }
  const ulong n = (ulong)S * (ulong)S;
  const ulong at = (ulong)y * (ulong)S + (ulong)x;
  float a = b1[c];
  for (int ci = 0; ci < 3; ++ci) { a += w1[c * 3 + ci] * img[ci * n + at]; }
  float s = b3[c];
  for (int ci = 0; ci < 3; ++ci) {
    for (int ky = 0; ky < 3; ++ky) {
      const int yy = px_reflect(y + ky - 1, S);
      for (int kx = 0; kx < 3; ++kx) {
        const int xx = px_reflect(x + kx - 1, S);
        s += w3[((c * 3 + ci) * 3 + ky) * 3 + kx] *
             img[ci * n + (ulong)yy * (ulong)S + (ulong)xx];
      }
    }
  }
  out1[at * 128u + (ulong)c] = half(a);
  out3[((ulong)(y + 1) * (ulong)(S + 2) + (ulong)(x + 1)) * 128u +
       (ulong)c] = half(s);
}

// GroupNorm(8, 128)'s statistics over an [S, S] region of a channel-last
// map ld pixels wide with a `border` around it (a padded conv's output):
// per (group, block of rows) partial sums, pass 0 of x, pass 1 of
// (x - mean)^2 with the mean from `stats` (two passes, as a variance
// should be). Partials f32 [blocks, 8].
//   0:x 1:part 2:stats f32 [8, 2] 3:S 4:ld 5:border 6:pass 7:rows
//   grid (8 * 256, blocks), threadgroup (256)
kernel void px_gn_partial(
    const device half*  x      [[buffer(0)]],
    device float*       part   [[buffer(1)]],
    const device float* stats  [[buffer(2)]],
    constant int&       S      [[buffer(3)]],
    constant int&       ld     [[buffer(4)]],
    constant int&       border [[buffer(5)]],
    constant int&       pass   [[buffer(6)]],
    constant int&       rows   [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  ti [[thread_index_in_threadgroup]],
    uint  si [[simdgroup_index_in_threadgroup]],
    uint  li [[thread_index_in_simdgroup]])
{
  const int g = (int)tg.x, blk = (int)tg.y;
  const float mean = pass ? stats[g * 2] : 0.0f;
  const int y0 = blk * rows, y1 = min(S, y0 + rows);
  float acc = 0.0f;
  // 16 channels a group: a thread a (pixel, channel) in turn.
  const int total = (y1 - y0) * S * 16;
  for (int e = (int)ti; e < total; e += 256) {
    const int c = e & 15, p = e >> 4;
    const int yy = y0 + p / S, xx = p % S;
    const ulong at = ((ulong)(yy + border) * (ulong)ld +
                      (ulong)(xx + border)) * 128u + (ulong)(g * 16 + c);
    const float v = (float)x[at];
    acc += pass ? (v - mean) * (v - mean) : v;
  }
  acc = simd_sum(acc);
  threadgroup float sh[8];
  if (li == 0) { sh[si] = acc; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ti == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) { t += sh[i]; }
    part[blk * 8 + g] = t;
  }
}

// The partials reduced: pass 0 writes the mean, pass 1 the inverse std.
//   0:part 1:stats 2:blocks 3:count 4:pass 5:eps   grid (8), tg (1)
kernel void px_gn_reduce(
    const device float* part   [[buffer(0)]],
    device float*       stats  [[buffer(1)]],
    constant int&       blocks [[buffer(2)]],
    constant float&     count  [[buffer(3)]],
    constant int&       pass   [[buffer(4)]],
    constant float&     eps    [[buffer(5)]],
    uint g [[thread_position_in_grid]])
{
  if (g >= 8u) { return; }
  float t = 0.0f;
  for (int b = 0; b < blocks; ++b) { t += part[b * 8 + (int)g]; }
  if (pass == 0) {
    stats[g * 2] = t / count;
  } else {
    stats[g * 2 + 1] = 1.0f / sqrt(t / count + eps);
  }
}

// silu(GroupNorm(x)) written out, into an [S, S] map (pad 0) or an
// [S + 2, S + 2] one whose border reflects the inside (pad 1: what the
// next 3x3 conv reads, run on the shared zero-padded conv).
//   0:x 1:stats 2:gamma 3:beta 4:y 5:S 6:ld 7:border 8:pad
//   grid (128, S + 2 pad, S + 2 pad)
kernel void px_gn_silu(
    const device half*  x      [[buffer(0)]],
    const device float* stats  [[buffer(1)]],
    const device float* gamma  [[buffer(2)]],
    const device float* beta   [[buffer(3)]],
    device half*        y      [[buffer(4)]],
    constant int&       S      [[buffer(5)]],
    constant int&       ld     [[buffer(6)]],
    constant int&       border [[buffer(7)]],
    constant int&       pad    [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, oy = (int)gid.y, ox = (int)gid.z;
  const int O = S + 2 * pad;
  if (c >= 128 || oy >= O || ox >= O) { return; }
  const int sy = px_reflect(oy - pad, S), sx = px_reflect(ox - pad, S);
  const ulong at = ((ulong)(sy + border) * (ulong)ld +
                    (ulong)(sx + border)) * 128u + (ulong)c;
  const int g = c >> 4;
  float v = ((float)x[at] - stats[g * 2]) * stats[g * 2 + 1];
  v = v * gamma[c] + beta[c];
  v = v / (1.0f + exp(-v));
  y[((ulong)oy * (ulong)O + (ulong)ox) * 128u + (ulong)c] = half(v);
}

// NAF's queries are the two branches' outputs (encoder | sem encoder)
// averaged over each r x r block to the output size T (r = S / T:
// adaptive average pooling at a whole ratio), then turned by the 2-D
// rotary embedding (4 heads of 64: a head's channels 0..15 with the row,
// 16..31 with the column, each paired with the one 32 on). Neither the
// queries nor the keys are kept as maps: a pair (channel e and e + 32 of
// head h) of the query at pixel (ty, tx) is made where it is needed.
struct PxEnc {
  const device half* enc;   // [ld_e^2, 128], the inside from bd_e
  const device half* sem;
  int ld_e, bd_e, ld_s, bd_s, T, r;
};

inline float
px_pooled(thread const PxEnc& m, int c, int ty, int tx)
{
  const device half* src = c < 128 ? m.enc : m.sem;
  const int cc = c & 127, ld = c < 128 ? m.ld_e : m.ld_s,
            bd = c < 128 ? m.bd_e : m.bd_s;
  float s = 0.0f;
  for (int dy = 0; dy < m.r; ++dy) {
    for (int dx = 0; dx < m.r; ++dx) {
      const int yy = ty * m.r + dy + bd, xx = tx * m.r + dx + bd;
      s += (float)src[((ulong)yy * (ulong)ld + (ulong)xx) * 128u +
                      (ulong)cc];
    }
  }
  return m.r == 1 ? s : s / (float)(m.r * m.r);
}

inline float2
px_query_pair(thread const PxEnc& m, const device float* periods, int h,
              int e, int ty, int tx)
{
  const float a = px_pooled(m, h * 64 + e, ty, tx);
  const float b = px_pooled(m, h * 64 + e + 32, ty, tx);
  // coords in [-1, 1]: (i + 0.5) / T * 2 - 1, the row first.
  const float co = e < 16 ? 2.0f * (((float)ty + 0.5f) / (float)m.T) - 1.0f
                          : 2.0f * (((float)tx + 0.5f) / (float)m.T) - 1.0f;
  const float ang = (float)(2.0 * M_PI_F) * co / periods[e & 15];
  const float cs = precise::cos(ang), sn = precise::sin(ang);
  return float2(a * cs - b * sn, b * cs + a * sn);
}

// The keys: the queries averaged over each d x d block (d = T / P) to the
// feature grid, f32 [P*P, 256].
//   0:enc 1:sem 2:periods 3:k 4:T 5:P 6:r 7:ld_e 8:bd_e 9:ld_s 10:bd_s
//   grid (128, P, P): a thread a (head, pair)
kernel void px_keys(
    const device half*  enc     [[buffer(0)]],
    const device half*  sem     [[buffer(1)]],
    const device float* periods [[buffer(2)]],
    device float*       k       [[buffer(3)]],
    constant int&       T       [[buffer(4)]],
    constant int&       P       [[buffer(5)]],
    constant int&       r       [[buffer(6)]],
    constant int&       ld_e    [[buffer(7)]],
    constant int&       bd_e    [[buffer(8)]],
    constant int&       ld_s    [[buffer(9)]],
    constant int&       bd_s    [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int hp = (int)gid.x, py = (int)gid.y, px = (int)gid.z;
  if (hp >= 128 || py >= P || px >= P) { return; }
  const int h = hp >> 5, e = hp & 31;
  const PxEnc m{enc, sem, ld_e, bd_e, ld_s, bd_s, T, r};
  const int d = T / P;
  float2 s = 0.0f;
  for (int dy = 0; dy < d; ++dy) {
    for (int dx = 0; dx < d; ++dx) {
      s += px_query_pair(m, periods, h, e, py * d + dy, px * d + dx);
    }
  }
  s /= (float)(d * d);
  const ulong o = ((ulong)py * (ulong)P + (ulong)px) * 256u +
                  (ulong)(h * 64 + e);
  k[o] = s.x;
  k[o + 32u] = s.y;
}

// ---- the sampler -------------------------------------------------------

// torch's grid_sample index for align_corners=False, border padding: the
// image point p (pixels at the picture's size S) normalized as the
// reference does ((p + 0.5) / S * 2 - 1), unnormalized onto a map n wide,
// clamped inside.
inline float
px_src(float p, int S, int n)
{
  const float g = (p + 0.5f) / (float)S * 2.0f - 1.0f;
  const float c = ((g + 1.0f) * (float)n - 1.0f) * 0.5f;
  return clamp(c, 0.0f, (float)(n - 1));
}

struct PxTap {
  int y, x;      // the pixel
  float w;       // its bilinear weight (0: out of the map)
};

// The four taps in torch's order (nw, ne, sw, se).
inline void
px_taps(float iy, float ix, int n, thread PxTap* t)
{
  const float y0 = floor(iy), x0 = floor(ix);
  const float y1 = y0 + 1.0f, x1 = x0 + 1.0f;
  const float w[4] = {(x1 - ix) * (y1 - iy), (ix - x0) * (y1 - iy),
                      (x1 - ix) * (iy - y0), (ix - x0) * (iy - y0)};
  const int ys[4] = {(int)y0, (int)y0, (int)y1, (int)y1};
  const int xs[4] = {(int)x0, (int)x1, (int)x0, (int)x1};
  for (int i = 0; i < 4; ++i) {
    const bool in = ys[i] >= 0 && ys[i] < n && xs[i] >= 0 && xs[i] < n;
    t[i].y = ys[i];
    t[i].x = xs[i];
    t[i].w = in ? w[i] : 0.0f;
  }
}

// One view's features at every point: out[n] (+)= [lr (1024) | hr (1024)]
// where lr is the patch map at the point and hr NAF's upsampled map there.
// `feat` the view's DINOv3 patch tokens f32 [P*P, 1024] (the values),
// k NAF's keys [P*P, 256], enc / sem the encoder's maps the queries are
// made from; naf 0: lr alone (out 1024 wide). A threadgroup a point.
//   0:pts float2 [N] 1:feat 2:enc 3:km 4:out 5:N 6:S 7:P 8:T 9:naf
//   10:first 11:sem 12:periods 13:r 14:ld_e 15:bd_e 16:ld_s 17:bd_s
//   grid (256 * N), threadgroup (256)
kernel void px_sample(
    const device float2* pts     [[buffer(0)]],
    const device float*  feat    [[buffer(1)]],
    const device half*   enc     [[buffer(2)]],
    const device float*  km      [[buffer(3)]],
    device float*        out     [[buffer(4)]],
    constant int&        N       [[buffer(5)]],
    constant int&        S       [[buffer(6)]],
    constant int&        P       [[buffer(7)]],
    constant int&        T       [[buffer(8)]],
    constant int&        naf     [[buffer(9)]],
    constant int&        first   [[buffer(10)]],
    const device half*   sem     [[buffer(11)]],
    const device float*  periods [[buffer(12)]],
    constant int&        r       [[buffer(13)]],
    constant int&        ld_e    [[buffer(14)]],
    constant int&        bd_e    [[buffer(15)]],
    constant int&        ld_s    [[buffer(16)]],
    constant int&        bd_s    [[buffer(17)]],
    uint tgi [[threadgroup_position_in_grid]],
    uint ti  [[thread_index_in_threadgroup]],
    uint si  [[simdgroup_index_in_threadgroup]],
    uint li  [[thread_index_in_simdgroup]])
{
  const int n = (int)tgi;
  if (n >= N) { return; }
  const float2 p = pts[n];
  const int C = naf ? 2048 : 1024;
  device float* o = out + (ulong)n * (ulong)C;
  const int c0 = (int)ti * 4;        // this thread's four channels
  // ---- the patch map, bilinear -------------------------------------
  {
    PxTap t[4];
    px_taps(px_src(p.y, S, P), px_src(p.x, S, P), P, t);
    float4 acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
      if (t[i].w == 0.0f) { continue; }   // outside the map, or no weight
      const float4 f = *(const device float4*)(
          feat + ((ulong)t[i].y * (ulong)P + (ulong)t[i].x) * 1024u +
          (ulong)c0);
      acc += f * t[i].w;
    }
    device float4* d = (device float4*)(o + c0);
    *d = first ? acc : *d + acc;
  }
  if (!naf) { return; }
  // ---- NAF's map, its four taps computed here -----------------------
  threadgroup PxTap tap[4];
  threadgroup int win[4][2];         // a tap's window start (row, col)
  threadgroup int uni[4];            // the union window: r0, c0, rows, cols
  threadgroup float qv[4][256];      // the taps' queries
  threadgroup float lg[4][4][84];    // logits / weights [tap][head][81]
  threadgroup float wc[4][100];      // combined weight [head][union key]
  const int d = T / P;
  if (ti == 0) {
    PxTap t[4];
    px_taps(px_src(p.y, S, T), px_src(p.x, S, T), T, t);
    int r0 = P, r1 = -1, cc0 = P, cc1 = -1;
    for (int i = 0; i < 4; ++i) {
      tap[i] = t[i];
      const int gy = min(t[i].y, T - 1) / d, gx = min(t[i].x, T - 1) / d;
      const int sy = clamp(gy - 4, 0, P - 9), sx = clamp(gx - 4, 0, P - 9);
      win[i][0] = sy;
      win[i][1] = sx;
      if (t[i].w != 0.0f) {
        r0 = min(r0, sy); r1 = max(r1, sy + 9);
        cc0 = min(cc0, sx); cc1 = max(cc1, sx + 9);
      }
    }
    if (r1 < 0) { r0 = 0; r1 = 9; cc0 = 0; cc1 = 9; }
    uni[0] = r0; uni[1] = cc0; uni[2] = r1 - r0; uni[3] = cc1 - cc0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const PxEnc m{enc, sem, ld_e, bd_e, ld_s, bd_s, T, r};
    for (int e = (int)ti; e < 4 * 128; e += 256) {
      const int i = e >> 7, h = (e >> 5) & 3, pe = e & 31;
      const int ty = min(tap[i].y, T - 1), tx = min(tap[i].x, T - 1);
      const float2 q = px_query_pair(m, periods, h, pe, ty, tx);
      qv[i][h * 64 + pe] = q.x;
      qv[i][h * 64 + pe + 32] = q.y;
    }
  }
  for (int e = (int)ti; e < 4 * 100; e += 256) { wc[e / 100][e % 100] = 0; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Logits: 4 taps x 4 heads x 81 keys, a 64-long dot each, / 8.
  for (int e = (int)ti; e < 4 * 4 * 81; e += 256) {
    const int i = e / 324, h = (e / 81) % 4, j = e % 81;
    const int ky = win[i][0] + j / 9, kx = win[i][1] + j % 9;
    const device float* kr = km + ((ulong)ky * (ulong)P + (ulong)kx) *
                                      256u + (ulong)h * 64u;
    float s = 0.0f;
    for (int c = 0; c < 64; ++c) { s += qv[i][h * 64 + c] * kr[c]; }
    lg[i][h][j] = s * 0.125f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Softmax per (tap, head): 16 rows, two a simdgroup.
  for (int rr = (int)si; rr < 16; rr += 8) {
    const int i = rr >> 2, h = rr & 3;
    float m = -INFINITY;
    for (int j = (int)li; j < 81; j += 32) { m = max(m, lg[i][h][j]); }
    m = simd_max(m);
    float s = 0.0f;
    for (int j = (int)li; j < 81; j += 32) {
      const float e = exp(lg[i][h][j] - m);
      lg[i][h][j] = e;
      s += e;
    }
    s = simd_sum(s);
    const float w = tap[i].w / s;
    for (int j = (int)li; j < 81; j += 32) { lg[i][h][j] *= w; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each key's weight summed over the taps, in the union window.
  if (ti < 4u) {
    const int h = (int)ti;
    for (int i = 0; i < 4; ++i) {
      if (tap[i].w == 0.0f) { continue; }
      for (int j = 0; j < 81; ++j) {
        const int u = (win[i][0] + j / 9 - uni[0]) * uni[3] +
                      (win[i][1] + j % 9 - uni[1]);
        wc[h][u] += lg[i][h][j];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The values: this thread's four channels (head c0 / 256).
  {
    const int h = c0 >> 8;
    float4 acc = 0.0f;
    const int rows = uni[2], cols = uni[3];
    for (int u = 0; u < rows * cols; ++u) {
      const float w = wc[h][u];
      if (w == 0.0f) { continue; }
      const int ky = uni[0] + u / cols, kx = uni[1] + u % cols;
      const float4 f = *(const device float4*)(
          feat + ((ulong)ky * (ulong)P + (ulong)kx) * 1024u + (ulong)c0);
      acc += f * w;
    }
    device float4* dd = (device float4*)(o + 1024 + c0);
    *dd = first ? acc : *dd + acc;
  }
}

// out *= s (the views' mean).   0:out 1:n 2:s   grid (n)
kernel void px_scale(
    device float*   out [[buffer(0)]],
    constant uint&  n   [[buffer(1)]],
    constant float& s   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid < n) { out[gid] = out[gid] * s; }
}
