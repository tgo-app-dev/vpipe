// seedvr2_vae.metal -- SeedVR2's causal video VAE (generative-models/
// seedvr2/metal-seedvr2-vae.*), the small ops around its convolutions:
// the per-frame GroupNorm (+ SiLU), a causal convolution's three-frame
// operand window (replicated at the clip's first frame, shifted between
// frames), the decoder's pixel / time shuffle, the mid attention's q / k /
// v split, and the clip's pixels and latents in and out. The convolutions
// themselves are Vidu's implicit GEMM (vidu_vae / vidu_vae_nax); the
// attention is a shared flash kernel.
//
// A frame is CHANNEL-LAST [H, W, C]: f32 between the network's ops, half
// where a convolution reads it (its operands are rounded to half anyway).

#include <metal_stdlib>
using namespace metal;

// ---- GroupNorm over one frame ---------------------------------------------
//
// 32 groups of C / 32 consecutive channels, statistics over H x W x C / 32
// elements: the mean, then the mean squared deviation (two passes, in f32,
// each a fixed-order sum of per-chunk partials).
//
// Pass A, per chunk of 256 pixels: a group's sum of x (mode 0) or of
// (x - mean)^2 (mode 1, mean from `mean`).
//   0:x f32 [n, C] 1:part f32 [chunks, 32] 2:mean f32 [32] 3:n 4:C 5:mode
//   grid (256 * chunks), threadgroup 256
kernel void sv2v_gn_part(
    const device float* x    [[buffer(0)]],
    device float*       part [[buffer(1)]],
    const device float* mean [[buffer(2)]],
    constant int&       n    [[buffer(3)]],
    constant int&       C    [[buffer(4)]],
    constant int&       mode [[buffer(5)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{
  threadgroup float acc[256][2];
  const int cpg = C / 32;
  const int p0 = (int)tg * 256;
  const int pn = min(256, n - p0);
  // Thread lid reads elements lid, lid + 256, ... of the chunk: its
  // channel is (lid + 256 k) % C -- one channel when C divides 256, two
  // (k even / odd) when C is 512.
  float s[2] = {0.0f, 0.0f};
  const ulong base = (ulong)p0 * (ulong)C;
  const ulong total = (ulong)pn * (ulong)C;
  int k = 0;
  for (ulong e = lid; e < total; e += 256, ++k) {
    const int c = (int)(e % (ulong)C);
    float v = x[base + e];
    if (mode == 1) { v -= mean[c / cpg]; v *= v; }
    s[C > 256 ? (k & 1) : 0] += v;
  }
  acc[lid][0] = s[0];
  acc[lid][1] = s[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 32) {
    // Group g's channels; the threads holding each, in thread order.
    float t = 0.0f;
    for (int i = 0; i < 256; ++i) {
      for (int j = 0; j < (C > 256 ? 2 : 1); ++j) {
        const int c = (i + 256 * j) % C;
        if (c / cpg == (int)lid) { t += acc[i][j]; }
      }
    }
    part[(ulong)tg * 32ul + lid] = t;
  }
}

// Pass B: the 32 statistics from the partials, in chunk order: mode 0 the
// mean (sum / count), mode 1 rsqrt(sum / count + eps).
//   0:part 1:stat f32 [32] 2:chunks 3:count 4:eps 5:mode
//   grid (32 * 256), threadgroup 256: a threadgroup a group
kernel void sv2v_gn_stat(
    const device float* part   [[buffer(0)]],
    device float*       stat   [[buffer(1)]],
    constant int&       chunks [[buffer(2)]],
    constant float&     count  [[buffer(3)]],
    constant float&     eps    [[buffer(4)]],
    constant int&       mode   [[buffer(5)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{
  threadgroup float red[256];
  float s = 0.0f;
  for (int i = (int)lid; i < chunks; i += 256) {
    s += part[(ulong)i * 32ul + tg];
  }
  red[lid] = s;
  for (uint w = 128; w > 0; w >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < w) { red[lid] += red[lid + w]; }
  }
  if (lid == 0) {
    const float m = red[0] / count;
    stat[tg] = mode == 0 ? m : rsqrt(m + eps);
  }
}

// Pass C: y = (x - mean) inv g + b, SiLU where asked, written as half (a
// convolution's operand) or f32.
//   0:x 1:mean 2:inv 3:g f32 4:b f32 5:yh half 6:yf f32 7:C 8:silu
//   9:out_half 10:total   grid (total)
kernel void sv2v_gn_apply(
    const device float* x        [[buffer(0)]],
    const device float* mean     [[buffer(1)]],
    const device float* inv      [[buffer(2)]],
    const device float* g        [[buffer(3)]],
    const device float* b        [[buffer(4)]],
    device half*        yh       [[buffer(5)]],
    device float*       yf       [[buffer(6)]],
    constant int&       C        [[buffer(7)]],
    constant int&       silu     [[buffer(8)]],
    constant int&       out_half [[buffer(9)]],
    constant uint&      total    [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= total) { return; }
  const int c = (int)(gid % (uint)C);
  const int gr = c / (C / 32);
  float v = (x[gid] - mean[gr]) * inv[gr] * g[c] + b[c];
  if (silu != 0) { v = v / (1.0f + exp(-v)); }
  if (out_half != 0) { yh[gid] = half(v); } else { yf[gid] = v; }
}

// ---- a causal convolution's window ----------------------------------------
//
// Three frames of the convolution's input, half, [3, n]: the two before
// and the current one (slot 2). At the clip's first frame the reference
// replicates it twice ahead (rep); after each frame the window moves on
// one (shift: slot 0 <- 1, 1 <- 2). A thread touches index i of every slot,
// so the in-place move has no hazard.
//   0:w half [3, n] 1:n 2:mode (0 rep, 1 shift, 2 carry: slot 0 <- 2)
kernel void sv2v_window(
    device half*   w    [[buffer(0)]],
    constant uint& n    [[buffer(1)]],
    constant int&  mode [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const half c = w[2ul * n + gid];
  if (mode == 0) {
    w[gid] = c;
    w[(ulong)n + gid] = c;
  } else if (mode == 1) {
    w[gid] = w[(ulong)n + gid];
    w[(ulong)n + gid] = c;
  } else {
    w[gid] = c;
  }
}

// f32 -> half (a convolution's operand).   0:x 1:y 2:n
kernel void sv2v_to_half(
    const device float* x [[buffer(0)]],
    device half*        y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  y[gid] = half(x[gid]);
}

// ---- the decoder's upsample ------------------------------------------------
//
// The 1x1 convolution's output u f32 [h, w, 4 tr c] as output frame `t`
// (of tr) at 2h x 2w: channel ((i 2 + j) tr + t) c + cc goes to row 2y + i,
// column 2x + j, channel cc -- the reference's view (2, 2, tr, c) and
// permute -- written half (the next convolution's operand).
//   0:u 1:y half [2h, 2w, c] 2:h 3:w 4:c 5:tr 6:t   grid (c, 2w, 2h)
kernel void sv2v_shuffle(
    const device float* u  [[buffer(0)]],
    device half*        y  [[buffer(1)]],
    constant int&       h  [[buffer(2)]],
    constant int&       w  [[buffer(3)]],
    constant int&       c  [[buffer(4)]],
    constant int&       tr [[buffer(5)]],
    constant int&       t  [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int cc = (int)gid.x, ox = (int)gid.y, oy = (int)gid.z;
  if (cc >= c || ox >= 2 * w || oy >= 2 * h) { return; }
  const int i = oy & 1, j = ox & 1;
  const int src = ((i * 2 + j) * tr + t) * c + cc;
  const ulong px = (ulong)(oy >> 1) * (ulong)w + (ulong)(ox >> 1);
  y[((ulong)oy * (ulong)(2 * w) + (ulong)ox) * (ulong)c + (ulong)cc] =
      half(u[px * (ulong)(4 * tr * c) + (ulong)src]);
}

// ---- the mid attention -----------------------------------------------------
//
// q | k | v f32 [n, 3C] (one GEMM, bias in) as three half [n, C].
//   0:y 1:q 2:k 3:v 4:C 5:n   grid (C, n)
kernel void sv2v_split_qkv(
    const device float* y [[buffer(0)]],
    device half*        q [[buffer(1)]],
    device half*        k [[buffer(2)]],
    device half*        v [[buffer(3)]],
    constant int&       C [[buffer(4)]],
    constant int&       n [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C || r >= n) { return; }
  const ulong s = (ulong)r * (ulong)(3 * C) + (ulong)c;
  const ulong d = (ulong)r * (ulong)C + (ulong)c;
  q[d] = half(y[s]);
  k[d] = half(y[s + (ulong)C]);
  v[d] = half(y[s + 2ul * (ulong)C]);
}

// ---- in and out -------------------------------------------------------------
//
// Frame t of a channel-first clip f32 [C, T, H, W] as a channel-last half
// frame [H, W, C], times `mul` (the latent's 1 / scaling factor; 1 for
// pixels).   0:x 1:y 2:C 3:T 4:H 5:W 6:t 7:mul   grid (C, W, H)
kernel void sv2v_frame_in(
    const device float* x   [[buffer(0)]],
    device half*        y   [[buffer(1)]],
    constant int&       C   [[buffer(2)]],
    constant int&       T   [[buffer(3)]],
    constant int&       H   [[buffer(4)]],
    constant int&       W   [[buffer(5)]],
    constant int&       t   [[buffer(6)]],
    constant float&     mul [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, xx = (int)gid.y, yy = (int)gid.z;
  if (c >= C || xx >= W || yy >= H) { return; }
  const float v = x[(((ulong)c * (ulong)T + (ulong)t) * (ulong)H +
                     (ulong)yy) * (ulong)W + (ulong)xx];
  y[((ulong)yy * (ulong)W + (ulong)xx) * (ulong)C + (ulong)c] = half(v * mul);
}

// A channel-last f32 frame [H, W, S] (S >= C: a wider output whose first C
// channels are wanted) as frame t of a channel-first f32 [C, T, H, W],
// times `mul`.   0:x 1:y 2:C 3:S 4:T 5:H 6:W 7:t 8:mul   grid (W, H, C)
kernel void sv2v_frame_out(
    const device float* x   [[buffer(0)]],
    device float*       y   [[buffer(1)]],
    constant int&       C   [[buffer(2)]],
    constant int&       S   [[buffer(3)]],
    constant int&       T   [[buffer(4)]],
    constant int&       H   [[buffer(5)]],
    constant int&       W   [[buffer(6)]],
    constant int&       t   [[buffer(7)]],
    constant float&     mul [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int xx = (int)gid.x, yy = (int)gid.y, c = (int)gid.z;
  if (xx >= W || yy >= H || c >= C) { return; }
  const float v = x[((ulong)yy * (ulong)W + (ulong)xx) * (ulong)S + (ulong)c];
  y[(((ulong)c * (ulong)T + (ulong)t) * (ulong)H + (ulong)yy) * (ulong)W +
    (ulong)xx] = v * mul;
}
