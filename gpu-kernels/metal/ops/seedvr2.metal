// seedvr2.metal -- SeedVR2's DiT small ops (generative-models/seedvr2/
// metal-seedvr2-dit.*): the patch rows, the RMSNorm with the AdaSingle
// modulation, the gated residual, the window PACK (per-head q / k RMSNorm,
// the rotary embedding at each token's position IN ITS WINDOW, the
// segment layout the block-sparse attention reads), the unpack (video rows
// back to token order, the text rows averaged over the windows), and the
// head's unpatch. The GEMMs, the SwiGLU / GELU and the attention are
// shared kernels.
//
// Element (storage) type: half by default; -DVPIPE_ELT=bfloat for the bf16
// library (the model runs bf16, as the reference). Math is f32; each op
// rounds once to the element type.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// The noise and the condition latent (f32 [16, T, H, W] each) as the
// transformer's patch rows [T (H / 2) (W / 2), 4 * 33] in the element
// type: the input [noise | condition | 1] channel-last, patchified (ph,
// pw, c) with the channel innermost -- feature (ph * 2 + pw) * 33 + c.
//   0:noise 1:cond 2:rows 3:T 4:H 5:W   grid (132, rows)
kernel void sv2_patch_rows(
    const device float* noise [[buffer(0)]],
    const device float* cond  [[buffer(1)]],
    device elt*         rows  [[buffer(2)]],
    constant int&       T     [[buffer(3)]],
    constant int&       H     [[buffer(4)]],
    constant int&       W     [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int f = (int)gid.x, n = (int)gid.y;
  const int gh = H / 2, gw = W / 2;
  if (f >= 132 || n >= T * gh * gw) { return; }
  const int c = f % 33, q = f / 33;
  const int t = n / (gh * gw), r = n % (gh * gw);
  const int y = 2 * (r / gw) + q / 2, x = 2 * (r % gw) + q % 2;
  float v = 1.0f;
  if (c < 32) {
    const ulong o = (((ulong)(c % 16) * (ulong)T + (ulong)t) * (ulong)H +
                     (ulong)y) * (ulong)W + (ulong)x;
    v = c < 16 ? noise[o] : cond[o];
  }
  rows[(ulong)n * 132ul + (ulong)f] = elt(v);
}

// RMSNorm over a row (f32 statistics), then -- with `w` -- its affine
// weight, rounded to the element type as the reference's RMSNorm writes
// it, then the modulation y * scale + shift (f32 vectors), rounded once.
// Without `w` the norm and the modulation are one op, as the reference's
// fused rms_adaln.
//   0:x 1:y 2:scale 3:shift 4:w (elt [D], has_w) 5:D 6:eps 7:has_w
//   grid (256 rows), threadgroup 256: a threadgroup a row
kernel void sv2_rms_mod(
    const device elt*   x     [[buffer(0)]],
    device elt*         y     [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    const device float* shift [[buffer(3)]],
    const device elt*   w     [[buffer(4)]],
    constant int&       D     [[buffer(5)]],
    constant float&     eps   [[buffer(6)]],
    constant int&       has_w [[buffer(7)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const device elt* xr = x + (ulong)tg * (ulong)D;
  device elt* yr = y + (ulong)tg * (ulong)D;
  float s = 0.0f;
  for (int c = (int)lid; c < D; c += 256) {
    const float v = (float)xr[c];
    s += v * v;
  }
  s = simd_sum(s);
  if (ln == 0) { part[sg] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) { tot += part[i]; }
  const float inv = rsqrt(tot / (float)D + eps);
  for (int c = (int)lid; c < D; c += 256) {
    float v = (float)xr[c] * inv;
    if (has_w != 0) { v = (float)elt(v * (float)w[c]); }
    yr[c] = elt(v * scale[c] + shift[c]);
  }
}

// The gated residual x += sub * gate (gate f32 [D]), rounded once.
//   0:x 1:sub 2:gate 3:D 4:total   grid (total)
kernel void sv2_gated_add(
    device elt*         x    [[buffer(0)]],
    const device elt*   sub  [[buffer(1)]],
    const device float* gate [[buffer(2)]],
    constant int&       D    [[buffer(3)]],
    constant uint&      tot  [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= tot) { return; }
  const int c = (int)(gid % (uint)D);
  x[gid] = elt((float)x[gid] + (float)sub[gid] * gate[c]);
}

// THE PACK: one attention row of a window segment, a head a simdgroup.
// Row r's source is meta[r].x: >= 0 a video token (its q|k|v row in vqkv),
// -1 - l text token l (tqkv), INT_MIN a padding row (zeros). Its rotary
// positions are pos[r] (time, row, column): 3B -- integers, the time
// offset by the text length, the text (l, l, l) -- or 7B -- linspace(-1,
// 1) over the window's extent on each axis, the text not rotated.
// q and k: per-head RMSNorm (f32, the affine weight; rounded), then the
// rotation of adjacent pairs (0, 1), (2, 3)... -- pair j turns by pos[j /
// nf] * freq[j % nf] for j < 3 nf (rounded). v is copied.
//   0:vqkv 1:tqkv 2:meta 3:pos 4:qw_v 5:kw_v 6:qw_t 7:kw_t 8:freq
//   9:q 10:k 11:v 12:D 13:nf 14:rope_txt 15:eps
//   grid (32, rows, heads), threadgroup 32
kernel void sv2_pack(
    const device elt*    vqkv     [[buffer(0)]],
    const device elt*    tqkv     [[buffer(1)]],
    const device int*    meta     [[buffer(2)]],
    const device float4* pos      [[buffer(3)]],
    const device elt*    qw_v     [[buffer(4)]],
    const device elt*    kw_v     [[buffer(5)]],
    const device elt*    qw_t     [[buffer(6)]],
    const device elt*    kw_t     [[buffer(7)]],
    const device float*  freq     [[buffer(8)]],
    device elt*          qo       [[buffer(9)]],
    device elt*          ko       [[buffer(10)]],
    device elt*          vo       [[buffer(11)]],
    constant int&        D        [[buffer(12)]],
    constant int&        nf       [[buffer(13)]],
    constant int&        rope_txt [[buffer(14)]],
    constant float&      eps      [[buffer(15)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int ln = (int)gid.x, r = (int)gid.y, h = (int)gid.z;
  const int src = meta[r];
  const ulong o = (ulong)r * (ulong)D + (ulong)h * 128ul + (ulong)(4 * ln);
  if (src == INT_MIN) {
    for (int j = 0; j < 4; ++j) {
      qo[o + j] = elt(0.0f); ko[o + j] = elt(0.0f); vo[o + j] = elt(0.0f);
    }
    return;
  }
  const bool txt = src < 0;
  const device elt* row = txt ? tqkv + (ulong)(-1 - src) * (ulong)(3 * D)
                              : vqkv + (ulong)src * (ulong)(3 * D);
  const ulong hd = (ulong)h * 128ul + (ulong)(4 * ln);
  for (int j = 0; j < 4; ++j) { vo[o + j] = row[2 * D + hd + j]; }
  const float4 p = pos[r];
  const bool rot = !txt || rope_txt != 0;
  for (int which = 0; which < 2; ++which) {
    const device elt* src_h = row + (ulong)(which * D) + hd;
    const device elt* g = which == 0 ? (txt ? qw_t : qw_v)
                                     : (txt ? kw_t : kw_v);
    float v[4];
    float ss = 0.0f;
    for (int j = 0; j < 4; ++j) {
      v[j] = (float)src_h[j];
      ss += v[j] * v[j];
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / 128.0f + eps);
    for (int j = 0; j < 4; ++j) {
      v[j] = (float)elt(v[j] * inv * (float)g[4 * ln + j]);
    }
    if (rot) {
      for (int pr = 0; pr < 2; ++pr) {
        const int jj = 2 * ln + pr;        // the pair
        if (jj >= 3 * nf) { continue; }
        const int ax = jj / nf;
        const float pa = ax == 0 ? p.x : ax == 1 ? p.y : p.z;
        const float ang = pa * freq[jj % nf];
        const float cs = precise::cos(ang), sn = precise::sin(ang);
        const float x0 = v[2 * pr], x1 = v[2 * pr + 1];
        v[2 * pr]     = cs * x0 - sn * x1;
        v[2 * pr + 1] = sn * x0 + cs * x1;
      }
    }
    device elt* dst = which == 0 ? qo : ko;
    for (int j = 0; j < 4; ++j) { dst[o + j] = elt(v[j]); }
  }
}

// THE UNPACK of the video rows: token t's attention output from its
// packed row row_of[t].   0:o 1:vid 2:row_of 3:D 4:n   grid (D / 4, n)
kernel void sv2_unpack_vid(
    const device elt* o      [[buffer(0)]],
    device elt*       vid    [[buffer(1)]],
    const device int* row_of [[buffer(2)]],
    constant int&     D      [[buffer(3)]],
    constant int&     n      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = 4 * (int)gid.x, t = (int)gid.y;
  if (c >= D || t >= n) { return; }
  const ulong s = (ulong)row_of[t] * (ulong)D + (ulong)c;
  const ulong d = (ulong)t * (ulong)D + (ulong)c;
  for (int j = 0; j < 4; ++j) { vid[d + j] = o[s + j]; }
}

// ...and the text rows: text token l's output is the mean over the
// windows of its row in each (seg0[w] + l), summed in f32 in window order,
// rounded once.   0:o 1:txt 2:seg0 3:D 4:L 5:nwin   grid (D, L)
kernel void sv2_unpack_txt(
    const device elt* o    [[buffer(0)]],
    device elt*       txt  [[buffer(1)]],
    const device int* seg0 [[buffer(2)]],
    constant int&     D    [[buffer(3)]],
    constant int&     L    [[buffer(4)]],
    constant int&     nwin [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, l = (int)gid.y;
  if (c >= D || l >= L) { return; }
  float s = 0.0f;
  for (int w = 0; w < nwin; ++w) {
    s += (float)o[(ulong)(seg0[w] + l) * (ulong)D + (ulong)c];
  }
  txt[(ulong)l * (ulong)D + (ulong)c] = elt(s / (float)nwin);
}

// THE HEAD'S OUTPUT: vid_out's rows [n, 64] (features (ph, pw, c), bias
// in) as the velocity f32 [16, T, H, W], and with `noise` the one step
// x0 = noise - sigma v.   0:rows 1:v 2:noise 3:T 4:H 5:W 6:sigma 7:x0
//   grid (W, H, 16 T)
kernel void sv2_unpatch(
    const device elt*   rows  [[buffer(0)]],
    device float*       v     [[buffer(1)]],
    const device float* noise [[buffer(2)]],
    constant int&       T     [[buffer(3)]],
    constant int&       H     [[buffer(4)]],
    constant int&       W     [[buffer(5)]],
    constant float&     sigma [[buffer(6)]],
    constant int&       x0    [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y, ct = (int)gid.z;
  if (x >= W || y >= H || ct >= 16 * T) { return; }
  const int c = ct / T, t = ct % T;
  const int gh = H / 2, gw = W / 2;
  const int n = (t * gh + y / 2) * gw + x / 2;
  const int f = ((y % 2) * 2 + (x % 2)) * 16 + c;
  const ulong o = (((ulong)c * (ulong)T + (ulong)t) * (ulong)H + (ulong)y) *
                      (ulong)W + (ulong)x;
  float val = (float)rows[(ulong)n * 64ul + (ulong)f];
  if (x0 != 0) { val = noise[o] - sigma * val; }
  v[o] = val;
}
