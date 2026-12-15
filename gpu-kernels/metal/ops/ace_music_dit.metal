// ace_music_dit.metal -- the non-GEMM ops of ACE-Music V1 Flash's DiT
// side (generative-models/ace-music/metal-ace-music-dit.h): the two
// causal text towers and the bidirectional backbone, both Qwen3.5-shaped
// stacks (gated full attention + gated DeltaNet), the backbone's
// embeddings, refiner and heads, and MLX's normal sampler.
//
// LAYOUT: token-major [rows, columns] in the element type; every sum and
// every intermediate in f32, each output rounded ONCE to the element
// type (the reference's bf16 run rounds after every torch op; its fp32
// run, the truth, never does).
//
// Element (storage) type: half by default; -DVPIPE_ELT=bfloat builds the
// bf16 twin (library ace_music_dit_bf16).

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// ---------------------------------------------------------------------
// Row sums over a threadgroup of 256 (8 simdgroups).
static inline float
acd_tg_sum_(float v, threadgroup float* tmp, uint tid, uint sid, uint lid)
{
  (void)tid;
  v = simd_sum(v);
  if (lid == 0) { tmp[sid] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint i = 0; i < 8; ++i) { s += tmp[i]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

// ---------------------------------------------------------------------
// Qwen3.5's RMSNorm: y = elt(x * rsqrt(mean(x^2) + eps) * (1 + w)), or
// with `plus1` 0 the plain weight. One threadgroup of 256 a row.
//   0:x 1:w 2:y 3:H 4:eps 5:plus1 6:rows
kernel void acd_rms_norm(const device elt* x       [[buffer(0)]],
                         const device elt* w       [[buffer(1)]],
                         device elt* y             [[buffer(2)]],
                         constant int& H           [[buffer(3)]],
                         constant float& eps       [[buffer(4)]],
                         constant int& plus1       [[buffer(5)]],
                         constant int& rows        [[buffer(6)]],
                         uint r   [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sid [[simdgroup_index_in_threadgroup]],
                         uint lid [[thread_index_in_simdgroup]])
{
  threadgroup float tmp[8];
  if ((int)r >= rows) { return; }
  const device elt* xr = x + (ulong)r * H;
  float ss = 0.0f;
  for (int c = tid; c < H; c += 256) {
    const float v = (float)xr[c];
    ss += v * v;
  }
  const float s = acd_tg_sum_(ss, tmp, tid, sid, lid);
  const float inv = rsqrt(s / (float)H + eps);
  device elt* yr = y + (ulong)r * H;
  for (int c = tid; c < H; c += 256) {
    const float g = plus1 != 0 ? 1.0f + (float)w[c] : (float)w[c];
    yr[c] = (elt)((float)xr[c] * inv * g);
  }
}

// ---------------------------------------------------------------------
// The residual add before a norm: h[r] = elt(h[r] + v), v = y[ry] (ry =
// S - 1 - r when `y_rev`, the mixer of a reversed scan), and for rows r
// >= `a0` (the refiner's audio rows; a0 = rows: none) v = elt(v +
// u[r - a0]) first (the refiner's `mixed + scale * update`, rounded as
// the reference adds it). Then n[rn] = the norm of the new h (rn = S - 1
// - r when `n_rev`: the next mixer scans reversed). `y` may be null
// (`has_y` 0): the norm of h alone.
//   0:h 1:y 2:u 3:w 4:n 5:H 6:eps 7:rows 8:y_rev 9:n_rev 10:a0 11:has_y
kernel void acd_add_rms(device elt* h              [[buffer(0)]],
                        const device elt* y        [[buffer(1)]],
                        const device elt* u        [[buffer(2)]],
                        const device elt* w        [[buffer(3)]],
                        device elt* n              [[buffer(4)]],
                        constant int& H            [[buffer(5)]],
                        constant float& eps        [[buffer(6)]],
                        constant int& rows         [[buffer(7)]],
                        constant int& y_rev        [[buffer(8)]],
                        constant int& n_rev        [[buffer(9)]],
                        constant int& a0           [[buffer(10)]],
                        constant int& has_y        [[buffer(11)]],
                        uint r   [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sid [[simdgroup_index_in_threadgroup]],
                        uint lid [[thread_index_in_simdgroup]])
{
  threadgroup float tmp[8];
  if ((int)r >= rows) { return; }
  device elt* hr = h + (ulong)r * H;
  const uint ry = y_rev != 0 ? (uint)rows - 1 - r : r;
  const device elt* yr = y + (ulong)ry * H;
  const bool aud = (int)r >= a0;
  const device elt* ur = u + (ulong)((int)r - a0) * H;
  float ss = 0.0f;
  for (int c = tid; c < H; c += 256) {
    float v = (float)hr[c];
    if (has_y != 0) {
      float m = (float)yr[c];
      if (aud) { m = (float)(elt)(m + (float)ur[c]); }
      v = (float)(elt)(v + m);
      hr[c] = (elt)v;
    }
    ss += v * v;
  }
  const float s = acd_tg_sum_(ss, tmp, tid, sid, lid);
  const float inv = rsqrt(s / (float)H + eps);
  const uint rn = n_rev != 0 ? (uint)rows - 1 - r : r;
  device elt* nr = n + (ulong)rn * H;
  for (int c = tid; c < H; c += 256) {
    nr[c] = (elt)((float)hr[c] * inv * (1.0f + (float)w[c]));
  }
}

// ---------------------------------------------------------------------
// The gated attention's q / k: q_norm / k_norm (1 + w, eps 1e-6) over a
// head of 256, rounded, then NEOX rotary over the head's first `rot`
// dims (pairs d, d + rot / 2) from an f32 cos / sin table [S, rot / 2],
// rounded once. q (heads 0..Hq-1) is read from the fused projection's
// [q 256 | gate 256] head blocks and written to `qo` [S, Hq, 256]; k
// (heads Hq..Hq+Hk-1) is normed in place at column `k0` of the fused
// row. One simdgroup a (row, head): lane i holds dims i + 32 j.
//   0:fused 1:qo 2:qw 3:kw 4:cos 5:sin 6:C (fused cols) 7:Hq 8:k0 9:rot
//   10:eps  grid {32, S, Hq + Hk}
kernel void acd_attn_qk(device elt* f              [[buffer(0)]],
                        device elt* qo             [[buffer(1)]],
                        const device elt* qw       [[buffer(2)]],
                        const device elt* kw       [[buffer(3)]],
                        const device float* cs     [[buffer(4)]],
                        const device float* sn     [[buffer(5)]],
                        constant int& C            [[buffer(6)]],
                        constant int& Hq           [[buffer(7)]],
                        constant int& k0           [[buffer(8)]],
                        constant int& rot          [[buffer(9)]],
                        constant float& eps        [[buffer(10)]],
                        uint3 gid [[thread_position_in_grid]])
{
  const uint lane = gid.x, r = gid.y, hh = gid.z;
  const bool isq = (int)hh < Hq;
  const device elt* src = isq ? f + (ulong)r * C + hh * 512
                              : f + (ulong)r * C + k0 + (hh - Hq) * 256;
  const device elt* w = isq ? qw : kw;
  float v[8];
  float ss = 0.0f;
  for (int j = 0; j < 8; ++j) {
    v[j] = (float)src[lane + 32 * j];
    ss += v[j] * v[j];
  }
  ss = simd_sum(ss);
  const float inv = rsqrt(ss / 256.0f + eps);
  for (int j = 0; j < 8; ++j) {
    const uint d = lane + 32 * j;
    v[j] = (float)(elt)(v[j] * inv * (1.0f + (float)w[d]));
  }
  const int half_rot = rot / 2;
  const int jr = half_rot / 32;  // the partner's j offset
  float o[8];
  for (int j = 0; j < 8; ++j) { o[j] = v[j]; }
  for (int j = 0; j < jr; ++j) {
    const uint d = lane + 32 * j;
    const float c = cs[(ulong)r * half_rot + d];
    const float s = sn[(ulong)r * half_rot + d];
    const float x1 = v[j], x2 = v[j + jr];
    o[j] = x1 * c - x2 * s;
    o[j + jr] = x2 * c + x1 * s;
  }
  device elt* dst = isq ? qo + ((ulong)r * Hq + hh) * 256
                        : f + (ulong)r * C + k0 + (hh - Hq) * 256;
  for (int j = 0; j < 8; ++j) { dst[lane + 32 * j] = (elt)o[j]; }
}

// The attention output times sigmoid of its gate: ao[r, h*256 + d] *=
// sigmoid(fused[r, h*512 + 256 + d]).   0:ao 1:fused 2:C 3:n (elements)
kernel void acd_attn_gate(device elt* ao           [[buffer(0)]],
                          const device elt* f      [[buffer(1)]],
                          constant int& C          [[buffer(2)]],
                          constant uint& n         [[buffer(3)]],
                          uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const uint r = gid / 2048, c = gid % 2048;
  const uint h = c / 256, d = c % 256;
  const float g = (float)f[(ulong)r * C + h * 512 + 256 + d];
  ao[gid] = (elt)((float)ao[gid] / (1.0f + exp(-g)));
}

// ---------------------------------------------------------------------
// The gated DeltaNet's inputs after its conv: q and k (planar [S, Hk,
// 128] each, as qwen3_5_gdn_conv1d_silu_rows_f16 writes them) L2-normed
// -- the REFERENCE's form, eps on the SUM: x * rsqrt(sum(x^2) + 1e-6)
// (`l2_mean` 1: MLX's, eps on the mean) -- q also scaled by 1/sqrt(128),
// q into `qn` (the raw q stays: the refiner reads it), k in place; and
// per (row, head) the decay exp(-exp(A_log) softplus(a + dt_bias)) and
// beta = sigmoid(b) in f32 from the fused projection's b / a columns.
//   0:q 1:k 2:qn 3:fused 4:A_log 5:dt_bias 6:decay 7:beta 8:C 9:b0
//   10:a0 11:Hv 12:l2_mean     grid {32, S, Hv}
kernel void acd_gdn_qk(const device elt* q          [[buffer(0)]],
                       device elt* k                [[buffer(1)]],
                       device elt* qn               [[buffer(2)]],
                       const device elt* f          [[buffer(3)]],
                       const device float* A_log    [[buffer(4)]],
                       const device float* dt_bias  [[buffer(5)]],
                       device float* decay          [[buffer(6)]],
                       device float* beta           [[buffer(7)]],
                       constant int& C              [[buffer(8)]],
                       constant int& b0             [[buffer(9)]],
                       constant int& a0             [[buffer(10)]],
                       constant int& Hv             [[buffer(11)]],
                       constant int& l2_mean        [[buffer(12)]],
                       uint3 gid [[thread_position_in_grid]])
{
  const uint lane = gid.x, r = gid.y, h = gid.z;
  const ulong base = ((ulong)r * Hv + h) * 128;
  float qv[4], kv[4];
  float sq = 0.0f, sk = 0.0f;
  for (int j = 0; j < 4; ++j) {
    qv[j] = (float)q[base + lane + 32 * j];
    kv[j] = (float)k[base + lane + 32 * j];
    sq += qv[j] * qv[j];
    sk += kv[j] * kv[j];
  }
  sq = simd_sum(sq);
  sk = simd_sum(sk);
  const float div = l2_mean != 0 ? 128.0f : 1.0f;
  const float iq = rsqrt(sq / div + 1e-6f) * rsqrt(128.0f);
  const float ik = rsqrt(sk / div + 1e-6f);
  for (int j = 0; j < 4; ++j) {
    qn[base + lane + 32 * j] = (elt)(qv[j] * iq);
    k[base + lane + 32 * j] = (elt)(kv[j] * ik);
  }
  if (lane == 0) {
    const float a = (float)f[(ulong)r * C + a0 + h] + dt_bias[h];
    // torch's softplus (threshold 20); log1p(e) as log(u) - ((u - 1) -
    // e) / u, u = 1 + e (MSL has no log1p).
    const float e = exp(a);
    const float u = 1.0f + e;
    const float sp = a > 20.0f ? a : log(u) - ((u - 1.0f) - e) / u;
    decay[(ulong)r * Hv + h] = exp(-exp(A_log[h]) * sp);
    const float b = (float)f[(ulong)r * C + b0 + h];
    beta[(ulong)r * Hv + h] = 1.0f / (1.0f + exp(-b));
  }
}

// The DeltaNet's gated norm (Qwen3_5RMSNormGated, unfused): per head of
// 128, n = elt(y * rsqrt(mean(y^2) + eps)), out = elt(w * n * silu(z)),
// z from the fused projection at column z0.
//   0:y 1:fused 2:w 3:out 4:C 5:z0 6:Hv 7:eps     grid {32, S, Hv}
kernel void acd_gdn_gated_norm(const device elt* y    [[buffer(0)]],
                               const device elt* f    [[buffer(1)]],
                               const device elt* w    [[buffer(2)]],
                               device elt* out        [[buffer(3)]],
                               constant int& C        [[buffer(4)]],
                               constant int& z0       [[buffer(5)]],
                               constant int& Hv       [[buffer(6)]],
                               constant float& eps    [[buffer(7)]],
                               uint3 gid [[thread_position_in_grid]])
{
  const uint lane = gid.x, r = gid.y, h = gid.z;
  const ulong base = ((ulong)r * Hv + h) * 128;
  float v[4];
  float ss = 0.0f;
  for (int j = 0; j < 4; ++j) {
    v[j] = (float)y[base + lane + 32 * j];
    ss += v[j] * v[j];
  }
  ss = simd_sum(ss);
  const float inv = rsqrt(ss / 128.0f + eps);
  for (int j = 0; j < 4; ++j) {
    const uint d = lane + 32 * j;
    const float nn = (float)(elt)(v[j] * inv);
    const float z = (float)f[(ulong)r * C + z0 + h * 128 + d];
    out[base + d] = (elt)((float)w[d] * nn * (z / (1.0f + exp(-z))));
  }
}

// ---------------------------------------------------------------------
// SwiGLU over a fused [gate | up] row: out[r, c] = elt(silu(g) * u).
//   0:gu 1:out 2:F 3:n (elements of out)
kernel void acd_swiglu(const device elt* gu   [[buffer(0)]],
                       device elt* out        [[buffer(1)]],
                       constant int& F        [[buffer(2)]],
                       constant uint& n       [[buffer(3)]],
                       uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const uint r = gid / (uint)F, c = gid % (uint)F;
  const float g = (float)gu[(ulong)r * 2 * F + c];
  const float u = (float)gu[(ulong)r * 2 * F + F + c];
  out[gid] = (elt)(g / (1.0f + exp(-g)) * u);
}

// x = elt(silu(x)) in place.   0:x 1:n
kernel void acd_silu(device elt* x       [[buffer(0)]],
                     constant uint& n    [[buffer(1)]],
                     uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = (float)x[gid];
  x[gid] = (elt)(v / (1.0f + exp(-v)));
}

// x = elt(x + y).   0:x 1:y 2:n
kernel void acd_add(device elt* x          [[buffer(0)]],
                    const device elt* y    [[buffer(1)]],
                    constant uint& n       [[buffer(2)]],
                    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[gid] = (elt)((float)x[gid] + (float)y[gid]);
}

// dst[r * ds + c0 + c] = src[(ids ? ids[r] : r) * ss + c] for c < cols.
//   0:src 1:dst 2:ids 3:ss 4:ds 5:c0 6:cols 7:rows 8:has_ids
kernel void acd_copy_rows(const device elt* src   [[buffer(0)]],
                          device elt* dst         [[buffer(1)]],
                          const device int* ids   [[buffer(2)]],
                          constant int& ss        [[buffer(3)]],
                          constant int& ds        [[buffer(4)]],
                          constant int& c0        [[buffer(5)]],
                          constant int& cols      [[buffer(6)]],
                          constant int& rows      [[buffer(7)]],
                          constant int& has_ids   [[buffer(8)]],
                          uint2 gid [[thread_position_in_grid]])
{
  if ((int)gid.x >= cols || (int)gid.y >= rows) { return; }
  const ulong sr = has_ids != 0 ? (ulong)ids[gid.y] : (ulong)gid.y;
  dst[(ulong)gid.y * ds + c0 + gid.x] = src[sr * ss + gid.x];
}

// ---------------------------------------------------------------------
// The refiner's read (dit_tower._refiner_layer): each audio row's query
// -- the attention layer's normed, rotated q, or the DeltaNet's raw
// post-conv q -- per head of `W` attends the layer's 16 learned keys /
// values ([16, Hq * W], unflattened per head), scale W^-0.5, and
// u = elt(scale * update) for the residual add (acd_add_rms's `u`).
// Query row = abs row a + r, or S - 1 - (a + r) under a reversed scan.
//   0:q 1:keys 2:values 3:scale (f32 []) 4:u 5:W 6:Hq 7:a 8:S 9:rev
//   grid {32, rows, Hq}
kernel void acd_refiner(const device elt* q       [[buffer(0)]],
                        const device elt* kk      [[buffer(1)]],
                        const device elt* vv      [[buffer(2)]],
                        const device float* scale [[buffer(3)]],
                        device elt* u             [[buffer(4)]],
                        constant int& W           [[buffer(5)]],
                        constant int& Hq          [[buffer(6)]],
                        constant int& a           [[buffer(7)]],
                        constant int& S           [[buffer(8)]],
                        constant int& rev         [[buffer(9)]],
                        uint3 gid [[thread_position_in_grid]])
{
  const uint lane = gid.x, r = gid.y, h = gid.z;
  const int ar = a + (int)r;
  const int qr = rev != 0 ? S - 1 - ar : ar;
  const int D = Hq * W;
  const int per = W / 32;
  const device elt* qp = q + (ulong)qr * D + h * W;
  float qv[8];
  for (int j = 0; j < per; ++j) { qv[j] = (float)qp[lane + 32 * j]; }
  const float sc = rsqrt((float)W);
  float s[16];
  float mx = -INFINITY;
  for (int i = 0; i < 16; ++i) {
    const device elt* kp = kk + (ulong)i * D + h * W;
    float d = 0.0f;
    for (int j = 0; j < per; ++j) { d += qv[j] * (float)kp[lane + 32 * j]; }
    s[i] = simd_sum(d) * sc;
    mx = max(mx, s[i]);
  }
  float sum = 0.0f;
  for (int i = 0; i < 16; ++i) {
    s[i] = exp(s[i] - mx);
    sum += s[i];
  }
  const float g = scale[0] / sum;
  device elt* up = u + (ulong)r * D + h * W;
  for (int j = 0; j < per; ++j) {
    float o = 0.0f;
    for (int i = 0; i < 16; ++i) {
      o += s[i] * (float)vv[(ulong)i * D + h * W + lane + 32 * j];
    }
    up[lane + 32 * j] = (elt)(o * g);
  }
}

// ---------------------------------------------------------------------
// MLX's mx.random.normal(shape, key=mx.random.key(seed)) in float32 on
// its GPU, bit for bit: Threefry2x32-20 over counters (i, i + half) of
// the one key (seed >> 32, seed & 0xffffffff), word 0 to element i and
// word 1 to element i + half; uniform(nextafter(-1, 0), 1) as MLX forms
// it (bits / f32(UINT32_MAX), min with nextafter(1, 0), * 2 + low);
// MLX's erfinv (kernels/erf.h, its fma chains in its order); * sqrt(2).
//   0:out (f32) 1:k0 2:k1 3:half     grid {half}
static inline uint2
acd_threefry_(uint2 key, uint2 count)
{
  const uint ks[3] = {key.x, key.y, key.x ^ key.y ^ 0x1BD11BDAu};
  const uint rot[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
  uint x = count.x + ks[0];
  uint y = count.y + ks[1];
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 4; ++j) {
      const uint r = rot[i % 2][j];
      x += y;
      y = (y << r) | (y >> (32 - r));
      y ^= x;
    }
    x += ks[(i + 1) % 3];
    y += ks[(i + 2) % 3] + (uint)i + 1u;
  }
  return uint2(x, y);
}

static inline float
acd_erfinv_(float a)
{
  float t = metal::fma(a, 0.0f - a, 1.0f);
  t = metal::log(t);
  float p;
  if (metal::abs(t) > 6.125f) {
    p = 3.03697567e-10f;
    p = metal::fma(p, t, 2.93243101e-8f);
    p = metal::fma(p, t, 1.22150334e-6f);
    p = metal::fma(p, t, 2.84108955e-5f);
    p = metal::fma(p, t, 3.93552968e-4f);
    p = metal::fma(p, t, 3.02698812e-3f);
    p = metal::fma(p, t, 4.83185798e-3f);
    p = metal::fma(p, t, -2.64646143e-1f);
    p = metal::fma(p, t, 8.40016484e-1f);
  } else {
    p = 5.43877832e-9f;
    p = metal::fma(p, t, 1.43285448e-7f);
    p = metal::fma(p, t, 1.22774793e-6f);
    p = metal::fma(p, t, 1.12963626e-7f);
    p = metal::fma(p, t, -5.61530760e-5f);
    p = metal::fma(p, t, -1.47697632e-4f);
    p = metal::fma(p, t, 2.31468678e-3f);
    p = metal::fma(p, t, 1.15392581e-2f);
    p = metal::fma(p, t, -2.32015476e-1f);
    p = metal::fma(p, t, 8.86226892e-1f);
  }
  return a * p;
}

static inline float
acd_normal_(uint bits)
{
  // MLX: divide(bits, float(UINT32_MAX)) -- 4294967295 rounds to 2^32 --
  // minimum(., nextafter(1, 0)), range (1 - low = 2.0f exactly) * u + low.
  float u = (float)bits / 4294967296.0f;
  u = metal::min(u, as_type<float>(0x3f7fffffu));
  u = 2.0f * u + as_type<float>(0xbf7fffffu);
  return 1.41421354f * acd_erfinv_(u);
}

kernel void acd_mlx_normal(device float* out      [[buffer(0)]],
                           constant uint& k0      [[buffer(1)]],
                           constant uint& k1      [[buffer(2)]],
                           constant uint& half_n  [[buffer(3)]],
                           uint gid [[thread_position_in_grid]])
{
  if (gid >= half_n) { return; }
  const uint2 b = acd_threefry_(uint2(k0, k1), uint2(gid, gid + half_n));
  out[gid] = acd_normal_(b.x);
  out[gid + half_n] = acd_normal_(b.y);
}
