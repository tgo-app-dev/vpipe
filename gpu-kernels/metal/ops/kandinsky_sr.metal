// kandinsky_sr.metal -- Kandinsky ImageSR 2.0's own small ops
// (generative-models/kandinsky-sr/): the latent tile's patch rows, the
// per-head q / k RMSNorm with the rotary embedding, the baked cross-
// attention bias and the one step. The GEMMs, the LayerNorm modulation,
// the gated residuals, the GELU and the attention are shared kernels
// (relayvsr::Ops).
//
// Element (storage) type: half by default; -DVPIPE_ELT=bfloat for the bf16
// library (the model runs bf16). Math is f32 throughout; where the
// reference rounds an intermediate to its dtype, so does this.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// A latent tile f32 [C, H, W] (the VAE's posterior mean times its scaling
// factor) as the model's patch rows [(H / 2) (W / 2), 4 C] in the element
// type, rounded once: the reference hands the transformer
// `latent.to(dtype)` channel-last and patchifies (pt, ph, pw, c) -- the
// channel INNERMOST, feature (ph * 2 + pw) * C + c.
//   0:lat 1:rows 2:C 3:H 4:W   grid (4 C, rows)
kernel void ksr_patch_rows(
    const device float* lat  [[buffer(0)]],
    device elt*         rows [[buffer(1)]],
    constant int&       C    [[buffer(2)]],
    constant int&       H    [[buffer(3)]],
    constant int&       W    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int f = (int)gid.x, n = (int)gid.y;
  const int gw = W / 2;
  if (f >= 4 * C || n >= (H / 2) * gw) { return; }
  const int c = f % C, q = f / C;
  const int y = 2 * (n / gw) + q / 2, x = 2 * (n % gw) + q % 2;
  rows[(ulong)n * (ulong)(4 * C) + (ulong)f] =
      elt(lat[((ulong)c * (ulong)H + (ulong)y) * (ulong)W + (ulong)x]);
}

// THE q / k NORM AND ROTATION, in place on a token-major [N, ld] buffer of
// NH heads of 128: per (token, head) an RMSNorm over the head with eps
// (nn.RMSNorm(head_dim) with no eps: float32's epsilon) times its weight,
// then each ADJACENT PAIR (2i, 2i + 1) rotated by the token's angle i --
// Kandinsky5RoPE3D's rope matrix [[cos, -sin], [sin, cos]] applied as
// apply_rotary does. Computed in f32 and rounded ONCE (the reference
// rounds after the norm and again after the rotation).
//   0:x 1:w[128] 2:cos f32[N, 64] 3:sin f32[N, 64] 4:ld 5:eps
//   grid (32, N, NH), threadgroup (32, 1, 1): a simdgroup a head, a lane
//   two pairs.
kernel void ksr_qk_norm_rope(
    device elt*         x    [[buffer(0)]],
    const device elt*   w    [[buffer(1)]],
    const device float* tcos [[buffer(2)]],
    const device float* tsin [[buffer(3)]],
    constant int&       ld   [[buffer(4)]],
    constant float&     eps  [[buffer(5)]],
    uint3 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
  const ulong tok = gid.y, hh = gid.z;
  const ulong base = tok * (ulong)ld + hh * 128u + (ulong)lane * 4u;
  float v[4];
  float ss = 0.0f;
  for (int i = 0; i < 4; ++i) {
    v[i] = (float)x[base + (ulong)i];
    ss += v[i] * v[i];
  }
  ss = simd_sum(ss);
  const float inv = rsqrt(ss / 128.0f + eps);
  for (int p = 0; p < 2; ++p) {
    const int pair = (int)lane * 2 + p;
    const float a = v[2 * p] * inv * (float)w[2 * pair];
    const float b = v[2 * p + 1] * inv * (float)w[2 * pair + 1];
    const float c = tcos[tok * 64u + (ulong)pair];
    const float s = tsin[tok * 64u + (ulong)pair];
    x[base + (ulong)(2 * p)]     = elt(a * c - b * s);
    x[base + (ulong)(2 * p + 1)] = elt(a * s + b * c);
  }
}

// THE BAKED CROSS-ATTENTION: with its text fixed at four zero tokens the
// cross-attention adds one vector a timestep to every token, which the
// bundle ships as `xattn_bias_table` (f32). x = elt(float(x) + b), in
// place.   0:x 1:b f32[D] 2:D 3:n   grid (n)
kernel void ksr_res_bias(
    device elt*         x [[buffer(0)]],
    const device float* b [[buffer(1)]],
    constant int&       D [[buffer(2)]],
    constant uint&      n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[gid] = elt((float)x[gid] + b[gid % (uint)D]);
}

// THE ONE STEP. The head's rows [N, 4 C] un-patchified onto the latent
// tile -- the CHANNEL outermost, feature c * 4 + ph * 2 + pw (the out
// layer's view(..., -1, pt, ph, pw)) -- and taken from the source latent:
// x0 = lq - t v, in f32 as the pipeline computes it, written f32 and as
// the f16 the VAE decodes.
//   0:v 1:lq f32[C, H, W] 2:x0 f32[C, H, W] 3:x0 f16[C, H, W] 4:C 5:H 6:W
//   7:t   grid (W, H, C)
kernel void ksr_x0(
    const device elt*   v    [[buffer(0)]],
    const device float* lq   [[buffer(1)]],
    device float*       x0   [[buffer(2)]],
    device half*        x0h  [[buffer(3)]],
    constant int&       C    [[buffer(4)]],
    constant int&       H    [[buffer(5)]],
    constant int&       W    [[buffer(6)]],
    constant float&     t    [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int X = (int)gid.x, Y = (int)gid.y, c = (int)gid.z;
  if (X >= W || Y >= H || c >= C) { return; }
  const ulong row = (ulong)(Y / 2) * (ulong)(W / 2) + (ulong)(X / 2);
  const ulong col = (ulong)(c * 4 + (Y % 2) * 2 + (X % 2));
  const ulong li = ((ulong)c * (ulong)H + (ulong)Y) * (ulong)W + (ulong)X;
  const float tv = t * (float)v[row * (ulong)(4 * C) + col];
  const float r = lq[li] - tv;
  x0[li] = r;
  x0h[li] = half(r);
}
