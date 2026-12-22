// triposplat.metal -- TripoSplat's own ops (generative-models/triposplat/):
// the attention's q / k under its content-dependent rotary embedding
// (RePo3DRotaryEmbedding) and per-head RMSNorm, and the RePo layer's gated
// activation. The projections, the LayerNorms, the residuals and the MLP's
// activation are TRELLIS.2's kernels (trellis2.metal) and the shared GEMM
// route; the attention is the steel flash kernel.
//
// Element (storage) type: half (the reference runs the flow model and the
// decoder in fp16). Math is f32; where the reference rounds an intermediate
// to its dtype, so does this.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// q or k of one head (64 wide) of token `tok`, read at src + tok * ld_in +
// head * 64: where `rope`, each ADJACENT pair j (torch.view_as_complex)
// rotated by delta[tok, head, axis(j)] * freq[j] * pi -- axis 0 for pairs
// 0..9, 1 for 10..19, 2 for 20..31 (RePo's 20 / 20 / 24 dims) -- in f32 and
// rounded to the dtype (apply_rotary_emb's type_as); then MultiHeadRMSNorm,
// x / max(|x|, 1e-12) * gamma * 8, rounded. A simdgroup a (token, head),
// lane j its pair j.
//   0:src 1:dst 2:gamma f32 [H, 64] 3:delta elt [N, 3 H] 4:freq f32 [32]
//   5:ld_in 6:ld_out 7:rope 8:H   grid (32, N, H), threadgroup (32, 1, 1)
kernel void ts_qk_rope_norm(
    const device elt*   src    [[buffer(0)]],
    device elt*         dst    [[buffer(1)]],
    const device float* gamma  [[buffer(2)]],
    const device elt*   delta  [[buffer(3)]],
    const device float* freq   [[buffer(4)]],
    constant int&       ld_in  [[buffer(5)]],
    constant int&       ld_out [[buffer(6)]],
    constant int&       rope   [[buffer(7)]],
    constant int&       H      [[buffer(8)]],
    uint3 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
  const ulong tok = gid.y, hh = gid.z;
  const ulong bi = tok * (ulong)ld_in + hh * 64u + (ulong)lane * 2u;
  const ulong bo = tok * (ulong)ld_out + hh * 64u + (ulong)lane * 2u;
  float a = (float)src[bi], b = (float)src[bi + 1u];
  if (rope) {
    const int j = (int)lane;
    const int axis = j < 10 ? 0 : (j < 20 ? 1 : 2);
    const float d = (float)delta[tok * (ulong)(3 * H) + hh * 3u +
                                 (ulong)axis];
    const float ang = d * freq[j] * M_PI_F;
    const float c = precise::cos(ang), s = precise::sin(ang);
    const float ra = a * c - b * s, rb = a * s + b * c;
    a = float(elt(ra));
    b = float(elt(rb));
  }
  const float ss = simd_sum(a * a + b * b);
  const float inv = 1.0f / max(sqrt(ss), 1e-12f);
  const ulong g = hh * 64u + (ulong)lane * 2u;
  dst[bo] = elt(a * inv * gamma[g] * 8.0f);
  dst[bo + 1u] = elt(b * inv * gamma[g + 1u] * 8.0f);
}

// RePo's gated map: out[n, j] = silu(g[n, j]) * c[n, j] for a row of
// gate | content (2 W wide), rounded once.
//   0:gc elt [N, 2 W] 1:out elt [N, W] 2:W 3:n (= N W)   grid (n)
kernel void ts_gated(
    const device elt* gc  [[buffer(0)]],
    device elt*       out [[buffer(1)]],
    constant int&     W   [[buffer(2)]],
    constant uint&    n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const uint r = gid / (uint)W, j = gid % (uint)W;
  const float g = (float)gc[(ulong)r * (ulong)(2 * W) + j];
  const float c = (float)gc[(ulong)r * (ulong)(2 * W) + (ulong)W + j];
  out[gid] = elt(g / (1.0f + exp(-g)) * c);
}

// Rows [r0, r0 + rows) of x (D wide) set to one row `row` (a broadcast):
// the zero condition's context, every token of it the same row.
//   0:row elt [D] 1:x 2:D 3:r0 4:n (= rows D)   grid (n)
kernel void ts_fill_rows(
    const device elt* row [[buffer(0)]],
    device elt*       x   [[buffer(1)]],
    constant int&     D   [[buffer(2)]],
    constant int&     r0  [[buffer(3)]],
    constant uint&    n   [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  x[(ulong)r0 * (ulong)D + gid] = row[gid % (uint)D];
}
