// ESRGAN / RRDB helpers (generative-models/esrgan/). The 3x3s themselves
// are dense_gemm's gather conv (and, on the matrix cores, conv2d_mma's
// hardware conv). What is left is the dense block's channel pack, the
// 0.2 residual, and a LeakyReLU for the int8 route, whose GEMM has no
// fused epilogue.
//
// f16 only. Activations are channel-last [H*W, C].

#include <metal_stdlib>
using namespace metal;

// out[row, 0:nf) = base, then ng growth maps of gc channels each.
//   0:base[HW,nf] 1..4:g[HW,gc] 5:out[HW, nf+ng*gc]
//   6:HW 7:nf 8:gc 9:ng.   grid {nf+ng*gc, HW}.
kernel void esrgan_pack_f16(
    const device half* base [[buffer(0)]],
    const device half* g0   [[buffer(1)]],
    const device half* g1   [[buffer(2)]],
    const device half* g2   [[buffer(3)]],
    const device half* g3   [[buffer(4)]],
    device half*       out  [[buffer(5)]],
    constant int&      HW   [[buffer(6)]],
    constant int&      nf   [[buffer(7)]],
    constant int&      gc   [[buffer(8)]],
    constant int&      ng   [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x;
  const int row = (int)gid.y;
  const int C = nf + ng * gc;
  if (c >= C || row >= HW) { return; }
  half v;
  if (c < nf) {
    v = base[(int64_t)row * nf + c];
  } else {
    const int k = (c - nf) / gc;
    const int ci = c - nf - k * gc;
    const device half* g = k == 0 ? g0 : k == 1 ? g1 : k == 2 ? g2 : g3;
    v = g[(int64_t)row * gc + ci];
  }
  out[(int64_t)row * C + c] = v;
}

// dst[i] = src[i].   0:src 1:dst 2:n.   grid {n}.
kernel void esrgan_copy_f16(
    const device half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint&     n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  dst[gid] = src[gid];
}

// x[i] = x[i] + s * d[i], one rounding. The RRDB and RDB residuals
// (s = 0.2) and the trunk shortcut (s = 1).
//   0:x (inout) 1:d 2:s 3:n.   grid {n}.
kernel void esrgan_scale_add_f16(
    device half*       x [[buffer(0)]],
    const device half* d [[buffer(1)]],
    constant float&    s [[buffer(2)]],
    constant uint&     n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = (float)x[gid] + s * (float)d[gid];
  x[gid] = (half)v;
}

// In-place LeakyReLU(0.2), for a conv the int8 GEMM wrote without one.
//   0:x 1:n.   grid {n}.
kernel void esrgan_lrelu_f16(
    device half*   x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float v = (float)x[gid];
  x[gid] = (half)(v >= 0.0f ? v : 0.2f * v);
}
