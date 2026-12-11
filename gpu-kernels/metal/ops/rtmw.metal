// rtmw.metal -- RTMW (open-mmlab/mmpose's whole-body RTMPose, a SimCC
// head over CSPNeXt + CSPNeXtPAFPN), every step of a forward on the GPU:
// the person crop (cv2.warpAffine's bilinear, bit for bit) with the
// normalization and the flip test's mirror, the network's convolutions
// (an implicit GEMM over NHWC activations, BatchNorm folded at load, the
// activation and a residual in its epilogue, reading and writing channel
// SLICES so a concat is where a conv writes), the depthwise 5x5, the
// CSP layers' channel attention, SPP's max pools, the nearest upsample,
// the pixel shuffle, the head's ScaleNorm + Linear, the gated attention
// unit's small GEMMs, and the SimCC decode (the flip average, the argmax,
// back into the picture).
//
// Activations are half (NHWC: a pixel's channels contiguous, `cs` apart,
// a slice starting at channel `co`); every sum is f32; the head from the
// flattened maps on is f32. Built without fast math: the warp's fused
// multiply-adds and roundings are the host's (pose-topdown.cc's
// warp_linear_u8, which is OpenCV's).

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

// ---- the crop -------------------------------------------------------------

constant float kRtMean[3] = {123.675f, 116.28f, 103.53f};
constant float kRtStd[3]  = {58.395f, 57.12f, 57.375f};

// Person p's crop of the planar u8 picture [3, h, w] (rows `row` bytes
// apart, planes `plane` apart) through its inverse warp minv[p] (6 floats,
// inverse_warp's), as the network's input NHWC [ih, iw, 3]: image p when
// `flip` is 0, images 2p (the crop) and 2p + 1 (its mirror) when it is 1.
// `crop`, when bound non-zero (dbg != 0), receives the u8 crop planar
// [3, ih, iw] of each person (the test's comparison with cv2).
//   0:src 1:minv 2:out 3:crop 4:p   grid (iw, ih, persons)
struct RtWarpP {
  int w, h, iw, ih;
  uint row, plane;
  int flip, dbg;
};

kernel void rtmw_warp(
    const device uchar* src  [[buffer(0)]],
    const device float* minv [[buffer(1)]],
    device elt*         out  [[buffer(2)]],
    device uchar*       crop [[buffer(3)]],
    constant RtWarpP&   p    [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y, n = (int)gid.z;
  if (x >= p.iw || y >= p.ih) { return; }
  const device float* m = minv + 6 * n;
  const float fy = float(y), fx = float(x);
  const float mx = precise::fma(fy, m[1], m[2]);
  const float my = precise::fma(fy, m[4], m[5]);
  const float sxf = precise::fma(m[0], fx, mx);
  const float syf = precise::fma(m[3], fx, my);
  const float flx = precise::floor(sxf), fly = precise::floor(syf);
  const int ix = int(flx), iy = int(fly);
  const float a = sxf - flx, b = syf - fly;
  const bool x0 = (uint)ix < (uint)p.w;
  const bool x1 = (uint)(ix + 1) < (uint)p.w;
  const bool y0 = (uint)iy < (uint)p.h;
  const bool y1 = (uint)(iy + 1) < (uint)p.h;
  const ulong r0 = (ulong)(uint)iy * p.row, r1 = r0 + p.row;
  const ulong oplane = (ulong)p.iw * (ulong)p.ih;
  const int imgs = p.flip != 0 ? 2 : 1;
  for (int c = 0; c < 3; ++c) {
    const device uchar* s = src + (ulong)c * p.plane;
    float f00 = (x0 && y0) ? float(s[r0 + (uint)ix]) : 0.0f;
    float f01 = (x1 && y0) ? float(s[r0 + (uint)(ix + 1)]) : 0.0f;
    float f10 = (x0 && y1) ? float(s[r1 + (uint)ix]) : 0.0f;
    float f11 = (x1 && y1) ? float(s[r1 + (uint)(ix + 1)]) : 0.0f;
    f00 = precise::fma(a, f01 - f00, f00);
    f10 = precise::fma(a, f11 - f10, f10);
    f00 = precise::fma(b, f10 - f00, f00);
    const float v = clamp(precise::rint(f00), 0.0f, 255.0f);
    if (p.dbg != 0) {
      crop[(ulong)n * 3ul * oplane + (ulong)c * oplane +
           (ulong)y * (ulong)p.iw + (ulong)x] = uchar(v);
    }
    const elt e = elt((v - kRtMean[c]) / kRtStd[c]);
    const ulong img = (ulong)(n * imgs);
    out[((img * (ulong)p.ih + (ulong)y) * (ulong)p.iw + (ulong)x) * 3ul +
        (ulong)c] = e;
    if (imgs == 2) {
      const ulong xm = (ulong)(p.iw - 1 - x);
      out[(((img + 1ul) * (ulong)p.ih + (ulong)y) * (ulong)p.iw + xm) *
              3ul + (ulong)c] = e;
    }
  }
}

// ---- the convolution ------------------------------------------------------

// A k x k convolution (stride s, zero padding k / 2), groups 1, as an
// implicit GEMM: rows the output pixels of one image (grid z), columns the
// output channels, depth the taps x input channels. The weight is
// [Cout, k k Cin] (tap-major: tap (ky, kx), then the input channel), the
// bias f32. Then the activation (0 none, 1 SiLU, 2 ReLU), then the
// residual (when `res_cs` is non-zero), one rounding to half.
// Tiles of 64 pixels x 64 channels, 32 deep, eight simdgroups of 16 x 32.
struct RtConvP {
  int H, W, Cin, in_cs, in_co;
  int OH, OW, Cout, out_cs, out_co;
  int k, stride, act;
  int res_cs, res_co;
};

constant constexpr int kCvBM = 64, kCvBN = 64, kCvBK = 32;

kernel void rtmw_conv(
    const device elt*   in   [[buffer(0)]],
    const device elt*   wt   [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device elt*         out  [[buffer(3)]],
    const device elt*   res  [[buffer(4)]],
    constant RtConvP&   p    [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]])
{
  threadgroup float tm[kCvBM * kCvBN];      // A | B, then C
  threadgroup float* As = tm;                // [64][32]
  threadgroup float* Bs = tm + kCvBM * kCvBK;  // [32][64]
  const int m0 = (int)tg.y * kCvBM, n0 = (int)tg.x * kCvBN;
  const int img = (int)tg.z;
  const int npix = p.OH * p.OW;
  const int pad = p.k / 2, KK = p.k * p.k;
  const ulong ldw = (ulong)KK * (ulong)p.Cin;
  const device elt* inb =
      in + (ulong)img * (ulong)p.H * (ulong)p.W * (ulong)p.in_cs +
      (ulong)p.in_co;
  // This thread's A row and B column, and the 8 depths it loads.
  const int ar = (int)lid >> 2, ak = ((int)lid & 3) * 8;
  const int m = m0 + ar;
  const bool mok = m < npix;
  const int oy = mok ? m / p.OW : 0, ox = mok ? m - oy * p.OW : 0;
  const int bn = (int)lid >> 2, bk = ((int)lid & 3) * 8;
  const int nn = n0 + bn;
  const bool nok = nn < p.Cout;
  const device elt* wrow = wt + (ulong)(nok ? nn : 0) * ldw;
  const bool vload = (p.Cin & 7) == 0 && (p.in_cs & 3) == 0 &&
                   (p.in_co & 3) == 0;
  const int sr = (int)sg >> 1, sc = (int)sg & 1;  // 4 x 2 simdgroups
  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  for (int t = 0; t < KK; ++t) {
    const int ky = t / p.k, kx = t - ky * p.k;
    const int iy = oy * p.stride + ky - pad, ix = ox * p.stride + kx - pad;
    const bool pin = mok && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W;
    const device elt* ap =
        inb + ((ulong)(pin ? iy : 0) * (ulong)p.W + (ulong)(pin ? ix : 0)) *
                  (ulong)p.in_cs;
    const device elt* bp = wrow + (ulong)t * (ulong)p.Cin;
    for (int c0 = 0; c0 < p.Cin; c0 += kCvBK) {
      const int ca = c0 + ak;
      threadgroup float* ad = As + ar * kCvBK + ak;
      if (vload && ca + 8 <= p.Cin) {
        if (pin) {
          const float4 v0 = float4(*(const device vec<elt, 4>*)(ap + ca));
          const float4 v1 =
              float4(*(const device vec<elt, 4>*)(ap + ca + 4));
          ad[0] = v0.x; ad[1] = v0.y; ad[2] = v0.z; ad[3] = v0.w;
          ad[4] = v1.x; ad[5] = v1.y; ad[6] = v1.z; ad[7] = v1.w;
        } else {
          for (int q = 0; q < 8; ++q) { ad[q] = 0.0f; }
        }
      } else {
        for (int q = 0; q < 8; ++q) {
          ad[q] = (pin && ca + q < p.Cin) ? float(ap[ca + q]) : 0.0f;
        }
      }
      const int cb = c0 + bk;
      if (vload && cb + 8 <= p.Cin && nok) {
        const float4 v0 = float4(*(const device vec<elt, 4>*)(bp + cb));
        const float4 v1 = float4(*(const device vec<elt, 4>*)(bp + cb + 4));
        Bs[(bk + 0) * kCvBN + bn] = v0.x;
        Bs[(bk + 1) * kCvBN + bn] = v0.y;
        Bs[(bk + 2) * kCvBN + bn] = v0.z;
        Bs[(bk + 3) * kCvBN + bn] = v0.w;
        Bs[(bk + 4) * kCvBN + bn] = v1.x;
        Bs[(bk + 5) * kCvBN + bn] = v1.y;
        Bs[(bk + 6) * kCvBN + bn] = v1.z;
        Bs[(bk + 7) * kCvBN + bn] = v1.w;
      } else {
        for (int q = 0; q < 8; ++q) {
          Bs[(bk + q) * kCvBN + bn] =
              (nok && cb + q < p.Cin) ? float(bp[cb + q]) : 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kk = 0; kk < kCvBK; kk += 8) {
        simdgroup_float8x8 a[2], b[4];
        for (int i = 0; i < 2; ++i) {
          simdgroup_load(a[i], As + (sr * 16 + i * 8) * kCvBK + kk, kCvBK);
        }
        for (int j = 0; j < 4; ++j) {
          simdgroup_load(b[j], Bs + kk * kCvBN + sc * 32 + j * 8, kCvBN);
        }
        for (int i = 0; i < 2; ++i) {
          for (int j = 0; j < 4; ++j) {
            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(acc[i][j], tm + (sr * 16 + i * 8) * kCvBN + sc * 32 +
                                     j * 8, kCvBN);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong obase = (ulong)img * (ulong)npix * (ulong)p.out_cs +
                      (ulong)p.out_co;
  const ulong rbase = (ulong)img * (ulong)npix * (ulong)p.res_cs +
                      (ulong)p.res_co;
  for (int e = (int)lid; e < kCvBM * kCvBN; e += 256) {
    const int r = e / kCvBN, c = e - r * kCvBN;
    const int mm = m0 + r, n = n0 + c;
    if (mm >= npix || n >= p.Cout) { continue; }
    float v = tm[e] + bias[n];
    if (p.act == 1) {
      v = v / (1.0f + exp(-v));
    } else if (p.act == 2) {
      v = max(v, 0.0f);
    }
    if (p.res_cs != 0) {
      v += float(res[rbase + (ulong)mm * (ulong)p.res_cs + (ulong)n]);
    }
    out[obase + (ulong)mm * (ulong)p.out_cs + (ulong)n] = elt(v);
  }
}

// The depthwise k x k (stride 1, padding k / 2) with its folded bias and
// SiLU: weight [k k, C] tap-major. Contiguous NHWC [H, W, C] in and out.
//   grid (C, H W, images)
struct RtDwP {
  int H, W, C, k;
};

kernel void rtmw_dw(
    const device elt*   in   [[buffer(0)]],
    const device elt*   wt   [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device elt*         out  [[buffer(3)]],
    constant RtDwP&     p    [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, pix = (int)gid.y, img = (int)gid.z;
  if (c >= p.C || pix >= p.H * p.W) { return; }
  const int y = pix / p.W, x = pix - y * p.W, pad = p.k / 2;
  const ulong base = (ulong)img * (ulong)p.H * (ulong)p.W * (ulong)p.C;
  float s = 0.0f;
  for (int ky = 0; ky < p.k; ++ky) {
    const int iy = y + ky - pad;
    if (iy < 0 || iy >= p.H) { continue; }
    for (int kx = 0; kx < p.k; ++kx) {
      const int ix = x + kx - pad;
      if (ix < 0 || ix >= p.W) { continue; }
      s += float(in[base + ((ulong)iy * (ulong)p.W + (ulong)ix) *
                                (ulong)p.C + (ulong)c]) *
           float(wt[(ulong)(ky * p.k + kx) * (ulong)p.C + (ulong)c]);
    }
  }
  const float v = s + bias[c];
  out[base + (ulong)pix * (ulong)p.C + (ulong)c] = elt(v / (1.0f + exp(-v)));
}

// ---- the CSP layer's channel attention ------------------------------------

// Each image's channel means over its pixels, f32 [images, C]: a
// threadgroup of 256 threads = 32 channels x 8 pixel lanes.
//   0:x 1:mean 2:HW 3:C   grid (ceil(C / 32) 256, images)  tg 256
kernel void rtmw_chan_mean(
    const device elt* x    [[buffer(0)]],
    device float*     mean [[buffer(1)]],
    constant int&     HW   [[buffer(2)]],
    constant int&     C    [[buffer(3)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  threadgroup float part[256];
  const int c = (int)tg.x * 32 + ((int)lid & 31), lane = (int)lid >> 5;
  const int img = (int)tg.y;
  float s = 0.0f;
  if (c < C) {
    const device elt* b = x + (ulong)img * (ulong)HW * (ulong)C + (ulong)c;
    for (int q = lane; q < HW; q += 8) { s += float(b[(ulong)q * (ulong)C]); }
  }
  part[lid] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0 && c < C) {
    float t = 0.0f;
    for (int q = 0; q < 8; ++q) { t += part[q * 32 + ((int)lid & 31)]; }
    mean[(ulong)img * (ulong)C + (ulong)c] = t / float(HW);
  }
}

// a = hardsigmoid(W mean + b) (torch's relu6(x + 3) / 6), W f32 [C, C].
//   grid (C, images)
kernel void rtmw_chan_fc(
    const device float* mean [[buffer(0)]],
    const device float* wt   [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device float*       a    [[buffer(3)]],
    constant int&       C    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int o = (int)gid.x, img = (int)gid.y;
  if (o >= C) { return; }
  const device float* mv = mean + (ulong)img * (ulong)C;
  const device float* w = wt + (ulong)o * (ulong)C;
  float s = 0.0f;
  for (int c = 0; c < C; ++c) { s += w[c] * mv[c]; }
  const float v = s + bias[o];
  a[(ulong)img * (ulong)C + (ulong)o] = clamp(v + 3.0f, 0.0f, 6.0f) / 6.0f;
}

// x *= a (per image and channel), in place. grid (C, HW, images)
kernel void rtmw_chan_scale(
    device elt*         x  [[buffer(0)]],
    const device float* a  [[buffer(1)]],
    constant int&       HW [[buffer(2)]],
    constant int&       C  [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, pix = (int)gid.y, img = (int)gid.z;
  if (c >= C || pix >= HW) { return; }
  const ulong i = ((ulong)img * (ulong)HW + (ulong)pix) * (ulong)C + (ulong)c;
  x[i] = elt(float(x[i]) * a[(ulong)img * (ulong)C + (ulong)c]);
}

// ---- SPP, upsample, pixel shuffle -----------------------------------------

// SPP's three max pools (5, 9, 13; stride 1; padding k / 2, which reads
// as -inf) of the slice [0, C) of x [H, W, 4 C], into slices C, 2 C, 3 C.
//   grid (C, HW, images)
kernel void rtmw_maxpool(
    device elt*   x [[buffer(0)]],
    constant int& H [[buffer(1)]],
    constant int& W [[buffer(2)]],
    constant int& C [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, pix = (int)gid.y, img = (int)gid.z;
  if (c >= C || pix >= H * W) { return; }
  const int y = pix / W, xx = pix - y * W;
  const ulong cs = 4ul * (ulong)C;
  const ulong base = (ulong)img * (ulong)H * (ulong)W * cs;
  float m5 = -INFINITY, m9 = -INFINITY, m13 = -INFINITY;
  for (int dy = -6; dy <= 6; ++dy) {
    const int iy = y + dy;
    if (iy < 0 || iy >= H) { continue; }
    for (int dx = -6; dx <= 6; ++dx) {
      const int ix = xx + dx;
      if (ix < 0 || ix >= W) { continue; }
      const float v =
          float(x[base + ((ulong)iy * (ulong)W + (ulong)ix) * cs + (ulong)c]);
      const int d = max(abs(dy), abs(dx));
      m13 = max(m13, v);
      if (d <= 4) { m9 = max(m9, v); }
      if (d <= 2) { m5 = max(m5, v); }
    }
  }
  device elt* o = x + base + (ulong)pix * cs + (ulong)c;
  o[(ulong)C] = elt(m5);
  o[2ul * (ulong)C] = elt(m9);
  o[3ul * (ulong)C] = elt(m13);
}

// Copies a slice: src [H, W] channels [sco, sco + C) of `scs` into dst
// [H up, W up] channels [dco, dco + C) of `dcs`, `up` 1 or 2 (nearest).
//   grid (C, dst HW, images)
struct RtCopyP {
  int H, W, C, scs, sco, dcs, dco, up;
};

kernel void rtmw_copy(
    const device elt* src [[buffer(0)]],
    device elt*       dst [[buffer(1)]],
    constant RtCopyP& p   [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int DW = p.W * p.up, DH = p.H * p.up;
  const int c = (int)gid.x, pix = (int)gid.y, img = (int)gid.z;
  if (c >= p.C || pix >= DH * DW) { return; }
  const int y = pix / DW, x = pix - y * DW;
  const int sy = y / p.up, sx = x / p.up;
  dst[((ulong)img * (ulong)DH * (ulong)DW + (ulong)pix) * (ulong)p.dcs +
      (ulong)(p.dco + c)] =
      src[((ulong)img * (ulong)p.H * (ulong)p.W +
           (ulong)(sy * p.W + sx)) * (ulong)p.scs + (ulong)(p.sco + c)];
}

// torch's pixel_shuffle(x, 2) of x [H, W, C] (contiguous) into dst
// [2 H, 2 W] channels [0, C / 4) of `dcs`: out channel c at (2 h + i,
// 2 w + j) is in channel c 4 + i 2 + j at (h, w).  grid (C/4, 4HW, images)
kernel void rtmw_shuffle(
    const device elt* src [[buffer(0)]],
    device elt*       dst [[buffer(1)]],
    constant int&     H   [[buffer(2)]],
    constant int&     W   [[buffer(3)]],
    constant int&     C   [[buffer(4)]],
    constant int&     dcs [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int co = C / 4, DW = 2 * W;
  const int c = (int)gid.x, pix = (int)gid.y, img = (int)gid.z;
  if (c >= co || pix >= 4 * H * W) { return; }
  const int y = pix / DW, x = pix - y * DW;
  const int i = y & 1, j = x & 1, h = y >> 1, w = x >> 1;
  dst[((ulong)img * 4ul * (ulong)H * (ulong)W + (ulong)pix) * (ulong)dcs +
      (ulong)c] =
      src[((ulong)img * (ulong)H * (ulong)W + (ulong)(h * W + w)) *
              (ulong)C + (ulong)(c * 4 + i * 2 + j)];
}

// ---- the head --------------------------------------------------------------

// A keypoint's map (channel k of the final layer's [HW, K] output,
// flattened in pixel order) ScaleNorm-ed -- x / max(|x| HW^-1/2, 1e-5) g
// -- then the Linear [D, HW] (no bias), into f[img, k, off .. off + D)
// (rows `ldf` apart). One threadgroup a (k, image).
//   0:x 1:w 2:f 3:p   grid (K 128, images)  tg 128
struct RtMlpP {
  int HW, K, D, ldf, off;
  float g;
};

kernel void rtmw_head_mlp(
    const device elt*   x  [[buffer(0)]],
    const device float* wt [[buffer(1)]],
    device float*       f  [[buffer(2)]],
    constant RtMlpP&    p  [[buffer(3)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  threadgroup float xs[1024];
  threadgroup float part[128];
  const int k = (int)tg.x, img = (int)tg.y;
  const device elt* xb = x + (ulong)img * (ulong)p.HW * (ulong)p.K;
  float s = 0.0f;
  for (int q = (int)lid; q < p.HW; q += 128) {
    const float v = float(xb[(ulong)q * (ulong)p.K + (ulong)k]);
    xs[q] = v;
    s += v * v;
  }
  part[lid] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (int q = 0; q < 128; ++q) { t += part[q]; }
    part[0] = max(sqrt(t) * rsqrt(float(p.HW)), 1e-5f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sc = p.g / part[0];
  device float* fo = f + ((ulong)img * (ulong)p.K + (ulong)k) * (ulong)p.ldf +
                     (ulong)p.off;
  for (int d = (int)lid; d < p.D; d += 128) {
    const device float* w = wt + (ulong)d * (ulong)p.HW;
    float a = 0.0f;
    for (int q = 0; q < p.HW; ++q) { a += w[q] * xs[q]; }
    fo[d] = a * sc;
  }
}

// ScaleNorm of f [rows, D] f32 rows into out: x / max(|x| D^-1/2, 1e-5) g.
//   grid (rows 64)  tg 64
kernel void rtmw_scalenorm(
    const device float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant int&       D   [[buffer(2)]],
    constant float&     g   [[buffer(3)]],
    uint  r   [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  threadgroup float part[64];
  const device float* xr = x + (ulong)r * (ulong)D;
  float s = 0.0f;
  for (int q = (int)lid; q < D; q += 64) { s += xr[q] * xr[q]; }
  part[lid] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (int q = 0; q < 64; ++q) { t += part[q]; }
    part[0] = max(sqrt(t) * rsqrt(float(D)), 1e-5f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sc = g / part[0];
  for (int q = (int)lid; q < D; q += 64) {
    out[(ulong)r * (ulong)D + (ulong)q] = xr[q] * sc;
  }
}

// C[b, m, n] = sum_k A[b, m, k] B[b, n, k], f32, with B's elements
// (n, k) at n sbn + k sbk (a weight's [N, K] is sbn K, sbk 1, batch
// stride 0; an activation read as its transpose swaps them). Then the
// epilogue: 0 the sum, 1 SiLU, 2 relu(sum scale)^2, 3 sum X[b, m, n],
// 4 sum + vec[n] X[b, m, n].   grid (N, M, batch)
struct RtMmP {
  int M, N, K;
  int lda, sbn, sbk, ldc, ldx;
  uint sa, sb, sc, sx;
  int epi;
  float scale;
};

kernel void rtmw_mm(
    const device float* A   [[buffer(0)]],
    const device float* B   [[buffer(1)]],
    device float*       C   [[buffer(2)]],
    const device float* X   [[buffer(3)]],
    const device float* vec [[buffer(4)]],
    constant RtMmP&     p   [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int n = (int)gid.x, m = (int)gid.y, b = (int)gid.z;
  if (n >= p.N || m >= p.M) { return; }
  const device float* a = A + (ulong)b * p.sa + (ulong)m * (ulong)p.lda;
  const device float* bb = B + (ulong)b * p.sb + (ulong)n * (ulong)p.sbn;
  float s = 0.0f;
  for (int k = 0; k < p.K; ++k) { s += a[k] * bb[(ulong)k * (ulong)p.sbk]; }
  const ulong xi = (ulong)b * p.sx + (ulong)m * (ulong)p.ldx + (ulong)n;
  if (p.epi == 1) {
    s = s / (1.0f + exp(-s));
  } else if (p.epi == 2) {
    const float r = max(s * p.scale, 0.0f);
    s = r * r;
  } else if (p.epi == 3) {
    s = s * X[xi];
  } else if (p.epi == 4) {
    s = s + vec[n] * X[xi];
  }
  C[(ulong)b * p.sc + (ulong)m * (ulong)p.ldc + (ulong)n] = s;
}

// The gated attention unit's q and k from uv's `base` columns (offset
// `off`, rows `ld` apart): q = base gamma[0] + beta[0], k = base gamma[1]
// + beta[1], each [rows, S].   grid (S, rows)
kernel void rtmw_gau_qk(
    const device float* uv    [[buffer(0)]],
    const device float* gamma [[buffer(1)]],
    const device float* beta  [[buffer(2)]],
    device float*       q     [[buffer(3)]],
    device float*       k     [[buffer(4)]],
    constant int&       S     [[buffer(5)]],
    constant int&       ld    [[buffer(6)]],
    constant int&       off   [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int s = (int)gid.x, r = (int)gid.y;
  if (s >= S) { return; }
  const float b = uv[(ulong)r * (ulong)ld + (ulong)(off + s)];
  q[(ulong)r * (ulong)S + (ulong)s] = b * gamma[s] + beta[s];
  k[(ulong)r * (ulong)S + (ulong)s] = b * gamma[S + s] + beta[S + s];
}

// ---- the decode ------------------------------------------------------------

// Person p, keypoint k: the SimCC vectors (with the flip test, image 2p's
// averaged with image 2p + 1's of the mirrored keypoint, x reversed:
// mmpose's flip_vectors), the first argmax of each, the score the smaller
// maximum, a location -1 where the score is not positive, / the split
// ratio, then into the picture: loc / input size scale + center - scale / 2
// (cs[p] = center x, y, scale w, h). Out [persons, K, 3]; the averaged
// vectors into avg [persons, K, Wx + Wy] when dbg.
struct RtDecP {
  int K, Wx, Wy, flip, dbg;
  float ratio, in_w, in_h;
};

kernel void rtmw_decode(
    const device float* px   [[buffer(0)]],
    const device float* py   [[buffer(1)]],
    const device int*   fidx [[buffer(2)]],
    const device float* cs   [[buffer(3)]],
    device float*       out  [[buffer(4)]],
    device float*       avg  [[buffer(5)]],
    constant RtDecP&    p    [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int k = (int)gid.x, n = (int)gid.y;
  if (k >= p.K) { return; }
  const int imgs = p.flip != 0 ? 2 : 1;
  const ulong i0 = (ulong)(n * imgs);
  const int kf = p.flip != 0 ? fidx[k] : k;
  device float* av = avg + ((ulong)n * (ulong)p.K + (ulong)k) *
                               (ulong)(p.Wx + p.Wy);
  float bx = -INFINITY, by = -INFINITY;
  int lx = 0, ly = 0;
  const device float* ax = px + (i0 * (ulong)p.K + (ulong)k) * (ulong)p.Wx;
  const device float* fx =
      px + ((i0 + 1ul) * (ulong)p.K + (ulong)kf) * (ulong)p.Wx;
  for (int j = 0; j < p.Wx; ++j) {
    float v = ax[j];
    if (imgs == 2) { v = (v + fx[p.Wx - 1 - j]) * 0.5f; }
    if (p.dbg != 0) { av[j] = v; }
    if (v > bx) { bx = v; lx = j; }
  }
  const device float* ay = py + (i0 * (ulong)p.K + (ulong)k) * (ulong)p.Wy;
  const device float* fy =
      py + ((i0 + 1ul) * (ulong)p.K + (ulong)kf) * (ulong)p.Wy;
  for (int j = 0; j < p.Wy; ++j) {
    float v = ay[j];
    if (imgs == 2) { v = (v + fy[j]) * 0.5f; }
    if (p.dbg != 0) { av[p.Wx + j] = v; }
    if (v > by) { by = v; ly = j; }
  }
  const float val = bx > by ? by : bx;
  float kx = float(lx), ky = float(ly);
  if (val <= 0.0f) { kx = -1.0f; ky = -1.0f; }
  kx = kx / p.ratio;
  ky = ky / p.ratio;
  const device float* c = cs + 4 * n;
  device float* o = out + ((ulong)n * (ulong)p.K + (ulong)k) * 3ul;
  o[0] = kx / p.in_w * c[2] + c[0] - 0.5f * c[2];
  o[1] = ky / p.in_h * c[3] + c[1] - 0.5f * c[3];
  o[2] = val;
}
