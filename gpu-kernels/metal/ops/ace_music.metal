// ace_music.metal -- the non-GEMM ops of ACE-Music V1 Flash's audio decoder
// (generative-models/ace-music/metal-ace-music-decoder.h). Its 1x1 convs
// are dense_gemm's steel GEMMs and its 3x3 convs the shared gather conv;
// everything around them is here.
//
// LAYOUT: channel-LAST f16 grids, row t * F + f (time t, bin f), C
// channels a row. Sums and the snake in f32.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------
// The folded Snake: y = x + inverse_beta * sin(alpha * x)^2, in the
// reference's order (x * a, sin, square, * ib, + x), one parameter per
// CHANNEL (`bins` 0: index c) or per frequency BIN (`bins` F: index
// (row % F), the bin of row t * F + f), four channels a thread.
//   0:in 1:out 2:alpha 3:inverse_beta 4:n4 (elements / 4) 5:C 6:bins
kernel void ace_snake_f16(const device half4* in     [[buffer(0)]],
                          device half4* out          [[buffer(1)]],
                          const device float* alpha  [[buffer(2)]],
                          const device float* ib     [[buffer(3)]],
                          const constant uint& n4    [[buffer(4)]],
                          const constant uint& C     [[buffer(5)]],
                          const constant uint& bins  [[buffer(6)]],
                          uint gid [[thread_position_in_grid]])
{
  if (gid >= n4) { return; }
  const uint e = gid * 4;
  const float4 x = float4(in[gid]);
  float4 a, b;
  if (bins == 0) {
    const uint c = e % C;
    a = float4(alpha[c], alpha[c + 1], alpha[c + 2], alpha[c + 3]);
    b = float4(ib[c], ib[c + 1], ib[c + 2], ib[c + 3]);
  } else {
    const uint f = (e / C) % bins;
    a = float4(alpha[f]);
    b = float4(ib[f]);
  }
  float4 y = x * a;
  y = precise::sin(y);
  y = y * y;
  y = y * b;
  out[gid] = half4(y + x);
}

// ---------------------------------------------------------------------
// A transposed conv's phases into place, plus the block's shortcut,
// nearest-upsampled. `p` is the phase conv's output, [T * F, P * C] with
// column (rt * sf + rf) * C + c the output at time t * st + rt, bin
// f * sf + rf; `s` the shortcut [T * F, C] at the INPUT grid. Out is the
// output grid [(T st) (F sf), C]. Where st == 1 the phase layout IS the
// output's (each element lands on its own index), so `out` may be `p`.
//   0:p 1:s 2:out 3:n4 (elements of p / 4) 4:F 5:C 6:st 7:sf
kernel void ace_up_add_f16(const device half4* p   [[buffer(0)]],
                           const device half4* s   [[buffer(1)]],
                           device half4* out       [[buffer(2)]],
                           const constant uint& n4 [[buffer(3)]],
                           const constant uint& F  [[buffer(4)]],
                           const constant uint& C  [[buffer(5)]],
                           const constant uint& st [[buffer(6)]],
                           const constant uint& sf [[buffer(7)]],
                           uint gid [[thread_position_in_grid]])
{
  if (gid >= n4) { return; }
  const uint e   = gid * 4;
  const uint PC  = st * sf * C;
  const uint row = e / PC;
  const uint rem = e % PC;
  const uint ph  = rem / C;
  const uint c   = rem % C;
  const uint t = row / F, f = row % F;
  const uint rt = ph / sf, rf = ph % sf;
  const ulong dst =
      ((ulong)(t * st + rt) * (F * sf) + f * sf + rf) * C + c;
  const float4 v = float4(p[gid]) + float4(s[((ulong)row * C + c) / 4]);
  out[dst / 4] = half4(v);
}

// ---------------------------------------------------------------------
// The output conv: 7x7, pad 3, `cin` -> 2 (real, imaginary), f32 sums
// over the f16 grid [Tt * Fb, cin], into the inverse STFT's layout:
// spec[(t * (Fb + 1) + f) * 2 + {0, 1}] f32, the Nyquist bin (f == Fb)
// zero. Weights f32 [2, 7, 7, cin] as stored, bias [2].
//   0:x 1:w 2:b 3:spec 4:Tt 5:Fb 6:cin     grid {Fb + 1, Tt}
kernel void ace_out_conv_f16(const device half4* x    [[buffer(0)]],
                             const device float4* w   [[buffer(1)]],
                             const device float* b    [[buffer(2)]],
                             device float* spec       [[buffer(3)]],
                             const constant int& Tt   [[buffer(4)]],
                             const constant int& Fb   [[buffer(5)]],
                             const constant int& cin  [[buffer(6)]],
                             uint2 gid [[thread_position_in_grid]])
{
  const int f = (int)gid.x, t = (int)gid.y;
  if (f > Fb || t >= Tt) { return; }
  const long o = ((long)t * (Fb + 1) + f) * 2;
  if (f == Fb) {
    spec[o] = 0.0f;
    spec[o + 1] = 0.0f;
    return;
  }
  const int c4 = cin / 4;
  float re = 0.0f, im = 0.0f;
  for (int ky = 0; ky < 7; ++ky) {
    const int ty = t + ky - 3;
    if (ty < 0 || ty >= Tt) { continue; }
    for (int kx = 0; kx < 7; ++kx) {
      const int fx = f + kx - 3;
      if (fx < 0 || fx >= Fb) { continue; }
      const device half4* xr = x + ((long)ty * Fb + fx) * c4;
      const device float4* w0 = w + (ky * 7 + kx) * c4;
      const device float4* w1 = w0 + 49 * c4;
      for (int c = 0; c < c4; ++c) {
        const float4 v = float4(xr[c]);
        re += dot(v, w0[c]);
        im += dot(v, w1[c]);
      }
    }
  }
  spec[o] = re + b[0];
  spec[o + 1] = im + b[1];
}
