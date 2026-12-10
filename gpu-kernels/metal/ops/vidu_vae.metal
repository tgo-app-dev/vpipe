// vidu_vae.metal -- Vidu-S3's video VAE (generative-models/vidu-s3/
// metal-vidu-s3-vae.*): Wan2.2's 48-channel causal encoder and the
// LightVAE decoder (the release's engine/video_vae/wvae/wan2_2.py and
// light_wan2_2.py, read as data).
//
// Activations are f32, CHANNEL-LAST [T, H, W, C] per chunk. Every
// convolution (3x3x3 causal, 3x3 per frame, 3x1x1 in time, 1x1, the
// attention's two products) is ONE implicit GEMM: an operand element is
// read where it lies -- zero outside the clip, a nearest 2x upsample read
// through the source pixel, a causal convolution's two carried frames read
// from their own (half) buffer ahead of the chunk -- and rounded to half
// for the MMA, the products summed in f32, the bias (and an addend) added
// in f32. Rounding both operands to half is the precision the release's
// bf16 convolutions run at or better wherever the values are half-normal
// (they stay under ~40 in this network).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif
#define MLX_MTL_CONST static constant constexpr const
#define SIMD_SIZE 32

using namespace metal;

typedef bfloat bfloat16_t;
#include "mlx/backend/metal/kernels/complex.h"
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"

// ---- the convolution ------------------------------------------------------
//
// Output pixel (ot, oy, ox) reads input frame st = ot * ts + dt - tp, row
// sy = oy * ss + dy - sp, column sx = ox * ss + dx - sp (zero outside; with
// `up` the bounds are the upsampled 2 hi x 2 wi and the pixel is (sy / 2,
// sx / 2)). Input frames below `nc` come from xc (half, a causal
// convolution's carried frames), the rest from x. Weights half [cout, kp],
// column k = ((dt * kh + dy) * kw + dx) * cin + c, zero past k.
//   0:x 1:xc half 2:w half 3:b f32 4:add f32 5:y f32 6:params
//   grid (ceil(cout / 64) * 128, ceil(m / 64)), threadgroup 128
struct ViduVconvParams {
  int ti, hi, wi;   // input frames (the nc carried ones first) and size
  int to, ho, wo;   // output
  int cin, cout;
  int xs;           // floats (or halves) between input pixels: cin or more
  int kt, kh, kw;
  int ts, ss;       // strides
  int tp, sp;       // padding before, in time and space
  int up;           // 1: read through a nearest 2x upsample
  int nc;           // leading input frames read from xc
  int k, kp;        // kt * kh * kw * cin; padded to 64
  int m;            // to * ho * wo
  int add;          // 1: y += add (at the destination)
  int ilv;          // 1: column n of 2C to frame 2 t + n / C, channel n % C
  int bias;         // 1: + b
};

template <typename XT, int BM, int BN, int WM, int WN>
METAL_FUNC void vidu_vconv_impl(
    const device XT*    x,
    const device half*  xc,
    const device half*  w,
    const device float* b,
    const device float* add,
    device float*       y,
    constant ViduVconvParams& p,
    threadgroup half*   Xs,
    threadgroup half*   Ws,
    uint3 tgp, uint lid, uint sgid, uint lane)
{
  constexpr int BK = 64;
  constexpr int LD = BK + 8;
  constexpr int NT = WM * WN * 32;
  using mma_t = mlx::steel::BlockMMA<half, half, BM, BN, BK, WM, WN, false,
                                     true, LD, LD, float>;
  constexpr int TM = mma_t::TM, TN = mma_t::TN;
  const int m0 = (int)tgp.y * BM, n0 = (int)tgp.x * BN;
  if (m0 >= p.m || n0 >= p.cout) { return; }
  // K blocks to k (kp is the weight row stride: k shortened where a
  // causal convolution skips its dead leading taps).
  const int nkb = (p.k + BK - 1) / BK;
  mma_t mma(sgid, lane);

  constexpr int APT = BM * BK / NT;   // 32
  constexpr int ATR = BK / APT;
  const int a_row = (int)lid / ATR, a_col = ((int)lid % ATR) * APT;
  constexpr int BPT = BN * BK / NT;
  constexpr int BTR = BK / BPT;
  const int b_row = (int)lid / BTR, b_col = ((int)lid % BTR) * BPT;
  const int am = m0 + a_row, bn = n0 + b_row;
  const int hwo = p.ho * p.wo;
  const int at = am / hwo, ay = (am % hwo) / p.wo, ax = am % p.wo;
  const int hl = p.up ? 2 * p.hi : p.hi, wl = p.up ? 2 * p.wi : p.wi;
  const long fstride = (long)p.hi * p.wi * p.xs;
  const bool fast = (p.cin % APT) == 0 && (p.xs % 4) == 0;
  const int khw = p.kh * p.kw;

  for (int kb = 0; kb < nkb; ++kb) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* xd = Xs + a_row * LD + a_col;
    const int k0 = kb * BK + a_col;
    if (fast) {
      // APT columns inside one tap: one source pixel, read contiguous.
      bool ok = am < p.m && k0 < p.k;
      const int tap = ok ? k0 / p.cin : 0;
      const int c0 = k0 - tap * p.cin;
      const int dt = tap / khw, r = tap - dt * khw;
      const int dy = r / p.kw, dx = r - dy * p.kw;
      const int st = at * p.ts + dt - p.tp;
      int sy = ay * p.ss + dy - p.sp, sx = ax * p.ss + dx - p.sp;
      ok = ok && st >= 0 && st < p.ti && sy >= 0 && sy < hl && sx >= 0 &&
           sx < wl;
      if (p.up) { sy >>= 1; sx >>= 1; }
      if (!ok) {
        for (int j = 0; j < APT; ++j) { xd[j] = 0.0h; }
      } else if (st < p.nc) {
        const device half* s =
            xc + (long)st * fstride + ((long)sy * p.wi + sx) * p.xs + c0;
        for (int j = 0; j < APT; ++j) { xd[j] = s[j]; }
      } else {
        const device XT* s = x + (long)(st - p.nc) * fstride +
                             ((long)sy * p.wi + sx) * p.xs + c0;
        for (int j = 0; j < APT; ++j) { xd[j] = (half)s[j]; }
      }
    } else {
      int k = k0;
      int tap = k / p.cin, c = k - tap * p.cin;
      for (int j = 0; j < APT; ++j, ++k) {
        half v = 0.0h;
        if (am < p.m && k < p.k) {
          const int dt = tap / khw, r = tap - dt * khw;
          const int dy = r / p.kw, dx = r - dy * p.kw;
          const int st = at * p.ts + dt - p.tp;
          int sy = ay * p.ss + dy - p.sp, sx = ax * p.ss + dx - p.sp;
          if (st >= 0 && st < p.ti && sy >= 0 && sy < hl && sx >= 0 &&
              sx < wl) {
            if (p.up) { sy >>= 1; sx >>= 1; }
            const long o = ((long)sy * p.wi + sx) * p.xs + c;
            v = st < p.nc ? xc[(long)st * fstride + o]
                          : (half)x[(long)(st - p.nc) * fstride + o];
          }
        }
        xd[j] = v;
        if (++c == p.cin) { c = 0; ++tap; }
      }
    }
    {
      threadgroup half* wd = Ws + b_row * LD + b_col;
      if (bn < p.cout) {
        const device half* wb = w + (long)bn * p.kp + kb * BK + b_col;
        for (int j = 0; j < BPT; ++j) { wd[j] = wb[j]; }
      } else {
        for (int j = 0; j < BPT; ++j) { wd[j] = 0.0h; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma.mma(Xs, Ws);
  }

  const int half_c = p.cout / 2;
  for (int i = 0; i < TM; ++i) {
    const int mm = m0 + mma.sm + i * mma_t::TM_stride;
    if (mm >= p.m) { continue; }
    const int t = mm / hwo, pix = mm - t * hwo;
    for (int j = 0; j < TN; ++j) {
      thread auto& f = mma.Ctile.frag_at(i, j);
      for (int u = 0; u < 2; ++u) {
        const int nn = n0 + mma.sn + j * mma_t::TN_stride + u;
        if (nn >= p.cout) { continue; }
        float v = (float)f[u];
        if (p.bias) { v += b[nn]; }
        long d;
        if (p.ilv) {
          const int s = nn / half_c, c = nn - s * half_c;
          d = ((long)(2 * t + s) * hwo + pix) * half_c + c;
        } else {
          d = (long)mm * p.cout + nn;
        }
        if (p.add) { v += add[d]; }
        y[d] = v;
      }
    }
  }
}

#define VIDU_VCONV(NAME, XT)                                                 \
  kernel void NAME(                                                          \
      const device XT*    x   [[buffer(0)]],                                 \
      const device half*  xc  [[buffer(1)]],                                 \
      const device half*  w   [[buffer(2)]],                                 \
      const device float* b   [[buffer(3)]],                                 \
      const device float* add [[buffer(4)]],                                 \
      device float*       y   [[buffer(5)]],                                 \
      constant ViduVconvParams& p [[buffer(6)]],                             \
      uint3 tgp  [[threadgroup_position_in_grid]],                           \
      uint  lid  [[thread_index_in_threadgroup]],                            \
      uint  sgid [[simdgroup_index_in_threadgroup]],                         \
      uint  lane [[thread_index_in_simdgroup]])                              \
  {                                                                          \
    threadgroup half Xs[64 * (64 + 8)];                                      \
    threadgroup half Ws[64 * (64 + 8)];                                      \
    vidu_vconv_impl<XT, 64, 64, 2, 2>(x, xc, w, b, add, y, p, Xs, Ws, tgp,   \
                                      lid, sgid, lane);                      \
  }

VIDU_VCONV(vidu_vconv_f32, float)
VIDU_VCONV(vidu_vconv_h, half)

// ---- the per-pixel RMS norm -----------------------------------------------
//
// y = x / max(|x|, 1e-12) * sqrt(C) * g (F.normalize over the channels),
// then SiLU where asked; written in half (a convolution's operand) or f32.
//   0:x f32 [rows, C] 1:g f32 [C] 2:yh half 3:yf f32 4:params
//   grid (rows * 32), threadgroup 256 (a simdgroup a row)
struct ViduVrmsParams {
  int rows, c;
  int silu;
  int out_half;   // 1: yh, 0: yf
};

kernel void vidu_vrms(
    const device float* x  [[buffer(0)]],
    const device float* g  [[buffer(1)]],
    device half*        yh [[buffer(2)]],
    device float*       yf [[buffer(3)]],
    constant ViduVrmsParams& p [[buffer(4)]],
    uint gid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int row = (int)(gid / 32);
  if (row >= p.rows) { return; }
  const device float* xr = x + (long)row * p.c;
  float ss = 0.0f;
  for (int c = (int)lane; c < p.c; c += 32) { ss += xr[c] * xr[c]; }
  ss = simd_sum(ss);
  const float n = max(sqrt(ss), 1.0e-12f);
  const float s = sqrt((float)p.c) / n;
  for (int c = (int)lane; c < p.c; c += 32) {
    float v = xr[c] * s * g[c];
    if (p.silu) {
      v = metal::precise::divide(v, 1.0f + metal::precise::exp(-v));
    }
    if (p.out_half) {
      yh[(long)row * p.c + c] = (half)v;
    } else {
      yf[(long)row * p.c + c] = v;
    }
  }
}

// ---- patchify / unpatchify (p = 2) ----------------------------------------
//
// patchify: planar f32 [3, Ts, H, W], frames [t0, t0 + n) -> [n, H / 2,
// W / 2, 12], channel c * 4 + r * 2 + q for pixel (2 y + q, 2 x + r).
// unpatchify: [n, h, w, 12] -> planar f32 [3, Td, 2 h, 2 w] at frames
// [t0, t0 + n), clamped to [-1, 1].
//   0:src 1:dst 2:params   grid (n * H * W * 3)
struct ViduPatchParams {
  int n, h, w;   // frames and the HALF-resolution grid
  int ts, t0;    // the planar side's frames and offset
};

kernel void vidu_patchify(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant ViduPatchParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  const long tot = (long)p.n * p.h * p.w * 12;
  if ((long)gid >= tot) { return; }
  const int ch = (int)(gid % 12u);
  long r = (long)gid / 12;
  const int xx = (int)(r % p.w);
  r /= p.w;
  const int yy = (int)(r % p.h);
  const int t = (int)(r / p.h);
  const int c = ch / 4, rr = (ch / 2) % 2, q = ch % 2;
  const int H = 2 * p.h, W = 2 * p.w;
  dst[gid] = src[(((long)c * p.ts + p.t0 + t) * H + 2 * yy + q) * W +
                 2 * xx + rr];
}

kernel void vidu_unpatchify(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant ViduPatchParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  const int H = 2 * p.h, W = 2 * p.w;
  const long tot = (long)3 * p.n * H * W;
  if ((long)gid >= tot) { return; }
  const int X = (int)(gid % (uint)W);
  long r = (long)gid / W;
  const int Y = (int)(r % H);
  r /= H;
  const int t = (int)(r % p.n);
  const int c = (int)(r / p.n);
  const int ch = c * 4 + (X % 2) * 2 + (Y % 2);
  const float v =
      src[(((long)t * p.h + Y / 2) * p.w + X / 2) * 12 + ch];
  dst[(((long)c * p.ts + p.t0 + t) * H + Y) * W + X] = clamp(v, -1.0f, 1.0f);
}

// ---- the shortcuts --------------------------------------------------------
//
// AvgDown3D: y [to, ho, wo, cout] += the mean of its group of the input
// [ti, hi, wi, cin] reordered (c, dt, dy, dx) -- the input padded IN FRONT
// with `tpad` zero frames to whole ft. DupUp3D: y [to, ho, wo, cout] += the
// input channel j / rep of j = ((o * ft + dt) * fs + dy) * fs + dx, the
// output's first `drop` frames left out (a first chunk's).
//   0:xin 1:y 2:params   grid (to * ho * wo * cout)
struct ViduShortParams {
  int ti, hi, wi, cin;
  int to, ho, wo, cout;
  int ft, fs;
  int tpad;   // AvgDown: zero frames in front
  int drop;   // DupUp: frames left out at the front
};

kernel void vidu_avgdown_add(
    const device float* xin [[buffer(0)]],
    device float*       y   [[buffer(1)]],
    constant ViduShortParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  const long tot = (long)p.to * p.ho * p.wo * p.cout;
  if ((long)gid >= tot) { return; }
  const int o = (int)(gid % (uint)p.cout);
  long r = (long)gid / p.cout;
  const int X = (int)(r % p.wo);
  r /= p.wo;
  const int Y = (int)(r % p.ho);
  const int T = (int)(r / p.ho);
  const int f = p.ft * p.fs * p.fs;
  const int G = p.cin * f / p.cout;
  float s = 0.0f;
  for (int g = 0; g < G; ++g) {
    const int j = o * G + g;
    const int c = j / f, rem = j - c * f;
    const int dt = rem / (p.fs * p.fs);
    const int dy = (rem / p.fs) % p.fs, dx = rem % p.fs;
    const int tt = T * p.ft + dt - p.tpad;
    if (tt < 0) { continue; }
    s += xin[(((long)tt * p.hi + Y * p.fs + dy) * p.wi + X * p.fs + dx) *
                 p.cin + c];
  }
  y[gid] += s / (float)G;
}

kernel void vidu_dupup_add(
    const device float* xin [[buffer(0)]],
    device float*       y   [[buffer(1)]],
    constant ViduShortParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  const long tot = (long)p.to * p.ho * p.wo * p.cout;
  if ((long)gid >= tot) { return; }
  const int o = (int)(gid % (uint)p.cout);
  long r = (long)gid / p.cout;
  const int X = (int)(r % p.wo);
  r /= p.wo;
  const int Y = (int)(r % p.ho);
  const int tf = (int)(r / p.ho) + p.drop;
  const int t = tf / p.ft, dt = tf - t * p.ft;
  const int yy = Y / p.fs, dy = Y - yy * p.fs;
  const int xx = X / p.fs, dx = X - xx * p.fs;
  const int rep = p.cout * p.ft * p.fs * p.fs / p.cin;
  const int j = ((o * p.ft + dt) * p.fs + dy) * p.fs + dx;
  y[gid] += xin[(((long)t * p.hi + yy) * p.wi + xx) * p.cin + j / rep];
}

// ---- a causal convolution's carried frames ----------------------------------
//
// ext = [cache (nk frames) | x (n frames)]: the cache becomes ext's last
// nk frames (as half). Each thread reads its element of every kept frame
// before writing any, so the cache is updated in place.
//   0:x (f32 or half) 1:cache half 2:params   grid (fsz)
struct ViduKeepParams {
  int  nk;    // frames kept (1 or 2)
  int  n;     // the chunk's frames
  long fsz;   // elements a frame
};

template <typename XT>
METAL_FUNC void vidu_keep_impl(const device XT* x, device half* cache,
                               constant ViduKeepParams& p, uint gid)
{
  if ((long)gid >= p.fsz) { return; }
  half v[2];
  for (int f = 0; f < p.nk; ++f) {
    const int e = p.n + f;   // ext's index: its last nk frames
    v[f] = e < p.nk ? cache[(long)e * p.fsz + gid]
                    : (half)x[(long)(e - p.nk) * p.fsz + gid];
  }
  for (int f = 0; f < p.nk; ++f) { cache[(long)f * p.fsz + gid] = v[f]; }
}

kernel void vidu_keep_f32(
    const device float* x     [[buffer(0)]],
    device half*        cache [[buffer(1)]],
    constant ViduKeepParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  vidu_keep_impl<float>(x, cache, p, gid);
}

kernel void vidu_keep_h(
    const device half* x     [[buffer(0)]],
    device half*       cache [[buffer(1)]],
    constant ViduKeepParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  vidu_keep_impl<half>(x, cache, p, gid);
}

// ---- the mid block's attention (one frame, one head) ------------------------
//
// From the to_qkv output [N, 3C] f32: K as half [N, C] (the scores' weight
// operand) and V transposed as half [C, np] (zero past N: the output's).
//   0:qkv 1:k 2:vt 3:params   grid (max(N, np) * C)
struct ViduKvParams {
  int n, c, np;
};

kernel void vidu_attn_kv(
    const device float* qkv [[buffer(0)]],
    device half*        k   [[buffer(1)]],
    device half*        vt  [[buffer(2)]],
    constant ViduKvParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  const long tot = (long)p.np * p.c;
  if ((long)gid >= tot) { return; }
  const int c = (int)(gid % (uint)p.c);
  const int n = (int)(gid / (uint)p.c);
  if (n < p.n) {
    const device float* r = qkv + (long)n * 3 * p.c;
    k[(long)n * p.c + c] = (half)r[p.c + c];
    vt[(long)c * p.np + n] = (half)r[2 * p.c + c];
  } else {
    vt[(long)c * p.np + n] = 0.0h;
  }
}

// Row softmax of the scores [N, N] times `scale`, in place.
//   0:s 1:params   grid (N * 256), threadgroup 256
struct ViduSoftmaxParams {
  int   n;
  float scale;
};

kernel void vidu_softmax_rows(
    device float* s [[buffer(0)]],
    constant ViduSoftmaxParams& p [[buffer(1)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  device float* r = s + (long)tg * p.n;
  threadgroup float red[8];
  float mx = -INFINITY;
  for (int i = (int)tid; i < p.n; i += 256) { mx = max(mx, r[i]); }
  mx = simd_max(mx);
  if (lane == 0) { red[sgid] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = red[0];
  for (int i = 1; i < 8; ++i) { mx = max(mx, red[i]); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.0f;
  for (int i = (int)tid; i < p.n; i += 256) {
    const float e = metal::precise::exp((r[i] - mx) * p.scale);
    r[i] = e;
    sum += e;
  }
  sum = simd_sum(sum);
  if (lane == 0) { red[sgid] = sum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) { tot += red[i]; }
  const float inv = 1.0f / tot;
  for (int i = (int)tid; i < p.n; i += 256) { r[i] *= inv; }
}
