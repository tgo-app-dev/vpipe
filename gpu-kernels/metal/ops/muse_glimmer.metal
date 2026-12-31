// muse_glimmer.metal -- Muse Glimmer 1.5 (Meta Superintelligence Labs) on
// the GPU, as generative-models/muse-glimmer/ runs it from a llama.cpp
// GGUF: every projection read in its own ggml blocks (ops/ggml_native.h),
// the residual f32, the activations in the element type.
//
// The pieces (the reference: transformers' modeling_muse_glimmer.py):
//   * the token rows RMS-normed without a weight (the drafter takes them
//     raw);
//   * "sandwich" norms: the attention's and the feed-forward's outputs
//     RMS-normed (eps 1e-8) before they join the residual;
//   * per-head RMS norms of q (times qk_scale_factor) and k, RoPE on the
//     sliding layers only, on ADJACENT pairs (the GGUF's q / k rows are
//     unpermuted to llama.cpp's interleaved layout);
//   * the attention output gated by sigmoid(gate_proj(normed input)).
//
// Element type: half by default, -DVPIPE_ELT=bfloat for the bf16 library.

#include <metal_stdlib>
using namespace metal;

#include "ops/ggml_native.h"

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT T;

using namespace ggml_native;

// ---- weights ---------------------------------------------------------------
// A weight row of ggml type t: 0 (F32), 1 (F16) and 30 (BF16) dense, the
// rest ggml_native's blocks. The host pins the type as function constant
// 0 (the readers' switch folds to its format); unset, the argument's.
constant uint kWType [[function_constant(0)]];
constant bool kWTypeSet = is_function_constant_defined(kWType);
inline uint mg_type(const uint t) { return kWTypeSet ? kWType : t; }

inline long mg_row_bytes(const uint t, const int K)
{
  if (t == 0u) { return (long)K * 4; }
  if (t == 1u || t == 30u) { return (long)K * 2; }
  return row_bytes(t, K);
}

inline void mg_w32(const uint t, const device uchar* row, const int sub,
                   const device ulong* tab, thread float* v)
{
  if (t == 1u) {
    const device half* h = (const device half*)row + sub * 32;
    for (int j = 0; j < 32; ++j) { v[j] = float(h[j]); }
    return;
  }
  if (t == 0u) {
    const device float* f = (const device float*)row + sub * 32;
    for (int j = 0; j < 32; ++j) { v[j] = f[j]; }
    return;
  }
  if (t == 30u) {
    const device ushort* b = (const device ushort*)row + sub * 32;
    for (int j = 0; j < 32; ++j) { v[j] = as_type<float>(uint(b[j]) << 16); }
    return;
  }
  w32(t, row, sub, tab, v);
}

constant constexpr float kIq4nl[16] = {-127.0f, -104.0f, -83.0f, -65.0f,
                                       -49.0f, -35.0f, -22.0f, -10.0f,
                                       1.0f,   13.0f,  25.0f,  38.0f,
                                       53.0f,  69.0f,  89.0f,  113.0f};
inline float4 mg_u4(const uint w) { return float4(as_type<uchar4>(w)); }
// 16 bytes at a 2-byte boundary (Q6_K's 210-byte blocks) / an 8-byte one
// (IQ4_XS's 136-byte blocks)
inline uint4 mg_ld16_a2(const device uchar* p)
{
  const device ushort* u = (const device ushort*)p;
  uint4 r;
  for (int k = 0; k < 4; ++k) {
    r[k] = uint(u[2 * k]) | (uint(u[2 * k + 1]) << 16);
  }
  return r;
}
inline uint4 mg_ld16_a8(const device uchar* p)
{
  const device uint2* u = (const device uint2*)p;
  const uint2 a = u[0], b = u[1];
  return uint4(a.x, a.y, b.x, b.y);
}
// One 32-value sub-block of a weight row, decoded once for every input
// row that meets it: codes c[8] (float4s) and (s0, s1, m0, m1), so that
//   w . x = s0 (c[0..3] . x[0..3]) + s1 (c[4..7] . x[4..7])
//         + m0 sum(x[0..15]) + m1 sum(x[16..31]).
// The common formats keep their integer codes and fold the scale and min
// (qwen_moe_native.metal's qn_ndot32); the rest widened by w32 (s = 1).
inline float4 mg_sub(const uint t, const device uchar* row, const int sub,
                     const device ulong* tab, thread float4* c)
{
  const int elems = block_elems(t);
  const device uchar* b = (t == 0u || t == 1u || t == 30u)
      ? row : row + (long)(sub * 32 / elems) * block_bytes(t);
  const int ib = (t == 0u || t == 1u || t == 30u)
      ? 0 : (sub * 32 % elems) / 32;
  switch (t) {
    case kQ8_0: {
      const device packed_char4* q = (const device packed_char4*)(b + 2);
      for (int i = 0; i < 8; ++i) { c[i] = float4(char4(q[i])); }
      const float d = f16_at(b);
      return float4(d, d, 0.0f, 0.0f);
    }
    case kQ4_K: {
      float sc, mn;
      scale_min_k4(ib, b + 4, sc, mn);
      const device uint4* q = (const device uint4*)(b + 16 + 32 * (ib / 2));
      const uint sh = (ib % 2) * 4;
      for (int h = 0; h < 2; ++h) {
        const uint4 w = q[h];
        c[4 * h + 0] = mg_u4((w.x >> sh) & 0x0F0F0F0Fu);
        c[4 * h + 1] = mg_u4((w.y >> sh) & 0x0F0F0F0Fu);
        c[4 * h + 2] = mg_u4((w.z >> sh) & 0x0F0F0F0Fu);
        c[4 * h + 3] = mg_u4((w.w >> sh) & 0x0F0F0F0Fu);
      }
      const float s = f16_at(b) * sc, m = -f16_at(b + 2) * mn;
      return float4(s, s, m, m);
    }
    case kQ5_K: {
      float sc, mn;
      scale_min_k4(ib, b + 4, sc, mn);
      const device uint4* q = (const device uint4*)(b + 48 + 32 * (ib / 2));
      const device uint4* qh = (const device uint4*)(b + 16);
      const uint sh = (ib % 2) * 4;
      for (int h = 0; h < 2; ++h) {
        const uint4 w = q[h], u = qh[h];
        c[4 * h + 0] = mg_u4(((w.x >> sh) & 0x0F0F0F0Fu) |
                             (((u.x >> ib) & 0x01010101u) << 4));
        c[4 * h + 1] = mg_u4(((w.y >> sh) & 0x0F0F0F0Fu) |
                             (((u.y >> ib) & 0x01010101u) << 4));
        c[4 * h + 2] = mg_u4(((w.z >> sh) & 0x0F0F0F0Fu) |
                             (((u.z >> ib) & 0x01010101u) << 4));
        c[4 * h + 3] = mg_u4(((w.w >> sh) & 0x0F0F0F0Fu) |
                             (((u.w >> ib) & 0x01010101u) << 4));
      }
      const float s = f16_at(b) * sc, m = -f16_at(b + 2) * mn;
      return float4(s, s, m, m);
    }
    case kQ6_K: {
      const int n = ib / 4, q4 = ib % 4;
      const device uchar* ql = b + 64 * n + (q4 % 2 == 1 ? 32 : 0);
      const device uchar* qh = b + 128 + 32 * n;
      const device char* sc = (const device char*)(b + 192 + 8 * n);
      const uint sl = q4 < 2 ? 0u : 4u, shh = 2u * (uint)q4;
      for (int h = 0; h < 2; ++h) {
        const uint4 w = mg_ld16_a2(ql + 16 * h);
        const uint4 u = mg_ld16_a2(qh + 16 * h);
        for (int k = 0; k < 4; ++k) {
          c[4 * h + k] = mg_u4(((w[k] >> sl) & 0x0F0F0F0Fu) |
                               (((u[k] >> shh) & 0x03030303u) << 4));
        }
      }
      const float d = f16_at(b + 208);
      const float s0 = d * float(sc[2 * q4]), s1 = d * float(sc[2 * q4 + 1]);
      return float4(s0, s1, -32.0f * s0, -32.0f * s1);
    }
    case kIQ4_XS: {
      const uint sh = uint(b[2]) | (uint(b[3]) << 8);
      const int ls = int(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) |
                         (((sh >> (2 * ib)) & 3) << 4));
      const uint4 w = mg_ld16_a8(b + 8 + 16 * ib);
      for (int k = 0; k < 4; ++k) {
        const uint wk = w[k];
        c[k] = float4(kIq4nl[wk & 0xF], kIq4nl[(wk >> 8) & 0xF],
                      kIq4nl[(wk >> 16) & 0xF], kIq4nl[(wk >> 24) & 0xF]);
        c[4 + k] = float4(kIq4nl[(wk >> 4) & 0xF], kIq4nl[(wk >> 12) & 0xF],
                          kIq4nl[(wk >> 20) & 0xF],
                          kIq4nl[(wk >> 28) & 0xF]);
      }
      const float s = f16_at(b) * float(ls - 32);
      return float4(s, s, 0.0f, 0.0f);
    }
    default: {
      float w[32];
      mg_w32(t, row, sub, tab, w);
      for (int i = 0; i < 8; ++i) {
        c[i] = float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
      }
      return float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
  }
}

// A threadgroup's sum of `v` (all threads must call it). `red` holds 32.
inline float mg_tg_sum(float v, threadgroup float* red, uint tid, uint nthr)
{
  v = simd_sum(v);
  const uint sg = tid / 32, lane = tid % 32;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) { red[sg] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint i = 0; i < (nthr + 31) / 32; ++i) { s += red[i]; }
  return s;
}

// ---- y[R, N] = x[R, K] . W[N, K]^T, R <= RR ------------------------------
// A ROW'S SUM IS THE SAME WHATEVER R IS: each row is dotted with each
// weight sub-block on its own and summed in the lanes' order (lane l takes
// sub-blocks l, l + 32, ...), then across the simdgroup -- so a verify's
// rows are decode rows bit for bit. The x rows are staged through
// threadgroup memory 1024 values at a time, shared by the threadgroup's
// 4 x NR outputs and laid out so a lane's 32 values are 32 vec4s apart:
// each lane reading its own 32 contiguous values is a 32-way bank
// conflict. The output times `scale`, then softcapped at `cap`.
// grid {32, ceil(N / (4 NR)) * 4, 1}, tg {32, 4, 1}.
constant constexpr int kMgNR = 4;
constant constexpr int kMgChunk = 1024;
template <int RR, typename OT>
kernel void mg_gemv_(const device uchar* w [[buffer(0)]],
                     const device ulong* tab [[buffer(1)]],
                     const device T* x [[buffer(2)]],
                     device OT* y [[buffer(3)]],
                     constant uint& t [[buffer(4)]],
                     constant int& K [[buffer(5)]],
                     constant int& N [[buffer(6)]],
                     constant int& R [[buffer(7)]],
                     constant int& ldx [[buffer(8)]],
                     constant int& ldy [[buffer(9)]],
                     constant float& scale [[buffer(10)]],
                     constant float& cap [[buffer(11)]],
                     uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]])
{
  threadgroup T xs[RR * kMgChunk];
  const uint tt = mg_type(t);
  const int n0 = ((int)tg.y * 4 + (int)sg) * kMgNR;
  const long rb = mg_row_bytes(tt, K);
  const int Rb = min(RR, R);
  const uint tid = sg * 32 + lane;
  float acc[kMgNR][RR];
#pragma unroll
  for (int r = 0; r < kMgNR; ++r) {
#pragma unroll
    for (int m = 0; m < RR; ++m) { acc[r][m] = 0.0f; }
  }
  for (int k0 = 0; k0 < K; k0 += kMgChunk) {
    const int kc = min(kMgChunk, K - k0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = 0; m < Rb; ++m) {
      const device vec<T, 4>* src =
          (const device vec<T, 4>*)(x + (long)m * ldx + k0);
      threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(xs +
                                                            m * kMgChunk);
      for (int q = (int)tid; q < kc / 4; q += 128) {
        dst[(q % 8) * 32 + q / 8] = src[q];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int sb = k0 / 32 + (int)lane;
    if ((int)lane < kc / 32) {
      float2 xsum[RR];
#pragma unroll
      for (int m = 0; m < RR; ++m) {
        float4 a = 0.0f, b = 0.0f;
        if (m < Rb) {
          const threadgroup vec<T, 4>* xp =
              (const threadgroup vec<T, 4>*)(xs + m * kMgChunk) + lane;
          for (int i = 0; i < 4; ++i) {
            a += float4(xp[32 * i]);
            b += float4(xp[32 * (4 + i)]);
          }
        }
        xsum[m] = float2(a.x + a.y + a.z + a.w, b.x + b.y + b.z + b.w);
      }
#pragma unroll
      for (int r = 0; r < kMgNR; ++r) {
        const int n = n0 + r;
        if (n < N) {
          float4 c[8];
          const float4 sm = mg_sub(tt, w + (long)n * rb, sb, tab, c);
#pragma unroll
          for (int m = 0; m < RR; ++m) {
            if (m < Rb) {
              const threadgroup vec<T, 4>* xp =
                  (const threadgroup vec<T, 4>*)(xs + m * kMgChunk) + lane;
              float a0 = 0.0f, a1 = 0.0f;
              for (int i = 0; i < 4; ++i) {
                a0 += dot(c[i], float4(xp[32 * i]));
                a1 += dot(c[4 + i], float4(xp[32 * (4 + i)]));
              }
              acc[r][m] += sm.x * a0 + sm.y * a1 + sm.z * xsum[m].x +
                           sm.w * xsum[m].y;
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kMgNR; ++r) {
    const int n = n0 + r;
#pragma unroll
    for (int m = 0; m < RR; ++m) {
      const float s = simd_sum(acc[r][m]);
      if (lane == 0 && n < N && m < Rb) {
        float v = s * scale;
        if (cap > 0.0f) { v = precise::tanh(v / cap) * cap; }
        y[(long)m * ldy + n] = OT(v);
      }
    }
  }
}

#define MG_GEMV(RR, OT, SUF)                                                 \
  template [[host_name("mg_gemv" #RR SUF)]] kernel void mg_gemv_<RR, OT>(   \
      const device uchar*, const device ulong*, const device T*,             \
      device OT*, constant uint&, constant int&, constant int&,              \
      constant int&, constant int&, constant int&, constant float&,          \
      constant float&, uint3, uint, uint);
MG_GEMV(1, T, "")
MG_GEMV(2, T, "")
MG_GEMV(4, T, "")
MG_GEMV(8, T, "")
MG_GEMV(1, float, "_f32")
MG_GEMV(2, float, "_f32")
MG_GEMV(4, float, "_f32")
MG_GEMV(8, float, "_f32")

// W [N, K] of type t widened into dense T [N, K] (a prefill's GEMMs).
// grid {K / 32, N}.
kernel void mg_dequant(const device uchar* w [[buffer(0)]],
                       const device ulong* tab [[buffer(1)]],
                       device T* out [[buffer(2)]],
                       constant uint& t [[buffer(3)]],
                       constant int& K [[buffer(4)]],
                       constant int& N [[buffer(5)]],
                       uint2 gid [[thread_position_in_grid]])
{
  const uint tt = mg_type(t);
  const int sub = (int)gid.x, n = (int)gid.y;
  if (sub >= K / 32 || n >= N) { return; }
  float v[32];
  mg_w32(tt, w + (long)n * mg_row_bytes(tt, K), sub, tab, v);
  device T* o = out + (long)n * K + sub * 32;
  for (int j = 0; j < 32; ++j) { o[j] = T(v[j]); }
}

// ---- the embedding ---------------------------------------------------------
// The token rows of `ids` (int32 at `ids`): `norm` -- the model's input,
// RMS-normed without a weight, f32 into `xf`; else the raw table rows in
// the element type into `xt` (what the drafter embeds with). One
// threadgroup (256) a row; H % 32 == 0. grid {256, n}.
kernel void mg_embed(const device uchar* w [[buffer(0)]],
                     const device ulong* tab [[buffer(1)]],
                     const device int* ids [[buffer(2)]],
                     device float* xf [[buffer(3)]],
                     device T* xt [[buffer(4)]],
                     constant uint& t [[buffer(5)]],
                     constant int& H [[buffer(6)]],
                     constant int& norm [[buffer(7)]],
                     constant float& eps [[buffer(8)]],
                     uint2 tid2 [[thread_position_in_threadgroup]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint2 ntg2 [[threads_per_threadgroup]])
{
  const uint tid = tid2.x, ntg = ntg2.x;
  threadgroup float red[32];
  const uint tt = mg_type(t);
  const int r = (int)tg.y;
  const device uchar* row = w + (long)ids[r] * mg_row_bytes(tt, H);
  float ss = 0.0f;
  for (int sb = (int)tid; sb < H / 32; sb += (int)ntg) {
    float v[32];
    mg_w32(tt, row, sb, tab, v);
    for (int j = 0; j < 32; ++j) {
      if (norm != 0) {
        xf[(long)r * H + sb * 32 + j] = v[j];
        ss += v[j] * v[j];
      } else {
        xt[(long)r * H + sb * 32 + j] = T(v[j]);
      }
    }
  }
  if (norm == 0) { return; }
  const float tot = mg_tg_sum(ss, red, tid, ntg);
  const float inv = rsqrt(tot / float(H) + eps);
  for (int sb = (int)tid; sb < H / 32; sb += (int)ntg) {
    for (int j = 0; j < 32; ++j) {
      xf[(long)r * H + sb * 32 + j] *= inv;
    }
  }
}

// ---- norms -----------------------------------------------------------------
// y[r] = x[r] / rms(x[r]) * w (w f32; none when `has_w` is 0): x f32, y T.
// One threadgroup a row. grid {ntg, rows}.
kernel void mg_rms(const device float* x [[buffer(0)]],
                   const device float* w [[buffer(1)]],
                   device T* y [[buffer(2)]],
                   constant int& H [[buffer(3)]],
                   constant float& eps [[buffer(4)]],
                   constant int& has_w [[buffer(5)]],
                   uint2 tid2 [[thread_position_in_threadgroup]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint2 ntg2 [[threads_per_threadgroup]])
{
  const uint tid = tid2.x, ntg = ntg2.x;
  threadgroup float red[32];
  const device float* xr = x + (long)tg.y * H;
  float ss = 0.0f;
  for (int i = (int)tid; i < H; i += (int)ntg) { ss += xr[i] * xr[i]; }
  const float inv = rsqrt(mg_tg_sum(ss, red, tid, ntg) / float(H) + eps);
  device T* yr = y + (long)tg.y * H;
  for (int i = (int)tid; i < H; i += (int)ntg) {
    const float v = xr[i] * inv;
    yr[i] = T(has_w != 0 ? v * w[i] : v);
  }
}

// x[r] += o[r] / rms(o[r]) * w: the sandwich norm's add (o T, x f32).
// grid {ntg, rows}.
kernel void mg_post_add(device float* x [[buffer(0)]],
                        const device T* o [[buffer(1)]],
                        const device float* w [[buffer(2)]],
                        constant int& H [[buffer(3)]],
                        constant float& eps [[buffer(4)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 ntg2 [[threads_per_threadgroup]])
{
  const uint tid = tid2.x, ntg = ntg2.x;
  threadgroup float red[32];
  const device T* orow = o + (long)tg.y * H;
  float ss = 0.0f;
  for (int i = (int)tid; i < H; i += (int)ntg) {
    const float v = float(orow[i]);
    ss += v * v;
  }
  const float inv = rsqrt(mg_tg_sum(ss, red, tid, ntg) / float(H) + eps);
  device float* xr = x + (long)tg.y * H;
  for (int i = (int)tid; i < H; i += (int)ntg) {
    xr[i] += float(orow[i]) * inv * w[i];
  }
}

// mg_post_add then mg_rms of the new residual (the next projection's
// input) in one dispatch: the same sums in the same order, so the two
// kernels' result bit for bit. y = rms(x + norm(o) w, eps2) w2.
kernel void mg_post_add_rms(device float* x [[buffer(0)]],
                            const device T* o [[buffer(1)]],
                            const device float* w [[buffer(2)]],
                            const device float* w2 [[buffer(3)]],
                            device T* y [[buffer(4)]],
                            constant int& H [[buffer(5)]],
                            constant float& eps [[buffer(6)]],
                            constant float& eps2 [[buffer(7)]],
                            uint2 tid2 [[thread_position_in_threadgroup]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint2 ntg2 [[threads_per_threadgroup]])
{
  const uint tid = tid2.x, ntg = ntg2.x;
  threadgroup float red[32];
  const device T* orow = o + (long)tg.y * H;
  float ss = 0.0f;
  for (int i = (int)tid; i < H; i += (int)ntg) {
    const float v = float(orow[i]);
    ss += v * v;
  }
  const float inv = rsqrt(mg_tg_sum(ss, red, tid, ntg) / float(H) + eps);
  device float* xr = x + (long)tg.y * H;
  float s2 = 0.0f;
  for (int i = (int)tid; i < H; i += (int)ntg) {
    const float v = xr[i] + float(orow[i]) * inv * w[i];
    xr[i] = v;
    s2 += v * v;
  }
  const float inv2 = rsqrt(mg_tg_sum(s2, red, tid, ntg) / float(H) + eps2);
  device T* yr = y + (long)tg.y * H;
  for (int i = (int)tid; i < H; i += (int)ntg) {
    yr[i] = T(xr[i] * inv2 * w2[i]);
  }
}

// ---- q / k / v into heads --------------------------------------------------
// Rows [row0, row0 + n) of src ([.., ld] T, the heads from column `col`,
// D = 128): per head RMS-normed and times w[d] when `norm` (eps), rotated
// when `rope` (adjacent pairs (2i, 2i + 1) at pos[r] * invf[i]), written
// head-major ([heads, n, D], `hm`) or row-major ([n, heads, D]) into dst.
// A simdgroup a (row, head), four values a lane. grid {32, n, heads}.
kernel void mg_heads(const device T* src [[buffer(0)]],
                     device T* dst [[buffer(1)]],
                     const device float* w [[buffer(2)]],
                     const device int* pos [[buffer(3)]],
                     const device float* invf [[buffer(4)]],
                     constant int& ld [[buffer(5)]],
                     constant int& col [[buffer(6)]],
                     constant int& row0 [[buffer(7)]],
                     constant int& n [[buffer(8)]],
                     constant int& heads [[buffer(9)]],
                     constant int& norm [[buffer(10)]],
                     constant int& rope [[buffer(11)]],
                     constant int& hm [[buffer(12)]],
                     constant float& eps [[buffer(13)]],
                     uint3 gid [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]])
{
  constexpr int D = 128;
  const int r = (int)gid.y, h = (int)gid.z;
  const device T* s = src + (long)(row0 + r) * ld + col + h * D + 4 * lane;
  float4 v = float4(s[0], s[1], s[2], s[3]);
  if (norm != 0) {
    const float ss = simd_sum(dot(v, v));
    const float inv = rsqrt(ss / float(D) + eps);
    const device float* wl = w + 4 * lane;
    v = v * inv * float4(wl[0], wl[1], wl[2], wl[3]);
  }
  if (rope != 0) {
    const float p = float(pos[row0 + r]);
    const float a0 = p * invf[2 * lane], a1 = p * invf[2 * lane + 1];
    const float c0 = precise::cos(a0), s0 = precise::sin(a0);
    const float c1 = precise::cos(a1), s1 = precise::sin(a1);
    v = float4(v.x * c0 - v.y * s0, v.y * c0 + v.x * s0,
               v.z * c1 - v.w * s1, v.w * c1 + v.z * s1);
  }
  const long o = hm != 0 ? ((long)h * n + r) * D : ((long)r * heads + h) * D;
  device T* d = dst + o + 4 * lane;
  d[0] = T(v.x);
  d[1] = T(v.y);
  d[2] = T(v.z);
  d[3] = T(v.w);
}

// og[r, c] = a[r, c] * sigmoid(g[r, c]) over [n, heads * D]: `a` row-major
// or head-major ([heads, n, D], `hm`: the prefill attention's output),
// og row-major. grid {heads * D, n}.
kernel void mg_gate(const device T* a [[buffer(0)]],
                    const device T* g [[buffer(1)]],
                    device T* og [[buffer(2)]],
                    constant int& heads [[buffer(3)]],
                    constant int& n [[buffer(4)]],
                    constant int& hm [[buffer(5)]],
                    uint2 gid [[thread_position_in_grid]])
{
  constexpr int D = 128;
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= heads * D || r >= n) { return; }
  const int h = c / D, d = c % D;
  const long ai = hm != 0 ? ((long)h * n + r) * D + d
                          : (long)r * heads * D + c;
  const long oi = (long)r * heads * D + c;
  const float gv = float(g[oi]);
  og[oi] = T(float(a[ai]) / (1.0f + exp(-gv)));
}

// act = silu(g) * u, elementwise over n values.
kernel void mg_swiglu(const device T* g [[buffer(0)]],
                      const device T* u [[buffer(1)]],
                      device T* act [[buffer(2)]],
                      constant int& n [[buffer(3)]],
                      uint gid [[thread_position_in_grid]])
{
  if ((int)gid >= n) { return; }
  const float gv = float(g[gid]);
  act[gid] = T(gv / (1.0f + exp(-gv)) * float(u[gid]));
}

// dst rows (T, [rows, H]) of the f32 residual rows src (a drafter's taps).
// grid {H, rows}.
kernel void mg_to_elt(const device float* src [[buffer(0)]],
                      device T* dst [[buffer(1)]],
                      constant int& H [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]])
{
  if ((int)gid.x >= H) { return; }
  dst[(long)gid.y * H + gid.x] = T(src[(long)gid.y * H + gid.x]);
}

// ============================================================================
// The vision tower (transformers' MuseGlimmerVisionModel; llama.cpp's
// mmproj, projector muse-glimmer-1.5). A 50-layer pre-LayerNorm ViT over
// 14-px patches -- windows of 32 x 32 patches, every fourth layer and the
// last over the whole picture -- with axial 2-D RoPE on rotate-half pairs
// (q / k rows interleaved as the GGUF stores them: mgv_heads)
// and learned positions resampled from a 32 x 32 table; then each 2 x 2
// block of patches side by side (channel-major), a GELU MLP to the LM and a
// weightless RMS norm. The patches run in WINDOW order (a window's rows
// together); the residual stream is f32, the GEMMs' operands T. LayerNorm,
// the residual and the GELU are inkling2's kernels.
// ============================================================================

// x[r] (f32 [n, C]) = pe[r] (T) + sum_j w[r][j] pos[idx[r][j]] (f32
// [1024, C]; a tap off the table carries weight 0). grid {C, n}.
kernel void mgv_embed(const device T* pe [[buffer(0)]],
                      const device float* pos [[buffer(1)]],
                      const device int4* idx [[buffer(2)]],
                      const device float4* wt [[buffer(3)]],
                      device float* x [[buffer(4)]],
                      constant int& C [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C) { return; }
  const int4 i = idx[r];
  const float4 w = wt[r];
  const float p = w.x * pos[(long)i.x * C + c] + w.y * pos[(long)i.y * C + c] +
                  w.z * pos[(long)i.z * C + c] + w.w * pos[(long)i.w * C + c];
  x[(long)r * C + c] = float(pe[(long)r * C + c]) + p;
}

// q | k | v [n, 3C] (T, biases added here) -> qt, kt, vt [H, n, DP] head-
// major, the head's D dims then zeros to DP; q and k turned by the rows'
// angles (cs / sn [n, D / 2]): pair (i, i + D/2) by angle i, in f32, one
// rounding. grid {DP / 2, n, 3 H}.
kernel void mgv_heads(const device T* qkv [[buffer(0)]],
                      const device float* qb [[buffer(1)]],
                      const device float* kb [[buffer(2)]],
                      const device float* vb [[buffer(3)]],
                      const device float* cs [[buffer(4)]],
                      const device float* sn [[buffer(5)]],
                      device T* qt [[buffer(6)]],
                      device T* kt [[buffer(7)]],
                      device T* vt [[buffer(8)]],
                      constant int& n [[buffer(9)]],
                      constant int& H [[buffer(10)]],
                      constant int& D [[buffer(11)]],
                      constant int& DP [[buffer(12)]],
                      uint3 gid [[thread_position_in_grid]])
{
  const int i = (int)gid.x, r = (int)gid.y, z = (int)gid.z;
  const int which = z / H, h = z % H;
  const int half_ = D / 2;
  if (i >= DP / 2 || r >= n) { return; }
  device T* dst = which == 0 ? qt : which == 1 ? kt : vt;
  const long o = ((long)h * n + r) * DP;
  if (i >= half_) {
    // the padding: dims D .. DP
    const int a = D + (i - half_) * 2;
    if (a < DP) { dst[o + a] = T(0); }
    if (a + 1 < DP) { dst[o + a + 1] = T(0); }
    return;
  }
  const int C = H * D;
  const device float* b = which == 0 ? qb : which == 1 ? kb : vb;
  const long s = (long)r * 3 * C + (long)which * C + (long)h * D;
  if (which == 2) {
    dst[o + i] = T(float(qkv[s + i]) + b[h * D + i]);
    dst[o + i + half_] = T(float(qkv[s + i + half_]) +
                           b[h * D + i + half_]);
    return;
  }
  // q and k as llama.cpp's converter stores them: each head's rows
  // INTERLEAVED (its _unpermute_for_rope: row 2 i + s is transformers'
  // row s D / 2 + i), so transformers' rotate-half pair (i, i + D / 2) is
  // the adjacent (2 i, 2 i + 1), at transformers' angle i. Written where
  // they lie: q . k is the same over any order both share.
  const float x1 = float(qkv[s + 2 * i]) + b[h * D + 2 * i];
  const float x2 = float(qkv[s + 2 * i + 1]) + b[h * D + 2 * i + 1];
  const float c = cs[(long)r * half_ + i], sv = sn[(long)r * half_ + i];
  dst[o + 2 * i] = T(x1 * c - x2 * sv);
  dst[o + 2 * i + 1] = T(x2 * c + x1 * sv);
}

// at [H, n, DP] -> out [n, H D] (the padding dropped). grid {D, n, H}.
kernel void mgv_unheads(const device T* at [[buffer(0)]],
                        device T* out [[buffer(1)]],
                        constant int& n [[buffer(2)]],
                        constant int& H [[buffer(3)]],
                        constant int& D [[buffer(4)]],
                        constant int& DP [[buffer(5)]],
                        uint3 gid [[thread_position_in_grid]])
{
  const int d = (int)gid.x, r = (int)gid.y, h = (int)gid.z;
  if (d >= D || r >= n) { return; }
  out[(long)r * H * D + (long)h * D + d] = at[((long)h * n + r) * DP + d];
}

// The 2 x 2 merge, with a video's pool: out[t][d S2 + k] (channel-major,
// the reference's view(-1, 4, C).permute(0, 2, 1)) the mean of the Q
// rows row[(t S2 + k) Q ..], summed in f32 in order (Q 1: the row as it
// is -- a still's merge; Q 4: SGLang's _pool_video_features, a 2 x 2
// block's f32 mean, then the element type). grid {C, ntok}.
kernel void mgv_pool_shuffle(const device T* hn [[buffer(0)]],
                             const device int* row [[buffer(1)]],
                             device T* out [[buffer(2)]],
                             constant int& C [[buffer(3)]],
                             constant int& S2 [[buffer(4)]],
                             constant int& Q [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]])
{
  const int d = (int)gid.x, t = (int)gid.y;
  if (d >= C) { return; }
  const float inv = 1.0f / float(Q);
  for (int k = 0; k < S2; ++k) {
    const device int* rq = row + ((long)t * S2 + k) * Q;
    float acc = 0.0f;
    for (int q = 0; q < Q; ++q) { acc += float(hn[(long)rq[q] * C + d]); }
    out[(long)t * C * S2 + (long)d * S2 + k] = T(acc * inv);
  }
}

// y[r] = x[r] / rms(x[r]) in place (T, no weight), f32 inside. A
// threadgroup a row, 256 threads.
kernel void mgv_rms(device T* y [[buffer(0)]],
                    constant int& C [[buffer(1)]],
                    constant float& eps [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float red[8];
  device T* yr = y + (long)row * C;
  float s = 0.0f;
  for (int i = (int)tid; i < C; i += 256) {
    const float v = float(yr[i]);
    s += v * v;
  }
  s = simd_sum(s);
  if (lane == 0) { red[sg] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int k = 0; k < 8; ++k) { tot += red[k]; }
  const float inv = rsqrt(tot / float(C) + eps);
  for (int i = (int)tid; i < C; i += 256) {
    yr[i] = T(float(yr[i]) * inv);
  }
}

// ---- Q4_K, unpacked ("q4u") -------------------------------------------
// A Q4_K projection repacked once at load, every value Q4_K's own
// (nothing rounded), a ROW RECORD at a time (padded to 16 bytes) -- a
// row's scales beside its codes, which the GEMV reads together (with the
// three parts each in a slab of its own, the scale reads cost a few-row
// GEMV a third of its rate):
//   codes  uint   [K / 8]    8 nibbles a word in NATURAL order (weight
//                            k: nibble k % 8 of word k / 8)
//   sm     uchar2 [K / 32]   a group's 6-bit scale and min
//   dd     half2  [K / 256]  a super-block's d and dmin
// 4.625 bits a weight (the file's 4.5; an f16-scaled affine repack's
// 5.0, which also rounds d * sc), a group's scale d * sc formed in f32
// as ggml does.
inline long q4r_row_bytes(int K)
{
  return ((long)K / 2 + K / 16 + K / 64 + 15) / 16 * 16;
}

// The file's Q4_K [N, K] into q4u. grid {K / 256, N}, a thread a
// super-block.
kernel void mg_q4u_pack(const device uchar* src [[buffer(0)]],
                        device uchar* out [[buffer(1)]],
                        constant int& K [[buffer(2)]],
                        constant int& N [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]])
{
  const int nsb = K / 256, s = (int)gid.x, r = (int)gid.y;
  if (r >= N || s >= nsb) { return; }
  const device uchar* b = src + ((long)r * nsb + s) * 144;
  device uchar* row = out + (long)r * q4r_row_bytes(K);
  device uint* codes = (device uint*)row + s * 32;
  device uchar2* sm = (device uchar2*)(row + K / 2) + s * 8;
  device half2* dd = (device half2*)(row + K / 2 + K / 16) + s;
  *dd = half2(as_type<half>(ushort(b[0] | (b[1] << 8))),
              as_type<half>(ushort(b[2] | (b[3] << 8))));
  for (int is = 0; is < 8; ++is) {
    float sc, mn;
    scale_min_k4(is, b + 4, sc, mn);
    sm[is] = uchar2(uchar(sc), uchar(mn));
  }
  const device uchar* qs = b + 16;
  for (int u = 0; u < 32; ++u) {
    uint packed = 0;
    for (int n = 0; n < 8; ++n) {
      const int p = u * 8 + n, ch = p >> 6, l = p & 31;
      const uint qb = qs[ch * 32 + l];
      packed |= (((p & 63) < 32) ? (qb & 0xFu) : (qb >> 4)) << (4 * n);
    }
    codes[u] = packed;
  }
}

// q4u [N, K] widened into dense T [N, K] (a prefill's GEMMs). grid
// {K / 8, N}, a thread a word.
kernel void mg_q4u_dequant(const device uchar* w [[buffer(0)]],
                           device T* out [[buffer(1)]],
                           constant int& K [[buffer(2)]],
                           constant int& N [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]])
{
  const int u = (int)gid.x, r = (int)gid.y;
  if (r >= N || u >= K / 8) { return; }
  const device uchar* row = w + (long)r * q4r_row_bytes(K);
  const uint q = ((const device uint*)row)[u];
  const uchar2 g = ((const device uchar2*)(row + K / 2))[u / 4];
  const half2 d = ((const device half2*)(row + K / 2 + K / 16))[u / 32];
  const float s = float(d.x) * float(g.x), b = -float(d.y) * float(g.y);
  vec<T, 8> o;
  for (int i = 0; i < 8; ++i) {
    o[i] = T(float((q >> (4 * i)) & 0xFu) * s + b);
  }
  *(device vec<T, 8>*)(out + (long)r * K + u * 8) = o;
}

// ---- y[R, N] = x[R, K] . W^T over q4u, a few rows ---------------------
// The split-K tile of affine_qmv.metal's qmv_ksplit_impl over q4u: a
// threadgroup NR weight rows x KP simdgroups, each simdgroup a 1/KP
// slice of K lane-strided U words (8 U weights) at a time, the partials
// met in threadgroup memory. A unit's sum is s (q . x) + b sum(x), f32.
// A ROW'S SUMS DEPEND ON K, U AND KP ALONE (the slices, the lane order
// and the partials' order), not on M, NR or the other rows -- so a
// verify's rows are its decode rows bit for bit whichever tile takes
// them. SWIGLU: the NR weight rows are NR / 2 rows of w (gate) and the
// same of w2 (up); y = silu(g) * u (grid y = N / (NR / 2)). Else y =
// OT(scale * sum), tanh-capped at cap > 0 (grid y = N / NR).
// grid {32 KP, N / NR (or 2 N / NR), ceil(R / M)}, tg {32 KP, 1, 1};
// K % (256 KP) == 0, N % NR == 0.
// U: words a lane takes at a time (1, 2 or 4 -- 4 is a whole group:
// one 16-byte load of codes, one scale and one d for 32 weights).
template <int U>
inline vec<uint, U> q4u_ld(const device uint* c, int unit)
{
  return ((const device vec<uint, U>*)c)[unit];
}
template <>
inline vec<uint, 1> q4u_ld<1>(const device uint* c, int unit)
{
  return vec<uint, 1>(c[unit]);
}

// NR weight rows a threadgroup (4, 2 or 1; SWIGLU: NR / 2 gate rows and
// their up rows), M input rows: NR x M accumulators a thread. Neither
// moves a row's sums.
template <int M, int NR, int KP, int U, bool SWIGLU, typename OT>
kernel void mg_q4u_gemv_(const device uchar* w [[buffer(0)]],
                         const device uchar* w2 [[buffer(1)]],
                         const device T* x [[buffer(2)]],
                         device OT* y [[buffer(3)]],
                         constant int& K [[buffer(4)]],
                         constant int& N [[buffer(5)]],
                         constant int& R [[buffer(6)]],
                         constant int& ldx [[buffer(7)]],
                         constant int& ldy [[buffer(8)]],
                         constant float& scale [[buffer(9)]],
                         constant float& cap [[buffer(10)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
  static_assert(!SWIGLU || NR >= 2, "a gate row needs its up row");
  (void)N;   // (row records: the rows' place needs only K)
  constexpr int NO = SWIGLU ? NR / 2 : NR;    // outputs a threadgroup
  threadgroup float part[KP * NR * M];
  const int r0 = (int)tg.z * M;
  if (r0 >= R) { return; }
  const int mr = min(M, R - r0);
  const int nun = K / (8 * U), per = nun / KP;
  const int u0 = (int)sg * per, u1 = (int)sg == KP - 1 ? nun : u0 + per;
  const long rb = q4r_row_bytes(K);
  const int n0 = (int)tg.y * NO;
  const device uint* cw[NR];
  const device uchar2* smw[NR];
  const device half2* ddw[NR];
#pragma clang loop unroll(full)
  for (int j = 0; j < NR; ++j) {
    const device uchar* row = SWIGLU
        ? (j < NO ? w : w2) + (long)(n0 + j % NO) * rb
        : w + (long)(n0 + j) * rb;
    cw[j] = (const device uint*)row;
    smw[j] = (const device uchar2*)(row + K / 2);
    ddw[j] = (const device half2*)(row + K / 2 + K / 16);
  }
  const device vec<T, 8>* xv[M];
#pragma clang loop unroll(full)
  for (int m = 0; m < M; ++m) {
    xv[m] = (const device vec<T, 8>*)(x + (long)(r0 + min(m, mr - 1)) * ldx);
  }
  float acc[NR * M];
#pragma clang loop unroll(full)
  for (int i = 0; i < NR * M; ++i) { acc[i] = 0.0f; }
  for (int un = u0 + (int)lane; un < u1; un += 32) {
    // U words share one group (U <= 4, units aligned)
    const int gi = un * U / 4, si = un * U / 32;
    float xs[M];
    vec<T, 8> xw[M][U];
#pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {
      float s = 0.0f;
#pragma clang loop unroll(full)
      for (int u = 0; u < U; ++u) {
        xw[m][u] = xv[m][un * U + u];
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) { s += float(xw[m][u][i]); }
      }
      xs[m] = s;
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < NR; ++j) {
      const vec<uint, U> q = q4u_ld<U>(cw[j], un);
      const uchar2 g = smw[j][gi];
      const half2 d = ddw[j][si];
      const float s = float(d.x) * float(g.x), b = -float(d.y) * float(g.y);
#pragma clang loop unroll(full)
      for (int m = 0; m < M; ++m) {
        float dq = 0.0f;
#pragma clang loop unroll(full)
        for (int u = 0; u < U; ++u) {
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
            dq = fma(float((q[u] >> (4 * i)) & 0xFu), float(xw[m][u][i]),
                     dq);
          }
        }
        acc[j * M + m] += s * dq + b * xs[m];
      }
    }
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < NR * M; ++i) { acc[i] = simd_sum(acc[i]); }
  if (lane == 0) {
#pragma clang loop unroll(full)
    for (int i = 0; i < NR * M; ++i) { part[sg * NR * M + i] = acc[i]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) { return; }
  // lane i takes accumulator i (and i + 32 past 32)
#pragma clang loop unroll(full)
  for (int base = 0; base < NR * M; base += 32) {
    const int i = base + (int)lane;
    float t = 0.0f;
    if (i < NR * M) {
#pragma clang loop unroll(full)
      for (int k = 0; k < KP; ++k) { t += part[k * NR * M + i]; }
    }
    const int j = i / M, m = i - j * M;
    if (SWIGLU) {
      // gate row j < NO; its up row j + NO (accumulator i + NO M)
      float u = 0.0f;
      if (i < NO * M) {
#pragma clang loop unroll(full)
        for (int k = 0; k < KP; ++k) { u += part[k * NR * M + i + NO * M]; }
      }
      if (i < NO * M && m < mr) {
        y[(long)(r0 + m) * ldy + n0 + j] = OT((t / (1.0f + exp(-t))) * u);
      }
      continue;
    }
    if (i < NR * M && m < mr) {
      float v = t * scale;
      if (cap > 0.0f) { v = precise::tanh(v / cap) * cap; }
      y[(long)(r0 + m) * ldy + n0 + j] = OT(v);
    }
  }
}

#define MG_Q4U(M, NR, KP, U, SW, OT, NAME)                                   \
  template [[host_name(NAME)]] kernel void                                   \
  mg_q4u_gemv_<M, NR, KP, U, SW, OT>(                                        \
      const device uchar*, const device uchar*, const device T*, device OT*, \
      constant int&, constant int&, constant int&, constant int&,            \
      constant int&, constant float&, constant float&, uint3, uint, uint);
#define MG_Q4U_SET1(M, NR, KP, U)                                            \
  MG_Q4U(M, NR, KP, U, false, T,                                             \
         "mg_q4u_m" #M "_n" #NR "_k" #KP "_u" #U)                            \
  MG_Q4U(M, NR, KP, U, false, float,                                         \
         "mg_q4u_m" #M "_n" #NR "_k" #KP "_u" #U "_f32")
#define MG_Q4U_SET(M, NR, KP, U)                                             \
  MG_Q4U_SET1(M, NR, KP, U)                                                  \
  MG_Q4U(M, NR, KP, U, true, T,                                              \
         "mg_q4u_m" #M "_n" #NR "_k" #KP "_u" #U "_swiglu")
// The model's tiles: 1, 2 and 4 rows, all at U 2 and KP 2 (what fixes a
// row's sums), the 4-row tile at 2 weight rows (its registers).
MG_Q4U_SET(1, 4, 2, 2)
MG_Q4U_SET(2, 4, 2, 2)
MG_Q4U_SET(4, 2, 2, 2)

// ---------------------------------------------------------------------
// A draft tree's kept path into place: move i copies D elements a head
// from element offset mv[2 i] to mv[2 i + 1] of a paged pool (the page's
// base included; head h at + h * page_tokens * D), the moves IN ORDER --
// each thread walks its (element, head) through all of them, so a move
// reading a slot an earlier one wrote reads the new row, and a slot is
// never written before a later move reads it (the kept path's moves go
// to lower slots, in path order).
//   0:pool 1:mv (int, 2 a move) 2:n 3:D 4:page_tokens
//   grid {D, Hkv}, threadgroup {min(D, 256), 1}
kernel void mg_kv_move(device T* pool [[buffer(0)]],
                       const device int* mv [[buffer(1)]],
                       constant int& n [[buffer(2)]],
                       constant int& D [[buffer(3)]],
                       constant int& page_tokens [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]])
{
  if ((int)gid.x >= D) { return; }
  const uint h = gid.y * (uint)page_tokens * (uint)D + gid.x;
  for (int i = 0; i < n; ++i) {
    pool[(uint)mv[2 * i + 1] + h] = pool[(uint)mv[2 * i] + h];
  }
}

// The same for row-major rows of `cols` (the drafter's taps): row
// mv[2 i] to row mv[2 i + 1], in order.   grid {cols}, tg {256}
kernel void mg_row_move(device T* rows [[buffer(0)]],
                        const device int* mv [[buffer(1)]],
                        constant int& n [[buffer(2)]],
                        constant int& cols [[buffer(3)]],
                        uint gid [[thread_position_in_grid]])
{
  if ((int)gid >= cols) { return; }
  for (int i = 0; i < n; ++i) {
    rows[(uint)mv[2 * i + 1] * (uint)cols + gid] =
        rows[(uint)mv[2 * i] * (uint)cols + gid];
  }
}
