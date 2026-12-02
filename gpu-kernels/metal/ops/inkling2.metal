// inkling2.metal -- Inkling 2 (Thinking Machines' looped MoE) on the GPU,
// as generative-models/inkling2/ runs it from a llama.cpp GGUF: the
// projections and the routed experts read in their own ggml blocks
// (ops/ggml_native.h), everything between them in f32.
//
// The pieces (the reference: transformers' modeling_inkling2_loop.py):
//   * a depth attention ("block attention residual"): learned queries over
//     the RMS-normalised earlier block states and the current state;
//   * the loop's message gate: (1 - tanh(F g)) cur + tanh(G g) msg, with
//     g = D [norm(cur); norm(msg)];
//   * queries / keys L2-clipped, values RMS-normalised, the keys and values
//     through a causal short conv (static taps, plus per-head per-token taps
//     in the full-attention layers) with a residual;
//   * attention with no RoPE: a relative bias table per query and head over
//     the last `extent` distances, and a per-query sink logit;
//   * a sigmoid router with a selection bias, top-k of the experts, and the
//     softcapped SwiGLU (SITU) of ggml's LLM_FFN_SITU.
//
// Element type: half by default, -DVPIPE_ELT=bfloat for the bf16 library.

#include <metal_stdlib>
using namespace metal;

#include "ops/ggml_native.h"
#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif
#define MLX_MTL_CONST static constant constexpr const
#define SIMD_SIZE 32
typedef bfloat bfloat16_t;
#include "mlx/backend/metal/kernels/complex.h"
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT T;

// ---- weights ---------------------------------------------------------------
// A weight row of type t: ggml_type values; 0 (F32), 1 (F16) and 30
// (BF16) dense. The host pins the type as function constant 0 where it
// can (the readers' switch then folds to the one format); unset, the
// kernels read it from their argument.
constant uint kWType [[function_constant(0)]];
constant bool kWTypeSet = is_function_constant_defined(kWType);
inline uint ink_type(const uint t) { return kWTypeSet ? kWType : t; }

inline long ink_row_bytes(const uint t, const int K)
{
  if (t == 0u) { return (long)K * 4; }
  if (t == 1u || t == 30u) { return (long)K * 2; }
  return ggml_native::row_bytes(t, K);
}

inline void ink_w32(const uint t, const device uchar* row, const int sub,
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
  ggml_native::w32(t, row, sub, tab, v);
}

inline float ink_dot32(thread const float* w, const device T* x)
{
  const device vec<T, 4>* xp = (const device vec<T, 4>*)x;
  float s = 0.0f;
  for (int q = 0; q < 8; ++q) {
    const float4 y = float4(xp[q]);
    s += dot(float4(w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]), y);
  }
  return s;
}

// A threadgroup's sum of `v` (all threads must call it). `red` holds 32.
inline float tg_sum(float v, threadgroup float* red, uint tid, uint nthr)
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

// ---- y[R, N] = x[R, K] . W[N, K]^T, RR rows a block ------------------------
// Each weight sub-block read once for every row of a block; a row's sum is
// the same whatever R is (its order does not depend on the other rows).
// The output times `scale`, then softcapped at `cap` when cap > 0.
// grid {32, ceil(N / 8) * 4, ceil(R / RR)}, tg {32, 4, 1}.
template <int RR, typename OT>
kernel void ink_gemv_(const device uchar* w [[buffer(0)]],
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
  const uint tt = ink_type(t);
  const int n0 = ((int)tg.y * 4 + (int)sg) * 2;
  const long rb = ink_row_bytes(tt, K);
  // row block tg.z: rows [tg.z RR, + RR) of the R
  const int rbase = (int)tg.z * RR;
  const int Rb = min(RR, R - rbase);
  x += (long)rbase * ldx;
  y += (long)rbase * ldy;
  float acc[2][RR];
  for (int r = 0; r < 2; ++r) {
    for (int m = 0; m < RR; ++m) { acc[r][m] = 0.0f; }
  }
  const int nsb = K / 32;
  for (int sb = (int)lane; sb < nsb; sb += 32) {
    for (int r = 0; r < 2; ++r) {
      const int n = n0 + r;
      if (n >= N) { break; }
      float wv[32];
      ink_w32(tt, w + (long)n * rb, sb, tab, wv);
      for (int m = 0; m < RR; ++m) {
        acc[r][m] += ink_dot32(wv, x + (long)m * ldx + sb * 32);
      }
    }
  }
  for (int r = 0; r < 2; ++r) {
    const int n = n0 + r;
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

#define INK_GEMV(RR, OT, SUF)                                                \
  template [[host_name("ink_gemv" #RR SUF)]] kernel void ink_gemv_<RR, OT>( \
      const device uchar*, const device ulong*, const device T*,             \
      device OT*, constant uint&, constant int&, constant int&,              \
      constant int&, constant int&, constant int&, constant float&,          \
      constant float&, uint3, uint, uint);
INK_GEMV(1, T, "")
INK_GEMV(2, T, "")
INK_GEMV(4, T, "")
INK_GEMV(8, T, "")
INK_GEMV(1, float, "_f32")
INK_GEMV(2, float, "_f32")
INK_GEMV(4, float, "_f32")
INK_GEMV(8, float, "_f32")

// Up to six of a visit's projections of one type and one K in a dispatch
// (a few rows): segment s's rows [n_end[s - 1], n_end[s]) of the
// concatenation read its own weight, input and output. A row's sum is
// ink_gemv_'s for its weight, to the bit. grid {32, ceil(N / 8) * 4,
// ceil(R / RR)} over N = n_end[nseg - 1] (each n_end even), tg {32, 4, 1}.
struct InkSegs {
  int n_end[6];
  int ldx[6];
  int ldy[6];
  int nseg;
};

template <int RR>
kernel void ink_gemvs_(const device uchar* w0 [[buffer(0)]],
                       const device uchar* w1 [[buffer(1)]],
                       const device uchar* w2 [[buffer(2)]],
                       const device uchar* w3 [[buffer(3)]],
                       const device uchar* w4 [[buffer(4)]],
                       const device uchar* w5 [[buffer(5)]],
                       const device T* x0 [[buffer(6)]],
                       const device T* x1 [[buffer(7)]],
                       const device T* x2 [[buffer(8)]],
                       const device T* x3 [[buffer(9)]],
                       const device T* x4 [[buffer(10)]],
                       const device T* x5 [[buffer(11)]],
                       device T* y0 [[buffer(12)]],
                       device T* y1 [[buffer(13)]],
                       device T* y2 [[buffer(14)]],
                       device T* y3 [[buffer(15)]],
                       device T* y4 [[buffer(16)]],
                       device T* y5 [[buffer(17)]],
                       const device ulong* tab [[buffer(18)]],
                       constant uint& t [[buffer(19)]],
                       constant int& K [[buffer(20)]],
                       constant int& R [[buffer(21)]],
                       constant InkSegs& sgs [[buffer(22)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]])
{
  const uint tt = ink_type(t);
  const int n0 = ((int)tg.y * 4 + (int)sg) * 2;
  const int N = sgs.n_end[sgs.nseg - 1];
  if (n0 >= N) { return; }
  // the two rows' segment (n_end even: both in one)
  int s = 0;
  while (n0 >= sgs.n_end[s]) { ++s; }
  const int local = n0 - (s > 0 ? sgs.n_end[s - 1] : 0);
  const int Ns = sgs.n_end[s] - (s > 0 ? sgs.n_end[s - 1] : 0);
  const device uchar* w = s == 0 ? w0 : s == 1 ? w1 : s == 2 ? w2
                        : s == 3 ? w3 : s == 4 ? w4 : w5;
  const device T* x = s == 0 ? x0 : s == 1 ? x1 : s == 2 ? x2
                    : s == 3 ? x3 : s == 4 ? x4 : x5;
  device T* y = s == 0 ? y0 : s == 1 ? y1 : s == 2 ? y2
              : s == 3 ? y3 : s == 4 ? y4 : y5;
  const int ldx = sgs.ldx[s], ldy = sgs.ldy[s];
  const long rb = ink_row_bytes(tt, K);
  const int rbase = (int)tg.z * RR;
  const int Rb = min(RR, R - rbase);
  x += (long)rbase * ldx;
  y += (long)rbase * ldy;
  float acc[2][RR];
  for (int r = 0; r < 2; ++r) {
    for (int m = 0; m < RR; ++m) { acc[r][m] = 0.0f; }
  }
  const int nsb = K / 32;
  for (int sb = (int)lane; sb < nsb; sb += 32) {
    for (int r = 0; r < 2; ++r) {
      const int n = local + r;
      if (n >= Ns) { break; }
      float wv[32];
      ink_w32(tt, w + (long)n * rb, sb, tab, wv);
      for (int m = 0; m < RR; ++m) {
        acc[r][m] += ink_dot32(wv, x + (long)m * ldx + sb * 32);
      }
    }
  }
  for (int r = 0; r < 2; ++r) {
    const int n = local + r;
    for (int m = 0; m < RR; ++m) {
      const float v = simd_sum(acc[r][m]);
      if (lane == 0 && n < Ns && m < Rb) {
        y[(long)m * ldy + n] = T(v * 1.0f);
      }
    }
  }
}

#define INK_GEMVS(RR)                                                        \
  template [[host_name("ink_gemvs" #RR)]] kernel void ink_gemvs_<RR>(        \
      const device uchar*, const device uchar*, const device uchar*,         \
      const device uchar*, const device uchar*, const device uchar*,         \
      const device T*, const device T*, const device T*, const device T*,    \
      const device T*, const device T*, device T*, device T*, device T*,     \
      device T*, device T*, device T*, const device ulong*, constant uint&,  \
      constant int&, constant int&, constant InkSegs&, uint3, uint, uint);
INK_GEMVS(1)
INK_GEMVS(2)
INK_GEMVS(4)
INK_GEMVS(8)

// W [N, K] of type t widened into dense T [N, K] (the prefill's GEMMs).
// grid {K / 32, N}.
kernel void ink_dequant(const device uchar* w [[buffer(0)]],
                        const device ulong* tab [[buffer(1)]],
                        device T* out [[buffer(2)]],
                        constant uint& t [[buffer(3)]],
                        constant int& K [[buffer(4)]],
                        constant int& N [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]])
{
  const uint tt = ink_type(t);
  const int sub = (int)gid.x, n = (int)gid.y;
  if (sub >= K / 32 || n >= N) { return; }
  float v[32];
  ink_w32(tt, w + (long)n * ink_row_bytes(tt, K), sub, tab, v);
  device T* o = out + (long)n * K + sub * 32;
  for (int j = 0; j < 32; ++j) { o[j] = T(v[j]); }
}

// ---- the embedding -------------------------------------------------------
// out[r] = rms_norm(table[ids[r]]) * nw, f32. One threadgroup (256) a row.
kernel void ink_embed_norm(const device uchar* w [[buffer(0)]],
                           const device ulong* tab [[buffer(1)]],
                           const device int* ids [[buffer(2)]],
                           const device float* nw [[buffer(3)]],
                           device float* out [[buffer(4)]],
                           constant uint& t [[buffer(5)]],
                           constant int& H [[buffer(6)]],
                           constant float& eps [[buffer(7)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint nthr [[threads_per_threadgroup]])
{
  const uint tt = ink_type(t);
  threadgroup float buf[4096];
  threadgroup float red[32];
  const long rb = ink_row_bytes(tt, H);
  const device uchar* src = w + (long)ids[row] * rb;
  float ss = 0.0f;
  for (int sb = (int)tid; sb < H / 32; sb += (int)nthr) {
    float v[32];
    ink_w32(tt, src, sb, tab, v);
    for (int j = 0; j < 32; ++j) {
      buf[sb * 32 + j] = v[j];
      ss += v[j] * v[j];
    }
  }
  const float tot = tg_sum(ss, red, tid, nthr);
  const float inv = rsqrt(tot / (float)H + eps);
  for (int h = (int)tid; h < H; h += (int)nthr) {
    out[(long)row * H + h] = nw[h] * (buf[h] * inv);
  }
}

// ---- RMS norms -------------------------------------------------------------
// out[r] = x[r] / rms(x[r]) * w (w null: unweighted), x f32 at stride ldx,
// out T at stride ldo. One threadgroup a row.
kernel void ink_rms(const device float* x [[buffer(0)]],
                    const device float* w [[buffer(1)]],
                    device T* out [[buffer(2)]],
                    constant int& H [[buffer(3)]],
                    constant int& ldx [[buffer(4)]],
                    constant int& ldo [[buffer(5)]],
                    constant float& eps [[buffer(6)]],
                    constant int& has_w [[buffer(7)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint nthr [[threads_per_threadgroup]])
{
  // four channels a thread (H, ldx, ldo multiples of 4)
  threadgroup float red[32];
  const device float4* xr = (const device float4*)(x + (long)row * ldx);
  const device float4* w4 = (const device float4*)w;
  device vec<T, 4>* o4 = (device vec<T, 4>*)(out + (long)row * ldo);
  const int H4 = H / 4;
  float ss = 0.0f;
  for (int h = (int)tid; h < H4; h += (int)nthr) {
    const float4 v = xr[h];
    ss += dot(v, v);
  }
  const float inv = rsqrt(tg_sum(ss, red, tid, nthr) / (float)H + eps);
  for (int h = (int)tid; h < H4; h += (int)nthr) {
    const float4 v = xr[h] * inv;
    o4[h] = vec<T, 4>(has_w != 0 ? w4[h] * v : v);
  }
}

// ---- the depth attention (block attention residual) ------------------------
// States s0 .. s{n-1} (f32 [rows, H]; the last the current), nq learned
// queries q [nq, H]: each state normalised (unweighted RMS, eps 1e-6), the
// scores q . norm(s) / sqrt(H) softmaxed over the n states, the output
// sum_i p_i norm(s_i) into out [rows, nq, H] f32 (row stride ldo, query j
// at + j * H). n <= 6, nq <= 4. One threadgroup (256) a row.
kernel void ink_mix(const device float* s0 [[buffer(0)]],
                    const device float* s1 [[buffer(1)]],
                    const device float* s2 [[buffer(2)]],
                    const device float* s3 [[buffer(3)]],
                    const device float* s4 [[buffer(4)]],
                    const device float* s5 [[buffer(5)]],
                    const device float* q [[buffer(6)]],
                    device float* out [[buffer(7)]],
                    constant int& n [[buffer(8)]],
                    constant int& nq [[buffer(9)]],
                    constant int& H [[buffer(10)]],
                    constant int& ldo [[buffer(11)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint nthr [[threads_per_threadgroup]])
{
  // A thread four channels of every state, all loaded at once and kept
  // across the reduction (nthr >= H / 4; H, ldo multiples of 4); each
  // state's sums reduced in turn, the weights shared through threadgroup
  // memory -- few live values a thread (holding every state's partials it
  // spilled: 20-40 us a row)
  constexpr int NS = 6, NQ = 4, NP = NS * (1 + NQ);
  threadgroup float red[32][NP];
  threadgroup float sh[NP];
  threadgroup float pw[NQ][NS];
  const device float* st[NS] = {s0, s1, s2, s3, s4, s5};
  const long ro = (long)row * H;
  const int H4 = H / 4, h = (int)tid;
  const bool on = h < H4;
  float4 v[NS], qq[NQ];
#pragma unroll
  for (int i = 0; i < NS; ++i) {
    v[i] = on && i < n ? ((const device float4*)(st[i] + ro))[h]
                       : float4(0.0f);
  }
#pragma unroll
  for (int j = 0; j < NQ; ++j) {
    qq[j] = on && j < nq ? ((const device float4*)q)[(long)j * H4 + h]
                         : float4(0.0f);
  }
#pragma unroll
  for (int i = 0; i < NS; ++i) {
    if (i < n) {
      const float ss = simd_sum(dot(v[i], v[i]));
      const float d0 = simd_sum(dot(qq[0], v[i]));
      const float d1 = simd_sum(dot(qq[1], v[i]));
      const float d2 = simd_sum(dot(qq[2], v[i]));
      const float d3 = simd_sum(dot(qq[3], v[i]));
      if (lane == 0) {
        red[sg][i * 5] = ss;
        red[sg][i * 5 + 1] = d0;
        red[sg][i * 5 + 2] = d1;
        red[sg][i * 5 + 3] = d2;
        red[sg][i * 5 + 4] = d3;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)tid < n * 5) {
    float x = 0.0f;
    for (uint g = 0; g < (nthr + 31) / 32; ++g) { x += red[g][tid]; }
    sh[tid] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)tid < nq) {
    // query j's softmax over the states (scores q . norm(s) / sqrt(H)),
    // folded with each state's norm
    const int j = (int)tid;
    const float sc = rsqrt((float)H);
    float p[NS], inv[NS];
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) {
      inv[i] = rsqrt(sh[i * 5] / (float)H + 1e-6f);
      p[i] = sh[i * 5 + 1 + j] * inv[i] * sc;
      mx = max(mx, p[i]);
    }
    float den = 0.0f;
    for (int i = 0; i < n; ++i) {
      p[i] = exp(p[i] - mx);
      den += p[i];
    }
    for (int i = 0; i < n; ++i) { pw[j][i] = p[i] / den * inv[i]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int j = 0; j < NQ; ++j) {
    if (j < nq && on) {
      float4 o = float4(0.0f);
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        if (i < n) { o += pw[j][i] * v[i]; }
      }
      ((device float4*)(out + (long)row * ldo + (long)j * H))[h] = o;
    }
  }
}

// ---- the loop's message gate ------------------------------------------------
// out = (1 - tanh(F g)) cur + tanh(G g) msg, g = D [norm(cur); norm(msg)]:
// the three projections run as GEMVs / GEMMs (the model's lin_), these
// two kernels around them.
// xcat[r] = [norm(cur[r]); norm(msg[r])] T [rows, 2H] (unweighted, eps
// 1e-6). One threadgroup a row.
kernel void ink_ctrl_prep(const device float* cur [[buffer(0)]],
                          const device float* msg [[buffer(1)]],
                          device T* xcat [[buffer(2)]],
                          constant int& H [[buffer(3)]],
                          constant int& ldc [[buffer(4)]],
                          constant int& ldm [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint nthr [[threads_per_threadgroup]])
{
  threadgroup float red[32];
  const device float4* c = (const device float4*)(cur + (long)row * ldc);
  const device float4* m = (const device float4*)(msg + (long)row * ldm);
  const int H4 = H / 4;
  float sc = 0.0f, sm = 0.0f;
  for (int h = (int)tid; h < H4; h += (int)nthr) {
    const float4 a = c[h], b = m[h];
    sc += dot(a, a);
    sm += dot(b, b);
  }
  const float ic = rsqrt(tg_sum(sc, red, tid, nthr) / (float)H + 1e-6f);
  const float im = rsqrt(tg_sum(sm, red, tid, nthr) / (float)H + 1e-6f);
  device vec<T, 4>* o = (device vec<T, 4>*)(xcat + (long)row * 2 * H);
  for (int h = (int)tid; h < H4; h += (int)nthr) {
    o[h] = vec<T, 4>(c[h] * ic);
    o[H4 + h] = vec<T, 4>(m[h] * im);
  }
}

// out[r] = (1 - tanh(f[r])) cur[r] + tanh(g[r]) msg[r], f32. grid {H, rows}.
kernel void ink_ctrl_mix(const device float* cur [[buffer(0)]],
                         const device float* msg [[buffer(1)]],
                         const device T* f [[buffer(2)]],
                         const device T* g [[buffer(3)]],
                         device float* out [[buffer(4)]],
                         constant int& H [[buffer(5)]],
                         constant int& ldc [[buffer(6)]],
                         constant int& ldm [[buffer(7)]],
                         constant int& ldo [[buffer(8)]],
                         uint2 gid [[thread_position_in_grid]])
{
  const int h = (int)gid.x, r = (int)gid.y;
  if (h >= H) { return; }
  const float fv = precise::tanh(float(f[(long)r * H + h]));
  const float gv = precise::tanh(float(g[(long)r * H + h]));
  out[(long)r * ldo + h] = (1.0f - fv) * cur[(long)r * ldc + h] +
                           gv * msg[(long)r * ldm + h];
}

// ---- the loop's message gate for a few rows (<= 8) -------------------------
// cg[r, j] = Wd[j] . [norm(cur[r]); norm(msg[r])] with ink_ctrl_prep's
// norms folded in, ic Wd[j][:H] . cur[r] + im Wd[j][H:] . msg[r], in f32
// and rounded once to T. A threadgroup an output j, every row: each row's
// sums its own. Wd [N, 2H] of type t. threadgroups {N}, tg 256.
kernel void ink_ctrl_down(const device uchar* w [[buffer(0)]],
                          const device ulong* tab [[buffer(1)]],
                          const device float* cur [[buffer(2)]],
                          const device float* msg [[buffer(3)]],
                          device T* cg [[buffer(4)]],
                          constant uint& t [[buffer(5)]],
                          constant int& H [[buffer(6)]],
                          constant int& ldc [[buffer(7)]],
                          constant int& ldm [[buffer(8)]],
                          constant int& R [[buffer(9)]],
                          constant int& N [[buffer(10)]],
                          uint j [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint nthr [[threads_per_threadgroup]])
{
  constexpr int RM = 8;
  threadgroup float red[8][4 * RM];
  const uint tt = ink_type(t);
  const device uchar* row = w + (long)j * ink_row_bytes(tt, 2 * H);
  float v[4 * RM];   // per row: |cur|^2, |msg|^2, Wd . cur, Wd . msg
#pragma unroll
  for (int i = 0; i < 4 * RM; ++i) { v[i] = 0.0f; }
  const int H4 = H / 4;
  for (int h = (int)tid; h < H4; h += (int)nthr) {
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      if (r < R) {
        const float4 a = *((const device float4*)(cur + (long)r * ldc) + h);
        const float4 b = *((const device float4*)(msg + (long)r * ldm) + h);
        v[4 * r] += dot(a, a);
        v[4 * r + 1] += dot(b, b);
      }
    }
  }
  const int hs = H / 32, nsb = 2 * hs;
  for (int sb = (int)tid; sb < nsb; sb += (int)nthr) {
    float wv[32];
    ink_w32(tt, row, sb, tab, wv);
    const bool second = sb >= hs;
    const int k = (second ? sb - hs : sb) * 32;
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      if (r < R) {
        const device float4* x = (const device float4*)(
            (second ? msg + (long)r * ldm : cur + (long)r * ldc) + k);
        float d = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          d += dot(float4(wv[4 * q], wv[4 * q + 1], wv[4 * q + 2],
                          wv[4 * q + 3]), x[q]);
        }
        v[4 * r + (second ? 3 : 2)] += d;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4 * RM; ++i) {
    const float x = simd_sum(v[i]);
    if (lane == 0) { red[sg][i] = x; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)tid < R) {
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < (nthr + 31) / 32; ++g) {
      for (int i = 0; i < 4; ++i) { a[i] += red[g][4 * tid + i]; }
    }
    const float ic = rsqrt(a[0] / (float)H + 1e-6f);
    const float im = rsqrt(a[1] / (float)H + 1e-6f);
    cg[(long)tid * N + j] = T(ic * a[2] + im * a[3]);
  }
}

// out[r, h] = (1 - tanh(f)) cur[r, h] + tanh(g) msg[r, h] with f = Wf[h] .
// cg[r], g = Wg[h] . cg[r] in f32: the forget and gain projections and
// ink_ctrl_mix in one, a few rows (<= 8), a thread a channel (each row's
// sums its own). Wf, Wg [H, KR] of type t. grid {H}, tg 64.
kernel void ink_ctrl_out(const device uchar* wf [[buffer(0)]],
                         const device uchar* wg [[buffer(1)]],
                         const device ulong* tab [[buffer(2)]],
                         const device T* cg [[buffer(3)]],
                         const device float* cur [[buffer(4)]],
                         const device float* msg [[buffer(5)]],
                         device float* out [[buffer(6)]],
                         constant uint& t [[buffer(7)]],
                         constant int& H [[buffer(8)]],
                         constant int& KR [[buffer(9)]],
                         constant int& ldc [[buffer(10)]],
                         constant int& ldm [[buffer(11)]],
                         constant int& ldo [[buffer(12)]],
                         constant int& R [[buffer(13)]],
                         uint h [[thread_position_in_grid]])
{
  constexpr int RM = 8;
  if ((int)h >= H) { return; }
  const uint tt = ink_type(t);
  const long rb = ink_row_bytes(tt, KR);
  float f[RM], g[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    f[r] = 0.0f;
    g[r] = 0.0f;
  }
  for (int sb = 0; sb < KR / 32; ++sb) {
    float a[32], b[32];
    ink_w32(tt, wf + (long)h * rb, sb, tab, a);
    ink_w32(tt, wg + (long)h * rb, sb, tab, b);
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      if (r < R) {
        f[r] += ink_dot32(a, cg + (long)r * KR + sb * 32);
        g[r] += ink_dot32(b, cg + (long)r * KR + sb * 32);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    if (r < R) {
      const float fv = precise::tanh(f[r]), gv = precise::tanh(g[r]);
      out[(long)r * ldo + h] = (1.0f - fv) * cur[(long)r * ldc + h] +
                               gv * msg[(long)r * ldm + h];
    }
  }
}

// ---- queries and the relative bias table -----------------------------------
// qa[r, h] = clip(q[r, h] * qs[h]) (* tau(pos) in a full-attention layer);
// rv = clip(rel[r, h] * rs[h], rclip) (* tau); table[r, h, d] = rv . P[d]
// for d < ext (P [ext, drel] f32). clip(v) = v min(1, c / (|v| + 1e-6)).
// tau(p) = 1 + alpha log(max((p + 1) / floor, 1)). Threadgroups {nh, rows,
// table chunks of 256 distances} (chunk 0 also writes qa), tg 128
// (head_dim).
kernel void ink_qr(const device T* q [[buffer(0)]],
                   const device T* rel [[buffer(1)]],
                   const device float* qs [[buffer(2)]],
                   const device float* rs [[buffer(3)]],
                   const device float* P [[buffer(4)]],
                   const device int* pos [[buffer(5)]],
                   device T* qa [[buffer(6)]],
                   device float* table [[buffer(7)]],
                   constant int& nh [[buffer(8)]],
                   constant int& hd [[buffer(9)]],
                   constant int& drel [[buffer(10)]],
                   constant int& ext [[buffer(11)]],
                   constant int& ldq [[buffer(12)]],
                   constant int& ldr [[buffer(13)]],
                   constant float& qclip [[buffer(14)]],
                   constant float& rclip [[buffer(15)]],
                   constant int& use_tau [[buffer(16)]],
                   constant float& alpha [[buffer(17)]],
                   constant float& floor_ [[buffer(18)]],
                   uint3 tgp [[threadgroup_position_in_grid]],
                   uint3 tid2 [[thread_position_in_threadgroup]],
                   uint3 ntg [[threads_per_threadgroup]])
{
  const uint tid = tid2.x, nthr = ntg.x;
  threadgroup float red[32];
  threadgroup float rv[64];
  const int h = (int)tgp.x, r = (int)tgp.y, ch = (int)tgp.z;
  const float tau = use_tau != 0
      ? 1.0f + alpha * log(max(((float)pos[r] + 1.0f) / floor_, 1.0f))
      : 1.0f;
  // q
  float v = 0.0f;
  if ((int)tid < hd) {
    v = float(q[(long)r * ldq + h * hd + (int)tid]) * qs[h * hd + (int)tid];
  }
  const float qn = sqrt(tg_sum(v * v, red, tid, nthr));
  const float qf = min(1.0f, qclip / (qn + 1e-6f));
  if ((int)tid < hd && ch == 0) {
    qa[((long)r * nh + h) * hd + (int)tid] = T(v * qf * tau);
  }
  // the relative state
  float u = 0.0f;
  if ((int)tid < drel) {
    u = float(rel[(long)r * ldr + h * drel + (int)tid]) *
        rs[h * drel + (int)tid];
  }
  const float rn = sqrt(tg_sum(u * u, red, tid, nthr));
  const float rf = min(1.0f, rclip / (rn + 1e-6f));
  if ((int)tid < drel) { rv[tid] = u * rf * tau; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* tr = table + ((long)r * nh + h) * ext;
  const int d1 = min(ext, (ch + 1) * 256);
  for (int d = ch * 256 + (int)tid; d < d1; d += (int)nthr) {
    const device float* pd = P + (long)d * drel;
    float s = 0.0f;
    for (int i = 0; i < drel; ++i) { s += rv[i] * pd[i]; }
    tr[d] = s;
  }
}

// ---- keys and values: the short conv, then the clip / norm -----------------
// For a segment's rows r in [row0, row0 + n): the causal conv over the
// segment's inputs x (T [rows, C], stride ldx) and the context's conv
// state (f16 [3, conv_dim] at channel `coff`, oldest first):
//   y = sum_lag (w[c, K-1-lag] + dyn[r, head * K + lag]) x_{t-lag}
//   y = (y + x_t) / sqrt(dyn ? 2K + 1 : K + 1)
// then per head: a key L2-clipped at `clip`, a value RMS-normalised. Out
// head-major [C / hd][rows_total][hd] T (the paged write's source).
// The conv state after the segment folded in where asked (smode 1: into
// `state` itself, a one-row segment; 2: the state after each row into
// the verify's ring at row t * rstride, as ink_conv_state(_ring) write
// it). Threadgroups {heads, n}, tg hd (128). K = 4.
kernel void ink_kv(const device T* x [[buffer(0)]],
                   const device T* dyn [[buffer(1)]],
                   const device float* w [[buffer(2)]],
                   device half* state [[buffer(3)]],
                   device T* out [[buffer(4)]],
                   constant int& C [[buffer(5)]],
                   constant int& hd [[buffer(6)]],
                   constant int& ldx [[buffer(7)]],
                   constant int& lddyn [[buffer(8)]],
                   constant int& conv_dim [[buffer(9)]],
                   constant int& coff [[buffer(10)]],
                   constant int& row0 [[buffer(11)]],
                   constant int& rows_total [[buffer(12)]],
                   constant int& has_dyn [[buffer(13)]],
                   constant int& is_key [[buffer(14)]],
                   constant float& clip [[buffer(15)]],
                   device half* ring [[buffer(16)]],
                   constant int& smode [[buffer(17)]],
                   constant long& rstride [[buffer(18)]],
                   uint2 tgp [[threadgroup_position_in_grid]],
                   uint2 tid2 [[thread_position_in_threadgroup]],
                   uint2 ntg [[threads_per_threadgroup]])
{
  const uint tid = tid2.x, nthr = ntg.x;
  threadgroup float red[32];
  constexpr int K = 4;
  const int head = (int)tgp.x, t = (int)tgp.y;   // t: row in the segment
  const int c = head * hd + (int)tid;
  const int r = row0 + t;
  float in[K];
  for (int lag = 0; lag < K; ++lag) {
    const int rel = t - lag;
    in[lag] = rel >= 0
        ? float(x[(long)(row0 + rel) * ldx + c])
        : float(state[(long)(K - 1 + rel) * conv_dim + coff + c]);
  }
  float y = 0.0f;
  for (int lag = 0; lag < K; ++lag) {
    float tap = w[(long)c * K + (K - 1 - lag)];
    if (has_dyn != 0) { tap += float(dyn[(long)r * lddyn + head * K + lag]); }
    y += tap * in[lag];
  }
  y = (y + in[0]) * rsqrt(has_dyn != 0 ? (float)(2 * K + 1)
                                       : (float)(K + 1));
  const float ss = tg_sum(y * y, red, tid, nthr);
  if (is_key != 0) {
    y *= min(1.0f, clip / (sqrt(ss) + 1e-6f));
  } else {
    y *= rsqrt(ss / (float)hd + 1e-6f);
  }
  out[((long)head * rows_total + r) * hd + (int)tid] = T(y);
  if (smode == 1) {
    for (int s = 0; s < K - 1; ++s) {
      state[(long)s * conv_dim + coff + c] = half(in[K - 2 - s]);
    }
  } else if (smode == 2) {
    device half* dst = ring + (long)t * rstride;
    for (int s = 0; s < K - 1; ++s) {
      dst[(long)s * conv_dim + coff + c] = half(in[K - 2 - s]);
    }
  }
}

// The conv state after a segment: the last K - 1 inputs of (state ++ x)
// for channels [coff, coff + C). One thread a channel (reads first).
kernel void ink_conv_state(const device T* x [[buffer(0)]],
                           device half* state [[buffer(1)]],
                           constant int& C [[buffer(2)]],
                           constant int& ldx [[buffer(3)]],
                           constant int& conv_dim [[buffer(4)]],
                           constant int& coff [[buffer(5)]],
                           constant int& row0 [[buffer(6)]],
                           constant int& n [[buffer(7)]],
                           uint c [[thread_position_in_grid]])
{
  constexpr int K = 4;
  if ((int)c >= C) { return; }
  float v[K - 1];
  for (int s = 0; s < K - 1; ++s) {
    const int rel = n - (K - 1) + s;   // time in the segment
    v[s] = rel >= 0
        ? float(x[(long)(row0 + rel) * ldx + (int)c])
        : float(state[(long)(K - 1 + rel) * conv_dim + coff + (int)c]);
  }
  for (int s = 0; s < K - 1; ++s) {
    state[(long)s * conv_dim + coff + (int)c] = half(v[s]);
  }
}

// The post-attention / post-MoE conv (static taps, no head norm):
// out[r] = base[r] + (sum_j w[c, j] x_{t-K+1+j} + x_t) / sqrt(K + 1), f32;
// base null (has_base 0) at a block's first layer; the conv state folded
// in as ink_kv's (smode). grid {H, n}.
kernel void ink_post_conv(const device T* x [[buffer(0)]],
                          const device float* w [[buffer(1)]],
                          device half* state [[buffer(2)]],
                          const device float* base [[buffer(3)]],
                          device float* out [[buffer(4)]],
                          constant int& H [[buffer(5)]],
                          constant int& ldx [[buffer(6)]],
                          constant int& conv_dim [[buffer(7)]],
                          constant int& coff [[buffer(8)]],
                          constant int& row0 [[buffer(9)]],
                          constant int& has_base [[buffer(10)]],
                          device half* ring [[buffer(11)]],
                          constant int& smode [[buffer(12)]],
                          constant long& rstride [[buffer(13)]],
                          uint2 gid [[thread_position_in_grid]])
{
  constexpr int K = 4;
  const int c = (int)gid.x, t = (int)gid.y;
  if (c >= H) { return; }
  const int r = row0 + t;
  float y = 0.0f, cur = 0.0f, in[K];
  for (int lag = 0; lag < K; ++lag) {
    const int rel = t - lag;
    in[lag] = rel >= 0
        ? float(x[(long)(row0 + rel) * ldx + c])
        : float(state[(long)(K - 1 + rel) * conv_dim + coff + c]);
    if (lag == 0) { cur = in[lag]; }
    y += w[(long)c * K + (K - 1 - lag)] * in[lag];
  }
  y = (y + cur) * rsqrt((float)(K + 1));
  const float b = has_base != 0 ? base[(long)r * H + c] : 0.0f;
  out[(long)r * H + c] = b + y;
  if (smode == 1) {
    for (int s = 0; s < K - 1; ++s) {
      state[(long)s * conv_dim + coff + c] = half(in[K - 2 - s]);
    }
  } else if (smode == 2) {
    device half* dst = ring + (long)t * rstride;
    for (int s = 0; s < K - 1; ++s) {
      dst[(long)s * conv_dim + coff + c] = half(in[K - 2 - s]);
    }
  }
}

// ---- attention -------------------------------------------------------------
// One query row's heads of a kv head over keys [lo, pos] of its context's
// paged K/V (page table {page, valid, start} at pgt + po), the scores
// q . k / sqrt(hd) plus table[r, h, pos - k] where pos - k < ext; the
// softmax with the row's sink logit. A threadgroup (4 simdgroups) takes a
// split of the row's own `split` keys (rinfo: a function of the row's
// position alone, so a verify's or a batched step's row splits its keys
// as a decode at that position does -- the same sums); with one split it
// writes o [rows, nh * hd] T, else its partial (m, l, o) for
// ink_attn_merge, `nsplit` (the most any row has) apart.
// Row info rinfo[r] = {po, n_pages, pos, lo, split, ns}. Threadgroups
// {nkv, rows, the most splits}, tg 128. hd 128, G = nh / nkv <= 4.
struct InkRow { int po, np, pos, lo, split, ns, pad0, pad1; };

kernel void ink_attn(const device T* qa [[buffer(0)]],
                     const device T* kpool [[buffer(1)]],
                     const device T* vpool [[buffer(2)]],
                     const device int* pgt [[buffer(3)]],
                     const device InkRow* rinfo [[buffer(4)]],
                     const device float* table [[buffer(5)]],
                     const device T* sinks [[buffer(6)]],
                     device T* o [[buffer(7)]],
                     device float* part [[buffer(8)]],
                     constant int& nh [[buffer(9)]],
                     constant int& nkv [[buffer(10)]],
                     constant int& ext [[buffer(11)]],
                     constant int& page_tokens [[buffer(12)]],
                     constant long& page_stride [[buffer(13)]],
                     constant int& nsplit [[buffer(15)]],
                     constant int& ld_sink [[buffer(16)]],
                     uint3 tgp [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]])
{
  constexpr int D = 128, NSG = 4, GM = 4;
  threadgroup float sm[NSG][GM], sl[NSG][GM];
  threadgroup float so[NSG][GM][D];
  const int kvh = (int)tgp.x, r = (int)tgp.y, sp = (int)tgp.z;
  const InkRow ri = rinfo[r];
  if (sp >= ri.ns) { return; }
  const int split = ri.split;
  const int G = nh / nkv;
  const float scale = rsqrt((float)D);
  float qv[GM][4];
  for (int g = 0; g < GM; ++g) {
    for (int j = 0; j < 4; ++j) {
      qv[g][j] = g < G
          ? float(qa[((long)r * nh + kvh * G + g) * D + lane * 4 + j])
          : 0.0f;
    }
  }
  float m[GM], l[GM], acc[GM][4];
  for (int g = 0; g < GM; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
    for (int j = 0; j < 4; ++j) { acc[g][j] = 0.0f; }
  }
  const int kb = ri.lo + sp * split;
  const int ke = min(ri.pos + 1, kb + split);
  const device int* pt = pgt + ri.po;
  // a step: the threadgroup's next NSG * KB keys, simdgroup sg's KB of
  // them together (their loads and sums in flight at once)
  constexpr int KB = 8;
  const int k0 = kb + (int)sg * KB;
  // the page holding key k0 (binary search), then a cursor
  int pi = 0;
  if (k0 < ke) {
    int a = 0, b = ri.np - 1;
    while (a < b) {
      const int mid = (a + b + 1) / 2;
      if (pt[mid * 3 + 2] <= k0) { a = mid; } else { b = mid - 1; }
    }
    pi = a;
  }
  for (int base = k0; base < ke; base += NSG * KB) {
    float4 kk[KB], vv[KB];
    while (base >= pt[pi * 3 + 2] + pt[pi * 3 + 1]) { ++pi; }
    const int pstart = pt[pi * 3 + 2], pend = pstart + pt[pi * 3 + 1];
    if (base + KB <= min(pend, ke)) {
      // the step's keys in one page (the common case): one lookup
      const long off = (long)pt[pi * 3] * page_stride +
                       ((long)kvh * page_tokens + (base - pstart)) * D +
                       lane * 4;
#pragma unroll
      for (int u = 0; u < KB; ++u) {
        kk[u] = float4(*(const device vec<T, 4>*)(kpool + off + u * D));
        vv[u] = float4(*(const device vec<T, 4>*)(vpool + off + u * D));
      }
    } else {
      int pj = pi;
#pragma unroll
      for (int u = 0; u < KB; ++u) {
        const int k = base + u;
        if (k < ke) {
          while (k >= pt[pj * 3 + 2] + pt[pj * 3 + 1]) { ++pj; }
          const long off = (long)pt[pj * 3] * page_stride +
                           ((long)kvh * page_tokens + (k - pt[pj * 3 + 2])) *
                               D + lane * 4;
          kk[u] = float4(*(const device vec<T, 4>*)(kpool + off));
          vv[u] = float4(*(const device vec<T, 4>*)(vpool + off));
        } else {
          kk[u] = float4(0.0f);
          vv[u] = float4(0.0f);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < GM; ++g) {
      if (g < G) {
        const float4 qg = float4(qv[g][0], qv[g][1], qv[g][2], qv[g][3]);
        const device float* tr = table + ((long)r * nh + kvh * G + g) * ext;
        float sc[KB];
        float mn = m[g];
#pragma unroll
        for (int u = 0; u < KB; ++u) {
          const int k = base + u;
          float x = simd_sum(dot(qg, kk[u])) * scale;
          const int dist = ri.pos - k;
          if (dist < ext) { x += tr[max(dist, 0)]; }
          sc[u] = k < ke ? x : -INFINITY;
          mn = max(mn, sc[u]);
        }
        const float a = exp(m[g] - mn);
        float ps = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int u = 0; u < KB; ++u) {
          const float p = base + u < ke ? exp(sc[u] - mn) : 0.0f;
          ps += p;
          o0 += p * vv[u][0];
          o1 += p * vv[u][1];
          o2 += p * vv[u][2];
          o3 += p * vv[u][3];
        }
        l[g] = l[g] * a + ps;
        acc[g][0] = acc[g][0] * a + o0;
        acc[g][1] = acc[g][1] * a + o1;
        acc[g][2] = acc[g][2] * a + o2;
        acc[g][3] = acc[g][3] * a + o3;
        m[g] = mn;
      }
    }
  }
  // the simdgroups' states into one
  if (lane == 0) {
    for (int g = 0; g < GM; ++g) {
      sm[sg][g] = m[g];
      sl[sg][g] = l[g];
    }
  }
  for (int g = 0; g < GM; ++g) {
    for (int j = 0; j < 4; ++j) { so[sg][g][lane * 4 + j] = acc[g][j]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) { return; }
  for (int g = 0; g < GM; ++g) {
    if (g >= G) { break; }
    float mx = -INFINITY;
    for (int s = 0; s < NSG; ++s) { mx = max(mx, sm[s][g]); }
    float L = 0.0f, oo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < NSG; ++s) {
      const float a = sm[s][g] == -INFINITY ? 0.0f : exp(sm[s][g] - mx);
      L += sl[s][g] * a;
      for (int j = 0; j < 4; ++j) { oo[j] += so[s][g][lane * 4 + j] * a; }
    }
    const int hh = kvh * G + g;
    if (ri.ns == 1) {
      const float t = float(sinks[(long)r * ld_sink + hh]);
      const float M = max(mx, t);
      const float a = mx == -INFINITY ? 0.0f : exp(mx - M);
      const float den = L * a + exp(t - M);
      for (int j = 0; j < 4; ++j) {
        o[((long)r * nh + hh) * D + lane * 4 + j] = T(oo[j] * a / den);
      }
    } else {
      device float* pp = part + (((long)r * nh + hh) * nsplit + sp) * (D + 2);
      if (lane == 0) {
        pp[0] = mx;
        pp[1] = L;
      }
      for (int j = 0; j < 4; ++j) { pp[2 + lane * 4 + j] = oo[j]; }
    }
  }
}

// The splits of ink_attn merged with the sink. Threadgroups {nh, rows},
// tg 32 (each lane 4 of the 128 dims).
kernel void ink_attn_merge(const device float* part [[buffer(0)]],
                           const device T* sinks [[buffer(1)]],
                           device T* o [[buffer(2)]],
                           constant int& nh [[buffer(3)]],
                           constant int& nsplit [[buffer(4)]],
                           constant int& ld_sink [[buffer(5)]],
                           const device InkRow* rinfo [[buffer(6)]],
                           uint2 tgp [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]])
{
  constexpr int D = 128;
  const int hh = (int)tgp.x, r = (int)tgp.y;
  const int ns = rinfo[r].ns;
  if (ns <= 1) { return; }   // ink_attn wrote it
  const device float* pp = part + ((long)r * nh + hh) * nsplit * (D + 2);
  float mx = float(sinks[(long)r * ld_sink + hh]);
  for (int s = 0; s < ns; ++s) { mx = max(mx, pp[s * (D + 2)]); }
  float L = exp(float(sinks[(long)r * ld_sink + hh]) - mx);
  float oo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < ns; ++s) {
    const device float* q = pp + s * (D + 2);
    if (q[0] == -INFINITY) { continue; }
    const float a = exp(q[0] - mx);
    L += q[1] * a;
    for (int j = 0; j < 4; ++j) { oo[j] += q[2 + lane * 4 + j] * a; }
  }
  for (int j = 0; j < 4; ++j) {
    o[((long)r * nh + hh) * D + lane * 4 + j] = T(oo[j] / L);
  }
}

// o *= sigmoid(gate), elementwise over [rows, n] (strides ldo / ldg).
kernel void ink_gate_mul(device T* o [[buffer(0)]],
                         const device T* gate [[buffer(1)]],
                         constant int& n [[buffer(2)]],
                         constant int& ldo [[buffer(3)]],
                         constant int& ldg [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= n) { return; }
  const float g = float(gate[(long)r * ldg + c]);
  const long i = (long)r * ldo + c;
  o[i] = T(float(o[i]) / (1.0f + exp(-g)));
}

// ---- the router ------------------------------------------------------------
// logits = x . Wr (f32 [E, H]); scores = sigmoid; the top k of scores + b
// (ties to the lower index), their scores normalised, times `scale`.
// idx / wt [rows, k]. One threadgroup (E threads) a row; E <= 256.
kernel void ink_router(const device float* logits [[buffer(0)]],
                       const device float* bias [[buffer(1)]],
                       device int* idx [[buffer(2)]],
                       device float* wt [[buffer(3)]],
                       constant int& E [[buffer(4)]],
                       constant int& k [[buffer(5)]],
                       constant float& scale [[buffer(6)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint nthr [[threads_per_threadgroup]])
{
  threadgroup float sel[256], sc[256], topv[16];
  for (int e = (int)tid; e < E; e += (int)nthr) {
    const float p = 1.0f / (1.0f + exp(-logits[(long)row * E + e]));
    sc[e] = p;
    sel[e] = p + bias[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = (int)tid; e < E; e += (int)nthr) {
    const float me = sel[e];
    int rank = 0;
    for (int j = 0; j < E; ++j) {
      rank += (sel[j] > me || (sel[j] == me && j < e)) ? 1 : 0;
    }
    if (rank < k) {
      idx[(long)row * k + rank] = e;
      topv[rank] = sc[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)tid < k) {
    float s = 0.0f;
    for (int i = 0; i < k; ++i) { s += topv[i]; }
    wt[(long)row * k + tid] = topv[tid] / (s + 1e-20f) * scale;
  }
}

// ink_router for a few rows (rows <= 8) in ONE threadgroup, a slice of 128
// threads a row, which also writes the rows' pairs sorted by expert for
// the expert gathers' _ord forms: the experts in first-pick order, an
// expert's pairs in theirs (a verify's rows pick some experts in common,
// and the gathers take porder[i] as threadgroup column i, the fastest-
// varying, so an expert's pairs run together and the later ones read its
// weights from the cache). The same picks and weights as ink_router's.
// grid {128 rows}, tg {128 rows}.
kernel void ink_router_order(const device float* logits [[buffer(0)]],
                             const device float* bias [[buffer(1)]],
                             device int* idx [[buffer(2)]],
                             device float* wt [[buffer(3)]],
                             constant int& E [[buffer(4)]],
                             constant int& k [[buffer(5)]],
                             constant float& scale [[buffer(6)]],
                             device int* porder [[buffer(7)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint nthr [[threads_per_threadgroup]])
{
  threadgroup float sel[8][256], sc[8][256], topv[8][16];
  threadgroup int tidx[128], lof[128];
  const int row = (int)tid / 128, t = (int)tid % 128;
  const int rows = (int)nthr / 128, np = rows * k;
  for (int e = t; e < E; e += 128) {
    const float p = 1.0f / (1.0f + exp(-logits[(long)row * E + e]));
    sc[row][e] = p;
    sel[row][e] = p + bias[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = t; e < E; e += 128) {
    const float me = sel[row][e];
    int rank = 0;
    for (int j = 0; j < E; ++j) {
      rank += (sel[row][j] > me || (sel[row][j] == me && j < e)) ? 1 : 0;
    }
    if (rank < k) {
      idx[(long)row * k + rank] = e;
      tidx[row * k + rank] = e;
      topv[row][rank] = sc[row][e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < k) {
    float s = 0.0f;
    for (int i = 0; i < k; ++i) { s += topv[row][i]; }
    wt[(long)row * k + t] = topv[row][t] / (s + 1e-20f) * scale;
  }
  // the first pair of each pair's expert
  const int p = (int)tid;
  int lp = p;
  if (p < np) {
    for (int q = 0; q < p; ++q) {
      if (tidx[q] == tidx[p]) {
        lp = q;
        break;
      }
    }
    lof[p] = lp;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (p < np) {
    int pos = 0;
    for (int q = 0; q < np; ++q) {
      pos += (lof[q] < lp || (lof[q] == lp && q < p)) ? 1 : 0;
    }
    porder[pos] = p;
  }
}

// ---- the routed experts ----------------------------------------------------
// SITU(g, u) = gc tanh(g / gc) sigmoid(g) * uc tanh(u / uc) (ggml's
// LLM_FFN_SITU); a stack's per-expert scale (an NVFP4 stack's `.scale`)
// multiplies each expert's product.
inline float ink_situ(float g, float u, float gc, float uc)
{
  return gc * precise::tanh(g / gc) * (1.0f / (1.0f + exp(-g))) *
         (uc * precise::tanh(u / uc));
}

// A decode's or a verify's pairs: act[p, f] = SITU(gate_f . x, up_f . x)
// of pair p = row * k + j's expert. gate rows [0, I) and up rows [I, 2I)
// of the expert's gate|up slab (cw bytes apart). A row's 32-value
// sub-blocks are split over a lane SET of LPR lanes (32 / LPR sets a
// simdgroup), each set R features, each lane's sub-block held in
// registers for every row it meets (the host's pick: a set of 8 or 16
// where it divides the row's sub-blocks, else 32). grid {32,
// ceil(I / (4 F)) * 4, pairs} with F = (32 / LPR) R, tg {32, 4, 1}; ORD:
// grid {32 pairs, .., 1}, threadgroup column i pair porder[i]
// (ink_router_order). A pair's sums depend on LPR alone.

inline void ink_x32(const device T* x, thread float* xv)
{
  const device vec<T, 4>* xp = (const device vec<T, 4>*)x;
  for (int q = 0; q < 8; ++q) {
    const float4 y = float4(xp[q]);
    xv[4 * q] = y.x;
    xv[4 * q + 1] = y.y;
    xv[4 * q + 2] = y.z;
    xv[4 * q + 3] = y.w;
  }
}

inline float ink_dot32r(thread const float* w, thread const float* x)
{
  float s = 0.0f;
  for (int j = 0; j < 32; ++j) { s += w[j] * x[j]; }
  return s;
}

// The sum of v over a lane set of LPR lanes (every set's lanes adjacent).
template <int LPR>
inline float ink_set_sum(float v)
{
  if (LPR == 32) { return simd_sum(v); }
  for (ushort o = LPR / 2; o > 0; o /= 2) { v += simd_shuffle_xor(v, o); }
  return v;
}

template <int LPR, int R, bool ORD>
kernel void ink_gather_situ_(const device uchar* wgu [[buffer(0)]],
                             const device ulong* tab [[buffer(1)]],
                             const device T* x [[buffer(2)]],
                             device T* act [[buffer(3)]],
                             const device int* eid [[buffer(4)]],
                             const device float* escale [[buffer(5)]],
                             constant int& H [[buffer(6)]],
                             constant int& I [[buffer(7)]],
                             constant int& topk [[buffer(8)]],
                             constant uint& t [[buffer(9)]],
                             constant long& cw [[buffer(10)]],
                             constant int& has_scale [[buffer(11)]],
                             constant float& gc [[buffer(12)]],
                             constant float& uc [[buffer(13)]],
                             constant int& ldx [[buffer(14)]],
                             const device int* porder [[buffer(15)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]])
{
  constexpr int NS = 32 / LPR;
  const uint tt = ink_type(t);
  const int p = ORD ? porder[tg.x] : (int)tg.z;
  const long e = eid[p];
  const int set = (int)lane / LPR, sl = (int)lane % LPR;
  const int f0 = (((int)tg.y * 4 + (int)sg) * NS + set) * R;
  const long rb = ink_row_bytes(tt, H);
  const device T* xr = x + (long)(p / topk) * ldx;
  const device uchar* slab = wgu + e * cw;
  float g[R], u[R];
  for (int r = 0; r < R; ++r) {
    g[r] = 0.0f;
    u[r] = 0.0f;
  }
  for (int sb = sl; sb < H / 32; sb += LPR) {
    float xv[32];
    ink_x32(xr + sb * 32, xv);
    for (int r = 0; r < R; ++r) {
      const int f = min(f0 + r, I - 1);
      float w[32];
      ink_w32(tt, slab + (long)f * rb, sb, tab, w);
      g[r] += ink_dot32r(w, xv);
      ink_w32(tt, slab + (long)(I + f) * rb, sb, tab, w);
      u[r] += ink_dot32r(w, xv);
    }
  }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  for (int r = 0; r < R; ++r) {
    const float gg = ink_set_sum<LPR>(g[r]) * s;
    const float uu = ink_set_sum<LPR>(u[r]) * s;
    const int f = f0 + r;
    if (sl == 0 && f < I) {
      act[(long)p * I + f] = T(ink_situ(gg, uu, gc, uc));
    }
  }
}

// part[p, o] = (down_o . act[p]) * scale, f32; lane sets as above. grid
// {32, ceil(H / (4 F)) * 4, pairs}, tg {32, 4, 1}; ORD as above.
template <int LPR, int R, bool ORD>
kernel void ink_gather_down_(const device uchar* wd [[buffer(0)]],
                             const device ulong* tab [[buffer(1)]],
                             const device T* act [[buffer(2)]],
                             device float* part [[buffer(3)]],
                             const device int* eid [[buffer(4)]],
                             const device float* escale [[buffer(5)]],
                             constant int& I [[buffer(6)]],
                             constant int& H [[buffer(7)]],
                             constant uint& t [[buffer(8)]],
                             constant long& cw [[buffer(9)]],
                             constant int& has_scale [[buffer(10)]],
                             const device int* porder [[buffer(11)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]])
{
  constexpr int NS = 32 / LPR;
  const uint tt = ink_type(t);
  const int p = ORD ? porder[tg.x] : (int)tg.z;
  const long e = eid[p];
  const int set = (int)lane / LPR, sl = (int)lane % LPR;
  const int o0 = (((int)tg.y * 4 + (int)sg) * NS + set) * R;
  const long rb = ink_row_bytes(tt, I);
  const device T* ar = act + (long)p * I;
  float a[R];
  for (int r = 0; r < R; ++r) { a[r] = 0.0f; }
  for (int sb = sl; sb < I / 32; sb += LPR) {
    float xv[32];
    ink_x32(ar + sb * 32, xv);
    for (int r = 0; r < R; ++r) {
      const int oo = min(o0 + r, H - 1);
      float w[32];
      ink_w32(tt, wd + e * cw + (long)oo * rb, sb, tab, w);
      a[r] += ink_dot32r(w, xv);
    }
  }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  for (int r = 0; r < R; ++r) {
    const float v = ink_set_sum<LPR>(a[r]) * s;
    const int oo = o0 + r;
    if (sl == 0 && oo < H) { part[(long)p * H + oo] = v; }
  }
}

#define INK_GATHER_(LPR, R, ORD, SUF)                                        \
  template [[host_name("ink_gather_situ" SUF)]] kernel void                 \
  ink_gather_situ_<LPR, R, ORD>(                                             \
      const device uchar*, const device ulong*, const device T*, device T*,  \
      const device int*, const device float*, constant int&, constant int&,  \
      constant int&, constant uint&, constant long&, constant int&,          \
      constant float&, constant float&, constant int&, const device int*,    \
      uint3, uint, uint);                                                    \
  template [[host_name("ink_gather_down" SUF)]] kernel void                 \
  ink_gather_down_<LPR, R, ORD>(                                             \
      const device uchar*, const device ulong*, const device T*,             \
      device float*, const device int*, const device float*, constant int&,  \
      constant int&, constant uint&, constant long&, constant int&,          \
      const device int*, uint3, uint, uint);
// 2 rows a set; 32 lanes a set the first form's
INK_GATHER_(32, 2, false, "")
INK_GATHER_(32, 2, true, "_ord")
INK_GATHER_(16, 2, false, "_l16")
INK_GATHER_(16, 2, true, "_l16_ord")
INK_GATHER_(8, 2, false, "_l8")
INK_GATHER_(8, 2, true, "_l8_ord")
INK_GATHER_(4, 2, false, "_l4")
INK_GATHER_(4, 2, true, "_l4_ord")

// ---- the routed experts, NVFP4 -------------------------------------------
// The kernels above widen every value through fp4_value and ue4m3 (about
// ten ALU operations a weight) and spread a row's 32-value sub-blocks over
// all 32 lanes, which a 2304-wide row (72) or an 1152-wide one (36) leaves
// a quarter or nearly half idle in the last round: they run at about half
// the memory's rate, bound by the arithmetic. These read an NVFP4 stack
// (ggml's 64-value blocks, 36 bytes: four UE4M3 scales, then four 16-value
// units of 8 code bytes, byte j holding values j and j + 8) a UNIT a lane
// in two word loads, and widen two codes at once: an E2M1 code's bits put
// where a half keeps its sign, exponent low bits and top mantissa bit are
// its value times 2^-14 (subnormal 0.5 included), a UE4M3 scale's seven
// bits on the half's exponent low bits and top mantissa bits its value
// times 2^-8; the products' 2^22 is folded into the row's sum. A row is
// split over LPR lanes (a lane SET), 32 / LPR sets a simdgroup, each set
// R rows (gate|up: R features, so 2R rows), so a row's units divide over
// its lanes evenly (the host picks LPR: 144 units over 16, 72 over 8).

constant constexpr uint kNvMag = 0x0E000E00u, kNvSign = 0x80008000u;

// Word w's eight values dotted with xa = x[0..4) (the low nibbles of its
// bytes) and xb = x[8..12) (the high nibbles), times 2^-14.
inline float ink_nv_dot8(const uint w, const float4 xa, const float4 xb)
{
  const half2 p0 = as_type<half2>(((w << 9) & kNvMag) | ((w << 12) & kNvSign));
  const half2 p1 = as_type<half2>(((w << 1) & kNvMag) | ((w << 4) & kNvSign));
  const half2 p2 = as_type<half2>(((w << 5) & kNvMag) | ((w << 8) & kNvSign));
  const half2 p3 = as_type<half2>(((w >> 3) & kNvMag) | (w & kNvSign));
  float s = float(p0.x) * xa.x;
  s = fma(float(p1.x), xa.y, s);
  s = fma(float(p0.y), xa.z, s);
  s = fma(float(p1.y), xa.w, s);
  s = fma(float(p2.x), xb.x, s);
  s = fma(float(p3.x), xb.y, s);
  s = fma(float(p2.y), xb.z, s);
  s = fma(float(p3.y), xb.w, s);
  return s;
}

// A UE4M3 scale byte as its value times 2^-8: its low seven bits (bit 7
// is not read, as ggml's ue4m3 does not), 0x7F (a NaN) as 0.
inline float ink_nv_scale(const uint sc)
{
  const float d = float(as_type<half>(ushort((sc & 0x7Fu) << 7)));
  return sc == 0x7Fu ? 0.0f : d;
}

// Unit u of a row (values 16 u ..): its scale times its dot with x16,
// times 2^-22.
struct InkNvX {
  float4 a0, b0, a1, b1;   // x[0..4), x[8..12), x[4..8), x[12..16)
};
inline InkNvX ink_nv_x(const device T* x)
{
  const device vec<T, 4>* xp = (const device vec<T, 4>*)x;
  InkNvX v;
  v.a0 = float4(xp[0]);
  v.a1 = float4(xp[1]);
  v.b0 = float4(xp[2]);
  v.b1 = float4(xp[3]);
  return v;
}
inline float ink_nv_unit(const device uchar* row, const int u,
                         thread const InkNvX& x)
{
  const device uchar* b = row + (long)(u >> 2) * 36;
  const int s = u & 3;
  const device uint* q = (const device uint*)(b + 4 + 8 * s);
  const uint w0 = q[0], w1 = q[1];
  const float d = ink_nv_scale(b[s]);
  return (ink_nv_dot8(w0, x.a0, x.b0) + ink_nv_dot8(w1, x.a1, x.b1)) * d;
}

// As ink_gather_situ: features [f0, f0 + R) of set `set`; grid {32,
// ceil(I / (4 F)) * 4, pairs} with F = (32 / LPR) R the features a
// simdgroup, tg {32, 4, 1}. ORD: grid {32 pairs, ceil(I / (4 F)) * 4, 1},
// threadgroup column i pair porder[i] (ink_router_order). A pair's sums
// depend on LPR alone (not R, ORD or the other pairs).
template <int LPR, int R, bool ORD>
kernel void ink_gather_situ_nv_(const device uchar* wgu [[buffer(0)]],
                                const device ulong* tab [[buffer(1)]],
                                const device T* x [[buffer(2)]],
                                device T* act [[buffer(3)]],
                                const device int* eid [[buffer(4)]],
                                const device float* escale [[buffer(5)]],
                                constant int& H [[buffer(6)]],
                                constant int& I [[buffer(7)]],
                                constant int& topk [[buffer(8)]],
                                constant uint& t [[buffer(9)]],
                                constant long& cw [[buffer(10)]],
                                constant int& has_scale [[buffer(11)]],
                                constant float& gc [[buffer(12)]],
                                constant float& uc [[buffer(13)]],
                                constant int& ldx [[buffer(14)]],
                                const device int* porder [[buffer(15)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]])
{
  constexpr int NS = 32 / LPR;
  const int p = ORD ? porder[tg.x] : (int)tg.z;
  const long e = eid[p];
  const int set = (int)lane / LPR, sl = (int)lane % LPR;
  const int f0 = (((int)tg.y * 4 + (int)sg) * NS + set) * R;
  const long rb = (long)(H / 64) * 36;
  const device T* xr = x + (long)(p / topk) * ldx;
  const device uchar* slab = wgu + e * cw;
  float g[R], u[R];
  const device uchar* gr[R];
  const device uchar* ur[R];
  for (int r = 0; r < R; ++r) {
    g[r] = 0.0f;
    u[r] = 0.0f;
    const int f = min(f0 + r, I - 1);
    gr[r] = slab + (long)f * rb;
    ur[r] = slab + (long)(I + f) * rb;
  }
  const int nu = H / 16;
  for (int k = sl; k < nu; k += LPR) {
    const InkNvX xv = ink_nv_x(xr + k * 16);
    for (int r = 0; r < R; ++r) {
      g[r] += ink_nv_unit(gr[r], k, xv);
      u[r] += ink_nv_unit(ur[r], k, xv);
    }
  }
  const float s = (has_scale != 0 ? escale[e] : 1.0f) * 0x1p22f;
  for (int r = 0; r < R; ++r) {
    const float gg = ink_set_sum<LPR>(g[r]) * s;
    const float uu = ink_set_sum<LPR>(u[r]) * s;
    const int f = f0 + r;
    if (sl == 0 && f < I) {
      act[(long)p * I + f] = T(ink_situ(gg, uu, gc, uc));
    }
  }
}

// As ink_gather_down: outputs [o0, o0 + R) of set `set`; grid {32,
// ceil(H / (4 F)) * 4, pairs}, F = (32 / LPR) R, tg {32, 4, 1}; ORD as
// above.
template <int LPR, int R, bool ORD>
kernel void ink_gather_down_nv_(const device uchar* wd [[buffer(0)]],
                                const device ulong* tab [[buffer(1)]],
                                const device T* act [[buffer(2)]],
                                device float* part [[buffer(3)]],
                                const device int* eid [[buffer(4)]],
                                const device float* escale [[buffer(5)]],
                                constant int& I [[buffer(6)]],
                                constant int& H [[buffer(7)]],
                                constant uint& t [[buffer(8)]],
                                constant long& cw [[buffer(9)]],
                                constant int& has_scale [[buffer(10)]],
                                const device int* porder [[buffer(11)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]])
{
  constexpr int NS = 32 / LPR;
  const int p = ORD ? porder[tg.x] : (int)tg.z;
  const long e = eid[p];
  const int set = (int)lane / LPR, sl = (int)lane % LPR;
  const int o0 = (((int)tg.y * 4 + (int)sg) * NS + set) * R;
  const long rb = (long)(I / 64) * 36;
  const device T* ar = act + (long)p * I;
  float a[R];
  const device uchar* wr[R];
  for (int r = 0; r < R; ++r) {
    a[r] = 0.0f;
    wr[r] = wd + e * cw + (long)min(o0 + r, H - 1) * rb;
  }
  const int nu = I / 16;
  for (int k = sl; k < nu; k += LPR) {
    const InkNvX xv = ink_nv_x(ar + k * 16);
    for (int r = 0; r < R; ++r) { a[r] += ink_nv_unit(wr[r], k, xv); }
  }
  const float s = (has_scale != 0 ? escale[e] : 1.0f) * 0x1p22f;
  for (int r = 0; r < R; ++r) {
    const float v = ink_set_sum<LPR>(a[r]) * s;
    const int oo = o0 + r;
    if (sl == 0 && oo < H) { part[(long)p * H + oo] = v; }
  }
}

#define INK_GATHER_NV_(LPR, R, ORD, SUF)                                     \
  template [[host_name("ink_gather_situ_nv_l" #LPR "_r" #R SUF)]] kernel    \
  void ink_gather_situ_nv_<LPR, R, ORD>(                                     \
      const device uchar*, const device ulong*, const device T*, device T*,  \
      const device int*, const device float*, constant int&, constant int&,  \
      constant int&, constant uint&, constant long&, constant int&,          \
      constant float&, constant float&, constant int&, const device int*,    \
      uint3, uint, uint);                                                    \
  template [[host_name("ink_gather_down_nv_l" #LPR "_r" #R SUF)]] kernel    \
  void ink_gather_down_nv_<LPR, R, ORD>(                                     \
      const device uchar*, const device ulong*, const device T*,             \
      device float*, const device int*, const device float*, constant int&,  \
      constant int&, constant uint&, constant long&, constant int&,          \
      const device int*, uint3, uint, uint);
#define INK_GATHER_NV(LPR, R)                                                \
  INK_GATHER_NV_(LPR, R, false, "")                                          \
  INK_GATHER_NV_(LPR, R, true, "_ord")
INK_GATHER_NV(8, 1)
INK_GATHER_NV(8, 2)
INK_GATHER_NV(16, 1)
INK_GATHER_NV(16, 2)
INK_GATHER_NV(32, 1)
INK_GATHER_NV(32, 2)

// out[r] = sum_j wt[r, j] part[r * k + j], f32 sums, T out. grid {H, rows}.
kernel void ink_combine(const device float* part [[buffer(0)]],
                        const device float* wt [[buffer(1)]],
                        device T* out [[buffer(2)]],
                        constant int& H [[buffer(3)]],
                        constant int& k [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]])
{
  const int h = (int)gid.x, r = (int)gid.y;
  if (h >= H) { return; }
  float s = 0.0f;
  for (int j = 0; j < k; ++j) {
    s += wt[(long)r * k + j] * part[((long)r * k + j) * H + h];
  }
  out[(long)r * H + h] = T(s);
}

// ---- a prefill's experts: the pairs sorted into 32-row tiles of one expert
// (moe_hist / moe_sort_setup / moe_scatter: t2e the tile's expert, -1 past
// the last; srow / sdst a row's input row and pair, -1 a pad), each tile's
// weights read once for its rows, on the steel BlockMMA (f32). As
// qwen_moe_native.metal's grouped GEMMs, with SITU and the stack's scale.

struct InkWLoader {
  const short bi, bj;
  threadgroup float* dst;
  const device uchar* row;
  const uint t;
  const device ulong* tab;
  int k_off;
  METAL_FUNC InkWLoader(const device uchar* slab, const int K, const uint t_,
                        const device ulong* tab_, const int y_col,
                        threadgroup float* dst_, ushort sg, ushort lane)
      : bi((short)((sg * 32 + lane) / 4)),
        bj((short)(8 * ((sg * 32 + lane) % 4))),
        dst(dst_ + bi * 36 + bj),
        row(slab + (long)(y_col + bi) * ink_row_bytes(t_, K)), t(t_),
        tab(tab_), k_off(0) {}
  METAL_FUNC void load() const {
    float v[8];
    ggml_native::w8(t, row, k_off / 32, bj / 8, tab, v);
    for (short j = 0; j < 8; ++j) { dst[j] = v[j]; }
  }
  METAL_FUNC void next() { k_off += 32; }
};

struct InkRowLoader {
  const short bi, bj;
  threadgroup float* dst;
  const device T* src;
  const int ld;
  int r;
  int k_off;
  METAL_FUNC InkRowLoader(const device T* src_, const int ld_,
                          const device int* srow, const int base,
                          threadgroup float* dst_, ushort sg, ushort lane)
      : bi((short)((sg * 32 + lane) / 4)),
        bj((short)(8 * ((sg * 32 + lane) % 4))),
        dst(dst_ + bi * 36 + bj), src(src_), ld(ld_), k_off(0) {
    r = srow != nullptr ? srow[base + bi] : base + bi;
  }
  METAL_FUNC void load() const {
    if (r < 0) {
      for (short j = 0; j < 8; ++j) { dst[j] = 0.0f; }
      return;
    }
    const device T* p = src + (long)r * ld + k_off + bj;
    for (short j = 0; j < 8; ++j) { dst[j] = (float)p[j]; }
  }
  METAL_FUNC void next() { k_off += 32; }
};

using ink_mma_t = mlx::steel::BlockMMA<float, float, 32, 32, 32, 2, 2, false,
                                       true, 36, 36, float>;

// gact[row, f] = SITU over the tile's expert. threadgroups {I / 32,
// tiles}, tg {32, 2, 2}.
kernel void ink_grouped_situ(const device uchar* wgu [[buffer(0)]],
                             const device ulong* tab [[buffer(1)]],
                             const device T* x [[buffer(2)]],
                             device T* gact [[buffer(3)]],
                             const device int* srow [[buffer(4)]],
                             const device int* t2e [[buffer(5)]],
                             const device float* escale [[buffer(6)]],
                             constant int& H [[buffer(7)]],
                             constant int& I [[buffer(8)]],
                             constant uint& t [[buffer(9)]],
                             constant long& cw [[buffer(10)]],
                             constant int& has_scale [[buffer(11)]],
                             constant float& gc [[buffer(12)]],
                             constant float& uc [[buffer(13)]],
                             constant int& ldx [[buffer(14)]],
                             uint3 tid [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]])
{
  const uint tt = ink_type(t);
  threadgroup float Xs[32 * 36], Gs[32 * 36], Us[32 * 36];
  const int e = t2e[tid.y];
  if (e < 0) { return; }
  const int y_row = (int)tid.y * 32, y_col = (int)tid.x * 32;
  const device uchar* slab = wgu + (long)e * cw;
  InkRowLoader lx(x, ldx, srow, y_row, Xs, sg, lane);
  InkWLoader lg(slab, H, tt, tab, y_col, Gs, sg, lane);
  InkWLoader lu(slab, H, tt, tab, I + y_col, Us, sg, lane);
  ink_mma_t mg(sg, lane), mu(sg, lane);
  for (int k = 0; k < H; k += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lx.load();
    lg.load();
    lu.load();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mg.mma(Xs, Gs);
    mu.mma(Xs, Us);
    lx.next();
    lg.next();
    lu.next();
  }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  for (short ti = 0; ti < 2; ++ti) {
    const int row = y_row + mg.sm + ti * 16;
    for (short tj = 0; tj < 2; ++tj) {
      const int col = y_col + mg.sn + tj * 16;
      const thread auto& fg = mg.Ctile.frag_at(ti, tj);
      const thread auto& fu = mu.Ctile.frag_at(ti, tj);
      for (short c = 0; c < 2; ++c) {
        gact[(long)row * I + col + c] =
            T(ink_situ(fg[c] * s, fu[c] * s, gc, uc));
      }
    }
  }
}

// part[sdst[row], o] = (down . gact[row]) * scale, f32. threadgroups
// {H / 32, tiles}, tg {32, 2, 2}.
kernel void ink_grouped_down(const device uchar* wd [[buffer(0)]],
                             const device ulong* tab [[buffer(1)]],
                             const device T* gact [[buffer(2)]],
                             device float* part [[buffer(3)]],
                             const device int* sdst [[buffer(4)]],
                             const device int* t2e [[buffer(5)]],
                             const device float* escale [[buffer(6)]],
                             constant int& I [[buffer(7)]],
                             constant int& H [[buffer(8)]],
                             constant uint& t [[buffer(9)]],
                             constant long& cw [[buffer(10)]],
                             constant int& has_scale [[buffer(11)]],
                             uint3 tid [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]])
{
  const uint tt = ink_type(t);
  threadgroup float Xs[32 * 36], Ws[32 * 36];
  const int e = t2e[tid.y];
  if (e < 0) { return; }
  const int y_row = (int)tid.y * 32, y_col = (int)tid.x * 32;
  InkRowLoader lx(gact, I, nullptr, y_row, Xs, sg, lane);
  InkWLoader lw(wd + (long)e * cw, I, tt, tab, y_col, Ws, sg, lane);
  ink_mma_t mm(sg, lane);
  for (int k = 0; k < I; k += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lx.load();
    lw.load();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm.mma(Xs, Ws);
    lx.next();
    lw.next();
  }
  const float s = has_scale != 0 ? escale[e] : 1.0f;
  for (short ti = 0; ti < 2; ++ti) {
    const int row = y_row + mm.sm + ti * 16;
    const int dr = sdst[row];
    if (dr < 0) { continue; }
    for (short tj = 0; tj < 2; ++tj) {
      const int col = y_col + mm.sn + tj * 16;
      const thread auto& f = mm.Ctile.frag_at(ti, tj);
      part[(long)dr * H + col] = f[0] * s;
      part[(long)dr * H + col + 1] = f[1] * s;
    }
  }
}

// ---- small helpers ---------------------------------------------------------
kernel void ink_copy_f32(const device float* src [[buffer(0)]],
                         device float* dst [[buffer(1)]],
                         constant int& n [[buffer(2)]],
                         uint i [[thread_position_in_grid]])
{
  if ((int)i < n) { dst[i] = src[i]; }
}

kernel void ink_fill_i32(device int* dst [[buffer(0)]],
                         constant int& v [[buffer(1)]],
                         constant int& n [[buffer(2)]],
                         uint i [[thread_position_in_grid]])
{
  if ((int)i < n) { dst[i] = v; }
}

// f32 [rows, n] (stride lds) to T (stride ldo).
kernel void ink_to_elt(const device float* src [[buffer(0)]],
                       device T* dst [[buffer(1)]],
                       constant int& n [[buffer(2)]],
                       constant int& lds [[buffer(3)]],
                       constant int& ldo [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= n) { return; }
  dst[(long)r * ldo + c] = T(src[(long)r * lds + c]);
}

// ============================================================================
// The vision tower (transformers' Inkling2VisionModel; llama.cpp's
// inkling2v mmproj). A ViT over 20-pixel patches with a class token in
// front, learned position embeddings resampled bilinearly from a 32 x 32
// table, axial 2-D RoPE on interleaved channel pairs, layer-scaled
// residuals; then the class token dropped and every 2 x 2 block of patches
// (adjacent rows: the patches run in merge order) projected to the LM by a
// GELU MLP. The residual stream is f32; the GEMMs' operands T.
// ============================================================================

// x[r] (f32 [n, C]) = row 0: cls + cls_pos; row r > 0: the patch
// embedding pe[r - 1] (T) + the position table's bilinear taps
// sum_j w[r - 1][j] pos[idx[r - 1][j]] (f32 [32 * 32, C]).
// grid {C, n}.
kernel void ink_vis_embed(const device T* pe [[buffer(0)]],
                          const device float* pos [[buffer(1)]],
                          const device int4* idx [[buffer(2)]],
                          const device float4* wt [[buffer(3)]],
                          const device float* cls [[buffer(4)]],
                          const device float* cls_pos [[buffer(5)]],
                          device float* x [[buffer(6)]],
                          constant int& C [[buffer(7)]],
                          uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C) { return; }
  if (r == 0) {
    x[c] = cls[c] + cls_pos[c];
    return;
  }
  const int p = r - 1;
  const int4 i = idx[p];
  const float4 w = wt[p];
  const float e = pos[(long)i.x * C + c] * w.x + pos[(long)i.y * C + c] * w.y +
                  pos[(long)i.z * C + c] * w.z + pos[(long)i.w * C + c] * w.w;
  x[(long)r * C + c] = float(pe[(long)p * C + c]) + e;
}

// LayerNorm of f32 rows: out (T, or f32 when to_f32) = (x - mean) /
// sqrt(var + eps) * w + b, w and b f32. Rows may be read and written in
// place. A threadgroup a row, 256 threads.
kernel void ink_vis_ln(const device float* x [[buffer(0)]],
                       const device float* w [[buffer(1)]],
                       const device float* b [[buffer(2)]],
                       device T* out [[buffer(3)]],
                       device float* outf [[buffer(4)]],
                       constant int& C [[buffer(5)]],
                       constant float& eps [[buffer(6)]],
                       constant int& to_f32 [[buffer(7)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint nthr [[threads_per_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float red[32];
  const device float* xr = x + (long)row * C;
  float s = 0.0f;
  for (int i = (int)tid; i < C; i += (int)nthr) { s += xr[i]; }
  s = simd_sum(s);
  if (lane == 0) { red[sg] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint k = 0; k < (nthr + 31) / 32; ++k) { tot += red[k]; }
  const float mean = tot / float(C);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = 0.0f;
  for (int i = (int)tid; i < C; i += (int)nthr) {
    const float d = xr[i] - mean;
    v += d * d;
  }
  v = simd_sum(v);
  if (lane == 0) { red[sg] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vt = 0.0f;
  for (uint k = 0; k < (nthr + 31) / 32; ++k) { vt += red[k]; }
  const float inv = rsqrt(vt / float(C) + eps);
  for (int i = (int)tid; i < C; i += (int)nthr) {
    const float y = (xr[i] - mean) * inv * w[i] + b[i];
    if (to_f32 != 0) {
      outf[(long)row * C + i] = y;
    } else {
      out[(long)row * C + i] = T(y);
    }
  }
}

// q / k / v out of the fused projection qkv [n, 3C] (T) with their
// biases, q and k turned by the axial RoPE, each head-major [H, n, D].
// RoPE on interleaved pairs: pair j of a head turns by the angle whose
// cos / sin are tab_c / tab_s [n, D / 2] (f32): (a, b) -> (a c - b s,
// b c + a s), in f32 with the bias, rounded once to T. grid {D / 2, n,
// 3H}.
kernel void ink_vis_heads(const device T* qkv [[buffer(0)]],
                          const device float* bq [[buffer(1)]],
                          const device float* bk [[buffer(2)]],
                          const device float* bv [[buffer(3)]],
                          const device float* tab_c [[buffer(4)]],
                          const device float* tab_s [[buffer(5)]],
                          device T* q [[buffer(6)]],
                          device T* k [[buffer(7)]],
                          device T* v [[buffer(8)]],
                          constant int& n [[buffer(9)]],
                          constant int& H [[buffer(10)]],
                          constant int& D [[buffer(11)]],
                          uint3 gid [[thread_position_in_grid]])
{
  const int j = (int)gid.x, r = (int)gid.y, hz = (int)gid.z;
  if (j >= D / 2 || r >= n) { return; }
  const int which = hz / H, h = hz % H;   // 0 q, 1 k, 2 v
  const int C = H * D;
  const int col = h * D + 2 * j;
  const device T* src = qkv + (long)r * 3 * C + which * C + col;
  const device float* bias = which == 0 ? bq : which == 1 ? bk : bv;
  const float a = float(src[0]) + bias[col];
  const float b = float(src[1]) + bias[col + 1];
  device T* dst = which == 0 ? q : which == 1 ? k : v;
  const long o = ((long)h * n + r) * D + 2 * j;
  if (which == 2) {
    dst[o] = T(a);
    dst[o + 1] = T(b);
    return;
  }
  const float c = tab_c[(long)r * (D / 2) + j];
  const float s = tab_s[(long)r * (D / 2) + j];
  dst[o] = T(a * c - b * s);
  dst[o + 1] = T(b * c + a * s);
}

// x (f32 [n, C]) += lam[c] * (y[r, c] + bias[c]), in f32. grid {C, n}.
kernel void ink_vis_residual(device float* x [[buffer(0)]],
                             const device T* y [[buffer(1)]],
                             const device float* bias [[buffer(2)]],
                             const device float* lam [[buffer(3)]],
                             constant int& C [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, r = (int)gid.y;
  if (c >= C) { return; }
  const long o = (long)r * C + c;
  x[o] += lam[c] * (float(y[o]) + bias[c]);
}

// erf to ~1e-7 (Numerical Recipes' erfc, a Chebyshev fit), for the exact
// GELU.
inline float ink_erf(const float x)
{
  const float z = fabs(x);
  const float t = 1.0f / (1.0f + 0.5f * z);
  const float r =
      t * exp(-z * z - 1.26551223f +
              t * (1.00002368f +
                   t * (0.37409196f +
                        t * (0.09678418f +
                             t * (-0.18628806f +
                                  t * (0.27886807f +
                                       t * (-1.13520398f +
                                            t * (1.48851587f +
                                                 t * (-0.82215223f +
                                                      t * 0.17087277f)))))))));
  const float e = 1.0f - r;
  return x >= 0.0f ? e : -e;
}

// y (T [n, F]) = gelu(y + bias), the exact GELU (bias optional: has_bias
// 0 reads none). grid {F, n}.
kernel void ink_vis_gelu(device T* y [[buffer(0)]],
                         const device float* bias [[buffer(1)]],
                         constant int& F [[buffer(2)]],
                         constant int& has_bias [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]])
{
  const int f = (int)gid.x, r = (int)gid.y;
  if (f >= F) { return; }
  const long o = (long)r * F + f;
  const float v = float(y[o]) + (has_bias != 0 ? bias[f] : 0.0f);
  y[o] = T(0.5f * v * (1.0f + ink_erf(v * 0.70710678118654752f)));
}

// ============================================================================
// The DSpark drafter (llama.cpp's dflash arch for Inkling 2: src/models/
// dflash.cpp + dspark.cpp, read as data). The target's features -- the
// inputs of three visits and the final norm's output -- mixed per layer
// into the drafter's context K / V; a block [the last token, mask rows]
// through three layers (q / k norms, NeoX RoPE, attention over the context
// and the whole block, SwiGLU); the target's head; a Markov RNN's bias on
// each draft position in turn.
// ============================================================================

// out[r] = rms_norm(sum_k mix[k] x[k][r]) * norm, x f32 [K][rows][H] (the
// K planes `plane` floats apart; K 1 with mix null: x[0] alone). To T, or
// to f32 when to_f32. A threadgroup a row, 256 threads.
kernel void ink_dsp_mix(const device float* x [[buffer(0)]],
                        const device float* mix [[buffer(1)]],
                        const device float* norm [[buffer(2)]],
                        device T* out [[buffer(3)]],
                        device float* outf [[buffer(4)]],
                        constant int& K [[buffer(5)]],
                        constant int& H [[buffer(6)]],
                        constant long& plane [[buffer(7)]],
                        constant float& eps [[buffer(8)]],
                        constant int& to_f32 [[buffer(9)]],
                        constant int& has_mix [[buffer(10)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint nthr [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float buf[4096];
  threadgroup float red[32];
  float ss = 0.0f;
  for (int i = (int)tid; i < H; i += (int)nthr) {
    float v = 0.0f;
    for (int k = 0; k < K; ++k) {
      const float w = has_mix != 0 ? mix[k] : 1.0f;
      v += w * x[(long)k * plane + (long)row * H + i];
    }
    buf[i] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) { red[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint k = 0; k < (nthr + 31) / 32; ++k) { tot += red[k]; }
  const float inv = rsqrt(tot / float(H) + eps);
  for (int i = (int)tid; i < H; i += (int)nthr) {
    const float y = buf[i] * inv * norm[i];
    if (to_f32 != 0) {
      outf[(long)row * H + i] = y;
    } else {
      out[(long)row * H + i] = T(y);
    }
  }
}

// Heads of x (T rows of ld, `heads` x D from column col0): RMS-normed
// times `norm` when has_norm, turned by NeoX RoPE at position pos0 + r
// when has_rope (pairs (i, i + D/2), angle pos theta^(-2i/D)), written to
// out at row ring > 0 ? (pos0 + r) % ring : obase + r, heads x D a row.
// A simdgroup a (row, head), each lane 4 dims. grid {32, heads, rows}.
kernel void ink_dsp_heads(const device T* x [[buffer(0)]],
                          const device float* norm [[buffer(1)]],
                          device T* out [[buffer(2)]],
                          constant int& ld [[buffer(3)]],
                          constant int& col0 [[buffer(4)]],
                          constant int& heads [[buffer(5)]],
                          constant int& pos0 [[buffer(6)]],
                          constant int& obase [[buffer(7)]],
                          constant int& ring [[buffer(8)]],
                          constant float& theta [[buffer(9)]],
                          constant float& eps [[buffer(10)]],
                          constant int& has_norm [[buffer(11)]],
                          constant int& has_rope [[buffer(12)]],
                          uint3 gid [[thread_position_in_grid]])
{
  constexpr int D = 128;
  const int lane = (int)gid.x, h = (int)gid.y, r = (int)gid.z;
  const device T* src = x + (long)r * ld + col0 + h * D;
  // lane l holds dims l, l + 32, l + 64, l + 96: the NeoX pairs (l, l+64)
  // and (l + 32, l + 96) in one lane
  float v[4];
  for (int j = 0; j < 4; ++j) { v[j] = float(src[lane + 32 * j]); }
  if (has_norm != 0) {
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(D) + eps);
    for (int j = 0; j < 4; ++j) { v[j] = v[j] * inv * norm[lane + 32 * j]; }
  }
  const int pos = pos0 + r;
  if (has_rope != 0) {
    for (int j = 0; j < 2; ++j) {
      const int i = lane + 32 * j;           // the pair (i, i + 64)
      const float f = pow(theta, -2.0f * float(i) / float(D));
      const float a = float(pos) * f;
      const float c = cos(a), s = sin(a);
      const float x0 = v[j], x1 = v[j + 2];
      v[j] = x0 * c - x1 * s;
      v[j + 2] = x1 * c + x0 * s;
    }
  }
  const int orow = ring > 0 ? pos % ring : obase + r;
  device T* dst = out + ((long)orow * heads + h) * D;
  for (int j = 0; j < 4; ++j) { dst[lane + 32 * j] = T(v[j]); }
}

// The drafter's attention: each of the block's rows (q [rows, nh, D])
// over the context's keys [lo, P) (slot pos, or pos % ring) then the
// block's own rows (bk / bv [rows, nkv, D]), no mask among them. A
// threadgroup (4 simdgroups, lanes 4 dims each) takes `split` keys of that
// list; partials (m, l, o) for ink_dsp_merge. grid {nkv, rows, splits},
// tg 128; G = nh / nkv <= 4.
kernel void ink_dsp_attn(const device T* q [[buffer(0)]],
                         const device T* ck [[buffer(1)]],
                         const device T* cv [[buffer(2)]],
                         const device T* bk [[buffer(3)]],
                         const device T* bv [[buffer(4)]],
                         device float* part [[buffer(5)]],
                         constant int& nh [[buffer(6)]],
                         constant int& nkv [[buffer(7)]],
                         constant int& lo [[buffer(8)]],
                         constant int& P [[buffer(9)]],
                         constant int& ring [[buffer(10)]],
                         constant int& nb [[buffer(11)]],
                         constant int& split [[buffer(12)]],
                         constant int& nsplit [[buffer(13)]],
                         uint3 tgp [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
  constexpr int D = 128, NSG = 4, GM = 4;
  threadgroup float sm[NSG][GM], sl[NSG][GM];
  threadgroup float so[NSG][GM][D];
  const int kvh = (int)tgp.x, r = (int)tgp.y, sp = (int)tgp.z;
  const int G = nh / nkv;
  const float scale = rsqrt((float)D);
  float qv[GM][4];
  for (int g = 0; g < GM; ++g) {
    for (int j = 0; j < 4; ++j) {
      qv[g][j] = g < G
          ? float(q[((long)r * nh + kvh * G + g) * D + lane * 4 + j])
          : 0.0f;
    }
  }
  float m[GM], l[GM], acc[GM][4];
  for (int g = 0; g < GM; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
    for (int j = 0; j < 4; ++j) { acc[g][j] = 0.0f; }
  }
  const int nctx = P - lo;
  const int total = nctx + nb;
  const int kb = sp * split;
  const int ke = min(total, kb + split);
  for (int k = kb + (int)sg; k < ke; k += NSG) {
    long base;
    const device T* kp;
    const device T* vp;
    if (k < nctx) {
      const int pos = lo + k;
      const int slot = ring > 0 ? pos % ring : pos;
      base = ((long)slot * nkv + kvh) * D + lane * 4;
      kp = ck;
      vp = cv;
    } else {
      base = ((long)(k - nctx) * nkv + kvh) * D + lane * 4;
      kp = bk;
      vp = bv;
    }
    const float4 kk = float4(*(const device vec<T, 4>*)(kp + base));
    const float4 vv = float4(*(const device vec<T, 4>*)(vp + base));
    for (int g = 0; g < GM; ++g) {
      if (g >= G) { break; }
      const float s = simd_sum(dot(float4(qv[g][0], qv[g][1], qv[g][2],
                                          qv[g][3]), kk)) * scale;
      const float mn = max(m[g], s);
      const float a = exp(m[g] - mn), p = exp(s - mn);
      l[g] = l[g] * a + p;
      for (int j = 0; j < 4; ++j) { acc[g][j] = acc[g][j] * a + p * vv[j]; }
      m[g] = mn;
    }
  }
  if (lane == 0) {
    for (int g = 0; g < GM; ++g) {
      sm[sg][g] = m[g];
      sl[sg][g] = l[g];
    }
  }
  for (int g = 0; g < GM; ++g) {
    for (int j = 0; j < 4; ++j) { so[sg][g][lane * 4 + j] = acc[g][j]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) { return; }
  for (int g = 0; g < GM; ++g) {
    if (g >= G) { break; }
    float mx = -INFINITY;
    for (int s = 0; s < NSG; ++s) { mx = max(mx, sm[s][g]); }
    float L = 0.0f, oo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < NSG; ++s) {
      const float a = sm[s][g] == -INFINITY ? 0.0f : exp(sm[s][g] - mx);
      L += sl[s][g] * a;
      for (int j = 0; j < 4; ++j) { oo[j] += so[s][g][lane * 4 + j] * a; }
    }
    const int hh = kvh * G + g;
    device float* pp = part + (((long)r * nh + hh) * nsplit + sp) * (D + 2);
    if (lane == 0) {
      pp[0] = mx;
      pp[1] = L;
    }
    for (int j = 0; j < 4; ++j) { pp[2 + lane * 4 + j] = oo[j]; }
  }
}

// The splits of ink_dsp_attn merged (no sink). grid {nh, rows}, tg 32.
kernel void ink_dsp_merge(const device float* part [[buffer(0)]],
                          device T* o [[buffer(1)]],
                          constant int& nh [[buffer(2)]],
                          constant int& nsplit [[buffer(3)]],
                          uint2 tgp [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]])
{
  constexpr int D = 128;
  const int hh = (int)tgp.x, r = (int)tgp.y;
  const device float* pp = part + ((long)r * nh + hh) * nsplit * (D + 2);
  float mx = -INFINITY;
  for (int s = 0; s < nsplit; ++s) { mx = max(mx, pp[s * (D + 2)]); }
  float L = 0.0f, oo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < nsplit; ++s) {
    const device float* p = pp + s * (D + 2);
    if (p[0] == -INFINITY) { continue; }
    const float a = exp(p[0] - mx);
    L += p[1] * a;
    for (int j = 0; j < 4; ++j) { oo[j] += p[2 + lane * 4 + j] * a; }
  }
  for (int j = 0; j < 4; ++j) {
    o[((long)r * nh + hh) * D + lane * 4 + j] = T(oo[j] / L);
  }
}

// x (f32) += y (T), elementwise over n. grid {n}.
kernel void ink_dsp_add(device float* x [[buffer(0)]],
                        const device T* y [[buffer(1)]],
                        constant int& n [[buffer(2)]],
                        uint i [[thread_position_in_grid]])
{
  if ((int)i < n) { x[i] += float(y[i]); }
}

// out (T) = silu(g) * u, elementwise over n. grid {n}.
kernel void ink_dsp_swiglu(const device T* g [[buffer(0)]],
                           const device T* u [[buffer(1)]],
                           device T* out [[buffer(2)]],
                           constant int& n [[buffer(3)]],
                           uint i [[thread_position_in_grid]])
{
  if ((int)i >= n) { return; }
  const float a = float(g[i]);
  out[i] = T(a / (1.0f + exp(-a)) * float(u[i]));
}

// The Markov RNN's input for draft row i: [state (R, f32), markov_w1's
// row of the previous token (BF16), the drafter's hidden row (T), f_rnn
// (f32)] as T. grid {R + R + 2H}.
kernel void ink_dsp_joint(const device float* state [[buffer(0)]],
                          const device bfloat* w1 [[buffer(1)]],
                          const device int* prev [[buffer(2)]],
                          const device T* hid [[buffer(3)]],
                          const device float* frnn [[buffer(4)]],
                          device T* joint [[buffer(5)]],
                          constant int& R [[buffer(6)]],
                          constant int& H [[buffer(7)]],
                          uint i [[thread_position_in_grid]])
{
  const int k = (int)i;
  if (k >= 2 * R + 2 * H) { return; }
  float v;
  if (k < R) {
    v = state[k];
  } else if (k < 2 * R) {
    v = float(w1[(long)prev[0] * R + (k - R)]);
  } else if (k < 2 * R + H) {
    v = float(hid[k - 2 * R]);
  } else {
    v = frnn[k - 2 * R - H];
  }
  joint[k] = T(v);
}

// The RNN's step: jo (f32 [3R], the joint projection) + b -> gate =
// sigmoid, cand = tanh, state = cand + gate (state - cand), markov =
// tanh (T, the bias projection's input). grid {R}.
kernel void ink_dsp_gru(const device float* jo [[buffer(0)]],
                        const device float* b [[buffer(1)]],
                        device float* state [[buffer(2)]],
                        device T* markov [[buffer(3)]],
                        constant int& R [[buffer(4)]],
                        uint i [[thread_position_in_grid]])
{
  const int k = (int)i;
  if (k >= R) { return; }
  const float g = 1.0f / (1.0f + exp(-(jo[k] + b[k])));
  const float c = tanh(jo[R + k] + b[R + k]);
  state[k] = c + g * (state[k] - c);
  markov[k] = T(tanh(jo[2 * R + k] + b[2 * R + k]));
}

// col = softcap(base + bias + b2, cap) into cols; its argmax (the first
// of a tie) into prev[0] and drafts[slot]. One threadgroup of 1024.
kernel void ink_dsp_pick(const device float* base [[buffer(0)]],
                         const device float* bias [[buffer(1)]],
                         const device float* b2 [[buffer(2)]],
                         device float* cols [[buffer(3)]],
                         device int* prev [[buffer(4)]],
                         device int* drafts [[buffer(5)]],
                         constant int& V [[buffer(6)]],
                         constant float& cap [[buffer(7)]],
                         constant int& slot [[buffer(8)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint nthr [[threads_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float bv[32];
  threadgroup int bi[32];
  float best = -INFINITY;
  int arg = 0x7fffffff;
  for (int i = (int)tid; i < V; i += (int)nthr) {
    const float c = tanh((base[i] + bias[i] + b2[i]) / cap) * cap;
    cols[i] = c;
    if (c > best || (c == best && i < arg)) {
      best = c;
      arg = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ob = simd_shuffle_down(best, (ushort)off);
    const int oi = simd_shuffle_down(arg, (ushort)off);
    if (ob > best || (ob == best && oi < arg)) {
      best = ob;
      arg = oi;
    }
  }
  if (lane == 0) {
    bv[sg] = best;
    bi[sg] = arg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = -INFINITY;
    int a = 0x7fffffff;
    for (uint k = 0; k < (nthr + 31) / 32; ++k) {
      if (bv[k] > b || (bv[k] == b && bi[k] < a)) {
        b = bv[k];
        a = bi[k];
      }
    }
    prev[0] = a;
    drafts[slot] = a;
  }
}

// The conv state after each row of a few-row segment, into a ring (one
// state a row) -- the verify's: the context's state unchanged until the
// rows kept are known. State as ink_conv_state; ring [rows][K-1][conv_dim]
// at the visit's offset. grid {C, rows}.
kernel void ink_conv_state_ring(const device T* x [[buffer(0)]],
                                const device half* state [[buffer(1)]],
                                device half* ring [[buffer(2)]],
                                constant int& C [[buffer(3)]],
                                constant int& ldx [[buffer(4)]],
                                constant int& conv_dim [[buffer(5)]],
                                constant int& coff [[buffer(6)]],
                                constant int& row0 [[buffer(7)]],
                                constant long& rstride [[buffer(8)]],
                                uint2 gid [[thread_position_in_grid]])
{
  constexpr int K = 4;
  const int c = (int)gid.x, e = (int)gid.y + 1;   // rows [0, e) taken
  if (c >= C) { return; }
  device half* dst = ring + (long)(e - 1) * rstride;
  for (int s = 0; s < K - 1; ++s) {
    const int rel = e - (K - 1) + s;
    const float v = rel >= 0
        ? float(x[(long)(row0 + rel) * ldx + c])
        : float(state[(long)(K - 1 + rel) * conv_dim + coff + c]);
    dst[(long)s * conv_dim + coff + c] = half(v);
  }
}

// dst[i] = src[i], 32-bit words. grid {n}.
kernel void ink_copy_words(const device uint* src [[buffer(0)]],
                           device uint* dst [[buffer(1)]],
                           constant uint& n [[buffer(2)]],
                           uint i [[thread_position_in_grid]])
{
  if (i < n) { dst[i] = src[i]; }
}
