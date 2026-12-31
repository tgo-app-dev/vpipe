// qwen3_5_gated_delta.metal -- Qwen3.5 gated-DeltaNet (linear-attention)
// recurrent step on the metal-compute framework. Faithful port of the
// MLX fast::metal_kernel "qwen3_5_gated_delta_step" in
// generative-models/qwen3/qwen3-5-model-exec.cc (itself a port of mlx-lm's
// gated_delta.py _make_gated_delta_kernel, vectorized=False).
//
// One threadgroup of 32 (Dk lanes) x 4 (Dv lanes) processes one
// (batch, hv-head) pair. Each simdgroup lane holds Dk/32 fp32 state
// elements; the delta-rule recurrence runs in registers and writes the
// state back to global memory at the end. simd_sum reduces the per-lane
// partials across the 32 Dk lanes of a simdgroup.
//
// Dims are fixed to the Qwen3.5 GDN config, which is identical for the
// 4B and 9B checkpoints: Hk=16, Hv=32, Dk=Dv=128 (so Dk/32 = 4 state
// elems per lane). The GQA pattern feeds Hv/Hk = 2 v-heads per k-head.
//
// Buffers (q/k/v half, g/beta/state float; mlx-lm layout, not 4D KV):
//   0: q         [B, T, Hk, Dk]  half
//   1: k         [B, T, Hk, Dk]  half
//   2: v         [B, T, Hv, Dv]  half
//   3: g         [B, T, Hv]      float   (per-step, per-v-head decay)
//   4: beta      [B, T, Hv]      float
//   5: state_in  [B, Hv, Dv, Dk] float
//   6: y         [B, T, Hv, Dv]  half    (out)
//   7: state_out [B, Hv, Dv, Dk] float   (out)
//   8: T         int (constant)
// Dispatch: grid {32, Dv, B*Hv}, threadgroup {32, 4, 1}.

#include <metal_stdlib>
using namespace metal;

// Element (storage) type: half by default; -DVPIPE_ELT=bfloat for the
// bf16 variant metallib. Math stays f32.
#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif

// GDN head COUNTS (Hk, Hv) are passed as runtime constants -- they vary
// across the Qwen3.5 family (2B: 16/16, 4B: 16/32, ...). The per-HEAD
// dims (key/value head_dim) are a stable 128 throughout the family, so
// GDN_DK/GDN_DV/GDN_NPT stay compile-time (GDN_NPT also sizes the
// register state array, which must be a compile-time bound).
#define GDN_DK 128
#define GDN_DV 128
#define GDN_NPT (GDN_DK / 32)   // state elements per simdgroup lane (4)

kernel void qwen3_5_gated_delta_step_f16(
    const device VPIPE_ELT*  q         [[buffer(0)]],
    const device VPIPE_ELT*  k         [[buffer(1)]],
    const device VPIPE_ELT*  v         [[buffer(2)]],
    const device float* g         [[buffer(3)]],
    const device float* beta      [[buffer(4)]],
    const device float* state_in  [[buffer(5)]],
    device VPIPE_ELT*        y         [[buffer(6)]],
    device float*       state_out [[buffer(7)]],
    constant int&       T         [[buffer(8)]],
    constant int&       Hk        [[buffer(9)]],
    constant int&       Hv        [[buffer(10)]],
    uint3 tpig  [[thread_position_in_grid]],
    uint3 tpit  [[thread_position_in_threadgroup]],
    uint  silid [[thread_index_in_simdgroup]])
{
  const uint Hku = (uint)(Hk < 0 ? -Hk : Hk), Hvu = (uint)Hv;
  const uint n = tpig.z;                       // b * Hv + hv
  const uint b_idx = n / Hvu;
  const uint hv_idx = n % Hvu;
  const uint hk_idx =
      (Hk < 0) ? (hv_idx % Hku) : (hv_idx / (Hvu / Hku));

  const uint Tu = (uint)T;
  const device VPIPE_ELT* q_ = q + (b_idx * Tu * Hku + hk_idx) * GDN_DK;
  const device VPIPE_ELT* k_ = k + (b_idx * Tu * Hku + hk_idx) * GDN_DK;
  const device VPIPE_ELT* v_ = v + (b_idx * Tu * Hvu + hv_idx) * GDN_DV;
  device VPIPE_ELT* y_ = y + (b_idx * Tu * Hvu + hv_idx) * GDN_DV;

  const uint dk_idx = tpit.x;                   // 0..31  (lane within simdgroup)
  const uint dv_idx = tpig.y;                   // 0..Dv-1

  const device float* i_state = state_in + (n * GDN_DV + dv_idx) * GDN_DK;
  device float* o_state = state_out + (n * GDN_DV + dv_idx) * GDN_DK;

  float state[GDN_NPT];
  for (int i = 0; i < GDN_NPT; ++i) {
    state[i] = i_state[GDN_NPT * dk_idx + i];
  }

  const device float* g_ = g + b_idx * Tu * Hvu;
  const device float* beta_ = beta + b_idx * Tu * Hvu;

  for (int t = 0; t < T; ++t) {
    float kv_mem = 0.0f;
    for (int i = 0; i < GDN_NPT; ++i) {
      const uint s_idx = GDN_NPT * dk_idx + i;
      state[i] = state[i] * g_[hv_idx];
      kv_mem += state[i] * (float)k_[s_idx];
    }
    kv_mem = simd_sum(kv_mem);

    const float delta = ((float)v_[dv_idx] - kv_mem) * beta_[hv_idx];

    float out = 0.0f;
    for (int i = 0; i < GDN_NPT; ++i) {
      const uint s_idx = GDN_NPT * dk_idx + i;
      state[i] = state[i] + (float)k_[s_idx] * delta;
      out += state[i] * (float)q_[s_idx];
    }
    out = simd_sum(out);
    if (silid == 0) {
      y_[dv_idx] = (VPIPE_ELT)out;
    }

    q_ += Hku * GDN_DK;
    k_ += Hku * GDN_DK;
    v_ += Hvu * GDN_DV;
    y_ += Hvu * GDN_DV;
    g_ += Hvu;
    beta_ += Hvu;
  }

  for (int i = 0; i < GDN_NPT; ++i) {
    o_state[GDN_NPT * dk_idx + i] = state[i];
  }
}

// Recurrent step v2: each simdgroup handles NDV consecutive dv, loading the
// per-step k/q ONCE into registers and reusing across all NDV dv (the
// original re-reads k/q from every dv-simdgroup of a head each step). NDV is
// COMPILE-TIME so the state array is exactly NDV*GDN_NPT registers -- a
// runtime NDV forces a max-sized array and the register bloat alone makes it
// ~2x slower, masking any amortization. Math per dv is byte-identical to v1
// (same accumulation + simd_sum) -> token-exact.
//   ...buffers 0-10 as v1...   Dispatch: grid {32, Dv/NDV, Hv}, tg {32,4,1}.
// RING (the speculative verify's GDN ring): the state after row t goes to
// state_out of row t -- state_out, so1, so2, so3 for t = 0..3 (T <= 4) --
// so every intermediate state survives for a rollback by cursor, as T
// one-row dispatches over the ring's slots leave them; read once, each row's
// arithmetic theirs (the state round-trips f32 there).
template <int NDV, bool RING = false>
static inline void gdn_step_ndv_impl(
    const device VPIPE_ELT* q, const device VPIPE_ELT* k,
    const device VPIPE_ELT* v, const device float* g, const device float* beta,
    const device float* state_in, device VPIPE_ELT* y, device float* state_out,
    int T, int Hk, int Hv, uint3 tpig, uint3 tpit, uint silid,
    device float* so1 = nullptr, device float* so2 = nullptr,
    device float* so3 = nullptr)
{
  const uint Hku = (uint)(Hk < 0 ? -Hk : Hk), Hvu = (uint)Hv;
  const uint n = tpig.z;
  const uint b_idx = n / Hvu;
  const uint hv_idx = n % Hvu;
  const uint hk_idx =
      (Hk < 0) ? (hv_idx % Hku) : (hv_idx / (Hvu / Hku));

  const uint Tu = (uint)T;
  const device VPIPE_ELT* q_ = q + (b_idx * Tu * Hku + hk_idx) * GDN_DK;
  const device VPIPE_ELT* k_ = k + (b_idx * Tu * Hku + hk_idx) * GDN_DK;
  const device VPIPE_ELT* v_ = v + (b_idx * Tu * Hvu + hv_idx) * GDN_DV;
  device VPIPE_ELT* y_ = y + (b_idx * Tu * Hvu + hv_idx) * GDN_DV;

  const uint dk_idx = tpit.x;
  const uint dv_base = tpig.y * (uint)NDV;

  float state[NDV][GDN_NPT];
  for (int d = 0; d < NDV; ++d) {
    const device float* is = state_in + (n * GDN_DV + dv_base + d) * GDN_DK;
    for (int i = 0; i < GDN_NPT; ++i) {
      state[d][i] = is[GDN_NPT * dk_idx + i];
    }
  }

  const device float* g_ = g + b_idx * Tu * Hvu;
  const device float* beta_ = beta + b_idx * Tu * Hvu;

  for (int t = 0; t < T; ++t) {
    const float g_t = g_[hv_idx];
    const float beta_t = beta_[hv_idx];
    float kreg[GDN_NPT], qreg[GDN_NPT];
    for (int i = 0; i < GDN_NPT; ++i) {
      kreg[i] = (float)k_[GDN_NPT * dk_idx + i];
      qreg[i] = (float)q_[GDN_NPT * dk_idx + i];
    }
    for (int d = 0; d < NDV; ++d) {
      float kv_mem = 0.0f;
      for (int i = 0; i < GDN_NPT; ++i) {
        state[d][i] = state[d][i] * g_t;
        kv_mem += state[d][i] * kreg[i];
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = ((float)v_[dv_base + d] - kv_mem) * beta_t;
      float out = 0.0f;
      for (int i = 0; i < GDN_NPT; ++i) {
        state[d][i] = state[d][i] + kreg[i] * delta;
        out += state[d][i] * qreg[i];
      }
      out = simd_sum(out);
      if (silid == 0) { y_[dv_base + d] = (VPIPE_ELT)out; }
    }
    if (RING) {
      device float* sot =
          t == 0 ? state_out : (t == 1 ? so1 : (t == 2 ? so2 : so3));
      for (int d = 0; d < NDV; ++d) {
        device float* os = sot + (n * GDN_DV + dv_base + d) * GDN_DK;
        for (int i = 0; i < GDN_NPT; ++i) {
          os[GDN_NPT * dk_idx + i] = state[d][i];
        }
      }
    }
    q_ += Hku * GDN_DK; k_ += Hku * GDN_DK;
    v_ += Hvu * GDN_DV; y_ += Hvu * GDN_DV;
    g_ += Hvu; beta_ += Hvu;
  }

  if (RING) { return; }
  for (int d = 0; d < NDV; ++d) {
    device float* os = state_out + (n * GDN_DV + dv_base + d) * GDN_DK;
    for (int i = 0; i < GDN_NPT; ++i) {
      os[GDN_NPT * dk_idx + i] = state[d][i];
    }
  }
}

#define GDN_STEP_NDV(NAME, NDV)                                            \
  kernel void NAME(                                                        \
      const device VPIPE_ELT* q [[buffer(0)]],                            \
      const device VPIPE_ELT* k [[buffer(1)]],                            \
      const device VPIPE_ELT* v [[buffer(2)]],                            \
      const device float* g [[buffer(3)]],                                \
      const device float* beta [[buffer(4)]],                             \
      const device float* state_in [[buffer(5)]],                         \
      device VPIPE_ELT* y [[buffer(6)]],                                  \
      device float* state_out [[buffer(7)]],                              \
      constant int& T [[buffer(8)]], constant int& Hk [[buffer(9)]],      \
      constant int& Hv [[buffer(10)]],                                    \
      uint3 tpig [[thread_position_in_grid]],                             \
      uint3 tpit [[thread_position_in_threadgroup]],                      \
      uint silid [[thread_index_in_simdgroup]]) {                         \
    gdn_step_ndv_impl<NDV>(q, k, v, g, beta, state_in, y, state_out,      \
                           T, Hk, Hv, tpig, tpit, silid);                 \
  }

GDN_STEP_NDV(qwen3_5_gated_delta_step_ndv2_f16, 2)
GDN_STEP_NDV(qwen3_5_gated_delta_step_ndv4_f16, 4)
GDN_STEP_NDV(qwen3_5_gated_delta_step_ndv8_f16, 8)

// ndv4 over a verify's T <= 4 rows on the GDN ring: buffer 7 takes the
// state after row 0, 11..13 after rows 1..3 (gdn_step_ndv_impl's RING).
kernel void qwen3_5_gated_delta_step_ndv4_ring_f16(
    const device VPIPE_ELT* q [[buffer(0)]],
    const device VPIPE_ELT* k [[buffer(1)]],
    const device VPIPE_ELT* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device VPIPE_ELT* y [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]], constant int& Hk [[buffer(9)]],
    constant int& Hv [[buffer(10)]],
    device float* so1 [[buffer(11)]],
    device float* so2 [[buffer(12)]],
    device float* so3 [[buffer(13)]],
    uint3 tpig [[thread_position_in_grid]],
    uint3 tpit [[thread_position_in_threadgroup]],
    uint silid [[thread_index_in_simdgroup]]) {
  gdn_step_ndv_impl<4, true>(q, k, v, g, beta, state_in, y, state_out,
                             T, Hk, Hv, tpig, tpit, silid, so1, so2, so3);
}

// Depthwise causal conv1d + SiLU for the GDN block, with the conv_state
// concat AND the state shift folded in -- no inwin materialization, no
// transpose. One thread per channel c; the input window for output t is
//   window(r, c) = r<k-1 ? conv_state[r, c] : x[r-(k-1), c]   (r = t..t+k-1)
//   out[t, c]    = silu( sum_{j=0..k-1} window(t+j, c) * w[c, j] )
// matching mlx::core::conv1d(stride=1, padding=0, groups=C) over
// [conv_state || x] + SiLU. conv_state is then overwritten with the last
// k-1 window rows (the new tail for the next chunk). Handles decode (n=1)
// and prefill (n>1) uniformly. w is the checkpoint conv1d.weight [C,k,1]
// flattened to [C,k] (channel-major). All window reads precede the
// conv_state writes, so the in-place update is race-free per channel.
// x_stride is the row stride of the INPUT x (>= C): lets x be the qkv slice
// of a wider fused in_proj buffer (x_stride = fused N) without a copy.
// keyd (>0) de-INTERLEAVES the output: instead of the [q|k|v]-per-token
// layout (stride C), out is written as three contiguous blocks
// [q(n*keyd) | k(n*keyd) | v(n*vald)] so the downstream q/k-norm and
// delta-rule step read each as a contiguous [n, *] tensor with NO hslice
// copy. keyd==0 keeps the legacy interleaved [n,C] output.
//
// The updated conv tail is written to a SEPARATE output buffer conv_state_out
// (buffer 9) rather than back into conv_state (buffer 0). Callers that bump
// the recurrent state in place bind buffer 9 == buffer 0 (the legacy
// behavior, byte-identical: all window/tail reads precede the writes). The
// pdecode run-ahead ring binds buffer 9 to the NEXT ping-pong slot so the
// previous state survives for rollback -- copy-free GDN snapshot.
//   0:conv_state[(k-1)*C] (in) 1:x[n*x_stride] 2:w[C*k] 3:out
//   4:n 5:C 6:k 7:x_stride 8:keyd 9:conv_state_out[(k-1)*C] (out)
kernel void qwen3_5_gdn_conv1d_silu_f16(
    device VPIPE_ELT*        conv_state [[buffer(0)]],
    const device VPIPE_ELT*  x          [[buffer(1)]],
    const device VPIPE_ELT*  w          [[buffer(2)]],
    device VPIPE_ELT*        out        [[buffer(3)]],
    constant int&       n          [[buffer(4)]],
    constant int&       C          [[buffer(5)]],
    constant int&       k          [[buffer(6)]],
    constant int&       x_stride   [[buffer(7)]],
    constant int&       keyd       [[buffer(8)]],
    device VPIPE_ELT*        conv_state_out [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= (uint)C) { return; }
  const uint c = gid;
  const int vald = C - 2 * keyd;
  // Per-token output offset for channel c under the de-interleaved layout.
  // o_base(c) + t*o_stride(c) gives out[t,c].
  uint o_base, o_stride;
  if (keyd <= 0) {                         // legacy interleaved [n,C]
    o_base = c; o_stride = (uint)C;
  } else if ((int)c < keyd) {              // q block
    o_base = c; o_stride = (uint)keyd;
  } else if ((int)c < 2 * keyd) {          // k block
    o_base = (uint)n * keyd + (c - keyd); o_stride = (uint)keyd;
  } else {                                  // v block
    o_base = 2u * (uint)n * keyd + (c - 2 * keyd); o_stride = (uint)vald;
  }
  for (int t = 0; t < n; ++t) {
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
      const int r = t + j;
      const float v = (r < k - 1) ? (float)conv_state[(uint)r * C + c]
                                  : (float)x[(uint)(r - (k - 1)) * x_stride + c];
      acc += v * (float)w[c * (uint)k + j];
    }
    out[o_base + (uint)t * o_stride] = (VPIPE_ELT)(acc / (1.0f + metal::exp(-acc)));
  }
  // New conv_state = last k-1 window rows window(n .. n+k-2). Read into
  // registers before writing (for decode n=1 the read/write indices
  // overlap, and conv_state_out may alias conv_state for in-place callers).
  float ns[8];
  for (int i = 0; i < k - 1; ++i) {
    const int r = n + i;
    ns[i] = (r < k - 1) ? (float)conv_state[(uint)r * C + c]
                        : (float)x[(uint)(r - (k - 1)) * x_stride + c];
  }
  for (int i = 0; i < k - 1; ++i) {
    conv_state_out[(uint)i * C + c] = (VPIPE_ELT)ns[i];
  }
}

// qwen3_5_gdn_conv1d_silu_f16 over a verify's n <= 4 rows on the GDN
// ring: the outputs as there, and the state after row t -- the last k - 1
// window rows through it -- into conv_state_out (buffer 9) for t = 0 and
// buffers 10..12 for t = 1..3, as n one-row calls over the ring's slots
// leave them (the same values, the same sums).
kernel void qwen3_5_gdn_conv1d_silu_ring_f16(
    device VPIPE_ELT*        conv_state [[buffer(0)]],
    const device VPIPE_ELT*  x          [[buffer(1)]],
    const device VPIPE_ELT*  w          [[buffer(2)]],
    device VPIPE_ELT*        out        [[buffer(3)]],
    constant int&       n          [[buffer(4)]],
    constant int&       C          [[buffer(5)]],
    constant int&       k          [[buffer(6)]],
    constant int&       x_stride   [[buffer(7)]],
    constant int&       keyd       [[buffer(8)]],
    device VPIPE_ELT*        cs0 [[buffer(9)]],
    device VPIPE_ELT*        cs1 [[buffer(10)]],
    device VPIPE_ELT*        cs2 [[buffer(11)]],
    device VPIPE_ELT*        cs3 [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= (uint)C) { return; }
  const uint c = gid;
  const int vald = C - 2 * keyd;
  uint o_base, o_stride;
  if (keyd <= 0) {
    o_base = c; o_stride = (uint)C;
  } else if ((int)c < keyd) {
    o_base = c; o_stride = (uint)keyd;
  } else if ((int)c < 2 * keyd) {
    o_base = (uint)n * keyd + (c - keyd); o_stride = (uint)keyd;
  } else {
    o_base = 2u * (uint)n * keyd + (c - 2 * keyd); o_stride = (uint)vald;
  }
  for (int t = 0; t < n; ++t) {
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
      const int r = t + j;
      const float v = (r < k - 1)
          ? (float)conv_state[(uint)r * C + c]
          : (float)x[(uint)(r - (k - 1)) * x_stride + c];
      acc += v * (float)w[c * (uint)k + j];
    }
    out[o_base + (uint)t * o_stride] =
        (VPIPE_ELT)(acc / (1.0f + metal::exp(-acc)));
  }
  for (int t = 0; t < n; ++t) {
    device VPIPE_ELT* cs = t == 0 ? cs0 : (t == 1 ? cs1 : (t == 2 ? cs2 : cs3));
    for (int i = 0; i < k - 1; ++i) {
      const int r = t + 1 + i;
      cs[(uint)i * C + c] =
          (r < k - 1) ? conv_state[(uint)r * C + c]
                      : x[(uint)(r - (k - 1)) * x_stride + c];
    }
  }
}

// qwen3_5_gdn_conv1d_silu_f16 for a PREFILL: a thread a (token, channel)
// output where the kernel above walks a channel's n tokens alone (C
// threads: 40 threadgroups at Qwen3.8-Flash-Next's 10240 channels, 1.5 ms
// a 2048-token layer on an M5 Ultra). Each output is the same sum as
// there (its rounding the compiler's: a build has moved its last bit);
// the state tail is NOT written here -- qwen3_5_gdn_conv1d_tail_f16
// writes it after, so an in-place caller's window reads stay ahead of it.
// Buffers as above but 9. grid {C, n}.
kernel void qwen3_5_gdn_conv1d_silu_rows_f16(
    device VPIPE_ELT*        conv_state [[buffer(0)]],
    const device VPIPE_ELT*  x          [[buffer(1)]],
    const device VPIPE_ELT*  w          [[buffer(2)]],
    device VPIPE_ELT*        out        [[buffer(3)]],
    constant int&       n          [[buffer(4)]],
    constant int&       C          [[buffer(5)]],
    constant int&       k          [[buffer(6)]],
    constant int&       x_stride   [[buffer(7)]],
    constant int&       keyd       [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= (uint)C || gid.y >= (uint)n) { return; }
  const uint c = gid.x;
  const int t = (int)gid.y;
  const int vald = C - 2 * keyd;
  uint o_base, o_stride;
  if (keyd <= 0) {
    o_base = c; o_stride = (uint)C;
  } else if ((int)c < keyd) {
    o_base = c; o_stride = (uint)keyd;
  } else if ((int)c < 2 * keyd) {
    o_base = (uint)n * keyd + (c - keyd); o_stride = (uint)keyd;
  } else {
    o_base = 2u * (uint)n * keyd + (c - 2 * keyd); o_stride = (uint)vald;
  }
  float acc = 0.0f;
  for (int j = 0; j < k; ++j) {
    const int r = t + j;
    const float v = (r < k - 1) ? (float)conv_state[(uint)r * C + c]
                                : (float)x[(uint)(r - (k - 1)) * x_stride + c];
    acc += v * (float)w[c * (uint)k + j];
  }
  out[o_base + (uint)t * o_stride] =
      (VPIPE_ELT)(acc / (1.0f + metal::exp(-acc)));
}

// The conv state after n tokens (the last k - 1 window rows), as the
// kernel above it writes it: run after qwen3_5_gdn_conv1d_silu_rows_f16.
//   0:conv_state (in) 1:x 4:n 5:C 6:k 7:x_stride 9:conv_state_out.
// grid {C}.
kernel void qwen3_5_gdn_conv1d_tail_f16(
    device VPIPE_ELT*        conv_state [[buffer(0)]],
    const device VPIPE_ELT*  x          [[buffer(1)]],
    constant int&       n          [[buffer(4)]],
    constant int&       C          [[buffer(5)]],
    constant int&       k          [[buffer(6)]],
    constant int&       x_stride   [[buffer(7)]],
    device VPIPE_ELT*        conv_state_out [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= (uint)C) { return; }
  const uint c = gid;
  float ns[8];
  for (int i = 0; i < k - 1; ++i) {
    const int r = n + i;
    ns[i] = (r < k - 1) ? (float)conv_state[(uint)r * C + c]
                        : (float)x[(uint)(r - (k - 1)) * x_stride + c];
  }
  for (int i = 0; i < k - 1; ++i) {
    conv_state_out[(uint)i * C + c] = (VPIPE_ELT)ns[i];
  }
}

// Fused GDN q/k L2-norm: RMS-no-weight over Dk per head, scaled by a
// scalar (s_q for the first Hk rows = q, s_k for the next Hk = k). Acts
// in place on the contiguous q|k region of conv_out [2*Hk, Dk]. Replaces
// the two rms_norm_f16 calls.   0:x[2*Hk,Dk] (in/out) 1:Hk 2:Dk
// 3:s_q 4:s_k 5:eps.  one threadgroup per row, 128 threads.
kernel void qwen3_5_gdn_qk_norm_f16(
    device VPIPE_ELT*    x   [[buffer(0)]],
    constant int&   Hk  [[buffer(1)]],
    constant int&   Dk  [[buffer(2)]],
    constant float& s_q [[buffer(3)]],
    constant float& s_k [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 tid  [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]],
    uint  sl   [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  const uint row = tid.y;
  const uint lid = ltid.x;
  device VPIPE_ELT* xr = x + row * (uint)Dk;
  const float scale = ((int)row < Hk) ? s_q : s_k;
  float local = 0.0f;
  for (int i = (int)lid; i < Dk; i += 128) {
    const float v = (float)xr[i];
    local += v * v;
  }
  local = simd_sum(local);
  threadgroup float part[4];
  if (sl == 0) { part[sg] = local; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float p = (sl < 4) ? part[sl] : 0.0f;
    p = simd_sum(p);
    if (sl == 0) { part[0] = p; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt(part[0] / (float)Dk + eps) * scale;
  for (int i = (int)lid; i < Dk; i += 128) {
    xr[i] = (VPIPE_ELT)((float)xr[i] * inv);
  }
}

// Fused GDN gated-RMSNorm output: out = rms_norm(y, weight) * silu(z),
// over Dv per v-head (R rows). Replaces rms_norm_f16 + swiglu_f16.
//   0:y[R,Dv] 1:weight[Dv] 2:z[R,Dv] 3:out[R,Dv] 4:Dv 5:eps
kernel void qwen3_5_gdn_gated_rms_f16(
    const device VPIPE_ELT* y      [[buffer(0)]],
    const device VPIPE_ELT* weight [[buffer(1)]],
    const device VPIPE_ELT* z      [[buffer(2)]],
    device VPIPE_ELT*       out    [[buffer(3)]],
    constant int&      Dv     [[buffer(4)]],
    constant float&    eps    [[buffer(5)]],
    uint3 tid  [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]],
    uint  sl   [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  const uint row = tid.y;
  const uint lid = ltid.x;
  const device VPIPE_ELT* yr = y + row * (uint)Dv;
  const device VPIPE_ELT* zr = z + row * (uint)Dv;
  device VPIPE_ELT* outr = out + row * (uint)Dv;
  float local = 0.0f;
  for (int i = (int)lid; i < Dv; i += 128) {
    const float v = (float)yr[i];
    local += v * v;
  }
  local = simd_sum(local);
  threadgroup float part[4];
  if (sl == 0) { part[sg] = local; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float p = (sl < 4) ? part[sl] : 0.0f;
    p = simd_sum(p);
    if (sl == 0) { part[0] = p; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt(part[0] / (float)Dv + eps);
  for (int i = (int)lid; i < Dv; i += 128) {
    const float rn = (float)yr[i] * inv * (float)weight[i];
    const float zv = (float)zr[i];
    outr[i] = (VPIPE_ELT)(rn * (zv / (1.0f + metal::exp(-zv))));   // * silu(z)
  }
}

// GDN gating: per (step, v-head)
//   g    = exp(-exp(A_log) * softplus(a + dt_bias))
//   beta = sigmoid(b)
// a,b are [n, Hv] half (the in_proj_a/b matmul outputs); A_log, dt_bias
// are [Hv] f32 (broadcast over n); g, beta are [n, Hv] f32 (the
// recurrence kernel reads them as f32). softplus computed stably as
// max(x,0) + log1p(exp(-|x|)).
//   0:a[n,Hv] 1:b[n,Hv] 2:A_log[Hv] 3:dt_bias[Hv]
//   4:g[n,Hv](out) 5:beta[n,Hv](out)  6:Hv  7:n
kernel void qwen3_5_gdn_g_beta_f32(
    const device VPIPE_ELT*  a       [[buffer(0)]],
    const device VPIPE_ELT*  b       [[buffer(1)]],
    const device float* A_log   [[buffer(2)]],
    const device float* dt_bias [[buffer(3)]],
    device float*       g       [[buffer(4)]],
    device float*       beta    [[buffer(5)]],
    constant int&       Hv      [[buffer(6)]],
    constant int&       n       [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
  const uint total = (uint)n * (uint)Hv;
  if (gid >= total) { return; }
  const uint hv = gid % (uint)Hv;
  const float x = (float)a[gid] + dt_bias[hv];
  const float sp = fmax(x, 0.0f) + metal::log(1.0f + metal::exp(-fabs(x)));
  g[gid] = metal::exp(-metal::exp(A_log[hv]) * sp);
  beta[gid] = 1.0f / (1.0f + metal::exp(-(float)b[gid]));
}

// ---------------------------------------------------------------------
// A DECODE step's and a VERIFY's GDN layer between its two projections in
// TWO launches (it was ten: three slices of the in-projection, the conv,
// the q and k norms, g / beta, the step, the gated norm's norm and its
// gate). Each value is computed by the code that computed it there -- the
// conv's sums, rms_norm_fast_f16's (a head's 128 values: its simdgroups'
// sums those of the 256-thread kernel, whose idle simdgroups added zeros),
// g / beta's, the ndv4 step's -- so a decode keeps its tokens and a
// verify's rows are a decode's. n <= 8; Dk = Dv = 128; a sigmoid gate.

// qwen3_5_gdn_prework_f16: threadgroup i (128 threads) -- i < 2 Hk the q
// (then k) head i: the conv of its 128 channels over the n rows, then each
// row's RMS (qscale / kscale); 2 Hk + j v head j's channels conved, and
// thread t < n its row's g / beta. The in-projection's rows [n, Nf] are
// read where they lie: qkv at 0, a at Cd + vald, b at Cd + vald + Hv.
// Buffers 0-9 as qwen3_5_gdn_conv1d_silu_f16's (x_stride = Nf, keyd > 0).
// grid {128 (2 Hk + Hv)}, tg {128}.
// The body of qwen3_5_gdn_prework_f16, shared with its batched twin and
// its DRAFT-TREE twin (TREE: row t's conv taps along its path -- the row
// at depth e its ancestor there, at[t][1 + e], before the tree the conv
// state; at [n][12] int, at[t][0] its depth; the state out as the chain's,
// which the commit's replay rewrites).
template <bool TREE = false>
METAL_FUNC void gdn_prework_impl_(
    device VPIPE_ELT* conv_state, const device VPIPE_ELT* x,
    const device VPIPE_ELT* w, device VPIPE_ELT* out, int n, int C, int k,
    int x_stride, int keyd, device VPIPE_ELT* conv_state_out,
    const device VPIPE_ELT* qscale, const device VPIPE_ELT* kscale,
    const device float* A_log, const device float* dt_bias,
    device float* g, device float* beta, int Hv, float eps,
    threadgroup float (*partial)[4],
    uint tgi, uint tid, uint sid, uint lane,
    const device int* at = nullptr)
{
  const int vald = C - 2 * keyd;
  const uint c = tgi * 128u + tid;
  const bool qk = (int)c < 2 * keyd;
  // g / beta's inputs first (they wait on nothing).
  const int hv = (int)tgi - 2 * keyd / 128;
  const bool gb = !qk && (int)tid < n;
  float av = 0.0f, bv = 0.0f;
  if (gb) {
    const device VPIPE_ELT* xr = x + (uint)tid * (uint)x_stride + (uint)C +
                                 (uint)vald;
    av = (float)xr[hv];
    bv = (float)xr[Hv + hv];
  }
  uint o_base, o_stride;
  if ((int)c < keyd) {
    o_base = c; o_stride = (uint)keyd;
  } else if ((int)c < 2 * keyd) {
    o_base = (uint)n * keyd + (c - keyd); o_stride = (uint)keyd;
  } else {
    o_base = 2u * (uint)n * keyd + (c - 2 * keyd); o_stride = (uint)vald;
  }
  float cv[8];
  for (int t = 0; t < n; ++t) {
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
      float v;
      if (TREE) {
        const int e = at[t * 12] + j - (k - 1);
        v = e < 0 ? (float)conv_state[(uint)(e + k - 1) * C + c]
                  : (float)x[(uint)at[t * 12 + 1 + e] * x_stride + c];
      } else {
        const int r = t + j;
        v = (r < k - 1) ? (float)conv_state[(uint)r * C + c]
                        : (float)x[(uint)(r - (k - 1)) * x_stride + c];
      }
      acc += v * (float)w[c * (uint)k + j];
    }
    const VPIPE_ELT o = (VPIPE_ELT)(acc / (1.0f + metal::exp(-acc)));
    if (qk) {
      cv[t] = (float)o;
    } else {
      out[o_base + (uint)t * o_stride] = o;
    }
  }
  float ns[8];
  for (int i = 0; i < k - 1; ++i) {
    const int r = n + i;
    ns[i] = (r < k - 1) ? (float)conv_state[(uint)r * C + c]
                        : (float)x[(uint)(r - (k - 1)) * x_stride + c];
  }
  for (int i = 0; i < k - 1; ++i) {
    conv_state_out[(uint)i * C + c] = (VPIPE_ELT)ns[i];
  }
  if (gb) {
    const uint gi = tid * (uint)Hv + (uint)hv;
    const float xx = av + dt_bias[hv];
    const float sp = fmax(xx, 0.0f) + metal::log(1.0f + metal::exp(-fabs(xx)));
    g[gi] = metal::exp(-metal::exp(A_log[hv]) * sp);
    beta[gi] = 1.0f / (1.0f + metal::exp(-bv));
  }
  if (!qk) { return; }
  const float wv = (float)(((int)c < keyd ? qscale : kscale)[tid]);
  for (int t = 0; t < n; ++t) {
    const float s = simd_sum(cv[t] * cv[t]);
    if (lane == 0) { partial[t][sid] = s; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int t = 0; t < n; ++t) {
    float p = lane < 4 ? partial[t][lane] : 0.0f;
    p = simd_sum(p);
    const float inv = rsqrt(p / 128.0f + eps);
    out[o_base + (uint)t * o_stride] = (VPIPE_ELT)(cv[t] * inv * wv);
  }
}

kernel void qwen3_5_gdn_prework_f16(
    device VPIPE_ELT*        conv_state [[buffer(0)]],
    const device VPIPE_ELT*  x          [[buffer(1)]],
    const device VPIPE_ELT*  w          [[buffer(2)]],
    device VPIPE_ELT*        out        [[buffer(3)]],
    constant int&       n          [[buffer(4)]],
    constant int&       C          [[buffer(5)]],
    constant int&       k          [[buffer(6)]],
    constant int&       x_stride   [[buffer(7)]],
    constant int&       keyd       [[buffer(8)]],
    device VPIPE_ELT*        conv_state_out [[buffer(9)]],
    const device VPIPE_ELT*  qscale     [[buffer(10)]],
    const device VPIPE_ELT*  kscale     [[buffer(11)]],
    const device float*      A_log      [[buffer(12)]],
    const device float*      dt_bias    [[buffer(13)]],
    device float*            g          [[buffer(14)]],
    device float*            beta       [[buffer(15)]],
    constant int&       Hv         [[buffer(16)]],
    constant float&     eps        [[buffer(17)]],
    uint tgi  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float partial[8][4];
  gdn_prework_impl_(conv_state, x, w, out, n, C, k, x_stride, keyd,
                    conv_state_out, qscale, kscale, A_log, dt_bias, g, beta,
                    Hv, eps, partial, tgi, tid, sid, lane);
}

// ...its draft-tree twin (buffer 18 the rows' tree table, [n][12] int)
kernel void qwen3_5_gdn_prework_tree_f16(
    device VPIPE_ELT*        conv_state [[buffer(0)]],
    const device VPIPE_ELT*  x          [[buffer(1)]],
    const device VPIPE_ELT*  w          [[buffer(2)]],
    device VPIPE_ELT*        out        [[buffer(3)]],
    constant int&       n          [[buffer(4)]],
    constant int&       C          [[buffer(5)]],
    constant int&       k          [[buffer(6)]],
    constant int&       x_stride   [[buffer(7)]],
    constant int&       keyd       [[buffer(8)]],
    device VPIPE_ELT*        conv_state_out [[buffer(9)]],
    const device VPIPE_ELT*  qscale     [[buffer(10)]],
    const device VPIPE_ELT*  kscale     [[buffer(11)]],
    const device float*      A_log      [[buffer(12)]],
    const device float*      dt_bias    [[buffer(13)]],
    device float*            g          [[buffer(14)]],
    device float*            beta       [[buffer(15)]],
    constant int&       Hv         [[buffer(16)]],
    constant float&     eps        [[buffer(17)]],
    const device int*        at         [[buffer(18)]],
    uint tgi  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float partial[8][4];
  gdn_prework_impl_<true>(conv_state, x, w, out, n, C, k, x_stride, keyd,
                          conv_state_out, qscale, kscale, A_log, dt_bias, g,
                          beta, Hv, eps, partial, tgi, tid, sid, lane, at);
}

// qwen3_5_gdn_prework_ctx_f16: a BATCHED decode step's rows, each ONE row
// of its own context -- row t's conv state in buffer 20 + t (read and
// written in place), its in-projection row at t x_stride, its conv output
// [q keyd | k keyd | v] at t C, its g / beta at t Hv; each row's values
// qwen3_5_gdn_prework_f16's at n = 1. grid {128 (2 Hk + Hv), rows}, tg
// {128}; rows <= 8.
kernel void qwen3_5_gdn_prework_ctx_f16(
    const device VPIPE_ELT*  x          [[buffer(1)]],
    const device VPIPE_ELT*  w          [[buffer(2)]],
    device VPIPE_ELT*        out        [[buffer(3)]],
    constant int&       C          [[buffer(5)]],
    constant int&       k          [[buffer(6)]],
    constant int&       x_stride   [[buffer(7)]],
    constant int&       keyd       [[buffer(8)]],
    const device VPIPE_ELT*  qscale     [[buffer(10)]],
    const device VPIPE_ELT*  kscale     [[buffer(11)]],
    const device float*      A_log      [[buffer(12)]],
    const device float*      dt_bias    [[buffer(13)]],
    device float*            g          [[buffer(14)]],
    device float*            beta       [[buffer(15)]],
    constant int&       Hv         [[buffer(16)]],
    constant float&     eps        [[buffer(17)]],
    device VPIPE_ELT* cs0 [[buffer(20)]], device VPIPE_ELT* cs1 [[buffer(21)]],
    device VPIPE_ELT* cs2 [[buffer(22)]], device VPIPE_ELT* cs3 [[buffer(23)]],
    device VPIPE_ELT* cs4 [[buffer(24)]], device VPIPE_ELT* cs5 [[buffer(25)]],
    device VPIPE_ELT* cs6 [[buffer(26)]], device VPIPE_ELT* cs7 [[buffer(27)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sid  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float partial[8][4];
  const uint t = tg.y;
  device VPIPE_ELT* cs = t == 0 ? cs0 : t == 1 ? cs1 : t == 2 ? cs2
                       : t == 3 ? cs3 : t == 4 ? cs4 : t == 5 ? cs5
                       : t == 6 ? cs6 : cs7;
  gdn_prework_impl_(cs, x + t * (uint)x_stride, w, out + t * (uint)C, 1, C,
                    k, x_stride, keyd, cs, qscale, kscale, A_log, dt_bias,
                    g + t * (uint)Hv, beta + t * (uint)Hv, Hv, eps, partial,
                    tg.x, tid, sid, lane);
}

// qwen3_5_gdn_step_norm_gate_f16: threadgroup hv (32 x 32 threads) -- the
// ndv4 step of v head hv for the T rows (thread (x, y) the dk lane x of
// dv y * 4 ..), its outputs kept in threadgroup memory, then row t's 128
// by simdgroups 4 t .. 4 t + 3: RMS (gnorm) and the sigmoid gate of z
// (read where the in-projection left it: at Cd of each row's Nf).
// Buffers 0-10 as the step's (y unused); T <= 8. grid {32, 32, Hv}, tg
// {32, 32, 1}.
// The body of qwen3_5_gdn_step_norm_gate_f16, shared with its batched
// twin (`hv` the v head: tpig.z there) and its DRAFT-TREE twin (TREE: row
// t starts from its parent's state -- reloaded from snapshot at[t][10]
// where the parent is not the row before -- and the state after a row
// with a later child elsewhere is kept in snapshot at[t][9]; each thread
// keeps and reloads its own values, exactly; at [T][12] int, snap
// [slots][Hv Dv Dk] f32; the state out as after the last row).
template <bool TREE = false>
METAL_FUNC void gdn_step_ng_impl_(
    const device VPIPE_ELT* q, const device VPIPE_ELT* k,
    const device VPIPE_ELT* v, const device float* g,
    const device float* beta, const device float* state_in,
    device float* state_out, int T, int Hk, int Hv,
    const device VPIPE_ELT* gnorm, const device VPIPE_ELT* zx, int Nf,
    int Cd, float eps, device VPIPE_ELT* out,
    threadgroup VPIPE_ELT (*ty)[GDN_DV], threadgroup float (*partial)[4],
    uint hv, uint3 tpit, uint silid, uint sid,
    const device int* at = nullptr, device float* snap = nullptr)
{
  constexpr int NDV = 4;
  const uint Hku = (uint)(Hk < 0 ? -Hk : Hk), Hvu = (uint)Hv;
  const uint hv_idx = hv;
  const uint hk_idx =
      (Hk < 0) ? (hv_idx % Hku) : (hv_idx / (Hvu / Hku));
  const uint Tu = (uint)T;
  const uint tid = tpit.y * 32u + tpit.x;
  // This thread's z and gate norm weight first (they wait on nothing).
  const int row = (int)tid / 128, dv = (int)tid % 128;
  const bool tail = row < T;
  const float zv = tail ? (float)zx[(uint)row * (uint)Nf + (uint)Cd +
                                    hv_idx * GDN_DV + (uint)dv]
                        : 0.0f;
  const float nwv = (float)gnorm[dv];

  const device VPIPE_ELT* q_ = q + hk_idx * GDN_DK;
  const device VPIPE_ELT* k_ = k + hk_idx * GDN_DK;
  const device VPIPE_ELT* v_ = v + hv_idx * GDN_DV;
  const uint dk_idx = tpit.x;
  const uint dv_base = tpit.y * (uint)NDV;
  float state[NDV][GDN_NPT];
  for (int d = 0; d < NDV; ++d) {
    const device float* is =
        state_in + (hv_idx * GDN_DV + dv_base + d) * GDN_DK;
    for (int i = 0; i < GDN_NPT; ++i) {
      state[d][i] = is[GDN_NPT * dk_idx + i];
    }
  }
  const device float* g_ = g;
  const device float* beta_ = beta;
  const uint snap_n = Hvu * GDN_DV * GDN_DK;
  for (uint t = 0; t < Tu; ++t) {
    if (TREE && at[t * 12 + 10] >= 0) {
      const device float* sp = snap + (uint)at[t * 12 + 10] * snap_n;
      for (int d = 0; d < NDV; ++d) {
        const device float* is =
            sp + (hv_idx * GDN_DV + dv_base + d) * GDN_DK;
        for (int i = 0; i < GDN_NPT; ++i) {
          state[d][i] = is[GDN_NPT * dk_idx + i];
        }
      }
    }
    const float g_t = g_[hv_idx];
    const float beta_t = beta_[hv_idx];
    float kreg[GDN_NPT], qreg[GDN_NPT];
    for (int i = 0; i < GDN_NPT; ++i) {
      kreg[i] = (float)k_[GDN_NPT * dk_idx + i];
      qreg[i] = (float)q_[GDN_NPT * dk_idx + i];
    }
    for (int d = 0; d < NDV; ++d) {
      float kv_mem = 0.0f;
      for (int i = 0; i < GDN_NPT; ++i) {
        state[d][i] = state[d][i] * g_t;
        kv_mem += state[d][i] * kreg[i];
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = ((float)v_[dv_base + d] - kv_mem) * beta_t;
      float o = 0.0f;
      for (int i = 0; i < GDN_NPT; ++i) {
        state[d][i] = state[d][i] + kreg[i] * delta;
        o += state[d][i] * qreg[i];
      }
      o = simd_sum(o);
      if (silid == 0) { ty[t][dv_base + d] = (VPIPE_ELT)o; }
    }
    if (TREE && at[t * 12 + 9] >= 0) {
      device float* sp = snap + (uint)at[t * 12 + 9] * snap_n;
      for (int d = 0; d < NDV; ++d) {
        device float* os = sp + (hv_idx * GDN_DV + dv_base + d) * GDN_DK;
        for (int i = 0; i < GDN_NPT; ++i) {
          os[GDN_NPT * dk_idx + i] = state[d][i];
        }
      }
    }
    q_ += Hku * GDN_DK; k_ += Hku * GDN_DK;
    v_ += Hvu * GDN_DV;
    g_ += Hvu; beta_ += Hvu;
  }
  for (int d = 0; d < NDV; ++d) {
    device float* os = state_out + (hv_idx * GDN_DV + dv_base + d) * GDN_DK;
    for (int i = 0; i < GDN_NPT; ++i) {
      os[GDN_NPT * dk_idx + i] = state[d][i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float yv = tail ? (float)ty[row][dv] : 0.0f;
  const float s = simd_sum(yv * yv);
  if (tail && silid == 0) { partial[row][sid % 4] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tail) { return; }
  float p = silid < 4 ? partial[row][silid] : 0.0f;
  p = simd_sum(p);
  const float inv = rsqrt(p / (float)GDN_DV + eps);
  const VPIPE_ELT nv = (VPIPE_ELT)(yv * inv * nwv);
  out[(uint)row * Hvu * GDN_DV + hv_idx * GDN_DV + (uint)dv] =
      (VPIPE_ELT)((float)nv * (1.0f / (1.0f + metal::exp(-zv))));
}

kernel void qwen3_5_gdn_step_norm_gate_f16(
    const device VPIPE_ELT* q [[buffer(0)]],
    const device VPIPE_ELT* k [[buffer(1)]],
    const device VPIPE_ELT* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]], constant int& Hk [[buffer(9)]],
    constant int& Hv [[buffer(10)]],
    const device VPIPE_ELT* gnorm [[buffer(11)]],   // [Dv]
    const device VPIPE_ELT* zx    [[buffer(12)]],   // the in-proj rows
    constant int& Nf [[buffer(13)]],
    constant int& Cd [[buffer(14)]],
    constant float& eps [[buffer(15)]],
    device VPIPE_ELT* out [[buffer(16)]],           // [T, Hv * Dv]
    uint3 tpig [[thread_position_in_grid]],
    uint3 tpit [[thread_position_in_threadgroup]],
    uint silid [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]])
{
  threadgroup VPIPE_ELT ty[8][GDN_DV];
  threadgroup float partial[8][4];
  gdn_step_ng_impl_(q, k, v, g, beta, state_in, state_out, T, Hk, Hv, gnorm,
                    zx, Nf, Cd, eps, out, ty, partial, tpig.z, tpit, silid,
                    sid);
}

// ...its draft-tree twin (buffer 17 the rows' tree table [T][12] int,
// buffer 18 its state snapshots [slots][Hv Dv Dk] f32)
kernel void qwen3_5_gdn_step_norm_gate_tree_f16(
    const device VPIPE_ELT* q [[buffer(0)]],
    const device VPIPE_ELT* k [[buffer(1)]],
    const device VPIPE_ELT* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]], constant int& Hk [[buffer(9)]],
    constant int& Hv [[buffer(10)]],
    const device VPIPE_ELT* gnorm [[buffer(11)]],   // [Dv]
    const device VPIPE_ELT* zx    [[buffer(12)]],   // the in-proj rows
    constant int& Nf [[buffer(13)]],
    constant int& Cd [[buffer(14)]],
    constant float& eps [[buffer(15)]],
    device VPIPE_ELT* out [[buffer(16)]],           // [T, Hv * Dv]
    const device int* at [[buffer(17)]],
    device float* snap [[buffer(18)]],
    uint3 tpig [[thread_position_in_grid]],
    uint3 tpit [[thread_position_in_threadgroup]],
    uint silid [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]])
{
  threadgroup VPIPE_ELT ty[8][GDN_DV];
  threadgroup float partial[8][4];
  gdn_step_ng_impl_<true>(q, k, v, g, beta, state_in, state_out, T, Hk, Hv,
                          gnorm, zx, Nf, Cd, eps, out, ty, partial, tpig.z,
                          tpit, silid, sid, at, snap);
}

// qwen3_5_gdn_step_norm_gate_ctx_f16: a BATCHED decode step's rows, each
// one row of its own context -- row t's state in buffer 20 + t (read and
// written in place), its conv output [q | k | v] at t Cd (as the prework
// twin wrote it), its g / beta at t Hv, its z at t Nf, its output at t
// Hv Dv; each row's values the step's at T = 1. grid {32, 32, Hv rows},
// tg {32, 32, 1}; rows <= 8.
kernel void qwen3_5_gdn_step_norm_gate_ctx_f16(
    const device VPIPE_ELT* qkv [[buffer(0)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    constant int& Hk [[buffer(9)]],
    constant int& Hv [[buffer(10)]],
    const device VPIPE_ELT* gnorm [[buffer(11)]],
    const device VPIPE_ELT* zx    [[buffer(12)]],
    constant int& Nf [[buffer(13)]],
    constant int& Cd [[buffer(14)]],
    constant float& eps [[buffer(15)]],
    device VPIPE_ELT* out [[buffer(16)]],
    constant int& keyd [[buffer(17)]],
    device float* s0 [[buffer(20)]], device float* s1 [[buffer(21)]],
    device float* s2 [[buffer(22)]], device float* s3 [[buffer(23)]],
    device float* s4 [[buffer(24)]], device float* s5 [[buffer(25)]],
    device float* s6 [[buffer(26)]], device float* s7 [[buffer(27)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 tpit [[thread_position_in_threadgroup]],
    uint silid [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]])
{
  threadgroup VPIPE_ELT ty[8][GDN_DV];
  threadgroup float partial[8][4];
  const uint t = tgp.z / (uint)Hv, hv = tgp.z - t * (uint)Hv;
  device float* st = t == 0 ? s0 : t == 1 ? s1 : t == 2 ? s2 : t == 3 ? s3
                   : t == 4 ? s4 : t == 5 ? s5 : t == 6 ? s6 : s7;
  const device VPIPE_ELT* row = qkv + t * (uint)Cd;
  gdn_step_ng_impl_(row, row + keyd, row + 2 * keyd, g + t * (uint)Hv,
                    beta + t * (uint)Hv, st, st, 1, Hk, Hv, gnorm,
                    zx + t * (uint)Nf, Nf, Cd, eps,
                    out + t * (uint)Hv * GDN_DV, ty, partial, hv, tpit,
                    silid, sid);
}

// ---------------------------------------------------------------------------
// THE PREFILL'S RECURRENCE IN CHUNKS OF 8 ROWS on simdgroup matrices (every
// GPU). A port of MLX's gated_delta_fused_chunk
// (mlx/backend/metal/kernels/gated_delta_update.h, Copyright (c) 2026 Apple
// Inc., MIT). A simdgroup holds 8 dv rows of the state as 16 8x8 f32 tiles;
// per chunk gamma = cumsum(log g), T = (I + diag(beta) tril(K K^T, -1))^-1
// by (I - A)(I + A^2)(I + A^4) (A is nilpotent of degree 8), then
//   delta = T diag(beta) V - diag(e^gamma) T diag(beta) K S^T
//   y     = diag(e^gamma) Q S^T + (tril(Q K^T) e^(gamma_i - gamma_j)) delta
//   S     = e^gamma_C S + (delta e^(gamma_C - gamma_i))^T K.
// Not the recurrent step's rounding, so a prefill takes it and a verify's
// rows never do (see gdn_chunk_nax.metal). Buffers and the Hk < 0 rule as
// qwen3_5_gated_delta_step_*. Dispatch {32, 128 / 8, Hv}, tg {32, 4, 1}.
// ---------------------------------------------------------------------------

#define GDNC_AT(TILE, IDX) TILE.thread_elements()[IDX]
#define GDNC_SUB(T0, T1, T2)                     \
  { GDNC_AT(T0, 0) = GDNC_AT(T1, 0) - GDNC_AT(T2, 0); \
    GDNC_AT(T0, 1) = GDNC_AT(T1, 1) - GDNC_AT(T2, 1); }
#define GDNC_FMA(T0, S, T1, T2)                        \
  { GDNC_AT(T0, 0) = S * GDNC_AT(T1, 0) + GDNC_AT(T2, 0); \
    GDNC_AT(T0, 1) = S * GDNC_AT(T1, 1) + GDNC_AT(T2, 1); }
#define GDNC_SCALE(T0, S) { GDNC_AT(T0, 0) *= S; GDNC_AT(T0, 1) *= S; }
#define GDNC_SCALE2(T0, S0, S1) { GDNC_AT(T0, 0) *= S0; GDNC_AT(T0, 1) *= S1; }
#define GDNC_SCALE_TRI(T0, S0, S1)                    \
  { GDNC_AT(T0, 0) *= fn > fm ? 0.f : S0;             \
    GDNC_AT(T0, 1) *= fn + 1 > fm ? 0.f : S1; }
#define GDNC_SCALE_TRIEQ(T0, S0, S1)                  \
  { GDNC_AT(T0, 0) *= fn >= fm ? 0.f : S0;            \
    GDNC_AT(T0, 1) *= fn + 1 >= fm ? 0.f : S1; }

// rows of the sequence are the tile's rows (fm)
#define GDNC_LOAD_M(M, SRC, LD, B)                                          \
  if (B) {                                                                  \
    GDNC_AT(M, 0) = (fm < valid_rows) ? (float)(SRC)[fm * (LD) + fn] : 0.f; \
    GDNC_AT(M, 1) =                                                         \
        (fm < valid_rows) ? (float)(SRC)[fm * (LD) + fn + 1] : 0.f;         \
  } else {                                                                  \
    GDNC_AT(M, 0) = (float)(SRC)[fm * (LD) + fn];                           \
    GDNC_AT(M, 1) = (float)(SRC)[fm * (LD) + fn + 1];                       \
  }
// transposed: the sequence is the column (fn, fn + 1)
#define GDNC_LOAD_MT(M, SRC, LD, B)                                         \
  if (B) {                                                                  \
    GDNC_AT(M, 0) = (fn < valid_rows) ? (float)(SRC)[fn * (LD) + fm] : 0.f; \
    GDNC_AT(M, 1) =                                                         \
        (fn + 1 < valid_rows) ? (float)(SRC)[(fn + 1) * (LD) + fm] : 0.f;   \
  } else {                                                                  \
    GDNC_AT(M, 0) = (float)(SRC)[fn * (LD) + fm];                           \
    GDNC_AT(M, 1) = (float)(SRC)[(fn + 1) * (LD) + fm];                     \
  }

#define GDNC_CHUNK(B, VALID)                                                 \
  {                                                                          \
    const short valid_rows = (VALID);                                        \
    const float g_val = (silid < (uint)valid_rows)                           \
        ? metal::fast::log(metal::max(g_[silid * Hvu + hv_idx], 1e-6f))      \
        : 0.0f;                                                              \
    const float gamma_val = simd_prefix_inclusive_sum(g_val);                \
    if (silid < (uint)GDNC_C) { gamma[silid] = gamma_val; }                  \
    simdgroup_barrier(mem_flags::mem_threadgroup);                           \
    const float gamma_fm = metal::fast::exp(gamma[fm]);                      \
    const float gamma_fmdfn = metal::fast::exp(gamma[fm] - gamma[fn]);       \
    const float gamma_fmdfn1 = metal::fast::exp(gamma[fm] - gamma[fn + 1]);  \
    const float gamma_Cdfn =                                                 \
        metal::fast::exp(gamma[GDNC_C - 1] - gamma[fn]);                     \
    const float gamma_Cdfn1 =                                                \
        metal::fast::exp(gamma[GDNC_C - 1] - gamma[fn + 1]);                 \
    const float gamma_C = metal::fast::exp(gamma[GDNC_C - 1]);               \
    const float beta_fm = (fm < valid_rows) ? beta_[fm * Hvu + hv_idx] : 0.f;\
                                                                             \
    KKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                  \
    for (int kk = 0; kk < GDN_DK; kk += 8) {                                 \
      GDNC_LOAD_M(K_tile, k_ + kk, ldk, B)                                   \
      GDNC_LOAD_MT(KT_tile, k_ + kk, ldk, B)                                 \
      simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile);    \
    }                                                                        \
    KKtK_tile = KKt_tile;                                                    \
    GDNC_SCALE_TRIEQ(KKtK_tile, beta_fm, beta_fm)                            \
                                                                             \
    simdgroup_float8x8 Tinv, P;                                              \
    GDNC_AT(P, 0) = GDNC_AT(KKtK_tile, 0);                                   \
    GDNC_AT(P, 1) = GDNC_AT(KKtK_tile, 1);                                   \
    GDNC_SUB(Tinv, I_tile, KKtK_tile)                                        \
    for (int step = 1; (1 << step) < GDNC_C; step++) {                       \
      simdgroup_multiply(P, P, P);                                           \
      simdgroup_multiply_accumulate(Tinv, Tinv, P, Tinv);                    \
    }                                                                        \
                                                                             \
    WS_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    for (int kk = 0; kk < GDN_DK; kk += 8) {                                 \
      GDNC_LOAD_M(K_tile, k_ + kk, ldk, B)                                   \
      GDNC_SCALE(K_tile, beta_fm)                                            \
      simdgroup_multiply(W_tile, Tinv, K_tile);                              \
      GDNC_SCALE(W_tile, gamma_fm)                                           \
      simdgroup_multiply_accumulate(WS_tile, W_tile, S_tile[kk / 8],         \
                                    WS_tile);                                \
    }                                                                        \
    GDNC_SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)                          \
    GDNC_LOAD_M(V_tile, v_ + dv_idx, ldv, B)                                 \
    GDNC_SCALE(V_tile, beta_fm)                                              \
    simdgroup_multiply(U_tile, Tinv, V_tile);                                \
    GDNC_SUB(delta_tile, U_tile, WS_tile)                                    \
                                                                             \
    tmp_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                  \
    QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                  \
    for (int kk = 0; kk < GDN_DK; kk += 8) {                                 \
      GDNC_LOAD_M(Q_tile, q_ + kk, ldk, B)                                   \
      GDNC_LOAD_MT(K_tile, k_ + kk, ldk, B)                                  \
      simdgroup_multiply_accumulate(QKt_tile, Q_tile, K_tile, QKt_tile);     \
      GDNC_SCALE(Q_tile, gamma_fm)                                           \
      simdgroup_multiply_accumulate(tmp_tile, Q_tile, S_tile[kk / 8],        \
                                    tmp_tile);                               \
    }                                                                        \
    GDNC_SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                      \
    simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile); \
    if (fm < valid_rows) {                                                   \
      y_[fm * ldv + dv_idx + fn] = (VPIPE_ELT)GDNC_AT(out_tile, 0);          \
      y_[fm * ldv + dv_idx + fn + 1] = (VPIPE_ELT)GDNC_AT(out_tile, 1);      \
    }                                                                        \
    for (int kk = 0; kk < GDN_DK; kk += 8) {                                 \
      GDNC_LOAD_MT(K_tile, k_ + kk, ldk, B)                                  \
      GDNC_SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                           \
      simdgroup_multiply(KD_tile, K_tile, delta_tile);                       \
      GDNC_FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_tile)             \
    }                                                                        \
  }

#define GDNC_C 8
kernel void qwen3_5_gated_delta_chunk8_f16(
    const device VPIPE_ELT* q [[buffer(0)]],
    const device VPIPE_ELT* k [[buffer(1)]],
    const device VPIPE_ELT* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device VPIPE_ELT* y [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]], constant int& Hk [[buffer(9)]],
    constant int& Hv [[buffer(10)]],
    uint3 tpig [[thread_position_in_grid]],
    uint3 tpit [[thread_position_in_threadgroup]],
    uint silid [[thread_index_in_simdgroup]])
{
  const uint Hku = (uint)(Hk < 0 ? -Hk : Hk), Hvu = (uint)Hv;
  const uint n = tpig.z;
  const uint hv_idx = n;
  const uint hk_idx = (Hk < 0) ? (hv_idx % Hku) : (hv_idx / (Hvu / Hku));
  const int ldk = (int)(Hku * GDN_DK), ldv = (int)(Hvu * GDN_DV);

  const short qid = (short)(silid / 4);
  const short fm = (qid & 4) + ((silid / 2) % 4);
  const short fn = (qid & 2) * 2 + (silid % 2) * 2;
  const int dv_idx = (int)tpig.y * 8;
  const short sg_id = (short)tpit.y;

  const device float* g_ = g;
  const device float* beta_ = beta;
  const device VPIPE_ELT* q_ = q + hk_idx * GDN_DK;
  const device VPIPE_ELT* k_ = k + hk_idx * GDN_DK;
  const device VPIPE_ELT* v_ = v + hv_idx * GDN_DV;
  device VPIPE_ELT* y_ = y + hv_idx * GDN_DV;

  const device float* i_state = state_in + (n * GDN_DV + dv_idx) * GDN_DK;
  device float* o_state = state_out + (n * GDN_DV + dv_idx) * GDN_DK;

  simdgroup_float8x8 S_tile[GDN_DK / 8];
  simdgroup_float8x8 V_tile, K_tile, KT_tile, Q_tile, W_tile, U_tile;
  simdgroup_float8x8 WS_tile, delta_tile, tmp_tile, QKt_tile, out_tile;
  simdgroup_float8x8 KD_tile, KKtK_tile, KKt_tile;

  threadgroup float gamma_all[GDNC_C * 4];
  threadgroup float* gamma = gamma_all + sg_id * GDNC_C;

  simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.f);
  GDNC_AT(I_tile, 0) = (fm == fn) ? 1.0f : 0.0f;
  GDNC_AT(I_tile, 1) = (fm == fn + 1) ? 1.0f : 0.0f;

  for (int kk = 0; kk < GDN_DK; kk += 8) {
    simdgroup_load(S_tile[kk / 8], i_state + kk, GDN_DK, ulong2(0, 0), true);
  }

  int t = 0;
  for (; t + GDNC_C <= T; t += GDNC_C) {
    GDNC_CHUNK(false, GDNC_C);
    q_ += GDNC_C * ldk; k_ += GDNC_C * ldk;
    v_ += GDNC_C * ldv; y_ += GDNC_C * ldv;
    beta_ += GDNC_C * Hvu; g_ += GDNC_C * Hvu;
  }
  if (t < T) {
    GDNC_CHUNK(true, (short)(T - t));
  }

  for (int kk = 0; kk < GDN_DK; kk += 8) {
    simdgroup_store(S_tile[kk / 8], o_state + kk, GDN_DK, ulong2(0, 0), true);
  }
}
#undef GDNC_C
