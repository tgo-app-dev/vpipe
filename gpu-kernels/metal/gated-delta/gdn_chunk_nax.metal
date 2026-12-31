// gdn_chunk_nax.metal -- the gated-DeltaNet PREFILL recurrence in chunks
// of 16 rows on the matrix cores (M5+). A port of MLX's
// gated_delta_fused_nax (mlx/backend/metal/kernels/gated_delta_update_nax.h,
// Copyright (c) 2026 Apple Inc., MIT), inference half only: the vjp's
// state / chunk caches are gone.
//
// Per chunk of C = 16 rows and a simdgroup's 16 dv rows of the state S
// [Dv, Dk] (kept in registers, f32): gamma = cumsum(log g), the WY form
// T = (I + diag(beta) tril(K K^T, -1))^-1 by a masked Neumann series with
// one residual correction (arXiv 2606.06034), then
//   delta = T diag(beta) V - diag(e^gamma) T diag(beta) K S^T
//   y     = diag(e^gamma) Q S^T + (tril(Q K^T) * e^(gamma_i - gamma_j)) delta
//   S     = e^gamma_C S + (delta * e^(gamma_C - gamma_i))^T K
// -- the recurrence's algebra, NOT its rounding: the output is not the
// recurrent step's bit for bit. A verify's rows must stay decode rows, so
// only a prefill takes it.
//
// Buffers are the recurrent step's (qwen3_5_gated_delta_step_*):
//   0 q [T, Hk, 128]  1 k [T, Hk, 128]  2 v [T, Hv, 128]   (element type)
//   3 g [T, Hv] f32 (the decay, linear)  4 beta [T, Hv] f32
//   5 state_in [Hv, 128, 128] f32  6 y [T, Hv, 128]  7 state_out
//   8 T  9 Hk (negative: v-head h reads k-head h % |Hk|)  10 Hv
// state_in may be state_out: a simdgroup reads its 16 rows first and
// writes them last, and no other simdgroup touches them.
// Dispatch {32, 128 / 16, Hv}, threadgroup {32, 4, 1}.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "mlx/backend/metal/kernels/gated_delta_nax_ops.h"

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif

using namespace metal;

// The matrix units read an f32 operand at about 11 significant bits. The
// sequence's q / k / v are f16 / bf16 and so exact there; a computed
// operand (the state, delta, the WY inverse) is split x = hi + lo, hi its
// top 11 bits, and multiplied twice (three products where both operands
// are computed). SP picks which:
//   1 the state in K S^T and Q S^T   2 delta in the state's update
//   4 Q K^T and delta in the output  8 Tinv in W S and U
//   16 with 2: the update's low part in a second pass over K (2 alone
//      held both parts live through the loop and cost 1.1 ms a layer)
template <typename Tile>
static inline void gdnc_split_(thread const Tile& x, thread Tile& hi,
                               thread Tile& lo)
{
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < Tile::kElemsPerTile; i++) {
    const float v = x.elems()[i];
    const float h = as_type<float>(as_type<uint>(v) & 0xffffe000u);
    hi.elems()[i] = h;
    lo.elems()[i] = v - h;
  }
}

template <typename InT, int Dk, int Dv, int C, int SP>
static inline void gdn_chunk_nax_impl(
    const device InT* q, const device InT* k, const device InT* v,
    const device float* g, const device float* beta,
    const device float* state_in, device InT* y, device float* state_out,
    const int T, const int Hk_arg, const int Hv,
    uint3 tpig, uint3 tpit, uint thread_index_in_simdgroup,
    threadgroup float* gamma_all)
{
  const int Hk = Hk_arg < 0 ? -Hk_arg : Hk_arg;
  const uint n = tpig.z;
  const int hv_idx = (int)n;
  const int hk_idx = Hk_arg < 0 ? hv_idx % Hk : hv_idx / (Hv / Hk);

  const int dv_idx = (int)tpig.y * 16;
  const short sg_id = (short)tpit.y;   // 0..3

  const ushort simd_lane_id = (ushort)thread_index_in_simdgroup;
  const short qid = simd_lane_id >> 2;
  const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));

  auto g_ = g;
  auto q_ = q + hk_idx * Dk;
  auto k_ = k + hk_idx * Dk;
  y += hv_idx * Dv;
  auto v_ = v + hv_idx * Dv;
  auto beta_ = beta;

  auto i_state = state_in + ((size_t)n * Dv + dv_idx) * Dk;
  auto o_state = state_out + ((size_t)n * Dv + dv_idx) * Dk;

  threadgroup float* gamma = gamma_all + sg_id * C;

  float beta_fm[2];

  mlx::steel::NAXTile<float, 1, Dk / 16> S_tile;
  S_tile.load(i_state, Dk);

  mlx::steel::NAXTile<float, 1, 2> K_tile, Q_tile;
  mlx::steel::NAXTile<float, 1, 1> V_tile, U_tile, KS_tile, WS_tile;
  mlx::steel::NAXTile<float, 1, 1> delta_tile, tmp_tile, QKt_tile, out_tile;
  mlx::steel::NAXTile<float, 1, 1> Tinv_tile, E_tile, E2_tile;
  mlx::steel::NAXTile<float, 1, 1> KKtK_tile, KKt_tile;

  mlx::steel::NAXTile<float, 1, 1> I_tile;
  STEEL_PRAGMA_UNROLL
  for (short _i = 0; _i < decltype(I_tile)::kElemsPerFrag; _i++) {
    const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i); // {fn, fm}
    AT_NAX(I_tile, _i) = (_c.x == _c.y) ? 1.0f : 0.0f;
  }
  mlx::steel::NAXTile<float, 1, 1> TMP_tile;

  const int ldk = Dk * Hk, ldv = Dv * Hv;

  auto process_chunk = [&](const short valid_rows, auto bounded_tag)
      __attribute__((always_inline)) {
    constexpr bool B = decltype(bounded_tag)::value;

    auto load_seq = [&](thread auto& tile, auto src, int ld) {
      if constexpr (B) {
        tile.load_rows(src, ld, valid_rows);
      } else {
        tile.load(src, ld);
      }
    };

    float g_val = (thread_index_in_simdgroup < (uint)valid_rows)
        ? metal::fast::log(metal::max(
              float(g_[thread_index_in_simdgroup * Hv + hv_idx]), 1e-6f))
        : 0.0f;

    const float gamma_val = simd_prefix_inclusive_sum(g_val);
    if (thread_index_in_simdgroup < C) {
      gamma[thread_index_in_simdgroup] = gamma_val;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    beta_fm[0] = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;
    const short fm1 = fm + mlx::steel::BaseNAXFrag::kElemRowsJump;
    beta_fm[1] = (fm1 < valid_rows) ? beta_[fm1 * Hv + hv_idx] : 0.0f;

    KKt_tile.clear();
    KS_tile.clear();
    QKt_tile.clear();
    tmp_tile.clear();
    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(K_tile, k_ + kk, ldk);
      MMA16x16x32(KKt_tile, 0, K_tile, false, 0, K_tile, true, 0);
      load_seq(Q_tile, q_ + kk, ldk);
      MMA16x16x32(QKt_tile, 0, Q_tile, false, 0, K_tile, true, 0);
      if constexpr ((SP & 1) != 0) {
        mlx::steel::NAXTile<float, 1, 2> Sp, Sh, Sl;
        Sp.frag_at(0, 0) = S_tile.frag_at(0, kk / 16);
        Sp.frag_at(0, 1) = S_tile.frag_at(0, kk / 16 + 1);
        gdnc_split_(Sp, Sh, Sl);
        MMA16x16x32(KS_tile, 0, K_tile, false, 0, Sh, true, 0);
        MMA16x16x32(KS_tile, 0, K_tile, false, 0, Sl, true, 0);
        MMA16x16x32(tmp_tile, 0, Q_tile, false, 0, Sh, true, 0);
        MMA16x16x32(tmp_tile, 0, Q_tile, false, 0, Sl, true, 0);
      } else {
        MMA16x16x32(KS_tile, 0, K_tile, false, 0, S_tile, true, kk / 16);
        MMA16x16x32(tmp_tile, 0, Q_tile, false, 0, S_tile, true, kk / 16);
      }
    }

    KKtK_tile = KKt_tile;
    SCALE_TRIEQ_NAX1(KKtK_tile, beta_fm);

    // Tinv = (I + A)^-1, A = KKtK_tile: T0 = I - A + A^2 - A^3 (masked to
    // the band where row - col <= 3), then one residual correction.
    SUB_NAX(Tinv_tile, I_tile, KKtK_tile);
    STEEL_PRAGMA_UNROLL
    for (int step = 0; step < 2; step++) {
      MM16x16x16(TMP_tile, 0, KKtK_tile, false, 0, Tinv_tile, false, 0);
      SUB_NAX(Tinv_tile, I_tile, TMP_tile);
    }
    STEEL_PRAGMA_UNROLL
    for (short _i = 0; _i < decltype(Tinv_tile)::kElemsPerFrag; _i++) {
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i); // {fn, fm}
      if (_c.y - _c.x > 3) {
        AT_NAX(Tinv_tile, _i) = 0.0f;
      }
    }

    // Residual E = I - (I + A) T0; T = T0 (I + E + E^2).
    TMP_tile = Tinv_tile;
    MMA16x16x16(TMP_tile, 0, KKtK_tile, false, 0, Tinv_tile, false, 0);
    SUB_NAX(E_tile, I_tile, TMP_tile);
    MM16x16x16(E2_tile, 0, E_tile, false, 0, E_tile, false, 0);
    TMP_tile = Tinv_tile;
    MMA16x16x16(TMP_tile, 0, Tinv_tile, false, 0, E_tile, false, 0);
    Tinv_tile = TMP_tile;
    MMA16x16x16(Tinv_tile, 0, TMP_tile, false, 0, E2_tile, false, 0);

    // WS = diag(e^gamma) Tinv (diag(beta) K S^T)
    SCALE_BETA_NAX(KS_tile, beta_fm)
    if constexpr ((SP & 8) != 0) {
      mlx::steel::NAXTile<float, 1, 1> Th, Tl, Kh, Kl;
      gdnc_split_(Tinv_tile, Th, Tl);
      gdnc_split_(KS_tile, Kh, Kl);
      MM16x16x16(WS_tile, 0, Th, false, 0, Kh, false, 0)
      MMA16x16x16(WS_tile, 0, Th, false, 0, Kl, false, 0)
      MMA16x16x16(WS_tile, 0, Tl, false, 0, Kh, false, 0)
    } else {
      MM16x16x16(WS_tile, 0, Tinv_tile, false, 0, KS_tile, false, 0)
    }
    SCALE_ROW_NAX(WS_tile, gamma)

    SCALE_TRI_NAX(Tinv_tile, gamma)
    load_seq(V_tile, v_ + dv_idx, ldv);
    SCALE_BETA_NAX(V_tile, beta_fm);
    if constexpr ((SP & 8) != 0) {
      mlx::steel::NAXTile<float, 1, 1> Th, Tl, Vh, Vl;
      gdnc_split_(Tinv_tile, Th, Tl);
      gdnc_split_(V_tile, Vh, Vl);
      MM16x16x16(U_tile, 0, Th, false, 0, Vh, false, 0)
      MMA16x16x16(U_tile, 0, Th, false, 0, Vl, false, 0)
      MMA16x16x16(U_tile, 0, Tl, false, 0, Vh, false, 0)
    } else {
      MM16x16x16(U_tile, 0, Tinv_tile, false, 0, V_tile, false, 0)
    }

    SUB_NAX(delta_tile, U_tile, WS_tile)
    SCALE_ROW_NAX(tmp_tile, gamma);

    SCALE_TRI_NAX(QKt_tile, gamma)
    out_tile = tmp_tile;
    if constexpr ((SP & 4) != 0) {
      mlx::steel::NAXTile<float, 1, 1> Ah, Al, Dh, Dl;
      gdnc_split_(QKt_tile, Ah, Al);
      gdnc_split_(delta_tile, Dh, Dl);
      MMA16x16x16(out_tile, 0, Ah, false, 0, Dh, false, 0);
      MMA16x16x16(out_tile, 0, Ah, false, 0, Dl, false, 0);
      MMA16x16x16(out_tile, 0, Al, false, 0, Dh, false, 0);
    } else {
      MMA16x16x16(out_tile, 0, QKt_tile, false, 0, delta_tile, false, 0);
    }

    STEEL_PRAGMA_UNROLL
    for (short _i = 0; _i < decltype(out_tile)::kElemsPerFrag; _i++) {
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i); // {fn, fm}
      if (_c.y < valid_rows) {
        y[_c.y * ldv + dv_idx + _c.x] =
            static_cast<InT>(AT_NAX(out_tile, _i));
      }
    }

    SCALE_NAX(S_tile, metal::fast::exp(gamma[C - 1]));

    SCALE2_NAX(delta_tile, gamma);
    if constexpr ((SP & 16) != 0) {
      // the low part in a pass of its own over K (fewer live registers)
      mlx::steel::NAXTile<float, 1, 1> dl;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(dl)::kElemsPerTile; i++) {
        const float x = delta_tile.elems()[i];
        const float h = as_type<float>(as_type<uint>(x) & 0xffffe000u);
        delta_tile.elems()[i] = h;
        dl.elems()[i] = x - h;
      }
      for (int kk = 0; kk < Dk; kk += 32) {
        load_seq(K_tile, k_ + kk, ldk);
        MMA16x32x16(S_tile, kk / 16, dl, true, 0, K_tile, false, 0);
      }
      for (int kk = 0; kk < Dk; kk += 32) {
        load_seq(K_tile, k_ + kk, ldk);
        MMA16x32x16(S_tile, kk / 16, delta_tile, true, 0, K_tile, false, 0);
      }
    } else {
      mlx::steel::NAXTile<float, 1, 1> dh, dl;
      if constexpr ((SP & 2) != 0) { gdnc_split_(delta_tile, dh, dl); }
      for (int kk = 0; kk < Dk; kk += 32) {
        load_seq(K_tile, k_ + kk, ldk);
        if constexpr ((SP & 2) != 0) {
          MMA16x32x16(S_tile, kk / 16, dh, true, 0, K_tile, false, 0);
          MMA16x32x16(S_tile, kk / 16, dl, true, 0, K_tile, false, 0);
        } else {
          MMA16x32x16(S_tile, kk / 16, delta_tile, true, 0, K_tile, false,
                      0);
        }
      }
    }
  };

  int t = 0;
  for (; t + C <= T; t += C) {
    process_chunk(C, metal::false_type{});
    q_ += C * ldk;
    k_ += C * ldk;
    v_ += C * ldv;
    beta_ += C * Hv;
    y += C * ldv;
    g_ += C * Hv;
  }
  if (t < T) {
    process_chunk(short(T - t), metal::true_type{});
  }

  S_tile.store(o_state, Dk);
}

#define GDNC_NAX_ENTRY(NAME, SP)                                           \
  [[kernel]] void NAME(                                                     \
      const device VPIPE_ELT* q [[buffer(0)]],                             \
      const device VPIPE_ELT* k [[buffer(1)]],                             \
      const device VPIPE_ELT* v [[buffer(2)]],                             \
      const device float* g [[buffer(3)]],                                 \
      const device float* beta [[buffer(4)]],                              \
      const device float* state_in [[buffer(5)]],                          \
      device VPIPE_ELT* y [[buffer(6)]],                                   \
      device float* state_out [[buffer(7)]],                               \
      constant int& T [[buffer(8)]], constant int& Hk [[buffer(9)]],       \
      constant int& Hv [[buffer(10)]],                                     \
      uint3 tpig [[thread_position_in_grid]],                              \
      uint3 tpit [[thread_position_in_threadgroup]],                       \
      uint silid [[thread_index_in_simdgroup]]) {                          \
    threadgroup float gamma_all[16 * 4];                                   \
    gdn_chunk_nax_impl<VPIPE_ELT, 128, 128, 16, SP>(                       \
        q, k, v, g, beta, state_in, y, state_out, T, Hk, Hv, tpig, tpit,   \
        silid, gamma_all);                                                 \
  }

// The model's: the WY inverse and the output's products split (MEASURED
// M5 Ultra, 4096 rows: y 4.2e-4 / state 4.2e-4 from f64 in f16, the
// recurrent step's 2.1e-4 / 9e-8; 1.41 ms a layer at Hv 32 against the
// step's best 1.96, 1.44 at Hv 48 against 2.71). The A/B arms, picked by
// VPIPE_QWEN_GDN_CHUNK_SP: _s0 MLX's own (nothing split: 1.1e-3 / 7.8e-4,
// 1.39 / 1.42 ms) and _s29 every computed operand (2.1e-4 / 4.1e-5, the
// step's output; 1.83 / 1.81 ms).
GDNC_NAX_ENTRY(qwen3_5_gated_delta_chunk16_nax, 12)
GDNC_NAX_ENTRY(qwen3_5_gated_delta_chunk16_nax_s0, 0)
GDNC_NAX_ENTRY(qwen3_5_gated_delta_chunk16_nax_s29, 29)
