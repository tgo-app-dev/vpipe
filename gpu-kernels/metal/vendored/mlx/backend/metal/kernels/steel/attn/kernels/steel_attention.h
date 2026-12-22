// Copyright © 2024-25 Apple Inc.

#include "mlx/backend/metal/kernels/steel/attn/attn.h"

using namespace mlx::steel;

///////////////////////////////////////////////////////////////////////////////
// GEMM kernels
///////////////////////////////////////////////////////////////////////////////

constant bool align_Q [[function_constant(200)]];
constant bool align_K [[function_constant(201)]];

constant bool has_mask [[function_constant(300)]];
constant bool do_causal [[function_constant(301)]];
constant bool has_sinks [[function_constant(302)]];
// vpipe: BLOCK-SPARSE attention. The host supplies, per query block, the
// key blocks it may attend to; everything else is never loaded. Gated on
// a function constant so every existing instantiation compiles to
// exactly the code it did before -- the specialisation is resolved
// before codegen, so the branches below cost the dense kernels nothing.
// OPTIONAL BY CONSTRUCTION. Every other caller of this entry point in
// the tree -- eleven of them, across six DiTs, two encoders and an LM --
// sets 300..302 and stops there, so a new slot they do not know about
// must not be able to change what they get. Reading it through
// is_function_constant_defined makes "unset" mean false explicitly
// rather than relying on what an unset constant does, and leaves those
// call sites correct without being touched, which is a stronger
// statement than having audited them.
constant bool has_spans_set [[function_constant(303)]];
constant bool has_spans =
    is_function_constant_defined(has_spans_set) ? has_spans_set : false;

// vpipe: a FRAME MAP in place of the window's one range per frame -- a
// [num_frames x num_frames] byte table, nonzero where a query frame
// attends a key frame (MiniMax-H3's video token attention map). Only
// meaningful with has_spans: the same block list walks it and the same
// "every non-video row and key is dense" rule holds; what changes is the
// per-element test, which reads frame_map[qf * nf + kf] instead of the
// frame's [lo, hi]. `frame_map_row0` is the query rows' first row in the
// sequence (a band's start), added where qL_off would be: a banded
// forward binds one list for the whole sequence and offsets into it.
// Read through is_function_constant_defined: unset means false, so every
// caller that never heard of it is unchanged.
constant bool has_frame_map_set [[function_constant(312)]];
constant bool has_frame_map =
    is_function_constant_defined(has_frame_map_set) ? has_frame_map_set
                                                    : false;

// vpipe: PINNED FRAMES under the frame map (buffer 25: the pins' first
// row and count). A constant of its own so a frame map without pins is
// the code it was -- read inside the unrolled element test, the pins'
// row and key branches cost every masked dispatch ~30% (M5 Ultra, a
// 15 s clip's denoise 209 -> 269 s).
constant bool has_frame_pins_set [[function_constant(313)]];
constant bool has_frame_pins =
    has_frame_map && (is_function_constant_defined(has_frame_pins_set)
                          ? has_frame_pins_set
                          : false);

// vpipe: export this pass's online-softmax statistics, so a SECOND
// partial attention over a disjoint key set can be merged with it.
//
// Sol-Attn needs exactly that: the exact blocks run here at full steel
// throughput while the approximate ones are summarised elsewhere, and
// the two halves combine only if both report their running maximum and
// denominator. O is stored ALREADY divided by sum_score, so the merge
// multiplies it back -- nothing about the store changes.
//
// Read through is_function_constant_defined, like has_spans: every
// existing caller sets 200/201/301..303 and stops there, and unset must
// mean false EXPLICITLY rather than by luck.
constant bool export_ml_set [[function_constant(304)]];
constant bool export_ml =
    is_function_constant_defined(export_ml_set) ? export_ml_set : false;

// vpipe: a per-(query block, KEY) byte mask, which is what lets this
// kernel also run Sol-Attn's APPROXIMATE half.
//
// That half is an attention over the summary sequence -- one key per
// routing block -- from which the blocks the routing kept exact must be
// excluded, or they would be counted twice. The exclusion is decided
// per query block and per key, which is exactly the routing's own flag
// array, so nothing is materialised: `block_mask` IS that array, read
// as [H][params->NQ][params->kL] with a nonzero byte meaning EXCLUDE.
//
// A per-element mask (has_mask) would be [qL, kL] -- 50 million bytes a
// head at video geometry against the flag array's 100 thousand -- and a
// span list cannot say it at all, the CSR's unit being 16 keys where
// this decision is per key.
//
// A ROW WITH EVERY KEY EXCLUDED IS LEGITIMATE (tau low enough keeps
// every block) and produces max_score == finite_min, since that is both
// the initial value and what the mask writes. The caller reads that
// sentinel and drops the half; see sol_merge_ml_mma.
//
// The matrix-core kernel beside this one has carried the same constant
// at the same number since the Sol port; this is that path on the boxes
// without matrix cores, and the two are deliberately spelled the same
// so one driver drives both.
constant bool has_block_mask_set [[function_constant(305)]];
constant bool has_block_mask =
    is_function_constant_defined(has_block_mask_set) ? has_block_mask_set
                                                     : false;

struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};

struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};

struct SubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x - y;
  }
};

struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};

struct DivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x / y;
  }
};

// clang-format off
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int WM,
    int WN,
    typename MaskType = float,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant AttnParams* params [[buffer(4)]],
    const constant AttnMaskParams* mask_params [[buffer(5), function_constant(has_mask)]],
    const device MaskType* mask [[buffer(6), function_constant(has_mask)]],
    const device T* sinks [[buffer(7), function_constant(has_sinks)]],
    // vpipe block-sparse: qb_off[NQ + 1] indexes qb_blocks, which lists
    // the key BLOCK indices each query block visits, ascending.
    const device int* qb_off [[buffer(8), function_constant(has_spans)]],
    const device int* qb_blocks [[buffer(9), function_constant(has_spans)]],
    const constant AttnSpanParams* span_params
        [[buffer(10), function_constant(has_spans)]],
    // [num_frames] window bounds, inclusive, UNCLAMPED -- lo < 0 and
    // hi >= num_frames are how "nothing outside on that side" is said.
    const device int2* span_bounds
        [[buffer(11), function_constant(has_spans)]],
    // vpipe: [B, H, qL] each, this pass's per-row max and denominator.
    device float* ml_max [[buffer(12), function_constant(export_ml)]],
    device float* ml_sum [[buffer(13), function_constant(export_ml)]],
    // vpipe: [H, params->NQ, params->kL] bytes; nonzero EXCLUDES.
    const device uchar* block_mask
        [[buffer(14), function_constant(has_block_mask)]],
    // vpipe: has_frame_map's table and the query rows' first row.
    const device uchar* frame_map
        [[buffer(23), function_constant(has_frame_map)]],
    const constant int& frame_map_row0
        [[buffer(24), function_constant(has_frame_map)]],
    // vpipe: PINNED FRAMES under the frame map: {first row, count} of a
    // run of rows outside the video, each `tokens_per_frame` rows a
    // pseudo-frame nf + p of the table (whose stride is then nf + count).
    // {0, 0} where no pin follows its chunk.
    const constant int2& frame_pins
        [[buffer(25), function_constant(has_frame_pins)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) { // clang-format on

  // Pacifying compiler
  (void)lid;

  // Move to correct block
  ulong3 tidl{tid.x, tid.y, tid.z};

  Q += tidl.z * params->Q_strides[0] + // Batch
      tidl.y * params->Q_strides[1] + // Head
      tidl.x * BQ * params->Q_strides[2]; // Sequence

  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
  K += tidl.z * params->K_strides[0] + // Batch
      kv_head_idx * params->K_strides[1]; // Head

  V += tidl.z * params->V_strides[0] + // Batch
      kv_head_idx * params->V_strides[1]; // Head

  O += tidl.z * params->O_strides[0] + // Batch
      tidl.y * params->O_strides[1] + // Head
      tidl.x * BQ * params->O_strides[2]; // Sequence

  if (has_mask) {
    mask += tidl.z * mask_params->M_strides[0] + // Batch
        tidl.y * mask_params->M_strides[1]; // Head
  }

  // Prepare threadgroup memory
  constexpr short padQ = 16 / sizeof(T);
  constexpr short padK = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);

  constexpr short LDQ_tgp = BD + padQ;
  constexpr short LDK_tgp = BK + padK;
  constexpr short LDV_tgp = BD + padV;

  constexpr short tgp_mem_0 = (BK + padK) * (BD);
  constexpr short tgp_mem_1 = BK * (BD + padV);
  constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;

  threadgroup T Q_smem[BQ * (BD + padQ)];
  threadgroup T KV_smem[tgp_mem_s];

  threadgroup T* Qs = Q_smem;
  threadgroup T* Ks = KV_smem;
  threadgroup T* Vs = KV_smem;

  // Prepare block loaders
  using QBlockLoader = BlockLoaderT<
      /* typename T = */ T,
      /* short BROWS = */ BQ,
      /* short BCOLS = */ BD,
      /* short kDstStrRow = */ LDQ_tgp,
      /* short kDstStrCol = */ 1,
      /* short reduction_dim = */ 1,
      /* short tgp_size = */ WM * WN * 32>;

  // K is loaded in transposed
  using KBlockLoader = BlockLoaderT<
      /* typename T = */ T,
      /* short BROWS = */ BK,
      /* short BCOLS = */ BD,
      /* short kDstStrRow = */ 1,
      /* short kDstStrCol = */ LDK_tgp,
      /* short reduction_dim = */ 0,
      /* short tgp_size = */ WM * WN * 32>;

  using VBlockLoader = BlockLoaderT<
      /* typename T = */ T,
      /* short BROWS = */ BK,
      /* short BCOLS = */ BD,
      /* short kDstStrRow = */ LDV_tgp,
      /* short kDstStrCol = */ 1,
      /* short reduction_dim = */ 0,
      /* short tgp_size = */ WM * WN * 32>;

  QBlockLoader loader_q(
      Q, params->Q_strides[2], Qs, simd_group_id, simd_lane_id);
  KBlockLoader loader_k(
      K, params->K_strides[2], Ks, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(
      V, params->V_strides[2], Vs, simd_group_id, simd_lane_id);

  const AccumType scale = params->scale * M_LOG2E_F;

  // Prepare MMA tiles
  constexpr short kFragSize = 8; // MMAFrag size
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;

  constexpr int kNWarps = WM * WN;
  static_assert(
      BQ >= (kNWarps * kFragSize) && BQ % (kNWarps * kFragSize) == 0,
      "Each simdgroup must host atleast 1 simdgroup matrix along Q sequence.");

  // Q seq frags per warp
  constexpr int TQ = BQ / (kNWarps * kFragSize);
  // KV sequence frags (all warps load the same frags)
  constexpr int TK = BK / kFragSize;
  // HeadDim frags (all warps load the same frags)
  constexpr int TD = BD / kFragSize;

  static_assert(TQ == 1, "Check TQ");

  MMATile<AccumType, TQ, 1, MMAFrag_acc_t> Qtile;
  MMATile<AccumType, 1, TK, MMAFrag_acc_t> Ktile;
  MMATile<AccumType, TQ, TK, MMAFrag_acc_t> Stile;
  MMATile<AccumType, 1, 1, MMAFrag_acc_t> Vtile;
  MMATile<AccumType, TQ, TD, MMAFrag_acc_t> Otile;

  Otile.clear();

  // Prepare mma tile offsets
  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short tm = kFragSize * TQ * simd_group_id;

  const short Qs_offset = (tm + sm) * LDQ_tgp + sn;
  const short Ks_offset = sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + sn;

  constexpr short Qs_tile_stride = kFragSize;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Load Q blocks
  if (!align_Q && int(tid.x) == (params->NQ_aligned)) {
    loader_q.load_safe(short2(BD, params->qL_rem));
  } else {
    loader_q.load_unsafe();
  }

  // Init row reduction variables
  constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;

  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT] = {0};

  // Init to -Inf
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  if (has_sinks) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = M_LOG2E_F * static_cast<AccumType>(sinks[tidl.y]);
      sum_score[i] = 1;
    }
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;

  if (do_causal) {
    int q_max = (tid.x + 1) * BQ + params->qL_off;
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);

    int q_min = tid.x * BQ + params->qL_off;
    q_min = max(0, q_min);
    kb_min_causal = (q_min / BK);
  }

  // vpipe block-sparse: walk the query block's OWN list of key blocks
  // instead of all of them. `nvis` is how many it visits and `kb` is
  // which, so every position computed from `kb` below stays the real
  // column and the length/causal masking is untouched.
  int nvis = kb_lim;
  int vis_base = 0;
  int kb_prev = 0;
  if (has_spans) {
    // qb_stride == 0 is one list shared by every head; anything else
    // lays qb_off out as [H][NQ + 1]. See AttnSpanParams.
    const int qbi = int(tid.y) * span_params->qb_stride + int(tid.x);
    vis_base = qb_off[qbi];
    nvis = qb_off[qbi + 1] - vis_base;
  }

  // Loop over KV seq length
  for (int vi = 0; vi < nvis; vi++) {
    const int kb = has_spans ? qb_blocks[vis_base + vi] : vi;
    if (has_spans) {
      // The loaders start at block 0 and only ever move forward, so the
      // step is the gap since the last visited block -- kb itself on the
      // first iteration, which is how a query block whose window starts
      // late skips straight to it.
      loader_k.jump(kb - kb_prev);
      loader_v.jump(kb - kb_prev);
      kb_prev = kb;
    }
    // Load K block and apply scale
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!align_K && kb == (params->NK_aligned)) {
      loader_k.load_safe(short2(BD, params->kL_rem));
    } else {
      loader_k.load_unsafe();
    }

    // Do S = Q @ K.T
    Stile.clear();

    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
      simdgroup_barrier(mem_flags::mem_none);

      Qtile.template load<T, 1, 1, LDQ_tgp, 1>(
          &Qs[Qs_offset + dd * Qs_tile_stride]);
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(
          &Ks[Ks_offset + dd * Ks_tile_stride]);

      simdgroup_barrier(mem_flags::mem_none);

      tile_matmad(Stile, Qtile, Ktile, Stile);
    }

    // Apply scale in float32
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale;
    }

    // Mask out length sequence
    if (!align_K && kb == (params->NK_aligned)) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          short col_pos = sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            if ((col_pos + jj) >= params->kL_rem) {
              Stile.frag_at(i, j)[jj] = neg_inf;
            }
          }
        }
      }
    }

    // Mask out if causal
    if (do_causal && kb >= kb_min_causal) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        const int row_pos =
            tid.x * BQ + params->qL_off + tm + sm + (i * stile_t::kFragRows);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            if (row_pos < (col_pos + jj)) {
              Stile.frag_at(i, j)[jj] = neg_inf;
            }
          }
        }
      }
    }

    // vpipe block-sparse: the block list is rounded OUTWARD to whole
    // key blocks, so a block at a span's edge carries keys the mask
    // forbids. This is WindowMask::allows, element by element and in
    // closed form -- nothing is read but the frame's own [lo, hi].
    if (has_spans) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;

      const int vs = span_params->video_start;
      const int tpf = span_params->tokens_per_frame;
      const int nf = span_params->num_frames;
      const int anc = span_params->anchors;
      const int ve = vs + nf * tpf;
      // Pins (has_frame_map): frames nf.. of the table, rows [ps, pe).
      const int np = has_frame_pins ? frame_pins.y : 0;
      const int ps = has_frame_pins ? frame_pins.x : 0;
      const int pe = ps + np * tpf;
      const int nfa = nf + np;

      // The frame map's rows are the sequence's from frame_map_row0 on.
      const int row0 = has_frame_map ? frame_map_row0 : 0;
      // The key block's first and last columns: a block wholly inside the
      // video, every one of whose frames the row's frame attends, needs
      // no element test (the common case under a frame map).
      const int c_lo = kb * BK;
      const int c_hi = c_lo + BK - 1;
      const bool k_video = c_lo >= vs && c_hi < ve && tpf > 0;

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        const int row_pos = tid.x * BQ + params->qL_off + row0 + tm + sm +
                            (i * stile_t::kFragRows);
        const bool q_video = row_pos >= vs && row_pos < ve && tpf > 0;
        const bool q_pin =
            has_frame_pins && row_pos >= ps && row_pos < pe;
        // A query row outside the video block is dense both ways, and so
        // is every row past the sequence -- those are already -inf from
        // the length mask and must not be revived here. A pinned frame's
        // rows are the frame map's (has_frame_map only: np is 0 else).
        if (!q_video && !q_pin) { continue; }
        int qf = q_pin ? nf + (row_pos - ps) / tpf : (row_pos - vs) / tpf;
        if (!q_pin) { qf = qf < 0 ? 0 : (qf > nf - 1 ? nf - 1 : qf); }
        if (has_frame_map) {
          const device uchar* fm = frame_map + size_t(qf) * size_t(nfa);
          if (k_video) {
            bool all = true;
            for (int kf = (c_lo - vs) / tpf; kf <= (c_hi - vs) / tpf; ++kf) {
              all = all && fm[kf] != 0;
            }
            if (all) { continue; }
          }
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < stile_t::kTileCols; j++) {
            const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
              const int c = col_pos + jj;
              // One division whichever region: a pinned frame's key is
              // frame nf + its offset in [ps, pe).
              const bool iv = c >= vs && c < ve;
              if (!iv && !(has_frame_pins && c >= ps && c < pe)) {
                continue;                          // a global key: dense
              }
              const int kf = (c - (iv ? vs : ps)) / tpf + (iv ? 0 : nf);
              if (fm[kf] == 0) {
                Stile.frag_at(i, j)[jj] = neg_inf;
              }
            }
          }
          continue;
        }
        const int2 b = span_bounds[qf];
        const bool q_anchor = (qf == 0) || (qf == nf - 1);
        // Anchor ROWS see everything, so the whole row is already right.
        if (((anc & 2) != 0) && q_anchor) { continue; }

        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            const int c = col_pos + jj;
            if (c < vs || c >= ve) { continue; }   // a global key: dense
            const int kf = (c - vs) / tpf;
            bool ok = (kf >= b.x && kf <= b.y);
            if (!ok && ((anc & 1) != 0)) {
              ok = (kf == 0) || (kf == nf - 1);
            }
            if (!ok) { Stile.frag_at(i, j)[jj] = neg_inf; }
          }
        }
      }
    }

    // vpipe: the routing's own exclusion, per query block and per key.
    // Column-only -- every row of this query block obeys the same flag
    // row -- so the row index never enters it, and the length mask
    // above is repeated here because a key past kL has no flag byte.
    if (has_block_mask) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;

      const device uchar* brow =
          block_mask + (size_t(tid.y) * size_t(params->NQ) + size_t(tid.x)) *
                           size_t(params->kL);

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            const int c = col_pos + jj;
            if (c >= params->kL || brow[c] != 0) {
              Stile.frag_at(i, j)[jj] = neg_inf;
            }
          }
        }
      }
    }

    // Other masking as needed
    if (has_mask) {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      constexpr auto neg_inf = Limits<selem_t>::finite_min;

      constexpr bool is_bool = is_same_v<MaskType, bool>;
      using melem_t = typename metal::conditional_t<is_bool, bool, selem_t>;

      using MMAFrag_mask_t = BaseMMAFrag<melem_t, kFragSize, kFragSize>;
      using frag_t = typename MMAFrag_mask_t::frag_type;

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        const int row_pos = tid.x * BQ + tm + sm + (i * stile_t::kFragRows);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);

          frag_t mfrag;

          MMAFrag_mask_t::load_safe(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              params->qL,
              params->kL,
              row_pos,
              col_pos);

          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              Stile.frag_at(i, j)[jj] =
                  mfrag[jj] ? Stile.frag_at(i, j)[jj] : neg_inf;
            } else {
              Stile.frag_at(i, j)[jj] += M_LOG2E_F * selem_t(mfrag[jj]);
            }
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load V blocks
    if (!align_K && kb == (params->NK_aligned)) {
      loader_v.load_safe(short2(BD, params->kL_rem));
    } else {
      loader_v.load_unsafe();
    }

    // Do softmax

    // Temp variables
    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    // Row max
    Stile.template row_reduce<MaxOp>(new_max);

    // exp(Si - rowmax(Si))
    Stile.template row_bin_op<ExpSubOp>(new_max);

    // Factor exp(rowmax(Si) - rowmax(Si-1))
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
    }

    // Save max for next iteration
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = new_max[i];
    }

    // Row Sum
    AccumType sum_score_tmp[kRowsPT] = {0};
    Stile.template row_reduce<SumOp>(sum_score_tmp);

    // Update norm
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i];
    }

    // Update O
    Otile.template row_bin_op<MulOp>(factor);

    // Load V into registers
    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TD; id++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          if constexpr (BD >= 128) {
            simdgroup_barrier(mem_flags::mem_none);
          }

          const short kk = ik * kFragSize;
          const short dd = id * kFragSize;

          Vtile.template load<T, 1, 1, LDV_tgp, 1>(
              &Vs[Vs_offset + kk * LDV_tgp + dd]);

          if constexpr (BD >= 128) {
            simdgroup_barrier(mem_flags::mem_none);
          }

          MMAFrag_acc_t::mma(
              Otile.frag_at(iq, id),
              Stile.frag_at(iq, ik),
              Vtile.frag_at(0, 0),
              Otile.frag_at(iq, id));
        }
      }
    }

    // Prepare for next iteration. The sparse path jumps at the TOP
    // instead, because the gap is a property of the block it is about to
    // read and not of the one it has just finished.
    if (!has_spans) {
      loader_k.next();
      loader_v.next();
    }
  }

  // vpipe: the statistics, BEFORE the normalize consumes them.
  //
  // Four lanes share a row after row_reduce and all four hold the same
  // reduced value, so one of them writes: sn is the fragment COLUMN and
  // is 0 for exactly one lane of each row.
  if (export_ml) {
    if (sn == 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        const int row = int(tid.x) * BQ + tm + sm + i * kFragSize;
        if (row < params->qL) {
          const size_t o =
              (size_t(tid.z) * params->H + size_t(tid.y)) * params->qL + row;
          ml_max[o] = float(max_score[i]);
          ml_sum[o] = float(sum_score[i]);
        }
      }
    }
  }

  // Normalize output.
  //
  // vpipe: A ROW THAT ATTENDED NOTHING IS ZERO, exactly as in the NAX
  // kernel -- see the note there. Dividing by infinity rather than by the
  // untouched 0 makes that row 0 whatever the tile holds (nothing, on a
  // span list; the masked keys' average, on the per-key mask).
  AccumType divisor[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    const bool empty =
        sum_score[i] == 0 ||
        (has_block_mask && max_score[i] == Limits<AccumType>::finite_min);
    divisor[i] = empty ? Limits<AccumType>::max : sum_score[i];
  }
  Otile.template row_bin_op<DivOp>(divisor);
  threadgroup_barrier(mem_flags::mem_none);

  // Store results
  O += (tm + sm) * params->O_strides[2] + sn;

  if (!align_Q && int(tid.x) == (params->NQ_aligned)) {
    auto dst_tile_dims = short2(BD - sn, params->qL_rem - (tm + sm));

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;

    Otile.template store_safe<T, 1, 1>(O, params->O_strides[2], dst_tile_dims);
  } else {
    Otile.template store<T, 1, 1>(O, params->O_strides[2]);
  }
}
