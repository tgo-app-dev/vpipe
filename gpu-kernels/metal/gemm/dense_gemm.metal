// dense_gemm.metal -- plain (non-quantized) f16 GEMM with optional bias,
// for the Qwen3-VL vision tower whose Linear weights are dense bf16/f16
// (the text path's affine_qmm/qmv handle the 4-bit quantized case). HF
// nn.Linear stores weight as [N, K], so we compute
//   y[m, n] = bias[n] + sum_k x[m, k] * W[n, k]
// i.e. x @ W^T. Classic shared-memory tiled GEMM (TILE x TILE output
// block, TILE-deep K steps), f16 storage with f32 accumulation. Tails in
// M/N/K handled by zero-padding the staged tiles. Correctness-first (not
// steel-tuned); the vision tower is not yet the perf-critical path.
//
//   0:x[M,K] half  1:W[N,K] half  2:bias[N] half  3:y[M,N] half(out)
//   4:M  5:N  6:K  7:has_bias(int, 0/1)
// grid (N, M, 1) padded to TILE; threadgroup (TILE, TILE, 1).

#include <metal_stdlib>
using namespace metal;

// Element type: half by default; -DVPIPE_ELT=bfloat builds the bf16
// variant metallib (dense_gemm_bf16). Accumulation stays f32 (the steel
// BlockMMA accumulates in fp32 regardless), so the bf16 path is as
// accurate as f16. Function names keep the "_f16" label (a legacy tag,
// matching rms_norm/sdpa/etc.); the loader picks the right metallib.
#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif

#define DG_TILE 16

kernel void dense_gemm_bias_f16(
    const device VPIPE_ELT* x    [[buffer(0)]],
    const device VPIPE_ELT* W    [[buffer(1)]],
    const device VPIPE_ELT* bias [[buffer(2)]],
    device VPIPE_ELT*       y    [[buffer(3)]],
    constant int&      M    [[buffer(4)]],
    constant int&      N    [[buffer(5)]],
    constant int&      Kd   [[buffer(6)]],
    constant int&      has_bias [[buffer(7)]],
    uint3 tpit [[thread_position_in_threadgroup]],
    uint3 tgig [[threadgroup_position_in_grid]])
{
  threadgroup VPIPE_ELT As[DG_TILE][DG_TILE];
  threadgroup VPIPE_ELT Bs[DG_TILE][DG_TILE];
  const int tx = (int)tpit.x;
  const int ty = (int)tpit.y;
  const int m = (int)tgig.y * DG_TILE + ty;   // output row
  const int n = (int)tgig.x * DG_TILE + tx;   // output col

  float acc = 0.0f;
  for (int k0 = 0; k0 < Kd; k0 += DG_TILE) {
    // As[ty][tx] = x[m, k0+tx]; Bs[ty][tx] = W[n_of_tx, k0+ty].
    const int ax = k0 + tx;
    // 64-bit row offsets: for a VAE-decode conv-GEMM the im2col operand x[M,Kd]
    // has M*Kd > 2^32 once the output area passes ~1.86M px at Kd=9*256 (M =
    // Hout*Wout, e.g. 2048x1536 -> 3.15M*2304 = 7.26G), which a uint index wraps.
    As[ty][tx] = (m < M && ax < Kd) ? x[(ulong)m * Kd + ax] : (VPIPE_ELT)0;
    const int bn = (int)tgig.x * DG_TILE + ty;   // the W-row this slot feeds
    const int bk = k0 + tx;
    Bs[ty][tx] = (bn < N && bk < Kd) ? W[(ulong)bn * Kd + bk] : (VPIPE_ELT)0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < DG_TILE; ++t) {
      // x[m, k0+t] = As[ty][t]; W[n, k0+t] = Bs[tx][t].
      acc += (float)As[ty][t] * (float)Bs[tx][t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (m < M && n < N) {
    if (has_bias) { acc += (float)bias[n]; }
    y[(ulong)m * N + n] = (VPIPE_ELT)acc;
  }
}

// ===================================================================
// Steel MMA dense GEMM -- the fast path. y[M,N] = x[M,K] @ W[N,K]^T + bias
// (HF nn.Linear stores W as [N,K], so this is x @ W^T). Reuses MLX's
// vendored steel BlockMMA + BlockLoader, the same machinery
// affine_qmm_steel uses for the 4/8-bit path, minus the dequant (a plain
// BlockLoader for W instead of QuantizedBlockLoader). Far faster than the
// scalar dense_gemm_bias_f16 above (kept as a fallback). Bias is folded
// into the f32 accumulator via apply_epilogue (a [1,N] row broadcast,
// ldc=0/fdc=1) BEFORE the single store-rounding to half -- so the result
// is as accurate as the scalar path, no extra pass.
//
//   0:x[M,K] 1:W[N,K] 2:bias[N] 3:y[M,N] (half)  4:K 5:N 6:M 7:has_bias
// threadgroup (32, WN, WM) = (32,2,2); grid threadgroups
// (ceil(N/32), ceil(M/32), 1). Assumes K % 32 == 0 (all vision/audio
// Linear K are multiples of 32); M/N tails are handled in-kernel.
// ===================================================================

#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif
#define MLX_MTL_CONST static constant constexpr const
#define SIMD_SIZE 32

// steel mma.h has a complex64_t BlockMMA specialization (unused here but
// must parse); complex.h references their bfloat16_t wrapper for an unused
// ctor -- alias it to the native type (we never touch bf16 or complex).
typedef bfloat bfloat16_t;
#include "mlx/backend/metal/kernels/complex.h"
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"

// The _acc16 entry points run the simdgroup MMA in half (FP16 pipe). In the
// bf16-flavor build (VPIPE_ELT=bfloat) they degrade to f32 accumulate --
// bfloat and half fragments don't interconvert in MSL, and nothing routes a
// bf16 _acc16 -- so the entries still compile in both metallibs.
typedef metal::conditional<
    metal::is_same<VPIPE_ELT, bfloat>::value, float, half>::type
    VPIPE_ACC16_T;

// Binary epilogue: add a (broadcast) bias element to the f32 accumulator.
// acc * s + c. The ACC path's epilogue when the caller scales its update
// -- a runtime LoRA's strength, which has to be changeable per forward
// without rebuilding the factors (they belong to the adapter; the
// strength belongs to the request).
struct ScaleAddEpilogue {
  float s;
  template <typename AccumT, typename CT>
  METAL_FUNC AccumT apply(AccumT x, CT c) const {
    return static_cast<AccumT>(static_cast<float>(x) * s) +
           static_cast<AccumT>(c);
  }
};

struct BiasAddEpilogue {
  template <typename AccumT, typename CT>
  METAL_FUNC AccumT apply(AccumT x, CT c) const {
    return x + static_cast<AccumT>(c);
  }
};

// max(x, 0) on the fp32 accumulator, before the one store rounds it.
struct ReluEpilogue {
  template <typename AccumT>
  METAL_FUNC AccumT apply(AccumT x) const {
    return max(x, static_cast<AccumT>(0));
  }
};

// SiLU on the fp32 accumulator (RelayVSR's decoder: its frame encoder's
// convs are nn.Conv2d then nn.SiLU).
struct SiluEpilogue {
  template <typename AccumT>
  METAL_FUNC AccumT apply(AccumT x) const {
    return x / (static_cast<AccumT>(1) + metal::exp(-x));
  }
};

// The EXACT GELU, x Phi(x), on the fp32 accumulator -- erf by Abramowitz
// and Stegun 7.1.26 (|error| < 1.5e-7) -- before the one rounding store:
// a ViT's fc1 + nn.GELU() in one pass (SAM 3's), the hidden rows never
// written unactivated.
METAL_FUNC float gelu_erf_f32(float v)
{
  const float x = v * 0.70710678118654752f;
  const float p = 0.3275911f;
  const float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f,
              a4 = -1.453152027f, a5 = 1.061405429f;
  const float sg = x < 0.0f ? -1.0f : 1.0f;
  const float ax = metal::fabs(x);
  const float t = 1.0f / (1.0f + p * ax);
  const float e =
      1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t *
                 metal::exp(-ax * ax);
  return 0.5f * v * (1.0f + sg * e);
}
struct GeluErfEpilogue {
  template <typename AccumT>
  METAL_FUNC AccumT apply(AccumT x) const {
    return static_cast<AccumT>(gelu_erf_f32(static_cast<float>(x)));
  }
};

// LeakyReLU(0.2) on the fp32 accumulator (RIFE's IFNet: every conv's
// activation is nn.LeakyReLU(0.2)).
struct LeakyRelu02Epilogue {
  template <typename AccumT>
  METAL_FUNC AccumT apply(AccumT x) const {
    return x >= static_cast<AccumT>(0) ? x : x * static_cast<AccumT>(0.2f);
  }
};

// CAUSAL: 0 = dense (default). 1 = QK (scores[query,key]): skip a whole tile
// when its smallest key column (y_col) is above the block's largest query
// (q_offset+y_row+BM-1) -- those columns are masked away by the downstream
// causal softmax, so the never-written output is never read. 2 = PV
// (out[query,D], contraction over keys): P[r,j]=0 for keys j>q_offset+r, so
// cap the K-loop at the block's last query (rounded up to BK). Both halve the
// strictly-upper-triangle work the materialized global path otherwise wastes.
//
// window > 0 adds the TRAILING-window lower bound (Gemma-4 sliding layers):
// query q attends keys [q_offset+q-window+1, q_offset+q]. QK also skips tiles
// fully BELOW the window; PV also starts the contraction at the band's lowest
// key (rounded down to BK). With window <= 0 the band has no lower bound (pure
// causal == the global path). Net: O(n*window) banded work, not O(n^2).
// AccumT: the simdgroup-MMA element type. float (default) widens every
// fragment and runs on the FP32 pipe; half keeps the multiply-accumulate on
// the FP16 pipe, which only pays where the f16 matrix rate exceeds f32.
// MEASURED on M4 Pro (dg_mma_rate probes below): f16 == f32 rate (~10.1 vs
// 10.4 TFLOP/s), so _acc16 entries are perf-neutral there and stay behind
// an accuracy-verified opt-in.
template <
    typename T,
    const bool aligned_N,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32,
    const int CAUSAL = 0,
    typename AccumT = float,
    // ACC folds the EXISTING y into the accumulator before the store, so
    // the tile computes y += x @ W^T. It rides the same epilogue the bias
    // uses, with y read as a full [BM, BN] block (ldc = N) rather than a
    // broadcast row -- one extra load per output element and no extra
    // buffer. A runtime LoRA needs exactly this: its second factor has to
    // land ON TOP of the base projection, and materializing the delta in
    // its own [M, N] buffer would cost 817 MB at H3's qkv width.
    const bool ACC = false,
    // BAND reads x as a WINDOW of a wider matrix: x is [M, ldx] and the
    // tile at output column y_col contracts over columns
    // [p*K, p*K + K) of it, p = (y_col / band_group) % band_parts. It is
    // how a runtime LoRA whose output rows belong to SEVERAL adapters
    // (q, k, v fused into one projection) runs its second factor without
    // a block-diagonal B: each output row has only its own part's rank
    // to contract over, so B is stored [N, K] with no zeros and the tile
    // picks the matching window of t = x A^T. The caller guarantees a
    // BN-wide tile never straddles a group (band_group % BN == 0).
    const bool BAND = false,
    // RELU applies max(., 0) to the accumulator after the bias, before
    // the one rounding store: a 1x1 conv followed by a ReLU in one pass.
    const bool RELU = false,
    // GELU (exact) after the bias, likewise.
    const bool GELU = false>
METAL_FUNC void dense_gemm_t_impl(
    const device T* x,
    const device T* W,
    const device T* bias,
    device T*       y,
    threadgroup T*  Xs,
    threadgroup T*  Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& has_bias,
    const int q_offset,
    const int window,
    uint3 tid,
    uint  simd_gid,
    uint  simd_lid,
    const float acc_scale = 1.0f,
    const int ldx = 0,
    const int band_group = 1,
    const int band_parts = 1) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded, AccumT>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t =
      mlx::steel::BlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;

  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  if (CAUSAL == 1) {
    // Above the causal diagonal: smallest key (y_col) past largest query.
    if (y_col > q_offset + y_row + BM - 1) { return; }
    // Below the trailing window: largest key (y_col+BN-1) before the smallest
    // row's window start (q_offset+y_row-window+1).
    if (window > 0 && y_col + BN - 1 < q_offset + y_row - window + 1) {
      return;
    }
  }
  // PV (CAUSAL==2): only keys in [k0, Kc) can be nonzero for this row block.
  int Kc = K;
  int k0 = 0;
  if (CAUSAL == 2) {
    const int kmax = q_offset + y_row + BM;       // exclusive last key + 1
    Kc = (kmax < K) ? ((kmax + BK - 1) / BK) * BK : K;
    if (window > 0) {
      // Smallest valid key over the block's rows (row y_row), rounded DOWN to
      // a BK tile boundary. Keys below contribute 0 (softmax masked them).
      const int lo = q_offset + y_row - window + 1;
      k0 = (lo > 0) ? (lo / BK) * BK : 0;
    }
  }
  // x's row stride: K, or the full width of the matrix a BAND tile
  // reads its window of. Compile-time for every other instantiation, so
  // they are unchanged.
  int x_ld = K;
  if (BAND) {
    x_ld = ldx;
    x += ((y_col / band_group) % band_parts) * K;
  }
  x += y_row * static_cast<int64_t>(x_ld);
  W += y_col * static_cast<int64_t>(K);
  y += y_row * static_cast<int64_t>(N) + y_col;

  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x + k0, x_ld, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(W + k0, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  // Single loop with per-iteration K-tail masking. The original four-branch
  // form passed BK as the load's K-extent unconditionally -- correct ONLY when
  // K % BK == 0 (the comment above documents that assumption). For K not a
  // multiple of BK (e.g. the materialized-attention PV, K = T_kv) the final
  // block's tail columns [K%BK, BK) are invalid; load_unsafe / load_safe(BK,..)
  // read them anyway, spilling into the next packed row (next score row / next
  // kv-head's V^T) -> garbage. Clamp the K-extent to (K - k) on the tail block
  // so the loader zero-pads it. For K % BK == 0, kt == BK every block, so this
  // is byte-identical to the old fast path (load_unsafe on full tiles).
  const bool n_tail = !aligned_N && num_outs < BN;
  for (int k = k0; k < Kc; k += BK) {
    const short kt = (K - k) < BK ? (short)(K - k) : (short)BK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (num_els < BM || kt < BK) {
      loader_x.load_safe(short2(kt, num_els));
    } else {
      loader_x.load_unsafe();
    }
    if (n_tail || kt < BK) {
      loader_w.load_safe(short2(kt, num_outs));
    } else {
      loader_w.load_unsafe();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(Xs, Ws);
    loader_x.next();
    loader_w.next();
  }

  // Fold bias into the f32 accumulator as a [1, N] row broadcast (ldc=0,
  // fdc=1, base bias + y_col) before the single round-to-half on store.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    if (has_bias) {
      BiasAddEpilogue op;
      mma_op.apply_epilogue_safe(bias + y_col, 0, 1, short2(num_outs, num_els),
                                 op);
    }
    if (ACC) {
      ScaleAddEpilogue op{acc_scale};
      mma_op.apply_epilogue_safe(y, N, 1, short2(num_outs, num_els), op);
    }
    if (RELU) { mma_op.apply_epilogue(ReluEpilogue()); }
    if (GELU) { mma_op.apply_epilogue(GeluErfEpilogue()); }
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    if (has_bias) {
      BiasAddEpilogue op;
      mma_op.apply_epilogue(bias + y_col, 0, 1, op);
    }
    if (ACC) {
      ScaleAddEpilogue op{acc_scale};
      mma_op.apply_epilogue(y, N, 1, op);
    }
    if (RELU) { mma_op.apply_epilogue(ReluEpilogue()); }
    if (GELU) { mma_op.apply_epilogue(GeluErfEpilogue()); }
    mma_op.store_result(y, N);
  }
}

kernel void dense_gemm_t_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 32, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

// Larger-tile variants for tall-N/deep-K prefill GEMMs (e.g. the Krea-2 DiT
// blocks: M~=seq, N/K in {1536,6144,16384}). A bigger BM computes more output
// rows per threadgroup with the SAME 128 threads, so each [BN,BK] weight tile is
// re-read from memory M/BM times instead of M/32 -- amortizing the f16 weight
// bandwidth that the BM=32 default leaves on the table. Same math/result as
// dense_gemm_t_f16; pick by shape at dispatch. Grid: x=ceil(N/BN)*32,
// y=ceil(M/BM)*2, z=2 (threadgroup {32,2,2}).
kernel void dense_gemm_t_bm64_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

// ACCUMULATING twin of dense_gemm_t_bm64_f16: y += scale * (x @ W^T).
//
// For a runtime LoRA's second factor -- y is the base projection's output
// and this adds B @ (A @ x) on top of it in place. Same grid and same
// tile as the overwrite twin; the only difference is that the existing y
// is folded into the accumulator before the store, so the base GEMM must
// have been encoded FIRST (Metal's hazard tracking serializes the two on
// the same buffer).
kernel void dense_gemm_t_bm64_acc_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    const constant float& scale  [[buffer(8)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/0,
                    float, /*ACC=*/true>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid, scale);
}

// BANDED twin of dense_gemm_t_bm64_acc_f16: y += scale * (t_p @ B^T),
// where t_p is the rank window of t = x A^T that output column n's part
// owns (see BAND in dense_gemm_t_impl). For a runtime LoRA that fuses
// several separate adapters into one projection -- q, k and v into H3's
// qkv_proj -- without the block-diagonal B that would multiply zeros for
// two thirds of its rank. BN = 32, so any group that is a multiple of 32
// keeps every tile inside one part.
//
//   9: ldx (t's row stride, the stacked rank)  10: group  11: parts
kernel void dense_gemm_t_bm64_acc_band_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    const constant float& scale  [[buffer(8)]],
    const constant int& ldx      [[buffer(9)]],
    const constant int& group    [[buffer(10)]],
    const constant int& parts    [[buffer(11)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/0,
                    float, /*ACC=*/true, /*BAND=*/true>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid, scale, ldx, group, parts);
}

// FP16-pipe (AccumT=half) twin of dense_gemm_t_bm64_f16 (see the AccumT
// comment on dense_gemm_t_impl).
kernel void dense_gemm_t_bm64_acc16_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/0,
                    VPIPE_ACC16_T>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

kernel void dense_gemm_t_bm64bn64_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 64;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

// Fused SwiGLU dense GEMM: y[m, n/2] = silu(gate)*up, where W is the
// INTERLEAVED [gate|up] projection (output col 2g = gate_g, 2g+1 = up_g) and
// N = 2*ffn is the fused width. Mirrors dense_gemm_t_impl's BlockMMA loop; only
// the store epilogue differs (register-local silu(gate)*up, output width N/2)
// -- kills the [M, 2*ffn] intermediate + the separate slice/swiglu passes. N is
// assumed BN-aligned (2*ffn % BN == 0); only the M tail is guarded.
template <typename T, const int BM = 64, const int BK = 32, const int BN = 32,
          typename AccumT = float>
METAL_FUNC void dense_gemm_t_swiglu_impl(
    const device T* x,
    const device T* W,
    device T*       y,
    threadgroup T*  Xs,
    threadgroup T*  Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const int out_stride,   // output row stride (0 -> contiguous N/2)
    const int out_off,      // output column offset (write into y[:, off:])
    uint3 tid,
    uint  simd_gid,
    uint  simd_lid) {
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using mma_t = mlx::steel::BlockMMA<
      T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded, AccumT>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t =
      mlx::steel::BlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;

  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  x += y_row * static_cast<int64_t>(K);
  W += y_col * static_cast<int64_t>(K);

  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(W, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  for (int k = 0; k < K; k += BK) {
    const short kt = (K - k) < BK ? (short)(K - k) : (short)BK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (num_els < BM || kt < BK) {
      loader_x.load_safe(short2(kt, num_els));
    } else {
      loader_x.load_unsafe();
    }
    if (num_outs < BN || kt < BK) {
      loader_w.load_safe(short2(kt, num_outs));
    } else {
      loader_w.load_unsafe();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(Xs, Ws);
    loader_x.next();
    loader_w.next();
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Fused SwiGLU store (mirrors qmm_t_swiglu_impl): each accumulator frag holds
  // (gate, up) in elems [0] (even col) / [1] (odd col); emit silu(gate)*up to
  // y[row, col/2]. Output width is N/2.
  constexpr int FS = 8;
  constexpr int TM = BM / (FS * WM);
  constexpr int TN = BN / (FS * WN);
  const int outN = out_stride > 0 ? out_stride : N / 2;   // row stride
  const short sm = mma_op.sm;
  const short sn = mma_op.sn;
  for (short ti = 0; ti < TM; ti++) {
    const int row = y_row + sm + ti * FS * WM;
    if (row >= M) { continue; }
    for (short tj = 0; tj < TN; tj++) {
      const int col = y_col + sn + tj * FS * WN;   // even fused column
      const thread auto& fr = mma_op.Ctile.frag_at(ti, tj);
      const float ga = (float)fr[0];               // gate (even col)
      const float up = (float)fr[1];               // up   (odd col)
      const float s = ga / (1.0f + metal::exp(-ga));
      y[(int64_t)row * outN + out_off + (col >> 1)] = (T)(s * up);
    }
  }
}

kernel void dense_gemm_swiglu_bm64_f16(
    const device VPIPE_ELT* x [[buffer(0)]],
    const device VPIPE_ELT* W [[buffer(1)]],
    device VPIPE_ELT*       y [[buffer(2)]],
    const constant int& K [[buffer(3)]],
    const constant int& N [[buffer(4)]],
    const constant int& M [[buffer(5)]],
    const constant int& out_stride [[buffer(6)]],
    const constant int& out_off    [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_swiglu_impl<VPIPE_ELT, BM, BK, BN>(
      x, W, y, Xs, Ws, K, N, M, out_stride, out_off, tid, simd_gid, simd_lid);
}

kernel void dense_gemm_swiglu_bm64_acc16_f16(
    const device VPIPE_ELT* x [[buffer(0)]],
    const device VPIPE_ELT* W [[buffer(1)]],
    device VPIPE_ELT*       y [[buffer(2)]],
    const constant int& K [[buffer(3)]],
    const constant int& N [[buffer(4)]],
    const constant int& M [[buffer(5)]],
    const constant int& out_stride [[buffer(6)]],
    const constant int& out_off    [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_swiglu_impl<VPIPE_ELT, BM, BK, BN, VPIPE_ACC16_T>(
      x, W, y, Xs, Ws, K, N, M, out_stride, out_off, tid, simd_gid, simd_lid);
}

// Causal/banded QK (scores = Q @ K^T): skips score tiles above the causal
// diagonal and (window>0) below the trailing window. q_offset is the query's
// absolute start (kv_off); has_bias unused (pass 0). window<=0 = pure causal
// (global); window>0 = Gemma-4 sliding band. Materialized-attention prefill.
kernel void dense_gemm_t_qkcausal_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    const constant int& q_offset [[buffer(8)]],
    const constant int& window   [[buffer(9)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 32, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/1>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, q_offset, window, tid, simd_gid,
      simd_lid);
}

// Causal/banded PV (out = P @ V^T, V_T row-major [D, T_kv]): contracts only
// keys in [k0, Kc) -- caps at the row block's last query, and (window>0)
// starts at the band's lowest key, since softmax zeroed P outside the band.
kernel void dense_gemm_t_pvcausal_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    const constant int& q_offset [[buffer(8)]],
    const constant int& window   [[buffer(9)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 32, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/2>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, q_offset, window, tid, simd_gid,
      simd_lid);
}

// ----------------------------------------------------------------------
// Dense f16 GEMV (M=1): y[1, N] = x[1, K] @ W[N, K]^T, W row-major [N, K].
// The steel BlockMMA dense_gemm_t above is tiled for large M (32-row BM);
// at decode M=1 it computes a 32-row output tile for one real row (31
// wasted) with K/32 threadgroup barriers per tile -- ~half DRAM bandwidth.
// This GEMV mirrors qmv_fast's bandwidth-optimal structure (each simdgroup
// owns RPS output rows; the 32 lanes split K into VPT-wide strips; W read
// exactly once, no staging, no barriers) for the e4b PLE's two f16
// projections (per_layer_model_projection + per_layer_projection). Dispatch
// matches the qmv grid: {32, N/RPS, 1} / threadgroup {32, NSG, 1}.
#include "gemm/dense_rows.h"

kernel void dense_gemv_t_f16(
    const device VPIPE_ELT* x        [[buffer(0)]],
    const device VPIPE_ELT* W        [[buffer(1)]],
    device VPIPE_ELT*       y        [[buffer(2)]],
    const constant int&     K        [[buffer(3)]],
    const constant int&     N        [[buffer(4)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  dense_gemv_t_impl<VPIPE_ELT, /*RPS=*/4, /*VPT=*/8, /*NSG=*/2>(
      x, W, y, K, N, tid, simd_gid, simd_lid);
}

// The same GEMV for a few rows in ONE dispatch: row r = tid.x (grid.x =
// 32 * M), each computed exactly as dense_gemv_t_f16 computes it alone --
// a speculative verify's router rows are its decode's, without a dispatch
// (and a dispatch's latency) a row.
kernel void dense_gemv_rows_t_f16(
    const device VPIPE_ELT* x        [[buffer(0)]],   // [M, K]
    const device VPIPE_ELT* W        [[buffer(1)]],
    device VPIPE_ELT*       y        [[buffer(2)]],   // [M, N]
    const constant int&     K        [[buffer(3)]],
    const constant int&     N        [[buffer(4)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  dense_gemv_t_impl<VPIPE_ELT, /*RPS=*/4, /*VPT=*/8, /*NSG=*/2>(
      x + (int64_t)tid.x * K, W, y + (int64_t)tid.x * N, K, N, tid,
      simd_gid, simd_lid);
}

// ---- Dense f16 Mixture-of-Experts gather GEMVs (raw-HF bf16 MoE) ---------
// The dense twins of affine_gather_qmv_swiglu_w4g64 / affine_gather_down /
// affine_moe_gate: same on-GPU routing contract (pair_eid selects the expert
// slab), plain f16 weights (no scales/biases). They plug into the identical
// moe_route / moe_combine / moe_finalize flow as the affine path, so a dense
// MoE forward is the affine forward with these GEMVs swapped in.

// Gather gate|up + fused SwiGLU: per pair p, expert e = pair_eid[p]; read the
// expert slab w[e] [2*inner, K] (interleaved row 2g=gate, 2g+1=up), x row =
// p/top_k, write act[p, inner] = silu(gate)*up. grid {32, (2*inner)/8, npair},
// tg {32, 2, 1}; mirrors qmv_swiglu_impl's (g0,u0,g1,u1) RPS=4 layout.
kernel void dense_moe_gather_swiglu_f16(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [E, 2*inner, K]
    const device VPIPE_ELT* x        [[buffer(1)]],   // [M, K] input rows
    device VPIPE_ELT*       y         [[buffer(2)]],   // [npair, inner]
    const constant int&     K         [[buffer(3)]],   // in_vec_size
    const constant int&     N         [[buffer(4)]],   // 2*inner
    const device int*       pair_eid  [[buffer(5)]],   // [npair]
    const constant int&     top_k     [[buffer(6)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int VPT = 8, NSG = 2, RPS = 4;
  constexpr int block_size = VPT * DG_SIMD_SIZE;
  typedef float U;
  const int p = (int)tid.z;
  const uint e = (uint)pair_eid[p];
  const device VPIPE_ELT* we = w + (int64_t)e * (int64_t)N * (int64_t)K;
  const device VPIPE_ELT* xr = x + (int64_t)(p / top_k) * (int64_t)K;
  const int out_row = (int)tid.y * (NSG * RPS) + (int)simd_gid * RPS;
  const device VPIPE_ELT* wl = we + (int64_t)out_row * K + simd_lid * VPT;
  const device VPIPE_ELT* xl = xr + simd_lid * VPT;
  thread U x_thread[VPT];
  U result[RPS] = {0};
  for (int k = 0; k < K; k += block_size) {
    const int v = K - (k + (int)simd_lid * VPT);
    if (v >= VPT) {
#pragma clang loop unroll(full)
      for (int i = 0; i < VPT; i++) { x_thread[i] = (U)xl[i]; }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wr = wl + (int64_t)row * K;
        U acc = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < VPT; i++) { acc += x_thread[i] * (U)wr[i]; }
        result[row] += acc;
      }
    } else if (v > 0) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = (i < v) ? (U)xl[i] : (U)0;
      }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wr = wl + (int64_t)row * K;
        U acc = 0;
        for (int i = 0; i < v; i++) { acc += x_thread[i] * (U)wr[i]; }
        result[row] += acc;
      }
    }
    wl += block_size;
    xl += block_size;
  }
  for (int row = 0; row < RPS; row++) { result[row] = simd_sum(result[row]); }
  if (simd_lid == 0) {
    // out_row even -> (g0,u0,g1,u1) for inner features out_row/2 and +1.
    device VPIPE_ELT* yo = y + (int64_t)p * (int64_t)(N / 2) + (out_row >> 1);
    const U g0 = result[0], u0 = result[1], g1 = result[2], u1 = result[3];
    yo[0] = (VPIPE_ELT)((g0 / (1.0f + metal::exp(-g0))) * u0);
    yo[1] = (VPIPE_ELT)((g1 / (1.0f + metal::exp(-g1))) * u1);
  }
}

// Gemma-4 MoE twin of dense_moe_gather_swiglu_f16: identical gather + RPS=4
// (g0,u0,g1,u1) layout over the interleaved [E, 2*inner, K] slab, but the
// activation is gelu_pytorch_tanh(gate)*up (matches geglu_f16 / qmv_geglu_impl)
// instead of silu(gate)*up. Used by the raw-HF bf16 Gemma MoE expert gather.
kernel void dense_moe_gather_geglu_f16(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [E, 2*inner, K]
    const device VPIPE_ELT* x        [[buffer(1)]],   // [M, K] input rows
    device VPIPE_ELT*       y         [[buffer(2)]],   // [npair, inner]
    const constant int&     K         [[buffer(3)]],   // in_vec_size
    const constant int&     N         [[buffer(4)]],   // 2*inner
    const device int*       pair_eid  [[buffer(5)]],   // [npair]
    const constant int&     top_k     [[buffer(6)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int VPT = 8, NSG = 2, RPS = 4;
  constexpr int block_size = VPT * DG_SIMD_SIZE;
  typedef float U;
  const int p = (int)tid.z;
  const uint e = (uint)pair_eid[p];
  const device VPIPE_ELT* we = w + (int64_t)e * (int64_t)N * (int64_t)K;
  const device VPIPE_ELT* xr = x + (int64_t)(p / top_k) * (int64_t)K;
  const int out_row = (int)tid.y * (NSG * RPS) + (int)simd_gid * RPS;
  const device VPIPE_ELT* wl = we + (int64_t)out_row * K + simd_lid * VPT;
  const device VPIPE_ELT* xl = xr + simd_lid * VPT;
  thread U x_thread[VPT];
  U result[RPS] = {0};
  for (int k = 0; k < K; k += block_size) {
    const int v = K - (k + (int)simd_lid * VPT);
    if (v >= VPT) {
#pragma clang loop unroll(full)
      for (int i = 0; i < VPT; i++) { x_thread[i] = (U)xl[i]; }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wr = wl + (int64_t)row * K;
        U acc = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < VPT; i++) { acc += x_thread[i] * (U)wr[i]; }
        result[row] += acc;
      }
    } else if (v > 0) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = (i < v) ? (U)xl[i] : (U)0;
      }
      for (int row = 0; row < RPS; row++) {
        const device VPIPE_ELT* wr = wl + (int64_t)row * K;
        U acc = 0;
        for (int i = 0; i < v; i++) { acc += x_thread[i] * (U)wr[i]; }
        result[row] += acc;
      }
    }
    wl += block_size;
    xl += block_size;
  }
  for (int row = 0; row < RPS; row++) { result[row] = simd_sum(result[row]); }
  if (simd_lid == 0) {
    // out_row even -> (g0,u0,g1,u1) for inner features out_row/2 and +1.
    device VPIPE_ELT* yo = y + (int64_t)p * (int64_t)(N / 2) + (out_row >> 1);
    const U g0 = result[0], u0 = result[1], g1 = result[2], u1 = result[3];
    const U k0 = 0.7978845608028654f;                // sqrt(2/pi)
    const U t0 = metal::precise::tanh(k0 * (g0 + 0.044715f * g0 * g0 * g0));
    const U t1 = metal::precise::tanh(k0 * (g1 + 0.044715f * g1 * g1 * g1));
    yo[0] = (VPIPE_ELT)(0.5f * g0 * (1.0f + t0) * u0);
    yo[1] = (VPIPE_ELT)(0.5f * g1 * (1.0f + t1) * u1);
  }
}

// Gather down: per pair p, expert e = pair_eid[p]; read down slab w[e] [H,
// inner], x = act[p, inner] -> partials[p, H] (UN-weighted; moe_combine
// applies the routing weight). grid {32, H/8, npair}, tg {32, 2, 1}.
kernel void dense_moe_gather_down_f16(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [E, H, inner]
    const device VPIPE_ELT* x        [[buffer(1)]],   // [npair, inner]
    device VPIPE_ELT*       y         [[buffer(2)]],   // [npair, H]
    const constant int&     K         [[buffer(3)]],   // inner
    const constant int&     N         [[buffer(4)]],   // H
    const device int*       pair_eid  [[buffer(5)]],   // [npair]
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  const int p = (int)tid.z;
  const uint e = (uint)pair_eid[p];
  const device VPIPE_ELT* we = w + (int64_t)e * (int64_t)N * (int64_t)K;
  const device VPIPE_ELT* xr = x + (int64_t)p * (int64_t)K;
  dense_gemv_t_impl<VPIPE_ELT, /*RPS=*/4, /*VPT=*/8, /*NSG=*/2>(
      xr, we, y + (int64_t)p * (int64_t)N, K, N, tid, simd_gid, simd_lid);
}

// ---- Unquantized experts read where they lie (Qwen4's release) ---------
// The pair gathers over Hugging Face's stacked layout: `experts.gate_up_proj`
// [E, 2I, K] SPLIT (gate rows [0, I), up rows [I, 2I)) and
// `experts.down_proj` [E, H, I], resident or in the expert cache's slots,
// with the AFFINE gathers' buffer layout (0 w, 3 x, 4 y, 5 K, 6 N, 7
// pair_eid, 8 top_k; 1 and 2 unread) so one dispatch serves either format.
// Each pair's arithmetic is dense_moe_gather_swiglu_f16's / _down_f16's:
// the split twin reads gate g and up g from their own rows where that
// kernel read them interleaved.
// swiglu: grid {32, I/2, npair} threads, tg {32, 2, 1} (8 rows, 4 features
// a threadgroup); down: grid {32, H/4, npair}, tg {32, 2, 1}.
kernel void dense_moe_gather_swiglu_split(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [E, 2*inner, K]
    const device VPIPE_ELT* x        [[buffer(3)]],   // [M, K] input rows
    device VPIPE_ELT*       y        [[buffer(4)]],   // [npair, inner]
    const constant int&     K        [[buffer(5)]],
    const constant int&     N        [[buffer(6)]],   // 2*inner
    const device int*       pair_eid [[buffer(7)]],   // [npair]
    const constant int&     top_k    [[buffer(8)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  const int p = (int)tid.z;
  const uint e = (uint)pair_eid[p];
  dense_swiglu_split_rows_<8>(
      w + (int64_t)e * (int64_t)N * (int64_t)K,
      x + (int64_t)(p / top_k) * (int64_t)K,
      y + (int64_t)p * (int64_t)(N / 2), K, N, (int)tid.y, simd_gid,
      simd_lid);
}

kernel void dense_moe_gather_down_x(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [E, H, inner]
    const device VPIPE_ELT* x        [[buffer(3)]],   // [npair, inner]
    device VPIPE_ELT*       y        [[buffer(4)]],   // [npair, H]
    const constant int&     K        [[buffer(5)]],   // inner
    const constant int&     N        [[buffer(6)]],   // H
    const device int*       pair_eid [[buffer(7)]],   // [npair]
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  const int p = (int)tid.z;
  const uint e = (uint)pair_eid[p];
  const device VPIPE_ELT* we = w + (int64_t)e * (int64_t)N * (int64_t)K;
  const device VPIPE_ELT* xr = x + (int64_t)p * (int64_t)K;
  dense_gemv_t_impl<VPIPE_ELT, /*RPS=*/4, /*VPT=*/8, /*NSG=*/2>(
      xr, we, y + (int64_t)p * (int64_t)N, K, N, tid, simd_gid, simd_lid);
}

// ---- Block-FP8 routed experts (Fish Audio Drama 3) ------------------------
// The checkpoint keeps each routed expert's gate / up / down as E4M3 codes
// with one f32 scale per 128x128 block (DeepSeek's layout; vLLM's
// "bsgemm-moe"). They are read as codes and widened in registers, so a
// token reads one byte a weight -- the experts are 32 of the model's 40 GB.
//
// An E4M3 byte (s eeee mmm, exponent bias 7) is EXACTLY the half whose bits
// are s << 15 | eeeemmm << 7, times 2^8: the half's five-bit exponent field
// then holds 0eeee, eight below the half's own bias of 15, and an E4M3
// subnormal (eeee = 0) lands on a half subnormal scaled by the same 2^8.
// The loader folds that 256 into the block scales, so the widening is two
// masks and two shifts a byte, and the product is the fp32 reference's
// (code * scale) to the last bit. 0x7F / 0xFF (E4M3's NaN) never occur in
// a weight.
//
// Contract shared by both kernels: K % 512 == 0 (a lane reads 16 codes, one
// uint4, per 512-wide step, so its 16 always sit inside one 128-column
// block), rows % 128 == 0, the codes slab 16-byte aligned.
inline float4 fp8x4_(uint u)
{
  const uint a = ((u & 0x80u) << 8) | ((u & 0x7Fu) << 7) |
                 ((u & 0x8000u) << 16) | ((u & 0x7F00u) << 15);
  const uint b = ((u & 0x800000u) >> 8) | ((u & 0x7F0000u) >> 9) |
                 (u & 0x80000000u) | ((u & 0x7F000000u) >> 1);
  const half2 ha = as_type<half2>(a);
  const half2 hb = as_type<half2>(b);
  return float4((float)ha.x, (float)ha.y, (float)hb.x, (float)hb.y);
}

// sum over a lane's 16 codes of x * w (x already widened).
inline float fp8_dot16_(const device uchar* w, const thread float4* xv)
{
  const uint4 q = *reinterpret_cast<const device uint4*>(w);
  return dot(fp8x4_(q.x), xv[0]) + dot(fp8x4_(q.y), xv[1]) +
         dot(fp8x4_(q.z), xv[2]) + dot(fp8x4_(q.w), xv[3]);
}

inline void fp8_load_x16_(const device VPIPE_ELT* x, thread float4* xv)
{
  for (int i = 0; i < 4; ++i) {
    xv[i] = float4((float)x[4 * i], (float)x[4 * i + 1],
                   (float)x[4 * i + 2], (float)x[4 * i + 3]);
  }
}

// Gather gate|up + fused SwiGLU over block-FP8 codes: per pair p, expert
// e = pair_eid[p], x row = p / top_k; the slab's rows are interleaved like
// dense_moe_gather_swiglu_f16's (row 2g = gate g, 2g+1 = up g), its scales
// stay per tensor: s[e][0] gate, s[e][1] up, each [inner/128, K/128].
// grid {32, inner/2, npair} threads, tg {32, 2, 1}: 8 interleaved rows (4
// features) a threadgroup, RPS 4 a simdgroup.
//   0:codes[E,2I,K] 1:scales[E,2,I/128,K/128] (x256) 2:x[M,K] 3:y[np,I]
//   4:K 5:N=2I 6:pair_eid[np] 7:top_k
kernel void dense_moe_gather_swiglu_fp8(
    const device uchar*     w        [[buffer(0)]],
    const device float*     s        [[buffer(1)]],
    const device VPIPE_ELT* x        [[buffer(2)]],
    device VPIPE_ELT*       y        [[buffer(3)]],
    const constant int&     K        [[buffer(4)]],
    const constant int&     N        [[buffer(5)]],
    const device int*       pair_eid [[buffer(6)]],
    const constant int&     top_k    [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int RPS = 4, NSG = 2;
  const int p = (int)tid.z;
  const int e = pair_eid[p];
  const int inner = N / 2, KB = K / 128, IB = inner / 128;
  const device uchar* we = w + (int64_t)e * (int64_t)N * (int64_t)K;
  const device float* se = s + (int64_t)e * 2 * IB * KB;
  const device VPIPE_ELT* xr = x + (int64_t)(p / top_k) * (int64_t)K;
  const int out_row = (int)tid.y * (NSG * RPS) + (int)simd_gid * RPS;
  float result[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < K; k += 512) {
    const int c = k + (int)simd_lid * 16;
    float4 xv[4];
    fp8_load_x16_(xr + c, xv);
    const int kb = c >> 7;
#pragma clang loop unroll(full)
    for (int row = 0; row < RPS; ++row) {
      const int r = out_row + row;
      const float sc = se[((r & 1) * IB + ((r >> 1) >> 7)) * KB + kb];
      result[row] += sc * fp8_dot16_(we + (int64_t)r * K + c, xv);
    }
  }
  for (int row = 0; row < RPS; ++row) { result[row] = simd_sum(result[row]); }
  if (simd_lid == 0) {
    device VPIPE_ELT* yo = y + (int64_t)p * (int64_t)inner + (out_row >> 1);
    const float g0 = result[0], u0 = result[1];
    const float g1 = result[2], u1 = result[3];
    yo[0] = (VPIPE_ELT)((g0 / (1.0f + metal::exp(-g0))) * u0);
    yo[1] = (VPIPE_ELT)((g1 / (1.0f + metal::exp(-g1))) * u1);
  }
}

// Gather down over block-FP8 codes: per pair p, expert e = pair_eid[p];
// partials[p, H] = down[e] . act[p] (UN-weighted; moe_combine applies the
// routing weight). grid {32, H/4, npair} threads, tg {32, 2, 1}.
//   0:codes[E,H,I] 1:scales[E,H/128,I/128] (x256) 2:act[np,I] 3:y[np,H]
//   4:K=I 5:N=H 6:pair_eid[np]
kernel void dense_moe_gather_down_fp8(
    const device uchar*     w        [[buffer(0)]],
    const device float*     s        [[buffer(1)]],
    const device VPIPE_ELT* x        [[buffer(2)]],
    device VPIPE_ELT*       y        [[buffer(3)]],
    const constant int&     K        [[buffer(4)]],
    const constant int&     N        [[buffer(5)]],
    const device int*       pair_eid [[buffer(6)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int RPS = 4, NSG = 2;
  const int p = (int)tid.z;
  const int e = pair_eid[p];
  const int KB = K / 128;
  const device uchar* we = w + (int64_t)e * (int64_t)N * (int64_t)K;
  const device float* se = s + (int64_t)e * (N / 128) * KB;
  const device VPIPE_ELT* xr = x + (int64_t)p * (int64_t)K;
  const int out_row = (int)tid.y * (NSG * RPS) + (int)simd_gid * RPS;
  float result[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < K; k += 512) {
    const int c = k + (int)simd_lid * 16;
    float4 xv[4];
    fp8_load_x16_(xr + c, xv);
    const int kb = c >> 7;
#pragma clang loop unroll(full)
    for (int row = 0; row < RPS; ++row) {
      const int r = out_row + row;
      const float sc = se[(r >> 7) * KB + kb];
      result[row] += sc * fp8_dot16_(we + (int64_t)r * K + c, xv);
    }
  }
  for (int row = 0; row < RPS; ++row) { result[row] = simd_sum(result[row]); }
  if (simd_lid == 0) {
    device VPIPE_ELT* yo = y + (int64_t)p * (int64_t)N + out_row;
    for (int row = 0; row < RPS; ++row) { yo[row] = (VPIPE_ELT)result[row]; }
  }
}

// ---- Raw simdgroup-MMA ALU rate probes ------------------------------
// Register-resident simdgroup_multiply_accumulate loops with NO memory
// traffic in the timed loop -- they measure the pure matrix-FMA pipe rate
// (f32 fragments vs f16 fragments) to test whether the GPU has a
// double-rate FP16 pipe for simdgroup MMA. 4 independent accumulators
// hide the FMA latency chain. FLOPs = tgs * simdgroups/tg * iters * 4 *
// 2*8*8*8. Grid: threads {32*SG*TGS,1,1}, tg {32*SG,1,1}.
kernel void dg_mma_rate_acc32(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid      [[thread_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
  simdgroup_float8x8 a = make_filled_simdgroup_matrix<float, 8, 8>(
      0.001f * (float)(simd_lid + 1));
  simdgroup_float8x8 b = make_filled_simdgroup_matrix<float, 8, 8>(1.0009f);
  simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c1 = c0, c2 = c0, c3 = c0;
  for (int i = 0; i < iters; ++i) {
    simdgroup_multiply_accumulate(c0, a, b, c0);
    simdgroup_multiply_accumulate(c1, a, b, c1);
    simdgroup_multiply_accumulate(c2, a, b, c2);
    simdgroup_multiply_accumulate(c3, a, b, c3);
  }
  simdgroup_multiply_accumulate(c0, c1, c2, c3);   // fold: defeat DCE
  threadgroup float sink[64];
  simdgroup_store(c0, sink, 8);
  if (gid == 0) { out[0] = sink[simd_lid & 63]; }
}

kernel void dg_mma_rate_acc16(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid      [[thread_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
  simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8, 8>(
      (half)(0.001f * (float)(simd_lid + 1)));
  simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8, 8>(
      (half)1.0009f);
  simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>((half)0.0f);
  simdgroup_half8x8 c1 = c0, c2 = c0, c3 = c0;
  for (int i = 0; i < iters; ++i) {
    simdgroup_multiply_accumulate(c0, a, b, c0);
    simdgroup_multiply_accumulate(c1, a, b, c1);
    simdgroup_multiply_accumulate(c2, a, b, c2);
    simdgroup_multiply_accumulate(c3, a, b, c3);
  }
  simdgroup_multiply_accumulate(c0, c1, c2, c3);   // fold: defeat DCE
  threadgroup half sink[64];
  simdgroup_store(c0, sink, 8);
  if (gid == 0) { out[0] = (float)sink[simd_lid & 63]; }
}

// Mixed-pipe probe: 2 f32 + 2 f16 accumulators per iteration. M3/M4-class
// shader cores advertise PARALLEL F32 and F16 pipes; if they dual-issue,
// this exceeds the single-type rate (up to 2x). If it lands at the
// single-type rate, the pipes share issue slots and a mixed-precision GEMM
// has no extra ALU headroom.
kernel void dg_mma_rate_mixed(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid      [[thread_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
  simdgroup_float8x8 af = make_filled_simdgroup_matrix<float, 8, 8>(
      0.001f * (float)(simd_lid + 1));
  simdgroup_float8x8 bf = make_filled_simdgroup_matrix<float, 8, 8>(1.0009f);
  simdgroup_float8x8 f0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 f1 = f0;
  simdgroup_half8x8 ah = make_filled_simdgroup_matrix<half, 8, 8>(
      (half)(0.001f * (float)(simd_lid + 1)));
  simdgroup_half8x8 bh = make_filled_simdgroup_matrix<half, 8, 8>(
      (half)1.0009f);
  simdgroup_half8x8 h0 = make_filled_simdgroup_matrix<half, 8, 8>((half)0.0f);
  simdgroup_half8x8 h1 = h0;
  for (int i = 0; i < iters; ++i) {
    simdgroup_multiply_accumulate(f0, af, bf, f0);
    simdgroup_multiply_accumulate(h0, ah, bh, h0);
    simdgroup_multiply_accumulate(f1, af, bf, f1);
    simdgroup_multiply_accumulate(h1, ah, bh, h1);
  }
  simdgroup_multiply_accumulate(f0, f1, f1, f0);   // fold: defeat DCE
  simdgroup_multiply_accumulate(h0, h1, h1, h0);
  threadgroup float sinkf[64];
  threadgroup half sinkh[64];
  simdgroup_store(f0, sinkf, 8);
  simdgroup_store(h0, sinkh, 8);
  if (gid == 0) { out[0] = sinkf[simd_lid & 63] + (float)sinkh[simd_lid & 63]; }
}

// Scalar-FMA twins: the same probe with plain fused multiply-adds (4
// independent chains of vectorized fma) instead of simdgroup matrices --
// separates "matrix op decomposition" from the raw scalar pipe rate.
// FLOPs = threads * iters * 4 * 2 * 4 (float4 lanes).
kernel void dg_fma_rate_f32(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  float4 a = float4(0.999f + 1e-7f * (float)(gid & 31));
  float4 c0 = float4(0.0f), c1 = float4(0.1f), c2 = float4(0.2f),
         c3 = float4(0.3f);
  for (int i = 0; i < iters; ++i) {
    c0 = fma(a, c0, a);
    c1 = fma(a, c1, a);
    c2 = fma(a, c2, a);
    c3 = fma(a, c3, a);
  }
  const float4 r = c0 + c1 + c2 + c3;
  if (gid == 0) { out[0] = r.x + r.y + r.z + r.w; }
}

kernel void dg_fma_rate_f16(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  half4 a = half4((half)(0.999f + 1e-4f * (float)(gid & 31)));
  half4 c0 = half4(0.0h), c1 = half4(0.1h), c2 = half4(0.2h),
        c3 = half4(0.3h);
  for (int i = 0; i < iters; ++i) {
    c0 = fma(a, c0, a);
    c1 = fma(a, c1, a);
    c2 = fma(a, c2, a);
    c3 = fma(a, c3, a);
  }
  const half4 r = c0 + c1 + c2 + c3;
  if (gid == 0) { out[0] = (float)(r.x + r.y + r.z + r.w); }
}

// ---- High-ILP scalar FMA rate probes (v2) ---------------------------
// The v1 dg_fma_rate probes (4 chains) landed ~30% below the simdgroup-MMA
// rate -- latency/ILP-bound, not pipe-bound -- so they can't distinguish
// pipe widths. v2: 8 independent vec4 chains, inner loop unrolled 4x
// (256 flops per thread-iter), one variant per element type plus a MIXED
// f32+f16 variant (family-9 GPUs advertise parallel F32/F16 pipes; if they
// dual-issue, mixed exceeds the single-type rate). bf16 scalar math is
// documented-emulated (widen to f32 per op) -- the probe quantifies it.
// FLOPs = threads * iters * 8 chains * 4 lanes * 2 * 4 unroll.
#define DG_FMA3(a, c) fma(a, c, a)
#define DG_MAD2(a, c) (a * c + a)   // bfloat: no fma() overload
#define DG_RATE2_BODY(VT, ST, INIT_A, MADD)                                    \
  VT a = INIT_A;                                                         \
  VT c0 = a * ST(0.5f), c1 = a * ST(0.6f), c2 = a * ST(0.7f),            \
     c3 = a * ST(0.8f), c4 = a * ST(0.9f), c5 = a * ST(1.1f),            \
     c6 = a * ST(1.2f), c7 = a * ST(1.3f);                               \
  for (int i = 0; i < iters; ++i) {                                      \
    _Pragma("clang loop unroll(full)")                                   \
    for (int u = 0; u < 4; ++u) {                                        \
      c0 = MADD(a, c0); c1 = MADD(a, c1);                                \
      c2 = MADD(a, c2); c3 = MADD(a, c3);                                \
      c4 = MADD(a, c4); c5 = MADD(a, c5);                                \
      c6 = MADD(a, c6); c7 = MADD(a, c7);                                \
    }                                                                    \
  }                                                                      \
  const VT r = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));        \
  if (gid == 0) { out[0] = (float)r.x + (float)r.y + (float)r.z          \
                           + (float)r.w; }

kernel void dg_fma_rate2_f32(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  DG_RATE2_BODY(float4, float, float4(0.999f + 1e-7f * (float)(gid & 31)), DG_FMA3)
}

kernel void dg_fma_rate2_f16(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  DG_RATE2_BODY(half4, half, half4((half)(0.99f + 1e-4f * (float)(gid & 31))), DG_FMA3)
}

kernel void dg_fma_rate2_bf16(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  typedef vec<bfloat, 4> bf4;
  DG_RATE2_BODY(bf4, bfloat, bf4((bfloat)(0.99f + 1e-3f * (float)(gid & 31))), DG_MAD2)
}

// Mixed pipes: 4 f32 chains + 4 f16 chains per unrolled step. If the F32
// and F16 pipes dual-issue, this exceeds both single-type rates (up to 2x).
// FLOPs = threads * iters * 8 chains * 4 lanes * 2 * 4 unroll (same count).
kernel void dg_fma_rate2_mixed(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  float4 a = float4(0.999f + 1e-7f * (float)(gid & 31));
  half4 ah = half4((half)(0.99f + 1e-4f * (float)(gid & 31)));
  float4 c0 = a * 0.5f, c1 = a * 0.6f, c2 = a * 0.7f, c3 = a * 0.8f;
  half4 h0 = ah * (half)0.5f, h1 = ah * (half)0.6f, h2 = ah * (half)0.7f,
        h3 = ah * (half)0.8f;
  for (int i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (int u = 0; u < 4; ++u) {
      c0 = fma(a, c0, a); h0 = fma(ah, h0, ah);
      c1 = fma(a, c1, a); h1 = fma(ah, h1, ah);
      c2 = fma(a, c2, a); h2 = fma(ah, h2, ah);
      c3 = fma(a, c3, a); h3 = fma(ah, h3, ah);
    }
  }
  const float4 r = (c0 + c1) + (c2 + c3);
  const half4 rh = (h0 + h1) + (h2 + h3);
  if (gid == 0) {
    out[0] = r.x + r.y + r.z + r.w
             + (float)rh.x + (float)rh.y + (float)rh.z + (float)rh.w;
  }
}

// ---- Integer multiply-add rate probes ------------------------------
// MSL exposes no int8 dot-product or integer matrix ops on Apple GPUs, so
// the int8 ALU ceiling is the scalar integer mad rate on packed char4
// (values wrap mod 256 -- harmless for a rate probe). Same 8-chain / 4x
// unroll shape as the float v2 probes; OPS = threads * iters * 8 chains *
// 4 lanes * 2 * 4 unroll (a mul-add counted as 2 ops, like an FMA).
kernel void dg_imad_rate_i8(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  DG_RATE2_BODY(char4, char, char4((char)(1 + (gid & 31))), DG_MAD2)
}

kernel void dg_imad_rate_i16(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  DG_RATE2_BODY(short4, short, short4((short)(1 + (gid & 31))), DG_MAD2)
}

kernel void dg_imad_rate_i32(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  DG_RATE2_BODY(int4, int, int4((int)(1 + (gid & 31))), DG_MAD2)
}

// int8 + f16 co-issue: 4 char4 mad chains + 4 half4 FMA chains -- the
// instruction mix a quantized kernel resembles (integer dequant math
// alongside float accumulation). Family-9 cores run integer and float on
// parallel pipes; this measures the combined ceiling. OPS = threads *
// iters * 8 chains * 4 lanes * 2 * 4 unroll.
kernel void dg_imad_rate_mix_i8f16(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  char4 a = char4((char)(1 + (gid & 31)));
  half4 ah = half4((half)(0.99f + 1e-4f * (float)(gid & 31)));
  char4 c0 = a, c1 = a + (char)1, c2 = a + (char)2, c3 = a + (char)3;
  half4 h0 = ah * (half)0.5f, h1 = ah * (half)0.6f, h2 = ah * (half)0.7f,
        h3 = ah * (half)0.8f;
  for (int i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (int u = 0; u < 4; ++u) {
      c0 = a * c0 + a; h0 = fma(ah, h0, ah);
      c1 = a * c1 + a; h1 = fma(ah, h1, ah);
      c2 = a * c2 + a; h2 = fma(ah, h2, ah);
      c3 = a * c3 + a; h3 = fma(ah, h3, ah);
    }
  }
  const char4 r = ((c0 + c1) + (c2 + c3));
  const half4 rh = ((h0 + h1) + (h2 + h3));
  if (gid == 0) {
    out[0] = (float)r.x + (float)r.y + (float)r.z + (float)r.w
             + (float)rh.x + (float)rh.y + (float)rh.z + (float)rh.w;
  }
}

// Deeper mixed probe: 8 f32 + 8 f16 chains (the 4+4 mix reached 10.8 vs
// 7.9 pure -- is the mixed ceiling ILP-limited?). FLOPs = threads * iters *
// 16 chains * 4 lanes * 2 * 2 unroll.
kernel void dg_fma_rate2_mixed88(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  float4 a = float4(0.999f + 1e-7f * (float)(gid & 31));
  half4 ah = half4((half)(0.99f + 1e-4f * (float)(gid & 31)));
  float4 c0 = a * 0.5f, c1 = a * 0.6f, c2 = a * 0.7f, c3 = a * 0.8f,
         c4 = a * 0.9f, c5 = a * 1.1f, c6 = a * 1.2f, c7 = a * 1.3f;
  half4 h0 = ah * (half)0.5f, h1 = ah * (half)0.6f, h2 = ah * (half)0.7f,
        h3 = ah * (half)0.8f, h4 = ah * (half)0.9f, h5 = ah * (half)1.1f,
        h6 = ah * (half)1.2f, h7 = ah * (half)1.3f;
  for (int i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (int u = 0; u < 2; ++u) {
      c0 = fma(a, c0, a); h0 = fma(ah, h0, ah);
      c1 = fma(a, c1, a); h1 = fma(ah, h1, ah);
      c2 = fma(a, c2, a); h2 = fma(ah, h2, ah);
      c3 = fma(a, c3, a); h3 = fma(ah, h3, ah);
      c4 = fma(a, c4, a); h4 = fma(ah, h4, ah);
      c5 = fma(a, c5, a); h5 = fma(ah, h5, ah);
      c6 = fma(a, c6, a); h6 = fma(ah, h6, ah);
      c7 = fma(a, c7, a); h7 = fma(ah, h7, ah);
    }
  }
  const float4 r = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));
  const half4 rh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
  if (gid == 0) {
    out[0] = r.x + r.y + r.z + r.w
             + (float)rh.x + (float)rh.y + (float)rh.z + (float)rh.w;
  }
}

// MMA + scalar-f16 co-issue probe: the f32 simdgroup-MMA loop of
// dg_mma_rate_acc32 with 4 scalar half4 FMA chains interleaved. If the F16
// pipe idles during matrix work, the combined rate exceeds the pure-MMA
// 10.1 -- the ceiling a hybrid (matrix f32 + scalar f16) GEMM could chase.
// FLOPs per simdgroup per iter = 4*1024 (mma) + 32 threads * 4 chains *
// 4 lanes * 2 (scalar f16).
kernel void dg_mma_scalar_mix(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid      [[thread_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
  simdgroup_float8x8 a = make_filled_simdgroup_matrix<float, 8, 8>(
      0.001f * (float)(simd_lid + 1));
  simdgroup_float8x8 b = make_filled_simdgroup_matrix<float, 8, 8>(1.0009f);
  simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c1 = c0, c2 = c0, c3 = c0;
  half4 ah = half4((half)(0.99f + 1e-4f * (float)(simd_lid + 1)));
  half4 h0 = ah * (half)0.5f, h1 = ah * (half)0.6f, h2 = ah * (half)0.7f,
        h3 = ah * (half)0.8f;
  for (int i = 0; i < iters; ++i) {
    simdgroup_multiply_accumulate(c0, a, b, c0);
    h0 = fma(ah, h0, ah);
    simdgroup_multiply_accumulate(c1, a, b, c1);
    h1 = fma(ah, h1, ah);
    simdgroup_multiply_accumulate(c2, a, b, c2);
    h2 = fma(ah, h2, ah);
    simdgroup_multiply_accumulate(c3, a, b, c3);
    h3 = fma(ah, h3, ah);
  }
  simdgroup_multiply_accumulate(c0, c1, c2, c3);   // fold: defeat DCE
  threadgroup float sink[64];
  simdgroup_store(c0, sink, 8);
  const half4 rh = (h0 + h1) + (h2 + h3);
  if (gid == 0) {
    out[0] = sink[simd_lid & 63]
             + (float)rh.x + (float)rh.y + (float)rh.z + (float)rh.w;
  }
}

// bf16 simdgroup-MMA rate: simdgroup_matrix<bfloat> (family 9 / MSL 3.1+).
// Same shape as dg_mma_rate_acc16.
kernel void dg_mma_rate_accbf(
    device float*       out   [[buffer(0)]],
    const constant int& iters [[buffer(1)]],
    uint gid      [[thread_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
  simdgroup_matrix<bfloat, 8, 8> a =
      make_filled_simdgroup_matrix<bfloat, 8, 8>(
          (bfloat)(0.001f * (float)(simd_lid + 1)));
  simdgroup_matrix<bfloat, 8, 8> b =
      make_filled_simdgroup_matrix<bfloat, 8, 8>((bfloat)1.0009f);
  simdgroup_matrix<bfloat, 8, 8> c0 =
      make_filled_simdgroup_matrix<bfloat, 8, 8>((bfloat)0.0f);
  simdgroup_matrix<bfloat, 8, 8> c1 = c0, c2 = c0, c3 = c0;
  for (int i = 0; i < iters; ++i) {
    simdgroup_multiply_accumulate(c0, a, b, c0);
    simdgroup_multiply_accumulate(c1, a, b, c1);
    simdgroup_multiply_accumulate(c2, a, b, c2);
    simdgroup_multiply_accumulate(c3, a, b, c3);
  }
  simdgroup_multiply_accumulate(c0, c1, c2, c3);   // fold: defeat DCE
  threadgroup bfloat sink[64];
  simdgroup_store(c0, sink, 8);
  if (gid == 0) { out[0] = (float)sink[simd_lid & 63]; }
}

// Shared-expert sigmoid gate (dense f16): g[t] = sigmoid(w[1,K] . x[t]).
// One simdgroup per input row (tid.y = row). grid {32, M, 1}, tg {32, 1, 1}.
kernel void dense_moe_gate_f16(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [1, K]
    const device VPIPE_ELT* x        [[buffer(1)]],   // [M, K]
    device VPIPE_ELT*       outg      [[buffer(2)]],   // [M]
    const constant int&     K         [[buffer(3)]],
    uint3 tid     [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
  const device VPIPE_ELT* xr = x + (int64_t)tid.y * (int64_t)K;
  float acc = 0.0f;
  for (int k = (int)simd_lid; k < K; k += DG_SIMD_SIZE) {
    acc += (float)w[k] * (float)xr[k];
  }
  acc = simd_sum(acc);
  if (simd_lid == 0) {
    outg[tid.y] = (VPIPE_ELT)(1.0f / (1.0f + metal::exp(-acc)));
  }
}

// ---------------------------------------------------------------------
// DIRECT (im2col-free) 3x3 conv2d: the same [M,K]x[N,K]^T simdgroup-MMA GEMM
// as dense_gemm_t_bm64bn64_f16, but the activation tile is GATHERED from the
// NHWC map into threadgroup memory instead of read from a materialized
// [H*W, 9*Cin] im2col scratch. Only the X staging differs -- the weight
// loader, the BlockMMA and the bias/store epilogue are the proven ones.
//
//   out[oy,ox,oc] = sum_{ky,kx,ci} in[oy*S + ky - pad, ox*S + kx - pad, ci]
//                                  * W[oc, (ky*3+kx)*Cin + ci]
// STRIDE 1 uses pad 1 (iy = oy + ky - 1), matching im2col_hwc_3x3_f16;
// STRIDE 2 uses pad (0,1,0,1) (iy = oy*2 + ky), matching the _s2 twin. So a
// caller swaps either entry point in for its im2col + dense_gemm_t pair with
// no other change (and no `col` scratch, hence no row banding).
//
// Why it wins on M4: the im2col round-trip is ~0.3 GB of DRAM write + read per
// large VAE conv that this path never touches -- the 3x3 halo is re-read from
// the (cache-resident) activation per K-tile instead. The tap/channel split of
// the contraction index k = tap*Cin + ci is 32-BIT math throughout; the flat
// element index that forced 64-bit divides in the im2col kernels never exists
// here (the tile's base is 64-bit, the in-tile offsets are not).
//
//   0:in[H*W,Cin] 1:W[Cout,9*Cin] 2:bias[Cout] 3:out[OH*OW,Cout]
//   4:H 5:W 6:Cin 7:Cout 8:OH 9:OW 10:has_bias
//   dispatch {ceil(Cout/BN)*32, ceil(OH*OW/BM)*2, 2}, tg {32,2,2}
//
// FUSED FORMS, for a decoder that would otherwise pay a whole memory pass
// per op around every conv (the tiny autoencoders: measured 20-45% of a
// preview in ReLU / residual / upsample passes that each read and wrote a
// full activation at one element per thread):
//   UP == 2   the input is NEAREST-UPSAMPLED 2x on the fly: H/Wi are the
//             SOURCE dims, OH/OW = 2H/2Wi, and a tap at upsampled (iy, ix)
//             reads source (iy/2, ix/2) -- the 4x-larger intermediate is
//             never written. Stride 1 only.
//   EPI == 1  y = relu(conv + bias)
//   EPI == 2  y = relu(conv + bias + res), `res` an [OH*OW, Cout] map
//   CAT == 1  the input is the channel CONCAT of two maps, `inp` then
//             `inp2`, each Cin/2 wide -- read in place, so the [H*W, Cin]
//             concat is never materialized (a TAEHV MemBlock's [x, past]).
//             Cin/2 must be a multiple of 4, and of BK for the fast gather.
//   EPI == 3  y = leaky_relu(conv + bias, 0.2)
//   EPI == 4  y = leaky_relu(conv + bias + res, 0.2)
//   EPI == 5  y = silu(conv + bias)
//   S2PAD == 1  a stride-2 conv padded SYMMETRICALLY, torch's
//             Conv2d(k3, s2, p1): iy = 2*oy + ky - 1 (RIFE's IFNet). The
//             default 0 is the encoders' (0,1,0,1) pad above.
//   EPI == 6  y = conv + bias + res (no activation: a residual unit
//             whose activations come BEFORE its convs, DPT's)
//   SHUF == s (2, 4)  the input is a stride-s TRANSPOSED conv's GEMM
//             output read in place: an [H * Wi, s * s * Cin] map whose
//             row (y, x) holds the s x s output pixels (s y + dy, s x +
//             dx) in (dy, dx, c) order. H/Wi are that map's dims, OH/OW
//             the unshuffled s H x s Wi, so the [s H * s Wi, Cin] map is
//             never written. Stride 1, no upsample, no concat.
// all on the fp32 accumulator, so the fused output is rounded once where
// the unfused chain rounded after every op.
template <typename T, const int BM, const int BK, const int BN,
          const int STRIDE, const int UP = 1, const int EPI = 0,
          const int CAT = 0, const int S2PAD = 0, const int SHUF = 1>
METAL_FUNC void conv3x3_gemm_impl(
    const device T* inp,
    const device T* Wt,
    const device T* bias,
    device T*       y,
    threadgroup T*  Xs,
    threadgroup T*  Ws,
    const constant int& H,
    const constant int& Wi,
    const constant int& Cin,
    const constant int& Cout,
    const constant int& OH,
    const constant int& OW,
    const constant int& has_bias,
    const device T* res,
    const device T* inp2,
    uint3 tid,
    uint  simd_gid,
    uint  simd_lid,
    uint  lid) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(UP == 1 || (UP == 2 && STRIDE == 1),
                "the fused upsample is stride-1 only");
  static_assert(SHUF == 1 || (UP == 1 && CAT == 0 && STRIDE == 1),
                "a shuffled input is stride-1, unconcatenated, at scale");
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int THREADS = WM * WN * SIMD_SIZE;
  // The bounds a tap is checked against: the UPSAMPLED map's when UP == 2,
  // before the tap is folded back onto the source pixel it duplicates.
  const int LH = H * UP * SHUF, LW = Wi * UP * SHUF;
  // A shuffled input's row holds SHUF * SHUF pixels of CS channels.
  constexpr int SS = SHUF * SHUF;
  // The row stride of the map a channel is read from: each concat half
  // holds Cin/2 channels per pixel.
  const int CS = CAT ? Cin / 2 : Cin;

  using mma_t = mlx::steel::BlockMMA<
      T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded, float>;
  using loader_w_t =
      mlx::steel::BlockLoader<T, BN, BK, BK_padded, 1, THREADS>;

  const int K = 9 * Cin;                 // contraction: taps * channels
  const int M = OH * OW;                 // flattened output pixels
  const int y_row = tid.y * BM;          // pixel-tile base
  const int y_col = tid.x * BN;          // channel-tile base
  if (y_row >= M || y_col >= Cout) { return; }

  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, Cout - y_col);
  loader_w_t loader_w(Wt + y_col * static_cast<int64_t>(K), K, Ws, simd_gid,
                      simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  // Integer division is the whole cost of a gather, so hoist all of it out of
  // the K loop -- and when the channel count allows, read the tile as VECTORS.
  //
  // The structural fact: with Cin % BK == 0 every column of a K tile shares one
  // tap (k0 is a multiple of BK, so k0/Cin is constant across [k0, k0+BK)).
  // The tile is then BK CONTIGUOUS channels of ONE input pixel per output row
  // -- a 64-byte run. Reading it as half4 puts a row in one transaction and
  // cuts load instructions 4x versus the scalar form.
  //
  // Layout: TPR threads cover a row's BK channels, RPP rows land per pass, and
  // each thread owns ROWS_V rows whose (oy, ox) are computed ONCE here. The
  // scalar fallback (Cin % BK != 0, i.e. the tiny conv_in) keeps its divides
  // inline; the host does not route those here.
  static_assert(BM * BK % THREADS == 0, "tile must divide evenly by threads");
  static_assert(THREADS % BK == 0, "column must be thread-invariant");
  static_assert(BK % 4 == 0, "vector gather needs BK divisible by 4");
  constexpr int TPR = BK / 4;                  // threads per row (vector path)
  constexpr int RPP = THREADS / TPR;           // rows staged per pass
  constexpr int ROWS_V = BM / RPP;             // rows each thread owns
  const int vec_ok = (Cin % BK) == 0;
  const int rl = (int)lid / TPR;               // this thread's row slot
  const int cl = ((int)lid % TPR) * 4;         // this thread's channel quad
  int oyv[ROWS_V], oxv[ROWS_V];
  for (int n = 0; n < ROWS_V; ++n) {
    const int p = y_row + rl + n * RPP;
    const int oy = p / OW;
    oyv[n] = oy;
    oxv[n] = p - oy * OW;
  }

  for (int k = 0; k < K; k += BK) {
    const short kt = (K - k) < BK ? (short)(K - k) : (short)BK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Stage the activation tile: Xs[i, j] is the im2col entry for output pixel
    // (y_row + i), contraction column (k + j) -- zero outside the image (the
    // pad the im2col kernels write explicitly) and zero past the row/col tail,
    // so the MMA sees the same operand the materialized path would have.
    if (vec_ok) {
      // One tap for the whole tile: two divides here, none per element.
      const int tap = k / Cin;
      const int ci = k - tap * Cin + cl;
      const int ky = tap / 3, kx = tap - ky * 3;
      for (int n = 0; n < ROWS_V; ++n) {
        const int i = rl + n * RPP;
        vec<T, 4> v = vec<T, 4>(T(0));
        if (i < num_els) {
          const int iy = (STRIDE == 2) ? (oyv[n] * 2 + ky - S2PAD)
                                       : (oyv[n] + ky - 1);
          const int ix = (STRIDE == 2) ? (oxv[n] * 2 + kx - S2PAD)
                                       : (oxv[n] + kx - 1);
          if (iy >= 0 && iy < LH && ix >= 0 && ix < LW) {
            // Cin and ci are multiples of 4, so this is 8-byte aligned; a
            // concat half is too (CS % 4 == 0), and a quad never straddles
            // the two.
            const bool hi = CAT && ci >= CS;
            const int sy = iy / (UP * SHUF), sx = ix / (UP * SHUF);
            const int sub = SHUF > 1 ? (iy - sy * SHUF) * SHUF +
                                           (ix - sx * SHUF)
                                     : 0;
            v = *reinterpret_cast<const device vec<T, 4>*>(
                (hi ? inp2 : inp) + ((int64_t)sy * Wi + sx) * (CS * SS) +
                sub * CS + (hi ? ci - CS : ci));
          }
        }
        *reinterpret_cast<threadgroup vec<T, 4>*>(Xs + i * BK_padded + cl) = v;
      }
    } else {
      // General fallback: Cin not a multiple of BK, so tap/ci vary within the
      // tile and the divides stay per element. Correct, not fast -- the host
      // keeps such shapes on im2col.
      for (int e = (int)lid; e < BM * BK; e += THREADS) {
        const int i = e / BK, j = e - i * BK;
        T v = (T)0;
        if (j < kt && i < num_els) {
          const int p = y_row + i;
          const int oy = p / OW, ox = p - oy * OW;
          const int kk = k + j;
          const int tap = kk / Cin, ci = kk - tap * Cin;
          const int ky = tap / 3, kx = tap - ky * 3;
          const int iy = (STRIDE == 2) ? (oy * 2 + ky - S2PAD) : (oy + ky - 1);
          const int ix = (STRIDE == 2) ? (ox * 2 + kx - S2PAD) : (ox + kx - 1);
          if (iy >= 0 && iy < LH && ix >= 0 && ix < LW) {
            const bool hi = CAT && ci >= CS;
            const int sy = iy / (UP * SHUF), sx = ix / (UP * SHUF);
            const int sub = SHUF > 1 ? (iy - sy * SHUF) * SHUF +
                                           (ix - sx * SHUF)
                                     : 0;
            v = (hi ? inp2 : inp)[((int64_t)sy * Wi + sx) * (CS * SS) +
                                  sub * CS + (hi ? ci - CS : ci)];
          }
        }
        Xs[i * BK_padded + j] = v;
      }
    }
    if (num_outs < BN || kt < BK) {
      loader_w.load_safe(short2(kt, num_outs));
    } else {
      loader_w.load_unsafe();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(Xs, Ws);
    loader_w.next();
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  device T* yp = y + y_row * static_cast<int64_t>(Cout) + y_col;
  const device T* rp = res + y_row * static_cast<int64_t>(Cout) + y_col;
  if (num_els < BM || num_outs < BN) {
    if (has_bias) {
      BiasAddEpilogue op;
      mma_op.apply_epilogue_safe(bias + y_col, 0, 1, short2(num_outs, num_els),
                                 op);
    }
    if (EPI == 2 || EPI == 4 || EPI == 6) {
      BiasAddEpilogue op;
      mma_op.apply_epilogue_safe(rp, Cout, 1, short2(num_outs, num_els), op);
    }
    if (EPI == 1 || EPI == 2) { mma_op.apply_epilogue(ReluEpilogue()); }
    if (EPI == 3 || EPI == 4) {
      mma_op.apply_epilogue(LeakyRelu02Epilogue());
    }
    if (EPI == 5) { mma_op.apply_epilogue(SiluEpilogue()); }
    mma_op.store_result_safe(yp, Cout, short2(num_outs, num_els));
  } else {
    if (has_bias) {
      BiasAddEpilogue op;
      mma_op.apply_epilogue(bias + y_col, 0, 1, op);
    }
    if (EPI == 2 || EPI == 4 || EPI == 6) {
      BiasAddEpilogue op;
      mma_op.apply_epilogue(rp, Cout, 1, op);
    }
    if (EPI == 1 || EPI == 2) { mma_op.apply_epilogue(ReluEpilogue()); }
    if (EPI == 3 || EPI == 4) {
      mma_op.apply_epilogue(LeakyRelu02Epilogue());
    }
    if (EPI == 5) { mma_op.apply_epilogue(SiluEpilogue()); }
    mma_op.store_result(yp, Cout);
  }
}

#define VPIPE_CONV3X3_GEMM_ENTRY(NAME, BM_, BN_, STRIDE_)                     \
  kernel void NAME(                                                           \
      const device VPIPE_ELT* inp  [[buffer(0)]],                             \
      const device VPIPE_ELT* Wt   [[buffer(1)]],                             \
      const device VPIPE_ELT* bias [[buffer(2)]],                             \
      device VPIPE_ELT*       y    [[buffer(3)]],                             \
      const constant int& H        [[buffer(4)]],                             \
      const constant int& Wi       [[buffer(5)]],                             \
      const constant int& Cin      [[buffer(6)]],                             \
      const constant int& Cout     [[buffer(7)]],                             \
      const constant int& OH       [[buffer(8)]],                             \
      const constant int& OW       [[buffer(9)]],                             \
      const constant int& has_bias [[buffer(10)]],                            \
      uint3 tid      [[threadgroup_position_in_grid]],                        \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint  simd_lid [[thread_index_in_simdgroup]],                           \
      uint  lid      [[thread_index_in_threadgroup]])                         \
  {                                                                           \
    constexpr int BK = 32;                                                    \
    constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));                  \
    threadgroup VPIPE_ELT Xs[BM_ * BK_padded];                                \
    threadgroup VPIPE_ELT Ws[BN_ * BK_padded];                                \
    conv3x3_gemm_impl<VPIPE_ELT, BM_, BK, BN_, STRIDE_>(                      \
        inp, Wt, bias, y, Xs, Ws, H, Wi, Cin, Cout, OH, OW, has_bias,         \
        (const device VPIPE_ELT*)nullptr, (const device VPIPE_ELT*)nullptr,   \
        tid, simd_gid, simd_lid, lid);                                        \
  }

// The fused forms (see conv3x3_gemm_impl). Their own entry points, so the
// plain ones keep their exact signature for every caller that exists:
// buffer 11 is the residual, read only when EPI == 2, and buffer 12 the
// concat's second half, read only when CAT == 1 (bind anything valid
// otherwise). OH/OW are the OUTPUT dims -- 2H x 2Wi when UP == 2.
#define VPIPE_CONV3X3_GEMM_FUSED_ENTRY(NAME, BM_, BN_, UP_, EPI_, CAT_)      \
  kernel void NAME(                                                           \
      const device VPIPE_ELT* inp  [[buffer(0)]],                             \
      const device VPIPE_ELT* Wt   [[buffer(1)]],                             \
      const device VPIPE_ELT* bias [[buffer(2)]],                             \
      device VPIPE_ELT*       y    [[buffer(3)]],                             \
      const constant int& H        [[buffer(4)]],                             \
      const constant int& Wi       [[buffer(5)]],                             \
      const constant int& Cin      [[buffer(6)]],                             \
      const constant int& Cout     [[buffer(7)]],                             \
      const constant int& OH       [[buffer(8)]],                             \
      const constant int& OW       [[buffer(9)]],                             \
      const constant int& has_bias [[buffer(10)]],                            \
      const device VPIPE_ELT* res  [[buffer(11)]],                            \
      const device VPIPE_ELT* inp2 [[buffer(12)]],                            \
      uint3 tid      [[threadgroup_position_in_grid]],                        \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint  simd_lid [[thread_index_in_simdgroup]],                           \
      uint  lid      [[thread_index_in_threadgroup]])                         \
  {                                                                           \
    constexpr int BK = 32;                                                    \
    constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));                  \
    threadgroup VPIPE_ELT Xs[BM_ * BK_padded];                                \
    threadgroup VPIPE_ELT Ws[BN_ * BK_padded];                                \
    conv3x3_gemm_impl<VPIPE_ELT, BM_, BK, BN_, 1, UP_, EPI_, CAT_>(           \
        inp, Wt, bias, y, Xs, Ws, H, Wi, Cin, Cout, OH, OW, has_bias, res,    \
        inp2, tid, simd_gid, simd_lid, lid);                                  \
  }

// BN=128: the activation tile is re-read once per CHANNEL tile, so total
// activation traffic scales with Cout/BN -- at the VAE's cout=128 trunk that is
// 2 passes at BN=64 and 1 at BN=128, and at cout=512 it is 8 vs 4. The weight
// tile grows instead, but the VAE's whole 3x3 weight matrix is <= 512*4608*2 =
// 4.7 MB and stays cached, so this trades a cached re-read for an uncached one.
VPIPE_CONV3X3_GEMM_ENTRY(conv3x3_gemm_s1_bn128_f16, 64, 128, 1)
VPIPE_CONV3X3_GEMM_ENTRY(conv3x3_gemm_s2_bn128_f16, 64, 128, 2)
VPIPE_CONV3X3_GEMM_ENTRY(conv3x3_gemm_s1_bn64_f16, 64, 64, 1)
VPIPE_CONV3X3_GEMM_ENTRY(conv3x3_gemm_s1_bn32_f16, 64, 32, 1)
VPIPE_CONV3X3_GEMM_ENTRY(conv3x3_gemm_s2_bn64_f16, 64, 64, 2)
VPIPE_CONV3X3_GEMM_ENTRY(conv3x3_gemm_s2_bn32_f16, 64, 32, 2)

VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_s1_bn64_relu_f16, 64, 64, 1, 1, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_s1_bn32_relu_f16, 64, 32, 1, 1, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_s1_bn64_addrelu_f16,
                               64, 64, 1, 2, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_s1_bn32_addrelu_f16,
                               64, 32, 1, 2, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_up2_bn64_f16, 64, 64, 2, 0, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_up2_bn32_f16, 64, 32, 2, 0, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_up2_bn64_relu_f16, 64, 64, 2, 1, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_up2_bn32_relu_f16, 64, 32, 2, 1, 0)
// ESRGAN's nearest x2 then LeakyReLU(0.2). Buffers 11 and 12 are unread.
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_up2_bn64_lrelu_f16,
                               64, 64, 2, 3, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_up2_bn32_lrelu_f16,
                               64, 32, 2, 3, 0)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_s1_bn64_cat_relu_f16,
                               64, 64, 1, 1, 1)
VPIPE_CONV3X3_GEMM_FUSED_ENTRY(conv3x3_gemm_s1_bn32_cat_relu_f16,
                               64, 32, 1, 1, 1)

// RIFE's IFNet (generative-models/rife/): every conv activates with
// LeakyReLU(0.2), its ResConv adds its input back before that, and its
// stride-2 convs pad symmetrically (torch's p1). The FUSED entry's
// buffers (11 the residual, 12 unused), any STRIDE.
#define VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(NAME, BM_, BN_, STRIDE_, EPI_, S2PAD_) \
  kernel void NAME(                                                           \
      const device VPIPE_ELT* inp  [[buffer(0)]],                             \
      const device VPIPE_ELT* Wt   [[buffer(1)]],                             \
      const device VPIPE_ELT* bias [[buffer(2)]],                             \
      device VPIPE_ELT*       y    [[buffer(3)]],                             \
      const constant int& H        [[buffer(4)]],                             \
      const constant int& Wi       [[buffer(5)]],                             \
      const constant int& Cin      [[buffer(6)]],                             \
      const constant int& Cout     [[buffer(7)]],                             \
      const constant int& OH       [[buffer(8)]],                             \
      const constant int& OW       [[buffer(9)]],                             \
      const constant int& has_bias [[buffer(10)]],                            \
      const device VPIPE_ELT* res  [[buffer(11)]],                            \
      uint3 tid      [[threadgroup_position_in_grid]],                        \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint  simd_lid [[thread_index_in_simdgroup]],                           \
      uint  lid      [[thread_index_in_threadgroup]])                         \
  {                                                                           \
    constexpr int BK = 32;                                                    \
    constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));                  \
    threadgroup VPIPE_ELT Xs[BM_ * BK_padded];                                \
    threadgroup VPIPE_ELT Ws[BN_ * BK_padded];                                \
    conv3x3_gemm_impl<VPIPE_ELT, BM_, BK, BN_, STRIDE_, 1, EPI_, 0, S2PAD_>(  \
        inp, Wt, bias, y, Xs, Ws, H, Wi, Cin, Cout, OH, OW, has_bias, res,    \
        (const device VPIPE_ELT*)nullptr, tid, simd_gid, simd_lid, lid);      \
  }

VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s1_bn64_lrelu_f16, 64, 64, 1, 3, 0)
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s1_bn32_lrelu_f16, 64, 32, 1, 3, 0)
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s1_bn64_addlrelu_f16,
                               64, 64, 1, 4, 0)
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s1_bn32_addlrelu_f16,
                               64, 32, 1, 4, 0)
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s2p1_bn64_lrelu_f16,
                               64, 64, 2, 3, 1)
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s2p1_bn32_lrelu_f16,
                               64, 32, 2, 3, 1)
// RelayVSR (generative-models/relayvsr/): the decoder's frame encoder --
// Conv2d(k3, s2, p1) + SiLU twice, Conv2d(k3, s1, p1) + SiLU -- and the
// keyframe DiT's source projection, a plain Conv2d(k3, s2, p1) whose
// output is normed before it activates. The same entry shape (buffer 11
// unread at EPI 0 and 5; bind anything valid).
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s2p1_bn64_silu_f16,
                               64, 64, 2, 5, 1)
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s1_bn64_silu_f16,
                               64, 64, 1, 5, 0)
VPIPE_CONV3X3_GEMM_LEAKY_ENTRY(conv3x3_gemm_s2p1_bn128_f16,
                               64, 128, 2, 0, 1)

// Depth Pro 2's DPT decoder (generative-models/depth-pro-2/): its residual
// units add their input back with no activation after (EPI 6), and its
// convs read a transposed conv's GEMM output in place (SHUF): the
// reassembled 4x / 2x levels and the 2x deconvs of the decoder and the
// head. Buffer 11 the residual (read at EPI 6 only; bind anything valid).
#define VPIPE_CONV3X3_GEMM_DP2_ENTRY(NAME, BN_, EPI_, SHUF_)                 \
  kernel void NAME(                                                           \
      const device VPIPE_ELT* inp  [[buffer(0)]],                             \
      const device VPIPE_ELT* Wt   [[buffer(1)]],                             \
      const device VPIPE_ELT* bias [[buffer(2)]],                             \
      device VPIPE_ELT*       y    [[buffer(3)]],                             \
      const constant int& H        [[buffer(4)]],                             \
      const constant int& Wi       [[buffer(5)]],                             \
      const constant int& Cin      [[buffer(6)]],                             \
      const constant int& Cout     [[buffer(7)]],                             \
      const constant int& OH       [[buffer(8)]],                             \
      const constant int& OW       [[buffer(9)]],                             \
      const constant int& has_bias [[buffer(10)]],                            \
      const device VPIPE_ELT* res  [[buffer(11)]],                            \
      uint3 tid      [[threadgroup_position_in_grid]],                        \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint  simd_lid [[thread_index_in_simdgroup]],                           \
      uint  lid      [[thread_index_in_threadgroup]])                         \
  {                                                                           \
    constexpr int BK = 32;                                                    \
    constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));                  \
    threadgroup VPIPE_ELT Xs[64 * BK_padded];                                 \
    threadgroup VPIPE_ELT Ws[BN_ * BK_padded];                                \
    conv3x3_gemm_impl<VPIPE_ELT, 64, BK, BN_, 1, 1, EPI_, 0, 0, SHUF_>(       \
        inp, Wt, bias, y, Xs, Ws, H, Wi, Cin, Cout, OH, OW, has_bias, res,    \
        (const device VPIPE_ELT*)nullptr, tid, simd_gid, simd_lid, lid);      \
  }

VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_s1_bn64_add_f16, 64, 6, 1)
VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_s1_bn32_add_f16, 32, 6, 1)
VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_shuf2_bn128_f16, 128, 0, 2)
VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_shuf2_bn64_f16, 64, 0, 2)
VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_shuf2_bn32_f16, 32, 0, 2)
VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_shuf2_bn32_relu_f16, 32, 1, 2)
VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_shuf4_bn128_f16, 128, 0, 4)
VPIPE_CONV3X3_GEMM_DP2_ENTRY(conv3x3_gemm_shuf4_bn64_f16, 64, 0, 4)

// ---- the tiny autoencoders' ConvNeXt-style block ---------------------------
//
// TAESD's SuperBlock (taeqi2_1_tinier's low-resolution stages):
//   y = x + W_down relu(W_up dw7x7(x) + b_up)
// over a channel-LAST [H * W, C] map. The two 1x1s are the GEMMs above
// (the up projection with its ReLU in the epilogue, the down one
// accumulating onto y); this is the depthwise conv in front of them.

// The 1x1 conv + ReLU twins of dense_gemm_t_bm64_f16 / _bm64bn64_f16:
// relu(x @ W^T + bias), one rounding. Same buffers, grid and tile.
kernel void dense_gemm_t_bm64_relu_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/0,
                    float, /*ACC=*/false, /*BAND=*/false, /*RELU=*/true>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

kernel void dense_gemm_t_bm64bn64_relu_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 64;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/0,
                    float, /*ACC=*/false, /*BAND=*/false, /*RELU=*/true>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

// The fc1 + exact-GELU twins of dense_gemm_t_bm64_f16 / _bm64bn64_f16:
// gelu(x @ W^T + bias), one rounding. Same buffers, grid and tile.
kernel void dense_gemm_t_bm64_gelu_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/0,
                    float, /*ACC=*/false, /*BAND=*/false, /*RELU=*/false,
                    /*GELU=*/true>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

kernel void dense_gemm_t_bm64bn64_gelu_f16(
    const device VPIPE_ELT*  x        [[buffer(0)]],
    const device VPIPE_ELT*  W        [[buffer(1)]],
    const device VPIPE_ELT*  bias     [[buffer(2)]],
    device VPIPE_ELT*        y        [[buffer(3)]],
    const constant int& K        [[buffer(4)]],
    const constant int& N        [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& has_bias [[buffer(7)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  constexpr int BM = 64, BK = 32, BN = 64;
  constexpr int BK_padded = (BK + 16 / sizeof(VPIPE_ELT));
  threadgroup VPIPE_ELT Xs[BM * BK_padded];
  threadgroup VPIPE_ELT Ws[BN * BK_padded];
  dense_gemm_t_impl<VPIPE_ELT, /*aligned_N=*/false, BM, BK, BN, /*CAUSAL=*/0,
                    float, /*ACC=*/false, /*BAND=*/false, /*RELU=*/false,
                    /*GELU=*/true>(
      x, W, bias, y, Xs, Ws, K, N, M, has_bias, /*q_offset=*/0, /*window=*/0,
      tid, simd_gid, simd_lid);
}

// Depthwise 7x7, zero padding 3, no bias: y[p, c] = sum over the 49 taps
// of w[tap, c] * x[p + tap offset, c], in f32 with one rounding. `w` is
// TAP-major [49, C], so a tap's weights for neighbouring channels are
// neighbours, as the activation's are. One thread a (pixel, channel),
// the channels fastest: a simdgroup reads 32 consecutive halves of each
// neighbour row. With `copy` set it also writes x itself into `xc` --
// the block's residual, which the down projection then accumulates onto
// (it reads the centre tap here anyway).
//
//   0:x[H*W, C]  1:w[49, C]  2:y[H*W, C]  3:xc[H*W, C]
//   4:H  5:W  6:C  7:copy
// grid (C, W, H) threads.
kernel void dwconv7x7_hwc_f16(
    const device VPIPE_ELT* x    [[buffer(0)]],
    const device VPIPE_ELT* w    [[buffer(1)]],
    device VPIPE_ELT*       y    [[buffer(2)]],
    device VPIPE_ELT*       xc   [[buffer(3)]],
    const constant int&     H    [[buffer(4)]],
    const constant int&     W    [[buffer(5)]],
    const constant int&     C    [[buffer(6)]],
    const constant int&     copy [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x, px = (int)gid.y, py = (int)gid.z;
  if (c >= C || px >= W || py >= H) { return; }
  float acc = 0.0f;
  for (int ky = 0; ky < 7; ++ky) {
    const int iy = py + ky - 3;
    if (iy < 0 || iy >= H) { continue; }
    for (int kx = 0; kx < 7; ++kx) {
      const int ix = px + kx - 3;
      if (ix < 0 || ix >= W) { continue; }
      acc = fma((float)x[((ulong)iy * W + ix) * C + c],
                (float)w[(ulong)(ky * 7 + kx) * C + c], acc);
    }
  }
  const ulong o = ((ulong)py * W + px) * C + c;
  y[o] = (VPIPE_ELT)acc;
  if (copy != 0) { xc[o] = x[o]; }
}
