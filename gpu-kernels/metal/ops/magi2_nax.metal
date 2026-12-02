// magi2_nax.metal -- MAGI-2-preview's ROUTED EXPERTS on the M5's matrix
// cores (NAX): the twin of magi2.metal's magi2_moe_expert, same buffers,
// same sorted-tile contract, same rounding points.
//
// A WORK ITEM (moe_tile_items_i32, two of the sort's 32-row tiles at a
// time, or an expert's odd last one) is up to 64 sorted slots of ONE expert,
// their rows of 256 gathered from X through srow, through
//   g = x Wg[e], u = x Wu[e]         ([256, I] each, f32 accumulation)
//   h = swiglu7(g, u)                (rounded to the element type)
//   y += h Wd[e]                     ([I, 256], f32 accumulation)
// over the expert's width in chunks of DE = 64, h never leaving the
// threadgroup; y times the pair's prob, written f32 [npad, 256] at its
// slot (pads, srow / sdst < 0, are neither read nor written).
//
// 8 simdgroups: WM = 4 down the item's rows (16 each), WN = 2 across. For a
// chunk, simdgroup (wm, wn) computes g and u for its 16 rows x 32 of the
// chunk's 64 columns (K = 256, A straight from X at the gathered rows, B
// straight from the weights), applies swiglu7 into the threadgroup's
// [64, DE] h; then, h whole, accumulates its 16 rows x 128 columns of y
// (K = DE, A from h, B from Wd). The fragments are NAX 16 x 16 tiles
// (nax.h's BaseNAXFrag) through matmul2d 16 x 32 x 16 -- a simdgroup's two
// adjacent column fragments a call. A simdgroup whose first row is a pad
// (a segment fills its slots from the first) or past the item computes
// nothing but keeps the barriers.
//
// Weights as the release stores them: Wg / Wu [E, 256, I], Wd [E, I, 256],
// row-major. Requires I % 64 == 0 (the host keeps the simdgroup kernel
// otherwise). Built only for the tensor-capable target (-std=metal4.0).
//   0:X 1:srow 2:sdst 3:prob 4:tile2e 5:Wg 6:Wu 7:Wd 8:Y 9:I 10:items
//   grid (256 * maxitems) threads, threadgroup 256
// QUANTIZED (magi2_nax_q.metal, its own library): a model-quantize pack's
// experts, each tensor quantized along its LAST axis -- the codes [E, rows,
// cols * B / 32] (u32, little-endian bit stream of a row) at 5 / 6 / 7,
// the elt scales and biases [E, rows, cols / 64] at 11 / 12 (Wg), 13 / 14
// (Wu), 15 / 16 (Wd). A fragment's four columns of a row lie in one group:
// each value fma(scale, code, bias) in f32, rounded once to the element
// type -- the weight a dequant to bf16 would hand the bf16 kernel, so a
// pair's sums are that kernel's over the dequantized weights.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

#if defined(__HAVE_TENSOR__)

#include "mlx/backend/metal/kernels/steel/attn/nax.h"

#include "ops/magi2_nax_experts.h"


kernel void magi2_moe_expert_nax(
    const device elt*   X      [[buffer(0)]],
    const device int*   srow   [[buffer(1)]],
    const device int*   sdst   [[buffer(2)]],
    const device float* prob   [[buffer(3)]],
    const device int*   tile2e [[buffer(4)]],
    const device elt*   Wg     [[buffer(5)]],
    const device elt*   Wu     [[buffer(6)]],
    const device elt*   Wd     [[buffer(7)]],
    device float*       Y      [[buffer(8)]],
    constant int&       I      [[buffer(9)]],
    const device int*   items  [[buffer(10)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
  threadgroup elt Hs[64 * kDe];
  const WBf16 lg{Wg, I}, lu{Wu, I}, ld{Wd, kDh};
  expert_nax_body(X, srow, sdst, prob, tile2e, lg, lu, ld, Y, I, items, tg,
                  sgid, Hs);
}


#else

// Tensor ops unavailable for this target: a stub so the metallib builds.
// The loader binds it only on a GPU with matrix cores.
kernel void magi2_moe_expert_nax(device float* Y [[buffer(8)]],
                                 uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}

#endif
