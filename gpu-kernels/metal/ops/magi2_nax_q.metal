// magi2_nax_q.metal -- MAGI-2-preview's routed experts on the matrix cores
// over a MODEL-QUANTIZE PACK (4 or 8 bits, groups of 64 along each
// tensor's last axis, bf16 scales and biases): the bf16 kernel's body
// (magi2_nax_experts.h) with the weights widened as they are read. Its
// own library (magi2_nax_q_bf16), loaded only where a pack runs.
// Buffers as magi2_moe_expert_nax's, the codes at 5 / 6 / 7 and the
// scales / biases at 11 / 12 (Wg), 13 / 14 (Wu), 15 / 16 (Wd).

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

#define MAGI2_NAX_Q(B)                                                       \
  kernel void magi2_moe_expert_nax_q##B(                                     \
      const device elt* X [[buffer(0)]],                                     \
      const device int* srow [[buffer(1)]],                                  \
      const device int* sdst [[buffer(2)]],                                  \
      const device float* prob [[buffer(3)]],                                \
      const device int* tile2e [[buffer(4)]],                                \
      const device uint* Qg [[buffer(5)]],                                   \
      const device uint* Qu [[buffer(6)]],                                   \
      const device uint* Qd [[buffer(7)]], device float* Y [[buffer(8)]],    \
      constant int& I [[buffer(9)]], const device int* items [[buffer(10)]], \
      const device elt* Sg [[buffer(11)]],                                   \
      const device elt* Zg [[buffer(12)]],                                   \
      const device elt* Su [[buffer(13)]],                                   \
      const device elt* Zu [[buffer(14)]],                                   \
      const device elt* Sd [[buffer(15)]],                                   \
      const device elt* Zd [[buffer(16)]],                                   \
      uint tg [[threadgroup_position_in_grid]],                              \
      uint sgid [[simdgroup_index_in_threadgroup]])                          \
  {                                                                          \
    threadgroup elt Hs[64 * kDe];                                            \
    const WAff<B> lg{Qg, Sg, Zg, I}, lu{Qu, Su, Zu, I};                      \
    const WAff<B> ld{Qd, Sd, Zd, kDh};                                       \
    expert_nax_body(X, srow, sdst, prob, tile2e, lg, lu, ld, Y, I, items,    \
                    tg, sgid, Hs);                                           \
  }
MAGI2_NAX_Q(4)
MAGI2_NAX_Q(8)

#else

// Tensor ops unavailable for this target: stubs so the metallib builds.
// The loader binds them only on a GPU with matrix cores.
kernel void magi2_moe_expert_nax_q4(device float* Y [[buffer(8)]],
                                    uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}
kernel void magi2_moe_expert_nax_q8(device float* Y [[buffer(8)]],
                                    uint tid [[thread_position_in_grid]])
{
  (void)Y;
  (void)tid;
}

#endif
