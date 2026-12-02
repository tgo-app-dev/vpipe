// magi2_q.metal -- MAGI-2-preview's routed experts without matrix cores
// over a MODEL-QUANTIZE PACK (4 or 8 bits, groups of 64 along each
// tensor's last axis, bf16 scales and biases): the staged kernel's body
// (magi2_experts.h) with the weights widened as they are read. Its own
// library (magi2_q_bf16), loaded only where a pack runs.
// Buffers as magi2_moe_expert_tg's, the codes at 5 / 6 / 7 and the
// scales / biases at 11 / 12 (Wg), 13 / 14 (Wu), 15 / 16 (Wd).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif
typedef VPIPE_ELT elt;

#include "ops/magi2_experts.h"

#define MAGI2_TG_Q(B)                                                        \
  kernel void magi2_moe_expert_tg_q##B(                                      \
      const device elt* X [[buffer(0)]],                                     \
      const device int* srow [[buffer(1)]],                                  \
      const device int* sdst [[buffer(2)]],                                  \
      const device float* prob [[buffer(3)]],                                \
      const device int* tile2e [[buffer(4)]],                                \
      const device uint* Qg [[buffer(5)]],                                   \
      const device uint* Qu [[buffer(6)]],                                   \
      const device uint* Qd [[buffer(7)]], device float* Y [[buffer(8)]],    \
      constant int& I [[buffer(9)]],                                         \
      const device elt* Sg [[buffer(11)]],                                   \
      const device elt* Zg [[buffer(12)]],                                   \
      const device elt* Su [[buffer(13)]],                                   \
      const device elt* Zu [[buffer(14)]],                                   \
      const device elt* Sd [[buffer(15)]],                                   \
      const device elt* Zd [[buffer(16)]],                                   \
      uint tile [[threadgroup_position_in_grid]],                            \
      uint lid [[thread_position_in_threadgroup]],                           \
      uint sg [[simdgroup_index_in_threadgroup]],                            \
      uint sl [[thread_index_in_simdgroup]])                                 \
  {                                                                          \
    constexpr int ALD = kMagi2Ska + 8, HLD = kMagi2Se + 8;                   \
    constexpr int BLA = kMagi2Se + 8, BLD = kMagi2Dh + 8;                    \
    threadgroup elt As[kMagi2Tm * ALD];                                      \
    threadgroup elt Hs[kMagi2Tm * HLD];                                      \
    threadgroup elt Bs[2 * kMagi2Ska * BLA > kMagi2Skd * BLD                 \
                           ? 2 * kMagi2Ska * BLA : kMagi2Skd * BLD];         \
    const Magi2WAff<B> lg{Qg, Sg, Zg, I}, lu{Qu, Su, Zu, I};                 \
    const Magi2WAff<B> ld{Qd, Sd, Zd, kMagi2Dh};                             \
    magi2_expert_tg_body(X, srow, sdst, prob, tile2e, lg, lu, ld, Y, I,      \
                         tile, lid, sg, sl, As, Hs, Bs);                     \
  }
MAGI2_TG_Q(4)
MAGI2_TG_Q(8)
