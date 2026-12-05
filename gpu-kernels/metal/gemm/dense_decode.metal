// dense_decode.metal -- a decode step's and a verify's few rows over
// UNQUANTIZED weights where a hyper-connection model's release keeps them
// (Qwen4-35B-A3B): its 32-values-a-lane GEMV and its MoE in two launches.
// A library of its own (dense_decode / _bf16), loaded only where such a
// model runs: kernels in a widely shared library cost every user device
// memory at its first dispatch.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif

#include "gemm/dense_rows.h"

// 32 values a lane (a 1024-wide step, two of them at K 2048): on an M5
// Ultra Qwen4's decode GEMVs ran 1.2-2.7x the 8-value dense_gemv_t_f16 at
// its shapes (898 / 828 / 1149 GB/s at the GDN in-projection, attention
// q|k|v and the 1 GB head, against 645 / 620 / 432). A row from tid.x:
// grid.x 32 a decode row, 32 rows a verify's (dense_gemv_rows_t_f16's
// layout), each row the same sums -- a verify row stays a decode row.
// grid {32 rows, N / 4, 1}, tg {32, 2, 1}.
kernel void dense_gemv_t_v32_f16(
    const device VPIPE_ELT* x        [[buffer(0)]],
    const device VPIPE_ELT* W        [[buffer(1)]],
    device VPIPE_ELT*       y        [[buffer(2)]],
    const constant int&     K        [[buffer(3)]],
    const constant int&     N        [[buffer(4)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  dense_gemv_t_impl<VPIPE_ELT, /*RPS=*/4, /*VPT=*/32, /*NSG=*/2>(
      x + (int64_t)tid.x * K, W, y + (int64_t)tid.x * N, K, N, tid,
      simd_gid, simd_lid);
}

// THE DECODE STEP'S DENSE MoE IN TWO LAUNCHES (Qwen4's release: the
// routed experts as Hugging Face stacks them, a dense shared expert and
// gate) -- moe_up_fused_t / moe_down_fused_t's shape (affine_qmv.metal)
// over the dense gathers' arithmetic: a decode step's and a verify's rows,
// each row's values computed alike whatever the rows.

// The gate|up launch: threadgroup z < np runs pair z as
// dense_moe_gather_swiglu_split does, np + m the shared expert of row m,
// np + M the shared gates (dense_moe_gate_f16's sums, sigmoid) --
// threadgroup y the row, simdgroup 0. grid {32 (np + M + 1), 2 Y, 1}, tg
// {32, 2, 1}, Y = max(2 I / 8, 2 Sh / 8, M): one output block's pairs
// launched together, two rows' picks of one expert read once from DRAM.
kernel void dense_moe_up_fused(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [E, 2I, K] split
    const device VPIPE_ELT* x        [[buffer(3)]],   // [M, K]
    device VPIPE_ELT*       y        [[buffer(4)]],   // [np, I]
    const constant int&     K        [[buffer(5)]],
    const constant int&     N        [[buffer(6)]],   // 2I
    const device int*       pair_eid [[buffer(7)]],
    const constant int&     top_k    [[buffer(8)]],
    const device VPIPE_ELT* sw       [[buffer(9)]],   // [2Sh, K] interleaved
    device VPIPE_ELT*       sy       [[buffer(12)]],  // [M, Sh]
    const constant int&     s_out    [[buffer(13)]],  // 2Sh
    const device VPIPE_ELT* gw       [[buffer(14)]],  // [1, K]
    device VPIPE_ELT*       gout     [[buffer(17)]],  // [M]
    const constant int&     M        [[buffer(18)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  const int np = M * top_k;
  const int z = (int)tid.x;
  if (z < np) {
    if ((int)tid.y >= N / 8) { return; }
    const uint e = (uint)pair_eid[z];
    dense_swiglu_split_rows_<32>(
        w + (int64_t)e * (int64_t)N * (int64_t)K,
        x + (int64_t)(z / top_k) * (int64_t)K,
        y + (int64_t)z * (int64_t)(N / 2), K, N, (int)tid.y, simd_gid,
        simd_lid);
  } else if (z < np + M) {
    if ((int)tid.y >= s_out / 8) { return; }
    const int m = z - np;
    dense_swiglu_il_rows_(sw, x + (int64_t)m * (int64_t)K,
                          sy + (int64_t)m * (int64_t)(s_out / 2), K,
                          (int)tid.y, simd_gid, simd_lid);
  } else {
    if (simd_gid != 0 || (int)tid.y >= M) { return; }
    const device VPIPE_ELT* xr = x + (int64_t)tid.y * (int64_t)K;
    float acc = 0.0f;
    for (int k = (int)simd_lid; k < K; k += DG_SIMD_SIZE) {
      acc += (float)gw[k] * (float)xr[k];
    }
    acc = simd_sum(acc);
    if (simd_lid == 0) {
      gout[tid.y] = (VPIPE_ELT)(1.0f / (1.0f + metal::exp(-acc)));
    }
  }
}

// The down launch: threadgroup (m, y) -- output rows y * 8 .. of row m.
// Simdgroups 2 j and 2 j + 1 run pair m * top_k + j's four rows each,
// 2 top_k and 2 top_k + 1 the shared expert's; then eight threads add
// them up as moe_down_fused_t does (the routing weights, then the gated
// shared expert). top_k <= 15. grid {32 M, 2 (top_k + 1) H / 8, 1}, tg
// {32, 2 (top_k + 1), 1}.
kernel void dense_moe_down_fused(
    const device VPIPE_ELT* w        [[buffer(0)]],   // [E, H, I]
    const device VPIPE_ELT* x        [[buffer(3)]],   // [np, I]
    const device int*       pair_eid [[buffer(4)]],
    const device VPIPE_ELT* pw       [[buffer(5)]],   // [np] route weights
    const device VPIPE_ELT* sw       [[buffer(6)]],   // shared down [H, Sh]
    const device VPIPE_ELT* sx       [[buffer(9)]],   // [M, Sh]
    const device VPIPE_ELT* gate     [[buffer(10)]],  // [M]
    device VPIPE_ELT*       out      [[buffer(11)]],  // [M, H]
    const constant int&     inner    [[buffer(12)]],
    const constant int&     H        [[buffer(13)]],
    const constant int&     Sh       [[buffer(14)]],
    const constant int&     top_k    [[buffer(15)]],
    uint3 tid      [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  simd_lid [[thread_index_in_simdgroup]])
{
  threadgroup VPIPE_ELT part[16][8];
  const int m = (int)tid.x;
  const int j = (int)simd_gid / 2;
  const int out_row = (int)tid.y * 8 + ((int)simd_gid % 2) * 4;
  VPIPE_ELT r4[4];
  if (j < top_k) {
    const int p = m * top_k + j;
    const uint e = (uint)pair_eid[p];
    dense_rows4_<16>(w + (int64_t)e * (int64_t)H * (int64_t)inner,
                     x + (int64_t)p * (int64_t)inner, inner, out_row,
                     simd_lid, r4);
  } else {
    dense_rows4_<16>(sw, sx + (int64_t)m * (int64_t)Sh, Sh, out_row,
                     simd_lid, r4);
  }
  if (simd_lid == 0) {
    for (int r = 0; r < 4; ++r) {
      part[j][((int)simd_gid % 2) * 4 + r] = r4[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid != 0 || simd_lid >= 8) { return; }
  const int base = m * top_k;
  float acc = 0.0f;
  for (int s = 0; s < top_k; ++s) {
    acc += (float)pw[base + s] * (float)part[s][simd_lid];
  }
  const float moe = (float)(VPIPE_ELT)acc;
  const float g = (float)gate[m];
  out[(int64_t)m * H + tid.y * 8 + simd_lid] =
      (VPIPE_ELT)(moe + (float)(VPIPE_ELT)(g * (float)part[top_k][simd_lid]));
}
