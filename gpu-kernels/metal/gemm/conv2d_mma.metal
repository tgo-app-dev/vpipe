// conv2d_mma.metal -- matrix-core (M5+) 3x3 conv2d that runs the 9*Cin
// reduction on the Metal 4 matmul2d units WITHOUT materializing an im2col
// column matrix in DRAM. Serves the Krea-2 (Qwen-Image) VAE, whose single-frame
// 3x3 convs are otherwise im2col (a [H*W, 9*Cin] DRAM scratch) -> dense_gemm.
// Here each threadgroup gathers its output tile's 3x3 neighbourhood straight
// into threadgroup memory (the im2col stays on-chip) and feeds the hardware
// matmul2d -- saving the ~9x im2col DRAM round-trip at the VAE's high
// resolutions.
//
//   out[oy, ox, oc] = sum_{ky,kx,ci} in[iy, ix, ci] * W[oc, (ky*3+kx)*Cin + ci]
//   stride 1: iy = oy + ky - 1          (pad 1)
//   stride 2: iy = 2*oy + ky            (pad (0,1,0,1): the encoders'
//             downsample, as im2col_hwc_3x3_s2 and the hardware op's
//             offset mode 3 -- it read 2*oy + ky - 1 until 2026-10-18, and
//             a downsample the hardware op declined (an output side not a
//             multiple of 8) came out a pixel shifted wherever the route
//             tune picked this kernel)
// Activation NHWC [H,W,Cin]; weights the SAME [Cout, 9*Cin] (ky,kx,ci)-flattened
// layout the im2col path already builds (no relayout); dest NHWO [OH,OW,Cout].
// A threadgroup owns a BM-output-pixel x BN-output-channel tile; the K loop
// walks the 9*Cin contraction in BK chunks, staging a dequant-free activation
// tile (with explicit zero-padding at the image border) + a weight tile into
// threadgroup memory and accumulating on the matrix units in f32 (one store
// rounding, matching the im2col+steel/matmul2d path).
//
//   0:in[H,W,Cin] 1:W[Cout,9*Cin] 2:out[OH,OW,Cout] 3:H 4:W 5:Cin 6:Cout 7:OH
//   8:OW.  dispatch (threads): {ceil(Cout/BN)*tg, ceil(OH*OW/BM), 1},
//   threadgroup {tg,1,1}, tg = SG*32. tgid.x -> channel tile, .y -> pixel tile.
//
// Built ONLY for the tensor-capable target (-std=metal4.0). STATUS: correct
// (bit-identical to im2col + matmul2d -- see conv2d_mma.matches_im2col and
// krea2_vae.decode_conv2d_vs_im2col) and, on M5, slower than im2col +
// dense_gemm_mma at every VAE shape: its high UMA bandwidth makes the im2col
// DRAM round-trip cheap while this kernel re-gathers each tile's 3x3 halo per
// K-chunk (redundant reads + index math + barriers). How much slower is NOT
// uniform, because the round trip it saves scales with 9*cin while the halo it
// re-reads scales with cout -- MEASURED on M5 (scaled probes, im2col/on-chip
// ms): 3->96 0.77/0.76, 16->384 1.72/2.70, 96->96 4.77/7.98, 192->96
// 9.03/15.90, 192->192 3.14/6.74, 384->384 2.19/7.88. From a tie at the
// narrowest cin to 3.6x at the widest. Which is why the VAE no longer hard-
// codes the answer: vae-conv3x3-tune.h times both per shape at first use
// (VPIPE_KREA2_CONV2D forces this kernel, VPIPE_KREA2_NO_CONV2D leaves it
// unloaded).
//
// The MPP convolution2d HARDWARE op (below) SUPERSEDES both: its multi-tile
// halo/offset semantics -- once undocumented and unverified -- are now probe-
// established (conv2d_mma.hw_op_* tests): set_offsets = dest-tile origin in
// dest pixel coords, the op gathers the source window itself from the full
// device NHWC activation INCLUDING the zero-filled "same" border halo, output
// channels tile via weight/dest slices, and the descriptor's compile-time
// source_dimensions can be RUNTIME-patched through the detail __run entry so
// one kernel serves every image size. Bit-identical to im2col + matmul2d and
// ~1.9-3.0x FASTER at the VAE decoder shapes (skips the [H*W, 9*Cin] im2col
// DRAM round-trip; ~12-13 TFLOP/s). See conv2d_hw_3x3_s1_f16.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef VPIPE_ELT
#define VPIPE_ELT half          // unsuffixed = f16; _bf16 build sets bfloat
#endif

#ifndef CV_BM
#define CV_BM 64
#endif
#ifndef CV_BN
#define CV_BN 64
#endif
#ifndef CV_BK
#define CV_BK 32
#endif
#ifndef CV_SG
#define CV_SG 4
#endif
#define CV_THREADS (CV_SG * 32)

#if defined(__HAVE_TENSOR__)

template <int STRIDE>
static inline void conv2d_mma_impl(
    const device VPIPE_ELT* inp, const device VPIPE_ELT* wt,
    device VPIPE_ELT* out, int H, int W, int Cin, int Cout, int OH, int OW,
    threadgroup VPIPE_ELT* Xs, threadgroup VPIPE_ELT* Ws,
    threadgroup float* Ysf, uint3 tgid, uint lid)
{
  const int K = 9 * Cin;                     // contraction (taps * channels)
  const int M = OH * OW;                      // flattened output pixels
  const int m0 = (int)tgid.y * CV_BM;         // pixel-tile base
  const int n0 = (int)tgid.x * CV_BN;         // channel-tile base

  constexpr auto desc = matmul2d_descriptor(
      CV_BM, CV_BN, CV_BK,
      /*transpose_left=*/false, /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<CV_SG>> op;
  using TT = tensor<threadgroup VPIPE_ELT, dextents<int32_t, 2>, tensor_inline>;
  auto cT = op.get_destination_cooperative_tensor<TT, TT, float>();
  for (auto it = cT.begin(); it != cT.end(); ++it) { *it = 0.0f; }

  for (int k0 = 0; k0 < K; k0 += CV_BK) {
    // Stage activation tile: Xs[i,j] = im2col row for output pixel (m0+i),
    // column (k0+j) -> the (ky,kx,ci) sample, zero when the 3x3 neighbour is
    // outside the image (standard pad-1 zero padding).
    for (int e = (int)lid; e < CV_BM * CV_BK; e += CV_THREADS) {
      const int i = e / CV_BK, j = e % CV_BK;
      const int p = m0 + i, k = k0 + j;
      VPIPE_ELT v = (VPIPE_ELT)0;
      // Guard k < K: K = 9*Cin need not be a multiple of BK, so the last chunk
      // over-reads -- those columns stage 0 (and their weights below too).
      if (p < M && k < K) {
        const int oy = p / OW, ox = p % OW;
        const int tap = k / Cin, ci = k - tap * Cin;   // (ky,kx,ci)
        const int ky = tap / 3, kx = tap - ky * 3;
        const int iy = STRIDE == 2 ? 2 * oy + ky : oy + ky - 1;
        const int ix = STRIDE == 2 ? 2 * ox + kx : ox + kx - 1;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
          v = inp[((int64_t)iy * W + ix) * Cin + ci];
        }
      }
      Xs[e] = v;
    }
    // Stage weight tile: Ws[i,j] = W[n0+i, k0+j] ([Cout, 9*Cin] row-major).
    for (int e = (int)lid; e < CV_BN * CV_BK; e += CV_THREADS) {
      const int i = e / CV_BK, j = e % CV_BK;
      const int nn = n0 + i, k = k0 + j;
      Ws[e] = (nn < Cout && k < K) ? wt[(int64_t)nn * K + k] : (VPIPE_ELT)0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TT tX(Xs, dextents<int32_t, 2>(CV_BK, CV_BM));
    TT tW(Ws, dextents<int32_t, 2>(CV_BK, CV_BN));
    op.run(tX, tW, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
  TS tYs(Ysf, dextents<int32_t, 2>(CV_BN, CV_BM));
  cT.store(tYs);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = (int)lid; e < CV_BM * CV_BN; e += CV_THREADS) {
    const int i = e / CV_BN, j = e % CV_BN;   // Ysf row-major [BM,BN]
    const int p = m0 + i, nn = n0 + j;
    if (p < M && nn < Cout) { out[(int64_t)p * Cout + nn] = (VPIPE_ELT)Ysf[e]; }
  }
}

kernel void conv2d_mma_3x3_s1_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& H    [[buffer(3)]],
    const constant int& W    [[buffer(4)]],
    const constant int& Cin  [[buffer(5)]],
    const constant int& Cout [[buffer(6)]],
    const constant int& OH   [[buffer(7)]],
    const constant int& OW   [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]])
{
  threadgroup VPIPE_ELT Xs[CV_BM * CV_BK];
  threadgroup VPIPE_ELT Ws[CV_BN * CV_BK];
  threadgroup float     Ysf[CV_BM * CV_BN];
  conv2d_mma_impl<1>(inp, wt, out, H, W, Cin, Cout, OH, OW, Xs, Ws, Ysf, tgid,
                     lid);
}

kernel void conv2d_mma_3x3_s2_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& H    [[buffer(3)]],
    const constant int& W    [[buffer(4)]],
    const constant int& Cin  [[buffer(5)]],
    const constant int& Cout [[buffer(6)]],
    const constant int& OH   [[buffer(7)]],
    const constant int& OW   [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]])
{
  threadgroup VPIPE_ELT Xs[CV_BM * CV_BK];
  threadgroup VPIPE_ELT Ws[CV_BN * CV_BK];
  threadgroup float     Ysf[CV_BM * CV_BN];
  conv2d_mma_impl<2>(inp, wt, out, H, W, Cin, Cout, OH, OW, Xs, Ws, Ysf, tgid,
                     lid);
}

// ---------------------------------------------------------------------
// MPP convolution2d HARDWARE-OP PROBE (conv2d_hw.probe). The mpp
// tensor_ops convolution2d op takes the FULL activation as a device
// NHWC tensor and positions each threadgroup's work via set_offsets --
// i.e. the op itself gathers the input window INCLUDING the halo
// (out-of-bounds rows/cols against the activation extents), which is
// exactly the gather-free mode the tgmem-staged kernel above lacks.
// The descriptor has NO padding field and the offset's coordinate
// space is undocumented, so this probe makes the interpretation a
// RUNTIME knob (off_mode) and an oracle test reports which verifies:
//   off_mode 0: set_offsets((ox0, oy0))          -- dest-tile origin
//   off_mode 1: set_offsets((ox0-1, oy0-1))      -- source origin w/ pad
//   off_mode 2/3: the (y, x)-swapped twins of 0/1
// Fixed probe geometry (compile-time: the descriptor is a template
// parameter): 16x16xCIN -> 16x16xCOUT, 3x3, stride 1, pad 1, tile
// CV_TW x CV_TH per threadgroup, cooperative destination stored by US
// at the tile's true position (so ONLY the source read depends on the
// offset). Weights HWIO [3,3,CIN,COUT] (O fastest), activation NHWC.
//   0:in[16,16,CIN] 1:W[3,3,CIN,COUT] 2:out[16,16,COUT] 3:off_mode
//   dispatch {2*CV_THREADS, 2, 1}, tg {CV_THREADS,1,1}
#define CV_HW  16
#define CV_TH  8
#define CV_TW  8
#define CV_CIN 32
#define CV_COUT 64

kernel void conv2d_hw_probe_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& off_mode [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  // NHWC: extents fastest-first (C, W, H, N).
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(CV_CIN, CV_HW, CV_HW, 1));
  // HWIO: extents fastest-first (O, I, W, H).
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(CV_COUT, CV_CIN, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(CV_COUT, CV_HW, CV_HW, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;      // dest-tile origin
  const int oy0 = (int)tgid.y * CV_TH;
  int2 off = int2(ox0, oy0);
  if (off_mode == 1) { off = int2(ox0 - 1, oy0 - 1); }
  if (off_mode == 2) { off = int2(oy0, ox0); }
  if (off_mode == 3) { off = int2(oy0 - 1, ox0 - 1); }
  op.set_offsets(off);

  auto cT = op.get_destination_cooperative_tensor<
      decltype(tA), decltype(tW), VPIPE_ELT>();
  op.run(tA, tW, cT);
  // Store the tile at its TRUE destination position ourselves, so the
  // offset above can only be steering the SOURCE reads.
  auto mD = tD.slice(0, ox0, oy0, 0);
  cT.store(mD);
}

// Probe 2 family (conv2d_hw.probe2*): decompose the two open production
// questions with one variable per entry point.
//   DESC_HW  -- the descriptor's source_dimensions (may be STALE vs image)
//   IMG_HW   -- the real bound image size (tensor extents)
//   COUT_ALL -- total output channels; > CV_COUT tiles channels via
//               tW.slice(oc0,...) + tD.slice(oc0, ox0, oy0, 0) (the int2
//               offset is spatial-only, so channel tiling MUST come from
//               operand slicing if it works at all)
//   2a: DESC 16, IMG 32, COUT 64  -- do runtime extents govern bounds/halo?
//   2b: DESC 16, IMG 16, COUT 128 -- does weight-slice channel tiling work?
//   2c: DESC 32, IMG 32, COUT 64  -- sanity: matching 32x32 descriptor.
// Buffers as probe 1 (off_mode ignored); dispatch
// {(IMG/TW)*CV_THREADS, IMG/TH, COUT_ALL/CV_COUT}.
template <int DESC_HW, int IMG_HW, int COUT_ALL>
static inline void conv2d_hw_probe2_impl(
    const device VPIPE_ELT* inp, const device VPIPE_ELT* wt,
    device VPIPE_ELT* out, uint3 tgid)
{
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(CV_CIN, IMG_HW, IMG_HW, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(COUT_ALL, CV_CIN, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(COUT_ALL, IMG_HW, IMG_HW, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, DESC_HW, DESC_HW, 1),
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * CV_COUT;      // output-channel tile
  op.set_offsets(int2(ox0, oy0));

  auto sW = tW.slice(oc0, 0, 0, 0);           // this tile's CV_COUT filters
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  op.run(tA, sW, cT);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

#define CV_PROBE2(NAME, DESC_HW, IMG_HW, COUT_ALL)                       \
  kernel void NAME(const device VPIPE_ELT* inp [[buffer(0)]],           \
                   const device VPIPE_ELT* wt [[buffer(1)]],            \
                   device VPIPE_ELT* out [[buffer(2)]],                 \
                   uint3 tgid [[threadgroup_position_in_grid]]) {        \
    conv2d_hw_probe2_impl<DESC_HW, IMG_HW, COUT_ALL>(inp, wt, out, tgid);\
  }

CV_PROBE2(conv2d_hw_probe2a_f16, 16, 32, 64)
CV_PROBE2(conv2d_hw_probe2b_f16, 16, 16, 128)
CV_PROBE2(conv2d_hw_probe2c_f16, 32, 32, 64)

// Probe 2d (RUNTIME source dims): probe 2a proved the driver blob READS the
// descriptor's source_dimensions (stale values -> wrong bounds), and the
// detail entry (__convolution2d_detail::__run) takes the descriptor as a
// RUNTIME struct by reference -- the public run() merely copies the template
// Descriptor into it. So patch source_dimensions (+ real H/W from buffer
// constants) at runtime and call the detail entry directly: if this verifies
// on a 32x32 image with the 16x16-templated descriptor, ONE compiled kernel
// (fixed tile + kernel/stride) serves EVERY image size. The template
// descriptor still fixes the register-sized dest tile (its job).
//   3:img_w 4:img_h added vs the probe-1 buffer contract.
kernel void conv2d_hw_probe2d_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(CV_CIN, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(CV_COUT, CV_CIN, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(CV_COUT, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // STALE 16x16
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;

  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(tW), VPIPE_ELT>();
  // Runtime-patched descriptor -> the detail entry the public run() wraps.
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(CV_CIN, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(tW), decltype(cT)>(
      tA, tW, cT, rd, off);
  auto mD = tD.slice(0, ox0, oy0, 0);
  cT.store(mD);
}

// GENERAL MPP hardware conv2d, 3x3 stride-1 "same" (the probe-verified
// contract): activation NHWC [H,W,Cin] read as a device tensor -- the op
// gathers the input window INCLUDING the zero-filled border halo itself
// (no im2col, no tgmem staging) -- weights HWIO [3,3,Cin,Cout], dest NHWO.
// The template descriptor fixes only the register-sized dest tile (CV_TW x
// CV_TH pixels x CV_COUT channels); the REAL image/channel dims ride the
// runtime-patched descriptor (probe 2d) + runtime tensor extents, so this
// one kernel serves every shape. Output channels tile via weight/dest
// slices (probe 2b). Requires W%CV_TW == 0, H%CV_TH == 0, Cout%CV_COUT ==
// 0, ANY Cin (runtime).
//   0:in[H,W,Cin] 1:W[3,3,Cin,Cout] 2:out[H,W,Cout] 3:W 4:H 5:Cin
//   dispatch {(W/CV_TW)*CV_THREADS, H/CV_TH, Cout/CV_COUT}, tg
//   {CV_THREADS,1,1}
kernel void conv2d_hw_3x3_s1_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * CV_COUT;

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// The same op over a 32-CHANNEL destination tile, for Cout % 64 != 0 but
// Cout % 32 == 0 -- the Wan / Qwen-Image VAE's full-resolution 96-channel
// convs, which the 64-channel tile above cannot serve and which therefore
// all ran through im2col. Identical contract otherwise; dispatch
// {(W/CV_TW)*CV_THREADS, H/CV_TH, Cout/32}.
kernel void conv2d_hw_3x3_s1_c32_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  constexpr int kTileC = 32;
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(kTileC, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * kTileC;

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// And a 16-CHANNEL destination tile, for Cout % 32 != 0 but Cout % 16 ==
// 0 -- Qwen-Image-2.1's 144-wide decoder top level, which is the
// FULL-RESOLUTION one and which neither tile above can serve, so all of
// its 3x3s ran through im2col. MEASURED at 1024^2: that level cost 1098
// ms of a 4442 ms decode (25.3%) while carrying a QUARTER the conv FLOPs
// of the 288-wide level below it, which the 32 tile does serve in 919
// ms. Identical contract otherwise; dispatch z over Cout/16.
kernel void conv2d_hw_3x3_s1_c16_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  constexpr int kTileC = 16;
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(kTileC, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * kTileC;

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// ACCUMULATING twins of the two general hw convs: out += conv(inp, wt),
// the destination tile loaded into the cooperative tensor and run in
// mode::multiply_accumulate. They let a causal 3x3x3 conv run as THREE 2D
// convs -- one per temporal tap, each against its own [3,3,C,Cout] block --
// with no three-frame concat: the Wan VAE's concat was 2.2 GB of peak at
// 1920x1152 and 1.27 GB of writes per full-resolution conv. The first live
// tap uses the plain kernel (the destination is not yet defined); every
// later tap uses these. Same contract as their plain twins.
#define CV_HW_S1_ACC(NAME, TILE_C)                                          \
kernel void NAME(                                                          \
    const device VPIPE_ELT* inp  [[buffer(0)]],                            \
    const device VPIPE_ELT* wt   [[buffer(1)]],                            \
    device VPIPE_ELT*       out  [[buffer(2)]],                            \
    const constant int& img_w [[buffer(3)]],                               \
    const constant int& img_h [[buffer(4)]],                               \
    const constant int& cin   [[buffer(5)]],                               \
    const constant int& cout  [[buffer(6)]],                               \
    uint3 tgid [[threadgroup_position_in_grid]])                           \
{                                                                          \
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>; \
  T4 tA(const_cast<device VPIPE_ELT*>(inp),                                \
        dextents<int32_t, 4>(cin, img_w, img_h, 1));                       \
  T4 tW(const_cast<device VPIPE_ELT*>(wt),                                 \
        dextents<int32_t, 4>(cout, cin, 3, 3));                            \
  T4 tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));                 \
  constexpr auto desc = convolution2d_descriptor(                          \
      /*destination_dimensions=*/int4(TILE_C, CV_TW, CV_TH, 1),            \
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),                 \
      /*kernel_dimensions=*/int2(3, 3),                                    \
      convolution2d_activation_layout::nhwc,                               \
      convolution2d_weights_layout::hwio,                                  \
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,      \
      /*relaxed_precision=*/false,                                         \
      convolution2d_descriptor::mode::multiply_accumulate);                \
  convolution2d<desc, execution_simdgroups<CV_SG>> op;                     \
  const int ox0 = (int)tgid.x * CV_TW;                                     \
  const int oy0 = (int)tgid.y * CV_TH;                                     \
  const int oc0 = (int)tgid.z * TILE_C;                                    \
  auto sW = tW.slice(oc0, 0, 0, 0);                                        \
  auto cT = op.template get_destination_cooperative_tensor<                \
      decltype(tA), decltype(sW), VPIPE_ELT>();                            \
  auto mD = tD.slice(oc0, ox0, oy0, 0);                                    \
  cT.load(mD);                                                             \
  convolution2d_descriptor rd = desc;                                      \
  rd.source_dimensions = int4(cin, img_w, img_h, 1);                       \
  int2 off = int2(ox0, oy0);                                               \
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,               \
                                decltype(tA), decltype(sW), decltype(cT)>( \
      tA, sW, cT, rd, off);                                                \
  cT.store(mD);                                                            \
}
CV_HW_S1_ACC(conv2d_hw_3x3_s1_acc_f16, 64)
CV_HW_S1_ACC(conv2d_hw_3x3_s1_c32_acc_f16, 32)

// FUSED-EPILOGUE twins of the general hw conv, for the tiny-autoencoder
// decoder (generative-models/shared/metal-tae-decoder.cc).
//
// A TAE preview is ~98% its 3x3 convs, and almost every one of them
// carries an epilogue: a Block is conv->ReLU->conv->ReLU->conv, and its
// last conv writes relu(y + skip). Folding those into the gather conv is
// what [tae] a881677 did for the SIMD-group kernel, and it is why the hw
// op could not simply replace it -- the op has no bias slot and no
// epilogue, so taking it would have paid the fusion back as separate
// elementwise passes over the full-resolution activation.
//
// It does not have to. The op leaves its result in a COOPERATIVE TENSOR,
// and asking for a float one gives exactly the steel kernel's contract:
// accumulate in f32, add bias, add the residual, ReLU, and round ONCE on
// the way to device memory. The tile is 8x8 pixels x TILE_C channels of
// threadgroup memory; nothing extra is read or written except the
// residual itself.
//
// NOT the multiply_accumulate route, which conv2d_hw_3x3_s1_bias_f16
// below already measured and rejected: pre-loading the accumulator puts
// the destination through the matrix pipeline and costs about the bias
// pass it saves (0.99x at 512x512x128, 0.57x at 64x64x128). These stay
// in mode::multiply -- write-only to the pipeline, the fast path -- and
// pay for the epilogue only in threadgroup memory.
//
// EPI: 0 = bias, 1 = bias + ReLU, 2 = bias + residual + ReLU, 3 = bias +
// LeakyReLU(0.2), 4 = bias + residual + LeakyReLU(0.2) (RIFE's convs and
// ResConv). `res` is the full [H, W, Cout] residual and is read at this
// tile's own offset. Same contract as the plain twin otherwise, plus
// 7:bias 8:res.
#define CV_HW_S1_EPI(NAME, TILE_C, EPI, TAIL)                               \
kernel void NAME(                                                          \
    const device VPIPE_ELT* inp  [[buffer(0)]],                            \
    const device VPIPE_ELT* wt   [[buffer(1)]],                            \
    device VPIPE_ELT*       out  [[buffer(2)]],                            \
    const constant int& img_w [[buffer(3)]],                               \
    const constant int& img_h [[buffer(4)]],                               \
    const constant int& cin   [[buffer(5)]],                               \
    const constant int& cout  [[buffer(6)]],                               \
    const device VPIPE_ELT* bias [[buffer(7)]],                            \
    const device VPIPE_ELT* res  [[buffer(8)]],                            \
    uint3 tgid [[threadgroup_position_in_grid]],                           \
    uint  lid  [[thread_index_in_threadgroup]])                            \
{                                                                          \
  threadgroup float Ys[CV_TH * CV_TW * TILE_C];                            \
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>; \
  T4 tA(const_cast<device VPIPE_ELT*>(inp),                                \
        dextents<int32_t, 4>(cin, img_w, img_h, 1));                       \
  T4 tW(const_cast<device VPIPE_ELT*>(wt),                                 \
        dextents<int32_t, 4>(cout, cin, 3, 3));                            \
  constexpr auto desc = convolution2d_descriptor(                          \
      /*destination_dimensions=*/int4(TILE_C, CV_TW, CV_TH, 1),            \
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),                 \
      /*kernel_dimensions=*/int2(3, 3),                                    \
      convolution2d_activation_layout::nhwc,                               \
      convolution2d_weights_layout::hwio,                                  \
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,      \
      /*relaxed_precision=*/false,                                         \
      convolution2d_descriptor::mode::multiply);                           \
  convolution2d<desc, execution_simdgroups<CV_SG>> op;                     \
  const int ox0 = (int)tgid.x * CV_TW;                                     \
  const int oy0 = (int)tgid.y * CV_TH;                                     \
  const int oc0 = (int)tgid.z * TILE_C;                                    \
  auto sW = tW.slice(oc0, 0, 0, 0);                                        \
  auto cT = op.template get_destination_cooperative_tensor<                \
      decltype(tA), decltype(sW), float>();                                \
  convolution2d_descriptor rd = desc;                                      \
  rd.source_dimensions = int4(cin, img_w, img_h, 1);                       \
  int2 off = int2(ox0, oy0);                                               \
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,               \
                                decltype(tA), decltype(sW), decltype(cT)>( \
      tA, sW, cT, rd, off);                                                \
  /* RANK 4, like the destination tile the descriptor names: the         \
     cooperative tensor's store() requires the destination to have at     \
     least its own rank, and a rank-3 tile is rejected outright. */       \
  using TS = tensor<threadgroup float, dextents<int32_t, 4>,              \
                    tensor_inline>;                                       \
  TS tYs(Ys, dextents<int32_t, 4>(TILE_C, CV_TW, CV_TH, 1));              \
  cT.store(tYs);                                                           \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  for (int e = (int)lid; e < CV_TH * CV_TW * TILE_C; e += CV_THREADS) {    \
    const int oc = e % TILE_C;                                             \
    const int px = (e / TILE_C) % CV_TW;                                   \
    const int py = e / (TILE_C * CV_TW);                                   \
    /* TAIL: A PARTIAL EDGE TILE IS FINE, which is what lets these      \
       entries serve a grid that is not a multiple of 8. The op reads    \
       the source through its own extents and zero-fills past them --    \
       the same halo a pad-1 conv wants -- and the destination is        \
       written by THIS loop, not by cT.store(), so rows and columns      \
       past the image are dropped. The guard is a SEPARATE entry and     \
       not a runtime branch because it costs 1-10% when it can never     \
       fire (MEASURED on the fused pair), and a whole-tile grid is the   \
       common case. The plain and accumulating twins store through the   \
       device tensor and need whole tiles regardless. */                 \
    if (TAIL && (oy0 + py >= img_h || ox0 + px >= img_w)) { continue; }   \
    const int64_t o = ((int64_t)(oy0 + py) * img_w + (ox0 + px)) * cout    \
                    + (oc0 + oc);                                          \
    float v = Ys[e] + (float)bias[oc0 + oc];                               \
    if (EPI == 2 || EPI == 4) { v += (float)res[o]; }                      \
    if (EPI == 1 || EPI == 2) { v = max(v, 0.0f); }                        \
    if (EPI == 3 || EPI == 4) { v = v >= 0.0f ? v : 0.2f * v; }            \
    out[o] = (VPIPE_ELT)v;                                                 \
  }                                                                        \
}
// ACCUMULATING twin of the fused epilogue, for a TAEHV MemBlock's first
// conv -- the one that reads [x, past]. The op gathers its own window
// from ONE activation, so a channel concat has no way in; the conv is
// run as TWO, each against its own half of the weights, the second
// accumulated onto the first (the same split the Wan VAE uses for its
// temporal taps). The first half takes the plain conv2d_hw_3x3_s1_f16
// with no epilogue; this one adds the bias and the ReLU, once, at the
// end. MEASURED 2.95-3.47x the concat gather conv at the TAE's shapes
// (tae_conv_route.a_split_concat_conv_against_steel), second dispatch
// and second destination pass included.
//
// The accumulator is VPIPE_ELT here, not float: the running sum lives
// in the DESTINATION between the two dispatches, so the halves meet in
// f16 where the gather conv adds them in its f32 accumulator. One extra
// rounding, which the goldens are what judge.
#define CV_HW_S1_ACC_EPI(NAME, TILE_C, EPI)                                 \
kernel void NAME(                                                          \
    const device VPIPE_ELT* inp  [[buffer(0)]],                            \
    const device VPIPE_ELT* wt   [[buffer(1)]],                            \
    device VPIPE_ELT*       out  [[buffer(2)]],                            \
    const constant int& img_w [[buffer(3)]],                               \
    const constant int& img_h [[buffer(4)]],                               \
    const constant int& cin   [[buffer(5)]],                               \
    const constant int& cout  [[buffer(6)]],                               \
    const device VPIPE_ELT* bias [[buffer(7)]],                            \
    uint3 tgid [[threadgroup_position_in_grid]],                           \
    uint  lid  [[thread_index_in_threadgroup]])                            \
{                                                                          \
  threadgroup VPIPE_ELT Ys[CV_TH * CV_TW * TILE_C];                        \
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>; \
  T4 tA(const_cast<device VPIPE_ELT*>(inp),                                \
        dextents<int32_t, 4>(cin, img_w, img_h, 1));                       \
  T4 tW(const_cast<device VPIPE_ELT*>(wt),                                 \
        dextents<int32_t, 4>(cout, cin, 3, 3));                            \
  T4 tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));                 \
  constexpr auto desc = convolution2d_descriptor(                          \
      /*destination_dimensions=*/int4(TILE_C, CV_TW, CV_TH, 1),            \
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),                 \
      /*kernel_dimensions=*/int2(3, 3),                                    \
      convolution2d_activation_layout::nhwc,                               \
      convolution2d_weights_layout::hwio,                                  \
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,      \
      /*relaxed_precision=*/false,                                         \
      convolution2d_descriptor::mode::multiply_accumulate);                \
  convolution2d<desc, execution_simdgroups<CV_SG>> op;                     \
  const int ox0 = (int)tgid.x * CV_TW;                                     \
  const int oy0 = (int)tgid.y * CV_TH;                                     \
  const int oc0 = (int)tgid.z * TILE_C;                                    \
  auto sW = tW.slice(oc0, 0, 0, 0);                                        \
  auto cT = op.template get_destination_cooperative_tensor<                \
      decltype(tA), decltype(sW), VPIPE_ELT>();                            \
  auto mD = tD.slice(oc0, ox0, oy0, 0);                                    \
  cT.load(mD);                                                             \
  convolution2d_descriptor rd = desc;                                      \
  rd.source_dimensions = int4(cin, img_w, img_h, 1);                       \
  int2 off = int2(ox0, oy0);                                               \
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,               \
                                decltype(tA), decltype(sW), decltype(cT)>( \
      tA, sW, cT, rd, off);                                                \
  using TS = tensor<threadgroup VPIPE_ELT, dextents<int32_t, 4>,           \
                    tensor_inline>;                                        \
  TS tYs(Ys, dextents<int32_t, 4>(TILE_C, CV_TW, CV_TH, 1));               \
  cT.store(tYs);                                                           \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  for (int e = (int)lid; e < CV_TH * CV_TW * TILE_C; e += CV_THREADS) {    \
    const int oc = e % TILE_C;                                             \
    const int px = (e / TILE_C) % CV_TW;                                   \
    const int py = e / (TILE_C * CV_TW);                                   \
    const int64_t o = ((int64_t)(oy0 + py) * img_w + (ox0 + px)) * cout    \
                    + (oc0 + oc);                                          \
    float v = (float)Ys[e] + (float)bias[oc0 + oc];                        \
    if (EPI >= 1) { v = max(v, 0.0f); }                                    \
    out[o] = (VPIPE_ELT)v;                                                 \
  }                                                                        \
}
CV_HW_S1_ACC_EPI(conv2d_hw_3x3_s1_acc_epi_relu_f16, 64, 1)

CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_f16, 64, 0, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_relu_f16, 64, 1, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_addrelu_f16, 64, 2, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_tail_f16, 64, 0, 1)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_relu_tail_f16, 64, 1, 1)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_addrelu_tail_f16, 64, 2, 1)

// RIFE's IFNet (generative-models/rife/): LeakyReLU(0.2) convs, its
// ResConv (beta folded into the weights, the input added back), and the
// plain convs its transposed convs fold into, over every destination
// tile its widths need -- 192 / 128 / 64 on the 64 tile, 96 / 32 on the
// 32, its 208-wide flow head and 16-wide feature head on the 16.
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_lrelu_f16, 64, 3, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_lrelu_tail_f16, 64, 3, 1)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_addlrelu_f16, 64, 4, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_epi_addlrelu_tail_f16, 64, 4, 1)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c32_epi_f16, 32, 0, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c32_epi_tail_f16, 32, 0, 1)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c32_epi_lrelu_f16, 32, 3, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c32_epi_lrelu_tail_f16, 32, 3, 1)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c32_epi_addlrelu_f16, 32, 4, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c32_epi_addlrelu_tail_f16, 32, 4, 1)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c16_epi_f16, 16, 0, 0)
CV_HW_S1_EPI(conv2d_hw_3x3_s1_c16_epi_tail_f16, 16, 0, 1)

// The STRIDE-2 conv with the same fused epilogue: torch's Conv2d(k3, s2,
// p1), SYMMETRIC pad -- iy = 2*oy + ky - 1, the s2 kernels' off_mode 2,
// fixed here -- then bias + LeakyReLU(0.2) on the f32 accumulator, one
// rounding. RIFE's downsampling convs. img_w / img_h are the SOURCE's
// (even); the destination is half of each. A partial edge tile is fine
// under TAIL: the op zero-fills its source window past the extents (the
// pad), and this loop drops what lies past the destination.
//   0:in[H,W,Cin] 1:W[3,3,Cin,Cout] 2:out[H/2,W/2,Cout] 3:W 4:H 5:Cin
//   6:Cout 7:bias   dispatch {ceil(W/2/8)*CV_THREADS, ceil(H/2/8),
//   Cout/TILE_C}, tg {CV_THREADS,1,1}
#define CV_HW_S2P1_EPI(NAME, TILE_C, EPI, TAIL)                             \
kernel void NAME(                                                          \
    const device VPIPE_ELT* inp  [[buffer(0)]],                            \
    const device VPIPE_ELT* wt   [[buffer(1)]],                            \
    device VPIPE_ELT*       out  [[buffer(2)]],                            \
    const constant int& img_w [[buffer(3)]],                               \
    const constant int& img_h [[buffer(4)]],                               \
    const constant int& cin   [[buffer(5)]],                               \
    const constant int& cout  [[buffer(6)]],                               \
    const device VPIPE_ELT* bias [[buffer(7)]],                            \
    uint3 tgid [[threadgroup_position_in_grid]],                           \
    uint  lid  [[thread_index_in_threadgroup]])                            \
{                                                                          \
  threadgroup float Ys[CV_TH * CV_TW * TILE_C];                            \
  const int ow = img_w / 2, oh = img_h / 2;                                \
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>; \
  T4 tA(const_cast<device VPIPE_ELT*>(inp),                                \
        dextents<int32_t, 4>(cin, img_w, img_h, 1));                       \
  T4 tW(const_cast<device VPIPE_ELT*>(wt),                                 \
        dextents<int32_t, 4>(cout, cin, 3, 3));                            \
  constexpr auto desc = convolution2d_descriptor(                          \
      /*destination_dimensions=*/int4(TILE_C, CV_TW, CV_TH, 1),            \
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),                 \
      /*kernel_dimensions=*/int2(3, 3),                                    \
      convolution2d_activation_layout::nhwc,                               \
      convolution2d_weights_layout::hwio,                                  \
      /*strides=*/int2(2, 2), /*dilations=*/int2(1, 1), /*groups=*/1,      \
      /*relaxed_precision=*/false,                                         \
      convolution2d_descriptor::mode::multiply);                           \
  convolution2d<desc, execution_simdgroups<CV_SG>> op;                     \
  const int ox0 = (int)tgid.x * CV_TW;                                     \
  const int oy0 = (int)tgid.y * CV_TH;                                     \
  const int oc0 = (int)tgid.z * TILE_C;                                    \
  auto sW = tW.slice(oc0, 0, 0, 0);                                        \
  auto cT = op.template get_destination_cooperative_tensor<                \
      decltype(tA), decltype(sW), float>();                                \
  convolution2d_descriptor rd = desc;                                      \
  rd.source_dimensions = int4(cin, img_w, img_h, 1);                       \
  int2 off = int2(ox0 * 2, oy0 * 2);                                       \
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,               \
                                decltype(tA), decltype(sW), decltype(cT)>( \
      tA, sW, cT, rd, off);                                                \
  using TS = tensor<threadgroup float, dextents<int32_t, 4>,              \
                    tensor_inline>;                                       \
  TS tYs(Ys, dextents<int32_t, 4>(TILE_C, CV_TW, CV_TH, 1));              \
  cT.store(tYs);                                                           \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  for (int e = (int)lid; e < CV_TH * CV_TW * TILE_C; e += CV_THREADS) {    \
    const int oc = e % TILE_C;                                             \
    const int px = (e / TILE_C) % CV_TW;                                   \
    const int py = e / (TILE_C * CV_TW);                                   \
    if (TAIL && (oy0 + py >= oh || ox0 + px >= ow)) { continue; }         \
    const int64_t o = ((int64_t)(oy0 + py) * ow + (ox0 + px)) * cout       \
                    + (oc0 + oc);                                          \
    float v = Ys[e] + (float)bias[oc0 + oc];                               \
    if (EPI == 3) { v = v >= 0.0f ? v : 0.2f * v; }                        \
    out[o] = (VPIPE_ELT)v;                                                 \
  }                                                                        \
}
CV_HW_S2P1_EPI(conv2d_hw_3x3_s2p1_epi_lrelu_f16, 64, 3, 0)
CV_HW_S2P1_EPI(conv2d_hw_3x3_s2p1_epi_lrelu_tail_f16, 64, 3, 1)
CV_HW_S2P1_EPI(conv2d_hw_3x3_s2p1_c32_epi_lrelu_f16, 32, 3, 0)
CV_HW_S2P1_EPI(conv2d_hw_3x3_s2p1_c32_epi_lrelu_tail_f16, 32, 3, 1)

// STRIDE-2 twin of the general hw conv (the VAE encoder's downsample
// convs): dest [H/2, W/2, Cout], symmetric pad-1 (iy = oy*2 + ky - 1,
// matching im2col_hwc_3x3_s2). The op's stride-2 offset/padding
// convention is probe-established by conv2d_mma.hw_op_s2_probe --
// off_mode selects the interpretation (0 = dest-tile origin in dest
// coords like s1; 1 = source origin incl pad; 2 = source origin no pad);
// production passes the probe-verified mode. Same contract as the s1
// kernel + 7:off_mode; W, H even; dispatch over the DEST grid
// {(W/2/CV_TW)*CV_THREADS, H/2/CV_TH, Cout/CV_COUT}.
kernel void conv2d_hw_3x3_s2_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    const constant int& off_mode [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  const int ow = img_w / 2, oh = img_h / 2;
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(cout, ow, oh, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(2, 2), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;      // dest-tile origin
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * CV_COUT;

  // The op reads src = off + k - 1 (pad-1 relative to the offset), so the
  // offset encodes the padding convention:
  //   mode 2: (2*ox0, 2*oy0)      -> iy = 2*oy + ky - 1 (SYMMETRIC pad 1)
  //   mode 3: (2*ox0+1, 2*oy0+1)  -> iy = 2*oy + ky     (ASYMMETRIC pad
  //           (0,1,0,1), the diffusers Downsample2D / im2col_hwc_3x3_s2
  //           convention the VAE encoders use)
  int2 off = int2(ox0, oy0);
  if (off_mode == 1) { off = int2(ox0 * 2 - 1, oy0 * 2 - 1); }
  if (off_mode == 2) { off = int2(ox0 * 2, oy0 * 2); }
  if (off_mode == 3) { off = int2(ox0 * 2 + 1, oy0 * 2 + 1); }

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// The stride-2 twin over a 32-channel destination tile, for a downsample
// whose cout is a multiple of 32 but not of 64 -- the Qwen-Image VAE
// encoder's first 96 -> 96 downsample. Same contract as
// conv2d_hw_3x3_s2_f16; dispatch z over Cout/32.
kernel void conv2d_hw_3x3_s2_c32_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    const constant int& off_mode [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  constexpr int kTileC = 32;
  const int ow = img_w / 2, oh = img_h / 2;
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(cout, ow, oh, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(kTileC, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(2, 2), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;      // dest-tile origin
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * kTileC;

  // The op reads src = off + k - 1 (pad-1 relative to the offset), so the
  // offset encodes the padding convention:
  //   mode 2: (2*ox0, 2*oy0)      -> iy = 2*oy + ky - 1 (SYMMETRIC pad 1)
  //   mode 3: (2*ox0+1, 2*oy0+1)  -> iy = 2*oy + ky     (ASYMMETRIC pad
  //           (0,1,0,1), the diffusers Downsample2D / im2col_hwc_3x3_s2
  //           convention the VAE encoders use)
  int2 off = int2(ox0, oy0);
  if (off_mode == 1) { off = int2(ox0 * 2 - 1, oy0 * 2 - 1); }
  if (off_mode == 2) { off = int2(ox0 * 2, oy0 * 2); }
  if (off_mode == 3) { off = int2(ox0 * 2 + 1, oy0 * 2 + 1); }

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// The stride-2 twin of conv2d_hw_3x3_s1_c16_f16; dispatch z over
// Cout/16.
kernel void conv2d_hw_3x3_s2_c16_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    const constant int& off_mode [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  constexpr int kTileC = 16;
  const int ow = img_w / 2, oh = img_h / 2;
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(cout, ow, oh, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(kTileC, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(2, 2), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;      // dest-tile origin
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * kTileC;

  // The op reads src = off + k - 1 (pad-1 relative to the offset), so the
  // offset encodes the padding convention:
  //   mode 2: (2*ox0, 2*oy0)      -> iy = 2*oy + ky - 1 (SYMMETRIC pad 1)
  //   mode 3: (2*ox0+1, 2*oy0+1)  -> iy = 2*oy + ky     (ASYMMETRIC pad
  //           (0,1,0,1), the diffusers Downsample2D / im2col_hwc_3x3_s2
  //           convention the VAE encoders use)
  int2 off = int2(ox0, oy0);
  if (off_mode == 1) { off = int2(ox0 * 2 - 1, oy0 * 2 - 1); }
  if (off_mode == 2) { off = int2(ox0 * 2, oy0 * 2); }
  if (off_mode == 3) { off = int2(ox0 * 2 + 1, oy0 * 2 + 1); }

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// Bias-FUSED twin of the general hw conv: the cooperative destination is
// pre-initialized with bias[oc] and the descriptor runs
// mode::multiply_accumulate, so the matrix units accumulate the conv ON
// TOP of the bias -- out = bias + conv with no separate bias_add_rows
// pass. Same contract as conv2d_hw_3x3_s1_f16 + 7:bias[Cout].
//
// MEASURED (M5, conv2d_mma.hw_op_bias_fused): CORRECT (matches conv +
// bias_add_rows to 3e-4) but NOT a win -- 0.99x at 512x512x128, 0.57x at
// 64x64x128. The cost is the multiply_accumulate run path itself, not the
// init (a zero-stride broadcast cT.load(bias) and the per-element
// get_multidimensional_index loop measure IDENTICALLY): in multiply mode
// the destination is write-only to the matrix pipeline, while mul_acc
// feeds the pre-set accumulator through it, costing ~the bias pass it
// replaces (a fixed per-tile tax that dominates small shapes). Kept as
// the measurement record; production should ship conv (multiply) +
// bias_add_rows.
kernel void conv2d_hw_3x3_s1_bias_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    const device VPIPE_ELT* bias [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 3, 3));
  T4 tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply_accumulate);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * CV_COUT;

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  // Broadcast-load the bias into the cooperative layout: a zero-stride
  // rank-4 view repeats bias[c] across x/y/n, and load() vectorizes the
  // coordinate mapping (the per-element get_multidimensional_index loop
  // measured ~as expensive as the bias_add_rows pass it replaces).
  tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline> tB(
      const_cast<device VPIPE_ELT*>(bias) + oc0,
      dextents<int32_t, 4>(CV_COUT, CV_TW, CV_TH, 1),
      metal::array<int32_t, 4>{1, 0, 0, 0});
  cT.load(tB);
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// int8 x int8 -> f16 twin of the general hw conv (the impl exposes a
// dv_i8_dv_i8_dv_f16 variant): integer activation/weights halve the
// operand bandwidth vs f16; the accumulator is integer and the raw sum
// converts to f16 on store (NO scale slot in the op -- a real quant conv
// folds scales in a separate epilogue, like dequant elsewhere).
//
// MEASURED (M5, conv2d_mma.hw_op_i8_vs_f16_perf): i8 conv runs ABOVE the
// f16 rate -- 1.83x @512x512x128 (24.1 vs 13.1 TOPS/TFLOPS), 1.88x
// @256x256x256, ~1.45x at smaller shapes -- approaching the 2x int8 peak
// at compute-bound sizes. (Contrast: matmul2d measured i8 AT the f16 rate
// on the codec shapes; whether that was shape-specific is an open
// question.) Production notes: use the f32/i32 destination for real i8
// data (full-range i8 sums reach ~1.9e7, far past f16), and fold the
// quant scales in the epilogue. ELT-independent (explicit int8/half
// types); same contract as conv2d_hw_3x3_s1_f16.
kernel void conv2d_hw_3x3_s1_i8f16(
    const device int8_t* inp  [[buffer(0)]],
    const device int8_t* wt   [[buffer(1)]],
    device half*         out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  using T4I = tensor<device int8_t, dextents<int32_t, 4>, tensor_inline>;
  using T4H = tensor<device half, dextents<int32_t, 4>, tensor_inline>;
  T4I tA(const_cast<device int8_t*>(inp),
         dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4I tW(const_cast<device int8_t*>(wt),
         dextents<int32_t, 4>(cout, cin, 3, 3));
  T4H tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(3, 3),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * CV_COUT;

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), half>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

// 1x1 twins of the general hw conv (kernel_dimensions (1,1): no halo, a
// pure GEMM with M = H*W, N = Cout, K = Cin -- the VAE's shortcut/attn
// projections). Contracts identical to the 3x3 entries.
//
// MEASURED (M5, conv2d_mma.hw_op_1x1_i8_vs_f16_perf): the int8 win is
// K-DEPENDENT. K=128: i8 LOSES (0.76-0.92x vs f16 conv; 0.52-0.79x vs the
// plain dense_gemm_mma the VAE 1x1 path uses today -- the skinny-K regime
// is bandwidth/store-bound and the f16 destination write doesn't shrink,
// while the conv op adds overhead over plain matmul). K=256: 1.72x.
// K=512: 1.93x (~20 TOPS). Matches the 3x3 results (K=9*Cin >= 1152 ->
// 1.8-1.9x): int8 doubles the MATRIX-PIPE rate, so it pays only once the
// shape is compute-bound -- and explains matmul2d's "i8 at f16 rate"
// finding (measured on skinny codec shapes). Routing rule: i8 for
// K >= ~256, f16/GEMM below.
kernel void conv2d_hw_1x1_s1_f16(
    const device VPIPE_ELT* inp  [[buffer(0)]],
    const device VPIPE_ELT* wt   [[buffer(1)]],
    device VPIPE_ELT*       out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4 tW(const_cast<device VPIPE_ELT*>(wt),
        dextents<int32_t, 4>(cout, cin, 1, 1));
  T4 tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(1, 1),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * CV_COUT;

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}

kernel void conv2d_hw_1x1_s1_i8f16(
    const device int8_t* inp  [[buffer(0)]],
    const device int8_t* wt   [[buffer(1)]],
    device half*         out  [[buffer(2)]],
    const constant int& img_w [[buffer(3)]],
    const constant int& img_h [[buffer(4)]],
    const constant int& cin   [[buffer(5)]],
    const constant int& cout  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
  using T4I = tensor<device int8_t, dextents<int32_t, 4>, tensor_inline>;
  using T4H = tensor<device half, dextents<int32_t, 4>, tensor_inline>;
  T4I tA(const_cast<device int8_t*>(inp),
         dextents<int32_t, 4>(cin, img_w, img_h, 1));
  T4I tW(const_cast<device int8_t*>(wt),
         dextents<int32_t, 4>(cout, cin, 1, 1));
  T4H tD(out, dextents<int32_t, 4>(cout, img_w, img_h, 1));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(CV_COUT, CV_TW, CV_TH, 1),
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),   // patched below
      /*kernel_dimensions=*/int2(1, 1),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<CV_SG>> op;

  const int ox0 = (int)tgid.x * CV_TW;
  const int oy0 = (int)tgid.y * CV_TH;
  const int oc0 = (int)tgid.z * CV_COUT;

  auto sW = tW.slice(oc0, 0, 0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(sW), half>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(cin, img_w, img_h, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,
                                decltype(tA), decltype(sW), decltype(cT)>(
      tA, sW, cT, rd, off);
  auto mD = tD.slice(oc0, ox0, oy0, 0);
  cT.store(mD);
}


// ---------------------------------------------------------------------------
// DEPTHWISE on the hardware op, via a BLOCK-DIAGONAL weight.
//
// MPP's convolution2d static_asserts `groups == 1`, so a depthwise conv --
// one KxK kernel per channel, no cross-channel term -- cannot be handed to it
// as itself. The only mapping is to make it DENSE over a block of B channels
// with a weight that is zero off the diagonal: the arithmetic goes up B-fold
// and lands on the matrix units, which is a trade and not a free win. Whether
// it pays is a measurement, and it is what conv2d_mma.hw_op_depthwise_probe
// makes.
//
// NOTHING IS REPACKED, and that is the point of doing it here rather than
// around a copy. Both channel slicing (the activation's innermost extent is
// the caller's ROW PITCH, not B) and batch slicing (one image per frame) ride
// on the same semantics the output-channel tiling already uses: the op takes
// its strides from the tensor's extents and its tile shape from the
// descriptor. So the activation may be a strided window inside a fused
// projection -- which is exactly what VDN's short conv reads.
//
//   0:in  1:wblk [nblk][KS][KS][B][B] hwio, block-diagonal
//   2:out 3:gw 4:gh 5:a_pitch (the activation's innermost extent -- the
//   caller's ROW STRIDE, which for a fused projection is 3*inner)
//   6:d_pitch (the destination's) 7:nblk 8:frames 9:hd (channels per
//   group in the source) 10:hst (elements between groups)
//
// The source's channel map is the branch's own: channel c lives at
// (c / hd) * hst + c % hd. Tight is hd = hst = the channel count, which
// is the default any caller without a fused projection passes. B MUST
// DIVIDE hd -- a block straddling a group boundary would read the next
// group's channels under this one's weights, silently and only at the
// seams -- and the host checks it rather than the kernel, because a
// kernel that returns early here writes nothing and reads as zeros.
// Dispatch: {ceil(gw/TW)*SG*32, ceil(gh/TH), frames*nblk}, tg {SG*32,1,1}.
template <int B, int TW, int TH, int KS, int SG>
static inline void conv2d_hw_dw_impl(
    const device VPIPE_ELT* inp, const device VPIPE_ELT* wblk,
    device VPIPE_ELT* out, int gw, int gh, int a_pitch, int d_pitch,
    int nblk, int frames, int hd, int hst, uint3 tgid)
{
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>;
  const int f  = (int)tgid.z / nblk;
  const int cb = (int)tgid.z - ((int)tgid.z / nblk) * nblk;
  const int ox0 = (int)tgid.x * TW;
  const int oy0 = (int)tgid.y * TH;
  if (f >= frames || ox0 >= gw || oy0 >= gh) { return; }

  // The activation's channel origin, through the source's own group map.
  const int c0 = cb * B;
  const int ci0 = (c0 / hd) * hst + (c0 - (c0 / hd) * hd);

  T4 tA(const_cast<device VPIPE_ELT*>(inp),
        dextents<int32_t, 4>(a_pitch, gw, gh, frames));
  T4 tW(const_cast<device VPIPE_ELT*>(wblk) + (int64_t)cb * KS * KS * B * B,
        dextents<int32_t, 4>(B, B, KS, KS));
  T4 tD(out, dextents<int32_t, 4>(d_pitch, gw, gh, frames));

  constexpr auto desc = convolution2d_descriptor(
      /*destination_dimensions=*/int4(B, TW, TH, 1),
      /*source_dimensions=*/int4(B, TW, TH, 1),   // patched below
      /*kernel_dimensions=*/int2(KS, KS),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      /*strides=*/int2(1, 1), /*dilations=*/int2(1, 1), /*groups=*/1,
      /*relaxed_precision=*/false,
      convolution2d_descriptor::mode::multiply);
  convolution2d<desc, execution_simdgroups<SG>> op;

  auto sA = tA.slice(ci0, 0, 0, f);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(sA), decltype(tW), VPIPE_ELT>();
  convolution2d_descriptor rd = desc;
  rd.source_dimensions = int4(B, gw, gh, 1);
  int2 off = int2(ox0, oy0);
  __convolution2d_detail::__run<execution_simdgroups<SG>,
                                decltype(sA), decltype(tW), decltype(cT)>(
      sA, tW, cT, rd, off);
  auto mD = tD.slice(c0, ox0, oy0, f);
  cT.store(mD);
}

#define CV_DW(NAME, B, TW, TH, KS, SG)                                     \
  kernel void NAME(                                                        \
      const device VPIPE_ELT* inp [[buffer(0)]],                           \
      const device VPIPE_ELT* wblk [[buffer(1)]],                          \
      device VPIPE_ELT* out [[buffer(2)]],                                 \
      const constant int& gw [[buffer(3)]],                                \
      const constant int& gh [[buffer(4)]],                                \
      const constant int& a_pitch [[buffer(5)]],                           \
      const constant int& d_pitch [[buffer(6)]],                           \
      const constant int& nblk [[buffer(7)]],                              \
      const constant int& frames [[buffer(8)]],                            \
      const constant int& c_base [[buffer(9)]],                            \
      const constant int& c_stride [[buffer(10)]],                         \
      uint3 tgid [[threadgroup_position_in_grid]]) {                       \
    conv2d_hw_dw_impl<B, TW, TH, KS, SG>(inp, wblk, out, gw, gh, a_pitch,  \
                                         d_pitch, nblk, frames, c_base,    \
                                         c_stride, tgid);                  \
  }

// WHICH BLOCK AND WHICH TILE, both swept rather than reasoned
// (conv2d_mma.hw_op_depthwise_perf, M5, 37 frames of 17x30 x 7168 ch,
// against the ALU depthwise kernel at 16.9 ms):
//
//   B:   64 0.37x   32 0.75x   16 1.24x   8 0.68x   4 0.35x
//
// Neither direction is monotone, and 16 IS A HARD FLOOR RATHER THAN A
// PREFERENCE: at B = 8 the op does not fail to build, does not fault and
// does not return zeros -- it returns a plausible field that is 64%
// wrong (conv2d_mma.hw_op_depthwise_probe asserts exactly that, because
// the waste is exactly B and a narrower block is the first thing anyone
// will reach for). Above 16 the waste grows faster than the rate
// improves. So 16 is the smallest correct block and the fastest one at
// the same time.
//
// The dest tile HEIGHT is then the grid's business, not the op's:
//
//   gh = 17:  h4 1.35x   h6 1.54x   h8 1.24x   h9 0.97x
//   gh = 16:  h4 1.55x   h6 1.45x   h8 1.62x   h9 0.92x
//
// h8 wins where 8 divides the grid and loses where it does not (24 rows
// computed for 17), so the rule is to MINIMISE THE PADDED ROW COUNT and
// break ties toward the larger tile -- which is what the host does. h9
// is kept as the recorded exception: it has the same padded count as h6
// at gh = 17 and is 60% slower, so the rule is not "waste alone" and a
// future tile must be measured rather than derived.
CV_DW(conv2d_hw_dw5_b16h4_f16, 16, 32, 4, 5, 4)
CV_DW(conv2d_hw_dw5_b16h6_f16, 16, 32, 6, 5, 4)
CV_DW(conv2d_hw_dw5_b16h8_f16, 16, 32, 8, 5, 4)
// The recorded neighbours, kept reachable so a future GPU can be
// re-probed without rebuilding the sweep: one block size either side,
// and the taller tile.
CV_DW(conv2d_hw_dw5_b32h8_f16, 32, 32, 8, 5, 4)
CV_DW(conv2d_hw_dw5_b8h8_f16,   8, 32, 8, 5, 4)
CV_DW(conv2d_hw_dw5_b16h9_f16, 16, 32, 9, 5, 4)


// A CAUSAL 3x3x3 CONVOLUTION OVER A WHOLE CLIP on the hardware op, with
// every live temporal tap accumulated in f32 -- the MiniMax-H3 video
// encoder's convolution, which the im2col route ran at ~1.5 TFLOP/s on
// the M5.
//
// Three things set it apart from the Wan VAE's per-tap pair above:
//
//   * ONE THREADGROUP RUNS ALL THREE TAPS into one float cooperative
//     tensor (zeroed, then mode::multiply_accumulate per live tap), so
//     the taps meet in f32. The accumulating twins meet in the
//     DESTINATION, rounding to the element type between taps -- in bf16
//     that is two extra roundings of 2^-9 per conv, twelve resnets deep.
//     Running each tap in mode::multiply and summing in registers
//     measured the same (within 1-9%, either way by shape).
//   * The input is REFLECT-PADDED by the caller: H3 pads spatially by
//     reflection, and the op's own halo is zeros (see
//     im2col_hwc_3x3x3_reflect_tiled_f16). Stride 1 reads frames padded
//     one pixel all round, [Ti, H+2, W+2, Cin]; stride 2 (the
//     downsample) reads frames padded one pixel on the BOTTOM and RIGHT
//     only, [Ti, H+1, W+1, Cin], the reference's asymmetric pad. Either
//     way the op only reads inside the padded frame, and the offset is
//     one expression: dest pixel o reads padded source STRIDE*o + k,
//     which is off = STRIDE*o0 + 1 under the op's "src = off + k - 1".
//   * Every output frame in ONE dispatch (grid z = To x Cout tiles): a
//     deep level is 16x16 pixels, a few tiles a frame, and a dispatch per
//     frame would leave most of the GPU idle.
//
// THE TILE IS TUNED PER SHAPE, by the encoder at first use, because no
// one tile won: MEASURED on the M5 (10 cores), bf16, 5 frames, TFLOP/s
// for 64x8x8 staged (the first version) / 128x8x8 staged / 128x8x8
// direct / 128x16x8 direct on 8 simdgroups --
//   256^2 128->128: 11.9 / 12.6 /  7.4 /  5.3
//   128^2 256->256:  4.4 /  5.1 /  5.9 /  6.4
//    32^2 512->512:  5.8 /  7.2 /  7.6 /  7.6
//    16^2 1024^2:    5.3 /  6.1 /  7.1 /  6.0
// The weights are what a threadgroup mostly reads (64-128 FLOP a byte
// against several hundred for the activation), so the deep levels, whose
// weights outgrow the cache, want the wider tile; the first level, whose
// output is the largest thing it writes, wants the staged store.
//
// THOSE ARE BURSTS. That box is power-limited: a dispatch that starts
// cold runs ~2x what it sustains a second later, so a sweep's later
// candidates read slow for no reason of their own (hence the tuner's
// interleaved vote). Sustained, alternating with a 4096^3 matmul2d GEMM
// for 6.4 s (conv2d_mma.hw_op_causal3d_vs_gemm_sustained): this conv
// 6.8 TFLOP/s at the first level's shape, the GEMM 5.6 -- the conv runs
// at the matrix hardware's rate, and what is left is the box.
//
// EPI 0 stages the tile through threadgroup memory and writes it in
// order; EPI 1 writes each thread's own elements where
// get_multidimensional_index (channel, x, y) puts them. Either adds the
// bias and, when `has_res`, a residual read at the output's own position
// (the resnet's skip), and rounds once. TAIL guards rows and columns past
// the image -- a grid that is not a whole number of tiles -- and is a
// separate entry because the guard costs when it can never fire.
//   0:in[Ti, Hp, Wp, Cin] 1:wt[3, 3, 3, Cin, Cout] (one HWIO block a tap)
//   2:out[To, Ho, Wo, Cout] 3:bias[Cout] 4:res[To, Ho, Wo, Cout]
//   5:Wp 6:Hp 7:Cin 8:Cout 9:Wo 10:Ho 11:Ti 12:stride_t 13:has_res
//   dispatch {ceil(Wo/TW)*SG*32, ceil(Ho/TH), To*(Cout/TILE_C)},
//   tg {SG*32,1,1}; tap kt of output frame t is input frame
//   t*stride_t + kt - 2, and one before the clip is skipped.
#define CV_HW_CAUSAL3(NAME, TILE_C, TW, TH, SG, STRIDE, TAIL, EPI)         \
kernel void NAME(                                                          \
    const device VPIPE_ELT* inp  [[buffer(0)]],                            \
    const device VPIPE_ELT* wt   [[buffer(1)]],                            \
    device VPIPE_ELT*       out  [[buffer(2)]],                            \
    const device VPIPE_ELT* bias [[buffer(3)]],                            \
    const device VPIPE_ELT* res  [[buffer(4)]],                            \
    const constant int& img_wp  [[buffer(5)]],                             \
    const constant int& img_hp  [[buffer(6)]],                             \
    const constant int& cin     [[buffer(7)]],                             \
    const constant int& cout    [[buffer(8)]],                             \
    const constant int& out_w   [[buffer(9)]],                             \
    const constant int& out_h   [[buffer(10)]],                            \
    const constant int& t_in    [[buffer(11)]],                            \
    const constant int& stride_t [[buffer(12)]],                           \
    const constant int& has_res [[buffer(13)]],                            \
    const constant int& t0      [[buffer(14)]],                            \
    uint3 tgid [[threadgroup_position_in_grid]],                           \
    uint  lid  [[thread_index_in_threadgroup]])                            \
{                                                                          \
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>; \
  constexpr auto desc = convolution2d_descriptor(                          \
      /*destination_dimensions=*/int4(TILE_C, TW, TH, 1),                  \
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),                 \
      /*kernel_dimensions=*/int2(3, 3),                                    \
      convolution2d_activation_layout::nhwc,                               \
      convolution2d_weights_layout::hwio,                                  \
      /*strides=*/int2(STRIDE, STRIDE), /*dilations=*/int2(1, 1),          \
      /*groups=*/1, /*relaxed_precision=*/false,                           \
      convolution2d_descriptor::mode::multiply_accumulate);                \
  convolution2d<desc, execution_simdgroups<SG>> op;                        \
  const int nct = cout / TILE_C;                                           \
  const int to  = t0 + (int)tgid.z / nct;                                  \
  const int oc0 = ((int)tgid.z % nct) * TILE_C;                            \
  const int ox0 = (int)tgid.x * TW;                                        \
  const int oy0 = (int)tgid.y * TH;                                        \
  const long fin = (long)img_hp * img_wp * cin;                            \
  const long tap = 9L * cin * cout;                                        \
  T4 tW0(const_cast<device VPIPE_ELT*>(wt),                                \
         dextents<int32_t, 4>(cout, cin, 3, 3));                           \
  auto sW0 = tW0.slice(oc0, 0, 0, 0);                                      \
  T4 tA0(const_cast<device VPIPE_ELT*>(inp),                               \
         dextents<int32_t, 4>(cin, img_wp, img_hp, 1));                    \
  auto cT = op.template get_destination_cooperative_tensor<                \
      decltype(tA0), decltype(sW0), float>();                              \
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) { cT[i] = 0.0f; }      \
  convolution2d_descriptor rd = desc;                                      \
  rd.source_dimensions = int4(cin, img_wp, img_hp, 1);                     \
  const int2 off = int2(STRIDE * ox0 + 1, STRIDE * oy0 + 1);               \
  for (int kt = 0; kt < 3; ++kt) {                                         \
    const int si = to * stride_t + kt - 2;                                 \
    if (si < 0 || si >= t_in) { continue; }                                \
    T4 tA(const_cast<device VPIPE_ELT*>(inp) + (long)si * fin,             \
          dextents<int32_t, 4>(cin, img_wp, img_hp, 1));                   \
    T4 tW(const_cast<device VPIPE_ELT*>(wt) + (long)kt * tap,              \
          dextents<int32_t, 4>(cout, cin, 3, 3));                          \
    auto sW = tW.slice(oc0, 0, 0, 0);                                      \
    __convolution2d_detail::__run<execution_simdgroups<SG>,                \
                                  decltype(tA), decltype(sW),              \
                                  decltype(cT)>(tA, sW, cT, rd, off);      \
  }                                                                        \
  const long fo = (long)to * out_h * out_w * cout;                         \
  if (EPI == 1) {                                                          \
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {                     \
      if (!cT.is_valid_element(i)) { continue; }                           \
      const auto ids = cT.get_multidimensional_index(i);                   \
      const int oc = oc0 + (int)ids[0];                                    \
      const int ox = ox0 + (int)ids[1], oy = oy0 + (int)ids[2];            \
      if (TAIL && (oy >= out_h || ox >= out_w)) { continue; }              \
      const long o = fo + ((long)oy * out_w + ox) * cout + oc;             \
      float v = cT[i] + (float)bias[oc];                                   \
      if (has_res != 0) { v += (float)res[o]; }                            \
      out[o] = (VPIPE_ELT)v;                                               \
    }                                                                      \
    return;                                                                \
  }                                                                        \
  threadgroup float Ys[TH * TW * TILE_C];                                  \
  using TS = tensor<threadgroup float, dextents<int32_t, 4>,              \
                    tensor_inline>;                                       \
  TS tYs(Ys, dextents<int32_t, 4>(TILE_C, TW, TH, 1));                    \
  cT.store(tYs);                                                           \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  for (int e = (int)lid; e < TH * TW * TILE_C; e += SG * 32) {             \
    const int oc = e % TILE_C;                                             \
    const int px = (e / TILE_C) % TW;                                      \
    const int py = e / (TILE_C * TW);                                      \
    if (TAIL && (oy0 + py >= out_h || ox0 + px >= out_w)) { continue; }    \
    const long o = fo + ((long)(oy0 + py) * out_w + (ox0 + px)) * cout     \
                 + (oc0 + oc);                                             \
    float v = Ys[e] + (float)bias[oc0 + oc];                               \
    if (has_res != 0) { v += (float)res[o]; }                              \
    out[o] = (VPIPE_ELT)v;                                                 \
  }                                                                        \
}
// The tuned candidates, in the order the encoder indexes them, then the
// one entry a grid with a partial tile takes (no tuning there).
CV_HW_CAUSAL3(conv3d_hw_causal_s1_c128_f16,      128,  8, 8, 4, 1, 0, 0)
CV_HW_CAUSAL3(conv3d_hw_causal_s1_c128d_f16,     128,  8, 8, 4, 1, 0, 1)
CV_HW_CAUSAL3(conv3d_hw_causal_s1_c128w16d_f16,  128, 16, 8, 8, 1, 0, 1)
CV_HW_CAUSAL3(conv3d_hw_causal_s1_tail_f16,      128,  8, 8, 4, 1, 1, 1)
CV_HW_CAUSAL3(conv3d_hw_causal_s2_c128_f16,      128,  8, 8, 4, 2, 0, 0)
CV_HW_CAUSAL3(conv3d_hw_causal_s2_c128d_f16,     128,  8, 8, 4, 2, 0, 1)
CV_HW_CAUSAL3(conv3d_hw_causal_s2_c128w16d_f16,  128, 16, 8, 8, 2, 0, 1)
CV_HW_CAUSAL3(conv3d_hw_causal_s2_tail_f16,      128,  8, 8, 4, 2, 1, 1)
// A 16-channel tile for a conv whose cout is not a multiple of 128 -- the
// encoder's conv_out, 1024 -> 48 -- guarded, and not tuned.
CV_HW_CAUSAL3(conv3d_hw_causal_s1_c16_f16,        16,  8, 8, 4, 1, 1, 1)


// ---------------------------------------------------------------------
// INT8 3x3 CONVOLUTION on the hardware op, in PRODUCTION form (the
// conv2d_hw_3x3_s1_i8f16 probe above stores the raw integer sum as f16,
// with no scale and no bias): an int8 activation and int8 HWIO weights
// into an INT32 cooperative accumulator, and an epilogue in threadgroup
// memory that applies the scales and the bias and rounds ONCE:
//
//   out[p, o] = acc[p, o] * wscale[o] + bias[o]
//
// WHY ONE SCALE A CHANNEL, and no finer: the op sums a 3x3 WINDOW of
// pixels in one pass, so an activation scale may not vary across the
// pixels a window reads -- per token or per pixel group is not a sum it
// can take. What it can take is a scale per INPUT channel, which is
// constant across every pixel, so it is folded into the WEIGHT before
// the weight's own per-output-channel quantization
// (vae_i8_weight_fold_f16 below): wscale[o] then carries both steps.
// A VAE's resnet convs read RMS-normed, SiLU'd activations, whose
// per-pixel magnitude the norm has already evened out, which is why
// that is close to all a scale could buy there.
//
// MEASURED as a raw op (conv2d_mma.hw_op_i8_vs_f16_perf): 1.45-1.88x
// the f16 conv's rate. f16 library only (explicit half/int8 types).
//   0:in[H,W,Cin] i8  1:W[3,3,Cin,Cout] i8  2:out[OH,OW,Cout] f16  3:W
//   4:H  5:Cin  6:Cout  7:wscale[Cout] f32  8:bias[Cout] f16
//   9:has_bias  10:off_mode (stride 2: as conv2d_hw_3x3_s2_f16)
//   dispatch {(OW/8)*CV_THREADS, OH/8, Cout/TILE_C}, tg {CV_THREADS,1,1}
#define CV_HW_I8(NAME, TILE_C, STRIDE)                                     \
kernel void NAME(                                                          \
    const device int8_t* inp     [[buffer(0)]],                            \
    const device int8_t* wt      [[buffer(1)]],                            \
    device half*         out     [[buffer(2)]],                            \
    const constant int& img_w    [[buffer(3)]],                            \
    const constant int& img_h    [[buffer(4)]],                            \
    const constant int& cin      [[buffer(5)]],                            \
    const constant int& cout     [[buffer(6)]],                            \
    const device float*  wscale  [[buffer(7)]],                            \
    const device half*   bias    [[buffer(8)]],                            \
    const constant int& has_bias [[buffer(9)]],                            \
    const constant int& off_mode [[buffer(10)]],                           \
    uint3 tgid [[threadgroup_position_in_grid]],                           \
    uint  lid  [[thread_index_in_threadgroup]])                            \
{                                                                          \
  threadgroup int32_t Ys[CV_TH * CV_TW * TILE_C];                          \
  const int ow = img_w / STRIDE;                                           \
  using T4I = tensor<device int8_t, dextents<int32_t, 4>, tensor_inline>;  \
  T4I tA(const_cast<device int8_t*>(inp),                                  \
         dextents<int32_t, 4>(cin, img_w, img_h, 1));                      \
  T4I tW(const_cast<device int8_t*>(wt),                                   \
         dextents<int32_t, 4>(cout, cin, 3, 3));                           \
  constexpr auto desc = convolution2d_descriptor(                          \
      /*destination_dimensions=*/int4(TILE_C, CV_TW, CV_TH, 1),            \
      /*source_dimensions=*/int4(CV_CIN, CV_HW, CV_HW, 1),                 \
      /*kernel_dimensions=*/int2(3, 3),                                    \
      convolution2d_activation_layout::nhwc,                               \
      convolution2d_weights_layout::hwio,                                  \
      /*strides=*/int2(STRIDE, STRIDE), /*dilations=*/int2(1, 1),          \
      /*groups=*/1, /*relaxed_precision=*/false,                           \
      convolution2d_descriptor::mode::multiply);                           \
  convolution2d<desc, execution_simdgroups<CV_SG>> op;                     \
  const int ox0 = (int)tgid.x * CV_TW;                                     \
  const int oy0 = (int)tgid.y * CV_TH;                                     \
  const int oc0 = (int)tgid.z * TILE_C;                                    \
  int2 off = int2(ox0, oy0);                                               \
  if (STRIDE == 2) {                                                       \
    if (off_mode == 1) { off = int2(ox0 * 2 - 1, oy0 * 2 - 1); }           \
    if (off_mode == 2) { off = int2(ox0 * 2, oy0 * 2); }                   \
    if (off_mode == 3) { off = int2(ox0 * 2 + 1, oy0 * 2 + 1); }           \
  }                                                                        \
  auto sW = tW.slice(oc0, 0, 0, 0);                                        \
  auto cT = op.template get_destination_cooperative_tensor<                \
      decltype(tA), decltype(sW), int32_t>();                              \
  convolution2d_descriptor rd = desc;                                      \
  rd.source_dimensions = int4(cin, img_w, img_h, 1);                       \
  __convolution2d_detail::__run<execution_simdgroups<CV_SG>,               \
                                decltype(tA), decltype(sW), decltype(cT)>( \
      tA, sW, cT, rd, off);                                                \
  using TS = tensor<threadgroup int32_t, dextents<int32_t, 4>,             \
                    tensor_inline>;                                        \
  TS tYs(Ys, dextents<int32_t, 4>(TILE_C, CV_TW, CV_TH, 1));               \
  cT.store(tYs);                                                           \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  for (int e = (int)lid; e < CV_TH * CV_TW * TILE_C; e += CV_THREADS) {    \
    const int oc = e % TILE_C;                                             \
    const int px = (e / TILE_C) % CV_TW;                                   \
    const int py = e / (TILE_C * CV_TW);                                   \
    const int64_t o = ((int64_t)(oy0 + py) * ow + (ox0 + px)) * cout       \
                    + (oc0 + oc);                                          \
    float v = (float)Ys[e] * wscale[oc0 + oc];                             \
    if (has_bias != 0) { v += (float)bias[oc0 + oc]; }                     \
    out[o] = (half)v;                                                      \
  }                                                                        \
}
CV_HW_I8(conv2d_hw_3x3_s1_i8, 64, 1)
CV_HW_I8(conv2d_hw_3x3_s1_c32_i8, 32, 1)
CV_HW_I8(conv2d_hw_3x3_s1_c16_i8, 16, 1)
CV_HW_I8(conv2d_hw_3x3_s2_i8, 64, 2)
CV_HW_I8(conv2d_hw_3x3_s2_c32_i8, 32, 2)
CV_HW_I8(conv2d_hw_3x3_s2_c16_i8, 16, 2)


// A 3x3x3 conv (or a 1x3x3: KT 1) over a clip's frames as the hardware
// 3x3 op run once a TEMPORAL TAP into ONE float accumulator -- the first
// tap in mode::multiply, the rest mode::multiply_accumulate on the same
// cooperative tensor -- then its bias added in f32 and rounded ONCE on
// the way out: the im2col + GEMM's contract (one rounding), without the
// [voxels, 27 * Cin] gather in DRAM. MAGI-2's turbo decoder: frames
// CENTRED and CLAMPED in time (frame f reads clamp(f - 1), f, clamp(f + 1)
// within the window), zero-padded in space.
//   0:in[T,H,W,Cin] 1:W[KT][3,3,Cin,Cout] (a tap's [3,3,Cin,Cout] block
//   after the other) 2:out[T,H,W,Cout] 3:W 4:H 5:Cin 6:Cout 7:bias 8:T
//   9:KT (1 or 3). dispatch {ceil(W/8)*CV_THREADS, ceil(H/8),
//   T*(Cout/TILE_C)}, tg {CV_THREADS,1,1}. A partial edge tile is fine
//   (the epilogue writes the destination and drops what is past it), so H
//   and W need not be multiples of 8 (the turbo's 68-row 1080p plane); the
//   _whole twins, for planes that are, leave the guard out;
//   Cout a multiple of TILE_C. A frame's operands addressed in int32
//   bytes (the op's): H * W * C * 2 under 2^31 -- ~1.52 GiB at most under
//   the turbo decoder's 32 GiB budget (1.4x under), its tiling() keeping
//   it so past that.
#define CV_HW_T3_BIAS(NAME, TILE_C, TAIL)                                   \
kernel void NAME(                                                          \
    const device VPIPE_ELT* inp  [[buffer(0)]],                            \
    const device VPIPE_ELT* wt   [[buffer(1)]],                            \
    device VPIPE_ELT*       out  [[buffer(2)]],                            \
    const constant int& img_w [[buffer(3)]],                               \
    const constant int& img_h [[buffer(4)]],                               \
    const constant int& cin   [[buffer(5)]],                               \
    const constant int& cout  [[buffer(6)]],                               \
    const device VPIPE_ELT* bias [[buffer(7)]],                            \
    const constant int& frames [[buffer(8)]],                              \
    const constant int& kt    [[buffer(9)]],                               \
    uint3 tgid [[threadgroup_position_in_grid]],                           \
    uint  lid  [[thread_index_in_threadgroup]])                            \
{                                                                          \
  threadgroup float Ys[CV_TH * CV_TW * TILE_C];                            \
  using T4 = tensor<device VPIPE_ELT, dextents<int32_t, 4>, tensor_inline>; \
  constexpr auto dmul = convolution2d_descriptor(                          \
      int4(TILE_C, CV_TW, CV_TH, 1), int4(CV_CIN, CV_HW, CV_HW, 1),        \
      int2(3, 3), convolution2d_activation_layout::nhwc,                   \
      convolution2d_weights_layout::hwio, int2(1, 1), int2(1, 1), 1,       \
      false, convolution2d_descriptor::mode::multiply);                    \
  constexpr auto dacc = convolution2d_descriptor(                          \
      int4(TILE_C, CV_TW, CV_TH, 1), int4(CV_CIN, CV_HW, CV_HW, 1),        \
      int2(3, 3), convolution2d_activation_layout::nhwc,                   \
      convolution2d_weights_layout::hwio, int2(1, 1), int2(1, 1), 1,       \
      false, convolution2d_descriptor::mode::multiply_accumulate);         \
  convolution2d<dmul, execution_simdgroups<CV_SG>> op;                     \
  const int ntc = cout / TILE_C;                                           \
  const int f = (int)tgid.z / ntc;                                         \
  const int oc0 = ((int)tgid.z % ntc) * TILE_C;                            \
  const int ox0 = (int)tgid.x * CV_TW;                                     \
  const int oy0 = (int)tgid.y * CV_TH;                                     \
  const int64_t plane_in = (int64_t)img_h * img_w * cin;                   \
  const int64_t blk = (int64_t)9 * cin * cout;                             \
  T4 tA0(const_cast<device VPIPE_ELT*>(inp),                               \
         dextents<int32_t, 4>(cin, img_w, img_h, 1));                      \
  T4 tW0(const_cast<device VPIPE_ELT*>(wt),                                \
         dextents<int32_t, 4>(cout, cin, 3, 3));                           \
  auto sW0 = tW0.slice(oc0, 0, 0, 0);                                      \
  auto cT = op.template get_destination_cooperative_tensor<                \
      decltype(tA0), decltype(sW0), float>();                              \
  const int2 off = int2(ox0, oy0);                                         \
  for (int tap = 0; tap < kt; ++tap) {                                     \
    const int dt = kt == 3 ? tap - 1 : 0;                                  \
    const int src = clamp(f + dt, 0, frames - 1);                          \
    T4 tA(const_cast<device VPIPE_ELT*>(inp) + src * plane_in,             \
          dextents<int32_t, 4>(cin, img_w, img_h, 1));                     \
    T4 tW(const_cast<device VPIPE_ELT*>(wt) + tap * blk,                   \
          dextents<int32_t, 4>(cout, cin, 3, 3));                          \
    auto sW = tW.slice(oc0, 0, 0, 0);                                      \
    convolution2d_descriptor rd = tap == 0 ? dmul : dacc;                  \
    rd.source_dimensions = int4(cin, img_w, img_h, 1);                     \
    __convolution2d_detail::__run<execution_simdgroups<CV_SG>,             \
                                  decltype(tA), decltype(sW),              \
                                  decltype(cT)>(tA, sW, cT, rd, off);      \
  }                                                                        \
  using TS = tensor<threadgroup float, dextents<int32_t, 4>,              \
                    tensor_inline>;                                       \
  TS tYs(Ys, dextents<int32_t, 4>(TILE_C, CV_TW, CV_TH, 1));              \
  cT.store(tYs);                                                           \
  threadgroup_barrier(mem_flags::mem_threadgroup);                         \
  const int64_t plane_out = (int64_t)img_h * img_w * cout;                 \
  for (int e = (int)lid; e < CV_TH * CV_TW * TILE_C; e += CV_THREADS) {    \
    const int oc = e % TILE_C;                                             \
    const int px = (e / TILE_C) % CV_TW;                                   \
    const int py = e / (TILE_C * CV_TW);                                   \
    if (TAIL && (oy0 + py >= img_h || ox0 + px >= img_w)) { continue; }    \
    const int64_t o = f * plane_out +                                      \
        ((int64_t)(oy0 + py) * img_w + (ox0 + px)) * cout + (oc0 + oc);    \
    out[o] = (VPIPE_ELT)(Ys[e] + (float)bias[oc0 + oc]);                   \
  }                                                                        \
}
CV_HW_T3_BIAS(conv3d_hw_3x3x3_bias_f16, 64, true)
CV_HW_T3_BIAS(conv3d_hw_3x3x3_bias_c32_f16, 32, true)
// Whole tiles only (H, W multiples of 8): no edge guard in the epilogue.
CV_HW_T3_BIAS(conv3d_hw_3x3x3_bias_whole_f16, 64, false)
CV_HW_T3_BIAS(conv3d_hw_3x3x3_bias_whole_c32_f16, 32, false)

#else
// Tensor ops unavailable for this target: emit stubs so the metallib still
// builds. The loader never binds these on a non-tensor GPU.
kernel void conv3d_hw_3x3x3_bias_f16(device VPIPE_ELT* out [[buffer(2)]],
                                     uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_3x3x3_bias_c32_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_3x3x3_bias_whole_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_3x3x3_bias_whole_c32_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_mma_3x3_s1_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_mma_3x3_s2_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_probe_f16(device VPIPE_ELT* out [[buffer(2)]],
                                uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_probe2a_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_probe2b_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_probe2c_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_probe2d_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s1_f16(device VPIPE_ELT* out [[buffer(2)]],
                                 uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s1_c32_f16(device VPIPE_ELT* out [[buffer(2)]],
                                     uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s1_acc_f16(device VPIPE_ELT* out [[buffer(2)]],
                                     uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_3x3_s1_c32_acc_f16(device VPIPE_ELT* out [[buffer(2)]],
                                         uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_3x3_s1_bias_f16(device VPIPE_ELT* out [[buffer(2)]],
                                      uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s1_i8f16(device half* out [[buffer(2)]],
                                   uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
kernel void conv2d_hw_1x1_s1_f16(device VPIPE_ELT* out [[buffer(2)]],
                                 uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_1x1_s1_i8f16(device half* out [[buffer(2)]],
                                   uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
kernel void conv2d_hw_dw5_b16h4_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint t [[thread_position_in_grid]])
{ if (t == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_dw5_b16h6_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint t [[thread_position_in_grid]])
{ if (t == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_dw5_b16h8_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint t [[thread_position_in_grid]])
{ if (t == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_dw5_b32h8_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint t [[thread_position_in_grid]])
{ if (t == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_dw5_b8h8_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint t [[thread_position_in_grid]])
{ if (t == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_dw5_b16h9_f16(device VPIPE_ELT* out [[buffer(2)]],
                                  uint t [[thread_position_in_grid]])
{ if (t == 0) { out[0] = out[0]; } }
kernel void conv2d_hw_3x3_s2_f16(device VPIPE_ELT* out [[buffer(2)]],
                                 uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s2_c32_f16(device VPIPE_ELT* out [[buffer(2)]],
                                     uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s1_c16_f16(device VPIPE_ELT* out [[buffer(2)]],
                                     uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s2_c16_f16(device VPIPE_ELT* out [[buffer(2)]],
                                     uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s1_c128_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s1_c128d_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s1_c128w16d_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s1_tail_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s2_c128_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s2_c128d_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s2_c128w16d_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s2_tail_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv3d_hw_causal_s1_c16_f16(
    device VPIPE_ELT* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (VPIPE_ELT)0; } }
kernel void conv2d_hw_3x3_s1_i8(device half* out [[buffer(2)]],
                                uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
kernel void conv2d_hw_3x3_s1_c32_i8(device half* out [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
kernel void conv2d_hw_3x3_s1_c16_i8(device half* out [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
kernel void conv2d_hw_3x3_s2_i8(device half* out [[buffer(2)]],
                                uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
kernel void conv2d_hw_3x3_s2_c32_i8(device half* out [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
kernel void conv2d_hw_3x3_s2_c16_i8(device half* out [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]])
{ if (tid == 0) { out[0] = (half)0; } }
#endif

// ---------------------------------------------------------------------
// The QUANTIZERS of the int8 conv above (conv2d_hw_3x3_*_i8): plain
// compute, outside the tensor guard -- they need no matrix units, and a
// GPU without them never binds the conv they feed. f16 only (explicit
// half), like the conv.
//
// Each activation channel's step comes from its amax over the whole
// picture, so they run in this order on one conv:
//   1. vae_i8_chan_amax_f16    amax[c] over every pixel
//   2. vae_i8_steps_f16        each channel's step from the amaxes
//   3. vae_i8_weight_fold_f16  the weight, with each input channel's
//                              step folded in, quantized per OUTPUT
//                              channel into the HWIO layout the op reads
//   4. vae_i8_quant_chan_f16   the activation, a channel at its step
// `silu` applies x * sigmoid(x) on the way in, in f32: a resnet's conv
// reads norm -> SiLU, so the SiLU'd activation is never written at all.

static inline float4
vae_i8_act_(half4 h, int silu)
{
  const float4 v = (float4)h;
  return silu != 0 ? v / (1.0f + exp(-v)) : v;
}

// amax[0..n) = 0, before vae_i8_chan_amax_f16 takes its maxima.
//   0:amax[n] uint  1:n   dispatch {n, 1, 1}
kernel void vae_i8_zero_u32(
    device uint*        amax [[buffer(0)]],
    const constant int& n    [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
  if ((int)gid < n) { amax[gid] = 0u; }
}

// amax[c] = max over rows of |act(x[r, c])|, kept as its f32 BIT
// PATTERN in a uint: a non-negative float orders as its bits, so an
// integer atomic max is a float max. `amax` must start at zero. A
// thread takes four channels of `rows_per` rows; one-dimensional, with
// whole threadgroups, because a {C/4, chunks} grid at C = 288 leaves a
// threadgroup of 8 for every 64 -- MEASURED the quantizers at three
// times their traffic's worth.
//   0:x[rows, C] f16  1:amax[C] uint  2:C (% 4 == 0)  3:rows
//   4:rows_per  5:silu
//   dispatch {C/4 * ceil(rows/rows_per), 1, 1}, tg {256, 1, 1}
kernel void vae_i8_chan_amax_f16(
    const device half*  x        [[buffer(0)]],
    device atomic_uint* amax     [[buffer(1)]],
    const constant int& C        [[buffer(2)]],
    const constant int& rows     [[buffer(3)]],
    const constant int& rows_per [[buffer(4)]],
    const constant int& silu     [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  const int c4n = C / 4;
  const int chunks = (rows + rows_per - 1) / rows_per;
  if ((int)gid >= c4n * chunks) { return; }
  const int c4 = (int)gid % c4n;
  const int r0 = ((int)gid / c4n) * rows_per;
  const int r1 = min(rows, r0 + rows_per);
  float4 m = 0.0f;
  for (int r = r0; r < r1; ++r) {
    const half4 h = *reinterpret_cast<const device half4*>(
        x + (int64_t)r * C + c4 * 4);
    m = max(m, abs(vae_i8_act_(h, silu)));
  }
  for (int i = 0; i < 4; ++i) {
    atomic_fetch_max_explicit(&amax[c4 * 4 + i], as_type<uint>(m[i]),
                              memory_order_relaxed);
  }
}

// amax[c] -> step[c], in place (both f32 bit patterns): the activation
// channel's quantization step,
//
//   step[c] = amax[c]^alpha * G^(1 - alpha) / 127,  G = max_c amax[c]
//
// SMOOTHQUANT'S MIGRATION. A step is folded into the weight (below), so
// alpha = 1 -- each channel at its own amax -- moves every channel's
// range into the weight, where a few wide channels then set each
// output channel's weight step for all the rest; alpha = 0 is one step
// for the tensor, the activation's narrow channels paying instead.
// MEASURED on Qwen-Image-2.1's VAE, two 1024^2 pictures, PSNR against
// the f16 codec (decode / encode):
//   alpha 1      49.8 / 33.8   58.4 / 44.9
//   alpha 0.5    54.9 / 42.7
//   alpha 0.35   53.6 / 46.9
//   alpha 0.25   52.5 / 49.1   60.2 / 58.2
//   alpha 0.15   50.8 / 48.8
//   alpha 0      48.5 / 48.1
// The encoder's deepest convs are the ones the full fold hurts (even
// with only the 768-wide ones int8 it read 34.0). Never a clip: the
// step is at least amax / 127. One threadgroup.
//   0:amax[C] uint (in: amax, out: step)  1:C  2:alpha
//   dispatch {256, 1, 1}, tg {256, 1, 1}
kernel void vae_i8_steps_f16(
    device uint*          amax  [[buffer(0)]],
    const constant int&   C     [[buffer(1)]],
    const constant float& alpha [[buffer(2)]],
    uint lid  [[thread_index_in_threadgroup]],
    uint sid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  float g = 0.0f;
  for (int c = (int)lid; c < C; c += 256) {
    g = max(g, as_type<float>(amax[c]));
  }
  g = simd_max(g);
  if (lane == 0) { part[sid] = g; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  g = part[0];
  for (int i = 1; i < 8; ++i) { g = max(g, part[i]); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int c = (int)lid; c < C; c += 256) {
    const float a = as_type<float>(amax[c]);
    const float st =
        a > 0.0f ? pow(a, alpha) * pow(g, 1.0f - alpha) * (1.0f / 127.0f)
                 : 0.0f;
    amax[c] = as_type<uint>(st);
  }
}

// q[r, c] = act(x[r, c]) at channel c's step, rounded, clamped to +-127.
// A channel that was zero everywhere quantizes to zero. Four elements a
// thread, one-dimensional (see above).
//   0:x[rows, C] f16  1:q[rows, C] i8  2:step[C] f32  3:C  4:silu
//   5:n4 (rows * C / 4)   dispatch {n4, 1, 1}, tg {256, 1, 1}
kernel void vae_i8_quant_chan_f16(
    const device half*  x    [[buffer(0)]],
    device char4*       q    [[buffer(1)]],
    const device float* step [[buffer(2)]],
    const constant int& C    [[buffer(3)]],
    const constant int& silu [[buffer(4)]],
    const constant uint& n4  [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= n4) { return; }
  const int c0 = (int)(gid % (uint)(C / 4)) * 4;
  const float4 v = vae_i8_act_(
      reinterpret_cast<const device half4*>(x)[gid], silu);
  float4 inv;
  for (int i = 0; i < 4; ++i) {
    const float st = step[c0 + i];
    inv[i] = st > 0.0f ? 1.0f / st : 0.0f;
  }
  q[gid] = char4(clamp(rint(v * inv), -127.0f, 127.0f));
}

// The weight [Cout, K] (K = 9*Cin, (ky, kx, ci) flattened -- the im2col
// layout the f16 routes hold) with each input channel's activation step
// folded in, quantized symmetric per output channel over all of K, into
// HWIO [K, Cout] int8; wscale[o] is the step that undoes both.
//   0:w[Cout, K] f16  1:step[Cin] f32  2:q[K, Cout] i8
//   3:wscale[Cout] f32  4:Cin  5:Cout
//   dispatch {Cout*256, 1, 1}, tg {256, 1, 1}: a threadgroup a channel
kernel void vae_i8_weight_fold_f16(
    const device half*  w      [[buffer(0)]],
    const device float* step   [[buffer(1)]],
    device char*        q      [[buffer(2)]],
    device float*       wscale [[buffer(3)]],
    const constant int& Cin    [[buffer(4)]],
    const constant int& Cout   [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint sid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup float part[8];
  const int o = (int)tg;
  const int K = 9 * Cin;
  const device half* wo = w + (int64_t)o * K;
  float m = 0.0f;
  for (int k = (int)lid; k < K; k += 256) {
    m = max(m, abs((float)wo[k] * step[k % Cin]));
  }
  m = simd_max(m);
  if (lane == 0) { part[sid] = m; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = part[0];
  for (int i = 1; i < 8; ++i) { m = max(m, part[i]); }
  const float t = m * (1.0f / 127.0f);
  const float inv = t > 0.0f ? 1.0f / t : 0.0f;
  if (lid == 0) { wscale[o] = t; }
  for (int k = (int)lid; k < K; k += 256) {
    const float r =
        clamp(rint((float)wo[k] * step[k % Cin] * inv), -127.0f, 127.0f);
    q[(int64_t)k * Cout + o] = (char)r;
  }
}

