# apple-silicon/metal-compute: CUDA-shape Metal compute kernel
# framework. Sibling of metal-runtime/ -- the five legacy inline
# kernels stay in MetalRuntime; new kernels declared via
# add_vpipe_metal_kernel() (CMake helper added in a later step)
# accumulate into MetalCompute as embedded metallib bytes.
#
# Apple-Silicon only; gated by VPIPE_BUILD_APPLE_SILICON in the
# parent apple-silicon/CMakeLists.txt.

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vpipe-metal-kernel.cmake)

# The Metal kernel sources live in the top-level gpu-kernels/metal/ tree
# (grouped by function: attention/, quant/, gemm/, gated-delta/, encoders/,
# ops/, image-processing/, demos/), with the vendored MLX steel headers under
# gpu-kernels/metal/vendored/. add_vpipe_metal_kernel() resolves SRC/DEPENDS
# and its -I include roots against this dir.
set(VPIPE_METAL_KERNEL_DIR ${CMAKE_SOURCE_DIR}/gpu-kernels/metal)

set(LOCAL_SOURCES
  command-stream.cc
  compute-encoder.cc
  compute-library.cc
  event.cc
  fence.cc
  image-ops.cc
  metal-compute.cc
  shared-buffer.cc
  tensor-beat-bridge.cc
  texture.cc
  texture-cv-bridge.mm
)
set(LOCAL_HEADERS
  buffer-view.h
  command-stream.h
  compute-encoder.h
  compute-library.h
  event.h
  fence.h
  image-ops.h
  metal-compute.h
  shared-buffer.h
  tensor-beat-bridge.h
  texture.h
)

list(TRANSFORM LOCAL_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
list(TRANSFORM LOCAL_HEADERS PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
list(APPEND VPIPE_SOURCES ${LOCAL_SOURCES})
list(APPEND VPIPE_HEADERS ${LOCAL_HEADERS})

# Metal kernel TUs. Each call compiles a .metal source via xcrun and
# packages the generated <name>_embed.cc as an OBJECT library whose
# .o is linked into libvpipe at root CMakeLists time.
add_vpipe_metal_kernel(noop  SRC demos/noop.metal)
add_vpipe_metal_kernel(saxpy SRC demos/saxpy.metal
                             DEPENDS vpipe_tensor_view.metal)
add_vpipe_metal_kernel(texture_read_pixel
                       SRC demos/texture_read_pixel.metal)
add_vpipe_metal_kernel(specialized_add
                       SRC demos/specialized_add.metal)
add_vpipe_metal_kernel(fence_demo
                       SRC demos/fence_demo.metal)
add_vpipe_metal_kernel(nv12_read
                       SRC image-processing/nv12_read.metal)
add_vpipe_metal_kernel(concurrent_demo
                       SRC demos/concurrent_demo.metal)

# LLM inference kernels (procedural transformer on metal-compute).
add_vpipe_metal_kernel(affine_qmv
                       SRC quant/affine_qmv.metal)
add_vpipe_metal_kernel(affine_qmv_bf16
                       SRC quant/affine_qmv.metal DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(affine_qmm
                       SRC quant/affine_qmm.metal)
add_vpipe_metal_kernel(rms_norm SRC ops/rms_norm.metal)
add_vpipe_metal_kernel(rms_norm_bf16 SRC ops/rms_norm.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(llm_elementwise SRC ops/llm_elementwise.metal)
add_vpipe_metal_kernel(llm_elementwise_bf16 SRC ops/llm_elementwise.metal
                       DEFINES VPIPE_ELT=bfloat)
# Qwen3.8-Flash-Next (qwen4_exp): hyper-connections and the n-gram PLE
# block (generative-models/qwen3/metal-qwen-hc.cc).
add_vpipe_metal_kernel(qwen4_hc SRC ops/qwen4_hc.metal)
add_vpipe_metal_kernel(qwen4_hc_bf16 SRC ops/qwen4_hc.metal
                       DEFINES VPIPE_ELT=bfloat)
# DeepSeek-V4.1-Flash: hyper-connections with Sinkhorn, the compressed
# sparse attention and its indexer, the FP4 experts, engram
# (generative-models/deepseek-v41/).
# A GGUF's routed-expert rows into 8-bit affine codes on the GPU
# (ggml-blocks.cc's row_affine32, bit for bit): no fast math.
add_vpipe_metal_kernel(ggml_to_affine SRC ops/ggml_to_affine.metal
                       FLAGS -fno-fast-math)
# llama.cpp's block formats read as stored (ops/ggml_native.h): the
# readers' own kernels, the reference the native MoE kernels are tested by.
# No fast math: each value the CPU's decode, product for product.
add_vpipe_metal_kernel(ggml_native SRC ops/ggml_native.metal
                       DEPENDS ops/ggml_native.h FLAGS -fno-fast-math)
# A Qwen MoE's routed experts run from a GGUF's own blocks.
add_vpipe_metal_kernel(qwen_moe_native SRC ops/qwen_moe_native.metal
                       DEPENDS ops/ggml_native.h)
add_vpipe_metal_kernel(qwen_moe_native_bf16 SRC ops/qwen_moe_native.metal
                       DEFINES VPIPE_ELT=bfloat DEPENDS ops/ggml_native.h)
add_vpipe_metal_kernel(deepseek_v41 SRC ops/deepseek_v41.metal
                       DEPENDS ops/deepseek_v41_route.h)
add_vpipe_metal_kernel(deepseek_v41_bf16 SRC ops/deepseek_v41.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS ops/deepseek_v41_route.h)
# A GPU <-> host handshake inside a running command buffer through the
# SYSTEM memory scope (generative-models/gpu-host-handshake.h): a private
# pragma, so a library of its own (one that does not compile is an invalid
# library at load, and its users take a commit and wait instead).
add_vpipe_metal_kernel(host_handshake SRC ops/host_handshake.metal
                       DEPENDS ops/deepseek_v41_route.h)
add_vpipe_metal_kernel(audio_vae_1d SRC ops/audio_vae_1d.metal)
add_vpipe_metal_kernel(rope SRC ops/rope.metal)
add_vpipe_metal_kernel(rope_bf16 SRC ops/rope.metal
                       DEFINES VPIPE_ELT=bfloat)
# The DFlash block-diffusion drafter (speculative decoding):
# generative-models/shared/dflash-drafter.h.
# Fish Audio Drama 3's speech LM: the frame embedding, the codebook-MTP
# tower's own ops and the frame sampler (generative-models/drama3/).
add_vpipe_metal_kernel(drama3 SRC ops/drama3.metal)
add_vpipe_metal_kernel(drama3_bf16 SRC ops/drama3.metal
                       DEFINES VPIPE_ELT=bfloat)
# Fish Audio's modded DAC (the S2 Pro / Drama 3 codec): its VQ, its
# windowed transformers' q/k/v and its LayerScale residuals.
add_vpipe_metal_kernel(fish_dac SRC ops/fish_dac.metal)
# MiniMax-Music3's depth decoder: its K/V cache append, its causal
# attention over a frame's few positions, its learned positions
# (generative-models/minimax-music3/).
add_vpipe_metal_kernel(minimax_music3 SRC ops/minimax_music3.metal)
add_vpipe_metal_kernel(minimax_music3_bf16 SRC ops/minimax_music3.metal
                       DEFINES VPIPE_ELT=bfloat)
# ACE-Music V1 Flash's audio decoder: its snakes, its transposed convs'
# phases put in place with the block's shortcut, and its output conv into
# the inverse STFT's layout (generative-models/ace-music/).
add_vpipe_metal_kernel(ace_music SRC ops/ace_music.metal)
# ACE-Music's DiT side: the towers' and backbone's non-GEMM ops and MLX's
# normal sampler (bit for bit: no fast math).
add_vpipe_metal_kernel(ace_music_dit SRC ops/ace_music_dit.metal
                       FLAGS -fno-fast-math)
add_vpipe_metal_kernel(ace_music_dit_bf16 SRC ops/ace_music_dit.metal
                       DEFINES VPIPE_ELT=bfloat FLAGS -fno-fast-math)
# ACE-Music's looped language model: the boundary in front of each visit
# of its core (generative-models/ace-music/metal-ace-music-lm.h).
add_vpipe_metal_kernel(ace_music_lm SRC ops/ace_music_lm.metal
                       FLAGS -fno-fast-math)
add_vpipe_metal_kernel(ace_music_lm_bf16 SRC ops/ace_music_lm.metal
                       DEFINES VPIPE_ELT=bfloat FLAGS -fno-fast-math)
# LFM3 / LFM3-VL: the gated short convolution, the vision tower's gated
# 3x3 depthwise conv, the per-head attention gate and a few-row GEMV
# (generative-models/lfm3/).
add_vpipe_metal_kernel(lfm3 SRC ops/lfm3.metal)
# Inkling 2 (generative-models/inkling2/): the few-row GEMV and the routed
# experts over a GGUF's own blocks, the depth attention, the loop's message
# gate, the short convs, attention with a relative bias table and sinks.
add_vpipe_metal_kernel(inkling2 SRC ops/inkling2.metal
                       DEPENDS ops/ggml_native.h)
# Muse Glimmer 1.5 (generative-models/muse-glimmer/): the few-row GEMV
# over a GGUF's own blocks, the embedding, the sandwich norms, q / k / v
# into heads with the interleaved RoPE, the attention gate.
add_vpipe_metal_kernel(muse_glimmer SRC ops/muse_glimmer.metal
                       DEPENDS ops/ggml_native.h)
# RIFE's IFNet frame interpolation (temporal-resample `rife`): the frame
# upload, the fused warp + resize + concat feeding each block, the
# pixel-shuffled flow update and the final blend (generative-models/rife/).
# Its convs are dense_gemm's gather conv, or conv2d_mma's hardware conv
# on an M5.
add_vpipe_metal_kernel(rife SRC ops/rife.metal)
# ESRGAN / RRDB upscalers (generative-models/esrgan/): the dense block's
# channel pack, the 0.2 residual and a LeakyReLU for the int8 route.
# The 3x3s are dense_gemm's gather conv.
add_vpipe_metal_kernel(esrgan SRC ops/esrgan.metal)
# RelayVSR (generative-models/relayvsr/): the frame upload, the keyframe
# DiT's source rows, f32 modulation, RoPE and one-step latent, and the
# decoder's condition rows, per-head norms, RoPE, SwiGLU and output frame.
add_vpipe_metal_kernel(relayvsr SRC ops/relayvsr.metal)
add_vpipe_metal_kernel(relayvsr_bf16 SRC ops/relayvsr.metal
                       DEFINES VPIPE_ELT=bfloat)
# Kandinsky ImageSR 2.0 (generative-models/kandinsky-sr/): the latent tile's
# patch rows, the per-head q / k norm with the rotary embedding, the baked
# cross-attention bias and the one step. bf16 only: the model runs bf16.
add_vpipe_metal_kernel(kandinsky_sr_bf16 SRC ops/kandinsky_sr.metal
                       DEFINES VPIPE_ELT=bfloat)
# TRELLIS.2 (generative-models/trellis2/): the submanifold sparse conv
# over a neighbour map, channel-to-space, the row LayerNorms, the flow
# models' f32 input / output layers and the q / k norm with the 3-D rotary
# embedding. f16 for the decoders, bf16 for the flow models.
add_vpipe_metal_kernel(trellis2 SRC ops/trellis2.metal)
add_vpipe_metal_kernel(trellis2_bf16 SRC ops/trellis2.metal
                       DEFINES VPIPE_ELT=bfloat)
# ...and the decoders' sparse convolution on the matrix cores (metal4.0 +
# MPP): a library of its own, loaded only where the GPU has them.
add_vpipe_metal_kernel(trellis2_nax SRC ops/trellis2_nax.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
# TripoSplat (generative-models/triposplat/): the q / k rotary + RMSNorm,
# the RePo layer's gated map (f16, as the reference runs).
add_vpipe_metal_kernel(triposplat SRC ops/triposplat.metal)
# Pixal3D (generative-models/pixal3d/): NAF's image encoder around the
# shared convolutions, and the sampler lifting each voxel into the views
# (the DINOv3 patch map and NAF's upsampled map, its four taps made at the
# point). f16 maps, f32 after.
add_vpipe_metal_kernel(pixal3d SRC ops/pixal3d.metal)
# Depth Pro 2 (generative-models/depth-pro-2/): the picture's patch rows,
# the DINOv3 token stream (f32 residual, LayerNorm, rotary embedding,
# layer-scaled residual, SwiGLU), the cross-frame blocks' token moves and
# key / value ring, the decoder's fusion input, the head's last layer and
# the colour / gray pictures. f16 only: the model runs f16.
add_vpipe_metal_kernel(depth_pro2 SRC ops/depth_pro2.metal)
# Depth Anything 3 (generative-models/depth-anything-3/): the patch rows,
# the DINOv2 token stream (f32 residual, LayerNorm, per-head q / k norm
# with the 2-D rotary embedding, layer-scaled residual, SwiGLU, GELU), the
# camera token and taps, the DPT heads' UV embedding, bilinear resize and
# last 1x1, the Gaussian head's picture conv and the camera encoder's
# attention across views. f16 only.
add_vpipe_metal_kernel(depth_anything3 SRC ops/depth_anything3.metal)
# Sapiens pose (generative-models/sapiens/): the crop's patch rows, the
# ViT's small ops, the heatmap head's InstanceNorm and the heatmaps.
add_vpipe_metal_kernel(sapiens SRC ops/sapiens.metal)
# Sapiens 2 (generative-models/sapiens2/): the patch rows, the RMSNorms,
# the per-head q / k norm with the bf16 rope, the LayerScale residual, the
# SwiGLU, the normal head's picture in and normals out.
add_vpipe_metal_kernel(sapiens2 SRC ops/sapiens2.metal)
# SAM 3 (generative-models/sam3/): the ViT's patch rows and window-major
# token stream, its axial rope, the LayerNorms, the neck's transposed-conv
# scatter, the text embedding, the small attention (the decoder's box
# bias), the decoder's box steps, the scoring, the pixel decoder's
# GroupNorm and the masks out. f16 only.
add_vpipe_metal_kernel(sam3 SRC ops/sam3.metal)
# SeedVR2 (generative-models/seedvr2/): the DiT's patch rows, the RMSNorm
# with its modulation, the gated residual, the window pack (q / k norm and
# the rotary at window-local positions) and unpack, the head's unpatch.
# bf16: the model runs bf16.
add_vpipe_metal_kernel(seedvr2_bf16 SRC ops/seedvr2.metal
                       DEFINES VPIPE_ELT=bfloat)
# ...and its causal video VAE's small ops around Vidu's implicit-GEMM
# convolution: the per-frame GroupNorm, the causal windows, the decoder's
# shuffle, the mid attention's split, the frames in and out.
add_vpipe_metal_kernel(seedvr2_vae SRC ops/seedvr2_vae.metal)
# RTMW pose (generative-models/rtmw/): every step of a forward -- the
# crop (cv2's bilinear, bit for bit: no fast math), the NHWC convolutions,
# the CSP layers' attention, the head and the SimCC decode.
add_vpipe_metal_kernel(rtmw SRC ops/rtmw.metal FLAGS -fno-fast-math)
# PersonViT re-identification (generative-models/personvit/): the crops'
# patch rows, the token stream around a ViT block, the feature out.
add_vpipe_metal_kernel(personvit SRC ops/personvit.metal)
# MAGI-2-preview (generative-models/magi2/): its f32 GEMM (adapters, router,
# hyper-connection projections), the hyper-connections' pre / post steps,
# per-modality norms, q/k norm + element-wise rope, the attention gate,
# swiglu7 and the multi-head MoE (top-k, fused grouped experts, combine).
# bf16 only: the model runs in bf16.
add_vpipe_metal_kernel(magi2_bf16 SRC ops/magi2.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS ops/magi2_experts.h ops/magi2_experts_om.h)
# ...its routed experts over a model-quantize pack (the staged kernel's
# packed twins): a library of their own, loaded only where a pack runs.
add_vpipe_metal_kernel(magi2_q_bf16 SRC ops/magi2_q.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS ops/magi2_experts.h)
# Open-H3-Regenerate-2K: MiniMax-H3's latent upscaler (its folded-affine
# GroupNorm, temporal depthwise conv and bilinear resize) and the LMS
# Sharp curve branch on the DiT's AdaLN (generative-models/minimax-h3/).
add_vpipe_metal_kernel(minimax_h3_regenerate SRC ops/minimax_h3_regenerate.metal)
add_vpipe_metal_kernel(minimax_h3_regenerate_bf16
                       SRC ops/minimax_h3_regenerate.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(dflash SRC ops/dflash.metal)
add_vpipe_metal_kernel(dflash_bf16 SRC ops/dflash.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(sdpa SRC attention/sdpa.metal)
add_vpipe_metal_kernel(sdpa_bf16 SRC attention/sdpa.metal
                       DEFINES VPIPE_ELT=bfloat VPIPE_BF16=1)
# Sol-Attn (NVlabs/Sana, arXiv:2607.24027) -- see
# generative-models/shared/sol-attention.h. The EXACT blocks are run by
# attn_steel above, block-sparse; this is the routing and the
# approximate half.
add_vpipe_metal_kernel(sol_attn_mma SRC attention/sol_attn_mma.metal)
add_vpipe_metal_kernel(sol_attn_mma_bf16 SRC attention/sol_attn_mma.metal
                       DEFINES VPIPE_ELT=bfloat)
# Spark-Attn (zechengtang/Spark-H3, arXiv:2611.24256) -- see
# generative-models/shared/spark-attention.h: reblocking, routing and the
# anchor summaries; both attention halves run on attn_steel above.
add_vpipe_metal_kernel(spark_attn SRC attention/spark_attn.metal)
add_vpipe_metal_kernel(spark_attn_bf16 SRC attention/spark_attn.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(flashvsr_route SRC attention/flashvsr_route.metal)
add_vpipe_metal_kernel(flashvsr_route_bf16 SRC attention/flashvsr_route.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(qwen3_5_gated_delta
                       SRC gated-delta/qwen3_5_gated_delta.metal)
add_vpipe_metal_kernel(qwen3_5_gated_delta_bf16
                       SRC gated-delta/qwen3_5_gated_delta.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(qwen3_5_gdn_wy
                       SRC gated-delta/qwen3_5_gdn_wy.metal)
# VDN-H3's per-frame SPD solve. f32 only: the matrix it factorises is
# only symmetric to the working precision, and bf16's 8 mantissa bits
# push the smallest eigenvalue of I + A below the 1 the maths guarantees.
add_vpipe_metal_kernel(vdn_solve SRC gated-delta/vdn_solve.metal)
# The linear branch's per-frame statistics. Also f32: A is what the
# solve above inverts, and its symmetry only holds to the working
# precision.
add_vpipe_metal_kernel(vdn_branch SRC gated-delta/vdn_branch.metal)
add_vpipe_metal_kernel(dense_gemm SRC gemm/dense_gemm.metal
                       DEPENDS gemm/dense_rows.h)
add_vpipe_metal_kernel(dense_gemm_bf16 SRC gemm/dense_gemm.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS gemm/dense_rows.h)
# A hyper-connection model's decode over unquantized weights (Qwen4's
# release): the 32-values-a-lane GEMV and the MoE's two fused launches, the
# rows dense_gemm's pair gathers share (gemm/dense_rows.h). A library of
# its own, loaded only where such a model runs.
add_vpipe_metal_kernel(dense_decode SRC gemm/dense_decode.metal
                       DEPENDS gemm/dense_rows.h)
add_vpipe_metal_kernel(dense_decode_bf16 SRC gemm/dense_decode.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS gemm/dense_rows.h)
# Dense GEMM on the steel BlockMMA (simdgroup_multiply_accumulate), the dense
# twin of affine_qmm_steel. Runs on EVERY Apple GPU -- unlike dense_gemm_mma,
# which needs M5 matmul2d -- because simdgroup matrices go back to Apple7.
add_vpipe_metal_kernel(dense_gemm_steel SRC gemm/dense_gemm_steel.metal)
add_vpipe_metal_kernel(dense_gemm_steel_bf16 SRC gemm/dense_gemm_steel.metal
                       DEFINES VPIPE_ELT=bfloat)
# The matrix-core (NAX / matmul2d) kernels MISCOMPILE on M5 unless built with
# deployment target >= 26.2 (mlx #3622: "NAX requires MACOSX_DEPLOYMENT_TARGET=
# 26.2"). Without it the matmul2d codegen is wrong (e.g. attn_steel_nax was
# ~400% off the steel reference; the flag took it to ~0.6%). Gate the flag on
# the host SDK so boxes without a 26.2 SDK still build (their NAX path is
# capability-gated off at runtime anyway). Applied as FLAGS to every metal4.0
# kernel below.
execute_process(
    COMMAND xcrun -sdk macosx --show-sdk-version
    OUTPUT_VARIABLE _VPIPE_SDK_VER OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(_VPIPE_SDK_VER VERSION_GREATER_EQUAL 26.2)
  set(VPIPE_NAX_MIN_OS -mmacosx-version-min=26.2)
else()
  set(VPIPE_NAX_MIN_OS "")
endif()
message(STATUS
    "vpipe NAX kernels: deployment-target flag '${VPIPE_NAX_MIN_OS}' "
    "(macOS SDK ${_VPIPE_SDK_VER})")

# Matrix-core (M5+) dense GEMM via MetalPerformancePrimitives matmul2d.
# Needs -std=metal4.0 for the tensor / cooperative_tensor intrinsics. The
# metallib is embedded unconditionally but only bound when a runtime
# GPU-capability check reports matrix-core support (older GPUs keep the
# steel dense_gemm path), so the same source stays peak on every chip.
add_vpipe_metal_kernel(dense_gemm_mma SRC gemm/dense_gemm_mma.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(dense_gemm_mma_bf16 SRC gemm/dense_gemm_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
# Matrix-core (M5+) 3x3 conv2d via MetalPerformancePrimitives convolution2d.
# Fuses away the im2col DRAM round-trip for the Krea-2 VAE 3x3 convs. metal4.0
# tensor intrinsics; capability-gated at runtime (older GPUs keep im2col).
add_vpipe_metal_kernel(conv2d_mma SRC gemm/conv2d_mma.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(conv2d_mma_bf16 SRC gemm/conv2d_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})

# Sol-Attn's routing proxy as one batched matmul2d. Its own target
# because it is metal4.0 + MPP where the rest of sol_attn_mma is not, and
# the loader asks supports_matrix_cores() before binding it.
# Can the NAX fragment MMA run int8, and at what rate at attention's
# 16-deep fragment shape? The probe that decides whether an int8 QK is
# worth wiring into the flash kernel. Same headers as attn_steel_nax.
add_vpipe_metal_kernel(attn_qk_i8_probe
                       SRC attention/attn_qk_i8_probe.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS
                          vendored/mlx/backend/metal/kernels/steel/attn/nax.h)

# The int8 QK's prologue: per-block quantization of Q and K plus the key
# mean the smoothing needs. Plain MSL -- no matrix ops -- so it builds
# everywhere and the f16/bf16 twins are the usual pair.
add_vpipe_metal_kernel(sage_quant SRC attention/sage_quant.metal)
add_vpipe_metal_kernel(sage_quant_bf16 SRC attention/sage_quant.metal
                       DEFINES VPIPE_ELT=bfloat)

add_vpipe_metal_kernel(sol_proxy_mma SRC attention/sol_proxy_mma.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(sol_proxy_mma_bf16 SRC attention/sol_proxy_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(qwen3_5_vision SRC encoders/qwen3_5_vision.metal)
# bf16 twin: a pipeline that casts its whole text encoder to bf16 runs
# its Qwen3-VL tower in bf16 too, so the tower needs a bf16 storage path
# to reproduce that reference's numerics.
add_vpipe_metal_kernel(qwen3_5_vision_bf16 SRC encoders/qwen3_5_vision.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(audio_encoder SRC encoders/audio_encoder.metal)
# BS-RoFormer's band split, token-major RoPE, head gates and mask head
# (generative-models/bs-roformer/).
add_vpipe_metal_kernel(band_split_roformer
                       SRC encoders/band_split_roformer.metal)
set(STEEL_GEMM_HDRS
    vendored/mlx/backend/metal/kernels/steel/defines.h
    vendored/mlx/backend/metal/kernels/steel/utils.h
    vendored/mlx/backend/metal/kernels/steel/gemm/mma.h
    vendored/mlx/backend/metal/kernels/steel/gemm/loader.h
    vendored/mlx/backend/metal/kernels/steel/gemm/transforms.h
    vendored/mlx/backend/metal/kernels/steel/utils/integral_constant.h
    vendored/mlx/backend/metal/kernels/steel/utils/type_traits.h)
add_vpipe_metal_kernel(affine_qmm_steel
                       SRC quant/affine_qmm_steel.metal
                       DEPENDS ${STEEL_GEMM_HDRS} quant/affine_qmm_loaders.h)
add_vpipe_metal_kernel(affine_qmm_steel_bf16
                       SRC quant/affine_qmm_steel.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS ${STEEL_GEMM_HDRS} quant/affine_qmm_loaders.h)
# Vidu-S3 Pro (generative-models/vidu-s3/): its W4A8 projections -- the
# smoothed per-row activation quantizer and the int8 GEMM over 4-bit
# sign-magnitude codes times a per-16 u8 scale, dense and over the sorted
# expert tiles, exact to the int32 sum. bf16 only: the model runs bf16.
add_vpipe_metal_kernel(vidu_w4a8_bf16 SRC quant/vidu_w4a8.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS ${STEEL_GEMM_HDRS} quant/vidu_w4a8.h)
# ...and their matrix-core twins (int8 x int8 into int32: the same sums,
# bit for bit), the W4A8 codes widened in registers. metal4.0 + MPP; bound
# only where the GPU has matrix cores.
add_vpipe_metal_kernel(vidu_w4a8_nax_bf16 SRC quant/vidu_w4a8_nax.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS quant/vidu_w4a8.h)
# ...and its own small ops: the modulated RMSNorm, the gated residual, the
# q / k norm and rotary, the router and the experts' combine.
add_vpipe_metal_kernel(vidu_s3_bf16 SRC ops/vidu_s3.metal
                       DEFINES VPIPE_ELT=bfloat)
# ...and its video VAE (Wan2.2's causal encoder, the LightVAE decoder): the
# implicit-GEMM convolution over f32 channel-last activations, the RMS
# norm, patching, the shortcuts and the mid block's attention. A library of
# its own: only the VAE loads it.
add_vpipe_metal_kernel(vidu_vae SRC ops/vidu_vae.metal
                       DEPENDS ${STEEL_GEMM_HDRS})
# ...and its convolution on the matrix cores (metal4.0 + MPP): bound only
# where the GPU has them.
add_vpipe_metal_kernel(vidu_vae_nax SRC ops/vidu_vae_nax.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
# RTMW's convolutions and head GEMMs on the matrix cores (metal4.0 + MPP):
# a library of its own, loaded only where the GPU has them.
add_vpipe_metal_kernel(rtmw_nax SRC ops/rtmw_nax.metal STD metal4.0
                       FLAGS ${VPIPE_NAX_MIN_OS} -fno-fast-math)
# LoRA training: the backward's elementwise ops, loss and optimizers; the
# GEMM shapes the forward's NT kernels do not cover (TN over the rows,
# NN against a small factor); and the flash attention's backward.
add_vpipe_metal_kernel(train_ops SRC train/train_ops.metal)
add_vpipe_metal_kernel(train_ops_bf16 SRC train/train_ops.metal
                       DEFINES VPIPE_ELT=bfloat)
add_vpipe_metal_kernel(train_gemm SRC train/train_gemm.metal
                       DEPENDS ${STEEL_GEMM_HDRS})
add_vpipe_metal_kernel(train_gemm_bf16 SRC train/train_gemm.metal
                       DEFINES VPIPE_ELT=bfloat
                       DEPENDS ${STEEL_GEMM_HDRS})
# Their matrix-core (M5+) twins for the attention backward's batched GEMMs;
# bound only where the GPU has matrix cores.
add_vpipe_metal_kernel(train_gemm_mma SRC train/train_gemm_mma.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(train_gemm_mma_bf16 SRC train/train_gemm_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
# Matrix-core (M5+) 4-bit quantized GEMM via MetalPerformancePrimitives
# matmul2d. Drop-in for affine_qmm_steel_w4g64; gated at runtime on
# matrix-core capability (older GPUs keep the steel path).
add_vpipe_metal_kernel(affine_qmm_mma
                       SRC quant/affine_qmm_mma.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(affine_qmm_mma_bf16
                       SRC quant/affine_qmm_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
# Matrix-core (M5+) MoE grouped expert GEMMs (NAX): the twins of
# affine_qmm_steel's affine_qmm_grouped_* (same buffers and sorted-tile
# contract), the weight tile staged by the shared QuantizedBlockLoader.
# metal4.0 + MPP; bound only where the GPU has matrix cores.
set(GROUPED_NAX_HDRS
    quant/affine_qmm_loaders.h
    vendored/mlx/backend/metal/kernels/steel/defines.h
    vendored/mlx/backend/metal/kernels/steel/attn/nax.h
    vendored/mlx/backend/metal/kernels/steel/utils/integral_constant.h
    vendored/mlx/backend/metal/kernels/steel/utils/type_traits.h)
add_vpipe_metal_kernel(affine_qmm_grouped_nax
                       SRC quant/affine_qmm_grouped_nax.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
add_vpipe_metal_kernel(affine_qmm_grouped_nax_bf16
                       SRC quant/affine_qmm_grouped_nax.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
# A decode step's row and a verify's few rows of a projection on the
# matrix units (rows padded to one 16-row tile: a row and sixteen the same
# matrix work), affine w4 / w8 or dense: a library of its own, loaded only
# by a model that runs its rows there.
add_vpipe_metal_kernel(qmv_nax_rows SRC quant/qmv_nax_rows.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
add_vpipe_metal_kernel(qmv_nax_rows_bf16 SRC quant/qmv_nax_rows.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
# A Qwen MoE's routed experts from a GGUF's own blocks, a prefill's
# grouped GEMMs on the matrix cores (a library of its own: only a GGUF's
# prefill on an M5 loads it).
add_vpipe_metal_kernel(qwen_moe_native_nax SRC ops/qwen_moe_native_nax.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS} ops/ggml_native.h)
add_vpipe_metal_kernel(qwen_moe_native_nax_bf16
                       SRC ops/qwen_moe_native_nax.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS} ops/ggml_native.h)
# DeepSeek-V4.1's routed experts (affine 2-8 bits, MXFP4) as grouped GEMMs
# on the matrix cores: the twins of deepseek_v41's _grouped kernels.
add_vpipe_metal_kernel(deepseek_v41_nax SRC ops/deepseek_v41_nax.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS} ops/ggml_native.h)
add_vpipe_metal_kernel(deepseek_v41_nax_bf16 SRC ops/deepseek_v41_nax.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS} ops/ggml_native.h)
# Inkling 2's prefill on the matrix cores: the routed experts over a
# GGUF's own blocks as grouped GEMMs, and a piece's attention with the
# relative bias table and sinks (the twins of inkling2's kernels).
add_vpipe_metal_kernel(inkling2_nax SRC ops/inkling2_nax.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS} ops/ggml_native.h)
# MAGI-2-preview's routed experts on the matrix cores: gate / up, swiglu7
# and down fused per 64-row work item (the twin of magi2_moe_expert).
add_vpipe_metal_kernel(magi2_nax_bf16 SRC ops/magi2_nax.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS} ops/magi2_nax_experts.h)
# MAGI-2's (the base model's) output-major experts on the matrix cores,
# a library of their own (the preview never loads it).
add_vpipe_metal_kernel(magi2_nax_om_bf16 SRC ops/magi2_nax_om.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
# ...in INT8 (W8A8 over int8 ConvRot weights) with their converters, a
# library of their own.
add_vpipe_metal_kernel(magi2_nax_om_i8_bf16 SRC ops/magi2_nax_om_i8.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
# ...and its f32 GEMMs (phi, the router's gate) on the matrix cores, a
# library of their own: a pack runs them without the bf16 experts.
add_vpipe_metal_kernel(magi2_g32_nax_bf16 SRC ops/magi2_g32_nax.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
# ...over a model-quantize pack (the packed twins), its own library.
add_vpipe_metal_kernel(magi2_nax_q_bf16 SRC ops/magi2_nax_q.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS} ops/magi2_nax_experts.h)
# ...in INT8 (W8A8: weights a scale a column, activations a scale a row),
# with its activation and weight converters, its own library.
add_vpipe_metal_kernel(magi2_nax_i8_bf16 SRC ops/magi2_nax_i8.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS ${GROUPED_NAX_HDRS})
# 4-bit -> dense weight expansion feeding the matrix-core dense GEMM
# (dequant-once then dense_gemm_mma; faster than fused dequant-in-loop).
add_vpipe_metal_kernel(affine_dequant SRC quant/affine_dequant.metal)
add_vpipe_metal_kernel(affine_dequant_bf16 SRC quant/affine_dequant.metal
                       DEFINES VPIPE_ELT=bfloat)
# Matrix-core (M5+) flash attention, head_dim 256 (Qwen3.5). matmul2d
# QK^T / P*V with threadgroup-resident online softmax. Capability-gated.
add_vpipe_metal_kernel(sdpa_mma SRC attention/sdpa_mma.metal STD metal4.0
                       FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(sdpa_mma_bf16 SRC attention/sdpa_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
# Matrix-core (M5+) batched matmul2d primitives for the Qwen3.5 GDN
# chunkwise prefill path (kkT/qkT/w@S/q@S/P@delta/delta^T@k). Capability-gated.
# The prefill's DeltaNet recurrence in 16-row chunks on the matrix cores
# (MLX's gated_delta_fused_nax, inference half). A library of its own: only
# a prefill on an M5+ loads it. Capability-gated.
add_vpipe_metal_kernel(gdn_chunk_nax SRC gated-delta/gdn_chunk_nax.metal
                       STD metal4.0 FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(gdn_chunk_nax_bf16 SRC gated-delta/gdn_chunk_nax.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(gdn_mma SRC gated-delta/gdn_mma.metal STD metal4.0
                       FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(gdn_mma_bf16 SRC gated-delta/gdn_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
# VDN-H3's per-frame statistics on the matrix cores. bf16 ONLY, and not
# for want of a twin: the operands are the branch's FEATURES, which are
# bf16 exactly when the matrix-core route is on -- an fp32 branch is the
# goldens' path and keeps the ALU kernel. Capability-gated.
add_vpipe_metal_kernel(vdn_mma SRC gated-delta/vdn_mma.metal
                       STD metal4.0 DEFINES VPIPE_ELT=bfloat
                       FLAGS ${VPIPE_NAX_MIN_OS})
add_vpipe_metal_kernel(attn_steel
                       SRC attention/attn_steel.metal
                       DEPENDS vendored/mlx/backend/metal/kernels/steel/defines.h
                               vendored/mlx/backend/metal/kernels/steel/utils.h
                               vendored/mlx/backend/metal/kernels/steel/attn/attn.h
                               vendored/mlx/backend/metal/kernels/steel/attn/loader.h
                               vendored/mlx/backend/metal/kernels/steel/attn/mma.h
                               vendored/mlx/backend/metal/kernels/steel/attn/params.h
                               vendored/mlx/backend/metal/kernels/steel/attn/transforms.h
                               vendored/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h
                               vendored/mlx/backend/metal/kernels/steel/gemm/params.h
                               vendored/mlx/backend/metal/kernels/steel/utils/integral_constant.h
                               vendored/mlx/backend/metal/kernels/steel/utils/type_traits.h)

# Attention through a per-query spatial window over a stack of key planes
# (RelayVSR): attn_steel_paged's register-resident core with K/V gathered
# from the union of a query tile's windows. Both element types, by name.
add_vpipe_metal_kernel(local_window_attn
                       SRC attention/local_window_attn.metal
                       DEPENDS vendored/mlx/backend/metal/kernels/steel/defines.h
                               vendored/mlx/backend/metal/kernels/steel/utils.h
                               vendored/mlx/backend/metal/kernels/steel/attn/attn.h
                               vendored/mlx/backend/metal/kernels/steel/attn/loader.h
                               vendored/mlx/backend/metal/kernels/steel/attn/mma.h
                               vendored/mlx/backend/metal/kernels/steel/attn/params.h
                               vendored/mlx/backend/metal/kernels/steel/attn/transforms.h
                               vendored/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h
                               vendored/mlx/backend/metal/kernels/steel/gemm/params.h
                               vendored/mlx/backend/metal/kernels/steel/utils/integral_constant.h
                               vendored/mlx/backend/metal/kernels/steel/utils/type_traits.h)

# ...the same on the matrix cores (M5+), with SageAttention's int8 QK and
# int8 P*V behind function constants and the int8 prologue beside it.
# metal4.0 for the MPP fragments; #if __HAVE_TENSOR__ guards the kernel.
add_vpipe_metal_kernel(local_window_attn_nax
                       SRC attention/local_window_attn_nax.metal
                       STD metal4.0
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS vendored/mlx/backend/metal/kernels/steel/defines.h
                               vendored/mlx/backend/metal/kernels/steel/attn/nax.h
                               vendored/mlx/backend/metal/kernels/steel/utils/integral_constant.h)

# The steel flash attention's backward (LoRA training): dQ, and dK/dV
# accumulated in f32, in the forward's per-segment band form. Both element
# types are instantiated in the one library, by name.
add_vpipe_metal_kernel(attn_bwd
                       SRC train/attn_bwd.metal
                       DEPENDS vendored/mlx/backend/metal/kernels/steel/defines.h
                               vendored/mlx/backend/metal/kernels/steel/utils.h
                               vendored/mlx/backend/metal/kernels/steel/attn/attn.h
                               vendored/mlx/backend/metal/kernels/steel/attn/loader.h
                               vendored/mlx/backend/metal/kernels/steel/attn/mma.h
                               vendored/mlx/backend/metal/kernels/steel/attn/params.h
                               vendored/mlx/backend/metal/kernels/steel/attn/transforms.h
                               vendored/mlx/backend/metal/kernels/steel/gemm/params.h
                               vendored/mlx/backend/metal/kernels/steel/utils/integral_constant.h
                               vendored/mlx/backend/metal/kernels/steel/utils/type_traits.h)

# MLX's MATRIX-CORE (NAX) steel flash attention (matmul2d). Same vendored
# headers as attn_steel + nax.h / steel_attention_nax.h. metal4.0 for the
# MPP tensor ops; #if __HAVE_TENSOR__ guards the real kernel (M5+).
add_vpipe_metal_kernel(attn_steel_nax
                       SRC attention/attn_steel_nax.metal
                       STD metal4.0
                       FLAGS ${VPIPE_NAX_MIN_OS}
                       DEPENDS vendored/mlx/backend/metal/kernels/steel/defines.h
                               vendored/mlx/backend/metal/kernels/steel/utils.h
                               vendored/mlx/backend/metal/kernels/steel/attn/nax.h
                               vendored/mlx/backend/metal/kernels/steel/attn/attn.h
                               vendored/mlx/backend/metal/kernels/steel/attn/loader.h
                               vendored/mlx/backend/metal/kernels/steel/attn/mma.h
                               vendored/mlx/backend/metal/kernels/steel/attn/params.h
                               vendored/mlx/backend/metal/kernels/steel/attn/transforms.h
                               vendored/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h
                               vendored/mlx/backend/metal/kernels/steel/gemm/params.h
                               vendored/mlx/backend/metal/kernels/steel/utils/integral_constant.h
                               vendored/mlx/backend/metal/kernels/steel/utils/type_traits.h)

# Ported from metal-runtime.cc -- the 5 legacy image/motion kernels.
add_vpipe_metal_kernel(nv12_to_planar_rgb_u8
                       SRC image-processing/nv12_to_planar_rgb_u8.metal)
add_vpipe_metal_kernel(letterbox_planar_u8_to_f32_chw
                       SRC image-processing/letterbox_planar_u8_to_f32_chw.metal)
add_vpipe_metal_kernel(letterbox_planar_u8_to_u8_chw
                       SRC image-processing/letterbox_planar_u8_to_u8_chw.metal)
add_vpipe_metal_kernel(letterbox_planar_u8_to_bgra_u8
                       SRC image-processing/letterbox_planar_u8_to_bgra_u8.metal)
add_vpipe_metal_kernel(letterbox_planar_u8_to_rgb_f16
                       SRC image-processing/letterbox_planar_u8_to_rgb_f16.metal)
add_vpipe_metal_kernel(resample_lanczos_planar_u8
                       SRC image-processing/resample_lanczos_planar_u8.metal)
add_vpipe_metal_kernel(resample_planar_float
                       SRC image-processing/resample_planar_float.metal)
add_vpipe_metal_kernel(motion_signature_u8
                       SRC image-processing/motion_signature_u8.metal)
add_vpipe_metal_kernel(motion_diff_u8
                       SRC image-processing/motion_diff_u8.metal)
add_vpipe_metal_kernel(canny_u8
                       SRC image-processing/canny_u8.metal)
add_vpipe_metal_kernel(codecopsd_estimate
                       SRC image-processing/codecopsd_estimate.metal)

set(VPIPE_SOURCES ${VPIPE_SOURCES} PARENT_SCOPE)
set(VPIPE_HEADERS ${VPIPE_HEADERS} PARENT_SCOPE)
set(VPIPE_MC_KERNEL_OBJS ${VPIPE_MC_KERNEL_OBJS} PARENT_SCOPE)
