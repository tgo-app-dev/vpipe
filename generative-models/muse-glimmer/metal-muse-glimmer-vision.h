#ifndef VPIPE_GENERATIVE_MODELS_MUSE_GLIMMER_METAL_MUSE_GLIMMER_VISION_H
#define VPIPE_GENERATIVE_MODELS_MUSE_GLIMMER_METAL_MUSE_GLIMMER_VISION_H

// MetalMuseGlimmerVisionEncoder -- Muse Glimmer 1.5's picture path on
// metal-compute, from llama.cpp's mmproj (`clip`, projector
// muse-glimmer-1.5; the reference: transformers' MuseGlimmerVisionModel,
// MuseGlimmerVisionAdapter and MuseGlimmerImageProcessor).
//
//   the picture resized to whole 28-px cells nearest its aspect under
//   4096 cells (the processor's smart_resize; torchvision's antialiased
//   bicubic on u8), rescaled, normalised with mean / std 0.5 -> 14-px
//   patches, each projected by the two temporal slabs of the patch
//   embedding summed (a still is its frame twice) + the 32 x 32 position
//   table resampled bilinearly (half-pixel centres, zeros outside, read
//   at the patch's (row, col) -- 1.5's use_ij_pos_encoding; a 1.0
//   projector at the swapped axes) -> LayerNorm -> 50 pre-LayerNorm
//   layers: attention within windows of 32 x 32 patches, or over the
//   whole picture on every fourth layer and the last, axial 2-D RoPE on
//   rotate-half pairs (the first quarter of a head's angles the patch's
//   column + 1, the second its row + 1), an exact-GELU MLP -> LayerNorm
//   -> each 2 x 2 block's patches side by side (channel-major) -> linear,
//   GELU, linear, GELU, linear to the LM -> a weightless RMS norm.
//
// A VIDEO (1.5; Meta's SGLang port, models/muse_glimmer.py): its frames
// resized with Pillow's LANCZOS to whole cells of patch x merge x pool
// (56 px) under 256 of them, consecutive frames PAIRED into the two
// temporal slabs (an odd count repeats its last), each pair its own
// attention segment (its windows and its full layers), and after the
// post LayerNorm each pair's patch grid averaged in 2 x 2 blocks
// (video_compression_ratio 4) before the merge: one LM token a 56 x 56
// cell of a pair.
//
// One LM token a 28 x 28 cell, 1-D positions (the LM's). Weights as the
// mmproj stores them -- the matrices narrowed to f16 once at load from
// BF16 -- through a WeightSet the manager owns; the GEMMs and attention in
// f16 (head dim 96 padded to 128), the residual stream in f32.

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/lm-vision-tower.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe { class SessionContextIntf; }
namespace vpipe::metal_compute { class MetalCompute; }

namespace vpipe::genai {

class GgufFile;
class WeightSet;

class MetalMuseGlimmerVisionEncoder final : public LmVisionTower {
public:
  struct Config {
    int   layers      = 50;
    int   hidden      = 1536;
    int   n_heads     = 16;
    int   ffn         = 8960;
    int   patch       = 14;
    int   merge       = 2;
    int   window      = 32;     // patches a window's side
    int   posemb_grid = 32;
    int   proj_in     = 6144;   // merge^2 x hidden
    int   proj_hidden = 4096;
    int   out_hidden  = 6656;   // the LM's hidden
    float eps         = 1e-5f;
    float out_eps     = 1e-5f;  // the LM's RMS eps (perception norm)
    float rope_theta  = 10000.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stdv[3] = {0.5f, 0.5f, 0.5f};
    // the processor's bound, in LM tokens (cells)
    int max_tokens = 4096;
    // the position table read at the patch's (row, col) (1.5), else at
    // the swapped axes (1.0)
    bool ij_pos = true;
    // a video: the pool's side over a pair's patch grid (sqrt of
    // video_compression_ratio; 1.5: 2, 1.0: 1), the LM tokens a pair at
    // most, the sampling rate and frame count the processor takes
    int   video_pool       = 2;
    int   video_max_tokens = 256;
    int   video_max_frames = 600;
    float video_fps        = 2.0f;

    int head_dim() const { return hidden / n_heads; }
    int cell() const { return patch * merge; }
    int video_cell() const { return patch * merge * video_pool; }
    // a layer over the whole picture (the config's full_attention)
    bool full_layer(int L) const
    {
      return (L + 1) % 4 == 0 || L == layers - 1;
    }

    // The mmproj's clip.vision.* keys and tensor shapes.
    static bool from_gguf(const GgufFile& g, Config* out, std::string* err);
  };

  // `mmproj` the file (its WeightSet `ws`); the encoder KEEPS the set.
  static std::unique_ptr<MetalMuseGlimmerVisionEncoder> load(
      std::shared_ptr<WeightSet> ws, const std::string& mmproj,
      metal_compute::MetalCompute* mc, std::string* err = nullptr);

  // The mmproj beside `model` (a GGUF file or its directory) whose
  // projector is muse-glimmer*; empty when there is none.
  static std::string find_mmproj(const std::string& model);

  // What the tower holds once loaded.
  static std::size_t weight_bytes(const std::string& mmproj);

  // The device memory an encode allocates beside the weights for a
  // picture of at most `tokens` LM tokens (<= 0: the bound).
  static std::size_t encode_scratch_bytes(const Config& c,
                                          std::int64_t tokens);
  // ... and for a video of `tokens` LM tokens in all (its pairs run a
  // chunk of at most kVideoChunkPatches patches at a time; its output
  // holds every token).
  static std::size_t video_scratch_bytes(const Config& c,
                                         std::int64_t tokens);
  static constexpr int kVideoChunkPatches = 16384;

  // The processor's sampling: indices of `total` frames at `fps` (<= 0:
  // the config's) from a clip of `src_fps`, an even count (at least 2,
  // at most max_frames), np.linspace over the clip, truncated.
  static std::vector<int> sample_frames(int total, double src_fps,
                                        double fps = 2.0,
                                        int max_frames = 600);

  // The processor's smart_resize: the size H x W is resized to, whole
  // cells, at most `max_tokens` (> 0, within the bound; else the bound).
  void target_size(int H, int W, std::int64_t max_tokens, int* th,
                   int* tw) const;

  // torchvision's antialiased bicubic resize of planar u8 [3, sh, sw] to
  // [3, dh, dw] (ATen's separable u8 path), as the processor runs it.
  static void resize_u8(const std::uint8_t* src, int sh, int sw,
                        std::uint8_t* dst, int dh, int dw);

  // A video's frame size: whole video cells, at most `max_tokens` (> 0)
  // of them, else the config's video_max_tokens.
  void video_target_size(int H, int W, std::int64_t max_tokens, int* th,
                         int* tw) const;

  // The processor: [3, h, w] f32 normalised at the target size.
  void preprocess(const std::uint8_t* rgb, int H, int W,
                  std::int64_t max_tokens, std::vector<float>* px, int* h,
                  int* w) const;

  // LmVisionTower: one RGB picture, rgb [3, H, W] u8 planar; a
  // `max_pixels` > 0 bounds it at max_pixels / cell^2 tokens.
  Result encode(const std::uint8_t* rgb, int H, int W,
                std::int64_t max_pixels = 0) override;
  int cell_pixels() const noexcept override { return _cfg.cell(); }
  const char* name() const noexcept override { return "metal-muse-glimmer"; }

  // From normalised pixels [3, h, w], h and w multiples of the cell.
  // `vit_out` (tests): the merged rows after the post LayerNorm, [tokens,
  // merge^2 hidden] f32 (the adapter's input); `proj_out`: the output.
  Result encode_normalized(const float* px, int h, int w,
                           std::vector<float>* vit_out = nullptr,
                           std::vector<float>* proj_out = nullptr);

  // A VIDEO: `frames` [T, 3, H, W] u8 planar in time order (the sampled
  // frames), resized and paired as the processor does. The result's
  // tokens are the pairs' in turn, each pair grid_h x grid_w of them;
  // *groups (if given) the pairs.
  Result encode_video(const std::uint8_t* frames, int T, int H, int W,
                      std::int64_t max_tokens = 0, int* groups = nullptr);
  // From normalised frames [T, 3, h, w], T even, h and w multiples of the
  // video cell.
  Result encode_video_normalized(const float* px, int T, int h, int w,
                                 std::vector<float>* vit_out = nullptr,
                                 std::vector<float>* proj_out = nullptr,
                                 int* groups = nullptr);
  // Whether the mmproj carries the second temporal slab (a 1.5 file):
  // a video's pairs need it.
  bool encodes_video() const noexcept { return !_patch_w2.empty(); }

  // The FLOPs every encode so far counted (its GEMMs and attention),
  // credited to the meter as each encode retires.
  std::uint64_t flops_counted() const noexcept { return _flops.load(); }

  const Config& config() const { return _cfg; }
  std::size_t held_bytes() const noexcept { return _held; }
  bool uses_matrix_cores() const noexcept { return _use_mma2; }
  void set_session(const SessionContextIntf* s) { _session = s; }

private:
  MetalMuseGlimmerVisionEncoder() = default;

  // One forward over `T` frames [T, 3, h, w] (a still: T 1; a video: T
  // even, T / 2 pairs).
  Result run_(const float* px, int T, int h, int w, bool video,
              std::vector<float>* vit_out, std::vector<float>* proj_out);
  void grid_size_(int H, int W, std::int64_t cap, int cell, int* th,
                  int* tw) const;
  // A video's pairs a chunk at a time: fill(f0, nf, out) writes frames
  // [f0, f0 + nf) normalised [nf, 3, h, w] into out.
  Result video_chunks_(int T, int h, int w,
                       const std::function<void(int, int, float*)>& fill,
                       std::vector<float>* vit_out,
                       std::vector<float>* proj_out, int* groups);

  struct Layer {
    metal_compute::SharedBuffer ln1_w, ln1_b, ln2_w, ln2_b;
    metal_compute::SharedBuffer qkv_w, q_b, k_b, v_b, o_w, o_b;
    metal_compute::SharedBuffer up_w, up_b, down_w, down_b;
    // the last layer: its down projection's bias at the projection's
    // scale, and the scale back (else empty)
    metal_compute::SharedBuffer down_b_s, lam;
  };

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  const SessionContextIntf* _session = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::size_t _held = 0;

  metal_compute::ComputeLibrary _lib_dense, _lib_mma, _lib_ink, _lib_mg,
      _lib_attn, _lib_attn_nax;
  metal_compute::ComputeFunction _fn_gemm, _fn_mma, _fn_mma_deep, _fn_embed,
      _fn_ln, _fn_heads, _fn_unheads, _fn_residual, _fn_gelu, _fn_shuffle,
      _fn_rms;
  // the attention, by whether a span is whole query / key tiles
  metal_compute::ComputeFunction _fn_attn[2][2];
  bool _use_mma2 = false;
  bool _use_attn_nax = false;
  metal_compute::CommandStream _cs;   // one queue for every encode

  // the two temporal slabs summed (a still), and side by side by rows --
  // a row [slab 0 | slab 1] (a video's pair, features (t, c, y, x))
  metal_compute::SharedBuffer _patch_w, _patch_w2, _pos, _pre_w, _pre_b,
      _post_w, _post_b, _ones;
  std::atomic<std::uint64_t> _flops{0};
  metal_compute::SharedBuffer _mm0, _mm1, _mm2;
  std::vector<Layer> _layers;
};

}  // namespace vpipe::genai

#endif
