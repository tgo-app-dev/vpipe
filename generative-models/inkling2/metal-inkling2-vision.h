#ifndef VPIPE_GENERATIVE_MODELS_INKLING2_METAL_INKLING2_VISION_H
#define VPIPE_GENERATIVE_MODELS_INKLING2_METAL_INKLING2_VISION_H

// MetalInkling2VisionEncoder -- Inkling 2's image path on metal-compute,
// from llama.cpp's mmproj (`clip`, projector `inkling2v`; the reference:
// transformers' Inkling2VisionModel + Inkling2ImageProcessor).
//
//   the picture as it is (no resize: the processor pads it to whole 40-px
//   cells with -1 on the 0-255 scale, then rescales and normalises with
//   mean / std 0.5) -> 20-px patches in MERGE order (a cell's 2 x 2
//   patches adjacent rows) -> the patch projection + the 32 x 32 position
//   table resampled bilinearly (half-pixel centres, border) -> a class
//   token in front -> LayerNorm -> 23 layers of pre-norm attention
//   (bidirectional, axial 2-D RoPE on interleaved pairs: the first half
//   of a head's pairs turn with the patch's column, the second with its
//   row, positions counted from 1, the class token at 0) and a GELU MLP,
//   each residual scaled per channel -> the class token dropped, each
//   cell's four patches side by side -> linear, GELU, linear to the LM.
//
// One LM token a 40 x 40 cell, 1-D positions (the LM has no RoPE). A
// picture past `max_pixels` is scaled down first, as llama.cpp bounds
// it (the reference does not; this keeps a huge picture's tokens and
// memory finite). Weights as the mmproj stores them -- F16 / F32, or
// BF16 / F32 narrowed to F16 once at load (the BF16 twin) -- through a
// WeightSet the manager owns; the GEMMs and attention in f16, the
// residual stream in f32.

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/lm-vision-tower.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe { class SessionContextIntf; }
namespace vpipe::metal_compute { class MetalCompute; }

namespace vpipe::genai {

class GgufFile;
class WeightSet;

class MetalInkling2VisionEncoder final : public LmVisionTower {
public:
  struct Config {
    int   layers      = 23;
    int   hidden      = 1024;
    int   n_heads     = 16;
    int   ffn         = 4096;
    int   patch       = 20;
    int   merge       = 2;
    int   posemb_grid = 32;
    int   proj_hidden = 4096;
    int   out_hidden  = 2304;   // the LM's hidden
    float eps         = 1e-5f;
    float rope_theta  = 10000.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stdv[3] = {0.5f, 0.5f, 0.5f};
    // The picture's bound (llama.cpp's 4096 tokens).
    std::int64_t max_pixels = 4096LL * 1600;
    int head_dim() const { return hidden / n_heads; }
    int cell() const { return patch * merge; }
    // The mmproj's clip.vision.* keys and tensor shapes.
    static bool from_gguf(const GgufFile& g, Config* out, std::string* err);
  };

  // `mmproj` the file (its WeightSet `ws`); the encoder KEEPS the set.
  static std::unique_ptr<MetalInkling2VisionEncoder> load(
      std::shared_ptr<WeightSet> ws, const std::string& mmproj,
      metal_compute::MetalCompute* mc, std::string* err = nullptr);

  // The mmproj beside `model` (a GGUF file or its directory) whose
  // projector is inkling2v; empty when there is none.
  static std::string find_mmproj(const std::string& model);
  // What the tower holds once loaded.
  static std::size_t weight_bytes(const std::string& mmproj);
  // The device memory an encode allocates beside the weights for a
  // picture of at most `pixels` pixels (<= 0: the bound).
  static std::size_t encode_scratch_bytes(const Config& c,
                                          std::int64_t pixels);

  // The size the picture is encoded at before its padding: H x W, or
  // within `max_pixels` (> 0; else the bound) scaled down to whole
  // cells as llama.cpp's calc_size_preserved_ratio does.
  void target_size(int H, int W, std::int64_t max_pixels, int* th,
                   int* tw) const;
  // The processor: [3, h, w] f32 normalised, h and w multiples of the
  // cell (the picture at the top left, -1 on the 0-255 scale padding
  // it).
  void preprocess(const std::uint8_t* rgb, int H, int W,
                  std::int64_t max_pixels, std::vector<float>* px, int* h,
                  int* w) const;

  // LmVisionTower: one RGB picture, rgb [3, H, W] u8 planar.
  Result encode(const std::uint8_t* rgb, int H, int W,
                std::int64_t max_pixels = 0) override;
  int cell_pixels() const noexcept override { return _cfg.cell(); }
  const char* name() const noexcept override { return "metal-inkling2"; }

  // From normalised pixels [3, h, w], h and w multiples of the cell.
  // `vit_out` (tests): the last layer's output [1 + patches, hidden] f32
  // (class token first, patches in merge order); `proj_out`: the
  // projector's [tokens, out_hidden].
  Result encode_normalized(const float* px, int h, int w,
                           std::vector<float>* vit_out = nullptr,
                           std::vector<float>* proj_out = nullptr);

  const Config& config() const { return _cfg; }
  std::size_t held_bytes() const noexcept { return _held; }
  bool uses_matrix_cores() const noexcept { return _use_mma2; }
  void set_session(const SessionContextIntf* s) { _session = s; }

private:
  MetalInkling2VisionEncoder() = default;

  struct Layer {
    metal_compute::SharedBuffer ln1_w, ln1_b, ln2_w, ln2_b, ls1, ls2;
    metal_compute::SharedBuffer qkv_w, q_b, k_b, v_b, o_w, o_b;
    metal_compute::SharedBuffer up_w, up_b, down_w, down_b;
  };

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  const SessionContextIntf* _session = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::size_t _held = 0;
  metal_compute::ComputeLibrary _lib_dense, _lib_mma, _lib_elt, _lib_ink,
      _lib_attn, _lib_attn_nax;
  metal_compute::ComputeFunction _fn_gemm, _fn_mma, _fn_mma_deep, _fn_embed,
      _fn_ln, _fn_heads, _fn_tokens, _fn_residual, _fn_gelu, _fn_to_elt;
  bool _use_mma2 = false;
  bool _use_attn_nax = false;
  metal_compute::CommandStream _cs;   // one queue for every encode
  metal_compute::SharedBuffer _attn_params;
  metal_compute::SharedBuffer _patch_w, _pos, _cls, _cls_pos, _pre_w, _pre_b;
  metal_compute::SharedBuffer _mm1, _mm2;
  std::vector<Layer> _layers;
};

}  // namespace vpipe::genai

#endif
