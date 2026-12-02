#ifndef VPIPE_GENERATIVE_MODELS_LM_VISION_TOWER_H
#define VPIPE_GENERATIVE_MODELS_LM_VISION_TOWER_H

// LmVisionTower -- a language model's picture encoder as a stage sees it:
// RGB in, the LM's rows out, one row an image placeholder. The towers
// written before it (Qwen-VL, Gemma-4, Pixtral, LFM3) each have a branch
// of their own in the stages; a tower that implements this needs none --
// text-chat, visual-qa and realtime-vqa take it through
// LoadedLanguageModel::vision_tower(). Host-only (not installed).

#include "apple-silicon/metal-compute/shared-buffer.h"

#include <cstdint>

namespace vpipe::genai {

class LmVisionTower {
public:
  struct Result {
    // F16 [n_tokens * out_hidden] row-major (UMA); empty on failure.
    metal_compute::SharedBuffer embeddings;
    int n_tokens   = 0;
    int out_hidden = 0;
    int grid_h     = 0;   // the tokens' grid (informational: 1-D LMs)
    int grid_w     = 0;
  };

  virtual ~LmVisionTower() = default;

  // One picture, rgb [3, H, W] u8 planar. `max_pixels` > 0 bounds it (a
  // live frame's budget); 0 is the tower's own bound.
  virtual Result encode(const std::uint8_t* rgb, int H, int W,
                        std::int64_t max_pixels = 0) = 0;
  // The side of the square of pixels one token covers.
  virtual int cell_pixels() const noexcept = 0;
  // For log lines ("metal-inkling2").
  virtual const char* name() const noexcept = 0;
};

}  // namespace vpipe::genai

#endif
