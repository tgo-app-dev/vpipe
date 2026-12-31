#ifndef VPIPE_STAGES_VISION_FACE_STITCH_H
#define VPIPE_STAGES_VISION_FACE_STITCH_H

// FACE STITCH: a refined crop put back into its frame through the plan
// face-track made (face-track.h) -- ComfyUI-H3-FaceRefine's H3 Face
// Stitch Back (Carasibana, MIT, 1.1.3), restated.
//
// THE PASTE MASK, in canvas pixels: the face's rect (or its ellipse)
// grown by `dilation`, then Impact Pack's Gaussian blur (a 2 f + 1 tap
// kernel, sigma k / 6, edges replicated) -- f the feather given in SOURCE
// pixels times the frame's magnification (canvas height / crop height),
// rounded, within 1 .. canvas / 3; or the whole crop with a cosine ramp
// of f at its edges (`kFullCrop`). The reference takes one magnification
// for a chunk of up to 32 frames (its middle frame's, the chunk set by
// the frame's size); this takes each frame's own, which is what its
// comment says the feather is for.
//
// THE WARP BACK: the crop and its mask sampled into the frame by the
// inverse of the crop's affine (bilinear, zeros outside -- torch's
// grid_sample), so nothing outside the crop moves.
//
// THE COLOUR MATCH: the refined patch's mean and deviation, per channel,
// matched to the frame's under the mask (each weighted by it), mixed by
// `colour_match`. THE BLEND: frame (1 - m w) + patch m w, w = `blend` x
// the frame's weight -- face-track's fade (`kFadeOut`), 1 or 0 by whether
// the face was seen (`kSkip`), or 1 (`kCompositeAnyway`).

#include "stages/vision/face-track.h"

#include <cstdint>
#include <vector>

namespace vpipe {
namespace face {

enum class Region { kFaceRect, kFaceEllipse, kFullCrop };
enum class Undetected { kFadeOut, kSkip, kCompositeAnyway };

struct StitchParams {
  Region region = Region::kFaceRect;
  int    dilation = 16;      // canvas pixels
  int    feather = 6;        // source pixels
  bool   feather_on_canvas = false;  // the reference's old behaviour
  double colour_match = 1.0;
  double blend = 1.0;
  Undetected undetected = Undetected::kFadeOut;
};

// The feather in canvas pixels for kept frame `k`.
int canvas_feather(const Plan& plan, int k, const StitchParams& p);

// Kept frame `k`'s paste mask, [canvas_h, canvas_w], 0..1.
std::vector<float> paste_mask(const Plan& plan, int k,
                              const StitchParams& p);

// Its opacity: blend x the frame's weight as `undetected` reads it.
double frame_weight(const Plan& plan, int k, const StitchParams& p);

// Kept frame `k` composited: `base` its source frame, planar [3, H, W]
// floats 0..1, updated in place; `patch` the refined crop, planar
// [3, canvas_h, canvas_w] floats 0..1.
// ---- a paste mask GIVEN (SAM 3's face mask on the input crops) ----
// The reference's H3FaceMaskSAM after SAM, then H3FaceStitch's `masks`
// path. prepare_mask: crop k's mask [canvas_h, canvas_w] in [0, 1]
// binarized at 0.5 in place; an empty one becomes the face rect (the
// reference's int() truncation), so no frame is left unpasted. True when
// the mask was the model's own.
bool prepare_mask(const Plan& plan, int k, float* m);
// The frames a prepared mask is averaged over (replicate at the clip's
// ends): the odd `smooth` clipped to the crops, 0 for none.
int mask_smooth_window(int crops, int smooth);
// A given mask (already prepared and smoothed) as the paste mask: grown by
// `dilation` (a square max over 2 d + 1), blurred by the feather, clamped.
std::vector<float> given_paste_mask(const Plan& plan, int k,
                                    const StitchParams& p,
                                    const float* given);

// Crop k's refined patch [3, ch, cw] (0..1 floats) pasted into its frame
// [3, H, W] in place, through `given` when not null (a mask from
// given_paste_mask's input), else the region's.
void composite(const Plan& plan, int k, const StitchParams& p,
               const float* patch, float* base,
               const float* given = nullptr);

}  // namespace face
}  // namespace vpipe

#endif
