#ifndef VPIPE_STAGES_VISION_DEPTH_ESTIMATE_STAGE_H
#define VPIPE_STAGES_VISION_DEPTH_ESTIMATE_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "generative-models/depth-pro-2/depth-pro2-stream.h"
#include "generative-models/depth-pro-2/metal-depth-pro2.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// METRIC DEPTH: a picture in, its depth in metres out -- every pixel's
// distance along the optical axis -- at the picture's own size, on the
// GPU. The stage is the TASK's; the model is a family's, chosen by
// `hf_dir` and configured by that family's model-config source on the
// model_config iport (stages/model-config-source.h), as generate-image
// and generate-video take theirs. What every depth model shares is here:
// the checkpoint, the focal length (given, from EXIF), picture or video,
// the int8 / SageAttention tiers, the outputs. What one model does its own
// way -- Depth Pro 2's focal-length estimator, its buffered or cached
// video stream -- is its model config's.
//
// FAMILIES. Depth Pro 2 (apple/DepthPro2-{S,B,L,H}, with the focal-length
// estimator apple/DepthPro2-focal; generative-models/depth-pro-2/;
// `depth-pro2-model-config`): a DINOv3 ViT over a 1/32 grid (cross-frame
// blocks attend a clip's frames together), its four taps reassembled and
// fused back to full size. It predicts inverse depth normalized by the
// focal length; metres need the focal length in pixels: `f_px` when
// given, else the picture's EXIF 35mm-equivalent focal length (metadata
// iport), else its focal estimator's (a second, small ViT reading the
// field of view). A model of another family is refused by name until a
// family is added here.
//
// `mode`: "picture" (default) predicts each beat on its own, with its own
// focal length -- unrelated photos. "video" reads the beats as ONE VIDEO,
// as the family reads one: Depth Pro 2 in buffered clips of `window`
// frames overlapping by `overlap`, the overlaps cross-faded (a frame waits
// for the clip that ends after it), or unbuffered, each frame as it
// arrives attending the `window - 1` before it through rings; one focal
// length for the video, the lower median of the estimator's over the
// first `window` frames. A frame of another size starts a new video.
//
//   iport0  image     planar RGB [3, H, W] (RGBA [4, H, W]: its colour
//                     planes, as the reference's convert("RGB")), u8, or
//                     f16 / f32 in [0, 1] -- load-image's, video-to-rgb's
//   iport1  metadata  OPTIONAL, load-image's metadata (one a picture): an
//                     EXIF FocalLengthIn35mmFilm gives the focal length
//   iport2  model_config  OPTIONAL, the family's model-config source.
//                     Load-time: the first beat configures the model (a
//                     constant source's before the launch's plan); a later
//                     beat that differs is reported and not applied
//   oport0  depth     f32 [1, H, W] in metres (infinity where the model
//                     sees none: sky), the input's sideband carried, plus
//                     focal_length_px and depth_units ("m", or
//                     "relative" with no focal length: 1 / inverse depth)
//   oport1  inverse_depth  f32 [1, H, W] in 1/m (0 at infinity)
//   oport2  color     u8 [3, H, W], inverse depth through the Turbo colour
//                     map, from 0 (far) to 1.2x the largest of the picture
//                     (of a video's first frame, for every frame)
//
// Memory: the depth model (Depth Pro 2: S 49 MB .. H 3.3 GB held) and the
// estimator (50 MB), loaded at launch (at the first beat when the model
// config is not a constant) and given back at the end of the stream;
// their working sets (a 1920 x 1080 picture on S: ~0.6 GB, a 16-frame clip
// 16x) and the frames a clip holds. Booked at launch for 1920 x 1080 at
// the mode's clip, revised to the first picture's size.
class DepthEstimateStage final : public TypedStage<DepthEstimateStage> {
public:
  static constexpr const char* kTypeName = "depth-estimate";

  DepthEstimateStage(const SessionContextIntf* session, std::string id,
                 std::vector<InEdge> iports, FlexData config);
  ~DepthEstimateStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;
  void apply_constant(unsigned iport, const FlexData& beat) override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  const StageSpec& spec() const noexcept override;

  // Test-only.
  int loads() const noexcept { return _loads; }
  std::uint64_t emitted() const noexcept { return _emitted; }
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  bool has_focal_model() const noexcept;
  // The model's parameters as applied (its model config's, else the
  // release's defaults).
  const genai::DepthPro2Params& depth_pro2_params() const noexcept
  {
    return _p;
  }
  // What a run of frames of h x w holds beside the weights (both models'
  // working sets and the host's frames, predictions and output beats).
  std::uint64_t run_bytes(int h, int w) const;

private:
  struct Model;
  struct Dirs {
    std::string depth, focal;   // focal empty: none
  };

  bool dirs_(Dirs* out, std::string* err) const;
  std::string scratch_label_() const;
  bool load_();
  void release_();
  void revise_scratch_(int h, int w);
  // Whether a picture of h x w can be predicted beside what the GPU
  // holds now; reports and says why when not.
  bool fits_(int h, int w, std::string* why);
  // Flush the video in flight and write what it returns.
  Job finish_stream_(RuntimeContext& ctx);
  Job emit_(RuntimeContext& ctx, std::vector<float> inv, float f_px,
            std::uint64_t tag);
  int clip_frames_() const;
  bool video_() const { return _mode == "video"; }
  bool buffered_() const { return video_() && _p.buffered; }
  bool cached_() const { return video_() && !_p.buffered; }
  // A model-config beat onto _p: the family checked, its keys parsed.
  void take_model_config_(const FlexData& beat);
  // The model-config beats after the first: reported where they differ.
  Job drain_model_config_(RuntimeContext& ctx);
  bool matrix_cores_() const;
  // The int8 / Sage keys onto a model's config, as this GPU takes them.
  void accel_(genai::MetalDepthPro2::Config* c) const;
  // The tier the weights are HELD at (the claims'): effective_i8_tier's.
  int held_tier_() const
  {
    genai::MetalDepthPro2::Config c;
    accel_(&c);
    return c.i8_tier;
  }

  std::string _hf_dir;
  float _f_px = 0.0f;
  std::string _mode = "picture";      // picture | video
  bool _use_exif = true;
  // The model config: the beat applied, the launch's constant (restored
  // at reset: constants arrive before it), whether the runtime has read
  // its first beat, its parse and what it could not apply.
  FlexData _model_cfg, _model_cfg_launch;
  bool _cfg_constant = false, _cfg_taken = false, _cfg_warned = false;
  genai::DepthPro2Params _p;
  std::string _p_err, _p_note;
  int _i8_tier = -1;          // asked: -1 off, 0..3 the tier
  bool _sage_attn = false;
  bool _sage_pv8 = false;
  bool _autotune = true;

  std::unique_ptr<Model> _m;
  std::map<std::uint64_t, FlexData> _sidebands;   // a video's, by tag
  std::uint64_t _next_tag = 0;
  float _scale = 0.0f;    // the colour map's top, a video's first frame's
  int _loads = 0;
  std::uint64_t _emitted = 0;
  std::uint64_t _scratch_stated = 0;
  int _stated_h = 0, _stated_w = 0;
  bool _warned_shape = false;
};

}  // namespace vpipe

#endif
