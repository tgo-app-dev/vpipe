#ifndef VPIPE_STAGES_VISION_DEPTH_ESTIMATE_STAGE_H
#define VPIPE_STAGES_VISION_DEPTH_ESTIMATE_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "generative-models/depth-pro-2/depth-pro2-stream.h"
#include "stages/vision/depth-family.h"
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
// FAMILIES (stages/vision/depth-family.h; the checkpoint tells which):
//
// Depth Pro 2 (apple/DepthPro2-{S,B,L,H}, with the focal-length
// estimator apple/DepthPro2-focal; `depth-pro2-model-config`): a DINOv3
// ViT over a 1/32 grid (cross-frame blocks attend a clip's frames
// together). It predicts inverse depth normalized by the focal length;
// metres need the focal length in pixels: `f_px` when given, else the
// picture's EXIF 35mm-equivalent focal length (metadata iport), else its
// focal estimator's.
//
// Depth Anything 3 (depth-anything/DA3-{SMALL,BASE,LARGE,GIANT}[-1.1];
// `depth-anything-3-model-config`): the any-view model, a picture as one
// view, a video as clips of `window` views that attend each other. Its
// depth is in its own scale ("relative"), each clip scaled to the one
// before on their overlap; it also gives each pixel's confidence (oport3)
// and the camera it estimated (intrinsics on the sideband, the whole
// camera on oport4).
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
//   oport3  confidence  f32 [1, H, W], where the family gives one (Depth
//                     Anything 3), higher surer
//   oport4  cameras   vpipe.cameras/1, one view a frame, where the family
//                     estimates the camera (Depth Anything 3): K in the
//                     picture's pixels, world-to-camera in OpenCV's axes;
//                     a video's world its first frame's camera, its clips
//                     joined through their overlap, translations in the
//                     depth's units (overlap 0, or after a clip without
//                     cameras: the clip starts again); a joined clip's
//                     frames say how on the sideband (camera_join)
//
// Memory: the family's checkpoints (Depth Pro 2: S 49 MB .. H 3.3 GB held,
// its estimator 50 MB; Depth Anything 3: Small 71 MB .. Giant 2.6 GB),
// loaded at launch (at the first beat when the model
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
  // Depth Pro 2's parameters as applied (its model config's where one of
  // that family was given, else the release's defaults).
  const genai::DepthPro2Params& depth_pro2_params() const noexcept
  {
    return _p2;
  }
  // The model config applied (null: none, the family's defaults).
  const FlexData& model_config() const noexcept { return _model_cfg; }
  // What a run of frames of h x w holds beside the weights (the family's
  // working set and frames, and the output beats).
  std::uint64_t run_bytes(int h, int w) const;

private:
  struct Model;

  // The checkpoint's folder and family (null: none this stage runs).
  bool resolve_(std::string* path, const depth::Family** fam,
                std::string* err) const;
  bool plan_(depth::Plan* out, std::string* err) const;
  depth::Accel accel_() const;
  depth::Use use_() const;
  std::string scratch_label_() const;
  bool load_();
  void release_();
  void revise_scratch_(int h, int w);
  // Whether a picture of h x w can be predicted beside what the GPU
  // holds now; reports and says why when not.
  bool fits_(int h, int w, std::string* why);
  // Flush the video in flight and write what it returns.
  Job finish_stream_(RuntimeContext& ctx);
  Job emit_(RuntimeContext& ctx, depth::Prediction p);
  bool video_() const { return _mode == "video"; }
  // A model-config beat: kept where it is a family's this stage runs (and
  // the model's, once its family is known), checked by that family.
  void take_model_config_(const FlexData& beat);
  // The model-config beats after the first: reported where they differ.
  Job drain_model_config_(RuntimeContext& ctx);
  bool matrix_cores_() const;

  std::string _hf_dir;
  float _f_px = 0.0f;
  std::string _mode = "picture";      // picture | video
  bool _use_exif = true;
  // The model config: the beat applied, the launch's constant (restored
  // at reset: constants arrive before it), whether the runtime has read
  // its first beat, its check and what it could not apply.
  FlexData _model_cfg, _model_cfg_launch;
  bool _cfg_constant = false, _cfg_taken = false, _cfg_warned = false;
  genai::DepthPro2Params _p2;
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
