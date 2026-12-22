#ifndef VPIPE_STAGES_VISION_POSE_ESTIMATE_STAGE_H
#define VPIPE_STAGES_VISION_POSE_ESTIMATE_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/pose-family.h"
#include "stages/vision/pose-render.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// HUMAN POSE: a picture and the persons in it (their boxes) in, each
// person's keypoints out, on the GPU. The stage is the TASK's; the model
// is a family's (stages/vision/pose-family.h), chosen by `hf_dir` and
// configured by that family's model-config source on the model_config
// iport, as depth-estimate, generate-image and generate-video take theirs.
// What every pose model shares is here: the checkpoint, the persons'
// boxes, the int8 / SageAttention tiers, the outputs.
//
// FAMILIES. Sapiens pose (facebook/sapiens-pose-{0.3b,0.6b,1b} and the
// 2B, Goliath's 308 keypoints or COCO-WholeBody's 133 / COCO's 17;
// generative-models/sapiens/; `sapiens-pose-model-config`): TOP-DOWN, a
// ViT over each person's 1024 x 768 crop, heatmaps decoded by DARK-UDP.
// The design leaves room for DWPose / RTMW (top-down, another decoder),
// RTMW-3D (3-D keypoints) and SAM 3D Body (a mesh): a Person carries what
// every family shares and its own in `extra`, written through.
//
//   iport0  image     planar RGB [3, H, W] (RGBA [4, H, W]: its colour
//                     planes), u8, or f16 / f32 in [0, 1]
//   iport1  boxes     OPTIONAL, yolo-detection's (or byte-track's) record
//                     a picture, {frame_width, frame_height, detections:
//                     [{class_id, class_name, score, x1, y1, x2, y2,
//                     track_id?}]}: its PERSONS (class_name "person", else
//                     class_id `person_class`) of score >= min_box_score;
//                     a box's other keys (person-reid's person_id, ...)
//                     ride on to its person. Unwired: the whole picture is
//                     one person (mmpose's rule without a detector)
//   iport2  model_config  OPTIONAL, the family's model-config source.
//                     Load-time, as depth-estimate's
//   oport0  poses     FlexData {frame_width, frame_height, skeleton,
//                     keypoint_count, persons: [{x1, y1, x2, y2,
//                     box_score, track_id?, score, keypoints: [x, y, s,
//                     ...]}], sideband}: keypoints in the picture's
//                     pixels, `score` their mean
//   oport1  overlay   u8 [3, H, W]: the picture with each person's
//                     skeleton (links and keypoints of score >=
//                     min_keypoint_score in the skeleton's colours)
class PoseEstimateStage final : public TypedStage<PoseEstimateStage> {
public:
  static constexpr const char* kTypeName = "pose-estimate";

  PoseEstimateStage(const SessionContextIntf* session, std::string id,
                    std::vector<InEdge> iports, FlexData config);
  ~PoseEstimateStage() override;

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
  const FlexData& model_config() const noexcept { return _model_cfg; }
  // What a picture of h x w holds beside the weights (the family's run
  // and the stage's own picture, overlay and record).
  std::uint64_t run_bytes(int h, int w) const;

private:
  std::string path_() const;
  std::string scratch_label_() const;
  bool plan_(pose::Plan* out, std::string* err) const;
  pose::Accel accel_() const;
  bool load_();
  void release_();
  void revise_scratch_(int h, int w);
  bool fits_(int h, int w, std::string* why);
  void take_model_config_(const FlexData& beat);
  Job drain_model_config_(RuntimeContext& ctx);
  // The persons of a boxes record, scaled to a w x h picture.
  std::vector<pose::Person> persons_(const FlexData& rec, int w,
                                     int h) const;

  std::string _hf_dir;
  double _min_box_score = 0.3;
  int _person_class = 0;
  int _max_persons = 0;
  double _min_kpt_score = 0.3;
  int _radius = 0, _thickness = 0;   // 0: by the picture's size
  bool _draw_boxes = true;
  pose::Style _overlay_style = pose::Style::kSkeleton;
  int _i8_tier = -1;
  bool _sage_attn = false, _sage_pv8 = false, _autotune = true;

  FlexData _model_cfg, _model_cfg_launch;
  bool _cfg_constant = false, _cfg_taken = false, _cfg_warned = false;
  std::string _p_err, _p_note;

  const pose::Family* _family = nullptr;
  std::unique_ptr<pose::Runner> _runner;
  std::vector<std::string> _held;   // the checkpoints the claims name
  int _loads = 0;
  std::uint64_t _emitted = 0;
  // The run's model time, persons posed and the runner's FLOPs at its
  // start (the end-of-stream meter line).
  double _run_s = 0.0;
  std::uint64_t _run_persons = 0, _run_flops0 = 0;
  void report_run_();
  std::uint64_t _scratch_stated = 0;
  int _stated_h = 0, _stated_w = 0;
  bool _warned_shape = false, _warned_boxes = false;
};

}  // namespace vpipe

#endif
