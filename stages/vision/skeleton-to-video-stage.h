#ifndef VPIPE_STAGES_VISION_SKELETON_TO_VIDEO_STAGE_H
#define VPIPE_STAGES_VISION_SKELETON_TO_VIDEO_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/pose-render.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {

// SKELETON FRAMES: a pose record in (pose-estimate's, vpipe.pose/1), a
// picture out with each person's skeleton drawn -- on a plain background,
// or on a picture wired to iport1 -- one picture a record, so a stream of
// records is a video (rgb-to-video / avf-save-video take it; the record's
// sideband, fps included, rides on every frame).
//
// `style`: "openpose" (default) draws as DWPose draws, the conditioning
// ControlNet-style pose models were trained on (VideoX-Fun's Wan /
// MiniMax-H3 Fun ControlNets, ControlNet's DWPose annotator): the record
// converted to DWPose's 134-keypoint layout by keypoint NAME
// (pose-record.h), whatever model wrote it -- Sapiens' 308 Goliath points
// give all of it but the face's contour (Goliath has none); its 17 COCO
// points the body. Byte-identical to DWPose's own drawing on the same
// integer coordinates (OpenCV's primitives restated, pose-render.h).
// "skeleton" draws the model's own skeleton in its own colours.
//
//   iport0  poses   a pose record a beat
//   iport1  image   OPTIONAL, a picture a beat ([3, H, W], u8 / f16 /
//                   f32) to draw on, paired with the records in order
//   oport0  frames  u8 [3, H, W]
class SkeletonToVideoStage final : public TypedStage<SkeletonToVideoStage>
{
public:
  static constexpr const char* kTypeName = "skeleton-to-video";

  SkeletonToVideoStage(const SessionContextIntf* session, std::string id,
                       std::vector<InEdge> iports, FlexData config);
  ~SkeletonToVideoStage() override = default;

  Job process(RuntimeContext& ctx) override;
  const StageSpec& spec() const noexcept override;

private:
  pose::RenderOptions _opt;
  int _width = 0, _height = 0;      // 0: the record's frame size
  std::uint8_t _bg[3] = {0, 0, 0};
  bool _warned_record = false, _warned_size = false;
  bool _warned_image = false;
};

}  // namespace vpipe

#endif
