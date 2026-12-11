#ifndef VPIPE_STAGES_VISION_RTMW_POSE_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_VISION_RTMW_POSE_MODEL_CONFIG_STAGE_H

#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: RTMW's own parameters for a `pose-estimate` stage's
// model_config iport -- the flip test, persons a forward and the box
// padding. None is needed for a run as published.
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class RtmwPoseModelConfigStage final
  : public ModelConfigSourceStage<RtmwPoseModelConfigStage> {
public:
  static constexpr const char* kTypeName = "rtmw-pose-model-config";

  RtmwPoseModelConfigStage(const SessionContextIntf* session,
                              std::string               id,
                              std::vector<InEdge>       iports,
                              FlexData                  config);

  const StageSpec& spec() const noexcept override;

  FlexData resolved_config() const;
};

}  // namespace vpipe

#endif
