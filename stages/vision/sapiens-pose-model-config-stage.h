#ifndef VPIPE_STAGES_VISION_SAPIENS_POSE_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_VISION_SAPIENS_POSE_MODEL_CONFIG_STAGE_H

#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: Sapiens pose's own parameters for a `pose-estimate`
// stage's model_config iport -- which checkpoint of a folder holding
// several (its skeleton), the flip test, persons a forward and the box
// padding. None is needed for a run as published.
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class SapiensPoseModelConfigStage final
  : public ModelConfigSourceStage<SapiensPoseModelConfigStage> {
public:
  static constexpr const char* kTypeName = "sapiens-pose-model-config";

  SapiensPoseModelConfigStage(const SessionContextIntf* session,
                              std::string               id,
                              std::vector<InEdge>       iports,
                              FlexData                  config);

  const StageSpec& spec() const noexcept override;

  FlexData resolved_config() const;
};

}  // namespace vpipe

#endif
