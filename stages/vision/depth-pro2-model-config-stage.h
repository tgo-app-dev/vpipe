#ifndef VPIPE_STAGES_VISION_DEPTH_PRO2_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_VISION_DEPTH_PRO2_MODEL_CONFIG_STAGE_H

#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: Depth Pro 2's own parameters for a `depth-estimate`
// stage's model_config iport -- the focal-length estimator, and how a
// video is read (cross-faded clips or a frame at a time over a cache, and
// their sizes). None is needed for a run as published: unwired, the
// depth stage takes the release's defaults.
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class DepthPro2ModelConfigStage final
  : public ModelConfigSourceStage<DepthPro2ModelConfigStage> {
public:
  static constexpr const char* kTypeName = "depth-pro2-model-config";

  DepthPro2ModelConfigStage(const SessionContextIntf* session,
                            std::string               id,
                            std::vector<InEdge>       iports,
                            FlexData                  config);

  const StageSpec& spec() const noexcept override;

  FlexData resolved_config() const;
};

}  // namespace vpipe

#endif
