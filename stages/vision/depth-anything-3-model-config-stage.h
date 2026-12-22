#ifndef VPIPE_STAGES_VISION_DEPTH_ANYTHING_3_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_VISION_DEPTH_ANYTHING_3_MODEL_CONFIG_STAGE_H

#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: Depth Anything 3's own parameters for a model_config
// iport (generate-gaussians') -- the views' resize, the reference view's
// rule, whether given cameras condition the backbone, and the cloud's
// export (harmonics kept, border trim, depth quantile, every Nth view).
// None is needed for a run as the reference's API makes it.
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class DepthAnything3ModelConfigStage final
  : public ModelConfigSourceStage<DepthAnything3ModelConfigStage> {
public:
  static constexpr const char* kTypeName = "depth-anything-3-model-config";

  DepthAnything3ModelConfigStage(const SessionContextIntf* session,
                                 std::string id, std::vector<InEdge> iports,
                                 FlexData config);

  const StageSpec& spec() const noexcept override;
  FlexData resolved_config() const;
};

}  // namespace vpipe

#endif
