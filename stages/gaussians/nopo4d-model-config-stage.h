#ifndef VPIPE_STAGES_GAUSSIANS_NOPO4D_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_GAUSSIANS_NOPO4D_MODEL_CONFIG_STAGE_H

#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: NoPo4D's own parameters for generate-gaussians'
// model_config iport -- how many cameras the views are (camera-major),
// their times, the views' resize, the voxel fusion and the SH kept.
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class NoPo4DModelConfigStage final
  : public ModelConfigSourceStage<NoPo4DModelConfigStage> {
public:
  static constexpr const char* kTypeName = "nopo4d-model-config";

  NoPo4DModelConfigStage(const SessionContextIntf* session, std::string id,
                         std::vector<InEdge> iports, FlexData config);

  const StageSpec& spec() const noexcept override;
  FlexData resolved_config() const;
};

}  // namespace vpipe

#endif
