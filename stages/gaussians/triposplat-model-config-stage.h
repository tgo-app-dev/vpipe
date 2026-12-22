#ifndef VPIPE_STAGES_GAUSSIANS_TRIPOSPLAT_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_GAUSSIANS_TRIPOSPLAT_MODEL_CONFIG_STAGE_H

#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: TripoSplat's own parameters for a `generate-gaussians`
// stage's model_config iport -- the sampler's steps, guidance and shift,
// the Gaussians' count, the alpha's erosion, and the image encoder or VAE
// kept elsewhere. None is needed for a run as published.
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class TripoSplatModelConfigStage final
  : public ModelConfigSourceStage<TripoSplatModelConfigStage> {
public:
  static constexpr const char* kTypeName = "triposplat-model-config";

  TripoSplatModelConfigStage(const SessionContextIntf* session,
                             std::string id, std::vector<InEdge> iports,
                             FlexData config);

  const StageSpec& spec() const noexcept override;
  FlexData resolved_config() const;
};

}  // namespace vpipe

#endif
