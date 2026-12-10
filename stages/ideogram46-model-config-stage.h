#ifndef VPIPE_STAGES_IDEOGRAM46_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_IDEOGRAM46_MODEL_CONFIG_STAGE_H

#include "stages/latent-preview.h"
#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: the Ideogram 4.6 parameters of a `generate-image`
// request.
//
// The sampler (the step count and the logit-normal schedule's mu, std
// and alpha -- the published V4_6_TURBO_12 preset unless said), the
// guidance (1, CFG-free, unless said: the model was not trained for it;
// diffusers' port offers it for adapters that were), runtime LoRA slots
// and the live preview. None is needed for a run as published.
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class Ideogram46ModelConfigStage final
  : public ModelConfigSourceStage<Ideogram46ModelConfigStage> {
public:
  static constexpr const char* kTypeName = "ideogram46-model-config";

  Ideogram46ModelConfigStage(const SessionContextIntf* session,
                        std::string               id,
                        std::vector<InEdge>       iports,
                        FlexData                  config);

  const StageSpec& spec() const noexcept override;

  FlexData resolved_config() const;

private:
  LatentPreviewSpec _preview;
};

}  // namespace vpipe

#endif
