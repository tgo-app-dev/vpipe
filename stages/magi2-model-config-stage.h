#ifndef VPIPE_STAGES_MAGI2_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_MAGI2_MODEL_CONFIG_STAGE_H

#include "stages/latent-preview.h"
#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// MAGI-2's sampling knobs (see generative-models/magi2/), for either
// model by `model`: MAGI-2-preview's (family magi2: the step count, the
// flow shift, the two guidance scales, the refine) or the base model's
// (family magi2-base: the step count and the two shifts); and either's
// live preview -- its tiny autoencoder and knobs.
class Magi2ModelConfigStage final
  : public ModelConfigSourceStage<Magi2ModelConfigStage> {
public:
  static constexpr const char* kTypeName = "magi2-model-config";

  Magi2ModelConfigStage(const SessionContextIntf* session, std::string id,
                        std::vector<InEdge> iports, FlexData config);

  const StageSpec& spec() const noexcept override;

  FlexData resolved_config() const;

private:
  LatentPreviewSpec _preview;
  bool _base = false;   // model: base (family magi2-base)
};

}  // namespace vpipe

#endif
