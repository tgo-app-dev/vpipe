#ifndef VPIPE_STAGES_ACE_MUSIC_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_ACE_MUSIC_MODEL_CONFIG_STAGE_H

#include "stages/model-config-source.h"

#include <string>
#include <vector>

namespace vpipe {

// Source stage: ACE-Music V1 Flash's own parameters for a
// `generate-audio` stage's model_config iport -- the language model's
// precision and loop depth, score planning, each stage's sampler, the
// DiT's steps and windows, streaming, the vocal language. None is needed
// for a run as published: unwired, generate-audio takes the release's
// defaults (and the language model's precision the box suits).
//
// See stages/model-config-source.h for the beat contract and the trigger
// rule (unwired = one beat for the run; wired = one per inbound beat).
class AceMusicModelConfigStage final
  : public ModelConfigSourceStage<AceMusicModelConfigStage> {
public:
  static constexpr const char* kTypeName = "ace-music-model-config";

  AceMusicModelConfigStage(const SessionContextIntf* session,
                           std::string               id,
                           std::vector<InEdge>       iports,
                           FlexData                  config);

  const StageSpec& spec() const noexcept override;

  FlexData resolved_config() const;
};

}  // namespace vpipe

#endif
