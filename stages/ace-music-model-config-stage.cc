#include "stages/ace-music-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/ace-music/ace-music-params.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr SpecExtra kLmChoices[] = {
  {spec_key::kChoices, "lm,lm-mlx-8bit,lm-mlx-4bit"},
};
constexpr SpecExtra kDrafterChoices[] = {
  {spec_key::kChoices, "auto,on,off"},
};
constexpr SpecExtra kAcceptanceChoices[] = {
  {spec_key::kChoices, "rejection,exact"},
};

#define ACE_SAMPLER_KEYS(stage, what)                                       \
  {.key = stage "_temperature", .type = ConfigType::Real,                   \
   .required = false,                                                       \
   .doc = what " sampling temperature, 0.05 .. 2. Unset = the release's"},  \
  {.key = stage "_top_k", .type = ConfigType::Int, .required = false,       \
   .doc = what " top-k, 1 .. 1000 (1 = greedy). Unset = the release's"},    \
  {.key = stage "_top_p", .type = ConfigType::Real, .required = false,      \
   .doc = what " nucleus mass, 0.01 .. 1. Unset = the release's"}

const ConfigKey kAttrs[] = {
  {.key = "lm", .type = ConfigType::String, .required = false,
   .doc = "the language model's precision: \"lm\" (bf16, 3.7 GB), "
          "\"lm-mlx-8bit\" (2.0 GB) or \"lm-mlx-4bit\" (1.1 GB, the "
          "reference's default). Unset: 8-bit on a box of 32 GB or more, "
          "else 4-bit; a folder not installed falls back to one that is",
   .extra = kLmChoices},
  {.key = "loop_depth", .type = ConfigType::Int, .required = false,
   .doc = "how many times the language model's looped core runs a token: "
          "1, 2 or 3. Unset = the checkpoint's (2)"},
  {.key = "score", .type = ConfigType::Bool, .required = false,
   .doc = "whether the language model writes an ABC score before the "
          "music (false: the plan, then the music). Unset = on, as the "
          "release; a request's own score is always used"},
  ACE_SAMPLER_KEYS("plan", "the plan's"),
  ACE_SAMPLER_KEYS("score", "the score's"),
  ACE_SAMPLER_KEYS("music", "the music tokens'"),
  {.key = "steps", .type = ConfigType::Int, .required = false,
   .doc = "the DiT's sampler steps, 1 .. 100. Unset = 15"},
  {.key = "redo", .type = ConfigType::Int, .required = false,
   .doc = "context rows a streaming window regenerates and cross-fades: "
          "12, 16 or 32. Unset = 16"},
  {.key = "fixed_window", .type = ConfigType::Bool, .required = false,
   .doc = "every streaming window 768 latent rows (false: a first window "
          "of 256, then hops of 512). Unset = false"},
  {.key = "streaming", .type = ConfigType::Bool, .required = false,
   .doc = "true: windows rendered and sent on while the language model "
          "still writes the music (the first after 256 latent rows); "
          "false: one DiT pass over the whole song once it is written. "
          "Unset = true"},
  {.key = "language", .type = ConfigType::String, .required = false,
   .doc = "the lyrics' language for the DiT (an ISO 639-1 code: en, zh, "
          "ja, ...). Unset = the plan's; lyrics whose plan names none are "
          "sung as \"en\", with a warning (the reference guesses with "
          "py3langid, not ported). An instrumental needs none"},
  {.key = "drafter", .type = ConfigType::String, .required = false,
   .doc = "speculative decoding with the checkpoint's DSpark drafter "
          "(drafter/): \"auto\" (loaded for the bf16 language model "
          "alone -- on the 8-bit and 4-bit packs a verify costs more "
          "than it saves -- "
          "the drafts a round measured on the run, none where drafting "
          "does not pay), \"on\" (loaded whatever the model, at least "
          "one draft a round) or \"off\". Unset = auto",
   .extra = kDrafterChoices},
  {.key = "draft_acceptance", .type = ConfigType::String,
   .required = false,
   .doc = "how a sampled round keeps the drafter's tokens: \"rejection\" "
          "(each draft sampled from the drafter's own distribution and "
          "kept with probability min(1, p / q), the rest redrawn -- the "
          "song follows the model's distribution, though not the plain "
          "decode's draws) or \"exact\" (a draft kept while the model's "
          "own draw equals it: the plain decode's song token for token "
          "from the same seed). Greedy sampling is the plain decode "
          "either way. Unset = rejection",
   .extra = kAcceptanceChoices},
};
#undef ACE_SAMPLER_KEYS

const PortSpec kIports[] = {
  {.name = "trigger",
   .doc = "OPTIONAL beat that gates re-emitting the config. Any payload "
          "-- receipt is the signal. Unwired, the stage emits once for the "
          "run",
   .type = nullptr, .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "model_config",
   .doc = "ACE-Music's parameters as one FlexData object {model_family: "
          "ace-music, + each key set}, for a generate-audio model_config "
          "iport",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "ace-music-model-config",
  .doc       = "Source: ACE-Music V1 Flash's own parameters for "
               "generate-audio -- the language model's precision and loop "
               "depth, score planning, each stage's sampler, the DiT's "
               "steps and windows, streaming, the vocal language, the drafter. None is "
               "needed for a run as published. One beat then done; with a "
               "trigger iport, one beat per inbound beat.",
  .display_name = "ACE-Music Model Config",
  .category  = StageCategory::ModelSpecificConfig,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

AceMusicModelConfigStage::AceMusicModelConfigStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : ModelConfigSourceStage<AceMusicModelConfigStage>(s, std::move(id),
                                                     std::move(iports),
                                                     std::move(config))
{
  allocate_oports(spec().oports.size());
  // The model layer's own parse, so the source refuses what
  // generate-audio would.
  genai::ace_music::Params p;
  std::string err;
  if (!genai::ace_music::Params::from_flex(resolved_config(), &p, &err)) {
    fail_config(fmt("AceMusicModelConfigStage('{}'): {}", this->id(), err));
  }
}

const StageSpec&
AceMusicModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
AceMusicModelConfigStage::resolved_config() const
{
  FlexData fd = model_config::make_config(genai::ace_music::Params::kFamily);
  // Each key written only when SET: a default emitted as though it were
  // a choice reads downstream as "the graph asked for it".
  auto in = config().as_object();
  auto o  = fd.as_object();
  for (const char* k : genai::ace_music::Params::keys()) {
    if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
  }
  return fd;
}

VPIPE_REGISTER_STAGE(AceMusicModelConfigStage)
VPIPE_REGISTER_SPEC(AceMusicModelConfigStage, kSpec)

}  // namespace vpipe
