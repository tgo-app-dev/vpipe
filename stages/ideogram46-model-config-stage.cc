#include "stages/ideogram46-model-config-stage.h"
#include "stages/latent-preview.h"
#include "stages/lora-slots.h"
#include "stages/model-registry.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"

#include <cmath>
#include <string>
#include <utility>

namespace vpipe {

namespace {

const ConfigKey kAttrs[] = {
  {.key = "steps", .type = ConfigType::Int, .required = false,
   .doc = "denoising steps, one forward each. Unset => the published "
          "preset's 12 (V4_6_TURBO_12), or the step count a wired "
          "scheduler-select or generate-image's own `steps` says"},
  {.key = "mu", .type = ConfigType::Real, .required = false,
   .doc = "the schedule's logit-normal mean at the trained resolution: "
          "time t of interval u is sigmoid(mean + std * probit(u)), the mean "
          "moved with the picture's area as the reference's "
          "get_schedule_for_resolution moves it (alpha). Higher spends more "
          "steps near the finished picture. Unset => 1.25"},
  {.key = "std", .type = ConfigType::Real, .required = false,
   .doc = "the schedule's logit-normal spread (> 0). Unset => 2.25"},
  {.key = "alpha", .type = ConfigType::Real, .required = false,
   .doc = "how far the schedule's mean follows the picture's area: mean = "
          "mu + alpha * ln(pixels / 1024^2). Unset => 0.25"},
  {.key = "guidance_scale", .type = ConfigType::Real, .required = false,
   .doc = "classifier-free guidance: at any value but 1 each step runs a "
          "second forward on the negative conditioning (the diffusion-"
          "conditioner's oport1, wired to generate-image's iport1: the "
          "negative prompt, text alone, no pictures) and takes v_neg + g "
          "(v - v_neg) -- diffusers' port. The released model is CFG-free "
          "and was not trained for guidance; it is for adapters that were. "
          "Unset = generate-image's guidance_scale (1 by default)"},
  {.key = "lora", .type = ConfigType::String, .required = false,
   .doc = "a LoRA applied AT RUNTIME -- every adapted projection computes "
          "W x + scale * B (A x). A registered model, a directory holding "
          "one .safetensors, or a path to one. Module names are the "
          "checkpoint's own (layers.N.attention.to_q / to_k / to_v / "
          "to_out.0, layers.N.feed_forward.w1 / w2 / w3), optionally under a "
          "`diffusion_model.` or `transformer.` prefix; an adapter for "
          "another model binds nothing and says so. LOAD-time: read before "
          "the DiT is built, so a beat that changes it afterwards is "
          "reported and ignored (the strength stays live)",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "ideogram46-lora",
   .is_path = true, .path_filter = "weights"},
  {.key = "lora_scale", .type = ConfigType::Real, .required = false,
   .doc = "the adapter's strength, applied PER FORWARD: live, so it can be "
          "swept without a reload. 1.0 = as trained; 0 skips both adapter "
          "GEMMs, so off is exactly off",
   .def_real = 1.0},
  lora_slots::path_key(1, "ideogram46-lora"), lora_slots::scale_key(1),
  lora_slots::path_key(2, "ideogram46-lora"), lora_slots::scale_key(2),
  lora_slots::path_key(3, "ideogram46-lora"), lora_slots::scale_key(3),
  lora_slots::path_key(4, "ideogram46-lora"), lora_slots::scale_key(4),
  lora_slots::path_key(5, "ideogram46-lora"), lora_slots::scale_key(5),
  lora_slots::path_key(6, "ideogram46-lora"), lora_slots::scale_key(6),
  lora_slots::path_key(7, "ideogram46-lora"), lora_slots::scale_key(7),
  // The live-preview keys every family's config source shares; see
  // stages/latent-preview.h. The preview is handed the 32-channel latent
  // still normalized, the space a FLUX.2 TAE (taef2) reads -- right where
  // the checkpoint's autoencoder is FLUX.2's.
  {.key = latent_preview::kVaeKey, .type = ConfigType::String,
   .required = false, .doc = latent_preview::kVaeDoc,
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "flux2-tae"},
  {.key = latent_preview::kEveryKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kEveryDoc, .def_int = 1},
  {.key = latent_preview::kMaxEdgeKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kMaxEdgeDoc, .def_int = 512},
};
const PortSpec kIports[] = {
  {.name = "trigger",
   .doc = "OPTIONAL beat that gates re-emitting the config (a chrono tick, a "
          "prompt source, a feedback loop). Any payload -- receipt is the "
          "signal. Unwired, the stage emits once for the run",
   .type = nullptr, .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "model_config",
   .doc = "Ideogram 4.6 parameters as one FlexData object {model_family: "
          "ideogram46, +steps, +mu, +std, +alpha, +guidance_scale, +lora .. "
          "+lora8 and their scales, +preview_vae and its knobs}, for a "
          "generate-image model_config iport",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "ideogram46-model-config",
  .doc       = "Source: the Ideogram 4.6 parameters -- the sampler (steps "
               "and the logit-normal schedule's mu / std / alpha; the "
               "published 12-step preset unless said), guidance (CFG-free "
               "unless said), runtime LoRA slots and the live preview. None "
               "is needed for a run as published. One beat then done; with "
               "a trigger iport, one beat per inbound beat.",
  .display_name = "Ideogram 4.6 Model Config",
  .category  = StageCategory::ModelSpecificConfig,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

Ideogram46ModelConfigStage::Ideogram46ModelConfigStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : ModelConfigSourceStage<Ideogram46ModelConfigStage>(s, std::move(id),
                                                       std::move(iports),
                                                       std::move(config))
{
  {
    auto in = this->config().as_object();
    if (in.contains("steps") && in.at("steps").as_int(0) <= 0) {
      fail_config(fmt("Ideogram46ModelConfigStage('{}'): steps must be > 0",
                      this->id()));
    }
    if (in.contains("std") && !(in.at("std").as_real(0.0) > 0.0)) {
      fail_config(fmt("Ideogram46ModelConfigStage('{}'): std must be > 0",
                      this->id()));
    }
    for (const char* k : {"mu", "alpha"}) {
      if (in.contains(k) && !std::isfinite(in.at(k).as_real(NAN))) {
        fail_config(fmt("Ideogram46ModelConfigStage('{}'): {} must be a "
                        "finite number", this->id(), k));
      }
    }
    if (in.contains("guidance_scale") &&
        in.at("guidance_scale").as_real(-1.0) < 0.0) {
      fail_config(fmt("Ideogram46ModelConfigStage('{}'): guidance_scale "
                      "must be >= 0", this->id()));
    }
  }
  _preview.vae      = attr_str(latent_preview::kVaeKey);
  _preview.every    = (int)attr_int(latent_preview::kEveryKey);
  _preview.max_edge = (int)attr_int(latent_preview::kMaxEdgeKey);
  if (_preview.every < 0 || _preview.max_edge < 0) {
    fail_config(fmt(
        "Ideogram46ModelConfigStage('{}'): preview_every and "
        "preview_max_edge must be >= 0 (got {} / {})", this->id(),
        _preview.every, _preview.max_edge));
  }
  allocate_oports(spec().oports.size());
}

const StageSpec&
Ideogram46ModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
Ideogram46ModelConfigStage::resolved_config() const
{
  FlexData fd = model_config::make_config("ideogram46");
  // Each key written only when SET: a default emitted as though it were
  // a choice reads downstream as "the graph asked for it".
  {
    auto in = config().as_object();
    auto o  = fd.as_object();
    for (const char* k : {"steps", "mu", "std", "alpha", "guidance_scale"}) {
      if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
    }
    for (int i = 0; i < lora_slots::kSlots; ++i) {
      for (std::string_view k :
           {lora_slots::kPath[i], lora_slots::kScale[i]}) {
        if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
      }
    }
  }
  _preview.emit(fd);
  return fd;
}

VPIPE_REGISTER_STAGE(Ideogram46ModelConfigStage)
VPIPE_REGISTER_SPEC(Ideogram46ModelConfigStage, kSpec)

}  // namespace vpipe
