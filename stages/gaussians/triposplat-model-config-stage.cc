#include "stages/gaussians/triposplat-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/triposplat/triposplat-pipeline.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr const char* kKeys[] = {"steps",        "guidance_scale", "shift",
                                 "gaussians",    "erode_radius",
                                 "image_encoder", "vae"};

const ConfigKey kAttrs[] = {
  {.key = "steps", .type = ConfigType::Int, .required = false,
   .doc = "the flow sampler's steps, 1 .. 200 (two forwards each with "
          "guidance). Unset = 20, the release's"},
  {.key = "guidance_scale", .type = ConfigType::Real, .required = false,
   .doc = "classifier-free guidance against the empty condition, 1 .. 20 "
          "(1: none, one forward a step). Unset = 3"},
  {.key = "shift", .type = ConfigType::Real, .required = false,
   .doc = "the schedule's shift, t' = s t / (1 + (s - 1) t), 0.1 .. 20. "
          "Unset = 3"},
  {.key = "gaussians", .type = ConfigType::Int, .required = false,
   .doc = "how many Gaussians, 32768 .. 262144, rounded to a multiple of "
          "32 (32 a placed point). Unset = 262144"},
  {.key = "erode_radius", .type = ConfigType::Int, .required = false,
   .doc = "the alpha eroded by this many pixels before the object's box "
          "is taken (a matte's soft edge trimmed), 0 .. 8. Unset = 1"},
  {.key = "image_encoder", .type = ConfigType::String, .required = false,
   .doc = "DINOv3 ViT-H/16+ kept elsewhere (a file, or a folder holding "
          "dino_v3_vit_h.safetensors). Unset = the repository's "
          "clip_vision/",
   .is_path = true},
  {.key = "vae", .type = ConfigType::String, .required = false,
   .doc = "the FLUX.2 VAE kept elsewhere (a file, or a folder holding "
          "flux2-vae.safetensors). Unset = the repository's vae/",
   .is_path = true},
};
const PortSpec kIports[] = {
  {.name = "trigger",
   .doc = "OPTIONAL beat that gates re-emitting the config. Any payload "
          "-- receipt is the signal. Unwired, the stage emits once for the "
          "run",
   .type = nullptr, .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "model_config",
   .doc = "TripoSplat's parameters as one FlexData object {model_family: "
          "triposplat, +steps, +guidance_scale, +shift, +gaussians, "
          "+erode_radius, +image_encoder, +vae}, for a generate-gaussians "
          "model_config iport",
   .type = &typeid(FlexDataPayload), .tags = "model-config",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "triposplat-model-config",
  .doc = "Source: TripoSplat's own parameters for generate-gaussians -- "
         "steps, guidance, shift, the Gaussians' count, the alpha's "
         "erosion, an image encoder or VAE kept elsewhere. None is needed "
         "for a run as published. One beat then done; with a trigger "
         "iport, one beat per inbound beat.",
  .display_name = "TripoSplat Model Config",
  .category = StageCategory::ModelSpecificConfig,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

}  // namespace

TripoSplatModelConfigStage::TripoSplatModelConfigStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : ModelConfigSourceStage<TripoSplatModelConfigStage>(
        s, std::move(id), std::move(iports), std::move(config))
{
  allocate_oports(spec().oports.size());
  genai::TripoSplatParams p;
  std::string err;
  if (!genai::TripoSplatParams::from_flex(resolved_config(), &p, &err)) {
    fail_config(fmt("TripoSplatModelConfigStage('{}'): {}", this->id(),
                    err));
  }
}

const StageSpec&
TripoSplatModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
TripoSplatModelConfigStage::resolved_config() const
{
  FlexData fd = model_config::make_config(genai::TripoSplatParams::kFamily);
  // Each key written only when SET.
  auto in = config().as_object();
  auto o = fd.as_object();
  for (const char* k : kKeys) {
    if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
  }
  return fd;
}

VPIPE_REGISTER_STAGE(TripoSplatModelConfigStage)
VPIPE_REGISTER_SPEC(TripoSplatModelConfigStage, kSpec)

}  // namespace vpipe
