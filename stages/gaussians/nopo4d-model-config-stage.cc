#include "stages/gaussians/nopo4d-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/depth-anything-3/metal-depth-anything3.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr const char* kKeys[] = {"cameras",     "timestamps", "still",
                                 "process_res", "process_res_method",
                                 "voxel_size",  "sh_degree"};

const ConfigKey kAttrs[] = {
  {.key = "cameras", .type = ConfigType::Int, .required = false,
   .doc = "how many cameras the views are, 1 .. 64: the views come "
          "camera-major, every camera's frames in turn (cam0_t0, cam0_t1, "
          "..., cam1_t0, ...), as many frames for each. Unset = 1 (one "
          "camera's video)"},
  {.key = "timestamps", .type = ConfigType::Array, .required = false,
   .doc = "each view's time, 0 .. 1, a list in the views' order. Unset = "
          "each camera's frames evenly over 0 .. 1 (the release's "
          "inference)"},
  {.key = "still", .type = ConfigType::Bool, .required = false,
   .doc = "a still scene: no times, no motion (the views are only "
          "viewpoints). Unset = false"},
  {.key = "process_res", .type = ConfigType::Int, .required = false,
   .doc = "the views' size the model sees: the longest (upper_bound) or "
          "shortest (lower_bound) side, 140 .. 2016, each side then a "
          "multiple of 14. Unset = 448, the release's own"},
  {.key = "process_res_method", .type = ConfigType::String,
   .required = false,
   .doc = "upper_bound_resize | upper_bound_crop | lower_bound_resize | "
          "lower_bound_crop, as Depth Anything 3's. Unset = "
          "upper_bound_resize"},
  {.key = "voxel_size", .type = ConfigType::Real, .required = false,
   .doc = "the Gaussians fused by voxels of this size in the cameras' "
          "units (and by frame), each voxel's the confidence-weighted sum "
          "of its pixels' (0: one Gaussian a pixel). Unset = the "
          "release's 0.002"},
  {.key = "sh_degree", .type = ConfigType::Int, .required = false,
   .doc = "the colour's spherical harmonics kept, 0 or 1 (the model's). "
          "Unset = 1"},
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
   .doc = "NoPo4D's parameters as one FlexData object {model_family: "
          "nopo4d, +cameras, +timestamps, +still, +process_res, "
          "+process_res_method, +voxel_size, +sh_degree}, for a "
          "generate-gaussians model_config iport",
   .type = &typeid(FlexDataPayload), .tags = "model-config",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "nopo4d-model-config",
  .doc = "Source: NoPo4D's own parameters -- the cameras the views are "
         "and their times, the views' resize, the voxel fusion and the SH "
         "kept. One beat then done; with a trigger iport, one beat per "
         "inbound beat.",
  .display_name = "NoPo4D Model Config",
  .category = StageCategory::ModelSpecificConfig,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

}  // namespace

NoPo4DModelConfigStage::NoPo4DModelConfigStage(const SessionContextIntf* s,
                                               std::string id,
                                               std::vector<InEdge> iports,
                                               FlexData config)
  : ModelConfigSourceStage<NoPo4DModelConfigStage>(
        s, std::move(id), std::move(iports), std::move(config))
{
  allocate_oports(spec().oports.size());
  genai::NoPo4DParams p;
  std::string err;
  if (!genai::NoPo4DParams::from_flex(resolved_config(), &p, &err)) {
    fail_config(fmt("NoPo4DModelConfigStage('{}'): {}", this->id(), err));
  }
}

const StageSpec&
NoPo4DModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
NoPo4DModelConfigStage::resolved_config() const
{
  FlexData fd = model_config::make_config(genai::NoPo4DParams::kFamily);
  auto in = config().as_object();
  auto o = fd.as_object();
  for (const char* k : kKeys) {
    if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
  }
  return fd;
}

VPIPE_REGISTER_STAGE(NoPo4DModelConfigStage)
VPIPE_REGISTER_SPEC(NoPo4DModelConfigStage, kSpec)

}  // namespace vpipe
