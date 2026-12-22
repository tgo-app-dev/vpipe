#include "stages/vision/depth-anything-3-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/depth-anything-3/metal-depth-anything3.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr const char* kKeys[] = {
    "process_res",  "process_res_method", "ref_view_strategy",
    "use_cameras",  "sh_degree",          "prune_border",
    "depth_percentile", "views_interval", "window", "overlap"};

const ConfigKey kAttrs[] = {
  {.key = "process_res", .type = ConfigType::Int, .required = false,
   .doc = "the views' size the model sees: the longest (upper_bound) or "
          "shortest (lower_bound) side, 140 .. 2016, each side then a "
          "multiple of 14. Unset = 504, the reference's"},
  {.key = "process_res_method", .type = ConfigType::String,
   .required = false,
   .doc = "upper_bound_resize | upper_bound_crop | lower_bound_resize | "
          "lower_bound_crop: which side is bounded, and whether the sides "
          "reach a multiple of 14 by a small resize or a centred crop. "
          "Unset = upper_bound_resize"},
  {.key = "ref_view_strategy", .type = ConfigType::String,
   .required = false,
   .doc = "with three views or more and no cameras, which view's frame the "
          "scene is told in: saddle_balanced (the view most typical of "
          "the set), saddle_sim_range, first, middle. Unset = "
          "saddle_balanced"},
  {.key = "use_cameras", .type = ConfigType::Bool, .required = false,
   .doc = "cameras on the stage's cameras port (every view's intrinsics "
          "and extrinsics) condition the backbone, and the Gaussians are "
          "scaled to their units. Unset = true"},
  {.key = "sh_degree", .type = ConfigType::Int, .required = false,
   .doc = "the spherical harmonics kept in the cloud, 0 .. the model's "
          "(2 on the Giant). Unset = 0, the DC term alone, as the "
          "reference's export writes"},
  {.key = "prune_border", .type = ConfigType::Bool, .required = false,
   .doc = "drop the Gaussians of each view's border (8 / 256 of each "
          "side), the least reliable. Unset = true"},
  {.key = "depth_percentile", .type = ConfigType::Real, .required = false,
   .doc = "keep each view's Gaussians up to this quantile of its depth "
          "(the farthest dropped), 0.01 .. 1 (1 keeps all). Unset = 0.9"},
  {.key = "views_interval", .type = ConfigType::Int, .required = false,
   .doc = "the cloud from every Nth view (dense inputs), 1 .. 1024. "
          "Unset = 1"},
  {.key = "window", .type = ConfigType::Int, .required = false,
   .doc = "depth-estimate's video: the views a clip holds (they attend "
          "each other), 1 .. 256. Unset = 8"},
  {.key = "overlap", .type = ConfigType::Int, .required = false,
   .doc = "depth-estimate's video: the frames two clips share, under "
          "half the window; each clip's depth is scaled to the one before on them "
          "and cross-faded there. Unset = 2"},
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
   .doc = "Depth Anything 3's parameters as one FlexData object "
          "{model_family: depth-anything-3, +process_res, "
          "+process_res_method, +ref_view_strategy, +use_cameras, "
          "+sh_degree, +prune_border, +depth_percentile, +views_interval, "
          "+window, +overlap}, for a generate-gaussians or depth-estimate "
          "model_config iport",
   .type = &typeid(FlexDataPayload), .tags = "model-config",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "depth-anything-3-model-config",
  .doc = "Source: Depth Anything 3's own parameters -- the views' resize, "
         "the reference view's rule, whether given cameras are used, the "
         "Gaussian cloud's export (harmonics, border trim, depth quantile, "
         "every Nth view; generate-gaussians) and a video's clips (window, "
         "overlap; depth-estimate). None is needed for a run as the "
         "reference makes it. One beat then done; with a trigger iport, "
         "one beat per inbound beat.",
  .display_name = "Depth Anything 3 Model Config",
  .category = StageCategory::ModelSpecificConfig,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

}  // namespace

DepthAnything3ModelConfigStage::DepthAnything3ModelConfigStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : ModelConfigSourceStage<DepthAnything3ModelConfigStage>(
        s, std::move(id), std::move(iports), std::move(config))
{
  allocate_oports(spec().oports.size());
  genai::DepthAnything3Params p;
  std::string err;
  if (!genai::DepthAnything3Params::from_flex(resolved_config(), &p,
                                              &err)) {
    fail_config(fmt("DepthAnything3ModelConfigStage('{}'): {}", this->id(),
                    err));
  }
}

const StageSpec&
DepthAnything3ModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
DepthAnything3ModelConfigStage::resolved_config() const
{
  FlexData fd =
      model_config::make_config(genai::DepthAnything3Params::kFamily);
  auto in = config().as_object();
  auto o = fd.as_object();
  for (const char* k : kKeys) {
    if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
  }
  return fd;
}

VPIPE_REGISTER_STAGE(DepthAnything3ModelConfigStage)
VPIPE_REGISTER_SPEC(DepthAnything3ModelConfigStage, kSpec)

}  // namespace vpipe
