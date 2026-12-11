#include "stages/vision/sapiens-pose-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/sapiens/metal-sapiens-pose.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr SpecExtra kKeypointChoices[] = {
  {spec_key::kChoices, "goliath,coco_wholebody,coco"},
};
constexpr const char* kKeys[] = {"keypoints", "flip_test", "batch",
                                 "box_padding"};

const ConfigKey kAttrs[] = {
  {.key = "keypoints", .type = ConfigType::String, .required = false,
   .doc = "the skeleton, where the pose model's folder holds a checkpoint "
          "of each: \"goliath\" (308 keypoints: body, hands, face, the "
          "releases' default), \"coco_wholebody\" (133) or \"coco\" (17). "
          "Unset: the folder's only checkpoint",
   .extra = kKeypointChoices},
  {.key = "flip_test", .type = ConfigType::Bool, .required = false,
   .doc = "each person's crop also run mirrored and the heatmaps averaged, "
          "as the release evaluates (twice the work). Unset = true"},
  {.key = "batch", .type = ConfigType::Int, .required = false,
   .doc = "persons a forward, 1 .. 16: more is faster on many persons "
          "and holds more. Unset = 1"},
  {.key = "box_padding", .type = ConfigType::Real, .required = false,
   .doc = "a person's box grown by this before its crop, 1 .. 3 "
          "(mmpose's bbox padding). Unset = 1.25"},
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
   .doc = "Sapiens pose's parameters as one FlexData object "
          "{model_family: sapiens-pose, +keypoints, +flip_test, +batch, "
          "+box_padding}, for a pose-estimate model_config iport",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "sapiens-pose-model-config",
  .doc       = "Source: Sapiens pose's own parameters for pose-estimate -- "
               "the skeleton (which checkpoint), the flip test, persons a "
               "forward and the box padding. None is needed for a run as "
               "published. One beat then done; with a trigger iport, one "
               "beat per inbound beat.",
  .display_name = "Sapiens Pose Model Config",
  .category  = StageCategory::ModelSpecificConfig,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

SapiensPoseModelConfigStage::SapiensPoseModelConfigStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : ModelConfigSourceStage<SapiensPoseModelConfigStage>(
        s, std::move(id), std::move(iports), std::move(config))
{
  allocate_oports(spec().oports.size());
  // The model layer's own parse, so the source refuses what the pose
  // stage would.
  genai::SapiensPoseParams p;
  std::string err;
  if (!genai::SapiensPoseParams::from_flex(resolved_config(), &p, &err)) {
    fail_config(fmt("SapiensPoseModelConfigStage('{}'): {}", this->id(),
                    err));
  }
}

const StageSpec&
SapiensPoseModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
SapiensPoseModelConfigStage::resolved_config() const
{
  FlexData fd =
      model_config::make_config(genai::SapiensPoseParams::kFamily);
  // Each key written only when SET: a default emitted as though it were
  // a choice reads downstream as "the graph asked for it".
  auto in = config().as_object();
  auto o  = fd.as_object();
  for (const char* k : kKeys) {
    if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
  }
  return fd;
}

VPIPE_REGISTER_STAGE(SapiensPoseModelConfigStage)
VPIPE_REGISTER_SPEC(SapiensPoseModelConfigStage, kSpec)

}  // namespace vpipe
