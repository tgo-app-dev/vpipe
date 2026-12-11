#include "stages/vision/rtmw-pose-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/rtmw/metal-rtmw.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr const char* kKeys[] = {"flip_test", "batch", "box_padding"};

const ConfigKey kAttrs[] = {
  {.key = "flip_test", .type = ConfigType::Bool, .required = false,
   .doc = "each person's crop also run mirrored and the SimCC vectors "
          "averaged, as the release evaluates (twice the work). Unset = "
          "true"},
  {.key = "batch", .type = ConfigType::Int, .required = false,
   .doc = "persons a forward, 1 .. 16: more is faster on many persons "
          "and holds more. Unset = 4"},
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
   .doc = "RTMW's parameters as one FlexData object "
          "{model_family: rtmw, +flip_test, +batch, +box_padding}, for a "
          "pose-estimate model_config iport",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "rtmw-pose-model-config",
  .doc       = "Source: RTMW's own parameters for pose-estimate -- the "
               "flip test, persons a forward and the box padding. None "
               "is needed for a run as published. One beat then done; "
               "with a trigger iport, one beat per inbound beat.",
  .display_name = "RTMW Pose Model Config",
  .category  = StageCategory::ModelSpecificConfig,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

RtmwPoseModelConfigStage::RtmwPoseModelConfigStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : ModelConfigSourceStage<RtmwPoseModelConfigStage>(
        s, std::move(id), std::move(iports), std::move(config))
{
  allocate_oports(spec().oports.size());
  // The model layer's own parse, so the source refuses what the pose
  // stage would.
  genai::RtmwPoseParams p;
  std::string err;
  if (!genai::RtmwPoseParams::from_flex(resolved_config(), &p, &err)) {
    fail_config(fmt("RtmwPoseModelConfigStage('{}'): {}", this->id(),
                    err));
  }
}

const StageSpec&
RtmwPoseModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
RtmwPoseModelConfigStage::resolved_config() const
{
  FlexData fd =
      model_config::make_config(genai::RtmwPoseParams::kFamily);
  // Each key written only when SET: a default emitted as though it were
  // a choice reads downstream as "the graph asked for it".
  auto in = config().as_object();
  auto o  = fd.as_object();
  for (const char* k : kKeys) {
    if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
  }
  return fd;
}

VPIPE_REGISTER_STAGE(RtmwPoseModelConfigStage)
VPIPE_REGISTER_SPEC(RtmwPoseModelConfigStage, kSpec)

}  // namespace vpipe
