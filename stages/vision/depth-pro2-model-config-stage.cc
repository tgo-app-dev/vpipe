#include "stages/vision/depth-pro2-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/depth-pro-2/depth-pro2-stream.h"
#include "stages/model-registry.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr SpecExtra kVideoModeChoices[] = {
  {spec_key::kChoices, "buffered,unbuffered"},
};
constexpr const char* kKeys[] = {"focal_dir", "video_mode", "window",
                                 "overlap"};

const ConfigKey kAttrs[] = {
  {.key = "focal_dir", .type = ConfigType::String, .required = false,
   .doc = "the focal-length estimator (apple/DepthPro2-focal), which "
          "metres need when neither the depth stage's `f_px` nor the "
          "picture's EXIF gives the focal length. \"auto\" (default): a "
          "DepthPro2-focal folder beside the depth model's, or the "
          "models-DB's; \"none\": no estimator (depth then relative where "
          "no focal length is known)",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "depth-pro2"},
  {.key = "video_mode", .type = ConfigType::String, .required = false,
   .doc = "how the depth stage's `mode: video` reads the beats. "
          "\"buffered\" (default): clips of `window` frames overlapping by "
          "`overlap`, cross-faded, so a frame also sees the frames after "
          "it (and waits for them). \"unbuffered\": each frame as it "
          "arrives, from itself and the `window - 1` frames before it",
   .extra = kVideoModeChoices},
  {.key = "window", .type = ConfigType::Int, .required = false,
   .doc = "a video's frames attended together -- the clip (buffered) or "
          "the cache, the current frame included (unbuffered); also how "
          "many frames the focal length is estimated over. 1 .. 256, "
          "unset = 16"},
  {.key = "overlap", .type = ConfigType::Int, .required = false,
   .doc = "buffered: frames consecutive clips share, under `window`. "
          "Unset = 4"},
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
   .doc = "Depth Pro 2's parameters as one FlexData object {model_family: "
          "depth-pro2, +focal_dir, +video_mode, +window, +overlap}, for a "
          "depth-estimate model_config iport",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "depth-pro2-model-config",
  .doc       = "Source: Depth Pro 2's own parameters for depth-estimate -- "
               "the focal-length estimator and how a video is read "
               "(buffered clips or an unbuffered cache, window, overlap). "
               "None is needed for a run as published. One beat then "
               "done; with a trigger iport, one beat per inbound beat.",
  .display_name = "Depth Pro 2 Model Config",
  .category  = StageCategory::ModelSpecificConfig,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

DepthPro2ModelConfigStage::DepthPro2ModelConfigStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : ModelConfigSourceStage<DepthPro2ModelConfigStage>(s, std::move(id),
                                                      std::move(iports),
                                                      std::move(config))
{
  allocate_oports(spec().oports.size());
  // The model layer's own parse, so the source refuses what the depth
  // stage would.
  genai::DepthPro2Params p;
  std::string err;
  if (!genai::DepthPro2Params::from_flex(resolved_config(), &p, &err)) {
    fail_config(fmt("DepthPro2ModelConfigStage('{}'): {}", this->id(),
                    err));
  }
}

const StageSpec&
DepthPro2ModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
DepthPro2ModelConfigStage::resolved_config() const
{
  FlexData fd = model_config::make_config(genai::DepthPro2Params::kFamily);
  // Each key written only when SET: a default emitted as though it were
  // a choice reads downstream as "the graph asked for it".
  auto in = config().as_object();
  auto o  = fd.as_object();
  for (const char* k : kKeys) {
    if (in.contains(k)) { o.insert_or_assign(k, in.at(k)); }
  }
  return fd;
}

VPIPE_REGISTER_STAGE(DepthPro2ModelConfigStage)
VPIPE_REGISTER_SPEC(DepthPro2ModelConfigStage, kSpec)

}  // namespace vpipe
