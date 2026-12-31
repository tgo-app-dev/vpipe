#include "stages/magi2-model-config-stage.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "stages/latent-preview.h"
#include "stages/model-registry.h"

#include <string>
#include <utility>

namespace vpipe {

namespace {

const ConfigKey kAttrs[] = {
  {.key = "model", .type = ConfigType::String, .required = false,
   .doc = "which MAGI-2 the graph runs: preview (sand-ai/MAGI-2-preview, "
          "family magi2: guided, with its refine) or base (sand-ai/MAGI-2, "
          "family magi2-base: guidance-free, 16 steps, the preview's "
          "refiner as an option). It "
          "must match the checkpoint generate-video loads -- a config for "
          "the other is ignored with a warning",
   .def_str = "preview"},
  {.key = "dit_dir", .type = ConfigType::String, .required = false,
   .doc = "BASE ONLY: a MAGI-2 DiT to run in place of the one under "
          "generate-video's hf_dir, whose soundtrack statistics and parts "
          "(text encoder, decoders, refiner) are still found as before -- "
          "a single .safetensors or a folder of shards, in the release's "
          "names or as ComfyUI saves them (model.diffusion_model.), bf16, "
          "int8 (plain or ConvRot), W4A8, W4A4 or NVFP4 (ComfyUI's or "
          "ModelOpt's spelling). hf_dir may then be MAGI-2's FRAME with no "
          "shards (sand-ai/MAGI-2-frame). A models-DB key works too. "
          "Empty: the DiT under hf_dir (generate-video's own dit_dir, "
          "when set, is read the same way)",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "magi2-base",
   .is_path = true, .path_filter = "*.safetensors"},
  // THE PARTS GIVEN APART (feature magi2-parts/1; base only): where each
  // part is when it is not beside the checkpoint. generate-video's family
  // reads them here (the refiner); the stages that read the others name
  // them with their own keys (magi2-references wan_vae / ear_vae, the
  // conditioner's text_encoder_dir, vae-decode / vae-encode's
  // video_vae_dir, audio-vae-decode's audio_vae_dir). All five ride the
  // beat, for a host that hands one set everywhere.
  {.key = "text_encoder_dir", .type = ConfigType::String, .required = false,
   .doc = "BASE ONLY: where Qwen3.5-27B is, when not beside the checkpoint "
          "(its folder, with its weights' index; or a registry key). The "
          "conditioner reads it through its own text_encoder_dir",
   .suggest_db = kModelRegistryDb, .is_path = true},
  {.key = "turbo_vae_dir", .type = ConfigType::String, .required = false,
   .doc = "BASE ONLY: where the turbo video decoder is, when not beside "
          "the checkpoint (sand-ai/MAGI-2-TurboVAED's folder; or a "
          "registry key). vae-decode reads it through its video_vae_dir",
   .suggest_db = kModelRegistryDb, .is_path = true},
  {.key = "ear_vae", .type = ConfigType::String, .required = false,
   .doc = "BASE ONLY: where the EAR audio VAE is, when not beside the "
          "checkpoint (ear_vae_44k.pyt or earlab/EAR_VAE; or a registry "
          "key). audio-vae-decode reads it through its audio_vae_dir, "
          "magi2-references through its ear_vae",
   .suggest_db = kModelRegistryDb, .is_path = true,
   .path_filter = "*.pyt"},
  {.key = "wan_vae", .type = ConfigType::String, .required = false,
   .doc = "BASE ONLY: where the Wan2.2 VAE is, when not beside the "
          "checkpoint (Wan2.2_VAE.pth or a folder holding it; or a "
          "registry key). vae-encode reads it through its video_vae_dir, "
          "magi2-references through its wan_vae",
   .suggest_db = kModelRegistryDb, .is_path = true,
   .path_filter = "*.pth"},
  {.key = "refiner_dir", .type = ConfigType::String, .required = false,
   .doc = "BASE ONLY: where MAGI-2-preview's refiner is, when not beside "
          "the checkpoint (its folder, or the preview repository holding "
          "refiner/; or a registry key). Named, the refine reads it from "
          "there and never searches; a path holding none is warned and "
          "the refine refused",
   .suggest_db = kModelRegistryDb, .is_path = true},
  {.key = "steps", .type = ConfigType::Int, .required = false,
   .doc = "denoising steps (over generate-video's own steps when set; 0 or "
          "unset: the release's -- the preview's 100, each one batched "
          "forward of the conditional and negative passes; the base's 16)",
   .def_int = 0},
  {.key = "shift", .type = ConfigType::Real, .required = false,
   .doc = "the flow shift of the video's sampling grid (the release's 7 "
          "when unset, both models): higher spends more of the steps at "
          "high noise",
   .def_real = 7.0},
  {.key = "audio_shift", .type = ConfigType::Real, .required = false,
   .doc = "BASE ONLY: the flow shift of the soundtrack's grid (the "
          "release's 3 when unset)",
   .def_real = 3.0},
  {.key = "video_guidance", .type = ConfigType::Real, .required = false,
   .doc = "PREVIEW ONLY: classifier-free guidance of the video against the "
          "negative prompt (the release's 5 when unset; 1 runs one pass a "
          "step and no negative). The base model is guidance-free",
   .def_real = 5.0},
  {.key = "audio_guidance", .type = ConfigType::Real, .required = false,
   .doc = "PREVIEW ONLY: classifier-free guidance of the soundtrack (the "
          "release's 7 when unset)",
   .def_real = 7.0},
  {.key = "refine_width", .type = ConfigType::Int, .required = false,
   .doc = "REFINE the clip to this width (pixels; with refine_height): "
          "the preview release's 1080p preset, a 896 x 512 clip refined "
          "to 1920 x 1088 by MAGI-2-preview's refiner (refiner/), at "
          "twice the clip's rate (25 fps, 2T - 1 latent frames). Floored "
          "to whole 16-pixel cells. Unset: the first stage's clip is the "
          "clip. With `model: base` an OPTION the base release does not "
          "have: the base clip must be 12.5 fps (generate-video's fps), "
          "the refiner found beside the root (sand-ai/MAGI-2-preview-"
          "refiner), and the conditioner's oport1 wired to "
          "generate-video's iport1 (the refine's prompt and negative, "
          "encoded the preview's way)",
   .def_int = 0},
  {.key = "refine_height", .type = ConfigType::Int, .required = false,
   .doc = "the refine's height (pixels; with refine_width)",
   .def_int = 0},
  {.key = "refine_steps", .type = ConfigType::Int, .required = false,
   .doc = "the refine's denoising steps, each a conditional and a negative "
          "forward (the release's 5 when unset)",
   .def_int = 5},
  {.key = "refine_shift", .type = ConfigType::Real, .required = false,
   .doc = "the flow shift of the refine's grid (the release's 5 when unset)",
   .def_real = 5.0},
  {.key = "refine_guidance", .type = ConfigType::Real, .required = false,
   .doc = "classifier-free guidance of the refine against the negative "
          "prompt (the release's 2 when unset; 1 runs one forward a step)",
   .def_real = 2.0},
  // The live-preview keys every family's config source shares; see
  // stages/latent-preview.h. MAGI-2's latent is Wan2.2's (48 channels,
  // whitened by its statistics), so madebyollin's taew2_2 previews it:
  // a 125-frame 512p clip decoded in under half a second, 36 dB from the
  // release's turbo decoder. The preview's steps only: the refine's clip
  // is another size and rate.
  {.key = latent_preview::kVaeKey, .type = ConfigType::String,
   .required = false, .doc = latent_preview::kVaeDoc,
   .suggest_db = kModelRegistryDb, .suggest_db_type = "magi2-tae"},
  {.key = latent_preview::kEveryKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kEveryDoc, .def_int = 1},
  {.key = latent_preview::kMaxEdgeKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kMaxEdgeDoc, .def_int = 512},
  {.key = latent_preview::kFramesKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kFramesDoc, .def_int = 0},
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
   .doc = "MAGI-2 parameters as one FlexData object -- {model_family: "
          "magi2, +steps, +shift, +video_guidance, +audio_guidance, "
          "+refine_width, +refine_height, +refine_steps, +refine_shift, "
          "+refine_guidance} for the preview, {model_family: magi2-base, "
          "+dit_dir, +text_encoder_dir, +turbo_vae_dir, +ear_vae, +wan_vae, "
          "+refiner_dir, +steps, +shift, +audio_shift, +the refine keys} "
          "for "
          "the base, "
          "either with "
          "+preview_vae and its knobs -- for a generate-video "
          "model_config iport",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
};

const StageSpec kSpec = {
  .type_name = "magi2-model-config",
  .doc       = "Source: MAGI-2's sampling parameters, for MAGI-2-preview "
               "(`model: preview`: steps, the flow shift, the video and "
               "audio guidance scales, and the refine to a larger clip at "
               "twice the rate -- the release's 1080p preset) or MAGI-2 "
               "itself (`model: base`: steps, the video and audio "
               "shifts, and the preview's refine as an option), and "
               "either's live preview. One beat then done; "
               "with a trigger iport, one beat per inbound beat.",
  .display_name = "MAGI-2 Model Config",
  .category  = StageCategory::ModelSpecificConfig,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

Magi2ModelConfigStage::Magi2ModelConfigStage(const SessionContextIntf* s,
                                             std::string id,
                                             std::vector<InEdge> iports,
                                             FlexData config)
  : ModelConfigSourceStage<Magi2ModelConfigStage>(s, std::move(id),
                                                  std::move(iports),
                                                  std::move(config))
{
  allocate_oports(spec().oports.size());
  const FlexData& cfg = this->config();
  if (!cfg.is_object()) { return; }
  auto o = cfg.as_object();
  const std::string model = attr_str("model");
  if (model.empty() || model == "preview") {
    _base = false;
  } else if (model == "base") {
    _base = true;
  } else {
    fail_config(fmt("Magi2ModelConfigStage('{}'): model '{}' is neither "
                    "'preview' nor 'base'", this->id(), model));
  }
  for (const char* k : {"dit_dir", "text_encoder_dir", "turbo_vae_dir",
                        "ear_vae", "wan_vae", "refiner_dir"}) {
    if (!_base && o.contains(k) && o.at(k).is_string() &&
        !o.at(k).as_string().empty()) {
      fail_config(fmt("Magi2ModelConfigStage('{}'): {} is for `model: "
                      "base` (the preview's parts stay in its root)",
                      this->id(), k));
    }
  }
  if (o.contains("steps") && o.at("steps").as_int(0) < 0) {
    fail_config(fmt("Magi2ModelConfigStage('{}'): steps must be >= 1 (0: "
                    "the release's)", this->id()));
  }
  for (const char* k : {"shift", "audio_shift"}) {
    if (o.contains(k) && o.at(k).as_real(0.0) <= 0.0) {
      fail_config(fmt("Magi2ModelConfigStage('{}'): {} must be > 0",
                      this->id(), k));
    }
  }
  // The guidance keys are not passed on for the base (they carry
  // defaults a form may write); its refine is the preview's, as an option.
  for (const char* k :
       {"video_guidance", "audio_guidance", "refine_guidance"}) {
    if (o.contains(k) && o.at(k).as_real(0.0) < 1.0) {
      fail_config(fmt("Magi2ModelConfigStage('{}'): {} must be >= 1",
                      this->id(), k));
    }
  }
  // 0 (a form's default) is unset.
  auto said_px = [&](const char* k) {
    return o.contains(k) && o.at(k).as_int(0) != 0;
  };
  if (said_px("refine_width") != said_px("refine_height")) {
    fail_config(fmt("Magi2ModelConfigStage('{}'): refine_width and "
                    "refine_height go together", this->id()));
  }
  for (const char* k : {"refine_width", "refine_height"}) {
    if (said_px(k) && o.at(k).as_int(0) < 16) {
      fail_config(fmt("Magi2ModelConfigStage('{}'): {} must be >= 16",
                      this->id(), k));
    }
  }
  if (o.contains("refine_steps") && o.at("refine_steps").as_int(0) < 1) {
    fail_config(fmt("Magi2ModelConfigStage('{}'): refine_steps must be >= "
                    "1", this->id()));
  }
  if (o.contains("refine_shift") && o.at("refine_shift").as_real(0.0) <= 0) {
    fail_config(fmt("Magi2ModelConfigStage('{}'): refine_shift must be > 0",
                    this->id()));
  }
  _preview.vae        = attr_str(latent_preview::kVaeKey);
  _preview.every      = (int)attr_int(latent_preview::kEveryKey);
  _preview.max_edge   = (int)attr_int(latent_preview::kMaxEdgeKey);
  _preview.max_frames = (int)attr_int(latent_preview::kFramesKey);
  if (_preview.every < 0 || _preview.max_edge < 0 ||
      _preview.max_frames < 0) {
    fail_config(fmt("Magi2ModelConfigStage('{}'): preview_every, "
                    "preview_max_edge and preview_frames must be >= 0",
                    this->id()));
  }
}

const StageSpec&
Magi2ModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
Magi2ModelConfigStage::resolved_config() const
{
  FlexData fd = model_config::make_config(_base ? "magi2-base" : "magi2");
  const FlexData& cfg = config();
  if (cfg.is_object()) {
    auto in = cfg.as_object();
    auto out = fd.as_object();
    static const char* const kPreviewKeys[] = {
        "steps", "shift", "video_guidance", "audio_guidance",
        "refine_width", "refine_height", "refine_steps", "refine_shift",
        "refine_guidance"};
    static const char* const kBaseKeys[] = {
        "dit_dir", "text_encoder_dir", "turbo_vae_dir", "ear_vae",
        "wan_vae", "refiner_dir", "steps", "shift", "audio_shift",
        "refine_width", "refine_height", "refine_steps", "refine_shift",
        "refine_guidance"};
    auto pass = [&](const char* k) {
      if (!in.contains(k)) { return; }
      // steps 0: the release's own count, said by leaving it out.
      if (std::string(k) == "steps" && in.at(k).as_int(0) <= 0) { return; }
      // A path "": the one under hf_dir, said by leaving it out.
      const std::string key(k);
      if ((key == "dit_dir" || key == "text_encoder_dir" ||
           key == "turbo_vae_dir" || key == "ear_vae" ||
           key == "wan_vae" || key == "refiner_dir") &&
          (!in.at(k).is_string() || in.at(k).as_string().empty())) {
        return;
      }
      out.insert_or_assign(k, in.at(k));
    };
    if (_base) {
      for (const char* k : kBaseKeys) { pass(k); }
    } else {
      for (const char* k : kPreviewKeys) { pass(k); }
    }
  }
  _preview.emit(fd);
  return fd;
}

VPIPE_REGISTER_STAGE(Magi2ModelConfigStage)
VPIPE_REGISTER_SPEC(Magi2ModelConfigStage, kSpec)

}  // namespace vpipe
