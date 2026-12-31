#include "generative-models/flux3/metal-flux3-transformer.h"
#include "generative-models/shared/accel-settings.h"
#include "stages/vae-encode-stage.h"
#include "common/beat-keys.h"
#include "common/flex-bag.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/perf-scope.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/minimax-h3/minimax-h3-control-rows.h"
#include "generative-models/shared/comfy-checkpoint.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/vae-host-ext.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-detect.h"
#include "stages/model-memory-host.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

bool
vae_input_range_scale(const std::string& name, float* scale, float* offset)
{
  float sc = 0.0f, of = 0.0f;
  if (name.empty() || name == "unit") {
    sc = 2.0f; of = -1.0f;              // [0, 1]   -> x*2 - 1
  } else if (name == "byte") {
    sc = 2.0f / 255.0f; of = -1.0f;     // [0, 255] -> x/127.5 - 1
  } else if (name == "signed") {
    sc = 1.0f; of = 0.0f;               // already [-1, 1]
  } else {
    return false;
  }
  if (scale != nullptr) { *scale = sc; }
  if (offset != nullptr) { *offset = of; }
  return true;
}

VaeEncodeStage::VaeEncodeStage(const SessionContextIntf* s,
                               std::string               id,
                               std::vector<InEdge>       iports,
                               FlexData                  config)
  : TypedStage<VaeEncodeStage>(s, std::move(id), std::move(iports),
                               std::move(config))
{
  // Deferred validation (see Stage::fail_config): construct for any config so
  // a graph can be built/edited before hf_dir is supplied. hf_dir is OPTIONAL
  // now -- a model-select source on the model iport can supply it instead --
  // so the "no model at all" case is reported at initialize()/process() time.
  _hf_dir    = attr_str("hf_dir");
  _vae_weights = attr_str("vae_dir");
  _h3_parts = {attr_str(minimax_h3_parts::kTextEncoderDir),
               attr_str(minimax_h3_parts::kVideoVaeDir),
               attr_str(minimax_h3_parts::kAudioVaeDir)};
  _autotune  = attr_bool("autotune");
  // THE ACCELERATION BAG, built once and handed to a registered family
  // whole. Written whether the tier is on or off, and with the SETTLED
  // value, so no family repeats this stage's reading or reaches a
  // different answer than the log line did. The built-in codecs never
  // see it: they are compiled with this stage and take their kernels
  // from their own configs.
  _accel = FlexData::make_object();
  genai::accel::set_flag(&_accel, genai::accel::kI8Gemm,
                         attr_bool("i8_gemm"));
  {
    const std::string t = attr_str("i8_gemm_tier");
    const bool known = t == genai::accel::kI8TierFast ||
                       t == genai::accel::kI8TierToken ||
                       t == genai::accel::kI8TierTokenPlain;
    if (!t.empty() && !known && t != genai::accel::kI8TierAccurate) {
      fail_config(fmt("VaeEncodeStage('{}'): i8_gemm_tier must be 'accurate', "
                      "'fast', 'token' or 'token_plain' (got '{}')",
                      this->id(), t));
    }
    genai::accel::set_text(&_accel, genai::accel::kI8GemmTier,
                           known ? t
                                 : std::string(genai::accel::kI8TierAccurate));
  }
  // The kernel tuners (kAutotune), for a registered family as for the
  // built-in codecs' configs.
  genai::accel::set_flag(&_accel, genai::accel::kAutotune, _autotune);

  // Optional letterbox resize: target_width + target_height (both required
  // together, both multiples of 8 -- the VAE downsamples by 8, and the
  // downstream generate-image latent grid needs an even latent H/W).
  _frames   = (int)attr_int("frames");
  if (_frames <= 0) { _frames = 81; }
  {
    const std::string r = attr_str("input_range");
    if (!vae_input_range_scale(r, &_f32_scale, &_f32_offset)) {
      fail_config(fmt(
          "VaeEncodeStage('{}'): input_range must be unit, byte or signed "
          "(got '{}')", this->id(), r));
    }
  }
  {
    const std::string pm = attr_str("posterior");
    if (pm != "" && pm != "mean" && pm != "sample") {
      fail_config(fmt("VaeEncodeStage('{}'): posterior must be mean or "
                      "sample (got '{}')", this->id(), pm));
    }
    _posterior_sample = pm == "sample";
    _posterior_seed = (std::uint64_t)attr_int("posterior_seed");
  }
  {
    const std::string mp = attr_str("masked_pixels");
    if (mp != "" && mp != "post_norm" && mp != "pre_norm") {
      fail_config(fmt("VaeEncodeStage('{}'): masked_pixels must be "
                      "post_norm or pre_norm (got '{}')", this->id(), mp));
    }
    _mask_pre_norm = mp == "pre_norm";
  }
  _target_w = (int)attr_int("target_width");
  _target_h = (int)attr_int("target_height");
  if ((_target_w > 0) != (_target_h > 0)) {
    fail_config(fmt(
        "VaeEncodeStage('{}'): target_width and target_height must be set "
        "together (got {}x{})", this->id(), _target_w, _target_h));
  }
  if (_target_w > 0 && (_target_w % 8 != 0 || _target_h % 8 != 0)) {
    fail_config(fmt(
        "VaeEncodeStage('{}'): target_width/target_height must be multiples "
        "of 8 (got {}x{})", this->id(), _target_w, _target_h));
  }

  // Letterbox pad color: an [r,g,b] array (0..255), a named color, or a single
  // gray level. Defaults to black.
  parse_pad_color_();
#ifdef VPIPE_BUILD_APPLE_SILICON
  {
    bool bad = false;
    _unload_cfg = model_memory::parse_unload_policy(
        attr_str("unload_when_idle"), &bad);
    if (bad) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): unload_when_idle '{}' is not auto|always|never; "
          "using auto", this->id(), attr_str("unload_when_idle")));
    }
  }
#endif
  allocate_oports(spec().oports.size());
}

VaeEncodeStage::~VaeEncodeStage() = default;

namespace {

// MiniMax-H3's video VAE works in IMAGENET-normalized pixel space. The
// reference's own constants; vae-decode undoes this on the way out.
[[maybe_unused]] constexpr float kImagenetMean[3] = {0.485f, 0.456f,
                                                     0.406f};
[[maybe_unused]] constexpr float kImagenetStd[3]  = {0.229f, 0.224f,
                                                     0.225f};

// Clamp a numeric channel value into a 0..255 int.
int
clamp_u8_(double v)
{
  return (int)std::min(255.0, std::max(0.0, std::round(v)));
}

}  // namespace

void
VaeEncodeStage::parse_pad_color_()
{
  FlexData pc = attr("pad_color");
  if (pc.is_array()) {
    auto arr = pc.as_array();
    if (arr.size() >= 3) {
      _pad_r = clamp_u8_(arr[0].as_real(0.0));
      _pad_g = clamp_u8_(arr[1].as_real(0.0));
      _pad_b = clamp_u8_(arr[2].as_real(0.0));
    } else if (arr.size() == 1) {
      _pad_r = _pad_g = _pad_b = clamp_u8_(arr[0].as_real(0.0));
    }
    return;
  }
  if (pc.is_int() || pc.is_uint() || pc.is_real()) {
    _pad_r = _pad_g = _pad_b = clamp_u8_(pc.as_real(0.0));
    return;
  }
  if (pc.is_string()) {
    std::string s(pc.as_string(""));
    for (char& c : s) { c = (char)std::tolower((unsigned char)c); }
    if (s == "white") {
      _pad_r = _pad_g = _pad_b = 255;
    } else if (s == "gray" || s == "grey") {
      _pad_r = _pad_g = _pad_b = 128;
    } else {
      _pad_r = _pad_g = _pad_b = 0;   // "black" / unrecognized => black
    }
    return;
  }
  // Unset / null: leave the black default.
}

namespace {
// The model iport (a model-select source) overrides hf_dir. Appended after the
// primary `image` input, so it is iport1. (Referenced only from the Apple-gated
// code below; marked maybe_unused for the inert non-Apple build.)
[[maybe_unused]] constexpr unsigned kModelPort = 1;
// The picture LIST and its latents. After every older port, so a graph
// written before them keeps its port numbers.
[[maybe_unused]] constexpr unsigned kImagesPort  = 2;
// MiniMax-H3's inpaint mask, read beside each clip on `image`.
[[maybe_unused]] constexpr unsigned kMaskPort    = 3;
[[maybe_unused]] constexpr unsigned kLatentsPort = 1;

// WHAT AN F32 RGB BEAT MEANS, and why this key has to exist.
//
// The dtype does not say. This tree's f32 RGB producer is `video-to-rgb`,
// whose own `normalize` key (default ON) divides by 255 and documents the
// result as [0,1]; `preview-stage`, the only other f32 consumer, states
// the same two choices in its `input_normalized`. NOTHING here produces
// f32 in [-1,1] -- which is nevertheless what this stage silently assumed
// until it was measured, so `video-to-rgb -> vae-encode` encoded `p`
// where `2p-1` was meant and every latent came back at half contrast
// with its blacks lifted to mid grey. It decoded to a recognisable
// picture, which is why nothing caught it.
//
// So the range is now the graph's to state, `unit` by default because
// that is what the one producer emits. `signed` keeps the old reading for
// an out-of-tree producer that really does hand over [-1,1].
constexpr const char* kInputRangeDoc =
    "F32 input only (U8 is always 0..255, F16 always 0..1): what the "
    "sample values MEAN. "
    "\"unit\" (the default) is [0,1] -- what video-to-rgb emits with its "
    "`normalize` on, and what preview-stage calls normalized; \"byte\" is "
    "[0,255], video-to-rgb with `normalize` off; \"signed\" is [-1,1], the "
    "VAE's own convention, for a producer that has already mapped it. "
    "Getting this wrong does not fail -- it shifts every latent, and the "
    "picture that comes back is merely washed out";

// What THIS stage implements: a two-way decision (destroy or keep, else
// resolve from the box). "park" would land in the `auto` branch and mean
// something other than what it says, so it is not offered. The legacy
// "always" / "never" stay accepted and show as unlisted.
constexpr SpecExtra kUnloadChoices[] = {
  {spec_key::kChoices, "auto,destroy,keep"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr SpecExtra kPosteriorChoices[] = {
  {spec_key::kChoices, "mean,sample"},
};
constexpr SpecExtra kMaskedPixelsChoices[] = {
  {spec_key::kChoices, "post_norm,pre_norm"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "autotune", .type = ConfigType::Bool,
   .doc = "whether the models' kernel tuners MEASURE (int8 split-K, GEMM "
          "routes and tiles, a VAE's conv route and mid-attention, a "
          "backbone's attention sets): false takes the choice believed "
          "fastest on this GPU, timing nothing and reading no kept answer, "
          "so a run repeats (accel-keys.h kAutotune). Default true",
   .def_bool = true},
  {.key = "input_range", .type = ConfigType::String, .required = false,
   .doc = kInputRangeDoc, .def_str = "unit"},
  {.key = "frames", .type = ConfigType::Int, .required = false,
   .doc = "WAN ONLY, and only for a single-picture beat: how many video "
          "frames the image-to-video conditioning clip spans. The latent is "
          "the encoding of the conditioning image followed by that many "
          "minus one BLANK frames -- not of the image alone, because the "
          "VAE's temporal convolutions mix neighbouring frames, so a 1-frame "
          "encode is a different tensor. MUST match the generate-video "
          "stage's `frames`; both round UP the same way, so giving them the "
          "same number is enough. A STACKED CLIP fills the leading frames "
          "with real ones instead of blanks and is truncated to this length, "
          "because the latent it conditions is shaped from the DiT stage's "
          "`frames` and not from the reference's",
   .def_int = 81},
  {.key = "hf_dir", .type = ConfigType::String, .required = false,
   .doc = "Krea-2-Turbo / FLUX.2 / Qwen-Image-Edit model dir, or another "
          "whose VAE this stage reads (VAE read from <hf_dir>/vae). "
          "OPTIONAL: a model-select source on the "
          "model iport overrides it. May also name a STANDALONE VAE "
          "(krea2-vae), whose encoder half is used the same way",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "krea2,krea2-vae,flux2,flux3,fibo2,qwen-image,"
                      "qwen-image-edit,qwen-image-21,"
       "boogu-image,boogu-image-edit,"
       "wan-t2v,wan-i2v,minimax-h3-fl2va,minimax-h3-image-vae,vosr",
   .model_channel = "diffusion-model"},
  {.key = "vae_dir", .type = ConfigType::String, .required = false,
   .doc = "the VAE's WEIGHTS, when they are not hf_dir's own: a "
          "directory, a registry key, or a single file -- a Draw Things "
          ".ckpt (Qwen-Image-2.1's VAE, MiniMax-H3's video VAE), read under "
          "the release's names. The config (latent statistics, geometry) "
          "still comes from hf_dir's VAE",
   .is_path = true, .path_filter = "*.safetensors,*.ckpt"},
  {.key = "target_width", .type = ConfigType::Int, .required = false,
   .doc = "letterbox-resize the input to this width before encoding (multiple "
          "of 8; requires target_height). 0/unset = encode at native size"},
  {.key = "target_height", .type = ConfigType::Int, .required = false,
   .doc = "letterbox-resize target height (multiple of 8; requires "
          "target_width)"},
  {.key = "pad_color", .type = ConfigType::Any, .required = false,
   .doc = "letterbox pad color: [r,g,b] 0..255, a name "
          "(black/white/gray), or a single gray level. Default black"},
  {.key = "unload_when_idle", .type = ConfigType::String, .required = false,
   .doc = "drop the VAE weights after each beat and reload on the next one. "
          "This stage is idle for the whole denoise, so on a memory-bounded box "
          "releasing it (weights AND the decode working set) is what lets a "
          "large DiT run in the same machine. \"auto\" (default) decides from "
          "physical RAM vs the pipeline's weight bytes; \"destroy\" / "
          "\"keep\" force it (legacy spellings: \"always\" / \"never\"). "
          "\"park\" is NOT implemented here and resolves as \"auto\": "
          "parking is the manager's to do and needs this stage's borrow "
          "to end first -- only diffusion-conditioner does that today",
   .def_str = "auto", .extra = kUnloadChoices},
  {.key = "posterior", .type = ConfigType::String, .required = false,
   .doc = "MINIMAX-H3 CLIPS: which latent of the posterior. 'mean' "
          "(default) -- what a keyframe anchor wants, exact. 'sample' -- "
          "mean + std * noise, the noise torch's CPU generator draws at "
          "`posterior_seed` for the latent's [1, z, T, H, W]: what "
          "Open-H3-Regenerate-2K encodes a draft with. A picture always "
          "takes the mean",
   .def_str = "mean", .extra = kPosteriorChoices},
  {.key = "masked_pixels", .type = ConfigType::String, .required = false,
   .doc = "MINIMAX-H3 INPAINT (`mask` wired): what the clip's masked "
          "pixels become before the encode. 'post_norm' (default) -- "
          "zeroed AFTER the pixel normalization, the holes at the "
          "dataset's mean colour: Union 2.0's recipe. 'pre_norm' -- "
          "zeroed in [0, 1] before it, the holes black: the first "
          "Fun-Controlnet-Union release's. Match the ControlNet the "
          "condition feeds; generate-video warns when the two disagree",
   .def_str = "post_norm", .extra = kMaskedPixelsChoices},
  {.key = "posterior_seed", .type = ConfigType::Int, .required = false,
   .doc = "the seed of `posterior: sample` (the release's --vae-seed, 42)",
   .def_int = 42},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): dynamic-int8 GEMMs for the codec's big "
          "matmuls. OFF BY DEFAULT AND FOR A QUALITY REASON, not because it "
          "is unimplemented: a codec is the last thing between a latent and "
          "the pixels a person looks at, so an approximation in it has "
          "nowhere to be absorbed -- where the same trade inside a DiT is "
          "followed by dozens of blocks and a decode. It is settable so the "
          "trade can be MEASURED. Read by the Qwen-Image codec (Krea-2's, "
          "Qwen-Image-2.1's: its 3x3 convs on the int8 hardware "
          "convolution, an activation channel at a step of its own, and "
          "its materialized mid-block attention's two GEMMs -- MEASURED "
          "1.15x / 1.26x a 1024^2 decode at 'accurate' / 'fast', 52-60 / "
          "50-57 dB from the f16 picture), by the 2D AutoencoderKL (FLUX.2's "
          "and FLUX.1's: FLUX.2, FLUX.3, Z-Image, MOSS-Image, Boogu, Fibo "
          "2.0 -- its 3x3 convs the same way), and by a REGISTERED family; "
          "the other built-in codecs ignore it. Env VPIPE_I8_GEMM "
          "overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs, in generate-image's words: 'accurate' "
          "(default) takes only the resnet convs -- their inputs are "
          "RMS-normed -- and runs the attention's GEMMs at groups of 64; "
          "'fast', 'token' and 'token_plain' take every 3x3 the route "
          "fits, the residual stream's too, and run the GEMMs at that "
          "tier (a depth its layout cannot take stays accurate). The "
          "Qwen-Image codec and the 2D AutoencoderKL (convs only: its mid "
          "attention runs a flash kernel); others read 'accurate'",
   .def_str = "accurate", .extra = kI8TierChoices},
};
const PortSpec kIports[] = {
  {.name = "image", .doc = "U8, f16 or f32 RGB, channel-first (U8 "
                           "0..255; f16 0..1; f32 is read per "
                           "`input_range`, [0,1] by default). "
                           "The RANK says which: [3,H,W] is one "
                           "picture, [frames,3,H,W] is a CLIP -- what "
                           "temporal-stack emits, and what a video VAE "
                           "encodes in ONE call because it is causal. An "
                           "image VAE refuses a clip rather than taking "
                           "its first frame",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 0},
  {.name = "model", .doc = "OPTIONAL shared model reference from a model-select "
                           "source; overrides the hf_dir config",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
  {.name = "images",
   .doc = "OPTIONAL pictures as ONE LIST (load-image's `images`, or "
          "tensor-list's `list`), each in "
          "the `image` port's format and at its own size -- the references "
          "of a multi-reference model. Encoded one by one, in order, onto "
          "`latents`. A list with a picture that cannot be encoded emits "
          "nothing, rather than a shorter list that no longer lines up "
          "with the pictures the conditioner sees",
   .type = &typeid(TensorListPayload),
   .tags = "rgb-frames-list", .clock_group = 0},
  {.name = "mask",
   .doc = "OPTIONAL MiniMax-H3 only: an INPAINT mask for the clip on "
          "`image` (a ControlNet's inpaint condition): a clip "
          "[frames,C,H,W] or one picture [C,H,W] for every frame, its "
          "first channel above half of its range (U8 0..255, f16 0..1, "
          "f32 per `input_range`) marking what to REGENERATE. Fitted to "
          "the clip as the release fits it (the last frame repeated, a "
          "frame of another size resized and binarized again). The clip's "
          "masked pixels are zeroed AFTER the pixel normalization (the "
          "release's post_norm; `masked_pixels: pre_norm` zeroes them "
          "before it, the first release's) and encoded at the posterior's "
          "mean, and "
          "`latent` carries the INPAINT CONDITION: f32 [1 + z, T, h, w], "
          "the visibility map trilinear(1 - mask) on the latent grid "
          "first, then the masked latent (sideband inpaint_condition: "
          "true) -- generate-video's `inpaint_condition`. Read one beat a "
          "clip; the last is held when the port ends",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "latent", .doc = "f32 whitened latent [z_dim, H/8, W/8] (unpacked)",
   .type = &typeid(TensorBeatPayload),
   .tags = "latent", .clock_group = 0},
  {.name = "latents",
   .doc = "the `images` list encoded: one latent per picture, in order "
          "(generate-image's `ref_latents`)",
   .type = &typeid(TensorListPayload),
   .tags = "latent-list", .clock_group = 0},
};
// With MiniMax-H3's part keys (stages/minimax-h3-parts.h).
constexpr auto kAllAttrs = minimax_h3_parts::with_part_keys(kAttrs);

const StageSpec kSpec = {
  .type_name = "vae-encode",
  .doc       = "Encodes an RGB image into a Krea-2-Turbo (Qwen-Image VAE) "
               "whitened latent on the metal-compute backend. The mirror of "
               "vae-decode; feeds the generate-image `latent` port (img2img).",
  .display_name = "VAE Encode",
  .category  = StageCategory::Generative,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAllAttrs,
};

}  // namespace

const StageSpec&
VaeEncodeStage::spec() const noexcept
{
  return kSpec;
}

void
VaeEncodeStage::apply_constant(unsigned iport, const FlexData& beat)
{
  // Pre-launch twin of the runtime latch in process(): the same
  // beat and the same parse, early enough that declare_resources()
  // sees the model. Bookkeeping only -- nothing loads here; the
  // pipeline is not assembled yet (see Stage::apply_constant).
  if (iport != kModelPort) { return; }
  apply_model_select_beat(beat, _hf_dir);
}

#ifdef VPIPE_BUILD_APPLE_SILICON

void
VaeEncodeStage::reset_run_state()
{
  // If a previous run left the weights UNLOADED (the idle-unload
  // policy drops them between beats), let this launch load them again:
  // ensure_loaded_'s once-only guard is per-Stage, not per-launch, so
  // without this the stage stays inert for the whole run. When the
  // weights are still held we deliberately leave the guard set --
  // reloading on top of a resident copy is exactly what doubles peak
  // memory.
  if (!_vae && !_flux2_vae) {
    _load_attempted = false;
    _unloaded       = false;
  }

  // Per-launch reset: the stage survives a stop/relaunch, and the
  // select sources upstream re-emit on every launch. Without this the
  // re-emitted beat is never latched and this stage keeps the previous
  // run's selection.
  _model_latched = false;
  _batch = false;
  _mask_beat.reset();
  _mask_ignored_said = false;
  _scratch_stated = 0;
}
std::string
VaeEncodeStage::vae_weights_() const
{
  if (_vae_weights.empty()) { return {}; }
  return resolve_model_dir(session(), _vae_weights);
}

std::string
VaeEncodeStage::h3_vae_root_(const std::string& root) const
{
  if (!minimax_h3_parts::video_vae_named(_h3_parts, root)) { return root; }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // A registered family's root keeps its own VAE whatever the key says.
  if (genai::VaeModelRegistry::get().claim_for(
          session(), root, resolve_vae_dir(root),
          resolve_model(session(), _hf_dir).model_type) != nullptr) {
    return root;
  }
#endif
  return minimax_h3_parts::video_vae_root(session(), _h3_parts, root);
}

std::string
VaeEncodeStage::vae_resolved_(const std::string& root) const
{
  const std::string from = h3_vae_root_(root);
  if (from == root) { return resolve_vae_dir(root); }
  const std::string at = minimax_h3_parts::video_vae_at(from);
  return at.empty() ? from : at;
}

std::string
VaeEncodeStage::vae_dir_for_release_() const
{
  if (_hf_dir.empty()) { return {}; }
  // Weights named apart from the model (`vae_dir`) are what loads, so
  // they are what is claimed and released.
  if (const std::string w = vae_weights_(); !w.empty()) { return w; }
  namespace fs = std::filesystem;
  const std::string root = resolve_model_dir(session(), _hf_dir);
  // The one `video_vae_dir` names, where it speaks for this root -- and
  // nothing where it holds none (the load refuses it by name): never the
  // key's bare path, never the root's copy in its place.
  if (const std::string from = h3_vae_root_(root); from != root) {
    const std::string at = minimax_h3_parts::video_vae_at(from);
    return at.empty() ? std::string() : vae_claim_dir(at);
  }
  const std::string vae_dir = vae_resolved_(root);
  // resolve_vae_dir() returns `root` UNCHANGED for a pack with no
  // vae/config.json, and naming THAT would attribute the whole
  // repository to a VAE -- the trap vae-decode fell into, where a 5 GB
  // component was credited 117 GB of DiT and text encoder. Empty is the
  // honest answer when the component cannot be located.
  //
  // Named as vae-decode names it (vae_claim_dir: MiniMax-H3's released
  // VAE by its `source/`), so the two claims on one VAE are one key.
  if (vae_dir != root) { return vae_claim_dir(vae_dir); }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Unless a registered family can say where its own file is, which is
  // the one thing that turns "cannot be located" into a real answer on
  // a single-file pack.
  if (const auto f = genai::claim_with_parts(
          session(), root, vae_dir,
          resolve_model(session(), _hf_dir).model_type,
          genai::VaeModelFamily::kRoleVideoEncode,
          minimax_h3_parts::resolved_bag(session(), _h3_parts))) {
    // The encoder's own file first, where the family keeps one apart
    // from its decoder's.
    using genai::VaeModelFamily;
    std::string p = f->vae_path(root, VaeModelFamily::kRoleVideoEncode);
    if (p.empty()) { p = f->vae_path(root, VaeModelFamily::kRoleVideo); }
    if (!p.empty()) { return p; }
  }
#endif
  // A STANDALONE VAE checkpoint: not a directory with a component in it,
  // but the single freely-named safetensors that IS the component. Named
  // through the same resolver ensure_loaded_ opens the WeightSet with,
  // so the claim, the release and the set cannot name different things.
  const std::string only = resolve_vae_weights_path(vae_dir);
  if (only != vae_dir) { return only; }
  return {};
}


StageMemory
VaeEncodeStage::declare_memory() const
{
  StageMemory m;
  if (_hf_dir.empty()) { return m; }
  const std::string vae_dir = vae_dir_for_release_();
  if (vae_dir.empty()) { return m; }
  // A VAE holds what it weighs: no streaming form, so no floor. MiniMax-
  // H3's holds its encoder half alone here (h3_held_bytes_).
  const std::size_t h3 = h3_held_bytes_(vae_dir);
  m.hold(vae_dir, h3 > 0 ? h3 : model_memory::dir_weights_bytes(vae_dir), 0,
         _unload_cfg == model_memory::UnloadPolicy::kDestroy,
         _unload_cfg == model_memory::UnloadPolicy::kAuto);
  m.scratch = _scratch_stated > 0 ? _scratch_stated : planned_scratch_();
  return m;
}

std::string
VaeEncodeStage::scratch_label_() const
{
  return fmt("vae-encode:{}", this->id())();
}

// The picture is not known at launch. A letterbox target is the size it
// will be encoded at; otherwise the graph's picture is its own, and this
// books a 1024^2 one -- 4 channels at 2 bytes (an RGBA VAE's upload) and
// a latent of 16 channels a cell of 8 x 8, f16 and its f32 beat -- with
// Wan's clip at its frame count. The first beat states the real figure
// before it allocates (revise_scratch_).
std::size_t
VaeEncodeStage::planned_scratch_() const
{
  const bool resize = _target_w > 0 && _target_h > 0;
  const std::size_t px = resize ? (std::size_t)_target_w * _target_h
                                : (std::size_t)1024 * 1024;
  std::size_t frames = 1;
  std::size_t working = 0;
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (!_hf_dir.empty()) {
    const std::string root = resolve_model_dir(session(), _hf_dir);
    if (builtin_vae_family(resolve_vae_dir(root)) == "wan") {
      frames = (std::size_t)std::max(1, _frames);
    }
    // The AutoencoderKL encoder's working set (FLUX.2's VAE and the plain
    // one): read off its config.json, on the routes this box takes.
    if (const std::string vdir = resolve_vae_dir(root);
        builtin_vae_family(vdir) == "flux2") {
      genai::MetalFlux2Vae::Config fc;
      auto* mc = session() != nullptr && session()->services() != nullptr
                     ? session()->services()->metal_compute()
                     : nullptr;
      if (genai::MetalFlux2Vae::read_config(vdir, &fc)) {
        const bool nax = mc != nullptr && mc->supports_matrix_cores() &&
                         std::getenv("VPIPE_VAE_NO_HWCONV") == nullptr;
        working = genai::MetalFlux2Vae::encode_peak_bytes(
            fc, resize ? _target_h : 1024, resize ? _target_w : 1024, nax,
            nax && genai::accel::flag(&_accel,
                                      genai::accel::kI8Gemm));
      }
    }
    // A registered encoder's own working set, where its family says.
    if (const auto f = genai::claim_with_parts(
            session(), root, resolve_vae_dir(root),
            resolve_model(session(), _hf_dir).model_type,
            genai::VaeModelFamily::kRoleVideoEncode,
            minimax_h3_parts::resolved_bag(session(), _h3_parts))) {
      working = encode_working_(f.get(), root, (int)frames,
                                resize ? _target_h : 1024,
                                resize ? _target_w : 1024);
    }
  }
#endif
  return frames * px * 8 + frames * px * 3 / 2 + working;
}

#ifdef VPIPE_BUILD_APPLE_SILICON
std::size_t
VaeEncodeStage::encode_working_(genai::VaeModelFamily* f,
                                const std::string& root, int frames, int h,
                                int w)
{
  auto* x = f != nullptr ? static_cast<genai::VaeEncodeWorkingBytes*>(
                               f->query_extension(
                                   genai::kVaeEncodeWorkingBytesExt))
                         : nullptr;
  return x != nullptr ? x->encode_working_bytes(root, frames, h, w) : 0;
}
#endif

void
VaeEncodeStage::revise_scratch_(std::size_t bytes)
{
  if (bytes == 0 || bytes == _scratch_stated || session() == nullptr ||
      session()->services() == nullptr) {
    return;
  }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(scratch_label_(), bytes);
  }
  StageMemory m = declare_memory();
  m.scratch = bytes;
  revise_memory(m);
}

// MiniMax-H3's video VAE builds each half at its first use, and this stage
// only encodes: it holds the encoder (0.36 GB of a 9.9 GB F32 file). 0 for
// every other family.
std::size_t
VaeEncodeStage::h3_held_bytes_(const std::string& vae_dir) const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty() || vae_dir.empty()) { return 0; }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  if (builtin_vae_family(vae_resolved_(root)) != "minimax-h3") {
    return 0;
  }
  return genai::MetalMiniMaxH3VideoVae::held_bytes(
      vae_dir, genai::MetalMiniMaxH3VideoVae::Half::kEncoder);
#else
  (void)vae_dir;
  return 0;
#endif
}

// The CONDITION phase's, when the policy lets go of the VAE after every
// beat (`destroy`): references and drafts are encoded before the denoise,
// and unphased the claim was counted through it -- MiniMax-H3's at 9.9 GB.
// `auto` resolves at the first beat against peers this cannot see yet,
// so it stays unphased, as generate-video's DiT does.
std::vector<ResourceClaim>
VaeEncodeStage::decide_resources() const
{
  if (_hf_dir.empty() ||
      _unload_cfg != model_memory::UnloadPolicy::kDestroy) {
    return {};
  }
  const std::string rel = vae_dir_for_release_();
  if (rel.empty()) { return {}; }
  return model_memory::weight_claims_in_phase({rel},
                                              model_memory::kPhaseCondition);
}

std::vector<ResourceClaim>
VaeEncodeStage::declare_resources() const
{
  if (_hf_dir.empty()) { return {}; }
  // The working set beside the weights, in the condition phase when the
  // VAE is let go after every beat (as decide_resources phases the
  // weights), else for the run.
  std::vector<ResourceClaim> out = model_memory::scratch_claims(
      scratch_label_(), planned_scratch_(),
      _unload_cfg == model_memory::UnloadPolicy::kDestroy
          ? model_memory::kPhaseCondition : std::string_view());
  for (ResourceClaim& c : declare_weights_()) {
    out.push_back(std::move(c));
  }
  return out;
}

std::vector<ResourceClaim>
VaeEncodeStage::declare_weights_() const
{
  // The name the release and declare_memory() use, so the claim cannot
  // name something else. It differs from the plain resolver below only
  // where resolve_vae_dir() hands back the ROOT, and there a registered
  // family names its own file. Claiming the root instead attributed the
  // whole repository to the encoder: every DiT variant, every text
  // encoder and every LoRA beside it. MEASURED on an LTX-2.5 pack
  // holding all of its variants: 154820 MB declared against a VAE of
  // 1.4 GB, and the DiT's streaming decision sized against 149 GB of
  // "peers".
  const std::string rel = vae_dir_for_release_();
  if (!rel.empty()) {
    std::vector<ResourceClaim> out = model_memory::weight_claims({rel});
    if (const std::size_t h3 = h3_held_bytes_(rel); h3 > 0) {
      for (ResourceClaim& c : out) {
        bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                         (std::int64_t)h3);
      }
    }
#ifdef VPIPE_BUILD_APPLE_SILICON
    // A registered family's encoder at what the family says it holds of
    // that file (MAGI-2's picture encoder keeps the Wan2.2 VAE's encoder
    // half), by the role that named it.
    const std::string root = resolve_model_dir(session(), _hf_dir);
    if (const auto f = genai::claim_with_parts(
            session(), root, resolve_vae_dir(root),
            resolve_model(session(), _hf_dir).model_type,
            genai::VaeModelFamily::kRoleVideoEncode,
            minimax_h3_parts::resolved_bag(session(), _h3_parts))) {
      using genai::VaeModelFamily;
      for (std::string_view role : {VaeModelFamily::kRoleVideoEncode,
                                    VaeModelFamily::kRoleVideo}) {
        model_memory::claims_at_holdings(&out,
                                         f->declare_holdings(root, role));
      }
    }
#endif
    return out;
  }
  // Nothing names it that way: the root IS the checkpoint (a standalone
  // VAE directory holding a model.safetensors, which the release
  // resolver cannot tell from a repository), or nothing under it loads
  // and the stage goes inert. The plain resolver names the root for
  // both, as it always has -- unless `video_vae_dir` names the VAE and
  // holds none, where nothing is claimed (the load refuses it by name).
  const std::string root = resolve_model_dir(session(), _hf_dir);
  if (h3_vae_root_(root) != root) { return {}; }
  return model_memory::weight_claims(
      {resolve_vae_weights_path(resolve_vae_dir(root))});
}

Job
VaeEncodeStage::initialize(RuntimeContext& ctx)
{
  // Nothing is loaded here, deliberately. This stage encodes REFERENCE
  // images, and a graph that is wired for one but never sent one -- a
  // text-to-image run through an edit-capable pipeline -- must not pay
  // for the encoder's weights. The load happens on the first image
  // instead (see process()), so "no reference image" costs nothing.
  //
  // The cost of deferring is that the load lands inside the first beat
  // rather than at the init barrier. It is the same work either way, and
  // an edit run needs it before it can produce anything regardless.
  (void)ctx;
  co_return;
}

// Loading chatter: info on the first load, debug on an idle-unload reload (a
// bounded box reloads per beat, and one line per frame is noise).
void
VaeEncodeStage::load_note_(const VpipeFormat& msg) const
{
  if (_quiet_reload) { session()->log_debug(msg); }
  else               { session()->info(msg); }
}

void
VaeEncodeStage::unload_vae_()
{
  // EVERY family this stage can hold, in the guard and in the resets.
  // _wan_vae, _h3_vae and _plugin_enc were in neither, so for those the
  // idle policy unloaded nothing at all: with only one of them held,
  // every pointer the guard tested was null and this returned early.
  //
  // What that cost is not subtle on a bounded box. MiniMax-H3's video
  // VAE is 5.2 GB and its encoder is what a first-last-frame graph
  // needs FIRST -- so the two keyframes were encoded, the 5.2 GB stayed
  // held for the whole denoise, and the DiT then had ~265 MB of GPU
  // working set to find its scratch in. MEASURED on a 16 GB M5: the
  // forward was refused at 960x544x90 (needing ~3255 MB) and refused
  // again at 512x288x39 (~729 MB) with the working set unchanged at
  // 265 MB, which is the signature of a wall that is not the geometry.
  //
  // The decode twin carries the same list and the same note about
  // _wan_vae; the two are meant to be read together.
  if (!_vae && !_flux2_vae && !_wan_vae && !_h3_vae &&
      !_plugin_enc) {
    return;
  }
  // SETTLED when the policy is `auto`. The manager owns the checkpoint,
  // so dropping these models only ends this stage's borrow; what the
  // call does is ask for it to be settled now -- parked if nobody else
  // is borrowing it, left alone if someone is. The order against the
  // resets below no longer matters (it did when the manager's reference
  // was weak and there was nothing left to pool afterwards).
  _vae.reset();
  _flux2_vae.reset();
  _wan_vae.reset();
  _h3_vae.reset();
  _plugin_enc.reset();
  // SETTLE IT NOW that the borrow has ended. `destroy` is the caller
  // asking for the bytes back, which parking does not do; anything else
  // keeps the checkpoint for the next clip, purgeable, so a peer that
  // genuinely needs the room takes it through reclaim_at_least() and one
  // that does not leaves the next decode nothing to reload.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    const std::string vdir = vae_dir_for_release_();
    if (_unload_cfg == model_memory::UnloadPolicy::kDestroy) {
      mgr->drop_weights(vdir);
      // The other half of the condition-phase claim (decide_resources).
      mgr->note_phase_released(vdir);
    } else {
      mgr->pool_weights(vdir);
    }
  }
  _unloaded = true;
  _quiet_reload = true;
  session()->log_debug(fmt("VaeEncodeStage('{}'): VAE encoder unloaded (idle)",
                           this->id()));
}

void
VaeEncodeStage::reload_vae_()
{
  if (!_unloaded) { return; }
  _unloaded = false;
  _load_attempted = false;      // let ensure_loaded_ run its body again
  ensure_loaded_();
}

namespace {

// The settled bag (the ctor's) as the codecs take it: the Qwen-Image
// one, and the 2D AutoencoderKL through the same two fields.
genai::MetalKrea2Vae::Accel
krea2_accel_(const FlexData& bag)
{
  namespace ac = genai::accel;
  const std::string t = ac::text(&bag, ac::kI8GemmTier);
  return {ac::flag(&bag, ac::kI8Gemm),
          t == ac::kI8TierTokenPlain ? 3
          : t == ac::kI8TierToken    ? 2
          : t == ac::kI8TierFast     ? 1 : 0};
}

}  // namespace

void
VaeEncodeStage::ensure_loaded_()
{
  if (_load_attempted) { return; }   // idempotent: load at most once
  _load_attempted = true;
  if (_hf_dir.empty()) {
    session()->error(fmt(
        "VaeEncodeStage('{}'): no model -- set config.hf_dir or wire a "
        "model-select source to the model iport; inert", this->id()));
    return;
  }
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  if (mc == nullptr) {
    session()->error(fmt(
        "VaeEncodeStage('{}'): no metal-compute backend on this session; "
        "the stage is inert", this->id()));
    return;
  }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  if (genai::flux3::is_bfl_root_layout(root)) {
    session()->error(fmt("VaeEncodeStage('{}'): {}; inert", this->id(),
                         genai::flux3::bfl_root_layout_message(root)));
    return;
  }
  // Idle-unload decision (auto: the DiT + text encoder of this same pipeline are
  // resident during a run, so size the box against THEIR weights -- the VAE's
  // own are small, it is the decode working set that has to fit beside them).
  if (!_unload_resolved) {
    _unload_resolved = true;
    const std::vector<std::string> peers = {
        (std::filesystem::path(root) / "transformer").string(),
        minimax_h3_parts::text_encoder_peer(session(), _h3_parts, root),
        (std::filesystem::path(root) / "mllm").string()};
    const std::size_t fp = model_memory::weight_footprint(session(), peers);
    switch (_unload_cfg) {
      case model_memory::UnloadPolicy::kAlways: _unload_idle = true;  break;
      case model_memory::UnloadPolicy::kNever:  _unload_idle = false; break;
      default:
        _unload_idle =
            model_memory::bounded(session(), peers, model_memory::kHeadroom);
        break;
    }
    session()->log_debug(fmt(
        "VaeEncodeStage('{}'): peer footprint {} MB + {} MB headroom vs {} MB "
        "RAM, unload_when_idle={} -> {}", this->id(), fp >> 20,
        model_memory::kHeadroom >> 20, model_memory::phys_ram() >> 20,
        model_memory::unload_policy_name(_unload_cfg),
        _unload_idle ? "UNLOAD after each beat" : "keep resident"));
  }
  namespace fs = std::filesystem;
  // `vae/` for every diffusers checkpoint, `video_vae/source/` for
  // MiniMax-H3. Shared with vae-encode so the two halves of one model
  // can never resolve to different directories.
  std::string vae_dir = resolve_vae_dir(root);

  // An OUT-OF-TREE family first, exactly as vae-decode does it: a
  // plugin's latent geometry is its own, and asking the built-in
  // `_class_name` chain first would resolve a Comfy-style pack to
  // "krea2" (the fallback) and encode nonsense at the wrong scale.
  // Through the stage's part keys where the family reads its parts
  // apart (MAGI-2's Wan2.2 VAE: video_vae_dir).
  _vae_family_ref = genai::claim_with_parts(
      session(), root, vae_dir, /*model_type=*/std::string(),
      genai::VaeModelFamily::kRoleVideoEncode,
      minimax_h3_parts::resolved_bag(session(), _h3_parts));
  _vae_family = _vae_family_ref.get();
  if (_vae_family != nullptr) {
    genai::VaeModelCreateArgs pargs;
    pargs.root = root;
    pargs.vae_dir = vae_dir;
    pargs.metal = session()->services()->metal_compute();
    pargs.session = session();
    _plugin_enc = _vae_family->load_encoder(pargs);
    if (!_plugin_enc) {
      // CLAIMED but has no encoder: leave the stage inert rather than
      // falling through to a built-in that would misread the same
      // checkpoint. The family said this VAE is its own.
      session()->error(fmt(
          "VaeEncodeStage('{}'): the '{}' family claims '{}' but supplies no "
          "encoder; the stage is inert. Falling back to a built-in family "
          "here would encode at the wrong latent geometry.",
          this->id(), std::string(_vae_family->tag()), vae_dir));
      return;
    }
    _family = std::string(_vae_family->tag());
    load_note_(fmt(
        "VaeEncodeStage('{}'): {} encoder from '{}' -- {} latent channels, "
        "{}x spatial / {}x temporal, {:.1f} MB", this->id(), _family, vae_dir,
        _plugin_enc->latent_channels(), _plugin_enc->spatial_compression(),
        _plugin_enc->temporal_compression(),
        (double)_plugin_enc->resident_bytes() / (1024.0 * 1024.0)));
    return;
  }

  // MiniMax-H3's video VAE from the folder `video_vae_dir` names, where
  // it speaks for this root -- a key that holds none refused by name,
  // never answered from the root's copy (minimax-h3-parts.h).
  if (h3_vae_root_(root) != root) {
    if (const std::string bad = minimax_h3_parts::problem(
            session(), _h3_parts, root, minimax_h3_parts::kVideoVae);
        !bad.empty()) {
      session()->error(fmt("VaeEncodeStage('{}'): {}; inert", this->id(),
                           bad));
      return;
    }
    vae_dir = vae_resolved_(root);
  } else if (const std::string n =
                 minimax_h3_parts::passed_over(_h3_parts, root);
             !n.empty()) {
    session()->log_debug(fmt("VaeEncodeStage('{}'): {}", this->id(), n));
  }
  std::string unknown_class;
  _family = builtin_vae_family(vae_dir, &unknown_class);
  if (_family.empty()) {
    // Refused BY NAME. Read as the default it would have been opened as
    // a Qwen-Image VAE and failed on whatever that model checks first.
    session()->error(fmt(
        "VaeEncodeStage('{}'): '{}' names the VAE class '{}', which nothing "
        "built in reads ({}) and no registered family claims; the stage "
        "is inert", this->id(), vae_dir, unknown_class,
        builtin_vae_classes()));
    return;
  }
  // One shared, reference-counted view of this checkpoint. The peer VAE
  // stage in the same graph (encode beside decode) names the same
  // directory and gets the SAME set, so the two halves of the model are
  // loaded once between them instead of once each -- and two pipelines
  // running the same model share it too.
  // Falls back to a private set when the session has no manager; see
  // open_weight_set().
  // MiniMax-H3 keeps the WEIGHTS one level below the config that named
  // the family, so the set is opened on the resolved leaf. Every other
  // family's resolver returns what it was handed -- and a STANDALONE VAE
  // is one freely-named safetensors in a directory nothing globs, so
  // that one is opened on the FILE. See resolve_vae_weights_path.
  const std::string ws_override = vae_weights_();
  const std::string ws_dir =
      !ws_override.empty() ? ws_override
      : (_family == "minimax-h3")
          ? genai::MetalMiniMaxH3VideoVae::resolve_vae_dir(vae_dir)
          : resolve_vae_weights_path(vae_dir);
  if (!ws_override.empty()) {
    load_note_(fmt("VaeEncodeStage('{}'): the VAE's weights from '{}', its "
                   "config from '{}'", this->id(), ws_override, vae_dir));
  }
  std::shared_ptr<genai::WeightSet> ws =
      genai::open_weight_set(ws_dir, session());
  if (!ws) {
    session()->error(fmt(
        "{}('{}'): no readable checkpoint under '{}'; inert",
        "VaeEncodeStage", this->id(), vae_dir));
    return;
  }
  if (_family == "flux2") {
    genai::MetalFlux2Vae::Config fcfg;
    std::ifstream in(fs::path(vae_dir) / "config.json");
    if (in) {
      FlexData fd = FlexData::from_json(in);
      if (fd.is_object()) {
        auto obj = fd.as_object();
        if (obj.contains("latent_channels")) {
          fcfg.latent_channels =
              (int)obj.at("latent_channels").as_int(fcfg.latent_channels);
        }
        if (obj.contains("norm_num_groups")) {
          fcfg.norm_groups =
              (int)obj.at("norm_num_groups").as_int(fcfg.norm_groups);
        }
        if (obj.contains("block_out_channels")) {
          FlexData bo = obj.at("block_out_channels");
          auto sp = bo.as_real_span();
          for (int i = 0; i < 4 && i < (int)sp.size(); ++i) {
            fcfg.block_out[i] = (int)sp[(std::size_t)i];
          }
        }
        if (obj.contains("layers_per_block")) {
          fcfg.layers_per_block =
              (int)obj.at("layers_per_block").as_int(fcfg.layers_per_block);
        }
      }
    }
    load_note_(fmt(
        "VaeEncodeStage('{}'): loading AutoencoderKL encoder from '{}'", this->id(),
        vae_dir));
    fcfg.autotune = _autotune;
    _flux2_vae = genai::MetalFlux2Vae::load(ws, mc, fcfg,
                                            /*with_encoder=*/true);
    if (!_flux2_vae || !_flux2_vae->has_encoder()) {
      session()->error(fmt(
          "VaeEncodeStage('{}'): failed to load the AutoencoderKL encoder from "
          "'{}'; inert", this->id(), vae_dir));
      _flux2_vae.reset();
      return;
    }
    // i8_gemm, settled in the ctor (see VaeDecodeStage).
    const auto ka = krea2_accel_(_accel);
    _flux2_vae->set_accel({ka.i8_gemm, ka.i8_tier});
    if (const std::string note = _flux2_vae->accel_note(); !note.empty()) {
      session()->log_normal(fmt("VaeEncodeStage('{}'): {}", this->id(), note));
    }
    return;
  }

  if (_family == "minimax-h3") {
    genai::MetalMiniMaxH3VideoVae::Config h3cfg;
    std::string h3err;
    if (!genai::MetalMiniMaxH3VideoVae::config_from_json(vae_dir, h3cfg,
                                                         &h3err)) {
      session()->error(fmt("VaeEncodeStage('{}'): {}; inert", this->id(),
                           h3err));
      return;
    }
    load_note_(fmt("VaeEncodeStage('{}'): loading the MiniMax-H3 video VAE "
                   "(encoder) from '{}'", this->id(), vae_dir));
    h3cfg.autotune = _autotune;
    _h3_vae = ws_override.empty()
                  ? genai::MetalMiniMaxH3VideoVae::load(vae_dir, mc, h3cfg)
                  : genai::MetalMiniMaxH3VideoVae::load(ws, mc, h3cfg);
    if (!_h3_vae) {
      session()->error(fmt(
          "VaeEncodeStage('{}'): failed to load the MiniMax-H3 video VAE "
          "from '{}'; inert", this->id(), vae_dir));
    }
    return;
  }

  if (_family == "wan") {
    genai::MetalWanVae::Config wcfg;
    std::string werr;
    if (!genai::MetalWanVae::config_from_json(vae_dir, wcfg, &werr)) {
      session()->error(fmt("VaeEncodeStage('{}'): {}; inert", this->id(),
                           werr));
      return;
    }
    load_note_(fmt("VaeEncodeStage('{}'): loading Wan video VAE (encoder) "
                   "from '{}'", this->id(), vae_dir));
    wcfg.autotune = _autotune;
    _wan_vae = genai::MetalWanVae::load(ws, mc, wcfg, /*with_encoder=*/true);
    if (!_wan_vae) {
      session()->error(fmt(
          "VaeEncodeStage('{}'): failed to load the Wan VAE from '{}'; inert",
          this->id(), vae_dir));
    }
    return;
  }

  genai::MetalKrea2Vae::Config cfg;   // Qwen-Image VAE defaults
  // Read z_dim / base_dim / num_res_blocks + the per-channel latent statistics
  // (latents_mean / latents_std, needed to whiten the encoded latent).
  {
    std::ifstream in(fs::path(vae_dir) / "config.json");
    if (in) {
      FlexData fd = FlexData::from_json(in);
      if (fd.is_object()) {
        // One reader for both VAE stages. It also picks up the keys
        // AutoencoderKLQwenImage21 needs -- dim_mult (whose LENGTH is
        // the level count), decoder_base_dim, is_residual and the
        // in/out channel counts -- which a per-stage copy of the
        // four-key version would have been missing on one side.
        genai::MetalKrea2Vae::config_from_json(fd, &cfg);
      }
    }
  }
  if ((int)cfg.latents_mean.size() != cfg.z_dim ||
      (int)cfg.latents_std.size() != cfg.z_dim) {
    session()->error(fmt(
        "VaeEncodeStage('{}'): vae config.json is missing latents_mean/"
        "latents_std ({}/{} of z_dim {}); the stage is inert", this->id(),
        cfg.latents_mean.size(), cfg.latents_std.size(), cfg.z_dim));
    return;
  }

  load_note_(fmt(
      "VaeEncodeStage('{}'): loading Qwen-Image VAE encoder from '{}'",
      this->id(), vae_dir));
  cfg.autotune = _autotune;
  _vae = genai::MetalKrea2Vae::load(ws, mc, cfg, /*with_encoder=*/true);
  if (!_vae || !_vae->has_encoder()) {
    session()->error(fmt(
        "VaeEncodeStage('{}'): failed to load the VAE encoder from '{}'; "
        "inert", this->id(), vae_dir));
    _vae.reset();
    return;
  }
  // i8_gemm, settled in the ctor (see VaeDecodeStage).
  _vae->set_accel(krea2_accel_(_accel));
  if (const std::string note = _vae->accel_note(); !note.empty()) {
    session()->log_normal(fmt("VaeEncodeStage('{}'): {}", this->id(), note));
  }
  session()->log_debug(fmt(
      "VaeEncodeStage('{}'): VAE encoder ready from '{}' (z_dim {}, base_dim "
      "{}, num_res_blocks {})", this->id(), vae_dir, cfg.z_dim, cfg.base_dim,
      cfg.num_res_blocks));
}

namespace {

// Anti-aliased separable resample weights for one axis (srcN -> dstN). A
// triangle (linear) filter whose support scales with the downscale ratio: on
// downscale it averages the full source footprint (no aliasing), and on upscale
// (ratio <= 1) it reduces EXACTLY to 2-tap bilinear. Each entry gives the first
// source index and its contiguous, normalized weights.
struct AxisContrib { int i0; std::vector<float> w; };
static std::vector<AxisContrib>
build_resample_(int srcN, int dstN)
{
  std::vector<AxisContrib> c((std::size_t)dstN);
  const double ratio = (double)srcN / (double)dstN;
  const double fscale = std::max(1.0, ratio);   // filter scale, in source px
  for (int o = 0; o < dstN; ++o) {
    const double center = (o + 0.5) * ratio - 0.5;
    const int i0 = (int)std::ceil(center - fscale);
    const int i1 = (int)std::floor(center + fscale);
    AxisContrib& e = c[(std::size_t)o];
    e.i0 = i0;
    double sum = 0.0;
    for (int i = i0; i <= i1; ++i) {
      const double t = std::fabs((i - center) / fscale);
      const double w = t < 1.0 ? (1.0 - t) : 0.0;
      e.w.push_back((float)w);
      sum += w;
    }
    if (sum > 0.0) { for (float& w : e.w) { w = (float)(w / sum); } }
  }
  return c;
}

// A beat's samples where they lie, read as float: U8 0..255, F16 and
// F32 as stored. Reading in place is what keeps an encode from holding
// the picture twice more beside the beat -- a contiguous copy of it,
// and an F16 picture's F32 widening (MEASURED, a 42 MP still: 121 MiB
// and, for F16, 482 MiB).
struct Samples {
  const std::uint8_t* p  = nullptr;
  TensorBeat::DType   dt = TensorBeat::DType::U8;

  float
  operator[](std::size_t i) const
  {
    switch (dt) {
      case TensorBeat::DType::U8: return (float)p[i];
      case TensorBeat::DType::F16:
        return (float)reinterpret_cast<const _Float16*>(p)[i];
      default: return reinterpret_cast<const float*>(p)[i];
    }
  }
};

// The beat's own bytes when it is contiguous; else a contiguous copy,
// kept in `hold` for as long as the samples are read.
Samples
samples_of_(const TensorBeat& tb, AlignedVector<std::uint8_t>* hold)
{
  std::size_t n = 1;
  for (const auto d : tb.shape) { n *= (std::size_t)std::max<int64_t>(0, d); }
  if (tb.is_contiguous() && tb.byte_size() >= n * tb.element_byte_size()) {
    return {static_cast<const std::uint8_t*>(tb.bytes_()), tb.dtype};
  }
  *hold = tb.materialize_contiguous();
  return {hold->data(), tb.dtype};
}

// Produce a normalized f32 [-1,1] planar RGB [3,outH,outW] from the source
// image samples (channel-first [3,sH,sW]: U8 0..255, F16 / F32 as stored).
// When the target differs from the source the picture is scaled to fit with its
// original aspect ratio (anti-aliased separable resample), centered, and the
// leftover border is filled with `pad` (per-channel, already mapped to [-1,1]).
// Same size => straight normalize, no resample.
// `scale`/`offset` map a RAW sample to the VAE's [-1, 1]: the caller
// works them out from the beat's dtype AND its declared range, because
// the dtype alone does not say. See kInputRangeDoc.
// `C` is the source AND destination channel count: 3 for RGB, 4 for an
// RGBA beat feeding an RGBA VAE. `pad` carries C entries.
std::vector<float> normalize_and_fit_(Samples src, float vscale,
                                      float voffset, int C, int sH, int sW,
                                      int outH, int outW, const float* pad);

// The same over a STACKED CLIP: a `[frames, 3, sH, sW]` beat -- what
// `temporal-stack` emits -- becomes f32 `[3][frames][outH][outW]`, the
// layout VaeEncodeRequest documents and every video VAE here reads.
//
// THE TRANSPOSE IS THE POINT. A beat stream is a sequence of pictures,
// each channel-first within itself; a causal video VAE reads one
// CHANNEL's whole time series. Handing it the beat's own order gives a
// clip whose channels rotate frame to frame -- which decodes to
// something colourful and plausible rather than to an error.
std::vector<float>
normalize_clip_(Samples src, float vscale, float voffset, int frames, int sH,
                int sW, int outH, int outW, const float pad[3])
{
  std::vector<float> out((std::size_t)3 * frames * outH * outW);
  const std::size_t in_bytes = (std::size_t)3 * sH * sW *
                               TensorBeat::byte_size_of(src.dt);
  const std::size_t px = (std::size_t)outH * outW;
  for (int f = 0; f < frames; ++f) {
    const std::vector<float> one = normalize_and_fit_(
        {src.p + (std::size_t)f * in_bytes, src.dt}, vscale, voffset, 3, sH,
        sW, outH, outW, pad);
    for (int c = 0; c < 3; ++c) {
      std::memcpy(out.data() + ((std::size_t)c * frames + f) * px,
                  one.data() + (std::size_t)c * px, px * sizeof(float));
    }
  }
  return out;
}

std::vector<float>
normalize_and_fit_(Samples src, float vscale, float voffset, int C, int sH,
                   int sW, int outH, int outW, const float* pad)
{
  auto src_val = [&](int c, int y, int x) -> float {
    const std::size_t idx = ((std::size_t)c * sH + y) * sW + x;
    const float raw = src[idx];
    return raw * vscale + voffset;
  };
  std::vector<float> out((std::size_t)C * outH * outW);
  if (sH == outH && sW == outW) {
    for (int c = 0; c < C; ++c) {
      for (int y = 0; y < outH; ++y) {
        for (int x = 0; x < outW; ++x) {
          out[((std::size_t)c * outH + y) * outW + x] = src_val(c, y, x);
        }
      }
    }
    return out;
  }

  // Aspect-preserving fit + centered placement.
  const double scale = std::min((double)outW / sW, (double)outH / sH);
  const int newW = std::max(1, (int)std::lround(sW * scale));
  const int newH = std::max(1, (int)std::lround(sH * scale));
  const int offX = (outW - newW) / 2;
  const int offY = (outH - newH) / 2;
  for (int c = 0; c < C; ++c) {
    const std::size_t base = (std::size_t)c * outH * outW;
    for (std::size_t i = 0; i < (std::size_t)outH * outW; ++i) {
      out[base + i] = pad[c];
    }
  }
  // RGBA IS RESAMPLED PREMULTIPLIED. Averaging colour and alpha
  // independently pulls the colour of fully transparent pixels into
  // the edge -- a dark halo around everything on an image whose
  // transparent region is black, which is what a generated RGBA
  // picture usually has. Premultiply, resample, and divide back out.
  std::vector<float> pm;
  if (C == 4) {
    pm.resize((std::size_t)4 * sH * sW);
    const std::size_t hw = (std::size_t)sH * sW;
    for (int y = 0; y < sH; ++y) {
      for (int x = 0; x < sW; ++x) {
        const std::size_t i = (std::size_t)y * sW + x;
        const float a01 = (src_val(3, y, x) + 1.0f) * 0.5f;
        for (int c = 0; c < 3; ++c) {
          pm[(std::size_t)c * hw + i] = src_val(c, y, x) * a01;
        }
        pm[(std::size_t)3 * hw + i] = src_val(3, y, x);
      }
    }
  }
  auto tap = [&](int c, int y, int x) -> float {
    if (C == 4) {
      return pm[((std::size_t)c * sH + y) * sW + x];
    }
    return src_val(c, y, x);
  };
  // Separable anti-aliased resample: horizontal (sW -> newW) into a scratch,
  // then vertical (sH -> newH) into the centered output window. The triangle
  // filter's footprint = the downscale ratio, so shrinking a high-res photo no
  // longer aliases fine detail (pleats, hair); an upscale stays 2-tap bilinear.
  const std::vector<AxisContrib> cx = build_resample_(sW, newW);
  const std::vector<AxisContrib> cy = build_resample_(sH, newH);
  std::vector<float> tmp((std::size_t)C * sH * newW);
  for (int c = 0; c < C; ++c) {
    for (int y = 0; y < sH; ++y) {
      for (int ox = 0; ox < newW; ++ox) {
        const AxisContrib& e = cx[(std::size_t)ox];
        float acc = 0.0f;
        for (std::size_t k = 0; k < e.w.size(); ++k) {
          const int sx = std::min(std::max(e.i0 + (int)k, 0), sW - 1);
          acc += e.w[k] * tap(c, y, sx);
        }
        tmp[((std::size_t)c * sH + y) * newW + ox] = acc;
      }
    }
  }
  for (int c = 0; c < C; ++c) {
    for (int oy = 0; oy < newH; ++oy) {
      const AxisContrib& e = cy[(std::size_t)oy];
      for (int ox = 0; ox < newW; ++ox) {
        float acc = 0.0f;
        for (std::size_t k = 0; k < e.w.size(); ++k) {
          const int sy = std::min(std::max(e.i0 + (int)k, 0), sH - 1);
          acc += e.w[k] * tmp[((std::size_t)c * sH + sy) * newW + ox];
        }
        out[((std::size_t)c * outH + (offY + oy)) * outW + (offX + ox)] = acc;
      }
    }
  }
  // ...and back out of premultiplied, over the window that was written.
  if (C == 4) {
    const std::size_t hw = (std::size_t)outH * outW;
    for (int oy = 0; oy < newH; ++oy) {
      for (int ox = 0; ox < newW; ++ox) {
        const std::size_t i =
            (std::size_t)(offY + oy) * outW + (offX + ox);
        const float a01 = (out[3 * hw + i] + 1.0f) * 0.5f;
        if (a01 <= 1e-6f) { continue; }   // nothing to recover
        for (int c = 0; c < 3; ++c) { out[(std::size_t)c * hw + i] /= a01; }
      }
    }
  }
  return out;
}

// Adapt a normalized [-1,1] planar picture between RGB and RGBA.
//
// Both directions are a real request. A 3-channel beat feeding an RGBA
// VAE gets a FULLY OPAQUE alpha (+1 in this range), which is what an
// ordinary photo means. A 4-channel beat feeding an RGB VAE is
// COMPOSITED OVER WHITE rather than truncated, for the same reason
// save-image composites: truncating keeps whatever colour sits under a
// transparent pixel, and on a generated RGBA image that is usually
// black, so the encoder would see a dark halo the picture does not
// have.
std::vector<float>
fit_channels_(std::vector<float> in, int srcC, int dstC, int H, int W)
{
  if (srcC == dstC) { return in; }
  const std::size_t hw = (std::size_t)H * W;
  if (srcC == 3 && dstC == 4) {
    in.resize(4 * hw, 1.0f);          // alpha +1 == fully opaque
    return in;
  }
  if (srcC == 4 && dstC == 3) {
    for (std::size_t i = 0; i < hw; ++i) {
      const float a01 = (in[3 * hw + i] + 1.0f) * 0.5f;
      for (int c = 0; c < 3; ++c) {
        // white is +1 in [-1,1]
        in[(std::size_t)c * hw + i] =
            in[(std::size_t)c * hw + i] * a01 + (1.0f - a01);
      }
    }
    in.resize(3 * hw);
    return in;
  }
  return in;
}

// A beat's picture in the VAE's [-1, 1], laid out [dst_c][frames][H][W]
// -- what every family below uploads.
//
// READ STRAIGHT FROM THE BEAT when it is already the target size: the
// caller writes each value into its device buffer as it comes (`each`).
// Through a float vector only where one has to exist -- a letterbox
// resample, an RGBA picture composited for an RGB VAE, or a caller that
// needs the floats themselves (a registered family's API, `floats`).
// Before, every encode built that vector (4 bytes a sample) and a copy
// of the beat, and held both beside the device copy through the whole
// encode: MEASURED on a 42 MP still, 603 MiB that the decode then
// found still in the footprint.
//
// The values are the vector's to the bit: the same `raw * scale + off`
// per sample, and the opaque alpha fit_channels_ appends is 1.0f.
class Pixels {
public:
  // `src_c`: the channels a frame of the beat carries; `C`: the channels
  // read, its first planes (an RGB VAE reads an RGBA beat's colour, as it
  // always has); `dst_c`: what the VAE takes -- 4 from 3 adds an opaque
  // alpha, 3 from 4 composites over white (fit_channels_).
  Pixels(Samples s, float scale, float off, bool stacked, int frames,
         int src_c, int C, int dst_c, int sH, int sW, int H, int W,
         const float* pad)
    : _s(s), _scale(scale), _off(off), _stacked(stacked), _frames(frames),
      _src_c(src_c), _C(C), _dst_c(dst_c), _sH(sH), _sW(sW), _H(H), _W(W),
      _pad(pad)
  {
  }

  // Whether `each` reads the beat in place: no resample, and no channel
  // adaptation but the opaque alpha. VPIPE_VAE_ENCODE_VIA_FLOATS=1 is
  // the A/B: every picture through the float vector, as before (read
  // per call, so one process can run both).
  static bool
  in_place(int C, int dst_c, int sH, int sW, int H, int W)
  {
    const char* e = std::getenv("VPIPE_VAE_ENCODE_VIA_FLOATS");
    if (e != nullptr && e[0] == '1') { return false; }
    return sH == H && sW == W && (dst_c == C || (C == 3 && dst_c == 4));
  }
  bool direct() const { return in_place(_C, _dst_c, _sH, _sW, _H, _W); }

  // put(c, k, v) for every sample k of [dst_c][frames][H][W], in order;
  // c is k's channel.
  template <class Put>
  void
  each(Put&& put)
  {
    const std::size_t px = (std::size_t)_H * _W;
    if (!direct()) {
      const std::vector<float>& v = floats();
      const std::size_t span = (std::size_t)_frames * px;
      for (int c = 0; c < _dst_c; ++c) {
        for (std::size_t i = 0; i < span; ++i) {
          const std::size_t k = (std::size_t)c * span + i;
          put(c, k, v[k]);
        }
      }
      return;
    }
    for (int c = 0; c < _dst_c; ++c) {
      for (int f = 0; f < _frames; ++f) {
        const std::size_t d0 = ((std::size_t)c * _frames + f) * px;
        if (c >= _C) {                     // fit_channels_' opaque alpha
          for (std::size_t i = 0; i < px; ++i) { put(c, d0 + i, 1.0f); }
          continue;
        }
        const std::size_t s0 = ((std::size_t)f * _src_c + c) * px;
        switch (_s.dt) {
          case TensorBeat::DType::U8: {
            const std::uint8_t* q = _s.p + s0;
            for (std::size_t i = 0; i < px; ++i) {
              const float raw = (float)q[i];
              put(c, d0 + i, raw * _scale + _off);
            }
            break;
          }
          case TensorBeat::DType::F16: {
            const auto* q = reinterpret_cast<const _Float16*>(_s.p) + s0;
            for (std::size_t i = 0; i < px; ++i) {
              const float raw = (float)q[i];
              put(c, d0 + i, raw * _scale + _off);
            }
            break;
          }
          default: {
            const auto* q = reinterpret_cast<const float*>(_s.p) + s0;
            for (std::size_t i = 0; i < px; ++i) {
              const float raw = q[i];
              put(c, d0 + i, raw * _scale + _off);
            }
            break;
          }
        }
      }
    }
  }

  // The floats themselves, [dst_c][frames][H][W], built once.
  const std::vector<float>&
  floats()
  {
    if (_built) { return _v; }
    _built = true;
    _v = _stacked
             ? normalize_clip_(_s, _scale, _off, _frames, _sH, _sW, _H, _W,
                               _pad)
             : fit_channels_(normalize_and_fit_(_s, _scale, _off, _C, _sH,
                                                _sW, _H, _W, _pad),
                             _C, _dst_c, _H, _W);
    return _v;
  }

  // The most a float vector holds while it is built -- `floats`, and
  // `each` off the direct path -- beside the beat: the picture at 4
  // bytes a sample, a clip's frame in turn, the resample's row pass and
  // an RGBA picture premultiplied, a 3-to-4 widening's new vector beside
  // its old. A bound for the plan, so it adds what may coexist.
  static std::size_t
  float_bytes(bool stacked, int frames, int C, int dst_c, int sH, int sW,
              int H, int W)
  {
    const std::size_t px = (std::size_t)H * W;
    std::size_t b = (std::size_t)std::max(C, dst_c) * frames * px * 4;
    if (stacked) { b += (std::size_t)3 * px * 4; }   // a frame in turn
    if (sH != H || sW != W) {
      const double s = std::min((double)W / sW, (double)H / sH);
      const int nw = std::max(1, (int)std::lround(sW * s));
      b += (std::size_t)C * sH * nw * 4;              // the row pass
      if (C == 4) { b += (std::size_t)4 * sH * sW * 4; }
    }
    if (C == 3 && dst_c == 4) { b += (std::size_t)3 * px * 4; }
    return b;
  }

private:
  Samples      _s;
  float        _scale, _off;
  bool         _stacked;
  int          _frames, _src_c, _C, _dst_c, _sH, _sW, _H, _W;
  const float* _pad;
  bool               _built = false;
  std::vector<float> _v;
};

}  // namespace

Job
VaeEncodeStage::process(RuntimeContext& ctx)
{
  // Latch the shared model (iport1) once -- a model-select source overrides the
  // hf_dir config -- then lazily load the VAE before the first encode.
  if (!_model_latched && ctx.num_iports() > kModelPort &&
      ctx.iport_connected(kModelPort)) {
    auto mb = co_await ctx.read(kModelPort);
    _model_latched = true;
    if (const auto* mfd =
            mb ? dynamic_cast<const FlexDataPayload*>(mb.get()) : nullptr) {
      // Records the selection only -- the weights still wait for an
      // actual image, so a model-select beat alone never loads anything.
      apply_model_select_beat(mfd->data, _hf_dir);
    }
  }
  // Two picture inputs: `image`, one per beat, and `images`, a list. A
  // graph wires one of them; one that wires both is served in arrival
  // order, and ends when both have.
  const bool one  = ctx.iport_connected(0);
  const bool many = (int)ctx.num_iports() > (int)kImagesPort &&
                    ctx.iport_connected(kImagesPort);
  unsigned port = (many && !one) ? kImagesPort : 0u;
  if (one && many) {
    std::vector<unsigned> live;
    if (!ctx.eos(0)) { live.push_back(0); }
    if (!ctx.eos(kImagesPort)) { live.push_back(kImagesPort); }
    if (live.empty()) { ctx.signal_done(); co_return; }
    if (live.size() == 2) { co_await ctx.read_any(live); }
    port = (live.size() == 1 || ctx.backlog(0) > 0 || ctx.eos(0))
               ? live[0] : kImagesPort;
  }
  auto in = co_await ctx.read(port);
  if (!in) {
    // THE END OF A BATCH: a dataset's pictures held the VAE across the
    // series. Now it goes, whatever the idle policy says: what follows a
    // batch is a trainer that runs for hours beside it.
    if (_batch && !_unloaded) { unload_vae_(); }
    // Upstream EOS -> close the oports -- unless the OTHER input is still
    // open, in which case the next call reads it.
    if (!(one && many)) { ctx.signal_done(); }
    co_return;
  }

  if (port == kImagesPort) {
    const auto* lp = dynamic_cast<const TensorListPayload*>(in.get());
    if (lp == nullptr) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): `images` expects a list of pictures, got "
          "{}; skipping", this->id(), in->describe()));
      co_return;
    }
    auto out = std::make_unique<TensorListPayload>();
    out->sideband = lp->sideband;
    for (std::size_t i = 0; i < lp->items.size(); ++i) {
      const TensorBeat& item = lp->items[i];
      std::string what = "images[" + std::to_string(i) + "] (" +
                         item.dtype_name() + " [";
      for (std::size_t d = 0; d < item.shape.size(); ++d) {
        what += (d ? "," : "") + std::to_string(item.shape[d]);
      }
      what += "])";
      auto lat = encode_one_(item, what);
      if (!lat) {
        // The whole list or none of it: a shorter one would pair the
        // wrong latent with every later picture the conditioner sees.
        session()->warn(fmt(
            "VaeEncodeStage('{}'): images[{}] could not be encoded; "
            "emitting no `latents` for this list of {}", this->id(), i,
            lp->items.size()));
        co_return;
      }
      // `item` is still the list's (encode_one_ was given no release).
      carry_placement_(item.shape.size() == 3, item.sideband, *lat);
      out->items.push_back(std::move(static_cast<TensorBeat&>(*lat)));
    }
    if (_unload_idle) { unload_vae_(); }
    co_await ctx.write(kLatentsPort, std::move(out));
    co_return;
  }

  const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
  if (tb == nullptr) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): `image` expects a picture, got {}; skipping",
        this->id(), in->describe()));
    co_return;
  }
  // A picture of a SERIES (a training dataset) holds the VAE until the
  // series ends: the next picture is certain.
  if (tb->sideband.is_object()) {
    FlexData sb = tb->sideband;       // as_object() is a view: keep it
    auto so = sb.as_object();
    if (so.contains(beat::kBatch) && so.at(beat::kBatch).as_bool(false)) {
      _batch = true;
    }
  }
  // The picture goes once its pixels are in the buffer the VAE encodes
  // from (encode_one_'s `release`): it had been held through the whole
  // encode beside that copy -- a 42 MP still's 121 MiB for 3.5 minutes.
  // What is read of it afterwards is taken first; `tb` dangles after.
  const bool still = tb->shape.size() == 3;
  FlexData in_sb = tb->sideband;
  // MiniMax-H3's inpaint mask, one beat a clip; the last held once the
  // port ends (one mask serving every clip).
  if ((int)ctx.num_iports() > (int)kMaskPort &&
      ctx.iport_connected(kMaskPort) && !ctx.eos(kMaskPort)) {
    if (auto mb = co_await ctx.read(kMaskPort)) { _mask_beat = std::move(mb); }
  }
  const auto* mask =
      _mask_beat ? dynamic_cast<const TensorBeatPayload*>(_mask_beat.get())
                 : nullptr;
  if (_mask_beat && mask == nullptr) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): `mask` expects a picture or a clip, got {}; "
        "encoding without it", this->id(), _mask_beat->describe()));
  }
  auto out = encode_one_(*tb, in->describe(), [&in] { in.reset(); }, mask);
  tb = nullptr;
  if (mask != nullptr && _family != "minimax-h3" && !_mask_ignored_said) {
    _mask_ignored_said = true;
    session()->warn(fmt(
        "VaeEncodeStage('{}'): `mask` is MiniMax-H3's inpaint condition; "
        "this is a {} VAE -- the mask is IGNORED", this->id(), _family));
  }
  if (!out) { co_return; }
  carry_placement_(still, in_sb, *out);
  if (_unload_idle && !_batch) { unload_vae_(); }
  co_await ctx.write(0, std::move(out));
}

void
VaeEncodeStage::carry_placement_(bool still, const FlexData& in_sideband,
                                 TensorBeatPayload& out) const
{
  if (!still || (_target_w > 0 && _target_h > 0) ||
      !in_sideband.is_object()) {
    return;
  }
  FlexData sb = in_sideband;             // as_object() is a view: keep it
  auto so = sb.as_object();
  for (std::string_view k : {sideband::kCropBox, sideband::kResizeTo,
                             sideband::kResizeFilter}) {
    if (!so.contains(k)) { continue; }
    if (!out.sideband.is_object()) {
      out.sideband = FlexData::make_object();
    }
    out.sideband.as_object().insert_or_assign(k, so.at(k));
  }
}

// One picture (or clip) -> one latent, through whichever family the
// checkpoint resolved to; null, having said why, when it cannot be.
// `what` names the input in that message.
std::unique_ptr<TensorBeatPayload>
VaeEncodeStage::encode_one_(const TensorBeat& in_tb, const std::string& what,
                            const std::function<void()>& release,
                            const TensorBeat* mask)
{
  const TensorBeat* tbp = &in_tb;
  // WHAT ARRIVED IS SAID BY THE RANK, the same convention
  // `video-ref-encoder` states on its own reference ports: `[3,H,W]` is
  // one picture and `[frames,3,H,W]` is a clip -- which also settles the
  // case a still cannot, since a one-frame clip is `[1,3,H,W]` and a
  // still is `[3,H,W]`.
  //
  // `temporal-stack` emits the second, and emits it UNTAGGED because the
  // same stage stacks audio. So the rank is the only thing that can
  // decide here, and it has to be checked rather than assumed: a clip
  // fed to a branch expecting a picture reads the frame count as a
  // height.
  const bool stacked =
      tbp != nullptr && tbp->shape.size() == 4 && tbp->shape[1] == 3;
  const int in_frames = stacked ? (int)tbp->shape[0] : 1;
  // RGBA IS A PICTURE TOO. Qwen-Image-2.1's VAE takes four channels,
  // and load-image emits them under `alpha: keep`.
  const bool single = tbp != nullptr && tbp->shape.size() == 3
                      && (tbp->shape[0] == 3 || tbp->shape[0] == 4);
  if (tbp == nullptr || (!stacked && !single) || in_frames <= 0 ||
      (tbp->dtype != TensorBeat::DType::U8 &&
       tbp->dtype != TensorBeat::DType::F16 &&
       tbp->dtype != TensorBeat::DType::F32)) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): expected a U8/f16/f32 RGB [3,H,W] or RGBA "
        "[4,H,W] picture, or a [frames,3,H,W] clip (what temporal-stack "
        "emits), got {}; skipping",
        this->id(), what));
    return nullptr;
  }
  // The source picture's size, wherever the rank put it.
  const int src_h = (int)tbp->shape[stacked ? 2 : 1];
  const int src_w = (int)tbp->shape[stacked ? 3 : 2];
  // An F16 picture is 0..1 by its own convention (common/beat-keys.h:
  // load-image, avf-load-video and vae-decode all emit it that way), so
  // it is read as `unit` whatever `input_range` says -- that key exists
  // for F32, whose range the dtype does not settle. A linear picture's
  // values above 1 go through as they are; the VAE was trained on 0..1.
  // Read in place (Samples), as U8 and F32 are: it was widened to an F32
  // copy of the picture here, held through the encode.
  const bool src_f16 = tbp->dtype == TensorBeat::DType::F16;
  // U8 is unambiguous -- 0..255 -- and F16 is 0..1, so only F32 consults
  // `input_range`.
  const bool src_u8 = tbp->dtype == TensorBeat::DType::U8;
  const float in_scale = src_u8 ? 2.0f / 255.0f
                       : src_f16 ? 2.0f : _f32_scale;
  const float in_off   = src_u8 || src_f16 ? -1.0f : _f32_offset;
  // THIS is where the encoder's weights are read: a real reference image
  // has arrived, so they will actually be used. Idempotent after the
  // first beat.
  ensure_loaded_();
  // A previous beat may have dropped the encoder to leave the DiT room.
  if (_unloaded) { reload_vae_(); }
  // The beat's samples, read where they lie (a strided beat is copied
  // into `hold`), and the hand-back once every family below has its
  // pixels in the buffer it encodes from: from there the picture is not
  // read again, and it was held through the whole encode.
  AlignedVector<std::uint8_t> hold;
  const Samples smp = samples_of_(*tbp, &hold);
  auto let_go = [&] {
    hold = AlignedVector<std::uint8_t>();
    if (release) { release(); }
  };

  // ---- an out-of-tree family (VaeModelRegistry) ------------------------
  //
  // Ahead of every built-in branch, matching the order ensure_loaded_
  // resolved them in. The family owns its own geometry, so this publishes
  // the shape the encoder REPORTS rather than one predicted here -- an
  // encoder that mispredicts its own latent should produce a confusing
  // log, not a mislabelled beat.
  if (_plugin_enc) {
    const int sH = src_h, sW = src_w;
    if (sH <= 0 || sW <= 0) { return nullptr; }
    const bool resize = _target_w > 0 && _target_h > 0;
    const int H = resize ? _target_h : sH;
    const int W = resize ? _target_w : sW;
    const float pad[3] = {
      (float)_pad_r / 255.0f * 2.0f - 1.0f,
      (float)_pad_g / 255.0f * 2.0f - 1.0f,
      (float)_pad_b / 255.0f * 2.0f - 1.0f,
    };
    // ONE ENCODE OF THE WHOLE CLIP, never a frame at a time. These VAEs
    // are causal and compress time, so frames encoded separately and
    // concatenated are a DIFFERENT tensor from one encode of the same
    // frames -- the request carries `frames` for exactly this reason.
    // The family's API takes floats, so this one path keeps the vector.
    Pixels pix(smp, in_scale, in_off, stacked, in_frames, 3, 3, 3, sH, sW,
               H, W, pad);
    // ...and the encoder's own working set, where its family says.
    revise_scratch_(Pixels::float_bytes(stacked, in_frames, 3, 3, sH, sW,
                                        H, W) +
                    encode_working_(_vae_family,
                                    resolve_model_dir(session(), _hf_dir),
                                    in_frames, H, W));
    const std::vector<float>& norm = pix.floats();
    let_go();

    genai::VaeEncodeRequest req;
    req.accel = &_accel;
    // ALWAYS INSTALLED, even though nothing is named yet: a
    // family that had to guard every lookup would eventually
    // forget one, and calling an empty std::function throws.
    req.input =
        [](std::string_view, genai::NamedTensor*) { return false; };

    req.pixels = norm.data();
    req.frames = in_frames;
    req.height = H;
    req.width  = W;
    std::vector<float> lat;
    std::vector<int> lshape;
    std::string eerr;
    bool ok = false;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin, (std::uint64_t)H * W);
      ok = _plugin_enc->encode(req, &lat, &lshape, &eerr);
    }
    if (!ok || lat.empty() || lshape.empty()) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): the {} encoder produced nothing ({}); "
          "skipping", this->id(), _family,
          eerr.empty() ? "no reason given" : eerr));
      return nullptr;
    }
    std::size_t want = 1;
    for (int d : lshape) { want *= (std::size_t)std::max(0, d); }
    if (want != lat.size()) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): the {} encoder returned {} values for a "
          "shape holding {}; skipping", this->id(), _family, lat.size(),
          want));
      return nullptr;
    }
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::F32;
    out->shape.assign(lshape.begin(), lshape.end());
    out->resize_contiguous(lat.size());
    std::memcpy(out->as_f32(), lat.data(), lat.size() * sizeof(float));
    ++_latents_emitted;
    std::string dims;
    for (std::size_t i = 0; i < lshape.size(); ++i) {
      dims += (i ? ", " : "") + std::to_string(lshape[i]);
    }
    session()->log_debug(fmt(
        "VaeEncodeStage('{}'): {} latent #{} [{}] from {} [3, {}, {}]{}",
        this->id(), _family, _latents_emitted, dims,
        stacked ? std::to_string(in_frames) + " frames of" : "one",
        H, W, resize ? " (letterbox)" : ""));
    // THROUGH unload_vae_(), like every built-in branch below -- NOT the
    // family's release_idle(). That is the soft lever the interface
    // reserves for a manager reclaim, and a family may implement it as a
    // drop it cannot come back from (LTX-2.5's resets its encoder). The
    // stage then held a hollow encoder with `_unloaded` never set, so
    // nothing reloaded it and every beat after the first failed with
    // "the encoder was released" -- a clip stacked into groups encoded
    // its first group and nothing else. unload_vae_() destroys the
    // encoder and marks it, and the next beat's reload_vae_() builds a
    // fresh one.
    return out;
  }

  // ---- 2D AutoencoderKL: encode to [dit_channels, H/px, W/px] with px =
  // 8*patch -- 16 on FLUX.2 (8x VAE + 2x patch), 8 on the plain FLUX.1 VAE
  // Boogu uses. The multiple-of-16 requirement holds for both: Boogu's DiT
  // patches its H/8 latent 2x2, so the pixel dims still have to be even
  // multiples of 8, and its own image processor uses vae_scale_factor 16. ----
  if (_family == "flux2") {
  // An IMAGE VAE has no time axis, so a clip is a request it cannot
  // answer. Refused rather than quietly encoding frame 0: a graph that
  // stacked frames meant to encode a clip, and getting one picture back
  // would be wrong in a way only the output shape reveals.
  if (stacked) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): a {}-frame clip arrived but the {} VAE is an "
        "IMAGE encoder with no time axis; wire the frames without "
        "temporal-stack, or use a video VAE. Skipping",
        this->id(), in_frames, _family));
    return nullptr;
  }
    if (!_flux2_vae) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): AutoencoderKL encoder not loaded; skipping",
          this->id()));
      return nullptr;
    }
    const int sH = src_h, sW = src_w;
    if (sH <= 0 || sW <= 0) { return nullptr; }
    const bool resize = _target_w > 0 && _target_h > 0;
    const int H = resize ? _target_h : sH;
    const int W = resize ? _target_w : sW;
    if (!resize && ((H % 16) != 0 || (W % 16) != 0)) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): image [{}x{}] must be a positive "
          "multiple of 16 (or set target_width/height); skipping", this->id(),
          sW, sH));
      return nullptr;
    }
    auto* mc = session()->services()->metal_compute();
    const float pad[3] = {
      (float)_pad_r / 255.0f * 2.0f - 1.0f,
      (float)_pad_g / 255.0f * 2.0f - 1.0f,
      (float)_pad_b / 255.0f * 2.0f - 1.0f,
    };
    const std::size_t n = (std::size_t)3 * H * W;
    // The upload, the f16 latent and its f32 beat -- and the encoder's
    // own working set, which at full resolution is three planes of 128
    // channels (9.4 GB at 12 MP: the encode is not tiled).
    const int lpx = 8 * _flux2_vae->config().patch;
    revise_scratch_(
        n * 2 +
        (Pixels::in_place(3, 3, sH, sW, H, W)
             ? 0 : Pixels::float_bytes(false, 1, 3, 3, sH, sW, H, W)) +
        (std::size_t)_flux2_vae->config().dit_channels() * (H / lpx) *
            (W / lpx) * 6 +
        _flux2_vae->encode_peak_bytes(H, W));
    metal_compute::SharedBuffer imgbuf = mc->make_shared_buffer(n * 2);
    if (imgbuf.empty()) { return nullptr; }
    {
      Pixels pix(smp, in_scale, in_off, false, 1, (int)tbp->shape[0], 3, 3,
                 sH, sW, H, W, pad);
      auto* d = static_cast<_Float16*>(imgbuf.contents());
      pix.each([d](int, std::size_t k, float v) { d[k] = (_Float16)v; });
    }
    let_go();
    metal_compute::SharedBuffer lat;
    {   // LLM-lane perf event: one VAE encode per reference image.
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin, (std::uint64_t)H * W);
      lat = _flux2_vae->encode(imgbuf, H, W);
    }
    if (lat.empty()) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): AutoencoderKL encode failed; skipping",
          this->id()));
      return nullptr;
    }
    const int Cdit = _flux2_vae->config().dit_channels();
    // Pixels per latent cell: 8x conv trunk times the patch factor (2 on
    // AutoencoderKLFlux2, 1 on the plain AutoencoderKL Boogu uses).
    const int px = 8 * _flux2_vae->config().patch;
    const int lh = H / px, lw = W / px;
    const std::size_t nz = (std::size_t)Cdit * lh * lw;
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::F32;
    out->shape = {Cdit, lh, lw};
    out->resize_contiguous(nz);
    const auto* lp = static_cast<const _Float16*>(lat.contents());
    float* op = out->as_f32();
    for (std::size_t i = 0; i < nz; ++i) { op[i] = (float)lp[i]; }
    ++_latents_emitted;
    session()->log_debug(fmt(
        "VaeEncodeStage('{}'): AutoencoderKL encoded latent #{} [{}, {}, {}]",
        this->id(), _latents_emitted, Cdit, lh, lw));
    return out;
  }

  // ---- Wan video VAE: the IMAGE-TO-VIDEO conditioning latent ---------
  // The reference does not encode the conditioning image on its own. It
  // builds a clip -- the image followed by `frames - 1` blank frames --
  // and encodes THAT, because the VAE's causal temporal convolutions mix
  // each output frame with its two predecessors. A 1-frame encode is a
  // different tensor, and the DiT would be conditioned on something it was
  // never trained against.
  // ---- MiniMax-H3: one KEYFRAME anchor ------------------------------
  // FL2VA conditions on real encoded frames rather than on a masked
  // blank clip the way Wan's i2v does, so this encodes the image ALONE
  // and emits a one-latent-frame anchor. The packing convention
  // downstream is "one latent frame = one anchor", so a two-frame beat
  // is a first-AND-last request; this stage sees one image and emits
  // one.
  if (_family == "minimax-h3") {
    if (!_h3_vae) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): MiniMax-H3 VAE not loaded; skipping",
          this->id()));
      return nullptr;
    }
    const auto& vc = _h3_vae->config();
    const int sH = src_h, sW = src_w;
    const bool rs = _target_w > 0 && _target_h > 0;
    const int H = rs ? _target_h : sH;
    const int W = rs ? _target_w : sW;
    if (H <= 0 || W <= 0 || (H % vc.patch) != 0 || (W % vc.patch) != 0) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): image [{}x{}] must be a positive multiple of "
          "{} (or set target_width/target_height); skipping", this->id(), sW,
          sH, vc.patch));
      return nullptr;
    }
    auto* mc = session()->services()->metal_compute();
    const float pad[3] = {
      (float)_pad_r / 255.0f * 2.0f - 1.0f,
      (float)_pad_g / 255.0f * 2.0f - 1.0f,
      (float)_pad_b / 255.0f * 2.0f - 1.0f,
    };
    // AN INPAINT MASK (the `mask` port; a ControlNet's inpaint condition):
    // binary at the clip's frames and size, 1 where the clip is to be
    // regenerated. Fitted as the release fits it -- against the clip
    // encoded at its OWN size: a letterbox to target_width / height would
    // move the clip under a mask stretched to it.
    std::vector<std::uint8_t> mbin;
    if (mask != nullptr) {
      const bool r4 = mask->shape.size() == 4;
      const int mf = r4 ? (int)mask->shape[0] : 1;
      const int mc_ = (int)mask->shape[r4 ? 1 : 0];
      const int mh = mask->shape.size() >= 3 ? (int)mask->shape[r4 ? 2 : 1]
                                             : 0;
      const int mw = mask->shape.size() >= 3 ? (int)mask->shape[r4 ? 3 : 2]
                                             : 0;
      const bool dt_ok = mask->dtype == TensorBeat::DType::U8 ||
                         mask->dtype == TensorBeat::DType::F16 ||
                         mask->dtype == TensorBeat::DType::F32;
      if (!stacked) {
        session()->warn(fmt(
            "VaeEncodeStage('{}'): an inpaint `mask` is for a CLIP "
            "([frames,3,H,W]); a picture arrived -- skipping", this->id()));
        return nullptr;
      }
      if (rs && (sH != H || sW != W)) {
        session()->warn(fmt(
            "VaeEncodeStage('{}'): an inpaint `mask` needs the clip encoded "
            "at its own size; target_width/height letterbox it from {}x{} "
            "to {}x{} -- resize it upstream (image-resample) instead; "
            "skipping", this->id(), sW, sH, W, H));
        return nullptr;
      }
      if ((mask->shape.size() != 3 && !r4) || mf <= 0 || mc_ <= 0 ||
          mc_ > 4 || mh <= 0 || mw <= 0 || !dt_ok) {
        session()->warn(fmt(
            "VaeEncodeStage('{}'): `mask` must be a U8/f16/f32 clip "
            "[frames,C,H,W] or picture [C,H,W]; skipping", this->id()));
        return nullptr;
      }
      AlignedVector<std::uint8_t> mhold;
      const Samples ms = samples_of_(*mask, &mhold);
      // Above half the range, as the pixels are read: U8 0..255, F16
      // 0..1, F32 per `input_range` (its value mapped to [-1, 1] > 0).
      const bool mu8 = mask->dtype == TensorBeat::DType::U8;
      const bool mf16 = mask->dtype == TensorBeat::DType::F16;
      const float msc = mu8 ? 2.0f / 255.0f : mf16 ? 2.0f : _f32_scale;
      const float mof = mu8 || mf16 ? -1.0f : _f32_offset;
      const std::size_t mplane = (std::size_t)mh * mw;
      std::vector<std::uint8_t> src((std::size_t)mf * mplane);
      for (int f = 0; f < mf; ++f) {
        const std::size_t s0 = (std::size_t)f * mc_ * mplane;   // channel 0
        for (std::size_t i = 0; i < mplane; ++i) {
          src[(std::size_t)f * mplane + i] =
              ms[s0 + i] * msc + mof > 0.0f ? 1 : 0;
        }
      }
      mbin = genai::minimax_h3::control::fit_mask(src.data(), mf, mh, mw,
                                                  in_frames, H, W);
      if (mbin.empty()) { return nullptr; }
    }
    // A CLIP IS ENCODED AS A CLIP, in one call. This VAE is causal, so
    // frames encoded one at a time and concatenated are a different
    // tensor -- which is also why `encode_video` has always taken a
    // frame count here even when the count was 1.
    const std::size_t plane = (std::size_t)H * W;
    {
      // The upload, the bf16 moments and the f32 latent beat, and the
      // posterior's noise where a clip samples it.
      const std::size_t vox = (std::size_t)_h3_vae->encoded_frames(
                                  in_frames) * (H / vc.patch) *
                              (W / vc.patch);
      revise_scratch_(
          (std::size_t)3 * in_frames * plane * 2 +
          (Pixels::in_place(3, 3, sH, sW, H, W)
               ? 0 : Pixels::float_bytes(stacked, in_frames, 3, 3, sH, sW,
                                         H, W)) +
          (std::size_t)vc.z_channels * vox *
              (8 + (_posterior_sample && stacked ? 4 : 0)) +
          // An inpaint mask: the binary clip, the visibility map's two
          // passes and its channel of the latent.
          (mbin.empty() ? 0
                        : mbin.size() + (std::size_t)in_frames * H *
                                            (W / vc.patch) * 4 +
                              vox * 8));
    }
    metal_compute::SharedBuffer frame =
        mc->make_shared_buffer((std::size_t)3 * in_frames * plane * 2);
    if (frame.empty()) { return nullptr; }
    {
      Pixels pix(smp, in_scale, in_off, stacked, in_frames,
                 stacked ? 3 : (int)tbp->shape[0], 3, 3, sH, sW, H, W,
                 pad);
      auto* d = static_cast<std::uint16_t*>(frame.contents());
      // This VAE's pixel space is IMAGENET-NORMALIZED, not [-1, 1]:
      // the reference encoder's first act is `(x + 1)/2` then
      // `(. - mean)/std`. The pixels only get as far as [-1, 1], so
      // without this the encoder sees an input ~4.4x too wide and the
      // anchor latent it produces is wrong. vae-decode undoes exactly
      // this on the way out.
      // The pixels are [3][frames][H][W] and the mean/std are PER
      // CHANNEL, so the whole of one channel's time series takes the
      // same pair.
      // An inpaint mask zeroes the masked samples AFTER the
      // normalization -- the release's post_norm, its holes at 0, the
      // dataset's mean colour -- or, pre_norm, BEFORE it: the sample
      // taken as black (-1 here, 0 in [0, 1]) and normalized as any.
      const std::uint8_t* mk = mbin.empty() ? nullptr : mbin.data();
      const std::size_t span = (std::size_t)in_frames * plane;
      const bool pre = _mask_pre_norm;
      pix.each([d, mk, span, pre](int c, std::size_t k, float x) {
        const float pm = kImagenetMean[c], ps = kImagenetStd[c];
        const bool hole = mk != nullptr && mk[k % span] != 0;
        if (hole && pre) { x = -1.0f; }
        const float v = hole && !pre ? 0.0f
                                     : ((x + 1.0f) * 0.5f - pm) / ps;
        std::uint32_t u;
        std::memcpy(&u, &v, 4);
        d[k] = (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
      });
    }
    let_go();
    int lf = 0;
    std::string eerr;
    metal_compute::SharedBuffer mom;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin,
                         (std::uint64_t)in_frames * H * W);
      mom = _h3_vae->encode_video(frame, in_frames, H, W, &lf, &eerr);
    }
    if (mom.empty() || lf <= 0) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): {} encode failed ({}); skipping",
          this->id(), stacked ? "clip" : "keyframe",
          eerr.empty() ? "unknown error" : eerr));
      return nullptr;
    }
    // The MEAN half of the moments, then WHITENED into the normalized
    // space the DiT generates in -- the same transform vae-decode
    // undoes. Sampling the posterior instead would put noise into an
    // anchor whose whole job is to be exact -- so a clip samples only
    // when asked (`posterior: sample`, a draft for a refine).
    const int Cz = vc.z_channels;
    const int lh = H / vc.patch, lw = W / vc.patch;
    const std::size_t vox = (std::size_t)lf * lh * lw;
    // diffusers' DiagonalGaussianDistribution over the moments [mean |
    // logvar]: std = exp(0.5 clamp(logvar, -30, 20)), noise from torch's
    // CPU generator for the whole [1, z, T, H, W] (randn_tensor draws on
    // the CPU when the generator is).
    std::vector<float> noise;
    // An inpaint condition is the posterior's MODE, as the release takes
    // it, whatever `posterior` says.
    if (_posterior_sample && stacked && mbin.empty()) {
      genai::TorchCpuRandn g(_posterior_seed);
      noise = g.randn((std::size_t)Cz * vox);
      if (noise.empty()) {
        session()->warn(fmt("VaeEncodeStage('{}'): the posterior noise "
                            "could not be drawn; taking the mean",
                            this->id()));
      }
    }
    // With a mask the beat is the INPAINT CONDITION: the visibility map
    // trilinear(1 - mask) on the latent grid, then the masked latent.
    std::vector<float> vis;
    if (!mbin.empty()) {
      vis = genai::minimax_h3::control::visibility_map(
          mbin.data(), in_frames, H, W, lf, lh, lw);
      mbin = std::vector<std::uint8_t>();
      if (vis.size() != vox) { return nullptr; }
    }
    const int c0 = vis.empty() ? 0 : 1;
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::F32;
    out->shape = {c0 + Cz, lf, lh, lw};
    out->resize_contiguous((std::size_t)(c0 + Cz) * vox);
    const auto* mp = static_cast<const std::uint16_t*>(mom.contents());
    float* op = out->as_f32();
    if (c0 > 0) {
      std::memcpy(op, vis.data(), vox * sizeof(float));
      vis = std::vector<float>();
      op += vox;
    }
    const bool whiten = (int)vc.latents_mean.size() == Cz &&
                        (int)vc.latents_std.size() == Cz;
    for (int c = 0; c < Cz; ++c) {
      const float mu = whiten ? vc.latents_mean[(std::size_t)c] : 0.0f;
      const float sd = whiten ? vc.latents_std[(std::size_t)c] : 1.0f;
      for (std::size_t i = 0; i < vox; ++i) {
        const std::size_t k = (std::size_t)c * vox + i;
        const std::uint32_t u = (std::uint32_t)mp[k] << 16;
        float x;
        std::memcpy(&x, &u, 4);
        if (!noise.empty()) {
          const std::uint32_t ul =
              (std::uint32_t)mp[(std::size_t)Cz * vox + k] << 16;
          float lv;
          std::memcpy(&lv, &ul, 4);
          lv = std::min(std::max(lv, -30.0f), 20.0f);
          x = x + std::exp(0.5f * lv) * noise[k];
        }
        op[k] = sd != 0.0f ? (x - mu) / sd : (x - mu);
      }
    }
    FlexData sb = FlexData::make_object();
    // "first" is a claim about ONE keyframe -- the downstream packing
    // convention is "one latent frame = one anchor" -- so a clip must
    // not make it. It says `clip` instead, and the frame count with it.
    sb.as_object().insert_or_assign(
        "anchors", FlexData::make_string(stacked ? "clip" : "first"));
    if (stacked) {
      sb.as_object().insert_or_assign(
          sideband::kFrames, FlexData::make_int((std::int64_t)in_frames));
    }
    if (c0 > 0) {
      sb.as_object().insert_or_assign(
          genai::minimax_h3::control::kInpaintConditionKey,
          FlexData::make_bool(true));
      sb.as_object().insert_or_assign(
          genai::minimax_h3::control::kMaskedPixelsKey,
          FlexData::make_string(_mask_pre_norm ? "pre_norm" : "post_norm"));
    }
    out->sideband = std::move(sb);
    session()->log_debug(fmt(
        "VaeEncodeStage('{}'): {} [{}x{}] -> latent [{}, {}, {}, {}]",
        this->id(),
        stacked ? std::to_string(in_frames) + "-frame clip" : "keyframe",
        W, H, Cz, lf, lh, lw));
    ++_latents_emitted;
    // Before the write, as every other family here does it. This branch
    // was the one that did not, and MiniMax-H3 is the worst family to
    // miss: its video VAE is 5.2 GB, and a first-last-frame graph
    // encodes its two keyframes FIRST -- so the encoder stayed held for
    // the entire denoise, on exactly the run that had least room for it.
    return out;
  }

  if (_family == "wan") {
    if (!_wan_vae || !_wan_vae->has_encoder()) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): Wan VAE encoder not loaded; skipping",
          this->id()));
      return nullptr;
    }
    const int sH = src_h, sW = src_w;
    const bool rs = _target_w > 0 && _target_h > 0;
    const int H = rs ? _target_h : sH;
    const int W = rs ? _target_w : sW;
    if (H <= 0 || W <= 0 || (H % 8) != 0 || (W % 8) != 0) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): image [{}x{}] must be a positive multiple of "
          "8 (or set target_width/target_height); skipping", this->id(), sW,
          sH));
      return nullptr;
    }
    // Round UP to what the chunking can represent, the same rule and the
    // same one line of arithmetic generate-video applies. Both stages have
    // to reach the SAME number: this clip's latent is concatenated
    // channel-wise onto a noise latent shaped from the DiT stage's own
    // `frames`, so if only one of them rounded, i2v would degrade to t2v
    // on a shape mismatch -- with a warning about the latent, naming
    // neither the frame count nor the stage that changed it.
    {
      const int aligned = genai::MetalWanVae::align_num_frames(_frames);
      if (aligned != _frames) {
        session()->info(fmt(
            "VaeEncodeStage('{}'): frames {} -> {}, the nearest count the "
            "wan VAE can chunk; the generate-video stage rounds the same "
            "way", this->id(), _frames, aligned));
        _frames = aligned;
      }
    }
    auto* mc = session()->services()->metal_compute();
    const float pad[3] = {
      (float)_pad_r / 255.0f * 2.0f - 1.0f,
      (float)_pad_g / 255.0f * 2.0f - 1.0f,
      (float)_pad_b / 255.0f * 2.0f - 1.0f,
    };
    // [3, F, H, W] channel-first: the frames that ARRIVED, then the ZERO
    // of the [-1, 1] range (mid grey) for the rest -- which is what the
    // reference's new_zeros produces on an already-normalized tensor.
    //
    // THE CLIP KEEPS THE STAGE'S OWN LENGTH even when more frames
    // arrive. This latent is concatenated channel-wise onto a noise
    // latent shaped from generate-video's `frames`, so its T is not this
    // stage's to choose; a longer reference is truncated and said so
    // rather than silently reshaping the thing it conditions.
    const int fill = std::min(in_frames, _frames);
    if (in_frames > _frames) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): a {}-frame clip arrived but this stage's "
          "`frames` is {}, which is what generate-video's latent is shaped "
          "for; conditioning on the first {} and dropping the rest",
          this->id(), in_frames, _frames, _frames));
    }
    const std::size_t plane = (std::size_t)H * W;
    // The clip, the f16 latent and its f32 beat.
    revise_scratch_(
        (std::size_t)3 * _frames * plane * 2 +
        (Pixels::in_place(3, 3, sH, sW, H, W)
             ? 0 : Pixels::float_bytes(stacked, in_frames, 3, 3, sH, sW, H,
                                       W)) +
        (std::size_t)_wan_vae->config().z_dim *
            genai::MetalWanVae::latent_frames(_frames) * (H / 8) * (W / 8) *
            6);
    metal_compute::SharedBuffer vid =
        mc->make_shared_buffer((std::size_t)3 * _frames * plane * 2);
    if (vid.empty()) {
      session()->warn(fmt("VaeEncodeStage('{}'): conditioning-clip alloc "
                          "failed; skipping", this->id()));
      return nullptr;
    }
    {
      auto* d = static_cast<_Float16*>(vid.contents());
      std::memset(d, 0, (std::size_t)3 * _frames * plane * 2);
      // The pixels are [3][in_frames][H][W], and in_frames is 1 on the
      // single-picture path; a sample k of channel c, frame f lands in
      // the clip's [3][_frames][H][W] at frame f -- the frames that
      // arrived, up to `fill`.
      Pixels pix(smp, in_scale, in_off, stacked, in_frames,
                 stacked ? 3 : (int)tbp->shape[0], 3, 3, sH, sW, H, W,
                 pad);
      const std::size_t span = (std::size_t)in_frames * plane;
      const std::size_t kept = (std::size_t)fill * plane;
      const std::size_t cstep = (std::size_t)_frames * plane;
      pix.each([&](int c, std::size_t k, float v) {
        const std::size_t r = k - (std::size_t)c * span;   // f * plane + i
        if (r < kept) { d[(std::size_t)c * cstep + r] = (_Float16)v; }
      });
    }
    let_go();
    std::string eerr;
    metal_compute::SharedBuffer lat;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin,
                         (std::uint64_t)_frames * H * W);
      lat = _wan_vae->encode(vid, _frames, H, W, &eerr);
    }
    if (lat.empty()) {
      session()->warn(fmt(
          "VaeEncodeStage('{}'): video encode failed ({}); skipping",
          this->id(), eerr.empty() ? "unknown error" : eerr));
      return nullptr;
    }
    const int Cz = _wan_vae->config().z_dim;
    const int T = genai::MetalWanVae::latent_frames(_frames);
    const std::size_t nz = (std::size_t)Cz * T * (H / 8) * (W / 8);
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::F32;
    out->shape = {Cz, T, H / 8, W / 8};
    out->resize_contiguous(nz);
    const auto* lp = static_cast<const _Float16*>(lat.contents());
    float* op = out->as_f32();
    for (std::size_t i = 0; i < nz; ++i) { op[i] = (float)lp[i]; }
    FlexData sb = FlexData::make_object();
    sb.as_object().insert_or_assign(sideband::kFrames,
                                    FlexData::make_int((std::int64_t)_frames));
    out->sideband = std::move(sb);
    ++_latents_emitted;
    session()->log_debug(fmt(
        "VaeEncodeStage('{}'): Wan conditioning latent #{} [{}, {}, {}, {}] "
        "from a {}-frame clip", this->id(), _latents_emitted, Cz, T, H / 8,
        W / 8, _frames));
    return out;
  }

  if (!_vae) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): VAE encoder not loaded; skipping", this->id()));
    return nullptr;
  }
  const int sH = src_h;
  const int sW = src_w;
  if (sH <= 0 || sW <= 0) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): image [{}x{}] has invalid dimensions; skipping",
        this->id(), sW, sH));
    return nullptr;
  }
  // Target size: the letterbox target when configured, else the source size.
  // When encoding at native size the source must already be a multiple of 8
  // (the VAE downsamples by 8); the letterbox target is validated at config.
  const bool resize = _target_w > 0 && _target_h > 0;
  const int H = resize ? _target_h : sH;
  const int W = resize ? _target_w : sW;
  if (!resize && ((H % 8) != 0 || (W % 8) != 0)) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): image [{}x{}] must be a positive multiple of 8 "
        "(or set target_width/target_height to letterbox-resize); skipping",
        this->id(), sW, sH));
    return nullptr;
  }
  auto* mc = session()->services()->metal_compute();
  session()->log_debug(fmt(
      "VaeEncodeStage('{}'): beat received, image [3, {}, {}] -> encode [3, {}, "
      "{}]{} -> latent [{}, {}, {}]", this->id(), sH, sW, H, W,
      resize ? " (letterbox)" : "", _vae->config().z_dim, H / 8, W / 8));

  // Normalize to [-1,1] and letterbox-fit into the target [C,H,W] (pad in
  // [-1,1]): U8 maps 0..255 -> [-1,1]; F16 and F32 by `in_scale`/`in_off`.
  // WHAT ARRIVED and WHAT THE VAE TAKES are separate questions, and on
  // this family they differ: Qwen-Image-2.1's VAE is RGBA in and out.
  // Resample at the BEAT's channel count -- so an alpha that is there
  // is resampled premultiplied -- then adapt to the VAE's.
  const int beat_c = (int)tbp->shape[0];
  const int vae_c = _vae->config().in_channels;
  // The letterbox fill. Alpha pads TRANSPARENT: a border invented to
  // make an aspect fit is not part of the picture, and saying it is
  // opaque white would put a frame around every reference image.
  const float pad[4] = {
    (float)_pad_r / 255.0f * 2.0f - 1.0f,
    (float)_pad_g / 255.0f * 2.0f - 1.0f,
    (float)_pad_b / 255.0f * 2.0f - 1.0f,
    -1.0f,
  };
  // fit_channels_ adapts 3 <-> 4 and nothing else.
  if (beat_c != vae_c && !(beat_c == 3 && vae_c == 4) &&
      !(beat_c == 4 && vae_c == 3)) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): a {}-channel picture cannot feed a "
        "{}-channel VAE; skipping", this->id(), beat_c, vae_c));
    return nullptr;
  }

  const std::size_t n = (std::size_t)vae_c * H * W;
  {
    // The upload, the f16 latent and its f32 beat.
    const int px = _vae->config().spatial_factor();
    revise_scratch_(
        n * 2 +
        (Pixels::in_place(beat_c, vae_c, sH, sW, H, W)
             ? 0 : Pixels::float_bytes(false, 1, beat_c, vae_c, sH, sW, H,
                                       W)) +
        (std::size_t)_vae->config().z_dim * (H / px) * (W / px) * 6);
  }
  metal_compute::SharedBuffer imgbuf = mc->make_shared_buffer(n * 2);
  if (imgbuf.empty()) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): image upload alloc failed; skipping",
        this->id()));
    return nullptr;
  }
  {
    Pixels pix(smp, in_scale, in_off, false, 1, beat_c, beat_c, vae_c, sH,
               sW, H, W, pad);
    auto* d = static_cast<_Float16*>(imgbuf.contents());
    pix.each([d](int, std::size_t k, float v) { d[k] = (_Float16)v; });
  }
  let_go();

  metal_compute::SharedBuffer lat;
  {
    PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae, kPerfLlmVaeBegin,
                       (std::uint64_t)H * W);
    lat = _vae->encode(imgbuf, H, W);
  }
  if (lat.empty()) {
    session()->warn(fmt(
        "VaeEncodeStage('{}'): encode failed; skipping", this->id()));
    return nullptr;
  }

  // f16 whitened latent [z_dim, H/px, W/px] -> f32 TensorBeat. px is 8
  // for every checkpoint this path served until Qwen-Image-2.1, whose
  // five levels make it 16 -- asked, not assumed.
  const int px = _vae->config().spatial_factor();
  const int Cz = _vae->config().z_dim, lh = H / px, lw = W / px;
  const std::size_t nz = (std::size_t)Cz * lh * lw;
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = TensorBeat::DType::F32;
  out->shape = {Cz, lh, lw};
  out->resize_contiguous(nz);
  const auto* lp = static_cast<const _Float16*>(lat.contents());
  float* op = out->as_f32();
  for (std::size_t i = 0; i < nz; ++i) { op[i] = (float)lp[i]; }
  ++_latents_emitted;
  session()->log_debug(fmt(
      "VaeEncodeStage('{}'): encoded + emitted latent #{} [16, {}, {}]",
      this->id(), _latents_emitted, lh, lw));
  return out;
}

#else   // !VPIPE_BUILD_APPLE_SILICON

Job
VaeEncodeStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  if (session()) {
    session()->error(fmt(
        "VaeEncodeStage('{}'): built without VPIPE_BUILD_APPLE_SILICON; the "
        "metal VAE is unavailable, the stage is inert", this->id()));
  }
  co_return;
}

Job
VaeEncodeStage::process(RuntimeContext& ctx)
{
  auto in = co_await ctx.read(0);
  (void)in;
  ctx.signal_done();
  co_return;
}

#endif  // VPIPE_BUILD_APPLE_SILICON

VPIPE_REGISTER_STAGE(VaeEncodeStage)
VPIPE_REGISTER_SPEC(VaeEncodeStage, kSpec)

}
