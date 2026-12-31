#include "generative-models/flux3/metal-flux3-transformer.h"
#include "generative-models/shared/accel-settings.h"
#include "stages/vae-decode-stage.h"

#include "apple-silicon/metal-compute/tensor-beat-bridge.h"
#include "stages/generate-video-stage.h"
#include "stages/color-fix.h"
#include "common/host-report.h"
#include "common/flex-bag.h"
#include "generative-models/vae-host-ext.h"
#include "common/beat-keys.h"

#include <cstring>
#include <dispatch/dispatch.h>

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/perf-scope.h"
#include "common/vpipe-format.h"
#include "generative-models/flashvsr/flashvsr-family.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/minimax-h3/minimax-h3-references.h"
#include "generative-models/pil-resize.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/shared/comfy-checkpoint.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-detect.h"
#include "stages/model-memory-host.h"
#include "stages/model-provenance.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

VaeDecodeStage::VaeDecodeStage(const SessionContextIntf* s,
                               std::string               id,
                               std::vector<InEdge>       iports,
                               FlexData                  config)
  : TypedStage<VaeDecodeStage>(s, std::move(id), std::move(iports),
                               std::move(config))
{
  // Deferred validation (see Stage::fail_config): construct for any config so
  // a graph can be built/edited before hf_dir is supplied. hf_dir is OPTIONAL
  // now -- a model-select source on the model iport can supply it instead --
  // so the "no model at all" case is reported at initialize()/process() time
  // (when iport connectivity is known), not here.
  _hf_dir    = attr_str("hf_dir");
  _keep_loaded = attr_real("keep_loaded");
  if (this->config().is_object() &&
      this->config().as_object().contains("tensor_parallel")) {
    _tp_cfg = this->config().as_object().at("tensor_parallel");
  }
  _vae_weights = attr_str("vae_dir");
  _h3_parts = {attr_str(minimax_h3_parts::kTextEncoderDir),
               attr_str(minimax_h3_parts::kVideoVaeDir),
               attr_str(minimax_h3_parts::kAudioVaeDir)};
  _fast_decoder = attr_str("fast_decoder");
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
      fail_config(fmt("VaeDecodeStage('{}'): i8_gemm_tier must be 'accurate', "
                      "'fast', 'token' or 'token_plain' (got '{}')",
                      this->id(), t));
    }
    genai::accel::set_text(&_accel, genai::accel::kI8GemmTier,
                           known ? t
                                 : std::string(genai::accel::kI8TierAccurate));
  }
  genai::accel::set_flag(&_accel, genai::accel::kAneFfn, attr_bool("ane_ffn"));
  // The kernel tuners (kAutotune): in the accel, so a warm hold's key --
  // which reads it -- tells a tuned VAE from an untuned one.
  _autotune = attr_bool("autotune");
  genai::accel::set_flag(&_accel, genai::accel::kAutotune, _autotune);
  {
    double rows = attr_real("ane_rows");
    if (!(rows >= 0.0)) { rows = 0.0; }
    if (rows > 1.0) { rows = 1.0; }
    genai::accel::set_real(&_accel, genai::accel::kAneRows, rows);
    const long long layers = attr_int("ane_layers");
    genai::accel::set_integer(&_accel, genai::accel::kAneLayers,
                              layers > 0 ? layers : 0);
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  _fps = attr_real("fps");
  {
    const std::string dt = attr_str("dtype");
    if (dt == "f16") {
      _out_dtype = TensorBeat::DType::F16;
    } else if (dt != "u8") {
      fail_config(fmt("VaeDecodeStage('{}'): dtype must be u8 or f16",
                      this->id()));
    }
  }
  if (!(_fps > 0.0)) { _fps = 24.0; }
  {
    bool bad = false;
    _unload_cfg = model_memory::parse_unload_policy(
        attr_str("unload_when_idle"), &bad);
    if (bad) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): unload_when_idle '{}' is not auto|always|never; "
          "using auto", this->id(), attr_str("unload_when_idle")));
    }
  }
#endif
  allocate_oports(spec().oports.size());
}

// The decode is the run's LAST phase: where it decoded once at most, no
// peer ran past it expecting these bytes, and its claim's promise is kept
// as its stream ends. One that decoded again held them through the next
// prompt's denoise: left for the manager's audit to say. Once a launch, and
// for the launch it ran in only: a stage torn down after another began
// would vouch for that one's claim on the same checkpoint.
void
VaeDecodeStage::note_run_released_()
{
  if (_run_epoch == 0 || session() == nullptr) { return; }
  auto* mgr = session()->services()->generative_model_manager();
  if (mgr != nullptr && _latents_read <= 1 &&
      mgr->launch_epoch() == _run_epoch) {
    mgr->note_phase_released(vae_dir_for_release_());
  }
  _run_epoch = 0;
}

VaeDecodeStage::~VaeDecodeStage()
{
  if (_tp_teardown.joinable()) { _tp_teardown.join(); }
  // A run that never reached its end of stream -- stopped, failed.
  note_run_released_();
  // Kept warm (`keep_loaded`) where it was kept resident between beats:
  // a stage that unloads after each beat does so because the box is
  // tight.
  // MiniMax-H3's video decoder, the released one or the fast one, alike:
  // a clip's decode then loads nothing for the next clip.
  if ((_h3_vae || _h3_fast) && _keep_loaded > 0 && !_unload_idle &&
      !_h3_vae_warm_key.empty() && session() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      session()->info(fmt("VaeDecodeStage('{}'): MiniMax-H3's {} decoder "
                          "kept warm for {:.0f} s", this->id(),
                          _h3_fast ? "fast" : "video", _keep_loaded));
      if (_h3_fast) {
        const std::size_t b = _h3_fast->weight_bytes();
        mgr->keep_model_warm(kH3FastWarmKind, vae_dir_for_release_(),
                             _h3_vae_warm_key, std::move(_h3_fast), b,
                             _keep_loaded);
      } else {
        // What its decoder holds (the stage never encodes, so the
        // encoder half never loaded), off the checkpoint's headers: the
        // set it reads is its own, which the manager cannot measure, so
        // a hold of 0 bytes read as free to every warm-hold sum.
        const std::size_t b = genai::MetalMiniMaxH3VideoVae::held_bytes(
            vae_dir_for_release_(),
            genai::MetalMiniMaxH3VideoVae::Half::kDecoder);
        mgr->keep_model_warm(kH3VaeWarmKind, vae_dir_for_release_(),
                             _h3_vae_warm_key, std::move(_h3_vae), b,
                             _keep_loaded);
      }
    }
  }
  // A pi-H3 adapter's DWD pixel head, alike: the next clip of the same
  // adapter decodes without reading it again (~0.4 s a clip on an M5).
  if (_h3_dwd && _keep_loaded > 0 && !_unload_idle &&
      !_h3_dwd_warm_key.empty() && session() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      session()->info(fmt("VaeDecodeStage('{}'): the DWD pixel head kept "
                          "warm for {:.0f} s", this->id(), _keep_loaded));
      // Its working set given back first: the hold is its weights alone.
      _h3_dwd->release_scratch();
      const std::size_t b = _h3_dwd->weight_bytes();
      mgr->keep_model_warm(kH3DwdWarmKind, _h3_dwd_file, _h3_dwd_warm_key,
                           std::move(_h3_dwd), b, _keep_loaded);
    }
  }
  if ((_vae || _flux2_vae) && _keep_loaded > 0 && !_unload_idle &&
      !_vae_warm_key.empty() && session() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      session()->info(fmt("VaeDecodeStage('{}'): the VAE kept warm for "
                          "{:.0f} s", this->id(), _keep_loaded));
      if (_vae) {
        mgr->keep_model_warm(kKrea2VaeWarmKind, vae_dir_for_release_(),
                             _vae_warm_key, std::move(_vae), 0,
                             _keep_loaded);
      } else {
        mgr->keep_model_warm(kFlux2VaeWarmKind, vae_dir_for_release_(),
                             _vae_warm_key, std::move(_flux2_vae), 0,
                             _keep_loaded);
      }
    }
  }
}

namespace {
// The model iport (a model-select source) overrides hf_dir. Appended after
// the primary `latent` input, so it is iport1. (Referenced only from the
// Apple-gated code below; marked maybe_unused for the inert non-Apple build.)
[[maybe_unused]] constexpr unsigned kModelPort = 1;
// The wavelet colour fix's source pictures, read in lockstep with the
// latents that announce them (sideband::kColorRefFrames).
[[maybe_unused]] constexpr unsigned kColorRefPort = 2;

// MiniMax-H3's video VAE works in IMAGENET-normalized pixel space, so
// its decoder's output has to be un-normalized before it means [0, 1].
// These are the reference's own constants, not a preprocessing choice.
[[maybe_unused]] constexpr float kImagenetMean[3] = {0.485f, 0.456f,
                                                     0.406f};
[[maybe_unused]] constexpr float kImagenetStd[3]  = {0.229f, 0.224f,
                                                     0.225f};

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
constexpr SpecExtra kDtypeChoices[] = {
  {spec_key::kChoices, "u8,f16"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "autotune", .type = ConfigType::Bool,
   .doc = "whether the models' kernel tuners MEASURE (int8 split-K, GEMM "
          "routes and tiles, a VAE's conv route and mid-attention, a "
          "backbone's attention sets): false takes the choice believed "
          "fastest on this GPU, timing nothing and reading no kept answer, "
          "so a run repeats (accel-keys.h kAutotune). Default true",
   .def_bool = true},
  {.key = "dtype", .type = ConfigType::String, .required = false,
   .doc = "u8 | f16: the pictures this emits. u8 (the default) quantizes "
          "the decoder's samples to 8 bits, what most consumers read. f16 "
          "keeps them, 0..1 -- for a 16-bit PNG/TIFF, OpenEXR or a 10-bit "
          "video (save-image, avf-save-video), nothing is lost here",
   .def_str = "u8", .extra = kDtypeChoices},
  {.key = "hf_dir", .type = ConfigType::String, .required = false,
   .doc = "the model root whose VAE this decodes; the resident family "
          "locates the VAE within it (conventionally <hf_dir>/vae). "
          "OPTIONAL: a model-select source on the model iport overrides it. "
          "May name a STANDALONE VAE (krea2-vae) rather than a whole "
          "model: that is how a latent is decoded through a VAE other "
          "than the one its own model ships. Give the VAE its own "
          "model-select source, or set this key directly, so the DiT "
          "stages keep pointing at the model",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "krea2,krea2-vae,flux2,flux3,fibo2,qwen-image,"
                      "qwen-image-edit,qwen-image-21,"
       "boogu-image,boogu-image-edit,"
       "wan-t2v,wan-i2v,minimax-h3-fl2va,minimax-h3-ref2va,"
       "minimax-h3-image-vae,vosr",
   .model_channel = "diffusion-model"},
  {.key = "vae_dir", .type = ConfigType::String, .required = false,
   .doc = "the VAE's WEIGHTS, when they are not hf_dir's own: a "
          "directory, a registry key, or a single file -- a Draw Things "
          ".ckpt (Qwen-Image-2.1's VAE, MiniMax-H3's video VAE), read under "
          "the release's names. The config (latent statistics, geometry) "
          "still comes from hf_dir's VAE",
   .is_path = true, .path_filter = "*.safetensors,*.ckpt"},
  {.key = "fast_decoder", .type = ConfigType::String, .required = false,
   .doc = "MiniMax-H3 only: decode through the FAST decoder Open-H3-"
          "Regenerate-2K ships (vae_fast/, from NVIDIA's StreamRender-H3) "
          "instead of the released one -- a registry key, its directory "
          "or the .safetensors. LOSSY: the release puts it ~30 dB from "
          "the released decoder. A 24-layer ViT over windows of 5 latent "
          "frames x 16 x 16 tokens with no tiles and no overlap: MEASURED "
          "88 s against 318 for a 2560x1440, 39-frame clip on an M4 "
          "Pro. Holds 3.2 GB (bf16) where the released decoder holds "
          "4.6, but its working set grows with the clip -- it keeps every "
          "token between layers: 12.2 GB for 124 frames at 2K, besides "
          "the clip it emits. The plan learns that at the first clip; "
          "before it, it counts the released decoder's working set. "
          "Takes i8_gemm / i8_gemm_tier (matrix cores) and "
          "ane_ffn like the released one; the latent statistics still "
          "come from hf_dir's VAE. A single latent frame (a picture) is "
          "not its to decode",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "minimax-h3-fast-vae",
   .is_path = true, .path_filter = "*.safetensors"},
  {.key = "fps", .type = ConfigType::Real, .required = false,
   .doc = "frame rate stamped on each decoded VIDEO frame's sideband when "
          "the latent does not carry one. A latent from generate-video does "
          "carry it, so this is the fallback for one read from elsewhere. "
          "Ignored when the latent is an image",
   .def_real = 24.0},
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
          "2.0 -- its 3x3 convs the same way), by MiniMax-H3's fast decoder "
          "(fast_decoder: its block projections -- MEASURED 1.34x / 1.94x a "
          "768P decode at 'accurate' / 'token' on a base M5) and by a "
          "REGISTERED family; the other built-in codecs ignore it. Matrix "
          "cores only. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs, in generate-image's words: 'accurate' "
          "(default) takes only the resnet convs -- their inputs are "
          "RMS-normed -- and runs the attention's GEMMs at groups of 64; "
          "'fast', 'token' and 'token_plain' take every 3x3 the route "
          "fits, the residual stream's too, and run the GEMMs at that "
          "tier (a depth its layout cannot take stays accurate). The "
          "Qwen-Image codec and the 2D AutoencoderKL (convs only: its mid "
          "attention runs a flash kernel); MiniMax-H3's fast decoder holds "
          "its block projections in the int8 layout from 'fast' up; others "
          "read 'accurate'",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "keep_loaded", .type = ConfigType::Real, .required = false,
   .doc = "seconds to keep the VAE BUILT after this stage ends (its graph "
          "unloaded), where it is kept resident: the next graph asking for "
          "the same checkpoint and settings is handed it -- no read, no "
          "int8 convs made again. Released sooner when a launch that does "
          "not use it needs the room. 0 (the default) lets it go with the "
          "graph. The Qwen-Image / Krea-2 VAE, FLUX.2's AutoencoderKL and "
          "MiniMax-H3's video decoder, released or fast",
   .def_real = 0.0},
  {.key = "tensor_parallel", .type = ConfigType::Object, .required = false,
   .doc = "this stage as one SHARE of a MiniMax H3 clip's decode split "
          "across hosts (generative-models/tensor-parallel.h), as "
          "generate-video's ranks split its DiT: {rank, ranks: 2, "
          "decode_share: [first, end] -- this rank's span of the clip's "
          "UNITS (each chunk's tiles, row by row) as fractions of them, "
          "the ranks' spans tiling [0, 1] -- transport, params: the "
          "transport's bag for THIS stage's link}. A launch of several "
          "clips decodes one while generate-video denoises the next, so "
          "both stages' channels are open at once: the decode's share "
          "says it is one, and a transport that pairs channels by its "
          "params needs this stage's apart from generate-video's (a port "
          "of its own). Each rank decodes its units; the ranks swap what "
          "they took -- a split that would not add to one clip is "
          "refused -- and rank 1's frames cross to rank 0, which adds "
          "them in and emits the clip; the others emit nothing. The "
          "released video decoder only: a still, the fast decoder or a "
          "rank of more than two decode whole, and every rank emits it"},
  {.key = "ane_ffn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated decode (LOSSY, fp16): split the decoder blocks' "
          "feed-forward between the GPU and the Apple Neural Engine by rows, "
          "concurrently. MiniMax-H3's video VAE only, released or fast: its "
          "decoder is a ViT whose feed-forward is ~70% of the decode, and "
          "attention stays on the GPU. One shared runtime-weight module "
          "(~0.3 GB), claimed from the resource plan and staged per tile "
          "(the fast decoder: per layer) per block. MEASURED on an M4 Pro, "
          "the fast decoder at 2560x1440 x 39 frames: 59 s against 88. "
          "Other families ignore it",
   .def_bool = false},
  {.key = "ane_rows", .type = ConfigType::Real, .required = false,
   .doc = "the ANE's share of each feed-forward's rows, rounded to whole "
          "chunks; 0 (default) balances from the two engines' measured times",
   .def_real = 0.0},
  {.key = "ane_layers", .type = ConfigType::Int, .required = false,
   .doc = "cap on how many decoder blocks use the ANE feed-forward; 0 "
          "(default) means all. Not a memory setting -- the blocks share one "
          "module -- so set it only to cover fewer blocks on purpose",
   .def_int = 0},
};
const PortSpec kIports[] = {
  {.name = "latent",
   .doc = "f32 latent, unpacked and whitened: [z, H/r, W/r] for an image, "
          "[z, T, H/r, W/r] for a clip. z and the spatial stride r are the "
          "resident family's VAE geometry",
   .type = &typeid(TensorBeatPayload),
   .tags = "latent", .clock_group = 0},
  {.name = "model", .doc = "OPTIONAL shared model reference from a model-select "
                           "source; overrides the hf_dir config",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
  {.name = "color_reference",
   .doc = "OPTIONAL source pictures, planar [n, 3, H, W] (U8, F16 or F32): "
          "one beat for each that a latent's sideband announces -- "
          "`color_ref_frames` for the WAVELET colour fix, then "
          "`decoder_cond_frames` for a TINY decoder that reads the source "
          "beside the latent (FlashVSR's, which then decodes in place of "
          "the VAE) -- and read only for those. flashvsr-src-encoder's "
          "`color_reference` output. For an IMAGE latent that announces "
          "`color_ref_frames` (VOSR's colour fix), one [3, H, W] picture "
          "at the output size, per latent and in order: wire the same "
          "pixels the restorer saw (VOSR's image-resample)",
   .type = &typeid(TensorBeatPayload), .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "image",
   .doc = "decoded planar U8 TensorBeat [C, H, W] -- RGB, or RGBA when "
          "the VAE decodes four channels (Qwen-Image-2.1). "
          "A VIDEO latent emits "
          "one beat PER FRAME rather than a clip-shaped tensor, each "
          "carrying {frame, frames, fps} in its sideband, so a consumer "
          "knows where in the clip it sits and how many follow",
   .type = &typeid(TensorBeatPayload),
   // The DECLARED group is the image answer; the real one is resolved
   // per checkpoint in oport_clock_group(), because a video family
   // emits F of these per latent and an image family one. See that
   // override -- the analyzer reads it, not this.
   .tags = "rgb-frames", .clock_group = 0},
  {.name = "clip",
   .doc = "OPTIONAL: the same pixels as ONE beat, planar U8 RGB "
          "[frames, 3, H, W] with {frames, fps} on the sideband -- the "
          "shape temporal-stack builds, so it is what a "
          "reference-conditioned model takes. Written only for a VIDEO "
          "latent and only when a consumer is wired, because building it "
          "costs a copy of the whole clip. oport0 is unchanged, so a "
          "graph that wants frames needs no unpacking",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-clip", .clock_group = 0},
};
// With MiniMax-H3's part keys (stages/minimax-h3-parts.h).
constexpr auto kAllAttrs = minimax_h3_parts::with_part_keys(kAttrs);

const StageSpec kSpec = {
  .type_name = "vae-decode",
  .doc       = "Decodes a VAE latent into planar U8 RGB on the metal-compute "
               "backend -- the second half of the generate/decode split, for "
               "images and for video both. An IMAGE latent produces one "
               "beat; a VIDEO latent produces ONE BEAT PER FRAME, so the "
               "downstream is the per-frame machinery that already exists "
               "(save-image, rgb-to-video -> save-video, a preview), and "
               "optionally the whole clip in one beat on oport1. Which "
               "decoder runs is the resident family's, and a family "
               "registered by a plugin decodes its own.",
  .display_name = "VAE Decode",
  .category  = StageCategory::Generative,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAllAttrs,
};

}  // namespace

const StageSpec&
VaeDecodeStage::spec() const noexcept
{
  return kSpec;
}

void
VaeDecodeStage::apply_constant(unsigned iport, const FlexData& beat)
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
VaeDecodeStage::reset_run_state()
{
  _latents_read = 0;
  // If a previous run left the weights UNLOADED (the idle-unload
  // policy drops them between beats), let this launch load them again:
  // ensure_loaded_'s once-only guard is per-Stage, not per-launch, so
  // without this the stage stays inert for the whole run. When the
  // weights are still held we deliberately leave the guard set --
  // reloading on top of a resident copy is exactly what doubles peak
  // memory.
  // EVERY decoder, not three of them. _wan_vae and _h3_vae used to be
  // missing here, so a relaunch with a resident wan or H3 VAE saw all
  // the tested pointers null, cleared the guard, and let the next
  // ensure_loaded_() build a second decoder ON TOP of the live one --
  // momentarily 2x peak, which for H3's 10.4 GB is 20.8 GB.
  if (!_vae && !_flux2_vae && !_wan_vae && !_h3_vae && !_h3_fast &&
      !_plugin_dec) {
    _load_attempted = false;
    _unloaded       = false;
  }

  // Per-launch reset: the stage survives a stop/relaunch, and the
  // select sources upstream re-emit on every launch. Without this the
  // re-emitted beat is never latched and this stage keeps the previous
  // run's selection.
  _model_latched = false;
  // A stream belongs to the run that opened it.
  _wan_stream.reset();
  _tiny_stream.reset();
  if (!_tiny) { _tiny_tried = false; }
  _held.clear();
  _ref_port_noted = false;
  _image_fix_noted = false;
  _image_fix_said = false;
  _h3_cut_said = false;

  // Both are measurements of the PREVIOUS run's beats. The ratchet in
  // particular: a 2048^2 clip in run 1 must not keep this stage
  // unloading through a run 2 of thumbnails, and the manager has
  // dropped the declaration those numbers refined anyway.
  _arena_decided = 0;
  _arena_stated  = 0;
  _idle_peers.clear();
}

unsigned
VaeDecodeStage::oport_clock_group(unsigned p) const noexcept
{
  // The clip is one beat per latent whatever the family, so it always
  // shares the latent's clock. That is the port a feedback loop closes
  // through, and it is true by construction rather than by probe.
  if (p != 0) { return 0; }

#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_oport0_group < 0) {
    // The IMAGE answer is the fallback, not a guess dressed as one: it
    // is what this stage reported for every checkpoint before it could
    // tell them apart, so a probe that comes up empty changes nothing
    // rather than splitting a domain nobody asked to have split.
    _oport0_group = 0;
    try {
      if (!_hf_dir.empty()) {
        const std::string root = resolve_model_dir(session(), _hf_dir);
        const std::string fam  = builtin_vae_family(vae_resolved_(root));
        // The two families whose oport0 emits F beats for one latent.
        // A registered out-of-tree family is not classified here: it
        // decides per LATENT (rank 4 is a clip), so there is nothing to
        // read off the checkpoint, and it keeps the old answer.
        if (fam == "wan" || fam == "minimax-h3") { _oport0_group = 1; }
      }
    } catch (...) {
      // noexcept, and a checkpoint that cannot be probed must not take
      // the launch down over a clock label.
    }
  }
  return (unsigned)_oport0_group;
#else
  return 0;
#endif
}

std::vector<ResourceClaim>
VaeDecodeStage::declare_resources() const
{
  if (_hf_dir.empty()) { return {}; }
  namespace fs = std::filesystem;
  const std::string root = resolve_model_dir(session(), _hf_dir);
  const std::string vae_dir = resolve_vae_dir(root);
  // The registry, not `_vae_family`: this runs BEFORE ensure_loaded_ has
  // latched anything, and it is const.
  if (const auto f = genai::claim_with_parts(
          session(), root, vae_dir,
          resolve_model(session(), _hf_dir).model_type,
          genai::VaeModelFamily::kRoleVideo,
          minimax_h3_parts::resolved_bag(session(), _h3_parts))) {
    return f->declare_resources(root, vae_dir);
  }
  // PHASED to the decode. A VAE is loaded when a latent arrives and
  // dropped after -- it never coexists with the encoder or the DiT on a
  // box where that matters -- so counting it as persistent puts its
  // whole size into the conditioning and denoise columns, where it is
  // not. It declares no FLOOR because it has no streaming form: a VAE
  // holds what it weighs.
  // Through the same resolver the release uses, so the claim and its
  // release cannot name different things -- and so a repack does not
  // claim its whole repository.
  //
  // ONLY WHEN THE LOAD WAITS FOR A LATENT, which it does with a source on
  // the model iport (every shipped graph; see initialize). Named by
  // hf_dir alone the stage loads at initialize and holds the VAE from
  // there, so that claim is unphased: a phase it does not keep would
  // leave the condition and the denoise free of a VAE that is there --
  // and a peer that lets the same checkpoint go after the condition
  // (video-ref-encoder) would then have it counted in neither.
#ifdef VPIPE_BUILD_APPLE_SILICON
  // DWD (pi-H3): the latents are a DiT's features, decoded by its
  // adapter's pixel head -- the VAE is never loaded, so not claimed. The
  // head's weights are read from the adapter's file, whose own claim is
  // generate-video's (its LoRA and overwrites, held privately, the
  // denoise's under `always`): they are booked as this stage's arena,
  // so they count where they are held and nowhere else. Its working set
  // and the clip are generate-video's "vae-decode" arena, the features
  // its payload.
  // Kept warm (`keep_loaded`) and held now, the head is taken back as the
  // stage starts (see process()): an unphased arena, alive through every
  // phase. Else it loads at the first beat, the decode's alone.
  //
  // Through every phase only where a hold of it is THERE as the plan is
  // made: held from before the launch, its bytes are counted nowhere
  // else (the plan's warm sweep skips a hold whose file a claim names --
  // generate-video's adapter). Without one it loads at the first beat
  // and the decode phase is exact; one under another tier or tuning, or
  // released by the sweep, is dropped and the head loads cold -- booked
  // a little early, the safe way.
  _dwd_plan_head.clear();
  _dwd_plan_warm = false;
  if (const std::string head = planned_dwd_head_(); !head.empty()) {
    _dwd_plan_head = head;
    if (dwd_early_()) {
      if (auto* mgr = session()->services()->generative_model_manager()) {
        const std::string dir = dwd_canonical(head);
        for (const auto& w : mgr->warm_report()) {
          if (w.kind == kH3DwdWarmKind && w.dir == dir) {
            _dwd_plan_warm = true;
          }
        }
      }
    }
    return model_memory::scratch_claims(
        dwd_head_label_(),
        genai::MetalMiniMaxH3FastVae::weight_bytes(head, fast_i8_tier_()),
        _dwd_plan_warm ? std::string_view() : model_memory::kPhaseDecode);
  }
#endif
  const std::string vdir = vae_dir_for_release_();
  const bool waits = iport_edges().size() > kModelPort &&
                     iport_edges()[kModelPort].v != nullptr;
  std::vector<ResourceClaim> out =
      waits ? model_memory::weight_claims_in_phase(
                  {vdir}, model_memory::kPhaseDecode)
            : model_memory::weight_claims({vdir});
#ifdef VPIPE_BUILD_APPLE_SILICON
  // MiniMax-H3's fast decoder: its f32 file held as bf16 (or the block
  // projections' int8 layout), booked at that rather than at its size on
  // disk; its ANE module the fast decoder's.
  const std::string fast = fast_decoder_file_();
  if (!fast.empty()) {
    const std::size_t held =
        genai::MetalMiniMaxH3FastVae::weight_bytes(fast, fast_i8_tier_());
    for (ResourceClaim& c : out) {
      if (held > 0) {
        bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                         (std::int64_t)held);
      }
    }
    if (genai::accel::flag(&_accel, genai::accel::kAneFfn)) {
      genai::MetalMiniMaxH3FastVae::Config fc;
      for (auto& c : model_memory::coreml_claims(
               ane_claim_label_(),
               genai::MetalMiniMaxH3FastVae::ane_runtime_bytes(fc), 1,
               model_memory::kPhaseDecode)) {
        out.push_back(std::move(c));
      }
    }
    return out;
  }
  // MiniMax-H3's released VAE: at what the decode holds -- its decoder
  // half, bf16 (4.6 GB) -- not the F32 file's 9.9 GB with the encoder.
  if (builtin_vae_family(vae_resolved_(root)) == "minimax-h3") {
    const std::size_t held = genai::MetalMiniMaxH3VideoVae::held_bytes(
        vdir, genai::MetalMiniMaxH3VideoVae::Half::kDecoder);
    for (ResourceClaim& c : out) {
      if (held > 0 && c.key == vdir) {
        bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                         (std::int64_t)held);
      }
    }
  }
  // ANE RESIDENCY: one unit in the decode phase, for MiniMax-H3's VAE --
  // the only codec with the tier. CoreML holds the module's bytes where no
  // other ledger can see them. See ensure_loaded_ for the grant.
  // Gated on the SAME family probe ensure_loaded_ dispatches on: the H3
  // config reader parses other families' config.json too, and a claim for
  // a module nothing builds is a lie the plan would size peers against.
  if (genai::accel::flag(&_accel, genai::accel::kAneFfn) &&
      builtin_vae_family(vae_resolved_(root)) == "minimax-h3") {
    genai::MetalMiniMaxH3VideoVae::Config hc;
    std::string herr;
    if (genai::MetalMiniMaxH3VideoVae::config_from_json(
            genai::MetalMiniMaxH3VideoVae::resolve_vae_dir(
                h3_vae_root_(root)),
            hc, &herr)) {
      for (auto& c : model_memory::coreml_claims(
               ane_claim_label_(),
               genai::MetalMiniMaxH3VideoVae::ane_runtime_bytes(hc), 1,
               model_memory::kPhaseDecode)) {
        out.push_back(std::move(c));
      }
    }
  }
#endif
  return out;
}

std::string
VaeDecodeStage::ane_claim_label_() const
{
  return "ane-ffn/" + std::string(this->id());
}

bool
VaeDecodeStage::dwd_early_() const
{
  // By config alone, so the plan's booking and the load agree: `auto`'s
  // later answer (unload after each beat on a tight box) only lets the
  // head go after the decode.
  return _keep_loaded > 0 &&
         (_unload_cfg == model_memory::UnloadPolicy::kAuto ||
          _unload_cfg == model_memory::UnloadPolicy::kKeep);
}

std::string
VaeDecodeStage::dwd_warm_key(const std::string& canonical_file, int i8_tier,
                             bool autotune)
{
  return fmt("{}|i8 {}|tune {}", canonical_file, i8_tier, autotune ? 1 : 0)();
}

std::string
VaeDecodeStage::dwd_canonical(const std::string& file)
{
  std::error_code ec;
  const auto c = std::filesystem::canonical(file, ec);
  return ec ? file : c.string();
}

std::string
VaeDecodeStage::dwd_head_label_() const
{
  return "dwd-head:" + std::string(this->id());
}

std::string
VaeDecodeStage::arena_label() const
{
  const auto* gv =
      iport_edges().empty()
          ? nullptr
          : dynamic_cast<const GenerateVideoStage*>(iport_edges()[0].v);
  return gv != nullptr ? gv->decode_arena_label()
                       : std::string("vae-decode");
}

std::string
VaeDecodeStage::planned_dwd_head_() const
{
  // The stage feeding the latent port, asked directly: the only producer
  // of DWD features is generate-video, and nothing else can know them
  // before a beat arrives.
  if (iport_edges().empty()) { return {}; }
  const auto* gv =
      dynamic_cast<const GenerateVideoStage*>(iport_edges()[0].v);
  return gv != nullptr ? gv->planned_dwd_head() : std::string();
}

Job
VaeDecodeStage::initialize(RuntimeContext& ctx)
{
  if (session() != nullptr) {
    auto* mgr = session()->services()->generative_model_manager();
    _run_epoch = mgr != nullptr ? mgr->launch_epoch() : 0;
  }
  // Defer the VAE load when a model-select source feeds the model iport (its
  // beat only arrives after the init barrier, in process()). Otherwise load
  // now from the config hf_dir, as before.
  const bool model_from_iport =
      ctx.num_iports() > kModelPort && ctx.iport_connected(kModelPort);
  if (!model_from_iport) { ensure_loaded_(); }
  co_return;
}

// Loading chatter: info on the first load, debug on an idle-unload reload (a
// bounded box reloads per beat, and one line per frame is noise).
void
VaeDecodeStage::load_note_(const VpipeFormat& msg) const
{
  if (_quiet_reload) { session()->log_debug(msg); }
  else               { session()->info(msg); }
}

// Publish the arena this beat actually needs, and re-decide the idle
// policy against it.
//
// Two things are going on, and they want the same thing.
//
// The LEDGER wants the truth: `bytes` is exact for this beat, where the
// plan-time claim was a bound from config geometry -- and for video it
// is a loose one, since the pixel frame count is the VAE's expansion of
// the latent and only the loaded model knows it. Peers reading
// scratch_footprint() should see this.
//
// The DECISION follows it in BOTH directions. An earlier version only
// tightened, on the theory that a stable answer avoids churn, and that
// was wrong for the case this mechanism is shared with: a run of image
// edits at mixed sizes has one large frame and several small ones, and
// a one-way rule makes every small frame after the large one pay a
// reload it did not need. Nothing about the decision is on the critical
// path -- it is taken after a decode completes and decides only whether
// to hold the weights until the next beat. resolve_idle_unload carries
// the band that keeps a boundary-sitting arena from flipping every beat.
// The image half of the same publication, keyed on pixel size.
//
// Resolves the checkpoint itself because the decode branches do not
// carry it -- one registry lookup per beat, against a decode measured
// in hundreds of milliseconds.
void
VaeDecodeStage::publish_image_arena_(int px_w, int px_h, std::size_t extra)
{
  if (px_w <= 0 || px_h <= 0 || _hf_dir.empty()) { return; }
  // The VAE `video_vae_dir` names, read as the root of itself, where it
  // speaks for this root; the root otherwise.
  const std::string root = resolve_model_dir(session(), _hf_dir);
  revise_decode_arena_(model_memory::vae_decode_scratch_bytes(
      h3_vae_root_(root) == root ? root : vae_resolved_(root), px_w,
      px_h) + extra);
}

void
VaeDecodeStage::note_image_color_fix_(const std::string& why,
                                      const std::string& method,
                                      double             sigma)
{
  if (!why.empty()) {
    if (!_image_fix_noted) {
      _image_fix_noted = true;
      session()->warn(fmt(
          "VaeDecodeStage('{}'): the latent's colour fix did not run: {}; "
          "the decode goes out uncorrected", this->id(), why));
    }
    return;
  }
  if (_image_fix_said || (method != "gaussian" && method != "adain")) {
    return;
  }
  _image_fix_said = true;
  session()->info(method == "gaussian"
      ? fmt("VaeDecodeStage('{}'): colour fix against the restored "
            "picture -- its low frequencies (a Gaussian blur at sigma {}) "
            "under the decode's own detail", this->id(), sigma)
      : fmt("VaeDecodeStage('{}'): colour fix against the restored "
            "picture -- each channel's mean and spread (AdaIN)",
            this->id()));
}

void
VaeDecodeStage::revise_decode_arena_(std::size_t bytes)
{
  if (bytes == 0 || session() == nullptr ||
      session()->services() == nullptr) {
    return;
  }
  auto* mgr = session()->services()->generative_model_manager();
  if (mgr != nullptr) { mgr->revise_scratch(arena_label(), bytes); }
  // And on the topological plan, where this stage's arena is its OWN
  // scratch rather than a claim generate-video made on its behalf. That
  // indirection exists in the claim model because a phase name has to be
  // chosen by someone who knows the geometry; here the plan asks the
  // stage that allocates, and it answers once it has a beat to answer
  // from.
  {
    StageMemory m = declare_memory();
    m.scratch = bytes;
    revise_memory(m);
  }

  if (bytes != _arena_stated) {
    session()->log_debug(fmt(
        "VaeDecodeStage('{}'): decode arena {} MB -> {} MB (this beat's real "
        "geometry; the plan could only bound it)", this->id(),
        _arena_stated >> 20, bytes >> 20));
    _arena_stated = bytes;
  }

  // Only `auto` is ours to revisit: an explicit keep/always is the
  // user's answer and a measurement does not overrule it.
  if (_unload_cfg != model_memory::UnloadPolicy::kAuto) { return; }
  if (bytes == _arena_decided) { return; }
  _arena_decided = bytes;

  const std::size_t ram = model_memory::phys_ram();
  const std::size_t fp  = idle_footprint_(bytes + _ane_bytes);
  // The ANE module sits beside the arena for the whole decode, so the
  // question is whether BOTH fit next to the peers.
  const bool want = model_memory::resolve_idle_unload(
      ram, fp, bytes + _ane_bytes, _unload_idle);
  if (want == _unload_idle) { return; }
  _unload_idle = want;
  session()->log_debug(fmt(
      "VaeDecodeStage('{}'): this beat needs {} MB beside {} MB of peers "
      "on a {} MB box -> {} from now on", this->id(), bytes >> 20,
      fp >> 20, ram >> 20,
      _unload_idle ? "UNLOAD after each beat" : "keep resident"));
}

StageMemory
VaeDecodeStage::declare_memory() const
{
  StageMemory m;
  if (_hf_dir.empty()) { return m; }
  const std::string vae_dir = vae_dir_for_release_();
#ifdef VPIPE_BUILD_APPLE_SILICON
  // A registered family answers for itself. Its holding is already
  // named by the path IT owns, which on a single-file pack is the file
  // rather than the root.
  const std::string root = resolve_model_dir(session(), _hf_dir);
  if (const auto f = genai::claim_with_parts(
          session(), root, resolve_vae_dir(root),
          resolve_model(session(), _hf_dir).model_type,
          genai::VaeModelFamily::kRoleVideo,
          minimax_h3_parts::resolved_bag(session(), _h3_parts))) {
    m.holdings = f->declare_holdings(root,
                                     genai::VaeModelFamily::kRoleVideo);
    if (!m.holdings.empty()) {
      // The POLICY is this stage's: a decode's weights go at its idle
      // point, which is what `releases` means here.
      for (StageHolding& h : m.holdings) { h.releases = true; }
      return m;
    }
  }
#endif
  // A VAE has no streaming form: it holds what it weighs, so `floor`
  // stays 0 and is read as `preload`. The fast decoder holds its f32 file
  // narrowed.
  std::size_t held = 0;
#ifdef VPIPE_BUILD_APPLE_SILICON
  // DWD: the adapter's pixel head, and no VAE (see declare_resources).
  // Named apart from its file: generate-video holds the FILE (the DiT's
  // adapter), and holdings of one source merge at the larger -- the head
  // is other bytes, held by this stage alone.
  if (const std::string head = planned_dwd_head_(); !head.empty()) {
    m.hold(head + "#" + genai::MetalMiniMaxH3FastVae::kDwdPrefix,
           genai::MetalMiniMaxH3FastVae::weight_bytes(head, fast_i8_tier_()),
           0, /*releases=*/true);
    return m;
  }
  if (!fast_decoder_file_().empty()) {
    held = genai::MetalMiniMaxH3FastVae::weight_bytes(vae_dir,
                                                      fast_i8_tier_());
  } else if (builtin_vae_family(vae_resolved_(root)) == "minimax-h3") {
    held = genai::MetalMiniMaxH3VideoVae::held_bytes(
        vae_dir, genai::MetalMiniMaxH3VideoVae::Half::kDecoder);
  }
#endif
  m.hold(vae_dir, held > 0 ? held : model_memory::dir_weights_bytes(vae_dir),
         0, /*releases=*/true);
  // The arena and the frames it produces are sized by the clip's
  // geometry, which arrives on a beat -- generate-video declares both,
  // because it is the stage that knows the geometry at plan time.
  return m;
}

std::string
VaeDecodeStage::vae_weights_() const
{
  if (_vae_weights.empty()) { return {}; }
  return resolve_model_dir(session(), _vae_weights);
}

#ifdef VPIPE_BUILD_APPLE_SILICON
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
#endif

std::string
VaeDecodeStage::fast_decoder_file_() const
{
  if (_fast_decoder.empty() || _hf_dir.empty()) { return {}; }
#ifdef VPIPE_BUILD_APPLE_SILICON
  const std::string root = resolve_model_dir(session(), _hf_dir);
  if (builtin_vae_family(vae_resolved_(root)) != "minimax-h3") {
    return {};
  }
  return genai::MetalMiniMaxH3FastVae::resolve_weights(
      resolve_model_dir(session(), _fast_decoder));
#else
  return {};
#endif
}

#ifdef VPIPE_BUILD_APPLE_SILICON
int
VaeDecodeStage::fast_i8_tier_() const
{
  const auto ka = krea2_accel_(_accel);
  auto* mc = session() != nullptr && session()->services() != nullptr
                 ? session()->services()->metal_compute()
                 : nullptr;
  return genai::MetalMiniMaxH3FastVae::effective_i8_tier(
      ka.i8_gemm ? ka.i8_tier : -1,
      mc != nullptr && mc->supports_matrix_cores());
}
#endif

std::string
VaeDecodeStage::h3_vae_root_(const std::string& root) const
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
VaeDecodeStage::vae_resolved_(const std::string& root) const
{
  const std::string from = h3_vae_root_(root);
  if (from == root) { return resolve_vae_dir(root); }
  const std::string at = minimax_h3_parts::video_vae_at(from);
  return at.empty() ? from : at;
}

std::string
VaeDecodeStage::vae_dir_for_release_() const
{
  if (_hf_dir.empty()) { return {}; }
  // MiniMax-H3's fast decoder, when named, is the only checkpoint this
  // stage then reads: the released VAE gives its config alone.
  if (const std::string f = fast_decoder_file_(); !f.empty()) { return f; }
  // Weights named apart from the model (`vae_dir`) are what loads, so
  // they are what is claimed and released.
  if (const std::string w = vae_weights_(); !w.empty()) { return w; }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  // The one `video_vae_dir` names, where it speaks for this root -- and
  // nothing where it holds none (the load refuses it by name): never the
  // key's bare path, never the root's copy in its place.
  if (const std::string from = h3_vae_root_(root); from != root) {
    const std::string at = minimax_h3_parts::video_vae_at(from);
    return at.empty() ? std::string() : vae_claim_dir(at);
  }
  const std::string generic = vae_resolved_(root);
  // resolve_vae_dir() returns `root` UNCHANGED for a pack with no
  // `vae/config.json`, which is every Comfy-Org repack -- and naming the
  // root here would claim, and later release, the whole repository. On
  // the MiniMax-H3 repack that is 117 GB of DiT and text encoder
  // attributed to a 5 GB VAE.
  //
  // So ask the family that CAN find its own single file. Only when the
  // generic answer degenerated, so a diffusers layout keeps taking the
  // path it always did.
  //
  // Through vae_claim_dir: MiniMax-H3's released VAE is claimed where
  // its weights sit (`video_vae/source/`), as video-ref-encoder claims
  // it. Claimed here as `video_vae`, the two NESTED, and the plan kept
  // video-ref-encoder's condition alone, with this stage's decode lost.
  if (generic != root) { return vae_claim_dir(generic); }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // A registered family first, for exactly the same reason the built-in
  // arm below exists: it is the only thing that knows where its own
  // weights sit in a pack with no vae/config.json. Without it every
  // release, pool and phase-release this stage performs names the ROOT,
  // and a plugin VAE credits itself with the DiT beside it.
  if (const auto f = genai::claim_with_parts(
          session(), root, generic,
          resolve_model(session(), _hf_dir).model_type,
          genai::VaeModelFamily::kRoleVideo,
          minimax_h3_parts::resolved_bag(session(), _h3_parts))) {
    const std::string p =
        f->vae_path(root, genai::VaeModelFamily::kRoleVideo);
    if (!p.empty()) { return p; }
  }
  const std::string h3 = genai::MetalMiniMaxH3VideoVae::resolve_vae_dir(root);
  if (h3 != root) { return h3; }
#endif
  // A STANDALONE VAE degenerates the same way and for the same reason,
  // but the answer is one level further down: the checkpoint is not a
  // directory at all, it is the single freely-named safetensors inside
  // one. This MUST be the same resolver ensure_loaded_ opens the
  // WeightSet through -- a claim, a phase release and a pool_weights
  // that name the directory while the set is keyed on the file are three
  // no-ops the manager cannot report, because it has never heard of the
  // name being released.
  return resolve_vae_weights_path(generic);
}

// What the idle rule weighs the decode's working set `decode_need`
// against. A picture's decoder: its graph's peers whole (the DiT and
// encoder are back for the next beat). MiniMax-H3's video decoder
// (`_idle_phase`): what the manager holds, not its graph's folders at
// their size on disk, which name the whole 63 GB checkpoint a rank holds
// a quarter of and an encoder gone since the condition phase -- but in
// EVERY phase a decoder kept resident sits through, not the decode's
// alone: kept, it is beside the next clip's conditioning and denoise
// too, where its claim (decode-phased in a model-select graph) told the
// plan it is absent. Each phase's weights with the decoder's own, its
// declared scratch (the headroom when it declared none), the warm holds;
// the worst of them, less `decode_need`, so the caller's peers + need is
// that phase's figure (model_memory::kept_beside_every_phase). A DiT
// phased to the denoise (`destroy`) or a rank's small share leaves the
// decode phase roomy; the denoise beside it may not be.
std::size_t
VaeDecodeStage::idle_footprint_(std::size_t decode_need) const
{
  if (_idle_phase.empty()) {
    return model_memory::weight_footprint(session(), _idle_peers);
  }
  std::size_t warm = 0;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    for (const auto& w : mgr->warm_report()) { warm += w.bytes + w.kv_bytes; }
  }
  return model_memory::kept_beside_every_phase(
      session(), vae_dir_for_release_(), _idle_phase, decode_need, warm);
}

void
VaeDecodeStage::unload_vae_()
{
  // The phase claim's other half. declare_resources() promised these
  // bytes are gone before the peers that sized against them run; this is
  // where that promise is kept, and reporting it is what stops the
  // manager warning at the end of the launch that it was not.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->note_phase_released(vae_dir_for_release_());
  }

  // _wan_vae was in neither the guard nor the resets, so the idle policy
  // never unloaded a Wan VAE at all: with only _wan_vae held every
  // tested pointer was null and this returned early.
  if (!_vae && !_flux2_vae && !_wan_vae && !_h3_vae && !_h3_fast &&
      !_h3_dwd && !_plugin_dec && !_tiny) {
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
  _h3_fast.reset();
  // A DWD head's buffers are its own (its set, the adapter file's,
  // caches nothing); the set it read from is settled as the VAE's.
  if (_h3_dwd) {
    _h3_dwd.reset();
    if (auto* mgr = session()->services()->generative_model_manager()) {
      // Its arena no longer held: the phases after this see the room.
      mgr->revise_scratch(dwd_head_label_(), 0);
      if (_unload_cfg == model_memory::UnloadPolicy::kDestroy) {
        mgr->drop_weights(_h3_dwd_file);
      } else {
        mgr->pool_weights(_h3_dwd_file);
      }
    }
    _h3_dwd_file.clear();
  }
  _plugin_dec.reset();
  // The tiny decoder's MemBlock memories are its scratch: an open stream
  // keeps it, and it goes with the stream's last beat.
  if (_tiny && !_tiny_stream) {
    _tiny.reset();
    _tiny_tried = false;
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->pool_weights(_tiny_path);
    }
  }
  // SETTLE IT NOW that the borrow has ended. `destroy` is the caller
  // asking for the bytes back, which parking does not do; anything else
  // keeps the checkpoint for the next clip, purgeable, so a peer that
  // genuinely needs the room takes it through reclaim_at_least() and one
  // that does not leaves the next decode nothing to reload.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    const std::string vdir = vae_dir_for_release_();
    if (_unload_cfg == model_memory::UnloadPolicy::kDestroy) {
      mgr->drop_weights(vdir);
    } else {
      mgr->pool_weights(vdir);
    }
  }
  _unloaded = true;
  _quiet_reload = true;
  session()->log_debug(fmt("VaeDecodeStage('{}'): VAE decoder unloaded (idle)",
                           this->id()));
}

void
VaeDecodeStage::reload_vae_()
{
  if (!_unloaded) { return; }
  _unloaded = false;
  _load_attempted = false;      // let ensure_loaded_ run its body again
  ensure_loaded_();
}

bool
VaeDecodeStage::ensure_h3_dwd_(const std::string& file, bool warm_only)
{
  // Compared as the manager keys it (canonical): the plan names the head
  // as generate-video resolves its adapter, the beat as the DiT holds it
  // -- spelled apart, the head taken back would be freed and read again.
  const std::string canon = dwd_canonical(file);
  if (_h3_dwd && _h3_dwd_file == canon) { return true; }
  _h3_dwd.reset();
  _h3_dwd_file.clear();
  // KEPT WARM by an earlier graph (keep_loaded): the same file, tier and
  // tuning -- taken back before anything is read.
  const int i8_tier = fast_i8_tier_();
  const std::string key = dwd_warm_key(canon, i8_tier, _autotune);
  if (!file.empty() && _keep_loaded > 0 && !_unload_idle) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      if (auto warm = mgr->take_warm<genai::MetalMiniMaxH3FastVae>(
              kH3DwdWarmKind, canon, key)) {
        _h3_dwd = std::move(warm);
        _h3_dwd_file = canon;
        _h3_dwd_warm_key = key;
        mgr->revise_scratch(dwd_head_label_(), _h3_dwd->weight_bytes());
        load_note_(fmt("VaeDecodeStage('{}'): the DWD pixel head kept warm "
                       "is taken back", this->id()));
        return true;
      }
    }
  }
  if (warm_only) { return false; }
  auto* mc = session()->services()->metal_compute();
  std::shared_ptr<genai::WeightSet> ws =
      file.empty() ? nullptr : genai::open_weight_set(file, session());
  genai::MetalMiniMaxH3FastVae::Config fcfg;
  std::string ferr;
  if (!ws || !genai::MetalMiniMaxH3FastVae::config_from_dwd(*ws, &fcfg,
                                                            &ferr)) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): the DWD beat names '{}', which holds no pixel "
        "head ({}); skipping", this->id(), file,
        ferr.empty() ? std::string("unreadable") : ferr));
    return false;
  }
  // The fast decoder's tiers: the stage's i8 tier and tuning (its ANE
  // share is the released decoders' grant, not this head's).
  fcfg.i8_tier = i8_tier;
  fcfg.autotune = _autotune;
  const auto t0 = std::chrono::steady_clock::now();
  _h3_dwd = genai::MetalMiniMaxH3FastVae::load(ws, mc, fcfg, &ferr);
  if (!_h3_dwd) {
    session()->warn(fmt("VaeDecodeStage('{}'): the DWD pixel head in '{}' did "
                        "not load ({}); skipping", this->id(), file, ferr));
    return false;
  }
  _h3_dwd_file = canon;
  _h3_dwd_warm_key = key;
  // What it holds, at the tier that engaged.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(dwd_head_label_(), _h3_dwd->weight_bytes());
  }
  load_note_(fmt(
      "VaeDecodeStage('{}'): DWD pixel head from '{}' in {:.1f} s -- {} "
      "layers over {}-wide features, {} MB held; GEMMs {}, attention {}",
      this->id(), file,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      fcfg.n_layers, fcfg.feature_dim, _h3_dwd->weight_bytes() >> 20,
      _h3_dwd->matrix_cores() ? "matmul2d" : "steel",
      _h3_dwd->nax_attention() ? "matrix-core flash" : "steel flash"));
  return true;
}

bool
VaeDecodeStage::ensure_wan_vae_()
{
  if (_wan_vae) { return true; }
  if (!_wan_deferred) { return false; }
  _wan_deferred = false;
  auto* mc = session()->services()->metal_compute();
  const std::string root = resolve_model_dir(session(), _hf_dir);
  const std::string vae_dir = resolve_vae_dir(root);
  genai::MetalWanVae::Config wcfg;
  std::string werr;
  if (!genai::MetalWanVae::config_from_json(vae_dir, wcfg, &werr) &&
      !genai::MetalWanVae::config_for_native_checkpoint(vae_dir, wcfg)) {
    session()->error(fmt(
        "VaeDecodeStage('{}'): {}; inert", this->id(), werr));
    return false;
  }
  std::shared_ptr<genai::WeightSet> ws =
      genai::open_weight_set(resolve_vae_weights_path(vae_dir), session());
  if (mc == nullptr || !ws) {
    session()->error(fmt(
        "VaeDecodeStage('{}'): no readable checkpoint under '{}'; inert",
        this->id(), vae_dir));
    return false;
  }
  load_note_(fmt("VaeDecodeStage('{}'): loading Wan video VAE from '{}'",
                 this->id(), vae_dir));
  // Decode-only: the encoder half is the vae-encode stage's business.
  wcfg.autotune = _autotune;
  _wan_vae = genai::MetalWanVae::load(ws, mc, wcfg, /*with_encoder=*/false);
  if (!_wan_vae) {
    session()->error(fmt(
        "VaeDecodeStage('{}'): failed to load the Wan VAE from '{}'; inert",
        this->id(), vae_dir));
  }
  return _wan_vae != nullptr;
}

bool
VaeDecodeStage::ensure_tiny_()
{
  if (_tiny) { return true; }
  if (_tiny_tried) { return false; }
  _tiny_tried = true;
  auto* mc = session()->services()->metal_compute();
  const std::string root = resolve_model_dir(session(), _hf_dir);
  genai::FlashVsrLayout layout;
  if (!genai::resolve_flashvsr_layout(root, &layout) ||
      layout.tiny_decoder.empty()) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): the latents ask for the model's tiny decoder "
        "and '{}' has no {} beside it; decoding with the VAE", this->id(),
        root, genai::FlashVsrTinyDecoder::kFile));
    return false;
  }
  std::string err;
  _tiny_path = layout.tiny_decoder;
  if (mc != nullptr) {
    _tiny = genai::FlashVsrTinyDecoder::load(
        genai::open_weight_set(_tiny_path, session()), mc, &err);
  }
  if (!_tiny) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): the tiny decoder at '{}' did not load ({}); "
        "decoding with the VAE", this->id(), _tiny_path,
        err.empty() ? "no metal-compute backend" : err));
    return false;
  }
  load_note_(fmt(
      "VaeDecodeStage('{}'): loading FlashVSR's tiny decoder from '{}' -- "
      "a TAEHV decoder conditioned on the source pictures", this->id(),
      _tiny_path));
  return true;
}


void
VaeDecodeStage::ensure_loaded_()
{
  if (_load_attempted) { return; }   // idempotent: load at most once
  _load_attempted = true;
  if (_hf_dir.empty()) {
    session()->error(fmt(
        "VaeDecodeStage('{}'): no model -- set config.hf_dir or wire a "
        "model-select source to the model iport; inert", this->id()));
    return;
  }
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  if (mc == nullptr) {
    session()->error(fmt(
        "VaeDecodeStage('{}'): no metal-compute backend on this session; "
        "the stage is inert", this->id()));
    return;
  }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  // FLUX.3 in BFL's own layout keeps its VAE as ae.safetensors at the
  // root: say that, rather than reporting the root's config as a VAE
  // config with no latent statistics.
  if (genai::flux3::is_bfl_root_layout(root)) {
    session()->error(fmt("VaeDecodeStage('{}'): {}; inert", this->id(),
                         genai::flux3::bfl_root_layout_message(root)));
    return;
  }
  // An out-of-tree family gets asked FIRST, and it has to happen here --
  // before the unload verdict and before open_weight_set below. Both of
  // those assume the diffusers layout: resolve_vae_dir returns `root`
  // unchanged for a pack with no `vae/config.json`, vae_family_ then
  // falls through to "krea2", and open_weight_set(root) would index
  // whatever else lives in that tree (for LTX-2.5, 39 GB of DiT).
  const std::string probe_vae_dir = resolve_vae_dir(root);
  if (!_family_probed) {
    _family_probed = true;
    // Through the stage's part keys where the family reads its parts
    // apart (MAGI-2's turbo decoder: video_vae_dir).
    _vae_family_ref = genai::claim_with_parts(
        session(), root, probe_vae_dir,
        resolve_model(session(), _hf_dir).model_type,
        genai::VaeModelFamily::kRoleVideo,
        minimax_h3_parts::resolved_bag(session(), _h3_parts));
    _vae_family = _vae_family_ref.get();
  }
  // `vae/` for every diffusers checkpoint, `video_vae/source/` for
  // MiniMax-H3 -- or the H3 video VAE `video_vae_dir` names, never for a
  // registered family's root (vae_resolved_). Shared with vae-encode so
  // the two halves of one model can never resolve to different
  // directories.
  const std::string vae_dir =
      _vae_family != nullptr ? probe_vae_dir : vae_resolved_(root);
  // Idle-unload decision (auto: the DiT + text encoder of this same pipeline are
  // resident during a run, so size the box against THEIR weights -- the VAE's
  // own are small, it is the decode working set that has to fit beside them).
  if (!_unload_resolved) {
    _unload_resolved = true;
    // The built-in guess is the DIFFUSERS spelling, which sums to ZERO on
    // a Comfy-style pack -- and a zero peer footprint reads as "roomy,
    // keep the VAE resident", which beside a 39 GB DiT is the exact wrong
    // answer. A registered family names its own peers instead.
    const std::vector<std::string> peers =
        (_vae_family != nullptr)
            ? _vae_family->idle_peers(root)
            : std::vector<std::string>{
                  (std::filesystem::path(root) / "transformer").string(),
                  minimax_h3_parts::text_encoder_peer(session(), _h3_parts,
                                                      root),
                  (std::filesystem::path(root) / "mllm").string()};
    _idle_peers = peers;
    // MiniMax-H3's video decoder runs ONCE a clip, after the denoise:
    // beside what the DECODE phase holds -- its DiT let go by then (or
    // kept warm, its share of a split DiT 15 GB where the checkpoint is
    // 63), the text encoder long gone -- not every peer at its size on
    // disk. Counted whole, a 64 GB Mac read 79 GB of peers and dropped
    // the decoder after every clip, the keep_loaded hold with it. A
    // picture graph's decoder runs between its denoises, and keeps the
    // whole-graph answer.
    {
      std::string unk;
      _idle_phase = _vae_family == nullptr &&
                            builtin_vae_family(vae_dir, &unk) ==
                                "minimax-h3"
                        ? model_memory::kPhaseDecode
                        : std::string_view();
    }
    // The decode ARENA, if the stage that has the geometry declared one.
    //
    // This is the quantity the decision was always about and could not
    // name: the VAE's own weights are small, and what has to fit beside
    // the peers is the working set. Until it was declared the only
    // stand-in was kHeadroom -- a flat 6 GB that is wildly wrong in both
    // directions, being ~3x the FLUX.2 arena at 1024^2 and less than
    // half of it at 2K.
    //
    // 0 when nothing declared one (no generate-image in the graph, an
    // unreadable VAE config), and then this falls back to exactly the
    // old behaviour rather than to a guess of its own.
    const std::size_t arena =
        model_memory::scratch_footprint(session(), model_memory::kPhaseDecode);
    const std::size_t need = arena > 0 ? arena : model_memory::kHeadroom;
    const std::size_t fp = idle_footprint_(need);
    switch (_unload_cfg) {
      case model_memory::UnloadPolicy::kAlways: _unload_idle = true;  break;
      case model_memory::UnloadPolicy::kNever:  _unload_idle = false; break;
      default: {
        const std::size_t ram = model_memory::phys_ram();
        _unload_idle = ram != 0 && ram < fp + need;
        break;
      }
    }
    session()->log_debug(fmt(
        "VaeDecodeStage('{}'): peer footprint {} MB + {} MB {} vs {} MB "
        "RAM, unload_when_idle={} -> {}", this->id(), fp >> 20, need >> 20,
        arena > 0 ? "declared decode arena" : "headroom (no arena declared)",
        model_memory::phys_ram() >> 20,
        model_memory::unload_policy_name(_unload_cfg),
        _unload_idle ? "UNLOAD after each beat" : "keep resident"));
  }
  namespace fs = std::filesystem;

  if (_vae_family != nullptr) {
    // `_family` carries the tag so the log lines read like a built-in's,
    // but every dispatch is guarded on the POINTER -- a family that
    // tagged itself "wan" still cannot fall into the wan branch.
    _family = std::string(_vae_family->tag());
    genai::VaeModelCreateArgs args;
    args.root       = root;
    args.vae_dir    = vae_dir;
    args.model_type = resolve_model(session(), _hf_dir).model_type;
    args.metal      = mc;
    args.session    = session();
    try {
      _plugin_dec = _vae_family->load_decoder(args);
    } catch (const std::exception& e) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): VAE family '{}' threw loading '{}': {}; "
          "inert", this->id(), _family, root, e.what()));
      return;
    } catch (...) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): VAE family '{}' threw a non-standard "
          "exception loading '{}'; inert", this->id(), _family, root));
      return;
    }
    if (!_plugin_dec) {
      // The family already said why through args.session.
      return;
    }
    load_note_(fmt(
        "VaeDecodeStage('{}'): VAE family '{}' loaded -- {} latent channels, "
        "1/{} spatial, {}x temporal ({:.1f} MB)", this->id(), _family,
        _plugin_dec->latent_channels(), _plugin_dec->spatial_compression(),
        _plugin_dec->temporal_compression(),
        (double)_plugin_dec->resident_bytes() / (1024.0 * 1024.0)));
    return;                        // NOT the built-in chain below
  }

  // A `video_vae_dir` that holds no H3 video VAE: refused by name, never
  // answered from the root's copy (minimax-h3-parts.h).
  if (h3_vae_root_(root) != root) {
    if (const std::string bad = minimax_h3_parts::problem(
            session(), _h3_parts, root, minimax_h3_parts::kVideoVae);
        !bad.empty()) {
      session()->error(fmt("VaeDecodeStage('{}'): {}; inert", this->id(),
                           bad));
      return;
    }
  } else if (const std::string n =
                 minimax_h3_parts::passed_over(_h3_parts, root);
             !n.empty()) {
    session()->log_debug(fmt("VaeDecodeStage('{}'): {}", this->id(), n));
  }
  std::string unknown_class;
  _family = builtin_vae_family(vae_dir, &unknown_class);
  if (_family.empty()) {
    // Refused BY NAME. Read as the default it would have been opened as
    // a Qwen-Image VAE and failed on whatever that model checks first.
    session()->error(fmt(
        "VaeDecodeStage('{}'): '{}' names the VAE class '{}', which nothing "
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
    load_note_(fmt("VaeDecodeStage('{}'): the VAE's weights from '{}', its "
                   "config from '{}'", this->id(), ws_override, vae_dir));
  }
  std::shared_ptr<genai::WeightSet> ws =
      genai::open_weight_set(ws_dir, session());
  if (!ws) {
    session()->error(fmt(
        "{}('{}'): no readable checkpoint under '{}'; inert",
        "VaeDecodeStage", this->id(), vae_dir));
    return;
  }
  if (_family == "flux2") {
    // FLUX.2 AutoencoderKLFlux2: read the geometry from config.json; the latent
    // whitening (patch + BatchNorm) is internal, so no latents_mean/std here.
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
    fcfg.autotune = _autotune;
    _vae_warm_key = fmt("flux2|{}|{}|{} {} {} {} {} {} {} {}|tune {}", vae_dir,
                        ws_dir, fcfg.patch, fcfg.latent_channels,
                        fcfg.norm_groups, fcfg.block_out[0],
                        fcfg.block_out[1], fcfg.block_out[2],
                        fcfg.block_out[3], fcfg.layers_per_block,
                        fcfg.autotune ? 1 : 0)();
    // i8_gemm, settled in the ctor: flags on the model, no weights of its
    // own (the int8 weight is folded per call), so a warm model takes
    // this graph's setting as a fresh one does.
    auto settle_accel = [&] {
      const auto ka = krea2_accel_(_accel);
      _flux2_vae->set_accel({ka.i8_gemm, ka.i8_tier});
      if (const std::string note = _flux2_vae->accel_note(); !note.empty()) {
        session()->log_normal(
            fmt("VaeDecodeStage('{}'): {}", this->id(), note));
      }
    };
    if (_keep_loaded > 0 && !_unload_idle) {
      if (auto* mgr = session()->services()->generative_model_manager()) {
        if (auto warm = mgr->take_warm<genai::MetalFlux2Vae>(
                kFlux2VaeWarmKind, vae_dir_for_release_(), _vae_warm_key)) {
          _flux2_vae = std::move(warm);
          load_note_(fmt("VaeDecodeStage('{}'): the AutoencoderKL kept "
                         "warm is taken back", this->id()));
          settle_accel();
          return;
        }
      }
    }
    load_note_(fmt(
        "VaeDecodeStage('{}'): loading 2D AutoencoderKL ({}) from '{}'",
        this->id(), fcfg.patch > 1 ? "FLUX.2, patchified" : "plain", vae_dir));
    _flux2_vae = genai::MetalFlux2Vae::load(ws, mc, fcfg);
    if (!_flux2_vae) {
      session()->error(fmt(
          "VaeDecodeStage('{}'): failed to load the AutoencoderKL from '{}'; "
          "inert",
          this->id(), vae_dir));
      return;
    }
    settle_accel();
    return;
  }

  // A DWD beat decodes with its adapter's pixel head: no VAE weights
  // until a latent asks for them.
  if (_family == "minimax-h3" && _want_dwd) {
    _h3_deferred = true;
    return;
  }
  if (_family == "minimax-h3" && !_fast_decoder.empty()) {
    // THE FAST DECODER: its own weights, the released VAE's config (the
    // latent statistics) and nothing else of it.
    const std::string file = fast_decoder_file_();
    std::string ferr;
    if (file.empty()) {
      genai::MetalMiniMaxH3FastVae::resolve_weights(
          resolve_model_dir(session(), _fast_decoder), &ferr);
      session()->error(fmt("VaeDecodeStage('{}'): fast_decoder '{}': {}; "
                           "inert", this->id(), _fast_decoder, ferr));
      return;
    }
    std::shared_ptr<genai::WeightSet> fws =
        genai::open_weight_set(file, session());
    genai::MetalMiniMaxH3FastVae::Config fcfg;
    if (!fws ||
        !genai::MetalMiniMaxH3FastVae::config_from(*fws, vae_dir, &fcfg,
                                                   &ferr)) {
      session()->error(fmt(
          "VaeDecodeStage('{}'): '{}' is not MiniMax-H3's fast decoder "
          "({}); inert", this->id(), file,
          ferr.empty() ? std::string("unreadable") : ferr));
      return;
    }
    fcfg.i8_tier = fast_i8_tier_();
    if (genai::accel::flag(&_accel, genai::accel::kAneFfn)) {
      const std::size_t bytes =
          genai::MetalMiniMaxH3FastVae::ane_runtime_bytes(fcfg);
      if (model_memory::coreml_grant(session(), ane_claim_label_(), bytes,
                                     1) > 0) {
        fcfg.ane_ffn    = true;
        fcfg.ane_rows   =
            (float)genai::accel::real(&_accel, genai::accel::kAneRows, 0.0);
        fcfg.ane_layers = (int)genai::accel::integer(
            &_accel, genai::accel::kAneLayers, 0);
        _ane_bytes = bytes;
      } else {
        session()->info(fmt(
            "VaeDecodeStage('{}'): the ANE feed-forward was requested but "
            "the plan left no room for its module ({} MB); keeping the GPU",
            this->id(), bytes >> 20));
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    fcfg.autotune = _autotune;
    // KEPT WARM by an earlier graph (keep_loaded): the same file, tier,
    // ANE share and tuning.
    _h3_vae_warm_key = fmt("{}|{}|i8 {}|ane {} {} {}|tune {}", file, vae_dir,
                           fcfg.i8_tier, fcfg.ane_ffn ? 1 : 0, fcfg.ane_rows,
                           fcfg.ane_layers, fcfg.autotune ? 1 : 0)();
    if (_keep_loaded > 0 && !_unload_idle) {
      if (auto* mgr = session()->services()->generative_model_manager()) {
        if (auto warm = mgr->take_warm<genai::MetalMiniMaxH3FastVae>(
                kH3FastWarmKind, vae_dir_for_release_(), _h3_vae_warm_key)) {
          _h3_fast = std::move(warm);
          load_note_(fmt("VaeDecodeStage('{}'): MiniMax-H3's fast decoder "
                         "kept warm is taken back", this->id()));
          return;
        }
      }
    }
    _h3_fast = genai::MetalMiniMaxH3FastVae::load(fws, mc, fcfg, &ferr);
    if (!_h3_fast) {
      session()->error(fmt(
          "VaeDecodeStage('{}'): failed to load MiniMax-H3's fast decoder "
          "from '{}' ({}); inert", this->id(), file, ferr));
      return;
    }
    const int tier = _h3_fast->i8_tier();
    load_note_(fmt(
        "VaeDecodeStage('{}'): MiniMax-H3's FAST decoder (lossy) from '{}' "
        "in {:.1f} s -- {} layers, {} MB held; GEMMs {}{}, attention {}{}",
        this->id(), file,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count(),
        fcfg.n_layers, _h3_fast->weight_bytes() >> 20,
        _h3_fast->matrix_cores() ? "matmul2d" : "steel",
        tier < 0 ? std::string()
                 : fmt(" + int8 {}", tier == 0   ? "accurate"
                                     : tier == 1 ? "fast"
                                     : tier == 2 ? "token"
                                                 : "token_plain")(),
        _h3_fast->nax_attention() ? "matrix-core flash" : "steel flash",
        fcfg.ane_ffn ? ", the ANE taking a share of each feed-forward"
                     : ""));
    return;
  }
  if (_family == "minimax-h3") {
    genai::MetalMiniMaxH3VideoVae::Config h3cfg;
    std::string h3err;
    if (!genai::MetalMiniMaxH3VideoVae::config_from_json(vae_dir, h3cfg,
                                                         &h3err)) {
      session()->error(fmt(
          "VaeDecodeStage('{}'): {}; inert", this->id(), h3err));
      return;
    }
    // The ANE tier runs only on the plan's grant: its module is one fixed
    // unit, and without the grant the config stays off.
    if (genai::accel::flag(&_accel, genai::accel::kAneFfn)) {
      const std::size_t bytes =
          genai::MetalMiniMaxH3VideoVae::ane_runtime_bytes(h3cfg);
      if (model_memory::coreml_grant(session(), ane_claim_label_(), bytes,
                                     1) > 0) {
        h3cfg.ane_ffn    = true;
        h3cfg.ane_rows   =
            (float)genai::accel::real(&_accel, genai::accel::kAneRows, 0.0);
        h3cfg.ane_layers = (int)genai::accel::integer(
            &_accel, genai::accel::kAneLayers, 0);
        _ane_bytes = bytes;
      } else {
        session()->info(fmt(
            "VaeDecodeStage('{}'): the ANE feed-forward was requested but "
            "the plan left no room for its module ({} MB); keeping the GPU",
            this->id(), bytes >> 20));
      }
    }
    h3cfg.autotune = _autotune;
    // KEPT WARM by an earlier graph (keep_loaded): the same weights, ANE
    // share and tuning.
    _h3_vae_warm_key = fmt("{}|{}|ane {} {} {}|tune {}", vae_dir,
                           ws_override, h3cfg.ane_ffn ? 1 : 0,
                           h3cfg.ane_rows, h3cfg.ane_layers,
                           h3cfg.autotune ? 1 : 0)();
    if (_keep_loaded > 0 && !_unload_idle) {
      if (auto* mgr = session()->services()->generative_model_manager()) {
        if (auto warm = mgr->take_warm<genai::MetalMiniMaxH3VideoVae>(
                kH3VaeWarmKind, vae_dir_for_release_(), _h3_vae_warm_key)) {
          _h3_vae = std::move(warm);
          load_note_(fmt("VaeDecodeStage('{}'): the MiniMax-H3 video VAE "
                         "kept warm is taken back", this->id()));
          return;
        }
      }
    }
    load_note_(fmt("VaeDecodeStage('{}'): loading the MiniMax-H3 video VAE "
                   "from '{}'", this->id(), vae_dir));
    _h3_vae = ws_override.empty()
                  ? genai::MetalMiniMaxH3VideoVae::load(vae_dir, mc, h3cfg)
                  : genai::MetalMiniMaxH3VideoVae::load(ws, mc, h3cfg);
    if (!_h3_vae) {
      session()->error(fmt(
          "VaeDecodeStage('{}'): failed to load the MiniMax-H3 video VAE "
          "from '{}'; inert", this->id(), vae_dir));
    }
    return;
  }
  if (_family == "wan") {
    // Deferred while the latents ask for the tiny decoder (FlashVSR):
    // loaded by the first one that does not.
    _wan_deferred = true;
    if (!_want_tiny) { ensure_wan_vae_(); }
    return;
  }

  genai::MetalKrea2Vae::Config cfg;   // Qwen-Image VAE defaults
  // Read the per-channel latent statistics (and z_dim / base_dim) from the
  // vae config.json; the un-whiten needs latents_mean / latents_std.
  //
  // NOT NECESSARILY THIS DIRECTORY'S. A standalone VAE ships weights and
  // nothing else, and when the model it serves is already installed, its
  // config is the authority and is already on disk -- so borrow it
  // rather than ask for a copy. resolve_vae_config_path owns that
  // choice; the checkpoint's own file still wins when it has one.
  const std::string cfg_path = resolve_vae_config_path(
      session(), _hf_dir, vae_dir, "AutoencoderKLQwenImage");
  if (!cfg_path.empty() &&
      cfg_path != (fs::path(vae_dir) / "config.json").string()) {
    // Said out loud, every time. Which sixteen numbers un-whitened a
    // latent is not something to infer silently: borrowed from the
    // wrong parent it is a colour grade nobody can trace back.
    load_note_(fmt(
        "VaeDecodeStage('{}'): '{}' carries no config.json; taking the "
        "latent statistics from '{}'", this->id(), vae_dir, cfg_path));
  }
  const bool have_config = !cfg_path.empty();
  {
    std::ifstream in(cfg_path);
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
    // TWO DIFFERENT FAULTS, and the old message named neither. It
    // reported "0/0 of z_dim 16", which is what an ABSENT config.json
    // produces -- and a reader with no config at all looks for the
    // statistics inside a file that is not there. A STANDALONE VAE
    // checkpoint is exactly the case where the file can be missing on
    // its own (the weights are one safetensors and the config is
    // fetched beside them), so say which of the two happened and name
    // the path, because the fix for the first is to put a file there.
    if (!have_config) {
      session()->error(fmt(
          "VaeDecodeStage('{}'): no config.json at '{}' and no installed "
          "parent model to take one from, so the per-channel "
          "latents_mean / latents_std that un-whiten a latent are unknown "
          "and the stage is inert. Either register the model this VAE "
          "serves (a Krea-2 or Qwen-Image checkpoint, whose vae/config."
          "json is then used in place), or copy that file to "
          "'{}/config.json'", this->id(), vae_dir, vae_dir));
      return;
    }
    session()->error(fmt(
        "VaeDecodeStage('{}'): the config at '{}' carries {}/{} of the "
        "{} latents_mean / latents_std entries the un-whiten needs; the "
        "stage is inert", this->id(), cfg_path,
        cfg.latents_mean.size(), cfg.latents_std.size(), cfg.z_dim));
    return;
  }

  // What was built, as a warm hold's key: the weights, the config read,
  // the int8 settled (set_accel below).
  _vae_warm_key = fmt("{}|{}|{}", vae_dir, ws_dir, _accel.to_json())();
  if (_keep_loaded > 0 && !_unload_idle) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      if (auto warm = mgr->take_warm<genai::MetalKrea2Vae>(
              kKrea2VaeWarmKind, vae_dir_for_release_(), _vae_warm_key)) {
        _vae = std::move(warm);
        load_note_(fmt("VaeDecodeStage('{}'): the Qwen-Image VAE kept "
                       "warm is taken back", this->id()));
        return;
      }
    }
  }
  load_note_(fmt(
      "VaeDecodeStage('{}'): loading Qwen-Image VAE from '{}'", this->id(),
      vae_dir));
  cfg.autotune = _autotune;
  _vae = genai::MetalKrea2Vae::load(ws, mc, cfg);
  if (!_vae) {
    session()->error(fmt(
        "VaeDecodeStage('{}'): failed to load the VAE from '{}'; inert",
        this->id(), vae_dir));
    return;
  }
  // i8_gemm, settled in the ctor. After the load: what it can take
  // depends on the attention member the load measured.
  _vae->set_accel(krea2_accel_(_accel));
  if (const std::string note = _vae->accel_note(); !note.empty()) {
    session()->log_normal(fmt("VaeDecodeStage('{}'): {}", this->id(), note));
  }
  session()->log_debug(fmt(
      "VaeDecodeStage('{}'): VAE ready from '{}' (z_dim {}, base_dim {}, "
      "num_res_blocks {})", this->id(), vae_dir, cfg.z_dim, cfg.base_dim,
      cfg.num_res_blocks));
}


namespace {

// Carry the generating model forward. generate-image stamps `model_name` onto
// the latent's sideband; the decoded image inherits it so a downstream
// save-image can record what produced the pixels. Anything else already on
// the latent's sideband is left behind -- it describes the LATENT, not the
// image -- and nothing is invented when the producer sent no name.
void
forward_model_name_(const TensorBeatPayload& src, TensorBeat& dst)
{
  provenance::carry_model_name(src.sideband, dst.sideband);
}

// BFL's single-reference edit generates on the reference's padded canvas
// and keeps only the picture: sideband::kCropBox on the latent (from
// image-resample `pad_to_grid`, through vae-encode and generate-image)
// says where it sits. Cut the decoded planar [C, H, W] canvas to it. A box
// that is not a rectangle inside the picture is left alone. True if cut.
// The same box as a rectangle of a W x H picture, for a caller that cuts
// as it converts. False (the whole picture) when there is no box or it is
// not a rectangle strictly inside the picture.
bool
crop_rect_(const TensorBeatPayload& lat, int W, int H, int* x0, int* y0,
           int* cw, int* ch)
{
  *x0 = 0; *y0 = 0; *cw = W; *ch = H;
  if (!lat.sideband.is_object()) { return false; }
  FlexData sb = lat.sideband;            // as_object() is a view: keep it
  auto so = sb.as_object();
  if (!so.contains(sideband::kCropBox)) { return false; }
  FlexData box = so.at(sideband::kCropBox);
  if (!box.is_array() || box.as_array().size() != 4) { return false; }
  int b[4];
  for (int i = 0; i < 4; ++i) {
    b[i] = (int)box.as_array()[(std::size_t)i].as_int(-1);
  }
  if (b[0] < 0 || b[1] < 0 || b[2] > W || b[3] > H || b[2] <= b[0] ||
      b[3] <= b[1] || (b[2] - b[0] == W && b[3] - b[1] == H)) {
    return false;
  }
  *x0 = b[0]; *y0 = b[1]; *cw = b[2] - b[0]; *ch = b[3] - b[1];
  return true;
}

bool
crop_to_box_(const TensorBeatPayload& lat,
             std::unique_ptr<TensorBeatPayload>& out)
{
  if (!lat.sideband.is_object() || out == nullptr ||
      out->shape.size() != 3) {
    return false;
  }
  FlexData sb = lat.sideband;            // as_object() is a view: keep it
  auto so = sb.as_object();
  if (!so.contains(sideband::kCropBox)) { return false; }
  FlexData box = so.at(sideband::kCropBox);
  if (!box.is_array() || box.as_array().size() != 4) { return false; }
  int b[4];
  for (int i = 0; i < 4; ++i) {
    b[i] = (int)box.as_array()[(std::size_t)i].as_int(-1);
  }
  const int C = (int)out->shape[0], H = (int)out->shape[1];
  const int W = (int)out->shape[2];
  if (b[0] < 0 || b[1] < 0 || b[2] > W || b[3] > H || b[2] <= b[0] ||
      b[3] <= b[1] || (b[2] - b[0] == W && b[3] - b[1] == H)) {
    return false;
  }
  const int cw = b[2] - b[0], ch = b[3] - b[1];
  const std::size_t esz = TensorBeat::byte_size_of(out->dtype);
  const auto src = out->materialize_contiguous();
  auto cut = std::make_unique<TensorBeatPayload>();
  cut->dtype = out->dtype;
  cut->shape = {C, ch, cw};
  cut->sideband = out->sideband;
  cut->resize_contiguous((std::size_t)C * ch * cw);
  for (int c = 0; c < C; ++c) {
    for (int y = 0; y < ch; ++y) {
      std::memcpy(cut->bytes_() + (((std::size_t)c * ch + y) * cw) * esz,
                  src.data() + (((std::size_t)c * H + b[1] + y) * W + b[0])
                                   * esz,
                  (std::size_t)cw * esz);
    }
  }
  out = std::move(cut);
  return true;
}

// A picture made on a canvas other than the size asked for comes back at
// that size (sideband::kResizeTo [w, h] on the latent), resized as its
// reference does on its 8-bit pixels: Pillow's BICUBIC
// (sideband::kResizeFilter "bicubic") or Lanczos (the default). An F16
// picture is rounded to 8 bits for it, as the reference's is. True if
// resized; `why` names a resize asked for and not done.
bool
resize_back_(const TensorBeatPayload& lat,
             std::unique_ptr<TensorBeatPayload>& out, std::string* why)
{
  if (!lat.sideband.is_object() || out == nullptr ||
      out->shape.size() != 3) {
    return false;
  }
  FlexData sb = lat.sideband;            // as_object() is a view: keep it
  auto so = sb.as_object();
  if (!so.contains(sideband::kResizeTo)) { return false; }
  const FlexData rz = so.at(sideband::kResizeTo);
  if (!rz.is_array() || rz.as_array().size() != 2) { return false; }
  const int rw = (int)rz.as_array().at(0).as_int(0);
  const int rh = (int)rz.as_array().at(1).as_int(0);
  const int C = (int)out->shape[0], H = (int)out->shape[1];
  const int W = (int)out->shape[2];
  if (rw <= 0 || rh <= 0 || (rw == W && rh == H)) { return false; }
  std::string filter = "lanczos";
  if (so.contains(sideband::kResizeFilter)) {
    filter = std::string(so.at(sideband::kResizeFilter).as_string(""));
  }
  if (filter != "lanczos" && filter != "bicubic") {
    *why = fmt("unknown resize filter '{}'", filter)();
    return false;
  }
  if (filter == "lanczos" && C != 3) {
    *why = "the Lanczos resize takes RGB only";
    return false;
  }
  const bool f16 = out->dtype == TensorBeat::DType::F16;
  if (!f16 && out->dtype != TensorBeat::DType::U8) {
    *why = "the picture is neither U8 nor F16";
    return false;
  }
  const std::size_t n = (std::size_t)C * H * W;
  const auto src = out->materialize_contiguous();
  std::vector<std::uint8_t> px;
  const std::uint8_t* p8 = src.data();
  if (f16) {
    px.resize(n);
    const auto* h = reinterpret_cast<const _Float16*>(src.data());
    for (std::size_t i = 0; i < n; ++i) {
      float u = (float)h[i];
      if (!(u > 0.0f)) { u = 0.0f; }
      if (u > 1.0f) { u = 1.0f; }
      px[i] = (std::uint8_t)std::lround(u * 255.0f);
    }
    p8 = px.data();
  }
  std::vector<std::uint8_t> rs;
  if (filter == "bicubic") {
    rs.resize((std::size_t)C * rh * rw);
    genai::pil_resize_bicubic_u8(p8, C, H, W, rs.data(), rh, rw);
  } else if (!genai::minimax_h3::resize_lanczos_planar_rgb(p8, H, W, rh, rw,
                                                           &rs)) {
    *why = "the Lanczos resize failed";
    return false;
  }
  auto res = std::make_unique<TensorBeatPayload>();
  res->dtype = out->dtype;
  res->shape = {C, rh, rw};
  res->sideband = out->sideband;
  const std::size_t m = (std::size_t)C * rh * rw;
  res->resize_contiguous(m);
  if (f16) {
    auto* d = reinterpret_cast<_Float16*>(res->bytes_());
    for (std::size_t i = 0; i < m; ++i) {
      d[i] = (_Float16)((float)rs[i] / 255.0f);
    }
  } else {
    std::memcpy(res->bytes_(), rs.data(), m);
  }
  out = std::move(res);
  return true;
}

// What resize_back_ holds on the host beside the decoded C x H x W
// picture it is handed, at most (a crop first only makes it less): the
// picture read contiguous, its 8-bit copy (F16), Pillow's horizontal
// pass, the resized pixels and the beat they go out in. 0 when the
// latent asks for no resize.
std::size_t
resize_back_bytes_(const TensorBeatPayload& lat, int C, int H, int W,
                   std::size_t elt)
{
  if (!lat.sideband.is_object()) { return 0; }
  FlexData sb = lat.sideband;            // as_object() is a view: keep it
  auto so = sb.as_object();
  if (!so.contains(sideband::kResizeTo)) { return 0; }
  const FlexData rz = so.at(sideband::kResizeTo);
  if (!rz.is_array() || rz.as_array().size() != 2) { return 0; }
  const std::size_t rw = (std::size_t)std::max<std::int64_t>(
      0, rz.as_array().at(0).as_int(0));
  const std::size_t rh = (std::size_t)std::max<std::int64_t>(
      0, rz.as_array().at(1).as_int(0));
  if (rw == 0 || rh == 0) { return 0; }
  const std::size_t c = (std::size_t)C, in = c * H * W;
  return in * elt + in + c * H * rw + c * rh * rw * (1 + elt);
}

// One decoded sample, already mapped to 0..1, into a picture of either
// dtype: U8 rounded, F16 as it is -- both clamped to 0..1 (NaN to 0), as
// the reference's PIL conversion clamps.
inline void
put_unit_(TensorBeatPayload& out, std::size_t i, float unit)
{
  if (!(unit > 0.0f)) { unit = 0.0f; }
  if (unit > 1.0f) { unit = 1.0f; }
  if (out.dtype == TensorBeat::DType::F16) {
    reinterpret_cast<_Float16*>(out.bytes_())[i] = (_Float16)unit;
  } else {
    out.bytes_()[i] = (std::uint8_t)std::lround(unit * 255.0f);
  }
}

// The colour fix an IMAGE latent announces (sideband::kColorRefFrames 1,
// kColorRefMethod, kColorRefSigma) and the picture read for it.
struct ImageColorRef {
  bool announced = false;
  bool wired = false;                    // color_reference has a source
  std::string method;                    // gaussian | adain | none | ...
  double sigma = 5.0;
  std::unique_ptr<BeatPayloadIntf> pic;  // null: nothing wired or EOS
};

// A decode, [C, H, W] f16 in [-1, 1], into `out` at 0..1 -- corrected
// first by the fix `cr` asks for, on the decode BEFORE it is rounded to
// 8 bits (the release corrects its 8-bit picture), against a picture of
// the decode's own size. Returns why an asked-for fix did not run ("" if
// it ran or none was asked).
//
// Host scratch: two or three planes of floats at a time (12 B a pixel),
// far inside the decode arena that is declared for this decode.
std::string
put_decode_(TensorBeatPayload& out, const _Float16* rp, int C, int H, int W,
            const ImageColorRef& cr)
{
  const std::size_t plane = (std::size_t)H * W;
  const bool gaussian = cr.method == "gaussian";
  const bool adain = cr.method == "adain";
  const auto* ref = cr.pic
      ? dynamic_cast<const TensorBeatPayload*>(cr.pic.get()) : nullptr;
  std::string why;
  if (cr.announced && !gaussian && !adain && cr.method != "none") {
    why = cr.method.empty() || cr.method == "wavelet"
        ? "an image decoder runs `gaussian` or `adain`, not the wavelet "
          "stack"
        : "unknown method '" + cr.method + "'";
  } else if ((gaussian || adain) && ref == nullptr) {
    // Unwired was said where the picture would have been read.
    if (cr.wired) { why = "no picture came for it"; }
  } else if (gaussian || adain) {
    const auto& s = ref->shape;
    const bool lead = s.size() == 4 && s[0] == 1;
    const bool ok_dtype = ref->dtype == TensorBeat::DType::U8 ||
                          ref->dtype == TensorBeat::DType::F16 ||
                          ref->dtype == TensorBeat::DType::F32;
    if (!ok_dtype || !ref->strides.empty() ||
        (s.size() != 3 && !lead) || s[lead ? 1 : 0] != C || C != 3 ||
        s[lead ? 2 : 1] != H || s[lead ? 3 : 2] != W) {
      why = fmt("the picture is {} where the decode is RGB [3, {}, {}]",
                cr.pic->describe(), H, W)();
    }
  }
  if (!why.empty() || !(gaussian || adain) || ref == nullptr) {
    const std::size_t n = (std::size_t)C * plane;
    for (std::size_t i = 0; i < n; ++i) {
      put_unit_(out, i, ((float)rp[i] + 1.0f) * 0.5f);
    }
    return why;
  }
  const std::vector<float> taps =
      gaussian ? color_fix::gaussian_taps(cr.sigma) : std::vector<float>{};
  std::vector<float> x(plane), r(plane), tmp(gaussian ? plane : 0);
  for (int c = 0; c < C; ++c) {
    const std::size_t at = (std::size_t)c * plane;
    // The picture the release corrects is its decode in 0..1.
    for (std::size_t i = 0; i < plane; ++i) {
      x[i] = std::clamp(((float)rp[at + i] + 1.0f) * 0.5f, 0.0f, 1.0f);
    }
    if (ref->dtype == TensorBeat::DType::U8) {
      const std::uint8_t* p = ref->as_u8() + at;
      for (std::size_t i = 0; i < plane; ++i) { r[i] = (float)p[i] / 255.0f; }
    } else if (ref->dtype == TensorBeat::DType::F16) {
      const auto* p = reinterpret_cast<const _Float16*>(ref->as_f16()) + at;
      for (std::size_t i = 0; i < plane; ++i) { r[i] = (float)p[i]; }
    } else {
      const float* p = ref->as_f32() + at;
      for (std::size_t i = 0; i < plane; ++i) { r[i] = p[i]; }
    }
    if (gaussian) {
      color_fix::gaussian(x.data(), r.data(), tmp.data(), H, W, taps);
    } else {
      color_fix::adain(x.data(), r.data(), plane);
    }
    for (std::size_t i = 0; i < plane; ++i) { put_unit_(out, at + i, x[i]); }
  }
  return {};
}

}  // namespace

#ifdef VPIPE_BUILD_APPLE_SILICON

std::unique_ptr<TensorBeatPayload>
VaeDecodeStage::held_beat_(const HeldFrame& h) const
{
  if (h.unit.size() != (std::size_t)3 * h.H * h.W || h.H <= 0) {
    return nullptr;
  }
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = _out_dtype;
  out->shape = {3, h.H, h.W};
  out->resize_contiguous(h.unit.size());
  for (std::size_t i = 0; i < h.unit.size(); ++i) {
    put_unit_(*out, i, h.unit[i]);
  }
  out->sideband = h.sb;
  return out;
}

std::unique_ptr<TensorBeatPayload>
VaeDecodeStage::begin_clip_(RuntimeContext& ctx, int F, int H, int W) const
{
  // Nothing wired, nothing built. Returning null rather than a flag
  // means no caller can hold a flag that disagrees with a pointer.
  if (!(ctx.num_oports() > 1 && ctx.has_consumers(1))) { return nullptr; }
  if (F <= 0 || H <= 0 || W <= 0) { return nullptr; }
  auto clip = std::make_unique<TensorBeatPayload>();
  clip->dtype = _out_dtype;  // the frames' own
  clip->shape = {(std::int64_t)F, 3, (std::int64_t)H, (std::int64_t)W};
  clip->resize_contiguous((std::size_t)F * 3 * (std::size_t)H * W);
  return clip;
}

void
VaeDecodeStage::add_to_clip_(TensorBeatPayload* clip, int f,
                             const TensorBeatPayload& frame)
{
  if (clip == nullptr) { return; }
  const std::size_t per = frame.byte_size();
  if (per == 0) { return; }
  const std::size_t off = (std::size_t)f * per;
  // Bounds-checked rather than trusted: F comes from the decoder and
  // the frame geometry from the family, and a clip built from a
  // disagreement between them would be a heap overwrite, not a bad
  // picture.
  if (off + per > clip->byte_size()) { return; }
  std::memcpy(clip->bytes_() + off, frame.bytes_(), per);
}

void
VaeDecodeStage::finish_clip_(TensorBeatPayload* clip, double fps,
                             const TensorBeatPayload& src) const
{
  if (clip == nullptr) { return; }
  // The same keys temporal-stack puts on a stacked video group, so a
  // consumer cannot tell where its clip was built. `frames` is read off
  // the leading extent rather than being a second opinion about it.
  FlexData sb = FlexData::make_object();
  sb.as_object().insert_or_assign(
      sideband::kFrames,
      FlexData::make_int(clip->shape.empty() ? 0 : clip->shape[0]));
  sb.as_object().insert_or_assign(sideband::kFps, FlexData::make_real(fps));
  clip->sideband = std::move(sb);
  forward_model_name_(src, *clip);
}

bool
VaeDecodeStage::tp_split_asked_() const
{
  if (!_tp_cfg.is_object()) { return false; }
  auto o = _tp_cfg.as_object();
  return o.contains("ranks") && o.at("ranks").as_int(1) >= 2;
}

VaeDecodeStage::DecodeSplit
VaeDecodeStage::decode_split_open_(int LT, int lh, int lw,
                                   RuntimeContext& ctx)
{
  DecodeSplit sp;
  if (!_tp_cfg.is_object() || !_h3_vae) { return sp; }
  if (_tp_teardown.joinable()) { _tp_teardown.join(); }
  auto o = _tp_cfg.as_object();
  auto num = [&](const char* k, int d) {
    return o.contains(k) ? (int)o.at(k).as_int(d) : d;
  };
  const int rank = num("rank", 0), ranks = num("ranks", 1);
  if (ranks < 2) { return sp; }
  auto whole = [&](const std::string& why) {
    session()->warn(fmt("VaeDecodeStage('{}'): tensor_parallel: {}; the "
                        "clip decoded whole here", this->id(), why));
    return DecodeSplit{};
  };
  if (ranks != 2 || rank < 0 || rank >= ranks) {
    return whole("a split decode is two ranks");
  }
  // This rank's span of the units: decode_share's fractions, both ranks
  // rounding the one they share alike; unsaid, halves. Whether the two
  // spans tile the units is checked when the ranks swap headers.
  double a = (double)rank / ranks, b = (double)(rank + 1) / ranks;
  const FlexData ds =
      o.contains("decode_share") ? o.at("decode_share") : FlexData();
  if (ds.is_array()) {
    auto arr = ds.as_array();
    if (arr.size() == 2) {
      a = arr[0].as_real(a);
      b = arr[1].as_real(b);
    }
  }
  const int N = _h3_vae->decode_units(LT, lh, lw);
  sp.units = N;
  sp.rank = rank;
  sp.u0 = std::clamp((int)std::lround(std::clamp(a, 0.0, 1.0) * N), 0, N);
  sp.u1 = std::clamp((int)std::lround(std::clamp(b, 0.0, 1.0) * N), sp.u0,
                     N);
  const std::string tname =
      o.contains("transport") ? std::string(o.at("transport").as_string(""))
                              : std::string();
  genai::TpTransport* tr = genai::tp_transports_available()
                               ? genai::find_tp_transport(tname)
                               : nullptr;
  if (tr == nullptr) {
    return whole(fmt("no transport named '{}'", tname)());
  }
  // A DECODE's channel, said in the share: a launch of several clips
  // decodes one while generate-video denoises the next, so this process
  // may hold the DiT's channel beside this one (TpTransport::open).
  genai::TpShare share;
  share.rank = rank;
  share.ranks = ranks;
  share.extra = FlexData::make_object();
  share.extra.as_object().insert_or_assign(
      genai::tp_extra::kChannel,
      FlexData::make_string(std::string(genai::tp_extra::kChannelDecode)));
  const FlexData params = o.contains("params") ? o.at("params") : FlexData();
  std::string terr;
  try {
    sp.ch = tr->open(params, share, &terr);
  } catch (const std::exception& e) {
    sp.ch.reset();
    terr = std::string("it threw: ") + e.what();
  } catch (...) {
    sp.ch.reset();
    terr = "it threw";
  }
  if (!sp.ch) {
    // Rank 0 makes the clip whole; another rank's part is the clip's
    // only through a channel, so it has nothing to give.
    return whole(fmt("transport '{}': {}", tname, terr)());
  }
  try {
    sp.ch->set_stop([&ctx]() { return ctx.stop_requested(); });
  } catch (...) {
  }
  _h3_vae->set_unit_range(sp.u0, sp.u1);
  session()->info(fmt("VaeDecodeStage('{}'): rank {} of {}: units [{}, "
                      "{}) of {} (a tile of a chunk each), the rest "
                      "through '{}'", this->id(), rank,
                      ranks, sp.u0, sp.u1, N, tname));
  return sp;
}

void
VaeDecodeStage::decode_split_release_(DecodeSplit& sp)
{
  if (!sp.ch) { return; }
  try {
    sp.ch->set_stop(nullptr);
  } catch (...) {
  }
  // The buffers it was handed go with it: forgotten, then freed, there.
  if (_tp_teardown.joinable()) { _tp_teardown.join(); }
  _tp_teardown = std::thread(
      [ch = std::move(sp.ch), hs = std::move(sp.hs), hr = std::move(sp.hr),
       s = std::move(sp.sbuf), r = std::move(sp.rbuf), hb = sp.hbytes,
       piece = sp.piece]() mutable {
        try {
          if (hs) { ch->forget(hs.get(), hb); }
          if (hr) { ch->forget(hr.get(), hb); }
          if (s) { ch->forget(s.get(), piece); }
          if (r) { ch->forget(r.get(), piece); }
        } catch (...) {
        }
        ch.reset();
      });
}

bool
VaeDecodeStage::decode_split_join_(DecodeSplit& sp,
                                   metal_compute::SharedBuffer& rgb, int F,
                                   int H, int W, int LT, std::string* err)
{
  namespace ds = vae_decode_split;
  const auto t0 = std::chrono::steady_clock::now();
  const std::size_t plane = (std::size_t)H * W;
  const int pt = std::max(1, _h3_vae->config().patch);
  const int lh = H / pt, lw = W / pt;
  // EXCHANGE 0, THE HEADERS: what each rank decoded and which units it
  // took. Both parts are the whole clip's buffer, so two ranks that would
  // not add to one clip cross the same bytes -- this is what refuses
  // them. Its own pair of buffers: a transport may register a buffer at
  // the size it is first handed.
  ds::Header mine_h;
  mine_h.rank = sp.rank;
  mine_h.ranks = 2;
  mine_h.units = sp.units;
  mine_h.u0 = sp.u0;
  mine_h.u1 = sp.u1;
  mine_h.frames = F;
  mine_h.h = H;
  mine_h.w = W;
  mine_h.lt = LT;
  sp.hbytes = sizeof(ds::Header);
  sp.hs.reset(new std::uint8_t[sp.hbytes]);
  sp.hr.reset(new std::uint8_t[sp.hbytes]);
  std::memcpy(sp.hs.get(), &mine_h, sp.hbytes);
  bool ok = true;
  try {
    ok = sp.ch->exchange(sp.hs.get(), sp.hr.get(), sp.hbytes,
                         genai::TpDType::kF32, 0, err);
  } catch (...) {
    ok = false;
    if (err != nullptr) { *err = "the channel threw"; }
  }
  ds::Header peer_h;
  if (ok) {
    std::memcpy(&peer_h, sp.hr.get(), sp.hbytes);
    std::string why;
    if (!ds::agree(mine_h, peer_h, &why)) {
      ok = false;
      if (err != nullptr) {
        *err = "the ranks did not decode one clip alike: " + why;
      }
    }
  }
  // WHAT CROSSES: rank 1's frames alone, rank 0 the one that adds -- the
  // rest of either buffer is zero or rank 0's own. A piece at a time
  // through two staging buffers: a transport may register what it is
  // handed with a device (RDMA), and a device holds only so much.
  std::size_t crossed = 0;
  double merge_ms = 0;
  if (ok) {
    const ds::Header& h0 = mine_h.rank == 0 ? mine_h : peer_h;
    const ds::Header& h1 = mine_h.rank == 0 ? peer_h : mine_h;
    const auto theirs = _h3_vae->unit_frames(LT, lh, lw, h1.u0, h1.u1);
    const auto own0 = _h3_vae->unit_frames(LT, lh, lw, h0.u0, h0.u1);
    constexpr int C = 3;
    crossed = (std::size_t)C *
              (std::size_t)std::max(0, theirs.second - theirs.first) *
              plane * 2;
    if (crossed > 0) {
      constexpr std::size_t kPiece = std::size_t(32) << 20;   // bytes
      sp.piece = std::min(crossed, kPiece);
      sp.sbuf.reset(new std::uint8_t[sp.piece]);
      sp.rbuf.reset(new std::uint8_t[sp.piece]);
      ok = ds::cross(*sp.ch, sp.rank,
                     static_cast<std::uint16_t*>(rgb.contents()), C, F,
                     plane, theirs, own0, sp.sbuf.get(), sp.rbuf.get(),
                     sp.piece, 1, err, &merge_ms);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  decode_split_release_(sp);
  session()->log_debug(fmt("VaeDecodeStage('{}'): split decode: {} MB "
                           "crossed in {:.1f} ms ({:.1f} of it taking "
                           "the part in)", this->id(), crossed >> 20,
                           std::chrono::duration<double, std::milli>(t1 - t0)
                               .count(),
                           merge_ms));
  return ok;
}

namespace vae_decode_split {

// Twelve words, as the docs say: a peer reads the same layout.
static_assert(sizeof(Header) == 48);

bool
agree(const Header& a, const Header& b, std::string* why)
{
  auto no = [&](std::string m) {
    if (why != nullptr) { *why = std::move(m); }
    return false;
  };
  if (a.magic != Header::kMagic || b.magic != Header::kMagic ||
      a.version != b.version) {
    return no("not a split decode's header");
  }
  if (a.ranks != 2 || b.ranks != 2 || a.rank == b.rank ||
      a.rank < 0 || a.rank > 1 || b.rank < 0 || b.rank > 1) {
    return no(fmt("ranks {} and {} of {} / {}", a.rank, b.rank, a.ranks,
                  b.ranks)());
  }
  if (a.frames != b.frames || a.h != b.h || a.w != b.w || a.lt != b.lt) {
    return no(fmt("{} x {} x {} frames from {} latents against {} x {} x "
                  "{} from {}", a.w, a.h, a.frames, a.lt, b.w, b.h,
                  b.frames, b.lt)());
  }
  if (a.units != b.units) {
    return no(fmt("{} units against {} (another tiling)", a.units,
                  b.units)());
  }
  const Header& lo = a.u0 <= b.u0 ? a : b;
  const Header& hi = a.u0 <= b.u0 ? b : a;
  if (lo.u0 != 0 || lo.u1 != hi.u0 || hi.u1 != a.units ||
      lo.u0 > lo.u1 || hi.u0 > hi.u1) {
    return no(fmt("shares [{}, {}) and [{}, {}) do not tile {} units",
                  a.u0, a.u1, b.u0, b.u1, a.units)());
  }
  return true;
}

bool
cross(genai::TpChannel& ch, int rank, std::uint16_t* clip, int C, int F,
      std::size_t plane, std::pair<int, int> theirs,
      std::pair<int, int> mine, std::uint8_t* sbuf, std::uint8_t* rbuf,
      std::size_t piece, std::uint64_t seq0, std::string* err,
      double* merge_ms)
{
  const int nf = theirs.second - theirs.first;
  if (nf <= 0 || C <= 0 || plane == 0) { return true; }
  // The frames that cross, channel by channel: one run each, laid end to
  // end as the stream the pieces cut.
  const std::size_t run = (std::size_t)nf * plane;
  const std::size_t total = (std::size_t)C * run;
  const std::size_t per = std::max<std::size_t>(1, piece / 2);
  // Calls fn(clip element, piece offset, count) for each stretch of the
  // stream's [v, v + n) lying in one run.
  auto walk = [&](std::size_t v, std::size_t n, auto&& fn) {
    for (std::size_t k = 0; k < n;) {
      const std::size_t at = v + k;
      const std::size_t c = at / run, o = at % run;
      const std::size_t e =
          ((std::size_t)c * F + (std::size_t)theirs.first) * plane + o;
      const std::size_t len = std::min(run - o, n - k);
      fn(e, k, len);
      k += len;
    }
  };
  auto* sb = reinterpret_cast<std::uint16_t*>(sbuf);
  const auto* rb = reinterpret_cast<const std::uint16_t*>(rbuf);
  std::uint64_t seq = seq0;
  for (std::size_t v = 0; v < total; v += per, ++seq) {
    const std::size_t n = std::min(per, total - v);
    walk(v, n, [&](std::size_t e, std::size_t k, std::size_t len) {
      std::memcpy(sb + k, clip + e, len * 2);
    });
    bool ok = false;
    try {
      ok = ch.exchange(sbuf, rbuf, n * 2, genai::TpDType::kBF16, seq, err);
    } catch (...) {
      ok = false;
      if (err != nullptr) { *err = "the channel threw"; }
    }
    if (!ok) { return false; }
    if (rank != 0) { continue; }
    const auto m0 = std::chrono::steady_clock::now();
    walk(v, n, [&](std::size_t e0, std::size_t k0, std::size_t len) {
      // 1 MB runs on every core, each split at its frames' planes: added
      // where rank 0 wrote this frame too, copied where it did not.
      constexpr std::size_t kRun = std::size_t(1) << 19;   // elements
      const std::size_t runs = (len + kRun - 1) / kRun;
      dispatch_apply(runs,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     ^(std::size_t j) {
        std::size_t e = e0 + j * kRun;
        const std::size_t end = std::min(e0 + len, e + kRun);
        while (e < end) {
          const std::size_t pl = e / plane;
          const std::size_t stop = std::min(end, (pl + 1) * plane);
          const int f = (int)(pl % (std::size_t)F);
          std::uint16_t* pd = clip + e;
          const std::uint16_t* ps = rb + k0 + (e - e0);
          if (f >= mine.first && f < mine.second) {
            for (std::size_t q = 0; q < stop - e; ++q) {
              std::uint32_t ua = (std::uint32_t)pd[q] << 16;
              std::uint32_t ub = (std::uint32_t)ps[q] << 16;
              float fa, fb;
              std::memcpy(&fa, &ua, 4);
              std::memcpy(&fb, &ub, 4);
              const float r = fa + fb;
              std::uint32_t u;
              std::memcpy(&u, &r, 4);
              pd[q] = (u & 0x7fffffffu) > 0x7f800000u
                          ? (std::uint16_t)0x7fc0
                          : (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u))
                                            >> 16);
            }
          } else {
            std::memcpy(pd, ps, (stop - e) * 2);
          }
          e = stop;
        }
      });
    });
    if (merge_ms != nullptr) {
      *merge_ms += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - m0)
                       .count();
    }
  }
  return true;
}

}  // namespace vae_decode_split

#endif

void
VaeDecodeStage::resize_back_said_(const TensorBeatPayload& lat,
                                  std::unique_ptr<TensorBeatPayload>& out)
{
  if (out == nullptr || out->shape.size() != 3) { return; }
  const int dw = (int)out->shape[2], dh = (int)out->shape[1];
  std::string why;
  if (resize_back_(lat, out, &why)) {
    session()->info(fmt(
        "VaeDecodeStage('{}'): generated at {}x{}, resized to the {}x{} "
        "asked for", this->id(), dw, dh, out->shape[2], out->shape[1]));
  } else if (!why.empty()) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): {}; the picture is emitted at {}x{}",
        this->id(), why, dw, dh));
  }
}

Job
VaeDecodeStage::process(RuntimeContext& ctx)
{
  // Latch the shared model (iport1) once -- a model-select source overrides the
  // hf_dir config -- then lazily load the VAE before the first decode.
  if (!_model_latched && ctx.num_iports() > kModelPort &&
      ctx.iport_connected(kModelPort)) {
    auto mb = co_await ctx.read(kModelPort);
    _model_latched = true;
    if (const auto* mfd =
            mb ? dynamic_cast<const FlexDataPayload*>(mb.get()) : nullptr) {
      // Record WHICH model, but do not load it yet. The model-select beat
      // arrives at startup, and loading here would hold the VAE resident
      // through everything upstream of the first latent -- which for a
      // video graph is the entire denoise. That is not a rounding error:
      // MiniMax-H3's video VAE is 10.4 GB, and holding it through a 33B
      // denoise on a 16 GB box left the DiT with ZERO Metal working-set
      // headroom and its forward was refused. Nothing needs a VAE before
      // there is a latent to decode, so the load waits for one.
      apply_model_select_beat(mfd->data, _hf_dir);
    }
  }
  // A DWD head the plan already names (pi-H3), KEPT WARM by the clip
  // before -- held as the plan was made -- taken back NOW, its ~1 GB
  // booked from then (declare_resources), rather than after the last step, where
  // its read and build were the whole gap between the denoise and the
  // decode (~0.4 s of a 5-second clip on an M5). Taken back only: a COLD
  // load here ran beside the conditioner's and the DiT's kernel tuning,
  // which then timed its candidates on a busier GPU and chose other
  // routes from one process to the next -- the clip no longer the same
  // for its seed (its routes untuned, it was). A head not kept warm
  // loads at the first beat, as before. Once a run.
  // The plan's latched answer (declare_resources): generate-video's
  // config is not read here -- its driver rewrites it as it starts. The
  // warm hold alone would already spare the load (taken back at the first
  // beat is a pointer moved); taken back HERE it is also safe from the
  // hold's time running out, or a later launch's sweep, during the
  // denoise -- do not move it to the first beat.
  if (_dwd_plan_warm) {
    _dwd_plan_warm = false;
    (void)ensure_h3_dwd_(_dwd_plan_head, /*warm_only=*/true);
  }
  auto in = co_await ctx.read(0);
  if (in) { ++_latents_read; }
  if (!in) {                                    // upstream EOS -> close oport
    // Frames held for a cross-fade that never came go out as they are.
    for (const HeldFrame& h : _held) {
      if (auto b = held_beat_(h)) {
        ++_images_emitted;
        co_await ctx.write(0, std::move(b));
      }
    }
    _held.clear();
    note_run_released_();
    ctx.signal_done();
    co_return;
  }
  // A latent its model's TINY decoder decodes needs no VAE weights: read
  // its ask before anything loads, so they wait for a latent that does.
  _want_tiny = false;
  _want_dwd = false;
  if (const auto* lt = dynamic_cast<const TensorBeatPayload*>(in.get());
      lt != nullptr && lt->sideband.is_object()) {
    FlexData sb = lt->sideband;          // as_object() is a view: keep it
    auto o = sb.as_object();
    _want_tiny = o.contains(sideband::kDecoder) &&
                 o.at(sideband::kDecoder).as_string() == "tiny";
    _want_dwd = o.contains(sideband::kDwdHead) &&
                !o.at(sideband::kDwdHead).as_string("").empty();
  }
  // NOW there is work for it. First latent => first load (the model-select
  // branch above deliberately only recorded the directory); a later one =>
  // reload if a previous beat dropped the VAE to leave the denoise room.
  ensure_loaded_();
  // A latent after DWD beats loads the VAE they deferred.
  if (_h3_deferred && !_want_dwd) {
    _h3_deferred = false;
    _load_attempted = false;
    ensure_loaded_();
  }
  if (_unloaded && !_want_dwd) { reload_vae_(); }
  const auto* tbp = dynamic_cast<const TensorBeatPayload*>(in.get());
  // A video latent carries a time axis, so the wan family arrives 4-D
  // ([z, T, H/8, W/8]) where every image VAE here is 3-D. A DWD beat is
  // a DiT's features, bf16 [rows, hidden].
  const bool dwd_beat = _want_dwd && tbp != nullptr &&
                        tbp->dtype == TensorBeat::DType::Bf16 &&
                        tbp->shape.size() == 2;
  if (!dwd_beat &&
      (tbp == nullptr || tbp->dtype != TensorBeat::DType::F32 ||
       (tbp->shape.size() != 3 && tbp->shape.size() != 4))) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): expected an f32 [z,H/8,W/8] latent TensorBeat "
        "(or [z,T,H/8,W/8] for a video VAE), got {}; skipping", this->id(),
        in->describe()));
    co_return;
  }
  // AN IMAGE LATENT'S COLOUR REFERENCE (VOSR's colour fix): one picture
  // per latent that announces it, read NOW, before any branch below can
  // skip the beat -- the pictures arrive in lockstep with the latents,
  // so one left unread pairs with the next latent. A clip reads its own
  // in its branch.
  ImageColorRef icr;
  if (tbp->shape.size() == 3 && tbp->sideband.is_object()) {
    FlexData sb = tbp->sideband;          // as_object() is a view: keep it
    auto o = sb.as_object();
    icr.announced = o.contains(sideband::kColorRefFrames) &&
                    o.at(sideband::kColorRefFrames).as_int(0) > 0;
    if (icr.announced) {
      icr.method = o.contains(sideband::kColorRefMethod)
          ? o.at(sideband::kColorRefMethod).as_string("") : "";
      if (o.contains(sideband::kColorRefSigma)) {
        icr.sigma = o.at(sideband::kColorRefSigma).as_real(5.0);
      }
      icr.wired = ctx.num_iports() > kColorRefPort &&
                  ctx.iport_connected(kColorRefPort);
      if (icr.wired) {
        icr.pic = co_await ctx.read(kColorRefPort);
      } else if (icr.method != "none" && !_ref_port_noted) {
        _ref_port_noted = true;
        session()->info(fmt(
            "VaeDecodeStage('{}'): the latent asks for its model's colour "
            "fix ({}), which needs the picture it restored on the "
            "color_reference input (iport {}); nothing is wired there, so "
            "the decode goes out uncorrected", this->id(),
            icr.method.empty() ? "wavelet" : icr.method, kColorRefPort));
      }
    }
  }
  // ---- Content-policy refusal ------------------------------------------
  // A prompt a family's content screen refused never reaches a DiT, so
  // there is no latent to decode -- the upstream beat is a marker carrying
  // only the intended image size. Paint the reference's refusal image (a
  // plain white frame: no text, no category, nothing that would tell a
  // prober WHICH rule they hit) and emit it in the generated image's place.
  // No VAE needed, so this runs even when the VAE never loaded.
  //
  // A BATCH PICTURE STOPPED before it finished (generate-image's
  // `stop_images`) is the same kind of marker, painted ALL ZERO: the
  // batch keeps its count and order, and a stopped picture reads as
  // nothing rather than as a refusal.
  if (tbp->sideband.is_object()) {
    FlexData sb = tbp->sideband;          // as_object() is a view: keep it
    auto o = sb.as_object();
    const bool refused = o.contains(sideband::kContentBlocked) &&
                         o.at(sideband::kContentBlocked).as_bool(false);
    const bool stopped = o.contains(sideband::kBatchStopped) &&
                         o.at(sideband::kBatchStopped).as_bool(false);
    if (refused || stopped) {
      const int H = o.contains(sideband::kRefusalHeight)
                        ? (int)o.at(sideband::kRefusalHeight).as_int(0) : 0;
      const int W = o.contains(sideband::kRefusalWidth)
                        ? (int)o.at(sideband::kRefusalWidth).as_int(0) : 0;
      if (H <= 0 || W <= 0) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): {} beat carries no image size; "
            "dropping", this->id(), refused ? "refusal" : "stopped-picture"));
        co_return;
      }
      auto out = std::make_unique<TensorBeatPayload>();
      out->dtype = _out_dtype;
      out->shape = {3, H, W};
      const std::size_t n = (std::size_t)3 * H * W;
      out->resize_contiguous(n);
      const float v = refused ? 1.0f : 0.0f;
      for (std::size_t i = 0; i < n; ++i) { put_unit_(*out, i, v); }
      ++_images_emitted;
      if (refused) {
        session()->info(fmt(
            "VaeDecodeStage('{}'): content-policy refusal -> blank {}x{} "
            "image", this->id(), W, H));
      } else {
        session()->info(fmt(
            "VaeDecodeStage('{}'): a stopped batch picture -> all-zero {}x{} "
            "image", this->id(), W, H));
        // Its place in the batch, for whatever saves or shows it.
        if (!out->sideband.is_object()) {
          out->sideband = FlexData::make_object();
        }
        auto so = out->sideband.as_object();
        for (std::string_view k : {sideband::kBatchId, sideband::kBatchIndex,
                                   sideband::kBatchSize,
                                   sideband::kBatchStopped}) {
          if (o.contains(k)) { so.insert_or_assign(k, o.at(k)); }
        }
      }
      forward_model_name_(*tbp, *out);
      if (_unload_idle) { unload_vae_(); }
      co_await ctx.write(0, std::move(out));
      co_return;
    }
  }

  auto* mc = session()->services()->metal_compute();

  // ---- 2D AutoencoderKL (FLUX.2 / the plain FLUX.1 VAE): input
  // [dit_channels, H/px, W/px] with px = 8*patch; decode directly (the
  // patch + whitening is internal), no per-channel un-whiten. ----
  if (_family == "flux2") {
    if (!_flux2_vae) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): FLUX.2 VAE not loaded; skipping", this->id()));
      co_return;
    }
    const int Cdit = (int)tbp->shape[0];
    const int h16 = (int)tbp->shape[1];
    const int w16 = (int)tbp->shape[2];
    if (Cdit != _flux2_vae->config().dit_channels() || h16 <= 0 || w16 <= 0) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): latent [{}, {}, {}] does not match "
          "dit_channels {}; skipping", this->id(), Cdit, h16, w16,
          _flux2_vae->config().dit_channels()));
      co_return;
    }
    // Pixels per latent cell: the conv trunk is 8x, times the VAE's patch
    // factor (2 on AutoencoderKLFlux2, 1 on the plain AutoencoderKL).
    const int px = 8 * _flux2_vae->config().patch;
    // Publish the arena from the geometry actually in hand. The image
    // branches need this as much as the video ones: an EDIT graph takes
    // its size from the reference image, so generate-image had no
    // config geometry to declare from -- and Qwen-Image-Edit has no
    // free_*_dit_for_decode_ at all, so nothing upstream states it
    // either. Same estimator the plan used, at the real pixel size.
    // An edit made on its reference's grid goes back to the size that
    // picture came in at (Ideogram 4.6): the resize books its own bytes.
    publish_image_arena_(
        w16 * px, h16 * px,
        resize_back_bytes_(*tbp, 3, h16 * px, w16 * px,
                           TensorBeat::byte_size_of(_out_dtype)));
    const std::size_t nz = (std::size_t)Cdit * h16 * w16;
    metal_compute::SharedBuffer z = mc->make_shared_buffer(nz * 2);
    { auto* d = static_cast<_Float16*>(z.contents());
      const float* s = tbp->as_f32();
      for (std::size_t i = 0; i < nz; ++i) { d[i] = (_Float16)s[i]; } }
    std::string derr;
    metal_compute::SharedBuffer rgb;
    {   // LLM-lane perf event: one VAE decode per image (value = pixel count).
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin,
                         (std::uint64_t)(h16 * px) * (w16 * px));
      rgb = _flux2_vae->decode(z, h16, w16, &derr);
    }
    if (rgb.empty()) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): AutoencoderKL decode failed ({}); skipping",
          this->id(), derr.empty() ? "unknown error" : derr));
      co_return;
    }
    const int H = h16 * px, W = w16 * px;
    const std::size_t n = (std::size_t)3 * H * W;
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = _out_dtype;
    out->shape = {3, H, W};
    out->resize_contiguous(n);
    const auto* rp = static_cast<const _Float16*>(rgb.contents());
    note_image_color_fix_(put_decode_(*out, rp, 3, H, W, icr), icr.method,
                          icr.sigma);
    ++_images_emitted;
    session()->log_debug(fmt(
        "VaeDecodeStage('{}'): AutoencoderKL decoded + emitted image #{} "
        "[3, {}, {}]",
        this->id(), _images_emitted, H, W));
    if (crop_to_box_(*tbp, out)) {
      session()->info(fmt(
          "VaeDecodeStage('{}'): cut the {}x{} canvas back to the "
          "reference's {}x{}", this->id(), W, H, out->shape[2],
          out->shape[1]));
    }
    resize_back_said_(*tbp, out);
    forward_model_name_(*tbp, *out);
    if (_unload_idle) { unload_vae_(); }
    co_await ctx.write(0, std::move(out));
    co_return;
  }

  // ---- Wan video VAE: input [z_dim, T, h8, w8]; decode to
  // ---- MiniMax-H3: a ViT decoder over a 16x-compressed latent --------
  if (_family == "minimax-h3") {
    // DWD: a DiT's features, decoded by the pixel head of the adapter the
    // beat names (pi-H3), loaded at the first beat that names it.
    int dwd_T = 0, dwd_h2 = 0, dwd_w2 = 0;
    std::int64_t dwd_row0 = 0;
    if (dwd_beat) {
      FlexData sb = tbp->sideband;        // as_object() is a view: keep it
      auto o = sb.as_object();
      const std::string file(o.at(sideband::kDwdHead).as_string(""));
      if (o.contains(sideband::kDwdGrid) &&
          o.at(sideband::kDwdGrid).is_array()) {
        FlexData g = o.at(sideband::kDwdGrid);
        auto ga = g.as_array();
        if (ga.size() == 3) {
          dwd_T = (int)ga[0].as_int(0);
          dwd_h2 = (int)ga[1].as_int(0);
          dwd_w2 = (int)ga[2].as_int(0);
        }
      }
      if (o.contains(sideband::kDwdRow0)) {
        dwd_row0 = o.at(sideband::kDwdRow0).as_int(0);
      }
      if (!ensure_h3_dwd_(file)) { co_return; }
      const std::int64_t need_rows =
          dwd_row0 + (std::int64_t)dwd_T * dwd_h2 * dwd_w2;
      if (dwd_T <= 0 || dwd_h2 <= 0 || dwd_w2 <= 0 || dwd_row0 < 0 ||
          tbp->shape[1] != _h3_dwd->config().feature_dim ||
          tbp->shape[0] < need_rows) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): DWD features [{}, {}] do not hold a [{}, "
            "{}, {}] grid of {}-wide tokens from row {}; skipping",
            this->id(), tbp->shape[0], tbp->shape[1], dwd_T, dwd_h2, dwd_w2,
            _h3_dwd->config().feature_dim, dwd_row0));
        co_return;
      }
    }
    // The decoder this beat runs: the DWD head, the fast decoder, or (null
    // here) the released VAE.
    genai::MetalMiniMaxH3FastVae* const fastd =
        dwd_beat ? _h3_dwd.get() : _h3_fast.get();
    if (!_h3_vae && !fastd) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): MiniMax-H3 VAE not loaded; skipping",
          this->id()));
      co_return;
    }
    if (!dwd_beat && tbp->shape.size() != 4) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): the MiniMax-H3 VAE decodes a VIDEO latent "
          "[z, T, H/16, W/16]; got a {}-D tensor. Skipping", this->id(),
          tbp->shape.size()));
      co_return;
    }
    // The geometry from whichever decoder is loaded: the fast one takes
    // the released VAE's.
    const int vz = fastd ? fastd->config().z_channels
                            : _h3_vae->config().z_channels;
    const int vp = fastd ? fastd->config().patch
                            : _h3_vae->config().patch;
    const int vpt = fastd ? fastd->config().patch_t
                             : _h3_vae->config().patch_t;
    const int Cz = dwd_beat ? vz : (int)tbp->shape[0];
    const int LT = dwd_beat ? dwd_T : (int)tbp->shape[1];
    const int lh = dwd_beat ? 2 * dwd_h2 : (int)tbp->shape[2];
    const int lw = dwd_beat ? 2 * dwd_w2 : (int)tbp->shape[3];
    if (Cz != vz || LT <= 0 || lh <= 0 || lw <= 0) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): latent [{}, {}, {}, {}] does not match "
          "z_channels {}; skipping", this->id(), Cz, LT, lh, lw,
          vz));
      co_return;
    }

    // ONE latent frame is a PICTURE, and it is the one length the
    // chunked video decoder cannot read: `token_drop` spends the first
    // chunk priming the temporal window, so `decode_video` needs 7
    // latent frames and refuses 1 -- while the encoder turns a still
    // into exactly 1. A checkpoint whose decoder was fine-tuned for it
    // (it declares that itself) reads the token alone; the stock decoder
    // reads it as a chunk of copies, as the reference's ComfyUI VAE does
    // (`decode_image`).
    const bool one_frame = (LT == 1);
    // MiniMax-H3-Image's 2D decoder (rope over (h, w)), read NOW: a
    // tight box unloads the VAE right after the decode (`_unload_idle`),
    // and asked after that, a picture of it skipped the release's 8-bit
    // truncation and its resize back to the size asked -- an edit made
    // with its encoder in the graph came back at the canvas, 2048^2 for
    // 1024^2.
    const bool h3_image_2d = _h3_vae && _h3_vae->config().rope_axes == 2;
    if (one_frame && fastd) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): this is a single-frame latent (a picture), "
          "and the fast decoder decodes clips; unset fast_decoder for it. "
          "Skipping", this->id()));
      co_return;
    }
    if (one_frame && !_h3_vae->can_decode_image()) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): this is a single-frame latent and the "
          "loaded MiniMax-H3 decoder decodes neither a still nor a clip; "
          "skipping", this->id()));
      co_return;
    }

    double fps = _fps;
    if (tbp->sideband.is_object()) {
      FlexData sb = tbp->sideband;        // as_object() is a view: keep it
      auto o = sb.as_object();
      if (o.contains(sideband::kFps) &&
          o.at(sideband::kFps).as_real(0.0) > 0.0) {
        fps = o.at(sideband::kFps).as_real(fps);
      }
    }

    // Un-whiten on the way in. The DiT generates in NORMALIZED latent
    // space, so decoding the beat as-is would feed the VAE a latent with
    // the wrong scale AND the wrong per-channel offset -- which decodes
    // to a plausible but washed-out clip rather than to obvious noise.
    const std::size_t nz = (std::size_t)Cz * LT * lh * lw;
    const std::size_t vox = (std::size_t)LT * lh * lw;
    // The fast decoder takes the whitened f32 latent as it is: it folds
    // the un-whitening into its embedding.
    metal_compute::SharedBuffer z;
    if (!fastd) {
      z = mc->make_shared_buffer(nz * 2);
      if (z.empty()) { co_return; }
      const auto& vc = _h3_vae->config();
      auto* d = static_cast<std::uint16_t*>(z.contents());
      const float* s2 = tbp->as_f32();
      const bool whiten = (int)vc.latents_mean.size() == Cz &&
                          (int)vc.latents_std.size() == Cz;
      for (int c = 0; c < Cz; ++c) {
        const float mu = whiten ? vc.latents_mean[(std::size_t)c] : 0.0f;
        const float sd = whiten ? vc.latents_std[(std::size_t)c] : 1.0f;
        for (std::size_t i = 0; i < vox; ++i) {
          const std::size_t k = (std::size_t)c * vox + i;
          const float v = s2[k] * sd + mu;
          std::uint32_t u;
          std::memcpy(&u, &v, 4);
          d[k] = (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
      }
    }

    // Preflight the decode's OUTPUT before allocating it, and park to
    // make room if it does not fit. A video decode's output is not the
    // few MB an image decode's is: [3, frames, H, W] at bf16 is 175 MB
    // for a 2.3 s 960x544 clip and grows linearly with length and area,
    // and this stage then buffers the whole clip again as planar U8
    // because ctx.write is a coroutine and the VAE's frame sink is a
    // plain callback.
    //
    // SCOPE, stated rather than implied: this counts the two buffers
    // whose size is known EXACTLY here. It does NOT include the VAE's
    // per-chunk internal working set, which is real and unmeasured on
    // this path -- the FLUX.2 decode OOM was exactly a peak estimate
    // that missed the internal term, so this is deliberately called a
    // floor and not a peak. Measure decode_video's high-water mark and
    // fold it in before treating a pass here as a guarantee.
    {
      // `decoded_frames` answers 0 for a single latent frame -- that is
      // the refusal, not a size -- so the image path states its own 1
      // rather than preflighting an allocation of nothing.
      const std::size_t out_frames =
          one_frame ? 1u
          : fastd ? (std::size_t)fastd->decoded_frames(LT)
                     : (std::size_t)_h3_vae->decoded_frames(LT);
      const std::size_t px = (std::size_t)(lh * vp) *
                             (std::size_t)(lw * vp) * out_frames;
      // The fast decoder's working set grows with the clip -- its f32
      // stream holds every latent cell -- and is exact, its output
      // included.
      // The released decoder's clip (bf16) and the chunk it works in
      // beside it -- its tiles, their stitch, its ViT scratch.
      // A STILL states its picture's decode -- on the stock decoder a
      // chunk of copies, one tile of it at all 20 frames until cut, the
      // stitch, the widest tile's ViT scratch -- not the picture alone,
      // which it had booked: 9 MB at 1024^2, where the decode MEASURED
      // 119 MB (297 before only the kept frame was stitched). A single-
      // frame-only decoder (P-H3-Image's) is always that, and it is the
      // figure generate-video's plan booked for it.
      const bool image_only =
          !fastd && !_h3_vae->config().decodes_video();
      const std::size_t need =
          (fastd ? fastd->scratch_bytes(LT, lh, lw)
           : (image_only || one_frame)
               ? genai::MetalMiniMaxH3VideoVae::still_decode_bytes(
                     _h3_vae->config(), lh, lw)
               : genai::MetalMiniMaxH3VideoVae::decode_video_bytes(
                     _h3_vae->config(), LT, lh, lw))
          + px * 3;                    // the stage's planar-U8 clip
      // PHYSICAL pressure is the gate; the Metal working set is only
      // advisory here, and conflating the two refused work that fits.
      //
      // This check necessarily runs AFTER the VAE has loaded -- the frame
      // count comes from the model -- so `headroom` already has the VAE's
      // own 10.4 GB subtracted from it. Testing fits() there asks "is
      // there room for the output BESIDES everything, including the thing
      // I just legitimately loaded to do this work", and the answer on a
      // 16 GB box is no: it refused a 251 MB decode with 5.1 GB of
      // physically reclaimable RAM sitting free. That is a false negative
      // that blocks a working pipeline.
      //
      // What actually took the machine down was PHYSICAL exhaustion --
      // free 14 MB, file cache drained to 2.7 MB, pageout unable to make
      // progress -- not a soft working-set overrun. recommendedMaxWorking
      // SetSize is advisory on UMA, and the documented GPU OOM (code 8)
      // that fits() exists for was a 12-16 GB single command buffer, three
      // orders off a quarter-gigabyte output. So: refuse on physical, warn
      // on working set, and let a small allocation past the soft limit.
      // Publish it. `need` is a function of the BEAT -- it scales with
      // out_frames -- so it is the one figure the plan could not have
      // held: a config-derived estimate has no frame term and cannot
      // acquire one. Revising here is what makes the ledger describe
      // this clip rather than a guess about clips in general, and it is
      // the same declare-then-revise the streaming DiTs use for weights.
      // (A DWD beat's features are generate-video's payload claim, and
      // the head's weights this stage's own: neither is in the arena.)
      revise_decode_arena_(need);

      auto* mcb = session()->services()->metal_compute();
      auto mb = mcb ? mcb->memory_budget() : metal_compute::MetalCompute::
                                                 MemoryBudget{};
      if (mb.recommended != 0 && !mb.fits_physical(need)) {
        std::size_t parked = 0;
        if (auto* gm = session()->services()->generative_model_manager()) {
          parked = gm->reclaim_at_least(need);
        }
        mb = mcb->memory_budget();
        if (mb.fits_physical(need)) {
          session()->info(fmt(
              "VaeDecodeStage('{}'): parked ~{} MB to fit a {}-frame "
              "{}x{} decode (~{} MB of output)", this->id(), parked >> 20,
              out_frames, lw * vp, lh * vp, need >> 20));
        } else {
          // For the host to act on (common/host-report.h).
          FlexData d = FlexData::make_object();
          auto o = d.as_object();
          auto u = [](std::size_t b) { return FlexData::make_uint(b); };
          o.insert("stage", FlexData::make_string(this->id()));
          o.insert("step", FlexData::make_string("decode"));
          o.insert("frames", u(out_frames));
          o.insert("width", u((std::size_t)(lw * vp)));
          o.insert("height", u((std::size_t)(lh * vp)));
          o.insert("need", u(need));
          FlexData parts = FlexData::make_array();
          for (const auto& [name, b] :
               {std::pair<const char*, std::size_t>{"decoded_frames",
                                                    px * 3 * 2},
                {"frames_u8", px * 3}}) {
            FlexData e = FlexData::make_object();
            e.as_object().insert("name", FlexData::make_string(name));
            e.as_object().insert("bytes", u(b));
            parts.as_array().push_back(std::move(e));
          }
          o.insert("parts", std::move(parts));
          FlexData gates = FlexData::make_array();
          {
            FlexData e = FlexData::make_object();
            auto eo = e.as_object();
            eo.insert("name", FlexData::make_string("reclaimable_ram"));
            eo.insert("need", u(need));
            eo.insert("have", u(mb.available_physical));
            eo.insert("ok", FlexData::make_bool(false));
            gates.as_array().push_back(std::move(e));
          }
          o.insert("gates", std::move(gates));
          o.insert("parked", u(parked));
          host_report(session(), "memory", std::move(d));
          session()->error(fmt(
              "VaeDecodeStage('{}'): not enough memory to decode {} frames "
              "at {}x{} -- the output alone is ~{} MB and only ~{} MB is "
              "reclaimable{}. Refusing rather than thrashing: wired Metal "
              "buffers cannot be paged out, so overcommitting takes the "
              "machine down rather than failing this stage",
              this->id(), out_frames, lw * vp, lh * vp,
              need >> 20, mb.available_physical >> 20,
              parked > 0 ? fmt(" after parking ~{} MB", parked >> 20)()
                         : std::string()));
          co_return;
        }
      } else if (mb.recommended != 0 && !mb.fits(need)) {
        session()->log_debug(fmt(
            "VaeDecodeStage('{}'): {}-frame decode needs ~{} MB with ~{} MB "
            "of Metal working set left but ~{} MB physically reclaimable -- "
            "proceeding; the working-set figure is advisory on UMA",
            this->id(), out_frames, need >> 20, mb.headroom >> 20,
            mb.available_physical >> 20));
      }
    }

    int F = 0;
    std::string derr;
    metal_compute::SharedBuffer rgb;
    DecodeSplit split;
    // Every way out but the join's lets the channel go as the join does
    // -- its stop cleared, its buffers forgotten, off the clip's path: a
    // decode that failed after the channel opened left it with a stop
    // that reads this frame's context.
    struct SplitRelease {
      VaeDecodeStage* st;
      DecodeSplit*    sp;
      ~SplitRelease() { st->decode_split_release_(*sp); }
    } split_release{this, &split};
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin,
                         (std::uint64_t)LT * vpt *
                             (std::uint64_t)(lh * vp) *
                             (std::uint64_t)(lw * vp));
      // A minute of a 2.4B ViT with nothing else to look at. The tile is
      // the only unit the decode passes through often enough to be worth
      // reporting, and it is what the bar counts.
      UiProgress bar = session()->open_progress("vae decode");
      // THE ACHIEVED RATE (perf-flops): what the decoder counted over the
      // decode's wall time.
      const auto dec_t0 = std::chrono::steady_clock::now();
      const std::uint64_t dec_f0 = fastd ? fastd->gpu_flops().flushed()
                                         : _h3_vae->gpu_flops().flushed();
      const std::uint64_t dec_a0 =
          perf_flops::available()
              ? perf_flops::totals(perf_flops::kAne).flops
              : 0;
      if (fastd) {
        if (tp_split_asked_()) {
          session()->warn(fmt("VaeDecodeStage('{}'): tensor_parallel: the "
                              "fast decoder decodes a clip whole -- the "
                              "split is the released decoder's -- so this "
                              "rank emits it too", this->id()));
        }
        // A layer at a time over the whole clip; a stop lands between
        // layers (each commits and waits).
        fastd->set_progress([&bar](int done, int total) {
          bar.update((std::uint64_t)done, (std::uint64_t)total);
        });
        fastd->set_stop([&ctx]() { return ctx.stop_requested(); });
        if (dwd_beat) {
          // Read where they lie: the beat's buffer is the DiT's own.
          const metal_compute::SharedBuffer fb =
              metal_compute::from_tensor_beat(*mc, *tbp);
          rgb = fastd->decode_features(fb, (std::size_t)dwd_row0, dwd_T,
                                       dwd_h2, dwd_w2, &derr);
        } else {
          rgb = fastd->decode(tbp->as_f32(), LT, lh, lw, &derr);
        }
        F = rgb.empty() ? 0 : fastd->decoded_frames(LT);
        fastd->set_progress(nullptr);
        fastd->set_stop(nullptr);
        // Its working set given back (the output is its own buffer): the
        // plan books it in the decode alone, and a model kept for the
        // next clip would hold it through that clip's denoise.
        fastd->release_scratch();
      } else {
        _h3_vae->set_tile_progress([&bar](int done, int total) {
          bar.update((std::uint64_t)(done < 0 ? 0 : done),
                     (std::uint64_t)(total < 0 ? 0 : total));
        });
        // The two agree on memory: `decode_video` emits channel-first
        // [3, F, H, W] and `decode_image` [3, H, W], which at F == 1 is
        // the same buffer. So only the call differs and every line below
        // -- the u8 quantize, the per-frame beats, the diagnostics -- is
        // the video path's, unchanged.
        if (one_frame) {
          if (tp_split_asked_()) {
            session()->warn(fmt("VaeDecodeStage('{}'): tensor_parallel: a "
                                "still decodes whole, so this rank emits "
                                "it too", this->id()));
          }
          rgb = _h3_vae->decode_image(z, lh, lw, &derr);
          F = rgb.empty() ? 0 : 1;
        } else {
          split = decode_split_open_(LT, lh, lw, ctx);
          rgb = _h3_vae->decode_video(z, LT, lh, lw, &F, &derr);
        }
        // Cleared before the bar it captures leaves scope -- the VAE
        // outlives this call and would otherwise hold a dangling reference
        // into the next decode.
        _h3_vae->set_tile_progress(nullptr);
      }
      bar.finish();
      if (!rgb.empty() && F > 0) {
        const double s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - dec_t0).count();
        const double tf =
            (double)((fastd ? fastd->gpu_flops().flushed()
                            : _h3_vae->gpu_flops().flushed()) -
                     dec_f0) * 1e-12;
        const double ane =
            perf_flops::available()
                ? (double)(perf_flops::totals(perf_flops::kAne).flops -
                           dec_a0) * 1e-12
                : 0.0;
        session()->info(fmt(
            "VaeDecodeStage('{}'): {} decoded {} frame(s) of {}x{} in "
            "{:.1f} s: {:.2f} TFLOP counted, {:.1f} TFLOP/s{}", this->id(),
            dwd_beat ? "the DWD pixel head"
                     : fastd ? "the fast decoder" : "the video VAE",
            F, lw * vp, lh * vp, s, tf, s > 0.0 ? tf / s : 0.0,
            ane > 0.0 ? fmt(" (+ {:.2f} TFLOP on the ANE)", ane)()
                      : std::string()));
      }
      // Set the module booking to what is HELD after this decode: the
      // module's bytes when the tier armed, 0 when it declined. Both ways,
      // every clip, so the ledger follows a reload that arms after one that
      // did not.
      const bool tried = fastd ? fastd->ane_attempted()
                                  : _h3_vae->ane_attempted();
      const bool armed = fastd ? fastd->ane_armed()
                                  : _h3_vae->ane_armed();
      if (tried) {
        if (!armed) { _ane_bytes = 0; }
        if (auto* mgr = session()->services()->generative_model_manager()) {
          mgr->revise_scratch("coreml:" + ane_claim_label_(), _ane_bytes);
        }
      }
    }
    if (rgb.empty() || F <= 0) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): MiniMax-H3 video decode failed ({}); "
          "skipping", this->id(), derr.empty() ? "unknown error" : derr));
      co_return;
    }
    if (split.ch) {
      // A SHARE: the others' parts added in; the clip whole on rank 0.
      std::string serr;
      if (!decode_split_join_(split, rgb, F, lh * vp, lw * vp, LT, &serr)) {
        session()->error(fmt("VaeDecodeStage('{}'): the split decode: {}",
                             this->id(), serr));
        co_return;
      }
      if (split.rank != 0) {
        session()->info(fmt(
            "VaeDecodeStage('{}'): rank {}'s share of the decode (units "
            "[{}, {}) of {}) handed over; rank 0 emits the clip",
            this->id(), split.rank, split.u0, split.u1, split.units));
        // Let go as rank 0 lets go after its beats: this rank emits none,
        // and on a tight box the decoder must not ride into the next
        // clip's denoise.
        if (_unload_idle) { unload_vae_(); }
        co_return;
      }
    }
    const int H = lh * vp, W = lw * vp;
    const auto* rp = static_cast<const std::uint16_t*>(rgb.contents());
    const std::size_t plane = (std::size_t)H * W;
    // Diagnostic: the decoder's own pixels, before the u8 quantize and
    // before anything downstream can reshape them. The unit tests cover
    // decode_video() on an ENCODER latent; the un-whiten that runs ahead
    // of it here is covered by nothing, so this is the only way to see
    // which side of the stage a bad frame came from.
    if (const char* rd = std::getenv("VPIPE_H3_RGB_DUMP")) {
      std::ofstream f(rd, std::ios::binary);
      for (std::size_t i = 0; i < (std::size_t)3 * F * plane; ++i) {
        const std::uint32_t u = (std::uint32_t)rp[i] << 16;
        float x;
        std::memcpy(&x, &u, 4);
        f.write(reinterpret_cast<const char*>(&x), 4);
      }
      session()->info(fmt("VaeDecodeStage('{}'): dumped rgb [3, {}, {}, {}] "
                          "to {}", this->id(), F, H, W, rd));
    }
    if (_unload_idle) { unload_vae_(); }
    // The clip, when a consumer asked for one. Filled frame by frame
    // from the beats below rather than from a second pass over `rgb`,
    // so the conversion lives in exactly one place and the two ports
    // cannot drift apart in what they show.
    // NOT for a picture. oport1's contract is a CLIP, and this port's
    // documentation already draws the line: emitting [1, 3, H, W] for a
    // still would invent a one-frame clip where MiniMax-H3 itself makes
    // a real distinction between the two -- a reference image advances
    // its rotary clock by one integer slot, a one-frame video does not.
    // How many of the decoded frames are real (sideband::kValidFrames: a
    // refine of a 121-frame draft decodes 124), and the rectangle the
    // picture is cut to (sideband::kCropBox: a 1080-row target computes
    // at 1088). Both absent on a generation, which emits every frame
    // whole as it always has.
    int Fo = F;
    if (tbp->sideband.is_object()) {
      FlexData vsb = tbp->sideband;       // as_object() is a view: keep it
      auto vo = vsb.as_object();
      if (vo.contains(sideband::kValidFrames)) {
        const auto v = vo.at(sideband::kValidFrames).as_int(-1);
        if (v > 0 && v < F) { Fo = (int)v; }
      }
    }
    int cx0 = 0, cy0 = 0, cw = W, chh = H;
    const bool cropped = crop_rect_(*tbp, W, H, &cx0, &cy0, &cw, &chh);
    if ((Fo != F || cropped) && !_h3_cut_said) {
      _h3_cut_said = true;
      session()->info(fmt(
          "VaeDecodeStage('{}'): keeping {} of {} decoded frames{}",
          this->id(), Fo, F,
          cropped ? fmt(", cut to {}x{} at ({}, {}) of {}x{}", cw, chh, cx0,
                        cy0, W, H)()
                  : std::string()));
    }
    const std::size_t oplane = (std::size_t)cw * chh;
    // MiniMax-H3-Image's picture (its 2D decoder: rope over (h, w)) as
    // the release returns it: un-normalized, clamped, TRUNCATED to 8 bits
    // (`.to(torch.uint8)`, where everything else here rounds), then --
    // generated on a larger canvas than asked for (sideband::kResizeTo)
    // -- resized back with Pillow's Lanczos on those 8-bit pixels.
    if (one_frame && h3_image_2d) {
#pragma clang fp contract(off)
      std::vector<std::uint8_t> px((std::size_t)3 * oplane);
      for (int c = 0; c < 3; ++c) {
        const std::uint16_t* src = rp + (std::size_t)c * F * plane;
        const float pm = kImagenetMean[c], ps = kImagenetStd[c];
        for (int y = 0; y < chh; ++y) {
          const std::uint16_t* srow =
              src + (std::size_t)(cy0 + y) * W + (std::size_t)cx0;
          for (int x0 = 0; x0 < cw; ++x0) {
            const std::uint32_t u = (std::uint32_t)srow[x0] << 16;
            float x;
            std::memcpy(&x, &u, 4);
            const float m = x * ps;
            float v = m + pm;
            v = v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f;
            px[(std::size_t)c * oplane + (std::size_t)y * cw + x0] =
                (std::uint8_t)(v * 255.0f);
          }
        }
      }
      int ow = cw, oh = chh;
      if (tbp->sideband.is_object()) {
        FlexData rsb = tbp->sideband;     // as_object() is a view: keep it
        auto ro = rsb.as_object();
        if (ro.contains(sideband::kResizeTo)) {
          const FlexData rz = ro.at(sideband::kResizeTo);
          if (rz.is_array() && rz.as_array().size() == 2) {
            const int rw = (int)rz.as_array().at(0).as_int(0);
            const int rh = (int)rz.as_array().at(1).as_int(0);
            if (rw > 0 && rh > 0 && (rw != cw || rh != chh)) {
              std::vector<std::uint8_t> rs;
              if (genai::minimax_h3::resize_lanczos_planar_rgb(
                      px.data(), chh, cw, rh, rw, &rs)) {
                if (!_h3_cut_said) {
                  _h3_cut_said = true;
                  session()->info(fmt(
                      "VaeDecodeStage('{}'): generated at {}x{}, resized "
                      "to the {}x{} asked for", this->id(), cw, chh, rw,
                      rh));
                }
                px = std::move(rs);
                ow = rw;
                oh = rh;
              } else {
                session()->warn(fmt(
                    "VaeDecodeStage('{}'): the resize to {}x{} failed; the "
                    "picture is emitted at {}x{}", this->id(), rw, rh, cw,
                    chh));
              }
            }
          }
        }
      }
      auto out = std::make_unique<TensorBeatPayload>();
      out->dtype = _out_dtype;
      out->shape = {3, oh, ow};
      const std::size_t n = (std::size_t)3 * oh * ow;
      out->resize_contiguous(n);
      if (out->dtype == TensorBeat::DType::F16) {
        auto* d = reinterpret_cast<_Float16*>(out->bytes_());
        for (std::size_t i = 0; i < n; ++i) {
          d[i] = (_Float16)((float)px[i] / 255.0f);
        }
      } else {
        std::memcpy(out->bytes_(), px.data(), n);
      }
      FlexData sb = FlexData::make_object();
      sb.as_object().insert_or_assign(sideband::kFrame,
                                      FlexData::make_int((std::int64_t)0));
      sb.as_object().insert_or_assign(sideband::kFrames,
                                      FlexData::make_int((std::int64_t)1));
      sb.as_object().insert_or_assign(sideband::kFps, FlexData::make_real(fps));
      out->sideband = std::move(sb);
      forward_model_name_(*tbp, *out);
      ++_images_emitted;
      co_await ctx.write(0, std::move(out));
      co_return;
    }
    auto clip = one_frame ? nullptr : begin_clip_(ctx, Fo, chh, cw);
    for (int f = 0; f < Fo; ++f) {
      auto out = std::make_unique<TensorBeatPayload>();
      out->dtype = _out_dtype;
      out->shape = {3, chh, cw};
      out->resize_contiguous(3 * oplane);
      for (int c = 0; c < 3; ++c) {
        const std::uint16_t* src = rp + ((std::size_t)c * F + f) * plane;
        const std::size_t base = (std::size_t)c * oplane;
        // The ViT decoder emits IMAGENET-NORMALIZED pixels, not [-1, 1]:
        // the encoder's first act is `(x + 1)/2` then `(. - mean)/std`,
        // and the reference decode undoes exactly that before clamping.
        // Treating its output as [-1, 1] leaves it ~1/std = 4.4x too
        // wide, so the u8 conversion clips most of the frame -- and
        // because each 16x16 token block clips against its own local
        // statistics, the result is a BLOCK GRID rather than an
        // obviously blown-out image.
        const float pm = kImagenetMean[c], ps = kImagenetStd[c];
        for (int y = 0; y < chh; ++y) {
          const std::uint16_t* srow =
              src + (std::size_t)(cy0 + y) * W + (std::size_t)cx0;
          const std::size_t drow = base + (std::size_t)y * cw;
          for (int x0 = 0; x0 < cw; ++x0) {
            const std::uint32_t u = (std::uint32_t)srow[x0] << 16;
            float x;
            std::memcpy(&x, &u, 4);
            put_unit_(*out, drow + (std::size_t)x0, x * ps + pm);  // [0, 1]
          }
        }
      }
      FlexData sb = FlexData::make_object();
      sb.as_object().insert_or_assign(sideband::kFrame,
                                      FlexData::make_int((std::int64_t)f));
      sb.as_object().insert_or_assign(sideband::kFrames,
                                      FlexData::make_int((std::int64_t)Fo));
      sb.as_object().insert_or_assign(sideband::kFps, FlexData::make_real(fps));
      out->sideband = std::move(sb);
      forward_model_name_(*tbp, *out);
      add_to_clip_(clip.get(), f, *out);
      ++_images_emitted;
      co_await ctx.write(0, std::move(out));
    }
    if (clip) {
      finish_clip_(clip.get(), fps, *tbp);
      auto payload = std::move(clip);
      co_await ctx.write(1, std::move(payload));
    }
    session()->log_debug(fmt(
        "VaeDecodeStage('{}'): decoded [{}, {}, {}, {}] -> {} frames "
        "[3, {}, {}] @ {:.3f} fps", this->id(), Cz, LT, lh, lw, F, H, W, fps));
    co_return;
  }

  // ---- an out-of-tree family (VaeModelRegistry) ------------------------
  //
  // Guarded on the POINTER, and placed before every built-in branch: a
  // family that tagged itself like a built-in still cannot fall through
  // into one. The family owns un-whitening, tiling and colour space; the
  // U8 quantisation, the per-frame beat and the sideband stay here so
  // there is exactly one place pixels are made.
  if (_vae_family != nullptr) {
    if (!_plugin_dec) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): VAE family '{}' has no decoder loaded; "
          "skipping", this->id(), _family));
      co_return;
    }
    const bool is_video = tbp->shape.size() == 4;
    const int Cz = (int)tbp->shape[0];
    const int T  = is_video ? (int)tbp->shape[1] : 1;
    if (Cz != _plugin_dec->latent_channels()) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): the latent has {} channels but family '{}' "
          "wants {}; skipping", this->id(), Cz, _family,
          _plugin_dec->latent_channels()));
      co_return;
    }
    // The producer knows the clip's rate; the config is the fallback for
    // a latent that arrived from somewhere else (a file, a test).
    double fps = _fps;
    if (tbp->sideband.is_object()) {
      FlexData sb = tbp->sideband;        // as_object() is a view: keep it
      auto o = sb.as_object();
      if (o.contains(sideband::kFps) &&
          o.at(sideband::kFps).as_real(0.0) > 0.0) {
        fps = o.at(sideband::kFps).as_real(fps);
      }
    }
    // The bar the family's `progress` feeds. Declared BEFORE the request
    // so it outlives the callback that captures it.
    //
    // OPENED LAZILY, on the first report. `progress` is optional -- a
    // family may never call it -- and a bar opened up front would then
    // sit at zero for the whole decode, which reads worse than the
    // silence it replaced. A default-constructed UiProgress is inert, so
    // a family that stays quiet costs nothing and shows nothing.
    UiProgress bar;
    bool bar_open = false;
    genai::VaeDecodeRequest req;
    req.accel = &_accel;
    // ALWAYS INSTALLED, even though nothing is named yet: a
    // family that had to guard every lookup would eventually
    // forget one, and calling an empty std::function throws.
    req.input =
        [](std::string_view, genai::NamedTensor*) { return false; };

    req.latent = tbp->as_f32();
    req.shape.reserve(tbp->shape.size());
    for (std::int64_t d : tbp->shape) { req.shape.push_back((int)d); }
    req.fps      = fps;
    req.sideband = &tbp->sideband;
    // BOTH of the things this callback is for. It was wired as a
    // cancellation predicate alone, with `done` and `total` discarded --
    // so a registered family had no way to publish progress at all, and
    // the only "vae decode" bar in the tree was the built-in MiniMax-H3
    // one driven by a method the plugin interface does not have. A VAE
    // decode is tens of seconds to a minute at production geometry; that
    // is exactly the wait a bar exists for, and there was no reason it
    // should have depended on which side of the registry the model sat.
    req.progress = [&ctx, &bar, &bar_open, this](int done, int total) {
      if (!bar_open) {
        bar_open = true;
        bar = session()->open_progress("vae decode");
      }
      bar.update(done < 0 ? 0 : (std::uint64_t)done,
                 total < 0 ? 0 : (std::uint64_t)total);
      return !ctx.stop_requested();
    };

    // The frames are collected and written AFTERWARDS for the reason the
    // wan branch gives above: ctx.write is a coroutine and the sink is a
    // plain callback. What is held is the clip as planar U8, a third of
    // the f32 the family handed over.
    std::vector<std::unique_ptr<TensorBeatPayload>> frames;
    int seen = 0;
    auto sink = [&](const genai::VaeFrameChunk& c) -> bool {
      if (c.rgb == nullptr || c.n <= 0 || c.height <= 0 || c.width <= 0) {
        return false;
      }
      const std::size_t plane = (std::size_t)c.height * c.width;
      for (int k = 0; k < c.n; ++k) {
        auto out = std::make_unique<TensorBeatPayload>();
        out->dtype = _out_dtype;
        out->shape = {3, c.height, c.width};
        out->resize_contiguous((std::size_t)3 * plane);
        for (int ch = 0; ch < 3; ++ch) {
          // A family with fewer than 3 channels comes out greyscale
          // rather than read past the end of its own chunk.
          const int sc = (ch < c.channels) ? ch : (c.channels - 1);
          const float* src =
              c.rgb + ((std::size_t)sc * c.n + k) * plane;
          const std::size_t base = (std::size_t)ch * plane;
          for (std::size_t i = 0; i < plane; ++i) {
            put_unit_(*out, base + i, (src[i] + 1.0f) * 0.5f);
          }
        }
        // Video stamps {frame, frames, fps}; an image VAE stamps nothing,
        // which is the split the built-in branches already draw.
        if (is_video) {
          FlexData sb = FlexData::make_object();
          sb.as_object().insert_or_assign(
              sideband::kFrame,
              FlexData::make_int((std::int64_t)(c.frame0 + k)));
          sb.as_object().insert_or_assign(
              sideband::kFrames,
              FlexData::make_int((std::int64_t)c.frames_total));
          sb.as_object().insert_or_assign(sideband::kFps,
                                          FlexData::make_real(fps));
          out->sideband = std::move(sb);
        } else {
          // A registered family's picture is cut back like a built-in
          // one's (sideband::kCropBox): the key promises it of
          // vae-decode, whichever VAE ran -- the family sees the box in
          // req.sideband but has no reason to know what it means.
          crop_to_box_(*tbp, out);
        }
        forward_model_name_(*tbp, *out);
        frames.push_back(std::move(out));
        ++seen;
      }
      return !ctx.stop_requested();
    };
    const int want = is_video ? _plugin_dec->decoded_frames(T) : 1;
    // Same publication the built-in video branch makes, and needed more
    // here: a registered family's frame expansion is entirely its own
    // (LTX-2.5 compresses time by 8), so the plan's config-derived bound
    // is the furthest from the truth exactly where it cannot be checked.
    {
      const int sc = _plugin_dec->spatial_compression();
      const std::size_t px =
          (std::size_t)((int)tbp->shape[tbp->shape.size() - 2] * sc) *
          (std::size_t)((int)tbp->shape[tbp->shape.size() - 1] * sc) *
          (std::size_t)(want > 0 ? want : 1);
      // ...and what the decoder holds while it runs, where its family
      // says (an in-tree extension; a plugin's decoder cannot).
      std::size_t working = 0;
      if (auto* wb = static_cast<genai::VaeWorkingBytes*>(
              _plugin_dec->query_extension(genai::kVaeWorkingBytesExt))) {
        working = wb->working_bytes(req.shape);
      }
      revise_decode_arena_(px * 3 * 2 + px * 3 + working);
    }
    std::string derr;
    bool ok = false;
    try {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin, (std::uint64_t)want);
      ok = _plugin_dec->decode(req, sink, &derr);
      // Closed here rather than at scope exit: what follows is the frame
      // write-out, and a bar left open across it reports the decode as
      // still running when it is not.
      bar.finish();
    } catch (const std::exception& e) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): VAE family '{}' threw decoding: {}; "
          "skipping", this->id(), _family, e.what()));
      co_return;
    } catch (...) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): VAE family '{}' threw a non-standard "
          "exception decoding; skipping", this->id(), _family));
      co_return;
    }
    // A family that stopped as asked (its progress said stop) returns
    // false with nothing said: a stop, not a failure.
    if (!ok && derr.empty() && ctx.stop_requested()) {
      session()->log_debug(fmt("VaeDecodeStage('{}'): stopped mid-decode",
                               this->id()));
      co_return;
    }
    if (!ok) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): decode failed ({}); skipping", this->id(),
          derr.empty() ? "unknown error" : derr));
      co_return;
    }
    session()->log_debug(fmt(
        "VaeDecodeStage('{}'): family '{}' decoded {} -> {} frames",
        this->id(), _family, tbp->describe(), seen));
    if (_unload_idle) { unload_vae_(); }
    // Only a VIDEO latent gets a clip: emitting [1, 3, H, W] for a still
    // would invent a one-frame CLIP, which is a different request from a
    // picture to every consumer that reads references.
    auto clip = (is_video && !frames.empty() && frames[0] != nullptr
                 && frames[0]->shape.size() == 3)
                    ? begin_clip_(ctx, (int)frames.size(),
                                  (int)frames[0]->shape[1],
                                  (int)frames[0]->shape[2])
                    : nullptr;
    int clip_at = 0;
    for (auto& f : frames) {
      add_to_clip_(clip.get(), clip_at++, *f);
      ++_images_emitted;
      co_await ctx.write(0, std::move(f));
    }
    if (clip) {
      finish_clip_(clip.get(), fps, *tbp);
      auto payload = std::move(clip);
      co_await ctx.write(1, std::move(payload));
    }
    co_return;
  }

  // F = 1 + 4*(T-1) RGB frames, emitted ONE BEAT PER FRAME so the whole
  // downstream (save-image, rgb-to-video -> save-video, a preview) is the
  // per-frame machinery that already exists. ----
  if (_family == "wan") {
    if (tbp->shape.size() != 4) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): the Wan VAE decodes a VIDEO latent "
          "[z, T, H/8, W/8]; got a {}-D tensor. Skipping", this->id(),
          tbp->shape.size()));
      co_return;
    }
    const int Cz = (int)tbp->shape[0];
    const int T  = (int)tbp->shape[1];
    const int h8 = (int)tbp->shape[2];
    const int w8 = (int)tbp->shape[3];
    // The producer knows the clip's rate; the config is the fallback for a
    // latent that arrived from somewhere else (a file, a test).
    double fps = _fps;
    // A STREAM's beat: whether it continues the last one, whether it ends
    // the stream, how many of its frames are real, and each frame's colour
    // reference. All absent on a beat that stands alone.
    bool in_stream = false, continues = false, final_beat = false;
    long long valid = -1;
    int blend_head = 0, blend_tail = 0;
    std::vector<std::array<float, 6>> color_ref;
    // A source fed several times: runs of decoded frames merged back into
    // one, after `merge_lead` that pass alone. And the wavelet colour
    // fix's source pictures, announced here and read below.
    std::vector<float> merge_w;
    int merge_lead = 0, ref_frames = 0, ref_levels = 5;
    // The decoder the latent asks for, and the tiny one's source pictures.
    int cond_frames = 0;
    if (tbp->sideband.is_object()) {
      FlexData sb = tbp->sideband;        // as_object() is a view: keep it
      auto o = sb.as_object();
      if (o.contains(sideband::kFps) &&
          o.at(sideband::kFps).as_real(0.0) > 0.0) {
        fps = o.at(sideband::kFps).as_real(fps);
      }
      if (o.contains(sideband::kStreamFinal)) {
        in_stream = true;
        final_beat = o.at(sideband::kStreamFinal).as_bool(false);
        continues = o.contains(sideband::kStreamContinues) &&
                    o.at(sideband::kStreamContinues).as_bool(false);
      }
      if (o.contains(sideband::kValidFrames)) {
        valid = o.at(sideband::kValidFrames).as_int(-1);
      }
      if (o.contains(sideband::kBlendHead)) {
        blend_head = (int)o.at(sideband::kBlendHead).as_int(0);
      }
      if (o.contains(sideband::kBlendTail)) {
        blend_tail = (int)o.at(sideband::kBlendTail).as_int(0);
      }
      if (o.contains(sideband::kMergeWeights)) {
        FlexData mw = o.at(sideband::kMergeWeights);   // keep the owner
        if (mw.is_array()) {
          for (const FlexData& x : mw.as_array()) {
            merge_w.push_back((float)x.as_real(0.0));
          }
        }
      }
      if (o.contains(sideband::kMergeLead)) {
        merge_lead = (int)o.at(sideband::kMergeLead).as_int(0);
      }
      if (o.contains(sideband::kColorRefFrames)) {
        ref_frames = (int)o.at(sideband::kColorRefFrames).as_int(0);
      }
      if (o.contains(sideband::kColorRefLevels)) {
        ref_levels = std::clamp(
            (int)o.at(sideband::kColorRefLevels).as_int(5), 1, 12);
      }
      if (o.contains(sideband::kDecoderCondFrames)) {
        cond_frames = (int)o.at(sideband::kDecoderCondFrames).as_int(0);
      }
      if (o.contains(sideband::kColorRef)) {
        FlexData refs = o.at(sideband::kColorRef);   // keep the view's owner
        if (refs.is_array()) {
          for (const FlexData& one : refs.as_array()) {
            if (!one.is_array() || one.as_array().size() != 6) {
              color_ref.clear();
              break;
            }
            std::array<float, 6> v{};
            std::size_t k = 0;
            for (const FlexData& x : one.as_array()) {
              v[k++] = (float)x.as_real(0.0);
            }
            color_ref.push_back(v);
          }
        }
      }
    }
    // THE PICTURES this latent announces, read NOW, before anything below
    // can skip it: they come in lockstep with the latents, so a beat left
    // unread pairs with the next latent -- and the producer waits on this
    // input. The colour fix's first, then the tiny decoder's.
    const bool pics_wired = ctx.num_iports() > kColorRefPort &&
                            ctx.iport_connected(kColorRefPort);
    std::unique_ptr<BeatPayloadIntf> ref_in, cond_in;
    if (pics_wired && ref_frames > 0) {
      ref_in = co_await ctx.read(kColorRefPort);
    }
    if (pics_wired && cond_frames > 0) {
      cond_in = co_await ctx.read(kColorRefPort);
    }
    if (!pics_wired && (ref_frames > 0 || cond_frames > 0) &&
        !_ref_port_noted) {
      _ref_port_noted = true;
      session()->warn(fmt(
          "VaeDecodeStage('{}'): latents announce source pictures (for {}), "
          "but nothing is wired to the color_reference input (iport {}); "
          "restoring without them", this->id(),
          ref_frames > 0 ? "the wavelet colour fix" : "the tiny decoder",
          kColorRefPort));
    }
    // THE DECODER: the model's tiny one where the latent asks and its
    // pictures came, else the VAE.
    const auto* cond_tb =
        cond_in ? dynamic_cast<const TensorBeatPayload*>(cond_in.get())
                : nullptr;
    bool tiny = _want_tiny && cond_tb != nullptr && ensure_tiny_();
    if (tiny && (cond_tb->dtype != TensorBeat::DType::U8 &&
                 cond_tb->dtype != TensorBeat::DType::F16 &&
                 cond_tb->dtype != TensorBeat::DType::F32)) {
      tiny = false;
    }
    if (tiny && (!cond_tb->strides.empty() || cond_tb->shape.size() != 4 ||
                 cond_tb->shape[0] != cond_frames || cond_frames <= 0 ||
                 cond_tb->shape[1] != 3 || cond_tb->shape[2] != h8 * 8 ||
                 cond_tb->shape[3] != w8 * 8)) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): the tiny decoder's pictures are {}, not {} "
          "planar [3, {}, {}] pictures; decoding this latent with the VAE",
          this->id(), cond_in->describe(), cond_frames, h8 * 8, w8 * 8));
      tiny = false;
    }
    if (_want_tiny && !tiny && cond_in == nullptr && pics_wired) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): the latent asks for the tiny decoder and "
          "announces no pictures for it; decoding with the VAE", this->id()));
    }
    if (!tiny && !ensure_wan_vae_()) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): Wan VAE not loaded; skipping", this->id()));
      co_return;
    }
    const int z_dim = tiny ? 16 : _wan_vae->config().z_dim;
    if (Cz != z_dim || T <= 0 || h8 <= 0 || w8 <= 0) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): latent [{}, {}, {}, {}] does not match z_dim "
          "{}; skipping", this->id(), Cz, T, h8, w8, z_dim));
      co_return;
    }
    // THE DECODE CONTINUES a stream's carries from the beat before, so a
    // cut between latents is no cut in the frames. A beat that opens a
    // stream starts fresh carries; one that continues a stream this stage
    // holds none for (it did not see the opening, or a decode failed)
    // decodes cold, which is the seam a stream exists to remove -- said.
    // A beat that opens and ends its stream at once -- a clip -- needs no
    // carries kept, and decoding it without them leaves it free to tile.
    const auto cold_note = [&] {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): this latent continues a stream whose "
          "earlier beats this stage holds no decode carries for; decoding "
          "it cold, which shows as a change where it begins", this->id()));
    };
    if (tiny) {
      // The tiny decoder's memories, carried while the source is one
      // stream; a beat that stands alone opens (and ends) its own.
      _wan_stream.reset();
      if (!in_stream || !continues || !_tiny_stream) {
        if (in_stream && continues) { cold_note(); }
        _tiny_stream =
            std::make_unique<genai::FlashVsrTinyDecoder::Stream>();
      }
    } else if (!in_stream || (!continues && final_beat)) {
      _tiny_stream.reset();
      _wan_stream.reset();
    } else if (!continues || !_wan_stream || _wan_stream->frames == 0) {
      _tiny_stream.reset();
      if (continues) { cold_note(); }
      _wan_stream = std::make_unique<genai::MetalWanVae::DecodeStream>();
    }
    long long base = tiny         ? _tiny_stream->frames
                     : _wan_stream ? _wan_stream->frames
                                   : 0;
    // A continued decode's first latent frame is four frames, not one.
    const int F_dec = base > 0 ? 4 * T : genai::MetalWanVae::video_frames(T);
    const int F = (valid >= 0 && valid < F_dec) ? (int)valid : F_dec;
    const int H = h8 * 8, W = w8 * 8;
    // THE MERGE, for a source its producer fed several times: after the
    // lead, each run of r decoded frames is one output frame. Everything
    // below that counts frames -- the colour references, the cross-fade,
    // the frame index on the beats -- counts the merged ones.
    const int r = merge_w.size() > 1 ? (int)merge_w.size() : 1;
    const int lead = r > 1 ? std::clamp(merge_lead, 0, F) : 0;
    int F_out = F;
    if (r > 1) {
      if ((F - lead) % r != 0) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): {} decoded frames after a lead of {} are "
            "not whole runs of {} to merge; the last {} are dropped",
            this->id(), F - lead, lead, r, (F - lead) % r));
      }
      F_out = lead + (F - lead) / r;
    }
    // THE WAVELET COLOUR FIX's source pictures, read above in lockstep
    // with the latent.
    const TensorBeatPayload* ref_tb = nullptr;
    if (ref_frames > 0 && ref_in) {
      ref_tb = dynamic_cast<const TensorBeatPayload*>(ref_in.get());
      const bool ok_dtype =
          ref_tb != nullptr && (ref_tb->dtype == TensorBeat::DType::U8 ||
                                ref_tb->dtype == TensorBeat::DType::F16 ||
                                ref_tb->dtype == TensorBeat::DType::F32);
      if (!ok_dtype || !ref_tb->strides.empty() ||
          ref_tb->shape.size() != 4 ||
          ref_tb->shape[0] != F_out || ref_tb->shape[1] != 3 ||
          ref_tb->shape[2] != H || ref_tb->shape[3] != W) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): the colour reference is {}, not {} "
            "planar [3, {}, {}] pictures; restoring this latent without "
            "the wavelet colour fix", this->id(), ref_in->describe(), F_out,
            H, W));
        ref_tb = nullptr;
      }
      if (ref_tb != nullptr && !_wavelet) {
        _wavelet = std::make_unique<WaveletColorFix>(mc);
      }
      if (ref_tb != nullptr && !_wavelet->valid()) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): the wavelet colour fix's kernel is "
            "unavailable; restoring without it", this->id()));
        ref_tb = nullptr;
      }
    }
    // THE CROSS-FADE between overlapping clips. Frames held from the beat
    // before that this one does not blend go out first, as they are; a
    // blend can take no more than were held, nor more than this beat has.
    std::vector<std::unique_ptr<TensorBeatPayload>> frames;
    frames.reserve((std::size_t)F_out);
    blend_head = std::clamp(blend_head, 0, F_out);
    if (blend_head > (int)_held.size()) {
      if (!_held.empty() || blend_head > 0) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): this latent cross-fades its first {} "
            "frame(s) into the last beat's, which held {}; blending {}",
            this->id(), blend_head, _held.size(), _held.size()));
      }
      blend_head = (int)_held.size();
    }
    if (blend_head == 0 || !_held.empty()) {
      for (std::size_t i = (std::size_t)blend_head; i < _held.size(); ++i) {
        if (auto b = held_beat_(_held[i])) { frames.push_back(std::move(b)); }
      }
      if (blend_head == 0) { _held.clear(); }
    }
    blend_tail = std::clamp(blend_tail, 0, F_out - blend_head);
    std::vector<HeldFrame> new_held;

    // The VAE's input: f16, un-whitened. The tiny decoder reads the
    // latent as the denoiser left it.
    metal_compute::SharedBuffer zw;
    if (!tiny) {
      const std::size_t nz = (std::size_t)Cz * T * h8 * w8;
      metal_compute::SharedBuffer z = mc->make_shared_buffer(nz * 2);
      { auto* d = static_cast<_Float16*>(z.contents());
        const float* s = tbp->as_f32();
        for (std::size_t i = 0; i < nz; ++i) { d[i] = (_Float16)s[i]; } }
      zw = _wan_vae->unwhiten(z, T, h8, w8);
      if (zw.empty()) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): un-whiten failed; skipping", this->id()));
        co_return;
      }
    }

    // The VAE streams its output a chunk at a time so a long clip never
    // exists in f16 all at once. The beat boundary cannot stream with it:
    // ctx.write is a coroutine and the sink is a plain callback, so the
    // frames are converted to U8 in the sink -- where the f16 chunk is
    // still alive and is then dropped -- and written out afterwards. What
    // is held is the clip as planar U8 RGB, which is a THIRD of the f16 it
    // replaces (81 frames of 480x832 = 97 MB), not the f16 working set the
    // chunking exists to bound.
    std::vector<float> unit((std::size_t)3 * H * W);
    const std::size_t hw = (std::size_t)H * W;
    const std::size_t per = 3 * hw;
    // One OUTPUT frame, in [-1, 1]: its colour fix, the cross-fade, and out
    // -- or held back for the next beat's blend.
    std::vector<float> refbuf;
    auto finish = [&](int o, std::vector<float>& x) {
      const std::array<float, 6>* ref =
          o < (int)color_ref.size() ? &color_ref[(std::size_t)o] : nullptr;
      if (ref != nullptr && hw > 1) {
        // THE REFERENCE'S COLOUR FIX (v1.1): each channel's mean and
        // spread moved to the source frame's (AdaIN, the unbiased variance
        // plus 1e-5), then clamped to the decode's range.
        for (int c = 0; c < 3; ++c) {
          float* p = x.data() + (std::size_t)c * hw;
          double sum = 0.0, sq = 0.0;
          for (std::size_t i = 0; i < hw; ++i) {
            sum += (double)p[i];
            sq += (double)p[i] * (double)p[i];
          }
          const double mu = sum / (double)hw;
          const double var =
              std::max(0.0, (sq - (double)hw * mu * mu) / (double)(hw - 1));
          const double sd = std::sqrt(var + 1e-5);
          const float scale = (float)((*ref)[3 + c] / sd);
          const float shift = (float)((*ref)[c] - mu * (*ref)[3 + c] / sd);
          for (std::size_t i = 0; i < hw; ++i) {
            p[i] = std::clamp(p[i] * scale + shift, -1.0f, 1.0f);
          }
        }
      } else if (ref_tb != nullptr && o < F_out) {
        // THE WAVELET COLOUR FIX (FlashVSR+): the frame's low frequencies
        // from its source picture, its detail its own.
        refbuf.resize(per);
        const std::size_t at = (std::size_t)o * per;
        if (ref_tb->dtype == TensorBeat::DType::U8) {
          const std::uint8_t* rp8 = ref_tb->as_u8() + at;
          for (std::size_t i = 0; i < per; ++i) {
            refbuf[i] = (float)rp8[i] / 127.5f - 1.0f;
          }
        } else if (ref_tb->dtype == TensorBeat::DType::F16) {
          const auto* rp16 =
              reinterpret_cast<const _Float16*>(ref_tb->as_f16()) + at;
          for (std::size_t i = 0; i < per; ++i) {
            refbuf[i] = 2.0f * (float)rp16[i] - 1.0f;
          }
        } else {
          const float* rp32 = ref_tb->as_f32() + at;
          for (std::size_t i = 0; i < per; ++i) {
            refbuf[i] = 2.0f * rp32[i] - 1.0f;
          }
        }
        std::string werr;
        if (!_wavelet->apply(x.data(), refbuf.data(), H, W, ref_levels,
                             &werr)) {
          session()->warn(fmt(
              "VaeDecodeStage('{}'): wavelet colour fix failed ({}); this "
              "frame goes out without it", this->id(), werr));
        }
      }
      auto out = std::make_unique<TensorBeatPayload>();
      out->dtype = _out_dtype;
      out->shape = {3, H, W};
      out->resize_contiguous(per);
      for (std::size_t i = 0; i < per; ++i) { unit[i] = (x[i] + 1.0f) * 0.5f; }
      // A frame the last beat also restored: a raised cosine from its
      // copy to this one, so neither clip's start or end is seen alone.
      if (o < blend_head) {
        const HeldFrame& h = _held[(std::size_t)o];
        const float w = (float)(0.5 - 0.5 * std::cos(
            M_PI * (double)(o + 1) / (double)(blend_head + 1)));
        for (std::size_t i = 0; i < unit.size(); ++i) {
          unit[i] = (1.0f - w) * h.unit[i] + w * unit[i];
        }
      }
      for (std::size_t i = 0; i < unit.size(); ++i) {
        put_unit_(*out, i, unit[i]);
      }
      FlexData sb = FlexData::make_object();
      sb.as_object().insert_or_assign(sideband::kFrame,
                                      FlexData::make_int((std::int64_t)o));
      sb.as_object().insert_or_assign(
          sideband::kFrames, FlexData::make_int((std::int64_t)F_out));
      sb.as_object().insert_or_assign(sideband::kFps,
                                      FlexData::make_real(fps));
      out->sideband = std::move(sb);
      forward_model_name_(*tbp, *out);
      // The next beat repeats this one's last frames: hold them for it.
      if (o >= F_out - blend_tail) {
        HeldFrame h;
        h.unit = unit;
        h.H = H;
        h.W = W;
        h.sb = out->sideband;
        new_held.push_back(std::move(h));
        return;
      }
      frames.push_back(std::move(out));
    };
    // The decoded frame in [-1, 1], and the run being merged.
    std::vector<float> xf(per), acc;
    if (r > 1) { acc.assign(per, 0.0f); }
    // Decoded frame `local` of this beat, in `xf`: into its run, or
    // finished as it is.
    auto take = [&](long long local) {
      if (r == 1 || local < lead) {
        finish((int)local, xf);
        return;
      }
      // A RUN: the weighted sum of its r decoded frames, in f32 as the
      // reference sums it. Runs never straddle a beat (the producer cuts
      // on whole runs), but they do straddle the decode's chunks, which
      // is why the sum lives out here.
      const int slot = (int)((local - lead) % r);
      const float w = merge_w[(std::size_t)slot];
      for (std::size_t i = 0; i < per; ++i) {
        acc[i] = (slot == 0 ? 0.0f : acc[i]) + w * xf[i];
      }
      if (slot == r - 1) {
        finish(lead + (int)((local - lead) / r), acc);
      }
    };
    auto sink = [&](const metal_compute::SharedBuffer& rgb, int frame0,
                    int n) -> bool {
      const auto* rp = static_cast<const _Float16*>(rgb.contents());
      for (int k = 0; k < n; ++k) {
        // This beat's own index of the frame: a stream's decode counts
        // from the stream's start.
        const long long local = (long long)frame0 + k - base;
        // The stream's padding, past its last real frame.
        if (local < 0 || local >= F) { continue; }
        // The VAE hands back [3, n, H, W] (channel-first over the chunk),
        // so frame k is a stride into each channel plane, not a contiguous
        // block.
        for (int c = 0; c < 3; ++c) {
          const _Float16* src = rp + ((std::size_t)c * n + k) * hw;
          float* d = xf.data() + (std::size_t)c * hw;
          for (std::size_t i = 0; i < hw; ++i) { d[i] = (float)src[i]; }
        }
        take(local);
      }
      return true;
    };
    // THE TINY DECODER's conditioning: decoded frame d's source picture,
    // by the merge's own rule (the lead alone, then one per run of r), the
    // last standing in for the padding past the source's end.
    const auto picture = [&](long long d) {
      genai::FlashVsrTinyDecoder::Picture p;
      const long long m = cond_tb != nullptr ? cond_tb->shape[0] : 0;
      long long i = (r == 1 || d < lead) ? d : lead + (d - lead) / r;
      i = std::clamp<long long>(i, 0, m - 1);
      const std::size_t at = (std::size_t)i * per;
      if (cond_tb->dtype == TensorBeat::DType::U8) {
        p.u8 = cond_tb->as_u8() + at;
      } else if (cond_tb->dtype == TensorBeat::DType::F16) {
        p.f16 = reinterpret_cast<const _Float16*>(cond_tb->as_f16()) + at;
      } else {
        p.f32 = cond_tb->as_f32() + at;
      }
      return p;
    };
    const auto tiny_sink = [&](long long d, float* chw) {
      if (d < 0 || d >= F) { return true; }   // past the real frames
      std::memcpy(xf.data(), chw, per * sizeof(float));
      take(d);
      return true;
    };
    {
      // The clip, and what the decode holds to make it: for the VAE
      // carries for the whole clip and a full-resolution chunk pool,
      // several times the clip at 1920x1152; for the tiny decoder its
      // scratch, a commit's input and outputs and one frame a layer.
      const std::size_t px =
          (std::size_t)F * (std::size_t)H * (std::size_t)W;
      std::size_t scratch = 0;
      if (tiny) {
        genai::FlashVsrTinyDecoder::plan(_tiny_path, T, h8, w8, nullptr,
                                         &scratch);
        revise_decode_arena_(px * 3 + scratch);
      } else {
        revise_decode_arena_(px * 3 * 2 + px * 3 +
                             _wan_vae->decode_peak_bytes(h8, w8));
      }
    }
    std::string derr;
    bool ok = false;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae,
                         kPerfLlmVaeBegin,
                         (std::uint64_t)F * (std::uint64_t)H * W);
      if (tiny) {
        ok = _tiny->decode(tbp->as_f32(), T, h8, w8, picture, tiny_sink,
                           _tiny_stream.get(), &derr);
        if (!ok) { _tiny_stream.reset(); }
      } else {
        ok = _wan_vae->decode(zw, T, h8, w8, sink, &derr,
                              _wan_stream.get());
      }
      // A stream's decode that could not run whole-plane loses its
      // carries either way; decoding this beat cold, which may tile, at
      // least keeps its frames.
      if (!tiny && !ok && _wan_stream && frames.empty()) {
        session()->warn(fmt(
            "VaeDecodeStage('{}'): the stream's decode failed ({}); decoding "
            "this beat cold, so its first frames will not match the last "
            "beat's", this->id(), derr));
        _wan_stream.reset();
        derr.clear();
        base = 0;
        ok = _wan_vae->decode(zw, T, h8, w8, sink, &derr);
      }
    }
    if (in_stream && final_beat) { _wan_stream.reset(); }
    // The tiny decoder's memories go with the stream's last beat, and a
    // beat that stands alone was its own stream.
    if (!in_stream || final_beat) { _tiny_stream.reset(); }
    if (ok) { _held = std::move(new_held); }
    if (!ok) {
      session()->warn(fmt(
          "VaeDecodeStage('{}'): video decode failed ({}); skipping",
          this->id(), derr.empty() ? "unknown error" : derr));
      co_return;
    }
    session()->log_debug(fmt(
        "VaeDecodeStage('{}'): decoded [{}, {}, {}, {}] -> {} frames "
        "[3, {}, {}] @ {:.3f} fps{}", this->id(), Cz, T, h8, w8,
        frames.size(), H, W, fps, tiny ? " (tiny decoder)" : ""));
    if (_unload_idle) { unload_vae_(); }
    auto clip = (!frames.empty() && frames[0] != nullptr
                 && frames[0]->shape.size() == 3)
                    ? begin_clip_(ctx, (int)frames.size(),
                                  (int)frames[0]->shape[1],
                                  (int)frames[0]->shape[2])
                    : nullptr;
    int clip_at = 0;
    for (auto& f : frames) {
      add_to_clip_(clip.get(), clip_at++, *f);
      ++_images_emitted;
      co_await ctx.write(0, std::move(f));
    }
    if (clip) {
      finish_clip_(clip.get(), fps, *tbp);
      auto payload = std::move(clip);
      co_await ctx.write(1, std::move(payload));
    }
    co_return;
  }


  if (!_vae) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): VAE not loaded; skipping", this->id()));
    co_return;
  }
  const int Cz = (int)tbp->shape[0];
  const int h8 = (int)tbp->shape[1];
  const int w8 = (int)tbp->shape[2];
  // Pixels per latent cell. 8 for every checkpoint this path served
  // until Qwen-Image-2.1, whose five levels make it 16 -- so it is asked
  // rather than assumed. The name h8/w8 is kept because it is what the
  // rest of this function and the model's own API still call them.
  const int px = _vae->config().spatial_factor();
  session()->log_debug(fmt(
      "VaeDecodeStage('{}'): beat received, latent [{}, {}, {}] -> image "
      "[{}, {}]", this->id(), Cz, h8, w8, h8 * px, w8 * px));
  if (Cz != _vae->config().z_dim || h8 <= 0 || w8 <= 0) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): latent [{}, {}, {}] does not match z_dim {}; "
        "skipping", this->id(), Cz, h8, w8, _vae->config().z_dim));
    co_return;
  }

  // f32 latent -> f16 channel-first buffer -> un-whiten -> decode.
  const std::size_t nz = (std::size_t)Cz * h8 * w8;
  metal_compute::SharedBuffer z = mc->make_shared_buffer(nz * 2);
  { auto* d = static_cast<_Float16*>(z.contents());
    const float* s = tbp->as_f32();
    for (std::size_t i = 0; i < nz; ++i) { d[i] = (_Float16)s[i]; } }

    // Publish the arena from the geometry actually in hand. The image
    // branches need this as much as the video ones: an EDIT graph takes
    // its size from the reference image, so generate-image had no
    // config geometry to declare from -- and Qwen-Image-Edit has no
    // free_*_dit_for_decode_ at all, so nothing upstream states it
    // either. Same estimator the plan used, at the real pixel size.
  publish_image_arena_(
      w8 * px, h8 * px,
      resize_back_bytes_(*tbp, std::max(3, _vae->config().out_channels),
                         h8 * px, w8 * px,
                         TensorBeat::byte_size_of(_out_dtype)));
  metal_compute::SharedBuffer zw = _vae->unwhiten(z, h8, w8);
  if (zw.empty()) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): un-whiten failed; skipping", this->id()));
    co_return;
  }
  std::string derr;
  metal_compute::SharedBuffer rgb;
  {
    PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae, kPerfLlmVaeBegin,
                       (std::uint64_t)(h8 * px) * (w8 * px));
    rgb = _vae->decode(zw, h8, w8, &derr);
  }
  if (rgb.empty()) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): decode failed ({}); skipping", this->id(),
        derr.empty() ? "unknown error" : derr));
    co_return;
  }

  // f16 [C,H,W] in [-1,1] -> planar (x+1)/2: U8 rounded and clamped, or
  // F16 clamped to 0..1 (`dtype`).
  const int H = h8 * px, W = w8 * px;
  // THE CHANNEL COUNT IS THE VAE'S, not three. Qwen-Image-2.1 decodes
  // FOUR -- RGBA is its headline feature -- and this used to truncate
  // to three and say so, which was honest but threw the alpha away.
  // A consumer that cannot take four (a video muxer, a vision tower)
  // composites or refuses on its own; that decision belongs where the
  // pixels are used, not here where they are produced.
  const int OC = _vae->config().out_channels;
  if (OC != 3 && OC != 4) {
    session()->warn(fmt(
        "VaeDecodeStage('{}'): this VAE decodes {} channels, and an image "
        "beat is RGB or RGBA; dropping beat", this->id(), OC));
    co_return;
  }
  const std::size_t n = (std::size_t)OC * H * W;
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = _out_dtype;
  out->shape = {OC, H, W};
  out->resize_contiguous(n);
  const auto* rp = static_cast<const _Float16*>(rgb.contents());
  note_image_color_fix_(put_decode_(*out, rp, OC, H, W, icr), icr.method,
                        icr.sigma);
  ++_images_emitted;
  session()->log_debug(fmt(
      "VaeDecodeStage('{}'): decoded + emitted image #{} planar {} {} "
      "[{}, {}, {}]", this->id(), _images_emitted,
      _out_dtype == TensorBeat::DType::F16 ? "F16" : "U8",
      OC == 4 ? "RGBA" : "RGB", OC, H, W));
  if (crop_to_box_(*tbp, out)) {
    session()->info(fmt(
        "VaeDecodeStage('{}'): cut the {}x{} canvas back to the "
        "reference's {}x{}", this->id(), W, H, out->shape[2],
        out->shape[1]));
  }
  resize_back_said_(*tbp, out);
  forward_model_name_(*tbp, *out);
  if (_unload_idle) { unload_vae_(); }
  co_await ctx.write(0, std::move(out));
}

#else   // !VPIPE_BUILD_APPLE_SILICON

Job
VaeDecodeStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  if (session()) {
    session()->error(fmt(
        "VaeDecodeStage('{}'): built without VPIPE_BUILD_APPLE_SILICON; the "
        "metal VAE is unavailable, the stage is inert", this->id()));
  }
  co_return;
}

Job
VaeDecodeStage::process(RuntimeContext& ctx)
{
  auto in = co_await ctx.read(0);
  (void)in;
  ctx.signal_done();
  co_return;
}

#endif  // VPIPE_BUILD_APPLE_SILICON

VPIPE_REGISTER_STAGE(VaeDecodeStage)
VPIPE_REGISTER_SPEC(VaeDecodeStage, kSpec)

}
