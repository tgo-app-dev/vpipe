#include "stages/audio-video/vidu-s3-generate-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/host-report.h"
#include "common/image-metadata.h"
#include "common/media-decode.h"
#include "common/perf-flops.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/stream-sizing.h"
#include "generative-models/vidu-s3/metal-vidu-s3-backbone.h"
#include "generative-models/vidu-s3/metal-vidu-s3-refiner.h"
#include "generative-models/vidu-s3/metal-vidu-s3-text.h"
#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"
#include "generative-models/vidu-s3/vidu-s3-audio.h"
#include "generative-models/vidu-s3/vidu-s3-media.h"
#include "generative-models/vidu-s3/vidu-s3-pipeline.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "interfaces/ui-delegate-intf.h"
#include "stages/generation-input.h"
#include "stages/image-decode.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace fs = std::filesystem;
namespace vs = genai::vidu_s3;

namespace {

// Caption tokens the plan books before a prompt is tokenized; revised to
// the prompt's own at each generation.
constexpr int kPlanCaption = 512;
// The release's frame rate, and Avatar's soundtrack rate.
constexpr int kFps = 24;
constexpr int kAudioRate = 48000;

constexpr SpecExtra kTaskChoices[] = {
  {spec_key::kChoices, ",avatar,editing"},
};
constexpr SpecExtra kPaceChoices[] = {
  {spec_key::kChoices, "step,playback"},
};
constexpr SpecExtra kVariantChoices[] = {
  {spec_key::kChoices, ",pro,mini"},
};
constexpr SpecExtra kSeedSeqChoices[] = {
  {spec_key::kChoices, kSeedSequenceChoices},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr SpecExtra kSolThreshChoices[] = {
  {spec_key::kChoices, "diag,exact"},
};
constexpr SpecExtra kWatermarkCorners[] = {
  {spec_key::kChoices, "bottom_right,bottom_left,top_right,top_left"},
};
// resolution_presets(), spelled out (a SpecExtra holds static text).
constexpr SpecExtra kResolutionChoices[] = {
  {spec_key::kChoices, "384,512,768,360p,480p,540p,720p,1080p"},
};

constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the Vidu S3 model: GensPI/Vidu-S3-avatar-pro, -avatar-mini, "
          "-editing-pro or -editing-mini (models-DB keys), or a path -- a "
          "task folder holding model_index.json (avatar-pro/, "
          "avatar-mini/, editing-pro/, editing-mini/), or the repository's "
          "root with `task` (and `variant`) naming one",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "vidu-s3"},
  {.key = "task", .type = ConfigType::String, .required = false,
   .doc = "avatar | editing, where `hf_dir` is the repository's root; "
          "empty (default) takes the task folder's own",
   .def_str = "", .extra = kTaskChoices},
  {.key = "variant", .type = ConfigType::String, .required = false,
   .doc = "pro | mini, where `hf_dir` is the repository's root: Pro (29 "
          "blocks, MoE, W4A8) or Mini (24 dense blocks, W8A8: under a "
          "third of Pro's weights); empty (default) takes the task "
          "folder's own, and Pro at a root holding both",
   .def_str = "", .extra = kVariantChoices},
  {.key = "text_encoder_dir", .type = ConfigType::String, .required = false,
   .doc = "T5Gemma (google/t5gemma-9b-9b-prefixlm-it, gated: accept its "
          "terms on Hugging Face): its config, tokenizer and weights",
   .def_str = "google/t5gemma-9b-9b-prefixlm-it",
   .suggest_db = kModelRegistryDb},
  {.key = "video_vae", .type = ConfigType::String, .required = false,
   .doc = "Wan2.2's video VAE: Wan2.2_VAE.pth, or a folder holding it "
          "(Wan-AI/Wan2.2-TI2V-5B)",
   .def_str = "Wan-AI/Wan2.2-TI2V-5B", .suggest_db = kModelRegistryDb},
  {.key = "wav2vec_dir", .type = ConfigType::String, .required = false,
   .doc = "Avatar's speech encoder (facebook/wav2vec2-base-960h)",
   .def_str = "facebook/wav2vec2-base-960h",
   .suggest_db = kModelRegistryDb},
  {.key = "prompt", .type = ConfigType::Text, .required = false,
   .doc = "what the clip shows: a text, or a prompt timeline's JSON -- "
          "[{\"start\": 0, \"end\": 2, \"prompt\": \"...\"}, ...] (Avatar "
          "only: Editing takes one prompt). The prompt port's beat, when "
          "wired, replaces it"},
  {.key = "image", .type = ConfigType::String, .required = false,
   .doc = "Avatar: the picture that speaks", .is_path = true,
   .path_filter = "image"},
  {.key = "audio", .type = ConfigType::String, .required = false,
   .doc = "Avatar: its soundtrack, at least `duration` long (any file "
          "FFmpeg reads; its own rate, resampled to 48 kHz as the release "
          "does)",
   .is_path = true, .path_filter = "audio,video"},
  {.key = "video", .type = ConfigType::String, .required = false,
   .doc = "Editing: the source clip (read at 24 fps as the release reads "
          "it: each output frame the last source frame at or before it)",
   .is_path = true, .path_filter = "video"},
  {.key = "reference_images", .type = ConfigType::Array, .required = false,
   .doc = "Editing: up to two pictures of what the edit brings in (paths); "
          "none -- the source's first frame"},
  {.key = "reference_timeline", .type = ConfigType::Any, .required = false,
   .doc = "Avatar: reference pictures changing over time -- a JSON file's "
          "path, or the array itself: [{\"start\": 0, \"images\": [up to 3 "
          "paths]}, ...] (a file's relative paths from its folder)"},
  {.key = "duration", .type = ConfigType::Real, .required = false,
   .doc = "seconds: Avatar's clip (a positive multiple of 0.5; default "
          "1), Editing's cut of the source (default: all of it)",
   .def_real = 0.0},
  {.key = "resolution", .type = ConfigType::String, .required = false,
   .doc = "the backbone's area preset (384, 512, 768 a side; 360p 480, "
          "480p 640, 540p 720, 720p 960, 1080p 1440): the clip comes out "
          "at twice it, at the input's aspect",
   .def_str = "512", .extra = kResolutionChoices},
  {.key = "seed", .type = ConfigType::Int, .required = false,
   .doc = "the noise's seed (the backbone's and the refiner's)",
   .def_int = 42},
  {.key = "seed_sequence", .type = ConfigType::String, .required = false,
   .doc = "the seed of each generation: increment (seed + n), randomize, "
          "keep",
   .def_str = "increment", .extra = kSeedSeqChoices},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): T5Gemma's projections on the int8 "
          "GEMM tiers. The backbone and the refiner are int8 as released "
          "(W4A8, W8A8) and run on the matrix cores whatever this says. "
          "Matrix cores only (M5 and later): elsewhere it does nothing. "
          "Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs, in generate-image's words: 'accurate' "
          "(default) quantizes each bf16 weight per call at groups of 64; "
          "'fast' and 'token' HOLD the projections int8 (T5Gemma's 18 GB "
          "of projections in ~9) at a rotated group or per channel; "
          "'token_plain' the same unrotated. Measured on the real encoder "
          "against its reference's bf16 (rows' median): fast ~2x, token "
          "~3.5x, token_plain ~20x -- T5Gemma's hidden states carry "
          "outlier channels one unrotated scale a token cannot hold, so "
          "token_plain is not worth it here",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK on the matrix "
          "cores -- the backbone's attention of the video over every key "
          "(and Editing's source over its own) and the refiner's joint "
          "attention, from 4096 query rows, where it pays. Matrix cores "
          "only (M5 and later): elsewhere it does nothing",
   .def_bool = false},
  {.key = "sage_pv8", .type = ConfigType::Bool, .required = false,
   .doc = "with sage_attn: the P*V in int8 too (P against each row's "
          "running max, V per channel, the sum held in int32)",
   .def_bool = false},
  {.key = "sol_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated attention (LOSSY): Sol-Attn on the backbone's "
          "attention of the video over every key -- whole key blocks "
          "routed during the online softmax, a block not kept stood in "
          "for by its keys' centroid and its values' sum. The history and "
          "the chunk are routed (the chunk's own blocks always exact, "
          "sol_local_radius); the CONDITIONING -- Avatar's references, "
          "audio and caption, Editing's source, references and caption -- "
          "is attended exactly. A call whose keys make fewer than 16 "
          "blocks stays dense, and so does the forward that commits a "
          "chunk to the history (sol_route_commits). On the matrix cores "
          "with sage_attn the "
          "kept blocks run SageAttention's int8. Every GPU; the refiner "
          "(refine_sol_attn) and the backbone's other attentions are "
          "untouched",
   .def_bool = false},
  {.key = "sol_tau", .type = ConfigType::Real, .required = false,
   .doc = "Sol-Attn's routing threshold, in standard deviations of a "
          "query block's proxy scores: HIGHER keeps FEWER blocks (faster, "
          "less accurate)",
   .def_real = 1.0},
  {.key = "sol_tau_steps", .type = ConfigType::String, .required = false,
   .doc = "sol_tau step by step, comma-separated (\"1.0,1.5\"): entry i "
          "for a chunk's denoising step i, the last past the list; "
          "sol_tau when empty",
   .def_str = ""},
  {.key = "sol_dense_layers", .type = ConfigType::Int, .required = false,
   .doc = "the backbone's leading blocks left dense (0 routes every one)",
   .def_int = 1},
  {.key = "sol_dense_steps", .type = ConfigType::Int, .required = false,
   .doc = "each chunk's leading denoising steps left dense (0, default, "
          "routes every step)",
   .def_int = 0},
  {.key = "sol_route_commits", .type = ConfigType::Bool, .required = false,
   .doc = "route the forward that commits a chunk to the history too. "
          "Off (default) it runs dense: every later chunk reads the keys "
          "and values it writes, so a routed commit's error stays in the "
          "history and compounds",
   .def_bool = false},
  {.key = "refine_sol_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated attention (LOSSY): Sol-Attn on the REFINER's "
          "joint attention -- the video's queries routed over every key "
          "(each block's own neighbours exact, sol_local_radius), the "
          "audio's attended dense, the audio's keys exact, and with "
          "refine_sol_exact_reference the window's clean frames too. "
          "sol_key_block, sol_threshold and sol_local_radius are shared "
          "with sol_attn; on the matrix cores with sage_attn the kept "
          "blocks run SageAttention's int8. Every GPU",
   .def_bool = false},
  {.key = "refine_sol_tau", .type = ConfigType::Real, .required = false,
   .doc = "the refiner's Sol-Attn routing threshold (as sol_tau: HIGHER "
          "keeps FEWER blocks)",
   .def_real = 1.0},
  {.key = "refine_sol_dense_layers", .type = ConfigType::Int,
   .required = false,
   .doc = "the refiner's leading blocks left dense (0 routes every one)",
   .def_int = 1},
  {.key = "refine_sol_exact_reference", .type = ConfigType::Bool,
   .required = false,
   .doc = "keep a refine window's clean leading frames (the reference "
          "picture, or the previous window's last frame) exact under "
          "refine_sol_attn, as the audio is",
   .def_bool = true},
  {.key = "sol_key_block", .type = ConfigType::Int, .required = false,
   .doc = "keys one routing block summarises: 32 or 64; 0 (default) "
          "takes 64",
   .def_int = 0},
  {.key = "sol_threshold", .type = ConfigType::String, .required = false,
   .doc = "how the routing estimates a query block's spread: 'diag' "
          "(default) the key centroids' per-channel variance, 'exact' "
          "their covariance (keeps fewer blocks at one tau)",
   .def_str = "diag", .extra = kSolThreshChoices},
  {.key = "sol_local_radius", .type = ConfigType::Int, .required = false,
   .doc = "key blocks either side of a query's own always attended "
          "exactly",
   .def_int = 1},
  {.key = "autotune", .type = ConfigType::Bool,
   .doc = "whether the int8 accurate tier's split-K tuner MEASURES: false "
          "takes the choice believed fastest on this GPU, timing nothing "
          "and reading no kept answer, so a run repeats (accel-keys.h "
          "kAutotune). Default true",
   .def_bool = true},
  {.key = "tensor_parallel", .type = ConfigType::Object, .required = false,
   .doc = "this stage as one RANK of Vidu S3 split across hosts "
          "(generative-models/tensor-parallel.h): {rank, ranks, heads: "
          "[first, end] of the models' 32 -- unsaid, an even split; Pro "
          "takes whole quarters (multiples of 8, the release's own four "
          "ranks), Mini any boundary -- transport: the name a plugin "
          "registered its transport under, params: that transport's own, "
          "passed through; checkpoint_id: true makes each clip's first "
          "exchange its checkpoint's identity, ranks of different "
          "checkpoints failing, stated alike to every rank}. The backbone "
          "and the refiner each hold the rank's share of every block's "
          "heads and the feed-forward rows that follow them (Pro's "
          "experts their slices of those release ranks, its router whole) "
          "and add the other ranks' partial sums through the transport "
          "before each gated residual, one channel a clip. `ffn` is not "
          "read: the feed-forward follows the heads. The conditioning "
          "(T5Gemma, the sound, the VAE encode), the decode and the mark "
          "run whole on every rank, and every rank emits the clip: give "
          "each the same prompt, files, seed and settings"},
  {.key = "watermark", .type = ConfigType::Bool, .required = false,
   .doc = "draw the mark on every frame (default), as the release draws "
          "'AI-generated'. The Vidu S3 licence (V.1.j) forbids removing, "
          "obscuring or altering the AI-generated identifiers on its "
          "outputs except as the licensor or applicable law permits: "
          "turning the mark off, or changing it below, is the operator's "
          "call and responsibility (the stage warns when it is off)",
   .def_bool = true},
  {.key = "watermark_text", .type = ConfigType::String, .required = false,
   .doc = "the mark's text, one line (default the release's "
          "'AI-generated')",
   .def_str = "AI-generated"},
  {.key = "watermark_size", .type = ConfigType::Int, .required = false,
   .doc = "the mark's font size in pixels of the output frame, up to "
          "4096; 0 (default) the release's max(18, width / 32)",
   .def_int = 0},
  {.key = "watermark_opacity", .type = ConfigType::Real, .required = false,
   .doc = "the text's opacity, over 0 and up to 1 (default the release's "
          "0.15); its black shadow at two thirds of it (the release's "
          "0.10)",
   .def_real = 0.15},
  {.key = "watermark_position", .type = ConfigType::String,
   .required = false,
   .doc = "the frame's corner the mark sits in: bottom_right (default, the "
          "release's), bottom_left, top_right, top_left",
   .def_str = "bottom_right", .extra = kWatermarkCorners},
  {.key = "watermark_margin", .type = ConfigType::Int, .required = false,
   .doc = "pixels from the frame's edges to the text's box (default the "
          "release's 10); a clip the mark does not fit is refused before "
          "it is made",
   .def_int = 10},
  // The live-preview keys every generating stage shares
  // (stages/latent-preview.h). The backbone's latent is Wan2.2's,
  // whitened by its statistics: madebyollin's taew2_2 previews it, as it
  // does MAGI-2's.
  {.key = latent_preview::kVaeKey, .type = ConfigType::String,
   .required = false, .doc = latent_preview::kVaeDoc,
   .suggest_db = kModelRegistryDb},
  {.key = latent_preview::kEveryKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kEveryDoc, .def_int = 1},
  {.key = latent_preview::kMaxEdgeKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kMaxEdgeDoc, .def_int = 512},
  {.key = latent_preview::kFramesKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kFramesDoc, .def_int = 0},
  // This stage's own pace beside the cadence: each render decodes the
  // whole clip so far, so a long clip's are thinned.
  {.key = "preview_limit", .type = ConfigType::Int, .required = false,
   .doc = "at most this many previews a clip, the last included, spread "
          "evenly over the backbone's forwards (cut into N equal spans, "
          "one a span); 0, no cap",
   .def_int = 0},
  {.key = "preview_pace", .type = ConfigType::String, .required = false,
   .doc = "`step`: as `preview_every` says; `playback`: besides, none "
          "sooner than the one before takes to play once at 24 fps (its "
          "frames, from when it was offered). The last always",
   .def_str = "step", .extra = kPaceChoices},
};

const PortSpec kIports[] = {
  {.name = "prompt",
   .doc = "optional: a prompt (a string, or {text}) or an object of the "
          "config's keys for one generation; each beat makes a clip",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "frames",
   .doc = "the clip's frames, planar u8 [3, H, W] at 24 fps, marked "
          "'AI-generated' as the release marks them (the `watermark` "
          "keys)",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
  {.name = "audio",
   .doc = "Avatar's soundtrack as the release muxes it: f32 [2, n] at "
          "48 kHz (one frame of silence ahead), a beat a clip",
   .type = &typeid(TensorBeatPayload), .tags = "pcm-samples, audio-pcm",
   .clock_group = 1},
  {.name = "preview",
   .doc = "OPTIONAL live preview while the backbone denoises: planar U8 "
          "RGB [F, 3, H, W], the clip so far -- its committed chunks and "
          "the current one's clean estimate -- at the backbone's size, one "
          "beat a rendered step, decoded by the tiny autoencoder "
          "`preview_vae` names (madebyollin's taew2_2). Push-style "
          "(DropOldest, one consumer): a preview nobody reads is dropped, "
          "never waited for. Unwired, nothing is decoded",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-clip",
   .clock_group = 2},
};
constexpr unsigned kPreviewPort = 2;
// Deep enough that a preview stage's tick picks one up, shallow enough
// that a clip-sized beat nobody reads is not hoarded.
constexpr unsigned kPreviewDepth = 2;
const StageSpec kSpec = {
  .type_name = "vidu-s3-generate",
  .doc       = "Vidu S3 Pro / Mini: a talking avatar from a picture and "
               "its soundtrack, or an edit of a video by an instruction, "
               "at 24 fps (GensPI/Vidu-S3: the backbone -- Pro's MoE or "
               "Mini's dense one -- the 2x refiner, T5Gemma, Wan2.2's VAE "
               "encoder and the LightVAE decoder)",
  .display_name = "Vidu S3 Generate",
  .category  = StageCategory::Generative,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

bool
is_file_(const std::string& p)
{
  std::error_code ec;
  return !p.empty() && fs::is_regular_file(p, ec);
}

bool
is_dir_(const std::string& p)
{
  std::error_code ec;
  return !p.empty() && fs::is_directory(p, ec);
}

FlexData
read_json_(const std::string& path)
{
  std::ifstream f(path);
  if (!f) { return FlexData{}; }
  return FlexData::from_json(f);
}

std::string
str_(const FlexData& o, std::string_view k)
{
  if (!o.is_object()) { return {}; }
  FlexData v = o;
  auto ob = v.as_object();
  if (!ob.contains(k)) { return {}; }
  const FlexData x = ob.at(k);
  return x.is_string() ? std::string(x.as_string("")) : std::string();
}

// The subfolder model_index.json names for a part ("transformer",
// "refiner"), relative to the repository's root; empty where it is not
// available.
std::string
subfolder_(const FlexData& idx, std::string_view part)
{
  if (!idx.is_object()) { return {}; }
  FlexData v = idx;
  auto o = v.as_object();
  if (!o.contains(part)) { return {}; }
  const FlexData p = o.at(part);
  if (!p.is_object()) { return {}; }
  FlexData pv = p;
  auto po = pv.as_object();
  if (po.contains("available") && !po.at("available").as_bool(true)) {
    return {};
  }
  return str_(p, "subfolder");
}

// A picture's EXIF orientation (1 where it states none).
int
orientation_(const std::string& path)
{
  const auto blob = imgmeta::read_exif_blob(path);
  if (blob.empty()) { return 1; }
  FlexData e = imgmeta::parse_exif(blob);
  if (!e.is_object()) { return 1; }
  auto o = e.as_object();
  if (!o.contains("Orientation")) { return 1; }
  const FlexData v = o.at("Orientation");
  const long long n = v.is_int() ? v.as_int(1) : (long long)v.as_uint(1);
  return n >= 1 && n <= 8 ? (int)n : 1;
}

// A picture as planar u8 [C, h, w]: 3 channels, or 4 (`alpha`).
bool
picture_(const FFmpegLibraries* libs, const std::string& path, bool alpha,
         std::vector<std::uint8_t>* px, int* C, int* h, int* w,
         std::string* err)
{
  ImageDecodeOptions opt;
  opt.keep_alpha = alpha;
  std::string e;
  auto t = decode_image_file(libs, path, opt, &e);
  if (!t || t->shape.size() != 3 ||
      t->dtype != TensorBeat::DType::U8) {
    *err = fmt("'{}' did not decode as a picture{}", path,
               e.empty() ? std::string() : ": " + e)();
    return false;
  }
  *C = (int)t->shape[0];
  *h = (int)t->shape[1];
  *w = (int)t->shape[2];
  const std::uint8_t* p = t->as_u8();
  px->assign(p, p + (std::size_t)*C * *h * *w);
  return true;
}

// ffmpeg's fps=24:round=up slot of source frame i (vs::fps24_frames').
long long
slot24_(long long i, double fps)
{
  return (long long)std::ceil((double)i * 24.0 / fps - 1e-9);
}

std::uint64_t
mul_(std::uint64_t a, std::uint64_t b, std::uint64_t c = 1,
     std::uint64_t d = 1)
{
  return a * b * c * d;
}

}  // namespace

struct ViduS3GenerateStage::Models {
  std::shared_ptr<genai::WeightSet> vae_enc_ws, vae_dec_ws;
  std::unique_ptr<genai::MetalViduS3Vae> vae;
  vs::Watermark mark;
};

struct ViduS3GenerateStage::Out {
  std::vector<std::unique_ptr<TensorBeatPayload>> frames;   // u8 [3, H, W]
  int H = 0, W = 0;
  std::vector<float> audio;                         // [2, n] (Avatar)
  std::int64_t audio_n = 0;
};

ViduS3GenerateStage::ViduS3GenerateStage(const SessionContextIntf* s,
                                         std::string id,
                                         std::vector<InEdge> ip,
                                         FlexData cfg)
  : TypedStage<ViduS3GenerateStage>(s, std::move(id), std::move(ip),
                                    std::move(cfg))
{
  allocate_oports(spec().oports.size());
  set_oport_policy(kPreviewPort, {kPreviewDepth, OverrunPolicy::DropOldest});
  // Read as a model-config source reads them (LatentPreviewSpec clamps a
  // negative to 0: refused here by name, as the sources refuse it).
  _preview_spec.vae = attr_str(latent_preview::kVaeKey);
  _preview_spec.every = (int)attr_int(latent_preview::kEveryKey);
  _preview_spec.max_edge = (int)attr_int(latent_preview::kMaxEdgeKey);
  _preview_spec.max_frames = (int)attr_int(latent_preview::kFramesKey);
  if (_preview_spec.every < 0 || _preview_spec.max_edge < 0 ||
      _preview_spec.max_frames < 0) {
    fail_config(fmt(
        "ViduS3GenerateStage('{}'): preview_every, preview_max_edge and "
        "preview_frames must be >= 0 (got {} / {} / {})", this->id(),
        _preview_spec.every, _preview_spec.max_edge,
        _preview_spec.max_frames));
  }
  _preview_limit = (int)attr_int("preview_limit");
  _preview_pace = attr_str("preview_pace");
  if (_preview_limit < 0) {
    fail_config(fmt("ViduS3GenerateStage('{}'): preview_limit must be >= 0 "
                    "(got {})", this->id(), _preview_limit));
  }
  if (_preview_pace != "step" && _preview_pace != "playback") {
    fail_config(fmt("ViduS3GenerateStage('{}'): preview_pace '{}' is not "
                    "step or playback", this->id(), _preview_pace));
  }
  _hf_dir = attr_str("hf_dir");
  _task = attr_str("task");
  _variant = attr_str("variant");
  _text_encoder = attr_str("text_encoder_dir");
  _video_vae = attr_str("video_vae");
  _wav2vec = attr_str("wav2vec_dir");
  _cfg.prompt = attr_str("prompt");
  _cfg.image = attr_str("image");
  _cfg.audio = attr_str("audio");
  _cfg.video = attr_str("video");
  _cfg.duration = attr_real("duration");
  _cfg.resolution = attr_str("resolution");
  _cfg.seed = (std::uint64_t)attr_int("seed");
  _cfg.seed_given = true;
  _cfg.reference_timeline = attr("reference_timeline");
  {
    const FlexData refs = attr("reference_images");
    if (refs.is_array()) {
      for (const FlexData r : refs.as_array()) {
        if (r.is_string()) {
          _cfg.reference_images.emplace_back(r.as_string(""));
        }
      }
    }
  }
  if (_hf_dir.empty()) {
    fail_config(fmt("ViduS3GenerateStage('{}'): `hf_dir` must name the "
                    "Vidu S3 model (GensPI/Vidu-S3-avatar-pro)",
                    this->id()));
    return;
  }
  if (!_task.empty() && _task != "avatar" && _task != "editing") {
    fail_config(fmt("ViduS3GenerateStage('{}'): task '{}' is not avatar "
                    "or editing", this->id(), _task));
    return;
  }
  if (!_variant.empty() && _variant != "pro" && _variant != "mini") {
    fail_config(fmt("ViduS3GenerateStage('{}'): variant '{}' is not pro "
                    "or mini", this->id(), _variant));
    return;
  }
  if (vs::resolution_side(_cfg.resolution) == 0) {
    fail_config(fmt("ViduS3GenerateStage('{}'): resolution '{}' is not "
                    "one of {}", this->id(), _cfg.resolution,
                    vs::resolution_presets()));
    return;
  }
  if (_cfg.duration < 0.0) {
    fail_config(fmt("ViduS3GenerateStage('{}'): duration {} is negative",
                    this->id(), _cfg.duration));
    return;
  }
  SeedSequence q = SeedSequence::kIncrement;
  if (!parse_seed_sequence(attr_str("seed_sequence"), &q)) {
    fail_config(fmt("ViduS3GenerateStage('{}'): seed_sequence '{}' is not "
                    "one of {}", this->id(), attr_str("seed_sequence"),
                    kSeedSequenceChoices));
    return;
  }
  _seed_sequence = (int)q;
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_asked = t == "accurate" || t.empty() ? 0
                : t == "fast"               ? 1
                : t == "token"              ? 2
                : t == "token_plain"        ? 3
                                            : -2;
    if (_i8_asked == -2) {
      fail_config(fmt("ViduS3GenerateStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  _sage_asked = attr_bool("sage_attn") ? (attr_bool("sage_pv8") ? 2 : 1)
                                       : 0;
  // The keys both models' Sol-Attn share.
  genai::sol::Config sol_base;
  if (attr_bool("sol_attn") || attr_bool("refine_sol_attn")) {
    sol_base.enabled = true;
    sol_base.local_radius = (int)std::max<long long>(
        0, attr_int("sol_local_radius"));
    const long long kb = attr_int("sol_key_block");
    if (kb != 0 && kb != 32 && kb != 64) {
      fail_config(fmt("ViduS3GenerateStage('{}'): sol_key_block {} is not "
                      "0, 32 or 64", this->id(), kb));
      return;
    }
    sol_base.key_block = (int)kb;
    if (!genai::sol::parse_threshold(attr_str("sol_threshold"),
                                     &sol_base.thresh)) {
      fail_config(fmt("ViduS3GenerateStage('{}'): sol_threshold '{}' is "
                      "not 'diag' or 'exact'", this->id(),
                      attr_str("sol_threshold")));
      return;
    }
  }
  _rsol = genai::sol::Config{};
  _rsol_exact_reference = attr_bool("refine_sol_exact_reference");
  if (attr_bool("refine_sol_attn")) {
    _rsol = sol_base;
    _rsol.tau = (float)attr_real("refine_sol_tau");
    _rsol.dense_layers = (int)std::max<long long>(
        0, attr_int("refine_sol_dense_layers"));
    if (!(_rsol.tau >= 0.0f) || !std::isfinite(_rsol.tau)) {
      fail_config(fmt("ViduS3GenerateStage('{}'): refine_sol_tau {} is "
                      "not a finite number >= 0", this->id(), _rsol.tau));
      return;
    }
  }
  if (attr_bool("sol_attn")) {
    _sol = sol_base;
    _sol.tau = (float)attr_real("sol_tau");
    _sol.dense_layers = (int)std::max<long long>(0, attr_int(
                                                        "sol_dense_layers"));
    if (!(_sol.tau >= 0.0f) || !std::isfinite(_sol.tau)) {
      fail_config(fmt("ViduS3GenerateStage('{}'): sol_tau {} is not a "
                      "finite number >= 0", this->id(), _sol.tau));
      return;
    }
    _sol_dense_steps = (int)std::max<long long>(0, attr_int(
                                                       "sol_dense_steps"));
    _sol_route_commits = attr_bool("sol_route_commits");
    _sol_tau_steps.clear();
    const std::string ts = attr_str("sol_tau_steps");
    for (std::size_t p0 = 0; p0 < ts.size();) {
      std::size_t p1 = ts.find(',', p0);
      if (p1 == std::string::npos) { p1 = ts.size(); }
      const std::string t = ts.substr(p0, p1 - p0);
      char* end = nullptr;
      const float v = std::strtof(t.c_str(), &end);
      if (t.empty() || end == t.c_str() || !(v >= 0.0f) ||
          !std::isfinite(v)) {
        fail_config(fmt("ViduS3GenerateStage('{}'): sol_tau_steps '{}' is "
                        "not a comma-separated list of numbers >= 0",
                        this->id(), ts));
        return;
      }
      _sol_tau_steps.push_back(v);
      p0 = p1 + 1;
    }
  }
  _autotune = attr_bool("autotune");
  {
    const FlexData tp = attr("tensor_parallel");
    if (tp.is_object()) {
      if (tp.as_object().contains("ffn")) {
        fail_config(fmt("ViduS3GenerateStage('{}'): tensor_parallel: `ffn` "
                        "is not read here -- every feed-forward follows "
                        "the heads; leave it out", this->id()));
        return;
      }
      _tp_cfg = tp;
    } else if (!tp.is_null()) {
      fail_config(fmt("ViduS3GenerateStage('{}'): tensor_parallel is not "
                      "an object", this->id()));
      return;
    }
  }
  _wm_on = attr_bool("watermark");
  auto clamp_ = [](long long v) {
    return (int)std::clamp<long long>(v, -1, 1LL << 24);
  };
  _wm.text = attr_str("watermark_text");
  _wm.size = clamp_(attr_int("watermark_size"));
  _wm.opacity = attr_real("watermark_opacity");
  _wm.margin = clamp_(attr_int("watermark_margin"));
  if (!vs::parse_watermark_corner(attr_str("watermark_position"),
                                  &_wm.corner)) {
    fail_config(fmt("ViduS3GenerateStage('{}'): watermark_position '{}' is "
                    "not one of {}", this->id(),
                    attr_str("watermark_position"), vs::watermark_corners()));
    return;
  }
  std::string we;
  if (_wm_on && !vs::watermark_options_valid(_wm, &we)) {
    fail_config(fmt("ViduS3GenerateStage('{}'): {}", this->id(), we));
    return;
  }
}

ViduS3GenerateStage::~ViduS3GenerateStage() = default;

bool
ViduS3GenerateStage::matrix_cores_() const
{
  auto* sv = session() != nullptr ? session()->services() : nullptr;
  auto* mc = sv != nullptr ? sv->metal_compute() : nullptr;
  return mc != nullptr && mc->supports_matrix_cores();
}

int
ViduS3GenerateStage::i8_tier_() const
{
  return genai::relayvsr::effective_i8_tier(_i8_asked, matrix_cores_());
}

int
ViduS3GenerateStage::sage_() const
{
  return matrix_cores_() ? _sage_asked : 0;
}

void
ViduS3GenerateStage::set_sol_(genai::MetalViduS3Backbone::Options* o) const
{
  o->sol = _sol;
  o->sol_dense_steps = _sol_dense_steps;
  o->sol_route_commits = _sol_route_commits;
  o->sol_tau_steps = _sol_tau_steps;
}

bool
ViduS3GenerateStage::tp_share_(const Paths& p, genai::TpShare* out,
                               std::string* err) const
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = why; }
    return false;
  };
  *out = {};
  if (!_tp_cfg.is_object()) { return true; }
  vs::Config cfg;
  std::string e;
  if (!vs::config_from_dir(p.backbone, &cfg, &e)) {
    return fail(fmt("the backbone '{}': {}", p.backbone, e)());
  }
  if (cfg.head_dim != 128) {
    return fail("the backbone's heads are not 128 wide: it does not split");
  }
  genai::TpShare sh;
  if (!genai::TpShare::from_flex(_tp_cfg, cfg.heads, cfg.heads, &sh, &e)) {
    return fail(e);
  }
  if (!sh.active()) { return true; }   // one rank: the whole model
  vs::TpCut bc;
  if (!genai::MetalViduS3Backbone::cut_of(p.backbone, sh, &bc, &e)) {
    return fail(e);
  }
  vs::RefinerConfig rc;
  if (!vs::refiner_config_from_dir(p.refiner, &rc, &e)) {
    return fail(fmt("the refiner '{}': {}", p.refiner, e)());
  }
  vs::TpCut rcut;
  if (rc.head_dim != 128 || !vs::cut_of(sh, rc.heads, false, &rcut, &e)) {
    return fail(e.empty() ? "the refiner's heads are not 128 wide: it does "
                            "not split"
                          : "the refiner: " + e);
  }
  *out = sh;
  return true;
}

genai::vidu_s3::TpCut
ViduS3GenerateStage::refiner_cut_(const Paths& p, const genai::TpShare& sh)
{
  vs::TpCut c;
  if (!sh.active()) { return c; }
  vs::RefinerConfig rc;
  if (!vs::refiner_config_from_dir(p.refiner, &rc, nullptr) ||
      !vs::cut_of(sh, rc.heads, false, &c, nullptr)) {
    return vs::TpCut{};
  }
  return c;
}

std::shared_ptr<genai::TpChannel>
ViduS3GenerateStage::open_tp_channel_(const genai::TpShare& share,
                                      std::string* err) const
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = why; }
    return std::shared_ptr<genai::TpChannel>();
  };
  if (!share.active() || !_tp_cfg.is_object()) {
    return fail("this stage is not a rank");
  }
  const auto o = _tp_cfg.as_object();   // a view: `_tp_cfg` owns it
  const std::string tname =
      o.contains("transport") ? std::string(o.at("transport").as_string(""))
                              : std::string();
  genai::TpTransport* tr = genai::find_tp_transport(tname);
  if (tr == nullptr) {
    return fail(fmt("no transport named '{}' -- a plugin registers it",
                    tname)());
  }
  const FlexData params = o.contains("params") ? o.at("params") : FlexData();
  // The transport is a plugin's: an exception is its refusal.
  std::string terr;
  std::shared_ptr<genai::TpChannel> ch;
  try {
    ch = tr->open(params, share, &terr);
  } catch (const std::exception& x) {
    ch.reset();
    terr = std::string("it threw: ") + x.what();
  } catch (...) {
    ch.reset();
    terr = "it threw";
  }
  if (!ch) { return fail(fmt("transport '{}': {}", tname, terr)()); }
  return ch;
}

ViduS3GenerateStage::TestHooks&
ViduS3GenerateStage::test_hooks()
{
  static TestHooks h;
  return h;
}

const StageSpec&
ViduS3GenerateStage::spec() const noexcept
{
  return kSpec;
}

std::string
ViduS3GenerateStage::label_(const char* what) const
{
  return fmt("vidu-s3:{}:{}", this->id(), what)();
}

bool
ViduS3GenerateStage::paths(Paths* out, std::string* err) const
{
  std::string e;
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  Paths p;
  const std::string hf = resolve_model(session(), _hf_dir).dir;
  // A task's folder (its model_index.json names the task), or the
  // repository's root (its own names the pipeline, or none is there).
  const std::string own = (fs::path(hf) / "model_index.json").string();
  const std::string own_cls =
      is_file_(own) ? str_(read_json_(own), "_class_name") : std::string();
  if (own_cls == "ViduS3AvatarTask" || own_cls == "ViduS3EditingTask") {
    p.task_dir = hf;
    p.root = fs::path(hf).parent_path().string();
  } else if (is_dir_(hf) && (own_cls.empty() || own_cls == "ViduS3Pipeline")) {
    p.root = hf;
    // A task folder at the root: <task>-<variant>, the variant asked or
    // Pro where both are there.
    auto has = [&](const std::string& t, const std::string& v) {
      return is_dir_((fs::path(hf) / (t + "-" + v)).string());
    };
    auto variant_of = [&](const std::string& t) {
      if (!_variant.empty()) { return _variant; }
      return has(t, "pro") || !has(t, "mini") ? std::string("pro")
                                              : std::string("mini");
    };
    std::string t = _task;
    const bool av = has("avatar", variant_of("avatar"));
    const bool ed = has("editing", variant_of("editing"));
    if (t.empty()) {
      if (av == ed) {
        return fail(fmt("'{}' holds {} -- `task` must say avatar or "
                        "editing", hf,
                        av ? "both tasks" : "no Vidu S3 task folder")());
      }
      t = av ? "avatar" : "editing";
    }
    p.task_dir = (fs::path(hf) / (t + "-" + variant_of(t))).string();
  } else {
    return fail(fmt("`hf_dir` '{}' is not a Vidu S3 model", _hf_dir)());
  }
  const FlexData idx =
      read_json_((fs::path(p.task_dir) / "model_index.json").string());
  const std::string cls = str_(idx, "_class_name");
  if (cls == "ViduS3AvatarTask") {
    p.task = "avatar";
  } else if (cls == "ViduS3EditingTask") {
    p.task = "editing";
  } else {
    return fail(fmt("'{}' is not a Vidu S3 task (its model_index.json "
                    "names '{}')", p.task_dir, cls)());
  }
  if (!_task.empty() && _task != p.task) {
    return fail(fmt("'{}' is Vidu S3's {} task, not {}", p.task_dir,
                    p.task, _task)());
  }
  p.variant = str_(idx, "variant");
  if (p.variant != "pro" && p.variant != "mini") {
    return fail(fmt("'{}' is Vidu S3 variant '{}' -- this port runs Pro "
                    "and Mini", p.task_dir, p.variant)());
  }
  if (!_variant.empty() && _variant != p.variant) {
    return fail(fmt("'{}' is Vidu S3 {}'s {}, not {}", p.task_dir,
                    p.task, p.variant, _variant)());
  }
  const std::string bb = subfolder_(idx, "transformer");
  const std::string rf = subfolder_(idx, "refiner");
  p.backbone = (fs::path(p.root) / bb).string();
  p.refiner = (fs::path(p.root) / rf).string();
  if (bb.empty() || !is_dir_(p.backbone)) {
    return fail(fmt("'{}': the backbone ('{}') is not there", p.task_dir,
                    bb)());
  }
  if (rf.empty() || !is_dir_(p.refiner)) {
    return fail(fmt("'{}': the refiner ('{}') is not there", p.task_dir,
                    rf)());
  }
  p.lightvae = (fs::path(p.root) / "lightvae" / "decoder.safetensors")
                   .string();
  if (!is_file_(p.lightvae)) {
    return fail(fmt("'{}': lightvae/decoder.safetensors is not there",
                    p.root)());
  }
  // The shared components: a key or a path; a folder of the root's
  // first, where one was put there.
  auto comp = [&](const std::string& key, const char* sub) {
    const std::string local = (fs::path(p.root) / sub).string();
    if (is_dir_(local)) { return local; }
    return resolve_model(session(), key).dir;
  };
  p.text_encoder = comp(_text_encoder, "text_encoder");
  if (!is_file_((fs::path(p.text_encoder) / "config.json").string())) {
    return fail(fmt("the text encoder '{}' (T5Gemma) is not there -- "
                    "google/t5gemma-9b-9b-prefixlm-it is gated: accept its "
                    "terms on Hugging Face and fetch it",
                    p.text_encoder)());
  }
  {
    std::string v = comp(_video_vae, "video_vae");
    if (is_dir_(v)) { v = (fs::path(v) / "Wan2.2_VAE.pth").string(); }
    if (!is_file_(v)) {
      return fail(fmt("the video VAE '{}' (Wan2.2_VAE.pth) is not there",
                      v)());
    }
    p.video_vae = v;
  }
  if (p.task == "avatar") {
    p.audio_vae = (fs::path(p.root) / "audio_vae").string();
    if (!is_file_((fs::path(p.audio_vae) / "config.json").string())) {
      return fail(fmt("'{}': audio_vae/ is not there", p.root)());
    }
    p.wav2vec = comp(_wav2vec, "wav2vec");
    if (!is_dir_(p.wav2vec)) {
      return fail(fmt("the speech encoder '{}' (wav2vec2-base-960h) is "
                      "not there", p.wav2vec)());
    }
  }
  if (out != nullptr) { *out = std::move(p); }
  return true;
}

ViduS3GenerateStage::Request
ViduS3GenerateStage::request_(const FlexData* beat) const
{
  Request r = _cfg;
  if (beat == nullptr) {
    r.prompt_value = FlexData::make_string(r.prompt);
    return r;
  }
  if (beat->is_string()) {
    r.prompt = std::string(beat->as_string(""));
    r.prompt_value = *beat;
    return r;
  }
  if (!beat->is_object()) {
    r.prompt_value = FlexData::make_string(r.prompt);
    return r;
  }
  FlexData b = *beat;
  auto o = b.as_object();
  auto take = [&](std::string_view k, std::string* dst) {
    if (o.contains(k) && o.at(k).is_string()) {
      *dst = std::string(o.at(k).as_string(""));
    }
  };
  r.prompt_value = FlexData::make_string(r.prompt);
  for (std::string_view k : {std::string_view("prompt"), beat::kText}) {
    if (!o.contains(k)) { continue; }
    const FlexData v = o.at(k);
    r.prompt_value = v;
    r.prompt = v.is_string() ? std::string(v.as_string("")) : std::string();
    break;
  }
  take("image", &r.image);
  take("audio", &r.audio);
  take("video", &r.video);
  take("resolution", &r.resolution);
  if (o.contains("duration")) {
    const FlexData d = o.at("duration");
    r.duration = d.is_int() ? (double)d.as_int(0) : d.as_real(r.duration);
  }
  if (o.contains("seed")) {
    r.seed = (std::uint64_t)o.at("seed").as_int((long long)r.seed);
    r.seed_given = true;
  }
  if (o.contains("reference_images") &&
      o.at("reference_images").is_array()) {
    r.reference_images.clear();
    const FlexData refs = o.at("reference_images");
    for (const FlexData x : refs.as_array()) {
      if (x.is_string()) { r.reference_images.emplace_back(x.as_string("")); }
    }
  }
  if (o.contains("reference_timeline")) {
    r.reference_timeline = o.at("reference_timeline");
  }
  return r;
}

// ---- the plan ---------------------------------------------------------------

namespace {

// A reference timeline as its value and the folder its paths are
// relative to (a file's), or a refusal.
bool
timeline_value_(const FlexData& v, FlexData* out, std::string* base,
                std::string* err)
{
  base->clear();
  if (v.is_null()) {
    *out = FlexData{};
    return true;
  }
  if (v.is_string()) {
    const std::string path(v.as_string(""));
    if (path.empty()) {
      *out = FlexData{};
      return true;
    }
    if (!path.empty() && (path[0] == '[' || path[0] == '{')) {
      *out = FlexData::from_json(path);
      return true;
    }
    *out = read_json_(path);
    if (out->is_null()) {
      *err = fmt("the reference timeline '{}' did not read as JSON",
                 path)();
      return false;
    }
    *base = fs::path(path).parent_path().string();
    return true;
  }
  *out = v;
  return true;
}

}  // namespace

ViduS3GenerateStage::Shape
ViduS3GenerateStage::plan_shape_(const Paths& p) const
{
  Shape s;
  const bool avatar = p.task == "avatar";
  const int side = std::max(vs::resolution_side(_cfg.resolution), 16);
  const FFmpegLibraries* libs =
      session()->services() != nullptr ? session()->services()
                                             ->ffmpeg_libraries()
                                       : nullptr;
  int hp = side, wp = side;
  s.duration = _cfg.duration > 0.0 ? _cfg.duration : 1.0;
  if (avatar) {
    int W0 = 0, H0 = 0;
    std::string e;
    if (libs != nullptr && !_cfg.image.empty() &&
        probe_image_size(libs, _cfg.image, &W0, &H0, &e) && W0 > 0 &&
        H0 > 0) {
      vs::avatar_resolution(side, W0, H0, &hp, &wp);
    }
    s.frames = vs::frames_for_duration(s.duration);
    if (s.frames == 0) { s.frames = kFps + 1; }
    s.chunks = vs::avatar_chunks(s.duration);
    // The widest reference change: up to three pictures at twice the
    // preset's area each (load_avatar_reference's bound).
    FlexData tl;
    std::string base, e2;
    std::vector<vs::ReferenceChange> ch;
    if (timeline_value_(_cfg.reference_timeline, &tl, &base, &e2) &&
        !tl.is_null() &&
        vs::parse_reference_timeline(tl, base, s.duration, &ch, &e2)) {
      for (const auto& c : ch) {
        s.ref_tokens = std::max(
            s.ref_tokens, (int)c.images.size() * 2 * side * side / 256);
      }
    }
  } else {
    std::string e;
    double fps = 24.0, secs = 10.0;
    if (libs != nullptr && !_cfg.video.empty()) {
      if (auto pr = probe_media_file(libs, _cfg.video, &e);
          pr && pr->has_video && pr->width > 0 && pr->height > 0) {
        vs::editing_resolution(side, pr->width, pr->height, &hp, &wp);
        s.src_w = pr->width;
        s.src_h = pr->height;
        if (pr->fps > 0.0) { fps = pr->fps; }
        if (pr->duration_seconds > 0.0) { secs = pr->duration_seconds; }
      }
    }
    (void)fps;
    const int whole = std::max(1, (int)std::ceil(secs * kFps));
    s.frames = _cfg.duration > 0.0
                   ? std::max(1, (int)vs::py_round(_cfg.duration * kFps))
                   : whole;
    s.frames = std::min(s.frames, whole);
    s.inference = vs::editing_inference_frames(s.frames);
    s.chunks = 1 + (s.inference - 1) / 4;
    s.duration = (double)s.frames / kFps;
    const int refs =
        std::max(1, std::min(2, (int)_cfg.reference_images.size()));
    s.ref_tokens = refs * (hp / 16) * (wp / 16);
  }
  s.h = hp / 16;
  s.w = wp / 16;
  s.caption_tokens = kPlanCaption;
  return s;
}

std::uint64_t
ViduS3GenerateStage::condition_bytes_(const Paths& p, const Shape& s) const
{
  const bool avatar = p.task == "avatar";
  const int hp = 16 * s.h, wp = 16 * s.w;
  std::uint64_t text = 0;
  genai::MetalViduS3TextEncoder::Config tc;
  if (genai::MetalViduS3TextEncoder::config_from_dir(p.text_encoder, &tc,
                                                     nullptr)) {
    text = genai::MetalViduS3TextEncoder::scratch_bytes(
        tc, s.caption_tokens, i8_tier_(), _autotune);
  }
  std::uint64_t pictures = 0, audio = 0;
  if (avatar) {
    // The picture's encode at twice its size (the refiner's reference),
    // the picture at both sizes in f32, and the soundtrack's encode.
    pictures = genai::MetalViduS3Vae::encode_scratch_bytes(2 * hp, 2 * wp) +
               mul_(3, hp, wp, 4) * 5;
    const std::uint64_t pcm =
        mul_(2, (std::uint64_t)(kAudioRate * s.duration) + kAudioRate, 4);
    audio = genai::ViduS3AudioEncoder::working_bytes(s.duration) + 4 * pcm;
  } else {
    // The source's frames decoded at their size (1080p where the plan
    // could not probe it) and a chunk of four frames in f32 beside the
    // encode.
    const std::uint64_t sw = s.src_w > 0 ? s.src_w : 1920;
    const std::uint64_t sh = s.src_h > 0 ? s.src_h : 1088;
    pictures = genai::MetalViduS3Vae::encode_scratch_bytes(hp, wp) +
               mul_(3, 4, hp, wp) * 4 + mul_(3, hp, wp, 4) +
               mul_(s.frames, 3, sw, sh);
  }
  return std::max({text, pictures, audio});
}

std::uint64_t
ViduS3GenerateStage::denoise_bytes_(const Paths& p, const Shape& s) const
{
  vs::Config cfg;
  if (!vs::config_from_dir(p.backbone, &cfg, nullptr)) { return 0; }
  genai::MetalViduS3Backbone::Options opt;
  opt.times = vs::schedule_times(cfg.avatar());
  opt.sage = sage_();
  set_sol_(&opt);
  (void)tp_share_(p, &opt.tp, nullptr);   // a rank's: its share's run
  genai::MetalViduS3Backbone::RunShape rs;
  rs.grid_h = s.h;
  rs.grid_w = s.w;
  rs.caption_tokens = s.caption_tokens;
  rs.ref_tokens = s.ref_tokens;
  const std::uint64_t run =
      genai::MetalViduS3Backbone::run_bytes(p.backbone, cfg, opt, rs);
  // The conditioning and the chunks the denoise makes, on the host.
  const std::uint64_t lat_frames = 1 + 4 * (std::uint64_t)s.chunks;
  const std::uint64_t host =
      mul_(s.caption_tokens, cfg.text_dim, 4) +
      mul_(cfg.dac_ch + cfg.speech_ch,
           genai::ViduS3AudioEncoder::tokens(s.duration) + 8, 4) +
      mul_(cfg.video_ch, lat_frames, s.h, s.w) * 4 * 3 +
      mul_(cfg.video_ch, 4, s.h, s.w) * 4 * 2;   // the hr reference
  return run + host;
}

std::uint64_t
ViduS3GenerateStage::decode_bytes_(const Paths& p, const Shape& s) const
{
  vs::RefinerConfig rc;
  if (!vs::refiner_config_from_dir(p.refiner, &rc, nullptr)) { return 0; }
  genai::TpShare sh;
  (void)tp_share_(p, &sh, nullptr);
  const std::uint64_t run =
      genai::MetalViduS3Refiner::run_bytes(rc, s.h, s.w, sage_(), _rsol,
                                           refiner_cut_(p, sh)) +
      genai::MetalViduS3Vae::decode_scratch_bytes(2 * s.h, 2 * s.w) +
      genai::MetalViduS3Vae::encode_scratch_bytes(32 * s.h, 32 * s.w);
  // The clip's frames, u8, held until the refine is done; a window's in
  // f32 as they are decoded; the chunks.
  const std::uint64_t H = 32 * (std::uint64_t)s.h, W = 32 * (std::uint64_t)s.w;
  const std::uint64_t lat_frames = 1 + 4 * (std::uint64_t)s.chunks;
  const std::uint64_t host = mul_(s.frames + 8, 3, H, W) +
                             mul_(3, 2 * kFps, H, W) * 4 +
                             mul_(rc.video_ch, lat_frames, s.h, s.w) * 4 * 2;
  return run + host;
}

std::uint64_t
ViduS3GenerateStage::booked_bytes(const char* phase) const
{
  auto* mgr = session()->services() != nullptr
                  ? session()->services()->generative_model_manager()
                  : nullptr;
  if (mgr == nullptr) { return 0; }
  (void)phase;
  std::vector<std::pair<std::string, std::size_t>> by;
  mgr->phase_peak(&by);
  for (const auto& [ph, b] : by) {
    if (ph == phase) { return b; }
  }
  return 0;
}

std::vector<ResourceClaim>
ViduS3GenerateStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  Paths p;
  if (!paths(&p)) { return out; }
  const bool avatar = p.task == "avatar";
  auto held = [&](std::vector<ResourceClaim> cs, std::uint64_t b) {
    for (auto& c : cs) {
      if (b != 0) {
        bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                         (std::int64_t)b);
      }
      out.push_back(std::move(c));
    }
  };
  // The condition phase: T5Gemma's encoder (held in f32 / bf16 as it
  // loads), Avatar's DAC and wav2vec2 (as stored).
  {
    genai::MetalViduS3TextEncoder::Config tc;
    std::uint64_t b = 0;
    if (genai::MetalViduS3TextEncoder::config_from_dir(p.text_encoder, &tc,
                                                       nullptr)) {
      b = genai::MetalViduS3TextEncoder::weight_bytes(tc, i8_tier_());
    }
    held(model_memory::weight_claims_in_phase({p.text_encoder},
                                              model_memory::kPhaseCondition),
         b);
  }
  if (avatar) {
    held(model_memory::weight_claims_in_phase({p.audio_vae, p.wav2vec},
                                              model_memory::kPhaseCondition),
         0);
  }
  // The VAE all run: its encoder in the condition and the refine (each
  // window's last frame encoded again), its decoder in the refine. Held
  // in f16: a fraction of Wan2.2_VAE.pth's f32 encoder AND decoder.
  held(model_memory::weight_claims({p.video_vae}),
       genai::MetalViduS3Vae::weight_bytes(p.video_vae, ""));
  held(model_memory::weight_claims({p.lightvae}),
       genai::MetalViduS3Vae::weight_bytes("", p.lightvae));
  // A RANK books its share of both models (a share that does not fit
  // books the whole model: the launch refuses it).
  genai::TpShare sh;
  (void)tp_share_(p, &sh, nullptr);
  // The backbone in the denoise, at its trunk and two expert slots
  // (its floor); how many MoE blocks keep their experts is its load's.
  // Mini's has no experts: held whole, at its trunk (the AdaLN weights
  // on disk become tables of a few hundred KB).
  {
    const std::uint64_t eb =
        genai::MetalViduS3Backbone::expert_block_bytes(p.backbone, sh);
    const std::uint64_t trunk =
        genai::MetalViduS3Backbone::trunk_bytes(p.backbone, 0, sh);
    const bool moe = genai::MetalViduS3Backbone::moe_blocks(p.backbone) > 0;
    ResourceClaim c = model_memory::weight_claim_streamable(
        p.backbone, trunk + (moe ? 2 * eb : 0));
    c.phase = std::string(model_memory::kPhaseDenoise);
    if (!moe) {
      bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                       (std::int64_t)trunk);
    }
    out.push_back(std::move(c));
  }
  // The refiner in the decode (int8, held as stored; a rank its share).
  {
    std::uint64_t b = 0;
    vs::RefinerConfig rc;
    if (sh.active() &&
        vs::refiner_config_from_dir(p.refiner, &rc, nullptr)) {
      b = genai::MetalViduS3Refiner::weight_bytes(p.refiner, rc,
                                                  refiner_cut_(p, sh));
    }
    held(model_memory::weight_claims_in_phase({p.refiner},
                                              model_memory::kPhaseDecode),
         b);
  }
  const Shape s = plan_shape_(p);
  for (auto& c : model_memory::scratch_claims(
           label_("condition"), condition_bytes_(p, s),
           model_memory::kPhaseCondition)) {
    out.push_back(std::move(c));
  }
  for (auto& c : model_memory::scratch_claims(
           label_("denoise"), denoise_bytes_(p, s),
           model_memory::kPhaseDenoise)) {
    out.push_back(std::move(c));
  }
  for (auto& c : model_memory::scratch_claims(
           label_("decode"), decode_bytes_(p, s),
           model_memory::kPhaseDecode)) {
    out.push_back(std::move(c));
  }
  for (auto& c : preview_claims_(p, s)) { out.push_back(std::move(c)); }
  return out;
}

std::vector<ResourceClaim>
ViduS3GenerateStage::preview_claims_(const Paths& p, const Shape& s) const
{
  if (!_preview_spec.enabled() || s.w <= 0 || s.h <= 0) { return {}; }
  // The backbone's latent covers the clip's frames (Avatar: 1 + 6d
  // latents, 24d + 1 frames) -- Editing's its inference frames, the
  // source padded to 9 at least.
  const int frames = p.task == "avatar" ? s.frames
                                        : std::max(s.frames, s.inference);
  if (frames <= 0) { return {}; }
  // The TAE and its decode in the denoise, at the backbone's size: the
  // grid's latent cells are 16 pixels a side.
  std::vector<ResourceClaim> out = latent_preview_claims(
      session(), this->id(), _preview_spec,
      genai::MetalTaeDecoder::Trim::kLeading, 16 * s.w, 16 * s.h, frames);
  if (out.empty()) { return out; }   // no TAE: nothing is rendered
  // And the clip so far on the host, f32 at the TAE's input, up to three
  // at once: the one being laid out, the one in the mailbox, the one
  // rendering (an Editing 1080p backbone: ~94 MB each).
  vs::Config cfg;
  const int C = vs::config_from_dir(p.backbone, &cfg, nullptr)
                    ? cfg.video_ch
                    : 48;
  const std::uint64_t latent = (std::uint64_t)C * (((frames + 3) / 4)) *
                               (std::uint64_t)s.w * (std::uint64_t)s.h * 4;
  for (auto& c : model_memory::scratch_claims(
           fmt("{}-preview-latent", this->id())(), 3 * latent,
           model_memory::kPhaseDenoise)) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
ViduS3GenerateStage::declare_memory() const
{
  StageMemory m;
  Paths p;
  if (!paths(&p)) { return m; }
  genai::MetalViduS3TextEncoder::Config tc;
  if (genai::MetalViduS3TextEncoder::config_from_dir(p.text_encoder, &tc,
                                                     nullptr)) {
    m.hold(p.text_encoder,
           genai::MetalViduS3TextEncoder::weight_bytes(tc, i8_tier_()), 0,
           true);
  }
  m.hold(p.video_vae, genai::MetalViduS3Vae::weight_bytes(p.video_vae, ""));
  m.hold(p.lightvae, genai::MetalViduS3Vae::weight_bytes("", p.lightvae));
  genai::TpShare sh;
  (void)tp_share_(p, &sh, nullptr);
  const std::uint64_t eb =
      genai::MetalViduS3Backbone::expert_block_bytes(p.backbone, sh);
  const int moe = genai::MetalViduS3Backbone::moe_blocks(p.backbone);
  const std::uint64_t trunk =
      genai::MetalViduS3Backbone::trunk_bytes(p.backbone, 0, sh);
  m.hold(p.backbone, trunk + (std::uint64_t)moe * eb,
         trunk + (moe > 0 ? 2 * eb : 0), true);
  // The refiner, as its load holds it (a rank's share).
  {
    vs::RefinerConfig rc;
    if (vs::refiner_config_from_dir(p.refiner, &rc, nullptr)) {
      m.hold(p.refiner, genai::MetalViduS3Refiner::weight_bytes(
                            p.refiner, rc, refiner_cut_(p, sh)));
    }
  }
  const Shape s = plan_shape_(p);
  m.scratch = std::max({condition_bytes_(p, s), denoise_bytes_(p, s),
                        decode_bytes_(p, s)});
  return m;
}

void
ViduS3GenerateStage::revise_(const Paths& p, const Shape& s)
{
  auto* mgr = session()->services()->generative_model_manager();
  if (mgr == nullptr) { return; }
  mgr->revise_scratch(label_("condition"), condition_bytes_(p, s));
  mgr->revise_scratch(label_("denoise"), denoise_bytes_(p, s));
  mgr->revise_scratch(label_("decode"), decode_bytes_(p, s));
  // The preview's arenas at this request's shape (the plan booked them
  // at the config's): each scratch claim's label and bytes, as booked.
  for (const auto& c : preview_claims_(p, s)) {
    std::string label;
    std::size_t bytes = 0;
    if (c.kind == model_memory::kScratchKind &&
        model_memory::scratch_key_parts(c.key, &label, &bytes) &&
        bytes > 0) {
      mgr->revise_scratch(label, bytes);
    }
  }
}

void
ViduS3GenerateStage::drop_(const std::string& dir)
{
  const auto t0 = std::chrono::steady_clock::now();
  struct Add {
    double& s;
    std::chrono::steady_clock::time_point t0;
    ~Add()
    {
      s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         t0)
               .count();
    }
  } add{_drop_s, t0};
  auto* sv = session()->services();
  if (auto* mgr = sv->generative_model_manager()) {
    mgr->drop_weights(dir);
    mgr->note_phase_released(dir);
  }
  if (auto* mc = sv->metal_compute()) { (void)mc->memory_budget_settled(); }
}

Job
ViduS3GenerateStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  if (!_wm_on) {
    session()->warn(fmt(
        "ViduS3GenerateStage('{}'): `watermark` is false -- the frames go "
        "out WITHOUT the 'AI-generated' mark. The Vidu S3 licence (V.1.j) "
        "forbids removing the AI-generated identifiers on its outputs "
        "except as the licensor or applicable law permits",
        this->id()));
  }
  // A RANK: its share and its transport, checked before anything loads.
  // The channel is opened per clip (generate_), not here: the link must
  // not outlive one.
  if (_tp_cfg.is_object()) {
    Paths p;
    std::string e;
    genai::TpShare sh;
    if (!paths(&p, &e) || !tp_share_(p, &sh, &e)) {
      session()->error(fmt("ViduS3GenerateStage('{}'): tensor_parallel: {}",
                           this->id(), e));
      co_return;
    }
    const auto o = _tp_cfg.as_object();   // a view: `_tp_cfg` owns it
    const std::string tname =
        o.contains("transport")
            ? std::string(o.at("transport").as_string(""))
            : std::string();
    if (sh.active() && genai::find_tp_transport(tname) == nullptr) {
      session()->error(fmt("ViduS3GenerateStage('{}'): tensor_parallel: no "
                           "transport named '{}' -- a plugin registers it",
                           this->id(), tname));
      co_return;
    }
    if (sh.active()) {
      session()->info(fmt(
          "ViduS3GenerateStage('{}'): rank {} of {}: heads [{}, {}) of {} "
          "of the {} {} backbone and of the refiner, through '{}' (a "
          "channel each clip)", this->id(), sh.rank, sh.ranks, sh.head0,
          sh.head1, sh.n_heads, p.task, p.variant, tname));
    }
  }
  co_return;
}

void
ViduS3GenerateStage::reset_run_state()
{
  _generation = 0;
  _done = false;
  _retained = 0;
}

// ---- one generation ---------------------------------------------------------

bool
ViduS3GenerateStage::generate_(RuntimeContext& ctx, const Paths& p,
                               const Request& rq, std::uint64_t seed,
                               Out* out, std::string* err)
{
  auto* sv = session()->services();
  auto* mc = sv->metal_compute();
  const FFmpegLibraries* libs = sv->ffmpeg_libraries();
  auto* mgr = sv->generative_model_manager();
  if (mc == nullptr || libs == nullptr) {
    *err = "Vidu S3 needs the GPU and FFmpeg";
    return false;
  }
  auto stop = [&ctx]() { return ctx.stop_requested(); };
  const bool avatar = p.task == "avatar";
  const int side = vs::resolution_side(rq.resolution);
  if (side == 0) {
    *err = fmt("resolution '{}' is not one of {}", rq.resolution,
               vs::resolution_presets())();
    return false;
  }
  // A RANK: its share of both models (checked at initialize; checked
  // again here, as the files may have changed under the stage).
  genai::TpShare share;
  if (!tp_share_(p, &share, err)) {
    *err = "tensor_parallel: " + *err;
    return false;
  }
  _tp_exchanges = 0;
  std::shared_ptr<genai::TpChannel> tp_ch;   // this clip's
  std::uint64_t tp_seq = 0;
  const TestHooks& hooks = test_hooks();
  auto phase = [&hooks](const char* ph) {
    if (hooks.phase) { hooks.phase(ph); }
  };
  phase("condition");
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  auto secs = [](Clock::time_point a) {
    return std::chrono::duration<double>(Clock::now() - a).count();
  };
  // THE REPORT: each part's seconds and the GPU FLOPs its model counted
  // (flops 0 and `host`: the CPU's, not metered), logged at the end with
  // the meter's own total over the run.
  struct Item {
    std::string name;
    double s = 0.0;
    std::uint64_t flops = 0;
    bool host = false;
  };
  std::vector<Item> items;
  auto note = [&](const std::string& name, double from, std::uint64_t fl,
                  bool host = false) {
    items.push_back({name, secs(t0) - from, fl, host});
  };
  const std::uint64_t meter0 =
      perf_flops::available() ? perf_flops::totals(perf_flops::kGpu).flops
                              : 0;
  _drop_s = 0.0;

  // The VAE, kept across generations (its claim is the run's).
  if (!_m) {
    _m = std::make_unique<Models>();
    _m->mark.set_options(_wm);
  }
  if (!_m->vae) {
    const double ta = secs(t0);
    _m->vae_enc_ws = genai::open_weight_set(p.video_vae, session());
    _m->vae_dec_ws = genai::open_weight_set(p.lightvae, session());
    std::string e;
    _m->vae = genai::MetalViduS3Vae::load(_m->vae_enc_ws, _m->vae_dec_ws, mc,
                                          &e);
    if (!_m->vae) {
      *err = fmt("the VAE did not load: {}", e)();
      _m->vae_enc_ws.reset();
      _m->vae_dec_ws.reset();
      return false;
    }
    note("VAE load", ta, 0);
  }
  genai::MetalViduS3Vae& vae = *_m->vae;
  constexpr int C = genai::MetalViduS3Vae::kLatent;

  // ---- the pictures (and Editing's source) --------------------------------
  Shape s;
  int hp = 0, wp = 0;                    // the backbone grid's pixels
  std::vector<float> head, hr_ref;       // Avatar: [C, h, w], [C, 2h, 2w]
  std::vector<float> source;             // Editing: [C, T, h, w]
  int source_frames = 0;
  std::vector<std::vector<float>> ref_lat;   // every reference's latent
  std::vector<std::array<int, 2>> ref_grid;
  std::map<std::string, int> ref_of;         // Avatar: path -> latent
  std::vector<vs::ReferenceChange> changes;  // Avatar's timeline
  std::vector<int> editing_refs;             // Editing's latents

  auto encode_ref = [&](const std::string& path, bool editing,
                        std::string* e) -> int {
    std::vector<std::uint8_t> px;
    int Cc = 0, h0 = 0, w0 = 0;
    if (!picture_(libs, path, editing, &px, &Cc, &h0, &w0, e)) { return -1; }
    vs::exif_transpose(&px, Cc, &h0, &w0, orientation_(path));
    if (Cc == 4) {
      std::vector<std::uint8_t> rgb((std::size_t)3 * h0 * w0);
      vs::composite_on_white(px.data(), h0, w0, rgb.data());
      px = std::move(rgb);
    }
    int rh = 0, rw = 0;
    if (editing) {
      vs::editing_resolution(side, w0, h0, &rh, &rw);
    } else {
      vs::model_resolution(w0, h0, side, &rh, &rw);
      if ((long long)rh * rw > 2LL * side * side) {
        *e = fmt("Avatar reference image aspect ratio cannot fit the "
                 "Backbone grid: {}", path)();
        return -1;
      }
    }
    std::vector<std::uint8_t> r((std::size_t)3 * rh * rw);
    vs::pil_resize_u8(px.data(), 3, h0, w0, r.data(), rh, rw,
                      vs::PilFilter::kBilinear);
    std::vector<float> f(r.size());
    vs::u8_to_unit(r.data(), r.size(), f.data());
    std::vector<float> lat((std::size_t)C * (rh / 16) * (rw / 16));
    if (!vae.encode_image(f.data(), rh, rw, lat.data(), e)) { return -1; }
    ref_lat.push_back(std::move(lat));
    ref_grid.push_back({rh / 16, rw / 16});
    s.ref_tokens = std::max(s.ref_tokens, 0);
    return (int)ref_lat.size() - 1;
  };

  double duration = rq.duration;
  std::vector<float> pcm48;              // Avatar's, cut to the duration
  std::int64_t pcm_n = 0;
  if (avatar) {
    if (duration <= 0.0) { duration = 1.0; }
    s.frames = vs::frames_for_duration(duration);
    if (s.frames == 0) {
      *err = fmt("duration {} is not a positive multiple of 0.5 s",
                 duration)();
      return false;
    }
    s.chunks = vs::avatar_chunks(duration);
    if (rq.image.empty() || rq.audio.empty()) {
      *err = "Avatar needs an `image` and its `audio`";
      return false;
    }
    if (!rq.reference_images.empty()) {
      session()->warn(fmt(
          "ViduS3GenerateStage('{}'): Avatar takes its references from "
          "`reference_timeline`; `reference_images` is Editing's and is "
          "not read", this->id()));
    }
    const double ta = secs(t0);
    const std::uint64_t fa = vae.flops_counted();
    std::vector<std::uint8_t> px;
    int Cc = 0, h0 = 0, w0 = 0;
    if (!picture_(libs, rq.image, false, &px, &Cc, &h0, &w0, err)) {
      return false;
    }
    vs::avatar_resolution(side, w0, h0, &hp, &wp);
    s.h = hp / 16;
    s.w = wp / 16;
    s.duration = duration;
    s.caption_tokens = kPlanCaption;
    revise_(p, s);
    {
      std::vector<std::uint8_t> lo((std::size_t)3 * hp * wp);
      std::vector<std::uint8_t> hi((std::size_t)3 * 4 * hp * wp);
      vs::pil_resize_u8(px.data(), 3, h0, w0, lo.data(), hp, wp,
                        vs::PilFilter::kBicubic);
      vs::pil_resize_u8(px.data(), 3, h0, w0, hi.data(), 2 * hp, 2 * wp,
                        vs::PilFilter::kBicubic);
      px.clear();
      px.shrink_to_fit();
      std::vector<float> f(hi.size());
      vs::u8_to_unit(lo.data(), lo.size(), f.data());
      head.resize((std::size_t)C * s.h * s.w);
      std::string e;
      if (!vae.encode_image(f.data(), hp, wp, head.data(), &e)) {
        *err = fmt("the picture's encode: {}", e)();
        return false;
      }
      vs::u8_to_unit(hi.data(), hi.size(), f.data());
      hr_ref.resize((std::size_t)C * 4 * s.h * s.w);
      if (!vae.encode_image(f.data(), 2 * hp, 2 * wp, hr_ref.data(), &e)) {
        *err = fmt("the picture's encode at 2x: {}", e)();
        return false;
      }
    }
    // The reference timeline's pictures, each encoded once.
    FlexData tl;
    std::string base;
    if (!timeline_value_(rq.reference_timeline, &tl, &base, err)) {
      return false;
    }
    if (!tl.is_null() &&
        !vs::parse_reference_timeline(tl, base, duration, &changes, err)) {
      return false;
    }
    for (const auto& c : changes) {
      int tokens = 0;
      for (const std::string& path : c.images) {
        if (!ref_of.count(path)) {
          std::string e;
          const int i = encode_ref(path, false, &e);
          if (i < 0) {
            *err = e;
            return false;
          }
          ref_of[path] = i;
        }
        const auto& g = ref_grid[(std::size_t)ref_of[path]];
        tokens += g[0] * g[1];
      }
      s.ref_tokens = std::max(s.ref_tokens, tokens);
    }
    note("pictures: VAE encode (1x, 2x, timeline)", ta,
         vae.flops_counted() - fa);
    // The soundtrack, at its own rate, resampled as the release does.
    const double tb = secs(t0);
    std::string e;
    auto a = decode_audio_file(libs, rq.audio, 0, &e, 0);
    if (!a || a->channels <= 0 || a->pcm.empty()) {
      *err = fmt("'{}' did not decode as sound{}", rq.audio,
                 e.empty() ? std::string() : ": " + e)();
      return false;
    }
    const std::int64_t n = (std::int64_t)a->pcm.size() / a->channels;
    std::int64_t n48 = 0;
    std::vector<float> r48 = vs::resample_to_48k(a->pcm.data(), a->channels,
                                                 n, a->sample_rate, &n48);
    a.reset();
    const std::int64_t need = (std::int64_t)vs::py_round(kAudioRate *
                                                         duration);
    if (n48 < need) {
      *err = fmt("Avatar audio must cover the requested duration without "
                 "padding: '{}' is {:.3f} s, {} s asked", rq.audio,
                 (double)n48 / kAudioRate, duration)();
      return false;
    }
    pcm48.resize((std::size_t)2 * need);
    for (int c = 0; c < 2; ++c) {
      std::memcpy(pcm48.data() + (std::size_t)c * need,
                  r48.data() + (std::size_t)c * n48,
                  (std::size_t)need * sizeof(float));
    }
    pcm_n = need;
    note("soundtrack: decode + resample to 48 kHz", tb, 0, true);
  } else {
    if (rq.video.empty()) {
      *err = "Editing needs its source `video`";
      return false;
    }
    if (rq.reference_images.size() > 2) {
      *err = fmt("Editing takes at most two reference pictures; {} given",
                 rq.reference_images.size())();
      return false;
    }
    if (!rq.reference_timeline.is_null() &&
        !(rq.reference_timeline.is_string() &&
          rq.reference_timeline.as_string("").empty())) {
      session()->warn(fmt(
          "ViduS3GenerateStage('{}'): `reference_timeline` is Avatar's; "
          "Editing's references are `reference_images`", this->id()));
    }
    const double ta = secs(t0);
    const int limit =
        duration > 0.0 ? std::max(1, (int)vs::py_round(duration * kFps)) : 0;
    std::string e;
    // The geometry booked before the frames are decoded (the probe's
    // length), then again at what decoded.
    if (auto pr = probe_media_file(libs, rq.video, &e);
        pr && pr->has_video && pr->width > 0 && pr->height > 0) {
      vs::editing_resolution(side, pr->width, pr->height, &hp, &wp);
      const int whole = std::max(
          1, (int)std::ceil(std::max(pr->duration_seconds, 1.0) * kFps));
      s.frames = limit > 0 ? std::min(limit, whole) : whole;
      s.inference = vs::editing_inference_frames(s.frames);
      s.chunks = 1 + (s.inference - 1) / 4;
      s.duration = (double)s.frames / kFps;
      s.h = hp / 16;
      s.w = wp / 16;
      s.src_w = pr->width;
      s.src_h = pr->height;
      s.caption_tokens = kPlanCaption;
      s.ref_tokens = std::max<int>(1, (int)rq.reference_images.size()) *
                     s.h * s.w;
      revise_(p, s);
    }
    auto keep = [limit](int i, double fps) {
      if (!(fps > 0.0)) { return true; }
      const long long a = slot24_(i, fps), b = slot24_(i + 1, fps);
      return b > a && (limit == 0 || a < limit);
    };
    auto v = decode_video_frames(
        libs, rq.video, limit > 0 ? (limit + 1) / 24.0 + 0.5 : 0.0, 0, keep,
        &e);
    if (!v || v->num_frames <= 0 || v->width <= 0 || v->height <= 0) {
      *err = fmt("'{}' did not decode as video{}", rq.video,
                 e.empty() ? std::string() : ": " + e)();
      return false;
    }
    const std::vector<int> map = vs::fps24_frames(v->num_frames, v->fps,
                                                  limit);
    if (map.empty()) {
      *err = fmt("'{}' made no frames at 24 fps", rq.video)();
      return false;
    }
    std::map<int, std::size_t> plane;
    for (std::size_t k = 0; k < v->kept.size(); ++k) {
      plane[v->kept[k]] = k;
    }
    if (v->kept.empty()) {
      for (int i = 0; i < v->num_frames; ++i) { plane[i] = (std::size_t)i; }
    }
    s.frames = (int)map.size();
    s.inference = vs::editing_inference_frames(s.frames);
    s.chunks = 1 + (s.inference - 1) / 4;
    duration = (double)s.frames / kFps;
    s.duration = duration;
    vs::editing_resolution(side, v->width, v->height, &hp, &wp);
    s.h = hp / 16;
    s.w = wp / 16;
    s.caption_tokens = kPlanCaption;
    s.ref_tokens = std::max<int>(1, (int)rq.reference_images.size()) *
                   s.h * s.w;
    revise_(p, s);
    const int W0 = v->width, H0 = v->height;
    s.src_w = W0;
    s.src_h = H0;
    revise_(p, s);
    const std::size_t fp = (std::size_t)3 * W0 * H0;
    note("source: decode + 24 fps map", ta, 0, true);
    const double tb = secs(t0);
    const std::uint64_t fb = vae.flops_counted();
    source_frames = s.chunks;
    source.assign((std::size_t)C * source_frames * s.h * s.w, 0.0f);
    std::vector<float> chunk, one((std::size_t)3 * hp * wp),
        lat((std::size_t)C * s.h * s.w);
    const std::size_t px = (std::size_t)hp * wp;
    if (!vae.encode_begin(hp, wp, &e)) {
      *err = fmt("the source's encode: {}", e)();
      return false;
    }
    int t = 0;
    for (int c = 0; c < s.chunks; ++c) {
      const int n = c == 0 ? 1 : 4;
      chunk.assign((std::size_t)3 * n * px, 0.0f);
      for (int i = 0; i < n; ++i, ++t) {
        const int src = map[(std::size_t)std::min(t, s.frames - 1)];
        auto it = plane.find(src);
        if (it == plane.end()) {
          vae.encode_end();
          *err = fmt("'{}': source frame {} was not kept", rq.video, src)();
          return false;
        }
        vs::torch_bilinear_aa(v->rgb.data() + it->second * fp, 3, H0, W0,
                              one.data(), hp, wp);
        for (int ch = 0; ch < 3; ++ch) {
          std::memcpy(chunk.data() + ((std::size_t)ch * n + i) * px,
                      one.data() + (std::size_t)ch * px, px * sizeof(float));
        }
      }
      if (!vae.encode_chunk(chunk.data(), n, lat.data(), &e)) {
        vae.encode_end();
        *err = fmt("the source's encode: {}", e)();
        return false;
      }
      for (int ch = 0; ch < C; ++ch) {
        std::memcpy(source.data() +
                        ((std::size_t)ch * source_frames + c) * s.h * s.w,
                    lat.data() + (std::size_t)ch * s.h * s.w,
                    (std::size_t)s.h * s.w * sizeof(float));
      }
      if (stop()) {
        vae.encode_end();
        err->clear();
        return false;
      }
    }
    vae.encode_end();
    v.reset();
    note("source: VAE encode", tb, vae.flops_counted() - fb);
    const double tc = secs(t0);
    const std::uint64_t fc = vae.flops_counted();
    for (const std::string& path : rq.reference_images) {
      const int i = encode_ref(path, true, &e);
      if (i < 0) {
        *err = e;
        return false;
      }
      editing_refs.push_back(i);
    }
    if (!editing_refs.empty()) {
      s.ref_tokens = 0;
      for (const int i : editing_refs) {
        s.ref_tokens += ref_grid[(std::size_t)i][0] *
                        ref_grid[(std::size_t)i][1];
      }
    }
    if (!rq.reference_images.empty()) {
      note("references: VAE encode", tc, vae.flops_counted() - fc);
    }
  }
  vae.release_scratch();
  if (stop()) {
    err->clear();
    return false;
  }
  // The mark must fit the clip (twice the grid's pixels) before minutes
  // go into making it.
  constexpr int kOutCell = 2 * genai::MetalViduS3Vae::kStride;
  if (_wm_on && !_m->mark.fits(kOutCell * s.h, kOutCell * s.w)) {
    *err = fmt("{}; the licence forbids output without the mark -- a "
               "smaller watermark_size or watermark_margin fits",
               _m->mark.error())();
    return false;
  }

  // ---- the prompt -----------------------------------------------------------
  std::vector<vs::PromptSegment> segs;
  if (!vs::parse_prompt_timeline(rq.prompt_value, duration, &segs, err)) {
    return false;
  }
  if (segs.empty() || (segs.size() == 1 && segs[0].prompt.empty())) {
    *err = "the prompt is empty";
    return false;
  }
  if (!avatar && segs.size() != 1) {
    *err = "Editing uses one static prompt; multi-segment timelines are "
           "supported for Avatar";
    return false;
  }
  std::vector<std::vector<float>> captions(segs.size());
  std::vector<int> caption_tokens(segs.size(), 0);
  if (hooks.caption) {
    for (std::size_t i = 0; i < segs.size(); ++i) {
      if (!hooks.caption(segs[i].prompt, &captions[i], &caption_tokens[i])) {
        *err = "the test's caption hook refused the prompt";
        return false;
      }
    }
    drop_(p.text_encoder);
  } else {
    auto bar = session()->open_progress("vidu-s3 prompt");
    genai::MetalViduS3TextEncoder::Config tc;
    std::string e;
    if (!genai::MetalViduS3TextEncoder::config_from_dir(p.text_encoder, &tc,
                                                        &e)) {
      *err = fmt("the text encoder '{}': {}", p.text_encoder, e)();
      return false;
    }
    if (i8_tier_() == 3) {
      session()->warn(fmt(
          "ViduS3GenerateStage('{}'): i8_gemm_tier 'token_plain' reads "
          "~20x the reference's bf16 error on T5Gemma's encoder (its "
          "outlier channels set a whole token's scale); 'token' reads "
          "~3.5x, 'fast' ~2x",
          this->id()));
    }
    const double ta = secs(t0);
    auto ws = genai::open_weight_set(p.text_encoder, session());
    auto te = genai::MetalViduS3TextEncoder::load(
        ws, p.text_encoder, mc, &e, i8_tier_(), _autotune);
    if (!te) {
      ws.reset();
      drop_(p.text_encoder);
      *err = fmt("the text encoder did not load: {}", e)();
      return false;
    }
    note("prompt: T5Gemma load", ta, 0);
    const double tb = secs(t0);
    for (std::size_t i = 0; i < segs.size(); ++i) {
      if (!te->encode(segs[i].prompt, &captions[i], &caption_tokens[i], &e)) {
        te.reset();
        ws.reset();
        drop_(p.text_encoder);
        *err = fmt("the prompt's encode: {}", e)();
        return false;
      }
      bar.update((std::uint64_t)i + 1, segs.size(), "");
    }
    {
      int tok = 0;
      for (const int c : caption_tokens) { tok += c; }
      note(fmt("prompt: T5Gemma encode ({} tokens)", tok)(), tb,
           te->flops_counted());
    }
    te.reset();
    ws.reset();
    drop_(p.text_encoder);
    bar.finish();
  }
  s.caption_tokens = *std::max_element(caption_tokens.begin(),
                                       caption_tokens.end());
  if (stop()) {
    err->clear();
    return false;
  }

  // ---- Avatar's soundtrack --------------------------------------------------
  std::vector<float> audio_cond, dac;
  int audio_tokens = 0;
  if (avatar) {
    const double ta = secs(t0);
    auto dws = genai::open_weight_set(p.audio_vae, session());
    auto wws = genai::open_weight_set(p.wav2vec, session());
    std::string e;
    auto ae = genai::ViduS3AudioEncoder::load(dws, p.audio_vae, wws, mc, &e);
    std::vector<float> speech;
    const bool ok =
        ae && ae->encode(pcm48.data(), (int)pcm_n, duration, &dac, &speech,
                         &e);
    note("soundtrack: DAC + wav2vec2 load + encode", ta, 0, true);
    ae.reset();
    dws.reset();
    wws.reset();
    drop_(p.audio_vae);
    drop_(p.wav2vec);
    if (!ok) {
      *err = fmt("the soundtrack's encode: {}", e)();
      return false;
    }
    audio_tokens = genai::ViduS3AudioEncoder::tokens(duration);
    audio_cond.reserve(dac.size() + speech.size());
    audio_cond.insert(audio_cond.end(), dac.begin(), dac.end());
    audio_cond.insert(audio_cond.end(), speech.begin(), speech.end());
  }
  revise_(p, s);
  const double t_cond = secs(t0);
  long gemms_mx = 0, attn8 = 0;   // the M5 paths engaged, for the log
  std::string sol_line;
  double t_load_bb = 0.0, t_load_rf = 0.0;   // the loads, inside the phases

  // ---- the backbone ---------------------------------------------------------
  std::vector<std::vector<float>> chunks;
  std::vector<int> chunk_frames;
  {
    vs::Config cfg;
    std::string e;
    if (!vs::config_from_dir(p.backbone, &cfg, &e)) {
      *err = fmt("the backbone '{}': {}", p.backbone, e)();
      return false;
    }
    phase("denoise");
    // The live preview, this backbone's: rendered off its thread, let go
    // as the denoise ends (its claim is the denoise's alone).
    if (_preview_spec.enabled() && !_preview) {
      _preview = std::make_unique<LatentPreviewer>(session(),
                                                   std::string(this->id()));
      _preview->release_each_generation(true);
    }
    if (_preview) {
      _preview->configure(_preview_spec,
                          genai::MetalTaeDecoder::Trim::kLeading);
    }
    LatentPreviewer::Scope preview_scope(_preview.get(), ctx, kPreviewPort,
                                         kFps, s.frames);
    genai::MetalViduS3Backbone::Options opt;
    opt.times = vs::schedule_times(avatar);
    opt.layers = hooks.backbone_layers;
    opt.sage = sage_();
    set_sol_(&opt);
    // The MoE blocks that keep their experts: what the denoise leaves of
    // the box -- its plan's peak holds this backbone at its floor and its
    // run -- less the headroom an irreversible choice keeps.
    {
      const std::uint64_t eb =
          genai::MetalViduS3Backbone::expert_block_bytes(p.backbone, share);
      const int moe = genai::MetalViduS3Backbone::moe_blocks(p.backbone);
      std::size_t peak = 0;
      if (mgr != nullptr) {
        std::vector<std::pair<std::string, std::size_t>> by;
        mgr->phase_peak(&by);
        for (const auto& [ph, b] : by) {
          if (ph == model_memory::kPhaseDenoise) { peak = b; }
        }
      }
      const std::size_t ram = model_memory::phys_ram();
      if (peak > 0 && ram > 0 && eb > 0) {
        const std::size_t used = peak + model_memory::kStreamHeadroom;
        const std::size_t room = ram > used ? ram - used : 0;
        opt.resident_moe = (int)std::min<std::uint64_t>(moe, room / eb);
      }
    }
    opt.tp = share;
    auto ws = genai::open_weight_set(p.backbone, session());
    auto bar = session()->open_progress("vidu-s3 backbone");
    const double t_l0 = secs(t0);
    auto m = genai::MetalViduS3Backbone::load(ws, mc, cfg, opt, &e);
    t_load_bb = secs(t0) - t_l0;
    note("backbone load", t_l0, 0);
    if (!m) {
      ws.reset();
      drop_(p.backbone);
      *err = fmt("the backbone did not load: {}", e)();
      return false;
    }
    _retained = (std::uint64_t)m->held_moe() *
                genai::MetalViduS3Backbone::expert_block_bytes(p.backbone,
                                                               share);
    // A RANK opens this clip's channel to the other ranks -- one a clip on
    // every rank, so the ranks stay paired clip for clip -- the backbone's
    // exchanges first, the refiner's after them on the same one.
    if (share.active()) {
      std::string te;
      tp_ch = open_tp_channel_(share, &te);
      if (!tp_ch || !m->begin_tp_generation(tp_ch, stop, 0, &te)) {
        m.reset();
        ws.reset();
        drop_(p.backbone);
        *err = "tensor_parallel: " + te;
        return false;
      }
    }
    if (mgr != nullptr) {
      mgr->revise_declaration(p.backbone, m->resident_bytes());
    }
    session()->info(fmt(
        "ViduS3GenerateStage('{}'): {} {} backbone, {} x {} grid ({} x {} "
        "out), {} chunks, {}, caption {} tokens{}",
        this->id(), p.task, p.variant, s.w, s.h, 32 * s.w, 32 * s.h,
        s.chunks,
        cfg.mini() ? std::string("every block dense")
                   : fmt("{} MoE blocks held / {} streamed", m->held_moe(),
                         m->streamed_moe())(),
        s.caption_tokens,
        share.active() ? fmt(", rank {} of {} (heads [{}, {}))",
                             share.rank, share.ranks, share.head0,
                             share.head1)()
                       : std::string()));
    vs::BackboneRequest br;
    br.h = s.h;
    br.w = s.w;
    br.seed = seed;
    br.caption = captions[0].data();
    br.caption_tokens = caption_tokens[0];
    if (segs.size() > 1) {
      for (std::size_t i = 0; i < segs.size(); ++i) {
        vs::BackboneRequest::Caption c;
        c.rows = captions[i].data();
        c.tokens = caption_tokens[i];
        c.start = segs[i].start;
        c.end = segs[i].end;
        br.captions.push_back(c);
      }
    }
    auto ref = [&](int i) {
      genai::MetalViduS3Backbone::Input::Ref r;
      r.lat = ref_lat[(std::size_t)i].data();
      r.grid = {1, ref_grid[(std::size_t)i][0], ref_grid[(std::size_t)i][1]};
      return r;
    };
    if (avatar) {
      br.head = head.data();
      br.audio = audio_cond.data();
      br.audio_tokens = audio_tokens;
      for (const auto& c : changes) {
        vs::BackboneRequest::RefChange rc;
        rc.start = c.start;
        for (const std::string& path : c.images) {
          rc.refs.push_back(ref(ref_of[path]));
        }
        br.ref_changes.push_back(std::move(rc));
      }
    } else {
      br.source = source.data();
      br.source_frames = source_frames;
      for (const int i : editing_refs) { br.refs.push_back(ref(i)); }
    }
    br.progress = [&](int done, int total) {
      bar.update((std::uint64_t)done, (std::uint64_t)total,
                 fmt("forward {} of {}", done, total)());
      return !stop();
    };
    if (preview_scope.active()) {
      // The pace's state is the run's: held by the hook alone.
      auto pacer = std::make_shared<vs::PreviewPacer>();
      pacer->limit = _preview_limit;
      pacer->playback = _preview_pace == "playback";
      pacer->fps = kFps;
      const auto t0p = std::chrono::steady_clock::now();
      br.preview_due = [this, pacer, t0p](int done, int total, int f) {
        const double now = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0p)
                               .count();
        // What it plays: latent frames to the clip's (4T - 3), the
        // first `preview_frames` of them where that is set.
        int plays = std::max(1, 4 * f - 3);
        if (_preview_spec.max_frames > 0) {
          plays = std::min(plays, _preview_spec.max_frames);
        }
        return _preview->due(done, total) &&
               pacer->due(done, total, plays, now);
      };
      br.preview = [this, C = cfg.video_ch, h = br.h, w = br.w](
                       std::vector<float> lat, int frames, int done,
                       int total) {
        // Its real decode: the Wan2.2 VAE makes 4T - 3 frames of T.
        _preview->submit(std::move(lat), C, frames, h, w, done, total, 0,
                         std::max(1, 4 * frames - 3));
      };
    }
    const double tf = secs(t0);
    const bool ok = vs::run_backbone(*m, br, &chunks, &chunk_frames, &e);
    if (const char* d = std::getenv("VPIPE_VIDU_S3_DUMP_LATENTS");
        ok && d != nullptr && *d != '\0') {
      // A study: the low-resolution chunks, [C, frames, h, w] f32 each.
      for (std::size_t i = 0; i < chunks.size(); ++i) {
        const std::string f =
            (fs::path(d) / fmt("chunk{}_{}x{}x{}.f32", i, chunk_frames[i],
                               s.h, s.w)()).string();
        if (FILE* o = std::fopen(f.c_str(), "wb")) {
          std::fwrite(chunks[i].data(), 4, chunks[i].size(), o);
          std::fclose(o);
        }
      }
    }
    note(fmt("backbone: {} forwards over {} chunks",
             genai::vidu_s3::backbone_forwards(*m, br), s.chunks)(),
         tf, m->flops_counted());
    gemms_mx += m->matrix_core_gemms();
    attn8 += m->int8_attentions(1) + m->int8_attentions(2);
    if (_sol.enabled) {
      const auto ss = m->sol_stats();
      attn8 += ss.sage;
      sol_line = fmt("; Sol-Attn on {} attentions, {:.1f}% of key blocks "
                     "kept",
                     ss.calls,
                     ss.total > 0 ? 100.0 * (double)ss.kept / ss.total
                                  : 0.0)();
    }
    if (share.active()) {
      tp_seq = m->tp_seq();
      _tp_exchanges += m->tp_exchanges();
      m->end_tp_generation();
    }
    m.reset();
    ws.reset();
    drop_(p.backbone);
    bar.finish();
    if (!ok) {
      *err = e;
      return false;
    }
  }
  head.clear();
  source.clear();
  source.shrink_to_fit();
  ref_lat.clear();
  const double t_denoise = secs(t0) - t_cond;

  // ---- the refiner, the decode ----------------------------------------------
  {
    vs::RefinerConfig rc;
    std::string e;
    if (!vs::refiner_config_from_dir(p.refiner, &rc, &e)) {
      *err = fmt("the refiner '{}': {}", p.refiner, e)();
      return false;
    }
    phase("decode");
    auto ws = genai::open_weight_set(p.refiner, session());
    genai::MetalViduS3Refiner::Options ro;
    ro.layers = hooks.refiner_layers;
    ro.sage = sage_();
    ro.sol = _rsol;
    ro.sol_exact_reference = _rsol_exact_reference;
    ro.tp = share;
    const double t_l0 = secs(t0);
    auto r = genai::MetalViduS3Refiner::load(ws, mc, rc, ro, &e);
    t_load_rf = secs(t0) - t_l0;
    note("refiner load", t_l0, 0);
    if (!r) {
      ws.reset();
      drop_(p.refiner);
      *err = fmt("the refiner did not load: {}", e)();
      return false;
    }
    if (share.active() &&
        !r->begin_tp_generation(tp_ch, stop, tp_seq, &e)) {
      r.reset();
      ws.reset();
      drop_(p.refiner);
      *err = "tensor_parallel: " + e;
      return false;
    }
    auto bar = session()->open_progress("vidu-s3 refine");
    vs::RefineRequest rr;
    vs::RefineTimes rt;
    rr.seed = seed;
    rr.times = &rt;
    if (avatar) {
      rr.hr_ref = hr_ref.data();
      rr.dac = dac.data();
      rr.dac_tokens = audio_tokens;
    }
    rr.progress = [&](int done, int total) {
      bar.update((std::uint64_t)done, (std::uint64_t)total,
                 fmt("window {} of {}", done, total)());
      return !stop();
    };
    bool mark_ok = true;
    rr.frames = [&](const float* rgb, int f0, int n, int H, int W) {
      out->H = H;
      out->W = W;
      const std::size_t px = (std::size_t)H * W;
      for (int i = 0; i < n; ++i) {
        const int f = f0 + i;
        if (f >= s.frames) { break; }
        auto t = std::make_unique<TensorBeatPayload>();
        t->dtype = TensorBeat::DType::U8;
        t->shape = {3, H, W};
        t->resize_contiguous((std::size_t)3 * px);
        std::uint8_t* u = t->as_u8();
        for (int c = 0; c < 3; ++c) {
          vs::unit_to_u8(rgb + ((std::size_t)c * n + i) * px, px,
                         u + (std::size_t)c * px);
        }
        if (_wm_on && !_m->mark.apply(u, H, W)) { mark_ok = false; }
        if ((std::size_t)f >= out->frames.size()) {
          out->frames.resize((std::size_t)f + 1);
        }
        out->frames[(std::size_t)f] = std::move(t);
      }
      return mark_ok && !stop();
    };
    const bool ok = vs::run_refiner(*r, vae, rr, chunks, chunk_frames, s.h,
                                    s.w, nullptr, &e);
    items.push_back({fmt("refine: upscaler + DiT, {} windows",
                         rt.windows)(), rt.refine_s, rt.refine_flops});
    items.push_back({fmt("LightVAE decode, {} frames", rt.decoded)(),
                     rt.decode_s, rt.decode_flops});
    items.push_back({"VAE re-encode of each window's last frame",
                     rt.encode_s, rt.encode_flops});
    items.push_back({"frames: to u8 + the mark", rt.frames_s, 0, true});
    items.push_back({"refine's host work (noise, windows, audio rows)",
                     rt.host_s, 0, true});
    gemms_mx += r->matrix_core_gemms();
    attn8 += r->int8_attentions(1) + r->int8_attentions(2);
    if (_rsol.enabled) {
      const auto ss = r->sol_stats();
      attn8 += ss.sage;
      sol_line += fmt("; the refiner's Sol-Attn on {} attentions, {:.1f}% "
                      "of key blocks kept",
                      ss.calls,
                      ss.total > 0 ? 100.0 * (double)ss.kept / ss.total
                                   : 0.0)();
    }
    if (share.active()) {
      _tp_exchanges += r->tp_exchanges();
      r->end_tp_generation();
    }
    tp_ch.reset();
    r.reset();
    ws.reset();
    drop_(p.refiner);
    vae.release_scratch();
    bar.finish();
    if (!mark_ok) {
      out->frames.clear();
      *err = fmt("the mark could not be drawn on the frames ({}); the "
                 "licence forbids output without it",
                 _m->mark.error())();
      return false;
    }
    if (!ok) {
      out->frames.clear();
      *err = e;
      return false;
    }
  }
  if ((int)out->frames.size() != s.frames ||
      std::any_of(out->frames.begin(), out->frames.end(),
                  [](const auto& f) { return !f; })) {
    *err = fmt("the refine made {} frames, {} expected", out->frames.size(),
               s.frames)();
    out->frames.clear();
    return false;
  }
  if (avatar) {
    out->audio = vs::avatar_output_audio(pcm48.data(), pcm_n, s.frames);
    out->audio_n = (std::int64_t)out->audio.size() / 2;
  }
  phase("end");
  {
    const double all = secs(t0);
    std::uint64_t counted = 0;
    double listed = 0.0;
    items.push_back({"weights let go (until the frees settle)", _drop_s, 0});
    std::string t = fmt("ViduS3GenerateStage('{}'): where the time went "
                        "({} frames at {} x {}):",
                        this->id(), s.frames, out->W, out->H)();
    for (const Item& it : items) {
      counted += it.flops;
      listed += it.s;
      t += fmt("\n  {:<52} {:8.2f} s", it.name, it.s)();
      if (it.flops > 0) {
        t += fmt("  {:9.2f} TFLOP  {:6.1f} TFLOP/s", it.flops * 1e-12,
                 it.s > 0.0 ? it.flops * 1e-12 / it.s : 0.0)();
      } else if (it.host) {
        t += "  (CPU)";
      }
    }
    t += fmt("\n  {:<52} {:8.2f} s", "the rest (stage bookkeeping)",
             all - listed)();
    t += fmt("\n  {:<52} {:8.2f} s  {:9.2f} TFLOP  {:6.1f} TFLOP/s", "all",
             all, counted * 1e-12, all > 0.0 ? counted * 1e-12 / all : 0.0)();
    if (perf_flops::available()) {
      const std::uint64_t got =
          perf_flops::totals(perf_flops::kGpu).flops - meter0;
      t += fmt("\n  the perf-flops meter credited {:.2f} TFLOP to the GPU "
               "over the run (the models counted {:.2f})",
               got * 1e-12, counted * 1e-12)();
    }
    session()->info(fmt("{}", t));
  }
  session()->info(fmt(
      "ViduS3GenerateStage('{}'): {} frames ({:.2f} s) at {} x {} in "
      "{:.1f} s -- condition {:.1f} s, backbone {:.1f} s ({:.1f} of it "
      "loading), refine {:.1f} s ({:.1f} loading); {} int8 GEMMs on the "
      "matrix cores, {} attentions int8 (Sage){}{}",
      this->id(), s.frames, (double)s.frames / kFps, out->W, out->H,
      secs(t0), t_cond, t_denoise, t_load_bb,
      secs(t0) - t_cond - t_denoise, t_load_rf, gemms_mx, attn8, sol_line,
      _wm_on ? "" : "; NO watermark"));
  return true;
}

Job
ViduS3GenerateStage::process(RuntimeContext& ctx)
{
  const bool wired = ctx.num_iports() >= 1 && ctx.iport_connected(0);
  FlexData beat;
  bool have = false;
  if (wired) {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    if (const auto* fp = dynamic_cast<const FlexDataPayload*>(in.get())) {
      beat = fp->data;
      have = true;
    } else {
      session()->warn(fmt("ViduS3GenerateStage('{}'): the prompt port "
                          "carries a FlexData beat; got {} -- skipped",
                          this->id(), in->describe()));
      co_return;
    }
  } else if (_done) {
    ctx.signal_done();
    co_return;
  }
  _done = true;
  Paths p;
  std::string err;
  if (!paths(&p, &err)) {
    _m.reset();
    session()->error(fmt("ViduS3GenerateStage('{}'): {}", this->id(), err));
    co_return;
  }
  const Request rq = request_(have ? &beat : nullptr);
  const std::uint64_t n = _generation++;
  const std::uint64_t seed =
      have && rq.seed != _cfg.seed
          ? rq.seed
          : generation_seed((SeedSequence)_seed_sequence, _cfg.seed, n);
  Out out;
  if (!generate_(ctx, p, rq, seed, &out, &err)) {
    if (err.empty() || ctx.stop_requested()) {
      if (!wired) { ctx.signal_done(); }
      co_return;                                     // stopped
    }
    // The VAE let go before the error, which throws.
    _m.reset();
    for (const std::string& d : {p.video_vae, p.lightvae}) { drop_(d); }
    session()->error(fmt("ViduS3GenerateStage('{}'): {}", this->id(), err));
    co_return;
  }
  ++_generations;
  const std::size_t total = out.frames.size();
  for (std::size_t f = 0; f < total; ++f) {
    auto t = std::move(out.frames[f]);
    FlexData sb = FlexData::make_object();
    auto o = sb.as_object();
    o.insert_or_assign(sideband::kFrame, FlexData::make_int((std::int64_t)f));
    o.insert_or_assign(sideband::kFrames,
                       FlexData::make_int((std::int64_t)total));
    o.insert_or_assign(sideband::kFps, FlexData::make_real(kFps));
    o.insert_or_assign(sideband::kFpsNum, FlexData::make_uint(kFps));
    o.insert_or_assign(sideband::kFpsDen, FlexData::make_uint(1));
    o.insert_or_assign(sideband::kModelName,
                       FlexData::make_string(
                           "Vidu S3 " + p.task +
                           (p.variant == "mini" ? " Mini" : " Pro")));
    t->sideband = std::move(sb);
    co_await ctx.write(0, std::move(t));
  }
  out.frames.clear();
  if (!out.audio.empty()) {
    auto t = std::make_unique<TensorBeatPayload>();
    t->dtype = TensorBeat::DType::F32;
    t->shape = {2, out.audio_n};
    const auto* b = (const std::uint8_t*)out.audio.data();
    t->data.assign(b, b + out.audio.size() * sizeof(float));
    FlexData sb = FlexData::make_object();
    auto o = sb.as_object();
    o.insert_or_assign("sample_rate", FlexData::make_int(kAudioRate));
    o.insert_or_assign("channels", FlexData::make_int(2));
    o.insert_or_assign("samples", FlexData::make_int(out.audio_n));
    t->sideband = std::move(sb);
    co_await ctx.write(1, std::move(t));
  }
  if (!wired) { ctx.signal_done(); }
}

VPIPE_REGISTER_STAGE(ViduS3GenerateStage)
VPIPE_REGISTER_SPEC(ViduS3GenerateStage, kSpec)

}  // namespace vpipe
