#include "stages/generate-audio-stage.h"

#include "common/beat-keys.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/spec-extra.h"
#include "stages/model-config-source.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-provenance.h"
#include "stages/model-registry.h"
#include "generative-models/moss-sfx/moss-sfx-protocol.h"

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "generative-models/ace-music/ace-music-lm-protocol.h"
#include "generative-models/ace-music/metal-ace-music-decoder.h"
#include "generative-models/ace-music/metal-ace-music-dit.h"
#include "generative-models/ace-music/metal-ace-music-drafter.h"
#include "generative-models/ace-music/metal-ace-music-lm.h"
#include "generative-models/shared/metal-sol-attention.h"
#include "generative-models/minimax-music3/metal-music3-ar.h"
#include "generative-models/minimax-music3/metal-music3-dit.h"
#include "generative-models/minimax-music3/music3-protocol.h"
#include "generative-models/moss-sfx/metal-moss-sfx-dit.h"
#include "generative-models/moss-sfx/metal-moss-sfx-vae.h"
#include "generative-models/moss-sfx/moss-sfx-protocol.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/model-loader.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"
#include "generative-models/yue2/metal-oobleck-decoder.h"
#include "generative-models/yue2/metal-yue2-model.h"
#include "generative-models/yue2/yue2-protocol.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <utility>

namespace vpipe {

#ifdef VPIPE_BUILD_APPLE_SILICON
using AceLm = genai::ace_music::MetalAceMusicLm;
#endif

namespace {

// The longest prefix the plan books for, in tokens: style and lyrics, plus
// a score at the protocol's planning budget unless cot=off (no score).
// Plan-time only; a song whose real prefix is longer revises the claims
// before it runs.
constexpr SpecExtra kSolThreshChoices[] = {
  {spec_key::kChoices, "diag,exact"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr int kPlanTextTokens  = 1024;
constexpr int kPlanScoreTokens = 4096;
// ACE-Music's plan-time bounds: the chat prompt's text (caption + lyrics
// at most 4096 characters, plus the template), the plan's budget and the
// score's, and the reference's 600 s ceiling at 25 tokens a second.
constexpr int kAceTextTokens  = 4608;
constexpr int kAcePlanTokens  = 1024;
constexpr int kAceScoreTokens = 8192;
constexpr int kAceMaxFrames   = 600 * 25;

const ConfigKey kAttrs[] = {
  {.key = "autotune", .type = ConfigType::Bool,
   .doc = "whether the models' kernel tuners MEASURE (int8 split-K, GEMM "
          "routes and tiles, a VAE's conv route and mid-attention, a "
          "backbone's attention sets): false takes the choice believed "
          "fastest on this GPU, timing nothing and reading no kept answer, "
          "so a run repeats (accel-keys.h kAutotune). Default true",
   .def_bool = true},
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the audio generator: a models-DB key or a model dir -- YuE2 "
          "(m-a-p/YuE2-3B), MiniMax-Music3 (MiniMaxAI/MiniMax-Music3), "
          "ACE-Music V1 Flash (ACE-Music/ACE-Music-V1-Flash) or "
          "MOSS-SoundEffect v2 (OpenMOSS-Team/MOSS-SoundEffect-v2.0). "
          "The VAE is NOT here -- wire audio_latent to audio-vae-decode "
          "with m-a-p/YuE2-Vae, or with the same MiniMax-Music3 / "
          "ACE-Music / MOSS-SoundEffect directory",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "yue2,minimax-music3,ace-music,moss-soundeffect"},
  {.key = "style", .type = ConfigType::String,
   .doc = "style prompt -- genre, mood, instruments, vocal (YuE2's [Tags] "
          "block; MiniMax-Music3's music description, REQUIRED there, "
          "best as a structured caption: global metadata, vocal details, "
          "arrangement). A prompt beat's \"style\" (or \"caption\") "
          "overrides it",
   .def_str = ""},
  {.key = "lyrics", .type = ConfigType::Text,
   .doc = "lyrics, sectioned with [Verse] / [Chorus] / [Bridge] / "
          "[Intro] / [Outro] headers (MiniMax-Music3: each header on its "
          "own line -- text after one on its line is dropped -- and the "
          "lyrics are required). A prompt beat overrides it",
   .def_str = ""},
  {.key = "abc", .type = ConfigType::Text,
   .doc = "OPTIONAL score in ABC notation for a cover or an edit (needs "
          "cot melody or full). Empty: the model writes its own",
   .def_str = ""},
  {.key = "cot", .type = ConfigType::String,
   .doc = "planning: \"full\" (melody + chords, the default), \"melody\" "
          "(melody only -- recommended for covers), \"off\" (no score)",
   .def_str = "full"},
  {.key = "seed", .type = ConfigType::Int,
   .doc = "seed for the token draws and the flow-matching noise",
   .def_int = 831001},
  {.key = "cfg_scale", .type = ConfigType::Real,
   .doc = "text guidance of the song phase; < 0 keeps the protocol's "
          "(YuE2 1.0 for full/melody, 1.01 for off -- values above 1 "
          "double the song phase's decode cost; MiniMax-Music3 1.5, its "
          "codes are always guided; MOSS-SoundEffect 4.0)",
   .def_real = -1.0},
  {.key = "flow_cfg_scale", .type = ConfigType::Real,
   .doc = "MiniMax-Music3: guidance of the flow matching against an "
          "all-zero condition; < 0 keeps the protocol's 1.7",
   .def_real = -1.0},
  {.key = "ode_steps", .type = ConfigType::Int,
   .doc = "flow-matching steps; 0 (default) keeps the model's protocol: "
          "YuE2 32 midpoint steps (two model passes each), MiniMax-Music3 "
          "30 Euler steps (one guided pair of passes each, per 8 s "
          "window), MOSS-SoundEffect 100 Euler steps over the full 30 s",
   .def_int = 0},
  {.key = "max_seconds", .type = ConfigType::Real,
   .doc = "cap on the song's length in seconds; 0 = the protocol's "
          "(9000 frames, 6 minutes; MiniMax-Music3 also within its 10240-"
          "token context; MOSS-SoundEffect denoises 30 s and crops to "
          "this, default 10). The model ends the song itself before that",
   .def_real = 0.0},
  {.key = "abc_temperature", .type = ConfigType::Real,
   .doc = "score sampling temperature", .def_real = 0.7},
  {.key = "abc_top_p", .type = ConfigType::Real,
   .doc = "score nucleus mass", .def_real = 0.9},
  {.key = "abc_top_k", .type = ConfigType::Int,
   .doc = "score top-k", .def_int = 30},
  {.key = "abc_repetition_penalty", .type = ConfigType::Real,
   .doc = "score repetition penalty over the last 100 tokens",
   .def_real = 1.005},
  {.key = "song_temperature", .type = ConfigType::Real,
   .doc = "song-token sampling temperature", .def_real = 1.0},
  {.key = "song_top_p", .type = ConfigType::Real,
   .doc = "song-token nucleus mass", .def_real = 0.95},
  {.key = "song_top_k", .type = ConfigType::Int,
   .doc = "song-token top-k", .def_int = 100},
  {.key = "song_repetition_penalty", .type = ConfigType::Real,
   .doc = "song-token repetition penalty over the last 50 tokens",
   .def_real = 1.2},
  {.key = "lm_quant", .type = ConfigType::String,
   .doc = "how the AR stack -- the half that writes the song's tokens -- "
          "is held: \"w8\" (default) quantizes its projections in memory "
          "as it loads, to affine 8-bit group-64; \"bf16\" keeps it as "
          "published. YuE2: 1.26 GB less, a faster song phase, as close to "
          "the reference's fp32 run as bf16. MiniMax-Music3 (its LM and "
          "depth decoder both): 8.4 against 15.5 GB and ~58 against ~150 "
          "ms a frame on the M4 Pro, 1.2-1.3x the reference's own bf16 "
          "distance from fp32. The flow-matching stack stays as it is "
          "either way (see i8_gemm_tier)",
   .def_str = "w8"},
  // The flow matching's acceleration tiers -- the same spellings as the
  // image and video stages, because they are one vocabulary.
  {.key = "i8_gemm", .type = ConfigType::Bool,
   .doc = "accelerated mode (LOSSY): the flow matching's big GEMMs as "
          "dynamic-int8 matmul2d, ~1e-2 per GEMM. MATRIX CORES ONLY -- an "
          "M5 path; any other box stays dense. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 GEMM i8_gemm runs, MiniMax-Music3 and ACE-Music's "
          "DiT (YuE2 runs accurate; on ACE-Music, M5 Ultra, 'token' renders "
          "a 768-row window in 0.46 s against 0.76): 'accurate' (default; the flow-matching transformer "
          "kept 16-bit, its weights quantized per call at groups of 64: "
          "~1.1x the 16-bit flow matching on a base M5), 'fast' (its block "
          "weights HELD as rotated int8 at groups of 512: ~1.4x), 'token' "
          "(int8 per weight row x per token after a 256-wide Hadamard "
          "rotation: ~1.7x, the song still nearer the reference's fp32 "
          "than the reference's own bf16) or 'token_plain' (the same "
          "unrotated: no faster, and several times further). The last "
          "three hold the transformer in 2.5 GB where 16-bit takes 4.9, "
          "converted once as it loads from whatever the checkpoint stores "
          "(F32, F16 or BF16). Env VPIPE_I8_TIER overrides",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "ane_ffn", .type = ConfigType::Bool,
   .doc = "accelerated feed-forward (fp16): the flow-matching pass's "
          "SwiGLU rows split between the Apple Neural Engine and the GPU, "
          "run concurrently -- exact up to the ANE's fp16 (MEASURED "
          "0.0206 from the reference's fp32 against the GPU's 0.0191). "
          "For the M4 series, which has no GPU matrix cores. One module "
          "of fixed size whatever the song's length; the resource plan "
          "decides whether it fits",
   .def_bool = false},
  {.key = "ane_rows", .type = ConfigType::Real,
   .doc = "share of the feed-forward's rows given to the ANE; 0 (default) "
          "balances from the two engines' measured times",
   .def_real = 0.0},
  {.key = "ane_layers", .type = ConfigType::Int,
   .doc = "cap on how many of the 28 layers split; 0 (default) = all",
   .def_int = 0},
  {.key = "sage_attn", .type = ConfigType::Bool,
   .doc = "accelerated attention (LOSSY): the flow matching's QK^T in "
          "INT8, K smoothed by its mean. MATRIX CORES ONLY -- an M5 "
          "instruction; any other box says so once and stays dense",
   .def_bool = false},
  {.key = "sage_dense_layers", .type = ConfigType::Int,
   .doc = "leading layers left in the tensor dtype by sage_attn",
   .def_int = 0},
  {.key = "sage_pv8", .type = ConfigType::Bool,
   .doc = "with sage_attn, the P*V in int8 too (ACE-Music's DiT only; "
          "MATRIX CORES ONLY)",
   .def_bool = false},
  {.key = "sol_attn", .type = ConfigType::Bool,
   .doc = "accelerated attention (LOSSY): Sol-Attn routes whole key "
          "blocks of the flow matching's attention over [text prefix ; "
          "song tokens ; latents], attending the ones a proxy score keeps "
          "and standing in for the rest with centroids. The text prefix "
          "-- instruction, style, lyrics, score -- is always attended "
          "exactly",
   .def_bool = false},
  {.key = "sol_tau", .type = ConfigType::Real,
   .doc = "Sol-Attn threshold in standard deviations of a query block's "
          "own proxy-score distribution; HIGHER keeps fewer blocks. 0 is "
          "not dense: below-average blocks are still dropped",
   .def_real = 0.0},
  {.key = "sol_dense_layers", .type = ConfigType::Int,
   .doc = "leading layers left dense by sol_attn",
   .def_int = 1},
  {.key = "sol_key_block", .type = ConfigType::Int,
   .doc = "keys per Sol centroid: 32 or 64; 0 (default) takes 64",
   .def_int = 0},
  {.key = "sol_local_radius", .type = ConfigType::Int,
   .doc = "key blocks either side of a query's own that are always exact",
   .def_int = 1},
  {.key = "sol_threshold", .type = ConfigType::String,
   .doc = "the routing threshold's spread estimate: 'diag' (default) or "
          "'exact' (the key centroids' full covariance); one tau keeps "
          "different fractions under the two",
   .def_str = "diag", .extra = kSolThreshChoices},
};
const PortSpec kIports[] = {
  {.name = "prompt",
   .doc = "OPTIONAL FlexData: a string (the lyrics) or an object with any "
          "of style / tags / caption, lyrics, abc, cot, seed, cfg_scale "
          "(ACE-Music also: language, duration, bpm, keyscale, "
          "timesignature, instrumental, score); absent keys fall back to "
          "config. One song per beat. Unwired, the stage writes one song "
          "from its config",
   .type = &typeid(FlexDataPayload),
   .tags = "text", .clock_group = 0},
  {.name = "model_config",
   .doc = "OPTIONAL: the model's own parameters from its family's "
          "model-config source (ace-music-model-config). Load-time: the "
          "first beat configures the model; a later beat that differs is "
          "reported and not applied. Another family's is ignored. "
          "Unwired: the release's defaults",
   .type = &typeid(FlexDataPayload), .tags = "model-config",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "audio_latent",
   .doc = "f32 latent audio (latents_per_second in the sideband): YuE2 "
          "[1, 64, frames] at 25 a second, MiniMax-Music3 [1, 128, "
          "latents] at 44100 / 512, ACE-Music [1, 128, frames] at 25 a "
          "second in overlapping windows (several beats a song, the "
          "sideband's ace_music_window saying which); decode with "
          "audio-vae-decode, which hands on one PCM beat a song",
   .type = &typeid(TensorBeatPayload),
   .tags = "latent", .clock_group = 0},
  {.name = "score",
   .doc = "FlexData string: the song's ABC score (planned, or the one "
          "supplied). Not written for cot=off",
   .type = &typeid(FlexDataPayload),
   .tags = "text", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "generate-audio",
  .doc       = "Generates a song from a style prompt and lyrics (YuE2, "
               "MiniMax-Music3 or ACE-Music V1 Flash, metal): writes the "
               "song's tokens -- YuE2 and ACE-Music after planning an ABC "
               "score -- then flow-matches them to latent audio for "
               "audio-vae-decode (ACE-Music in windows, as they come).",
  .display_name = "Generate Audio",
  .category  = StageCategory::Generative,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

GenerateAudioStage::GenerateAudioStage(const SessionContextIntf* s,
                                       std::string id,
                                       std::vector<InEdge> iports,
                                       FlexData config)
  : TypedStage<GenerateAudioStage>(s, std::move(id), iports,
                                   std::move(config)),
    _prompt_wired(
        !iports.empty() && iports[0].v != nullptr)
{
  _hf_dir = attr_str("hf_dir");
  _style = attr_str("style");
  _lyrics = attr_str("lyrics");
  _abc = attr_str("abc");
  _cot = attr_str("cot");
  _seed = attr_int("seed");
  _cfg_scale = attr_real("cfg_scale");
  _ode_steps = (int)attr_int("ode_steps");
  _max_seconds = attr_real("max_seconds");
  _abc_temperature = attr_real("abc_temperature");
  _abc_top_p = attr_real("abc_top_p");
  _abc_top_k = (int)attr_int("abc_top_k");
  _abc_penalty = attr_real("abc_repetition_penalty");
  _song_temperature = attr_real("song_temperature");
  _song_top_p = attr_real("song_top_p");
  _song_top_k = (int)attr_int("song_top_k");
  _song_penalty = attr_real("song_repetition_penalty");
  _flow_cfg = attr_real("flow_cfg_scale");
  if (_hf_dir.empty()) {
    fail_config(fmt("GenerateAudioStage('{}'): config.hf_dir is required",
                    this->id()));
  }
  if (_cot != "full" && _cot != "melody" && _cot != "off") {
    fail_config(fmt("GenerateAudioStage('{}'): cot must be full, melody or "
                    "off (got '{}')", this->id(), _cot));
  }
  if (_ode_steps < 0) {
    fail_config(fmt("GenerateAudioStage('{}'): ode_steps must be >= 0",
                    this->id()));
  }
  {
    std::string q = attr_str("lm_quant");
    if (q.empty()) { q = "w8"; }
    if (q != "w8" && q != "bf16") {
      fail_config(fmt("GenerateAudioStage('{}'): lm_quant must be \"w8\" "
                      "or \"bf16\" (got \"{}\")", this->id(), q));
    }
    _lm_quant_bits = q == "bf16" ? 0 : 8;
  }
  // The tiers, SETTLED: an out-of-range value is the one it falls back
  // to, said once, so the model never re-checks.
  _i8_gemm = attr_bool("i8_gemm");
  _autotune = attr_bool("autotune");
  {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "token_plain" ? 3 : t == "token" ? 2 : t == "fast" ? 1
                                                                       : 0;
    if (!t.empty() && t != "accurate" && _i8_tier == 0) {
      fail_config(fmt("GenerateAudioStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
    }
  }
  _ane_ffn = attr_bool("ane_ffn");
  _ane_rows = std::clamp(attr_real("ane_rows"), 0.0, 1.0);
  _ane_layers = (int)std::max<std::int64_t>(0, attr_int("ane_layers"));
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = attr_bool("sage_pv8");
  _sage_dense_layers =
      (int)std::max<std::int64_t>(0, attr_int("sage_dense_layers"));
  _sol_attn = attr_bool("sol_attn");
  _sol_tau = attr_real("sol_tau");
  if (!std::isfinite(_sol_tau)) { _sol_tau = 0.0; }
  _sol_dense_layers =
      (int)std::max<std::int64_t>(0, attr_int("sol_dense_layers"));
  _sol_local_radius =
      (int)std::max<std::int64_t>(-1, attr_int("sol_local_radius"));
  {
    const std::string t = attr_str("sol_threshold");
    genai::sol::Threshold th = genai::sol::Threshold::kDiag;
    if (!t.empty() && !genai::sol::parse_threshold(t, &th)) {
      fail_config(fmt("GenerateAudioStage('{}'): sol_threshold must be "
                      "'diag' or 'exact' (got '{}')", this->id(), t));
    }
    _sol_exact = th == genai::sol::Threshold::kExact;
  }
  {
    const std::int64_t kb = attr_int("sol_key_block");
    _sol_key_block = (kb == 32 || kb == 64) ? (int)kb : 0;
    if (kb != 0 && _sol_key_block == 0) {
      session()->warn(fmt("GenerateAudioStage('{}'): sol_key_block {} is "
                          "not 32 or 64; using 64", this->id(), kb));
    }
  }
  allocate_oports(spec().oports.size());
}

GenerateAudioStage::~GenerateAudioStage() = default;

const StageSpec&
GenerateAudioStage::spec() const noexcept
{
  return kSpec;
}

std::string
GenerateAudioStage::ane_claim_label_() const
{
  return "generate-audio:" + this->id();
}

std::string
GenerateAudioStage::scratch_label_() const
{
  return "generate-audio:" + this->id();
}

// Read once a directory: family() is asked at every plan and claim. Only
// an answer is kept -- a directory not there yet (fetched later in the
// same launch) is read again.
GenerateAudioStage::Family
GenerateAudioStage::family() const
{
  if (_hf_dir.empty()) { return Family::kNone; }
  {
    std::lock_guard<std::mutex> lk(_family_mu);
    if (_family_dir == _hf_dir) { return _family; }
  }
  const Family f = read_family_();
  if (f != Family::kNone) {
    std::lock_guard<std::mutex> lk(_family_mu);
    _family_dir = _hf_dir;
    _family = f;
  }
  return f;
}

GenerateAudioStage::Family
GenerateAudioStage::read_family_() const
{
  const std::filesystem::path root(resolve_model_dir(session(), _hf_dir));
  // MOSS-SoundEffect has no root config.json. Its transformer config
  // would otherwise be unread here and the song booked as YuE2.
  {
    std::ifstream mi(root / "model_index.json");
    if (mi) {
      try {
        const FlexData fd = FlexData::from_json(mi);
        if (fd.is_object()) {
          auto o = fd.as_object();
          if (o.contains("_class_name") &&
              o.at("_class_name").is_string() &&
              o.at("_class_name").as_string() ==
                  "MossSoundEffectPipeline") {
            return Family::kMossSfx;
          }
        }
      } catch (const std::exception&) {
      }
    }
  }
  std::ifstream in(root / "config.json");
  if (!in) { return Family::kNone; }
  try {
    const FlexData fd = FlexData::from_json(in);
    if (!fd.is_object()) { return Family::kNone; }
    auto o = fd.as_object();
    const std::string t = o.contains("model_type") &&
                                  o.at("model_type").is_string()
                              ? std::string(o.at("model_type").as_string())
                              : std::string();
    if (t == "minimax_music3") { return Family::kMusic3; }
    // ACE-Music's root config names the model, not a model_type.
    if (o.contains("model") && o.at("model").is_string() &&
        o.at("model").as_string() == "ace-music-v1-flash") {
      return Family::kAce;
    }
    if (t == "yue2") { return Family::kYue2; }
  } catch (const std::exception&) {
  }
  return Family::kNone;
}

std::vector<std::string>
GenerateAudioStage::music3_dirs_() const
{
  const std::filesystem::path root(resolve_model_dir(session(), _hf_dir));
  std::vector<std::string> v;
  for (const char* sub : {"language_model", "rvq_depth_decoder",
                          "condition_encoder", "transformer"}) {
    v.push_back((root / sub).string());
  }
  return v;
}

int
GenerateAudioStage::music3_dit_tier() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  return genai::MetalMusic3Dit::effective_i8_tier(
      _i8_gemm ? _i8_tier : -1, mc != nullptr && mc->supports_matrix_cores());
#else
  return -1;
#endif
}

bool
GenerateAudioStage::music3_swaps() const
{
  if (family() != Family::kMusic3) { return false; }
  if (const char* e = std::getenv("VPIPE_MUSIC3_SWAP")) {
    return std::atoi(e) != 0;
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  const std::size_t ram = model_memory::phys_ram();
  if (ram == 0) { return false; }
  // The four parts as they will be held, a song's working set at the
  // plan's bounds (both halves'), and the revisable cushion. Total RAM,
  // not free memory: every pass must answer alike.
  const std::string root = resolve_model_dir(session(), _hf_dir);
  const SongBytes b = song_bytes_(-1, -1, false);
  const std::size_t need =
      genai::MetalMusic3Ar::lm_weight_bytes(root, _lm_quant_bits) +
      genai::MetalMusic3Ar::depth_weight_bytes(root, _lm_quant_bits) +
      genai::MetalMusic3Dit::condition_weight_bytes(root) +
      genai::MetalMusic3Dit::transformer_weight_bytes(root,
                                                      music3_dit_tier()) +
      b.held + b.flow + b.handoff + model_memory::kHeadroom;
  return ram < need;
#else
  return false;
#endif
}

// ---- ACE-Music: what it reads and holds ------------------------------

std::string
GenerateAudioStage::ace_lm_dir() const
{
  if (_hf_dir.empty()) { return ""; }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  const std::string f = genai::ace_music::choose_lm_folder(
      root, _ace.lm, model_memory::phys_ram());
  if (f.empty()) { return ""; }
  return (std::filesystem::path(root) / f).string();
}

std::string
GenerateAudioStage::ace_dit_dir_() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty()) { return ""; }
  return genai::MetalAceMusicDit::dit_dir(
      resolve_model_dir(session(), _hf_dir));
#else
  return "";
#endif
}

std::string
GenerateAudioStage::ace_drafter_dir_() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty() || _ace.drafter == 0) { return ""; }
  // `auto` loads it for the bf16 language model alone. MEASURED, a
  // three-minute song: the MLX packs a loss or a tie on both boxes (M5
  // Ultra, the whole graph at a fixed length, wall plain / drafted:
  // 8-bit 49.6 / 50.8 s, 4-bit 44.7 / 45.1; M4 Pro music tokens a second
  // 94.5 / 82.4, 142.8 / 143.3: a verify's rows cost more than the steps
  // they save); bf16 a gain on both (Ultra 57.7 / 54.5 s, its verify
  // rows on the dense GEMVs and the drafter's on the matrix units; M4
  // Pro 57.6 / 70.4 music tokens a second).
  if (_ace.drafter < 0) {
    const std::string lm = ace_lm_dir();
    if (lm.empty() ||
        std::filesystem::path(lm).filename().string() != "lm") {
      return "";
    }
  }
  const std::filesystem::path d =
      std::filesystem::path(resolve_model_dir(session(), _hf_dir)) /
      "drafter";
  std::error_code ec;
  if (!std::filesystem::exists(d / "config.json", ec)) { return ""; }
  return d.string();
#else
  return "";
#endif
}

GenerateAudioStage::AceDitTiers
GenerateAudioStage::ace_dit_tiers_() const
{
  AceDitTiers t;
#ifdef VPIPE_BUILD_APPLE_SILICON
  // The backbone's tiers as this box runs them (matrix cores only): the
  // load, its holding and its booking alike.
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  t.i8_tier =
      genai::relayvsr::effective_i8_tier(_i8_gemm ? _i8_tier : -1, mx);
  t.autotune = _autotune;
  t.sage_attn = _sage_attn && mx;
  t.sage_pv8 = t.sage_attn && _sage_pv8;
#endif
  return t;
}

namespace {

#ifdef VPIPE_BUILD_APPLE_SILICON
bool
ace_dit_config_(const GenerateAudioStage::AceDitTiers& t,
                const std::string& dd, genai::MetalAceMusicDit::Config* c)
{
  if (dd.empty() ||
      !genai::MetalAceMusicDit::config_from_dir(dd, c, nullptr)) {
    return false;
  }
  c->i8_tier = t.i8_tier;
  c->autotune = t.autotune;
  c->sage_attn = t.sage_attn;
  c->sage_pv8 = t.sage_pv8;
  return true;
}
#endif

}  // namespace

#ifdef VPIPE_BUILD_APPLE_SILICON
// What a load of the DiT holds (both towers and the backbone).
std::size_t
GenerateAudioStage::ace_dit_held_(const std::string& dd) const
{
  genai::MetalAceMusicDit::Config c;
  if (!ace_dit_config_(ace_dit_tiers_(), dd, &c)) { return 0; }
  return (std::size_t)genai::MetalAceMusicDit::held_bytes(
      c, genai::MetalAceMusicDit::kAll);
}
#endif

bool
GenerateAudioStage::ace_swaps() const
{
  if (family() != Family::kAce) { return false; }
  if (const char* e = std::getenv("VPIPE_ACE_MUSIC_SWAP")) {
    return std::atoi(e) != 0;
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  const std::size_t ram = model_memory::phys_ram();
  if (ram == 0) { return false; }
  // Both models as they will be held, a song's working set at the plan's
  // bounds (both halves') and the revisable cushion, against TOTAL RAM:
  // every pass must answer alike (music3_swaps' rule).
  const std::string lm = ace_lm_dir();
  const SongBytes b = song_bytes_(-1, -1, false);
  const std::size_t need =
      (lm.empty() ? 0 : AceLm::held_bytes(lm, session())) +
      ace_dit_held_(ace_dit_dir_()) + b.held + b.flow +
      model_memory::kHeadroom;
  return ram < need;
#else
  return false;
#endif
}

std::size_t
GenerateAudioStage::ace_held_bytes() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return (_ace_lm ? _ace_lm->resident_bytes() : 0) +
         (_ace_dit ? (std::size_t)_ace_dit->held() : 0);
#else
  return 0;
#endif
}

std::size_t
GenerateAudioStage::ace_scratch_bytes() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _ace_dit ? (std::size_t)_ace_dit->scratch_held() : 0;
#else
  return 0;
#endif
}

// ---- the model config (iport1) ------------------------------------------

void
GenerateAudioStage::reset_run_state()
{
  // The launch's constant model config (delivered before this reset);
  // else "no opinion" again.
  _cfg_constant = !_model_cfg_launch.is_null();
  take_model_config_(_model_cfg_launch);
  _model_cfg_launch = FlexData{};
  _cfg_taken = false;
  _cfg_warned = false;
  _ace_tried = false;
}

void
GenerateAudioStage::apply_constant(unsigned iport, const FlexData& beat)
{
  if (iport != kModelCfgPort) { return; }
  // Planning sees it now (declare_resources: the LM folder, the window
  // or the whole song); reset_run_state restores it, since it runs after.
  _model_cfg_launch = beat;
  _cfg_constant = true;
  take_model_config_(beat);
}

void
GenerateAudioStage::take_model_config_(const FlexData& beat)
{
  _model_cfg = beat;
  _ace = genai::ace_music::Params{};
  _p_err.clear();
  _p_note.clear();
  if (beat.is_null()) { return; }
  const std::string fam = model_config::family_of(beat);
  const Family f = family();
  if (f != Family::kAce) {
    // The other families read no model config.
    _p_note = fmt("the model config is for '{}', which this stage's model "
                  "is not; its keys are not applied",
                  fam.empty() ? std::string("no family") : fam)();
    return;
  }
  if (!fam.empty() && fam != genai::ace_music::Params::kFamily) {
    _p_note = fmt("the model config is for '{}', and this model is "
                  "ACE-Music ('{}'); its keys are not applied", fam,
                  genai::ace_music::Params::kFamily)();
    return;
  }
  if (!genai::ace_music::Params::from_flex(beat, &_ace, &_p_err)) {
    _ace = genai::ace_music::Params{};
  }
}

Job
GenerateAudioStage::drain_model_config_(RuntimeContext& ctx)
{
  if (ctx.num_iports() <= kModelCfgPort ||
      !ctx.iport_connected(kModelCfgPort)) {
    co_return;
  }
  const bool ace = family() == Family::kAce;
  // The first beat configures a model not yet loaded (one from a source
  // that is not a constant); with the model loaded it is the constant
  // already applied.
  if (!_cfg_taken) {
    _cfg_taken = true;
    auto b = co_await ctx.read(kModelCfgPort);
    const auto* fd = dynamic_cast<const FlexDataPayload*>(b.get());
    if (fd != nullptr && !_cfg_constant) {
      take_model_config_(fd->data);
      if (!ace && !_p_note.empty()) {
        session()->warn(fmt("GenerateAudioStage('{}'): {}", this->id(),
                            _p_note));
      }
    } else if (fd != nullptr && fd->data.to_json() != _model_cfg.to_json() &&
               !_cfg_warned) {
      _cfg_warned = true;
      session()->warn(fmt("GenerateAudioStage('{}'): a model config beat "
                          "differs from the one the model loaded with; it "
                          "is load-time and is not applied", this->id()));
    }
#ifdef VPIPE_BUILD_APPLE_SILICON
    if (ace && !_ace_tried) { initialize_ace_(); }
#endif
  }
  // Later beats (a trigger-wired source): read so the source never
  // waits, reported once where they differ.
  while (ctx.backlog(kModelCfgPort) > 0) {
    auto b = co_await ctx.read(kModelCfgPort);
    if (!b) { break; }
    const auto* fd = dynamic_cast<const FlexDataPayload*>(b.get());
    if (fd != nullptr && fd->data.to_json() != _model_cfg.to_json() &&
        !_cfg_warned) {
      _cfg_warned = true;
      session()->warn(fmt("GenerateAudioStage('{}'): a model config beat "
                          "differs from the one the model loaded with; it "
                          "is load-time and is not applied", this->id()));
    }
  }
}

int
GenerateAudioStage::plan_frames_() const
{
  // The protocol's song budget (9000 tokens, one latent frame each), or
  // max_seconds when that is shorter.
  int frames = 9000;
  if (family() == Family::kMossSfx) {
    return genai::moss_sfx::latent_frames(genai::moss_sfx::kDefaultHop);
  }
  if (family() == Family::kAce) {
    frames = kAceMaxFrames;
    if (_max_seconds > 0.0) {
      frames = std::min(frames,
                        std::max(2, (int)std::floor(_max_seconds * 25.0)));
    }
    return frames;
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  frames = family() == Family::kMusic3
               ? genai::music3::kMaxFrames
               : genai::yue2::Sampling::semantic_default().max_tokens;
#endif
  if (_max_seconds > 0.0) {
    frames = std::min(frames, family() == Family::kMusic3
                                  ? std::max(1, (int)(_max_seconds * 25.0))
                                  : (int)std::ceil(_max_seconds * 25.0));
  }
  return frames;
}

GenerateAudioStage::SongBytes
GenerateAudioStage::song_bytes_(int prefix, int frames, bool guided) const
{
  SongBytes b;
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty()) { return b; }
  if (family() == Family::kMossSfx) {
    namespace ms = genai::moss_sfx;
    const int fr = plan_frames_();
    genai::MetalMossSfxDit::Config dc;
    (void)genai::MetalMossSfxDit::config_from_dir(
        resolve_model_dir(session(), _hf_dir), &dc, nullptr);
    b.flow = genai::MetalMossSfxDit::plan_scratch_bytes(dc, moss_dit_tier());
    b.held = moss_text_run_bytes_();
    b.decode = genai::MetalMossSfxVae::plan_scratch_bytes(fr);
    b.pcm = (std::size_t)ms::kSampleRate * ms::kMaxSeconds * 4;
    return b;
  }
  if (family() == Family::kAce) {
    // ACE-Music: the language model's one sequence (prompt, plan, score,
    // music tokens), the DiT's towers and one window -- the whole song in
    // one when it is not streamed -- and, downstream, the decoder's chunk
    // scratch and one window's PCM (the timeline's held-back context too).
    namespace ace = genai::ace_music;
    if (frames < 0) { frames = plan_frames_(); }
    if (prefix < 0) {
      prefix = kAceTextTokens;
      if (!_prompt_wired) {
        // The config's own texts: a byte-level BPE never yields more
        // tokens than the text has bytes.
        prefix = std::min<int>(
            prefix, (int)(_style.size() + _lyrics.size() + _abc.size()) +
                        512);
      }
    }
    frames = std::max(frames, 2);
    const int score = _ace.score == 0 ? 0 : kAceScoreTokens;
    const int tokens = std::min<int>(
        ace::kLmContext, prefix + kAcePlanTokens + score + frames);
    const std::string lm = ace_lm_dir();
    const std::string ddir = ace_drafter_dir_();
    if (!lm.empty()) {
      b.held = AceLm::run_bytes(lm, session(), tokens, _ace.depth,
                                !ddir.empty());
    }
    if (!ddir.empty()) {
      b.held += ace::MetalAceMusicDrafter::run_bytes(tokens +
                                                     ace::kDraftMax + 1);
    }
    const bool whole = !_ace.streaming;
    const int rows = whole ? frames + frames % 2 : ace::DitTimeline::kWindow;
    genai::MetalAceMusicDit::Config dc;
    const std::string dd = ace_dit_dir_();
    if (ace_dit_config_(ace_dit_tiers_(), dd, &dc)) {
      b.flow =
          genai::MetalAceMusicDit::tower_scratch_bytes(
              dc, std::max(dc.prompt_max_ids, dc.lyric_max_ids)) +
          genai::MetalAceMusicDit::window_scratch_bytes(
              dc, dc.prompt_max_ids + dc.lyric_max_ids, rows) +
          genai::MetalAceMusicDit::window_host_bytes(rows) +
          // The noise (a window's, or the song's) and the latent rows the
          // stage keeps as the windows' reference, on the host.
          (std::size_t)(rows + frames) * dc.latent * 4;
    }
    genai::MetalAceMusicDecoder::Config vc;
    const std::string vd = genai::MetalAceMusicDecoder::decoder_dir(
        resolve_model_dir(session(), _hf_dir));
    if (!vd.empty() &&
        genai::MetalAceMusicDecoder::config_from_dir(vd, &vc, nullptr)) {
      b.decode = genai::MetalAceMusicDecoder::decode_scratch_bytes(vc, rows) +
                 genai::MetalAceMusicDecoder::decode_host_bytes(vc, rows);
      // A window's PCM (planar stereo f32) and what the timeline holds
      // back of it, plus the latent beat itself; and the song's PCM twice
      // (audio-vae-decode hands a song on as one beat: the windows' PCM
      // held until its end, then joined into the beat's -- the pieces
      // freed as they are copied). A decoder told `stream_pieces` holds
      // less.
      const std::size_t song_pcm =
          (std::size_t)frames * vc.samples_per_latent * 2 * 4;
      b.pcm = (std::size_t)(rows + genai::AcePcmTimeline::kContext) *
                  vc.samples_per_latent * 2 * 4 +
              (std::size_t)rows * vc.latent_channels * 4 + 2 * song_pcm;
    }
    (void)guided;
    return b;
  }
  if (family() == Family::kMusic3) {
    // MiniMax-Music3: the AR half's two contexts and the hidden-state
    // handoff, and the DiT's window, all kept once allocated; the decode
    // downstream at its vocoder's config, of the song's stitched latents.
    //
    // At plan time the bounds are the protocol's: a prompt of up to 5000
    // tokens (the prefill's activations), and as many frames as the
    // shortest prompt leaves in the context (the handoff) -- the K/V is
    // the context's whole either way.
    const std::string root = resolve_model_dir(session(), _hf_dir);
    genai::MetalMusic3Ar::Config ac;
    (void)genai::MetalMusic3Ar::config_from_dir(root, &ac, nullptr);
    ac.lm_quant_bits = _lm_quant_bits;
    if (frames < 0) {
      frames = std::min(plan_frames_(), ac.context - 4);
    }
    if (prefix < 0) {
      // A prompt beat can bring up to the protocol's 5000 tokens; the
      // config's own caption and lyrics are known now, and a byte-level
      // BPE never yields more tokens than the text has bytes.
      prefix = genai::music3::kMaxPromptTokens;
      if (!_prompt_wired) {
        prefix = std::min<int>(
            prefix, (int)genai::music3::prompt_text(_style, _lyrics).size());
      }
    }
    frames = std::max(frames, 1);
    genai::MetalMusic3Dit::Config dc;
    (void)genai::MetalMusic3Dit::config_from_dir(root, &dc, nullptr);
    auto* mc = session() ? session()->services()->metal_compute() : nullptr;
    b.held = genai::MetalMusic3Ar::run_bytes(
        ac, prefix, frames, mc != nullptr && mc->supports_matrix_cores());
    b.flow = genai::MetalMusic3Dit::window_scratch_bytes(dc,
                                                         music3_dit_tier());
    b.handoff = genai::MetalMusic3Ar::handoff_bytes(ac, frames);
    genai::MetalOobleckDecoder::Config vc;
    (void)genai::MetalOobleckDecoder::config_from_dir(
        (std::filesystem::path(root) / "vocoder").string(), &vc, nullptr);
    genai::MetalOobleckDecoder::decode_cost(
        vc, genai::MetalOobleckDecoder::kDefaultCoreFrames,
        genai::music3::stitched_latents(frames), &b.pcm, &b.decode);
    (void)guided;
    return b;
  }
  // The checkpoint's own dims (defaults when there is no readable config:
  // a plan has to say something before the model exists).
  genai::MetalYue2Model::Config cfg;
  (void)genai::MetalYue2Model::config_from_dir(
      resolve_model_dir(session(), _hf_dir), &cfg);
  if (frames < 0) { frames = plan_frames_(); }
  if (prefix < 0) {
    prefix = kPlanTextTokens + (_cot == "off" ? 0 : kPlanScoreTokens);
  }
  // The song phase decodes a negative context beside the prompt whenever
  // guidance is not 1: what the config asks for, or what a beat did.
  const bool cfg_guided = _cfg_scale >= 0.0 ? _cfg_scale != 1.0
                                            : _cot == "off";
  const auto r = genai::MetalYue2Model::run_bytes(cfg, prefix, frames,
                                                  guided || cfg_guided);
  b.held = r.held;
  b.transient = r.transient;
  // Sol's routing scratch is the model's for the rest of the run too:
  // the queries are the latent rows, the keys everything before them.
  if (_sol_attn) {
    auto* mc = session() ? session()->services()->metal_compute() : nullptr;
    const int keys = std::min(cfg.context, prefix + 2 * frames + 3);
    b.held += genai::MetalSolAttention::scratch_bytes(
        cfg.n_heads, cfg.n_kv_heads, keys, cfg.head_dim,
        _sol_key_block > 0 ? _sol_key_block : genai::sol::kBlock,
        mc != nullptr && mc->supports_matrix_cores());
  }
  // The decode downstream, at YuE2-Vae's released config and the tile a
  // loaded decoder uses: the arena is the tile's, the PCM the song's.
  genai::MetalOobleckDecoder::decode_cost(
      genai::MetalOobleckDecoder::Config{},
      genai::MetalOobleckDecoder::kDefaultCoreFrames, frames, &b.pcm,
      &b.decode);
#else
  (void)prefix;
  (void)frames;
  (void)guided;
#endif
  return b;
}

void
GenerateAudioStage::revise_song_bytes_(const SongBytes& b)
{
  auto* mgr = session() ? session()->services()->generative_model_manager()
                        : nullptr;
  if (mgr == nullptr) { return; }
  const std::string l = scratch_label_();
  auto up = [&](std::size_t want, std::size_t& booked, const char* sfx) {
    if (want <= booked) { return; }
    booked = want;
    mgr->revise_scratch(l + sfx, want);
  };
  up(b.held, _booked.held, "/held");
  up(b.transient, _booked.transient, "/ode");
  up(b.flow, _booked.flow, "/flow");
  up(b.handoff, _booked.handoff, "/handoff");
  up(b.decode, _booked.decode, "/audio-decode");
  up(b.pcm, _booked.pcm, "/pcm");
}

std::size_t
GenerateAudioStage::held_scratch_bytes() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (family() == Family::kAce) { return ace_scratch_bytes(); }
  if (family() == Family::kMusic3) {
    return (_m3_ar ? _m3_ar->held_scratch_bytes() : 0) +
           (_m3_dit ? _m3_dit->scratch_bytes() : 0);
  }
  if (family() == Family::kMossSfx) {
    return _sfx_dit ? _sfx_dit->scratch_bytes() : 0;
  }
  return _model ? _model->held_scratch_bytes() : 0;
#else
  return 0;
#endif
}

std::vector<ResourceClaim>
GenerateAudioStage::declare_resources() const
{
  if (_hf_dir.empty()) { return {}; }
  if (family() == Family::kMossSfx) {
#ifdef VPIPE_BUILD_APPLE_SILICON
    return declare_moss_resources_();
#else
    return {};
#endif
  }
  if (family() == Family::kAce) { return declare_ace_resources_(); }
  // MiniMax-Music3 holds four parts of its repository; the vocoder is
  // audio-vae-decode's, and anything else there (the original layout's
  // files) loads nowhere.
  const bool m3 = family() == Family::kMusic3;
  // MiniMax-Music3's halves taking turns: each in its own phase -- a rule
  // of this stage's own figures and the box (music3_swaps), so it is
  // certain before anything loads and the same whatever the graph holds.
  const bool swap = m3 && music3_swaps();
  std::vector<ResourceClaim> c;
  if (swap) {
    const auto d = music3_dirs_();
    c = model_memory::weight_claims_in_phase({d[0], d[1]},
                                             model_memory::kPhaseCondition);
    for (ResourceClaim& r : model_memory::weight_claims_in_phase(
             {d[2], d[3]}, model_memory::kPhaseDenoise)) {
      c.push_back(std::move(r));
    }
  } else {
    c = model_memory::weight_claims(
        m3 ? music3_dirs_()
           : std::vector<std::string>{resolve_model_dir(session(), _hf_dir)});
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // ... each booked at what it HOLDS, not at its size on disk (28.3 GB of
  // which 13.3 is held at lm_quant w8): the LM's layers built w8 and only
  // two windows of its 200000-row tables, the F32 DiT and condition
  // encoder narrowed to f16 -- or the DiT's blocks in their int8 layout.
  // The planner never books one above the checkpoint.
  if (m3 && c.size() == 4) {
    const std::string root = resolve_model_dir(session(), _hf_dir);
    const std::size_t held[4] = {
        genai::MetalMusic3Ar::lm_weight_bytes(root, _lm_quant_bits),
        genai::MetalMusic3Ar::depth_weight_bytes(root, _lm_quant_bits),
        genai::MetalMusic3Dit::condition_weight_bytes(root),
        genai::MetalMusic3Dit::transformer_weight_bytes(root,
                                                        music3_dit_tier())};
    for (int i = 0; i < 4; ++i) {
      if (held[i] > 0) {
        bag::set_integer(c[(std::size_t)i].extra,
                         model_memory::kClaimHeldBytes,
                         (std::int64_t)held[i]);
      }
    }
  }
#endif
  const SongBytes b = song_bytes_(-1, -1, false);
  const std::string l = scratch_label_();
  auto add = [&](std::vector<ResourceClaim> v) {
    c.insert(c.end(), v.begin(), v.end());
  };
  // The KV pool and the NAR scratch are allocated by the first song and
  // kept: UNPHASED, alive through the audio decode and whatever follows --
  // unless MiniMax-Music3's halves take turns, when each half's working
  // set goes with it and the hidden states pass from one to the other.
  add(model_memory::scratch_claims(
      l + "/held", b.held,
      swap ? model_memory::kPhaseCondition : std::string_view{}));
  add(model_memory::scratch_claims(l + "/ode", b.transient,
                                   model_memory::kPhaseDenoise));
  if (m3) {
    add(model_memory::scratch_claims(
        l + "/flow", b.flow,
        swap ? model_memory::kPhaseDenoise : std::string_view{}));
    add(model_memory::payload_claims(l + "/handoff", b.handoff,
                                     model_memory::kPhaseCondition,
                                     model_memory::kPhaseDenoise));
  }
  add(model_memory::scratch_claims(l + "/audio-decode", b.decode,
                                   model_memory::kPhaseDecodeAudio));
  add(model_memory::payload_claims(l + "/pcm", b.pcm,
                                   model_memory::kPhaseDecodeAudio,
                                   model_memory::kPhaseDecodeAudio));
#ifdef VPIPE_BUILD_APPLE_SILICON
  // The ANE module, in UNITS: CoreML holds those bytes and no ledger in
  // this process can see them. Granted or not at initialize().
  if (_ane_ffn && family() == Family::kYue2) {
    add(model_memory::coreml_claims(
        ane_claim_label_(), genai::MetalYue2Model::ane_runtime_bytes(), 1,
        model_memory::kPhaseDenoise));
  }
#endif
  return c;
}

std::vector<ResourceClaim>
GenerateAudioStage::declare_ace_resources_() const
{
  // The language model's folder, its drafter and dit/ (the decoder is
  // audio-vae-decode's), each at what it HOLDS.
  // Taking turns, each in its own phase with its working set.
  std::vector<ResourceClaim> c;
#ifdef VPIPE_BUILD_APPLE_SILICON
  const bool swap = ace_swaps();
  const std::string lm = ace_lm_dir(), dd = ace_dit_dir_();
  auto claim = [&](const std::string& dir, std::size_t held,
                   std::string_view phase) {
    if (dir.empty()) { return; }
    std::vector<ResourceClaim> v =
        phase.empty() ? model_memory::weight_claims({dir})
                      : model_memory::weight_claims_in_phase({dir}, phase);
    for (ResourceClaim& r : v) {
      if (held > 0) {
        bag::set_integer(r.extra, model_memory::kClaimHeldBytes,
                         (std::int64_t)held);
      }
      c.push_back(std::move(r));
    }
  };
  claim(lm, lm.empty() ? 0 : AceLm::held_bytes(lm, session()),
        swap ? model_memory::kPhaseCondition : std::string_view{});
  const std::string ddir = ace_drafter_dir_();
  claim(ddir,
        ddir.empty() ? 0
                     : genai::ace_music::MetalAceMusicDrafter::held_bytes(
                           ddir),
        swap ? model_memory::kPhaseCondition : std::string_view{});
  claim(dd, ace_dit_held_(dd),
        swap ? model_memory::kPhaseDenoise : std::string_view{});
  const SongBytes b = song_bytes_(-1, -1, false);
  const std::string l = scratch_label_();
  auto add = [&](std::vector<ResourceClaim> v) {
    c.insert(c.end(), v.begin(), v.end());
  };
  add(model_memory::scratch_claims(
      l + "/held", b.held,
      swap ? model_memory::kPhaseCondition : std::string_view{}));
  add(model_memory::scratch_claims(
      l + "/flow", b.flow,
      swap ? model_memory::kPhaseDenoise : std::string_view{}));
  add(model_memory::scratch_claims(l + "/audio-decode", b.decode,
                                   model_memory::kPhaseDecodeAudio));
  add(model_memory::payload_claims(l + "/pcm", b.pcm,
                                   model_memory::kPhaseDecodeAudio,
                                   model_memory::kPhaseDecodeAudio));
#endif
  return c;
}

StageMemory
GenerateAudioStage::declare_memory() const
{
  StageMemory m;
  if (_hf_dir.empty()) { return m; }
  const std::string d = resolve_model_dir(session(), _hf_dir);
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (family() == Family::kMossSfx) {
    const bool swap = moss_swaps();
    const std::string te = (std::filesystem::path(d) / "text_encoder").string();
    const std::string tr = (std::filesystem::path(d) / "transformer").string();
    m.hold(te, model_memory::dir_weights_bytes(te), 0, swap);
    m.hold(tr, genai::MetalMossSfxDit::transformer_weight_bytes(
                   d, moss_dit_tier()), 0, swap);
    const SongBytes b = song_bytes_(-1, -1, false);
    m.scratch = swap ? std::max(b.held, b.flow) : b.held + b.flow;
    m.outputs = {(std::size_t)plan_frames_() * 128 * 4};
    return m;
  }
  if (family() == Family::kAce) {
    const bool swap = ace_swaps();
    const std::string lm = ace_lm_dir(), dd = ace_dit_dir_();
    if (!lm.empty()) {
      m.hold(lm, AceLm::held_bytes(lm, session()), 0, swap);
    }
    if (const std::string ddir = ace_drafter_dir_(); !ddir.empty()) {
      m.hold(ddir, genai::ace_music::MetalAceMusicDrafter::held_bytes(ddir),
             0, swap);
    }
    if (!dd.empty()) { m.hold(dd, ace_dit_held_(dd), 0, swap); }
    const SongBytes b = song_bytes_(-1, -1, false);
    m.scratch = swap ? std::max(b.held, b.flow) : b.held + b.flow;
    const int rows = _ace.streaming ? genai::ace_music::DitTimeline::kWindow
                                    : plan_frames_() + 1;
    m.outputs = {(std::size_t)rows * 128 * 4};
    return m;
  }
#endif
  // What the model will HOLD: with lm_quant w8 the AR stack at w8. The
  // claims ledger sizes from disk and is corrected once it has loaded.
  std::size_t held = 0;
  std::size_t latent_ch = 64;
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (family() == Family::kMusic3) {
    const auto dirs = music3_dirs_();
    // What each part holds, as declare_resources books it, and whether the
    // stage lets go of it (the halves taking turns).
    const bool swap = music3_swaps();
    m.hold(dirs[0], genai::MetalMusic3Ar::lm_weight_bytes(d, _lm_quant_bits),
           0, swap);
    m.hold(dirs[1],
           genai::MetalMusic3Ar::depth_weight_bytes(d, _lm_quant_bits), 0,
           swap);
    m.hold(dirs[2], genai::MetalMusic3Dit::condition_weight_bytes(d), 0,
           swap);
    m.hold(dirs[3],
           genai::MetalMusic3Dit::transformer_weight_bytes(
               d, music3_dit_tier()), 0, swap);
    latent_ch = genai::music3::kLatentChannels;
    const SongBytes b = song_bytes_(-1, -1, false);
    // Taking turns, one half's working set at a time.
    m.scratch = (swap ? std::max(b.held, b.flow) : b.held + b.flow) +
                b.handoff;
    m.outputs = {(std::size_t)genai::music3::stitched_latents(plan_frames_()) *
                 latent_ch * 4};
    return m;
  }
  held = genai::MetalYue2Model::weight_bytes(d, _lm_quant_bits);
#endif
  (void)latent_ch;
  m.hold(d, held > 0 ? held : model_memory::dir_weights_bytes(d));
  // The report ledger's view of what declare_resources() claims: a song's
  // working set while it runs, and the latent it hands downstream (f32
  // [1, 64, frames]). The VAE decode's terms are claimed here too, but
  // they are that stage's to report.
  const SongBytes b = song_bytes_(-1, -1, false);
  m.scratch = b.held + b.transient;
  m.outputs = {(std::size_t)plan_frames_() * 64 * 4};
  return m;
}

Job
GenerateAudioStage::initialize(RuntimeContext& ctx)
{
  _one_shot_done = false;
  // What declare_resources() booked for this launch; a beat revises up.
  _booked = song_bytes_(-1, -1, false);
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty()) { co_return; }
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  if (mc == nullptr) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): no metal-compute backend; inert",
        this->id()));
    co_return;
  }
  // A relaunch re-enters here with the last run's model held: drop it
  // before loading, or the peak is two copies.
  _model.reset();
  _tok.reset();
  _m3_ar.reset();
  _m3_dit.reset();
  _ace_drafter.reset();
  _ace_lm.reset();
  _ace_dit.reset();
  _ace_lm_tok.reset();
  _ace_dit_tok.reset();
  _sfx_lm.reset();
  _sfx_dit.reset();
  const std::string dir = resolve_model_dir(session(), _hf_dir);
  if (family() == Family::kMossSfx) {
    initialize_moss_(dir);
    co_return;
  }
  if (family() == Family::kAce) {
    // A model config that is not a constant arrives with the first beat:
    // the models load then (drain_model_config_).
    if (ctx.num_iports() > kModelCfgPort &&
        ctx.iport_connected(kModelCfgPort) && !_cfg_constant) {
      co_return;
    }
    initialize_ace_();
    co_return;
  }
  if (!_p_note.empty() && !_model_cfg.is_null()) {
    session()->warn(fmt("GenerateAudioStage('{}'): {}", this->id(),
                        _p_note));
  }
  if (family() == Family::kMusic3) {
    initialize_music3_(dir);
    co_return;
  }
  genai::MetalYue2Model::Config cfg;
  std::string err;
  if (!genai::MetalYue2Model::config_from_dir(dir, &cfg, &err)) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): '{}' is not an audio generator this "
        "stage knows ({}); inert", this->id(), dir, err));
    co_return;
  }
  cfg.ar_quant_bits = _lm_quant_bits;
  cfg.autotune = _autotune;
  _tok = genai::Tokenizer::from_tiktoken(
      (std::filesystem::path(dir) / "qwen.tiktoken").string(),
      genai::yue2::tiktoken_specials(), session());
  if (!_tok) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): '{}' has no usable qwen.tiktoken; inert",
        this->id(), dir));
    co_return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  _model = genai::MetalYue2Model::load(
      genai::open_weight_set(dir, session()), mc, cfg, &err);
  if (!_model) {
    session()->error(fmt("GenerateAudioStage('{}'): YuE2 did not load: {}; "
                         "inert", this->id(), err));
    co_return;
  }
  {
    genai::MetalYue2Model::Accel a;
    a.i8_gemm    = _i8_gemm;
    a.autotune   = _autotune;
    a.ane_ffn    = _ane_ffn;
    a.ane_rows   = (float)_ane_rows;
    a.ane_layers = _ane_layers;
    a.sage.enabled      = _sage_attn;
    a.sage.dense_layers = _sage_dense_layers;
    a.sol.enabled      = _sol_attn;
    a.sol.tau          = (float)_sol_tau;
    a.sol.dense_layers = _sol_dense_layers;
    a.sol.key_block    = _sol_key_block;
    a.sol.local_radius = _sol_local_radius;
    a.sol.thresh = _sol_exact ? genai::sol::Threshold::kExact
                              : genai::sol::Threshold::kDiag;
    // WHETHER the ANE runs is the plan's grant, read here where it exists.
    if (a.ane_ffn) {
      const std::size_t bytes = genai::MetalYue2Model::ane_runtime_bytes();
      if (model_memory::coreml_grant(session(), ane_claim_label_(), bytes,
                                     1) <= 0) {
        session()->info(fmt(
            "GenerateAudioStage('{}'): ane_ffn was requested but the plan "
            "left no room for its module ({} MB); keeping the GPU",
            this->id(), bytes >> 20));
        a.ane_ffn = false;
      }
    }
    if (!_model->set_accel(a, &err)) {
      session()->error(fmt("GenerateAudioStage('{}'): {}; inert",
                           this->id(), err));
      _model.reset();
      co_return;
    }
  }
  // The claims ledger booked the checkpoint's disk size; correct it to
  // what the model holds (the AR stack at w8 holds 1.26 GB less).
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(dir, _model->resident_bytes());
  }
  session()->info(fmt(
      "GenerateAudioStage('{}'): YuE2 loaded in {:.1f} s ({:.2f} GB; AR "
      "{}; NAR on {} GEMMs, {} attention)", this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_model->resident_bytes() / 1e9,
      _model->ar_quantized() ? "w8 in memory" : "bf16",
      _model->uses_mma() ? "matmul2d" : "steel",
      _model->uses_attn_nax() ? "NAX" : "steel"));
#endif
  co_return;
}

#ifdef VPIPE_BUILD_APPLE_SILICON
void
GenerateAudioStage::initialize_music3_(const std::string& root)
{
  namespace fs = std::filesystem;
  genai::MetalMusic3Ar::Config ac;
  genai::MetalMusic3Dit::Config dc;
  std::string err;
  if (!genai::MetalMusic3Ar::config_from_dir(root, &ac, &err) ||
      !genai::MetalMusic3Dit::config_from_dir(root, &dc, &err)) {
    session()->error(fmt("GenerateAudioStage('{}'): '{}' is not a "
                         "MiniMax-Music3 layout this stage reads ({}); "
                         "inert", this->id(), root, err));
    return;
  }
  const std::string tj =
      (fs::path(root) / "tokenizer" / "tokenizer.json").string();
  _tok = genai::Tokenizer::from_huggingface_json(tj, session());
  if (!_tok || !genai::music3::read_added_tokens(tj, &_m3_added, &err)) {
    session()->error(fmt("GenerateAudioStage('{}'): '{}' has no usable "
                         "tokenizer/tokenizer.json ({}); inert", this->id(),
                         root, err));
    _tok.reset();
    return;
  }
  _m3_root = root;
  _m3_swap = music3_swaps();
  // The flow-matching tiers ane_ffn / sage_attn / sol_attn are YuE2's;
  // say once that they do nothing here rather than read like they worked.
  if (_ane_ffn || _sage_attn || _sol_attn) {
    session()->info(fmt("GenerateAudioStage('{}'): ane_ffn / sage_attn / "
                        "sol_attn are not wired for MiniMax-Music3 -- its "
                        "flow matching runs without them", this->id()));
  }
  if (_i8_gemm && music3_dit_tier() < 0) {
    session()->info(fmt("GenerateAudioStage('{}'): i8_gemm needs the GPU's "
                        "matrix cores; MiniMax-Music3's flow matching runs "
                        "16-bit here", this->id()));
  }
  if (_m3_swap) {
    session()->info(fmt(
        "GenerateAudioStage('{}'): MiniMax-Music3's two halves take turns "
        "on this {:.0f} GB box: the language model and depth decoder load "
        "for a song's codes and are let go before the flow matching loads, "
        "and the other way round for the next song", this->id(),
        (double)model_memory::phys_ram() / (double)(1ull << 30)));
  }
  // Taking turns, the first song starts with the AR half alone.
  if (!load_music3_ar_() || (!_m3_swap && !load_music3_flow_())) {
    _m3_ar.reset();
    _m3_dit.reset();
    _tok.reset();
  }
}

bool
GenerateAudioStage::load_music3_ar_()
{
  if (_m3_ar) { return true; }
  auto* mc = session()->services()->metal_compute();
  genai::MetalMusic3Ar::Config ac;
  std::string err;
  if (!genai::MetalMusic3Ar::config_from_dir(_m3_root, &ac, &err)) {
    session()->error(fmt("GenerateAudioStage('{}'): MiniMax-Music3's "
                         "language model: {}", this->id(), err));
    return false;
  }
  ac.lm_quant_bits = _lm_quant_bits;
  ac.depth_quant_bits = _lm_quant_bits;
  ac.autotune = _autotune;
  const auto dirs = music3_dirs_();
  const auto t0 = std::chrono::steady_clock::now();
  _m3_ar = genai::MetalMusic3Ar::load(
      genai::open_weight_set(dirs[0], session()),
      genai::open_weight_set(dirs[1], session()), mc, ac, &err);
  if (!_m3_ar) {
    session()->error(fmt("GenerateAudioStage('{}'): MiniMax-Music3's "
                         "language model did not load: {}", this->id(),
                         err));
    return false;
  }
  // The claims booked what each part holds; what it does hold, now.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    const std::size_t depth = _m3_ar->depth_bytes();
    mgr->revise_declaration(dirs[0], _m3_ar->resident_bytes() - depth);
    mgr->revise_declaration(dirs[1], depth);
  }
  session()->info(fmt(
      "GenerateAudioStage('{}'): MiniMax-Music3's language model loaded in "
      "{:.1f} s ({:.2f} GB; LM {}, depth decoder {})", this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_m3_ar->resident_bytes() / 1e9,
      _m3_ar->lm_quantized() ? "w8 in memory" : "bf16",
      _m3_ar->depth_quantized() ? "w8 in memory" : "bf16"));
  return true;
}

bool
GenerateAudioStage::load_music3_flow_()
{
  if (_m3_dit) { return true; }
  auto* mc = session()->services()->metal_compute();
  genai::MetalMusic3Dit::Config dc;
  std::string err;
  if (!genai::MetalMusic3Dit::config_from_dir(_m3_root, &dc, &err)) {
    session()->error(fmt("GenerateAudioStage('{}'): MiniMax-Music3's flow "
                         "matching: {}", this->id(), err));
    return false;
  }
  dc.i8_tier = _i8_gemm ? _i8_tier : -1;
  dc.autotune = _autotune;
  const auto dirs = music3_dirs_();
  const auto t0 = std::chrono::steady_clock::now();
  _m3_dit = genai::MetalMusic3Dit::load(
      genai::open_weight_set(dirs[3], session()),
      genai::open_weight_set(dirs[2], session()), mc, dc, &err);
  if (!_m3_dit) {
    session()->error(fmt("GenerateAudioStage('{}'): MiniMax-Music3's flow "
                         "matching did not load: {}", this->id(), err));
    return false;
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    const std::size_t cond = _m3_dit->condition_bytes();
    mgr->revise_declaration(dirs[2], cond);
    mgr->revise_declaration(dirs[3], _m3_dit->resident_bytes() - cond);
  }
  const int t = _m3_dit->i8_tier();
  session()->info(fmt(
      "GenerateAudioStage('{}'): MiniMax-Music3's flow matching loaded in "
      "{:.1f} s ({:.2f} GB; DiT {} on {} GEMMs, {} attention)", this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_m3_dit->resident_bytes() / 1e9,
      t < 0    ? std::string("f16")
      : t == 0 ? std::string("f16, int8 GEMMs (accurate)")
               : fmt("held as int8 ({})",
                     genai::MetalMusic3Dit::i8_tier_name(t))(),
      _m3_dit->uses_mma() ? "matmul2d" : "steel",
      _m3_dit->uses_attn_nax() ? "NAX" : "steel"));
  return true;
}

void
GenerateAudioStage::release_music3_dirs_(int first, int last)
{
  // The phase claims' other half: the bytes really given back (a pooled
  // set keeps a DiT's derived entries resident -- they cannot be parked),
  // reported, and SETTLED, since macOS returns freed Metal memory after
  // the free and the next half's load should not land on top of it.
  auto* mgr = session()->services()->generative_model_manager();
  const auto dirs = music3_dirs_();
  for (int i = first; i <= last; ++i) {
    if (mgr != nullptr) {
      mgr->drop_weights(dirs[(std::size_t)i]);
      mgr->note_phase_released(dirs[(std::size_t)i]);
    }
  }
  if (auto* mc = session()->services()->metal_compute()) {
    (void)mc->memory_budget_settled();
  }
}

void
GenerateAudioStage::release_music3_ar_()
{
  if (!_m3_ar) { return; }
  _m3_ar.reset();
  release_music3_dirs_(0, 1);
}

void
GenerateAudioStage::release_music3_flow_()
{
  if (!_m3_dit) { return; }
  _m3_dit.reset();
  release_music3_dirs_(2, 3);
}


// ---- ACE-Music: loading, letting go ------------------------------------

void
GenerateAudioStage::initialize_ace_()
{
  namespace fs = std::filesystem;
  namespace ace = genai::ace_music;
  _ace_tried = true;
  if (!_p_note.empty()) {
    session()->warn(fmt("GenerateAudioStage('{}'): {}", this->id(),
                        _p_note));
  }
  if (!_p_err.empty()) {
    session()->error(fmt("GenerateAudioStage('{}'): the model config: {}; "
                         "inert", this->id(), _p_err));
    return;
  }
  _ace_root = resolve_model_dir(session(), _hf_dir);
  std::string note;
  const std::string folder = ace::choose_lm_folder(
      _ace_root, _ace.lm, model_memory::phys_ram(), &note);
  if (!note.empty()) {
    session()->info(fmt("GenerateAudioStage('{}'): {}", this->id(), note));
  }
  if (folder.empty()) {
    session()->error(fmt("GenerateAudioStage('{}'): '{}' holds no "
                         "ACE-Music language model (lm, lm-mlx-8bit or "
                         "lm-mlx-4bit); inert", this->id(), _ace_root));
    return;
  }
  _ace_lm_dir = (fs::path(_ace_root) / folder).string();
  const std::string dd = ace_dit_dir_();
  if (dd.empty()) {
    session()->error(fmt("GenerateAudioStage('{}'): '{}' holds no "
                         "ACE-Music DiT (dit/); inert", this->id(),
                         _ace_root));
    return;
  }
  _ace_lm_tok = genai::Tokenizer::from_huggingface_json(
      (fs::path(_ace_lm_dir) / "tokenizer.json").string(), session());
  _ace_dit_tok = genai::Tokenizer::from_huggingface_json(
      (fs::path(dd) / "tokenizer" / "tokenizer.json").string(), session());
  if (!_ace_lm_tok || !_ace_dit_tok) {
    session()->error(fmt("GenerateAudioStage('{}'): '{}' lacks a usable "
                         "tokenizer ({}/tokenizer.json, dit/tokenizer/"
                         "tokenizer.json); inert", this->id(), _ace_root,
                         folder));
    _ace_lm_tok.reset();
    _ace_dit_tok.reset();
    return;
  }
  // YuE2's and Music3's tiers do nothing here; say so once.
  if (_ane_ffn || _sol_attn) {
    session()->info(fmt("GenerateAudioStage('{}'): ane_ffn / sol_attn are "
                        "not wired for ACE-Music; it runs without them",
                        this->id()));
  }
  _ace_swap = ace_swaps();
  if (_ace_swap) {
    session()->info(fmt(
        "GenerateAudioStage('{}'): ACE-Music's language model and DiT take "
        "turns on this {:.0f} GB box: a song's music tokens are written "
        "first, the language model let go, then its windows rendered",
        this->id(),
        (double)model_memory::phys_ram() / (double)(1ull << 30)));
  }
  if (!load_ace_lm_() || (!_ace_swap && !load_ace_dit_())) {
    _ace_drafter.reset();
    _ace_lm.reset();
    _ace_dit.reset();
    _ace_lm_tok.reset();
    _ace_dit_tok.reset();
  }
}

bool
GenerateAudioStage::load_ace_lm_()
{
  if (_ace_lm) { return true; }
  auto* mc = session()->services()->metal_compute();
  AceLm::Config c;
  c.depth = _ace.depth;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  _ace_lm = AceLm::load(
      genai::open_weight_set(_ace_lm_dir, session()), mc, session(), c,
      &err);
  if (!_ace_lm) {
    session()->error(fmt("GenerateAudioStage('{}'): ACE-Music's language "
                         "model did not load: {}", this->id(), err));
    return false;
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(_ace_lm_dir, _ace_lm->resident_bytes());
  }
  (void)load_ace_drafter_();
  session()->info(fmt(
      "GenerateAudioStage('{}'): ACE-Music's language model ({}) loaded in "
      "{:.1f} s ({:.2f} GB; {} core visits, {})", this->id(),
      std::filesystem::path(_ace_lm_dir).filename().string(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_ace_lm->resident_bytes() / 1e9, _ace_lm->depth(),
      _ace_lm->bits() > 0 ? fmt("{}-bit", _ace_lm->bits())()
                          : std::string("bf16")));
  return true;
}

bool
GenerateAudioStage::load_ace_dit_()
{
  if (_ace_dit) { return true; }
  auto* mc = session()->services()->metal_compute();
  const std::string dd = ace_dit_dir_();
  genai::MetalAceMusicDit::Config c;
  std::string err;
  if (!genai::MetalAceMusicDit::config_from_dir(dd, &c, &err) ||
      !ace_dit_config_(ace_dit_tiers_(), dd, &c)) {
    session()->error(fmt("GenerateAudioStage('{}'): ACE-Music's DiT: {}",
                         this->id(), err));
    return false;
  }
  if (_ace.steps > 0) {
    c.steps = _ace.steps;
  } else if (_ode_steps > 0) {
    c.steps = _ode_steps;
  }
  const auto t0 = std::chrono::steady_clock::now();
  _ace_dit = genai::MetalAceMusicDit::load(
      genai::open_weight_set(dd, session()), mc, c,
      genai::MetalAceMusicDit::kAll, &err);
  if (!_ace_dit) {
    session()->error(fmt("GenerateAudioStage('{}'): ACE-Music's DiT did "
                         "not load: {}", this->id(), err));
    return false;
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(dd, (std::size_t)_ace_dit->held());
  }
  session()->info(fmt(
      "GenerateAudioStage('{}'): ACE-Music's DiT loaded in {:.1f} s "
      "({:.2f} GB; {} steps, {})", this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_ace_dit->held() / 1e9, c.steps,
      (c.bf16 ? std::string("bf16") : std::string("f16")) +
          (_ace_dit->i8_tier() >= 0
               ? fmt(", int8 tier {}", _ace_dit->i8_tier())()
               : std::string()) +
          (_ace_dit->sage_calls() >= 0 && c.sage_attn
               ? std::string(c.sage_pv8 ? ", Sage + int8 P*V"
                                        : ", Sage")
               : std::string())));
  if ((_i8_gemm && _ace_dit->i8_tier() < 0) ||
      (_sage_attn && !c.sage_attn)) {
    session()->info(fmt("GenerateAudioStage('{}'): i8_gemm / sage_attn "
                        "need the GPU's matrix cores; ACE-Music's DiT "
                        "runs without them here", this->id()));
  }
  return true;
}

bool
GenerateAudioStage::load_ace_drafter_()
{
  if (_ace_drafter) { return true; }
  const std::string dir = ace_drafter_dir_();
  if (dir.empty() || !_ace_lm) { return false; }
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  _ace_drafter = genai::ace_music::MetalAceMusicDrafter::load(
      genai::open_weight_set(dir, session()), _ace_lm.get(), &err);
  if (!_ace_drafter) {
    // Speculative decoding is a speed-up: without it the tokens are the
    // same.
    session()->warn(fmt("GenerateAudioStage('{}'): ACE-Music's drafter "
                        "did not load ({}); the language model decodes "
                        "without it", this->id(), err));
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_declaration(dir, 0);
    }
    return false;
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(dir, _ace_drafter->resident_bytes());
  }
  session()->info(fmt(
      "GenerateAudioStage('{}'): ACE-Music's drafter loaded in {:.1f} s "
      "({:.2f} GB; {})", this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_ace_drafter->resident_bytes() / 1e9,
      _ace.drafter > 0 ? "on: at least one draft a round"
                       : "auto: the drafts a round measured"));
  return true;
}

void
GenerateAudioStage::release_ace_lm_()
{
  if (!_ace_lm) { return; }
  if (_ace_drafter) {
    _ace_drafter.reset();
    if (auto* mgr = session()->services()->generative_model_manager()) {
      const std::string dir = ace_drafter_dir_();
      mgr->drop_weights(dir);
      mgr->note_phase_released(dir);
    }
  }
  _ace_lm.reset();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->drop_weights(_ace_lm_dir);
    mgr->note_phase_released(_ace_lm_dir);
  }
  if (auto* mc = session()->services()->metal_compute()) {
    (void)mc->memory_budget_settled();
  }
}

void
GenerateAudioStage::release_ace_dit_()
{
  if (!_ace_dit) { return; }
  _ace_dit.reset();
  const std::string dd = ace_dit_dir_();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->drop_weights(dd);
    mgr->note_phase_released(dd);
  }
  if (auto* mc = session()->services()->metal_compute()) {
    (void)mc->memory_budget_settled();
  }
}

namespace {

// A prompt beat over the config defaults: a bare string is the lyrics.
void
apply_prompt_(const FlexData& fd, genai::yue2::Request* r,
              std::string* cot)
{
  if (fd.is_string()) {
    r->lyrics = std::string(fd.as_string());
    return;
  }
  if (!fd.is_object()) { return; }
  auto o = fd.as_object();
  auto str = [&](const char* k, std::string* dst) {
    if (o.contains(k) && o.at(k).is_string()) {
      *dst = std::string(o.at(k).as_string());
    }
  };
  str("tags", &r->style);
  str("style", &r->style);
  str("caption", &r->style);
  str("lyrics", &r->lyrics);
  str("abc", &r->abc);
  str("cot", cot);
  if (o.contains("seed")) { r->seed = (std::uint64_t)o.at("seed").as_int(); }
  if (o.contains("cfg_scale")) {
    r->cfg_scale = (float)o.at("cfg_scale").as_real(-1.0);
  }
}

}  // namespace
#endif


#ifdef VPIPE_BUILD_APPLE_SILICON
namespace {

namespace ace = genai::ace_music;

// What a prompt beat asks of ACE-Music, over the config's defaults.
struct AcePrompt {
  ace::LmRequest r;
  int score = -1;            // -1 the config's, 0 off, 1 on
  int instrumental = -1;     // -1 unsaid
  std::string language;      // the DiT's language line; empty = plan's
};

void
ace_prompt_(const FlexData& fd, AcePrompt* p)
{
  if (fd.is_string()) {
    p->r.lyrics = std::string(fd.as_string());
    return;
  }
  if (!fd.is_object()) { return; }
  const FlexData::ConstObjectView o = fd.as_object();
  auto str = [&](const char* k, std::string* dst) {
    if (o.contains(k) && o.at(k).is_string()) {
      *dst = std::string(o.at(k).as_string());
    }
  };
  auto num = [&](const char* k, double* dst) {
    if (o.contains(k) && (o.at(k).is_int() || o.at(k).is_uint() ||
                          o.at(k).is_real())) {
      *dst = o.at(k).as_real(0.0);
    }
  };
  // The YuE2 / Music3 spellings first, ACE-Music's own after (it wins).
  str("tags", &p->r.caption);
  str("style", &p->r.caption);
  str("description", &p->r.caption);
  str("caption", &p->r.caption);
  str("lyrics", &p->r.lyrics);
  str("abc", &p->r.score);
  str("language", &p->language);
  str("keyscale", &p->r.keyscale);
  str("timesignature", &p->r.timesignature);
  num("duration", &p->r.duration);
  num("max_duration", &p->r.max_duration);
  num("bpm", &p->r.bpm);
  if (o.contains("score")) {
    const FlexData& v = o.at("score");
    if (v.is_bool()) {
      p->score = v.as_bool(true) ? 1 : 0;
    } else if (v.is_string()) {
      const std::string t(v.as_string());
      if (t == "on" || t == "true") {
        p->score = 1;
      } else if (t == "off" || t == "false") {
        p->score = 0;
      } else {
        p->r.score = t;  // a given score (a cover)
      }
    }
  }
  if (o.contains("instrumental") && o.at("instrumental").is_bool()) {
    p->instrumental = o.at("instrumental").as_bool(false) ? 1 : 0;
  }
  if (o.contains("seed") &&
      (o.at("seed").is_int() || o.at("seed").is_uint())) {
    p->r.seed = o.at("seed").as_int();
  }
}

}  // namespace

// The achieved rate, the sentence generate-image and generate-video log.
// `counted` is the model's GpuFlopsTally over the denoise. `meter_gpu`
// and `meter_ane` are what the process-wide meter was credited over the
// same loop (every GPU user in the process, a peer's too).
void
log_denoise_rate_(const SessionContextIntf* session, std::string_view id,
                  int forwards, double loop_s, double fwd_s,
                  double counted, double meter_gpu, double meter_ane)
{
  if (session == nullptr || forwards <= 0) { return; }
  session->info(fmt(
      "GenerateAudioStage('{}'): denoise {} forward(s) in {:.1f} s, {:.1f} "
      "s of them in the forwards: {:.1f} TFLOP counted, {:.1f} TFLOP/s "
      "over the forwards ({:.1f} over the loop); the meter credited "
      "{:.1f} TFLOP to the GPU{} over the loop", id, forwards, loop_s,
      fwd_s, counted, fwd_s > 0.0 ? counted / fwd_s : 0.0,
      loop_s > 0.0 ? counted / loop_s : 0.0, meter_gpu,
      meter_ane > 0.0 ? fmt(" and {:.1f} to the ANE", meter_ane)()
                      : std::string()));
}

// A denoise's tally and the meter, taken before the work.
struct DenoiseMark {
  std::uint64_t flops = 0;
  bool meter = false;
  perf_flops::Totals gpu{};
  perf_flops::Totals ane{};

  static DenoiseMark take(std::uint64_t flushed)
  {
    DenoiseMark m;
    m.flops = flushed;
    m.meter = perf_flops::available();
    if (m.meter) {
      m.gpu = perf_flops::totals(perf_flops::kGpu);
      m.ane = perf_flops::totals(perf_flops::kAne);
    }
    return m;
  }

  double counted(std::uint64_t now) const
  {
    return (double)(now - flops) * 1e-12;
  }
  double meter_gpu() const
  {
    if (!meter) { return 0.0; }
    const auto now = perf_flops::totals(perf_flops::kGpu).flops;
    return (double)(now - gpu.flops) * 1e-12;
  }
  double meter_ane() const
  {
    if (!meter) { return 0.0; }
    const auto now = perf_flops::totals(perf_flops::kAne).flops;
    return (double)(now - ane.flops) * 1e-12;
  }
};

Job
GenerateAudioStage::process_ace_(RuntimeContext& ctx, const FlexData& prompt,
                                 bool wired)
{
  using clk = std::chrono::steady_clock;
  (void)wired;
  // Taking turns, a song starts with the language model alone: the last
  // song's DiT let go (it already was, unless that song failed).
  if (_ace_lm_tok && _ace_swap) {
    release_ace_dit_();
    (void)load_ace_lm_();
  }
  if (!_ace_lm || !_ace_lm_tok || !_ace_dit_tok ||
      (!_ace_swap && !_ace_dit)) {
    session()->warn(fmt("GenerateAudioStage('{}'): no model; skipping",
                        this->id()));
    co_return;
  }
  AcePrompt ap;
  ap.r.caption = _style;
  ap.r.lyrics = _lyrics;
  ap.r.score = _abc;
  ap.r.seed = _seed;
  ap.r.max_duration = _max_seconds > 0.0 ? _max_seconds : 0.0;
  ap.r.sampling = _ace.sampling;
  ace_prompt_(prompt, &ap);
  if (ap.instrumental == 1) { ap.r.lyrics.clear(); }
  int score_on = ap.score >= 0 ? ap.score : _ace.score;
  if (score_on < 0) { score_on = _cot == "off" ? 0 : 1; }
  ap.r.abc = score_on != 0 || !ap.r.score.empty();
  std::string err;
  if (!ace::validate_request(&ap.r, &err)) {
    session()->warn(fmt("GenerateAudioStage('{}'): {}; skipping",
                        this->id(), err));
    co_return;
  }
  const std::string language =
      !ap.language.empty() ? ap.language : _ace.language;
  const std::int64_t song_id = _ace_song++;
  // This song's bound, now that its texts and length are known: the
  // claims rise to it before anything is allocated for it.
  {
    const int prefix =
        (int)ace::encode_text(*_ace_lm_tok, ap.r.caption + ap.r.lyrics +
                                                ap.r.score)
            .size() +
        512;
    const double secs = ap.r.duration > 0 ? ap.r.duration
                        : ap.r.max_duration > 0 ? ap.r.max_duration
                                                : 600.0;
    revise_song_bytes_(song_bytes_(prefix, (int)std::floor(secs * 25.0),
                                   false));
  }

  UiProgress bar = session()->open_progress("song");
  const bool stream = _ace.streaming && !_ace_swap;
  ace::DitTimeline tl(_ace.redo, _ace.fixed_window);
  ace::LmResult res;
  std::vector<float> song_rows, noise;
  genai::MetalAceMusicDit::Text tp, tly;
  bool cond_ready = false, final_sent = false, dit_failed = false;
  std::string derr;  // the DiT's (run_lm writes its own into err)
  int windows = 0;
  double dit_s = 0.0;
  std::uint64_t dit_flops0 = 0, dit_mg = 0, dit_ma = 0;
  bool dit_flops_set = false;
  const auto t_song = clk::now();

  // The DiT's two texts, from the language model's conditions.
  auto conditions = [&]() -> bool {
    if (cond_ready) { return true; }
    // An instrumental (no words outside [section] tags) is "zxx"
    // whatever the language line says; words with no language given or
    // planned are sung as "en", said.
    std::string lnote;
    const std::string lang =
        ace::song_language(language, res.language, res.lyrics, &lnote);
    if (!lnote.empty()) {
      session()->warn(fmt("GenerateAudioStage('{}'): song {}: {}",
                          this->id(), song_id, lnote));
    }
    const auto t0 = clk::now();
    const auto pi = ace::tokenize(*_ace_dit_tok,
                                  ace::caption_prompt(res.caption,
                                                      res.metas),
                                  _ace_dit->config().prompt_max_ids);
    const auto li = ace::tokenize(*_ace_dit_tok,
                                  ace::lyric_prompt(lang, res.lyrics),
                                  _ace_dit->config().lyric_max_ids);
    if (!_ace_dit->encode_text(0, pi, &tp, &derr) ||
        !_ace_dit->encode_text(1, li, &tly, &derr)) {
      return false;
    }
    // The windows' noise: the song seed's 768 streaming rows.
    if (_ace.streaming &&
        !_ace_dit->noise((std::uint64_t)ap.r.seed,
                         ace::DitTimeline::kWindow, &noise, &derr)) {
      return false;
    }
    dit_s += std::chrono::duration<double>(clk::now() - t0).count();
    cond_ready = true;
    return true;
  };
  // A window's latent rows out, as the decoder's timeline expects them.
  auto emit = [&](int start, int end, bool final,
                  const std::vector<float>& rows, bool windowed) -> bool {
    const int Z = _ace_dit ? _ace_dit->config().latent : 128;
    const int frames = end - start;
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::F32;
    out->shape = {1, (std::int64_t)Z, (std::int64_t)frames};
    out->resize_contiguous((std::size_t)Z * frames);
    if (frames > 0) {
      const std::vector<float> cm =
          genai::MetalAceMusicDit::channel_major(rows, frames);
      std::memcpy(out->as_f32(), cm.data(), cm.size() * sizeof(float));
    }
    FlexData sb = FlexData::make_object();
    sb.as_object().insert_or_assign(
        sideband::kLatentsPerSecond,
        FlexData::make_real(ace::kLatentsPerSecond));
    if (windowed) {
      FlexData w = FlexData::make_object();
      w.as_object().insert_or_assign("start", FlexData::make_int(start));
      w.as_object().insert_or_assign("end", FlexData::make_int(end));
      w.as_object().insert_or_assign("final", FlexData::make_bool(final));
      w.as_object().insert_or_assign("song", FlexData::make_int(song_id));
      sb.as_object().insert_or_assign(std::string(ace::kWindowKey),
                                      std::move(w));
    }
    out->sideband = std::move(sb);
    provenance::set_model_name(out->sideband, _hf_dir);
    if (final) { final_sent = true; }
    return ctx.write_sync(0, std::move(out));
  };
  // Every window the codes so far allow, rendered and handed on.
  auto render = [&](const std::int32_t* codes, int available,
                    bool closed) -> bool {
    ace::DitWindow w;
    while (tl.next_window(available, closed, &w)) {
      if (ctx.stop_requested()) { return false; }
      if (!conditions()) {
        dit_failed = true;
        return false;
      }
      const auto t0 = clk::now();
      if (!dit_flops_set) {
        dit_flops0 = _ace_dit->flops_counted();
        dit_flops_set = true;
      }
      const bool meter = perf_flops::available();
      const auto g0 =
          meter ? perf_flops::totals(perf_flops::kGpu).flops : 0;
      const auto a0 =
          meter ? perf_flops::totals(perf_flops::kAne).flops : 0;
      std::vector<float> lat;
      if (!_ace_dit->generate_window(tp, tly, codes, w, song_rows, noise,
                                     &lat, &derr)) {
        dit_failed = true;
        return false;
      }
      if (meter) {
        dit_mg += perf_flops::totals(perf_flops::kGpu).flops - g0;
        dit_ma += perf_flops::totals(perf_flops::kAne).flops - a0;
      }
      const double s = std::chrono::duration<double>(clk::now() - t0)
                           .count();
      dit_s += s;
      song_rows.resize((std::size_t)w.start * 128);
      song_rows.insert(song_rows.end(), lat.begin(), lat.end());
      tl.accept(w);
      ++windows;
      session()->info(fmt("GenerateAudioStage('{}'): window [{}, {}) "
                           "in {:.2f} s{}", this->id(), w.start, w.end, s,
                           w.final ? " (final)" : ""));
      if (!emit(w.start, w.end, w.final, lat, true)) {
        derr = "the latent port is closed";
        dit_failed = true;
        return false;
      }
    }
    return true;
  };

  // ---- the language model (and, streaming, the windows under it) ------
  double lm_s = 0.0;
  const auto progress = [&](const char* stage, int n) {
    if (stage != nullptr && std::string_view(stage) == "music") {
      bar.update(0, 0, fmt("writing the song: {:.1f} s",
                           (double)n / ace::kLatentsPerSecond)());
    } else {
      bar.update(0, 0, fmt("planning ({}): {} tokens",
                           stage ? stage : "?", n)());
    }
    return !ctx.stop_requested();
  };
  const auto on_music = [&](const std::vector<std::int32_t>& codes) {
    if (ctx.stop_requested()) { return false; }
    if (!stream) { return true; }
    return render(codes.data(), (int)codes.size(), false);
  };
  const auto t_lm = clk::now();
  ace::LmDraft draft;
  if (_ace_drafter) {
    draft.drafter = _ace_drafter.get();
    draft.least = _ace.drafter > 0 ? 1 : 0;
    draft.acceptance = _ace.draft_exact
                           ? ace::DraftAcceptance::kExact
                           : ace::DraftAcceptance::kRejection;
  }
  const bool ok = ace::run_lm(*_ace_lm, *_ace_lm_tok, ap.r, &res, &err,
                              progress, on_music, draft);
  lm_s = std::chrono::duration<double>(clk::now() - t_lm).count() -
         (stream ? dit_s : 0.0);
  if (ctx.stop_requested()) {
    session()->info(fmt("GenerateAudioStage('{}'): stopped", this->id()));
    co_return;
  }
  if (!ok) {
    session()->warn(fmt("GenerateAudioStage('{}'): {} failed: {}",
                        this->id(),
                        dit_failed ? "the DiT" : "the language model",
                        dit_failed ? derr : err));
    co_return;
  }
  const int total = (int)res.music_codes.size();
  session()->info(fmt(
      "GenerateAudioStage('{}'): song written -- {} music tokens ({:.2f} s "
      "of audio) in {:.1f} s of language model (plan {} tokens, score {} "
      "tokens{})", this->id(), total,
      (double)total / ace::kLatentsPerSecond, lm_s,
      res.plan_stats.tokens, res.abc_stats.tokens,
      res.score_cut ? ", score cut at its last bar" : ""));
  if (draft.drafter != nullptr) {
    auto line = [](const char* n, const ace::LmStageStats& t) {
      return fmt("{} {} rounds, {:.2f} tokens a round ({} of {} drafts "
                 "kept){}", n, t.rounds,
                 t.rounds > 0 ? (double)(t.accepted + t.rounds) / t.rounds
                              : 0.0,
                 t.accepted, t.drafted,
                 t.let_go_at >= 0
                     ? fmt(", let go after {} tokens: drafting did not "
                           "pay", t.let_go_at)()
                     : std::string())();
    };
    session()->info(fmt("GenerateAudioStage('{}'): the drafter -- {}; {}; "
                        "{}", this->id(), line("plan", res.plan_stats),
                        line("score", res.abc_stats),
                        line("music", res.music_stats)));
  }
  if (!res.score.empty() && ctx.num_oports() > 1) {
    _last_score = res.score;
    (void)ctx.write_sync(1, make_payload<FlexDataPayload>(
                                FlexData::make_string(res.score)));
  }

  // ---- the windows left (or, taking turns, all of them) ---------------
  if (_ace_swap) {
    release_ace_lm_();
    if (!load_ace_dit_()) { co_return; }
  }
  if (_ace.streaming) {
    if (!render(res.music_codes.data(), total, true)) {
      if (ctx.stop_requested()) {
        session()->info(fmt("GenerateAudioStage('{}'): stopped",
                            this->id()));
      } else {
        session()->warn(fmt("GenerateAudioStage('{}'): the DiT failed: {}",
                            this->id(), derr));
      }
      co_return;
    }
    // The last window was rendered before the song was known to end
    // there: an empty final window lets the decoder hand out the rest.
    if (!final_sent) {
      (void)emit(tl.latent(), tl.latent(), true, {}, true);
    }
  } else {
    // The whole song in one pass after the last token.
    if (!conditions()) {
      session()->warn(fmt("GenerateAudioStage('{}'): the DiT failed: {}",
                          this->id(), derr));
      co_return;
    }
    const auto t0 = clk::now();
    // MLX's noise for the song's own rows; the padding row (an odd song)
    // starts at the silence latent.
    if (!_ace_dit->noise((std::uint64_t)ap.r.seed, total, &noise, &derr)) {
      session()->warn(fmt("GenerateAudioStage('{}'): the DiT failed: {}",
                          this->id(), derr));
      co_return;
    }
    genai::MetalAceMusicDit::Request q;
    q.prompt = &tp;
    q.lyric = &tly;
    q.codes = res.music_codes.data();
    q.frames = total;
    q.redo = 0;
    q.noise = noise.data();
    q.full_context = true;
    std::vector<float> lat;
    if (!dit_flops_set) {
      dit_flops0 = _ace_dit->flops_counted();
      dit_flops_set = true;
    }
    const bool meter = perf_flops::available();
    const auto g0 =
        meter ? perf_flops::totals(perf_flops::kGpu).flops : 0;
    const auto a0 =
        meter ? perf_flops::totals(perf_flops::kAne).flops : 0;
    if (!_ace_dit->generate(q, &lat, &derr)) {
      session()->warn(fmt("GenerateAudioStage('{}'): the DiT failed: {}",
                          this->id(), derr));
      co_return;
    }
    if (meter) {
      dit_mg += perf_flops::totals(perf_flops::kGpu).flops - g0;
      dit_ma += perf_flops::totals(perf_flops::kAne).flops - a0;
    }
    dit_s += std::chrono::duration<double>(clk::now() - t0).count();
    windows = 1;
    (void)emit(0, (int)(lat.size() / 128), true, lat, false);
  }
  ++_songs;
  session()->info(fmt(
      "GenerateAudioStage('{}'): song #{} -- {:.2f} s in {} window(s); "
      "language model {:.1f} s, DiT {:.1f} s, {:.1f} s in all", this->id(),
      _songs, (double)total / ace::kLatentsPerSecond, windows, lm_s,
      dit_s,
      std::chrono::duration<double>(clk::now() - t_song).count()));
  // The DiT is still resident here. The meter deltas are the
  // generate calls only, so the language model between windows is
  // not in the credit.
  if (dit_flops_set && windows > 0 && _ace_dit != nullptr) {
    const double tf =
        (double)(_ace_dit->flops_counted() - dit_flops0) * 1e-12;
    log_denoise_rate_(session(), this->id(), windows, dit_s, dit_s, tf,
                      (double)dit_mg * 1e-12, (double)dit_ma * 1e-12);
  }
  co_return;
}

// ---- MOSS-SoundEffect ----------------------------------------------------

int
GenerateAudioStage::moss_dit_tier() const
{
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  return genai::MetalMossSfxDit::effective_i8_tier(
      _i8_gemm ? _i8_tier : -1, mx);
}

bool
GenerateAudioStage::moss_swaps() const
{
  if (family() != Family::kMossSfx) { return false; }
  if (const char* e = std::getenv("VPIPE_MOSS_SFX_SWAP")) {
    return std::atoi(e) != 0;
  }
  const std::size_t ram = model_memory::phys_ram();
  if (ram == 0) { return false; }
  namespace fs = std::filesystem;
  const std::string root = resolve_model_dir(session(), _hf_dir);
  const SongBytes b = song_bytes_(-1, -1, false);
  const std::string te = (fs::path(root) / "text_encoder").string();
  const std::size_t need =
      model_memory::dir_weights_bytes(te) +
      genai::MetalMossSfxDit::transformer_weight_bytes(root,
                                                       moss_dit_tier()) +
      b.held + b.flow + b.decode + b.pcm + model_memory::kHeadroom;
  return need > ram;
}

std::vector<ResourceClaim>
GenerateAudioStage::declare_moss_resources_() const
{
  namespace fs = std::filesystem;
  const std::string root = resolve_model_dir(session(), _hf_dir);
  const bool swap = moss_swaps();
  const int tier = moss_dit_tier();
  const std::string te = (fs::path(root) / "text_encoder").string();
  const std::string tr = (fs::path(root) / "transformer").string();
  std::vector<ResourceClaim> c;
  auto claim = [&](const std::string& dir, std::size_t held,
                   std::string_view phase) {
    if (dir.empty()) { return; }
    std::vector<ResourceClaim> v =
        phase.empty()
            ? model_memory::weight_claims({dir})
            : model_memory::weight_claims_in_phase({dir}, phase);
    for (ResourceClaim& r : v) {
      if (held > 0) {
        bag::set_integer(r.extra, model_memory::kClaimHeldBytes,
                         (std::int64_t)held);
      }
      c.push_back(std::move(r));
    }
  };
  claim(te, model_memory::dir_weights_bytes(te),
        swap ? model_memory::kPhaseCondition : std::string_view{});
  claim(tr,
        genai::MetalMossSfxDit::transformer_weight_bytes(root, tier),
        swap ? model_memory::kPhaseDenoise : std::string_view{});
  const SongBytes b = song_bytes_(-1, -1, false);
  const std::string l = scratch_label_();
  auto add = [&](std::vector<ResourceClaim> v) {
    c.insert(c.end(), v.begin(), v.end());
  };
  add(model_memory::scratch_claims(
      l + "/held", b.held,
      swap ? model_memory::kPhaseCondition : std::string_view{}));
  add(model_memory::scratch_claims(
      l + "/flow", b.flow,
      swap ? model_memory::kPhaseDenoise : std::string_view{}));
  add(model_memory::scratch_claims(l + "/audio-decode", b.decode,
                                   model_memory::kPhaseDecodeAudio));
  add(model_memory::payload_claims(l + "/pcm", b.pcm,
                                   model_memory::kPhaseDecodeAudio,
                                   model_memory::kPhaseDecodeAudio));
  return c;
}

void
GenerateAudioStage::initialize_moss_(const std::string& root)
{
  _sfx_root = root;
  _sfx_swap = moss_swaps();
  if (_sfx_swap) {
    session()->info(fmt(
        "GenerateAudioStage('{}'): the text encoder and the DiT take "
        "turns", this->id()));
  }
  if (!load_moss_text_()) { return; }
  if (!_sfx_swap && !load_moss_dit_()) { release_moss_text_(); }
}

// The text encoder's Config as load_moss_text_ builds it (the plan's
// run_bytes reads the same one). False where text_encoder/config.json
// does not read.
static bool
moss_text_config_(const SessionContextIntf* session,
                  const std::string& dir, bool autotune,
                  genai::MetalQwenModel::Config* c)
{
  genai::ModelLoader loader(session);
  const auto mcfg = loader.load_config(dir);
  if (!mcfg.has_value()) { return false; }
  *c = genai::MetalQwenModel::config_from(*mcfg);
  // Plain Qwen3: standard RMSNorm (the default folds +1, the
  // Qwen3.5 rule) and no attention output gate. backbone_only skips
  // the embed muxer, so embed_text_buf would return nothing. The
  // checkpoint also stores a tied lm_head; the hidden path never
  // reads it.
  c->use_bf16 = true;
  c->backbone_only = false;
  c->zero_centered_norm = false;
  c->attn_output_gate = false;
  c->weight_prefix = "model.";
  c->model_seg = "";
  c->max_seq = 1024;
  c->autotune = autotune;
  return true;
}

// What encoding a prompt and its negative holds beside the weights: one
// prefill of at most kTextLen rows (a root context and the branch it runs
// in), its int8 scratch where the tier engages, and the two
// [kTextLen, kTextDim] f32 hidden copies the DiT is handed.
std::size_t
GenerateAudioStage::moss_text_run_bytes_() const
{
  namespace ms = genai::moss_sfx;
  genai::MetalQwenModel::Config c;
  const std::string te =
      (std::filesystem::path(resolve_model_dir(session(), _hf_dir)) /
       "text_encoder").string();
  if (!moss_text_config_(session(), te, _autotune, &c)) { return 0; }
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  const int tier = moss_dit_tier();
  const std::size_t host =
      2 * (std::size_t)ms::kTextLen * ms::kTextDim * sizeof(float);
  return genai::MetalQwenModel::run_bytes(
             c, ms::kTextLen, /*contexts=*/2, /*one_pass=*/true,
             /*plain_mlp=*/true, mx, ms::kTextLen, /*dense=*/true,
             /*i8=*/tier >= 0, tier < 0 ? 0 : tier) +
         host;
}

bool
GenerateAudioStage::load_moss_text_()
{
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) { return false; }
  namespace fs = std::filesystem;
  namespace ms = genai::moss_sfx;
  _sfx_text_dir = (fs::path(_sfx_root) / "text_encoder").string();
  genai::MetalQwenModel::Config c;
  (void)moss_text_config_(session(), _sfx_text_dir, _autotune, &c);
  if (c.hidden != ms::kTextDim) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): the text encoder hidden size is {}, "
        "not {}; inert", this->id(), c.hidden, ms::kTextDim));
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  _sfx_lm = genai::MetalQwenModel::load(
      genai::open_weight_set(_sfx_text_dir, session()), mc, c);
  if (!_sfx_lm) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): the Qwen3 text encoder did not load; "
        "inert", this->id()));
    return false;
  }
  const int tier = moss_dit_tier();
  _sfx_lm->set_i8_tier(tier < 0 ? 0 : tier);
  _sfx_lm->set_i8_gemm(tier >= 0);
  _tok = genai::Tokenizer::from_huggingface_json(
      (fs::path(_sfx_root) / "tokenizer" / "tokenizer.json").string(),
      session());
  if (!_tok) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): tokenizer/tokenizer.json did not "
        "load; inert", this->id()));
    _sfx_lm.reset();
    return false;
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(_sfx_text_dir, _sfx_lm->resident_bytes());
  }
  session()->info(fmt(
      "GenerateAudioStage('{}'): text encoder loaded in {:.1f} s "
      "({:.2f} GB, int8 {})", this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_sfx_lm->resident_bytes() / 1e9,
      _sfx_lm->i8_gemm_enabled()
          ? genai::MetalMossSfxDit::i8_tier_name(_sfx_lm->i8_tier())
          : "off"));
  return true;
}

bool
GenerateAudioStage::load_moss_dit_()
{
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) { return false; }
  namespace fs = std::filesystem;
  genai::MetalMossSfxDit::Config c;
  std::string err;
  if (!genai::MetalMossSfxDit::config_from_dir(_sfx_root, &c, &err)) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): '{}' is not a MOSS-SoundEffect DiT "
        "({}); inert", this->id(), _sfx_root, err));
    return false;
  }
  c.i8_tier = moss_dit_tier();
  c.autotune = _autotune;
  _sfx_dit_dir = (fs::path(_sfx_root) / "transformer").string();
  const auto t0 = std::chrono::steady_clock::now();
  _sfx_dit = genai::MetalMossSfxDit::load(
      genai::open_weight_set(_sfx_dit_dir, session()), mc, c, &err);
  if (!_sfx_dit) {
    session()->error(fmt(
        "GenerateAudioStage('{}'): the audio DiT did not load: {}; inert",
        this->id(), err));
    return false;
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(_sfx_dit_dir, _sfx_dit->resident_bytes());
  }
  const int t = _sfx_dit->i8_tier();
  session()->info(fmt(
      "GenerateAudioStage('{}'): audio DiT loaded in {:.1f} s ({:.2f} GB; "
      "{} on {} GEMMs, {} attention)", this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      (double)_sfx_dit->resident_bytes() / 1e9,
      t < 0 ? "f16" : genai::MetalMossSfxDit::i8_tier_name(t),
      _sfx_dit->uses_mma() ? "matmul2d" : "steel",
      _sfx_dit->uses_attn_nax() ? "NAX" : "steel"));
  return true;
}

void
GenerateAudioStage::release_moss_text_()
{
  if (!_sfx_lm) { return; }
  _sfx_lm.reset();
  _tok.reset();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->drop_weights(_sfx_text_dir);
    mgr->note_phase_released(_sfx_text_dir);
  }
  if (auto* mc = session()->services()->metal_compute()) {
    (void)mc->memory_budget_settled();
  }
}

void
GenerateAudioStage::release_moss_dit_()
{
  if (!_sfx_dit) { return; }
  _sfx_dit.reset();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->drop_weights(_sfx_dit_dir);
    mgr->note_phase_released(_sfx_dit_dir);
  }
  if (auto* mc = session()->services()->metal_compute()) {
    (void)mc->memory_budget_settled();
  }
}

Job
GenerateAudioStage::process_moss_(RuntimeContext& ctx,
                                  const FlexData& prompt, bool /*wired*/)
{
  namespace ms = genai::moss_sfx;
  if (_sfx_swap) {
    release_moss_dit_();
    if (!_sfx_lm && !load_moss_text_()) { co_return; }
  }
  if (!_sfx_lm || !_tok || (!_sfx_swap && !_sfx_dit)) {
    session()->warn(fmt("GenerateAudioStage('{}'): no model; skipping",
                        this->id()));
    co_return;
  }
  std::string caption = _style;
  std::string neg;
  double seconds = _max_seconds;
  float cfg = _cfg_scale >= 0.0 ? (float)_cfg_scale : ms::kDefaultCfg;
  int steps = _ode_steps > 0 ? _ode_steps : ms::kDefaultSteps;
  std::uint64_t seed = (std::uint64_t)_seed;
  if (prompt.is_string()) {
    caption = std::string(prompt.as_string());
  } else if (prompt.is_object()) {
    auto o = prompt.as_object();
    auto take = [&](const char* k, std::string* dst) {
      if (o.contains(k) && o.at(k).is_string()) {
        *dst = std::string(o.at(k).as_string());
      }
    };
    for (const char* k : {"caption", "style", "description", "tags"}) {
      std::string alt;
      take(k, &alt);
      if (!alt.empty()) {
        caption = std::move(alt);
        break;
      }
    }
    if (o.contains("duration")) {
      seconds = o.at("duration").as_real(seconds);
    } else if (o.contains("seconds")) {
      seconds = o.at("seconds").as_real(seconds);
    }
    if (o.contains("negative_prompt")) { take("negative_prompt", &neg); }
    else { take("negative", &neg); }
    if (o.contains("cfg_scale")) {
      const float g = (float)o.at("cfg_scale").as_real(-1.0);
      if (g >= 0.0f) { cfg = g; }
    }
    if (o.contains("ode_steps")) {
      const int n = (int)o.at("ode_steps").as_int(0);
      if (n > 0) { steps = n; }
    }
    if (o.contains("seed")) {
      seed = (std::uint64_t)o.at("seed").as_int((std::int64_t)seed);
    }
  }
  seconds = ms::clamp_seconds(seconds);
  if (caption.empty()) {
    session()->warn(fmt("GenerateAudioStage('{}'): MOSS-SoundEffect needs "
                        "a caption (style); skipping", this->id()));
    co_return;
  }
  const std::string pos_text = ms::format_prompt(caption, seconds, true);
  const std::string neg_text = ms::format_prompt(neg, seconds, false);
  auto encode = [&](const std::string& text, std::vector<float>* hidden,
                    std::string* err) -> bool {
    const int S = ms::kTextLen;
    const int H = ms::kTextDim;
    hidden->assign((std::size_t)S * H, 0.0f);
    std::vector<std::int32_t> ids = _tok->encode(text);
    if ((int)ids.size() > S) {
      session()->info(fmt(
          "GenerateAudioStage('{}'): the prompt is {} tokens; keeping "
          "the first {}", this->id(), ids.size(), S));
      ids.resize((std::size_t)S);
    }
    if (ids.empty()) { return true; }
    auto* cm = _sfx_lm->context_manager();
    if (cm == nullptr) {
      if (err != nullptr) { *err = "the text encoder has no context"; }
      return false;
    }
    const auto root = cm->acquire_root();
    const auto child = cm->branch(root);
    auto emb = _sfx_lm->embed_text_buf(ids);
    if (emb.empty()) {
      cm->release(child);
      cm->release(root);
      if (err != nullptr) { *err = "text embedding failed"; }
      return false;
    }
    auto hid = _sfx_lm->forward_embeddings_hidden_all(
        child, emb, (int)ids.size());
    cm->release(child);
    cm->release(root);
    if (hid.empty()) {
      if (err != nullptr) { *err = "the text encoder failed"; }
      return false;
    }
    const auto* s =
        static_cast<const std::uint16_t*>(hid.contents());
    const int n = (int)ids.size() * H;
    for (int i = 0; i < n; ++i) {
      const std::uint32_t u = (std::uint32_t)s[i] << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, 4);
      (*hidden)[(std::size_t)i] = f;
    }
    return true;
  };
  std::vector<float> pos_h, neg_h;
  std::string err;
  if (!encode(pos_text, &pos_h, &err) || !encode(neg_text, &neg_h, &err)) {
    session()->warn(fmt("GenerateAudioStage('{}'): {}", this->id(), err));
    co_return;
  }
  session()->info(fmt(
      "GenerateAudioStage('{}'): text encoded ({} int8 GEMMs; a prompt "
      "under 1024 tokens stays under the accurate floor)", this->id(),
      _sfx_lm->i8_gemm_count()));
  if (_sfx_swap) {
    release_moss_text_();
    if (!load_moss_dit_()) { co_return; }
  }
  const int frames = ms::latent_frames(ms::kDefaultHop);
  UiProgress bar = session()->open_progress("sound effect");
  std::vector<float> lat;
  // Text encode stays outside the mark, so the meter interval is the
  // Euler loop the forwards' wall is measured over.
  _sfx_steps.store(0);
  const DenoiseMark mark =
      DenoiseMark::take(_sfx_dit->gpu_flops().flushed());
  const bool ok = _sfx_dit->sample(
      pos_h, neg_h, frames, seed, steps, cfg, ms::kDefaultShift, &lat,
      [&](int done, int total) {
        _sfx_steps.store(done);
        bar.update((std::uint64_t)done, (std::uint64_t)total, "denoising");
        return !ctx.stop_requested();
      },
      &err);
  bar.finish();
  if (!ok) {
    if (!err.empty()) {
      session()->warn(fmt("GenerateAudioStage('{}'): {}", this->id(),
                          err));
    }
    if (_sfx_swap) { release_moss_dit_(); }
    co_return;
  }
  const auto& st = _sfx_dit->stats();
  log_denoise_rate_(session(), this->id(), st.evals, st.ms / 1e3,
                    st.fwd_ms / 1e3,
                    mark.counted(_sfx_dit->gpu_flops().flushed()),
                    mark.meter_gpu(), mark.meter_ane());
  session()->info(fmt(
      "GenerateAudioStage('{}'): {} int8 GEMMs on the last evaluation, "
      "{} attention", this->id(), _sfx_dit->i8_gemms(),
      _sfx_dit->uses_attn_nax() ? "NAX" : "steel"));
  if (_sfx_swap) { release_moss_dit_(); }
  const int Z = ms::kLatentDim;
  const int T = (int)(lat.size() / (std::size_t)Z);
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = TensorBeat::DType::F32;
  out->shape = {1, (std::int64_t)Z, (std::int64_t)T};
  out->resize_contiguous(lat.size());
  std::memcpy(out->as_f32(), lat.data(), lat.size() * sizeof(float));
  FlexData sb = FlexData::make_object();
  sb.as_object().insert_or_assign(
      sideband::kLatentsPerSecond,
      FlexData::make_real((double)ms::kSampleRate / ms::kDefaultHop));
  sb.as_object().insert_or_assign(
      sideband::kPcmSamples,
      FlexData::make_int((std::int64_t)ms::pcm_samples(seconds)));
  out->sideband = std::move(sb);
  provenance::set_model_name(out->sideband, _hf_dir);
  co_await ctx.write(0, std::move(out));
  ++_songs;
  co_return;
}
#endif

Job
GenerateAudioStage::process(RuntimeContext& ctx)
{
#ifndef VPIPE_BUILD_APPLE_SILICON
  ctx.signal_done();
  co_return;
#else
  namespace yue2 = genai::yue2;
  using clk = std::chrono::steady_clock;
  yue2::Request req;
  req.style = _style;
  req.lyrics = _lyrics;
  req.abc = _abc;
  req.seed = (std::uint64_t)_seed;
  req.cfg_scale = (float)_cfg_scale;
  std::string cot = _cot;
  // The model config first: a source that is not a constant configures
  // (and loads) the model with its first beat.
  co_await drain_model_config_(ctx);

  FlexData prompt_fd;
  const bool wired = ctx.num_iports() > 0 && ctx.iport_connected(0);
  if (wired) {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    if (const auto* p = dynamic_cast<const FlexDataPayload*>(in.get())) {
      apply_prompt_(p->data, &req, &cot);
      prompt_fd = p->data;
    }
  } else {
    // Unwired: one song from the config, then the stage is done.
    if (_one_shot_done) {
      ctx.signal_done();
      co_return;
    }
    _one_shot_done = true;
  }
  auto finish_one_shot = [&]() {
    if (!wired) { ctx.signal_done(); }
  };
  if (family() == Family::kMossSfx) {
    co_await process_moss_(ctx, prompt_fd, wired);
    finish_one_shot();
    co_return;
  }
  if (family() == Family::kAce) {
    co_await process_ace_(ctx, prompt_fd, wired);
    finish_one_shot();
    co_return;
  }
  if (family() == Family::kMusic3) {
    namespace m3 = genai::music3;
    // Taking turns, a song starts with the AR half alone: the last song's
    // flow half let go (it already was, unless that song failed) and this
    // one's language model loaded again.
    if (_tok && _m3_swap) {
      release_music3_flow_();
      (void)load_music3_ar_();
    }
    if (!_tok || !_m3_ar || (!_m3_swap && !_m3_dit)) {
      session()->warn(fmt("GenerateAudioStage('{}'): no model; skipping",
                          this->id()));
      finish_one_shot();
      co_return;
    }
    if (req.style.empty() || req.lyrics.empty()) {
      session()->warn(fmt("GenerateAudioStage('{}'): MiniMax-Music3 needs "
                          "both a caption (style) and lyrics; skipping",
                          this->id()));
      finish_one_shot();
      co_return;
    }
    const std::vector<std::int32_t> ids = m3::encode_text(
        *_tok, _m3_added, m3::prompt_text(req.style, req.lyrics));
    if ((int)ids.size() > m3::kMaxPromptTokens) {
      session()->warn(fmt("GenerateAudioStage('{}'): the prompt is {} "
                          "tokens; MiniMax-Music3 takes at most {}; "
                          "skipping", this->id(), ids.size(),
                          m3::kMaxPromptTokens));
      finish_one_shot();
      co_return;
    }
    // int(seconds * 25), as the reference converts audio_duration.
    int max_frames = m3::kMaxFrames;
    if (_max_seconds > 0.0) {
      max_frames = std::max(
          1, std::min(max_frames,
                      (int)(_max_seconds * m3::kFramesPerSecond)));
    }
    revise_song_bytes_(song_bytes_((int)ids.size(), max_frames, false));
    UiProgress bar = session()->open_progress("song");
    auto stop = [&]() { return ctx.stop_requested(); };
    std::string err;
    genai::MetalMusic3Ar::Song song;
    const float ar_cfg = req.cfg_scale >= 0.0f ? req.cfg_scale : m3::kArCfg;
    const bool ok = _m3_ar->generate(
        ids, max_frames, req.seed,
        [&](int f) {
          bar.update(0, 0, fmt("writing the song: {:.1f} s",
                               (double)f / m3::kFramesPerSecond)());
          return !stop();
        },
        &song, &err, ar_cfg);
    // The codes are written: taking turns, the language model goes before
    // the flow matching loads.
    if (_m3_swap) { release_music3_ar_(); }
    if (!ok) {
      session()->warn(fmt("GenerateAudioStage('{}'): the song phase "
                          "failed: {}", this->id(), err));
      finish_one_shot();
      co_return;
    }
    if (song.stopped) { co_return; }
    if (song.frames == 0) {
      session()->warn(fmt("GenerateAudioStage('{}'): the model ended the "
                          "song before its first frame; nothing to emit",
                          this->id()));
      finish_one_shot();
      co_return;
    }
    const double ar_s = song.seconds - song.prefill_seconds;
    session()->info(fmt(
        "GenerateAudioStage('{}'): song written -- {} frames ({:.1f} s of "
        "audio{}) in {:.1f} s ({:.1f} frames/s, prompt {} tokens in "
        "{:.1f} s)", this->id(), song.frames,
        (double)song.frames / m3::kFramesPerSecond,
        song.ended ? ", the model ended it" : ", at the cap", song.seconds,
        ar_s > 0 ? (double)song.frames / ar_s : 0.0, ids.size(),
        song.prefill_seconds));
    const int steps = _ode_steps > 0 ? _ode_steps : m3::kDitSteps;
    const float cfg = _flow_cfg >= 0.0 ? (float)_flow_cfg : m3::kDitCfg;
    if (_m3_swap && !load_music3_flow_()) {
      finish_one_shot();
      co_return;
    }
    std::vector<float> lat;
    const DenoiseMark mark =
        DenoiseMark::take(_m3_dit->gpu_flops().flushed());
    const auto t_nar = std::chrono::steady_clock::now();
    const bool ok2 = _m3_dit->synthesize(
        song.hiddens.data(), song.frames, req.seed, steps, cfg, &lat,
        [&](int done, int total) {
          bar.update((std::uint64_t)done, (std::uint64_t)total,
                     "synthesizing");
          return !stop();
        },
        &err);
    if (!ok2) {
      if (!err.empty()) {
        session()->warn(fmt("GenerateAudioStage('{}'): flow matching "
                            "failed: {}", this->id(), err));
      }
      finish_one_shot();
      co_return;
    }
    const auto& st = _m3_dit->stats();
    const double loop_s = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - t_nar)
                              .count();
    session()->info(fmt(
        "GenerateAudioStage('{}'): latents in {:.1f} s ({} windows x {} "
        "steps, {:.0f} ms an evaluation of both guidance rows)",
        this->id(), loop_s, st.windows, steps,
        st.evals > 0 ? st.ms / st.evals : 0.0));
    log_denoise_rate_(session(), this->id(), st.evals, loop_s,
                      st.ms / 1e3,
                      mark.counted(_m3_dit->gpu_flops().flushed()),
                      mark.meter_gpu(), mark.meter_ane());
    // Taking turns, the flow half goes before the decode downstream.
    if (_m3_swap) { release_music3_flow_(); }
    bar.finish();
    const int Z = m3::kLatentChannels;
    const int T = (int)(lat.size() / (std::size_t)Z);
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::F32;
    out->shape = {1, (std::int64_t)Z, (std::int64_t)T};
    out->resize_contiguous(lat.size());
    std::memcpy(out->as_f32(), lat.data(), lat.size() * sizeof(float));
    FlexData sb = FlexData::make_object();
    sb.as_object().insert_or_assign(
        sideband::kLatentsPerSecond,
        FlexData::make_real(m3::kLatentsPerSecond));
    out->sideband = std::move(sb);
    provenance::set_model_name(out->sideband, _hf_dir);
    co_await ctx.write(0, std::move(out));
    ++_songs;
    finish_one_shot();
    co_return;
  }
  if (!_model || !_tok) {
    session()->warn(fmt("GenerateAudioStage('{}'): no model; skipping",
                        this->id()));
    finish_one_shot();
    co_return;
  }
  if (!yue2::parse_cot(cot, &req.cot)) {
    session()->warn(fmt("GenerateAudioStage('{}'): cot '{}' is not full, "
                        "melody or off; skipping", this->id(), cot));
    finish_one_shot();
    co_return;
  }
  std::string err;
  if (!req.valid(&err)) {
    session()->warn(fmt("GenerateAudioStage('{}'): {}; skipping",
                        this->id(), err));
    finish_one_shot();
    co_return;
  }
  if (req.style.empty() && req.lyrics.empty()) {
    session()->warn(fmt("GenerateAudioStage('{}'): neither style nor lyrics "
                        "given; skipping", this->id()));
    finish_one_shot();
    co_return;
  }

  const int ctx_len = _model->config().context;
  auto clamp_budget = [&](yue2::Sampling* s, std::size_t prefix) {
    const int room = ctx_len - (int)prefix;
    s->max_tokens = std::max(1, std::min(s->max_tokens, room));
    s->min_tokens = std::min(s->min_tokens, s->max_tokens);
  };
  UiProgress bar = session()->open_progress("song");
  auto stop = [&]() { return ctx.stop_requested(); };

  // ---- 1. the score -----------------------------------------------------
  std::vector<std::int32_t> abc_ids;
  std::string score;
  if (req.cot != yue2::Cot::kOff) {
    if (!req.abc.empty()) {
      abc_ids = _tok->encode(yue2::nfc(req.abc));
      score = req.abc;
    } else {
      const std::vector<std::int32_t> pre =
          yue2::token_prefix(req, *_tok, nullptr);
      yue2::Sampling s = yue2::Sampling::abc_default();
      s.temperature = (float)_abc_temperature;
      s.top_p = (float)_abc_top_p;
      s.top_k = _abc_top_k;
      s.repetition_penalty = (float)_abc_penalty;
      clamp_budget(&s, pre.size());
      genai::MetalYue2Model::DecodeResult res;
      const bool ok = _model->decode(
          pre, yue2::Phase::kAbc, s, req.seed, nullptr, 1.0f, false,
          [&](std::int32_t, int k) {
            bar.update(0, 0, fmt("planning score: {} tokens", k + 1)());
            return !stop();
          },
          &res, &err);
      if (!ok) {
        session()->warn(fmt("GenerateAudioStage('{}'): planning failed: {}",
                            this->id(), err));
        finish_one_shot();
        co_return;
      }
      if (res.stopped) { co_return; }
      abc_ids = std::move(res.ids);
      score = _tok->decode(abc_ids);
      session()->info(fmt(
          "GenerateAudioStage('{}'): score planned -- {} tokens in {:.1f} s "
          "({:.1f} tok/s){}", this->id(), abc_ids.size(), res.seconds,
          res.seconds > 0 ? (double)abc_ids.size() / res.seconds : 0.0,
          res.truncated ? ", TRUNCATED at the budget" : ""));
    }
  }

  // ---- 2. the song's semantic tokens -----------------------------------
  const std::vector<std::int32_t> prefix = yue2::token_prefix(
      req, *_tok, req.cot == yue2::Cot::kOff ? nullptr : &abc_ids);
  const float guide = req.guidance();
  std::vector<std::int32_t> negative;
  if (guide != 1.0f) {
    negative = yue2::negative_prefix(
        req, *_tok, req.cot == yue2::Cot::kOff ? nullptr : &abc_ids);
  }
  yue2::Sampling ss = yue2::Sampling::semantic_default();
  ss.temperature = (float)_song_temperature;
  ss.top_p = (float)_song_top_p;
  ss.top_k = _song_top_k;
  ss.repetition_penalty = (float)_song_penalty;
  if (_max_seconds > 0.0) {
    ss.max_tokens = std::max(
        1, std::min(ss.max_tokens,
                    (int)std::ceil(_max_seconds * yue2::kLatentsPerSecond)));
  }
  clamp_budget(&ss, std::max(prefix.size(), negative.size()));
  // This song's bound, now that its prefix, budget and guidance are known:
  // the claims rise to it before anything is allocated for it.
  revise_song_bytes_(song_bytes_(
      (int)std::max(prefix.size(), negative.size()), ss.max_tokens,
      guide != 1.0f));
  genai::MetalYue2Model::DecodeResult song;
  {
    const bool ok = _model->decode(
        prefix, yue2::Phase::kSemantic, ss, req.seed,
        negative.empty() ? nullptr : &negative, guide,
        req.cot == yue2::Cot::kOff,
        [&](std::int32_t, int k) {
          bar.update(0, 0, fmt("writing the song: {:.1f} s",
                               (double)(k + 1) /
                                   yue2::kLatentsPerSecond)());
          return !stop();
        },
        &song, &err);
    if (!ok) {
      session()->warn(fmt("GenerateAudioStage('{}'): the song phase "
                          "failed: {}", this->id(), err));
      finish_one_shot();
      co_return;
    }
    if (song.stopped) { co_return; }
  }
  std::vector<std::int32_t> codes;
  codes.reserve(song.ids.size());
  for (std::int32_t id : song.ids) {
    codes.push_back(id - yue2::kCodecOffset);
  }
  if (codes.empty()) {
    session()->warn(fmt("GenerateAudioStage('{}'): the model ended the song "
                        "before its first frame; nothing to emit",
                        this->id()));
    finish_one_shot();
    co_return;
  }
  session()->info(fmt(
      "GenerateAudioStage('{}'): song written -- {} tokens ({:.1f} s of "
      "audio) in {:.1f} s ({:.1f} tok/s){}", this->id(), codes.size(),
      (double)codes.size() / yue2::kLatentsPerSecond, song.seconds,
      song.seconds > 0 ? (double)codes.size() / song.seconds : 0.0,
      song.truncated ? ", TRUNCATED at the budget" : ""));

  // ---- 3. latents --------------------------------------------------------
  std::vector<float> lat;
  const auto t_nar = clk::now();
  {
    const bool ok = _model->synthesize(
        prefix, codes, req.seed, _ode_steps > 0 ? _ode_steps : 32, &lat,
        [&](int done, int total) {
          bar.update((std::uint64_t)done, (std::uint64_t)total,
                     "synthesizing");
          return !stop();
        },
        &err);
    if (!ok) {
      if (!err.empty()) {
        session()->warn(fmt("GenerateAudioStage('{}'): flow matching "
                            "failed: {}", this->id(), err));
      }
      finish_one_shot();
      co_return;
    }
  }
  const double nar_s =
      std::chrono::duration<double>(clk::now() - t_nar).count();
  {
    // What the tiers DID, not what was asked: a knob that silently did
    // nothing and one that did something look the same in a wall clock.
    const auto& st = _model->nar_stats();
    std::string tiers;
    if (st.ane_rows > 0) {
      tiers += fmt(", ANE {:.0f}% of feed-forward rows",
                   100.0 * (double)st.ane_rows / (double)st.ffn_rows)();
    }
    if (st.sol_layers > 0) {
      tiers += fmt(", Sol kept {:.1f}% of key blocks",
                   100.0 * st.sol_kept())();
    }
    if (st.sage_layers > 0) {
      tiers += fmt(", Sage on {} attention calls", st.sage_layers)();
    }
    if (st.i8_gemms > 0) {
      tiers += fmt(", {} int8 GEMMs", st.i8_gemms)();
    }
    // And what the song left held beside the weights against what the
    // claims book for it: a figure above the booking is a plan that
    // under-reads, and this line is where it shows.
    session()->info(fmt(
        "GenerateAudioStage('{}'): latents in {:.1f} s ({} steps, {:.0f} ms "
        "an evaluation{}); {} MB held beside the weights, {} MB booked",
        this->id(), nar_s, _ode_steps > 0 ? _ode_steps : 32,
        st.evals > 0 ? st.ms / st.evals : 0.0, tiers,
        _model->held_scratch_bytes() >> 20, _booked.held >> 20));
  }
  bar.finish();

  // [frames, 64] -> the beat's channel-major [1, 64, frames].
  const int Z = yue2::kLatentDim;
  const int T = (int)(lat.size() / (std::size_t)Z);
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = TensorBeat::DType::F32;
  out->shape = {1, (std::int64_t)Z, (std::int64_t)T};
  out->resize_contiguous(lat.size());
  float* dst = out->as_f32();
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < Z; ++c) {
      dst[(std::size_t)c * T + t] = lat[(std::size_t)t * Z + c];
    }
  }
  FlexData sb = FlexData::make_object();
  sb.as_object().insert_or_assign(
      sideband::kLatentsPerSecond,
      FlexData::make_real((double)yue2::kLatentsPerSecond));
  out->sideband = std::move(sb);
  provenance::set_model_name(out->sideband, _hf_dir);
  co_await ctx.write(0, std::move(out));
  if (req.cot != yue2::Cot::kOff && ctx.num_oports() > 1) {
    _last_score = score;
    co_await ctx.write(1, make_payload<FlexDataPayload>(
                              FlexData::make_string(score)));
  }
  ++_songs;
  finish_one_shot();
  co_return;
#endif
}

VPIPE_REGISTER_STAGE(GenerateAudioStage)
VPIPE_REGISTER_SPEC(GenerateAudioStage, kSpec)

}  // namespace vpipe
