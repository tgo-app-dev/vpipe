#ifndef VPIPE_STAGES_MINIMAX_H3_PARTS_H
#define VPIPE_STAGES_MINIMAX_H3_PARTS_H

// minimax-h3-parts.h -- MiniMax-H3's text encoder, video VAE and audio
// VAE, each from a folder of its own.
//
// Both released partitions (FL2VA, Ref2VA) are complete diffusers
// pipelines: every H3 stage found the three shared parts INSIDE its
// model root -- `text_encoder/`, `video_vae/`, `audio_vae/`, or a
// Comfy-Org repack's `text_encoders/` and `vae/` files -- through each
// model's resolver. The catalogue also fetches the partitions in PIECES
// (MiniMaxAI/MiniMax-H3-FL2VA-DiT, -Ref2VA-DiT, -VAE, -text-encoder),
// and pieces need not sit in one folder. Three optional keys name where
// each part is, on every stage that reads one:
//
//   text_encoder_dir  MiniMax-H3's text encoder: its folder (config.json
//                     and weights), a Comfy-Org single file, a root that
//                     holds one, or a models-DB key. Config and weights
//                     come from there (a stage's `encoder_dir` still
//                     names the WEIGHTS alone when set too). Its
//                     tokenizer: the model root's tokenizer/ or
//                     processor/ (on MiniMaxAI's repository root, a
//                     partition folder's) first, then the encoder's own.
//   video_vae_dir     the video VAE: `video_vae/` (with `source/`), a
//                     Comfy-Org file, a root holding `video_vae/` (a
//                     partition), or a models-DB key.
//   audio_vae_dir     the audio VAE, alike (`audio_vae/`, a Comfy-Org
//                     file, a root holding one).
//
// UNSET OR EMPTY: exactly the old reading -- the part from the model
// root, every layout as it was. SET: the part from there and never from
// the root, so a root that also carries a copy is neither read nor
// counted; a path that holds no such part is refused by name at load,
// never answered from the root's copy.
//
// WHOSE KEYS. MiniMax-H3's parts, and MAGI-2's base model's (feature
// magi2-parts/1: text_encoder_dir its Qwen3.5-27B, video_vae_dir its
// turbo decoder on vae-decode and its Wan2.2 VAE on vae-encode,
// audio_vae_dir its EAR VAE -- read by its VAE family through
// genai::claim_with_parts and by the conditioner, never by the H3 code
// below, which passes a MAGI-2 root over in silence). A P-H3-Image root
// conditions through its own Qwen3-VL-4B and decodes with its own
// one-frame VAE, so it reads none of the three; a MiniMax-H3-Image root
// conditions on MiniMax-H3's text encoder (text_encoder_dir names it, as
// its stage's `encoder_dir` does) and keeps its own 2D VAE and no
// audio, so the two VAE keys are passed over there. A root whose own VAE
// is another family's (Krea-2, FLUX.2, Wan, a registered family) ignores
// them too.
// A key passed over is said at debug level, never acted on.
//
// Every answer here reads the filesystem (headers and configs, no
// weights) and the models DB; nothing loads.

#include "pipeline/stage-config.h"
#include "stages/model-registry.h"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace vpipe {

class FlexData;
class SessionContextIntf;

namespace minimax_h3_parts {

inline constexpr std::string_view kTextEncoderDir = "text_encoder_dir";
inline constexpr std::string_view kVideoVaeDir    = "video_vae_dir";
inline constexpr std::string_view kAudioVaeDir    = "audio_vae_dir";

// The three keys as a stage declares them, spliced into its attributes
// by with_part_keys() so every stage documents them in one wording.
inline constexpr ConfigKey kConfigKeys[] = {
  {.key = kTextEncoderDir, .type = ConfigType::String, .required = false,
   .doc = "MiniMax-H3 (and MAGI-2's base, below): where its TEXT "
          "ENCODER is, when not in the model root -- its folder "
          "(config.json + weights), a Comfy-Org "
          "single file (text_encoders/qwen3vl_32b_minimax_h3_*.safetensors), "
          "a root holding one, or a registry key. Config and weights come "
          "from there (encoder_dir, when also set, still names the weights "
          "alone); the tokenizer from the model root's tokenizer/ or "
          "processor/ (or its partition folder's), else the encoder's own. "
          "Unset: the model root's, as "
          "ever. A path holding no text encoder is refused by name. "
          "MiniMax-H3-Image: names its encoder as encoder_dir does. "
          "P-H3-Image (its own Qwen3-VL-4B) ignores it. MAGI-2 (the base "
          "model): where Qwen3.5-27B is (its folder, with its weights' "
          "index), when not beside the checkpoint",
   .suggest_db = kModelRegistryDb,
   .is_path = true, .path_filter = "*.safetensors"},
  {.key = kVideoVaeDir, .type = ConfigType::String, .required = false,
   .doc = "MiniMax-H3 (and MAGI-2's base, below): where its VIDEO VAE "
          "is, when not in the model root -- video_vae/ (with source/), "
          "a Comfy-Org file "
          "(vae/minimax_h3_video_vae_*.safetensors), a root holding "
          "video_vae/ (a partition), or a registry key. Config and weights "
          "from there. Unset: the model root's, as ever. A path holding no "
          "H3 video VAE is refused by name. MiniMax-H3-Image and "
          "P-H3-Image keep their own image VAE and ignore it, as does a "
          "root whose VAE is another family's. MAGI-2 (the base model): "
          "on vae-decode its TURBO video decoder (its folder: "
          "sand-ai/MAGI-2-TurboVAED), on vae-encode its Wan2.2 VAE "
          "(Wan2.2_VAE.pth, or a folder holding it), when not beside the "
          "checkpoint",
   .suggest_db = kModelRegistryDb,
   .is_path = true, .path_filter = "*.safetensors"},
  {.key = kAudioVaeDir, .type = ConfigType::String, .required = false,
   .doc = "MiniMax-H3 (and MAGI-2's base, below): where its AUDIO VAE "
          "is, when not in the model root -- audio_vae/, a Comfy-Org file "
          "(vae/minimax_h3_audio_vae_*.safetensors), a root holding "
          "audio_vae/, or a registry key. Config and weights from there. "
          "Unset: the model root's, as ever. A path holding no H3 audio "
          "VAE is refused by name. MiniMax-H3-Image and P-H3-Image (no "
          "audio) ignore it. MAGI-2 (the base model): its EAR audio VAE "
          "(ear_vae_44k.pyt, or earlab/EAR_VAE), when not beside the "
          "checkpoint",
   .suggest_db = kModelRegistryDb,
   .is_path = true, .path_filter = "*.safetensors"},
};
inline constexpr std::size_t kConfigKeyCount =
    sizeof(kConfigKeys) / sizeof(kConfigKeys[0]);

// A stage's attribute table with the three keys appended. constexpr, so
// a stage keeps its table in static storage:
//   constexpr auto kAllAttrs = minimax_h3_parts::with_part_keys(kAttrs);
template <std::size_t N>
constexpr std::array<ConfigKey, N + kConfigKeyCount>
with_part_keys(const ConfigKey (&attrs)[N])
{
  std::array<ConfigKey, N + kConfigKeyCount> out{};
  for (std::size_t i = 0; i < N; ++i) { out[i] = attrs[i]; }
  for (std::size_t i = 0; i < kConfigKeyCount; ++i) {
    out[N + i] = kConfigKeys[i];
  }
  return out;
}

// The three values as a stage was configured, unresolved.
struct Parts {
  std::string text_encoder;
  std::string video_vae;
  std::string audio_vae;

  bool any() const noexcept {
    return !text_encoder.empty() || !video_vae.empty() || !audio_vae.empty();
  }
};

// ---- where a part IS, given a path ------------------------------------
//
// Each answers what its model's resolver finds in or at `path` -- a
// component folder, a Comfy-Org file, a root holding the part -- and ""
// when `path` holds no such part. A path that resolves to itself and
// does not read as the part is "".

// The text encoder as MiniMaxH3TextEncoder::resolve_encoder_dir finds it
// and its config reads (a folder with config.json, or a Comfy-Org file).
std::string text_encoder_at(const std::string& path);

// The video VAE as the VAE stages NAME it: the OUTER `video_vae/` (whose
// config names the class; its weights sit in `source/`), a diffusers
// AutoencoderKLMiniMaxH3 folder, or a Comfy-Org file -- what
// resolve_vae_dir() returns for a partition root. Its class must be one
// builtin_vae_family() runs as "minimax-h3".
std::string video_vae_at(const std::string& path);

// The audio VAE as MetalMiniMaxH3AudioVae::resolve_vae_dir finds it and
// its config reads.
std::string audio_vae_at(const std::string& path);

// ---- whose keys --------------------------------------------------------

// Whether each key speaks for a stage over model root `root` (see
// "WHOSE KEYS" above). video_vae_applies also passes over a root whose
// own VAE, as resolve_vae_dir() finds it, is not MiniMax-H3's.
bool text_encoder_applies(const std::string& root);
bool video_vae_applies(const std::string& root);
bool audio_vae_applies(const std::string& root);

// ---- the root a part is resolved from ----------------------------------
//
// `root` (the model root) when the key is unset or does not apply --
// the call site's resolver then reads the part from the root exactly as
// before -- else the key's path (resolve_model_dir: a path or a models-DB
// key). Feed the answer to the same resolver the site already calls.
std::string text_encoder_root(const SessionContextIntf* session,
                              const Parts& parts, const std::string& root);
std::string video_vae_root(const SessionContextIntf* session,
                           const Parts& parts, const std::string& root);
std::string audio_vae_root(const SessionContextIntf* session,
                           const Parts& parts, const std::string& root);

// Whether a key is set AND speaks for `root`: the part is read from the
// key's path, not the root.
bool text_encoder_named(const Parts& parts, const std::string& root);
bool video_vae_named(const Parts& parts, const std::string& root);
bool audio_vae_named(const Parts& parts, const std::string& root);

// ---- for the stages ----------------------------------------------------

// Which parts a stage reads, for problem().
enum : unsigned {
  kTextEncoder = 1u << 0,
  kVideoVae    = 1u << 1,
  kAudioVae    = 1u << 2,
};

// The first of the parts in `which` whose key is set, speaks for `root`
// and holds no such part, as a refusal naming the key and its path; ""
// when every one asked about is readable. A stage says it and goes
// inert rather than reading the root's copy. Only the parts a stage
// reads: a VAE stage is not refused over the encoder's key.
std::string problem(const SessionContextIntf* session, const Parts& parts,
                    const std::string& root, unsigned which);

// The keys that are set and do NOT speak for `root`, as one note for a
// debug line ("" when none): a key passed over is said, never acted on.
std::string passed_over(const Parts& parts, const std::string& root);

// The tokenizer.json to read the prompt with when text_encoder_dir names
// the encoder, ahead of the encoder's own: the model root's tokenizer/ or
// processor/, a tokenizer.json at its top (a repack's), or -- MiniMaxAI's
// repository root, where a "-DiT" piece's models-DB key resolves -- the
// partition folder's, `model_type`'s partition first (the hf_dir
// record's; either when it names none). "" when the key is not in force
// or none is there (the encoder's own, as its loader searches, then
// answers).
std::string root_tokenizer(const Parts& parts, const std::string& root,
                           const std::string& model_type = {});

// The keys that are set, each resolved (a models-DB key to its path, a
// path as it is), as one config object -- what a stage hands a
// registered VAE family that reads its parts apart
// (genai::claim_with_parts: MAGI-2's base model, feature magi2-parts/1,
// names its turbo decoder, Wan2.2 VAE and EAR VAE with the same keys).
// An empty object when none is set.
FlexData resolved_bag(const SessionContextIntf* session, const Parts& parts);

// What an idle-unload rule weighs as the TEXT ENCODER beside a VAE: the
// encoder text_encoder_dir names when it speaks for `root`, else
// `<root>/text_encoder` as the rules always named it.
std::string text_encoder_peer(const SessionContextIntf* session,
                              const Parts& parts, const std::string& root);

}  // namespace minimax_h3_parts
}  // namespace vpipe

#endif
