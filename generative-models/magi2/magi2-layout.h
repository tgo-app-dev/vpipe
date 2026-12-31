#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_LAYOUT_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_LAYOUT_H

// Where MAGI-2-preview's parts live under the release's root (sand-ai/
// MAGI-2-preview): the preview DiT (preview/, sharded safetensors, no
// config -- its shapes are read off the tensors), the refiner
// (refiner/), Qwen3.5-27B (text_encoder/), the turbo video decoder
// (turbo_vae/: a config JSON and checkpoint.ckpt), Stable Audio Open's
// autoencoder (stable-audio-open-1.0/) and the Wan2.2 VAE
// (vae/Wan2.2_VAE.pth, whose encoder image-to-video needs).
//
// The root is told by its files -- the preview's index naming the
// preview's own tensors, and the decoders beside it -- because nothing
// in it carries a class name.

#include <cstddef>
#include <string>

namespace vpipe {

class FlexData;
namespace genai { class MetalLlamaWeights; }

namespace genai {
namespace magi2 {

struct Layout {
  std::string root, preview, refiner, text_encoder, turbo, audio, wan_vae;
};

// True (and `out` filled; the optional parts empty where absent) for a
// MAGI-2-preview root. Cheap: a few stats and one index read, memoized
// per root.
bool resolve_layout(const std::string& root, Layout* out);
inline bool
is_root(const std::string& root)
{
  return resolve_layout(root, nullptr);
}

// MAGI-2 (the base model): its transformer's directory (sand-ai/MAGI-2:
// 41 shards, their index naming the mHC projections, and
// audio_latent_stats.safetensors), the other parts in their authors'
// repos. Looked for, in order, as SIBLINGS of the root (the release's
// ckpt/ layout: base/, turbo_vae/, text_encoder/, vae/Wan2.2_VAE.pth,
// ear_vae/pretrained_weight/ear_vae_44k.pyt) and in the models
// directory two levels up (model-fetch's <org>/<repo>:
// sand-ai/MAGI-2-TurboVAED, Qwen/Qwen3.5-27B, Wan-AI/Wan2.2-TI2V-5B,
// earlab/EAR_VAE). A part not found is left empty; the text encoder
// counts only with its weights' index (a tokenizer alone does not).
// `refiner` is MAGI-2-PREVIEW's 1080p second stage, which the base model
// may run after its own denoise (magi2-model-config's refine keys): a
// sibling refiner/ (the release's ckpt/ layout) or
// <models>/sand-ai/MAGI-2-preview/refiner (model-fetch's -- the whole
// preview repo, or its refiner alone, catalogued as
// sand-ai/MAGI-2-preview-refiner), told by its index.
struct BaseLayout {
  std::string root, stats, turbo, ear, text_encoder, wan_vae, refiner;
};
bool resolve_base_layout(const std::string& root, BaseLayout* out);

// THE PARTS GIVEN APART (feature magi2-parts/1). A host that keeps its
// models in more than one place names where each part is; a part it
// names is read from there and NEVER searched for beside the root, so a
// copy there is neither read nor counted, and a named path that holds no
// such part leaves the part EMPTY (with a problem naming key and path)
// -- never another copy. A part not named is searched for as above.
//
//   text_encoder_dir  Qwen3.5-27B: its folder (with its weights' index),
//                     or a folder holding text_encoder/
//   turbo_vae_dir     the turbo video decoder: its folder
//                     (sand-ai/MAGI-2-TurboVAED: model.safetensors and
//                     its config), its model.safetensors, or a folder
//                     holding turbo_vae/ or MAGI-2-TurboVAED/
//   ear_vae           the EAR audio VAE: the ear_vae_44k.pyt file, or its
//                     folder (earlab/EAR_VAE, pretrained_weight/ inside)
//   wan_vae           the Wan2.2 VAE: the Wan2.2_VAE.pth file, or a
//                     folder holding it (Wan-AI/Wan2.2-TI2V-5B, or vae/)
//   refiner_dir       MAGI-2-preview's refiner: its folder (with its
//                     index), or a folder holding refiner/ (the preview
//                     repository)
//
// Paths only: a stage resolves a models-DB key to its directory first.
// The keys ride magi2-model-config's beat (generate-video's family reads
// them there) and magi2-references' config; the generic stages name the
// parts they read with their own keys (diffusion-conditioner
// `text_encoder_dir`, vae-decode `video_vae_dir` -> the turbo decoder,
// vae-encode `video_vae_dir` -> the Wan2.2 VAE, audio-vae-decode
// `audio_vae_dir` -> the EAR VAE).
inline constexpr const char* kTextEncoderDirKey = "text_encoder_dir";
inline constexpr const char* kTurboVaeDirKey = "turbo_vae_dir";
inline constexpr const char* kEarVaeKey = "ear_vae";
inline constexpr const char* kWanVaeKey = "wan_vae";
inline constexpr const char* kRefinerDirKey = "refiner_dir";

struct BaseParts {
  std::string text_encoder, turbo, ear, wan_vae, refiner;
  bool any() const noexcept
  {
    return !text_encoder.empty() || !turbo.empty() || !ear.empty() ||
           !wan_vae.empty() || !refiner.empty();
  }
};
// The five keys of a config object (absent, empty or not a string: not
// given). Null / not an object: none.
BaseParts base_parts_of(const FlexData* config);
// Each part where a given path holds it, "" where it does not.
std::string text_encoder_at(const std::string& path);
std::string turbo_vae_at(const std::string& path);
std::string ear_vae_at(const std::string& path);
std::string wan_vae_at(const std::string& path);
std::string refiner_at(const std::string& path);
// The parts given that hold nothing, one sentence each naming the key and
// the path ("" when every one given is there).
std::string base_parts_problem(const BaseParts& parts);
// resolve_base_layout with `parts` read where given (see above).
bool resolve_base_layout(const std::string& root, const BaseParts& parts,
                         BaseLayout* out);
inline bool
is_base_root(const std::string& root)
{
  return resolve_base_layout(root, nullptr);
}

// A DiT GIVEN APART (feature magi2-dit-dir/1). The root -- the release's
// folder, or its FRAME: README / LICENSE / NOTICE, model.safetensors.
// index.json and audio_latent_stats.safetensors with no shards (the
// catalogue's sand-ai/MAGI-2-frame) -- still says it is MAGI-2 and keeps
// the soundtrack's statistics and the parts beside it; the model config's
// `dit_dir` (magi2-model-config's, or generate-video's folded into it)
// names the DiT: a single .safetensors, a folder of shards (an index, or
// shards alone), or a models-DB key the stage resolved. Empty: the root's
// own shards.
inline constexpr const char* kDitDirKey = "dit_dir";
// The model config's `dit_dir`, or "" (null / not an object / absent).
std::string dit_dir_of(const FlexData* model_config);
// The DiT a base run reads: `dit_dir` when given, else the root.
std::string base_dit_path(const std::string& root,
                          const FlexData* model_config);
// Whether `root` holds its own DiT: every shard its index names present.
// False for a frame.
bool base_root_has_dit(const std::string& root);
// Whether `path` reads as MAGI-2's base DiT (its embedder and mHC
// projections, after the ComfyUI prefix is dropped; not the preview's);
// false with `why` naming what it is not. Memoized per path.
bool is_base_dit(const std::string& path, std::string* why);
// Where a base run's DiT is, checked: base_dit_path, refusing a frame
// with no DiT given and a given path that is not a base DiT, by name.
bool base_dit_checked(const std::string& root, const FlexData* model_config,
                      std::string* dit, std::string* why);

// A MAGI-2 DiT ComfyUI saved: every tensor under `model.diffusion_model.`
// (or `diffusion_model.`), the prefix dropped so every reader sees the
// release's names. 0 (untouched) for anything else. Applied once at open
// (MetalLlamaWeights::open_model), single files and shards alike.
std::size_t translate_comfy_prefix(MetalLlamaWeights& w);

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_LAYOUT_H
