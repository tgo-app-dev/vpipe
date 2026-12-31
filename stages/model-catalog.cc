#include "stages/model-catalog.h"

#include "generative-models/detect-profile.h"
#include "common/flex-data.h"

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <utility>

namespace vpipe {

namespace {

// An `extra` holding `local_subdir` (see ModelCatalogEntry::extra).
FlexData
local_subdir_extra_(const char* sub)
{
  FlexData extra = FlexData::make_object();
  extra.as_object().insert_or_assign(catalog_extra::kLocalSubdir,
                                     FlexData::make_string(sub));
  return extra;
}

// An `extra` holding `variant_aliases` (see ModelCatalogEntry::extra).
FlexData
variant_aliases_extra_(std::initializer_list<const char*> aliases)
{
  FlexData list = FlexData::make_array();
  for (const char* a : aliases) {
    list.as_array().push_back(FlexData::make_string(a));
  }
  FlexData extra = FlexData::make_object();
  extra.as_object().insert_or_assign(catalog_extra::kVariantAliases,
                                     std::move(list));
  return extra;
}

// An `extra` holding both: the folder a record names (local_subdir) and
// the handles that select it exactly (variant_aliases).
FlexData
local_subdir_aliases_extra_(const char* sub,
                            std::initializer_list<const char*> aliases)
{
  FlexData extra = variant_aliases_extra_(aliases);
  extra.as_object().insert_or_assign(catalog_extra::kLocalSubdir,
                                     FlexData::make_string(sub));
  return extra;
}

// Whether `w` (lowercased) is one of e's variant_aliases, compared
// lowercased. Exact only: an alias is a handle, not a description.
bool
variant_alias_hit_(const ModelCatalogEntry& e, const std::string& w)
{
  if (!e.extra.is_object()) { return false; }
  FlexData extra = e.extra;  // as_object() is a view: keep its owner
  auto o = extra.as_object();
  if (!o.contains(catalog_extra::kVariantAliases)) { return false; }
  FlexData list = o.at(catalog_extra::kVariantAliases);
  if (!list.is_array()) { return false; }
  auto a = list.as_array();
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::string v(a.at(i).as_string(""));
    for (char& c : v) { c = (char)tolower((unsigned char)c); }
    if (!v.empty() && v == w) { return true; }
  }
  return false;
}

// The models that ship WITH vpipe. `model_catalog()` below returns this
// followed by whatever plugins contributed; see register_catalog_entries.
const std::vector<ModelCatalogEntry>&
builtin_catalog_()
{
  // ==================================================================
  // MODEL CATALOGUE -- single edit point. Append an entry to add a
  // model; the selection menu rebuilds itself from this table.
  // ==================================================================

  // The Wan2.2-I2V-A14B (diffusers) files. `assets/` is the README's
  // showcase art and is skipped; everything else is load-bearing, and the
  // two 54 GB expert transformers dominate (they ship fp32 -- the
  // reference runs them in bf16, which is what our loader converts to).
  // ~126 GB total, so this is the largest catalogued model by some margin.
  static const std::vector<std::string> kWan22I2VFiles = {
      "model_index.json",
      "transformer/config.json",
      "transformer/diffusion_pytorch_model.safetensors.index.json",
      "transformer/diffusion_pytorch_model-00001-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00002-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00003-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00004-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00005-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00006-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00007-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00008-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00009-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00010-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00011-of-00012.safetensors",
      "transformer/diffusion_pytorch_model-00012-of-00012.safetensors",
      "transformer_2/config.json",
      "transformer_2/diffusion_pytorch_model.safetensors.index.json",
      "transformer_2/diffusion_pytorch_model-00001-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00002-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00003-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00004-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00005-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00006-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00007-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00008-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00009-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00010-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00011-of-00012.safetensors",
      "transformer_2/diffusion_pytorch_model-00012-of-00012.safetensors",
      "text_encoder/config.json",
      "text_encoder/model.safetensors.index.json",
      "text_encoder/model-00001-of-00003.safetensors",
      "text_encoder/model-00002-of-00003.safetensors",
      "text_encoder/model-00003-of-00003.safetensors",
      "tokenizer/tokenizer.json",
      "tokenizer/tokenizer_config.json",
      "tokenizer/special_tokens_map.json",
      "tokenizer/spiece.model",
      "vae/config.json",
      "vae/diffusion_pytorch_model.safetensors",
      "scheduler/scheduler_config.json"};

  // The MiniMax-H3 FL2VA files. The repo is PARTITIONED: `FL2VA/` and
  // `Ref2VA/` are each a complete pipeline (their transformer configs are
  // byte-identical -- only `model_index.json`'s `_minimax_h3.partition`
  // tells them apart), so pinning one partition halves the download and
  // still yields a runnable model root at `<repo>/FL2VA`. The reference
  // .py under video_vae/ and audio_vae/ is `trust_remote_code` plumbing
  // for diffusers, not architecture we read, and is skipped -- but their
  // config.json / config.yaml / metadata.json ARE the architecture, so
  // those stay. ~144 GB: the 33B DiT and the Qwen3-VL-32B encoder are
  // 66 GB EACH, which makes this the largest catalogued model, ahead of
  // Wan2.2-I2V-A14B's ~126 GB.
  static const std::vector<std::string> kMiniMaxH3FL2VAFiles = {
      "FL2VA/model_index.json",
      "FL2VA/transformer/config.json",
      "FL2VA/transformer/model.safetensors.index.json",
      "FL2VA/transformer/model-00001-of-00013.safetensors",
      "FL2VA/transformer/model-00002-of-00013.safetensors",
      "FL2VA/transformer/model-00003-of-00013.safetensors",
      "FL2VA/transformer/model-00004-of-00013.safetensors",
      "FL2VA/transformer/model-00005-of-00013.safetensors",
      "FL2VA/transformer/model-00006-of-00013.safetensors",
      "FL2VA/transformer/model-00007-of-00013.safetensors",
      "FL2VA/transformer/model-00008-of-00013.safetensors",
      "FL2VA/transformer/model-00009-of-00013.safetensors",
      "FL2VA/transformer/model-00010-of-00013.safetensors",
      "FL2VA/transformer/model-00011-of-00013.safetensors",
      "FL2VA/transformer/model-00012-of-00013.safetensors",
      "FL2VA/transformer/model-00013-of-00013.safetensors",
      "FL2VA/text_encoder/config.json",
      "FL2VA/text_encoder/model.safetensors.index.json",
      "FL2VA/text_encoder/model-00001-of-00014.safetensors",
      "FL2VA/text_encoder/model-00002-of-00014.safetensors",
      "FL2VA/text_encoder/model-00003-of-00014.safetensors",
      "FL2VA/text_encoder/model-00004-of-00014.safetensors",
      "FL2VA/text_encoder/model-00005-of-00014.safetensors",
      "FL2VA/text_encoder/model-00006-of-00014.safetensors",
      "FL2VA/text_encoder/model-00007-of-00014.safetensors",
      "FL2VA/text_encoder/model-00008-of-00014.safetensors",
      "FL2VA/text_encoder/model-00009-of-00014.safetensors",
      "FL2VA/text_encoder/model-00010-of-00014.safetensors",
      "FL2VA/text_encoder/model-00011-of-00014.safetensors",
      "FL2VA/text_encoder/model-00012-of-00014.safetensors",
      "FL2VA/text_encoder/model-00013-of-00014.safetensors",
      "FL2VA/text_encoder/model-00014-of-00014.safetensors",
      "FL2VA/text_encoder/tokenizer.json",
      "FL2VA/text_encoder/tokenizer_config.json",
      "FL2VA/text_encoder/vocab.json",
      "FL2VA/text_encoder/merges.txt",
      "FL2VA/text_encoder/chat_template.json",
      "FL2VA/text_encoder/preprocessor_config.json",
      "FL2VA/text_encoder/video_preprocessor_config.json",
      "FL2VA/video_vae/config.json",
      "FL2VA/video_vae/source/config.json",
      "FL2VA/video_vae/source/model.safetensors",
      "FL2VA/audio_vae/config.json",
      "FL2VA/audio_vae/config.yaml",
      "FL2VA/audio_vae/metadata.json",
      "FL2VA/audio_vae/model.safetensors",
      "FL2VA/processor/tokenizer.json",
      "FL2VA/processor/tokenizer_config.json",
      "FL2VA/processor/vocab.json",
      "FL2VA/processor/merges.txt",
      "FL2VA/processor/chat_template.json",
      "FL2VA/processor/preprocessor_config.json",
      "FL2VA/processor/video_preprocessor_config.json",
      "FL2VA/tokenizer/tokenizer.json",
      "FL2VA/tokenizer/tokenizer_config.json",
      "FL2VA/tokenizer/vocab.json",
      "FL2VA/tokenizer/merges.txt"};

  // The Ref2VA partition is the FL2VA list under the other prefix. The
  // two subtrees are MIRRORS -- same file names, same shard counts (13
  // DiT + 14 encoder), same ~133 GB -- because each is a COMPLETE
  // pipeline for its own task, encoder and both VAEs included.
  //
  // Derived rather than duplicated, so the two cannot drift: a 60-line
  // copy is one shard-count change away from a fetch that reports
  // success and leaves a directory missing a shard.
  //
  // It costs a user who wants BOTH partitions a second copy of the
  // encoder and the VAEs (~72 GB of the 133), which is the publisher's
  // layout and not something the catalogue can net out: unlike the
  // Comfy-Org repack, where both partitions name the SAME encoder file
  // and the fetcher skips what it already holds, these are distinct
  // paths. Pinning only the DiT would halve the download and produce a
  // directory that cannot encode a prompt.
  static const std::vector<std::string> kMiniMaxH3Ref2VAFiles = [] {
    constexpr std::size_t kPfx = sizeof("FL2VA/") - 1;
    std::vector<std::string> v;
    v.reserve(kMiniMaxH3FL2VAFiles.size());
    for (const std::string& f : kMiniMaxH3FL2VAFiles) {
      v.push_back("Ref2VA/" + f.substr(kPfx));
    }
    return v;
  }();

  // The partitions in PIECES, for a consumer that keeps one copy of what
  // the two share. Each partition's text encoder, video VAE and audio VAE
  // are byte-identical to the other's (and the encoder to the root's
  // `text_encoder/`, the "MiniMax-H3-text-encoder" record below), so a
  // box holding both partitions whole holds ~72 GB twice. These records
  // fetch a partition's OWN files -- its DiT, model_index.json, tokenizer
  // and processor (the last two 11 MB each, kept so the partition stays
  // a pipeline root) -- and the two VAEs once, under `FL2VA/`, where a
  // whole FL2VA fetch would put them. Whoever fetches the pieces lays
  // the shared folders into each partition (links or copies): vpipe reads
  // a partition root as it always has.
  static const auto kMiniMaxH3PieceOf =
      [](const std::vector<std::string>& files, bool vae) {
        std::vector<std::string> v;
        for (const std::string& f : files) {
          const std::size_t slash = f.find('/');
          const std::string rest = f.substr(slash + 1);
          const bool is_vae = rest.starts_with("video_vae/") ||
                              rest.starts_with("audio_vae/");
          const bool shared = is_vae || rest.starts_with("text_encoder/");
          if (vae ? is_vae : !shared) { v.push_back(f); }
        }
        return v;
      };
  static const std::vector<std::string> kMiniMaxH3FL2VADiTFiles =
      kMiniMaxH3PieceOf(kMiniMaxH3FL2VAFiles, false);
  static const std::vector<std::string> kMiniMaxH3Ref2VADiTFiles =
      kMiniMaxH3PieceOf(kMiniMaxH3Ref2VAFiles, false);
  static const std::vector<std::string> kMiniMaxH3VAEFiles =
      kMiniMaxH3PieceOf(kMiniMaxH3FL2VAFiles, true);
  // The tokenizer ALONE: FL2VA's `tokenizer/` and `processor/` -- the
  // files a "-DiT" piece carries, without its DiT. They land in
  // `<repo>/FL2VA/`, and that folder IS a partition folder: an
  // application that writes the partition's two small configs there
  // itself (model_index.json with `_minimax_h3.partition`,
  // transformer/config.json -- both public, a few KB) and names the DiT
  // (`dit_dir`), the text encoder and the VAEs (`text_encoder_dir`,
  // `video_vae_dir`, `audio_vae_dir`) as Comfy-Org single files has a
  // runnable FL2VA root without fetching any of MiniMaxAI's weights. A
  // Comfy-Org encoder file carries no tokenizer; the stages read this
  // one, the root's (minimax_h3_parts::root_tokenizer).
  static const std::vector<std::string> kMiniMaxH3TokenizerFiles = [] {
    std::vector<std::string> v;
    for (const std::string& f : kMiniMaxH3FL2VAFiles) {
      if (f.starts_with("FL2VA/tokenizer/") ||
          f.starts_with("FL2VA/processor/")) {
        v.push_back(f);
      }
    }
    return v;
  }();

  // All four Boogu-Image-0.1 repos are byte-identical in layout, so one pinned
  // list serves them. It SKIPS the assets/ showcase images and the two
  // `trust_remote_code` .py shims (compatibility re-exports that only point
  // diffusers at the upstream python package -- vpipe reads the configs
  // directly). The processor/ side carries the fast tokenizer + the chat
  // template the conditioner renders; mllm/ keeps its own tokenizer copy for
  // completeness. ~36 GB (10B DiT + 8B Qwen3-VL, bf16).
  static const std::vector<std::string> kBooguFiles = {
      "model_index.json",
      "transformer/config.json",
      "transformer/diffusion_pytorch_model.safetensors.index.json",
      "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
      "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
      "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
      "mllm/config.json",
      "mllm/generation_config.json",
      "mllm/model.safetensors.index.json",
      "mllm/model-00001-of-00004.safetensors",
      "mllm/model-00002-of-00004.safetensors",
      "mllm/model-00003-of-00004.safetensors",
      "mllm/model-00004-of-00004.safetensors",
      "mllm/preprocessor_config.json",
      "mllm/video_preprocessor_config.json",
      "mllm/tokenizer.json",
      "mllm/tokenizer_config.json",
      "mllm/chat_template.json",
      "vae/config.json",
      "vae/diffusion_pytorch_model.safetensors",
      "processor/tokenizer.json",
      "processor/tokenizer_config.json",
      "processor/preprocessor_config.json",
      "processor/video_preprocessor_config.json",
      "processor/chat_template.jinja",
      "processor/special_tokens_map.json",
      "processor/added_tokens.json",
      "processor/vocab.json",
      "processor/merges.txt",
      "scheduler/scheduler_config.json"};

  static const std::vector<ModelCatalogEntry> kCatalog = {
    // ---- Evaluation datasets (model-eval stage) ----------------------
    // Fetched on demand from the HuggingFace datasets-server /rows API and
    // registered in the models DB; the model-eval stage resolves the key to
    // the local dir and reads the rows-*.json pages. Kept OUT of the binary
    // so the dataset licenses (CC BY-SA) don't touch vpipe's Apache-2.0.
    {.family = "Datasets", .version = "eval", .param_class = "WikiText-2",
     .variant = "raw test (Salesforce/wikitext)",
     .hf_path = "vpipe-eval-datasets/wikitext-2-raw-test",
     .model_type = "eval-wikitext2",
     .name = "wikitext-2-raw-test",
     .dataset_files = {
       {"https://datasets-server.huggingface.co/rows?dataset=Salesforce/"
        "wikitext&config=wikitext-2-raw-v1&split=test&offset=0&length=100",
        "rows-0000.json"},
       {"https://datasets-server.huggingface.co/rows?dataset=Salesforce/"
        "wikitext&config=wikitext-2-raw-v1&split=test&offset=100&length=100",
        "rows-0100.json"},
       {"https://datasets-server.huggingface.co/rows?dataset=Salesforce/"
        "wikitext&config=wikitext-2-raw-v1&split=test&offset=200&length=100",
        "rows-0200.json"},
       {"https://datasets-server.huggingface.co/rows?dataset=Salesforce/"
        "wikitext&config=wikitext-2-raw-v1&split=test&offset=300&length=100",
        "rows-0300.json"}}},
    {.family = "Datasets", .version = "eval", .param_class = "ARC-Challenge",
     .variant = "test (allenai/ai2_arc)",
     .hf_path = "vpipe-eval-datasets/arc-challenge-test",
     .model_type = "eval-arc-challenge",
     .name = "arc-challenge-test",
     .dataset_files = {
       {"https://datasets-server.huggingface.co/rows?dataset=allenai/"
        "ai2_arc&config=ARC-Challenge&split=test&offset=0&length=100",
        "rows-0000.json"},
       {"https://datasets-server.huggingface.co/rows?dataset=allenai/"
        "ai2_arc&config=ARC-Challenge&split=test&offset=100&length=100",
        "rows-0100.json"},
       {"https://datasets-server.huggingface.co/rows?dataset=allenai/"
        "ai2_arc&config=ARC-Challenge&split=test&offset=200&length=100",
        "rows-0200.json"}}},
    // ---- Qwen 3.8 ------------------------------------------------------
    //
    // Qwen3.8-27B is the SAME ARCHITECTURE as Qwen3.6-27B below, retrained:
    // the two config.json files are identical field for field apart from
    // `transformers_version`, and the two checkpoints carry the same 1199
    // tensors under the same names for the same 55.56 GB. So it runs the
    // qwen3.5 family path unchanged -- hence `model_type = "qwen3.5"`, as
    // the 3.6 entries also use. The version here is a DISPLAY label
    // (from_catalog_ takes family/version from the entry, not from the
    // runtime tag), which is what keeps the drill-down honest without a
    // new runtime tag that every consumer would have to learn.
    //
    // ONE THING IS NOT THE SAME, and it is in the chat template rather
    // than the weights: 3.8 adds a `reasoning_effort` control
    // (xhigh | medium | low, DEFAULT xhigh) that prepends an instruction
    // paragraph to the system turn, and flips `preserve_thinking` to
    // default-true. See Qwen3ChatTemplate in chat-template.cc -- the
    // renderer is a hand-written ChatML scaffold, not a Jinja
    // interpreter, so it emits neither. A chat runs correctly; it just
    // runs without the reasoning-effort nudge the published template
    // sends by default.
    {.family = "Qwen", .version = "3.8", .param_class = "27B",
     .variant = "bf16 (Qwen)",
     .hf_path = "Qwen/Qwen3.8-27B",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // The same 27B at MLX 4-bit (uniform group-affine, NOT OptiQ -- there
    // are no optiq/ companions in this repo, so no MTP draft head and no
    // separate vision tower file; the tower is in the three shards).
    {.family = "Qwen", .version = "3.8", .param_class = "27B",
     .variant = "MLX 4-bit (lmstudio-community)",
     .hf_path = "lmstudio-community/Qwen3.8-27B-MLX-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // The same 27B pre-quantized OptiQ, as the 3.6 OptiQ pack below:
    // mixed 4/8-bit per linear over a group-64 affine base, 4 shards
    // (19.4 GB) plus the OptiQ companions in optiq/ -- mtp.safetensors,
    // the MTP draft head text-chat decodes with (its `mtp`, on by
    // default), and optiq_vision.safetensors, the vision tower. A
    // whole-repo fetch (no `files`), so the recursive tree walk brings
    // the subdir along. 20.7 GB in all.
    {.family = "Qwen", .version = "3.8", .param_class = "27B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.8-27B-OptiQ-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // GGUF. The repo ships ~23 quantization points plus two projectors,
    // so the entry pins ONE quant and the projector rather than pulling
    // all of them.
    //
    // The projector is the **F16** twin. It is not interchangeable with
    // the BF16 one at the loader: llama.cpp leaves `v.patch_embd.weight`
    // at F32 in the BF16 mmproj but narrows it to F16 in this one, and
    // the tower's patch-embed reader used to accept only F32 (it now
    // takes F32/F16/BF16 -- see patch_embed_gguf in
    // qwen3/metal-qwen-vision.cc). Either projector converts into the
    // run's own 2-byte compute dtype, so an F16 projector in a bf16 run
    // costs one register conversion at LOAD and then runs at 16-bit
    // width; nothing widens to f32.
    //
    // ONE quantization point: Q8_0, repacked to affine 8-bit group 64,
    // the only affine shape the metal Qwen accepts (see
    // GgufQwen35Converter). There was a Q4_K_M row too, all k-quant
    // (Q4_K 294 / Q5_K 48 / Q6_K 67, passed through raw); unsloth deleted
    // that file on 2026-08-19 (commit e1d8a267) and every fetch of the
    // row failed. Its successor, UD-Q4_K_M, mixes in IQ4_XS, IQ4_NL and
    // IQ3_S, which the loader refuses, so nothing replaced it.
    //
    // MEASURED against the same 27B quantized from the bf16 original to
    // w8g64, layer-0 residual / final-layer residual: Q8_0 4.3e-03 /
    // 3.9e-02 (the old Q4_K_M 1.1e-02 / 5.2e-02 at layer 32). Q8_0 is
    // 29 GB, and its requant to group 64 (Q8_0's own block is 32) puts
    // it ~1.4x above the Q8_0 floor.
    {.family = "Qwen", .version = "3.8", .param_class = "27B",
     .variant = "Q8_0 GGUF +mmproj (unsloth)",
     .hf_path = "unsloth/Qwen3.8-27B-GGUF", .model_type = "qwen3.5",
     .files = {"Qwen3.8-27B-Q8_0.gguf",    // main quant
               "mmproj-F16.gguf"},         // F16 multimodal projector
     .needs_tokenizer_json = false},
    // ---- Inkling 2 Mini (Thinking Machines, Apache-2.0) -------------------
    //
    // A 24-layer MoE (256 experts top-8, a sigmoid router) whose middle 12
    // layers run three passes (48 layer visits a token), with no RoPE --
    // a learned relative bias over the last 1024 positions, sliding and
    // full layers, short convolutions on K / V -- and depth attention over
    // its block states (generative-models/inkling2/). Unsloth's llama.cpp
    // GGUFs, read in their own blocks (the routed experts NVFP4); a
    // variant is its file (`local_subdir`), fetched with the vision
    // mmproj (a 23-layer ViT, a token a 40 x 40 cell) and the DSpark
    // drafter beside it (text-chat's `mtp`: speculative decode, the same
    // greedy tokens).
    {.family = "Inkling", .version = "2", .param_class = "Mini",
     .variant = "GGUF UD-Q4_K_M + mmproj + DSpark (unsloth)",
     .hf_path = "unsloth/Inkling-2-Mini-GGUF", .model_type = "inkling2",
     .files = {"Inkling-2-Mini-UD-Q4_K_M.gguf", "mmproj-F16.gguf",
               "dspark-Inkling-2-Mini-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     // "UD-Q4_K_M" this one exactly: the BF16 projector's entry below
     // names the quant too
     .extra = local_subdir_aliases_extra_("Inkling-2-Mini-UD-Q4_K_M.gguf",
                                          {"ud-q4_k_m"}),
     .name = "unsloth/Inkling-2-Mini-GGUF-UD-Q4_K_M"},
    // The same quant with the BF16 projector twin (its matrices BF16, the
    // patch embedding F32): narrowed to F16 by the tower at load. In the
    // same folder as the F16 one's; with both there the tower reads the
    // first by name (mmproj-BF16).
    {.family = "Inkling", .version = "2", .param_class = "Mini",
     .variant = "GGUF UD-Q4_K_M + mmproj BF16 + DSpark (unsloth)",
     .hf_path = "unsloth/Inkling-2-Mini-GGUF", .model_type = "inkling2",
     .files = {"Inkling-2-Mini-UD-Q4_K_M.gguf", "mmproj-BF16.gguf",
               "dspark-Inkling-2-Mini-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("Inkling-2-Mini-UD-Q4_K_M.gguf"),
     .name = "unsloth/Inkling-2-Mini-GGUF-UD-Q4_K_M-mmproj-BF16"},
    {.family = "Inkling", .version = "2", .param_class = "Mini",
     .variant = "GGUF UD-IQ4_XS + mmproj + DSpark (unsloth)",
     .hf_path = "unsloth/Inkling-2-Mini-GGUF", .model_type = "inkling2",
     .files = {"Inkling-2-Mini-UD-IQ4_XS.gguf", "mmproj-F16.gguf",
               "dspark-Inkling-2-Mini-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("Inkling-2-Mini-UD-IQ4_XS.gguf"),
     .name = "unsloth/Inkling-2-Mini-GGUF-UD-IQ4_XS"},
    // ---- Muse Glimmer 1.5 30B (Meta Superintelligence Labs, Apache-2.0) --
    //
    // A 52-layer dense decoder (hidden 6656; three sliding-window layers
    // of 2048 to one global layer without RoPE; sandwich norms, a sigmoid
    // gate on the attention output, a softcapped head) and a 50-layer ViT
    // (windows of 32 x 32 patches, every fourth layer global; a token a 28
    // x 28 cell) (generative-models/muse-glimmer/). llama.cpp's GGUFs, read
    // in their own blocks; a variant is its file (`local_subdir`), fetched
    // with the vision mmproj and the DFlash 2 drafter beside it (text-
    // chat's `mtp`: speculative decode, the same tokens). AtomicChat's are
    // an uncensored fine-tune of the same release (same tower, same
    // drafter).
    {.family = "Muse Glimmer", .version = "1.5", .param_class = "30B",
     .variant = "GGUF UD-Q4_K_XL + mmproj + DFlash 2 (unsloth) (15.7 GB + 3.9 GB tower + 3.0 GB drafter)",
     .hf_path = "unsloth/Muse-Glimmer-1.5-30B-GGUF", .model_type = "muse-glimmer",
     .files = {"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",
               "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", {"ud-q4_k_xl"}),
     .name = "unsloth/Muse-Glimmer-1.5-30B-GGUF-UD-Q4_K_XL"},
    {.family = "Muse Glimmer", .version = "1.5", .param_class = "30B",
     .variant = "GGUF UD-IQ4_XS + mmproj + DFlash 2 (unsloth) (15.7 GB + 3.9 GB tower + 3.0 GB drafter)",
     .hf_path = "unsloth/Muse-Glimmer-1.5-30B-GGUF", .model_type = "muse-glimmer",
     .files = {"Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf", "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",
               "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf", {"ud-iq4_xs"}),
     .name = "unsloth/Muse-Glimmer-1.5-30B-GGUF-UD-IQ4_XS"},
    {.family = "Muse Glimmer", .version = "1.5", .param_class = "30B",
     .variant = "GGUF Q8_0 + mmproj + DFlash 2 (unsloth) (29.6 GB + 3.9 GB tower + 3.0 GB drafter)",
     .hf_path = "unsloth/Muse-Glimmer-1.5-30B-GGUF", .model_type = "muse-glimmer",
     .files = {"Muse-Glimmer-1.5-30B-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",
               "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("Muse-Glimmer-1.5-30B-Q8_0.gguf", {"q8_0"}),
     .name = "unsloth/Muse-Glimmer-1.5-30B-GGUF-Q8_0"},
    {.family = "Muse Glimmer", .version = "1.5", .param_class = "30B",
     .variant = "GGUF Q4_K_M uncensored + mmproj + DFlash 2 (AtomicChat) (16.9 GB + 3.9 GB tower + 3.0 GB drafter)",
     .hf_path = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", .model_type = "muse-glimmer",
     .files = {"Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf",
               "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", {"q4_k_m"}),
     .name = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF-Q4_K_M"},
    {.family = "Muse Glimmer", .version = "1.5", .param_class = "30B",
     .variant = "GGUF IQ4_XS uncensored + mmproj + DFlash 2 (AtomicChat) (15.2 GB + 3.9 GB tower + 3.0 GB drafter)",
     .hf_path = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", .model_type = "muse-glimmer",
     .files = {"Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf",
               "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf", {"iq4_xs"}),
     .name = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF-IQ4_XS"},
    {.family = "Muse Glimmer", .version = "1.5", .param_class = "30B",
     .variant = "GGUF Q8_0 uncensored + mmproj + DFlash 2 (AtomicChat) (29.6 GB + 3.9 GB tower + 3.0 GB drafter)",
     .hf_path = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", .model_type = "muse-glimmer",
     .files = {"Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf",
               "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf", {"q8_0"}),
     .name = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF-Q8_0"},
    // Their DFlash 2 drafters alone (each also fetched with its model):
    // unsloth's, the release's, and AtomicChat's for its fine-tune -- not
    // the same file (another hash); either drafts for either model.
    // A host's model_variant matched by SUBSTRING ("8_0", "Q8_0 +") may
    // now hit a drafter beside the Q8_0 quant; the exact aliases ("q8_0",
    // "dflash-q8_0") each name one record. model-fetch counts a quant's
    // own drafter, fetched with it, as no missing companion.
    {.family = "DFlash", .version = "2", .param_class = "30B",
     .variant = "GGUF DFlash 2 drafter Q8_0 for Muse Glimmer 1.5 30B (2.96 GB, "
                "unsloth)",
     .hf_path = "unsloth/Muse-Glimmer-1.5-30B-GGUF", .model_type = "dflash2",
     .parent_model_type = "muse-glimmer", .parent_param_class = "30B",
     .files = {"dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", {"dflash-q8_0"}),
     .name = "unsloth/Muse-Glimmer-1.5-30B-GGUF-DFlash2-Q8_0"},
    {.family = "DFlash", .version = "2", .param_class = "30B",
     .variant = "GGUF DFlash 2 drafter Q8_0 for Muse Glimmer 1.5 30B "
                "Uncensored (2.96 GB, AtomicChat)",
     .hf_path = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
     .model_type = "dflash2",
     .parent_model_type = "muse-glimmer", .parent_param_class = "30B",
     .files = {"dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", {"dflash-q8_0"}),
     .name = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF-DFlash2-Q8_0"},
    // ---- LFM3-VL (Liquid AI, LFM Open License v1.0) ---------------------
    //
    // A 1.73B LFM3 language model -- 13 gated short convolutions, 5
    // sliding-window and 6 global attention layers -- under a 164M vision
    // tower of gated 3x3 convolutions and bidirectional attention, a token
    // a 32 x 32 pixel block (generative-models/lfm3/). BF16, run at F16.
    // The repo's Python (trust_remote_code) is not fetched: nothing here
    // runs it. 3.8 GB.
    {.family = "LFM", .version = "3-VL", .param_class = "2B",
     .variant = "BF16 (Liquid AI)",
     .hf_path = "LiquidAI/LFM3-VL-2B", .model_type = "lfm3-vl",
     .files = {"config.json", "generation_config.json",
               "chat_template.jinja", "processor_config.json",
               "tokenizer.json", "tokenizer_config.json",
               "model.safetensors", "LICENSE"},
     .needs_tokenizer_json = true},
    // ---- Ternary-Bonsai (Prism ML, Apache-2.0) --------------------------
    //
    // Ternary trainings of the Qwen hybrids: every language projection,
    // the table and the head {-1, 0, +1} x an F16 scale per 128, run on
    // the 2-bit group-128 affine kernels (a trit is code q - 1: scale s,
    // bias -s). Bonsai 1 (Qwen3.6-27B) is an MLX pack, its tower dense in
    // the file. Bonsai 2 (Qwen3.8-27B) is a GGUF in two packings of the
    // SAME values (every tensor dequantizes identically): PTQ1_0, dense
    // trits (5.9 GB), and PQ2_0, a trit a 2-bit slot (7.2 GB) -- both held
    // at 2.25 bits a weight once loaded, so PTQ1_0 is the smaller fetch
    // for the same model. Its projections were trained on a Hadamard-
    // ROTATED input (the file's prism.hadamard metadata; GgufQwen35
    // Converter checks it, MetalQwenModel rotates). The tower is the
    // mmproj beside it, BF16 pinned (Q8_0 also reads). Run at f16: the
    // scales are F16 (docs/BONSAI.md).
    {.family = "Ternary-Bonsai", .version = "1", .param_class = "27B",
     .variant = "MLX 2-bit ternary (prism-ml)",
     .hf_path = "prism-ml/Ternary-Bonsai-27B-mlx-2bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Ternary-Bonsai", .version = "2", .param_class = "27B",
     .variant = "PTQ1_0 GGUF +mmproj (prism-ml)",
     .hf_path = "prism-ml/Ternary-Bonsai-2-27B-gguf", .model_type = "qwen3.5",
     .files = {"Ternary-Bonsai-2-27B-PTQ1_0.gguf",
               "Ternary-Bonsai-2-27B-mmproj-BF16.gguf"},
     .needs_tokenizer_json = false},
    {.family = "Ternary-Bonsai", .version = "2", .param_class = "27B",
     .variant = "PQ2_0 GGUF +mmproj (prism-ml)",
     .hf_path = "prism-ml/Ternary-Bonsai-2-27B-gguf", .model_type = "qwen3.5",
     .files = {"Ternary-Bonsai-2-27B-PQ2_0.gguf",
               "Ternary-Bonsai-2-27B-mmproj-BF16.gguf"},
     .needs_tokenizer_json = false},
    // mlx-community's plain 4-bit conversion: uniform group-affine like the
    // lmstudio one above (no MTP head; the tower in the shards). It is the
    // target the DFlash 2 drafter below was published against.
    {.family = "Qwen", .version = "3.8", .param_class = "27B",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.8-27B-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // ---- DFlash block drafters (speculative decoding) -------------------
    //
    // Not models of their own: a drafter has no embedding and no head; it
    // borrows both from its target and conditions on the target's hidden
    // states (shared/dflash-drafter.h). text-chat's `draft_model` names
    // one. Each is trained for ONE target -- the parent row below -- and
    // attaching it elsewhere is refused at load (layer count, width,
    // vocabulary are checked).
    //
    // DFlash 2 (Inco AI): five layers, a 2B-parameter bf16 checkpoint
    // (3.8 GB; held at w8 or w4 in memory by default), drafting 7 tokens a
    // block along one candidate path. z-lab/Qwen3.8-27B-DFlash2 is the same
    // checkpoint mirrored.
    {.family = "DFlash", .version = "2", .param_class = "27B",
     .variant = "drafter for Qwen3.8-27B (incoai)",
     .hf_path = "incoai/Qwen3.8-27B-DFlash2", .model_type = "dflash2",
     .parent_model_type = "qwen3.5", .parent_param_class = "27B",
     .needs_tokenizer_json = false},
    // DFlash 2 for Qwen3.8-Flash-Next (Inco AI): the same five-layer shape
    // at the target's width (2560), every layer a 2048-token window,
    // block 8 -- 1.2 GB bf16. It conditions on the target's layers 5 / 15
    // / 25 / 35 / 45, each averaged over the four hyper-connection streams.
    {.family = "DFlash", .version = "2", .param_class = "Flash-Next",
     .variant = "drafter for Qwen3.8-Flash-Next (incoai)",
     .hf_path = "incoai/Qwen3.8-Flash-Next-DFlash2", .model_type = "dflash2",
     .parent_model_type = "qwen3.8-flash", .parent_param_class = "Flash-Next",
     .needs_tokenizer_json = false},
    // DFlash 2 for Qwen4-35B-A3B (RadixArk, trained with SpecForge): five
    // CAUSAL layers at the target's width (2048; GQA 16 / 2), every layer
    // a 2048-token window, block 8 -- 0.79 GB bf16 (held at w8 by default).
    // Its taps are the target's layers 19 / 23 / 27 / 31 / 35, each as the
    // next layer's attention reads it (the four hyper-connection streams
    // mixed for that read): measured, not published -- the mean of the
    // streams kept 2.23 drafts a round where this kept 3.12.
    {.family = "DFlash", .version = "2", .param_class = "35B-A3B",
     .variant = "drafter for Qwen4-35B-A3B (RadixArk)",
     .hf_path = "RadixArk/Qwen4-35B-A3B-Dflash2", .model_type = "dflash2",
     .parent_model_type = "qwen4", .parent_param_class = "35B-A3B",
     .needs_tokenizer_json = false},
    // DFlash (z-lab): six layers, block 16, for Qwen3.5-4B.
    {.family = "DFlash", .version = "1", .param_class = "4B",
     .variant = "drafter for Qwen3.5-4B (z-lab)",
     .hf_path = "z-lab/Qwen3.5-4B-DFlash", .model_type = "dflash",
     .parent_model_type = "qwen3.5", .parent_param_class = "4B",
     .needs_tokenizer_json = false},
    // Qwen3.6-27B: a Qwen3.5-family hybrid VLM (model_type "qwen3_5",
    // full-attn + gated-DeltaNet, 64 layers, hidden 5120). bf16 source
    // (15 safetensors shards, ~54 GB) -- whole-repo fetch; quantize with
    // the model-quantize stage (AWQ supported: the GDN in-proj group folds
    // into input_layernorm).
    {.family = "Qwen", .version = "3.6", .param_class = "27B",
     .variant = "bf16 (Qwen)",
     .hf_path = "Qwen/Qwen3.6-27B",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // The same 27B, pre-quantized OptiQ: mixed 4/8-bit per LINEAR over a
    // group-64 affine base (the per-tensor mixed path -- q/k/v/o, the GDN
    // in_proj group and the MLP each carry their own width; embed_tokens
    // and lm_head are w8). Whole-repo fetch: 4 shards plus the OptiQ
    // companions in optiq/ -- mtp.safetensors (the MTP draft head, read
    // when VPIPE_QWEN_CTX_MTP is set) and optiq_vision.safetensors (the
    // vision tower). The tree listing is recursive, so the subdir comes
    // along.
    {.family = "Qwen", .version = "3.6", .param_class = "27B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.6-27B-OptiQ-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // Qwen4-35B-A3B (Qwen, Apache-2.0; model_type qwen4_moe): Flash-Next's
    // architecture at 2048 wide -- 40 layers (30 gated-DeltaNet, 10 gated
    // full attention with the QSA indexer), every sublayer under 4-stream
    // hyper-connections, 256 routed experts top-8 + a shared one, a hashed
    // 2/3-gram embedding on layer 2 (20B parameters, 41 GB, read by row),
    // a one-layer MTP head with experts of its own, and Qwen3.5-VL's tower.
    // The release as published, bf16 throughout (114 GB): its experts
    // (64 GB) read as stored -- resident, or through the expert cache on a
    // box that cannot hold them -- and the n-gram table from disk. Its HF
    // tokenizer is in tokenizer-compat/; the chat format is the release's
    // own encoder's (Qwen4ChatTemplate). Whole-repo fetch.
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "bf16, MTP (Qwen)",
     .hf_path = "Qwen/Qwen4-35B-A3B",
     .model_type = "qwen4", .needs_tokenizer_json = false},
    // mlx-community's 4-bit pack of the same release (mlx-vlm; affine 4-bit
    // group 64 throughout, routers bf16, 32.2 GB, no MTP head): its q|k|v,
    // o, indexer, GDN in / out projections and head are kept as stored
    // (4-bit codes; the rest re-encoded to w8), its zero-centred norms are
    // stored as 1 + w (told by their weights), its hyper-connections' down
    // and inject one matrix, its n-gram hash tables built from the config
    // and its table split a shard a hashed head. Whole-repo fetch.
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen4-35B-A3B-4bit",
     .model_type = "qwen4", .needs_tokenizer_json = false},
    // unsloth's llama.cpp GGUFs of the same release (Apache-2.0):
    // architecture qwen4exp, Flash-Next's, read by GgufQwen4ExpConverter --
    // q | k | v | z, beta | alpha and each hyper-connection's down | inject
    // fused, the MTP head block 40's nextn tensors. A quantization is a
    // folder of two files, the model and then the n-gram table (IQ4_NL for
    // the two Q4s, Q5_1 for Q5_K_M, Q8_0 for Q6_K and Q8_0: the folders
    // sharing one are byte-identical there), the projector (mmproj, 0.9 GB:
    // the vision tower) at the repo's root, read from the folder above. The
    // record is the first file (`local_subdir`). Not the repo's other
    // quantizations or its separate engram tables. Every quant carries its
    // MTP head -- Qwen's updated one (2026-12-07: trained to draft
    // several tokens) since unsloth grafted it in on that day; a download
    // from before carries the earlier head, the same tensors.
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF UD-Q4_K_M, MTP (35.2 GB + 0.9 GB projector, unsloth)",
     .hf_path = "unsloth/Qwen4-35B-A3B-GGUF",
     .model_type = "qwen4",
     .files = {"UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
               "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
               "mmproj-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
         {"ud-q4_k_m"}),
     .name = "unsloth/Qwen4-35B-A3B-GGUF-UD-Q4_K_M"},
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF UD-Q4_K_S, MTP (34.2 GB + 0.9 GB projector, unsloth)",
     .hf_path = "unsloth/Qwen4-35B-A3B-GGUF",
     .model_type = "qwen4",
     .files = {"UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
               "UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf",
               "mmproj-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
         {"ud-q4_k_s"}),
     .name = "unsloth/Qwen4-35B-A3B-GGUF-UD-Q4_K_S"},
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF UD-Q5_K_M, MTP (42.4 GB + 0.9 GB projector, unsloth)",
     .hf_path = "unsloth/Qwen4-35B-A3B-GGUF",
     .model_type = "qwen4",
     .files = {"UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
               "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf",
               "mmproj-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
         {"ud-q5_k_m"}),
     .name = "unsloth/Qwen4-35B-A3B-GGUF-UD-Q5_K_M"},
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF UD-Q6_K, MTP (51.0 GB + 0.9 GB projector, unsloth)",
     .hf_path = "unsloth/Qwen4-35B-A3B-GGUF",
     .model_type = "qwen4",
     .files = {"UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
               "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf",
               "mmproj-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf", {"ud-q6_k"}),
     .name = "unsloth/Qwen4-35B-A3B-GGUF-UD-Q6_K"},
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF Q8_0, MTP (60.0 GB + 0.9 GB projector, unsloth)",
     .hf_path = "unsloth/Qwen4-35B-A3B-GGUF",
     .model_type = "qwen4",
     .files = {"Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
               "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
               "mmproj-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", {"q8_0"}),
     .name = "unsloth/Qwen4-35B-A3B-GGUF-Q8_0"},
    // The MTP head alone (MTP/mtp-*.gguf): Qwen's updated head (blocks
    // 40's nextn tensors) beside a token table and head of its own -- a
    // qwen4exp GGUF of one block -- a supplement (type "mtp"), never a
    // model to load -- read as text-chat's `mtp_model`: laid
    // over the head a model GGUF carries (gguf_qwen4exp_take_head), the
    // same tensors in their place. The Q8_0 is the format AtomicChat's
    // GGUFs hold their (earlier) head in. 2.0 GB, of which 1.1 the table
    // and head the model has already (never read).
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF MTP head Q8_0, the updated head (2.0 GB, unsloth)",
     .hf_path = "unsloth/Qwen4-35B-A3B-GGUF",
     .model_type = "mtp",
     .parent_model_type = "qwen4", .parent_param_class = "35B-A3B",
     .files = {"MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", {"mtp-q8_0"}),
     .name = "unsloth/Qwen4-35B-A3B-GGUF-MTP-Q8_0"},
    // RadixArk's DFlash 2 drafter as llama.cpp's GGUF (MTP/dflash-*.gguf,
    // revision 162f0a55 of RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0):
    // its config the metadata, its tensors decoded under the release's
    // names (gguf-dflash.h). Q8_0, 0.43 GB.
    {.family = "DFlash", .version = "2", .param_class = "35B-A3B",
     .variant = "GGUF DFlash 2 drafter Q8_0 for Qwen4-35B-A3B (0.43 GB, "
                "unsloth)",
     .hf_path = "unsloth/Qwen4-35B-A3B-GGUF", .model_type = "dflash2",
     .parent_model_type = "qwen4", .parent_param_class = "35B-A3B",
     .files = {"MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", {"dflash-q8_0"}),
     .name = "unsloth/Qwen4-35B-A3B-GGUF-DFlash2-Q8_0"},
    // AtomicChat's uncensored GGUFs of the same release (Apache-2.0): its
    // weights edited (an abliteration direction merged at 1.8 into the
    // bf16 with their "v6" shared-expert update, then quantized; imatrix
    // "AD" quants), the same llama.cpp layout as unsloth's -- block 40 the
    // MTP head, the release's EARLIER one (byte for byte unsloth's before
    // 2026-12-07: the updated head is unsloth's MTP Q8_0 above, in the same
    // format) -- in one folder at the repo's root: each quantization two
    // splits, the n-gram table alone in the second (since 2026-12-08), the
    // base release's BF16 projector (the vision tower) beside them. The
    // record is the first file (`local_subdir`). Not the repo's other
    // quantizations, its F16 projector, its LoRAs (for the bf16 release,
    // and a repair adapter), its safetensors or its recompute folder.
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF AD-Q4_K_M uncensored, MTP (38.6 GB + 0.9 GB "
                "projector, AtomicChat)",
     .hf_path = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
     .model_type = "qwen4",
     .files = {"Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf",
               "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf",
               "mmproj-Qwen4-35B-A3B-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf",
         {"ad-q4_k_m"}),
     .name = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF-AD-Q4_K_M"},
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF AD-Q5_K_M uncensored, MTP (43.7 GB + 0.9 GB "
                "projector, AtomicChat)",
     .hf_path = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
     .model_type = "qwen4",
     .files = {"Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf",
               "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00002-of-00002.gguf",
               "mmproj-Qwen4-35B-A3B-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf",
         {"ad-q5_k_m"}),
     .name = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF-AD-Q5_K_M"},
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF AD-Q6_K uncensored, MTP (54.1 GB + 0.9 GB "
                "projector, AtomicChat)",
     .hf_path = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
     .model_type = "qwen4",
     .files = {"Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf",
               "Qwen4-35B-A3B-Uncensored-AD-Q6_K-00002-of-00002.gguf",
               "mmproj-Qwen4-35B-A3B-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf",
         {"ad-q6_k"}),
     .name = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF-AD-Q6_K"},
    {.family = "Qwen", .version = "4", .param_class = "35B-A3B",
     .variant = "GGUF Q8_0 uncensored, MTP (60.0 GB + 0.9 GB projector, "
                "AtomicChat)",
     .hf_path = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
     .model_type = "qwen4",
     .files = {"Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
               "Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf",
               "mmproj-Qwen4-35B-A3B-BF16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_(
         "Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf", {"q8_0"}),
     .name = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF-Q8_0"},
    // Qwen3.8-Flash-Next (model_type qwen4_exp, ~180B stored, ~6B active):
    // the Qwen3.5-MoE backbone (36 gated-DeltaNet + 12 gated full-
    // attention layers, 512 routed experts top-10) under HYPER-CONNECTIONS
    // (4 residual streams), with a hashed 2/3-gram embedding (a 51B-
    // parameter table, read by row) on one layer and a token indexer on
    // the full layers (metal-qwen-hc.cc). The MLX oQ5e pack: experts w5,
    // the rest 5/6/8-bit (re-encoded to w8 at load), 128.5 GB. On a box
    // smaller than that the routed experts run from a cache and the n-gram
    // table from disk. Abliterated; Qwen Community License 1.0.
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "MLX oQ5e uncensored, MTP (mlx-community)",
     .hf_path = "mlx-community/Qwen3.8-Flash-Next-Uncensored-oQ5e-mtp",
     .model_type = "qwen3.8-flash", .needs_tokenizer_json = false},
    // The same model in mlx-community's other packs. The loader reads any
    // MLX affine layout of it: projections re-encoded to w8 at group 64, or
    // 32 where a pack uses 32 (the plain 4-bit packs, ~1.8x their bytes on
    // disk once held, which the plan books); routers dense or quantized;
    // experts 4 / 5 / 6 / 8-bit at group 32 or 64; modules a pack left
    // unquantized run dense. Not the 2- / 3-bit-expert packs (OptiQ-2bit,
    // third parties' 3-bit), which the load refuses by name. 4-bit, group
    // 32, its MTP head grafted in bf16 (113 GB):
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "MLX 4-bit, MTP (mlx-community)",
     .hf_path = "mlx-community/Qwen3.8-Flash-Next-4bit-mtp",
     .model_type = "qwen3.8-flash", .needs_tokenizer_json = false},
    // ...without the MTP head (111.5 GB):
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.8-Flash-Next-4bit",
     .model_type = "qwen3.8-flash", .needs_tokenizer_json = false},
    // oQ at 6 bits: experts w6 g64, the rest 6 / 8-bit (150.5 GB):
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "MLX oQ6e, MTP (mlx-community)",
     .hf_path = "mlx-community/Qwen3.8-Flash-Next-oQ6e-mtp",
     .model_type = "qwen3.8-flash", .needs_tokenizer_json = false},
    // oQ at 8 bits: experts w8 g64 (194.9 GB):
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "MLX oQ8e, MTP (mlx-community)",
     .hf_path = "mlx-community/Qwen3.8-Flash-Next-oQ8e-mtp",
     .model_type = "qwen3.8-flash", .needs_tokenizer_json = false},
    // orcarouter's llama.cpp GGUFs of the same abliterated release (a gated
    // repo: model-fetch needs an HF token for it; Apache-2.0 per its card).
    // A variant is its split files, the record the first of them
    // (`local_subdir`). Read by GgufQwen4ExpConverter: the projections
    // held as w8 at group 32 (exact for every block format but Q6_K /
    // IQ2_S), the routed experts through the cache at the affine width
    // their format takes exactly (Q4_K / IQ3_S 4, Q5_K 5, IQ3_XXS 6,
    // IQ4_* / Q3_K 8; down per its own), the n-gram table by row from the
    // file. Each lists the repo's mmproj too (0.9 GB, its vision tower),
    // as Inkling 2's do: one fetch gives a model that sees, the loader
    // reading it from beside whichever quantization is there; removing
    // one keeps it while another pins it (model-remove's shared folder).
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF IQ3_XXS uncensored (85.2 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-00001-of-00002.gguf",
               "Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-00002-of-00002.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-00001-of-00002.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF IQ3_M uncensored (89.5 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-IQ3_M-00001-of-00002.gguf",
               "Qwen3.8-Flash-Next-Uncensored-IQ3_M-00002-of-00002.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-IQ3_M-00001-of-00002.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF IQ4_XS uncensored (97.5 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00002-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00003-of-00003.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF Q3_K_S uncensored (88.8 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-Q3_K_S-00001-of-00002.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q3_K_S-00002-of-00002.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-Q3_K_S-00001-of-00002.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF Q3_K_M uncensored (94.1 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-Q3_K_M-00001-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q3_K_M-00002-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q3_K_M-00003-of-00003.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-Q3_K_M-00001-of-00003.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF Q3_K_L uncensored (96.7 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-Q3_K_L-00001-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q3_K_L-00002-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q3_K_L-00003-of-00003.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-Q3_K_L-00001-of-00003.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF Q4_K_S uncensored (111.8 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-Q4_K_S-00001-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q4_K_S-00002-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q4_K_S-00003-of-00003.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-Q4_K_S-00001-of-00003.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF Q4_K_M uncensored (119.2 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00002-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00003-of-00003.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF Q5_K_S uncensored (127.7 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-Q5_K_S-00001-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q5_K_S-00002-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q5_K_S-00003-of-00003.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-Q5_K_S-00001-of-00003.gguf")},
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF Q5_K_M uncensored (134.1 GB + 0.9 GB projector, "
                "orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash",
     .files = {"Qwen3.8-Flash-Next-Uncensored-Q5_K_M-00001-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q5_K_M-00002-of-00003.gguf",
               "Qwen3.8-Flash-Next-Uncensored-Q5_K_M-00003-of-00003.gguf",
               "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "Qwen3.8-Flash-Next-Uncensored-Q5_K_M-00001-of-00003.gguf")},
    // The VISION PROJECTOR alone (llama.cpp's mmproj, projector
    // `qwen3vl_merger`: the release's ViT and merger at F16, 0.9 GB), for
    // a quantization fetched before its record listed it: into the same
    // repo directory, where the GGUF loader reads a sibling mmproj*.gguf
    // as the model's Qwen-VL tower (ModelLoader). Not a model of its own;
    // gated as the repo is. Registered under a NAME of its own: under the
    // repo's key -- the quantizations' -- it took over the record of the
    // very quantization it was fetched for (its local_path the mmproj).
    {.family = "Qwen", .version = "3.8", .param_class = "Flash-Next",
     .variant = "GGUF mmproj F16 (0.9 GB, orcarouter)",
     .hf_path = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
     .model_type = "qwen3.8-flash-mmproj",
     .parent_model_type = "qwen3.8-flash",
     .files = {"mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"),
     .name = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF-mmproj"},
    // DeepSeek-V4.1-Flash (model_type deepseek_v41; 552B backbone, 8B / 16B
    // active in prefill / decode): hyper-connections, compressed sparse
    // attention with a two-level indexer, engram n-gram tables (read by
    // row), 384 FP4 experts a layer (289 GB, run from a cache on any box
    // smaller than the model), the FP8 projections held as stored. MIT.
    // The 1214 update: new weights, the same model -- DeepSeek's config,
    // inference code and tokenizer are 1017's byte for byte, and oMLX's
    // packs of it quantize the same modules at the same widths as their
    // 1017 twins (below), so they load and run as those do. Sizes as the
    // 1017 packs'. (Its encoding.py now tokenizes user text and tool
    // results as plain text -- vpipe's template always did.)
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1214, MLX oQ4e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1214, MLX oQ2e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1214-oQ2e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1214, MLX oQ2.5e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1214, MLX oQ3e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1214-oQ3e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1214, MLX oQ4e, FP8 n-gram, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1214, FP8 / FP4 (deepseek-ai)",
     .hf_path = "deepseek-ai/DeepSeek-V4.1-Flash-1214",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    // oMLX's oQ4e pack of the 1017 update (432 GB): that release's
    // FP4 experts and FP8 projections (MXFP4 / MXFP8, the same codes), the
    // n-gram tables affine at 4 bits (123 GB against 203).
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ4e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    // oQ below 4 bits: the backbone's experts requantized to MLX's affine
    // codes in groups of 64 -- 2 bits (oQ2e: 170 GB of experts, every one
    // resident on a 256 GB box), 2 and 3 by layer (oQ2.5e: 199 GB), 3
    // (oQ3e: 238 GB) -- and its FP8 projections to affine 4-8 bits; the
    // DSpark head as oQ4e's. 313 / 343 / 380 GB.
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ2e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ2.5e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ3e, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ3e-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    // Each pack's -ngram twin: the n-gram tables in the release's FP8 (203
    // GB against 123; read by row, never resident): 393 / 423 / 460 / 512
    // GB.
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ2e, FP8 n-gram, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-ngram-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ2.5e, FP8 n-gram, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ2.5e-ngram-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ3e, FP8 n-gram, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ3e-ngram-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, MLX oQ4e, FP8 n-gram, MTP (mlx-community)",
     .hf_path = "mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    // The releases as DeepSeek published them (FP8 n-gram tables): 510 GB
    // each. 1017 is a minor update of the weights alone -- its code,
    // config and tokenizer are the first release's, byte for byte.
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017, FP8 / FP4 (deepseek-ai)",
     .hf_path = "deepseek-ai/DeepSeek-V4.1-Flash-1017",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "FP8 / FP4 (deepseek-ai)",
     .hf_path = "deepseek-ai/DeepSeek-V4.1-Flash",
     .model_type = "deepseek-v4.1", .needs_tokenizer_json = false},
    // AtomicChat's GGUFs of 1017 (MIT): ISTA-DASLab's GSQ-RCO quantizations
    // with the refusal direction projected out of three dense writers. A
    // variant is its four split files, the record the first of them.
    // Read by GgufDeepseek41Converter: the projections as affine 8 / 5-bit
    // codes at group 32 (Q8_0 / Q5_K, exact), the routed experts through
    // the cache as affine codes -- IQ2_XXS and IQ3_XXS exactly, IQ1_M /
    // IQ2_XS / IQ2_S (a scale a 16 values) rounded to 8 bits. The n-gram
    // TABLE is not in them: ISTA-DASLab's file of its own, the record
    // after these, found beside the shards or in its own repo's directory.
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017 GGUF IQ2_XXS uncensored (138 GB + n-gram table, "
                "AtomicChat)",
     .hf_path = "AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF",
     .model_type = "deepseek-v4.1",
     .files = {"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf",
               "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00004.gguf",
               "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00004.gguf",
               "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00004.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf")},
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017 GGUF IQ2_XS uncensored (155 GB + n-gram table, "
                "AtomicChat)",
     .hf_path = "AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF",
     .model_type = "deepseek-v4.1",
     .files = {"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf",
               "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf",
               "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf",
               "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf")},
    // The GSQ-RCO builds' shared n-gram table (IQ4_NL, both engram layers'
    // rows end to end), 110.6 GB, which every GGUF above reads a row at a
    // time. Not a model of its own.
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017 GGUF n-gram table IQ4_NL (110.6 GB, ISTA-DASLab)",
     .hf_path = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF",
     .model_type = "deepseek-v4.1-engram",
     .parent_model_type = "deepseek-v4.1",
     .files = {"DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"},
     .needs_tokenizer_json = false},
    // The release's VISION TOWER for the GGUFs above, which leave it out:
    // its ViT and aligner (shard 1, 970 MB), the three image markers --
    // beside the token embedding -- (shard 2, 1.3 GB) and its config.json,
    // the release's own files alone, 2.3 GB of 510. Found beside the
    // shards (a vision/ folder) or in this repo's directory, as the n-gram
    // table is (DeepseekV41Config::vision_dir). Not a model of its own.
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017 vision tower for a GGUF (2.3 GB, deepseek-ai)",
     .hf_path = "deepseek-ai/DeepSeek-V4.1-Flash-1017",
     .model_type = "deepseek-v4.1-vision",
     .parent_model_type = "deepseek-v4.1",
     .files = {"config.json", "model-00001-of-00048.safetensors",
               "model-00002-of-00048.safetensors"},
     .needs_tokenizer_json = false,
     .name = "deepseek-ai/DeepSeek-V4.1-Flash-1017-vision"},
    // The release's DSPARK HEAD for the GGUFs above, which leave it out:
    // every mtp.* tensor -- shards 44-46, nothing else in them, 7.9 GB of
    // 510 -- and its config.json. Into the release's folder beside the
    // tower (DeepseekV41Config::dspark_dir finds it there, as a `dspark/`
    // beside the shards), named apart from the tower's record. A chat
    // asking for `mtp` then drafts with it where it pays (dspark_pays).
    {.family = "DeepSeek", .version = "4.1", .param_class = "Flash",
     .variant = "1017 DSpark head for a GGUF (7.9 GB, deepseek-ai)",
     .hf_path = "deepseek-ai/DeepSeek-V4.1-Flash-1017",
     .model_type = "deepseek-v4.1-dspark",
     .parent_model_type = "deepseek-v4.1",
     .files = {"config.json", "model-00044-of-00048.safetensors",
               "model-00045-of-00048.safetensors",
               "model-00046-of-00048.safetensors"},
     .needs_tokenizer_json = false,
     .name = "deepseek-ai/DeepSeek-V4.1-Flash-1017-dspark"},
    // Qwen3.6-35B-A3B: a Qwen3.5-family MoE (SparseMoeBlock: routed experts +
    // shared expert, model_type "qwen3_5"). bf16 source (~70 GB) -- whole-repo
    // fetch; quantize with model-quantize (4-bit AWQ + on-device auto-calib;
    // the dense bf16 path covers the MoE experts so calibration can run).
    {.family = "Qwen", .version = "3.6", .param_class = "35B-A3B",
     .variant = "bf16 (Qwen)",
     .hf_path = "Qwen/Qwen3.6-35B-A3B",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // The same 35B-A3B, pre-quantized OptiQ mixed 4/8-bit (256 routed
    // experts + shared expert; router / shared expert / embed / lm_head w8).
    // Whole-repo fetch (5 shards + the optiq/ companions). Verified
    // end-to-end. This is the mixed-precision MoE case: the routed experts
    // disagree across gate/up/down inside layers 1, 3 and 39, and the shared
    // expert sits at w8 on all 40 layers over a w4-global model, so every
    // expert dispatch takes its width per TENSOR. Layers whose gate and up
    // disagree cannot share the interleaved slab and run the mixed-width
    // fused SwiGLU (affine_gather_qmv_swiglu_w4w8g64 / _w8w4g64), which
    // reads each side at its native width.
    {.family = "Qwen", .version = "3.6", .param_class = "35B-A3B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "9B",
     .variant = "MLX 4-bit (lmstudio-community)",
     .hf_path = "lmstudio-community/Qwen3.5-9B-MLX-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "9B",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-9B-MLX-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "9B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-9B-OptiQ-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "MLX 4-bit (lmstudio-community)",
     .hf_path = "lmstudio-community/Qwen3.5-4B-MLX-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-4B-MLX-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-4B-OptiQ-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "MLX 8-bit (lmstudio-community)",
     .hf_path = "lmstudio-community/Qwen3.5-4B-MLX-8bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "MLX 8-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-4B-MLX-8bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "Q4_K_M GGUF +mmproj (unsloth)",
     .hf_path = "unsloth/Qwen3.5-4B-GGUF", .model_type = "qwen3.5",
     .files = {"Qwen3.5-4B-Q4_K_M.gguf",   // main quant (text)
               "mmproj-BF16.gguf"},        // BF16 multimodal projector
     .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "MTP Q4_K_M GGUF +mmproj +imatrix (unsloth)",
     .hf_path = "unsloth/Qwen3.5-4B-MTP-GGUF", .model_type = "qwen3.5",
     .files = {"Qwen3.5-4B-Q4_K_M.gguf",   // main quant (MTP)
               "mmproj-BF16.gguf",         // BF16 multimodal projector
               "imatrix_unsloth.gguf_file"},  // imatrix
     .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "2B",
     .variant = "MLX 4-bit (lmstudio-community)",
     .hf_path = "lmstudio-community/Qwen3.5-2B-MLX-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "2B",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-2B-MLX-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "2B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-2B-OptiQ-4bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "2B",
     .variant = "MLX 8-bit (lmstudio-community)",
     .hf_path = "lmstudio-community/Qwen3.5-2B-MLX-8bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "2B",
     .variant = "MLX 8-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3.5-2B-MLX-8bit",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3.5", .param_class = "2B",
     .variant = "Q4_K_M GGUF +mmproj (unsloth)",
     .hf_path = "unsloth/Qwen3.5-2B-GGUF", .model_type = "qwen3.5",
     .files = {"Qwen3.5-2B-Q4_K_M.gguf",   // main quant (text)
               "mmproj-BF16.gguf"},        // BF16 multimodal projector
     .needs_tokenizer_json = false},
    // ---- Qwen 3.6 (multimodal MTP, GGUF) -----------------------------
    {.family = "Qwen", .version = "3.6", .param_class = "27B",
     .variant = "Q4_K_M GGUF +mmproj +imatrix (unsloth)",
     .hf_path = "unsloth/Qwen3.6-27B-MTP-GGUF", .model_type = "qwen3.6",
     .files = {"Qwen3.6-27B-Q4_K_M.gguf",   // main quant (MTP)
               "mmproj-BF16.gguf",          // BF16 multimodal projector
               "imatrix_unsloth.gguf_file"},  // imatrix
     .needs_tokenizer_json = false},
    {.family = "Qwen", .version = "3-ASR", .param_class = "1.7B",
     .variant = "ASR MLX 8-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3-ASR-1.7B-8bit",
     .model_type = "qwen3-asr", .needs_tokenizer_json = true},
    {.family = "Qwen", .version = "3-ASR", .param_class = "0.6B",
     .variant = "ASR MLX 8-bit (mlx-community)",
     .hf_path = "mlx-community/Qwen3-ASR-0.6B-8bit",
     .model_type = "qwen3-asr", .needs_tokenizer_json = true},
    // Ministral-3 14B Instruct (Mistral, Apache-2.0): a dense 40-layer
    // decoder with YaRN RoPE and the Pixtral vision tower, run on the
    // metal Qwen dense path. The repo's model.safetensors.index.json is
    // the FP8 upstream's (four shards that are not there); the loader
    // reads the two 4-bit shards it does carry. 8.4 GB.
    {.family = "Ministral", .version = "3", .param_class = "14B",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/Ministral-3-14B-Instruct-2512-4bit",
     .model_type = "mistral3", .needs_tokenizer_json = false},
    {.family = "Gemma", .version = "4", .param_class = "E4B",
     .variant = "MLX 4-bit (mlx-community)",
     .hf_path = "mlx-community/gemma-4-e4b-it-4bit",
     .model_type = "gemma4", .needs_tokenizer_json = false},
    {.family = "Gemma", .version = "4", .param_class = "12B",
     .variant = "GGUF QAT q4_0 (google, gated)",
     .hf_path = "google/gemma-4-12B-it-qat-q4_0-gguf",
     .model_type = "gemma4_unified", .needs_tokenizer_json = false},
    // Pre-quantized OptiQ: mixed 4/8-bit per LINEAR over a group-64 affine
    // base -- the per-tensor mixed path (`_mixed` in metal-gemma-model.cc,
    // detected by probing each layer's q/k/v + gate/up widths). Whole-repo
    // fetch; the recursive tree walk also picks up optiq/optiq_vision.
    {.family = "Gemma", .version = "4", .param_class = "12B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/gemma-4-12B-it-OptiQ-4bit",
     .model_type = "gemma4_unified", .needs_tokenizer_json = false},
    // The dense 31B, same per-layer tensor layout as the 12B OptiQ above
    // (60 layers, hidden 5376) -- it loads on the same mixed path.
    {.family = "Gemma", .version = "4", .param_class = "31B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/gemma-4-31B-it-OptiQ-4bit",
     .model_type = "gemma4_unified", .needs_tokenizer_json = false},
    // The 26B-A4B MoE (128 experts, 30 layers). Verified end-to-end. The
    // OptiQ pack differs from the model-quantize output in three ways the
    // loader now handles: the routed experts are named
    // experts.switch_glu.{gate,up,down}_proj, their width varies PER LAYER
    // (w8 on layers 0-4 + 29, w4 on the other 24 -- gate/up/down agree
    // within a layer), and router.proj arrives QUANTIZED (w8) where the
    // router GEMV is dense, so it is dequantized at load.
    {.family = "Gemma", .version = "4", .param_class = "26B-A4B",
     .variant = "MLX OptiQ 4-bit (mlx-community)",
     .hf_path = "mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit",
     .model_type = "gemma4_unified", .needs_tokenizer_json = false},
    // Raw google bf16 Gemma-4-it releases (gated; whole-repo fetch --
    // quantize with model-quantize before running). E-series are the
    // gemma3n-style effective (PLE) models -> "gemma4"; the dense 12B/31B
    // -> "gemma4_unified"; 26B-A4B is a MoE (4B active).
    {.family = "Gemma", .version = "4", .param_class = "E2B",
     .variant = "bf16 (google, gated)",
     .hf_path = "google/gemma-4-E2B-it",
     .model_type = "gemma4", .needs_tokenizer_json = false},
    {.family = "Gemma", .version = "4", .param_class = "E4B",
     .variant = "bf16 (google, gated)",
     .hf_path = "google/gemma-4-E4B-it",
     .model_type = "gemma4", .needs_tokenizer_json = false},
    {.family = "Gemma", .version = "4", .param_class = "12B",
     .variant = "bf16 (google, gated)",
     .hf_path = "google/gemma-4-12B-it",
     .model_type = "gemma4_unified", .needs_tokenizer_json = false},
    {.family = "Gemma", .version = "4", .param_class = "31B",
     .variant = "bf16 (google, gated)",
     .hf_path = "google/gemma-4-31B-it",
     .model_type = "gemma4_unified", .needs_tokenizer_json = false},
    {.family = "Gemma", .version = "4", .param_class = "26B-A4B",
     .variant = "bf16 MoE (google, gated)",
     .hf_path = "google/gemma-4-26B-A4B-it",
     .model_type = "gemma4_unified", .needs_tokenizer_json = false},
    // ---- MOSS-TTS (text-to-speech: LM + audio codec) -----------------
    // The text-to-speech stage consumes TWO models: the MOSS-TTS LM
    // (the stage's hf_dir, model_type "moss-tts") and the
    // MOSS-Audio-Tokenizer codec (the stage's codec_dir, model_type
    // "moss-codec"). Both are whole-repo fetches (empty `files`):
    // sharded safetensors with no consolidated tokenizer.json to
    // synthesize. The stage's hf_dir/codec_dir fields filter the
    // suggestion dropdown on these two model_types.
    {.family = "MOSS", .version = "TTS", .param_class = "8B",
     .variant = "MLX 8-bit (mlx-community)",
     .hf_path = "mlx-community/MOSS-TTS-8B-8bit",
     .model_type = "moss-tts", .needs_tokenizer_json = false},
    // MOSS-TTS-v1.5: the same delay-pattern 8B, continued from MOSS-TTS
    // 1.0 -- stronger multilingual synthesis when the language is named
    // (the stage's `language`), steadier voice cloning, inline
    // "[pause 3.2s]" markers, and a text normalizer its processor runs on
    // every input (the stage detects the script and runs the same). Runs
    // as published: the stage holds the bf16 backbone as w8 in memory by
    // default and streams its layers on a box that cannot hold even that.
    // prepare-moss-tts-v1.5 also writes a w8 pack (model-quantize, bits 8),
    // byte-identical to that in-memory build and streamed at half the
    // bytes -- the one to point a 16 GB box at.
    // Uses the 24 kHz MOSS-Audio-Tokenizer below. A whole-repo fetch: the
    // normalizer script is how the stage knows to normalize, and nothing
    // else in the repo is large.
    {.family = "MOSS", .version = "TTS", .param_class = "v1.5 8B",
     .variant = "bf16 (OpenMOSS-Team)",
     .hf_path = "OpenMOSS-Team/MOSS-TTS-v1.5",
     .model_type = "moss-tts", .needs_tokenizer_json = false},
    {.family = "MOSS", .version = "Audio-Tokenizer", .param_class = "codec",
     .variant = "F32 (OpenMOSS-Team)",
     .hf_path = "OpenMOSS-Team/MOSS-Audio-Tokenizer",
     .model_type = "moss-codec", .needs_tokenizer_json = false},
    // MOSS-TTS-Local-v1.5: the text-to-speech stage's Local LM (hf_dir,
    // model_type "moss-tts-local"; runs as published -- the stage holds
    // the bf16 backbone as w8 in memory -- or after model-quantize) + its
    // 48 kHz stereo codec (codec_dir, "moss-codec-v2"). The
    // text-to-speech stage auto-detects this variant from config.json.
    {.family = "MOSS", .version = "TTS-Local", .param_class = "v1.5",
     .variant = "bf16 (OpenMOSS-Team)",
     .hf_path = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
     .model_type = "moss-tts-local", .needs_tokenizer_json = false},
    {.family = "MOSS", .version = "Audio-Tokenizer", .param_class = "codec-v2",
     .variant = "F32 (OpenMOSS-Team)",
     .hf_path = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2",
     .model_type = "moss-codec-v2", .needs_tokenizer_json = false},
    // MOSS-TTS-Realtime: the text-to-speech stage's realtime LM (hf_dir,
    // model_type "moss-tts-realtime"). Runs as-is (unquantized bf16) OR after
    // model-quantize to 8-bit (~2x faster, half the resident bytes). A
    // context-aware streaming TTS: a bf16
    // Qwen3-1.7B backbone drives a 4-layer Qwen3-style depth ("local")
    // transformer that autoregressively emits 16 RVQ codebooks per 12.5 Hz
    // frame. It reuses the 24 kHz MOSS-Audio-Tokenizer codec (codec_dir,
    // "moss-codec", above) -- decoded with the first 16 codebooks. The
    // text-to-speech stage auto-detects this variant from config.json.
    {.family = "MOSS", .version = "TTS-Realtime", .param_class = "1.7B",
     .variant = "bf16 (OpenMOSS-Team)",
     .hf_path = "OpenMOSS-Team/MOSS-TTS-Realtime",
     .model_type = "moss-tts-realtime", .needs_tokenizer_json = false},
    // MOSS-SoundEffect v2: generate-audio (model_type "moss-soundeffect").
    // A flow-matching audio DiT, a DAC VAE and a Qwen3 text encoder in
    // one repo. Whole-repo fetch: the VAE is a torch .pth, and the text
    // encoder is sharded.
    {.family = "MOSS", .version = "SoundEffect", .param_class = "v2 1.3B",
     .variant = "F32 DiT + bf16 text (OpenMOSS-Team)",
     .hf_path = "OpenMOSS-Team/MOSS-SoundEffect-v2.0",
     .model_type = "moss-soundeffect", .needs_tokenizer_json = false},
    // ---- Fish Audio Drama 3 (text-to-speech: speech LM + its codec) ---
    // The text-to-speech stage's hf_dir (model_type "fish-drama3"; the
    // stage reads config.json's "fish_omni"). ONE repo: a Qwen3.5-35B-A3B
    // backbone (routed experts block-FP8, the rest bf16; run as published,
    // ~36 GB held -- a 64 GB box), a 13-layer codebook tower, and the
    // 44.1 kHz modded-DAC codec as codec.pth beside them, so no codec_dir.
    // Speaker tags <|speaker:N|> and inline cues in the text; voice cloning
    // from a reference clip + its transcript. FISH AUDIO COMMUNITY LICENSE:
    // research / non-commercial use, commercial only under USD 500k annual
    // revenue, and no hosted TTS service without Fish Audio's licence.
    // PINNED to the files the stage reads. RE-SHARDED upstream on
    // 2026-10-29 (commit 256faf59, the eight shards removed in 0a52d99b):
    // fifteen shards of the same 62,245 tensors, 39,594,895,616 bytes and
    // config -- the pins followed. A copy fetched before keeps its eight,
    // read through its own index; fetched again over it, the eight stay
    // beside the fifteen, and the plan weighs only what the index names
    // (dir_weights_bytes).
    {.family = "Fish Audio", .version = "Drama 3", .param_class = "35B-A3B",
     .variant = "FP8 experts + bf16 (fishaudio)",
     .hf_path = "fishaudio/drama-3",
     .model_type = "fish-drama3",
     .files = {"config.json", "model.safetensors.index.json",
               "model-00001-of-00015.safetensors",
               "model-00002-of-00015.safetensors",
               "model-00003-of-00015.safetensors",
               "model-00004-of-00015.safetensors",
               "model-00005-of-00015.safetensors",
               "model-00006-of-00015.safetensors",
               "model-00007-of-00015.safetensors",
               "model-00008-of-00015.safetensors",
               "model-00009-of-00015.safetensors",
               "model-00010-of-00015.safetensors",
               "model-00011-of-00015.safetensors",
               "model-00012-of-00015.safetensors",
               "model-00013-of-00015.safetensors",
               "model-00014-of-00015.safetensors",
               "model-00015-of-00015.safetensors",
               "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "chat_template.jinja",
               "codec.pth", "LICENSE", "README.md"},
     .needs_tokenizer_json = false},
    // The same model at int4 (Fish Audio's repo, quantized by a community
    // contributor: GPTQ format, symmetric, group 128, RTN + clip search):
    // the routed experts and the attention / gated-DeltaNet projections
    // int4, the rest bf16. ~22 GB held -- the one to point a 32 GB box at.
    // The stage reads it natively: the experts become its affine w4 MoE
    // slabs, exactly; the int4 projections are dequantized to bf16. Same
    // licence. PINNED: the repo also carries its evaluation clips, a demo
    // video and its quantization scripts.
    {.family = "Fish Audio", .version = "Drama 3", .param_class = "35B-A3B",
     .variant = "GPTQ int4 (fishaudio)",
     .hf_path = "fishaudio/drama-3-int4",
     .model_type = "fish-drama3",
     .files = {"config.json", "model.safetensors.index.json",
               "model-00001-of-00012.safetensors",
               "model-00002-of-00012.safetensors",
               "model-00003-of-00012.safetensors",
               "model-00004-of-00012.safetensors",
               "model-00005-of-00012.safetensors",
               "model-00006-of-00012.safetensors",
               "model-00007-of-00012.safetensors",
               "model-00008-of-00012.safetensors",
               "model-00009-of-00012.safetensors",
               "model-00010-of-00012.safetensors",
               "model-00011-of-00012.safetensors",
               "model-00012-of-00012.safetensors",
               "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "chat_template.jinja",
               "codec.pth", "LICENSE", "README.md"},
     .needs_tokenizer_json = false},
    // ---- YuE2 (text-to-music: AR-NAR LM + Oobleck VAE) ---------------
    // The generate-audio stage's hf_dir (model_type "yue2"): one 3.6B bf16
    // checkpoint that plans an ABC score, writes a semantic token per 25 Hz
    // frame and flow-matches them to 64-wide VAE latents. Weights are
    // CC BY-NC 4.0. PINNED: the repo also carries demo audio, figures and
    // the reference's Python wheels, none of which runs here.
    {.family = "YuE", .version = "2", .param_class = "3B",
     .variant = "bf16 (m-a-p)",
     .hf_path = "m-a-p/YuE2-3B",
     .model_type = "yue2",
     .files = {"config.json", "generation_config.json",
               "yue2_generation_config.json", "model.safetensors",
               "qwen.tiktoken", "examples/tonight-awake.json", "LICENSE"},
     .needs_tokenizer_json = false},
    // Its two 48 kHz stereo decoders, for audio-vae-decode: the standard
    // one (better perceptual quality, the release default) and the legacy
    // one the paper's benchmarks used. One latent space; either serves.
    {.family = "YuE", .version = "2-Vae", .param_class = "VAE",
     .variant = "F32 standard (m-a-p)",
     .hf_path = "m-a-p/YuE2-Vae",
     .model_type = "yue2-vae",
     .files = {"config.json", "model.safetensors", "LICENSE"},
     .needs_tokenizer_json = false},
    {.family = "YuE", .version = "2-Vae", .param_class = "VAE",
     .variant = "F32 legacy (m-a-p)",
     .hf_path = "m-a-p/YuE2-Vae-legacy",
     .model_type = "yue2-vae",
     .files = {"config.json", "model.safetensors", "LICENSE"},
     .needs_tokenizer_json = false},
    // ---- MiniMax-Music3 (text-to-music: LM + depth decoder + DiT) ----
    // The generate-audio stage's hf_dir (model_type "minimax-music3"): a
    // Qwen3-8B LM and a 0.6B depth decoder pick a frame's eight RVQ codes
    // at 25 Hz, a 2.4B DiT flow-matches 128-wide latents from their hidden
    // states, and the repo's own DAC vocoder (audio-vae-decode, the same
    // hf_dir) decodes them to 44.1 kHz stereo. PINNED to the diffusers
    // layout (28.6 GB): the repo also carries the original layout's files
    // (qwen_7B/, dav.pth, flowmatching_vae.pth -- the same weights again),
    // demo audio and figures. MiniMax-Music3 Community License: commercial
    // use must display "MiniMax-Music3"; past USD 20M a year, MiniMax's
    // written authorization.
    {.family = "MiniMax", .version = "Music3", .param_class = "11B",
     .variant = "diffusers (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-Music3",
     .model_type = "minimax-music3",
     .files = {"config.json", "modular_model_index.json", "LICENSE",
               "README.md",
               "condition_encoder/config.json",
               "condition_encoder/diffusion_pytorch_model.safetensors",
               "language_model/config.json",
               "language_model/generation_config.json",
               "language_model/model.safetensors.index.json",
               "language_model/model-00001-of-00004.safetensors",
               "language_model/model-00002-of-00004.safetensors",
               "language_model/model-00003-of-00004.safetensors",
               "language_model/model-00004-of-00004.safetensors",
               "rvq_depth_decoder/config.json",
               "rvq_depth_decoder/diffusion_pytorch_model.safetensors",
               "scheduler/scheduler_config.json",
               "tokenizer/chat_template.jinja", "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002"
               ".safetensors",
               "vocoder/config.json",
               "vocoder/diffusion_pytorch_model.safetensors"},
     .needs_tokenizer_json = false},
    // ---- ACE-Music V1 Flash (text-to-music: looped LM + DiT + decoder)
    // The generate-audio stage's hf_dir (model_type "ace-music"), and
    // audio-vae-decode's (the same root: its decoder/). A looped 2B LM
    // (Qwen3.5-2B-Base's middle layers run up to three times a token)
    // plans the song and writes 25 Hz music tokens, a DiT renders 25 Hz
    // latents from them in overlapping windows, and decoder/ turns those
    // into 48 kHz stereo. PINNED to what runs here (16 GB): the bf16 LM
    // and both MLX affine packs of it (lm-mlx-8bit, lm-mlx-4bit), the
    // DiT, the decoder, the drafter (fetched for a later speculative
    // decode; nothing here reads it yet). The repo also lists lm-int8 /
    // -int4 / -fp8 / -mxfp8 builds for other runtimes. ACE Music v1
    // Flash Community License (TimeDomain): commercial use up to USD
    // 500k annual revenue (then a written license); a music-generation
    // SERVICE needs one whatever the revenue; products shown to others
    // must display "ACE Music" linked to https://acemusic.ai; no
    // training other models on it or its outputs.
    {.family = "ACE-Music", .version = "V1 Flash", .param_class = "2B",
     .variant = "bf16 + MLX 8/4-bit LM (ACE-Music)",
     .hf_path = "ACE-Music/ACE-Music-V1-Flash",
     .model_type = "ace-music",
     .files = {"config.json", "LICENSE", "LICENSE-APACHE-2.0.txt",
               "decoder/config.json", "decoder/weights.safetensors",
               "dit/config.json", "dit/weights.safetensors",
               "dit/tokenizer/merges.txt",
               "dit/tokenizer/tokenizer_config.json",
               "dit/tokenizer/tokenizer.json", "dit/tokenizer/vocab.json",
               "drafter/config.json", "drafter/model.safetensors",
               "lm/chat_template.jinja", "lm/config.json",
               "lm/loop/config.json", "lm/loop/weights.safetensors",
               "lm/model.safetensors", "lm/preprocessor_config.json",
               "lm/processor_config.json", "lm/tokenizer_config.json",
               "lm/tokenizer.json",
               "lm-mlx-8bit/chat_template.jinja", "lm-mlx-8bit/config.json",
               "lm-mlx-8bit/loop/config.json",
               "lm-mlx-8bit/loop/weights.safetensors",
               "lm-mlx-8bit/model.safetensors",
               "lm-mlx-8bit/preprocessor_config.json",
               "lm-mlx-8bit/processor_config.json",
               "lm-mlx-8bit/tokenizer_config.json",
               "lm-mlx-8bit/tokenizer.json",
               "lm-mlx-4bit/chat_template.jinja", "lm-mlx-4bit/config.json",
               "lm-mlx-4bit/loop/config.json",
               "lm-mlx-4bit/loop/weights.safetensors",
               "lm-mlx-4bit/model.safetensors",
               "lm-mlx-4bit/preprocessor_config.json",
               "lm-mlx-4bit/processor_config.json",
               "lm-mlx-4bit/tokenizer_config.json",
               "lm-mlx-4bit/tokenizer.json"},
     .needs_tokenizer_json = false},
    // ---- BS-RoFormer (music source separation) -----------------------
    // The audio-separate stage's hf_dir (model_type "bs-roformer"): an
    // MSST checkpoint -- a torch .ckpt beside the YAML describing it.
    // pcunwa publishes the "Resurrection" pair from ONE repository, a
    // vocals model and an instrumental one side by side, so each entry
    // pins its own two files and registers under its own key: the
    // download directory is shared and the record says which model it
    // is. 51M parameters, f32 on disk (204 MB), held f16.
    //
    // NO LICENSE: the repository carries no model card and no license
    // tag (checked 2025-07-31 / 2026-10-15). It is catalogued so it can
    // be fetched; nothing of it ships with vpipe.
    {.family = "BS-RoFormer", .version = "Resurrection",
     .param_class = "51M", .variant = "vocals (pcunwa, no license)",
     .hf_path = "pcunwa/BS-Roformer-Resurrection",
     .model_type = "bs-roformer",
     .files = {"BS-Roformer-Resurrection.ckpt",
               "BS-Roformer-Resurrection-Config.yaml"},
     .needs_tokenizer_json = false,
     .name = "pcunwa/BS-Roformer-Resurrection-vocals"},
    // The instrumental twin: its target is the accompaniment ("other"),
    // at hop 441 and 1700-frame chunks where the vocals model has 512
    // and 1536 -- so its `stem` port is the instrumental and its
    // `residual` the vocals.
    {.family = "BS-RoFormer", .version = "Resurrection",
     .param_class = "51M",
     .variant = "instrumental (pcunwa, no license)",
     .hf_path = "pcunwa/BS-Roformer-Resurrection",
     .model_type = "bs-roformer",
     .files = {"BS-Roformer-Resurrection-Inst.ckpt",
               "BS-Roformer-Resurrection-Inst-Config.yaml"},
     .needs_tokenizer_json = false,
     .name = "pcunwa/BS-Roformer-Resurrection-inst"},
    // ---- Krea (text-to-image diffusion) ------------------------------
    // Krea-2-Turbo: a flow-matching (rectified-flow) text-to-image model,
    // model_type "krea2". Diffusers-layout repo with per-component
    // subfolders -- three sub-models the generate-image stages consume:
    //   text_encoder/ = Qwen3-VL (model_type qwen3_vl, hidden 2560, 36L);
    //     the pipeline conditions on 12 SELECTED hidden layers
    //     (text_encoder_select_layers in model_index.json), not just the
    //     last state -- reuses the metal Qwen backbone.
    //   transformer/  = Krea2Transformer2DModel, a 12B dual-stream MMDiT
    //     (28 image blocks, head_dim 128, 48 q-heads GQA kv=12, 3D-RoPE
    //     axes [32,48,48]; in_channels 64 = 16 latent x 2x2 patch;
    //     interleaved 12-layer text tower). CFG-DISTILLED turbo: ~8 steps
    //     at guidance_scale 0 -- no classifier-free pass.
    //   vae/          = AutoencoderKLQwenImage (16 latent ch, 8x spatial,
    //     per-channel latents_mean/std whitening) -- the separate VAE stage.
    // The text/encoder->DiT stage reads text_encoder/ + transformer/ (+
    // scheduler/, tokenizer/, model_index.json); the VAE stage reads vae/.
    // `files` PINS the diffusers subfolders (sharded transformer via its
    // index.json) and SKIPS the redundant top-level turbo.safetensors (a
    // second copy of the transformer, ~26 GB) and the sample images/ --
    // fetching ~35.6 GB instead of the ~62 GB whole repo.
    {.family = "Krea", .version = "2", .param_class = "12B",
     .variant = "Turbo distilled bf16 (krea)",
     .hf_path = "krea/Krea-2-Turbo",
     .model_type = "krea2",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // Krea-2-Raw: the NON-distilled sibling of Krea-2-Turbo -- same diffusers
    // layout + topology (Qwen3-VL text_encoder, Krea2Transformer2DModel, Qwen-
    // Image VAE), but NOT CFG-distilled, so it runs classifier-free guidance
    // (CFG>1). This is the model the identity-edit README prescribes for
    // DELETION edits ("Raw model at CFG 3, ~20 steps"); Turbo (CFG-1 only)
    // handles restyle/replace but not deletions. Same `files` pinning as Turbo
    // (SKIPS the redundant top-level raw.safetensors, ~26 GB).
    {.family = "Krea", .version = "2", .param_class = "12B",
     .variant = "Raw bf16 (krea)",
     .hf_path = "krea/Krea-2-Raw",
     .model_type = "krea2",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // Krea-2 softwatercolor LoRA (adapts the Turbo DiT). Fuse into a DiT with
    // the lora-fuse stage (base = <Krea-2-Turbo>/transformer), then use the
    // fused DiT via the generate-image `dit_dir`. Trigger: "Art Deco watercolor
    // style". A single ~0.47 GB safetensors (lora_A/B pairs, rank 32).
    {.family = "Krea", .version = "2", .param_class = "LoRA",
     .variant = "softwatercolor LoRA (krea)",
     .hf_path = "krea/Krea-2-LoRA-softwatercolor",
     .model_type = "krea2-lora",
     .parent_model_type = "krea2",   // fuses into any Krea-2 DiT
     .files = {"softwatercolor.safetensors"},
     .needs_tokenizer_json = false},
    // M87 early-preview aesthetic LoRA (mgwr) for Krea-2 Turbo. A ~0.23 GB
    // standard low-rank LoRA (lora_A/B pairs, rank 32). Trigger: "--preview".
    // Uses the ai-toolkit / ComfyUI key convention
    // (diffusion_model.blocks.N.attn.{wq,wk,wv,wo,gate}, mlp.{gate,up,down});
    // the lora-fuse stage's name remap maps these to the diffusers base DiT
    // weights (all 256 modules fuse, verified base + B@A).
    {.family = "Krea", .version = "2", .param_class = "LoRA",
     .variant = "M87 aesthetic LoRA (mgwr)",
     .hf_path = "mgwr/M87",
     .model_type = "krea2-lora",
     .parent_model_type = "krea2",   // fuses into any Krea-2 DiT
     .files = {"m87_lora_v1.safetensors"},
     .needs_tokenizer_json = false},
    // Krea2-realism-V2 (RudySen) for Krea-2 Turbo. A ~1.56 GB LoKr (Kronecker)
    // adapter (lokr_w1/lokr_w2/alpha, full-matrix so scale=1), in the ai-toolkit
    // / ComfyUI key convention (diffusion_model.*). Trigger: "r3alism". The
    // lora-fuse stage reconstructs dW = kron(w1,w2) and name-remaps to the base
    // DiT (all 256 modules fuse, verified base + kron).
    {.family = "Krea", .version = "2", .param_class = "LoRA",
     .variant = "realism V2 LoKr (RudySen)",
     .hf_path = "RudySen/Krea2-realism-V2",
     .model_type = "krea2-lora",
     .parent_model_type = "krea2",   // fuses into any Krea-2 DiT
     .files = {"Krea2-realism-V2.safetensors"},
     .needs_tokenizer_json = false},
    // Krea-2 identity-edit LoRA (conradlocke). Unlike the style LoRAs above,
    // this is the adapter that ACTIVATES the in-context reference-edit path
    // (ComfyUI-Krea2Edit): the source image is kept as clean frame-1 tokens in
    // the DiT + the instruction is encoded image-grounded through Qwen3-VL. Wire
    // the source VAE latent to the generate-image `ref_latent0` iport (strength 0)
    // and the raw source image to the diffusion-conditioner `ref_image` iport.
    // Standard low-rank LoRA (lora_A/B), ai-toolkit / ComfyUI key convention
    // (diffusion_model.{blocks,txtfusion.{layerwise,refiner}_blocks}.N.attn.
    // {wq,wk,wv,wo,gate},mlp.{gate,up,down}); the lora-fuse name remap maps all
    // 512 modules onto the diffusers base DiT (28 main + 2+2 fusion blocks).
    // Trained on krea/Krea-2-Raw; the node + shared topology run on Turbo too.
    // v1_2 (~1.83 GB) recommended; r128/r64 are SVD rank-reduced (>99% energy).
    {.family = "Krea", .version = "2", .param_class = "LoRA",
     .variant = "identity-edit LoRA (conradlocke)",
     .hf_path = "conradlocke/krea2-identity-edit",
     .model_type = "krea2-lora",
     .parent_model_type = "krea2",   // fuses into any Krea-2 DiT
     .files = {"krea2_identity_edit_v1_2.safetensors",
               "krea2_identity_edit_v1_2_r128.safetensors",
               "krea2_identity_edit_v1_2_r64.safetensors"},
     .needs_tokenizer_json = false},
    // A tiny autoencoder for LIVE PREVIEWS on generate-image's `preview`
    // port (named on krea2-model-config's `preview_vae`). madebyollin's
    // `taew2_1` is trained on the Wan 2.1 latent space, which is Krea-2's:
    // its Qwen-Image VAE keeps Wan 2.1's ENCODER (and its latents_mean /
    // latents_std) and retrained only the decoder. The taehv README names
    // it as Qwen-Image's TAE. Published in a GitHub repo, so fetched by URL
    // into the same `madebyollin/taehv/` directory as `taeh3`; the pinned
    // file is what tells the two apart there.
    {.family = "Krea", .version = "2", .param_class = "TAE",
     .variant = "taew2_1 temporal preview decoder (madebyollin)",
     .hf_path = "madebyollin/taehv",
     .model_type = "krea2-tae",
     .parent_model_type = "krea2",
     .files = {"taew2_1.safetensors"},
     .needs_tokenizer_json = false,
     .extra = catalog_url_files_extra(
         {{"https://raw.githubusercontent.com/madebyollin/taehv/main/"
           "safetensors/taew2_1.safetensors",
           "taew2_1.safetensors"}}),
     .name = "madebyollin/taew2_1"},
    // Krea2-HD VAE (wikeeyang): the Qwen-Image VAE fine-tuned alongside a
    // Krea-2-Turbo HD fine-tune of the DiT, and published as a
    // STANDALONE VAE -- one 507 MB safetensors carrying the full
    // autoencoder (decoder, encoder and both quant convs). It is a drop-in
    // for the stock `vae/` of any model on this latent space (the
    // publisher names Qwen-Image and Wan 2.1); the DiT beside it in the
    // repo is a separate model and is NOT pinned here.
    //
    // MEASURED against krea/Krea-2-Turbo's own VAE, tensor for tensor:
    // the DECODER is heavily retrained (median rel-L2 0.83) while the
    // ENCODER is barely touched (median 0.010, cosine 0.999999 on all 84
    // tensors). So it is a decoder fine-tune that ships its encoder along
    // -- worth selecting for vae-decode, ~neutral for vae-encode.
    //
    // TWO THINGS THIS ENTRY HAS TO CARRY. The weights are NATIVELY named
    // (decoder.upsamples.4.residual.2 rather than
    // decoder.up_blocks.1.resnets.0.conv1); the VAE loader maps them,
    // see generative-models/shared/wan-vae-names.h. And the repo ships no
    // config.json at all, so the per-channel `latents_mean`/`latents_std`
    // that un-whiten a latent come from a companion -- which is the right
    // source rather than a convenience: a drop-in replacement is a claim
    // about a LATENT SPACE, and guessing those numbers here would decode
    // plausible, wrongly-graded pixels.
    //
    // THE COMPANION IS THE FALLBACK, NOT THE PRIMARY ROUTE. A box that
    // already holds the model this VAE serves already holds the file:
    // resolve_vae_config_path borrows that model's vae/config.json in
    // place, and nothing is downloaded or copied. The companion is for
    // the other case -- somebody fetching the VAE on its own.
    //
    // AND IT COMES FROM Qwen/Qwen-Image, NOT FROM KREA-2, BECAUSE OF THE
    // GATE. This VAE is ungated, so nobody fetching it has
    // any reason to hold a Krea-2 licence token -- and krea/Krea-2-Turbo
    // answers an anonymous request with 401. Pointing an ungated 507 MB
    // download at a gated repo makes it fail for everyone who has not
    // separately accepted a licence for a model they are not fetching,
    // and it fails LATE: the weights land, the companion warns, and the
    // decode stage goes inert with a message about latents_mean.
    //
    // Qwen-Image is also the better authority on its own terms. The
    // publisher's claim is that this VAE serves "any model that used
    // Qwen-Image / Wan 2.1 VAE", so the latent space is Qwen-Image's;
    // Krea-2's own vae/config.json records `_name_or_path:
    // "Qwen/Qwen-Image"` and is a copy of it. VERIFIED byte for byte on
    // every field this tree reads -- _class_name, z_dim, base_dim,
    // num_res_blocks and all 16 entries of latents_mean / latents_std
    // are identical; the two differ only in _diffusers_version, an
    // unread `input_channels`, and that _name_or_path.
    {.family = "Krea", .version = "2", .param_class = "VAE",
     .variant = "HD fine-tuned VAE (wikeeyang)",
     .hf_path = "wikeeyang/Krea2-Turbo-HD-V1",
     .model_type = "krea2-vae",
     .parent_model_type = "krea2",   // any model on the Qwen-Image latent
     .files = {"Krea2-HD-vae.safetensors"},
     .companion_files = {{.repo = "Qwen/Qwen-Image",
                          .file = "vae/config.json",
                          .dest = "config.json"}},
     .needs_tokenizer_json = false},
    // ---- Qwen-Image (text+image -> image editing diffusion) -----------
    // Qwen-Image-Edit-2511 (Qwen): a flow-matching multi-reference IMAGE
    // EDIT model, model_type "qwen-image-edit". Same diffusers split-stage
    // shape as Krea-2 (encoder->DiT stage + separate VAE stages) and the
    // SAME Qwen-Image VAE, but the base Qwen-Image topology (dual-stream)
    // rather than Krea's single-stream distill. Three sub-models:
    //   text_encoder/ = Qwen2.5-VL (Qwen2_5_VLForConditionalGeneration,
    //     hidden 3584, 28L, 28q/4kv, q/k/v attention BIAS, NO q/k-norm,
    //     mrope [16,24,24]) + a 32-layer vision tower (window attention,
    //     full-attn blocks [7,15,23,31]). Reference images are fed to the
    //     vision tower so the LM conditions on them; the pipeline uses the
    //     LAST hidden state -> txt_in (not a multi-layer tap).
    //   transformer/  = QwenImageTransformer2DModel, a 20B DUAL-STREAM
    //     MMDiT (60 blocks, 24 heads x head_dim 128 = 3072 hidden, in_ch
    //     64 = 16 latent x 2x2 patch, joint_attn_dim 3584, 3D-RoPE axes
    //     [16,56,56], guidance_embeds false). Reference latents are VAE-
    //     encoded and concatenated into the DiT sequence (RefImage tokens).
    //   vae/          = AutoencoderKLQwenImage (16 latent ch, 8x spatial,
    //     per-channel latents_mean/std) -- identical to Krea-2's VAE.
    // `files` PINS the diffusers subfolders (sharded transformer + text
    // encoder via their index.json) + the processor/ fast tokenizer +
    // image preprocessor + multimodal chat template; skips the README /
    // sample media. ~55 GB (20B DiT + 7B VL encoder, bf16).
    {.family = "Qwen-Image", .version = "Edit-2511", .param_class = "20B",
     .variant = "bf16 (Qwen)",
     .hf_path = "Qwen/Qwen-Image-Edit-2511",
     .model_type = "qwen-image-edit",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00005.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00005.safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00005.safetensors",
               "transformer/diffusion_pytorch_model-00004-of-00005.safetensors",
               "transformer/diffusion_pytorch_model-00005-of-00005.safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00004.safetensors",
               "text_encoder/model-00002-of-00004.safetensors",
               "text_encoder/model-00003-of-00004.safetensors",
               "text_encoder/model-00004-of-00004.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer_config.json",
               "tokenizer/vocab.json",
               "tokenizer/merges.txt",
               "tokenizer/special_tokens_map.json",
               "tokenizer/added_tokens.json",
               "processor/tokenizer.json",
               "processor/preprocessor_config.json",
               "processor/chat_template.jinja",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // Qwen-Image-2512 (Qwen): the TEXT-TO-IMAGE sibling of Edit-2511 and
    // architecturally the same model. VERIFIED against it tensor by
    // tensor over HTTP Range, not inferred from the config: the DiT is
    // 1933 tensors with identical names, dtypes and shapes (40.86 GB) and
    // the text encoder 729 (16.58 GB); text_encoder/, vae/ and scheduler/
    // configs are identical files. The transformer config differs in ONE
    // key, and it differs correctly -- Edit-2511 sets `zero_cond_t` true,
    // 2512 omits it, and that flag modulates REFERENCE tokens at timestep
    // 0, which a model with no references does not have. So the DiT, the
    // VAE and the encoder load it with nothing new.
    //
    // WHAT IS NOT SHARED IS THE RECIPE, which is why this carries its own
    // model_type instead of joining "qwen-image-edit". The two are
    // separate diffusers pipelines -- QwenImagePipeline here against
    // QwenImageEditPlusPipeline there -- and they condition through
    // DIFFERENT system prompts: the plain "Describe the image by
    // detailing ..." template (the one kPrefix / kDropPrefix already hold
    // for Krea-2) against the edit template that opens
    // "Describe the key features of the input image". Typing this as the
    // edit model would load and run and quietly condition it on the wrong
    // prompt, which is the failure nothing downstream can see.
    //
    // The conditioner reads that recipe from the registry's model_type
    // (this field) or, for an unregistered directory, from the pipeline
    // model_index.json declares -- never from whether a reference image
    // is wired, which would have flipped the EDIT model's own text-only
    // conditioning and the golden that pins it.
    //
    // `needs_tokenizer_json` is TRUE because the repo ships no
    // consolidated tokenizer.json, only tokenizer/{vocab.json,
    // merges.txt, tokenizer_config.json}. The synthesis step now runs in
    // whichever directory holds vocab.json, so it writes
    // tokenizer/tokenizer.json here and the repo root for the ASR repos
    // it was built for.
    //
    // No processor/ subdir here, unlike Edit-2511: a model that takes no
    // reference image needs no image preprocessor, and the chat template
    // sits in tokenizer/ instead. ~58 GB (20B DiT + 7B VL encoder, bf16).
    {.family = "Qwen-Image", .version = "2512", .param_class = "20B",
     .variant = "bf16 (Qwen)",
     .hf_path = "Qwen/Qwen-Image-2512",
     .model_type = "qwen-image",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00004-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00005-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00006-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00007-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00008-of-00009.safetensors",
               "transformer/diffusion_pytorch_model-00009-of-00009.safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00004.safetensors",
               "text_encoder/model-00002-of-00004.safetensors",
               "text_encoder/model-00003-of-00004.safetensors",
               "text_encoder/model-00004-of-00004.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer_config.json",
               "tokenizer/vocab.json",
               "tokenizer/merges.txt",
               "tokenizer/special_tokens_map.json",
               "tokenizer/added_tokens.json",
               "tokenizer/chat_template.jinja",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = true},
    // Qwen-Image-2.1 (Qwen): one checkpoint that does BOTH text-to-image
    // and reference editing, and the first model here whose VAE is
    // natively RGBA. Despite the family name it shares almost nothing
    // with Edit-2511 / 2512 above -- read the three sub-models before
    // assuming any of that code applies.
    //   transformer/  = QwenImage21Transformer2DModel, a 7B SINGLE-stream
    //     DiT: 32 blocks, 32 heads x head_dim 128 = 4096 hidden, in/out
    //     channels 64, patch_size 1 (latents are consumed UNPATCHED),
    //     mlp_ratio 3 -> SwiGLU inner 12288, 3D-RoPE axes [16,56,56],
    //     causal_condition true. 297 tensors, every one a `.weight`:
    //     there is no bias anywhere in the model. Modulation is NOT per
    //     block -- a single shared 4096->16384 projection produces four
    //     4096-wide vectors (scale/gate for attention, scale/gate for
    //     the feed-forward) that all 32 blocks slice, and the gates go
    //     through tanh. Two mechanisms have no precedent in this tree:
    //     attention is BLOCK-CAUSAL (the joint text/image sequence is
    //     causal while each image block stays internally bidirectional),
    //     and the text + condition-image prefix is KV-CACHED across
    //     denoise steps -- which is only sound because causal_condition
    //     modulates that prefix from t=0, making it step-independent.
    //   text_encoder/ = Qwen3-VL 8B (Qwen3VLForConditionalGeneration, 36
    //     layers, hidden 4096, 32 q-heads GQA kv=8, head_dim 128, ffn
    //     12288, rope theta 5e6, UNTIED embeddings) wrapped as
    //     `model.language_model.` / `model.visual.`, with a 27-layer
    //     tower and deepstack taps [8,16,24]. That is the same encoder
    //     Boogu-Image drives, in the same layout. Reference images are
    //     fed to the tower and the DiT substitutes their VAE latents
    //     into the vision slots the encoder reserved, so editing rides
    //     the PROMPT sequence rather than appending tokens to the DiT
    //     stream the way Edit-2511 does. Up to 10 references.
    //   vae/          = AutoencoderKLQwenImage21: z_dim 64, 16x spatial
    //     (dim_mult [1,2,4,8,8], five levels), in_channels AND
    //     out_channels 4 -- RGBA -- and asymmetric, base_dim 96 for the
    //     encoder against decoder_base_dim 144. is_residual adds a
    //     parameter-free shortcut (group-average down, channel-repeat
    //     up) around each block; it carries no weights of its own.
    //     Stored F32.
    // Transparency is prompt-driven, not a mode: the card's recommended
    // wording ("This is an RGBA image with transparency ... the
    // background is transparent") is what produces a populated alpha
    // channel, and the VAE emits four channels either way.
    // Native resolution is 2048x2048 and the size grid is 32, not 16 --
    // the pipeline rounds the LATENT grid even, so a 16-multiple that is
    // not a 32-multiple is silently re-rounded.
    // `files` PINS the diffusers subfolders and processor/ (which holds
    // the consolidated tokenizer.json, hence needs_tokenizer_json false
    // and no tokenizer/ subdir at all), skipping only README/LICENSE.
    // ~33 GB (7B DiT + 8B VL encoder, bf16; 1.35 GB VAE).
    {.family = "Qwen-Image", .version = "2.1", .param_class = "7B",
     .variant = "bf16 (Qwen)",
     .hf_path = "Qwen/Qwen-Image-2.1",
     .model_type = "qwen-image-21",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00004.safetensors",
               "text_encoder/model-00002-of-00004.safetensors",
               "text_encoder/model-00003-of-00004.safetensors",
               "text_encoder/model-00004-of-00004.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "processor/tokenizer.json",
               "processor/tokenizer_config.json",
               "processor/vocab.json",
               "processor/merges.txt",
               "processor/added_tokens.json",
               "processor/special_tokens_map.json",
               "processor/chat_template.jinja",
               "processor/preprocessor_config.json",
               "processor/video_preprocessor_config.json",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // Qwen-Image-2.1-Turbo (Qwen): the same 7B DiT, 8B VL encoder and RGBA
    // VAE as the row above -- byte-identical configs, so the same family,
    // the same code path and the same model_type -- with weights
    // distilled to EIGHT denoising steps, text-to-image and editing both.
    // What differs is all in the files, and each one changes behaviour:
    //   model_index.json carries `sample_sigmas`, the 8 raw sigma nodes
    //     (excluding the terminal 0) the distillation was trained on.
    //     They ARE the schedule and the step count; diffusers'
    //     QwenImage21Pipeline uses them unless a call passes `sigmas`, and
    //     ignores num_inference_steps (diffusers PR #14950).
    //   scheduler_config.json turns dynamic shifting OFF (shift 1.0,
    //     shift_terminal null), so those nodes are used exactly as written:
    //     no per-resolution mu, no terminal stretch. Running them through
    //     the base model's shifted, stretched grid is a different sampler.
    //   Guidance is CFG 1 (the pipeline default), and the prefix KV cache
    //     is on, as for the base model.
    //   Packing: the text encoder is ONE 17.5 GB model.safetensors (no
    //     index), the VAE is stored bf16 (675 MB against the base's F32
    //     1.35 GB), and processor/ is the transformers-5 layout --
    //     tokenizer.json, tokenizer_config.json, chat_template.jinja and a
    //     consolidated processor_config.json, with no vocab/merges or
    //     separate (video_)preprocessor_config.json.
    // Qwen Research License, like the base. `files` pins the diffusers
    // subfolders and processor/, skipping README/LICENSE and the 40 MB of
    // showcase assets. ~32 GB.
    {.family = "Qwen-Image", .version = "2.1", .param_class = "7B",
     .variant = "Turbo 8-step bf16 (Qwen)",
     .hf_path = "Qwen/Qwen-Image-2.1-Turbo",
     .model_type = "qwen-image-21",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "processor/tokenizer.json",
               "processor/tokenizer_config.json",
               "processor/chat_template.jinja",
               "processor/processor_config.json",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // A tiny autoencoder for LIVE PREVIEWS of Qwen-Image-2.1
    // (qwen-image-21-model-config's `preview_vae`): madebyollin's
    // `taeqi2_1`, TAESD's 16x variant with a 2x2 pixel-shuffled head and
    // RGBA out, like the model's own VAE. It reads the DiT's 64-channel
    // latent as it stands, still whitened. Published only as a torch .pth
    // in the taesd GitHub repo, so fetched by URL; the preview's resolver
    // takes a .pth where an adapter field would not.
    {.family = "Qwen-Image", .version = "2.1", .param_class = "TAE",
     .variant = "taeqi2_1 RGBA preview decoder (madebyollin)",
     .hf_path = "madebyollin/taesd",
     .model_type = "qwen-image-21-tae",
     .parent_model_type = "qwen-image-21",
     .files = {"taeqi2_1_decoder.pth"},
     .needs_tokenizer_json = false,
     .extra = catalog_url_files_extra(
         {{"https://raw.githubusercontent.com/madebyollin/taesd/main/"
           "taeqi2_1_decoder.pth",
           "taeqi2_1_decoder.pth"}}),
     .name = "madebyollin/taeqi2_1"},
    // TAEQI2.1-Tinier: the same latent space and RGBA head at about a
    // quarter of the parameters (2.0M in the decoder against 7.6M) -- its
    // 256- and 128-wide stages are ConvNeXt-style SuperBlocks, a
    // depthwise 7x7 and a 1x1 bottleneck. Published on the Hub beside the
    // full TAE's .safetensors; the repo calls it slightly faster and
    // slightly lower in quality. Named apart: the key above is the full
    // TAE's.
    {.family = "Qwen-Image", .version = "2.1", .param_class = "TAE",
     .variant = "taeqi2_1_tinier RGBA preview decoder (madebyollin)",
     .hf_path = "madebyollin/taeqi2_1",
     .model_type = "qwen-image-21-tae",
     .parent_model_type = "qwen-image-21",
     .files = {"taeqi2_1_tinier.safetensors"},
     .needs_tokenizer_json = false,
     .name = "madebyollin/taeqi2_1_tinier"},
    // Qwen-Image-2.1's PROMPT REWRITERS: QwenLM's own instructions for
    // turning a request into a prompt (text-to-image) or an edit
    // instruction, for an assistant model to follow -- text, not weights,
    // used by a host's prompt enhancer. Under the Qwen Research
    // License: NON-COMMERCIAL use only, so a host fetches them on the
    // user's request instead of shipping them; the LICENSE comes along.
    // Published in the model's GitHub repo, so fetched by URL, PINNED to
    // a commit: an instruction set that changed underneath would change
    // every prompt written with it.
    {.family = "Qwen-Image", .version = "2.1", .param_class = "prompt",
     .variant = "prompt rewriters (QwenLM, non-commercial)",
     .hf_path = "QwenLM/Qwen-Image-2.1",
     .model_type = "qwen-image-21-rewriter",
     .files = {"system_prompt_t2i.txt", "system_prompt_edit.txt",
               "LICENSE"},
     .needs_tokenizer_json = false,
     .extra = catalog_url_files_extra(
         {{"https://raw.githubusercontent.com/QwenLM/Qwen-Image-2.1/"
           "7307809d2c9d582be700a1b9b04d393fc9cdf865/prompt_rewrite/"
           "prompts/system_prompt_t2i.txt",
           "system_prompt_t2i.txt"},
          {"https://raw.githubusercontent.com/QwenLM/Qwen-Image-2.1/"
           "7307809d2c9d582be700a1b9b04d393fc9cdf865/prompt_rewrite/"
           "prompts/system_prompt_edit.txt",
           "system_prompt_edit.txt"},
          {"https://raw.githubusercontent.com/QwenLM/Qwen-Image-2.1/"
           "7307809d2c9d582be700a1b9b04d393fc9cdf865/LICENSE",
           "LICENSE"}}),
     .name = "QwenLM/Qwen-Image-2.1-rewriters"},
    // Viggle's few-step distillation of Qwen-Image-2.1, applied as a
    // RUNTIME LoRA (qwen-image-21-model-config `lora`), with no CFG.
    // The adapter reaches past the blocks -- the shared modulation and
    // both timestep-embedder Linears carry factors too -- and the file
    // is diffusers-keyed (`transformer.` prefix, `lora_A.weight`) with
    // its alpha only in the `lora_adapter_metadata` JSON.
    //
    // SCHEDULE, and it is part of the adapter, not a preference: six
    // steps on the RAW sigma nodes [1.0, 0.9375, 0.875, 0.75, 0.5,
    // 0.25] -- the 4-step training grid with its first segment cut in
    // three -- time-shifted per resolution like the default grid, and
    // shift_terminal 0 where the base checkpoint's is 0.02. Put both
    // (`sigmas`, `shift_terminal`) in the same model-config beat as the
    // adapter, and guidance_scale 1. The low-noise nodes are the ones
    // the student lands on; to change the step count, add or remove
    // nodes at the high-noise end only.
    //
    // Both ranks are one adapter: r128 is r256 truncated, half the
    // size, and what upstream's ComfyUI workflows load. The older v0.2
    // and v0.1 files in the same repo are superseded and not listed.
    {.family = "Qwen-Image", .version = "2.1", .param_class = "LoRA",
     .variant = "viggle-turbo 6-step v0.2.1 r256 (Viggle)",
     .hf_path = "Viggle/Qwen-Image-2.1-viggle-turbo",
     .model_type = "qwen-image-21-lora",
     .parent_model_type = "qwen-image-21",
     .files = {"Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r256"
               ".safetensors"},
     .needs_tokenizer_json = false,
     // Two entries pin one file each out of one repo, so each needs its
     // own registration key -- see the H3 Turbo entries.
     .name = "Viggle/Qwen-Image-2.1-viggle-turbo-v0.2.1-r256"},
    {.family = "Qwen-Image", .version = "2.1", .param_class = "LoRA",
     .variant = "viggle-turbo 6-step v0.2.1 r128 (Viggle)",
     .hf_path = "Viggle/Qwen-Image-2.1-viggle-turbo",
     .model_type = "qwen-image-21-lora",
     .parent_model_type = "qwen-image-21",
     .files = {"Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .name = "Viggle/Qwen-Image-2.1-viggle-turbo-v0.2.1-r128"},
    // A style adapter on the default 40-step schedule: natural,
    // balanced exposure. peft-keyed (`lora_A.default.weight`), rank 16
    // on the seven block projections only. The repo's ckpts/ holds the
    // intermediate steps; the top-level file is the final one.
    {.family = "Qwen-Image", .version = "2.1", .param_class = "LoRA",
     .variant = "Natural Exposure (prithivMLmods)",
     .hf_path = "prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA",
     .model_type = "qwen-image-21-lora",
     .parent_model_type = "qwen-image-21",
     .files = {"Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors"},
     .needs_tokenizer_json = false},
    // Z-Image (Tongyi-MAI): a 6B single-stream DiT in the Lumina/NextDiT
    // lineage, and the cheapest first-class image family in this tree --
    // two of its three sub-models are already supported code.
    //   transformer/  = ZImageTransformer2DModel. dim 3840, 30 heads x
    //     head_dim 128 (MHA, n_kv_heads == n_heads), 30 main layers PLUS
    //     two 2-layer REFINER stacks that run before the join, so 34
    //     blocks of identical shape. SwiGLU inner 10240 (dim/3*8), 3D
    //     RoPE axes [32,48,48] at theta 256 (not 10000), norm_eps 1e-5.
    //     Every norm is an RMSNorm and the block is SANDWICH-normed --
    //     attention_norm1 before the attention and attention_norm2 on
    //     its OUTPUT, inside the residual. Modulation is four chunks
    //     (scale_msa, gate_msa, scale_mlp, gate_mlp) off a per-block
    //     Linear(256 -> 4*dim) with NO activation in front of it, while
    //     the final layer's adaLN has a SiLU in front -- a difference
    //     visible only as the tensor index (.0 against .1).
    //   text_encoder/ = Qwen3-4B DENSE (Qwen3Model: 36 layers, hidden
    //     2560, 32 q-heads GQA kv=8, head_dim 128, ffn 9728, rope theta
    //     1e6, TIED embeddings) under a bare `model.` wrapper -- the
    //     same encoder FLUX.2-klein drives, and text-ONLY: there is no
    //     vision tower in this family. Conditioning taps HF's
    //     hidden_states[-2], i.e. the un-normed output of layer 34.
    //   vae/          = the plain diffusers AutoencoderKL that FLUX.1
    //     and Boogu-Image use, unchanged: 16 latent channels, 8x
    //     spatial, block_out [128,256,512,512], no quant/post-quant 1x1
    //     convs, scalar whitening (shift 0.1159, scale 0.3611).
    // The prompt is rendered through Qwen3's own chat template with a
    // generation turn and NO system message, and truncated at 512
    // tokens; there is no family system prompt to get wrong.
    // TWO CHECKPOINTS, ONE model_type, because their transformer
    // configs are byte-identical apart from a default: what differs is
    // the SCHEDULER shift (3.0 Turbo / 6.0 base) and whether CFG is
    // wanted, and both of those are read rather than inferred. Turbo is
    // distilled to ~8 steps at guidance 0; the base model wants 28-50
    // steps at guidance 3-5 and answers a negative prompt.
    // NOTE the Turbo transformer ships F32 (24.6 GB on disk against the
    // base's 12.3 GB bf16) -- same 6B of parameters, twice the bytes to
    // stream.
    {.family = "Z-Image", .version = "1", .param_class = "6B",
     .variant = "Turbo, 8-step distilled (Tongyi-MAI)",
     .hf_path = "Tongyi-MAI/Z-Image-Turbo",
     .model_type = "z-image",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00003.safetensors",
               "text_encoder/model-00002-of-00003.safetensors",
               "text_encoder/model-00003-of-00003.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/vocab.json",
               "tokenizer/merges.txt",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = true},
    // Z-Image (base) -- the undistilled foundation model behind Turbo.
    // Same architecture, same text encoder, same VAE; scheduler shift
    // 6.0 rather than 3.0, and it is the variant that USES classifier-
    // free guidance and negative prompts. bf16 on disk.
    {.family = "Z-Image", .version = "1", .param_class = "6B",
     .variant = "base, CFG + negative prompt (Tongyi-MAI)",
     .hf_path = "Tongyi-MAI/Z-Image",
     .model_type = "z-image",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00003.safetensors",
               "text_encoder/model-00002-of-00003.safetensors",
               "text_encoder/model-00003-of-00003.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/vocab.json",
               "tokenizer/merges.txt",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = true},
    // A tiny autoencoder for LIVE PREVIEWS of either Z-Image checkpoint
    // (z-image-model-config's `preview_vae`). Z-Image decodes with the
    // FLUX.1 autoencoder, so its TAE is madebyollin's TAESD for FLUX.1,
    // fed the DiT's own latent: the AE's scale and shift are the real
    // decode's to undo, and this was distilled without them. Diffusers'
    // AutoencoderTiny layout.
    {.family = "Z-Image", .version = "1", .param_class = "TAE",
     .variant = "taef1 preview decoder (madebyollin)",
     .hf_path = "madebyollin/taef1",
     .model_type = "z-image-tae",
     .parent_model_type = "z-image",
     .files = {"config.json", "diffusion_pytorch_model.safetensors"},
     .needs_tokenizer_json = false},
    // FLUX.2-klein-4B (black-forest-labs) -- a diffusers text-to-image
    // pipeline in the SAME split-stage shape as Krea-2 (encoder->DiT stage +
    // separate VAE stages), but the FLUX topology rather than Qwen-Image
    // MMDiT. Sub-models:
    //   text_encoder/ = Qwen3ForCausalLM (DENSE: 36 layers, hidden 2560,
    //     32 q-heads GQA kv=8, head_dim 128, tied embeds, rope theta 1e6).
    //     FLUX.2 taps hidden states from layers {10,20,30} and CONCATENATES
    //     them -> 3 x 2560 = 7680-dim prompt embeddings (max 512 tokens).
    //   transformer/ = Flux2Transformer2DModel, a 4B FLUX-topology DiT:
    //     5 double-stream (MMDiT joint) + 20 single-stream blocks, 24 heads
    //     x head_dim 128 = 3072 hidden, in_channels 128 (= 32 latent x 2x2
    //     patch), joint_attn_dim 7680, mlp_ratio 3.0, 4-axis RoPE
    //     [32,32,32,32] theta 2000. DISTILLED (guidance_embeds=false) -- ~no
    //     classifier-free pass.
    //   vae/          = AutoencoderKLFlux2 (32 latent ch, 8x spatial + [2,2]
    //     patch, block_out [128,256,512,512], mid-block attention) -- the
    //     separate VAE stages.
    // `files` PINS the diffusers subfolders (sharded text_encoder via its
    // index.json; single-file transformer) and SKIPS the redundant top-level
    // flux-2-klein-4b.safetensors (a second copy of the transformer, ~7.75
    // GB) and the sample images -- fetching ~16 GB instead of ~23.7 GB.
    {.family = "FLUX", .version = "2", .param_class = "4B",
     .variant = "klein distilled bf16 (black-forest-labs)",
     .hf_path = "black-forest-labs/FLUX.2-klein-4B",
     .model_type = "flux2",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00002.safetensors",
               "text_encoder/model-00002-of-00002.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // FLUX.2-klein-9B (black-forest-labs) -- the larger klein sibling, same
    // split-stage FLUX topology as the 4B (all sub-model code is config-driven
    // off config.json, so one code path serves both sizes). Differences:
    //   text_encoder/ = an 8B Qwen3 (4 shards) rather than the 4B's ~4B Qwen3
    //     (still dense Qwen3ForCausalLM, tapped at layers {9,18,27}).
    //   transformer/ = a larger Flux2Transformer2DModel (2 shards), and it is
    //     GUIDANCE-DISTILLED (guidance_embeds=true): a guidance_embedder embeds
    //     the guidance scale into the timestep embedding (single forward pass;
    //     the distilled default runs ~4 steps at guidance_scale 1.0).
    //   vae/          = AutoencoderKLFlux2 (single file), same as the 4B.
    // `files` PINS the diffusers subfolders (sharded transformer + text_encoder
    // via their index.json) and SKIPS the redundant top-level
    // flux-2-klein-9b.safetensors (a second copy of the transformer) and the
    // sample images.
    {.family = "FLUX", .version = "2", .param_class = "9B",
     .variant = "klein guidance-distilled bf16 (black-forest-labs)",
     .hf_path = "black-forest-labs/FLUX.2-klein-9B",
     .model_type = "flux2",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00004.safetensors",
               "text_encoder/model-00002-of-00004.safetensors",
               "text_encoder/model-00003-of-00004.safetensors",
               "text_encoder/model-00004-of-00004.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // FLUX.2-klein-9b-kv (black-forest-labs) -- the KV-cached sibling of
    // klein-9B. Same PARAMETER shapes (Klein9BParams is byte-identical: the
    // repo layout matches klein-9B file for file -- 2 transformer shards, the
    // same 4-shard 8B Qwen3 text_encoder, one VAE) and the same
    // guidance-distilled 4-step recipe, so the loader, quantizer and LoRA
    // fusion need nothing new. What differs is the ATTENTION TOPOLOGY, and it
    // is not a drop-in:
    //   - Token order is [text, refs, image] -- references BEFORE the
    //     generated tokens -- where plain klein-9B (and our forward_dit)
    //     appends references AFTER them.
    //   - Reference tokens SELF-ATTEND ONLY. In plain klein-9B they join the
    //     full joint attention; here they see neither text nor the generated
    //     image, which is exactly what makes their K/V independent of the
    //     denoising step and therefore cacheable.
    // The weights are distilled FOR that masking, so running this checkpoint
    // through the plain flux2 forward (or the reverse) is not merely slower,
    // it is wrong. The payoff is that a multi-reference edit computes the
    // reference K/V once at step 0 and reuses it for the remaining steps:
    // BFL measure 1.21-2.66x, largest with several references at small output
    // sizes.
    // GATED: the FLUX Non-Commercial License must be accepted on the repo
    // page and an HF token supplied -- an unauthenticated fetch 401s.
    // `files` mirrors the klein-9B pin: the diffusers subfolders, skipping the
    // redundant top-level flux-2-klein-9b-kv.safetensors (a second copy of the
    // transformer, 18.2 GB) and the three sample images (~6.3 MB).
    {.family = "FLUX", .version = "2", .param_class = "9B",
     .variant = "klein KV-cached guidance-distilled bf16 (black-forest-labs)",
     .hf_path = "black-forest-labs/FLUX.2-klein-9b-kv",
     .model_type = "flux2",
     .files = {"model_index.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00004.safetensors",
               "text_encoder/model-00002-of-00004.safetensors",
               "text_encoder/model-00003-of-00004.safetensors",
               "text_encoder/model-00004-of-00004.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // A tiny autoencoder for LIVE PREVIEWS of any FLUX.2 checkpoint
    // (flux2-model-config's `preview_vae`): madebyollin's TAEF2, whose
    // first blocks carry a GroupNorm over the whole picture. It reads the
    // DiT's latent unpatchified to 32 channels and NOT un-normalized --
    // the batch-norm inverse the real VAE applies is what it was
    // distilled without.
    {.family = "FLUX", .version = "2", .param_class = "TAE",
     .variant = "taef2 preview decoder (madebyollin)",
     .hf_path = "madebyollin/taef2",
     .model_type = "flux2-tae",
     .parent_model_type = "flux2",
     .files = {"taef2.safetensors"},
     .needs_tokenizer_json = false},
    // ---- FLUX.3 Image Klein (text + up to 10 references -> image) -------
    // black-forest-labs/flux-3-image-klein: a 5.6B flow-map DiT (16 steps,
    // no CFG) in three token modes -- image, reference images, text --
    // each with its own 5 blocks, then 28 joint blocks. Sub-models:
    //   text_encoder/ = Qwen3-VL-4B-Instruct, used for text only; 8 hidden
    //     states (layers 4, 8, .., 32) concatenated -> 20480 per token.
    //   transformer/  = Flux3Transformer2DModel (bf16, 11.1 GB).
    //   vae/          = FLUX.2's AutoencoderKLFlux2, stored F32.
    // `files` pins the diffusers subfolders plus the ROOT config.json,
    // which carries what no transformer config says: the sampler's alpha
    // and step count and the prompt's token cap. SKIPPED: the root
    // model.safetensors and ae.safetensors (BFL's own copies of the same
    // transformer and VAE, ~11.4 GB) and variants/ (an FP8 transformer and
    // a Blackwell-only NVFP4 one). GATED: accept the FLUX Kommunity
    // License on the repo page, then give model-fetch a token.
    {.family = "FLUX", .version = "3 Image Klein", .param_class = "5.6B",
     .variant = "distilled bf16 (black-forest-labs, gated)",
     .hf_path = "black-forest-labs/flux-3-image-klein",
     .model_type = "flux3",
     .inputs = {"text", "image"},
     .outputs = {"image"},
     .files = {"config.json",
               "modular_model_index.json",
               "LICENSE.md",
               "NOTICE.md",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002"
               ".safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00002.safetensors",
               "text_encoder/model-00002-of-00002.safetensors",
               "text_encoder/tokenizer.json",
               "text_encoder/tokenizer_config.json",
               "text_encoder/chat_template.json",
               "text_encoder/vocab.json",
               "text_encoder/merges.txt",
               "text_encoder/preprocessor_config.json",
               "text_encoder/video_preprocessor_config.json",
               "text_encoder/LICENSE",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors"},
     .needs_tokenizer_json = false},
    // ---- Ideogram 4.6 dev (text -> image and editing, Ideogram) ----------
    // ideogram-ai/Ideogram-4.6-dev: a 9.3B single-stream DiT -- text,
    // the pictures to edit and the picture made in ONE sequence through 34
    // blocks -- run in 12 steps with no guidance. Sub-models:
    //   transformer/  = Ideogram46Transformer2DModel (bf16, 18.6 GB).
    //   text_encoder/ = Qwen3-VL-8B-Instruct (bf16, 16.3 GB): the prompt
    //     alone, 13 raw hidden states concatenated per token.
    //   tokenizer/    = its tokenizer.
    //   vae/          = a FLUX.2-class 32-channel AutoencoderKL whose
    //     batch norm holds the latent statistics.
    // Not fetched: magic_prompt_lora/ (a caption-writing adapter for the
    // text encoder: a prompt is used as written here) and assets/.
    // GATED, under the Ideogram 4.6 Non-Commercial licence (commercial use
    // only under US$1M annual revenue): accept the terms on the repo page,
    // then give model-fetch a token.
    {.family = "Ideogram", .version = "4.6", .param_class = "9.3B",
     .variant = "dev, bf16 (ideogram-ai, gated, non-commercial)",
     .hf_path = "ideogram-ai/Ideogram-4.6-dev",
     .model_type = "ideogram46",
     .inputs = {"text", "image"},
     .outputs = {"image"},
     .files = {"model_index.json",
               "README.md",
               "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL",
               "scheduler/scheduler_config.json",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002"
               ".safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors",
               "tokenizer/chat_template.jinja",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors"},
     .needs_tokenizer_json = false},
    // ---- Fibo 2.0 Edit Turbo (image editing, Bria) -----------------------
    // briaai/Fibo-2.0-edit-turbo: an 8B DiT distilled to edit in 4 steps
    // with no guidance. Sub-models:
    //   transformer/  = BriaFibo2Transformer2DModel (bf16, 16.3 GB):
    //     Z-Image's block, a Perceiver squeezing the text into 256..512
    //     gist tokens, five blocks cross-attending their own text bundle.
    //   text_encoder/ = Qwen3-VL-4B-Instruct (bf16, 8.9 GB), text AND the
    //     pictures to edit; 15 hidden states in six bundles.
    //   processor/    = its tokenizer and image processor.
    //   vae/          = FLUX.2's AutoencoderKLFlux2.
    //   fonts/        = the faces its pipeline draws a caption's text with.
    // GATED, and CC BY-NC 4.0 (non-commercial): accept the terms on the
    // repo page, then give model-fetch a token.
    {.family = "Fibo", .version = "2.0", .param_class = "8B",
     .variant = "Edit Turbo, bf16 (briaai, gated, non-commercial)",
     .hf_path = "briaai/Fibo-2.0-edit-turbo",
     .model_type = "fibo2",
     .inputs = {"text", "image"},
     .outputs = {"image"},
     .files = {"model_index.json",
               "README.md",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002"
               ".safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors",
               "processor/chat_template.jinja",
               "processor/processor_config.json",
               "processor/tokenizer_config.json",
               "processor/tokenizer.json",
               "scheduler/scheduler_config.json",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "fonts/Aileron-Regular.otf",
               "fonts/DejaVuSans.ttf",
               "fonts/LICENSE-Aileron.txt",
               "fonts/LICENSE-DejaVu.txt",
               "fonts/README.md"},
     .needs_tokenizer_json = false},
    // ---- Fibo 2.0 Dev (text -> image and editing, Bria) -----------------
    // briaai/Fibo-2.0-dev: the full, non-distilled base model Edit Turbo
    // is distilled from -- the SAME architecture, its configs
    // byte-identical to Turbo's -- run with classifier-free guidance: 50
    // steps at guidance 5 by its model card, against the null caption it
    // was trained with (an edit) or a negative caption (text-to-image).
    // Its files cannot say which model they are, so the GRAPH does:
    // fibo2-model-config `guidance_scale` and the conditioner's oport1
    // wired to generate-image's iport1. styles/ holds five photographic
    // looks -- a system and user prompt for a caption writer, and the
    // negative to render with.
    // GATED, and CC BY-NC 4.0 (non-commercial): accept the terms on the
    // repo page, then give model-fetch a token.
    {.family = "Fibo", .version = "2.0", .param_class = "8B",
     .variant = "Dev, bf16 (briaai, gated, non-commercial)",
     .hf_path = "briaai/Fibo-2.0-dev",
     .model_type = "fibo2",
     .inputs = {"text", "image"},
     .outputs = {"image"},
     .files = {"model_index.json",
               "README.md",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00002"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00002"
               ".safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors",
               "processor/chat_template.jinja",
               "processor/processor_config.json",
               "processor/tokenizer_config.json",
               "processor/tokenizer.json",
               "scheduler/scheduler_config.json",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "fonts/Aileron-Regular.otf",
               "fonts/DejaVuSans.ttf",
               "fonts/LICENSE-Aileron.txt",
               "fonts/LICENSE-DejaVu.txt",
               "fonts/README.md",
               "styles/boring_reality/negative_prompt.json",
               "styles/boring_reality/system_prompt.txt",
               "styles/boring_reality/user_prompt.txt",
               "styles/hard_flash/negative_prompt.json",
               "styles/hard_flash/system_prompt.txt",
               "styles/hard_flash/user_prompt.txt",
               "styles/hazy_dreamy/negative_prompt.json",
               "styles/hazy_dreamy/system_prompt.txt",
               "styles/hazy_dreamy/user_prompt.txt",
               "styles/kodak_film/negative_prompt.json",
               "styles/kodak_film/system_prompt.txt",
               "styles/kodak_film/user_prompt.txt",
               "styles/lens_distortion/negative_prompt.json",
               "styles/lens_distortion/system_prompt.txt",
               "styles/lens_distortion/user_prompt.txt"},
     .needs_tokenizer_json = false},
    // ---- MOSS-Image (text -> image, OpenMOSS) ----------------------------
    // A 5B single-stream flow-matching DiT. Sub-models:
    //   transformer/  = MOSSImageTransformer (bf16, 9.5 GB): two
    //     unmodulated text blocks refine the prompt, then 42 blocks over
    //     [image | text] share ONE modulation; SITU feed-forward, a
    //     four-axis half-split rotary.
    //   text_encoder/ = Qwen3.5-9B (`Qwen3_5Model`, the hybrid: GDN +
    //     gated attention), its final-normed last hidden state over a
    //     templated user turn ending in an open <think>. The vision
    //     tower ships beside it and is not read.
    //   vae/          = FLUX.2's AutoencoderKLFlux2 with its SMALL
    //     decoder (decoder widths [96, 192, 384, 384]).
    // Sampling (the reference's): 50 steps, CFG 3 against the EMPTY
    // prompt with block 22 skipped in the negative branch, shift 5 on a
    // grid snapped to the training grid. Two checkpoints, one
    // model_type: Base and SFT share every config and differ in weights.
    // Apache-2.0, not gated. SKIPPED: the bundled pipeline code and assets.
    {.family = "MOSS-Image", .version = "1", .param_class = "5B",
     .variant = "Base (OpenMOSS)",
     .hf_path = "OpenMOSS-Team/MOSS-Image-Base",
     .model_type = "moss-image",
     .inputs = {"text"},
     .outputs = {"image"},
     .files = {"model_index.json",
               "LICENSE",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00003"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00003"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00003"
               ".safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00004.safetensors",
               "text_encoder/model-00002-of-00004.safetensors",
               "text_encoder/model-00003-of-00004.safetensors",
               "text_encoder/model-00004-of-00004.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // MOSS-Image-SFT: the same network fine-tuned for clearer text
    // grouping and layout; everything but the weights is Base's.
    {.family = "MOSS-Image", .version = "1", .param_class = "5B",
     .variant = "SFT (OpenMOSS)",
     .hf_path = "OpenMOSS-Team/MOSS-Image-SFT",
     .model_type = "moss-image",
     .inputs = {"text"},
     .outputs = {"image"},
     .files = {"model_index.json",
               "LICENSE",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00003"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00003"
               ".safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00003"
               ".safetensors",
               "text_encoder/config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00004.safetensors",
               "text_encoder/model-00002-of-00004.safetensors",
               "text_encoder/model-00003-of-00004.safetensors",
               "text_encoder/model-00004-of-00004.safetensors",
               "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors",
               "scheduler/scheduler_config.json"},
     .needs_tokenizer_json = false},
    // A model whose CODE is out of tree has its catalogue rows out of
    // tree too -- its plugin registers them with register_catalog_entries
    // -- or the browser offers a checkpoint nothing in the process can
    // load.
    // ---- Boogu-Image (text+image -> image, NextDiT lineage) -----------
    // Boogu-Image-0.1 (Boogu Team): a 10B flow-matching family in the same
    // diffusers split-stage shape as Krea-2 / FLUX.2 (encoder ->
    // DiT stage + separate VAE stages), but a NextDiT / Lumina-Image-2.0
    // topology rather than an MMDiT. Four repos share one architecture and one
    // code path: Base + Turbo are text-to-image ("boogu-image"), Edit +
    // Edit-Turbo take one reference image ("boogu-image-edit"); the two Turbo
    // variants are the SAME parameter count, DMD-distilled to 4 steps at
    // guidance 1. Sub-models:
    //   mllm/        = Qwen3VLForConditionalGeneration (Qwen3-VL 8B: 36L,
    //     hidden 4096, 32q/8kv GQA head_dim 128, interleaved mrope [24,20,20]
    //     theta 5e6, UNTIED embeds; plus a 27-layer ViT, patch 16, out_hidden
    //     4096, deepstack taps [8,16,24]). The pipeline takes the LAST hidden
    //     state and -- unlike every other family here -- DROPS NOTHING: the
    //     whole templated sequence, system prompt included, is conditioning.
    //     Reference images ride the VL tower (capped at 384x384) so the
    //     instruction is image-grounded.
    //   transformer/ = BooguImageTransformer2DModel, a 10B NextDiT: 3 refiner
    //     stacks (context / noise / ref-image, 2 blocks each) -> 8 DUAL-STREAM
    //     blocks (joint attention over [instruct; ref; noise] PLUS a second
    //     image-only self-attention per block) -> 32 single-stream blocks over
    //     the fused sequence, 28 heads x head_dim 120 = 3360 hidden, GQA kv=7,
    //     in_channels 16 at patch_size 2, instruction_feat_dim 4096, 3-axis
    //     RoPE [40,40,40] theta 10000. RMSNorm throughout with TANH-gated
    //     residuals (Lumina RMSNormZero).
    //   vae/         = the FLUX.1 AutoencoderKL (16 latent ch, 8x spatial, no
    //     quant/post-quant conv, scalar shift 0.1159 / scale 0.3611) -- served
    //     by the same code as the FLUX.2 VAE at patch 1.
    // Scheduler: FlowMatchEulerDiscrete with the v1 logistic time shift
    // (do_shift, static seq_len 4096) -- and note its sigma convention is
    // INVERTED (0 = noise, 1 = clean). Base/Edit run 25-50 steps at CFG
    // 2.0-5.0; the Turbo pair runs 4 DMD steps at CFG 1.0.
    {.family = "Boogu-Image", .version = "0.1", .param_class = "10B",
     .variant = "Base bf16 (Boogu)",
     .hf_path = "Boogu/Boogu-Image-0.1-Base",
     .model_type = "boogu-image",
     .inputs = {"text"}, .outputs = {"image"},
     .files = kBooguFiles,
     .needs_tokenizer_json = false},
    {.family = "Boogu-Image", .version = "0.1", .param_class = "10B",
     .variant = "Turbo 4-step distilled bf16 (Boogu)",
     .hf_path = "Boogu/Boogu-Image-0.1-Turbo",
     .model_type = "boogu-image",
     .inputs = {"text"}, .outputs = {"image"},
     .files = kBooguFiles,
     .needs_tokenizer_json = false},
    {.family = "Boogu-Image", .version = "0.1-Edit", .param_class = "10B",
     .variant = "Edit bf16 (Boogu)",
     .hf_path = "Boogu/Boogu-Image-0.1-Edit",
     .model_type = "boogu-image-edit",
     .inputs = {"text", "image"}, .outputs = {"image"},
     .files = kBooguFiles,
     .needs_tokenizer_json = false},
    {.family = "Boogu-Image", .version = "0.1-Edit", .param_class = "10B",
     .variant = "Edit-Turbo 4-step distilled bf16 (Boogu)",
     .hf_path = "Boogu/Boogu-Image-0.1-Edit-Turbo",
     .model_type = "boogu-image-edit",
     .inputs = {"text", "image"}, .outputs = {"image"},
     .files = kBooguFiles,
     .needs_tokenizer_json = false},
    // ---- VOSR (image -> image, RESTORATION rather than generation) -----
    // VOSR 2.0 (PolyU / OPPO, CVPR 2026): a one-step, VISION-ONLY image
    // super-resolution model. It is the first entry here that conditions
    // on no text at all -- there is no prompt, no tokenizer and no text
    // encoder anywhere in it. What the DiT cross-attends to is a DINOv2
    // feature grid over the low-quality picture itself, which is why the
    // `diffusion-conditioner` on this family loads a vision tower and
    // nothing else. Sub-models:
    //   VOSR2/checkpoints/ = LightningDiT, 1.4B: 36 blocks at 1536 wide,
    //     24 heads x head_dim 64, patch 2, RMSNorm + qk-norm + SwiGLU,
    //     2D EVA-style RoPE whose positions are RESCALED into the 32x32
    //     grid it trained on rather than extrapolated. The patch
    //     projection reads 32 channels: the low-quality latent
    //     concatenated with the noise. Distilled to ONE flow step.
    //   Qwen-Image-vae-2d/ = the Qwen-Image VAE with its temporal axis
    //     removed (`AutoencoderKLQwenImage2D`) -- same 16 latent
    //     channels, same 8x spatial, same whitening statistics, one
    //     axis fewer on every conv. The stock 3D checkpoint decodes a
    //     single frame to the same numbers; this one just does not pay
    //     for the axis. Served by the same code either way.
    // The DINOv2 tower is NOT in this repo in a form anything here can
    // read (the release ships torch.hub's pickle); fetch the entry below.
    {.family = "VOSR", .version = "2.0", .param_class = "1.4B",
     .variant = "one-step fp32 (PolyU/OPPO)",
     .hf_path = "CSWRY/VOSR",
     .model_type = "vosr",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"VOSR2/args.json",
               "VOSR2/checkpoints/ema_model.safetensors",
               "Qwen-Image-vae-2d/config.json",
               "Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors"},
     .needs_tokenizer_json = false,
     .name = "VOSR-2.0"},
    // DINOv2 ViT-L/14 (Meta), the conditioner VOSR cross-attends to. A
    // SUPPLEMENT, not a model: it generates nothing on its own, and it
    // is listed apart from VOSR because the restorer's own repo ships it
    // only as a torch.hub pickle. These are the same weights in
    // safetensors, published by Meta.
    {.family = "DINOv2", .version = "1", .param_class = "L/14",
     .variant = "ViT-L/14 (Meta)",
     .hf_path = "facebook/dinov2-large",
     .model_type = "dinov2",
     .inputs = {"image"}, .outputs = {},
     .parent_model_type = "vosr",
     .files = {"config.json", "model.safetensors",
               "preprocessor_config.json"},
     .needs_tokenizer_json = false},
    // ---- Kandinsky ImageSR (image -> image, one step) ---------------------
    // Kandinsky ImageSR 2.0 (kandinskylab; MIT, its VAE FLUX.1-schnell's,
    // Apache-2.0): image restoration at x1 and upscaling at x2 / x4 -- a
    // Kandinsky 5 DiT (3.96B, bf16) retrained into a one-step restorer
    // over FLUX.1's VAE, its text encoder, time embedding and cross-
    // attention baked into tables for 26 timesteps. Run by the
    // kandinsky-image-sr stage on 1024 px tiles. The GGUF, INT8 ConvRot and
    // W4A8 ConvRot repacks the card links are not catalogued (not run).
    {.family = "Kandinsky", .version = "ImageSR 2.0", .param_class = "4B",
     .variant = "one-step restorer, bf16",
     .hf_path = "kandinskylab/Kandinsky-ImageSR-2.0",
     .model_type = "kandinsky-image-sr",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"model_index.json", "SOURCE.json", "README.md",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors",
               "vae/config.json",
               "vae/diffusion_pytorch_model.safetensors"},
     .needs_tokenizer_json = false},
    // ---- ESRGAN (image -> image) ----------------------------------------
    // Kim2091/UltraSharp (CC-BY-NC-SA-4.0): a classic 4x RRDB, nearest
    // upsample, 23 blocks. esrgan-upscale runs it and any checkpoint of
    // that nearest layout. A pixel-shuffle upsampler is refused.
    {.family = "ESRGAN", .version = "4x", .param_class = "17M",
     .variant = "UltraSharp",
     .hf_path = "Kim2091/UltraSharp",
     .model_type = "esrgan",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"4x-UltraSharp.safetensors"},
     .needs_tokenizer_json = false},
    // ---- TRELLIS.2 (image -> textured mesh) ----------------------------
    // microsoft/TRELLIS.2-4B (MIT): a sparse structure, then shape and
    // texture latents on it (flow DiTs over voxels), decoded by sparse
    // UNets to a flexible dual grid and its mesh. generate-mesh runs it,
    // with two companions catalogued below: TRELLIS-image-large's
    // sparse-structure decoder (one file of that repo) and the DINOv3
    // encoder (gated: accept its license on Hugging Face first).
    {.family = "TRELLIS", .version = "2", .param_class = "4B",
     .variant = "image to 3D, PBR",
     .hf_path = "microsoft/TRELLIS.2-4B",
     .model_type = "trellis2",
     .inputs = {"image"}, .outputs = {"mesh"},
     .files = {"pipeline.json", "README.md",
               "ckpts/ss_flow_img_dit_1_3B_64_bf16.json",
               "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
               "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json",
               "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
               "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json",
               "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
               "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json",
               "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
               "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json",
               "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
               "ckpts/shape_dec_next_dc_f16c32_fp16.json",
               "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
               "ckpts/tex_dec_next_dc_f16c32_fp16.json",
               "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"},
     .needs_tokenizer_json = false},
    // ---- TripoSplat (image -> 3D Gaussians) ----------------------------
    // VAST-AI/TripoSplat (MIT): a cut-out picture to a cloud of 32,768 ..
    // 262,144 3-D Gaussians -- DINOv3 ViT-H+ and FLUX.2's VAE condition a
    // flow model over an 8192-token latent, which an octree decoder turns
    // into Gaussians. generate-gaussians runs it. The repo's BiRefNet
    // (background removal) and its unused VAE encoder are not fetched:
    // hand the stage an RGBA picture, or a mask.
    {.family = "TripoSplat", .version = "1", .param_class = "1.6B",
     .variant = "image to 3D Gaussians",
     .hf_path = "VAST-AI/TripoSplat",
     .model_type = "triposplat",
     .inputs = {"image"}, .outputs = {"gaussians"},
     .files = {"README.md",
               "diffusion_models/triposplat_fp16.safetensors",
               "vae/triposplat_vae_decoder_fp16.safetensors",
               "vae/flux2-vae.safetensors",
               "clip_vision/dino_v3_vit_h.safetensors"},
     .needs_tokenizer_json = false},
    // ---- NoPo4D (unposed multi-view video -> 4-D Gaussians) -------------
    // bralani01/nopo4d (MIT): Depth Anything 3 Large fine-tuned with a
    // time token, a motion encoder and velocity / Gaussian heads; C
    // cameras x F frames in (camera-major), one moving Gaussian a pixel
    // out, fused by voxel. generate-gaussians runs it
    // (`nopo4d-model-config`).
    {.family = "NoPo4D", .version = "1", .param_class = "0.68B",
     .variant = "unposed multi-view video to 4-D Gaussians (MIT)",
     .hf_path = "bralani01/nopo4d",
     .model_type = "nopo4d",
     .inputs = {"image"}, .outputs = {"gaussians"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    // ---- Depth Anything 3 (views -> depth, cameras, 3D Gaussians) ------
    // depth-anything/DA3-* (ByteDance Seed): one DINOv2 ViT over any
    // number of views, its blocks alternating within a view and across
    // all, a dual DPT head (depth + confidence), a camera head (each
    // view's pose and field of view) and, on the Giants, a Gaussian head
    // (one 3-D Gaussian a pixel). Given cameras condition it. The Giants
    // are CC BY-NC 4.0, Base and Small Apache-2.0. generate-gaussians runs
    // the Giants (`depth-anything-3-model-config`). The -1.1 checkpoints
    // are the release's retrained ones (prefer them). The mono and
    // metric models (Apache-2.0) are one picture's depth through a plain
    // DPT head with a sky branch, no cameras: depth-estimate runs them
    // (metric: metres from a given focal length). Not fetched: the nested
    // model (any-view + metric in one file).
    {.family = "Depth Anything", .version = "3", .param_class = "1.15B",
     .variant = "Giant 1.1: depth, cameras, 3D Gaussians (CC BY-NC)",
     .hf_path = "depth-anything/DA3-GIANT-1.1",
     .model_type = "depth-anything-3",
     .inputs = {"image"}, .outputs = {"image", "gaussians"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    {.family = "Depth Anything", .version = "3", .param_class = "1.15B",
     .variant = "Giant (first release): depth, cameras, 3D Gaussians "
                "(CC BY-NC)",
     .hf_path = "depth-anything/DA3-GIANT",
     .model_type = "depth-anything-3",
     .inputs = {"image"}, .outputs = {"image", "gaussians"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    {.family = "Depth Anything", .version = "3", .param_class = "0.35B",
     .variant = "Large 1.1: depth, cameras (CC BY-NC)",
     .hf_path = "depth-anything/DA3-LARGE-1.1",
     .model_type = "depth-anything-3",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    {.family = "Depth Anything", .version = "3", .param_class = "0.12B",
     .variant = "Base: depth, cameras (Apache-2.0)",
     .hf_path = "depth-anything/DA3-BASE",
     .model_type = "depth-anything-3",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    {.family = "Depth Anything", .version = "3", .param_class = "0.08B",
     .variant = "Small: depth, cameras (Apache-2.0)",
     .hf_path = "depth-anything/DA3-SMALL",
     .model_type = "depth-anything-3",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    {.family = "Depth Anything", .version = "3", .param_class = "0.35B",
     .variant = "Mono Large: one picture's relative depth, sky "
                "(Apache-2.0)",
     .hf_path = "depth-anything/DA3MONO-LARGE",
     .model_type = "depth-anything-3",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    {.family = "Depth Anything", .version = "3", .param_class = "0.35B",
     .variant = "Metric Large: one picture's depth in metres from its "
                "focal length, sky (Apache-2.0)",
     .hf_path = "depth-anything/DA3METRIC-LARGE",
     .model_type = "depth-anything-3",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"config.json", "model.safetensors", "README.md"},
     .needs_tokenizer_json = false},
    // TencentARC/Pixal3D (MIT, SIGGRAPH 2026): TRELLIS.2's cascade on
    // POSED VIEWS -- each voxel conditioned on its own feature lifted out
    // of the pictures (DINOv3's patch map and NAF's upsampling of it at
    // the voxel's projection). Its multi-view checkpoints (*_mv), its own
    // sparse-structure decoder and TRELLIS.2's shape / texture decoders
    // (the same files); generate-mesh reads the views from a
    // transforms.json (`views`). NAF's weights (valeoai/NAF, Apache-2.0)
    // are a GitHub release, not on Hugging Face: fetch naf_release.pth
    // into <models>/valeoai/NAF by hand. The single-view checkpoints in
    // the repo are not run.
    {.family = "Pixal3D", .version = "MV", .param_class = "4B",
     .variant = "posed views to 3D, PBR",
     .hf_path = "TencentARC/Pixal3D",
     .model_type = "pixal3d",
     .inputs = {"image"}, .outputs = {"mesh"},
     .files = {"pipeline_mv.json", "README.md", "LICENSE", "NOTICE",
               "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.json",
               "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.safetensors",
               "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.json",
               "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.safetensors",
               "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.json",
               "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.safetensors",
               "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.json",
               "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv"
               ".safetensors",
               "ckpts/ss_dec_conv3d_16l8_fp16.json",
               "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
               "ckpts/shape_dec_next_dc_f16c32_fp16.json",
               "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
               "ckpts/tex_dec_next_dc_f16c32_fp16.json",
               "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"},
     .needs_tokenizer_json = false},
    {.family = "TRELLIS", .version = "image-large", .param_class = "",
     .variant = "sparse-structure decoder (for TRELLIS.2)",
     .hf_path = "microsoft/TRELLIS-image-large",
     .model_type = "trellis2-ss-decoder",
     .inputs = {"latent"}, .outputs = {"mesh"},
     .files = {"ckpts/ss_dec_conv3d_16l8_fp16.json",
               "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"},
     .needs_tokenizer_json = false},
    {.family = "DINOv3", .version = "ViT-L/16", .param_class = "0.3B",
     .variant = "LVD-1689M (gated)",
     .hf_path = "facebook/dinov3-vitl16-pretrain-lvd1689m",
     .model_type = "dinov3",
     .inputs = {"image"}, .outputs = {"embedding"},
     .files = {"config.json", "preprocessor_config.json", "LICENSE.md",
               "README.md", "model.safetensors"},
     .needs_tokenizer_json = false},
    // ---- Depth Pro 2 (image / video -> metric depth) -------------------
    // Apple's Depth Pro 2 (apple-amlr: research use only, not
    // commercial): metric depth of a picture or a video at its own size --
    // a DINOv3 ViT over a 1/32 grid, its cross-frame blocks attending a
    // clip's frames together, the taps fused back up to full size -- with
    // a separate field-of-view estimator for the focal length metres need
    // when neither the caller nor the EXIF gives it. Four sizes of one
    // layout; the depth-estimate stage runs them (configured by a
    // depth-pro2-model-config source), F32 safetensors read as f16.
    {.family = "Depth Pro", .version = "2", .param_class = "21M",
     .variant = "S, fastest (ViT-S/16)",
     .hf_path = "apple/DepthPro2-S",
     .model_type = "depth-pro2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"config.json", "model.safetensors", "README.md", "LICENSE"},
     .needs_tokenizer_json = false},
    {.family = "Depth Pro", .version = "2", .param_class = "86M",
     .variant = "B (ViT-B/16)",
     .hf_path = "apple/DepthPro2-B",
     .model_type = "depth-pro2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"config.json", "model.safetensors", "README.md", "LICENSE"},
     .needs_tokenizer_json = false},
    {.family = "Depth Pro", .version = "2", .param_class = "0.3B",
     .variant = "L (ViT-L/16)",
     .hf_path = "apple/DepthPro2-L",
     .model_type = "depth-pro2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"config.json", "model.safetensors", "README.md", "LICENSE"},
     .needs_tokenizer_json = false},
    {.family = "Depth Pro", .version = "2", .param_class = "0.8B",
     .variant = "H+, most accurate (ViT-H+/16, SwiGLU)",
     .hf_path = "apple/DepthPro2-H",
     .model_type = "depth-pro2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"config.json", "model.safetensors", "README.md", "LICENSE"},
     .needs_tokenizer_json = false},
    // The focal-length estimator (a ViT-S field-of-view regressor): an
    // ATTACHMENT to any size, which the stage finds beside it.
    {.family = "Depth Pro", .version = "2", .param_class = "21M",
     .variant = "focal-length estimator",
     .hf_path = "apple/DepthPro2-focal",
     .model_type = "depth-pro2",
     .inputs = {"image"}, .outputs = {},
     .parent_model_type = "depth-pro2",
     .files = {"config.json", "model.safetensors", "README.md", "LICENSE"},
     .needs_tokenizer_json = false},
    // ---- Sapiens pose (image -> keypoints) ----------------------------
    // Meta's Sapiens (CC BY-NC 4.0): a ViT pretrained on 300M human
    // pictures, fine-tuned for TOP-DOWN pose -- each person's 1024 x 768
    // crop to heatmaps, decoded by DARK-UDP. The pose-estimate stage runs
    // them (configured by a sapiens-pose-model-config source), the .pth
    // read in place. Meta publishes the Goliath heads (308 keypoints:
    // body, hands, face) of 0.3B, 0.6B and 1B; the COCO (17) and
    // COCO-WholeBody (133) heads, and every 2B, sit in a GATED mirror
    // (accept its terms on HuggingFace first), a record a file.
    {.family = "Sapiens", .version = "pose", .param_class = "0.3B",
     .variant = "Goliath, 308 keypoints",
     .hf_path = "facebook/sapiens-pose-0.3b",
     .model_type = "sapiens-pose",
     .inputs = {"image", "video"}, .outputs = {"pose"},
     .files = {"README.md", "sapiens_0.3b_goliath_best_goliath_AP_573.pth"},
     .needs_tokenizer_json = false},
    {.family = "Sapiens", .version = "pose", .param_class = "0.6B",
     .variant = "Goliath, 308 keypoints",
     .hf_path = "facebook/sapiens-pose-0.6b",
     .model_type = "sapiens-pose",
     .inputs = {"image", "video"}, .outputs = {"pose"},
     .files = {"README.md", "sapiens_0.6b_goliath_best_goliath_AP_609.pth"},
     .needs_tokenizer_json = false},
    {.family = "Sapiens", .version = "pose", .param_class = "1B",
     .variant = "Goliath, 308 keypoints",
     .hf_path = "facebook/sapiens-pose-1b",
     .model_type = "sapiens-pose",
     .inputs = {"image", "video"}, .outputs = {"pose"},
     .files = {"README.md", "sapiens_1b_goliath_best_goliath_AP_639.pth"},
     .needs_tokenizer_json = false},
#define VPIPE_SAPIENS_GATED_(size, head, file, alias)                       \
  {.family = "Sapiens", .version = "pose", .param_class = size,            \
   .variant = head " (gated mirror)",                                      \
   .hf_path = "noahcao/sapiens-pose-coco", .model_type = "sapiens-pose",   \
   .inputs = {"image", "video"}, .outputs = {"pose"},                      \
   .files = {"sapiens_host/pose/checkpoints/" file},                       \
   .needs_tokenizer_json = false,                                          \
   .extra = local_subdir_aliases_extra_(                                   \
       "sapiens_host/pose/checkpoints/" file, {alias}),                    \
   .name = "noahcao/sapiens-pose-coco-" alias}
    VPIPE_SAPIENS_GATED_("2B", "COCO, 17 keypoints",
                         "sapiens_2b/sapiens_2b_coco_best_coco_AP_822.pth",
                         "2b-coco"),
    VPIPE_SAPIENS_GATED_("2B", "COCO-WholeBody, 133 keypoints",
                         "sapiens_2b/sapiens_2b_coco_wholebody_best_"
                         "coco_wholebody_AP_745.pth",
                         "2b-coco-wholebody"),
    VPIPE_SAPIENS_GATED_("1B", "COCO, 17 keypoints",
                         "sapiens_1b/sapiens_1b_coco_best_coco_AP_821.pth",
                         "1b-coco"),
    VPIPE_SAPIENS_GATED_("1B", "COCO-WholeBody, 133 keypoints",
                         "sapiens_1b/sapiens_1b_coco_wholebody_best_"
                         "coco_wholebody_AP_727.pth",
                         "1b-coco-wholebody"),
#undef VPIPE_SAPIENS_GATED_
    // ---- Sapiens 2 (image -> keypoints / surface normals / matte) -------
    // Meta's Sapiens 2 (the Sapiens2 License: research and commercial use
    // with restrictions -- no surveillance, biometric identification or
    // re-identification; read it before use): a ViT on human pictures
    // (cls + storage tokens, a 2-D RoPE, grouped-query attention), each
    // checkpoint one head. The pose heads (308 Goliath keypoints) run in
    // pose-estimate as the Sapiens pose family; the normal heads in
    // normal-estimate; the matting head (1B alone) in segment. Each repo
    // carries the checkpoint twice (its own name and HF's
    // model.safetensors, the same bytes): one is fetched.
#define VPIPE_SAPIENS2_(task, size, sz, type, out, what)                     \
  {.family = "Sapiens", .version = "2 " task, .param_class = size,          \
   .variant = what,                                                         \
   .hf_path = "facebook/sapiens2-" task "-" sz, .model_type = type,         \
   .inputs = {"image", "video"}, .outputs = {out},                          \
   .files = {"README.md", "config.json",                                    \
             "sapiens2_" sz "_" task ".safetensors"},                       \
   .needs_tokenizer_json = false}
    VPIPE_SAPIENS2_("pose", "0.4B", "0.4b", "sapiens-pose", "pose",
                    "Goliath, 308 keypoints"),
    VPIPE_SAPIENS2_("pose", "0.8B", "0.8b", "sapiens-pose", "pose",
                    "Goliath, 308 keypoints"),
    VPIPE_SAPIENS2_("pose", "1B", "1b", "sapiens-pose", "pose",
                    "Goliath, 308 keypoints"),
    VPIPE_SAPIENS2_("pose", "5B", "5b", "sapiens-pose", "pose",
                    "Goliath, 308 keypoints"),
    VPIPE_SAPIENS2_("normal", "0.4B", "0.4b", "sapiens2-normal",
                    "normals", "surface normals"),
    VPIPE_SAPIENS2_("normal", "0.8B", "0.8b", "sapiens2-normal",
                    "normals", "surface normals"),
    VPIPE_SAPIENS2_("normal", "1B", "1b", "sapiens2-normal",
                    "normals", "surface normals"),
    VPIPE_SAPIENS2_("normal", "5B", "5b", "sapiens2-normal",
                    "normals", "surface normals"),
    VPIPE_SAPIENS2_("matting", "1B", "1b", "sapiens2-matting", "mask",
                    "human matting (alpha and foreground)"),
#undef VPIPE_SAPIENS2_
    // ---- SAM 3 (image + text -> masks) ----------------------------------
    // Meta's Segment Anything 3 (the SAM License; GATED: accept its terms
    // on the Hub first): promptable concept segmentation -- a picture and
    // a short noun phrase, every instance of it as a mask, a box and a
    // score. The segment stage runs the checkpoint's detector (a 32-layer
    // ViT, CLIP's text tower, a DETR encoder / decoder and a mask
    // decoder); the video tracker in the same file is not read.
    {.family = "SAM", .version = "3", .param_class = "0.8B",
     .variant = "detector: a text prompt's instances",
     .hf_path = "facebook/sam3", .model_type = "sam3",
     .inputs = {"image", "video"}, .outputs = {"mask"},
     .files = {"README.md", "LICENSE", "config.json",
               "processor_config.json", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json",
               "vocab.json", "merges.txt", "model.safetensors"},
     .needs_tokenizer_json = false},
    // ---- RTMW (image -> keypoints) -------------------------------------
    // OpenMMLab's RTMW (mmpose, Apache-2.0): whole-body RTMPose -- each
    // person's crop through a CSPNeXt backbone, a PAFPN neck and a
    // GAU-refined SimCC head to 133 COCO-WholeBody keypoints. akore's
    // repacks of the released .pth as safetensors with an mmpose-style
    // config.json (model_type "rtmw"). The pose-estimate stage runs them
    // on the GPU end to end (configured by an rtmw-pose-model-config
    // source); m / l / x by width, 256x192 or 384x288 crops.
#define VPIPE_RTMW_(size, input, cls)                                      \
  {.family = "RTMW", .version = "COCO-WholeBody", .param_class = cls,      \
   .variant = "RTMW-" size " " input ", 133 keypoints",                    \
   .hf_path = "akore/rtmw-" size "-" input, .model_type = "rtmw",          \
   .inputs = {"image", "video"}, .outputs = {"pose"},                      \
   .files = {"config.json", "model.safetensors", "README.md"},             \
   .needs_tokenizer_json = false}
    VPIPE_RTMW_("m", "256x192", "32M"),
    VPIPE_RTMW_("l", "256x192", "57M"),
    VPIPE_RTMW_("x", "256x192", "92M"),
    VPIPE_RTMW_("l", "384x288", "57M"),
    VPIPE_RTMW_("x", "384x288", "92M"),
#undef VPIPE_RTMW_
    // ---- PersonViT (image -> person identities) -----------------------
    // hustvl/personvit (Apache-2.0): a ViT self-supervised on LUPerson's
    // millions of person crops, fine-tuned for re-identification on one
    // dataset each (TransReID's recipe) -- a person's 256 x 128 crop to
    // one appearance feature. The person-reid stage runs them and keeps a
    // gallery of identities. lakeAGI's repository holds every dataset and
    // size as a folder (one .pth beside its training log): a record a
    // folder. MSMT17 is the largest and most varied (4101 people, 15
    // cameras, indoor and outdoor); Market-1501 / DukeMTMC are single
    // campuses, Occluded-Duke trained for people half hidden.
#define VPIPE_PERSONVIT_(data, title, arch, cls, epoch, alias)            \
  {.family = "PersonViT", .version = "ReID", .param_class = cls,           \
   .variant = title ", " arch,                                             \
   .hf_path = "lakeAGI/PersonViTReID", .model_type = "person-reid",        \
   .inputs = {"image", "video"}, .outputs = {"identity"},                  \
   .files = {data "." alias ".lup.256x128.wopt.csk.4-8.ar.375.n8." epoch   \
             "/transformer_120.pth",                                       \
             data "." alias ".lup.256x128.wopt.csk.4-8.ar.375.n8." epoch   \
             "/train_log.txt"},                                            \
   .needs_tokenizer_json = false,                                          \
   .extra = local_subdir_aliases_extra_(                                   \
       data "." alias ".lup.256x128.wopt.csk.4-8.ar.375.n8." epoch,        \
       {data "-" alias}),                                                  \
   .name = "lakeAGI/PersonViTReID-" data "-" alias}
    VPIPE_PERSONVIT_("msmt", "MSMT17", "ViT-B/16", "86M", "e0260", "vitb"),
    VPIPE_PERSONVIT_("msmt", "MSMT17", "ViT-S/16", "22M", "e0220", "vits"),
    VPIPE_PERSONVIT_("market", "Market-1501", "ViT-B/16", "86M", "e0260",
                     "vitb"),
    VPIPE_PERSONVIT_("market", "Market-1501", "ViT-S/16", "22M", "e0220",
                     "vits"),
    VPIPE_PERSONVIT_("duke", "DukeMTMC-reID", "ViT-B/16", "86M", "e0260",
                     "vitb"),
    VPIPE_PERSONVIT_("duke", "DukeMTMC-reID", "ViT-S/16", "22M", "e0220",
                     "vits"),
    VPIPE_PERSONVIT_("occ_duke", "Occluded-Duke", "ViT-B/16", "86M",
                     "e0260", "vitb"),
    VPIPE_PERSONVIT_("occ_duke", "Occluded-Duke", "ViT-S/16", "22M",
                     "e0220", "vits"),
#undef VPIPE_PERSONVIT_
    // ---- FlashVSR (video -> video, streaming RESTORATION) -------------
    // FlashVSR-v1.1 (OpenImagingLab, arXiv 2510.12747): one-step streaming
    // 4x video super-resolution. Like VOSR it conditions on no text -- its
    // context is a constant the checkpoint carries -- and unlike VOSR it
    // runs on VIDEO, a chunk at a time against a key/value window.
    //   diffusion_pytorch_model_streaming_dmd.safetensors = the denoiser,
    //     Wan 2.1-T2V-1.3B tensor for tensor (30 blocks at 1536, 12 x 128
    //     heads), with block-sparse attention over (2,8,8) windows.
    //   LQ_proj_in.ckpt = the learned causal source projection, which
    //     reads the upscaled clip in PIXELS (the flashvsr-src-encoder
    //     stage runs it).
    //   Wan2.1_VAE.pth  = the Wan 2.1 VAE, natively named, no config.
    //   TCDecoder.ckpt  = the reference's TINY decoder, a TAEHV decoder
    //     that reads the source beside the latent (189 MB); vae-decode
    //     runs it where the source encoder's `decoder` asks.
    // Four of those are torch.save() files, READ IN PLACE: they map as
    // shards (shared/torch-zip.h), so nothing is converted.
    //
    // THE CONTEXT IS NOT ON THE MODEL PAGE. The reference keeps it in its
    // GitHub repo (examples/WanVSR/prompt_tensor/posi_prompt.pth), and a
    // companion can only name a HuggingFace repo -- so it comes from
    // deAPI-ai's copy of v1.1, which is BYTE-IDENTICAL to GitHub's
    // (sha256 4601107a11e4e11a...) as of 2026-09-12. 4 MB.
    {.family = "FlashVSR", .version = "1.1", .param_class = "1.3B",
     .variant = "one-step streaming 4x (OpenImagingLab)",
     .hf_path = "JunhaoZhuang/FlashVSR-v1.1",
     .model_type = "flashvsr",
     .inputs = {"video"}, .outputs = {"video"},
     .files = {"config.json", "model_index.json",
               "diffusion_pytorch_model_streaming_dmd.safetensors",
               "LQ_proj_in.ckpt", "Wan2.1_VAE.pth", "TCDecoder.ckpt"},
     .companion_files = {{.repo = "deAPI-ai/flashvsr-v1-1",
                          .file = "posi_prompt.pth",
                          .dest = "posi_prompt.pth"}},
     .needs_tokenizer_json = false},
    // FlashVSR+ (OpenImagingLab, arXiv 2610.17552; Apache-2.0): v1.1's
    // successor, the SAME Wan 2.1-T2V-1.3B transformer and source
    // projection retrained (RY-DMD), streamed four latent frames a chunk.
    // One repository publishes two variants as FOLDERS -- turbo/ and
    // base/, each a dit.safetensors and an lq_proj_in.safetensors, F32 --
    // around the Wan2.1_VAE.pth they share (byte-identical to v1.1's).
    // They are the same tensors and differ only in how the stack is
    // driven: Turbo's "hybrid attention" runs 25 of its 30 layers on a
    // 3x3 band with one window kept, which is the variant's whole point
    // and something no tensor says. So each entry registers the FOLDER
    // (`local_subdir`): the folder is the model, and the family reads the
    // variant off its name.
    //
    // The context is not in this repository either: the reference keeps
    // it in its GitHub repo (prompt_tensor/posi_prompt.pth), and it is
    // BYTE-IDENTICAL to v1.1's (sha256 4601107a11e4e11a..., checked
    // 2026-10-15), so it comes from the same companion. TCDecoder.ckpt,
    // the reference's DEFAULT decoder (the Wan VAE is its documented
    // alternative), sits at the root beside the VAE, byte-identical to
    // v1.1's (sha256 e224bdcf2f52745c..., checked 2026-10-16).
    {.family = "FlashVSR+", .version = "1.0", .param_class = "1.3B",
     .variant = "Turbo, hybrid attention (OpenImagingLab)",
     .hf_path = "ruchangyao/FlashVSR_plus",
     .model_type = "flashvsr",
     .inputs = {"video"}, .outputs = {"video"},
     .files = {"config.json", "turbo/dit.safetensors",
               "turbo/lq_proj_in.safetensors", "Wan2.1_VAE.pth",
               "TCDecoder.ckpt"},
     .companion_files = {{.repo = "deAPI-ai/flashvsr-v1-1",
                          .file = "posi_prompt.pth",
                          .dest = "posi_prompt.pth"}},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("turbo"),
     .name = "ruchangyao/FlashVSR_plus-turbo"},
    {.family = "FlashVSR+", .version = "1.0", .param_class = "1.3B",
     .variant = "Base, sparse attention (OpenImagingLab)",
     .hf_path = "ruchangyao/FlashVSR_plus",
     .model_type = "flashvsr",
     .inputs = {"video"}, .outputs = {"video"},
     .files = {"config.json", "base/dit.safetensors",
               "base/lq_proj_in.safetensors", "Wan2.1_VAE.pth",
               "TCDecoder.ckpt"},
     .companion_files = {{.repo = "deAPI-ai/flashvsr-v1-1",
                          .file = "posi_prompt.pth",
                          .dest = "posi_prompt.pth"}},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("base"),
     .name = "ruchangyao/FlashVSR_plus-base"},
    // MAGI-2 (sand-ai; the MAGI Model Community License v1.0 since
    // 2026-12-29 -- non-commercial, see docs/MAGI2.md): text- and
    // image-to-video WITH its soundtrack, by a 482B audio + video MoE
    // DiT (16 heads x 256 experts top-8, mHC streams; 965 GB bf16 in 41
    // shards, its shapes read off the tensors) and audio_latent_stats
    // beside it. Its other parts are
    // their authors' repos, found beside it in the models directory:
    // Qwen3.5-27B (the text encoder), MAGI-2-TurboVAED (the video
    // decoder), EAR_VAE (the soundtrack's decoder) and the Wan2.2 VAE's
    // encoder (an image-to-video first frame). The generate-video family
    // "magi2-base" (generative-models/magi2/magi2-base-family.cc).
    {.family = "MAGI-2", .version = "base", .param_class = "482B",
     .variant = "release (sand-ai)",
     .hf_path = "sand-ai/MAGI-2",
     .model_type = "magi2-base",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"README.md", "LICENSE", "NOTICE",
               "audio_latent_stats.safetensors",
               "model.safetensors.index.json",
               "model-00001-of-00041.safetensors",
               "model-00002-of-00041.safetensors",
               "model-00003-of-00041.safetensors",
               "model-00004-of-00041.safetensors",
               "model-00005-of-00041.safetensors",
               "model-00006-of-00041.safetensors",
               "model-00007-of-00041.safetensors",
               "model-00008-of-00041.safetensors",
               "model-00009-of-00041.safetensors",
               "model-00010-of-00041.safetensors",
               "model-00011-of-00041.safetensors",
               "model-00012-of-00041.safetensors",
               "model-00013-of-00041.safetensors",
               "model-00014-of-00041.safetensors",
               "model-00015-of-00041.safetensors",
               "model-00016-of-00041.safetensors",
               "model-00017-of-00041.safetensors",
               "model-00018-of-00041.safetensors",
               "model-00019-of-00041.safetensors",
               "model-00020-of-00041.safetensors",
               "model-00021-of-00041.safetensors",
               "model-00022-of-00041.safetensors",
               "model-00023-of-00041.safetensors",
               "model-00024-of-00041.safetensors",
               "model-00025-of-00041.safetensors",
               "model-00026-of-00041.safetensors",
               "model-00027-of-00041.safetensors",
               "model-00028-of-00041.safetensors",
               "model-00029-of-00041.safetensors",
               "model-00030-of-00041.safetensors",
               "model-00031-of-00041.safetensors",
               "model-00032-of-00041.safetensors",
               "model-00033-of-00041.safetensors",
               "model-00034-of-00041.safetensors",
               "model-00035-of-00041.safetensors",
               "model-00036-of-00041.safetensors",
               "model-00037-of-00041.safetensors",
               "model-00038-of-00041.safetensors",
               "model-00039-of-00041.safetensors",
               "model-00040-of-00041.safetensors",
               "model-00041-of-00041.safetensors"},
     .needs_tokenizer_json = false,
     .extra = variant_aliases_extra_({"release"})},
    // MAGI-2's FRAME: the release's files WITHOUT its 41 shards (the
    // index names them; none is fetched) -- what a root needs to read as
    // MAGI-2's base model when the DiT is given apart (the model config's
    // `dit_dir`: a community pack, a ComfyUI save, a fine-tune), its
    // soundtrack statistics and licence beside it. A frame with no DiT
    // given is refused at load by name. Fetched into the release's folder,
    // so fetching the release later completes it.
    {.family = "MAGI-2", .version = "base", .param_class = "482B",
     .variant = "frame, no DiT (sand-ai)",
     .hf_path = "sand-ai/MAGI-2",
     .model_type = "magi2-base",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"README.md", "LICENSE", "NOTICE",
               "audio_latent_stats.safetensors",
               "model.safetensors.index.json"},
     .needs_tokenizer_json = false,
     .extra = variant_aliases_extra_({"frame"}),
     .name = "sand-ai/MAGI-2-frame"},
    // MAGI-2 as the community's ComfyUI packs (mesmertech; Derivative
    // Models of sand-ai/MAGI-2 under its MAGI Model Community License
    // v1.0, LICENSE and NOTICE in each): the trunk's projections and the
    // routed experts in one ComfyUI form each, every other tensor as the
    // release stores it. Read as stored (generative-models/magi2) and
    // widened per call / a head group at a time; the release's other
    // parts (text encoder, decoders) are found beside them as for
    // sand-ai/MAGI-2.
    // int8_tensorwise ConvRot (an F32 scale a row), 486 GB.
    {.family = "MAGI-2", .version = "base", .param_class = "482B",
     .variant = "int8 ConvRot (mesmertech)",
     .hf_path = "mesmertech/MAGI-2-INT8-ConvRot",
     .model_type = "magi2-base",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"README.md", "LICENSE", "NOTICE", "SHA256SUMS",
               "audio_latent_stats.safetensors",
               "model.safetensors.index.json",
               "model-00001-of-00041.safetensors",
               "model-00002-of-00041.safetensors",
               "model-00003-of-00041.safetensors",
               "model-00004-of-00041.safetensors",
               "model-00005-of-00041.safetensors",
               "model-00006-of-00041.safetensors",
               "model-00007-of-00041.safetensors",
               "model-00008-of-00041.safetensors",
               "model-00009-of-00041.safetensors",
               "model-00010-of-00041.safetensors",
               "model-00011-of-00041.safetensors",
               "model-00012-of-00041.safetensors",
               "model-00013-of-00041.safetensors",
               "model-00014-of-00041.safetensors",
               "model-00015-of-00041.safetensors",
               "model-00016-of-00041.safetensors",
               "model-00017-of-00041.safetensors",
               "model-00018-of-00041.safetensors",
               "model-00019-of-00041.safetensors",
               "model-00020-of-00041.safetensors",
               "model-00021-of-00041.safetensors",
               "model-00022-of-00041.safetensors",
               "model-00023-of-00041.safetensors",
               "model-00024-of-00041.safetensors",
               "model-00025-of-00041.safetensors",
               "model-00026-of-00041.safetensors",
               "model-00027-of-00041.safetensors",
               "model-00028-of-00041.safetensors",
               "model-00029-of-00041.safetensors",
               "model-00030-of-00041.safetensors",
               "model-00031-of-00041.safetensors",
               "model-00032-of-00041.safetensors",
               "model-00033-of-00041.safetensors",
               "model-00034-of-00041.safetensors",
               "model-00035-of-00041.safetensors",
               "model-00036-of-00041.safetensors",
               "model-00037-of-00041.safetensors",
               "model-00038-of-00041.safetensors",
               "model-00039-of-00041.safetensors",
               "model-00040-of-00041.safetensors",
               "model-00041-of-00041.safetensors"},
     .needs_tokenizer_json = false},
    // convrot_w4a4 (signed nibbles, an F32 scale a row), 245 GB.
    {.family = "MAGI-2", .version = "base", .param_class = "482B",
     .variant = "int4 ConvRot (mesmertech)",
     .hf_path = "mesmertech/MAGI-2-INT4-ConvRot",
     .model_type = "magi2-base",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"README.md", "LICENSE", "NOTICE", "SHA256SUMS",
               "audio_latent_stats.safetensors",
               "model.safetensors.index.json",
               "model-00001-of-00041.safetensors",
               "model-00002-of-00041.safetensors",
               "model-00003-of-00041.safetensors",
               "model-00004-of-00041.safetensors",
               "model-00005-of-00041.safetensors",
               "model-00006-of-00041.safetensors",
               "model-00007-of-00041.safetensors",
               "model-00008-of-00041.safetensors",
               "model-00009-of-00041.safetensors",
               "model-00010-of-00041.safetensors",
               "model-00011-of-00041.safetensors",
               "model-00012-of-00041.safetensors",
               "model-00013-of-00041.safetensors",
               "model-00014-of-00041.safetensors",
               "model-00015-of-00041.safetensors",
               "model-00016-of-00041.safetensors",
               "model-00017-of-00041.safetensors",
               "model-00018-of-00041.safetensors",
               "model-00019-of-00041.safetensors",
               "model-00020-of-00041.safetensors",
               "model-00021-of-00041.safetensors",
               "model-00022-of-00041.safetensors",
               "model-00023-of-00041.safetensors",
               "model-00024-of-00041.safetensors",
               "model-00025-of-00041.safetensors",
               "model-00026-of-00041.safetensors",
               "model-00027-of-00041.safetensors",
               "model-00028-of-00041.safetensors",
               "model-00029-of-00041.safetensors",
               "model-00030-of-00041.safetensors",
               "model-00031-of-00041.safetensors",
               "model-00032-of-00041.safetensors",
               "model-00033-of-00041.safetensors",
               "model-00034-of-00041.safetensors",
               "model-00035-of-00041.safetensors",
               "model-00036-of-00041.safetensors",
               "model-00037-of-00041.safetensors",
               "model-00038-of-00041.safetensors",
               "model-00039-of-00041.safetensors",
               "model-00040-of-00041.safetensors",
               "model-00041-of-00041.safetensors"},
     .needs_tokenizer_json = false},
    // asym_w4a8_int8 (codebook nibbles, E4M3 relative scales a 16, a
    // row's scale), 275 GB.
    {.family = "MAGI-2", .version = "base", .param_class = "482B",
     .variant = "W4A8 ConvRot (mesmertech)",
     .hf_path = "mesmertech/MAGI-2-W4A8-ConvRot",
     .model_type = "magi2-base",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"README.md", "LICENSE", "NOTICE", "SHA256SUMS",
               "audio_latent_stats.safetensors",
               "model.safetensors.index.json",
               "model-00001-of-00041.safetensors",
               "model-00002-of-00041.safetensors",
               "model-00003-of-00041.safetensors",
               "model-00004-of-00041.safetensors",
               "model-00005-of-00041.safetensors",
               "model-00006-of-00041.safetensors",
               "model-00007-of-00041.safetensors",
               "model-00008-of-00041.safetensors",
               "model-00009-of-00041.safetensors",
               "model-00010-of-00041.safetensors",
               "model-00011-of-00041.safetensors",
               "model-00012-of-00041.safetensors",
               "model-00013-of-00041.safetensors",
               "model-00014-of-00041.safetensors",
               "model-00015-of-00041.safetensors",
               "model-00016-of-00041.safetensors",
               "model-00017-of-00041.safetensors",
               "model-00018-of-00041.safetensors",
               "model-00019-of-00041.safetensors",
               "model-00020-of-00041.safetensors",
               "model-00021-of-00041.safetensors",
               "model-00022-of-00041.safetensors",
               "model-00023-of-00041.safetensors",
               "model-00024-of-00041.safetensors",
               "model-00025-of-00041.safetensors",
               "model-00026-of-00041.safetensors",
               "model-00027-of-00041.safetensors",
               "model-00028-of-00041.safetensors",
               "model-00029-of-00041.safetensors",
               "model-00030-of-00041.safetensors",
               "model-00031-of-00041.safetensors",
               "model-00032-of-00041.safetensors",
               "model-00033-of-00041.safetensors",
               "model-00034-of-00041.safetensors",
               "model-00035-of-00041.safetensors",
               "model-00036-of-00041.safetensors",
               "model-00037-of-00041.safetensors",
               "model-00038-of-00041.safetensors",
               "model-00039-of-00041.safetensors",
               "model-00040-of-00041.safetensors",
               "model-00041-of-00041.safetensors"},
     .needs_tokenizer_json = false},
    // nvfp4 (E2M1 nibbles, E4M3 block scales, an expert's scale_2), 272 GB.
    {.family = "MAGI-2", .version = "base", .param_class = "482B",
     .variant = "NVFP4 (mesmertech)",
     .hf_path = "mesmertech/MAGI-2-NVFP4",
     .model_type = "magi2-base",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"README.md", "LICENSE", "NOTICE", "SHA256SUMS",
               "audio_latent_stats.safetensors",
               "model.safetensors.index.json",
               "model-00001-of-00041.safetensors",
               "model-00002-of-00041.safetensors",
               "model-00003-of-00041.safetensors",
               "model-00004-of-00041.safetensors",
               "model-00005-of-00041.safetensors",
               "model-00006-of-00041.safetensors",
               "model-00007-of-00041.safetensors",
               "model-00008-of-00041.safetensors",
               "model-00009-of-00041.safetensors",
               "model-00010-of-00041.safetensors",
               "model-00011-of-00041.safetensors",
               "model-00012-of-00041.safetensors",
               "model-00013-of-00041.safetensors",
               "model-00014-of-00041.safetensors",
               "model-00015-of-00041.safetensors",
               "model-00016-of-00041.safetensors",
               "model-00017-of-00041.safetensors",
               "model-00018-of-00041.safetensors",
               "model-00019-of-00041.safetensors",
               "model-00020-of-00041.safetensors",
               "model-00021-of-00041.safetensors",
               "model-00022-of-00041.safetensors",
               "model-00023-of-00041.safetensors",
               "model-00024-of-00041.safetensors",
               "model-00025-of-00041.safetensors",
               "model-00026-of-00041.safetensors",
               "model-00027-of-00041.safetensors",
               "model-00028-of-00041.safetensors",
               "model-00029-of-00041.safetensors",
               "model-00030-of-00041.safetensors",
               "model-00031-of-00041.safetensors",
               "model-00032-of-00041.safetensors",
               "model-00033-of-00041.safetensors",
               "model-00034-of-00041.safetensors",
               "model-00035-of-00041.safetensors",
               "model-00036-of-00041.safetensors",
               "model-00037-of-00041.safetensors",
               "model-00038-of-00041.safetensors",
               "model-00039-of-00041.safetensors",
               "model-00040-of-00041.safetensors",
               "model-00041-of-00041.safetensors"},
     .needs_tokenizer_json = false},
    // MAGI-2's video decoder (sand-ai; the MAGI Model Community License
    // v1.0 since 2026-12-28): the preview's turbo decoder network as a
    // plain model.safetensors + config.json, 0.4 GB.
    {.family = "MAGI-2", .version = "base", .param_class = "TurboVAED",
     .variant = "turbo video decoder (sand-ai)",
     .hf_path = "sand-ai/MAGI-2-TurboVAED",
     .model_type = "magi2-turbo-vae",
     .inputs = {"video"}, .outputs = {},
     .parent_model_type = "magi2-base",
     .files = {"README.md", "LICENSE", "NOTICE", "config.json",
               "model.safetensors"},
     .needs_tokenizer_json = false},
    // MAGI-2's soundtrack decoder: earlab's EAR_VAE at 44.1 kHz (a
    // 2-layer rotary transformer, then an Oobleck decoder; one torch zip).
    {.family = "MAGI-2", .version = "base", .param_class = "EAR VAE",
     .variant = "44.1 kHz soundtrack decoder (earlab)",
     .hf_path = "earlab/EAR_VAE",
     .model_type = "magi2-ear-vae",
     .inputs = {"audio"}, .outputs = {},
     .parent_model_type = "magi2-base",
     .files = {"pretrained_weight/ear_vae_44k.pyt"},
     .needs_tokenizer_json = false},
    // MAGI-2's text encoder: Qwen3.5-27B (Qwen, Apache-2.0), its text
    // stack tapped at hidden_states[-3] (the vision tower and the MTP
    // head in the files are not read). 55.6 GB bf16.
    {.family = "MAGI-2", .version = "base", .param_class = "27B",
     .variant = "text encoder (Qwen3.5-27B)",
     .hf_path = "Qwen/Qwen3.5-27B",
     .model_type = "magi2-text-encoder",
     .inputs = {"text"}, .outputs = {},
     .parent_model_type = "magi2-base",
     .files = {"config.json", "tokenizer.json", "tokenizer_config.json",
               "chat_template.jinja", "vocab.json", "merges.txt",
               "preprocessor_config.json",
               "video_preprocessor_config.json",
               "model.safetensors.index.json",
               "model.safetensors-00001-of-00011.safetensors",
               "model.safetensors-00002-of-00011.safetensors",
               "model.safetensors-00003-of-00011.safetensors",
               "model.safetensors-00004-of-00011.safetensors",
               "model.safetensors-00005-of-00011.safetensors",
               "model.safetensors-00006-of-00011.safetensors",
               "model.safetensors-00007-of-00011.safetensors",
               "model.safetensors-00008-of-00011.safetensors",
               "model.safetensors-00009-of-00011.safetensors",
               "model.safetensors-00010-of-00011.safetensors",
               "model.safetensors-00011-of-00011.safetensors"},
     .needs_tokenizer_json = false},
    // MAGI-2-preview (sand-ai, Apache-2.0): text- and image-to-video WITH
    // its soundtrack, by a 114B multi-head-MoE DiT (preview/, 228 GB bf16
    // in 56 shards, no config -- its shapes are read off the tensors)
    // conditioned on Qwen3.5-27B (text_encoder/), decoded by a distilled
    // turbo decoder (turbo_vae/: a TRAINING STATE, its EMA the model) and
    // Stable Audio Open's autoencoder (stable-audio-open-1.0/, of which
    // only the decoder is read); the Wan2.2 VAE (vae/) encodes an
    // image-to-video picture, and refiner/ is the 1080p second stage. The
    // generate-video family "magi2" (generative-models/magi2/). 307 GB.
    {.family = "MAGI-2", .version = "preview", .param_class = "114B",
     .variant = "release (sand-ai)",
     .hf_path = "sand-ai/MAGI-2-preview",
     .model_type = "magi2",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"README.md", "preview/model-00001-of-00056.safetensors",
               "preview/model-00002-of-00056.safetensors",
               "preview/model-00003-of-00056.safetensors",
               "preview/model-00004-of-00056.safetensors",
               "preview/model-00005-of-00056.safetensors",
               "preview/model-00006-of-00056.safetensors",
               "preview/model-00007-of-00056.safetensors",
               "preview/model-00008-of-00056.safetensors",
               "preview/model-00009-of-00056.safetensors",
               "preview/model-00010-of-00056.safetensors",
               "preview/model-00011-of-00056.safetensors",
               "preview/model-00012-of-00056.safetensors",
               "preview/model-00013-of-00056.safetensors",
               "preview/model-00014-of-00056.safetensors",
               "preview/model-00015-of-00056.safetensors",
               "preview/model-00016-of-00056.safetensors",
               "preview/model-00017-of-00056.safetensors",
               "preview/model-00018-of-00056.safetensors",
               "preview/model-00019-of-00056.safetensors",
               "preview/model-00020-of-00056.safetensors",
               "preview/model-00021-of-00056.safetensors",
               "preview/model-00022-of-00056.safetensors",
               "preview/model-00023-of-00056.safetensors",
               "preview/model-00024-of-00056.safetensors",
               "preview/model-00025-of-00056.safetensors",
               "preview/model-00026-of-00056.safetensors",
               "preview/model-00027-of-00056.safetensors",
               "preview/model-00028-of-00056.safetensors",
               "preview/model-00029-of-00056.safetensors",
               "preview/model-00030-of-00056.safetensors",
               "preview/model-00031-of-00056.safetensors",
               "preview/model-00032-of-00056.safetensors",
               "preview/model-00033-of-00056.safetensors",
               "preview/model-00034-of-00056.safetensors",
               "preview/model-00035-of-00056.safetensors",
               "preview/model-00036-of-00056.safetensors",
               "preview/model-00037-of-00056.safetensors",
               "preview/model-00038-of-00056.safetensors",
               "preview/model-00039-of-00056.safetensors",
               "preview/model-00040-of-00056.safetensors",
               "preview/model-00041-of-00056.safetensors",
               "preview/model-00042-of-00056.safetensors",
               "preview/model-00043-of-00056.safetensors",
               "preview/model-00044-of-00056.safetensors",
               "preview/model-00045-of-00056.safetensors",
               "preview/model-00046-of-00056.safetensors",
               "preview/model-00047-of-00056.safetensors",
               "preview/model-00048-of-00056.safetensors",
               "preview/model-00049-of-00056.safetensors",
               "preview/model-00050-of-00056.safetensors",
               "preview/model-00051-of-00056.safetensors",
               "preview/model-00052-of-00056.safetensors",
               "preview/model-00053-of-00056.safetensors",
               "preview/model-00054-of-00056.safetensors",
               "preview/model-00055-of-00056.safetensors",
               "preview/model-00056-of-00056.safetensors",
               "preview/model.safetensors.index.json",
               "refiner/model-00001-of-00003.safetensors",
               "refiner/model-00002-of-00003.safetensors",
               "refiner/model-00003-of-00003.safetensors",
               "refiner/model.safetensors.index.json",
               "stable-audio-open-1.0/model.safetensors",
               "stable-audio-open-1.0/model.safetensors.md5",
               "stable-audio-open-1.0/model_config.json",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/merges.txt",
               "text_encoder/model.safetensors-00001-of-00011.safetensors",
               "text_encoder/model.safetensors-00002-of-00011.safetensors",
               "text_encoder/model.safetensors-00003-of-00011.safetensors",
               "text_encoder/model.safetensors-00004-of-00011.safetensors",
               "text_encoder/model.safetensors-00005-of-00011.safetensors",
               "text_encoder/model.safetensors-00006-of-00011.safetensors",
               "text_encoder/model.safetensors-00007-of-00011.safetensors",
               "text_encoder/model.safetensors-00008-of-00011.safetensors",
               "text_encoder/model.safetensors-00009-of-00011.safetensors",
               "text_encoder/model.safetensors-00010-of-00011.safetensors",
               "text_encoder/model.safetensors-00011-of-00011.safetensors",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/preprocessor_config.json",
               "text_encoder/tokenizer.json",
               "text_encoder/tokenizer_config.json",
               "text_encoder/video_preprocessor_config.json",
               "text_encoder/vocab.json",
               "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json",
               "turbo_vae/checkpoint.ckpt", "vae/Wan2.2_VAE.pth"},
     .needs_tokenizer_json = false,
     // The repo publishes its refiner alone too (below): `release` says
     // the whole of it.
     .extra = variant_aliases_extra_({"release"})},
    // MAGI-2-preview's REFINER alone (sand-ai, Apache-2.0): the 1080p
    // second stage, a dense 30-layer DiT (13 GB bf16), which MAGI-2 (the
    // base model) runs as an option after its own denoise
    // (magi2-model-config's refine keys; the base family finds it at
    // <models>/sand-ai/MAGI-2-preview/refiner). Registered as the folder.
    {.family = "MAGI-2", .version = "base", .param_class = "refiner",
     .variant = "1080p refiner, from MAGI-2-preview (sand-ai)",
     .hf_path = "sand-ai/MAGI-2-preview",
     .model_type = "magi2-refiner",
     .inputs = {"video"}, .outputs = {"video"},
     .parent_model_type = "magi2-base",
     .files = {"README.md", "refiner/model-00001-of-00003.safetensors",
               "refiner/model-00002-of-00003.safetensors",
               "refiner/model-00003-of-00003.safetensors",
               "refiner/model.safetensors.index.json"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("refiner", {"refiner"}),
     .name = "sand-ai/MAGI-2-preview-refiner"},
    // RelayVSR (kopperx, "Large-Small Model Collaboration for Efficient
    // Real-World Video Super-Resolution", arXiv 2609.37850; Apache-2.0):
    // streaming 4x video super-resolution by two models in relay -- a
    // Wan2.2-TI2V-5B-shaped DiT retrained to write a KEYFRAME latent in
    // one step every 15 frames (wan.safetensors, 10.1 GB bf16, its fixed
    // T5 context inside), and a 32M-parameter decoder turning every frame
    // into its 4x RGB frame between the two keyframes around it
    // (flash.safetensors, F32). No VAE, no text encoder. Each file carries
    // its architecture in its safetensors metadata (format refvsr-wan-v1
    // / refvsr-flash-v1). Run by the relayvsr-upscale stage.
    {.family = "RelayVSR", .version = "1.0", .param_class = "5B",
     .variant = "keyframe DiT + S decoder, EMA (kopperx)",
     .hf_path = "kopper/RelayVSR",
     .model_type = "relayvsr",
     .inputs = {"video"}, .outputs = {"video"},
     .files = {"wan.safetensors", "flash.safetensors", "LICENSE",
               "README.md"},
     .needs_tokenizer_json = false},
    // ComfyUI's repack of RelayVSR (Comfy-Org/RelayVSR; Apache-2.0): the
    // release's 4x pair and lightx2v's native 2x one (lightx2v/
    // RelayVSR_X2: the same two networks retrained for exact 2x -- the
    // keyframe DiT reads the frame pixel-unshuffled by 8, the decoder's
    // encoder strides once more), each keyframe DiT in ComfyUI's Wan names
    // with every block projection int8 ConvRot (5.2 GB against the
    // release's 10.1 bf16), each decoder ("flash VAE") the release's F32
    // file as it is (the x4 one byte-identical to kopper/RelayVSR's).
    // Both scales sit side by side in one repo, so each record pins its
    // pair and registers its keyframe DiT's FILE; relayvsr-upscale finds
    // the decoder in the sibling vae/.
    {.family = "RelayVSR", .version = "1.0", .param_class = "5B",
     .variant = "x2, int8 ConvRot (ComfyUI repack of lightx2v's X2)",
     .hf_path = "Comfy-Org/RelayVSR",
     .model_type = "relayvsr",
     .inputs = {"video"}, .outputs = {"video"},
     .files = {"diffusion_models/relayvsr_x2_lightx2v_int8_convrot."
               "safetensors",
               "vae/relayvsr_flash_vae_x2_fp32.safetensors", "README.md"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors"),
     .name = "Comfy-Org/RelayVSR-x2"},
    {.family = "RelayVSR", .version = "1.0", .param_class = "5B",
     .variant = "x4, int8 ConvRot (ComfyUI repack)",
     .hf_path = "Comfy-Org/RelayVSR",
     .model_type = "relayvsr",
     .inputs = {"video"}, .outputs = {"video"},
     .files = {"diffusion_models/relayvsr_x4_int8_convrot.safetensors",
               "vae/relayvsr_flash_vae_x4_fp32.safetensors", "README.md"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/relayvsr_x4_int8_convrot.safetensors"),
     .name = "Comfy-Org/RelayVSR-x4"},
    // ---- SeedVR2 (one-step image / video restoration) --------------------
    // ComfyUI's repack of ByteDance-Seed's SeedVR2 (Comfy-Org/SeedVR2;
    // Apache-2.0): the 3B and 7B DiTs (and the 7B "sharp" tuning), each in
    // fp16 and ComfyUI's int8 ConvRot, beside the one causal video VAE.
    // seedvr2-upscale resizes the frames and restores them in one step.
    // Each record pins its DiT and the VAE and registers the DiT FILE; the
    // stage finds the VAE in the sibling vae/. The repo's fp8, MXFP8 and
    // NVFP4 files are not read, so not catalogued.
    {.family = "SeedVR2", .version = "2", .param_class = "3B",
     .variant = "3B, fp16",
     .hf_path = "Comfy-Org/SeedVR2",
     .model_type = "seedvr2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"diffusion_models/seedvr2_3b_fp16.safetensors",
               "vae/seedvr2_ema_vae_fp16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/seedvr2_3b_fp16.safetensors"),
     .name = "Comfy-Org/SeedVR2-3B"},
    {.family = "SeedVR2", .version = "2", .param_class = "3B",
     .variant = "3B, int8 ConvRot (ComfyUI repack)",
     .hf_path = "Comfy-Org/SeedVR2",
     .model_type = "seedvr2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"diffusion_models/seedvr2_3b_int8_convrot.safetensors",
               "vae/seedvr2_ema_vae_fp16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/seedvr2_3b_int8_convrot.safetensors"),
     .name = "Comfy-Org/SeedVR2-3B-int8"},
    {.family = "SeedVR2", .version = "2", .param_class = "7B",
     .variant = "7B, fp16",
     .hf_path = "Comfy-Org/SeedVR2",
     .model_type = "seedvr2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"diffusion_models/seedvr2_7b_fp16.safetensors",
               "vae/seedvr2_ema_vae_fp16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/seedvr2_7b_fp16.safetensors"),
     .name = "Comfy-Org/SeedVR2-7B"},
    {.family = "SeedVR2", .version = "2", .param_class = "7B",
     .variant = "7B, int8 ConvRot (ComfyUI repack)",
     .hf_path = "Comfy-Org/SeedVR2",
     .model_type = "seedvr2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"diffusion_models/seedvr2_7b_int8_convrot.safetensors",
               "vae/seedvr2_ema_vae_fp16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/seedvr2_7b_int8_convrot.safetensors"),
     .name = "Comfy-Org/SeedVR2-7B-int8"},
    {.family = "SeedVR2", .version = "2", .param_class = "7B",
     .variant = "7B sharp, fp16",
     .hf_path = "Comfy-Org/SeedVR2",
     .model_type = "seedvr2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"diffusion_models/seedvr2_7b_sharp_fp16.safetensors",
               "vae/seedvr2_ema_vae_fp16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/seedvr2_7b_sharp_fp16.safetensors"),
     .name = "Comfy-Org/SeedVR2-7B-sharp"},
    {.family = "SeedVR2", .version = "2", .param_class = "7B",
     .variant = "7B sharp, int8 ConvRot (ComfyUI repack)",
     .hf_path = "Comfy-Org/SeedVR2",
     .model_type = "seedvr2",
     .inputs = {"image", "video"}, .outputs = {"image", "video"},
     .files = {"diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors",
               "vae/seedvr2_ema_vae_fp16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors"),
     .name = "Comfy-Org/SeedVR2-7B-sharp-int8"},
    // ---- Vidu S3 (picture + soundtrack -> talking clip; clip -> edit) --
    // GensPI/Vidu-S3 (Vidu S3 Model License: NOT licensed in the EU, the
    // UK, the US or South Korea; a monthly-revenue threshold for
    // commercial use; "This product is based on Vidu S3." with any copy;
    // the clip's AI-generated mark must not be removed -- the
    // vidu-s3-generate stage refuses to emit a clip it cannot mark).
    // Two tasks in two variants. Pro: a W4A8 backbone (29 blocks at 4096,
    // 28 of them MoE, 256 experts top-8); Mini: a W8A8 dense one (24
    // blocks at 4096), under a third of Pro's weights. Each writes a clip
    // at the preset's area in the same few steps, and the SAME int8
    // refiner doubles it in 4 -- the LightVAE decoding each window.
    // Shared: lightvae/ (this repo), the Wan2.2 VAE's encoder, T5Gemma's
    // encoder (gated) and, for Avatar, a DAC audio encoder (audio_vae/)
    // and wav2vec2-base. Each record registers its TASK FOLDER (the stage
    // reads the rest from its parent); the bf16 backbones are not
    // catalogued (not published).
    {.family = "Vidu", .version = "S3", .param_class = "Pro",
     .variant = "Avatar Pro (picture + soundtrack -> clip), W4A8",
     .hf_path = "GensPI/Vidu-S3",
     .model_type = "vidu-s3",
     .inputs = {"text", "image", "audio"}, .outputs = {"video", "audio"},
     .files = {"model_index.json", "LICENSE", "NOTICE", "README.md",
               "THIRD_PARTY_NOTICES.md", "avatar-pro/model_index.json",
               "avatar-pro/backbone/quantized/config.json",
               "avatar-pro/backbone/quantized/export_manifest.json",
               "avatar-pro/backbone/quantized/"
               "calibration_verification.json",
               "avatar-pro/backbone/quantized/model.safetensors.index.json",
               "avatar-pro/backbone/quantized/model-00001-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00002-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00003-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00004-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00005-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00006-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00007-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00008-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00009-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00010-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00011-of-00012.safetensors",
               "avatar-pro/backbone/quantized/model-00012-of-00012.safetensors",
               "refiner/avatar/quantized/config.json",
               "refiner/avatar/quantized/export_manifest.json",
               "refiner/avatar/quantized/model.safetensors.index.json",
               "refiner/avatar/quantized/model-00001-of-00003.safetensors",
               "refiner/avatar/quantized/model-00002-of-00003.safetensors",
               "refiner/avatar/quantized/model-00003-of-00003.safetensors",
               "lightvae/config.json", "lightvae/decoder.safetensors",
               "lightvae/LICENSE.Wan-Apache-2.0", "lightvae/NOTICE",
               "lightvae/README.md", "audio_vae/config.json",
               "audio_vae/model.safetensors", "audio_vae/LICENSE",
               "audio_vae/LICENSE.DAC-MIT", "audio_vae/NOTICE",
               "audio_vae/README.md"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("avatar-pro",
                                          {"avatar-pro", "avatar"}),
     .name = "GensPI/Vidu-S3-avatar-pro"},
    {.family = "Vidu", .version = "S3", .param_class = "Mini",
     .variant = "Avatar Mini (picture + soundtrack -> clip), W8A8",
     .hf_path = "GensPI/Vidu-S3",
     .model_type = "vidu-s3",
     .inputs = {"text", "image", "audio"}, .outputs = {"video", "audio"},
     .files = {"model_index.json", "LICENSE", "NOTICE", "README.md",
               "THIRD_PARTY_NOTICES.md", "avatar-mini/model_index.json",
               "avatar-mini/backbone/quantized/config.json",
               "avatar-mini/backbone/quantized/export_manifest.json",
               "avatar-mini/backbone/quantized/"
               "model.safetensors.index.json",
               "avatar-mini/backbone/quantized/"
               "model-00001-of-00004.safetensors",
               "avatar-mini/backbone/quantized/"
               "model-00002-of-00004.safetensors",
               "avatar-mini/backbone/quantized/"
               "model-00003-of-00004.safetensors",
               "avatar-mini/backbone/quantized/"
               "model-00004-of-00004.safetensors",
               "refiner/avatar/quantized/config.json",
               "refiner/avatar/quantized/export_manifest.json",
               "refiner/avatar/quantized/model.safetensors.index.json",
               "refiner/avatar/quantized/model-00001-of-00003.safetensors",
               "refiner/avatar/quantized/model-00002-of-00003.safetensors",
               "refiner/avatar/quantized/model-00003-of-00003.safetensors",
               "lightvae/config.json", "lightvae/decoder.safetensors",
               "lightvae/LICENSE.Wan-Apache-2.0", "lightvae/NOTICE",
               "lightvae/README.md", "audio_vae/config.json",
               "audio_vae/model.safetensors", "audio_vae/LICENSE",
               "audio_vae/LICENSE.DAC-MIT", "audio_vae/NOTICE",
               "audio_vae/README.md"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("avatar-mini", {"avatar-mini"}),
     .name = "GensPI/Vidu-S3-avatar-mini"},
    {.family = "Vidu", .version = "S3", .param_class = "Pro",
     .variant = "Editing Pro (clip + instruction -> edited clip), W4A8",
     .hf_path = "GensPI/Vidu-S3",
     .model_type = "vidu-s3",
     .inputs = {"text", "video", "image"}, .outputs = {"video"},
     .files = {"model_index.json", "LICENSE", "NOTICE", "README.md",
               "THIRD_PARTY_NOTICES.md", "editing-pro/model_index.json",
               "editing-pro/backbone/quantized/config.json",
               "editing-pro/backbone/quantized/export_manifest.json",
               "editing-pro/backbone/quantized/"
               "calibration_verification.json",
               "editing-pro/backbone/quantized/model.safetensors.index.json",
               "editing-pro/backbone/quantized/"
               "model-00001-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00002-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00003-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00004-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00005-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00006-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00007-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00008-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00009-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00010-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00011-of-00012.safetensors",
               "editing-pro/backbone/quantized/"
               "model-00012-of-00012.safetensors",
               "refiner/editing/quantized/config.json",
               "refiner/editing/quantized/export_manifest.json",
               "refiner/editing/quantized/model.safetensors.index.json",
               "refiner/editing/quantized/model-00001-of-00002.safetensors",
               "refiner/editing/quantized/model-00002-of-00002.safetensors",
               "lightvae/config.json", "lightvae/decoder.safetensors",
               "lightvae/LICENSE.Wan-Apache-2.0", "lightvae/NOTICE",
               "lightvae/README.md"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("editing-pro",
                                          {"editing-pro", "editing"}),
     .name = "GensPI/Vidu-S3-editing-pro"},
    {.family = "Vidu", .version = "S3", .param_class = "Mini",
     .variant = "Editing Mini (clip + instruction -> edited clip), W8A8",
     .hf_path = "GensPI/Vidu-S3",
     .model_type = "vidu-s3",
     .inputs = {"text", "video", "image"}, .outputs = {"video"},
     .files = {"model_index.json", "LICENSE", "NOTICE", "README.md",
               "THIRD_PARTY_NOTICES.md", "editing-mini/model_index.json",
               "editing-mini/backbone/quantized/config.json",
               "editing-mini/backbone/quantized/export_manifest.json",
               "editing-mini/backbone/quantized/"
               "model.safetensors.index.json",
               "editing-mini/backbone/quantized/"
               "model-00001-of-00003.safetensors",
               "editing-mini/backbone/quantized/"
               "model-00002-of-00003.safetensors",
               "editing-mini/backbone/quantized/"
               "model-00003-of-00003.safetensors",
               "refiner/editing/quantized/config.json",
               "refiner/editing/quantized/export_manifest.json",
               "refiner/editing/quantized/model.safetensors.index.json",
               "refiner/editing/quantized/model-00001-of-00002.safetensors",
               "refiner/editing/quantized/model-00002-of-00002.safetensors",
               "lightvae/config.json", "lightvae/decoder.safetensors",
               "lightvae/LICENSE.Wan-Apache-2.0", "lightvae/NOTICE",
               "lightvae/README.md"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_aliases_extra_("editing-mini", {"editing-mini"}),
     .name = "GensPI/Vidu-S3-editing-mini"},
    // Vidu S3's shared components, fetched from their own repos as its
    // model_index.json names them. Wan2.2's video VAE: the ENCODER of
    // Wan2.2_VAE.pth turns the pictures and the source clip into latents
    // (the LightVAE decodes); only that file of the 5B repo.
    {.family = "Wan", .version = "2.2", .param_class = "VAE",
     .variant = "Wan2.2_VAE.pth (the TI2V-5B repo's video VAE alone)",
     .hf_path = "Wan-AI/Wan2.2-TI2V-5B",
     .model_type = "wan22-vae",
     .inputs = {"video"}, .outputs = {},
     .parent_model_type = "vidu-s3",
     .files = {"Wan2.2_VAE.pth", "README.md"},
     .needs_tokenizer_json = false},
    // wav2vec2-base-960h (Meta): Avatar's speech features, the hidden
    // states of every layer averaged as the release does. safetensors only.
    {.family = "wav2vec2", .version = "2.0", .param_class = "base",
     .variant = "base-960h (Meta)",
     .hf_path = "facebook/wav2vec2-base-960h",
     .model_type = "wav2vec2",
     .inputs = {"audio"}, .outputs = {},
     .parent_model_type = "vidu-s3",
     .files = {"config.json", "model.safetensors", "preprocessor_config.json",
               "feature_extractor_config.json", "vocab.json",
               "tokenizer_config.json", "special_tokens_map.json",
               "README.md"},
     .needs_tokenizer_json = false},
    // T5Gemma 9B-9B prefix-LM, instruction-tuned (Google; the Gemma
    // terms): Vidu S3's text encoder, its ENCODER alone read. GATED: accept
    // the terms on Hugging Face and fetch with a token. The encoder's
    // tensors are shards 1-4 alone (18.5 GB; 5-9 are the decoder's 22.2),
    // so only those are fetched: the loader skips an indexed shard that is
    // absent.
    {.family = "T5Gemma", .version = "1", .param_class = "9B-9B",
     .variant = "prefixlm-it (encoder read; gated)",
     .hf_path = "google/t5gemma-9b-9b-prefixlm-it",
     .model_type = "t5gemma",
     .inputs = {"text"}, .outputs = {},
     .parent_model_type = "vidu-s3",
     .files = {"config.json", "model.safetensors.index.json",
               "model-00001-of-00009.safetensors",
               "model-00002-of-00009.safetensors",
               "model-00003-of-00009.safetensors",
               "model-00004-of-00009.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json",
               "README.md"},
     .needs_tokenizer_json = false},
    // ---- Wan (text+image -> VIDEO diffusion) --------------------------
    // Wan2.2-I2V-A14B (Wan-AI): the first VIDEO model here, and the first
    // that outputs anything but text / images / audio. Same diffusers
    // split-stage shape as the image families (conditioner -> DiT stage +
    // separate VAE stages), but every tensor carries a TIME axis, so it is
    // served by `generate-video` rather than `generate-image`. Sub-models:
    //   text_encoder/ = UMT5EncoderModel (umT5-XXL encoder: 24L, d_model
    //     4096, d_ff 10240, 64 heads x d_kv 64, gated-GELU, RMSNorm, vocab
    //     256384). Encoder-only -- there is no decoder half in the repo.
    //     Unlike T5 it carries a relative-attention bias PER LAYER rather
    //     than sharing layer 0's. The pipeline feeds the DiT a fixed
    //     512-token context (padded / truncated), so `text_dim` 4096.
    //   transformer/ + transformer_2/ = TWO WanTransformer3DModel experts
    //     ("A14B" = 14B active): 40 blocks, 40 heads x head_dim 128 = 5120
    //     hidden, ffn 13824 (GELU-approx, ungated), patch (1,2,2) over a
    //     3D latent, 3-axis RoPE split 44/42/42 (t/h/w, interleaved),
    //     rms_norm_across_heads on q/k, and a cross-attention to the text
    //     context in every block. Modulation is a SHARED 6-way
    //     scale_shift_table added to the timestep projection, and the norms
    //     run in fp32. transformer/ is the HIGH-noise expert and
    //     transformer_2/ the LOW-noise one; the sampler switches at
    //     boundary_ratio 0.9 of the schedule (model_index.json), so only
    //     one 54 GB expert is resident at a time.
    //   vae/          = AutoencoderKLWan (16 latent ch, 8x spatial AND 4x
    //     TEMPORAL, per-channel latents_mean/std whitening). This is the
    //     net the Qwen-Image VAE (Krea-2 / Qwen-Image-Edit) is the
    //     single-frame specialization of -- same base_dim 96, dim_mult
    //     [1,2,4,4], 2 res blocks -- with the time axis restored: causal
    //     3D convs run over frame chunks with a feature cache, and two of
    //     the three resample stages also resample in time.
    // I2V conditioning is CHANNEL-WISE, not cross-attention: the DiT takes
    // 36 in_channels = 16 noise + 4 first-frame mask + 16 VAE latent of the
    // conditioning image. There is no CLIP image tower (image_dim null) --
    // Wan2.2 dropped the one Wan2.1-I2V had.
    // Scheduler: UniPCMultistepScheduler on flow sigmas, shift 3.0, order
    // 2 (bh2), ~40 steps at guidance 3.5 for both experts.
    {.family = "Wan", .version = "2.2-I2V", .param_class = "A14B",
     .variant = "MoE fp32 (Wan-AI, diffusers)",
     .hf_path = "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
     .model_type = "wan-i2v",
     .inputs = {"text", "image"}, .outputs = {"video"},
     .files = kWan22I2VFiles,
     .needs_tokenizer_json = false},
    // MiniMax-H3 FL2VA (MiniMaxAI): the first model here that generates
    // VIDEO AND AUDIO from one denoise loop, and the first whose DiT is
    // too large to hold in bf16 on any box we have (33B = 66 GB), so
    // quantizing it is a precondition for running it at all rather than
    // an optimization. "FL2VA" = First-and-Last-frame to Video+Audio: it
    // takes zero, one or two images, which makes one checkpoint serve
    // t2va, first-frame, last-frame and first-and-last-frame. Sub-models:
    //   transformer/  = MiniMaxH3DiTModel, a 33B dense SINGLE-STREAM
    //     transformer over ONE packed sequence holding text + audio +
    //     video rows: 50 blocks, hidden 5376 but 56 heads x head_dim 128
    //     = 7168 attention inner width (WIDER than the residual stream,
    //     which is unusual), SwiGLU ffn 14336, patch (1,2,2). Attention
    //     is plain full self-attention -- there is no cross-attention
    //     anywhere -- and neither attention nor FFN is modality-specific.
    //     Modality enters only at the two input patch projections, the
    //     two output heads, and the AdaLN: each block projects the shared
    //     timestep embedding 2688 -> 96768 = 6 modulation vectors x 3
    //     modalities (0 video, 1 text, 2 audio), and every ROW picks its
    //     own by `timestep_index * 3 + tag`. That one projection is 260M
    //     parameters, so the AdaLN branches alone are ~13B of the 33B.
    //     One forward serves rows at DIFFERENT noise levels, which is how
    //     the keyframes stay pinned while the generated rows denoise.
    //   text_encoder/ = the full Qwen3-VL-32B (64L, hidden 5120), read
    //     for its layer-50 hidden states rather than for tokens, so it is
    //     an encoder here despite being a complete VLM. `text_dim` 5120.
    //   video_vae/    = MiniMaxH3VideoVAE, 16x SPATIAL and 4x temporal
    //     with 24 latent channels and per-channel mean/std whitening. At
    //     10.4 GB it is by far the largest VAE catalogued -- it carries a
    //     ViT alongside the CNN.
    //   audio_vae/    = MiniMaxH3AudioVAE, a DAC/BigVGAN stereo codec at
    //     32 kHz compressing to 32 latent channels at 40 Hz.
    // Scheduler: rectified-flow Euler with an exponential sigma shift,
    // run as TWO schedules per request (shift 12.0 video / 3.0 audio,
    // from model_index.json). Two traps versus every other flow model
    // here: the velocity is DATA-ward, so `x0 = x_t + sigma * v` rather
    // than minus, and timesteps are `t = 1 - sigma` in [0, 1] with t = 1
    // meaning clean -- the opposite direction from the usual 1000x sigma.
    // Output is 24 fps, 4-15 s, frame counts of the form 17n+5, on a
    // canvas whose axes are multiples of 32 (768 short edge by default).
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "33B",
     .variant = "bf16 omni video+audio (MiniMaxAI, diffusers)",
     .hf_path = "MiniMaxAI/MiniMax-H3",
     .model_type = "minimax-h3-fl2va",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = kMiniMaxH3FL2VAFiles,
     .needs_tokenizer_json = false,
     // "fl2va" names this partition EXACTLY (catalog_pick_variant): no
     // field equals it, and a substring hit stops being unique the moment
     // the repo publishes anything else carrying the word -- as
     // Comfy-Org's, with its pruned FL2VA DiTs, does. Same on every
     // partition record, both publishers.
     .extra = variant_aliases_extra_({"fl2va"}),
     // NAMED, because the Ref2VA entry below is published from this same
     // repo and lands in this same directory. Without a name both would
     // register under the repo path and the second fetch would overwrite
     // the first's record -- one key, one model_type, and no way for a
     // consumer to say which of the two partitions it meant. The
     // directory is still shared (local_dir is the repo path either
     // way), which is the point: 133 GB downloaded once per partition,
     // two records over it.
     .name = "MiniMaxAI/MiniMax-H3-FL2VA"},
    // The SAME model, from Comfy-Org's repack -- kept as a second entry
    // rather than replacing the one above because its value is being a
    // SECOND OPINION on the first. The two disagree about one thing that
    // no checkpoint states: MiniMaxAI groups the DiT's fused qkv
    // projection per head, Comfy-Org reorders it flat, under identical
    // names and shapes. Reading one as the other loads cleanly and
    // scrambles attention in all 50 blocks -- which is exactly the bug
    // that cost this bring-up, and having both copies on disk is what
    // turns "is our loader right?" into a diff instead of a guess.
    //
    // A COMPLETE pipeline, and the cheaper of the two: 123.6 GB against
    // the MiniMaxAI entry's 144.0 GB. The saving is entirely the text
    // encoder -- 51.5 GB here against 66.7 there, for the same 33B DiT --
    // because Comfy-Org's is TRUNCATED at the tap. Its header carries
    // layers 0..49 and says so
    // (`{"num_hidden_layers": 50, "output":
    // "unnormalized_hidden_after_layer_50"}`), where the released
    // checkpoint ships all 64 and we load 14 that never run.
    //
    // The one thing the repack does not ship is a tokenizer -- it is
    // weights-only, no configs of any kind -- so 11 MB of MiniMaxAI's
    // comes along as a companion. Without it a fetch of this entry
    // reports success and leaves a directory that cannot encode a
    // prompt. The encoder needs no config.json from either publisher:
    // its geometry is measured off the tensor shapes (comfy_config_ in
    // minimax-h3-text-encoder.cc), which is why only the tokenizer has
    // to be borrowed.
    //
    // Kept as a second entry rather than replacing the one above because
    // its other value is being a SECOND OPINION. The two disagree about
    // one thing that no checkpoint states: MiniMaxAI groups the DiT's
    // fused qkv projection per head, Comfy-Org reorders it flat, under
    // identical names and shapes. Reading one as the other loads cleanly
    // and scrambles attention in all 50 blocks -- which is exactly the
    // bug that cost this bring-up, and having both copies on disk is
    // what turns "is our loader right?" into a diff instead of a guess.
    //
    // Only the bf16 / fp16 / fp32 files are pinned, which is why `files`
    // is a whitelist rather than "fetch the repo": the same repo holds
    // 341.5 GB more in int8_convrot / fp8_scaled / nvfp4_awq packings
    // this build does not read and in `pruned` DiTs (a different model,
    // not a different packing of this one). Same reason the GGUF
    // entries pin one quant instead of taking the whole repo. The
    // Ref2VA partition is its own entry below.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "33B",
     .variant = "bf16/fp16 single-file (Comfy-Org)",
     .hf_path = "Comfy-Org/MiniMax-H3",
     .model_type = "minimax-h3-fl2va",
     .inputs = {"text", "image"}, .outputs = {"video", "audio"},
     .files = {"diffusion_models/minimax_h3_fl2va_bf16.safetensors",
               "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
               "vae/minimax_h3_video_vae_fp16.safetensors",
               "vae/minimax_h3_audio_vae_fp32.safetensors"},
     // `tokenizer/` at the repo root is one of the four places the
     // encoder looks (see the tokenizer search in its load()), so this
     // lands where it is already expected to be. tokenizer.json alone is
     // what the runtime reads -- it is self-contained, so vocab.json and
     // merges.txt would be 4.5 MB of nothing. tokenizer_config.json
     // comes along because it is 10 KB and makes the directory readable
     // by anything else that expects an HF tokenizer.
     .companion_files =
         {{.repo = "MiniMaxAI/MiniMax-H3",
           .file = "FL2VA/tokenizer/tokenizer.json",
           .dest = "tokenizer/tokenizer.json"},
          {.repo = "MiniMaxAI/MiniMax-H3",
           .file = "FL2VA/tokenizer/tokenizer_config.json",
           .dest = "tokenizer/tokenizer_config.json"}},
     .weight_format = "comfyui",
     .needs_tokenizer_json = false,
     .extra = variant_aliases_extra_({"fl2va"}),
     .name = "Comfy-Org/MiniMax-H3-FL2VA"},
    // The Ref2VA partition: the OTHER half of MiniMax-H3.
    //
    // Same architecture as FL2VA down to the byte -- 535 tensors, same
    // names, same shapes, same embedded config -- and different WEIGHTS,
    // trained for a different task: text plus up to 9 reference images,
    // 3 video clips and 3 audio clips (12 files in total, and audio
    // never on its own), each packed as its own block ahead of the
    // generated rows.
    //
    // MiniMaxAI's release first, the repack after, mirroring how the
    // two FL2VA entries are ordered: the released weights are the
    // reference the repack is checked against, and a partition offered
    // in only one publisher's spelling reads as a partition that only
    // that publisher has.
    //
    // Its DiT is the per-head qkv grouping, like every MiniMaxAI file
    // and unlike the repack -- resolved from `Ref2VA/model_index.json`'s
    // `_minimax_h3.partition`, which is the only thing in the tree that
    // distinguishes the two: the transformer configs are identical.
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "33B",
     .variant = "bf16 omni video+audio (MiniMaxAI, diffusers)",
     .hf_path = "MiniMaxAI/MiniMax-H3",
     .model_type = "minimax-h3-ref2va",
     .inputs = {"text", "image", "video", "audio"},
     .outputs = {"video", "audio"},
     .files = kMiniMaxH3Ref2VAFiles,
     .needs_tokenizer_json = false,
     .extra = variant_aliases_extra_({"ref2va"}),
     // The other half of the shared-repo pair -- see the FL2VA entry
     // above for why both are named. One directory, two records.
     .name = "MiniMaxAI/MiniMax-H3-Ref2VA"},
    // The partitions in pieces (kMiniMaxH3PieceOf): each one's own files,
    // and the VAEs the two share, fetched once. With the text encoder
    // (the root's, "MiniMax-H3-text-encoder") the four make both
    // partitions whole once the shared folders are laid into them. No
    // alias: "fl2va" and "ref2va" stay the whole partitions' handles, and
    // the names here only CONTAIN theirs, which an exact name outranks.
    // Their versions, model types and labels are their own, so a pick by
    // any value of a whole partition's or the encoder's ("H3-FL2VA",
    // "minimax-h3-fl2va", "text encoder") still names that one alone --
    // which is why they sit outside the H3-FL2VA / H3-Ref2VA groups of
    // the version menu: an exact version is a handle. And NO parent: a
    // record with one is a supplement, which model-fetch lists as
    // missing after its parent's fetch -- a whole partition needs none
    // of these.
    {.family = "MiniMax", .version = "H3-FL2VA-DiT", .param_class = "33B",
     .variant = "DiT, model index, tokenizer and processor only; the "
                "shared components fetched apart (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-H3",
     .model_type = "minimax-h3-fl2va-dit",
     .files = kMiniMaxH3FL2VADiTFiles,
     .needs_tokenizer_json = false,
     .name = "MiniMaxAI/MiniMax-H3-FL2VA-DiT"},
    {.family = "MiniMax", .version = "H3-Ref2VA-DiT", .param_class = "33B",
     .variant = "DiT, model index, tokenizer and processor only; the "
                "shared components fetched apart (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-H3",
     .model_type = "minimax-h3-ref2va-dit",
     .files = kMiniMaxH3Ref2VADiTFiles,
     .needs_tokenizer_json = false,
     .name = "MiniMaxAI/MiniMax-H3-Ref2VA-DiT"},
    // "H3-VAE", not "H3": a version equal to a bare "h3" would be the one
    // exact hit, and that handle must keep choosing nothing.
    {.family = "MiniMax", .version = "H3-VAE", .param_class = "VAE",
     .variant = "video VAE and audio VAE only, shared by both "
                "partitions (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-H3",
     .model_type = "minimax-h3-vae",
     .files = kMiniMaxH3VAEFiles,
     .needs_tokenizer_json = false,
     .name = "MiniMaxAI/MiniMax-H3-VAE"},
    // The tokenizer and processor alone (kMiniMaxH3TokenizerFiles), a few
    // MB. Its every field keeps clear of an older handle's words: "vae",
    // "both", "encoder", "text", "alone", "32B" each name one record
    // today by substring, and a second record holding one would make it
    // ambiguous. "tokenizer" and "processor" already name two (the DiT
    // pieces), so nothing a caller sends changes meaning. No parent, as
    // the pieces: a whole partition carries these itself.
    {.family = "MiniMax", .version = "H3-tokenizer", .param_class = "tokenizer",
     .variant = "tokenizer and processor (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-H3",
     .model_type = "minimax-h3-tokenizer",
     .files = kMiniMaxH3TokenizerFiles,
     .needs_tokenizer_json = false,
     .name = "MiniMaxAI/MiniMax-H3-tokenizer"},
    // The same partition from Comfy-Org's repack, the second opinion on
    // the entry above for the same reason the FL2VA pair are two
    // entries: the two publishers disagree about the DiT's fused qkv
    // grouping, and having both on disk is what makes that a diff.
    //
    // It shares this repo's encoder and both VAEs with the FL2VA entry,
    // so a checkout that already has FL2VA pays only for the 66 GB DiT;
    // the fetcher skips files it already holds. Only the DiT is pinned
    // here for that reason -- the shared components are not repeated.
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "33B",
     .variant = "bf16 single-file (Comfy-Org)",
     .hf_path = "Comfy-Org/MiniMax-H3",
     .model_type = "minimax-h3-ref2va",
     .inputs = {"text", "image", "video", "audio"},
     .outputs = {"video", "audio"},
     .files = {"diffusion_models/minimax_h3_ref2va_bf16.safetensors",
               "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
               "vae/minimax_h3_video_vae_fp16.safetensors",
               "vae/minimax_h3_audio_vae_fp32.safetensors"},
     .companion_files =
         {{.repo = "MiniMaxAI/MiniMax-H3",
           .file = "Ref2VA/tokenizer/tokenizer.json",
           .dest = "tokenizer/tokenizer.json"},
          {.repo = "MiniMaxAI/MiniMax-H3",
           .file = "Ref2VA/tokenizer/tokenizer_config.json",
           .dest = "tokenizer/tokenizer_config.json"}},
     .weight_format = "comfyui",
     .needs_tokenizer_json = false,
     .extra = variant_aliases_extra_({"ref2va"}),
     .name = "Comfy-Org/MiniMax-H3-Ref2VA"},
    // MiniMax-H3 Turbo: a few-step distillation LoRA for the FL2VA
    // partition. 4 steps instead of ~20 for joint video + synchronized
    // audio, and it keeps improving to about 8; past that it
    // over-sharpens, so 4-8 is the useful range at strength 1.0.
    //
    // Fuse it with the lora-fuse stage (base_model = the FL2VA DiT
    // FILE -- a Comfy-Org repack is one file per component and the
    // repo's diffusion_models/ holds BOTH partitions, so naming the
    // directory would merge two 66 GB models under one set of names),
    // then quantize the result and point generate-video at it.
    //
    // No name remap is needed and that is worth recording: this adapter
    // is keyed on the model's OWN module names (blocks.N.attn.qkv_proj,
    // mlp.fc1/fc2, adaln_proj.linear, token_refiner.blocks.N.*), so all
    // 259 modules resolve through lora-fuse's first rule. It carries no
    // `alpha` siblings either -- upstream states alpha = rank, i.e.
    // W + B@A with no rescaling -- which is exactly what a missing alpha
    // already means here.
    //
    // It is trained against Comfy-Org's repack, so it assumes the FLAT
    // qkv grouping. On MiniMaxAI's released weights the fused
    // `attn.qkv_proj` delta lands on the wrong channels -- one head's q
    // onto another head's k -- in every block, silently. The other four
    // adapted projections (out_proj, mlp.fc1/fc2, adaln_proj.linear)
    // carry no grouping, so ~207 of its 259 modules apply correctly
    // either way, which is why the mismatch reads as "Turbo, but not
    // quite" rather than as a broken model.
    //
    // The EVIDENCE is the repo, not the file: its README frontmatter is
    // `base_model: Comfy-Org/MiniMax-H3` with a `comfyui` tag, where
    // the safetensors' own `__metadata__.base_model` says only
    // "MiniMax-H3" -- the family, not the publisher. Reading the second
    // as the first is a mistake this note has already made once.
    //
    // lightx2v's ComfyUI copies are flat too, and there it was settled
    // WITHOUT trusting metadata: their B is exactly block-diagonal in
    // the [all q | all k | all v] sense. That is a property of a
    // CONVERTED fusion only; this adapter is trained directly on the
    // fused projection (rank 64, dense B), so nothing in its bytes
    // states a layout and only the repo does.
    // VDN-H3 (OpenVDN): NOT a LoRA, and the difference is the whole
    // point of listing it apart from the three above. A LoRA adds a
    // low-rank correction to weights the DiT already has; this adds a
    // SECOND PATHWAY -- a bidirectional delta-rule recurrence over
    // frames -- and narrows the softmax to a window of whole frames so
    // that the two PARTITION the keys. Attention is a different
    // function afterwards, which is why the branch ships its own 4.28 GB
    // checkpoint and why running the DiT without it, or it without the
    // window, is wrong rather than merely unadapted.
    //
    // It brings no projections of its own: the branch reads the
    // backbone's raw pre-QK-norm q/k/v, which is why one adapter on
    // attn.orig.to_{q,k,v} feeds both halves and why this attaches to
    // any MiniMax-H3 DiT rather than replacing one.
    //
    // TWO STAGES, and the choice between them is real. `stage-b` is the
    // 50-step model; `stage-dmd` is an 8-step distillation and ships an
    // extra `turbo` adapter -- the only adapter in this tree that
    // touches the ADALN projections, at rank 16 where the rest is 64.
    // Each pins its own subtree of one repo, so they need distinct
    // registration keys for the reason the two Turbo entries above do.
    //
    // Wired through the `linear_branch` key on the
    // `minimax-h3-model-config` source, not through a LoRA slot: it is
    // a checkpoint beside the DiT, not a correction to it.
    //
    // Pinned against the repo at 50744d80 (2026-09-19). Since the
    // first release it has grown an `h3-base/` (the full 72 GB
    // MiniMax-H3 diffusers release) and per-stage `diffusers/` remote
    // code; neither is pinned, because the branch attaches to whichever
    // H3 DiT the graph already loads. `adapter_spec.json` was
    // `adapter_config.json` until 2026-09-09, with identical bytes --
    // vdn::load_adapter() reads either -- and every safetensors is
    // unchanged, so a download from before the rename stays valid.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "VDN",
     .variant = "VDN hybrid attention, stage-B 50-step (OpenVDN)",
     .hf_path = "OpenVDN/vdn-minimax-h3",
     .model_type = "minimax-h3-vdn",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"stage-b-step-2000/linear_branch/config.json",
               "stage-b-step-2000/linear_branch/model.safetensors",
               "stage-b-step-2000/adapters/default/adapter_spec.json",
               "stage-b-step-2000/adapters/default/adapter_model.safetensors",
               "stage-b-step-2000/model_spec.json",
               "stage-b-step-2000/metadata.json"},
     .needs_tokenizer_json = false,
     .name = "OpenVDN/vdn-minimax-h3-stage-b"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "VDN",
     .variant = "VDN hybrid attention, stage-DMD 8-step (OpenVDN)",
     .hf_path = "OpenVDN/vdn-minimax-h3",
     .model_type = "minimax-h3-vdn",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"stage-dmd-step-250/linear_branch/config.json",
               "stage-dmd-step-250/linear_branch/model.safetensors",
               "stage-dmd-step-250/adapters/default/adapter_spec.json",
               "stage-dmd-step-250/adapters/default/"
               "adapter_model.safetensors",
               "stage-dmd-step-250/adapters/turbo/adapter_spec.json",
               "stage-dmd-step-250/adapters/turbo/adapter_model.safetensors",
               "stage-dmd-step-250/model_spec.json",
               "stage-dmd-step-250/metadata.json"},
     .needs_tokenizer_json = false,
     .name = "OpenVDN/vdn-minimax-h3-stage-dmd"},
    // VideoX-Fun's ControlNet for MiniMax-H3 (alibaba-pai; under the
    // MiniMax H3 Community License, as the base): Union 2.0's ten
    // control blocks on the FL2VA DiT, a zero-gated skip into a main
    // block each, fed by a control clip's latent (pose, depth, canny,
    // ...) and, for inpainting, vae-encode's inpaint condition.
    // minimax-h3-model-config `controlnet` names it; generate-video's
    // `control_latent` and `inpaint_condition` carry the clips. One file
    // a repo; the license and notice come with it.
    {.family = "MiniMax", .version = "H3-FL2VA",
     .param_class = "ControlNet",
     .variant = "Fun ControlNet Union 2.0 (alibaba-pai)",
     .hf_path = "alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0",
     .model_type = "minimax-h3-controlnet",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors",
               "LICENSE", "NOTICE", "README.md"},
     .needs_tokenizer_json = false},
    // The first release: five control blocks (every tenth main block),
    // the same columns, its inpaint condition encoded with the masked
    // pixels zeroed BEFORE the normalization (vae-encode's
    // `masked_pixels: pre_norm`). Superseded by 2.0, kept for graphs
    // made with it.
    {.family = "MiniMax", .version = "H3-FL2VA",
     .param_class = "ControlNet",
     .variant = "Fun ControlNet Union, first release (alibaba-pai)",
     .hf_path = "alibaba-pai/MiniMax-H3-Fun-Controlnet-Union",
     .model_type = "minimax-h3-controlnet",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"MiniMax-H3-Fun-Controlnet-Union.safetensors",
               "LICENSE", "NOTICE", "README.md"},
     .needs_tokenizer_json = false},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo few-step v4-600 EMA (larryvrh)",
     .hf_path = "larryvrh/MiniMax-H3-Turbo-Lora",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_turbo_v4_step600_ema.safetensors"},
     .needs_tokenizer_json = false,
     // Both Turbo entries pin ONE file out of a repo holding eleven, so
     // they need distinct registration keys the way the vpipe-supplement
     // archives do -- without them the two would share the hf_path key
     // and a graph could not say which checkpoint it meant. Kept in the
     // `owner/name` shape every other key here has, so a reference reads
     // as a model wherever it appears and the browse flow and a scripted
     // fetch agree on one spelling. (`name` doubles as an extract subdir,
     // but only for `extract_archive` entries -- these are plain files.)
     .name = "larryvrh/MiniMax-H3-Turbo-Lora-v4-600-ema"},
    // The v1 line's last checkpoint, kept as its own entry because the
    // choice between them is real rather than a version bump: v4 is
    // better everywhere EXCEPT 4 steps with large, fast motion, where it
    // can trail/smear and this one does not. At 6-8 steps take v4.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo few-step v1-850 EMA (larryvrh)",
     .hf_path = "larryvrh/MiniMax-H3-Turbo-Lora",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_turbo_4step_ema_ckpt850.safetensors"},
     .needs_tokenizer_json = false,
     .name = "larryvrh/MiniMax-H3-Turbo-Lora-v1-850-ema"},
    // Open-H3-Regenerate-2K (NVIDIA, Efficient-Large-Model): a REFINE of
    // an existing clip rather than a generation -- a 768P draft encoded,
    // its latent enlarged by the H3 latent upscaler and re-noised to
    // sigma 0.909, then three Euler steps of the FL2VA DiT under ONE
    // merged adapter (their refiner + lightx2v's FL2VA Turbo v1.2 + LMS
    // Sharp v1.0, rank 576 on every projection, alpha == rank) with the
    // soundtrack held at an encoded silence. generate-video's init_latent
    // iport is the refine; latent-upscale is the enlargement.
    //
    // Three records over ONE repo, each pinning what it is: the adapter,
    // the upscaler, and `vae_fast/` -- StreamRender-H3's FAST decoder
    // (non-causal, 24 layers, LOSSY; vae-decode's `fast_decoder`), its own
    // record because it is 6.5 GB that the release's default decode does
    // not use. NOT fetched: `base_model/` (MiniMax-H3's own diffusers
    // components, which the MiniMaxAI entries above already hold) and
    // `lora/sharp_curve_branches` -- LMS Sharp's AdaLN curve branches,
    // which the release installs and which are exactly zero (every
    // curve_B), so they add nothing.
    // MiniMax H3 Community License for the refiner and base; the
    // upscaler is MIT, Turbo and Sharp their own.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Open-H3-Regenerate-2K refine, rank 576 merged (NVIDIA)",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"lora/open_h3_regenerate_2k_lora.safetensors",
               "lora/lora_config.json", "lora/module_ranks.json",
               "lora/MERGE_VERIFY.json", "README.md", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-lora"},
    {.family = "MiniMax", .version = "H3-FL2VA",
     .param_class = "latent upscaler",
     .variant = "H3 latent upscaler 3D-conv v1 (Open-H3-Regenerate-2K)",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K",
     .model_type = "minimax-h3-latent-upscaler",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"latent_upsampler/"
               "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
               "latent_upsampler/LICENSE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-upscaler"},
    {.family = "MiniMax", .version = "H3-FL2VA",
     .param_class = "video decoder",
     .variant = "fast H3 VAE decoder, non-causal 24-layer (StreamRender-H3, "
                "lossy)",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K",
     .model_type = "minimax-h3-fast-vae",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"vae_fast/fast_h3_vae_noncausal_24l.safetensors",
               "README.md", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-fast-vae"},
    // Open-H3-Regenerate-2K-IC (NVIDIA): the IN-CONTEXT refine. The draft
    // stays CLEAN in MiniMax-H3's Ref2VA DiT (transformer_ref) as a
    // reference video, and the clip is regenerated beside it from the
    // upscaled draft at sigma 0.835 -- the last 3 steps of HyperFlow's
    // 8-step grid, CFG 1 -- under three runtime adapters: HyperFlow
    // 8-step, LMS Sharp v1.0 and the IC LoRA (rank 384 on all 312
    // linears, alpha == rank). Faces, lip sync, lettering and layout
    // stay the draft's.
    //
    // Five records over ONE repo, each pinning what it is: the three
    // adapters (one file each, as a slot names one), the upscaler (the
    // base release's file, byte-identical) and the fast decoder v2 --
    // the release's DEFAULT decode, StreamRender-H3's architecture with
    // new weights. HyperFlow here is VideoRebirthAI's file, byte for
    // byte. NOT fetched: `base_model/` (MiniMax-H3's diffusers
    // components, which the MiniMaxAI entries hold), `infer/` (the
    // release's runner) and `assets/` (an encoded silence, which
    // generate-video makes itself from the audio VAE). LMS Sharp's 50
    // AdaLN curve branches are all zero, so no curve table either.
    // MiniMax H3 Community License; the upscaler MIT; Sharp its own.
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Open-H3-Regenerate-2K-IC in-context refine, rank 384 "
                "(NVIDIA)",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"lora/open_h3_regenerate_2k_ic_lora.safetensors",
               "lora/lora_config.json", "config.json", "README.md",
               "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC-lora"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "HyperFlow 8-step flow map v1.0, as Open-H3-Regenerate-2K-"
                "IC ships it",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"lora/minimax_h3_hyperflow_8step_v1.0.safetensors",
               "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC-hyperflow"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "LMS Sharp v1.0 r64 (Alissonerdx), as Open-H3-Regenerate-"
                "2K-IC ships it",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"lora/minimax_h3_lms_v1.0_r64.safetensors", "LICENSE",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC-sharp"},
    {.family = "MiniMax", .version = "H3-Ref2VA",
     .param_class = "latent upscaler",
     .variant = "H3 latent upscaler 3D-conv v1 (Open-H3-Regenerate-2K-IC)",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC",
     .model_type = "minimax-h3-latent-upscaler",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"latent_upsampler/"
               "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
               "latent_upsampler/LICENSE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC-upscaler"},
    {.family = "MiniMax", .version = "H3-Ref2VA",
     .param_class = "video decoder",
     .variant = "fast H3 VAE decoder v2, non-causal 24-layer "
                "(Open-H3-Regenerate-2K-IC, lossy)",
     .hf_path = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC",
     .model_type = "minimax-h3-fast-vae",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"vae_fast/fast_h3_vae_v2_24l.safetensors", "README.md",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC-fast-vae"},
    // TaoLiveAIGC's TaoMate-H3: a 3-step adapter for a STREAMING method,
    // not a few-step LoRA for the ordinary denoise. generate-video knows
    // it by its tensors and runs that method -- the base model's
    // soundtrack, then the video in chunks against a cache of the clean
    // ones before it (generative-models/minimax-h3/minimax-h3-taomate.h).
    // Its rank and alpha (128 / 128) are stated only in config.json, which
    // is why that file is fetched beside the weights.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "TaoMate 3-step streaming T2AV (TaoLiveAIGC)",
     .hf_path = "TaoLiveAIGC/TaoMate-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"adapter_model.safetensors", "config.json",
               "adapter_config.json"},
     .needs_tokenizer_json = false},
    // lightx2v's Turbo line, the OTHER few-step distillation of this
    // model -- and the only one that covers BOTH partitions.
    //
    // The repo publishes each adapter TWICE and both spellings are
    // catalogued, because the difference is not cosmetic and the two
    // are not equally good.
    //
    // The diffusers copy is the original peft export: separate
    // to_q/to_k/to_v, an ff.net.0.proj in value-first order, factors
    // named `.lora_A.default.weight` and one alpha in `__metadata__`.
    // The ComfyUI copy is that file CONVERTED -- q/k/v stacked
    // block-diagonally into this model's fused qkv_proj, fc1's halves
    // swapped to gate-first, a per-module alpha written out. Both load
    // (see MetalMiniMaxH3Transformer::bind_lora_, whose conversion is
    // verified tensor-for-tensor against upstream's).
    //
    // PREFER THE DIFFUSERS COPY. A published fusion is built for ONE
    // qkv column grouping and is silently wrong on the other; fusing
    // from the split file happens against the DiT actually loaded, so
    // it is right on both publishers' weights. It is also the smaller
    // DOWNLOAD, 1.38 GB against 1.96 -- the difference being the two
    // thirds of a block-diagonal B that is zero -- and the smaller
    // model: split q/k/v bind BANDED (lora::Factors::banded), without
    // those zeros, where a published fusion holds them in RAM too.
    //
    // The ComfyUI copies key on `diffusion_model.<module>`, which both
    // the fuse and the runtime path resolve, and carry per-module alpha
    // (alpha == rank here, so no rescaling). Their fused qkv adapter is
    // rank 384 -- three rank-128 adapters stacked -- and its B is
    // block-diagonal in the [all q | all k | all v] sense, i.e. it
    // targets Comfy-Org's FLAT grouping and NOT the per-head release
    // that this repo's `base_model` tag names. On the released weights
    // it would add one head's q delta onto another head's k in all 50
    // blocks, silently.
    //
    // SCHEDULE: the 4-step was distilled at video shift 6 (and 768p),
    // where this model's default and every other adapter here is 12.
    // That is not a preference -- it is the grid the distillation was
    // fit to, so it belongs in the same `minimax-h3-model-config` beat
    // as the adapter itself.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v1.0 768p, shift 6 (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-4step-768p"},
    // The 8-step, distilled at 544p on the checkpoint's own 12/3 shifts;
    // upstream runs it at 8 steps or 4.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.0 544p (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-8step"},
    // The 8-step at 768p: the same distillation as the entry above run
    // at 1344x768 on the 4-step 768p's shifts (6 / 3), and upstream's
    // own default -- LightX2V Studio serves this one. Recommended at 8
    // steps, where the 544p 8-step is also usable at 4.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.0 768p, shift 6 (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-8step-768p"},
    // The FIRST adapter here for the OTHER partition. Ref2VA's DiT is
    // the same architecture as FL2VA down to the tensor names, so the
    // adapter has the same 50+2 blocks and the same shapes -- and it is
    // trained for the other task, so the parent link is what keeps it
    // out of an FL2VA graph. Distilled at 544p on the checkpoint's own
    // 12 / 3 shifts, 4 steps.
    //
    // Its metadata names the FL2VA repack as `base_model`, which is a
    // stale string in upstream's conversion script rather than a claim
    // about the weights: the file's own module list is the Ref2VA
    // partition's, and the two partitions are byte-identical in shape.
    // What the string DOES get right is the publisher -- see the qkv
    // grouping note above, which applies to this file too.
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v0.1 (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-ref2va-4step"},
    // The DIFFUSERS copies of the two entries above -- the same
    // adapters, split rather than fused, and the ones to reach for.
    // See the qkv-grouping paragraph at the head of this section.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.0 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-8step-768p-split"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v0.1, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-ref2va-4step-split"},
    // v1.2 of the 4-step 768p line, both copies. The SPLIT one is
    // catalogued first because it is the one to reach for, and it is
    // named without a suffix for the same reason -- `-comfyui` marks the
    // fused copy here rather than `-split` marking the good one, which
    // is the naming the older entries above would have had if the
    // grouping trap had been understood when they were written.
    //
    // WHAT UPSTREAM SAYS ABOUT v1.1 AND v1.2 IS NOTHING. The model card
    // documents only the 8-step v1.0 it deploys, so everything below is
    // read off the FILENAME: fl2v, 4 steps, 768p, bf16. That is enough
    // for the fields here, and the one number it does not carry is the
    // SHIFT -- inherited from the rest of the 768p line at 6, because a
    // distillation is fit to the sigma grid it was trained on and every
    // 768p checkpoint in this repo was trained on that one. If a later
    // release breaks that pattern it will do so silently, so the shift
    // is the thing to re-check against upstream, not the step count.
    //
    // v1.1 is NOT catalogued. It is the same shape as v1.2 and nothing
    // published says what changed between them, so registering both
    // would offer a user a choice this file cannot describe -- and the
    // later one is the one a version number is for.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v1.2 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-4step-768p-v1.2"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v1.2 768p, shift 6, fused qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-4step-768p-v1.2-comfyui"},
    // The Ref2VA 8-step at 768p, both copies -- the SECOND adapter for
    // the reference partition, where there was one.
    //
    // It is also the first Ref2VA adapter that does NOT run on the
    // checkpoint's own shifts. Every other reference-partition option
    // here was distilled at 544p on 12 / 3; this one is 768p, so it
    // takes the 6 that the whole 768p line takes -- and a Ref2VA graph
    // is exactly where that is easiest to miss, because the partition's
    // own documentation never had to mention a shift before.
    //
    // Same reading as the v1.2 pair above: the fields come off the
    // filename and the shift is inherited, because upstream's card
    // describes only the FL2VA 8-step it deploys.
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.0 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-ref2va-8step-768p"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.0 768p, shift 6, fused qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-ref2va-8step-768p-comfyui"},
    // The rest of the 768p line, each version's SPLIT copy alone (the
    // one to reach for, see the grouping note at the head of this
    // section): the 4-step v1.0, v1.1 and v1.3, the 8-step v1.1 and
    // v1.2, and the reference partition's 4-step v1.0 and 8-step v1.1 --
    // so a caller can offer each version and fetch only its file.
    //
    // Read off the filenames, as the v1.2 pair above: fl2v / ref2v, the
    // steps, 768p, bf16. The shift is the 768p line's 6 throughout,
    // including the reference 4-step v1.0, whose v0.1 above ran at the
    // checkpoint's 12. The 8-step v1.2 is the first of the line to adapt
    // `norm_out.linear` and to state an alpha per module (`.alpha`
    // tensors, 128 over rank 128) where the others state one alpha (8)
    // in `__metadata__`; the binder reads the per-module one first.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v1.0 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-4step-768p-v1.0"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v1.1 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_4step_v1.1_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-4step-768p-v1.1"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v1.3 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-4step-768p-v1.3"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.1 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-8step-768p-v1.1"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.2 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-8step-768p-v1.2"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Turbo 4-step v1.0 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-ref2va-4step-768p-v1.0"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Turbo 8-step v1.1 768p, shift 6, split qkv (lightx2v)",
     .hf_path = "lightx2v/Minimax-h3-Turbo",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .name = "lightx2v/Minimax-h3-Turbo-ref2va-8step-768p-v1.1"},
    // Pika H3 Flex (Pika Labs / Mellis, Inc.): a six-step post-training
    // of both DiTs, published as two rank-128 FP32 adapters in the
    // diffusers decomposition (fused here for the DiT actually loaded),
    // each with a `manifest.json` beside it stating its SAMPLING
    // CONTRACT -- the knots 1000/750/500/250/100/40/0 shifted 12 / 3,
    // and a re-noising update (x0, then fresh noise to the next sigma),
    // which the release says a generic six-step Euler is not. The
    // manifest is what the DiT reads that from
    // (MetalMiniMaxH3Transformer::SamplingContract), so it is fetched
    // with the adapter; a record per partition, each pinning its folder,
    // and each refused on the other DiT. NOT fetched: the bundled
    // MiniMax-H3 base (~210 GB; the MiniMaxAI entries above hold the
    // same weights) and `comfy/loras/` (bf16 copies converted for the
    // flat q|k|v layout; carry no contract). MiniMax H3 Community
    // License.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "Pika H3 Flex 6-step FL2VA (t2va / i2va / l2va / fl2va), "
                "rank 128 (Pika Labs)",
     .hf_path = "Pika-Labs/Pika-H3-Flex",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"fl2va/adapter.safetensors", "fl2va/manifest.json",
               "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Pika-Labs/Pika-H3-Flex-fl2va"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "Pika H3 Flex 6-step Ref2VA (omni-reference), rank 128 "
                "(Pika Labs)",
     .hf_path = "Pika-Labs/Pika-H3-Flex",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"ref2va/adapter.safetensors", "ref2va/manifest.json",
               "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "Pika-Labs/Pika-H3-Flex-ref2va"},
    // CodecOPSD V1.5 (HikariDawn/CodecOPSD-H3-Ref2VA): a rank-128 F32
    // LoRA on every block's six projections, trained ON TOP of Pika H3
    // Flex's ref2va adapter and its 6-step re-noise sampler, so a graph
    // binds both (Pika's in `lora`, this in `lora2`). It reads only the
    // reference tokens codec pruning keeps (video-ref-encoder
    // `codec_pruning`, `reference_sizing: codecopsd`) and was trained
    // with silent audio rows (minimax-h3-model-config `audio: silent`).
    // The code is Apache-2.0; these weights are under the MiniMax H3
    // Community License (not licensed in the EU, UK, Korea or USA).
    // NOT fetched: config.json (names an older file).
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "CodecOPSD V1.5 codec-pruned references, rank 128, over "
                "Pika H3 Flex ref2va (HikariDawn)",
     .hf_path = "HikariDawn/CodecOPSD-H3-Ref2VA",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"codecopsd_minimax_h3_ref2va_v1.5.safetensors", "LICENSE",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "codecopsd_minimax_h3_ref2va_v1.5.safetensors"),
     .name = "HikariDawn/CodecOPSD-H3-Ref2VA"},
    // AnyFlow 2.0 (NVlabs; dc-ai/AnyFlow2-LoRA-Collections): four-step
    // distillations of both DiTs by distributional trajectory regression,
    // published as torch files of a peft state_dict under its EMA (rank
    // 256, alpha 256) -- every block's attention and feed-forward, the
    // token refiner's, and the two output heads' CURVATURE heads (a LoRA
    // over 128 copies of each head, mixed per step:
    // MetalMiniMaxH3Transformer::basis_heads). Its `inference.yml` beside
    // each states the trunk, the bases, and the grid -- Euler on 1 - i /
    // (3 + final_step_size_scale), 0.5 for T2VA and 0.6 for Ref2VA, at
    // shifts 12 / 3 -- which the DiT reads it from, so it is fetched with
    // the adapter. A record per partition, each refused on the other DiT.
    // NOT fetched: the FLUX.1, FLUX.3 and Wan2.1 adapters beside them.
    // Apache-2.0.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "AnyFlow 2.0 4-step T2VA, rank 256 (NVlabs)",
     .hf_path = "dc-ai/AnyFlow2-LoRA-Collections",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"H3-T2VA-33B/AnyFlow2-H3-T2VA-33B-4step.pt",
               "H3-T2VA-33B/inference.yml", "LICENSE"},
     .needs_tokenizer_json = false,
     .name = "dc-ai/AnyFlow2-LoRA-Collections-h3-t2va"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "AnyFlow 2.0 4-step Ref2VA, rank 256 (NVlabs)",
     .hf_path = "dc-ai/AnyFlow2-LoRA-Collections",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"H3-Ref2VA-33B/AnyFlow2-H3-Ref2VA-33B-4step.pt",
               "H3-Ref2VA-33B/inference.yml", "LICENSE"},
     .needs_tokenizer_json = false,
     .name = "dc-ai/AnyFlow2-LoRA-Collections-h3-ref2va"},
    // HyperFlow H3 Flash (VideoRebirthAI/hyperflow-h3-flash; Video
    // Rebirth): MiniMax-H3 compressed and distilled to 4, 6 or 8 steps --
    // blocks left out (FL2VA 6, 21, 22; Ref2VA 9), low-rank projections,
    // ComfyUI's int8 ConvRot elsewhere, and a timestep embedder for each
    // step's ENDPOINT built in. Its ComfyUI single files, one a
    // partition, named by generate-video's dit_dir; the text encoder and
    // VAEs are the base's. The diffusers folders, the GGUFs and the bf16
    // copy are not fetched. MiniMax H3 Community License.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "14B",
     .variant = "HyperFlow H3 Flash, int8 ConvRot (4 / 6 / 8 steps)",
     .hf_path = "VideoRebirthAI/hyperflow-h3-flash",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"fl2va_int8_convrot_comfyui/"
               "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors",
               "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "fl2va_int8_convrot_comfyui/"
         "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors"),
     .name = "VideoRebirthAI/hyperflow-h3-flash-fl2va-int8-convrot"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "14B",
     .variant = "HyperFlow H3 Flash, int8 ConvRot (4 / 6 / 8 steps)",
     .hf_path = "VideoRebirthAI/hyperflow-h3-flash",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"ref2va_int8_convrot_comfyui/"
               "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot"
               ".safetensors",
               "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "ref2va_int8_convrot_comfyui/"
         "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors"),
     .name = "VideoRebirthAI/hyperflow-h3-flash-ref2va-int8-convrot"},
    // pi-H3 (Lakonik/pi-H3; Hansheng Chen et al.): pi-Flow v2 2- and
    // 4-step distillations of the FL2VA DiT -- text, first frame, last
    // frame -- trained on ComfyUI's PRUNED form, so they run on a pruned
    // DiT (the two records below, named by generate-video's dit_dir) with
    // the base's encoder and VAEs. Each is a rank-64 LoRA on the out and
    // feed-forward projections plus WHOLE-TENSOR OVERWRITES (every block's
    // pruned AdaLN, the output norm and heads; the DWD ones also blocks
    // 46-49 outright), applied whole while the adapter is live. Its grid
    // is the release's (pi-Flow's DX policy, one Euler step a step, shifts
    // 12 / 3), read off its header and its folder's step count. The DWD
    // adapters ("Decoding Without a Decoder", recommended) also carry a
    // pixel head: the last step's features decode straight to frames in
    // vae-decode, no VAE decoder. A record per adapter, each its folder.
    // NOT fetched: the int8 ConvRot copies (ComfyUI's spelling). MiniMax
    // H3 Community License.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "33B",
     .variant = "pruned DiT, int8 ConvRot (Comfy-Org; pi-H3's base)",
     .hf_path = "Comfy-Org/MiniMax-H3",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/minimax_h3_fl2va_pruned_int8_convrot"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
     .name = "Comfy-Org/MiniMax-H3-FL2VA-pruned-int8-convrot"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "33B",
     .variant = "pruned DiT, bf16 (Comfy-Org)",
     .hf_path = "Comfy-Org/MiniMax-H3",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"),
     .name = "Comfy-Org/MiniMax-H3-FL2VA-pruned-bf16"},
    // EverWorld-Omni-1.0 (EverWorld/EverWorld-Omni-1.0-ComfyUI): ONE
    // fine-tuned MiniMax-H3 DiT for every mode -- T2VA, I2VA, FL2VA,
    // Ref2VA and Compose2VA (references plus keyframes / guides in one
    // sequence, packed at ComfyUI's positions) -- as ComfyUI single
    // files. Base (50 steps, Euler) and Turbo (six re-noised steps on
    // knots shifted 12 / 3), each in five forms; the pruned ones carry a
    // 12-wide AdaLN curve (an uncentred SVD of the released one). Run with
    // a released partition's text encoder and VAEs (generate-video
    // dit_dir). MiniMax H3 Community License; NOT for use in the EU, UK,
    // Republic of Korea or USA. Workflows Apache-2.0.
    {.family = "EverWorld", .version = "Omni-1.0-Turbo", .param_class = "33B",
     .variant = "pruned DiT, int8 ConvRot (ComfyUI, 21 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_"
               "turbo_pruned_int8_convrot.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_"
         "turbo_pruned_int8_convrot.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-turbo-pruned-int8-convrot"},
    {.family = "EverWorld", .version = "Omni-1.0-Turbo", .param_class = "33B",
     .variant = "pruned DiT, fp8 scaled (ComfyUI, 21 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_"
               "turbo_pruned_fp8_scaled.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_"
         "turbo_pruned_fp8_scaled.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-turbo-pruned-fp8-scaled"},
    {.family = "EverWorld", .version = "Omni-1.0-Turbo", .param_class = "33B",
     .variant = "DiT, int8 ConvRot (ComfyUI, 34 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_"
               "turbo_int8_convrot.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_turbo_int8_convrot.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-turbo-int8-convrot"},
    {.family = "EverWorld", .version = "Omni-1.0-Turbo", .param_class = "33B",
     .variant = "DiT, fp8 scaled (ComfyUI, 34 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_"
               "turbo_fp8_scaled.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_turbo_fp8_scaled.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-turbo-fp8-scaled"},
    {.family = "EverWorld", .version = "Omni-1.0-Turbo", .param_class = "33B",
     .variant = "DiT, bf16 (ComfyUI, 66 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_turbo_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_turbo_bf16.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-turbo-bf16"},
    {.family = "EverWorld", .version = "Omni-1.0", .param_class = "33B",
     .variant = "pruned DiT, int8 ConvRot (ComfyUI, 21 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_"
               "pruned_int8_convrot.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_pruned_int8_convrot.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-pruned-int8-convrot"},
    {.family = "EverWorld", .version = "Omni-1.0", .param_class = "33B",
     .variant = "pruned DiT, fp8 scaled (ComfyUI, 21 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_"
               "pruned_fp8_scaled.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_pruned_fp8_scaled.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-pruned-fp8-scaled"},
    {.family = "EverWorld", .version = "Omni-1.0", .param_class = "33B",
     .variant = "DiT, int8 ConvRot (ComfyUI, 34 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_int8_convrot.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_int8_convrot.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-int8-convrot"},
    {.family = "EverWorld", .version = "Omni-1.0", .param_class = "33B",
     .variant = "DiT, fp8 scaled (ComfyUI, 34 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_fp8_scaled.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_fp8_scaled.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-fp8-scaled"},
    {.family = "EverWorld", .version = "Omni-1.0", .param_class = "33B",
     .variant = "DiT, bf16 (ComfyUI, 66 GB)",
     .hf_path = "EverWorld/EverWorld-Omni-1.0-ComfyUI",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"diffusion_models/everworld_omni_1.0_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/everworld_omni_1.0_bf16.safetensors"),
     .name = "EverWorld/EverWorld-Omni-1.0-bf16"},
    // Comfy-Org's INT8 ConvRot video VAE: the decoder's 144 transformer
    // linears int8 per row (ConvRot g256), widened per GEMM; the rest as
    // the fp16 file. 2.8 GB; the decoder holds 2.3 GB against 4.6.
    {.family = "MiniMax", .version = "H3-video-VAE-int8-ConvRot",
     .param_class = "VAE",
     .variant = "video VAE, int8 ConvRot decoder (Comfy-Org)",
     .hf_path = "Comfy-Org/MiniMax-H3",
     .model_type = "minimax-h3-vae",
     .files = {"vae/minimax_h3_video_vae_int8_convrot.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
     .name = "Comfy-Org/MiniMax-H3-video-vae-int8-convrot"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 4-step DWD (no VAE decoder), pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_4step_dwd_adapter/diffusion_pytorch_model.safetensors",
               "pi_h3_4step_dwd_adapter/config.json", "LICENSE.md",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_4step_dwd_adapter"),
     .name = "Lakonik/pi-H3-4step-dwd"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 2-step DWD (no VAE decoder), pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_2step_dwd_adapter/diffusion_pytorch_model.safetensors",
               "pi_h3_2step_dwd_adapter/config.json", "LICENSE.md",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_2step_dwd_adapter"),
     .name = "Lakonik/pi-H3-2step-dwd"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 4-step (VAE-decoded), pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_4step_adapter/diffusion_pytorch_model.safetensors",
               "pi_h3_4step_adapter/config.json", "LICENSE.md", "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_4step_adapter"),
     .name = "Lakonik/pi-H3-4step"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 2-step (VAE-decoded), pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_2step_adapter/diffusion_pytorch_model.safetensors",
               "pi_h3_2step_adapter/config.json", "LICENSE.md", "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_2step_adapter"),
     .name = "Lakonik/pi-H3-2step"},
    // pi-H3 1.5 (2026-12): the same four adapters retrained -- image-to-
    // video drifting less from its picture, DWD less flicker (self-
    // distilled) -- in folders of their own beside 1.0's, which stay.
    // Its grid differs (max_raw_t 1.0, final_step_size_scale 0.5); its
    // headers are 1.0's, so a released file is told by its weights, else
    // by its path (pi_flow_known_file, pi_flow_name_of). The release's
    // recommendation is now 1.5's 4-step DWD alone.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 1.5 4-step DWD (no VAE decoder; recommended), "
                "pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_1_5_4step_dwd_adapter/"
               "diffusion_pytorch_model.safetensors",
               "pi_h3_1_5_4step_dwd_adapter/config.json", "LICENSE.md",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_1_5_4step_dwd_adapter"),
     .name = "Lakonik/pi-H3-1.5-4step-dwd"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 1.5 2-step DWD (no VAE decoder), pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_1_5_2step_dwd_adapter/"
               "diffusion_pytorch_model.safetensors",
               "pi_h3_1_5_2step_dwd_adapter/config.json", "LICENSE.md",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_1_5_2step_dwd_adapter"),
     .name = "Lakonik/pi-H3-1.5-2step-dwd"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 1.5 4-step (VAE-decoded), pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors",
               "pi_h3_1_5_4step_adapter/config.json", "LICENSE.md",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_1_5_4step_adapter"),
     .name = "Lakonik/pi-H3-1.5-4step"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "pi-H3 1.5 2-step (VAE-decoded), pruned DiT",
     .hf_path = "Lakonik/pi-H3",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors",
               "pi_h3_1_5_2step_adapter/config.json", "LICENSE.md",
               "NOTICE"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("pi_h3_1_5_2step_adapter"),
     .name = "Lakonik/pi-H3-1.5-2step"},
    // DWD UltraFrame (Relic-Studios): a pi-Flow-style adapter on ComfyUI's
    // PRUNED Ref2VA DiT (the two Comfy-Org records below, named by
    // generate-video's dit_dir), in that model's own tensor names: LoRA
    // factors on 46 blocks' out / feed-forward projections plus whole-
    // tensor overwrites (every block's pruned AdaLN, blocks 46-49's
    // projections in ComfyUI's int8, the output norm and heads) and a DWD
    // pixel head, so the refine decodes in vae-decode with no VAE decoder.
    // It samples in TWO STAGES -- a draft at the low size on the first
    // steps of its grid, the LMS latent upscaler (the record after these),
    // then a refine of the upscaled draft on the rest, its soundtrack
    // carried and denoised again; the model config's `two_stage_mode`
    // picks fast (2 + 1 steps), cinema (3 + 1) or draft (1 + 1). AGPL-3.0
    // (the adapter); the bases MiniMax H3 Community License.
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "DWD UltraFrame two-stage (no VAE decoder), pruned DiT",
     .hf_path = "Relic-Studios/DWD-UltraFrame",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"DWD_Ultraframe.safetensors", "README.md"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_("DWD_Ultraframe.safetensors"),
     .name = "Relic-Studios/DWD-UltraFrame"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "33B",
     .variant = "pruned DiT, int8 ConvRot (Comfy-Org; DWD UltraFrame's "
                "base)",
     .hf_path = "Comfy-Org/MiniMax-H3",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"diffusion_models/minimax_h3_ref2va_pruned_int8_convrot"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot"
         ".safetensors"),
     .name = "Comfy-Org/MiniMax-H3-Ref2VA-pruned-int8-convrot"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "33B",
     .variant = "pruned DiT, bf16 (Comfy-Org)",
     .hf_path = "Comfy-Org/MiniMax-H3",
     .model_type = "minimax-h3-dit",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"),
     .name = "Comfy-Org/MiniMax-H3-Ref2VA-pruned-bf16"},
    // The LMS latent upscaler (Alissonerdx): Open-H3-Regenerate-2K's
    // network (the same tensors, stored F16), trained on its twice-
    // normalized latent (`normalization: release`); the upscaler DWD
    // UltraFrame's workflows run between its stages. The repo states no
    // licence of its own for it (its upstream terms).
    {.family = "MiniMax", .version = "H3-Ref2VA",
     .param_class = "latent upscaler",
     .variant = "H3 latent upscaler LMS v0.1 (Alissonerdx; DWD UltraFrame's)",
     .hf_path = "Alissonerdx/Minimax-H3-ComfyUI",
     .model_type = "minimax-h3-latent-upscaler",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"latent_upscaler/h3_upscaler_lms_v0.1.safetensors",
               "LICENSES.md", "LICENSE_MINIMAX_H3.txt"},
     .needs_tokenizer_json = false,
     .extra = local_subdir_extra_(
         "latent_upscaler/h3_upscaler_lms_v0.1.safetensors"),
     .name = "Alissonerdx/Minimax-H3-ComfyUI-lms-upscaler"},
    // Video Rebirth's HyperFlow: an 8-step FLOW-MAP self-distillation,
    // and not a Turbo adapter in the sense of the entries above. Beside
    // the ordinary per-block factors it carries an ENDPOINT timestep
    // embedder, so every step is conditioned on the interval it
    // integrates, (t, r), rather than on t -- see
    // MetalMiniMaxH3Transformer::FlowMap. That is detected from the
    // file's own header, and so is the rest of what it needs: the 9-point
    // sigma grid it was distilled on (the graph's `steps` is not used
    // while it is live) and the 12 / 3 shifts it was trained at, which
    // are this model's defaults.
    //
    // ONE FILE FOR BOTH PARTITIONS. Its header lists `transformer` and
    // `transformer_ref` as compatible and upstream loads the same file
    // onto both, so it is catalogued twice -- once per parent -- over
    // the same download.
    //
    // Split q/k/v (diffusers decomposition, fused here for the DiT
    // actually loaded), rank 256 / alpha 256 everywhere, 2.8 GB. The
    // timestep-MLP factors are f32 on purpose and stay f32 on the host.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "HyperFlow 8-step flow map v1.0 (Video Rebirth)",
     .hf_path = "videorebirth/hyperflow",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"minimax_h3_hyperflow_8step_v1.0.safetensors",
               "hyperflow.json", "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "videorebirth/hyperflow"},
    {.family = "MiniMax", .version = "H3-Ref2VA", .param_class = "LoRA",
     .variant = "HyperFlow 8-step flow map v1.0 (Video Rebirth)",
     .hf_path = "videorebirth/hyperflow",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-ref2va",
     .files = {"minimax_h3_hyperflow_8step_v1.0.safetensors",
               "hyperflow.json", "LICENSE", "NOTICE"},
     .needs_tokenizer_json = false,
     .name = "videorebirth/hyperflow-ref2va"},
    // The single-image VAE -- the one piece that lets an H3 latent
    // become a PICTURE.
    //
    // WHY IT IS NEEDED, and it is not a convenience. H3's encoder turns
    // a still into exactly 1 latent frame, and the chunked video decoder
    // cannot read that back: it spends `token_drop` latent frames
    // priming its temporal window, so it needs 7 before it emits
    // anything and refuses 1 outright. So the released model can encode
    // a picture it is unable to decode. This checkpoint's decoder was
    // fine-tuned to read one token on its own.
    //
    // VERIFIED against the released video VAE rather than taken from the
    // card: all 116 encoder tensors, `quant_conv` and both whitening
    // vectors are BYTE-IDENTICAL, while 439 of 440 decoder tensors and
    // `post_quant_conv` differ. The LATENT SPACE is therefore unchanged
    // and any H3 latent decodes here -- which is also why this attaches
    // to either partition and pins no parent: the same file serves
    // FL2VA and Ref2VA, and duplicating the entry to say so would
    // fetch 5.2 GB twice under two names.
    //
    // DO NOT PUT IT IN A VIDEO GRAPH. Upstream reports that its decoder
    // materially regresses multi-frame reconstruction -- patch-grid
    // ghosting and cross-frame mixing. Nothing about the weights
    // distinguishes the two files (same 562 names, same shapes), so the
    // two guards are the FILENAME, which loses to a `video_vae` one in
    // the component resolver's preference order, and the `h3_t1_direct`
    // flag in its metadata, which is what the decoder checks.
    {.family = "MiniMax", .version = "H3-Image-VAE", .param_class = "2.4B",
     .variant = "fp16 single-latent-frame decoder (Mamad8)",
     .hf_path = "Mamad8/MiniMax-H3-Image-VAE",
     .model_type = "minimax-h3-image-vae",
     .inputs = {"image"}, .outputs = {"image"},
     .files = {"minimax_h3_t1_image_vae_step1597.safetensors"},
     .weight_format = "comfyui",
     .needs_tokenizer_json = false,
     .name = "Mamad8/MiniMax-H3-Image-VAE"},
    // P-H3-Image (PrunaAI): an IMAGE model on MiniMax-H3 -- text-to-image
    // and instruction editing with up to 8 pictures, 8 steps, no CFG
    // (generative-models/minimax-h3/p-h3-image.h). Its DiT is FL2VA's
    // with a rank-128 adapter merged in; its text encoder a Qwen3-VL-4B
    // conditioning through a connector; its VAE H3's encoder with a
    // single-frame decoder. Three records over two repos:
    //   * the whole diffusers pipeline, the merged DiT included;
    //   * the same repo WITHOUT its DiT -- for a box that already holds
    //     MiniMax-H3's FL2VA, which runs P-H3-Image under PrunaAI's
    //     adapter (next) where the merged DiT would be 66 GB more;
    //   * that adapter (the Comfy repo's), on FL2VA.
    // The prompt upsampler (a Qwen3.5-9B) is its own record below.
    // MiniMax H3 Community License; the Qwen3-VL parts Apache-2.0.
    {.family = "P-H3", .version = "Image", .param_class = "33B",
     .variant = "diffusers, bf16 (PrunaAI)",
     .hf_path = "PrunaAI/P-H3-Image",
     .model_type = "p-h3-image",
     .inputs = {"text", "image"}, .outputs = {"image"},
     .files = {"LICENSE", "LICENSE-APACHE", "NOTICE", "README.md",
               "modular_model_index.json",
               "scheduler/scheduler_config.json",
               "audio_scheduler/scheduler_config.json",
               "processor/chat_template.jinja",
               "processor/processor_config.json", "processor/tokenizer.json",
               "processor/tokenizer_config.json",
               "tokenizer/chat_template.jinja", "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "text_connector/config.json",
               "text_connector/diffusion_pytorch_model.safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00002.safetensors",
               "text_encoder/model-00002-of-00002.safetensors",
               "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
               "transformer/config.json",
               "transformer/diffusion_pytorch_model.safetensors.index.json",
               "transformer/diffusion_pytorch_model-00001-of-00007.safetensors",
               "transformer/diffusion_pytorch_model-00002-of-00007.safetensors",
               "transformer/diffusion_pytorch_model-00003-of-00007.safetensors",
               "transformer/diffusion_pytorch_model-00004-of-00007.safetensors",
               "transformer/diffusion_pytorch_model-00005-of-00007.safetensors",
               "transformer/diffusion_pytorch_model-00006-of-00007.safetensors",
               "transformer/diffusion_pytorch_model-00007-of-00007"
               ".safetensors"},
     .needs_tokenizer_json = false,
     .name = "PrunaAI/P-H3-Image"},
    {.family = "P-H3", .version = "Image", .param_class = "4B",
     .variant = "encoder, connector and VAE -- the DiT is MiniMax-H3's "
                "FL2VA under PrunaAI's adapter (PrunaAI)",
     .hf_path = "PrunaAI/P-H3-Image",
     .model_type = "p-h3-image",
     .inputs = {"text", "image"}, .outputs = {"image"},
     .files = {"LICENSE", "LICENSE-APACHE", "NOTICE", "README.md",
               "modular_model_index.json",
               "scheduler/scheduler_config.json",
               "audio_scheduler/scheduler_config.json",
               "processor/chat_template.jinja",
               "processor/processor_config.json", "processor/tokenizer.json",
               "processor/tokenizer_config.json",
               "tokenizer/chat_template.jinja", "tokenizer/tokenizer.json",
               "tokenizer/tokenizer_config.json",
               "text_connector/config.json",
               "text_connector/diffusion_pytorch_model.safetensors",
               "text_encoder/config.json",
               "text_encoder/generation_config.json",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/model-00001-of-00002.safetensors",
               "text_encoder/model-00002-of-00002.safetensors",
               "vae/config.json", "vae/diffusion_pytorch_model.safetensors"},
     .needs_tokenizer_json = false,
     .name = "PrunaAI/P-H3-Image-no-dit"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "LoRA",
     .variant = "P-H3-Image on FL2VA, rank 128 (PrunaAI)",
     .hf_path = "PrunaAI/P-H3-Image-Comfy",
     .model_type = "minimax-h3-lora",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"loras/p-h3-image_lora_bf16.safetensors", "LICENSE",
               "LICENSE-APACHE", "NOTICE", "README.md"},
     .needs_tokenizer_json = false,
     .name = "PrunaAI/P-H3-Image-lora"},
    // MiniMax-H3-Image (MiniMaxAI): the H3 family's IMAGE model --
    // text-to-image and editing with up to 16 pictures at about 16
    // megapixels, 6 steps, no guidance (generative-models/minimax-h3/
    // minimax-h3-image.h). Its DiT is H3's stack without the audio
    // branch, with one output head per step beside it
    // (pdd_fused_heads.safetensors); its VAE H3's encoder with a 2D ViT
    // decoder. It does NOT carry its text encoder: model_index.json
    // names MiniMax-H3's `text_encoder/` (Qwen3-VL-32B, hidden state 50),
    // the second record -- the same files every MiniMax-H3 partition
    // carries, so a box holding FL2VA or Ref2VA needs neither download.
    // MiniMax-H3-Image Community License.
    {.family = "MiniMax", .version = "H3-Image", .param_class = "33B",
     .variant = "bf16 image generation and editing (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-H3-Image",
     .model_type = "minimax-h3-image",
     .inputs = {"text", "image"}, .outputs = {"image"},
     .files = {"LICENSE", "README.md", "model_index.json", "pdd_config.json",
               "pdd_fused_heads.safetensors", "processor/chat_template.json",
               "processor/merges.txt", "processor/preprocessor_config.json",
               "processor/tokenizer.json", "processor/tokenizer_config.json",
               "processor/video_preprocessor_config.json",
               "processor/vocab.json", "tokenizer/merges.txt",
               "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
               "tokenizer/vocab.json", "transformer/config.json",
               "transformer/model.safetensors.index.json",
               "transformer/model-00001-of-00012.safetensors",
               "transformer/model-00002-of-00012.safetensors",
               "transformer/model-00003-of-00012.safetensors",
               "transformer/model-00004-of-00012.safetensors",
               "transformer/model-00005-of-00012.safetensors",
               "transformer/model-00006-of-00012.safetensors",
               "transformer/model-00007-of-00012.safetensors",
               "transformer/model-00008-of-00012.safetensors",
               "transformer/model-00009-of-00012.safetensors",
               "transformer/model-00010-of-00012.safetensors",
               "transformer/model-00011-of-00012.safetensors",
               "transformer/model-00012-of-00012.safetensors",
               "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
               "examples/reference1.png", "examples/prompt.edit.txt",
               "examples/request.t2i.json"},
     .needs_tokenizer_json = false,
     .name = "MiniMaxAI/MiniMax-H3-Image"},
    {.family = "MiniMax", .version = "H3-Image", .param_class = "32B",
     .variant = "text encoder alone, MiniMax-H3's Qwen3-VL-32B (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-H3",
     .model_type = "minimax-h3-text-encoder",
     .parent_model_type = "minimax-h3-image",
     .files = {"text_encoder/chat_template.json", "text_encoder/config.json",
               "text_encoder/merges.txt",
               "text_encoder/model-00001-of-00014.safetensors",
               "text_encoder/model-00002-of-00014.safetensors",
               "text_encoder/model-00003-of-00014.safetensors",
               "text_encoder/model-00004-of-00014.safetensors",
               "text_encoder/model-00005-of-00014.safetensors",
               "text_encoder/model-00006-of-00014.safetensors",
               "text_encoder/model-00007-of-00014.safetensors",
               "text_encoder/model-00008-of-00014.safetensors",
               "text_encoder/model-00009-of-00014.safetensors",
               "text_encoder/model-00010-of-00014.safetensors",
               "text_encoder/model-00011-of-00014.safetensors",
               "text_encoder/model-00012-of-00014.safetensors",
               "text_encoder/model-00013-of-00014.safetensors",
               "text_encoder/model-00014-of-00014.safetensors",
               "text_encoder/model.safetensors.index.json",
               "text_encoder/preprocessor_config.json",
               "text_encoder/tokenizer.json",
               "text_encoder/tokenizer_config.json",
               "text_encoder/video_preprocessor_config.json",
               "text_encoder/vocab.json"},
     .needs_tokenizer_json = false,
     .name = "MiniMaxAI/MiniMax-H3-text-encoder"},
    // MiniMax-H3-Image-PE, MiniMax-H3-Image's PROMPT EXPANDER: a Qwen3.8-27B
    // fine-tune that reasons, then answers one JSON object -- a long caption
    // of the whole picture (`expanded_caption`) and a ratio -- for a short
    // request (its system and task prompts in prompt/, as its release's
    // scripts/expand_prompt.py sends them). Published only in ModelOpt
    // NVFP4 (generative-models/shared/nvfp4.h): every projection and the
    // head, the token table and the vision tower bf16. The qwen3.5 path
    // runs it natively on the k-quant route (KQ::kNVFP4). MiniMax-H3-Image
    // Community License, as the model it writes for.
    {.family = "MiniMax", .version = "H3-Image-PE", .param_class = "27B",
     .variant = "NVFP4 prompt expander (MiniMaxAI)",
     .hf_path = "MiniMaxAI/MiniMax-H3-Image-PE",
     .model_type = "qwen3.5", .needs_tokenizer_json = false},
    // A tiny autoencoder for LIVE PREVIEWS: it decodes a denoise step's
    // clean estimate onto generate-video's `preview` port at a small
    // fraction of the video VAE's cost. Named on minimax-h3-model-config's
    // `preview_vae`; see stages/latent-preview.h.
    //
    // madebyollin's `taeh3` first: it is TEMPORAL, so it decodes the
    // clip's real frame count and keeps the motion, and against the real
    // VAE it MEASURED 25.3 dB where Kijai's scored 23.3 on the same
    // latent. It is published in a GitHub repo, not on the Hub, so it is
    // fetched by URL (`url_files`) into `madebyollin/taehv/`.
    //
    // Kijai's is a 2D decoder -- one frame per latent frame, no temporal
    // structure -- so its preview plays a quarter of the clip's frames,
    // slowed to the same duration; each reproduces the LAST pixel frame
    // its latent frame covers. Both read the same latent space, so the
    // parent is nominal: both partitions take either.
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "TAE",
     .variant = "taeh3 temporal preview decoder (madebyollin)",
     .hf_path = "madebyollin/taehv",
     .model_type = "minimax-h3-tae",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"taeh3.safetensors"},
     .needs_tokenizer_json = false,
     .extra = catalog_url_files_extra(
         {{"https://raw.githubusercontent.com/madebyollin/taehv/main/"
           "safetensors/taeh3.safetensors",
           "taeh3.safetensors"}}),
     .name = "madebyollin/taeh3"},
    {.family = "MiniMax", .version = "H3-FL2VA", .param_class = "TAE",
     .variant = "2D tiny preview decoder (Kijai)",
     .hf_path = "Kijai/MiniMax-H3-TAE",
     .model_type = "minimax-h3-tae",
     .parent_model_type = "minimax-h3-fl2va",
     .files = {"vae_approx/taeh3.safetensors"},
     .needs_tokenizer_json = false},
    // MAGI-2's live-preview TAE: madebyollin's `taew2_2`, trained on Wan
    // 2.2 5B's latent -- which is MAGI-2's own (48 channels at 16x, 4x in
    // time, whitened by the same statistics), so the preview DiT's clean
    // estimate goes straight in. Temporal, its first latent frame one
    // frame (stages/latent-preview.h's leading trim). Against the
    // release's turbo decoder on a real 896x512x125 MAGI-2 latent it
    // MEASURED 36.3 dB (32.5 at worst), the clip in 0.45 s on an M5 Max.
    // Its `_super` sibling's temporal blocks are not read here. Fetched
    // by URL into `madebyollin/taehv/`, as `taeh3` is.
    {.family = "MAGI-2", .version = "preview", .param_class = "TAE",
     .variant = "taew2_2 temporal preview decoder (madebyollin)",
     .hf_path = "madebyollin/taehv",
     .model_type = "magi2-tae",
     .parent_model_type = "magi2",
     .files = {"taew2_2.safetensors"},
     .needs_tokenizer_json = false,
     .extra = catalog_url_files_extra(
         {{"https://raw.githubusercontent.com/madebyollin/taehv/main/"
           "safetensors/taew2_2.safetensors",
           "taew2_2.safetensors"}}),
     .name = "madebyollin/taew2_2"},
    // ---- Supplementary CoreML models (vpipe-supplement) --------------
    // One pre-converted *.mlpackage per .tar; all share ONE repo, so each
    // entry pins its archive + a distinct `name` (= registration key /
    // extract subdir) and sets extract_archive so the fetcher unpacks the
    // .tar and registers the contained .mlpackage. The model_type is the
    // compatibility hint the stages + web-ui filter on.
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "Vision tower CoreML 512x320 w8 (vpipe-supplement)",
     .hf_path = "tgo-app-dev/vpipe-supplement",
     .model_type = "qwen3.5-vision-encoder",
     .parent_model_type = "qwen3.5", .parent_param_class = "4B",
     .files = {"qwen3_5_mlx_4b_vision_vid_512x320_w8.tar"},
     .name = "qwen3_5_mlx_4b_vision_vid_512x320",
     .extract_archive = true},
    {.family = "Qwen", .version = "3.5", .param_class = "4B",
     .variant = "Vision tower CoreML 768x480 w8 (vpipe-supplement)",
     .hf_path = "tgo-app-dev/vpipe-supplement",
     .model_type = "qwen3.5-vision-encoder",
     .parent_model_type = "qwen3.5", .parent_param_class = "4B",
     .files = {"qwen3_5_mlx_4b_vision_vid_768x480_w8.tar"},
     .name = "qwen3_5_mlx_4b_vision_vid_768x480",
     .extract_archive = true},
    {.family = "Gemma", .version = "4", .param_class = "E4B",
     .variant = "Vision tower CoreML 768x480 w8 (vpipe-supplement)",
     .hf_path = "tgo-app-dev/vpipe-supplement",
     .model_type = "gemma4-vision-encoder",
     .parent_model_type = "gemma4", .parent_param_class = "E4B",
     .files = {"gemma4_mlx_e4b_vision_768x480_w8.tar"},
     .name = "gemma4_mlx_e4b_vision_768x480",
     .extract_archive = true},
    {.family = "YOLOX", .version = "L", .param_class = "1024x640",
     .variant = "CoreML w8 (vpipe-supplement)",
     .hf_path = "tgo-app-dev/vpipe-supplement",
     .model_type = "yolo",
     .files = {"yolox_l_1024x640_w8.tar"},
     .name = "yolox_l_1024x640",
     .extract_archive = true},
    {.family = "Silero", .version = "VAD v6", .param_class = "unified",
     .variant = "CoreML (vpipe-supplement)",
     .hf_path = "tgo-app-dev/vpipe-supplement",
     .model_type = "silero-vad",
     .files = {"silero-vad-unified-v6.tar"},
     .name = "silero_vad_unified_v6",
     .extract_archive = true},
    {.family = "BEATs", .version = "iter3+", .param_class = "AS2M",
     .variant = "Audio tagging CoreML 10s (vpipe-supplement)",
     .hf_path = "tgo-app-dev/vpipe-supplement",
     .model_type = "audio-tagging",
     .files = {"beats_as2m_10s.tar"},
     .name = "beats_as2m_10s",
     .extract_archive = true},
  };
  return kCatalog;
}

// The identity two entries must not share: the registration KEY (an
// explicit `name`, else the repo path) plus the file subset, because one
// repo legitimately publishes several models and they differ only in
// which files they pin (the two MiniMax-H3 partitions, the six
// vpipe-supplement archives).
std::string
catalog_identity_(const ModelCatalogEntry& e)
{
  std::string id = e.name.empty() ? e.hf_path : e.name;
  id += '\n';
  for (const auto& f : e.files) { id += f; id += '\x1f'; }
  return id;
}

// The published catalogue. Registration swaps in a new snapshot and
// RETAINS the old one, so a reference or element pointer handed out
// before the swap stays valid for the life of the process -- see the
// lifetime note on register_catalog_entries.
std::mutex&
catalog_mu_()
{
  static std::mutex mu;
  return mu;
}

const std::vector<ModelCatalogEntry>*& catalog_current_()   // guarded by mu
{
  static const std::vector<ModelCatalogEntry>* cur = nullptr;
  return cur;
}

std::vector<std::unique_ptr<const std::vector<ModelCatalogEntry>>>&
catalog_snapshots_()                                        // guarded by mu
{
  static std::vector<std::unique_ptr<const std::vector<ModelCatalogEntry>>> v;
  return v;
}

}  // namespace

const std::vector<ModelCatalogEntry>&
model_catalog()
{
  std::lock_guard<std::mutex> lk(catalog_mu_());
  const auto*& cur = catalog_current_();
  // Until a plugin contributes anything there is nothing to compose, so
  // the built-in table IS the catalogue -- no copy in the common case.
  if (cur == nullptr) { return builtin_catalog_(); }
  return *cur;
}

std::size_t
register_catalog_entries(std::vector<ModelCatalogEntry> entries)
{
  if (entries.empty()) { return 0; }
  std::lock_guard<std::mutex> lk(catalog_mu_());
  const auto*& cur = catalog_current_();
  const std::vector<ModelCatalogEntry>& base =
      cur != nullptr ? *cur : builtin_catalog_();

  std::unordered_set<std::string> seen;
  seen.reserve(base.size() * 2);
  for (const auto& e : base) { seen.insert(catalog_identity_(e)); }

  auto next = std::make_unique<std::vector<ModelCatalogEntry>>(base);
  std::size_t taken = 0;
  for (auto& e : entries) {
    if (e.hf_path.empty() && e.name.empty()) { continue; }
    if (!seen.insert(catalog_identity_(e)).second) { continue; }  // first-wins
    next->push_back(std::move(e));
    ++taken;
  }
  if (taken == 0) { return 0; }        // nothing new; keep the snapshot

  const std::vector<ModelCatalogEntry>* published = next.get();
  catalog_snapshots_().push_back(std::move(next));
  cur = published;
  return taken;
}

namespace {

// Append `v` to `out` if not already present (order-preserving dedupe).
void
push_unique_(std::vector<std::string>& out, const std::string& v)
{
  if (std::find(out.begin(), out.end(), v) == out.end()) {
    out.push_back(v);
  }
}

std::string
lower_(std::string s)
{
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

// Drop a case-insensitive prefix from `s` if present; returns whether it
// matched.
bool
strip_prefix_(std::string& s, const std::string& prefix)
{
  if (s.size() >= prefix.size()
      && lower_(s.substr(0, prefix.size())) == prefix) {
    s.erase(0, prefix.size());
    return true;
  }
  return false;
}

// Default input / output modalities by model_type, used when an entry
// does not record them explicitly (keeps I/O correct + DRY across the
// many same-type entries; an entry may still override via inputs/outputs).
// Published as catalog_default_io() below: model-register derives the
// same I/O for a model it detects on disk, so a registered model reads
// identically to a catalogued one.
void
default_io_(const std::string& mt, std::vector<std::string>& in,
            std::vector<std::string>& out)
{
  auto set = [&](std::initializer_list<const char*> i,
                 std::initializer_list<const char*> o) {
    for (const char* s : i) { in.emplace_back(s); }
    for (const char* s : o) { out.emplace_back(s); }
  };
  if (mt == "qwen3.5" || mt == "qwen3.6") {
    set({"text", "image", "video"}, {"text"});
  } else if (mt == "qwen4") {
    // Qwen4: text and pictures (its vision tower), text out.
    set({"text", "image"}, {"text"});
  } else if (mt == "qwen3.8-flash") {
    // Its vision tower is not wired yet: text in, text out.
    set({"text"}, {"text"});
  } else if (mt == "deepseek-v4.1") {
    // Its vision tower is not wired yet: text in, text out.
    set({"text"}, {"text"});
  } else if (mt == "qwen3-asr") {
    set({"audio"}, {"text"});
  } else if (mt == "muse-glimmer") {
    // Muse Glimmer: text and images in (the mmproj's tower), text out;
    // video as frames.
    set({"text", "image", "video"}, {"text"});
  } else if (mt == "inkling2") {
    // Inkling 2: text and images in (the mmproj's tower), text out;
    // video as frames.
    set({"text", "image", "video"}, {"text"});
  } else if (mt == "lfm3-vl") {
    // LFM3-VL: text and images in (its own tower), text out; video as
    // frames.
    set({"text", "image", "video"}, {"text"});
  } else if (mt == "lfm3") {
    set({"text"}, {"text"});
  } else if (mt == "mistral3") {
    // Ministral-3: text and images in (the Pixtral tower), text out.
    set({"text", "image"}, {"text"});
  } else if (mt == "gemma4" || mt == "gemma4_unified") {
    // Both the effective (e4b) and the unified (12B/31B/26B-A4B) Gemma-4
    // models are multimodal-in / text-out.
    set({"text", "image", "audio", "video"}, {"text"});
  } else if (mt == "moss-tts" || mt == "moss-tts-local"
             || mt == "moss-tts-realtime") {
    set({"text"}, {"audio"});
  } else if (mt == "moss-codec" || mt == "moss-codec-v2") {
    set({"audio"}, {"audio"});
  } else if (mt == "yue2" || mt == "fish-drama3" ||
             mt == "minimax-music3" || mt == "ace-music" ||
             mt == "moss-soundeffect") {
    set({"text"}, {"audio"});
  } else if (mt == "yue2-vae") {
    set({"audio"}, {"audio"});
  } else if (mt == "bs-roformer") {
    // A source separator: music in, one source and its complement out.
    set({"audio"}, {"audio"});
  } else if (mt == "rife") {
    // A frame interpolator: frames in, more (or retimed) frames out.
    set({"video"}, {"video"});
  } else if (mt == "sapiens-pose" || mt == "rtmw") {
    // Sapiens pose, RTMW: a picture or a video's frames in, each
    // person's keypoints out (pose-estimate).
    set({"image", "video"}, {"pose"});
  } else if (mt == "sapiens2-normal") {
    // Sapiens 2 normal: a picture or a video's frames in, each pixel's
    // surface normal out (normal-estimate).
    set({"image", "video"}, {"normals"});
  } else if (mt == "sam3") {
    // SAM 3: a picture or a video's frames (and a prompt) in, each
    // instance's mask out (segment).
    set({"image", "video"}, {"mask"});
  } else if (mt == "sapiens2-matting") {
    // Sapiens 2 matting: a picture or a video's frames in, its people's
    // alpha matte and foreground out (segment).
    set({"image", "video"}, {"mask"});
  } else if (mt == "person-reid") {
    // PersonViT: a picture or a video's frames (and its persons' boxes)
    // in, each person's identity out (person-reid).
    set({"image", "video"}, {"identity"});
  } else if (mt == "depth-pro2") {
    // Depth Pro 2: a picture or a video in, its depth out
    // (depth-estimate).
    set({"image", "video"}, {"image", "video"});
  } else if (mt == "kandinsky-image-sr") {
    // Kandinsky ImageSR: a picture in, the same picture restored or
    // upscaled out (kandinsky-image-sr). No prompt.
    set({"image"}, {"image"});
  } else if (mt == "esrgan") {
    // An RRDB ESRGAN: a picture in, the upscaled picture out
    // (esrgan-upscale). No prompt.
    set({"image"}, {"image"});
  } else if (mt == "krea2" || mt == "flux2" || mt == "qwen-image-edit"
             || mt == "flux3" || mt == "fibo2" || mt == "ideogram46") {
    set({"text", "image"}, {"image"});
  } else if (mt == "moss-image") {
    // Text to image only: no reference path in this family.
    set({"text"}, {"image"});
  } else if (mt == "qwen-image") {
    // The text-to-image half of the Qwen-Image family: no reference
    // image, which is the whole difference between it and the edit
    // model it is otherwise architecturally identical to. Saying
    // {"text", "image"} here would offer it to a stage that needs an
    // image input and hand that stage a checkpoint with nowhere to put
    // one.
    set({"text"}, {"image"});
  } else if (mt == "qwen-image-21") {
    // 2.1 is the case the split above does not have: ONE checkpoint
    // that answers both tasks, because a reference image occupies
    // vision slots the text encoder reserved rather than a separate
    // conditioning path. So it belongs in {"text", "image"} even though
    // it generates from a bare prompt too -- the image input is
    // optional, not absent, and splitting it into two model_types the
    // way qwen-image / qwen-image-edit are split would describe two
    // checkpoints where there is one.
    set({"text", "image"}, {"image"});
  } else if (mt == "z-image") {
    // Text-to-image ONLY. The family's editing checkpoint
    // (Z-Image-Edit) and its omni base are not released, and this
    // model has no vision tower and no reference path at all -- so
    // {"text", "image"} would offer it to a stage that needs an image
    // input and hand it a checkpoint with nowhere to put one.
    set({"text"}, {"image"});
  } else if (mt == "wan-i2v") {
    // The one family here that OUTPUTS video: a prompt plus a first-frame
    // image in, a clip out.
    set({"text", "image"}, {"video"});
  } else if (mt == "wan-t2v") {
    set({"text"}, {"video"});
  } else if (mt == "flashvsr") {
    // RESTORATION: a low-quality clip in, the same clip at 4x out. No
    // prompt -- the conditioning is a constant the checkpoint ships.
    set({"video"}, {"video"});
  } else if (mt == "relayvsr") {
    // RelayVSR: frames in, the same frames at 4x (or 2x) out
    // (relayvsr-upscale).
    set({"video"}, {"video"});
  } else if (mt == "seedvr2") {
    // SeedVR2: pictures or a clip in, the same restored at the resize's
    // size out (seedvr2-upscale).
    set({"image", "video"}, {"image", "video"});
  } else if (mt == "vidu-s3") {
    // Vidu S3 Avatar: a picture, a soundtrack and a prompt in, a talking
    // clip and its soundtrack out (vidu-s3-generate); Editing's record
    // states its own (a clip, pictures and an instruction in).
    set({"text", "image", "audio"}, {"video", "audio"});
  } else if (mt == "magi2-base") {
    // MAGI-2: a prompt (and optionally a first frame) in, a clip and its
    // soundtrack out, from one denoise over both.
    set({"text", "image"}, {"video", "audio"});
  } else if (mt == "magi2") {
    // MAGI-2-preview: a prompt (and optionally a picture) in, a clip and
    // its soundtrack out, from one denoise over both.
    set({"text", "image"}, {"video", "audio"});
  } else if (mt == "minimax-h3-fl2va") {
    // The only entry whose OUTPUT is two modalities: one denoise loop
    // over one packed sequence emits the clip and its soundtrack
    // together. Images are optional (zero, one or two keyframes), so the
    // text-only t2va task is the same checkpoint.
    set({"text", "image"}, {"video", "audio"});
  } else if (mt == "minimax-h3-ref2va") {
    // The reference-conditioned partition of the same checkpoint: it
    // takes VIDEO and AUDIO references besides the prompt and stills.
    //
    // Absent from this table until now, and the gap only showed on a
    // model registered FROM DISK -- a fetched one carries the I/O its
    // catalogue entry records. So every locally quantized Ref2VA had no
    // modalities at all, and a picker that filters on need_inputs hid
    // it from exactly the stages that would use it.
    set({"text", "image", "video", "audio"}, {"video", "audio"});
  } else if (mt == "minimax-h3-image-vae") {
    // A VAE and nothing else: pixels in, pixels out, with no prompt and
    // no denoise anywhere in it. It is listed as its own model rather
    // than as a supplement because it is a COMPLETE autoencoder -- the
    // frozen H3 encoder plus a decoder retrained to read one latent
    // frame -- so it round-trips a picture on its own, and because the
    // same file serves both H3 partitions.
    set({"image"}, {"image"});
  } else if (mt == "boogu-image-edit") {
    set({"text", "image"}, {"image"});
  } else if (mt == "boogu-image") {
    // The t2i instantiation takes no reference image (the edit
    // checkpoints, "boogu-image-edit", are the image-conditioned ones).
    set({"text"}, {"image"});
  } else if (mt == "yolo") {
    set({"image"}, {});
  } else if (mt == "silero-vad" || mt == "audio-tagging") {
    set({"audio"}, {});
  } else if (mt == "qwen3.5-vision-encoder"
             || mt == "gemma4-vision-encoder") {
    set({"image", "video"}, {});
  } else if (const FlexData* p = genai::detect::for_model_type(mt)) {
    // A REGISTERED family's own modalities. A CATALOGUED model carries
    // its own on the entry; this is the other half -- a model detected
    // on disk, whose type is all there is to go on.
    for (std::string& s : genai::detect::strings(p, genai::detect::kInputs)) {
      in.push_back(std::move(s));
    }
    for (std::string& s :
         genai::detect::strings(p, genai::detect::kOutputs)) {
      out.push_back(std::move(s));
    }
  }
  // Datasets (eval-*) and unknown types keep empty I/O.
}

}  // namespace

std::vector<std::string>
catalog_families()
{
  std::vector<std::string> out;
  for (const auto& e : model_catalog()) {
    push_unique_(out, e.family);
  }
  return out;
}

std::vector<std::string>
catalog_versions(const std::string& family)
{
  std::vector<std::string> out;
  for (const auto& e : model_catalog()) {
    if (e.family == family) {
      push_unique_(out, e.version);
    }
  }
  return out;
}

std::vector<std::string>
catalog_param_classes(const std::string& family, const std::string& version)
{
  std::vector<std::string> out;
  for (const auto& e : model_catalog()) {
    if (e.family == family && e.version == version) {
      push_unique_(out, e.param_class);
    }
  }
  return out;
}

std::vector<std::string>
catalog_variants(const std::string& family, const std::string& version,
                 const std::string& param_class)
{
  std::vector<std::string> out;
  for (const auto& e : model_catalog()) {
    if (e.family == family && e.version == version
        && e.param_class == param_class) {
      push_unique_(out, e.variant);
    }
  }
  return out;
}

const ModelCatalogEntry*
catalog_find(const std::string& family, const std::string& version,
             const std::string& param_class, const std::string& variant)
{
  for (const auto& e : model_catalog()) {
    if (e.family == family && e.version == version
        && e.param_class == param_class && e.variant == variant) {
      return &e;
    }
  }
  return nullptr;
}

const ModelCatalogEntry*
catalog_by_path(const std::string& hf_path)
{
  for (const auto& e : model_catalog()) {
    if (e.hf_path == hf_path) {
      return &e;
    }
  }
  return nullptr;
}

std::vector<const ModelCatalogEntry*>
catalog_all_by_path(const std::string& hf_path)
{
  std::vector<const ModelCatalogEntry*> out;
  for (const auto& e : model_catalog()) {
    if (e.hf_path == hf_path) { out.push_back(&e); }
  }
  return out;
}

const ModelCatalogEntry*
catalog_pick_variant(const std::vector<const ModelCatalogEntry*>& cands,
                     const std::string& variant,
                     std::vector<const ModelCatalogEntry*>* matched)
{
  if (matched != nullptr) { matched->clear(); }
  if (cands.empty()) { return nullptr; }
  if (variant.empty()) {
    // Nothing to match on: only a single candidate is unambiguous.
    if (cands.size() != 1) { return nullptr; }
    if (matched != nullptr) { matched->push_back(cands.front()); }
    return cands.front();
  }
  auto lower = [](std::string v) {
    for (char& c : v) { c = (char)tolower((unsigned char)c); }
    return v;
  };
  const std::string w = lower(variant);
  std::vector<const ModelCatalogEntry*> exact, part;
  for (const ModelCatalogEntry* e : cands) {
    const std::string fields[] = {lower(e->version), lower(e->variant),
                                  lower(e->name), lower(e->model_type)};
    bool is_exact = false, is_part = false;
    for (const std::string& f : fields) {
      if (f.empty()) { continue; }
      if (f == w) { is_exact = true; }
      else if (f.find(w) != std::string::npos) { is_part = true; }
    }
    if (!is_exact && variant_alias_hit_(*e, w)) { is_exact = true; }
    if (is_exact)     { exact.push_back(e); }
    else if (is_part) { part.push_back(e); }
  }
  // An exact hit anywhere outranks every substring hit; only within one
  // tier does a tie mean ambiguity.
  const std::vector<const ModelCatalogEntry*>& hits =
      exact.empty() ? part : exact;
  if (matched != nullptr) { *matched = hits; }
  return hits.size() == 1 ? hits.front() : nullptr;
}

const ModelCatalogEntry*
catalog_by_name(const std::string& name)
{
  if (name.empty()) {
    return nullptr;
  }
  for (const auto& e : model_catalog()) {
    if (e.name == name) {
      return &e;
    }
  }
  return nullptr;
}

std::vector<std::pair<std::string, std::string>>
catalog_url_files(const ModelCatalogEntry& e)
{
  std::vector<std::pair<std::string, std::string>> out;
  if (!e.extra.is_object()) { return out; }
  FlexData extra = e.extra;
  auto o = extra.as_object();
  if (!o.contains(catalog_extra::kUrlFiles)) { return out; }
  FlexData list = o.at(catalog_extra::kUrlFiles);
  if (!list.is_array()) { return out; }
  auto a = list.as_array();
  for (std::size_t i = 0; i < a.size(); ++i) {
    FlexData pair = a.at(i);
    if (!pair.is_array()) { continue; }
    auto pa = pair.as_array();
    if (pa.size() != 2) { continue; }
    std::string url(pa.at(0).as_string(""));
    std::string dest(pa.at(1).as_string(""));
    if (!url.empty() && !dest.empty()) {
      out.emplace_back(std::move(url), std::move(dest));
    }
  }
  return out;
}

FlexData
catalog_url_files_extra(
    std::vector<std::pair<std::string, std::string>> files)
{
  FlexData list = FlexData::make_array();
  for (auto& [url, dest] : files) {
    FlexData pair = FlexData::make_array();
    pair.as_array().push_back(FlexData::make_string(url));
    pair.as_array().push_back(FlexData::make_string(dest));
    list.as_array().push_back(std::move(pair));
  }
  FlexData extra = FlexData::make_object();
  extra.as_object().insert_or_assign(catalog_extra::kUrlFiles, std::move(list));
  return extra;
}

std::string
catalog_category(const ModelCatalogEntry& e)
{
  if (!e.dataset_files.empty()) {
    return "dataset";
  }
  if (!e.parent_model_type.empty()) {
    return "supplement";
  }
  return "model";
}

void
catalog_default_io(const std::string& model_type,
                   std::vector<std::string>& in,
                   std::vector<std::string>& out)
{
  default_io_(model_type, in, out);
}

FlexData
catalog_entry_to_flex(const ModelCatalogEntry& e)
{
  FlexData doc = FlexData::make_object();
  auto o = doc.as_object();
  o.insert("family", FlexData::make_string(e.family));
  o.insert("version", FlexData::make_string(e.version));
  o.insert("param_class", FlexData::make_string(e.param_class));
  o.insert("variant", FlexData::make_string(e.variant));
  o.insert("hf_path", FlexData::make_string(e.hf_path));
  o.insert("model_type", FlexData::make_string(e.model_type));
  o.insert("category", FlexData::make_string(catalog_category(e)));
  if (!e.name.empty()) {
    o.insert("name", FlexData::make_string(e.name));
  }
  if (!e.parent_model_type.empty()) {
    o.insert("parent_model_type",
             FlexData::make_string(e.parent_model_type));
  }
  if (!e.parent_param_class.empty()) {
    o.insert("parent_param_class",
             FlexData::make_string(e.parent_param_class));
  }
  // Input / output modalities: explicit if recorded, else derived.
  std::vector<std::string> in = e.inputs, out = e.outputs;
  if (in.empty() && out.empty()) {
    default_io_(e.model_type, in, out);
  }
  FlexData ia = FlexData::make_array();
  {
    auto a = ia.as_array();
    for (const auto& s : in) {
      a.push_back(FlexData::make_string(s));
    }
  }
  FlexData oa = FlexData::make_array();
  {
    auto a = oa.as_array();
    for (const auto& s : out) {
      a.push_back(FlexData::make_string(s));
    }
  }
  o.insert("inputs", std::move(ia));
  o.insert("outputs", std::move(oa));
  return doc;
}

std::string
normalize_hf_path(const std::string& input)
{
  std::string s = input;
  // Trim surrounding whitespace.
  auto not_space = [](unsigned char c) { return !std::isspace(c); };
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
  s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
  if (s.empty()) {
    return {};
  }
  // Strip scheme + host so both full URLs and bare paths normalise.
  strip_prefix_(s, "https://");
  strip_prefix_(s, "http://");
  strip_prefix_(s, "www.");
  strip_prefix_(s, "huggingface.co/");
  // Drop query / fragment.
  s = s.substr(0, s.find_first_of("?#"));

  // Take the first two non-empty '/'-separated segments: owner/repo.
  std::string owner, repo;
  size_t i = 0;
  auto next_segment = [&](std::string& dst) {
    while (i < s.size() && s[i] == '/') { ++i; }
    size_t start = i;
    while (i < s.size() && s[i] != '/') { ++i; }
    dst = s.substr(start, i - start);
  };
  next_segment(owner);
  next_segment(repo);
  if (owner.empty() || repo.empty()) {
    return {};
  }
  return owner + "/" + repo;
}

std::vector<HfFile>
hf_tree_files(const FlexData& tree_json)
{
  std::vector<HfFile> out;
  if (!tree_json.is_array()) {
    return out;
  }
  auto arr = tree_json.as_array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    FlexData entry = arr.at(i);   // own a copy; views dangle off temporaries
    if (!entry.is_object()) {
      continue;
    }
    auto obj = entry.as_object();
    const std::string type = obj.contains("type")
        ? std::string(obj.at("type").as_string("")) : "";
    if (type != "file") {
      continue;
    }
    if (!obj.contains("path")) {
      continue;
    }
    std::string path(obj.at("path").as_string(""));
    if (path.empty()) {
      continue;
    }
    HfFile f;
    f.path = std::move(path);
    f.size = obj.contains("size") ? obj.at("size").as_uint(0) : 0;
    f.git_oid = obj.contains("oid")
        ? std::string(obj.at("oid").as_string("")) : "";
    f.xet_hash = obj.contains("xetHash")
        ? std::string(obj.at("xetHash").as_string("")) : "";
    // The LFS block is present only for the files git does not store
    // itself -- which is to say, exactly the multi-GB shards where a
    // truncated or resumed download is worth checking.
    if (obj.contains("lfs")) {
      FlexData lfs = obj.at("lfs");        // own it; the view dangles
      if (lfs.is_object()) {
        auto lo = lfs.as_object();
        if (lo.contains("oid")) {
          f.sha256 = std::string(lo.at("oid").as_string(""));
        }
        // The LFS size is the authority when both are given: `size` on
        // the outer entry is the pointer file's for some revisions.
        if (lo.contains("size")) {
          const std::uint64_t n = lo.at("size").as_uint(0);
          if (n > 0) { f.size = n; }
        }
      }
    }
    out.push_back(std::move(f));
  }
  return out;
}

}
