// lm-run-memory.cc -- see lm-run-memory.h.

#include "generative-models/lm-run-memory.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-bag.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "generative-models/deepseek-v41/deepseek-v41-config.h"
#include "generative-models/deepseek-v41/metal-deepseek-v41-model.h"
#include "generative-models/gemma4/metal-gemma-model.h"
#include "generative-models/inkling2/metal-inkling2-model.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/lfm3/metal-lfm3-model.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/llama3/metal-llama-model.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/model-loader.h"
#include "generative-models/qwen3/metal-qwen-model.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <system_error>

namespace vpipe::genai {

namespace {

// A checkpoint whose every quantized module shares the section's one
// width: MLX affine with no per-module entry. A dense checkpoint (no
// section), a mixed pack (an entry of its own, or `false`, per departing
// module) and a GGUF file run the MLP's second buffer and the dequant
// scratch.
bool
uniform_affine_(const std::string& dir, const ModelConfig& c)
{
  if (dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0) {
    return false;
  }
  const FlexData q = bag::value(c.extra, model_config::kQuantization);
  if (!q.is_object()) { return false; }
  for (const auto& [k, v] : q.as_object()) {
    (void)k;
    if (v.is_object() || v.is_bool()) { return false; }
  }
  return true;
}

// Whether a Qwen-path checkpoint loads its stack DENSE (MetalQwenModel::
// dense_checkpoint), under whichever tensor prefix it was saved with --
// the loader finds its own at load; the plan tries the ones in use, and
// the first that holds layer 0 decides. A GGUF never does.
bool
dense_qwen_(const std::string& dir, const MetalQwenModel::Config& c)
{
  if (dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0) {
    return false;
  }
  auto wts = MetalLlamaWeights::open_model(dir);
  if (!wts.has_value()) { return false; }
  for (const std::string& stem :
       {c.weight_prefix + c.model_seg, std::string("model.language_model."),
        std::string("model."), std::string("language_model.model."),
        std::string("language_model."), std::string()}) {
    const std::string l0 = stem + "layers.0.";
    if (wts->has(l0 + "mlp.down_proj.weight") ||
        wts->has(l0 + "mlp.down_proj.scales") ||
        wts->has(l0 + "mlp.experts.down_proj") ||
        wts->has(l0 + "mlp.switch_mlp.down_proj.weight")) {
      return MetalQwenModel::dense_checkpoint(*wts, stem + "layers.");
    }
  }
  return false;
}

// The K/V `shape` can hold on a model whose contexts stop at `cap` tokens.
std::int64_t
kv_bound_(const LmRunShape& shape, std::int64_t cap)
{
  const std::int64_t ctxs = std::max(shape.contexts, 1);
  cap = std::max<std::int64_t>(cap, 1);
  std::int64_t kv = std::max<std::int64_t>(shape.kv_tokens, 1);
  if (shape.branch_tokens > 0) {
    kv = std::min(kv, cap) + (ctxs - 1) * shape.branch_tokens;
  } else {
    kv = std::min(kv, ctxs * cap);
  }
  const std::int64_t pool =
      (std::int64_t)std::max(shape.page_tokens, 1) *
      (std::int64_t)std::max<std::uint32_t>(shape.max_pages, 1);
  return std::max<std::int64_t>(std::min(kv, pool), 1);
}

}  // namespace

LmFamily
lm_family(const std::string& a)
{
  if (a == "LlamaForCausalLM") { return LmFamily::kLlama; }
  if (a == "Qwen3_5ForConditionalGeneration" ||
      a == "Qwen3_5MoeForConditionalGeneration" ||
      qwen4_hc_architecture(a) ||
      a == "Qwen3ASRForConditionalGeneration" || a == "MossTTSLocalModel" ||
      a == "MossTTSRealtime" || a == "Mistral3ForConditionalGeneration") {
    return LmFamily::kQwen;
  }
  if (a == "Gemma4ForConditionalGeneration" ||
      a == "Gemma4UnifiedForConditionalGeneration") {
    return LmFamily::kGemma;
  }
  if (a == "DeepseekV41ForCausalLM") { return LmFamily::kDeepseekV41; }
  if (a == "Lfm3VlForConditionalGeneration" || a == "Lfm3ForCausalLM") {
    return LmFamily::kLfm3;
  }
  if (a == "Inkling2LoopForConditionalGeneration") {
    return LmFamily::kInkling2;
  }
  if (a == "MuseGlimmerForConditionalGeneration") {
    return LmFamily::kMuseGlimmer;
  }
  return LmFamily::kNone;
}

std::size_t
lm_run_bytes(const SessionContextIntf* session, const std::string& dir,
             const LmRunShape& shape)
{
  if (dir.empty()) { return 0; }
  ModelLoader loader(session);
  const auto mc = loader.load_config(dir);
  if (!mc.has_value() || mc->hidden <= 0) { return 0; }
  const metal_compute::MetalCompute* gpu =
      session != nullptr && session->services() != nullptr
          ? session->services()->metal_compute()
          : nullptr;
  const bool cores = gpu != nullptr && gpu->supports_matrix_cores();
  const int ctxs = std::max(shape.contexts, 1);
  switch (lm_family(mc->architecture)) {
    case LmFamily::kQwen: {
      MetalQwenModel::Config c = MetalQwenModel::config_from(*mc);
      c.page_tokens = shape.page_tokens;
      c.max_pages = (int)shape.max_pages;
      const std::int64_t kv = kv_bound_(shape, c.max_seq);
      const bool affine = uniform_affine_(dir, *mc);
      // the int8 prefill as its context decides (VPIPE_I8_GEMM and
      // VPIPE_I8_TIER win)
      bool i8 = shape.i8_prefill;
      if (const char* e = std::getenv("VPIPE_I8_GEMM")) {
        i8 = std::atoi(e) != 0;
      }
      int tier = shape.i8_tier;
      if (const char* e = std::getenv("VPIPE_I8_TIER")) {
        const std::string t = e;   // the context's spellings
        tier = t == "accurate" || t == "0" ? 0
               : t == "fast" || t == "1"   ? 1
               : t == "token" || t == "2"  ? 2
                                           : tier;
      }
      return MetalQwenModel::run_bytes(c, kv, ctxs, shape.one_pass, !affine,
                                       cores, shape.prompt_rows,
                                       !affine && dense_qwen_(dir, c), i8,
                                       tier, shape.spec_contexts);
    }
    case LmFamily::kGemma: {
      // as LoadedLanguageModel loads it: the pool capped at 128 pages, the
      // context at the pool
      MetalGemmaModel::Config c = MetalGemmaModel::config_from(*mc);
      const std::int64_t pages =
          std::min<std::int64_t>(shape.max_pages > 0 ? shape.max_pages : 128,
                                 128);
      c.max_seq = (int)std::min<std::int64_t>(
          (std::int64_t)shape.page_tokens * pages, 1 << 20);
      const FlexData tc = bag::value(mc->extra, model_config::kTextConfig);
      const bool wide = bag::flag(tc, "use_double_wide_mlp", false);
      const std::int64_t kv = kv_bound_(shape, c.max_seq);
      return MetalGemmaModel::run_bytes(c, kv, ctxs,
                                        !uniform_affine_(dir, *mc), wide,
                                        cores);
    }
    case LmFamily::kLlama: {
      // as LoadedLanguageModel loads it (make_metal_cfg_)
      MetalLlamaModel::Config c;
      c.n_layers = mc->n_layers;
      c.hidden = mc->hidden;
      c.n_heads = mc->n_heads;
      c.n_kv_heads = mc->n_kv_heads;
      c.head_dim = mc->head_dim;
      c.ffn_inner = mc->ffn_inner;
      c.vocab = mc->vocab_size;
      c.max_seq = 2048;
      c.page_tokens = shape.page_tokens;
      c.max_pages = (int)shape.max_pages;
      return MetalLlamaModel::run_bytes(c, kv_bound_(shape, c.max_seq));
    }
    case LmFamily::kDeepseekV41: {
      DeepseekV41Config dc;
      std::string err;
      if (!DeepseekV41Config::from_dir(dir, &dc, &err)) { return 0; }
      const MetalDeepseekV41Model::Options o;
      const int ctx = (int)kv_bound_(shape, 1 << 20);
      return MetalDeepseekV41Model::run_bytes(dc, o.max_rows, ctx,
                                              shape.draft_head) +
             (std::size_t)(ctxs - 1) *
                 MetalDeepseekV41Model::context_bytes(dc, 0);
    }
    case LmFamily::kLfm3: {
      // as LoadedLanguageModel loads it (MetalLfm3ModelExec)
      MetalLfm3Model::Config c;
      if (!MetalLfm3Model::Config::from_dir(dir, &c, nullptr)) { return 0; }
      c.page_tokens = shape.page_tokens;
      c.max_pages = (int)shape.max_pages;
      // the int8 prefill as its context decides (VPIPE_I8_GEMM wins)
      bool i8 = shape.i8_prefill;
      if (const char* e = std::getenv("VPIPE_I8_GEMM")) {
        i8 = std::atoi(e) != 0;
      }
      return MetalLfm3Model::run_bytes(c, kv_bound_(shape, c.max_seq), ctxs,
                                       i8 && cores);
    }
    case LmFamily::kInkling2: {
      // as LoadedLanguageModel loads it (MetalInkling2ModelExec): `dir`
      // the GGUF file
      MetalInkling2Model::Config c;
      auto g = GgufFile::open(find_gguf_in_dir(dir));
      if (!g || !MetalInkling2Model::Config::from_gguf(*g, &c, nullptr)) {
        return 0;
      }
      c.page_tokens = shape.page_tokens;
      c.max_pages = (int)shape.max_pages;
      const std::int64_t kv = kv_bound_(shape, c.max_seq);
      // with its DSpark drafter, what that runs in too
      return MetalInkling2Model::run_bytes(c, kv, ctxs) +
             (shape.draft_head
                  ? MetalInkling2Model::dspark_run_bytes(c, kv, ctxs) : 0);
    }
    case LmFamily::kMuseGlimmer: {
      // as LoadedLanguageModel loads it (MetalMuseGlimmerModelExec): `dir`
      // the GGUF file or its folder
      MetalMuseGlimmerModel::Config c;
      auto g = GgufFile::open(find_gguf_in_dir(dir));
      if (!g || !MetalMuseGlimmerModel::Config::from_gguf(*g, &c, nullptr)) {
        return 0;
      }
      c.page_tokens = shape.page_tokens;
      c.max_pages = (int)shape.max_pages;
      // the int8 prefill as its context decides (VPIPE_I8_GEMM and
      // VPIPE_I8_TIER win)
      bool i8 = shape.i8_prefill;
      if (const char* e = std::getenv("VPIPE_I8_GEMM")) {
        i8 = std::atoi(e) != 0;
      }
      int tier = shape.i8_tier;
      if (const char* e = std::getenv("VPIPE_I8_TIER")) {
        const std::string t = e;
        tier = t == "accurate" || t == "0" ? 0
               : t == "fast" || t == "1"   ? 1
               : t == "token" || t == "2"  ? 2
                                           : tier;
      }
      // the drafter's taps (a forward's features of its tapped layers),
      // where the model's own drafter will be attached
      int taps = 0;
      if (shape.draft_head) {
        const std::string dp =
            MetalMuseGlimmerModel::find_drafter(find_gguf_in_dir(dir));
        if (auto dg = dp.empty() ? std::nullopt : GgufFile::open(dp)) {
          if (const auto dc = DFlashConfig::from_gguf(*dg, nullptr)) {
            taps = (int)dc->target_layer_ids.size();
          }
        }
      }
      return MetalMuseGlimmerModel::run_bytes(c, kv_bound_(shape, c.max_seq),
                                              ctxs, i8 && cores, tier, taps);
    }
    case LmFamily::kNone:
      break;
  }
  return 0;
}

std::string
lm_run_label(const std::string& dir)
{
  std::error_code ec;
  const std::filesystem::path c =
      std::filesystem::weakly_canonical(std::filesystem::path(dir), ec);
  return "lm:" + (ec ? dir : c.string());
}

}  // namespace vpipe::genai
