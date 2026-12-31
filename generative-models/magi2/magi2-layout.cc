#include "generative-models/magi2/magi2-layout.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <mutex>
#include <sstream>
#include <vector>

namespace vpipe {
namespace genai {
namespace magi2 {

namespace fs = std::filesystem;

namespace {

bool
resolve_(const std::string& root, Layout* out)
{
  std::error_code ec;
  const fs::path r(root);
  if (root.empty() || !fs::is_directory(r, ec)) { return false; }
  const fs::path index = r / "preview" / "model.safetensors.index.json";
  if (!fs::is_regular_file(index, ec) ||
      !fs::is_regular_file(r / "turbo_vae" / "checkpoint.ckpt", ec) ||
      !fs::is_regular_file(r / "stable-audio-open-1.0" / "model_config.json",
                           ec) ||
      !fs::is_regular_file(r / "text_encoder" / "config.json", ec)) {
    return false;
  }
  // The index names the preview's tensors: its pre-adapter and its
  // multi-head MoE's router.
  std::ifstream in(index);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string s = ss.str();
  if (s.find("pre_adapter.video_embedder.weight") == std::string::npos ||
      s.find("mlp.moe_mlp.router.expert_bias_ema") == std::string::npos) {
    return false;
  }
  if (out != nullptr) {
    Layout l;
    l.root = r.string();
    l.preview = (r / "preview").string();
    l.text_encoder = (r / "text_encoder").string();
    l.turbo = (r / "turbo_vae").string();
    l.audio = (r / "stable-audio-open-1.0").string();
    if (fs::is_regular_file(r / "refiner" / "model.safetensors.index.json",
                            ec)) {
      l.refiner = (r / "refiner").string();
    }
    if (fs::is_regular_file(r / "vae" / "Wan2.2_VAE.pth", ec)) {
      l.wan_vae = (r / "vae" / "Wan2.2_VAE.pth").string();
    }
    *out = std::move(l);
  }
  return true;
}

}  // namespace

namespace {

bool
base_index_(const fs::path& r)
{
  std::error_code ec;
  const fs::path index = r / "model.safetensors.index.json";
  if (!fs::is_regular_file(index, ec) ||
      !fs::is_regular_file(r / "audio_latent_stats.safetensors", ec)) {
    return false;
  }
  std::ifstream in(index);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string s = ss.str();
  return s.find("pre_adapter.video_embedder.weight") != std::string::npos &&
         s.find(".mhc_attn.proj.weight") != std::string::npos;
}

// The first candidate that is a regular file / directory holding `marker`.
std::string
first_with_(const std::vector<fs::path>& cands, const char* marker)
{
  std::error_code ec;
  for (const fs::path& c : cands) {
    const fs::path m = marker[0] != '\0' ? c / marker : c;
    if (fs::is_regular_file(m, ec)) { return c.string(); }
  }
  return {};
}

bool
is_file_(const fs::path& p)
{
  std::error_code ec;
  return fs::is_regular_file(p, ec);
}

bool
is_dir_(const fs::path& p)
{
  std::error_code ec;
  return fs::is_directory(p, ec);
}

// Where a given path holds a part: the first of `cands` that is there.
std::string
first_at_(std::initializer_list<fs::path> cands, const char* marker)
{
  return first_with_(std::vector<fs::path>(cands), marker);
}

bool
resolve_base_(const std::string& root, BaseLayout* out)
{
  std::error_code ec;
  const fs::path r(root);
  if (root.empty() || !fs::is_directory(r, ec) || !base_index_(r)) {
    return false;
  }
  if (out == nullptr) { return true; }
  // ckpt/base -> ckpt/<part>; <models>/sand-ai/MAGI-2 -> <models>/<org>.
  const fs::path sib = r.parent_path();
  const fs::path models = sib.parent_path();
  BaseLayout l;
  l.root = r.string();
  l.stats = (r / "audio_latent_stats.safetensors").string();
  l.turbo = first_with_({sib / "turbo_vae", sib / "MAGI-2-TurboVAED",
                         models / "sand-ai" / "MAGI-2-TurboVAED"},
                        "model.safetensors");
  const fs::path ear_rel =
      fs::path("pretrained_weight") / "ear_vae_44k.pyt";
  l.ear = first_with_({sib / "ear_vae" / ear_rel,
                       models / "earlab" / "EAR_VAE" / ear_rel},
                      "");
  l.text_encoder = first_with_({sib / "text_encoder",
                                models / "Qwen" / "Qwen3.5-27B"},
                               "model.safetensors.index.json");
  l.wan_vae = first_with_(
      {sib / "vae" / "Wan2.2_VAE.pth",
       models / "Wan-AI" / "Wan2.2-TI2V-5B" / "Wan2.2_VAE.pth"},
      "");
  l.refiner = first_with_({sib / "refiner",
                           models / "sand-ai" / "MAGI-2-preview" / "refiner"},
                          "model.safetensors.index.json");
  *out = std::move(l);
  return true;
}

}  // namespace

std::string
text_encoder_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  const fs::path p(path);
  return first_at_({p, p / "text_encoder"}, "model.safetensors.index.json");
}

std::string
turbo_vae_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  const fs::path p(path);
  // Its weights file given: the folder it sits in.
  if (is_file_(p) && p.filename() == "model.safetensors") {
    return p.parent_path().string();
  }
  return first_at_({p, p / "turbo_vae", p / "MAGI-2-TurboVAED"},
                   "model.safetensors");
}

std::string
ear_vae_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  const fs::path p(path);
  if (is_file_(p)) { return p.string(); }
  if (!is_dir_(p)) { return {}; }
  const fs::path f = "ear_vae_44k.pyt";
  return first_at_({p / "pretrained_weight" / f, p / f,
                    p / "ear_vae" / "pretrained_weight" / f},
                   "");
}

std::string
wan_vae_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  const fs::path p(path);
  if (is_file_(p)) { return p.string(); }
  if (!is_dir_(p)) { return {}; }
  const fs::path f = "Wan2.2_VAE.pth";
  return first_at_({p / f, p / "vae" / f}, "");
}

std::string
refiner_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  const fs::path p(path);
  return first_at_({p, p / "refiner"}, "model.safetensors.index.json");
}

BaseParts
base_parts_of(const FlexData* config)
{
  BaseParts out;
  if (config == nullptr || !config->is_object()) { return out; }
  auto o = config->as_object();
  auto str = [&](const char* k) -> std::string {
    if (!o.contains(k) || !o.at(k).is_string()) { return {}; }
    return std::string(o.at(k).as_string());
  };
  out.text_encoder = str(kTextEncoderDirKey);
  out.turbo = str(kTurboVaeDirKey);
  out.ear = str(kEarVaeKey);
  out.wan_vae = str(kWanVaeKey);
  out.refiner = str(kRefinerDirKey);
  return out;
}

std::string
base_parts_problem(const BaseParts& parts)
{
  std::string out;
  auto check = [&](const std::string& given, std::string (*at)(
                       const std::string&),
                   const char* key, const char* what) {
    if (given.empty() || !at(given).empty()) { return; }
    if (!out.empty()) { out += "; "; }
    out += fmt("magi2: {} '{}' holds no {}", key, given, what)();
  };
  check(parts.text_encoder, text_encoder_at, kTextEncoderDirKey,
        "Qwen3.5-27B (a folder with model.safetensors.index.json)");
  check(parts.turbo, turbo_vae_at, kTurboVaeDirKey,
        "turbo video decoder (a folder with model.safetensors)");
  check(parts.ear, ear_vae_at, kEarVaeKey,
        "EAR VAE (ear_vae_44k.pyt, or earlab/EAR_VAE)");
  check(parts.wan_vae, wan_vae_at, kWanVaeKey,
        "Wan2.2 VAE (Wan2.2_VAE.pth, or a folder holding it)");
  check(parts.refiner, refiner_at, kRefinerDirKey,
        "MAGI-2-preview refiner (a folder with "
        "model.safetensors.index.json)");
  return out;
}

bool
resolve_base_layout(const std::string& root, const BaseParts& parts,
                    BaseLayout* out)
{
  if (!resolve_base_layout(root, out)) { return false; }
  if (out == nullptr || !parts.any()) { return true; }
  // Named: from there, whatever the search found; nothing where the
  // path holds none.
  if (!parts.text_encoder.empty()) {
    out->text_encoder = text_encoder_at(parts.text_encoder);
  }
  if (!parts.turbo.empty()) { out->turbo = turbo_vae_at(parts.turbo); }
  if (!parts.ear.empty()) { out->ear = ear_vae_at(parts.ear); }
  if (!parts.wan_vae.empty()) { out->wan_vae = wan_vae_at(parts.wan_vae); }
  if (!parts.refiner.empty()) { out->refiner = refiner_at(parts.refiner); }
  return true;
}

bool
resolve_base_layout(const std::string& root, BaseLayout* out)
{
  static std::mutex mu;
  static std::map<std::string, bool> seen;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = seen.find(root);
    if (it != seen.end() && !it->second) { return false; }
    if (it != seen.end() && out == nullptr) { return true; }
  }
  const bool ok = resolve_base_(root, out);
  std::lock_guard<std::mutex> lk(mu);
  seen[root] = ok;
  return ok;
}

bool
resolve_layout(const std::string& root, Layout* out)
{
  // Memoized: every family's claims() runs on every model resolve.
  static std::mutex mu;
  static std::map<std::string, bool> seen;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = seen.find(root);
    if (it != seen.end() && !it->second) { return false; }
    if (it != seen.end() && out == nullptr) { return true; }
  }
  const bool ok = resolve_(root, out);
  std::lock_guard<std::mutex> lk(mu);
  seen[root] = ok;
  return ok;
}

std::string
dit_dir_of(const FlexData* model_config)
{
  if (model_config == nullptr || !model_config->is_object()) { return {}; }
  auto o = model_config->as_object();
  if (!o.contains(kDitDirKey) || !o.at(kDitDirKey).is_string()) {
    return {};
  }
  return std::string(o.at(kDitDirKey).as_string());
}

std::string
base_dit_path(const std::string& root, const FlexData* model_config)
{
  const std::string d = dit_dir_of(model_config);
  return d.empty() ? root : d;
}

bool
base_root_has_dit(const std::string& root)
{
  std::error_code ec;
  const fs::path r(root);
  const fs::path index = r / "model.safetensors.index.json";
  std::ifstream in(index);
  if (!in) { return false; }
  std::stringstream ss;
  ss << in.rdbuf();
  try {
    const FlexData j = FlexData::from_json(ss.str());
    auto o = j.as_object();
    if (!o.contains("weight_map")) { return false; }
    const FlexData wm = o.at("weight_map");
    std::map<std::string, bool> files;
    for (const auto& [k, v] : wm.as_object()) {
      (void)k;
      if (v.is_string()) { files[std::string(v.as_string())] = true; }
    }
    if (files.empty()) { return false; }
    for (const auto& [f, _] : files) {
      if (!fs::is_regular_file(r / f, ec)) { return false; }
    }
    return true;
  } catch (...) {
    return false;
  }
}

namespace {

std::string
comfy_base_prefix_(const MetalLlamaWeights& w)
{
  const std::vector<std::string> names = w.tensor_names();
  if (names.empty()) { return {}; }
  for (const char* p : {"model.diffusion_model.", "diffusion_model."}) {
    const std::string pre(p);
    bool all = true;
    for (const std::string& n : names) {
      if (!n.starts_with(pre)) { all = false; break; }
    }
    if (all && w.has(pre + "pre_adapter.video_embedder.weight")) {
      return pre;
    }
  }
  return {};
}

}  // namespace

std::size_t
translate_comfy_prefix(MetalLlamaWeights& w)
{
  const std::string pre = comfy_base_prefix_(w);
  if (pre.empty()) { return 0; }
  const std::size_t n = w.tensor_names().size();
  const bool ok = w.rename_tensors(
      [&](const std::string& name, MetalLlamaWeights::TensorInfo&) {
        return name.substr(pre.size());
      });
  return ok ? n : 0;
}

bool
is_base_dit(const std::string& path, std::string* why)
{
  static std::mutex mu;
  static std::map<std::string, std::string> seen;   // path -> why ("" ok)
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = seen.find(path);
    if (it != seen.end()) {
      if (why != nullptr) { *why = it->second; }
      return it->second.empty();
    }
  }
  std::string r;
  std::error_code ec;
  if (path.empty() || !fs::exists(path, ec)) {
    r = fmt("'{}' does not exist", path)();
  } else {
    auto w = MetalLlamaWeights::open_model(path);
    if (!w.has_value()) {
      r = fmt("'{}' holds no safetensors weights this build opens",
              path)();
    } else if (!w->has("pre_adapter.video_embedder.weight")) {
      r = fmt("'{}' is not a MAGI-2 DiT (no pre_adapter.video_embedder "
              "under the release's names, or ComfyUI's "
              "model.diffusion_model. prefix over them)", path)();
    } else {
      bool mhc = false, ema = false;
      std::string odd;
      for (const std::string& n : w->tensor_names()) {
        mhc = mhc || n.ends_with(".mhc_attn.proj.weight");
        ema = ema || n.ends_with(".router.expert_bias_ema");
        // Layouts of their own (GPTQ-style qweight / qzeros, DAGroup's
        // part_N + scales_swizzled, QTIP / E8P codebooks): named.
        if (odd.empty() &&
            (n.ends_with(".qweight") || n.ends_with(".qzeros") ||
             n.find("scales_swizzled") != std::string::npos ||
             n.find(".part_") != std::string::npos ||
             n.ends_with(".SU") || n.ends_with(".trellis"))) {
          odd = n;
        }
      }
      if (!odd.empty()) {
        r = fmt("'{}' stores MAGI-2 in a layout this build does not read "
                "(e.g. '{}'): the release's names in bf16, int8 (plain or "
                "ConvRot), W4A4, W4A8 or NVFP4 as ComfyUI or ModelOpt "
                "store them is what it reads", path, odd)();
      } else if (!mhc) {
        r = fmt("'{}' is not MAGI-2's base DiT (no mHC projections)",
                path)();
      } else if (ema) {
        r = fmt("'{}' is MAGI-2-PREVIEW's DiT, not the base model's (give "
                "it the preview's root instead)", path)();
      }
    }
  }
  std::lock_guard<std::mutex> lk(mu);
  seen[path] = r;
  if (why != nullptr) { *why = r; }
  return r.empty();
}

bool
base_dit_checked(const std::string& root, const FlexData* model_config,
                 std::string* dit, std::string* why)
{
  const std::string d = dit_dir_of(model_config);
  if (d.empty()) {
    if (!base_root_has_dit(root)) {
      if (why != nullptr) {
        *why = fmt("'{}' is MAGI-2's frame with no DiT in it: give the "
                   "DiT in the model config's `dit_dir` (magi2-model-"
                   "config, or generate-video's dit_dir) -- a "
                   ".safetensors file or a folder of shards", root)();
      }
      return false;
    }
    if (dit != nullptr) { *dit = root; }
    return true;
  }
  std::string w;
  if (!is_base_dit(d, &w)) {
    if (why != nullptr) { *why = "dit_dir: " + w; }
    return false;
  }
  if (dit != nullptr) { *dit = d; }
  return true;
}

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
