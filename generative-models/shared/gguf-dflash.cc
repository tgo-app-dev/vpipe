#include "generative-models/shared/gguf-dflash.h"

#include "generative-models/model-loader.h"
#include "generative-models/shared/gguf-file.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <system_error>

namespace vpipe::genai {

namespace {

namespace fs = std::filesystem;

std::uint16_t
bf16_rne_(float f)
{
  std::uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
    return (std::uint16_t)((u >> 16) | 0x40u);   // a NaN stays one
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return (std::uint16_t)(u >> 16);
}

std::string
lower_(std::string s)
{
  for (char& c : s) { c = (char)std::tolower((unsigned char)c); }
  return s;
}

}  // namespace

bool
gguf_is_dflash_drafter(const GgufFile& g)
{
  const auto a = g.get_string("general.architecture");
  return a && *a == "dflash" && g.tensor("markov_w1.weight") == nullptr &&
         g.tensor("fc.weight") != nullptr &&
         g.tensor("blk.0.attn_q.weight") != nullptr;
}

std::string
dflash_gguf_file(const std::string& path)
{
  std::error_code ec;
  if (path.empty()) { return {}; }
  if (fs::is_regular_file(path, ec)) {
    if (fs::path(path).extension() != ".gguf") { return {}; }
    const auto g = GgufFile::open(path);
    return g && gguf_is_dflash_drafter(*g) ? path : std::string();
  }
  if (!fs::is_directory(path, ec)) { return {}; }
  std::vector<std::string> found;
  for (const auto& e : fs::directory_iterator(path, ec)) {
    if (ec) { break; }
    const fs::path p = e.path();
    if (!e.is_regular_file() || p.extension() != ".gguf" ||
        p.filename().string().rfind("._", 0) == 0) {
      continue;
    }
    const auto g = GgufFile::open(p.string());
    if (g && gguf_is_dflash_drafter(*g)) { found.push_back(p.string()); }
  }
  std::sort(found.begin(), found.end());
  for (const auto& f : found) {
    if (lower_(fs::path(f).filename().string()).find("q8_0") !=
        std::string::npos) {
      return f;
    }
  }
  return found.empty() ? std::string() : found.front();
}

bool
gguf_to_dflash_config(const GgufFile& g, ModelConfig* out)
{
  if (!gguf_is_dflash_drafter(g)) { return false; }
  auto gi = [&](const char* k) -> int {
    const auto v = g.get_int(std::string("dflash.") + k);
    return v ? (int)*v : 0;
  };
  *out = ModelConfig{};
  out->architecture = "DFlash2DraftModel";
  out->n_layers = gi("block_count");
  out->hidden = gi("embedding_length");
  out->ffn_inner = gi("feed_forward_length");
  out->n_heads = gi("attention.head_count");
  out->n_kv_heads = gi("attention.head_count_kv");
  out->head_dim = gi("attention.key_length");
  if (const GgufFile::Tensor* p = g.tensor("selector_predecessor.weight");
      p != nullptr && p->dims.size() == 2) {
    out->vocab_size = (int)p->dims[1];
  }
  out->rms_eps = 1e-6f;
  return out->n_layers > 0 && out->hidden > 0;
}

// ---- the converter -------------------------------------------------------

GgufDFlashConverter::GgufDFlashConverter(const GgufFile* gguf) : _g(gguf)
{
  add_("fc.weight", "fc.weight");
  add_("hidden_norm.weight", "enc.output_norm.weight");
  add_("norm.weight", "output_norm.weight");
  add_("candidate_selector.hidden_projection.weight",
       "selector_hidden.weight");
  add_("candidate_selector.predecessor_codebook",
       "selector_predecessor.weight");
  add_("candidate_selector.successor_codebook", "selector_successor.weight");
  const int L = (int)_g->get_int("dflash.block_count").value_or(0);
  static const char* const kMap[][2] = {
      {"input_layernorm.weight", "attn_norm.weight"},
      {"post_attention_layernorm.weight", "ffn_norm.weight"},
      {"self_attn.q_proj.weight", "attn_q.weight"},
      {"self_attn.k_proj.weight", "attn_k.weight"},
      {"self_attn.v_proj.weight", "attn_v.weight"},
      {"self_attn.o_proj.weight", "attn_output.weight"},
      {"self_attn.q_norm.weight", "attn_q_norm.weight"},
      {"self_attn.k_norm.weight", "attn_k_norm.weight"},
      {"mlp.gate_proj.weight", "ffn_gate.weight"},
      {"mlp.up_proj.weight", "ffn_up.weight"},
      {"mlp.down_proj.weight", "ffn_down.weight"},
      {"attention_conv.base_kernel", "attn_conv_base"},
      {"attention_conv.kernel_projection.weight", "attn_conv_proj.weight"},
      {"mlp_conv.base_kernel", "ffn_conv_base"},
      {"mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight"},
  };
  for (int l = 0; l < L; ++l) {
    const std::string hp = "layers." + std::to_string(l) + ".";
    const std::string gp = "blk." + std::to_string(l) + ".";
    for (const auto& m : kMap) { add_(hp + m[0], gp + m[1]); }
  }
}

GgufDFlashConverter::~GgufDFlashConverter() = default;

void
GgufDFlashConverter::add_(const std::string& hf, const std::string& gguf)
{
  const GgufFile::Tensor* t = _g->tensor(gguf);
  if (t == nullptr || t->dims.empty()) { return; }
  ConvertedTensorSpec s;
  s.hf_name = hf;
  s.gguf_name = gguf;
  // HF's order: the outer axis first.
  s.shape.assign(t->dims.rbegin(), t->dims.rend());
  // An f32 source (the norms, the conv taps) passes as f32; every other
  // format decodes to bf16, the drafter's own storage.
  const bool f32 = t->type == GgufFile::kF32;
  s.dtype = f32 ? "F32" : "BF16";
  s.nbytes = (std::uint64_t)t->numel() * (f32 ? 4u : 2u);
  s.op = ConvertedTensorSpec::Op::kFloatPass;
  _specs.push_back(std::move(s));
}

bool
GgufDFlashConverter::convert(const ConvertedTensorSpec& spec,
                             std::uint8_t* dst)
{
  const GgufFile::Tensor* t = _g->tensor(spec.gguf_name);
  if (t == nullptr || t->data == nullptr) { return false; }
  if (spec.dtype == "F32") {
    if (t->type != GgufFile::kF32 || t->nbytes != spec.nbytes) {
      return false;
    }
    std::memcpy(dst, t->data, spec.nbytes);
    return true;
  }
  const std::int64_t K = t->dims[0];
  const std::int64_t N = t->numel() / std::max<std::int64_t>(K, 1);
  if ((std::uint64_t)(N * K) * 2 != spec.nbytes) { return false; }
  std::vector<float> row((std::size_t)K);
  auto* out = reinterpret_cast<std::uint16_t*>(dst);
  for (std::int64_t r = 0; r < N; ++r) {
    if (!_g->dequant_row_f32(*t, r, row.data())) { return false; }
    std::uint16_t* o = out + r * K;
    for (std::int64_t k = 0; k < K; ++k) { o[k] = bf16_rne_(row[k]); }
  }
  return true;
}

}  // namespace vpipe::genai
