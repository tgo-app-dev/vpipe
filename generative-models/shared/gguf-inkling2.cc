#include "generative-models/shared/gguf-inkling2.h"

#include "generative-models/model-loader.h"
#include "generative-models/shared/gguf-file.h"


#include <algorithm>
#include <cstring>
#include <optional>

namespace vpipe::genai {

bool
gguf_to_inkling2_config(const GgufFile& g, ModelConfig* out)
{
  const auto arch = g.get_string("general.architecture");
  if (!arch || *arch != "inkling2_loop") { return false; }
  const std::string a = "inkling2_loop.";
  auto gi = [&](const std::string& k, std::int64_t d) {
    const auto v = g.get_int(a + k);
    return v ? *v : d;
  };
  auto first = [&](const std::string& k) -> int {
    const auto v = g.get_int_array(a + k);
    if (!v.empty()) { return (int)v[0]; }
    const auto s = g.get_int(a + k);
    return s ? (int)*s : 0;
  };
  *out = ModelConfig{};
  out->architecture = "Inkling2LoopForConditionalGeneration";
  out->n_layers = (int)gi("block_count", 0);
  out->hidden = (int)gi("embedding_length", 0);
  out->ffn_inner = (int)gi("expert_feed_forward_length", 0);
  out->n_heads = first("attention.head_count");
  out->n_kv_heads = first("attention.head_count_kv");
  out->head_dim = (int)gi("attention.key_length", 0);
  out->vocab_size = (int)gi("vocab_size_unpadded", 0);
  out->max_position_embeddings = (int)gi("context_length", 0);
  out->rms_eps = 1e-6f;
  out->tie_word_embeddings = false;
  return out->n_layers > 0 && out->hidden > 0 && out->vocab_size > 0;
}

bool
gguf_to_inkling2_vision_config(const GgufFile& g, ModelConfig* out)
{
  const auto arch = g.get_string("general.architecture");
  const auto vp = g.get_string("clip.vision.projector_type");
  if (!arch || *arch != "clip" || !vp || *vp != "inkling2v") { return false; }
  auto gi = [&](const char* k) -> int {
    const auto v = g.get_int(k);
    return v ? (int)*v : 0;
  };
  *out = ModelConfig{};
  out->architecture = "Inkling2VisionModel";
  out->n_layers = gi("clip.vision.block_count");
  out->hidden = gi("clip.vision.embedding_length");
  out->ffn_inner = gi("clip.vision.feed_forward_length");
  out->n_heads = gi("clip.vision.attention.head_count");
  out->n_kv_heads = out->n_heads;
  out->head_dim = out->n_heads > 0 ? out->hidden / out->n_heads : 0;
  out->vocab_size = 1;
  out->rms_eps = 1e-5f;
  return out->n_layers > 0 && out->hidden > 0 && out->n_heads > 0;
}

bool
gguf_to_inkling2_dspark_config(const GgufFile& g, ModelConfig* out)
{
  const auto arch = g.get_string("general.architecture");
  if (!arch || *arch != "dflash" || g.tensor("markov_w1.weight") == nullptr) {
    return false;
  }
  auto gi = [&](const char* k) -> int {
    const auto v = g.get_int(std::string("dflash.") + k);
    return v ? (int)*v : 0;
  };
  *out = ModelConfig{};
  out->architecture = "Inkling2DSpark";
  out->n_layers = gi("block_count");
  out->hidden = gi("embedding_length");
  out->ffn_inner = gi("feed_forward_length");
  out->n_heads = gi("attention.head_count");
  out->n_kv_heads = gi("attention.head_count_kv");
  out->head_dim = gi("attention.key_length");
  out->vocab_size = 1;
  out->rms_eps = 1e-6f;
  return out->n_layers > 0 && out->hidden > 0;
}

bool
gguf_to_muse_glimmer_config(const GgufFile& g, ModelConfig* out)
{
  const auto arch = g.get_string("general.architecture");
  if (!arch || *arch != "muse-glimmer") { return false; }
  const std::string a = "muse-glimmer.";
  auto gi = [&](const std::string& k, std::int64_t d) {
    const auto v = g.get_int(a + k);
    return v ? *v : d;
  };
  *out = ModelConfig{};
  out->architecture = "MuseGlimmerForConditionalGeneration";
  out->n_layers = (int)gi("block_count", 0);
  out->hidden = (int)gi("embedding_length", 0);
  out->ffn_inner = (int)gi("feed_forward_length", 0);
  out->n_heads = (int)gi("attention.head_count", 0);
  out->n_kv_heads = (int)gi("attention.head_count_kv", 0);
  out->head_dim = (int)gi("attention.key_length", 0);
  if (const GgufFile::Tensor* t = g.tensor("token_embd.weight");
      t != nullptr && t->dims.size() == 2) {
    out->vocab_size = (int)t->dims[1];
  }
  out->max_position_embeddings = (int)gi("context_length", 0);
  out->rms_eps = 1e-5f;
  out->tie_word_embeddings = false;
  return out->n_layers > 0 && out->hidden > 0 && out->vocab_size > 0;
}

bool
gguf_to_muse_glimmer_vision_config(const GgufFile& g, ModelConfig* out)
{
  const auto arch = g.get_string("general.architecture");
  const auto vp = g.get_string("clip.projector_type");
  const auto vp2 = g.get_string("clip.vision.projector_type");
  auto is_muse = [](const std::optional<std::string>& v) {
    return v && v->rfind("muse-glimmer", 0) == 0;
  };
  if (!arch || *arch != "clip" || !(is_muse(vp) || is_muse(vp2))) {
    return false;
  }
  auto gi = [&](const char* k) -> int {
    const auto v = g.get_int(k);
    return v ? (int)*v : 0;
  };
  *out = ModelConfig{};
  out->architecture = "MuseGlimmerVisionModel";
  out->n_layers = gi("clip.vision.block_count");
  out->hidden = gi("clip.vision.embedding_length");
  out->ffn_inner = gi("clip.vision.feed_forward_length");
  out->n_heads = gi("clip.vision.attention.head_count");
  out->n_kv_heads = out->n_heads;
  out->head_dim = out->n_heads > 0 ? out->hidden / out->n_heads : 0;
  out->vocab_size = 1;
  out->rms_eps = 1e-5f;
  return out->n_layers > 0 && out->hidden > 0 && out->n_heads > 0;
}

GgufInkling2Converter::GgufInkling2Converter(const GgufFile* gguf)
  : _g(gguf), _rd(std::make_unique<GgufReader>(gguf))
{
  for (const GgufFile::Tensor& t : _g->tensors()) {
    ConvertedTensorSpec s;
    s.hf_name = t.name;
    s.dtype = "U8";
    s.shape = {(std::int64_t)t.nbytes};
    s.nbytes = t.nbytes;
    s.gguf_name = t.name;
    s.op = ConvertedTensorSpec::Op::kKQuantRaw;
    _specs.push_back(std::move(s));
  }
}

GgufInkling2Converter::~GgufInkling2Converter() = default;

std::size_t
GgufInkling2Converter::staged_bytes() const
{
  return _rd->staged_bytes();
}

bool
GgufInkling2Converter::convert(const ConvertedTensorSpec& spec,
                               std::uint8_t* dst)
{
  const GgufFile::Tensor* t = _g->tensor(spec.gguf_name);
  if (t == nullptr || t->nbytes != spec.nbytes || t->data == nullptr) {
    return false;
  }
  // as stored, read uncached (the mapping only where a read falls short);
  // the reader is thread-safe, so no lock
  return _rd->copy(*t, dst);
}

}  // namespace vpipe::genai
