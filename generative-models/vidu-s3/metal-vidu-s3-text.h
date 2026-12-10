#ifndef VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_TEXT_H
#define VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_TEXT_H

// INTERNAL to generative-models/: not installed, not exported.
//
// THE CAPTION'S ENCODER: the encoder half of T5Gemma
// (google/t5gemma-9b-9b-prefixlm-it), as Vidu-S3 runs it
// (engine/text_encoder/t5gemma.py): the text tokenized alone -- no
// padding, so no mask -- truncated to 4096 tokens, the encoder's
// last_hidden_state (its final norm applied) handed to the backbone.
//
// The encoder is Gemma-2's stack made bidirectional: the token table
// times sqrt(hidden), then per layer
//   x += post_attn_norm(attn(pre_attn_norm(x)))
//   x += post_ffn_norm(down(gelu_tanh(gate(n)) * up(n))), n = pre_ffn(x)
// every norm an RMSNorm times (1 + w), GQA with q / k rotated (rotate_half
// over the whole head), the scores scaled by query_pre_attn_scalar^-1/2.
// THE RELEASE'S ATTENTION TAKES NO SOFTCAP: it loads the encoder with
// attn_implementation "sdpa", and transformers' sdpa_attention_forward
// drops the module's softcap argument, so attn_logit_softcapping (50)
// does nothing there; nor does it here. Its sliding layers' window (4096)
// covers every pair of a 4096-token text, so every layer attends the
// whole text; a checkpoint whose window would cut a text is refused.
//
// bf16 throughout (the release's dtype), every GEMM through the shared
// bf16 ops (relayvsr::Ops: matmul2d on the matrix cores, else steel), the
// attention on sdpa_full_mma, the norms and residual adds fused, each
// rounded once from f32. The token table is read BY ROW (a range read of
// each distinct token's row), never held.

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h
class Tokenizer;   // generative-models/tokenizer.h

namespace relayvsr {
class Ops;
}

class MetalViduS3TextEncoder {
 public:
  // The encoder's config.json (a whole T5GemmaConfig, its `encoder`
  // read; or a module config alone).
  struct Config {
    int vocab = 256000;
    int hidden = 3584;
    int ffn = 14336;
    int layers = 42;
    int heads = 16;
    int kv_heads = 8;
    int head_dim = 256;
    float qscale = 1.0f / 16.0f;     // query_pre_attn_scalar^-1/2
    double rope_theta = 10000.0;
    int sliding = 4096;              // the sliding layers' window
    bool any_sliding = true;
    int max_tokens = 4096;           // the release's max_length
  };
  static bool config_from_dir(const std::string& dir, Config* cfg,
                              std::string* err);

  // `dir` holds config.json and, for tokenize(), tokenizer.json and
  // tokenizer_config.json; `ws` its weights (model.encoder.* or
  // encoder.*: the decoder and head are never read).
  // `i8_tier`: the projections' int8 tier, relayvsr::effective_i8_tier's
  // answer (-1 none; 0 accurate, per call; 1 fast, 2 token, 3 token_plain
  // HOLD the layout), `autotune` the accurate tier's split tuner. The
  // token table, norms and attention stay bf16.
  static std::unique_ptr<MetalViduS3TextEncoder>
  load(std::shared_ptr<WeightSet> ws, const std::string& dir,
       metal_compute::MetalCompute* mc, std::string* err, int i8_tier = -1,
       bool autotune = true);
  ~MetalViduS3TextEncoder();

  const Config& config() const noexcept { return _cfg; }

  // `text` as the release's tokenizer makes it: tokenizer.json's pieces,
  // the BOS / EOS tokenizer_config.json asks for (add_bos_token,
  // add_eos_token -- GemmaTokenizer's defaults, true and false, where it
  // says nothing), at most max_tokens with them. False with *err where
  // the dir carries no tokenizer.
  bool tokenize(const std::string& text, std::vector<std::int32_t>* ids,
                std::string* err) const;

  // last_hidden_state of `ids`, f32 [n, hidden] row-major.
  bool encode_ids(const std::vector<std::int32_t>& ids,
                  std::vector<float>* out, std::string* err);
  bool encode(const std::string& text, std::vector<float>* out,
              int* tokens, std::string* err);

  // The weights it holds (the projections and norms), and what a
  // checkpoint of `cfg` holds: the plan's figure.
  std::uint64_t held_bytes() const noexcept { return _held; }
  static std::uint64_t weight_bytes(const Config& cfg, int i8_tier = -1);
  // What an encode of `tokens` allocates beside the weights (its work
  // buffers, grown to the largest text and kept until release_scratch),
  // and the host's f32 output.
  static std::uint64_t scratch_bytes(const Config& cfg, int tokens,
                                     int i8_tier = -1, bool autotune = true);
  // TEST SEAM: the GEMMs run on the int8 route since load.
  long int8_gemms() const noexcept;
  int i8_tier() const noexcept;
  std::uint64_t scratch_held() const noexcept;
  void release_scratch();
  // THE FLOP METER: what the encodes counted and flushed since load --
  // the projections at 2 M N K on whatever route runs them, the attention
  // at 4 heads n^2 head_dim (every pair: a prompt sits inside the
  // sliding window); credited to perf_flops as each encode retires.
  std::uint64_t flops_counted() const noexcept { return _flops.flushed(); }

 private:
  MetalViduS3TextEncoder() = default;
  struct Impl;
  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<Tokenizer> _tok;
  std::int32_t _bos = -1, _eos = -1;
  std::unique_ptr<relayvsr::Ops> _ops;
  std::unique_ptr<Impl> _p;
  std::uint64_t _held = 0;
  GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
