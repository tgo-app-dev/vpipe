// A DFlash 2 block drafter as llama.cpp writes it (GGUF architecture
// `dflash`, unsloth's MTP/dflash-*.gguf beside their Qwen4 GGUFs): its
// config from the metadata, its tensors presented under the names the
// safetensors release carries (RadixArk/Qwen4-35B-A3B-Dflash2), each
// decoded to bf16 -- the drafter re-encodes its linears at its own
// width (w8 / w4) as it loads, and keeps its norms and the selector's
// codebooks in bf16, so a GGUF's blocks are only its source.
//
// What llama.cpp's converter changed, each restored here (MEASURED
// against the release, tensor by tensor -- the norms and the conv taps
// equal, the Q8_0 linears within 0.6% of the bf16):
//   * the names (blk.N.attn_conv_base, selector_predecessor, ...);
//   * dflash.target_layers counts each tapped layer's INPUT (its index
//     in the hidden-state list), one past the release's
//     target_layer_ids, which name the layer whose output is read;
//   * the mask token is tokenizer.ggml.mask_token_id (the release's id;
//     the vocabulary's slot there names only a padding token).
//
// Not Inkling 2's DSpark drafter, which shares the architecture name
// (its Markov head; MetalInkling2Model reads that one natively).
#ifndef VPIPE_GENERATIVE_MODELS_GGUF_DFLASH_H
#define VPIPE_GENERATIVE_MODELS_GGUF_DFLASH_H

#include "generative-models/shared/gguf-convert.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace vpipe::genai {

class GgufFile;
struct ModelConfig;

// Whether `g` is a DFlash (2) drafter -- the `dflash` architecture with
// a block stack of q / k / v projections, not Inkling 2's DSpark.
bool gguf_is_dflash_drafter(const GgufFile& g);

// The drafter GGUF `path` names: the file itself, or the one in a folder
// (several -- a Q4_K_M beside a Q8_0 -- the Q8_0, else the first by
// name). "" none.
std::string dflash_gguf_file(const std::string& path);

// The few fields a weight loader asks of any checkpoint (its layers,
// width, heads), for gguf_to_model_config.
bool gguf_to_dflash_config(const GgufFile& g, ModelConfig* out);

// Every tensor under its safetensors name, decoded to bf16 (a 1-D norm
// and the conv taps, stored f32, as f32).
class GgufDFlashConverter : public GgufConverterBase {
public:
  explicit GgufDFlashConverter(const GgufFile* gguf);
  ~GgufDFlashConverter() override;
  const std::vector<ConvertedTensorSpec>& specs() const override {
    return _specs;
  }
  bool convert(const ConvertedTensorSpec& spec, std::uint8_t* dst) override;

private:
  void add_(const std::string& hf, const std::string& gguf);

  const GgufFile* _g;
  std::vector<ConvertedTensorSpec> _specs;
};

}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_GGUF_DFLASH_H
