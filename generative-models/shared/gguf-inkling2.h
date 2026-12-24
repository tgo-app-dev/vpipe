#ifndef VPIPE_GENERATIVE_MODELS_GGUF_INKLING2_H
#define VPIPE_GENERATIVE_MODELS_GGUF_INKLING2_H

// Inkling 2 (Thinking Machines; llama.cpp arch `inkling2_loop`) from a
// GGUF: the ModelConfig LoadedLanguageModel picks the family by, and a
// converter that presents EVERY tensor of the file as it is stored, under
// its GGUF name -- the model (generative-models/inkling2/) reads ggml's
// blocks natively, so nothing is converted; the converter is what puts
// the file's bytes behind the manager's WeightSet. A tensor is read with
// pread (1 MB pieces, four in flight), not copied out of the mapping:
// copying faults the whole file into this process's footprint.

#include "generative-models/shared/gguf-convert.h"
#include "generative-models/shared/gguf-read.h"

#include <memory>
#include <string>
#include <vector>

namespace vpipe::genai {

class GgufFile;
struct ModelConfig;

// "inkling2_loop": the text model's sizes; architecture
// Inkling2LoopForConditionalGeneration. False for any other file.
bool gguf_to_inkling2_config(const GgufFile& g, ModelConfig* out);

// Its vision mmproj (llama.cpp's `clip`, projector `inkling2v`): the
// tower's sizes; architecture Inkling2VisionModel. The same converter
// presents its tensors as stored.
bool gguf_to_inkling2_vision_config(const GgufFile& g, ModelConfig* out);

// Its DSpark drafter (llama.cpp's `dflash`, the Markov-context head):
// architecture Inkling2DSpark.
bool gguf_to_inkling2_dspark_config(const GgufFile& g, ModelConfig* out);

// Muse Glimmer 1.5 (llama.cpp arch `muse-glimmer`) and its vision mmproj
// (clip, projector muse-glimmer-*): read through the same converter, every
// tensor as stored (generative-models/muse-glimmer/).
bool gguf_to_muse_glimmer_config(const GgufFile& g, ModelConfig* out);
bool gguf_to_muse_glimmer_vision_config(const GgufFile& g, ModelConfig* out);

class GgufInkling2Converter : public GgufConverterBase {
public:
  explicit GgufInkling2Converter(const GgufFile* gguf);
  ~GgufInkling2Converter() override;
  const std::vector<ConvertedTensorSpec>& specs() const override {
    return _specs;
  }
  bool convert(const ConvertedTensorSpec& spec, std::uint8_t* dst) override;
  std::size_t staged_bytes() const override;

private:
  const GgufFile* _g;
  std::vector<ConvertedTensorSpec> _specs;
  // Every tensor read uncached, in pieces at once (gguf-read.h): its
  // cached pread left a 16.6 GB UD-Q4_K_M in the page cache.
  std::unique_ptr<GgufReader> _rd;
};

}  // namespace vpipe::genai

#endif
