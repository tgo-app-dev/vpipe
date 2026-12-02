#ifndef VPIPE_GENERATIVE_MODELS_INKLING2_INKLING2_TYPES_H
#define VPIPE_GENERATIVE_MODELS_INKLING2_INKLING2_TYPES_H

// The ggml types Inkling 2's kernels read (ops/inkling2.metal's
// ink_row_bytes / ink_w32, ops/ggml_native.h), and a row's bytes.
// Shared by the model and its DSpark drafter.

#include "generative-models/shared/ggml-blocks.h"

#include <cstdint>

namespace vpipe::genai::inkling2 {

// The bytes of a row of K values of ggml type t (0 F32, 1 F16, 30 BF16).
inline std::int64_t
row_bytes(std::uint32_t t, int K)
{
  if (t == ggml::kF32) { return (std::int64_t)K * 4; }
  if (t == ggml::kF16 || t == ggml::kBF16) { return (std::int64_t)K * 2; }
  const ggml::Geom g = ggml::geom(t);
  if (g.elems == 0 || K % g.elems != 0) { return -1; }
  return (std::int64_t)(K / g.elems) * g.bytes;
}

// The types the kernels read: dense F32 / F16 / BF16 and ggml_native.h's.
inline bool
readable(std::uint32_t t)
{
  switch (t) {
    case ggml::kF32: case ggml::kF16: case ggml::kBF16:
    case ggml::kQ8_0: case ggml::kQ5_0: case ggml::kIQ4_NL:
    case ggml::kQ3_K: case ggml::kQ4_K: case ggml::kQ5_K: case ggml::kQ6_K:
    case ggml::kIQ2_XXS: case ggml::kIQ2_XS: case ggml::kIQ2_S:
    case ggml::kIQ3_XXS: case ggml::kIQ3_S: case ggml::kIQ4_XS:
    case ggml::kIQ1_M: case ggml::kNVFP4:
      return true;
    default:
      return false;
  }
}

}  // namespace vpipe::genai::inkling2

#endif
