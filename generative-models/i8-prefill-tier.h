#ifndef VPIPE_GENERATIVE_MODELS_I8_PREFILL_TIER_H
#define VPIPE_GENERATIVE_MODELS_I8_PREFILL_TIER_H

// WHICH INT8 THE PREFILL RUNS. A language model's int8 prefill
// (LoadedLanguageModel's i8 prefill flag) has the image models' tiers:
//
//   accurate     both operands quantized per call at groups of 64 (the
//                activation's groups rotated): ~1.1x the 16-bit GEMM
//   fast         int8 at a coarse group (512), both operands rotated:
//                ~1.4x
//   token        int8 per weight row x per token, each 256-wide block of
//                K rotated: ~1.7-1.9x. THE DEFAULT (kDefault).
//   token_plain  the same unrotated: as fast, further from 16-bit
//
// (GEMM ratios on an M5 Ultra at a 4096-row piece.) The fast and token
// layouts are converted from the weight at each call -- nothing extra is
// held. An exec that runs them answers ModelExec::query_extension(
// kExtensionId) with an I8PrefillTierExt*; one that does not answers
// null and keeps whatever int8 it has. Host-only: not in the SDK.

#include <string_view>

namespace vpipe::genai {

namespace i8_prefill_tier {

inline constexpr std::string_view kExtensionId = "vpipe.i8-prefill-tier/1";

enum Tier : int { kAccurate = 0, kFast = 1, kToken = 2, kTokenPlain = 3 };

// What runs where nothing names a tier: token -- 1.35-1.7x a long
// prompt's read on an M5 Ultra (Qwen3.5-4B, Qwen3.8-27B; Qwen4 1.12x),
// as close to the 16-bit prefill as accurate on every golden measured
// (1.01-1.06x the model's own f16-vs-bf16 distance).
inline constexpr int kDefault = kToken;

// The tier a stage's string names; -1 for anything else ("" too).
inline int
parse(std::string_view s)
{
  return s == "accurate"      ? kAccurate
         : s == "fast"        ? kFast
         : s == "token"       ? kToken
         : s == "token_plain" ? kTokenPlain
                              : -1;
}

inline const char*
name(int t)
{
  return t == kFast         ? "fast"
         : t == kToken      ? "token"
         : t == kTokenPlain ? "token_plain"
                            : "accurate";
}

}  // namespace i8_prefill_tier

struct I8PrefillTierExt {
  virtual ~I8PrefillTierExt() = default;
  // The tier the int8 prefill runs from now on (i8_prefill_tier::Tier);
  // whether it runs at all is the i8 prefill flag's.
  virtual void set_i8_prefill_tier(int tier) = 0;
};

}  // namespace vpipe::genai

#endif
