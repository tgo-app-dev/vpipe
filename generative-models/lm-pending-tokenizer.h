#ifndef VPIPE_GENERATIVE_MODELS_LM_PENDING_TOKENIZER_H
#define VPIPE_GENERATIVE_MODELS_LM_PENDING_TOKENIZER_H

// A TOKENIZER STILL BEING PARSED, for the language model constructed on
// this thread while the scope is open: the model manager starts the parse
// (a Hugging Face tokenizer.json is ~0.2 s of JSON and maps for a 248K
// vocabulary) on a worker and constructs the LoadedLanguageModel with a
// null tokenizer inside this scope; the constructor takes it where it
// first needs it -- after its weights load -- so the parse runs beside
// the reads. Without a scope a null tokenizer is refused, as before.
//
// INTERNAL: not installed and not exported, a scope as LmMemoryLimit is
// (the constructor's signature is the plugin ABI's and does not change).

#include "generative-models/tokenizer.h"

#include <future>
#include <memory>

namespace vpipe::genai {

class LmPendingTokenizer {
public:
  explicit LmPendingTokenizer(
      std::future<std::unique_ptr<Tokenizer>> f) noexcept
    : _outer(slot_())
  {
    _f = std::move(f);
    slot_() = &_f;
  }
  ~LmPendingTokenizer() { slot_() = _outer; }
  LmPendingTokenizer(const LmPendingTokenizer&)            = delete;
  LmPendingTokenizer& operator=(const LmPendingTokenizer&) = delete;

  // A parse is pending for this thread's construction.
  static bool pending() noexcept
  {
    return slot_() != nullptr && slot_()->valid();
  }
  // The tokenizer, waited for; null where the parse failed (or none was
  // pending). Once.
  static std::unique_ptr<Tokenizer> take()
  {
    auto* f = slot_();
    if (f == nullptr || !f->valid()) { return nullptr; }
    return f->get();
  }

private:
  static std::future<std::unique_ptr<Tokenizer>>*& slot_() noexcept
  {
    thread_local std::future<std::unique_ptr<Tokenizer>>* f = nullptr;
    return f;
  }
  std::future<std::unique_ptr<Tokenizer>>  _f;
  std::future<std::unique_ptr<Tokenizer>>* _outer;
};

}  // namespace vpipe::genai

#endif
