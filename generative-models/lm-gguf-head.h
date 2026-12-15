#ifndef VPIPE_GENERATIVE_MODELS_LM_GGUF_HEAD_H
#define VPIPE_GENERATIVE_MODELS_LM_GGUF_HEAD_H

// A standalone MTP head GGUF (gguf_qwen4exp_head_file) for the language
// model whose weights are opened on this thread while a scope is open:
// MetalLlamaWeights' GGUF branch lays it over the checkpoint's own head
// (gguf_qwen4exp_take_head) -- as LmVisionDir carries a vision folder,
// for the same reason: the weight set is opened by directory alone, and
// what opens it (MetalQwenModelExec) knows the head. The weight set is
// opened under a variant naming the head, so a set without it is never
// handed out in its place. Any qwen4exp GGUF opened on the thread inside
// the scope takes the head -- only the model's own open does today; a
// nested open of another qwen4exp checkpoint there would have to leave the
// scope first. A head-less holder of the same checkpoint (another stage
// reading it without the head) keeps a set of its own: a second mapping,
// no second copy of what a language model reads uncached.
//
// INTERNAL: not installed and not exported.

#include <string>
#include <utility>

namespace vpipe::genai {

class LmGgufHead {
public:
  explicit LmGgufHead(std::string path) : _outer(slot_())
  {
    slot_() = std::move(path);
  }
  ~LmGgufHead() { slot_() = std::move(_outer); }
  LmGgufHead(const LmGgufHead&)            = delete;
  LmGgufHead& operator=(const LmGgufHead&) = delete;

  // The head in force on this thread; "" none.
  static const std::string& current() noexcept { return slot_(); }

private:
  static std::string& slot_() noexcept
  {
    thread_local std::string held;
    return held;
  }

  std::string _outer;
};

}  // namespace vpipe::genai

#endif
