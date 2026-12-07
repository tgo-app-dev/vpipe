#ifndef VPIPE_GENERATIVE_MODELS_LM_MEMORY_LIMIT_H
#define VPIPE_GENERATIVE_MODELS_LM_MEMORY_LIMIT_H

// The MOST a language model loaded on this thread may hold, in all --
// its weights as held, a Mixture of Experts' expert cache, a
// conversation's state and its working memory -- while a scope is open:
// the host's load_spec::kMemoryLimitMb, which the model manager opens
// around the load it asks for.
//
// WHY. A box's memory is not all the language model's to take: a host
// running an agent on DeepSeek-V4.1-Flash or Qwen3.8-Flash-Next beside
// picture and video models wants the model to keep, say, 64 of a 256 GB
// box and leave the rest. Those models size their expert cache to the
// box (lm_expert_cache_bytes) -- 180 GB of one at 256 GB -- and a cache
// sized at load is not resized while the model lives. Under a limit the
// cache is what the limit leaves after the rest of the model and the
// run, at least a layer's experts (the floor any box runs at). A dense
// model cannot hold less than itself: it loads whole, as without one.
//
// AND ITS EXPERT CACHE (load_spec::kExpertCacheMb). The limit leaves the
// cache whatever the run does not take, so a host that books a long
// context gets a smaller cache, and one that wants the model kept beside
// its picture models must pick the limit by subtracting. A host asking
// for the cache itself -- the trade between a conversation's room, the
// room left beside the model, and decode speed, a person's to make --
// names its size: the cache is at most that, within the limit. A Qwen
// MoE's is sized in the larger of its own budget and the GPU's working
// set beside the plan and the run (MetalQwenModel::lm_expert_cache_bytes)
// -- the headroom kept back is not held from a size chosen; DeepSeek's
// within its own sizing, 85% of the working set (past it, its cache
// paged). Every expert is resident only where all of them fit within it.
//
// AND ITS N-GRAM TABLE (load_spec::kNgramResident): whether the host asks
// for a table read by row from disk to be held in memory, which the model
// takes only where it fits beside every expert.
//
// WHY A SCOPE. LoadedLanguageModel's constructors are in plugin ABI 8,
// so the figure reaches the load the way a WireOnAlloc room does: on
// the loading thread (the manager builds inline). The sizing functions
// take it as an argument; only the constructor reads it here.
//
// INTERNAL: not installed and not exported.

#include <cstddef>
#include <memory>

namespace vpipe::genai {

class LmMemoryLimit {
public:
  // 0: no limit (an open scope of 0 lifts an outer one); `cache` the
  // expert cache asked for, 0 the model's own sizing; `ngram` the n-gram
  // table asked for in memory.
  explicit LmMemoryLimit(std::size_t bytes, std::size_t cache = 0,
                         bool ngram = false) noexcept
    : _outer(slot_())
  {
    slot_() = {bytes, cache, ngram};
  }
  ~LmMemoryLimit() { slot_() = _outer; }
  LmMemoryLimit(const LmMemoryLimit&)            = delete;
  LmMemoryLimit& operator=(const LmMemoryLimit&) = delete;

  // The limit in force on this thread; 0 none.
  static std::size_t current() noexcept { return slot_().limit; }
  // The expert cache asked for on this thread; 0 none.
  static std::size_t expert_cache() noexcept { return slot_().cache; }
  // Whether the n-gram table is asked for in memory on this thread.
  static bool ngram_resident() noexcept { return slot_().ngram; }

private:
  struct Held {
    std::size_t limit = 0, cache = 0;
    bool ngram = false;
  };
  static Held& slot_() noexcept
  {
    thread_local Held held;
    return held;
  }

  Held _outer;
};

class FarMemory;

// The far memory opened for the load on this thread (load_spec::
// kFarMemory), for its expert cache to take: as LmMemoryLimit, a scope.
class LmFarMemory {
public:
  explicit LmFarMemory(std::shared_ptr<FarMemory> far) noexcept
    : _outer(slot_())
  {
    slot_() = std::move(far);
  }
  ~LmFarMemory() { slot_() = std::move(_outer); }
  LmFarMemory(const LmFarMemory&)            = delete;
  LmFarMemory& operator=(const LmFarMemory&) = delete;

  static std::shared_ptr<FarMemory> current() { return slot_(); }

private:
  static std::shared_ptr<FarMemory>& slot_() noexcept
  {
    thread_local std::shared_ptr<FarMemory> far;
    return far;
  }
  std::shared_ptr<FarMemory> _outer;
};

}  // namespace vpipe::genai

#endif
