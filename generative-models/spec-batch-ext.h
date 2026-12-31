#ifndef VPIPE_GENERATIVE_MODELS_SPEC_BATCH_EXT_H
#define VPIPE_GENERATIVE_MODELS_SPEC_BATCH_EXT_H

// SPECULATIVE ROUNDS OF SEVERAL CONTEXTS IN ONE VERIFY. A stage decoding
// many clients' turns (multi-chat) runs a round of each at once: every
// turn's drafts, then one forward that verifies all of them (each row a
// decode row, so every turn's tokens are the ones it decodes alone), then
// each turn's agreeing prefix kept. An exec that can answers
// ModelExec::query_extension(kExtensionId) with a SpecBatchExt*; one that
// cannot answers null and the stage runs the turns' rounds one by one
// (speculative-decode.h). Host-only: not in the SDK.

#include "generative-models/context-manager.h"   // ContextId

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <span>
#include <vector>

namespace vpipe::genai {

class Sampler;

namespace spec_batch {
inline constexpr std::string_view kExtensionId = "vpipe.spec-batch/1";
}  // namespace spec_batch

// One turn's round. In: the context, its anchor (the token sampled last,
// not yet in the context), the most tokens the round may append (the
// anchor counted), the turn's sampler (greedy when it is argmax; primed
// with every token before the anchor: the round primes the anchor and
// each draft it keeps before drawing the row after it). Out: the tokens
// appended (the anchor first; a stop token is never appended), the
// verifier's pick after them (the next anchor, or the stop that ended
// the turn), the drafts offered.
struct LmSpecTurn {
  ContextId                 ctx;
  std::int32_t              anchor = -1;
  // The tokens the context holds before the anchor (optional; a media
  // row any negative id): a round whose tail occurred earlier in them
  // may verify what followed it there in place of a draft (context
  // copy). Read during the call only.
  std::span<const std::int32_t> history;
  int                       max_tokens = 0;
  Sampler*                  sampler = nullptr;
  std::vector<std::int32_t> kept;
  std::int32_t              next = -1;
  bool                      hit_stop = false;
  int                       drafted = 0;
  bool                      ran = false;
};

struct SpecBatchExt {
  virtual ~SpecBatchExt() = default;
  // Rows one verify may hold across its turns.
  virtual int max_rows() const = 0;
  // One round of each turn (at most max_rows() / 2 turns: an anchor and
  // a draft each). False when nothing ran (the drafter cannot follow
  // one of the contexts): nothing was touched, and the caller runs the
  // turns another way. `block` > 0 pins the rows a turn verifies.
  virtual bool spec_round_batch(LmSpecTurn* turns, int n,
                                const std::function<bool(std::int32_t)>&
                                    is_stop,
                                int block) = 0;
};

// How many conversations a DFlash drafter keeps a context cache for
// (select_context): 0 -- the default -- keeps one, reset whenever the
// drafter switches conversation; a host decoding many clients raises it
// and books the caches. Answered at kContextsExtensionId.
namespace spec_batch {
inline constexpr std::string_view kContextsExtensionId =
    "vpipe.drafter-contexts/1";
}  // namespace spec_batch

struct DrafterContextsExt {
  virtual ~DrafterContextsExt() = default;
  // Kept aside beside the current one; the bytes of one conversation's
  // cache (0 when no drafter keeps any).
  virtual void set_drafter_contexts(int n) = 0;
  virtual std::size_t drafter_context_bytes() const = 0;
  // The drafter's own bytes -- weights, scratch and the cache it follows
  // -- besides the caches kept aside (0 when there is none).
  virtual std::size_t drafter_held_bytes() const { return 0; }
};

}  // namespace vpipe::genai

#endif
