#ifndef VPIPE_GENERATIVE_MODELS_CONTEXT_TREE_EXT_H
#define VPIPE_GENERATIVE_MODELS_CONTEXT_TREE_EXT_H

// A CONTEXT TREE ON THE MODEL'S OWN PAGES. A stage that keeps many
// conversations of one model -- each a context, branched from the ones
// whose tokens it begins with (multi-chat) -- decides what to keep, what
// to let go and what to admit by the page pool the model's contexts
// live in, not by a count of its own. An exec whose K/V is paged in a
// ContextManager answers ModelExec::query_extension(kExtensionId) with a
// ContextTreeExt*; one that is not answers null, and the stage falls
// back to a count. Host-only: not in the SDK.

#include "generative-models/context-manager.h"

#include <cstdint>
#include <string_view>

namespace vpipe::genai {

namespace context_tree {

inline constexpr std::string_view kExtensionId = "vpipe.context-tree/1";

// The page pool every context of the model draws from.
struct Pool {
  int           page_tokens = 0;
  std::uint32_t max_pages   = 0;
  std::uint32_t free_pages  = 0;   // never claimed or given back
  std::uint32_t in_use      = 0;
};

}  // namespace context_tree

struct ContextTreeExt {
  virtual ~ContextTreeExt() = default;
  virtual bool pool(context_tree::Pool* out) const = 0;
  // `child` (a fresh id of the caller's) made a branch of `parent` that
  // sees its first `n_tokens` -- ContextManager::branch_at. False where
  // the model cannot cut there (a recurrent layer's state, a contiguous
  // layout), unless n_tokens is the parent's length.
  virtual bool branch_context_at(ContextId parent, ContextId child,
                                 int n_tokens) = 0;
  virtual bool can_branch_at() const = 0;
  // Pages only `ctx` holds: what releasing it gives back.
  virtual int exclusive_pages(ContextId ctx) const = 0;
  // `ctx` idle for a while (a finished turn kept for the next): what it
  // holds only to speculate (a GDN ring's shadow slots) given back.
  virtual void trim_context(ContextId ctx) { (void)ctx; }
};

}  // namespace vpipe::genai

#endif
