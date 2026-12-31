#ifndef VPIPE_STAGES_CHAT_CONTEXT_TREE_H
#define VPIPE_STAGES_CHAT_CONTEXT_TREE_H

// THE CONVERSATIONS A MULTI-CLIENT CHAT KEEPS, AS A TREE OF CONTEXTS.
// Model-free: what each context covers (its token ids), who names it
// (a key: a client's conversation), what it branched from, and whether a
// sequence is writing it. The stage holds the model's contexts beside it,
// one per node id.
//
// A request's prompt starts from the node whose tokens it shares most:
// on a model that can cut a context anywhere (LoadedLanguageModel::
// can_branch_at -- every layer's state is its pages) that is the longest
// common prefix with ANY node, the child a branch_at there; on one that
// cannot (a recurrent layer holds the context at its end) only a node
// whose WHOLE token list begins the prompt and which nothing is writing.
//
// What goes first when room is needed (eviction_order): nodes nothing
// needs -- not written, not pinned by a queued request -- anonymous ones
// (no key: reused only through their prefix), then anchors (a shared
// prefix kept to branch from), then a client's named conversations, the
// least recently used first in each.

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vpipe::chat {

// Length of the common prefix of two token lists.
std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b);

class ContextTree {
public:
  struct Node {
    int                       id = -1;
    std::string               key;        // "" anonymous
    int                       parent = -1;
    std::vector<std::int32_t> tokens;     // everything the context holds
    bool                      busy = false;
    bool                      anchor = false;
    int                       pins = 0;   // queued work that needs it
    std::uint64_t             used = 0;   // LRU clock
  };

  struct Match {
    int         node = -1;    // -1: nothing shared
    std::size_t len  = 0;     // prompt tokens the node already holds
    bool        whole = false;   // len == the node's length (no cut)
  };

  // A new node; `key` taken from any node that held it (it becomes
  // anonymous). Returns its id.
  int add(std::string key, int parent, std::vector<std::int32_t> tokens,
          bool anchor = false);
  void remove(int id);

  Node*       get(int id);
  const Node* get(int id) const;
  int         find_key(std::string_view key) const;   // -1: none
  // `id` now holds `key` ("" makes it anonymous); a previous holder of
  // the key loses it.
  void bind_key(int id, std::string key);
  void touch(int id);

  // The node sharing the most of `prompt` (see the header). Ties: a
  // whole match over a cut, an idle node over a busy one, the most
  // recently used.
  Match best_prefix(std::span<const std::int32_t> prompt,
                    bool cut_anywhere) const;

  // Nodes that may be released, the first to go first.
  std::vector<int> eviction_order() const;

  std::size_t size() const noexcept { return _nodes.size(); }
  std::vector<int> ids() const;

private:
  std::map<int, Node> _nodes;
  int                 _next = 1;
  std::uint64_t       _clock = 0;
};

}  // namespace vpipe::chat

#endif
