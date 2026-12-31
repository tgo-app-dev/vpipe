#include "stages/chat-context-tree.h"

#include <algorithm>
#include <utility>

namespace vpipe::chat {

std::size_t
common_prefix(std::span<const std::int32_t> a,
              std::span<const std::int32_t> b)
{
  const std::size_t n = std::min(a.size(), b.size());
  std::size_t i = 0;
  while (i < n && a[i] == b[i]) { ++i; }
  return i;
}

int
ContextTree::add(std::string key, int parent,
                 std::vector<std::int32_t> tokens, bool anchor)
{
  Node n;
  n.id = _next++;
  n.parent = parent;
  n.tokens = std::move(tokens);
  n.anchor = anchor;
  n.used = ++_clock;
  const int id = n.id;
  _nodes.emplace(id, std::move(n));
  bind_key(id, std::move(key));
  return id;
}

void
ContextTree::remove(int id)
{
  _nodes.erase(id);
  for (auto& [_, n] : _nodes) {
    if (n.parent == id) { n.parent = -1; }
  }
}

ContextTree::Node*
ContextTree::get(int id)
{
  auto it = _nodes.find(id);
  return it == _nodes.end() ? nullptr : &it->second;
}

const ContextTree::Node*
ContextTree::get(int id) const
{
  auto it = _nodes.find(id);
  return it == _nodes.end() ? nullptr : &it->second;
}

int
ContextTree::find_key(std::string_view key) const
{
  if (key.empty()) { return -1; }
  for (const auto& [id, n] : _nodes) {
    if (n.key == key) { return id; }
  }
  return -1;
}

void
ContextTree::bind_key(int id, std::string key)
{
  if (!key.empty()) {
    for (auto& [other, n] : _nodes) {
      if (other != id && n.key == key) { n.key.clear(); }
    }
  }
  if (Node* n = get(id)) { n->key = std::move(key); }
}

void
ContextTree::touch(int id)
{
  if (Node* n = get(id)) { n->used = ++_clock; }
}

ContextTree::Match
ContextTree::best_prefix(std::span<const std::int32_t> prompt,
                         bool cut_anywhere) const
{
  Match best;
  const Node* bn = nullptr;
  for (const auto& [id, n] : _nodes) {
    const std::size_t len = common_prefix(n.tokens, prompt);
    if (len == 0) { continue; }
    const bool whole = len == n.tokens.size();
    if (!cut_anywhere && (!whole || n.busy)) { continue; }
    // A busy node's whole length is moving under its sequence: only its
    // written prefix may be cut, and a branch at its end is refused.
    if (n.busy && whole) { continue; }
    bool better = false;
    if (bn == nullptr || len > best.len) {
      better = true;
    } else if (len == best.len) {
      if (whole != best.whole) {
        better = whole;
      } else if (n.busy != bn->busy) {
        better = !n.busy;
      } else {
        better = n.used > bn->used;
      }
    }
    if (better) {
      best.node = id;
      best.len = len;
      best.whole = whole;
      bn = &n;
    }
  }
  return best;
}

std::vector<int>
ContextTree::eviction_order() const
{
  std::vector<const Node*> c;
  for (const auto& [_, n] : _nodes) {
    if (!n.busy && n.pins == 0) { c.push_back(&n); }
  }
  auto rank = [](const Node* n) {
    return n->anchor ? 1 : n->key.empty() ? 0 : 2;
  };
  std::sort(c.begin(), c.end(), [&](const Node* a, const Node* b) {
    if (rank(a) != rank(b)) { return rank(a) < rank(b); }
    return a->used < b->used;
  });
  std::vector<int> out;
  out.reserve(c.size());
  for (const Node* n : c) { out.push_back(n->id); }
  return out;
}

std::vector<int>
ContextTree::ids() const
{
  std::vector<int> out;
  out.reserve(_nodes.size());
  for (const auto& [id, _] : _nodes) { out.push_back(id); }
  return out;
}

}  // namespace vpipe::chat
