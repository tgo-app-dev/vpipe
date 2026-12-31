#ifndef VPIPE_GENERATIVE_MODELS_QWEN3_COPY_INDEX_H
#define VPIPE_GENERATIVE_MODELS_QWEN3_COPY_INDEX_H

// Context copy's index (host-only): the speculative decodes of the
// hyper-connection Qwen family propose the tokens that followed the
// latest earlier occurrence of a context's tail.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vpipe::genai {

// CONTEXT COPY: the context's tokens -- the prompt, then what was kept --
// and where each 6-gram of them ended, so a round whose tail occurred
// before drafts the tokens that followed it there (a reply quoting,
// rewriting or re-emitting what it was given) in place of the head's one.
// The match rule is MTPLX's: a 6-gram, the longest run back of up to 10
// among its last 32 occurrences, the most recent on a tie.
class CopyIndex {
public:
  static constexpr int kN = 6, kNmax = 10, kCands = 32;
  // What an index holds on the host a token of h, at most (the tokens,
  // a 6-gram's map node or its occurrence; MEASURED 77-84 bytes over
  // 10K-262K tokens, distinct or repetitive: copy_index.holds_what_it_
  // states) -- for a stage booking its turns' lanes.
  static constexpr std::size_t kBytesPerToken = 96;
  std::vector<std::int32_t> h;

  // Forget every token (h and the index).
  void clear() {
    h.clear();
    _grams.clear();
    _indexed = 0;
  }

  // Every 6-gram ending by h's end into the index.
  void sync() {
    for (std::size_t e = std::max<std::size_t>(_indexed + 1, kN);
         e <= h.size(); ++e) {
      _grams[key_(e)].push_back((int)e);
    }
    _indexed = h.size();
  }
  // Where the continuation of h's tail starts in an earlier occurrence,
  // and how far back that occurrence matches past the 6; -1 none.
  int find(int* ext_out) const {
    const int L = (int)h.size();
    if (L < kN + 1) { return -1; }
    const auto it = _grams.find(key_((std::size_t)L));
    if (it == _grams.end()) { return -1; }
    const std::vector<int>& c = it->second;
    int best = -1, best_ext = -1;
    const int lo = std::max(0, (int)c.size() - kCands);
    for (int i = (int)c.size() - 1; i >= lo; --i) {
      const int pos = c[(std::size_t)i];
      if (pos >= L) { continue; }                     // the tail itself
      if (!std::equal(h.begin() + (pos - kN), h.begin() + pos,
                      h.begin() + (L - kN))) {
        continue;                                     // a hash collision
      }
      int ext = 0;
      while (ext < kNmax - kN && pos - kN - 1 - ext >= 0 &&
             h[(std::size_t)(pos - kN - 1 - ext)] ==
                 h[(std::size_t)(L - kN - 1 - ext)]) {
        ++ext;
      }
      if (ext > best_ext) {
        best_ext = ext;
        best = pos;
        if (ext == kNmax - kN) { break; }
      }
    }
    if (ext_out != nullptr) { *ext_out = best_ext; }
    return best;
  }

private:
  std::uint64_t key_(std::size_t e) const {
    std::uint64_t k = 1469598103934665603ull;
    for (std::size_t i = e - kN; i < e; ++i) {
      k = (k ^ (std::uint64_t)(std::uint32_t)h[i]) * 1099511628211ull;
    }
    return k;
  }
  std::unordered_map<std::uint64_t, std::vector<int>> _grams;
  std::size_t _indexed = 0;
};


}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_QWEN3_COPY_INDEX_H
