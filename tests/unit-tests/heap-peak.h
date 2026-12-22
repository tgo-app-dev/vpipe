// The process heap's peak over a call, above where it stood before
// (malloc_zone_statistics' size in use, sampled from a thread every
// 200 us): what a host-side step allocates, for the memory-booking tests.
#ifndef VPIPE_TESTS_HEAP_PEAK_H
#define VPIPE_TESTS_HEAP_PEAK_H

#include <malloc/malloc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <thread>
#include <vector>

namespace vpipe::test {

inline std::size_t
heap_in_use()
{
  malloc_statistics_t st{};
  malloc_zone_statistics(nullptr, &st);
  return (std::size_t)st.size_in_use;
}

// `base` 0: the heap as the call starts.
template <class F>
std::size_t
heap_peak_growth(F&& f, std::size_t base = 0)
{
  if (base == 0) { base = heap_in_use(); }
  std::atomic<bool> done{false};
  std::atomic<std::size_t> peak{base};
  std::thread s([&] {
    while (!done.load()) {
      const std::size_t h = heap_in_use();
      if (h > peak.load()) { peak.store(h); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  f();
  done.store(true);
  s.join();
  const std::size_t p = std::max(peak.load(), heap_in_use());
  return p > base ? p - base : 0;
}

// The allocator serves a request from a cached freed block up to about
// twice its size and counts the block whole (an 84 MiB vector after a
// 110 MiB one was freed reads 110 MiB in use). Holds such blocks as
// decoys, size by size, until a block of the asked size comes back, so a
// measured call allocates fresh; free them after the measurement.
class CachedBlockDrain {
public:
  explicit CachedBlockDrain(std::initializer_list<std::size_t> sizes)
  {
    for (std::size_t bytes : sizes) { drain(bytes); }
  }
  void
  drain(std::size_t bytes)
  {
    if (bytes < (1u << 20)) { return; }
    for (int i = 0; i < 64; ++i) {
      const std::size_t a = heap_in_use();
      _decoys.push_back(std::malloc(bytes));
      if (heap_in_use() - a <= bytes + 16384) { break; }
    }
  }
  ~CachedBlockDrain()
  {
    for (void* d : _decoys) { std::free(d); }
  }
  CachedBlockDrain(const CachedBlockDrain&) = delete;
  CachedBlockDrain& operator=(const CachedBlockDrain&) = delete;

private:
  std::vector<void*> _decoys;
};

}  // namespace vpipe::test

#endif
