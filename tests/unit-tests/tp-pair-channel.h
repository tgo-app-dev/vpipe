// tp-pair-channel.h -- two tensor-parallel ranks in one process: a
// TpChannel pair over an in-memory link, for tests that hold a split
// forward to the unsplit one. One per test file (an anonymous namespace).
#pragma once

#include "generative-models/tensor-parallel.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using vpipe::genai::TpChannel;
using vpipe::genai::TpDType;

// TWO RANKS IN ONE PROCESS. Each exchange leaves this rank's partial
// under its `seq` and takes the peer's of the same `seq` -- with two
// ranks, the sum of the others'. Bytes that differ in length under one
// `seq` are ranks out of step; a peer that never comes fails the
// exchange after a minute rather than hanging the suite.
struct PairLink {
  std::mutex              mu;
  std::condition_variable cv;
  struct Entry {
    std::vector<std::uint8_t> part[2];
    bool has[2] = {false, false};
    int  taken = 0;
  };
  std::map<std::uint64_t, Entry> at;
  std::atomic<int>               mismatched{0};
};

struct PairChannel final : TpChannel {
  std::shared_ptr<PairLink>  link;
  int                        me = 0;
  std::atomic<std::uint64_t> next{0};
  std::atomic<int>           out_of_step{0};
  std::atomic<std::uint64_t> exchanges{0};
  // Whether a stop was ever set, and whether one is set now.
  std::atomic<bool>          stop_seen{false}, stop_now{false};
  void set_stop(std::function<bool()> stop) override
  {
    stop_now = (bool)stop;
    if (stop) { stop_seen = true; }
  }
  PairChannel(std::shared_ptr<PairLink> l, int r) : link(std::move(l)), me(r)
  {
  }
  // Rank 1 handing exchange `stall_at` over `stall_ms` late.
  int stall_at = -1, stall_ms = 0;
  bool exchange(const void* partial, void* others, std::size_t bytes,
                TpDType, std::uint64_t seq, std::string* err) override
  {
    if (seq != next.fetch_add(1)) { out_of_step.fetch_add(1); }
    if (me == 1 && (int)seq == stall_at) {
      std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms));
    }
    const auto* p = static_cast<const std::uint8_t*>(partial);
    std::unique_lock<std::mutex> lk(link->mu);
    PairLink::Entry& e = link->at[seq];
    e.part[me].assign(p, p + bytes);
    e.has[me] = true;
    link->cv.notify_all();
    if (!link->cv.wait_for(lk, std::chrono::seconds(60),
                           [&]() { return e.has[1 - me]; })) {
      if (err != nullptr) { *err = "the peer never came"; }
      return false;
    }
    if (e.part[1 - me].size() != bytes) {
      link->mismatched.fetch_add(1);
      if (err != nullptr) { *err = "the ranks are out of step"; }
      return false;
    }
    std::memcpy(others, e.part[1 - me].data(), bytes);
    exchanges.fetch_add(1);
    if (++e.taken == 2) { link->at.erase(seq); }
    return true;
  }
};

}  // namespace
