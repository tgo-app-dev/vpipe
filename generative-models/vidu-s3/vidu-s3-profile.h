// Vidu-S3's section profile (VPIPE_VIDU_PROFILE=1): a forward commits
// and waits at each section boundary and charges what ran since the last
// one -- GPU time and the FLOPs the model counted -- to that section's
// bucket, then logs one line a forward. GPU time is the command buffers'
// own (VPIPE_MC_GPU_TIME=1, CommandStream::gpu_time_stats); without it,
// the host's wall clock between waits, which carries each commit's
// latency. A commit a section takes away whatever overlap the forward
// has (a streamed block's read): read the split from it, never a
// forward's wall clock. Off, every call is a branch on a static.

#pragma once

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "generative-models/shared/dit-flops.h"

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <string>

namespace vpipe::genai::vidu_s3 {

class SectionProfile {
public:
  static constexpr int kMax = 16;

  static bool on()
  {
    static const bool v = [] {
      const char* e = std::getenv("VPIPE_VIDU_PROFILE");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
  }

  SectionProfile(const char* const* names, int n) : _names(names), _n(n)
  {
    if (on()) { reset_(); }
  }

  // Charge the work encoded since the last mark to `bucket`.
  void mark(int bucket, metal_compute::ComputeEncoder& enc,
            metal_compute::CommandStream& stream, GpuFlopsTally& flops)
  {
    if (!on()) { return; }
    enc.end();
    flops.flush(stream);
    stream.commit().wait();
    double gpu = 0.0;
    unsigned long long nb = 0;
    metal_compute::CommandStream::gpu_time_stats(&gpu, &nb);
    const auto t = std::chrono::steady_clock::now();
    const double wall =
        std::chrono::duration<double, std::milli>(t - _t).count();
    const double g = gpu - _gpu;
    _ms[bucket] += nb > _nb ? g : wall;
    _fl[bucket] += (double)(flops.flushed() - _f);
    ++_marks[bucket];
    _t = t;
    _gpu = gpu;
    _nb = nb;
    _f = flops.flushed();
    enc = stream.begin_compute();
  }

  // Start counting from here (the forward's first encode).
  void start(GpuFlopsTally& flops)
  {
    if (!on()) { return; }
    reset_();
    _f = flops.flushed();
  }

  // Count on from here without clearing the buckets: a run of passes
  // (a VAE's chunks) charged to one profile.
  void resume(GpuFlopsTally& flops)
  {
    if (!on()) { return; }
    _t = std::chrono::steady_clock::now();
    metal_compute::CommandStream::gpu_time_stats(&_gpu, &_nb);
    _f = flops.flushed();
  }

  int marks() const noexcept
  {
    int n = 0;
    for (int i = 0; i < _n; ++i) { n += _marks[i]; }
    return n;
  }

  // "<what>: total X ms, Y TFLOP/s | bucket ms TFLOP TFLOP/s (marks) ..."
  std::string line(const std::string& what) const
  {
    double tms = 0.0, tfl = 0.0;
    for (int i = 0; i < _n; ++i) {
      tms += _ms[i];
      tfl += _fl[i];
    }
    std::string s = what + ": " + num_(tms, 1) + " ms, " +
                    num_(tfl * 1e-12, 2) + " TFLOP, " +
                    num_(tms > 0.0 ? tfl / tms * 1e-9 : 0.0, 1) +
                    " TFLOP/s |";
    for (int i = 0; i < _n; ++i) {
      if (_marks[i] == 0) { continue; }
      s += " " + std::string(_names[i]) + " " + num_(_ms[i], 2) + " ms";
      if (_fl[i] > 0.0) {
        s += " " + num_(_fl[i] * 1e-12, 3) + " TF " +
             num_(_fl[i] / _ms[i] * 1e-9, 1) + "/s";
      }
      s += " (" + std::to_string(_marks[i]) + ");";
    }
    return s;
  }

private:
  static std::string num_(double v, int d)
  {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", d, v);
    return b;
  }

  void reset_()
  {
    for (int i = 0; i < kMax; ++i) {
      _ms[i] = 0.0;
      _fl[i] = 0.0;
      _marks[i] = 0;
    }
    _t = std::chrono::steady_clock::now();
    metal_compute::CommandStream::gpu_time_stats(&_gpu, &_nb);
  }

  const char* const* _names;
  int _n;
  double _ms[kMax] = {};
  double _fl[kMax] = {};
  int _marks[kMax] = {};
  std::chrono::steady_clock::time_point _t{};
  double _gpu = 0.0;
  unsigned long long _nb = 0;
  std::uint64_t _f = 0;
};

}  // namespace vpipe::genai::vidu_s3
