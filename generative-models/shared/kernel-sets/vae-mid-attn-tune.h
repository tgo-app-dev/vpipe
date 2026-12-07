#pragma once

// Load-time choice of a VAE mid-block attention. The mid block is a SINGLE
// head at the model's widest channel count (D = 384/512/1152), every token
// attending every other, and there are several interchangeable ways to run
// it.
//
// THE CHOICE IS A RECIPE, NOT A RACE. It used to be timed at load (a vote
// over interleaved runs on a 2048-token probe), which had two costs. Which
// member won followed the box's state, so two loads could decode with two
// kernels that agree only to ~1e-3 -- a generation did not repeat across
// processes. And 2048 tokens is not where the attention costs anything: on
// an M5 Ultra the materialized member and two tile variants WON the probe
// and lost 1.2-1.5x at 65,536 tokens. So the members now come in a fixed
// order per kind of GPU, MEASURED at the sizes that matter (recipe()
// below), and the first that loaded and passes the correctness gate is the
// answer -- the same member on every load of a model on one kind of GPU.
// Timing survives as a study (VPIPE_VAE_ATTN_TIMED=1) for porting to a new
// GPU, and never as a default.
//
// THE GATE STAYS. A member that is fast and WRONG at this call site is a
// real hazard, not a hypothetical (see the gate below), and the gate is a
// comparison, not a race: its answer does not move with the clock.
//
// The caller owns the kernels and the dispatch -- it passes an `encode` that
// runs one attention with a given member, the same entry point its decode
// uses, so the gate checks the shipping path rather than a re-derivation of
// it. FLUX.2 offers eight members (the head-dim split on matrix cores at
// D = 512); the Krea-2 VAE (Qwen-Image's) lists kMat with K centred, which
// is what lets it pass the gate; Wan's lists the flash members alone.

#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/kernel-autotune.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

// TOOLKIT: compiled into each plugin (libvpipe_toolkit.a), not exported
// by libvpipe -- see the vpipe_toolkit target and plugin/plugin-abi.h.

namespace vpipe::metal_compute {
class MetalCompute;
class ComputeEncoder;
}  // namespace vpipe::metal_compute

namespace vpipe::genai::vae_mid_attn {

enum class Kind {
  kScalar = 0,   // sdpa_full_f16, per-query O(N^2) -- last resort
  kSmm,          // sdpa_full_mma_f16, simdgroup_matrix flash
  kMma8,         // sdpa_full_mma2_dN_f16, matmul2d flash, BQ=8
  kWide16, kWide32, kWide64,   // ... register-accumulator, wider query tile
  kMat,          // materialized banded GEMM (QK^T -> softmax -> PV)
  kSplit,        // MLX's NAX head-dim split flash (attn_steel_nax_dsplit_
                 // h_bd512): matrix cores, D = 512 only
};

inline const char* name(Kind k)
{
  switch (k) {
    case Kind::kScalar: return "scalar";
    case Kind::kSmm:    return "smm";
    case Kind::kMma8:   return "mma-q8";
    case Kind::kWide16: return "mma-q16";
    case Kind::kWide32: return "mma-q32";
    case Kind::kWide64: return "mma-q64";
    case Kind::kMat:    return "materialized";
    case Kind::kSplit:  return "nax-split";
  }
  return "?";
}

using Alloc = std::function<metal_compute::SharedBuffer&(std::size_t)>;
using Release = std::function<void(const metal_compute::SharedBuffer&)>;
using EncodeFn = std::function<void(
    metal_compute::ComputeEncoder&, Kind,
    const metal_compute::SharedBuffer& q, const metal_compute::SharedBuffer& k,
    const metal_compute::SharedBuffer& v, const metal_compute::SharedBuffer& att,
    std::size_t hw, int C, float scale, const Alloc&, const Release&)>;

// The probe size, for the gate and the timed study. The gate's answer does
// not depend on it (a member that keeps its scores in range at 2048 tokens
// keeps them at any length); the study's ranking DOES, which is one reason
// it is a study: 2048 is the cheapest size that separates the query tiles
// (1024 picked one that ran 149 ms against the winner's 112 at a 1024^2
// decode), and still far below a real mid block (4k..262k tokens).
// VPIPE_VAE_ATTN_TUNE_N moves it for a study.
inline constexpr int kProbeN = 2048;

// THE RECIPE: the members in the order to take them, fastest first at the
// sizes a mid block runs at, per kind of GPU. The first one the caller
// offers that passes the gate is the answer. MEASURED (one head, f16,
// 4096..65536 tokens; sdpa_mma.vae_mid_attn_members_bench):
//
// Matrix cores (M5 Ultra, D = 512), ms at 16,384 / 65,536 tokens:
//   nax-split 10.4 / 146, materialized with K centred and matmul2d
//   GEMMs 9.8 / 190, mma-q32 14.9 / 254, q16 / q64 / q8 behind it,
//   smm ~10x. The split is first: it ties the materialized member at a
//   1024^2 picture, wins 1.3x at 2048^2 and is 7x closer to an f64
//   reference when the scores pass f16's range (4.1e-4 against 2.9e-3).
//   The materialized member is next, for the VAEs that offer it with K
//   centred (Krea-2's: D = 384 and 1152, where no split kernel exists --
//   1.5x the q32 tile at D = 512, and at 1152 the only member but the
//   scalar one); FLUX.2's leaves K as it is and the gate refuses it. Then
//   the flash tiles, q32 first: a sweep picked it on the base M5, and it
//   led the tiles at every size on the Ultra. Base M6, ms at 4,096 /
//   16,384: D 512 materialized centred 2.6 / 43, nax-split 3.4 / 58, q32
//   5.2 / 78; D 384 materialized 2.2 / 37, q32 4.1 / 61. The
//   materialized member beats the split there; no VAE offers both (FLUX.2's
//   materialized member is refused, Krea-2's has no split), so the
//   order between them decides nothing today.
//
// No matrix cores (M4 Pro, D = 384 and 512), ms at 4,096 / 16,384:
//   D 512: q32 6.7 / 93, q64 9.3 / 121, q16 9.2 / 153, q8 21 / 354,
//   smm 61 / 999; D 384: q32 5.3 / 71, q16 5.8 / 92, q64 6.8 / 87.
//   The materialized member ran 1.1-1.3x faster than q32 THERE, on the
//   steel tile -- but FLUX.2's is refused by the gate, and Krea-2's
//   GEMM on this GPU is the scalar dense_gemm_bias_f16, so it goes after
//   the tiles. (smm at D = 384 also disagreed with f64 by 0.17-0.73
//   there: the gate refuses it as it stands.)
//
// The scalar member last, always.
inline std::vector<Kind> recipe(bool matrix_cores)
{
  if (matrix_cores) {
    return {Kind::kSplit, Kind::kMat, Kind::kWide32, Kind::kWide16,
            Kind::kWide64, Kind::kMma8, Kind::kSmm, Kind::kScalar};
  }
  return {Kind::kWide32, Kind::kWide16, Kind::kWide64, Kind::kMat,
          Kind::kMma8, Kind::kSmm, Kind::kSplit, Kind::kScalar};
}

// Choose the member: the first of recipe() the caller offers (`cands`)
// that passes the correctness gate. Nothing is timed, so the answer is the
// same on every load on one kind of GPU, tuned or not. `fallback` comes
// back unchanged under VPIPE_VAE_ATTN_NO_AUTOTUNE (the caller's capability
// guess, ungated). `detail` (optional) receives what the gate refused and
// what was taken, for a load-time log line.
//
// `may_time` false (the accel key `autotune` false) also refuses the timed
// study: VPIPE_VAE_ATTN_TIMED=1 times the gated members on the probe and
// keeps the vote's winner, in a memo of its own -- a study for porting to
// a new GPU, which then belongs in recipe().
//
// `who` names the caller's class for the memo. Two classes can offer the
// same members at the same width and still differ in what passes the gate
// (Krea-2's materialized attention centres K; FLUX.2's does not and is
// refused), so an answer is the caller's own, never a peer's.
template <class Mc, class Enc>
inline Kind choose(Mc* mc, int C, const std::vector<Kind>& cands,
                   Kind fallback, const EncodeFn& encode,
                   std::string* detail = nullptr, bool may_time = true,
                   const char* who = nullptr)
{
  if (std::getenv("VPIPE_VAE_ATTN_NO_AUTOTUNE") != nullptr) {
    return fallback;
  }
  const bool timed =
      may_time && std::getenv("VPIPE_VAE_ATTN_TIMED") != nullptr;
  // The candidates in the recipe's order (one it does not name, last).
  std::vector<Kind> order;
  for (Kind k : recipe(mc->supports_matrix_cores())) {
    if (std::find(cands.begin(), cands.end(), k) != cands.end()) {
      order.push_back(k);
    }
  }
  for (Kind k : cands) {
    if (std::find(order.begin(), order.end(), k) == order.end()) {
      order.push_back(k);
    }
  }
  if (order.empty()) { return fallback; }
  if (order.size() == 1) {
    if (detail != nullptr) {
      *detail += std::string("recipe ") + name(order.front()) + " (alone)";
    }
    return order.front();
  }
  // PROCESS-LEVEL MEMO, keyed by the caller, the width and the candidate
  // set (the GPU does not change within a process). The recipe's answer is the same
  // every time, so this only saves the gate's ~10-100 ms on a model loaded
  // again; the study's answer is not, and there the memo is what keeps two
  // loads of one process on one kernel -- the members agree only to ~1e-3,
  // so an A/B that builds the model twice would otherwise compare two
  // kernels (MEASURED before the memo existed: krea2_vae.encode_tiled_
  // im2col_matches_hwconv read 0, 6.5e-4, 6.5e-4, 1.4e-4 over four runs).
  std::uint64_t mask = timed ? (1ull << 63) : 0ull;
  for (Kind k : cands) { mask |= 1ull << (int)k; }
  using Key = std::tuple<std::string, std::uint64_t, std::uint64_t>;
  const Key key{who != nullptr ? who : "", (std::uint64_t)C, mask};
  static std::mutex memo_mu;
  static std::map<Key, Kind> memo;
  {
    std::lock_guard<std::mutex> lk(memo_mu);
    const auto it = memo.find(key);
    if (it != memo.end()) {
      if (detail != nullptr) {
        *detail += std::string(timed ? "study " : "recipe ") +
                   name(it->second) + " (the process's)";
      }
      return it->second;
    }
  }
  auto remember = [&](Kind won) {
    std::lock_guard<std::mutex> lk(memo_mu);
    memo[key] = won;
    return won;
  };
  int N = kProbeN;
  if (const char* e = std::getenv("VPIPE_VAE_ATTN_TUNE_N")) {
    N = std::max(256, std::atoi(e));
  }
  const std::size_t hw = (std::size_t)N;
  const std::size_t n = hw * (std::size_t)C;
  metal_compute::SharedBuffer q = mc->make_shared_buffer(n * 2);
  metal_compute::SharedBuffer k = mc->make_shared_buffer(n * 2);
  metal_compute::SharedBuffer v = mc->make_shared_buffer(n * 2);
  metal_compute::SharedBuffer att = mc->make_shared_buffer(n * 2);
  if (q.empty() || k.empty() || v.empty() || att.empty()) {
    return timed ? fallback : order.front();
  }
  // Scratch is REUSED across calls, not reallocated: these buffers are UMA
  // and mlock-wired, and the materialized member asks for tens of MB of
  // score band per call. Wiring that per dispatch cost more than the
  // kernels being measured (MEASURED 1.21 s of study against ~0.2 s of GPU
  // work). A DEQUE, not a vector: alloc hands back a reference and the
  // materialized path holds the first while asking for the second, which a
  // reallocating vector would leave dangling.
  std::deque<metal_compute::SharedBuffer> scratch;
  std::size_t next = 0;
  bool alloc_ok = true;
  Alloc alloc = [&](std::size_t cnt) -> metal_compute::SharedBuffer& {
    if (next < scratch.size() && scratch[next].byte_size() >= cnt * 2) {
      return scratch[next++];
    }
    if (next < scratch.size()) { scratch.erase(scratch.begin() + (long)next); }
    scratch.insert(scratch.begin() + (long)next,
                   mc->make_shared_buffer(cnt * 2));
    return scratch[next++];
  };
  Release rel = [](const metal_compute::SharedBuffer&) {};
  const float scale = 1.0f / std::sqrt((float)C);

  // ---- CORRECTNESS GATE ----------------------------------------------
  //
  // MEASURED: on an M4 Pro the materialized member won the old timed tune
  // at 3 ms against the flash members' 4-8 ms and took the Boogu-Image VAE
  // round-trip from 37.8 dB to 5.79 -- because it MATERIALIZES QK^T in f16,
  // and this call site's Q/K are raw conv1x1 outputs, not normalized
  // projections. In that VAE's DECODER max|q| = 975 and max|k| = 428 at
  // D = 512, so the scores reach 1.24e8: every one of them is outside f16's
  // 65504 and the softmax collapses to an average. The ENCODER of the same
  // model peaks at 5885 and is fine, which is why the failure looked
  // intermittent.
  //
  // So a member is CHECKED against a reference before it is taken. The
  // probe deliberately drives the scores past f16 -- a positive-mean Q/K,
  // so the dot is ~D*A^2 rather than a random walk -- because that is the
  // property that separates the members. It runs O(N^2) once per member
  // checked: the recipe stops at the first that passes.
  //
  // The reference is whatever the caller can encode most simply and is
  // known good at any magnitude: the scalar O(N^2) member accumulates in
  // f32 per query row. If the caller has no scalar member (it writes
  // nothing), the gate is skipped rather than guessed at.
  auto fill_probe = [&](float amp) {
    auto* pq = static_cast<_Float16*>(q.contents());
    auto* pk = static_cast<_Float16*>(k.contents());
    auto* pv = static_cast<_Float16*>(v.contents());
    for (std::size_t i = 0; i < n; ++i) {
      const float t = (float)(i % 61) * 0.01f - 0.3f;
      pq[i] = (_Float16)(amp + t);
      pk[i] = (_Float16)(amp - t);
      pv[i] = (_Float16)(t * 0.5f);
    }
  };
  // AMPLITUDE. The dot is ~D*A^2, so A=20 at D=512 puts the scores near
  // 2.0e5 -- 3x past f16's 65504 -- while every INPUT stays comfortably
  // inside it. A member is therefore judged on where it keeps the SCORES
  // and on nothing else. MEASURED at A=10 (dot ~5.1e4, just UNDER the
  // limit) the materialized member still failed, but only at rel-L2 0.14
  // against a 0.05 bar; A=20 makes it unambiguous without driving the
  // softmax so peaked that correct members disagree on which key wins.
  fill_probe(20.0f);
  auto capture = [&](Kind kind, std::vector<float>* out) {
    next = 0;
    std::memset(att.contents(), 0, n * 2);
    autotune_run(mc, 1, [&](Enc& enc) {
      encode(enc, kind, q, k, v, att, hw, C, scale, alloc, rel);
    });
    const auto* pa = static_cast<const _Float16*>(att.contents());
    out->resize(n);
    for (std::size_t i = 0; i < n; ++i) { (*out)[i] = (float)pa[i]; }
  };
  std::vector<float> ref, got;
  capture(Kind::kScalar, &ref);
  double den = 0.0;
  for (float f : ref) { den += (double)f * (double)f; }
  // rel-L2 from the reference; non-finite reads as 1e9.
  auto distance = [&](Kind kind) {
    capture(kind, &got);
    double num = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(got[i])) { return 1e9; }
      const double d = (double)got[i] - (double)ref[i];
      num += d * d;
    }
    return std::sqrt(num / den);
  };
  // Named, always. A member silently dropped is a performance change
  // nobody can account for later, and the number is the only thing that
  // says whether the bar was close.
  auto refused = [&](Kind kind, double r) {
    if (detail != nullptr) {
      *detail += std::string(name(kind)) + " REJECTED(rel-L2 " +
                 std::to_string(r) + ") ";
    }
  };
  constexpr double kBar = 0.05;

  if (!timed) {
    if (den <= 0.0) {
      if (detail != nullptr) {
        *detail += std::string("recipe ") + name(order.front()) +
                   " (no reference: ungated)";
      }
      return remember(order.front());
    }
    for (Kind kind : order) {
      const double r = distance(kind);
      if (r < kBar) {
        if (detail != nullptr) {
          *detail += std::string("recipe ") + name(kind) +
                     " (verified, rel-L2 " + std::to_string(r) + ")";
        }
        return remember(kind);
      }
      refused(kind, r);
    }
    // Every member refused, the scalar one included: the REFERENCE is
    // what disagrees, and the recipe's first is the answer that cannot
    // make things worse.
    if (detail != nullptr) {
      *detail += std::string("recipe ") + name(order.front()) +
                 " (the gate refused every member)";
    }
    return remember(order.front());
  }

  // ---- THE TIMED STUDY (VPIPE_VAE_ATTN_TIMED=1) ------------------------
  //
  // Every member gated, the survivors timed on the probe: candidates run
  // INTERLEAVED each round and the per-round winner votes, which cancels
  // the SoC-power-gated clock. Pruned after one timed pass to what is
  // within 3x of the best (the members differ by an order of magnitude on
  // any GPU, and re-timing what already lost by 10x is wasted). Its answer
  // follows the probe's size and the box's state: read it as data for
  // recipe(), not as a default.
  std::vector<Kind> live;
  if (den > 0.0) {
    double worst_kept = 0.0;
    for (Kind kind : order) {
      const double r = distance(kind);
      if (r < kBar) {
        live.push_back(kind);
        worst_kept = std::max(worst_kept, r);
      } else {
        refused(kind, r);
      }
    }
    if (detail != nullptr && !live.empty()) {
      *detail += "verified(worst rel-L2 " + std::to_string(worst_kept) +
                 ") ";
    }
  }
  if (live.empty()) { live = order; }
  if (live.size() < 2) { return remember(live.front()); }
  fill_probe(0.0f);                          // the timing probe's values
  auto bench = [&](int i) -> double {
    if (!alloc_ok) { return 0.0; }
    next = 0;                                  // rewind the scratch ring
    const double t = autotune_time(mc, 1, [&](Enc& enc) {
      encode(enc, live[(std::size_t)i], q, k, v, att, hw, C, scale, alloc, rel);
    });
    for (const metal_compute::SharedBuffer& b : scratch) {
      if (b.empty()) { alloc_ok = false; }
    }
    return alloc_ok ? t : 0.0;
  };
  std::vector<double> first(live.size(), 0.0);
  double best_first = 0.0;
  for (std::size_t i = 0; i < live.size(); ++i) {
    first[i] = bench((int)i);
    if (first[i] <= 0.0) { return fallback; }
    if (best_first == 0.0 || first[i] < best_first) { best_first = first[i]; }
  }
  std::vector<Kind> kept;
  for (std::size_t i = 0; i < live.size(); ++i) {
    if (first[i] <= best_first * 3.0) { kept.push_back(live[i]); }
  }
  std::vector<double> us;
  int w = 0;
  live = kept;                                 // bench() indexes `live`
  if (live.size() > 1) {
    w = autotune_vote((int)live.size(), 5, 1, bench, &us);
    if (!alloc_ok) { return fallback; }
  }
  if (detail != nullptr) {
    *detail += "study:";
    for (std::size_t i = 0; i < live.size(); ++i) {
      *detail += std::string(" ") + name(live[i]);
      if (i < us.size()) {
        *detail += " " + std::to_string((long long)(us[i] / 1000.0)) + "ms";
      }
    }
  }
  return remember(live[(std::size_t)w]);
}

// The names this header had before the recipe, kept for plug-in sources
// that call them: `autotune` is choose() (`verify` is ignored -- the gate
// always runs -- and `measure` is `may_time`), `believed_order` recipe().
inline std::vector<Kind> believed_order(bool matrix_cores)
{
  return recipe(matrix_cores);
}

template <class Mc, class Enc>
inline Kind autotune(Mc* mc, int C, const std::vector<Kind>& cands,
                     Kind fallback, const EncodeFn& encode,
                     std::string* detail = nullptr, bool verify = true,
                     bool measure = true)
{
  (void)verify;
  return choose<Mc, Enc>(mc, C, cands, fallback, encode, detail, measure);
}

}  // namespace vpipe::genai::vae_mid_attn
