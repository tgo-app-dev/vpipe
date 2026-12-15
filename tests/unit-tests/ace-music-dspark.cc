// ACE-Music V1 Flash's DSpark speculative decoding (generative-models/
// ace-music/metal-ace-music-drafter.*, MetalAceMusicLm::verify and the
// protocol's speculative rounds): the drafter against a plain-torch
// restatement of the reference (tools/dump_ace_music_lm_golden.py
// `dspark`: fp32 on the CPU the truth, its bf16 the bar), a verify's rows
// against decode rows BIT FOR BIT, and the speculative stages against the
// plain ones token for token, greedy and sampled.
//
// Env:
//   VPIPE_ACE_MUSIC_TEST_MODEL_PATH  the ACE-Music-V1-Flash repository root.
//   VPIPE_ACE_MUSIC_GOLDEN           the golden directory (its lm/).
//   VPIPE_ACE_MUSIC_DSPARK_PACKS=1   the MLX packs' arms too.
//   VPIPE_ACE_MUSIC_BENCH=1          the speed table.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "generative-models/ace-music/ace-music-lm-protocol.h"
#include "generative-models/ace-music/metal-ace-music-drafter.h"
#include "generative-models/ace-music/metal-ace-music-lm.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using namespace vpipe::genai::ace_music;
using metal_compute::MetalCompute;
namespace fs = std::filesystem;

namespace {

std::string
env_(const char* k)
{
  const char* v = std::getenv(k);
  return (v != nullptr && *v != '\0') ? std::string(v) : std::string();
}

// Two loads compared token for token must run the same kernels, and the
// Qwen stack's decode and prefill attention tuners pick by timing at each
// load: MEASURED, a 3-minute song's plain music stage read 4477 tokens in
// one load and another sequence in the next with both unpinned (and a
// measured arm's draft then met a state no decode reaches). Pinned for
// the scope, as drama3's tests do.
struct PinnedTuners {
  static constexpr const char* kVars[2] = {"VPIPE_QWEN_GQA_AUTOTUNE",
                                           "VPIPE_QWEN_PREFILL_AUTOTUNE"};
  std::string was[2];
  PinnedTuners()
  {
    for (int i = 0; i < 2; ++i) {
      was[i] = env_(kVars[i]);
      ::setenv(kVars[i], "0", 1);
    }
  }
  ~PinnedTuners()
  {
    for (int i = 0; i < 2; ++i) {
      if (was[i].empty()) {
        ::unsetenv(kVars[i]);
      } else {
        ::setenv(kVars[i], was[i].c_str(), 1);
      }
    }
  }
};

// One variable set for a scope, put back after.
struct ScopedEnv {
  const char* k;
  std::string was;
  ScopedEnv(const char* key, const char* v) : k(key), was(env_(key))
  {
    ::setenv(k, v, 1);
  }
  ~ScopedEnv()
  {
    if (was.empty()) {
      ::unsetenv(k);
    } else {
      ::setenv(k, was.c_str(), 1);
    }
  }
};

FlexData
read_json_(const fs::path& p)
{
  std::ifstream in(p);
  if (!in) { return FlexData(); }
  return FlexData::from_json(in);
}

std::vector<std::int32_t>
ids_of_(const FlexData& a)
{
  std::vector<std::int32_t> out;
  for (const FlexData& v : a.as_array()) {
    out.push_back((std::int32_t)v.as_int());
  }
  return out;
}

struct Env {
  std::string root;
  fs::path gold;
  FlexData seq;
  bool ok = false;
};

Env
env_setup_()
{
  Env e;
  e.root = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string g = env_("VPIPE_ACE_MUSIC_GOLDEN");
  if (g.empty() || e.root.empty()) {
    std::printf("[ace-ds] SKIP: VPIPE_ACE_MUSIC_GOLDEN / "
                "_TEST_MODEL_PATH unset\n");
    return e;
  }
  e.gold = fs::path(g) / "lm";
  e.seq = read_json_(e.gold / "seq.json");
  if (!e.seq.is_object()) {
    std::printf("[ace-ds] SKIP: no seq.json\n");
    return e;
  }
  e.ok = true;
  return e;
}

std::unique_ptr<MetalAceMusicLm>
load_(MetalCompute* mc, const std::string& dir,
      MetalAceMusicLm::Config cfg = {})
{
  std::string err;
  auto m = MetalAceMusicLm::load(open_weight_set(dir, nullptr), mc,
                                 nullptr, cfg, &err);
  if (!m) { std::printf("[ace-ds] load %s: %s\n", dir.c_str(), err.c_str()); }
  return m;
}

std::vector<std::string>
subs_()
{
  std::vector<std::string> s = {"lm"};
  if (env_("VPIPE_ACE_MUSIC_DSPARK_PACKS") == "1") {
    s.push_back("lm-mlx-8bit");
    s.push_back("lm-mlx-4bit");
  }
  return s;
}

bool
same_bits_(const std::vector<float>& a, const std::vector<float>& b)
{
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::size_t
first_diff_(const std::vector<float>& a, const std::vector<float>& b)
{
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) { return i; }
  }
  return a.size() == b.size() ? (std::size_t)-1 : n;
}

std::vector<float>
read_f32_(const fs::path& p)
{
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in) { return {}; }
  const std::size_t n = (std::size_t)in.tellg() / 4;
  std::vector<float> v(n);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
  return v;
}

double
rel_l2_(const float* a, const float* b, std::size_t n)
{
  double num = 0, den = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

std::unique_ptr<MetalAceMusicDrafter>
drafter_(const std::string& root, MetalAceMusicLm* lm)
{
  std::string err;
  auto d = MetalAceMusicDrafter::load(
      open_weight_set(root + "/drafter", nullptr), lm, &err);
  if (!d) { std::printf("[ace-ds] drafter: %s\n", err.c_str()); }
  return d;
}

}  // namespace

// ---- the drafter against the golden -------------------------------------

// Each case's taps (a real song's context, captured by the golden's
// restatement), then a block of 7 after its anchor: every row's logits
// within the reference's own bf16 distance from fp32 (x 1.25), and the
// Markov chain's greedy picks fp32's.
TEST(ace_music_dspark, drafter_matches_golden)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  const FlexData meta = read_json_(e.gold / "meta.json");
  if (!meta.is_object() || !meta.as_object().contains("dspark")) {
    std::printf("[ace-ds] SKIP: no dspark golden\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto lm = load_(mc, e.root + "/lm");
  ASSERT_TRUE(lm != nullptr);
  if (!lm) { return; }
  auto d = drafter_(e.root, lm.get());
  ASSERT_TRUE(d != nullptr);
  if (!d) { return; }
  EXPECT_TRUE((d->taps() == std::vector<int>{1, 6, 23, 26, 29}));
  int cases = 0;
  const FlexData ds = meta.as_object().at("dspark");
  for (const auto& [name_v, c] : ds.as_object()) {
    const std::string name(name_v);
    const auto o = c.as_object();
    const std::string stage(o.at("stage").as_string());
    const int ctx = (int)o.at("ctx").as_int();
    const int count = (int)o.at("count").as_int();
    const auto anchor = (std::int32_t)o.at("anchor").as_int();
    const double bar = 1.25 * o.at("rel_bf16").as_real();
    const auto picks = ids_of_(o.at("picks"));
    const HeadRows head =
        stage == "plan" ? HeadRows::plan() : HeadRows::music();
    const auto taps = read_f32_(e.gold / "dspark" / (name + "_taps.f32"));
    const auto ref = read_f32_(e.gold / "dspark" / (name + "_fp32.f32"));
    ASSERT_TRUE(taps.size() == (std::size_t)ctx * 5 * kLmHidden);
    ASSERT_TRUE(ref.size() ==
                (std::size_t)count * (std::size_t)head.count());
    std::string err;
    ASSERT_TRUE(d->reset(ctx + 8, &err));
    ASSERT_TRUE(d->ingest_host(taps.data(), ctx, &err));
    std::vector<std::int32_t> got;
    std::vector<float> lg;
    ASSERT_TRUE(d->draft(anchor, count, head, 1.0, 0, {}, &got, &err, &lg));
    ASSERT_TRUE(lg.size() == ref.size());
    const std::size_t w = (std::size_t)head.count();
    double worst = 0;
    for (int r = 0; r < count; ++r) {
      worst = std::max(worst, rel_l2_(lg.data() + r * w,
                                      ref.data() + r * w, w));
    }
    const double all = rel_l2_(lg.data(), ref.data(), lg.size());
    std::string gs, ps;
    for (const auto g : got) { gs += " " + std::to_string(g); }
    for (const auto p : picks) { ps += " " + std::to_string(p); }
    std::printf("[ace-ds] %s: logits %.5f (worst row %.5f, bar %.5f); "
                "picks%s / ref%s\n", name.c_str(), all, worst, bar,
                gs.c_str(), ps.c_str());
    EXPECT_TRUE(all <= bar);
    EXPECT_TRUE(got == picks);
    // A shorter block's rows are the long block's first rows: each row
    // attends the cache and the anchor alone.
    for (int k = 1; k < count; ++k) {
      std::vector<std::int32_t> g2;
      std::vector<float> l2;
      ASSERT_TRUE(d->draft(anchor, k, head, 1.0, 0, {}, &g2, &err, &l2));
      const bool same =
          std::equal(l2.begin(), l2.end(), lg.begin()) &&
          std::equal(g2.begin(), g2.end(), got.begin());
      if (!same) {
        std::printf("[ace-ds] %s: a block of %d is not the first rows of "
                    "7 (picks", name.c_str(), k);
        for (const auto g : g2) { std::printf(" %d", g); }
        std::printf(")\n");
      }
      EXPECT_TRUE(same);
    }
    ++cases;
  }
  EXPECT_TRUE(cases >= 4);
}

// The same cases with the taps the TARGET captures (its bf16 forward over
// the golden's sequence, read by the drafter on the GPU): the logits
// within 2x the reference's bf16 distance. VPIPE_ACE_MUSIC_DSPARK_MUTATE=
// tap reads the third tap one visit late and must fail.
TEST(ace_music_dspark, drafter_reads_the_targets_taps)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  const FlexData meta = read_json_(e.gold / "meta.json");
  if (!meta.is_object() || !meta.as_object().contains("dspark")) {
    std::printf("[ace-ds] SKIP: no dspark golden\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto lm = load_(mc, e.root + "/lm");
  ASSERT_TRUE(lm != nullptr);
  if (!lm) { return; }
  auto d = drafter_(e.root, lm.get());
  ASSERT_TRUE(d != nullptr);
  if (!d) { return; }
  if (env_("VPIPE_ACE_MUSIC_DSPARK_MUTATE") == "tap") {
    d->set_test_tap_shift(true);
    std::printf("[ace-ds] MUTATION: the third tap a visit late\n");
  }
  lm->set_captures(d->taps());
  lm->set_capture_host(false);
  int cases = 0;
  const FlexData ds = meta.as_object().at("dspark");
  for (const auto& [name_v, c] : ds.as_object()) {
    const std::string name(name_v);
    const auto o = c.as_object();
    const std::string stage(o.at("stage").as_string());
    const int ctx = (int)o.at("ctx").as_int();
    const int count = (int)o.at("count").as_int();
    const auto anchor = (std::int32_t)o.at("anchor").as_int();
    const double bar = 2.0 * o.at("rel_bf16").as_real();
    const HeadRows head =
        stage == "plan" ? HeadRows::plan() : HeadRows::music();
    const FlexData sq =
        e.seq.as_object().at(stage == "plan" ? "plan_seq" : "music_seq");
    const auto seq = ids_of_(sq);
    ASSERT_TRUE((int)seq.size() > ctx);
    const auto ref = read_f32_(e.gold / "dspark" / (name + "_fp32.f32"));
    std::string err;
    std::vector<float> one, lg;
    std::vector<std::int32_t> got;
    ASSERT_TRUE(lm->prefill(std::vector<std::int32_t>(
                                seq.begin(), seq.begin() + ctx),
                            head, &one, &err));
    ASSERT_TRUE(d->reset(ctx + 8, &err));
    ASSERT_TRUE(d->ingest(ctx, &err));
    ASSERT_TRUE(d->draft(anchor, count, head, 1.0, 0, {}, &got, &err, &lg));
    ASSERT_TRUE(lg.size() == ref.size());
    const double all = rel_l2_(lg.data(), ref.data(), lg.size());
    std::printf("[ace-ds] %s on the target's taps: logits %.5f (bar "
                "%.5f)\n", name.c_str(), all, bar);
    EXPECT_TRUE(all <= bar);
    ++cases;
  }
  EXPECT_TRUE(cases >= 4);
}

// ---- the rejection rule -------------------------------------------------

namespace {

// Pearson's chi-square of `counts` against `prob` x N, bins with an
// expected count under 5 pooled into one.
double
chi2_(const std::vector<long>& counts, const std::vector<double>& prob,
      long n, int* df)
{
  double c2 = 0, pe = 0, po = 0;
  int bins = 0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const double e = prob[i] * (double)n;
    if (e < 5) {
      pe += e;
      po += (double)counts[i];
      continue;
    }
    c2 += (counts[i] - e) * (counts[i] - e) / e;
    ++bins;
  }
  if (pe > 0) {
    c2 += (po - pe) * (po - pe) / pe;
    ++bins;
  }
  *df = bins - 1;
  return c2;
}

LmDist
dist_of_(const std::vector<std::int32_t>& ids, const std::vector<float>& p)
{
  LmDist d;
  d.ids = ids;
  d.p = p;
  for (const float x : p) { d.ks += x; }
  return d;
}

}  // namespace

// The standard acceptance with fixed distributions: a draft drawn from q,
// kept with probability min(1, p / q), else redrawn from norm(max(0,
// p - q)) -- the token drawn must follow p. 400k rounds: chi-square
// within the 1e-4 quantile of its degrees of freedom, and each test seam
// (the residual drawn unnormalized, q ignored) far past it.
TEST(ace_music_dspark, rejection_follows_the_target)
{
  // p over ids 10..17 (unnormalized, as pick's are); q puts mass on ids
  // p does not take (20, 21) and misses one p takes (17).
  const LmDist p = dist_of_({10, 11, 12, 13, 14, 15, 16, 17},
                            {0.30f, 0.20f, 0.15f, 0.10f, 0.08f, 0.07f,
                             0.06f, 0.04f});
  const LmDist q = dist_of_({11, 10, 20, 12, 13, 21, 14, 15, 16},
                            {0.35f, 0.10f, 0.15f, 0.05f, 0.15f, 0.05f,
                             0.05f, 0.05f, 0.05f});
  const long n = 400000;
  auto run = [&](int mutation) {
    set_test_accept_mutation(mutation);
    std::mt19937_64 rng(1234);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<long> counts(p.ids.size() + 1, 0);
    for (long t = 0; t < n; ++t) {
      const std::int32_t d = draw(q, rng);
      std::int32_t r = d;
      const bool kept = accept_draft(p, q, d, U(rng), rng, &r);
      const std::int32_t tok = kept ? d : r;
      std::size_t i = 0;
      while (i < p.ids.size() && p.ids[i] != tok) { ++i; }
      ++counts[i];  // the last bin: a token p does not take
    }
    set_test_accept_mutation(0);
    std::vector<double> prob;
    for (const auto id : p.ids) { prob.push_back(p.prob(id)); }
    prob.push_back(0.0);
    int df = 0;
    const double c2 = chi2_(counts, prob, n, &df);
    // A token outside p is impossible: counted as a huge excess.
    return counts.back() > 0 ? 1e9 : c2;
  };
  // The 1e-4 upper quantile of chi-square at 7 degrees of freedom.
  const double bar = 29.9;
  const double ok = run(0), unnorm = run(1), noq = run(2);
  std::printf("[ace-ds] rejection: chi-square %.2f (bar %.1f at 7 df); "
              "MUTATIONS residual unnormalized %.1f, q ignored %.1f\n", ok,
              bar, unnorm, noq);
  EXPECT_TRUE(ok < bar);
  EXPECT_TRUE(unnorm > bar);
  EXPECT_TRUE(noq > bar);
}

// A sampled draft on the GPU (ace_ds_sample): each slot's distribution is
// the protocol's dist() of the slot's logits + Markov bias under the
// stage's recipe (the window penalty over the history AND the drafts
// before the slot), and the draws follow it (chi-square over 3000 draws).
TEST(ace_music_dspark, the_sampled_draft_is_its_recipe)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto lm = load_(mc, e.root + "/lm");
  ASSERT_TRUE(lm != nullptr);
  if (!lm) { return; }
  auto d = drafter_(e.root, lm.get());
  ASSERT_TRUE(d != nullptr);
  if (!d) { return; }
  lm->set_captures(d->taps());
  lm->set_capture_host(false);
  const auto seq = ids_of_(e.seq.as_object().at("music_seq"));
  const int ctx = std::min((int)seq.size() - 1, 200);
  ASSERT_TRUE(ctx > 60);
  const HeadRows head = HeadRows::music();
  std::string err;
  std::vector<float> one;
  ASSERT_TRUE(lm->prefill(std::vector<std::int32_t>(seq.begin(),
                                                    seq.begin() + ctx),
                          head, &one, &err));
  ASSERT_TRUE(d->reset(ctx + 8, &err));
  ASSERT_TRUE(d->ingest(ctx, &err));
  // The music stage's recipe; the history its last codes, two repeated
  // so the penalty counts more than one.
  LmSampling s = LmSamplingSet().music;
  std::vector<std::int32_t> hist(seq.begin() + ctx - 48, seq.begin() + ctx);
  hist.push_back(hist[3]);
  hist.push_back(hist[3]);
  const std::int32_t anchor = seq[(std::size_t)ctx];
  std::mt19937_64 rng(99);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int checked = 0;
  for (const int count : {1, 3}) {
    std::vector<float> uni(7), lg;
    for (float& x : uni) { x = (float)U(rng); }
    std::vector<std::int32_t> drafts;
    std::vector<DraftQ> q;
    ASSERT_TRUE(d->draft_sampled(anchor, count, head, s, hist, uni, &drafts,
                                 &q, &err, &lg));
    ASSERT_TRUE((int)q.size() == count);
    const std::size_t w = (std::size_t)head.count();
    const std::vector<float> bias = d->test_bias(head);
    std::vector<float> v(lg.begin() + (std::ptrdiff_t)((count - 1) * w),
                         lg.begin() + (std::ptrdiff_t)(count * w));
    for (std::size_t i = 0; i < w; ++i) { v[i] += bias[i]; }
    std::vector<std::int32_t> h2 = hist;
    h2.insert(h2.end(), drafts.begin(), drafts.end() - 1);
    LmDist hd;
    dist(v, head, s, h2, &hd);
    const DraftQ& g = q[(std::size_t)count - 1];
    const std::size_t m = std::min(hd.ids.size(), g.ids.size());
    std::size_t same = 0;
    double worst = 0;
    while (same < m && hd.ids[same] == g.ids[same]) {
      worst = std::max(worst, std::fabs(hd.prob(g.ids[same]) -
                                        (double)g.q[same]));
      ++same;
    }
    std::printf("[ace-ds] sampled slot %d: %zu / %zu ids in order "
                "(host %zu), q within %.2e\n", count - 1, same,
                g.ids.size(), hd.ids.size(), worst);
    // The cut may land one token apart at the top-p boundary (float
    // sums in another order); every id before it is the host's.
    EXPECT_TRUE(same + 1 >= std::max(hd.ids.size(), g.ids.size()));
    EXPECT_TRUE(same >= 2);
    EXPECT_TRUE(worst < 1e-3);
    EXPECT_TRUE(drafts.back() == g.ids[0] ||
                std::find(g.ids.begin(), g.ids.end(), drafts.back()) !=
                    g.ids.end());
    ++checked;
  }
  // The draws: slot 0, 3000 blocks of one draft, fresh uniforms.
  std::vector<std::int32_t> ids0;
  std::vector<double> q0;
  std::vector<long> counts;
  const long n = 3000;
  for (long t = 0; t < n; ++t) {
    std::vector<float> uni(7);
    for (float& x : uni) { x = (float)U(rng); }
    std::vector<std::int32_t> drafts;
    std::vector<DraftQ> q;
    ASSERT_TRUE(d->draft_sampled(anchor, 1, head, s, hist, uni, &drafts, &q,
                                 &err));
    if (t == 0) {
      ids0 = q[0].ids;
      for (const float x : q[0].q) { q0.push_back(x); }
      counts.assign(ids0.size(), 0);
    }
    ASSERT_TRUE(q[0].ids == ids0);
    const auto it = std::find(ids0.begin(), ids0.end(), drafts[0]);
    ASSERT_TRUE(it != ids0.end());
    ++counts[(std::size_t)(it - ids0.begin())];
  }
  int df = 0;
  const double c2 = chi2_(counts, q0, n, &df);
  std::printf("[ace-ds] sampled draws: chi-square %.2f at %d df over %zu "
              "ids\n", c2, df, ids0.size());
  // Far inside: the 1e-4 quantile is ~df + 4 sqrt(2 df) + 10.
  EXPECT_TRUE(c2 < df + 4.0 * std::sqrt(2.0 * std::max(df, 1)) + 10.0);
  EXPECT_TRUE(checked == 2);
}

// ---- a verify's rows are decode rows -----------------------------------

// The music sequence's prefix, then its next tokens decoded one step at a
// time against the same tokens through verifies of 1-8 rows with partial
// keeps between them, and plain steps after a verify: every logits row
// and every tap identical to the bit.
TEST(ace_music_dspark, verify_rows_are_decode_rows)
{
  const PinnedTuners pinned;
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  const auto seq = ids_of_(e.seq.as_object().at("music_seq"));
  const int row0 = (int)e.seq.as_object().at("music_row0").as_int();
  const std::vector<int> caps = {1, 6, 23, 26, 29};
  const HeadRows head = HeadRows::music();
  const std::size_t w = (std::size_t)head.count();
  // The rounds: rows a verify runs and rows it keeps; 0 rows = a step.
  // Steps come first: a verify after steps (the chooser's no-draft rounds)
  // once read a wrong DeltaNet state.
  const std::vector<std::pair<int, int>> rounds = {
      {0, 0}, {0, 0}, {1, 1}, {4, 2}, {0, 0}, {8, 8}, {3, 1}, {5, 3},
      {0, 0}, {2, 2}, {6, 6}, {7, 4}, {2, 1}};
  // The DeltaNet step's dv rows a simdgroup, both widths its tuner can
  // pick (it votes by timing at the first prefill of 512 rows or more):
  // the verify's ring kernel launched at the TUNED width while it is
  // ndv4 itself, and at ndv2 it ran past each head's state -- NaN taps,
  // "an id past vocab" -- only on the loads whose vote went to ndv2.
  // The choice is made at a load's first prefill of 512 rows or more,
  // so each load is warmed with one (this sequence's is shorter).
  for (const char* ndv : {"4", "2"})
  for (const std::string& sub : subs_()) {
    const ScopedEnv pin_ndv("VPIPE_QWEN_GDN_NDV", ndv);
    // A w4 stack keeps the GEMVs by default; its matrix-unit rows are
    // held to the same bar here (unless the environment says otherwise).
    const std::string asked = env_("VPIPE_QWEN_LOOP_NAX");
    const ScopedEnv nax_rows("VPIPE_QWEN_LOOP_NAX",
                             asked.empty() ? "63" : asked.c_str());
    auto lm = load_(mc, e.root + "/" + sub);
    ASSERT_TRUE(lm != nullptr);
    if (!lm) { return; }
    lm->set_captures(caps);
    std::vector<std::int32_t> pre(seq.begin(), seq.begin() + row0);
    const int total = (int)seq.size() - row0;
    std::string err;
    {
      std::vector<std::int32_t> warm;
      while (warm.size() < 512) {
        warm.insert(warm.end(), pre.begin(), pre.end());
      }
      std::vector<float> wl;
      ASSERT_TRUE(lm->prefill(warm, head, &wl, &err));
    }
    // Plain: every row a step.
    std::vector<std::vector<float>> plain((std::size_t)total);
    std::vector<std::vector<std::vector<float>>> ptap((std::size_t)total);
    std::vector<float> one;
    ASSERT_TRUE(lm->prefill(pre, head, &one, &err));
    for (int i = 0; i < total; ++i) {
      ASSERT_TRUE(lm->step(seq[(std::size_t)(row0 + i)], head, &plain[i],
                           &err));
      for (std::size_t c = 0; c < caps.size(); ++c) {
        ptap[(std::size_t)i].push_back(lm->captured(c));
      }
    }
    // Speculative: the same tokens through the rounds.
    ASSERT_TRUE(lm->prefill(pre, head, &one, &err));
    int at = 0, rows_cmp = 0, bad = -1, bad_tap = -1, verifies = 0;
    std::vector<float> lg;
    for (std::size_t r = 0; at < total; ++r) {
      const auto [n0, k0] = rounds[r % rounds.size()];
      int n = std::min(n0, total - at), keep = std::min(k0, n);
      if (n0 == 0) {
        ASSERT_TRUE(lm->step(seq[(std::size_t)(row0 + at)], head, &lg,
                             &err));
        if (!same_bits_(lg, plain[(std::size_t)at]) && bad < 0) { bad = at; }
        for (std::size_t c = 0; c < caps.size(); ++c) {
          if (lm->captured(c) != ptap[(std::size_t)at][c] && bad_tap < 0) {
            bad_tap = at;
          }
        }
        ++at;
        ++rows_cmp;
        continue;
      }
      std::vector<std::int32_t> ids(seq.begin() + row0 + at,
                                    seq.begin() + row0 + at + n);
      ASSERT_TRUE(lm->verify(ids, head, &lg, &err));
      ++verifies;
      for (int k = 0; k < keep; ++k) {
        std::vector<float> row(lg.begin() + (std::ptrdiff_t)(k * w),
                               lg.begin() + (std::ptrdiff_t)((k + 1) * w));
        if (!same_bits_(row, plain[(std::size_t)(at + k)]) && bad < 0) {
          bad = at + k;
          std::printf("[ace-ds] %s row %d (verify of %d, row %d) differs "
                      "at %zu\n", sub.c_str(), at + k, n, k,
                      first_diff_(row, plain[(std::size_t)(at + k)]));
        }
        for (std::size_t c = 0; c < caps.size(); ++c) {
          const auto& cv = lm->captured(c);
          const auto& pv = ptap[(std::size_t)(at + k)][c];
          if (!std::equal(pv.begin(), pv.end(),
                          cv.begin() + (std::ptrdiff_t)k * kLmHidden) &&
              bad_tap < 0) {
            bad_tap = at + k;
          }
        }
        ++rows_cmp;
      }
      ASSERT_TRUE(lm->commit_verify(keep, &err));
      at += keep;
    }
    std::printf("[ace-ds] %s ndv%s: %d rows over %d verifies and steps: "
                "logits %s, taps %s; %llu projections on the matrix "
                "units, head %s\n", sub.c_str(), ndv, rows_cmp,
                verifies,
                bad < 0 ? "IDENTICAL" : "DIFFER",
                bad_tap < 0 ? "IDENTICAL" : "DIFFER",
                (unsigned long long)lm->matrix_rows(),
                lm->matrix_head() ? "too" : "not");
    // On matrix cores the affine packs' rows take them (unless asked off).
    if (mc->supports_matrix_cores() && sub != "lm" &&
        (asked.empty() || std::atoi(asked.c_str()) != 0)) {
      EXPECT_TRUE(lm->matrix_rows() > 0 && lm->matrix_head());
    }
    EXPECT_TRUE(verifies > 0 && rows_cmp == total);
    EXPECT_TRUE(bad < 0 && bad_tap < 0);
  }
}

// ---- the speculative stages are the plain ones --------------------------

namespace {

std::unique_ptr<Tokenizer>
tokenizer_(const std::string& root)
{
  return Tokenizer::from_huggingface_json(root + "/lm/tokenizer.json",
                                          nullptr);
}

std::string
stats_(const LmStageStats& s)
{
  char b[160];
  std::snprintf(b, sizeof b, "%d tok, %d rounds, %d/%d kept, %d steps%s",
                s.tokens, s.rounds, s.accepted, s.drafted, s.steps,
                s.let_go_at >= 0 ? ", let go" : "");
  return b;
}

}  // namespace

// A short song (plan, score, music) plain and speculative at each depth,
// greedy (either acceptance) and sampled (exact match): the plan, the
// score and every music code identical.
// The drafts a round pinned at the caps (depth 1), measured (depth 2) and
// pinned at 3 (depth 3). VPIPE_ACE_MUSIC_DSPARK_MUTATE=rollback leaves
// every visit's DeltaNet state at the verify's last row and must fail.
TEST(ace_music_dspark, speculative_stages_are_the_plain_ones)
{
  const PinnedTuners pinned;
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto tok = tokenizer_(e.root);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) { return; }
  const bool mutate = env_("VPIPE_ACE_MUSIC_DSPARK_MUTATE") == "rollback";
  std::string depths = env_("VPIPE_ACE_MUSIC_DSPARK_DEPTHS");
  if (depths.empty()) { depths = "123"; }
  for (const char dc : depths) {
    const int depth = dc - '0';
    MetalAceMusicLm::Config cfg;
    cfg.depth = depth;
    auto lm = load_(mc, e.root + "/lm", cfg);
    ASSERT_TRUE(lm != nullptr);
    if (!lm) { return; }
    auto d = drafter_(e.root, lm.get());
    ASSERT_TRUE(d != nullptr);
    if (!d) { return; }
    if (mutate) { lm->set_test_skip_gdn_rollback(true); }
    LmDraft dr;
    dr.drafter = d.get();
    dr.drafts = depth == 1 ? 7 : depth == 2 ? -1 : 3;
    // Greedy under both acceptances (the rejection rule is the plain
    // decode at top-k 1), sampled under exact match.
    for (const int arm : {0, 1, 2}) {
      const bool greedy = arm < 2;
      dr.acceptance = arm == 0 ? DraftAcceptance::kRejection
                               : DraftAcceptance::kExact;
      LmRequest q;
      q.caption = "Upbeat synth-pop with bright female vocals, 120 BPM.";
      q.lyrics =
          "[Verse]\nCity lights are calling me\n[Chorus]\nWe run tonight";
      q.duration = 8;
      q.seed = 7;
      q.abc = true;
      if (greedy) {
        for (LmSampling* s : {&q.sampling.plan, &q.sampling.abc,
                              &q.sampling.music}) {
          s->top_k = 1;
        }
      }
      LmResult a, b;
      std::string err;
      ASSERT_TRUE(run_lm(*lm, *tok, q, &a, &err));
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = run_lm(*lm, *tok, q, &b, &err, {}, {}, dr);
      if (!ok) { std::printf("[ace-ds] spec: %s\n", err.c_str()); }
      ASSERT_TRUE(ok);
      (void)t0;
      const bool same = a.plan == b.plan && a.score == b.score &&
                        a.music_codes == b.music_codes;
      auto at_ = [](const auto& x, const auto& y) {
        std::size_t i = 0;
        while (i < x.size() && i < y.size() && x[i] == y[i]) { ++i; }
        return i;
      };
      if (!same) {
        std::printf("[ace-ds] first differences: plan %zu of %zu/%zu, "
                    "score %zu of %zu/%zu, music %zu of %zu/%zu\n",
                    at_(a.plan, b.plan), a.plan.size(), b.plan.size(),
                    at_(a.score, b.score), a.score.size(), b.score.size(),
                    at_(a.music_codes, b.music_codes),
                    a.music_codes.size(), b.music_codes.size());
      }
      std::printf("[ace-ds] depth %d %s: %s (plan %zu / score %zu chars, "
                  "%zu codes)\n  plan  %s\n  abc   %s\n  music %s\n",
                  depth,
                  arm == 0   ? "greedy rejection"
                  : arm == 1 ? "greedy exact"
                             : "sampled exact",
                  same ? "IDENTICAL" : "DIFFER", a.plan.size(),
                  a.score.size(), a.music_codes.size(),
                  stats_(b.plan_stats).c_str(),
                  stats_(b.abc_stats).c_str(),
                  stats_(b.music_stats).c_str());
      // Drafted, and kept -- or, measured, let go once it did not pay.
      EXPECT_TRUE(b.music_stats.rounds > 0 &&
                  (b.music_stats.accepted > 0 ||
                   b.music_stats.let_go_at >= 0));
      EXPECT_TRUE(same);
    }
  }
}

// ---- memory -------------------------------------------------------------

namespace {

class DevicePeak {
public:
  explicit DevicePeak(MetalCompute* mc)
      : _mc(mc), _base(mc->memory_budget().allocated), _peak(_base)
  {
    _t = std::thread([this] {
      while (!_done.load()) {
        const std::size_t a = _mc->memory_budget().allocated;
        if (a > _peak.load()) { _peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
    });
  }
  ~DevicePeak() { stop(); }
  std::size_t base() const { return _base; }
  std::size_t stop()
  {
    if (!_done.exchange(true)) {
      _t.join();
      const std::size_t a = _mc->memory_budget().allocated;
      if (a > _peak.load()) { _peak.store(a); }
    }
    return _peak.load() - _base;
  }

private:
  MetalCompute*            _mc;
  std::size_t              _base;
  std::atomic<std::size_t> _peak;
  std::atomic<bool>        _done{false};
  std::thread              _t;
};

LmRequest
song_request_()
{
  LmRequest q;
  q.caption = "Upbeat synth-pop with bright female vocals, 120 BPM.";
  q.lyrics = "[Verse]\nCity lights are calling me\n[Chorus]\nWe run tonight";
  q.duration = 8;
  q.seed = 7;
  q.abc = true;
  return q;
}

}  // namespace

// The drafter holds what it books (held_bytes), and a song's speculative
// decode grows the device by no more than the plan books beside the plain
// run: the language model's run_bytes with `draft` and the drafter's
// run_bytes at the longest sequence a stage may reach (the score's 8192
// tokens past its prefix, as the stage books).
//
// The draft's own growth is the drafted run's PEAK less the plain run's,
// both from the device as it stood before the plain run: a run gives its
// contexts back at its end, so the drafted run grows the target's pool
// again, and its growth from where the plain run left the device holds
// the target's part beside the draft's. MEASURED (M5 Ultra, tuners
// pinned, the same bits with VPIPE_ACE_MUSIC_DS_HOLD 0 and 1): the 4-bit
// pack's drafted run grew 540.3 MB from where the plain run left the
// device, the plain run 541.3 -- the target's pool again -- against 502.3
// booked for the draft; its own 174.2. The tuners are pinned: unpinned,
// the tuners' votes move the song process to process (the score's prefix
// 8419 / 8430 tokens), and the plain run's growth with it (bf16 347.5 /
// 447.5 MB on the Ultra), which read as the held ingest's.
TEST(ace_music_dspark, holds_and_grows_what_it_books)
{
  const PinnedTuners pinned;
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto tok = tokenizer_(e.root);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) { return; }
  const std::string ddir = e.root + "/drafter";
  for (const std::string& sub : subs_()) {
    const std::string dir = e.root + "/" + sub;
    auto lm = load_(mc, dir);
    ASSERT_TRUE(lm != nullptr);
    if (!lm) { return; }
    const std::size_t before = mc->memory_budget().allocated;
    auto d = drafter_(e.root, lm.get());
    ASSERT_TRUE(d != nullptr);
    if (!d) { return; }
    const std::size_t loaded = mc->memory_budget().allocated - before;
    const std::size_t held = MetalAceMusicDrafter::held_bytes(ddir);
    std::printf("[ace-ds] drafter held %.2f MB, booked %.2f MB, its load "
                "grew the device %.2f MB\n", d->resident_bytes() / 1e6,
                held / 1e6, loaded / 1e6);
    EXPECT_TRUE(d->resident_bytes() == held);

    // The plain song, then the same song drafted, on the same model.
    const LmRequest q = song_request_();
    LmResult a, b;
    std::string err;
    DevicePeak p0(mc);
    const std::size_t base0 = p0.base();
    ASSERT_TRUE(run_lm(*lm, *tok, q, &a, &err));
    const std::size_t plain = p0.stop();
    LmDraft dr;
    dr.drafter = d.get();
    // The exact rule: the plain song token for token, so what the run
    // grows past the plain one is the draft's alone. Under rejection the
    // song is another draw, whose own K/V pool may double past the plain
    // run's (the target's growth, booked in book0): MEASURED on the M5
    // Ultra, 8-bit, 539 MB grown against the draft's 502 booked.
    dr.acceptance = DraftAcceptance::kExact;
    DevicePeak p1(mc);
    ASSERT_TRUE(run_lm(*lm, *tok, q, &b, &err, {}, {}, dr));
    const std::size_t extra = p1.stop();
    // What the plain run left allocated (the target's grow-only scratch)
    // is the drafted run's floor: its peak from base0 is kept + extra.
    const std::size_t kept = p1.base() - base0;
    const std::size_t drafted = kept + extra;
    const double own = (double)drafted - (double)plain;
    EXPECT_TRUE(a.music_codes == b.music_codes);
    ASSERT_TRUE(b.music_stats.rounds > 0);
    // The longest sequence: the score's prefix and its 8192-token limit.
    const int runs = std::max(b.abc_stats.runs, 1);
    const int n = b.abc_stats.prefill_tokens / runs + 8192;
    const std::size_t book0 = MetalAceMusicLm::run_bytes(dir, nullptr, n);
    const std::size_t book1 =
        MetalAceMusicLm::run_bytes(dir, nullptr, n, 0, true) +
        MetalAceMusicDrafter::run_bytes(n + kDraftMax + 1);
    std::printf("[ace-ds] %s, %d tokens booked, score %zu chars: plain "
                "grew %.1f MB of %.1f booked, kept %.1f; drafted grew "
                "%.1f from there, %.1f in all of %.1f booked; the "
                "draft's own %.1f MB of %.1f booked\n", sub.c_str(), n,
                a.score.size(), plain / 1e6, book0 / 1e6, kept / 1e6,
                extra / 1e6, drafted / 1e6, book1 / 1e6, own / 1e6,
                (book1 - book0) / 1e6);
    EXPECT_TRUE(plain <= book0);
    EXPECT_TRUE(drafted <= book1);
    EXPECT_TRUE(own <= (double)(book1 - book0));
  }
}

// ---- the bench ----------------------------------------------------------

// VPIPE_ACE_MUSIC_DSPARK_BENCH=<seconds>: a song of that length written
// plain and drafted (measured, and pinned at VPIPE_ACE_MUSIC_DSPARK_PIN
// drafts when set), sampled as the release samples, at the model's depth;
// each stage's tokens a second, rounds and drafts kept. Packs by
// VPIPE_ACE_MUSIC_DSPARK_PACKS. An exact-match song must be the plain one.
TEST(ace_music_dspark, bench)
{
  const std::string secs = env_("VPIPE_ACE_MUSIC_DSPARK_BENCH");
  if (secs.empty()) { return; }
  const PinnedTuners pinned;
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto tok = tokenizer_(e.root);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) { return; }
  const std::string pin = env_("VPIPE_ACE_MUSIC_DSPARK_PIN");
  for (const std::string& sub : subs_()) {
    auto lm = load_(mc, e.root + "/" + sub);
    ASSERT_TRUE(lm != nullptr);
    if (!lm) { return; }
    auto d = drafter_(e.root, lm.get());
    ASSERT_TRUE(d != nullptr);
    if (!d) { return; }
    LmRequest q = song_request_();
    q.duration = std::atof(secs.c_str());
    q.lyrics =
        "[Verse]\nCity lights are calling me\nNeon rivers running free\n"
        "[Chorus]\nWe run tonight, we run tonight\nHearts on fire, "
        "burning bright\n[Verse]\nEvery street a melody\nEvery heartbeat "
        "sets us free\n[Chorus]\nWe run tonight, we run tonight\n";
    // Arms: {drafts (-2 plain, -1 measured, else pinned), exact}. The
    // acceptances by VPIPE_ACE_MUSIC_DSPARK_ACCEPT: rejection, exact or
    // both (default).
    const std::string acc = env_("VPIPE_ACE_MUSIC_DSPARK_ACCEPT");
    std::vector<bool> accs;
    if (acc != "exact") { accs.push_back(false); }
    if (acc != "rejection") { accs.push_back(true); }
    std::vector<std::pair<int, bool>> arms = {{-2, true}};
    for (const bool x : accs) {
      arms.emplace_back(-1, x);
      if (!pin.empty()) { arms.emplace_back(std::atoi(pin.c_str()), x); }
    }
    // VPIPE_ACE_MUSIC_DSPARK_ORDER=last: the plain arm after the others.
    if (env_("VPIPE_ACE_MUSIC_DSPARK_ORDER") == "last") {
      arms.erase(arms.begin());
      arms.emplace_back(-2, true);
    }
    std::vector<std::int32_t> ref;
    std::vector<std::pair<std::pair<int, bool>, std::vector<std::int32_t>>>
        runs;
    for (const auto& [arm, exact] : arms) {
      LmResult r;
      std::string err;
      LmDraft dr;
      if (arm != -2) {
        dr.drafter = d.get();
        dr.drafts = arm;
        dr.acceptance = exact ? DraftAcceptance::kExact
                              : DraftAcceptance::kRejection;
      }
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = run_lm(*lm, *tok, q, &r, &err, {}, {}, dr);
      if (!ok) { std::printf("[ace-ds bench] failed: %s\n", err.c_str()); }
      ASSERT_TRUE(ok);
      if (!ok) { return; }
      const double s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        t0).count();
      auto rate = [](const LmStageStats& t) {
        return t.decode_seconds > 0 ? t.tokens / t.decode_seconds : 0.0;
      };
      auto let_go = [](const LmResult& x) {
        std::string o;
        for (const auto& [n, t] :
             {std::pair<const char*, const LmStageStats*>{"plan",
                                                          &x.plan_stats},
              {"score", &x.abc_stats}, {"music", &x.music_stats}}) {
          if (t->let_go_at >= 0) {
            o += std::string(" [") + n + " let go at " +
                 std::to_string(t->let_go_at) + "]";
          }
        }
        return o;
      };
      auto round = [](const LmStageStats& t) {
        return t.rounds > 0 ? (double)(t.accepted + t.rounds) / t.rounds
                            : 0.0;
      };
      const std::string an =
          arm == -2 ? std::string("plain")
                    : std::string(arm == -1 ? "measured" : "pinned " + pin) +
                          (exact ? " exact" : " rejection");
      std::printf("[ace-ds bench] %s %s: LM %.1f s; plan %d tok %.1f/s "
                  "(%.2f a round); score %d tok %.1f/s (%.2f); music %d "
                  "tok %.1f/s (%.2f a round, %d/%d kept, %d steps)%s\n",
                  sub.c_str(), an.c_str(),
                  s, r.plan_stats.tokens, rate(r.plan_stats),
                  round(r.plan_stats), r.abc_stats.tokens,
                  rate(r.abc_stats), round(r.abc_stats),
                  r.music_stats.tokens, rate(r.music_stats),
                  round(r.music_stats), r.music_stats.accepted,
                  r.music_stats.drafted, r.music_stats.steps,
                  let_go(r).c_str());
      // The rounds by section, a stage a line (ms a round; a step's ms).
      for (const auto& [n, t] :
           {std::pair<const char*, const LmStageStats*>{"plan",
                                                        &r.plan_stats},
            {"score", &r.abc_stats}, {"music", &r.music_stats}}) {
        const double rr = std::max(t->rounds, 1);
        std::printf("[ace-ds prof] %s %s: %d rounds: draft %.2f verify "
                    "%.2f accept %.2f commit %.2f ms a round; %d steps "
                    "%.2f ms each\n", an.c_str(), n, t->rounds,
                    1e3 * t->draft_seconds / rr,
                    1e3 * t->verify_seconds / rr,
                    1e3 * t->accept_seconds / rr,
                    1e3 * t->commit_seconds / rr, t->steps,
                    1e3 * t->step_seconds / std::max(t->steps, 1));
      }
      {
        double dp[8];
        int dn = 0;
        d->profile(dp, &dn);
        if (dn > 0 && dp[4] + dp[5] + dp[6] + dp[7] > 0) {
          std::printf("[ace-ds prof] %s stack: proj %.2f attn %.2f out "
                      "%.2f mlp %.2f ms a block\n", an.c_str(), dp[4] / dn,
                      dp[5] / dn, dp[6] / dn, dp[7] / dn);
        }
        double vp[3];
        long vn = 0;
        lm->take_verify_profile(vp, &vn);
        if (dn > 0) {
          std::printf("[ace-ds prof] %s drafts (%d): stack %.2f head %.2f "
                      "markov %.2f pick %.2f ms a block\n", an.c_str(), dn,
                      dp[0] / dn, dp[1] / dn, dp[2] / dn, dp[3] / dn);
        }
        if (vn > 0) {
          std::printf("[ace-ds prof] %s verifies (%ld): stack %.2f head "
                      "%.2f rest %.2f ms each\n", an.c_str(), vn,
                      vp[0] / vn, vp[1] / vn, vp[2] / vn);
        }
      }
      runs.emplace_back(std::make_pair(arm, exact), r.music_codes);
    }
    for (const auto& [a, codes] : runs) {
      if (a.first == -2) { ref = codes; }
    }
    // Exact match is the plain song; the rejection rule another draw.
    for (const auto& [a, codes] : runs) {
      if (a.second) { EXPECT_TRUE(codes == ref); }
    }
  }
}

// VPIPE_ACE_MUSIC_VERIFY_BENCH=1: a verify of k rows (k 1..8) against a
// decode step, each pack, the music head, after the music prefix: ms
// (median of rounds) and the ratio to a step. The captures on (a drafted
// sequence's state).
TEST(ace_music_dspark, verify_bench)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  if (env_("VPIPE_ACE_MUSIC_VERIFY_BENCH") != "1") {
    std::printf("[ace-ds] SKIP: VPIPE_ACE_MUSIC_VERIFY_BENCH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  const auto seq = ids_of_(e.seq.as_object().at("music_seq"));
  const int row0 = (int)e.seq.as_object().at("music_row0").as_int();
  const HeadRows head = HeadRows::music();
  for (const std::string& sub : {std::string("lm"),
                                 std::string("lm-mlx-8bit"),
                                 std::string("lm-mlx-4bit")}) {
    auto lm = load_(mc, e.root + "/" + sub);
    if (!lm) { continue; }
    lm->set_captures({1, 6, 23, 26, 29});
    std::vector<std::int32_t> pre(seq.begin(), seq.begin() + row0);
    std::string err;
    std::vector<float> lg;
    auto med = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double step_ms = 0;
    std::vector<double> vms(9, 0);
    for (int pass = 0; pass < 2; ++pass) {   // the first warms
      ASSERT_TRUE(lm->prefill(pre, head, &lg, &err));
      std::vector<double> st;
      for (int i = 0; i < 48; ++i) {
        const auto t0 = now();
        ASSERT_TRUE(lm->step(kMusicFirst + (i * 37) % kMusicCodes, head,
                             &lg, &err));
        st.push_back(ms(t0, now()));
      }
      step_ms = med(st);
      for (int k = 1; k <= 8; ++k) {
        std::vector<double> t;
        for (int i = 0; i < 12; ++i) {
          std::vector<std::int32_t> ids;
          for (int j = 0; j < k; ++j) {
            ids.push_back(kMusicFirst + (i * 13 + j * 7) % kMusicCodes);
          }
          const auto t0 = now();
          ASSERT_TRUE(lm->verify(ids, head, &lg, &err));
          t.push_back(ms(t0, now()));
          ASSERT_TRUE(lm->commit_verify(1, &err));
        }
        vms[(std::size_t)k] = med(t);
      }
    }
    std::printf("[ace-ds vbench] %s: step %.2f ms (%.1f tok/s); verify "
                "rows 1..8:", sub.c_str(), step_ms, 1e3 / step_ms);
    for (int k = 1; k <= 8; ++k) { std::printf(" %.2f", vms[(size_t)k]); }
    std::printf(" ms; / step:");
    for (int k = 1; k <= 8; ++k) {
      std::printf(" %.2f", vms[(size_t)k] / step_ms);
    }
    std::printf("; matrix rows %llu\n",
                (unsigned long long)lm->matrix_rows());
  }
}
