// ACE-Music V1 Flash's looped language model (generative-models/ace-music/
// metal-ace-music-lm.*) and its writing protocol (ace-music-lm-protocol.*)
// against a plain-torch restatement of the reference
// (tools/dump_ace_music_lm_golden.py): fp32 on the CPU is the truth, the
// reference's own bf16 run the bar.
//
// Env:
//   VPIPE_ACE_MUSIC_TEST_MODEL_PATH  the ACE-Music-V1-Flash repository
//                                    root (lm/, lm-mlx-4bit/, lm-mlx-8bit/).
//   VPIPE_ACE_MUSIC_GOLDEN           the golden directory (its lm/).
//   VPIPE_ACE_MUSIC_BENCH=1          time prefill and the three stages.
//   VPIPE_ACE_MUSIC_LM_SEAMS=1       the mutation arms (each must fail).
// prompts_are_the_reference needs only the golden and the tokenizer.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "generative-models/ace-music/ace-music-lm-protocol.h"
#include "generative-models/ace-music/metal-ace-music-lm.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

// <gold>/<run>/<what>.f32 with its shape from meta.json.
std::vector<float>
golden_(const fs::path& gold, const std::string& run,
        const std::string& what, std::vector<int>* shape = nullptr)
{
  std::vector<float> out;
  const FlexData meta = read_json_(gold / "meta.json");
  if (!meta.is_object() || !meta.as_object().contains(run)) { return out; }
  const FlexData r = meta.as_object().at(run);
  if (!r.as_object().contains(what)) { return out; }
  std::size_t n = 1;
  if (shape != nullptr) { shape->clear(); }
  const FlexData dims = r.as_object().at(what);
  for (const FlexData& d : dims.as_array()) {
    n *= (std::size_t)d.as_int();
    if (shape != nullptr) { shape->push_back((int)d.as_int()); }
  }
  std::ifstream in(gold / run / (what + ".f32"), std::ios::binary);
  if (!in) { return out; }
  out.resize(n);
  in.read(reinterpret_cast<char*>(out.data()),
          (std::streamsize)(n * sizeof(float)));
  return out;
}

double
rel_l2_(const float* a, const float* b, std::size_t n)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& b)
{
  if (a.size() != b.size()) { return 1e9; }
  return rel_l2_(a.data(), b.data(), a.size());
}

// Row-major [rows, w]: argmax and the margin to the runner-up.
void
top2_(const float* r, int w, int* arg, float* margin)
{
  int a = 0;
  float b1 = -1e30f, b2 = -1e30f;
  for (int i = 0; i < w; ++i) {
    if (r[i] > b1) {
      b2 = b1;
      b1 = r[i];
      a = i;
    } else if (r[i] > b2) {
      b2 = r[i];
    }
  }
  *arg = a;
  *margin = b1 - b2;
}

// Decisive picks: rows whose fp32 margin is over `m`; how many `got`
// agrees on.
struct Picks {
  int decisive = 0, kept = 0, ref_kept = 0;
};

Picks
picks_(const std::vector<float>& truth, const std::vector<float>& ref,
       const std::vector<float>& got, int w, float m)
{
  Picks p;
  const int rows = (int)(truth.size() / (std::size_t)w);
  for (int r = 0; r < rows; ++r) {
    int a, b, c;
    float mt, mx;
    top2_(truth.data() + (std::size_t)r * w, w, &a, &mt);
    if (mt < m) { continue; }
    ++p.decisive;
    top2_(got.data() + (std::size_t)r * w, w, &b, &mx);
    if (b == a) { ++p.kept; }
    if (!ref.empty()) {
      top2_(ref.data() + (std::size_t)r * w, w, &c, &mx);
      if (c == a) { ++p.ref_kept; }
    }
  }
  return p;
}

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

struct Env {
  std::string root;
  fs::path gold;
  FlexData seq;
  bool ok = false;
};

Env
env_setup_(bool need_seq = true)
{
  Env e;
  e.root = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string g = env_("VPIPE_ACE_MUSIC_GOLDEN");
  if (g.empty() || e.root.empty()) {
    std::printf("[ace-lm] SKIP: VPIPE_ACE_MUSIC_GOLDEN / "
                "_TEST_MODEL_PATH unset\n");
    return e;
  }
  e.gold = fs::path(g) / "lm";
  e.seq = read_json_(e.gold / "seq.json");
  if (need_seq && !e.seq.is_object()) {
    std::printf("[ace-lm] SKIP: no %s\n",
                (e.gold / "seq.json").string().c_str());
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
  if (!m) { std::printf("[ace-lm] load %s: %s\n", dir.c_str(), err.c_str()); }
  return m;
}

std::unique_ptr<Tokenizer>
tokenizer_(const std::string& root)
{
  return Tokenizer::from_huggingface_json(root + "/lm/tokenizer.json",
                                          nullptr);
}

// The music rows of the teacher-forced sequence through the model.
struct MusicRun {
  std::vector<float> logits;  // [rows, 32770]
  std::vector<std::vector<float>> caps;
  bool ok = false;
};

const std::vector<int> kCapture = {1, 6, 7, 15, 23, 26, 29};

MusicRun
music_rows_(MetalAceMusicLm& lm, const Env& e, bool captures)
{
  MusicRun r;
  const auto seq = ids_of_(e.seq.as_object().at("music_seq"));
  const int row0 = (int)e.seq.as_object().at("music_row0").as_int();
  lm.set_captures(captures ? kCapture : std::vector<int>{});
  std::string err;
  if (!lm.prefill_rows(seq, row0, HeadRows::music(), &r.logits, &err)) {
    std::printf("[ace-lm] music rows: %s\n", err.c_str());
    return r;
  }
  for (std::size_t i = 0; captures && i < kCapture.size(); ++i) {
    const auto& c = lm.captured(i);
    r.caps.emplace_back(c.begin() + (std::ptrdiff_t)row0 * kLmHidden,
                        c.end());
  }
  r.ok = true;
  return r;
}

// Ours and the reference's bf16 against fp32, and the decisive picks.
struct Score {
  double ours = 0, ref = 0;
  Picks p;
};

Score
score_(const std::vector<float>& truth, const std::vector<float>& ref,
       const std::vector<float>& got, int w, float margin)
{
  Score s;
  s.ours = rel_l2_(got, truth);
  s.ref = rel_l2_(ref, truth);
  s.p = picks_(truth, ref, got, w, margin);
  return s;
}

constexpr int kMusicW = kMusicCodes + 2;
constexpr int kPlanW = kMusicFirst;
// bf16 logits: a pick fp32 makes by more than this is decisive.
constexpr float kMargin = 1.0f;
// Ours within this many times the reference's own bf16 distance.
constexpr double kBar = 1.25;

}  // namespace

// ---- the prompt and the protocol's string rules, no GPU ---------------

TEST(ace_music_lm, prompts_are_the_reference)
{
  const Env e = env_setup_(false);
  if (!e.ok) { return; }
  const FlexData doc = read_json_(e.gold / "prompts.json");
  ASSERT_TRUE(doc.is_object());
  auto tok = tokenizer_(e.root);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) { return; }
  int texts = 0, idsok = 0, n = 0;
  const FlexData reqs = doc.as_object().at("requests");
  for (const FlexData& q : reqs.as_array()) {
    const auto o = q.as_object();
    LmRequest r;
    r.caption = std::string(o.at("caption").as_string());
    r.lyrics = std::string(o.at("lyrics").as_string());
    std::string err;
    const std::string s = chat_prompt(r, o.at("abc").as_bool(), &err);
    ++n;
    if (s == o.at("text").as_string()) { ++texts; }
    else {
      std::printf("[ace-lm] %s: prompt text differs\n",
                  std::string(o.at("name").as_string()).c_str());
    }
    if (encode_text(*tok, s) == ids_of_(o.at("ids"))) { ++idsok; }
  }
  std::printf("[ace-lm] prompts: %d / %d texts, %d / %d ids\n", texts, n,
              idsok, n);
  EXPECT_TRUE(n >= 5 && texts == n && idsok == n);
  const FlexData bpd = doc.as_object().at("bpm_prefix");
  const auto bp = bpd.as_object();
  EXPECT_TRUE(encode_text(*tok, std::string(bp.at("text").as_string())) ==
              ids_of_(bp.at("ids")));
  EXPECT_TRUE(encode_text(*tok, "</think>") ==
              ids_of_(doc.as_object().at("think_end")));

  const FlexData pcd = doc.as_object().at("protocol");
  const auto pc = pcd.as_object();
  int bad = 0, cases = 0;
  const FlexData l_given = pc.at("given");
  for (const FlexData& c : l_given.as_array()) {
    const auto o = c.as_object();
    std::vector<std::pair<std::string, std::string>> given;
    const FlexData gd = o.at("given");
    for (const auto& [k, v] : gd.as_object()) {
      given.emplace_back(std::string(k), std::string(v.as_string()));
    }
    // given_plan_prefix walks PLAN_FIELDS, not the map's order.
    const auto got =
        given_plan_prefix(std::string(o.at("plan").as_string()), given);
    const FlexData want = o.at("out");
    const bool same = want.is_null()
                          ? !got.has_value()
                          : got.has_value() && *got == want.as_string();
    bad += same ? 0 : 1;
    ++cases;
  }
  const FlexData l_abc = pc.at("abc");
  for (const FlexData& c : l_abc.as_array()) {
    const auto o = c.as_object();
    bad += completed_abc_prefix(std::string(o.at("text").as_string())) ==
                   o.at("out").as_string()
               ? 0
               : 1;
    ++cases;
  }
  const FlexData l_duration = pc.at("duration");
  for (const FlexData& c : l_duration.as_array()) {
    const auto o = c.as_object();
    const std::string got =
        replace_plan_field(std::string(o.at("plan").as_string()),
                           "duration", py_g15(o.at("seconds").as_real()));
    if (got != o.at("out").as_string()) {
      std::printf("[ace-lm] duration %g: '%s'\n",
                  o.at("seconds").as_real(), got.c_str());
      ++bad;
    }
    ++cases;
  }
  const FlexData l_instrumental = pc.at("instrumental");
  for (const FlexData& c : l_instrumental.as_array()) {
    const auto o = c.as_object();
    bad += is_instrumental_lyric(std::string(o.at("lyrics").as_string())) ==
                   o.at("out").as_bool()
               ? 0
               : 1;
    ++cases;
  }
  std::printf("[ace-lm] protocol string cases: %d, %d differ\n", cases,
              bad);
  EXPECT_TRUE(cases >= 20 && bad == 0);
}

// ---- the looped forward against the reference -------------------------

TEST(ace_music_lm, teacher_forced_logits_match_reference)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto lm = load_(mc, e.root + "/lm");
  ASSERT_TRUE(lm != nullptr);
  if (!lm) { return; }
  // Engagement: the loop is what runs.
  EXPECT_TRUE(lm->depth() == 2 && lm->n_visits() == 32 && lm->bits() == 0);
  std::printf("[ace-lm] engaged: matmul2d %d, prefill attention at 512 "
              "'%s' / 2048 '%s'\n",
              lm->backbone().uses_matrix_cores() ? 1 : 0,
              lm->backbone().prefill_attention_kernel(512),
              lm->backbone().prefill_attention_kernel(2048));

  // Music rows (every one), with the visits' residuals.
  const MusicRun r = music_rows_(*lm, e, true);
  ASSERT_TRUE(r.ok);
  if (!r.ok) { return; }
  const auto t = golden_(e.gold, "fp32", "music_logits");
  const auto b = golden_(e.gold, "bf16", "music_logits");
  ASSERT_TRUE(!t.empty() && t.size() == r.logits.size());
  if (t.size() != r.logits.size()) { return; }
  const Score sm = score_(t, b, r.logits, kMusicW, kMargin);
  std::printf("[ace-lm] music %zu rows: %.4f from fp32 (ref bf16 %.4f, "
              "%.2fx), decisive %d kept %d (ref %d)\n",
              t.size() / kMusicW, sm.ours, sm.ref, sm.ours / sm.ref,
              sm.p.decisive, sm.p.kept, sm.p.ref_kept);
  EXPECT_TRUE(sm.ours <= kBar * sm.ref);
  EXPECT_TRUE(sm.p.decisive > 0 && sm.p.kept == sm.p.decisive);
  for (std::size_t i = 0; i < kCapture.size(); ++i) {
    const std::string w = "visit" + std::to_string(kCapture[i]);
    const auto vt = golden_(e.gold, "fp32", w);
    const auto vb = golden_(e.gold, "bf16", w);
    const double o = rel_l2_(r.caps[i], vt), f = rel_l2_(vb, vt);
    std::printf("[ace-lm]   visit %2d residual: %.4f (ref bf16 %.4f)\n",
                kCapture[i], o, f);
    EXPECT_TRUE(o <= kBar * f + 1e-3);
  }

  // The plan: every row from the plan's first, the last 16 compared
  // whole, every one's pick against fp32's top-2.
  const auto seq = ids_of_(e.seq.as_object().at("plan_seq"));
  const int p0 = (int)e.seq.as_object().at("plan_row0").as_int();
  std::vector<float> lg;
  std::string err;
  lm->set_captures({});
  ASSERT_TRUE(lm->prefill_rows(seq, p0, HeadRows::plan(), &lg, &err));
  const int rows = (int)seq.size() - p0;
  const auto pt = golden_(e.gold, "fp32", "plan_logits");
  const auto pb = golden_(e.gold, "bf16", "plan_logits");
  const std::size_t last = (std::size_t)16 * kPlanW;
  ASSERT_TRUE(pt.size() == last && lg.size() >= last);
  if (pt.size() != last || lg.size() < last) { return; }
  const std::vector<float> tail(lg.end() - (std::ptrdiff_t)last, lg.end());
  const Score sp = score_(pt, pb, tail, kPlanW, kMargin);
  std::printf("[ace-lm] plan last 16 rows: %.4f (ref bf16 %.4f, %.2fx)\n",
              sp.ours, sp.ref, sp.ours / sp.ref);
  EXPECT_TRUE(sp.ours <= kBar * sp.ref);
  std::vector<int> sh;
  const auto top = golden_(e.gold, "fp32", "plan_top", &sh);
  const auto topb = golden_(e.gold, "bf16", "plan_top");
  ASSERT_TRUE(sh.size() == 2 && sh[0] == rows && sh[1] == 4);
  int dec = 0, kept = 0, refk = 0;
  for (int i = 0; i < rows && sh.size() == 2 && sh[0] == rows; ++i) {
    const float* q = top.data() + (std::size_t)i * 4;
    if (q[0] - q[1] < kMargin) { continue; }
    ++dec;
    int a;
    float m;
    top2_(lg.data() + (std::size_t)i * kPlanW, kPlanW, &a, &m);
    kept += a == (int)q[2];
    refk += (int)topb[(std::size_t)i * 4 + 2] == (int)q[2];
  }
  std::printf("[ace-lm] plan picks: %d rows, %d decisive, %d kept (ref "
              "bf16 %d)\n", rows, dec, kept, refk);
  EXPECT_TRUE(dec > rows / 2 && kept == dec);
}

TEST(ace_music_lm, a_decode_step_is_the_prefill_row)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto lm = load_(mc, e.root + "/lm");
  ASSERT_TRUE(lm != nullptr);
  if (!lm) { return; }
  const MusicRun all = music_rows_(*lm, e, false);
  ASSERT_TRUE(all.ok);
  const auto seq = ids_of_(e.seq.as_object().at("music_seq"));
  const int row0 = (int)e.seq.as_object().at("music_row0").as_int();
  std::vector<std::int32_t> pre(seq.begin(), seq.begin() + row0 + 1);
  std::vector<float> steps, one;
  std::string err;
  ASSERT_TRUE(lm->prefill(pre, HeadRows::music(), &one, &err));
  steps = one;
  for (std::size_t i = (std::size_t)row0 + 1; i < seq.size(); ++i) {
    ASSERT_TRUE(lm->step(seq[i], HeadRows::music(), &one, &err));
    steps.insert(steps.end(), one.begin(), one.end());
  }
  ASSERT_TRUE(steps.size() == all.logits.size());
  const auto t = golden_(e.gold, "fp32", "music_logits");
  const auto b = golden_(e.gold, "bf16", "music_logits");
  const double d = rel_l2_(steps, all.logits);
  const Score s = score_(t, b, steps, kMusicW, kMargin);
  std::printf("[ace-lm] decode steps vs prefill rows %.4f; from fp32 %.4f "
              "(ref bf16 %.4f), decisive %d kept %d\n", d, s.ours, s.ref,
              s.p.decisive, s.p.kept);
  // Not bit-identical: a step runs the GEMVs, a prefill row the tiled
  // GEMMs (bf16 sums in other orders); the bar is the reference's own.
  EXPECT_TRUE(d <= kBar * s.ref);
  EXPECT_TRUE(s.ours <= kBar * s.ref && s.p.kept == s.p.decisive);
}

TEST(ace_music_lm, depths_one_and_three_hold_their_bars)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  for (int depth : {1, 3}) {
    const std::string tr = "d" + std::to_string(depth) + "_fp32";
    const std::string br = "d" + std::to_string(depth) + "_bf16";
    const auto t = golden_(e.gold, tr, "music_logits");
    const auto b = golden_(e.gold, br, "music_logits");
    if (t.empty() || b.empty()) {
      std::printf("[ace-lm] SKIP depth %d: no golden\n", depth);
      continue;
    }
    MetalAceMusicLm::Config c;
    c.depth = depth;
    auto lm = load_(mc, e.root + "/lm", c);
    ASSERT_TRUE(lm != nullptr && lm->n_visits() == 16 + 8 * depth);
    if (!lm) { continue; }
    const MusicRun r = music_rows_(*lm, e, false);
    ASSERT_TRUE(r.ok);
    const Score s = score_(t, b, r.logits, kMusicW, kMargin);
    std::printf("[ace-lm] depth %d: %.4f (ref bf16 %.4f, %.2fx), decisive "
                "%d kept %d\n", depth, s.ours, s.ref, s.ours / s.ref,
                s.p.decisive, s.p.kept);
    EXPECT_TRUE(s.ours <= kBar * s.ref && s.p.kept == s.p.decisive);
  }
}

TEST(ace_music_lm, mlx_packs_load_within_their_bar)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  for (int bits : {4, 8}) {
    const std::string dir =
        e.root + "/lm-mlx-" + std::to_string(bits) + "bit";
    const std::string run = "pack" + std::to_string(bits);
    const auto t = golden_(e.gold, run + "_fp32", "music_logits");
    const auto b = golden_(e.gold, run + "_bf16", "music_logits");
    if (t.empty() || b.empty()) {
      std::printf("[ace-lm] SKIP %d-bit: no golden\n", bits);
      continue;
    }
    auto lm = load_(mc, dir);
    ASSERT_TRUE(lm != nullptr && lm->bits() == bits);
    if (!lm) { continue; }
    const MusicRun r = music_rows_(*lm, e, false);
    ASSERT_TRUE(r.ok);
    const Score s = score_(t, b, r.logits, kMusicW, kMargin);
    const auto full = golden_(e.gold, "fp32", "music_logits");
    std::printf("[ace-lm] %d-bit pack: %.4f from its fp32 (ref bf16 %.4f, "
                "%.2fx), decisive %d kept %d; the pack's fp32 %.4f from "
                "the release's\n", bits, s.ours, s.ref, s.ours / s.ref,
                s.p.decisive, s.p.kept, rel_l2_(t, full));
    EXPECT_TRUE(s.ours <= kBar * s.ref && s.p.kept == s.p.decisive);
    EXPECT_TRUE(lm->resident_bytes() ==
                MetalAceMusicLm::held_bytes(dir, nullptr));
  }
}

TEST(ace_music_lm, the_mlx_table_moves_the_logits)
{
  // A report, not a check of this code: how far the MLX runtime's table
  // (mx.random.normal, key 42) would put the logits from PyTorch's.
  const Env e = env_setup_();
  if (!e.ok) { return; }
  const auto t = golden_(e.gold, "fp32", "music_logits");
  const auto m = golden_(e.gold, "mlxtable_fp32", "music_logits");
  const auto b = golden_(e.gold, "bf16", "music_logits");
  if (m.empty()) {
    std::printf("[ace-lm] SKIP: no mlxtable golden\n");
    return;
  }
  const Score s = score_(t, b, m, kMusicW, kMargin);
  std::printf("[ace-lm] MLX table: %.4f from the PyTorch table's fp32 "
              "(ref bf16 %.4f, %.2fx), decisive %d kept %d\n", s.ours,
              s.ref, s.ours / s.ref, s.p.decisive, s.p.kept);
  EXPECT_TRUE(s.ours > 0.0);
}

TEST(ace_music_lm, seams_fail_the_golden)
{
  // Each mutation must miss the bar the real forward clears.
  const Env e = env_setup_();
  if (!e.ok) { return; }
  if (env_("VPIPE_ACE_MUSIC_LM_SEAMS") != "1") {
    std::printf("[ace-lm] SKIP: VPIPE_ACE_MUSIC_LM_SEAMS unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  struct Arm {
    const char* name;
    const char* run;  // the golden: <run>_fp32 / <run>_bf16
    bool must_fail;
    MetalAceMusicLm::Config c;
  };
  // The release's table is ~0.4% of the boundary's output (|table x
  // decay| 0.24 against |write| 56), under bf16's own error, so a row
  // read late is invisible at the logits there; the `gain64` golden
  // scales the table 64x (exact) to make it visible, and its unshifted
  // arm is the control that the scaled golden itself is met.
  std::vector<Arm> arms(4);
  arms[0] = {"no projection", "", true, {}};
  arms[0].c.test_no_projection = true;
  arms[1] = {"table 64x (control)", "gain64_", false, {}};
  arms[1].c.test_table_gain = 64.0f;
  arms[2] = {"table 64x, a row late", "gain64_", true, {}};
  arms[2].c.test_table_gain = 64.0f;
  arms[2].c.test_table_shift = true;
  arms[3] = {"core once at depth 2", "", true, {}};
  arms[3].c.depth = 1;
  for (const Arm& a : arms) {
    const std::string r32 = std::string(a.run) + "fp32";
    const std::string r16 = std::string(a.run) + "bf16";
    const auto t = golden_(e.gold, r32, "music_logits");
    const auto b = golden_(e.gold, r16, "music_logits");
    ASSERT_TRUE(!t.empty() && !b.empty());
    if (t.empty() || b.empty()) { continue; }
    auto lm = load_(mc, e.root + "/lm", a.c);
    ASSERT_TRUE(lm != nullptr);
    if (!lm) { continue; }
    const MusicRun r = music_rows_(*lm, e, false);
    ASSERT_TRUE(r.ok);
    const Score s = score_(t, b, r.logits, kMusicW, kMargin);
    const bool fails = s.ours > kBar * s.ref || s.p.kept != s.p.decisive;
    std::printf("[ace-lm] seam '%s': %.4f (%.2fx the ref bf16), kept %d / "
                "%d -> %s\n", a.name, s.ours, s.ours / s.ref, s.p.kept,
                s.p.decisive, fails ? "fails" : "passes");
    EXPECT_TRUE(fails == a.must_fail);
  }
}

// ---- memory -------------------------------------------------------------

TEST(ace_music_lm, holds_and_grows_what_it_books)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  const std::string dir = e.root + "/lm";
  const std::size_t booked = MetalAceMusicLm::held_bytes(dir, nullptr);
  const std::size_t before = mc->memory_budget().allocated;
  auto lm = load_(mc, dir);
  ASSERT_TRUE(lm != nullptr);
  if (!lm) { return; }
  const std::size_t loaded = mc->memory_budget().allocated - before;
  std::printf("[ace-lm] held %.1f MB, booked %.1f MB, the load grew the "
              "device %.1f MB\n", lm->resident_bytes() / 1e6, booked / 1e6,
              loaded / 1e6);
  EXPECT_TRUE(lm->resident_bytes() == booked);

  // A run: the music sequence's prefill and 64 more steps.
  const auto seq = ids_of_(e.seq.as_object().at("music_seq"));
  const int n = (int)seq.size() + 64;
  const std::size_t run = MetalAceMusicLm::run_bytes(dir, nullptr, n);
  std::string err;
  DevicePeak peak(mc);
  std::vector<float> lg;
  ASSERT_TRUE(lm->prefill(seq, HeadRows::music(), &lg, &err));
  for (int i = 0; i < 64; ++i) {
    ASSERT_TRUE(lm->step(kMusicFirst + i, HeadRows::music(), &lg, &err));
  }
  const std::size_t grown = peak.stop();
  std::printf("[ace-lm] a %d-token run grew %.1f MB, booked %.1f MB\n", n,
              grown / 1e6, run / 1e6);
  EXPECT_TRUE(grown <= run);
}

// ---- the protocol on the model -----------------------------------------

TEST(ace_music_lm, greedy_stages_write_a_song)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto lm = load_(mc, e.root + "/lm");
  auto tok = tokenizer_(e.root);
  ASSERT_TRUE(lm != nullptr && tok != nullptr);
  if (!lm || !tok) { return; }
  LmRequest q;
  q.caption = "Upbeat synth-pop with bright female vocals, 120 BPM.";
  q.lyrics = "[Verse]\nCity lights are calling me\n[Chorus]\nWe run tonight";
  q.duration = 8;
  q.seed = 7;
  q.abc = true;
  for (LmSampling* s : {&q.sampling.plan, &q.sampling.abc,
                        &q.sampling.music}) {
    s->top_k = 1;
  }
  LmResult r;
  std::string err;
  const bool ok = run_lm(*lm, *tok, q, &r, &err);
  std::printf("[ace-lm] greedy: %s\n  plan (%d attempts, %d forced): %s\n"
              "  score %zu chars (cut %d, dropped %d), %zu codes, bpm %s "
              "key %s ts %s dur %.2f lang %s\n", ok ? "ok" : err.c_str(),
              r.plan_attempts, r.plan_forced, r.plan.c_str(),
              r.score.size(), (int)r.score_cut, (int)r.score_dropped,
              r.music_codes.size(), r.metas.bpm.c_str(),
              r.metas.keyscale.c_str(), r.metas.timesignature.c_str(),
              r.metas.duration_seconds, r.language.c_str());
  ASSERT_TRUE(ok);
  EXPECT_TRUE(r.plan.rfind("<think>", 0) == 0 &&
              r.plan.size() > 16 &&
              r.plan.compare(r.plan.size() - 8, 8, "</think>") == 0);
  EXPECT_TRUE(r.metas.duration_seconds == 8.0);
  EXPECT_TRUE(!r.music_codes.empty() && r.music_codes.size() <= 200);
  for (const std::int32_t c : r.music_codes) {
    EXPECT_TRUE(c >= 0 && c < kMusicCodes);
    if (c < 0 || c >= kMusicCodes) { break; }
  }
  EXPECT_TRUE(r.score_dropped || !r.score.empty());

  // A sampled run is the same run again for its seed; another seed is
  // another song.
  LmRequest s = q;
  s.abc = false;
  s.sampling = LmSamplingSet{};
  LmResult a, b, c;
  ASSERT_TRUE(run_lm(*lm, *tok, s, &a, &err));
  ASSERT_TRUE(run_lm(*lm, *tok, s, &b, &err));
  s.seed = 8;
  ASSERT_TRUE(run_lm(*lm, *tok, s, &c, &err));
  std::printf("[ace-lm] sampled: %zu / %zu / %zu codes; same seed %s, "
              "another seed %s\n", a.music_codes.size(),
              b.music_codes.size(), c.music_codes.size(),
              a.plan == b.plan && a.music_codes == b.music_codes
                  ? "identical"
                  : "DIFFERS",
              a.music_codes != c.music_codes ? "differs" : "SAME");
  EXPECT_TRUE(a.plan == b.plan && a.music_codes == b.music_codes);
  EXPECT_TRUE(a.music_codes != c.music_codes);
}

// ---- speed ------------------------------------------------------------

TEST(ace_music_lm, bench)
{
  const Env e = env_setup_();
  if (!e.ok) { return; }
  if (env_("VPIPE_ACE_MUSIC_BENCH") != "1") {
    std::printf("[ace-lm] SKIP: VPIPE_ACE_MUSIC_BENCH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  auto tok = tokenizer_(e.root);
  ASSERT_TRUE(tok != nullptr);
  for (const char* sub : {"lm", "lm-mlx-8bit", "lm-mlx-4bit"}) {
    auto lm = load_(mc, e.root + "/" + sub);
    if (!lm) { continue; }
    std::string err;
    // Prefill: the music prefix (the longest real prompt here), warm.
    const auto seq = ids_of_(e.seq.as_object().at("music_seq"));
    std::vector<float> lg;
    double pre = 1e9;
    for (int i = 0; i < 3; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      lm->prefill(seq, HeadRows::music(), &lg, &err);
      pre = std::min(pre, std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - t0)
                              .count());
    }
    // A 2048-token prefill (the music prefix repeated: timing only).
    std::vector<std::int32_t> longp;
    while (longp.size() < 2048) {
      longp.insert(longp.end(), seq.begin(), seq.end());
    }
    longp.resize(2048);
    double pre2k = 1e9;
    for (int i = 0; i < 2; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      lm->prefill(longp, HeadRows::music(), &lg, &err);
      pre2k = std::min(pre2k, std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count());
    }
    const MetalQwenModel& qm = lm->backbone();
    std::printf("[ace-lm] %s: prefill 2048 tokens %.0f tok/s (matmul2d "
                "%d, attention at 2048 '%s', int8 GEMMs %llu)\n", sub,
                2048 / pre2k, qm.uses_matrix_cores() ? 1 : 0,
                qm.prefill_attention_kernel(2048),
                (unsigned long long)qm.i8_gemm_count());
    // Each stage's head at a decode step.
    auto steps = [&](const HeadRows& h, int n) {
      lm->prefill(seq, h, &lg, &err);
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < n; ++i) {
        lm->step(kMusicFirst + (i % 64), h, &lg, &err);
      }
      return n / std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    };
    const double plan = steps(HeadRows::plan(), 64);
    const double score = steps(HeadRows::score(), 64);
    const double music = steps(HeadRows::music(), 256);
    std::printf("[ace-lm] %s: prefill %zu tokens %.0f tok/s; decode plan "
                "%.1f, score %.1f, music %.1f tok/s; a 3-minute song's "
                "4500 codes ~%.0f s\n", sub, seq.size(),
                seq.size() / pre, plan, score, music, 4500.0 / music);
    // A whole request, timed by stage.
    LmRequest q;
    q.caption = "Upbeat synth-pop with bright female vocals, 120 BPM.";
    // A whole song's lyrics, so the model writes to the 3 minutes.
    q.lyrics =
        "[Intro]\n\n[Verse 1]\nCity lights are calling me\n"
        "Neon rivers through the street\nEvery window burning bright\n"
        "We were made for one more night\n\n[Pre-Chorus]\n"
        "Hold my hand and don't let go\nFeel the bass line down below\n\n"
        "[Chorus]\nWe run tonight, we run tonight\n"
        "Chasing every flashing light\nWe run tonight, we run tonight\n"
        "Nothing's gonna stop us now\n\n[Verse 2]\n"
        "Taxi horns and midnight trains\nDancing in the summer rain\n"
        "Every heartbeat on the floor\nTell me you want something more\n"
        "\n[Pre-Chorus]\nHold my hand and don't let go\n"
        "Feel the bass line down below\n\n[Chorus]\n"
        "We run tonight, we run tonight\nChasing every flashing light\n"
        "We run tonight, we run tonight\nNothing's gonna stop us now\n\n"
        "[Bridge]\nWhen the morning comes around\n"
        "We'll be lost but never found\nOne more song and one more round\n"
        "\n[Final Chorus]\nWe run tonight, we run tonight\n"
        "Chasing every flashing light\nWe run tonight, we run tonight\n"
        "Nothing's gonna stop us now\n\n[Outro]\nWe run tonight";
    q.duration = 180;
    q.seed = 3;
    q.abc = env_("VPIPE_ACE_MUSIC_BENCH_ABC") == "1";
    if (env_("VPIPE_ACE_MUSIC_BENCH_SONG") != "1") { continue; }
    LmResult r;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run_lm(*lm, *tok, q, &r, &err);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
    auto rate = [](const LmStageStats& st) {
      return st.decode_seconds > 0 ? st.tokens / st.decode_seconds : 0.0;
    };
    std::printf("[ace-lm] %s 3-minute song: %s in %.1f s; plan %d tok %.1f "
                "tok/s, score %d tok %.1f tok/s, music %d codes %.1f tok/s\n",
                sub, ok ? "ok" : err.c_str(), s, r.plan_stats.tokens,
                rate(r.plan_stats), r.abc_stats.tokens, rate(r.abc_stats),
                r.music_stats.tokens, rate(r.music_stats));
  }
}
