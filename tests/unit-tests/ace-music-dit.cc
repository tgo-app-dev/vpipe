// ACE-Music V1 Flash's DiT (generative-models/ace-music/metal-ace-music-
// dit.*) against a plain-torch restatement of the reference
// (tools/dump_ace_music_dit_golden.py): fp32 on the CPU is the truth, the
// reference's own bf16 run the bar.
//
// Env:
//   VPIPE_ACE_MUSIC_TEST_MODEL_PATH  the ACE-Music-V1-Flash repository
//                                    root (dit/ inside it).
//   VPIPE_ACE_MUSIC_GOLDEN           the golden directory (its dit/:
//                                    noise, timeline, towers, forward,
//                                    window, whole).
//   VPIPE_ACE_MUSIC_BF16=1           the bf16 arm (default f16).
//   VPIPE_ACE_MUSIC_BENCH=1          time a 768-row window and a 3-minute
//                                    song's timeline.
// timeline_is_the_reference_rule needs only the golden.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "generative-models/ace-music/metal-ace-music-dit.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"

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

template <typename T>
std::vector<T>
golden_(const fs::path& dir, const std::string& name,
        std::vector<int>* shape = nullptr)
{
  std::vector<T> out;
  const FlexData meta = read_json_(dir / "meta.json");
  if (!meta.is_object() || !meta.as_object().contains(name)) { return out; }
  const FlexData m = meta.as_object().at(name);
  std::size_t n = 1;
  if (shape != nullptr) { shape->clear(); }
  const FlexData sh = m.as_object().at("shape");
  for (const FlexData& d : sh.as_array()) {
    n *= (std::size_t)d.as_int();
    if (shape != nullptr) { shape->push_back((int)d.as_int()); }
  }
  std::ifstream in(dir / (name + ".bin"), std::ios::binary);
  if (!in) { return out; }
  out.resize(n);
  in.read(reinterpret_cast<char*>(out.data()),
          (std::streamsize)(n * sizeof(T)));
  return out;
}

double
meta_real_(const fs::path& dir, const std::string& key)
{
  const FlexData meta = read_json_(dir / "meta.json");
  if (!meta.is_object() || !meta.as_object().contains(key)) { return 0.0; }
  return meta.as_object().at(key).as_real(0.0);
}

std::string
meta_str_(const fs::path& dir, const std::string& key)
{
  const FlexData meta = read_json_(dir / "meta.json");
  if (!meta.is_object() || !meta.as_object().contains(key)) { return ""; }
  return std::string(meta.as_object().at(key).as_string());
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
  std::string root, dir;
  fs::path gold;
  MetalCompute* mc = nullptr;
  MetalAceMusicDit::Config cfg;
  bool ok = false;
};

Env
env_setup_(MetalCompute* mc, bool need_model = true)
{
  Env e;
  e.root = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string g = env_("VPIPE_ACE_MUSIC_GOLDEN");
  if (g.empty() || (need_model && e.root.empty())) {
    std::printf("[ace-dit] SKIP: VPIPE_ACE_MUSIC_GOLDEN%s unset\n",
                need_model ? " / _TEST_MODEL_PATH" : "");
    return e;
  }
  e.gold = fs::path(g) / "dit";
  if (!need_model) {
    e.ok = true;
    return e;
  }
  e.mc = mc;
  if (e.mc == nullptr) {
    std::printf("[ace-dit] SKIP: no GPU\n");
    return e;
  }
  e.dir = MetalAceMusicDit::dit_dir(e.root);
  std::string err;
  if (e.dir.empty() ||
      !MetalAceMusicDit::config_from_dir(e.dir, &e.cfg, &err)) {
    std::printf("[ace-dit] config: %s\n", err.c_str());
    return e;
  }
  if (env_("VPIPE_ACE_MUSIC_BF16") == "1") {
    e.cfg.bf16 = e.cfg.tower_bf16[0] = e.cfg.tower_bf16[1] = true;
  }
  e.ok = true;
  return e;
}

std::unique_ptr<MetalAceMusicDit>
load_(const Env& e, const MetalAceMusicDit::Config& cfg, unsigned parts)
{
  std::string err;
  auto m = MetalAceMusicDit::load(open_weight_set(e.dir, nullptr), e.mc,
                                  cfg, parts, &err);
  if (!m) { std::printf("[ace-dit] load: %s\n", err.c_str()); }
  return m;
}

const char*
arm_(bool bf16)
{
  return bf16 ? "bf16" : "f16";
}

const char*
arm_(const MetalAceMusicDit::Config& c)
{
  return arm_(c.bf16);
}

}  // namespace

// ---- the windows, no model ---------------------------------------------

TEST(ace_music_dit, timeline_is_the_reference_rule)
{
  const Env e = env_setup_(nullptr, false);
  if (!e.ok) { return; }
  const FlexData meta = read_json_(e.gold / "timeline" / "meta.json");
  ASSERT_TRUE(meta.is_object());
  const FlexData script = meta.as_object().at("script");
  int cases = 0, windows = 0, bad = 0;
  for (const FlexData& c : script.as_array()) {
    const auto o = c.as_object();
    const int redo = (int)o.at("redo").as_int();
    const bool fixed = o.at("fixed").as_bool();
    const FlexData want = o.at("windows");
    std::vector<std::vector<int>> got;
    ace_music::DitTimeline tl(redo, fixed);
    int avail = 0;
    while (true) {
      avail = std::min(1999, avail + 37);
      const bool closed = avail >= 1999;
      ace_music::DitWindow w;
      while (tl.next_window(avail, closed, &w)) {
        got.push_back({avail, closed ? 1 : 0, w.start, w.end, w.overlap,
                       w.redo, w.final ? 1 : 0});
        tl.accept(w);
        if (w.final) { break; }
      }
      if (closed) { break; }
    }
    const auto wa = want.as_array();
    if (got.size() != wa.size()) { ++bad; }
    for (std::size_t i = 0; i < got.size() && i < wa.size(); ++i) {
      const FlexData row = wa[i];
      const auto ra = row.as_array();
      for (std::size_t j = 0; j < 7; ++j) {
        if ((int)ra[j].as_int() != got[i][j]) {
          ++bad;
          break;
        }
      }
    }
    windows += (int)got.size();
    ++cases;
  }
  std::printf("[ace-dit] timeline: %d scripts, %d windows, %d differ\n",
              cases, windows, bad);
  EXPECT_TRUE(cases == 3 && windows > 10 && bad == 0);
}

// ---- prompts, ids --------------------------------------------------------

// The language a song is rendered with, model-free: a given one wins, an
// instrumental is "zxx" whatever is given, a planned one stands in, and
// lyrics with neither read as "en" with a note naming the `language` key
// (py3langid is not ported) -- an instrumental needs none and says
// nothing.
TEST(ace_music_dit, a_song_without_a_language_is_sung_in_english)
{
  namespace ace = ace_music;
  const std::string words = "[verse]\nMorning light through the pine";
  const std::string inst = "[intro]\n\n[outro]";
  std::string note = "stale";
  EXPECT_TRUE(ace::song_language("fr", "de", words, &note) == "fr" &&
              note.empty());
  EXPECT_TRUE(ace::song_language("", "de, en", words, &note) == "de" &&
              note.empty());
  EXPECT_TRUE(ace::song_language("fr", "", inst, &note) == "zxx" &&
              note.empty());
  EXPECT_TRUE(ace::song_language("", "", inst, &note) == "zxx" &&
              note.empty());
  EXPECT_TRUE(ace::song_language("", "", "", &note) == "zxx" &&
              note.empty());
  for (const char* planned : {"", "unknown", "N/A", "none"}) {
    EXPECT_TRUE(ace::song_language("", planned, words, &note) == "en");
    EXPECT_TRUE(note.find("`language`") != std::string::npos &&
                note.find("\"en\"") != std::string::npos);
  }
  EXPECT_TRUE(ace::song_language("", "", words, nullptr) == "en");
}

TEST(ace_music_dit, prompts_and_ids_are_the_references)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  const fs::path g = e.gold / "towers";
  ace_music::Metas m;
  m.bpm = "120";
  m.timesignature = "4";
  m.keyscale = "C major";
  m.duration_seconds = 29.2;
  const std::string caption =
      "An upbeat synth-pop song with a driving bassline, bright pads and "
      "a confident female vocal.";
  const std::string lyrics =
      "[verse]\nNeon lights are calling out my name\nEvery street is "
      "burning like a flame\n\n[chorus]\nWe run, we run, we never stop "
      "tonight\nHearts on fire under city light";
  const std::string pt = ace_music::caption_prompt(caption, m);
  std::string lang, err;
  EXPECT_TRUE(ace_music::dit_language("en, fr", lyrics, &lang, &err) &&
              lang == "en");
  const std::string lt = ace_music::lyric_prompt(lang, lyrics);
  EXPECT_TRUE(pt == meta_str_(g, "prompt_text"));
  EXPECT_TRUE(lt == meta_str_(g, "lyric_text"));
  // The rules' other arms.
  std::string z;
  EXPECT_TRUE(ace_music::dit_language("", "[intro]\n[outro]", &z, &err) &&
              z == "zxx");
  EXPECT_FALSE(ace_music::dit_language("unknown", lyrics, &z, &err));
  ace_music::Metas n;
  n.bpm = "-1";
  n.timesignature = "3 time signature";
  n.duration_seconds = 10.0;
  const std::string pn = ace_music::caption_prompt("x", n);
  EXPECT_TRUE(pn.find("- bpm: N/A\n- timesignature: 3\n- keyscale: N/A\n"
                      "- duration: 10 seconds\n") != std::string::npos);

  auto tok = Tokenizer::from_huggingface_json(
      (fs::path(e.dir) / "tokenizer" / "tokenizer.json").string(), nullptr);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) { return; }
  const auto pi = ace_music::tokenize(*tok, pt, 512);
  const auto li = ace_music::tokenize(*tok, lt, 2048);
  const auto ll =
      ace_music::tokenize(*tok, meta_str_(g, "long_lyric_text"), 2048);
  const auto lcut =
      ace_music::tokenize(*tok, meta_str_(g, "long_lyric_text"), 512);
  const auto wp = golden_<std::int32_t>(g, "prompt_ids");
  const auto wl = golden_<std::int32_t>(g, "lyric_ids");
  const auto wll = golden_<std::int32_t>(g, "long_lyric_ids");
  std::printf("[ace-dit] ids: prompt %zu/%zu lyric %zu/%zu long %zu/%zu\n",
              pi.size(), wp.size(), li.size(), wl.size(), ll.size(),
              wll.size());
  EXPECT_TRUE(pi == wp);
  EXPECT_TRUE(li == wl);
  EXPECT_TRUE(ll == wll);
  EXPECT_TRUE(lcut.size() == 512 &&
              std::equal(lcut.begin(), lcut.end(), wll.begin()));
}

// ---- the noise -----------------------------------------------------------

TEST(ace_music_dit, noise_is_mlx_bit_for_bit)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  auto m = load_(e, e.cfg, 0);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const fs::path g = e.gold / "noise";
  // metal_*: MLX's own library on this GPU (the bar); mlx_*: the dumper's
  // f64-log restatement (Metal's log is not correctly rounded).
  int cases = 0, differ = 0, restated = 0;
  for (auto [rows, seed] :
       {std::pair<int, std::uint64_t>{768, 42}, {157, 42},
        {768, 12884901895ull}}) {
    const std::string tag =
        "_r" + std::to_string(rows) + "_s" + std::to_string(seed);
    const auto want = golden_<float>(g, "metal" + tag);
    const auto rest = golden_<float>(g, "mlx" + tag);
    std::vector<float> got;
    std::string err;
    ASSERT_TRUE(m->noise(seed, rows, &got, &err));
    ASSERT_TRUE(got.size() == want.size() && !want.empty() &&
                rest.size() == want.size());
    if (got.size() != want.size() || rest.size() != want.size()) {
      return;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
      std::uint32_t a, b, c;
      std::memcpy(&a, &got[i], 4);
      std::memcpy(&b, &want[i], 4);
      std::memcpy(&c, &rest[i], 4);
      if (a != b) { ++differ; }
      if (a != c) { ++restated; }
    }
    ++cases;
  }
  std::printf("[ace-dit] noise: %d cases, %d values differ from MLX's "
              "own (%d from the f64-log restatement)\n",
              cases, differ, restated);
  EXPECT_TRUE(cases == 3 && differ == 0);
}

// ---- the towers ----------------------------------------------------------

TEST(ace_music_dit, towers_match_reference)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  auto m = load_(e, e.cfg, MetalAceMusicDit::kTowers);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const fs::path g = e.gold / "towers";
  // Warm: each tower's kernels built (a pipeline's first dispatch costs
  // device memory no buffer holds), then the scratch given back.
  for (int which = 0; which < 2; ++which) {
    MetalAceMusicDit::Text t;
    std::string err;
    m->encode_text(which,
                   golden_<std::int32_t>(g, which == 0 ? "prompt_ids"
                                                       : "lyric_ids"),
                   &t, &err);
  }
  for (int which = 0; which < 2; ++which) {
    const std::string nm = which == 0 ? "prompt" : "lyric";
    const auto ids = golden_<std::int32_t>(g, nm + "_ids");
    const auto want = golden_<float>(g, nm + "_hidden");
    const double bar = meta_real_(g, nm + "_bar");
    MetalAceMusicDit::Text t;
    std::string err;
    const std::uint64_t booked =
        MetalAceMusicDit::tower_scratch_bytes(m->config(), (int)ids.size());
    m->release_scratch();
    DevicePeak peak(e.mc);
    const bool ok = m->encode_text(which, ids, &t, &err);
    const std::size_t grown = peak.stop();
    if (!ok) { std::printf("[ace-dit] tower: %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { return; }
    std::vector<float> got;
    ASSERT_TRUE(m->text_to_host(t, &got) && got.size() == want.size());
    const double d = rel_l2_(got.data(), want.data(), want.size());
    std::printf("[ace-dit] %s tower (%s): %zu ids, rel-L2 %.6f (ref bf16 "
                "%.6f, %.2fx); grew %.2f MB, booked %.2f\n",
                nm.c_str(), arm_(m->config().tower_bf16[which]),
                ids.size(), d, bar, d / bar, grown / 1e6, booked / 1e6);
    EXPECT_TRUE(d <= 1.1 * bar);
    EXPECT_TRUE(grown <= booked);
  }
  // The long lyric: 1512 ids run (no NaN, a sane scale).
  {
    const auto ids = golden_<std::int32_t>(g, "long_lyric_ids");
    MetalAceMusicDit::Text t;
    std::string err;
    ASSERT_TRUE(m->encode_text(1, ids, &t, &err));
    std::vector<float> got;
    m->text_to_host(t, &got);
    bool finite = !got.empty();
    for (float v : got) { finite = finite && std::isfinite(v); }
    EXPECT_TRUE(finite);
  }
  const std::uint64_t held = m->held();
  const std::uint64_t booked =
      MetalAceMusicDit::held_bytes(m->config(), MetalAceMusicDit::kTowers);
  std::printf("[ace-dit] towers held %llu, booked %llu\n",
              (unsigned long long)held, (unsigned long long)booked);
  EXPECT_TRUE(held == booked);
  // The lyric tower in f16 overflows (|h| ~2e5 at its last layer): said,
  // not handed on.
  if (!m->config().tower_bf16[1]) { return; }
  m.reset();
  MetalAceMusicDit::Config c = e.cfg;
  c.tower_bf16[1] = false;
  auto m16 = load_(e, c, MetalAceMusicDit::kTowers);
  ASSERT_TRUE(m16 != nullptr);
  if (!m16) { return; }
  MetalAceMusicDit::Text t;
  std::string err;
  const bool ok =
      m16->encode_text(1, golden_<std::int32_t>(g, "lyric_ids"), &t, &err);
  std::printf("[ace-dit] lyric tower in f16: %s\n",
              ok ? "ran (!)" : err.c_str());
  EXPECT_FALSE(ok);
  EXPECT_TRUE(err.find("overflowed") != std::string::npos);
}

// ---- one forward ---------------------------------------------------------

namespace {

struct Fwd {
  std::vector<float> prompt, lyric, value, source, velocity;
  std::vector<std::int32_t> codes, mask;
  int P = 0, L = 0, F = 0;
  float t = 0;
  double bar = 0;
};

Fwd
fwd_golden_(const Env& e, const MetalAceMusicDit& m)
{
  Fwd f;
  const fs::path g = e.gold / "forward";
  std::vector<int> sh;
  f.prompt = golden_<float>(g, "prompt", &sh);
  f.P = sh.empty() ? 0 : sh[0];
  f.lyric = golden_<float>(g, "lyric", &sh);
  f.L = sh.empty() ? 0 : sh[0];
  f.value = golden_<float>(g, "value", &sh);
  f.F = sh.empty() ? 0 : sh[0];
  f.codes = golden_<std::int32_t>(g, "codes");
  f.velocity = golden_<float>(g, "velocity");
  f.t = (float)meta_real_(g, "t");
  f.bar = meta_real_(g, "bar");
  f.mask.assign((std::size_t)f.F, 1);
  const auto& sil = m.silence();
  const std::size_t Z = 128, rows = sil.size() / Z;
  f.source.resize((std::size_t)f.F * Z);
  for (int i = 0; i < f.F; ++i) {
    std::memcpy(f.source.data() + (std::size_t)i * Z,
                sil.data() + (std::size_t)(i % rows) * Z, Z * 4);
  }
  return f;
}

}  // namespace

TEST(ace_music_dit, forward_matches_reference)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  auto m = load_(e, e.cfg, MetalAceMusicDit::kBackbone);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const Fwd f = fwd_golden_(e, *m);
  ASSERT_TRUE(f.F > 0 && f.P > 0 && f.L > 0);
  const auto prompt = m->text_from_host(f.prompt.data(), f.P);
  const auto lyric = m->text_from_host(f.lyric.data(), f.L);
  MetalAceMusicDit::Capture cap;
  std::vector<float> v;
  std::string err;
  const bool ok = m->velocity(prompt, lyric, f.F, f.value.data(),
                              f.source.data(), f.mask.data(),
                              f.codes.data(), f.t, &v, &cap, &err);
  if (!ok) { std::printf("[ace-dit] forward: %s\n", err.c_str()); }
  ASSERT_TRUE(ok && v.size() == f.velocity.size());
  if (!ok) { return; }
  const fs::path g = e.gold / "forward";
  const auto packed = golden_<float>(g, "packed");
  const double dp =
      rel_l2_(cap.packed.data(), packed.data(), packed.size());
  std::printf("[ace-dit] forward (%s): packed %.6f; layers:", arm_(e.cfg),
              dp);
  double worst = 0;
  for (int i = 0; i < (int)cap.layers.size(); ++i) {
    const auto want = golden_<float>(g, "layer" + std::to_string(i));
    const double d =
        rel_l2_(cap.layers[(std::size_t)i].data(), want.data(), want.size());
    worst = std::max(worst, d);
    std::printf(" %.4f", d);
  }
  const double dv = rel_l2_(v.data(), f.velocity.data(), v.size());
  std::printf("\n[ace-dit] velocity rel-L2 %.6f (ref bf16 %.6f, %.2fx), "
              "worst layer %.4f\n",
              dv, f.bar, dv / f.bar, worst);
  EXPECT_TRUE(cap.layers.size() == 24);
  EXPECT_TRUE(dp < 0.01);
  EXPECT_TRUE(dv <= 1.1 * f.bar);
}

// The mutations: each must move the velocity far past the bar.
TEST(ace_music_dit, mutations_fail_the_forward)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  struct M {
    const char* name;
    void (*set)(MetalAceMusicDit::Config*);
  };
  const M muts[] = {
      {"reverse scan dropped",
       [](MetalAceMusicDit::Config* c) { c->no_reverse = true; }},
      {"rotary over the whole head",
       [](MetalAceMusicDit::Config* c) { c->rotary_whole_head = true; }},
      {"L2 eps on the mean",
       [](MetalAceMusicDit::Config* c) { c->l2_mean = true; }},
  };
  for (const M& mu : muts) {
    MetalAceMusicDit::Config c = e.cfg;
    mu.set(&c);
    auto m = load_(e, c, MetalAceMusicDit::kBackbone);
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    const Fwd f = fwd_golden_(e, *m);
    const auto prompt = m->text_from_host(f.prompt.data(), f.P);
    const auto lyric = m->text_from_host(f.lyric.data(), f.L);
    std::vector<float> v;
    std::string err;
    ASSERT_TRUE(m->velocity(prompt, lyric, f.F, f.value.data(),
                            f.source.data(), f.mask.data(), f.codes.data(),
                            f.t, &v, nullptr, &err));
    const double dv = rel_l2_(v.data(), f.velocity.data(), v.size());
    std::printf("[ace-dit] MUTATION %s: velocity %.6f (%.1fx the bar)\n",
                mu.name, dv, dv / f.bar);
    EXPECT_TRUE(!(dv <= 1.1 * f.bar));  // NaN fails too
  }
}

// ---- the sampler ---------------------------------------------------------

TEST(ace_music_dit, window_matches_reference)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  auto m = load_(e, e.cfg, MetalAceMusicDit::kBackbone);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const fs::path g = e.gold / "window";
  std::vector<int> sh;
  const auto pr = golden_<float>(g, "prompt", &sh);
  const int P = sh[0];
  const auto ly = golden_<float>(g, "lyric", &sh);
  const int L = sh[0];
  const auto codes = golden_<std::int32_t>(g, "codes");
  const auto prompt = m->text_from_host(pr.data(), P);
  const auto lyric = m->text_from_host(ly.data(), L);
  // The reference ran on the dumper's restated noise (Metal's log is not
  // correctly rounded: noise_is_mlx_bit_for_bit holds ours to MLX's own);
  // the comparison feeds it the same.
  std::vector<float> mine;
  std::string err;
  ASSERT_TRUE(m->noise(42, 768, &mine, &err));
  EXPECT_TRUE(mine ==
              golden_<float>(e.gold / "noise", "metal_r768_s42"));
  const auto noise = golden_<float>(g, "noise");
  ASSERT_TRUE(noise.size() == mine.size());
  const int total = (int)codes.size();
  ace_music::DitTimeline tl(16);
  std::vector<float> song;
  int k = 0;
  ace_music::DitWindow w;
  while (tl.next_window(total, true, &w)) {
    const std::uint64_t booked =
        MetalAceMusicDit::window_scratch_bytes(m->config(), P + L,
                                               w.frames());
    m->release_scratch();
    std::vector<float> lat;
    DevicePeak peak(e.mc);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = m->generate_window(prompt, lyric, codes.data(), w, song,
                                       noise, &lat, &err);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    const std::size_t grown = peak.stop();
    if (!ok) { std::printf("[ace-dit] window: %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { return; }
    song.resize((std::size_t)w.start * 128);
    song.insert(song.end(), lat.begin(), lat.end());
    tl.accept(w);
    const auto want = golden_<float>(g, "latent" + std::to_string(k));
    const double bar = meta_real_(g, "bar" + std::to_string(k));
    ASSERT_TRUE(want.size() == song.size());
    const double d = rel_l2_(song.data(), want.data(), want.size());
    std::printf("[ace-dit] window %d [%d, %d) overlap %d redo %d (%s): "
                "rel-L2 %.6f (ref bf16 %.6f, %.2fx), %.2f s; grew %.1f "
                "MB, booked %.1f\n",
                k, w.start, w.end, w.overlap, w.redo, arm_(e.cfg), d, bar,
                d / bar, s, grown / 1e6, booked / 1e6);
    EXPECT_TRUE(d <= 1.5 * bar);
    EXPECT_TRUE(grown <= booked);
    ++k;
  }
  EXPECT_TRUE(k == 2);
  const std::uint64_t held = m->held();
  const std::uint64_t hb =
      MetalAceMusicDit::held_bytes(m->config(), MetalAceMusicDit::kBackbone);
  std::printf("[ace-dit] backbone held %llu, booked %llu; %ld forwards, "
              "%.1f TFLOP counted\n",
              (unsigned long long)held, (unsigned long long)hb,
              m->forwards(), m->flops_counted() / 1e12);
  EXPECT_TRUE(held == hb);
  EXPECT_TRUE(m->forwards() == 32);
  // Guidance is refused by name.
  MetalAceMusicDit::Request r;
  r.cfg_scale = 2.0f;
  std::vector<float> lat;
  EXPECT_FALSE(m->generate(r, &lat, &err));
  EXPECT_TRUE(err.find("APG") != std::string::npos);
}

TEST(ace_music_dit, whole_song_matches_reference)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  auto m = load_(e, e.cfg, MetalAceMusicDit::kBackbone);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const fs::path g = e.gold / "whole";
  std::vector<int> sh;
  const auto pr = golden_<float>(g, "prompt", &sh);
  const int P = sh[0];
  const auto ly = golden_<float>(g, "lyric", &sh);
  const int L = sh[0];
  const auto codes = golden_<std::int32_t>(g, "codes");
  const auto prompt = m->text_from_host(pr.data(), P);
  const auto lyric = m->text_from_host(ly.data(), L);
  const auto noise = golden_<float>(g, "noise");  // the dumper's
  ASSERT_TRUE(noise.size() == codes.size() * 128);
  std::string err;
  MetalAceMusicDit::Request r;
  r.prompt = &prompt;
  r.lyric = &lyric;
  r.codes = codes.data();
  r.frames = (int)codes.size();
  r.noise = noise.data();
  r.full_context = true;
  std::vector<float> lat;
  ASSERT_TRUE(m->generate(r, &lat, &err));
  const auto want = golden_<float>(g, "latent");
  const double bar = meta_real_(g, "bar");
  ASSERT_TRUE(want.size() == lat.size());
  const double d = rel_l2_(lat.data(), want.data(), want.size());
  std::printf("[ace-dit] whole song (%d frames, padded %d, %s): rel-L2 "
              "%.6f (ref bf16 %.6f, %.2fx)\n",
              r.frames, r.frames + r.frames % 2, arm_(e.cfg), d, bar,
              d / bar);
  EXPECT_TRUE(d <= 1.5 * bar);
}

// ---- the M5 tiers -------------------------------------------------------

namespace {

// An arm: "none", or an int8 tier (accurate | fast | token | token_plain)
// and / or "sage" / "pv8", joined by '+'.
bool
parse_arm_(const std::string& a, MetalAceMusicDit::Config* c)
{
  c->i8_tier = -1;
  c->sage_attn = c->sage_pv8 = false;
  std::size_t at = 0;
  while (at <= a.size()) {
    const std::size_t e = std::min(a.find('+', at), a.size());
    const std::string p = a.substr(at, e - at);
    if (p == "accurate") {
      c->i8_tier = 0;
    } else if (p == "fast") {
      c->i8_tier = 1;
    } else if (p == "token") {
      c->i8_tier = 2;
    } else if (p == "token_plain") {
      c->i8_tier = 3;
    } else if (p == "sage") {
      c->sage_attn = true;
    } else if (p == "pv8") {
      c->sage_attn = c->sage_pv8 = true;
    } else if (p != "none") {
      return false;
    }
    at = e + 1;
  }
  return true;
}

std::vector<std::string>
arms_(const char* var, const char* def)
{
  std::string s = env_(var);
  if (s.empty()) { s = def; }
  std::vector<std::string> v;
  std::size_t at = 0;
  while (at <= s.size()) {
    const std::size_t e = std::min(s.find(',', at), s.size());
    if (e > at) { v.push_back(s.substr(at, e - at)); }
    at = e + 1;
  }
  return v;
}

std::uint64_t
gpu_credited_()
{
  // Credit lands at retire: wait until the total settles.
  std::uint64_t a = perf_flops::totals(perf_flops::kGpu).flops;
  for (int i = 0; i < 200; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const std::uint64_t b = perf_flops::totals(perf_flops::kGpu).flops;
    if (b == a && i >= 4) { break; }
    a = b;
  }
  return a;
}

}  // namespace

// THE BACKBONE'S TIERS (matrix cores): each arm runs the window golden's
// two windows. Engagement asserted (int8 GEMMs, Sage calls), the latent
// held to a gross bar of the reference's own bf16 distance, held ==
// held_bytes at the tier, each window's growth within its booking (the
// tiers' scratch in it), the FLOPs counted == credited. Arms
// VPIPE_ACE_MUSIC_ACCEL_ARMS (default every tier, Sage, Sage + P*V and
// token + P*V). Without matrix cores every arm declines, and must say so.
TEST(ace_music_dit, accel_tiers_hold_their_bars)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok) { return; }
  const bool mx = e.mc->supports_matrix_cores();
  const fs::path g = e.gold / "window";
  std::vector<int> sh;
  const auto pr = golden_<float>(g, "prompt", &sh);
  const int P = sh[0];
  const auto ly = golden_<float>(g, "lyric", &sh);
  const int L = sh[0];
  const auto codes = golden_<std::int32_t>(g, "codes");
  const auto noise = golden_<float>(g, "noise");
  const double gross =
      std::atof(env_("VPIPE_ACE_MUSIC_ACCEL_BAR").c_str()) > 0
          ? std::atof(env_("VPIPE_ACE_MUSIC_ACCEL_BAR").c_str())
          : 6.0;
  for (const std::string& arm :
       arms_("VPIPE_ACE_MUSIC_ACCEL_ARMS",
             "none,accurate,fast,token,token_plain,sage,pv8,token+pv8")) {
    MetalAceMusicDit::Config c = e.cfg;
    ASSERT_TRUE(parse_arm_(arm, &c));
    // The golden's windows run under the accurate tier's 1024-row floor
    // (a real 768-frame window clears it): the floor lowered for its arm,
    // said, so the arm runs the route it names.
    const bool low = c.i8_tier == 0 &&
                     std::getenv("VPIPE_I8_GEMM_MIN_M") == nullptr;
    if (low) {
      setenv("VPIPE_I8_GEMM_MIN_M", "64", 1);
      std::printf("[ace-dit] accel %s: the int8 floor lowered to 64 rows "
                  "(the golden's windows are 258-728 rows)\n",
                  arm.c_str());
    }
    auto m = load_(e, c, MetalAceMusicDit::kBackbone);
    if (low) { unsetenv("VPIPE_I8_GEMM_MIN_M"); }
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    const MetalAceMusicDit::Config& mc = m->config();
    const bool want_i8 = c.i8_tier >= 0, want_sage = c.sage_attn;
    if (!mx) {
      EXPECT_TRUE(mc.i8_tier < 0 && !mc.sage_attn);
      std::printf("[ace-dit] accel %s: declined (no matrix cores)\n",
                  arm.c_str());
      continue;
    }
    const std::uint64_t held = m->held();
    const std::uint64_t hb =
        MetalAceMusicDit::held_bytes(mc, MetalAceMusicDit::kBackbone);
    const auto prompt = m->text_from_host(pr.data(), P);
    const auto lyric = m->text_from_host(ly.data(), L);
    ace_music::DitTimeline tl(16);
    std::vector<float> song;
    ace_music::DitWindow w;
    std::string err;
    int k = 0;
    double worst = 0, secs = 0;
    std::size_t grown_max = 0, booked_max = 0;
    bool fits = true;
    const std::uint64_t f0 = m->flops_counted();
    const std::uint64_t c0 = gpu_credited_();
    while (tl.next_window((int)codes.size(), true, &w)) {
      const std::uint64_t booked =
          MetalAceMusicDit::window_scratch_bytes(mc, P + L, w.frames());
      m->release_scratch();
      std::vector<float> lat;
      DevicePeak peak(e.mc);
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = m->generate_window(prompt, lyric, codes.data(), w,
                                         song, noise, &lat, &err);
      secs += std::chrono::duration<double>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
      const std::size_t grown = peak.stop();
      if (!ok) { std::printf("[ace-dit] accel: %s\n", err.c_str()); }
      ASSERT_TRUE(ok);
      if (!ok) { return; }
      song.resize((std::size_t)w.start * 128);
      song.insert(song.end(), lat.begin(), lat.end());
      tl.accept(w);
      const auto want = golden_<float>(g, "latent" + std::to_string(k));
      const double bar = meta_real_(g, "bar" + std::to_string(k));
      ASSERT_TRUE(want.size() == song.size());
      worst = std::max(worst,
                       rel_l2_(song.data(), want.data(), want.size()) / bar);
      grown_max = std::max(grown_max, grown);
      booked_max = std::max<std::size_t>(booked_max, booked);
      fits = fits && grown <= booked;
      ++k;
    }
    const std::uint64_t counted = m->flops_counted() - f0;
    const std::uint64_t credited = gpu_credited_() - c0;
    std::printf("[ace-dit] accel %s: tier %d, %ld int8 GEMMs, Sage %ld "
                "(P*V %ld); worst window %.2fx the ref bf16; %.2f s; held "
                "%.1f MB (booked %.1f); grew %.1f MB of %.1f booked; "
                "counted %.4f TFLOP, credited %.4f\n",
                arm.c_str(), mc.i8_tier, m->i8_gemms(), m->sage_calls(),
                m->sage_pv8_calls(), worst, secs, held / 1e6, hb / 1e6,
                grown_max / 1e6, booked_max / 1e6, counted / 1e12,
                credited / 1e12);
    EXPECT_TRUE(k == 2);
    EXPECT_TRUE(held == hb);
    EXPECT_TRUE(fits);
    EXPECT_TRUE(counted == credited);
    // token_plain's unrotated per-token scale is the coarsest the tiers
    // have (7.3x here on the M5 Ultra): a bar of its own.
    EXPECT_TRUE(worst <= (c.i8_tier == 3 ? 1.75 * gross : gross));
    EXPECT_TRUE(!want_i8 || (mc.i8_tier == c.i8_tier && m->i8_gemms() > 0));
    int fulls = 0;
    for (int i = 0; i < mc.backbone.layers; ++i) {
      fulls += mc.backbone.is_full(i) ? 1 : 0;
    }
    EXPECT_TRUE(!want_sage || m->sage_calls() == m->forwards() * fulls);
    EXPECT_TRUE(!c.sage_pv8 || m->sage_pv8_calls() == m->sage_calls());
    EXPECT_TRUE(want_i8 || m->i8_gemms() == 0);
    EXPECT_TRUE(want_sage || m->sage_calls() == 0);
  }
}

// ---- the bench -----------------------------------------------------------

TEST(ace_music_dit, bench_window_and_song)
{
  Session sess;
  const Env e = env_setup_(sess.metal_compute());
  if (!e.ok || env_("VPIPE_ACE_MUSIC_BENCH") != "1") {
    std::printf("[ace-dit] SKIP: VPIPE_ACE_MUSIC_BENCH unset\n");
    return;
  }
  for (const std::string& arm :
       arms_("VPIPE_ACE_MUSIC_BENCH_ARMS", "none")) {
  MetalAceMusicDit::Config cfg = e.cfg;
  ASSERT_TRUE(parse_arm_(arm, &cfg));
  auto m = load_(e, cfg, MetalAceMusicDit::kAll);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const fs::path g = e.gold / "towers";
  const auto pids = golden_<std::int32_t>(g, "prompt_ids");
  const auto lids = golden_<std::int32_t>(g, "lyric_ids");
  MetalAceMusicDit::Text prompt, lyric;
  std::string err;
  auto t0 = std::chrono::steady_clock::now();
  ASSERT_TRUE(m->encode_text(0, pids, &prompt, &err));
  ASSERT_TRUE(m->encode_text(1, lids, &lyric, &err));
  const double ts = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  // 3 minutes at 25 latent frames a second.
  const int total = 4500;
  std::vector<std::int32_t> codes((std::size_t)total);
  for (int i = 0; i < total; ++i) {
    codes[(std::size_t)i] = (i * 7919) % 32768;
  }
  std::vector<float> noise;
  ASSERT_TRUE(m->noise(42, 768, &noise, &err));
  ace_music::DitTimeline tl(16);
  std::vector<float> song;
  ace_music::DitWindow w;
  double song_s = 0, w768 = 0;
  int windows = 0;
  const std::uint64_t f0 = m->flops_counted();
  while (tl.next_window(total, true, &w)) {
    std::vector<float> lat;
    t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(m->generate_window(prompt, lyric, codes.data(), w, song,
                                   noise, &lat, &err));
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    song_s += s;
    if (w.frames() == 768) { w768 = s; }
    std::printf("[ace-dit] bench window [%d, %d): %.2f s\n", w.start, w.end,
                s);
    song.resize((std::size_t)w.start * 128);
    song.insert(song.end(), lat.begin(), lat.end());
    tl.accept(w);
    ++windows;
  }
  const double tf = (m->flops_counted() - f0) / 1e12;
  std::printf("[ace-dit] bench (%s, %s): towers %.3f s; a 768-row window "
              "%.2f s; 3-minute song %d windows %.1f s, %.2f TFLOP "
              "(%.2f TFLOP/s)\n",
              arm_(e.cfg), arm.c_str(), ts, w768, windows, song_s, tf,
              tf / song_s);
  }
}
