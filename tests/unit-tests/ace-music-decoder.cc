// ACE-Music V1 Flash's audio decoder (generative-models/ace-music/)
// against a plain-torch restatement of the reference
// (tools/dump_ace_music_decoder_golden.py): fp32 on the CPU is the truth,
// the reference's own fp16 network the bar.
//
// Env:
//   VPIPE_ACE_MUSIC_TEST_MODEL_PATH  the ACE-Music-V1-Flash repository
//                                    root (decoder/ inside it).
//   VPIPE_ACE_MUSIC_GOLDEN           the golden directory: c128/, c77/,
//                                    c203/, c500/, timeline/ -- or the
//                                    root holding it as decoder/.
//   VPIPE_ACE_MUSIC_BENCH=1          time a 3-minute song's latent.
// chunk_plan_is_the_reference_rule needs neither; timeline_matches_
// reference only the golden.
//
// GEOMETRY. c128 is one chunk exactly, c77 shorter than a chunk, c203 two
// chunks (the second starting at 75, not on the 96-frame hop) and c500
// five -- the chunk rule's every branch.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/ace-music/metal-ace-music-decoder.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/vae-model-registry.h"
#include "generative-models/weight-set.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/audio-vae-decode-stage.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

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
#include <random>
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

// The decoder's goldens: VPIPE_ACE_MUSIC_GOLDEN names either their own
// directory or the root the other ace_music suites read (its decoder/).
std::string
golden_dir_()
{
  const std::string g = env_("VPIPE_ACE_MUSIC_GOLDEN");
  if (g.empty()) { return g; }
  const fs::path sub = fs::path(g) / "decoder";
  return fs::is_directory(sub / "timeline") ? sub.string() : g;
}

FlexData
read_json_(const fs::path& p)
{
  std::ifstream in(p);
  if (!in) { return FlexData(); }
  return FlexData::from_json(in);
}

// One array of a golden directory: <name>.bin with its shape in meta.json.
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

std::unique_ptr<MetalAceMusicDecoder>
load_(const std::string& root, MetalCompute* mc, Session* sess = nullptr)
{
  const std::string dir = MetalAceMusicDecoder::decoder_dir(root);
  MetalAceMusicDecoder::Config cfg;
  std::string err;
  if (dir.empty() ||
      !MetalAceMusicDecoder::config_from_dir(dir, &cfg, &err)) {
    std::printf("[ace] config: %s\n", err.c_str());
    return nullptr;
  }
  auto d = MetalAceMusicDecoder::load(open_weight_set(dir, sess), mc, cfg,
                                      &err);
  if (!d) { std::printf("[ace] load: %s\n", err.c_str()); }
  return d;
}

// Samples the device's allocation while it lives; peak() - base().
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

}  // namespace

// ---- the chunk rule, no model --------------------------------------------

// iter_pcm: chunks of 128 on a 96-frame hop plus one ending at the song's
// end, each keeping up to 16 frames short of its end (the last all of
// it), pieces butted. The figures are the reference's, worked by hand
// (and printed by the golden dumper for 203 and 500).
TEST(ace_music_decoder, chunk_plan_is_the_reference_rule)
{
  MetalAceMusicDecoder::Config c;
  const std::int64_t S = 1920;
  auto starts = [&](int F, std::int64_t s0) {
    std::vector<int> v;
    for (const auto& k : MetalAceMusicDecoder::chunk_plan(c, F, s0)) {
      v.push_back(k.start);
    }
    return v;
  };
  EXPECT_TRUE(starts(77, 0) == std::vector<int>({0}));
  EXPECT_TRUE(starts(128, 0) == std::vector<int>({0}));
  EXPECT_TRUE(starts(129, 0) == std::vector<int>({0, 1}));
  EXPECT_TRUE(starts(203, 0) == std::vector<int>({0, 75}));
  EXPECT_TRUE(starts(500, 0) ==
              std::vector<int>({0, 96, 192, 288, 372}));
  // Every plan covers the song once, in order, with no gap.
  for (int F : {1, 77, 128, 129, 203, 224, 225, 500, 4500}) {
    for (std::int64_t s0 : {(std::int64_t)0, (std::int64_t)5,
                            112 * S, 112 * S + 1, (std::int64_t)F * S}) {
      if (s0 > (std::int64_t)F * S) { continue; }
      std::int64_t pos = s0;
      bool ok = true;
      for (const auto& k : MetalAceMusicDecoder::chunk_plan(c, F, s0)) {
        ok = ok && k.end - k.start <= 128 && k.end <= F &&
             (std::int64_t)k.start * S + k.keep0 == pos &&
             k.keep1 > k.keep0 && k.keep1 <= (k.end - k.start) * S;
        pos = (std::int64_t)k.start * S + k.keep1;
      }
      if (!ok || pos != (std::int64_t)F * S) {
        std::printf("[ace] plan of %d from %lld broken\n", F,
                    (long long)s0);
      }
      EXPECT_TRUE(ok && pos == (std::int64_t)F * S);
    }
  }
  // The kept ranges of the 500-frame song.
  const auto p = MetalAceMusicDecoder::chunk_plan(c, 500, 0);
  ASSERT_TRUE(p.size() == 5);
  if (p.size() != 5) { return; }
  EXPECT_TRUE(p[0].keep0 == 0 && p[0].keep1 == 112 * S);
  EXPECT_TRUE(p[1].keep0 == 16 * S && p[1].keep1 == 112 * S);
  EXPECT_TRUE(p[3].keep0 == 16 * S && p[3].keep1 == 112 * S);
  EXPECT_TRUE(p[4].keep0 == 28 * S && p[4].keep1 == 128 * S);
  // A start past chunk 0's kept end skips it, as iter_pcm's `continue`.
  EXPECT_TRUE(starts(500, 112 * S) ==
              std::vector<int>({96, 192, 288, 372}));
  EXPECT_TRUE(starts(500, 112 * S - 1) ==
              std::vector<int>({0, 96, 192, 288, 372}));
  EXPECT_TRUE(MetalAceMusicDecoder::chunk_plan(c, 500, 500 * S).empty());
}

// ---- Timeline.accept, no model -------------------------------------------

namespace {

// The dumper's synthetic window PCM: an integer pattern over 1000, exact
// in f32 in any language. Planar [2, n].
std::vector<float>
synthetic_pcm_(int w, std::int64_t n, std::int64_t offset)
{
  std::vector<float> out((std::size_t)n * 2);
  for (int c = 0; c < 2; ++c) {
    for (std::int64_t j = 0; j < n; ++j) {
      const std::int64_t i = offset + j;
      const std::int64_t k =
          (i * (7919 + 104729LL * w) + 13 * c + 101 * w) % 2001 - 1000;
      out[(std::size_t)(c * n + j)] = (float)k / 1000.0f;
    }
  }
  return out;
}

}  // namespace

TEST(ace_music_decoder, timeline_matches_reference)
{
  const std::string gp = golden_dir_();
  if (gp.empty()) { return; }
  const fs::path g = fs::path(gp) / "timeline";
  std::vector<int> ws, ps;
  const auto win = golden_<std::int32_t>(g, "windows", &ws);
  const auto want = golden_<float>(g, "pcm", &ps);
  ASSERT_TRUE(ws.size() == 2 && ws[1] == 6 && ps.size() == 2 &&
              ps[0] == 2);
  if (ws.size() != 2 || ps.size() != 2) { return; }
  const std::int64_t N = ps[1];
  std::vector<float> got((std::size_t)N * 2, NAN);
  AcePcmTimeline tl;
  auto put = [&](std::int64_t begin, const std::vector<float>& piece) {
    const std::int64_t n = (std::int64_t)piece.size() / 2;
    if (begin + n > N) { return false; }
    for (int c = 0; c < 2; ++c) {
      std::memcpy(got.data() + c * N + begin, piece.data() + c * n,
                  (std::size_t)n * 4);
    }
    return true;
  };
  bool ok = true;
  for (int r = 0; r < ws[0]; ++r) {
    const std::int32_t* row = win.data() + r * 6;
    AcePcmTimeline::Window w;
    w.start = row[0];
    w.end = row[1];
    w.final = row[2] != 0;
    const std::int64_t pcm_start = row[3];
    const std::int64_t n = (std::int64_t)(w.end - w.start) * 1920 -
                           pcm_start;
    const auto pcm = synthetic_pcm_(r, n, pcm_start);
    std::int64_t begin = -1;
    std::vector<float> piece;
    std::string err;
    ok = ok && tl.accept(w, pcm.data(), n, pcm_start, 0, &begin, &piece,
                         &err);
    if (!err.empty()) { std::printf("[ace] timeline: %s\n", err.c_str()); }
    EXPECT_TRUE(begin == row[4] && (std::int64_t)piece.size() / 2 ==
                                       row[5]);
    ok = ok && put(begin, piece);
  }
  std::int64_t begin = -1;
  std::vector<float> piece;
  tl.finish(&begin, &piece);
  ok = ok && put(begin, piece) && tl.committed == N;
  ASSERT_TRUE(ok);
  std::size_t diff = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::memcmp(&got[i], &want[i], 4) != 0) { ++diff; }
  }
  std::printf("[ace] timeline: %d windows, %lld samples, %zu differ "
              "from the reference's stream\n", ws[0], (long long)N, diff);
  EXPECT_TRUE(diff == 0);
}

// ---- the network ----------------------------------------------------------

// One chunk's spectra against the reference's, before the inverse STFT.
TEST(ace_music_decoder, spectra_match_reference)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string gp = golden_dir_();
  if (mp.empty() || gp.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto d = load_(mp, mc);
  ASSERT_TRUE(d != nullptr);
  if (!d) { return; }
  const fs::path g = fs::path(gp) / "c128";
  std::vector<int> ls;
  const auto lat = golden_<float>(g, "latent", &ls);
  const auto wl = golden_<float>(g, "spec_l");
  const auto wr = golden_<float>(g, "spec_r");
  ASSERT_TRUE(ls.size() == 2 && ls[0] == 128 && !wl.empty() && !wr.empty());
  if (ls.size() != 2 || wl.empty()) { return; }
  std::vector<float> l, r;
  std::string err;
  ASSERT_TRUE(d->decode_spectra(lat.data(), ls[1], 0, ls[1], &l, &r, &err));
  ASSERT_TRUE(l.size() == wl.size() && r.size() == wr.size());
  if (l.size() != wl.size() || r.size() != wr.size()) { return; }
  const double el = rel_l2_(l.data(), wl.data(), l.size());
  const double er = rel_l2_(r.data(), wr.data(), r.size());
  const double bl = meta_real_(g, "spec_bar_rel_l2_l");
  const double br = meta_real_(g, "spec_bar_rel_l2_r");
  std::printf("[ace] spectra rel-L2 from fp32: left %.3e (ref fp16 %.3e, "
              "x%.2f), right %.3e (%.3e, x%.2f)\n", el, bl, el / bl, er, br,
              er / br);
  EXPECT_TRUE(d->chunks_decoded() == 1);
  EXPECT_TRUE(bl > 0.0 && br > 0.0 && el < bl && er < br);
}

// The whole decode -- network, inverse STFT, chunks -- on every case.
TEST(ace_music_decoder, pcm_matches_reference)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string gp = golden_dir_();
  if (mp.empty() || gp.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto d = load_(mp, mc);
  ASSERT_TRUE(d != nullptr);
  if (!d) { return; }
  for (const char* cs : {"c77", "c128", "c203", "c500"}) {
    const fs::path g = fs::path(gp) / cs;
    std::vector<int> ls, ps;
    const auto lat = golden_<float>(g, "latent", &ls);
    const auto want = golden_<float>(g, "pcm", &ps);
    const double bar = meta_real_(g, "bar_rel_l2");
    ASSERT_TRUE(ls.size() == 2 && ls[0] == 128 && ps.size() == 2 &&
                bar > 0.0);
    if (ls.size() != 2 || ps.size() != 2) { return; }
    const int F = ls[1];
    const int c0 = d->chunks_decoded();
    const std::uint64_t f0 = d->gpu_flops().flushed();
    std::vector<float> pcm;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = d->decode(lat.data(), F, 0, &pcm, {}, &err);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
    if (!ok) { std::printf("[ace] %s: %s\n", cs, err.c_str()); }
    ASSERT_TRUE(ok && pcm.size() == want.size());
    if (!ok || pcm.size() != want.size()) { return; }
    const int chunks = d->chunks_decoded() - c0;
    const double tf = (double)(d->gpu_flops().flushed() - f0) * 1e-12;
    const double e = rel_l2_(pcm.data(), want.data(), pcm.size());
    std::printf("[ace] %s: %d chunks, rel-L2 from fp32 %.3e (ref fp16 "
                "%.3e, x%.2f), %.2f s, %.2f TFLOP\n", cs, chunks, e, bar,
                e / bar, s, tf);
    EXPECT_TRUE(chunks ==
                (int)MetalAceMusicDecoder::chunk_plan(d->config(), F, 0)
                    .size());
    EXPECT_TRUE(tf > 0.0);
    EXPECT_TRUE(e < bar);
  }
  // A decode from a sample in the middle is the tail of the whole one.
  {
    const fs::path g = fs::path(gp) / "c500";
    std::vector<int> ls;
    const auto lat = golden_<float>(g, "latent", &ls);
    std::vector<float> whole, tail;
    std::string err;
    const std::int64_t s0 = 150 * 1920 + 7;
    ASSERT_TRUE(d->decode(lat.data(), ls[1], 0, &whole, {}, &err) &&
                d->decode(lat.data(), ls[1], s0, &tail, {}, &err));
    const std::int64_t N = (std::int64_t)whole.size() / 2;
    const std::int64_t n = (std::int64_t)tail.size() / 2;
    bool same = n == N - s0;
    for (int c = 0; c < 2 && same; ++c) {
      same = std::memcmp(tail.data() + c * n, whole.data() + c * N + s0,
                         (std::size_t)n * 4) == 0;
    }
    EXPECT_TRUE(same);
  }
}

// ---- the memory it states -------------------------------------------------

// held == booked to the byte; a decode's device growth under its booked
// working set.
TEST(ace_music_decoder, holds_what_it_books)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string gp = golden_dir_();
  if (mp.empty() || gp.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const std::string dir = MetalAceMusicDecoder::decoder_dir(mp);
  MetalAceMusicDecoder::Config cfg;
  ASSERT_TRUE(MetalAceMusicDecoder::config_from_dir(dir, &cfg));
  const auto src = MetalLlamaWeights::open_model(dir);
  ASSERT_TRUE(src.has_value());
  if (!src.has_value()) { return; }
  const std::size_t booked = MetalAceMusicDecoder::held_bytes(*src, cfg);
  // The family's holding, what audio-vae-decode's claim carries.
  VaeModelFamily* fam = VaeModelRegistry::get().find("ace-music");
  ASSERT_TRUE(fam != nullptr && fam->claims(mp, "", ""));
  if (fam == nullptr) { return; }
  const auto hs = fam->declare_holdings(mp, VaeModelFamily::kRoleAudio);
  ASSERT_TRUE(hs.size() == 1);
  if (hs.size() != 1) { return; }
  EXPECT_TRUE(hs[0].preload == booked && hs[0].source == dir);

  std::unique_ptr<MetalAceMusicDecoder> d;
  std::size_t load_growth = 0;
  {
    const std::size_t a0 = mc->memory_budget().allocated;
    d = load_(mp, mc, &sess);
    load_growth = mc->memory_budget().allocated - a0;
  }
  ASSERT_TRUE(d != nullptr);
  if (!d) { return; }
  std::printf("[ace] weights: booked %zu B (%.1f MB), held %zu B, device "
              "grew %.1f MB at load (the file %.1f MB)\n", booked,
              booked / 1048576.0, d->resident_bytes(),
              load_growth / 1048576.0,
              (double)fs::file_size(fs::path(dir) / "weights.safetensors")
                  / 1048576.0);
  EXPECT_TRUE(d->resident_bytes() == booked);
  EXPECT_TRUE(load_growth <= booked + (1u << 20));

  for (const char* cs : {"c77", "c500"}) {
    std::vector<int> ls;
    const auto lat = golden_<float>(fs::path(gp) / cs, "latent", &ls);
    ASSERT_TRUE(ls.size() == 2);
    if (ls.size() != 2) { return; }
    d->release_scratch();
    const std::size_t want =
        MetalAceMusicDecoder::decode_scratch_bytes(cfg, ls[1]);
    DevicePeak peak(mc);
    std::vector<float> pcm;
    std::string err;
    EXPECT_TRUE(d->decode(lat.data(), ls[1], 0, &pcm, {}, &err));
    const std::size_t grew = peak.stop();
    std::printf("[ace] %s: decode grew the device %.2f MB, booked %.2f MB, "
                "holds %.2f MB of scratch\n", cs, grew / 1048576.0,
                want / 1048576.0, d->scratch_bytes() / 1048576.0);
    EXPECT_TRUE(grew <= want);
    EXPECT_TRUE(d->scratch_bytes() <= want);
  }
}

// ---- the stage ------------------------------------------------------------

namespace {

// One ACE latent beat: [1, 128, frames] f32, 25 latents a second.
class AceLatentSource : public TypedStage<AceLatentSource> {
public:
  static constexpr const char* kTypeName = "ut-ace-latent-source";
  using TypedStage::TypedStage;

  std::vector<float> data;
  int frames = 0;

  Job
  process(RuntimeContext& ctx) override
  {
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::F32;
    b->shape = {1, 128, frames};
    b->resize_contiguous(data.size());
    std::memcpy(b->as_f32(), data.data(), data.size() * sizeof(float));
    b->sideband = FlexData::make_object();
    b->sideband.as_object().insert_or_assign(
        sideband::kLatentsPerSecond, FlexData::make_real(25.0));
    co_await ctx.write(0, std::move(b));
    ctx.signal_done();
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "latent", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class AcePcmSink : public TypedStage<AcePcmSink> {
public:
  static constexpr const char* kTypeName = "ut-ace-pcm-sink";
  using TypedStage::TypedStage;

  int beats = 0, channels = 0, rate = 0;
  std::int64_t samples = 0;
  std::vector<float> pcm;

  Job
  process(RuntimeContext& ctx) override
  {
    auto b = co_await ctx.read(0);
    if (!b) { ctx.signal_done(); co_return; }
    const auto* t = dynamic_cast<const TensorBeatPayload*>(b.get());
    if (t == nullptr || t->shape.size() != 2) { co_return; }
    ++beats;
    channels = (int)t->shape[0];
    samples = t->shape[1];
    pcm.assign(t->as_f32(), t->as_f32() + t->element_count());
    if (t->sideband.is_object()) {
      FlexData sb = t->sideband;             // as_object() is a view
      auto o = sb.as_object();
      if (o.contains("sample_rate")) {
        rate = (int)o.at("sample_rate").as_int(0);
      }
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "audio", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

}  // namespace

// audio-vae-decode with hf_dir = the repository root decodes an ACE latent
// through the registry, to the same PCM as the decoder called directly,
// and claims the decoder at what it holds.
TEST(ace_music_decoder, audio_vae_decode_takes_the_family)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string gp = golden_dir_();
  if (mp.empty() || gp.empty()) { return; }
  std::vector<int> ls;
  const auto lat = golden_<float>(fs::path(gp) / "c203", "latent", &ls);
  ASSERT_TRUE(ls.size() == 2 && ls[0] == 128);
  if (ls.size() != 2) { return; }

  std::vector<float> direct;
  std::size_t booked = 0;
  {
    Session sess;
    MetalCompute* mc = sess.metal_compute();
    if (mc == nullptr) { return; }
    auto d = load_(mp, mc);
    ASSERT_TRUE(d != nullptr);
    if (!d) { return; }
    std::string err;
    ASSERT_TRUE(d->decode(lat.data(), ls[1], 0, &direct, {}, &err));
    booked = d->resident_bytes();
  }

  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<AceLatentSource>(
      &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
  src_u->data = lat;
  src_u->frames = ls[1];
  src_u->allocate_oports(1);
  auto* src =
      static_cast<AceLatentSource*>(pl->insert_stage(std::move(src_u)));
  auto cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(mp));
  auto* dec = static_cast<AudioVaeDecodeStage*>(
      pl->insert_stage(std::make_unique<AudioVaeDecodeStage>(
          &sess, "avd", std::vector<InEdge>{{src, 0}}, cfg)));
  auto* sink = static_cast<AcePcmSink*>(
      pl->insert_stage(std::make_unique<AcePcmSink>(
          &sess, "sink", std::vector<InEdge>{{dec, 0}},
          FlexData::make_object())));
  // What the stage claims: the decoder directory, at what it holds.
  const auto claims = dec->declare_resources();
  std::int64_t claimed = -1;
  std::string key;
  for (const auto& c : claims) {
    if (c.kind == model_memory::kWeightsKind) {
      key = c.key;
      claimed = bag::integer(c.extra, model_memory::kClaimHeldBytes, -1);
    }
  }
  std::printf("[ace] audio-vae-decode claims %s at %lld B (held %zu)\n",
              key.c_str(), (long long)claimed, booked);
  EXPECT_TRUE(claimed == (std::int64_t)booked);

  PipelineRuntime rt(pl.get(), &sess);
  EXPECT_TRUE(rt.launch());
  rt.wait_idle();
  rt.stop();
  std::printf("[ace] stage: family '%s', %d beat(s) of [%d, %lld] at %d "
              "Hz\n", dec->family().c_str(), sink->beats, sink->channels,
              (long long)sink->samples, sink->rate);
  EXPECT_TRUE(dec->family() == "ace-music");
  EXPECT_TRUE(sink->beats == 1 && sink->channels == 2 &&
              sink->rate == 48000);
  EXPECT_TRUE(sink->samples == (std::int64_t)ls[1] * 1920);
  EXPECT_TRUE(sink->pcm.size() == direct.size() &&
              std::memcmp(sink->pcm.data(), direct.data(),
                          direct.size() * 4) == 0);
}

// ---- speed ----------------------------------------------------------------

// A 3-minute song: 4500 latent frames, 47 chunks.
TEST(ace_music_decoder, bench_three_minutes)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  if (mp.empty() || env_("VPIPE_ACE_MUSIC_BENCH").empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto d = load_(mp, mc);
  ASSERT_TRUE(d != nullptr);
  if (!d) { return; }
  const int F = 4500;
  std::vector<float> z((std::size_t)128 * F);
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 0.7f);
  for (float& v : z) { v = nd(rng); }
  std::vector<float> pcm;
  std::string err;
  // Warm: the pipelines' first use.
  ASSERT_TRUE(d->decode(z.data(), 128, 0, &pcm, {}, &err));
  for (int round = 0; round < 2; ++round) {
    const std::uint64_t f0 = d->gpu_flops().flushed();
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(d->decode(z.data(), F, 0, &pcm, {}, &err));
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
    const double tf = (double)(d->gpu_flops().flushed() - f0) * 1e-12;
    std::printf("[ace] 3-minute song (%d frames, %zu chunks): %.2f s, "
                "%.1fx real time, %.1f TFLOP at %.2f TFLOP/s\n", F,
                MetalAceMusicDecoder::chunk_plan(d->config(), F, 0).size(),
                s, 180.0 / s, tf, tf / s);
  }
}
