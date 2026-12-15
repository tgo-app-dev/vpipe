// MOSS-SoundEffect v2 through the stages: generate-audio -> audio-vae-
// decode, two sound effects in one process (the second generation is the
// one a one-shot run never reaches -- taking turns, both models are let
// go and loaded again between them), the memory the run grew against what
// its claims book, and a stop mid-sample. Needs
// VPIPE_MOSS_SFX_TEST_MODEL_PATH (the repository root).

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "generative-models/moss-sfx/moss-sfx-protocol.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/audio-vae-decode-stage.h"
#include "stages/generate-audio-stage.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using vpipe::metal_compute::MetalCompute;

namespace {

std::string
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr ? std::string(v) : std::string();
}

FlexData
obj_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

// The device's allocation sampled while it lives; peak() - base().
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

// `n` prompt beats, each the same request.
class SfxSource : public TypedStage<SfxSource> {
public:
  static constexpr const char* kTypeName = "ut-moss-sfx-source";
  using TypedStage::TypedStage;

  FlexData prompt;
  int n = 1;

  Job
  process(RuntimeContext& ctx) override
  {
    for (int i = 0; i < n; ++i) {
      co_await ctx.write(0, make_payload<FlexDataPayload>(prompt));
    }
    ctx.signal_done();
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "prompt", .doc = "", .type = &typeid(FlexDataPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

// Each PCM beat audio-vae-decode hands on.
class SfxPcm : public TypedStage<SfxPcm> {
public:
  static constexpr const char* kTypeName = "ut-moss-sfx-pcm";
  using TypedStage::TypedStage;

  std::vector<std::vector<float>> clips;
  int rate = 0;

  Job
  process(RuntimeContext& ctx) override
  {
    auto b = co_await ctx.read(0);
    if (!b) { ctx.signal_done(); co_return; }
    const auto* t = dynamic_cast<const TensorBeatPayload*>(b.get());
    if (t == nullptr || t->dtype != TensorBeat::DType::F32 ||
        t->shape.size() != 2) {
      co_return;
    }
    const std::int64_t n = t->shape[0] * t->shape[1];
    clips.emplace_back(t->as_f32(), t->as_f32() + n);
    if (t->sideband.is_object()) {
      FlexData sb = t->sideband;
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

constexpr double kSeconds = 2.0;

struct Run {
  bool launched = false;
  std::uint64_t songs = 0;
  std::vector<std::vector<float>> clips;
  int rate = 0;
  bool swaps = false;
  std::size_t grown = 0;    // the device's peak growth over the run
  std::size_t booked = 0;   // the claims' held weights + the song's bytes
  GenerateAudioStage::SongBytes song;
  double stop_s = -1;
};

// `stop_at_step` > 0: pause the run once the first sample has finished
// that many Euler steps.
Run
run_(const std::string& mp, int sounds, int steps, int stop_at_step = 0)
{
  Run r;
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return r; }
  Pipeline pl("moss-sfx-stage", &sess);
  auto src_u = std::make_unique<SfxSource>(
      &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
  src_u->prompt = obj_(
      {{"caption", FlexData::make_string("a wooden door slams shut")},
       {"duration", FlexData::make_real(kSeconds)},
       {"seed", FlexData::make_int(7)},
       {"ode_steps", FlexData::make_int(steps)}});
  src_u->n = sounds;
  src_u->allocate_oports(1);
  auto* src = pl.insert_stage(std::move(src_u));
  auto* gen = static_cast<GenerateAudioStage*>(pl.insert_stage(
      std::make_unique<GenerateAudioStage>(
          &sess, "gen", std::vector<InEdge>{{src, 0}},
          obj_({{"hf_dir", FlexData::make_string(mp)}}))));
  auto* dec = static_cast<AudioVaeDecodeStage*>(pl.insert_stage(
      std::make_unique<AudioVaeDecodeStage>(
          &sess, "dec", std::vector<InEdge>{{gen, 0}},
          obj_({{"hf_dir", FlexData::make_string(mp)}}))));
  auto* pcm = static_cast<SfxPcm*>(pl.insert_stage(
      std::make_unique<SfxPcm>(&sess, "pcm",
                               std::vector<InEdge>{{dec, 0}},
                               FlexData::make_object())));
  DevicePeak peak(mc);
  PipelineRuntime rt(&pl, &sess);
  r.launched = rt.launch();
  if (r.launched) {
    if (stop_at_step > 0) {
      for (int i = 0; i < 6000 && gen->moss_steps_done() < stop_at_step;
           ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      const auto t0 = std::chrono::steady_clock::now();
      rt.pause();
      const bool idle = rt.wait_idle(120000);
      r.stop_s = idle ? std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count()
                      : 1e9;
    } else {
      rt.wait_idle();
    }
  }
  for (const auto* st : {static_cast<const Stage*>(gen),
                         static_cast<const Stage*>(dec)}) {
    for (const ResourceClaim& c : st->declare_resources()) {
      if (c.kind == model_memory::kWeightsKind) {
        r.booked += (std::size_t)bag::integer(
            c.extra, model_memory::kClaimHeldBytes, 0);
      }
    }
  }
  r.song = gen->planned_song_bytes();
  r.swaps = gen->moss_swaps_for_test();
  // Device memory only: the PCM is host memory.
  r.booked += r.swaps ? std::max(r.song.held, r.song.flow)
                      : r.song.held + r.song.flow;
  r.booked += r.song.decode;
  rt.stop();
  r.grown = peak.stop();
  r.songs = gen->songs_emitted();
  r.clips = pcm->clips;
  r.rate = pcm->rate;
  return r;
}

bool
finite_nonzero_(const std::vector<float>& v)
{
  double e = 0.0;
  for (float x : v) {
    if (!std::isfinite(x)) { return false; }
    e += (double)x * x;
  }
  return e > 0.0;
}

}  // namespace

// Two sound effects in one process, each arm: both models held, and the
// two taking turns (released and loaded again for the second). Every
// clip the same samples -- the same request, tuners pinned -- and the
// run's growth within what its claims book.
TEST(moss_sfx_stage, a_second_sound_is_the_first)
{
  const std::string mp = env_("VPIPE_MOSS_SFX_TEST_MODEL_PATH");
  if (mp.empty()) { return; }
  setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  setenv("VPIPE_QWEN_PREFILL_AUTOTUNE", "0", 1);
  std::vector<float> first;
  for (const char* swap : {"0", "1"}) {
    setenv("VPIPE_MOSS_SFX_SWAP", swap, 1);
    const Run r = run_(mp, 2, 4);
    unsetenv("VPIPE_MOSS_SFX_SWAP");
    std::printf("[moss-sfx-stage] swap %s: launched %d, %llu sound(s), "
                "%zu clip(s) at %d Hz; grew %.1f MB, booked %.1f MB "
                "(text %.1f, flow %.1f, decode %.1f)\n",
                swap, (int)r.launched, (unsigned long long)r.songs,
                r.clips.size(), r.rate, r.grown / 1e6, r.booked / 1e6,
                r.song.held / 1e6, r.song.flow / 1e6, r.song.decode / 1e6);
    EXPECT_TRUE(r.launched && r.songs == 2 && r.clips.size() == 2);
    EXPECT_TRUE(r.swaps == (swap[0] == '1'));
    EXPECT_TRUE(r.rate == moss_sfx::kSampleRate);
    EXPECT_TRUE(r.grown <= r.booked);
    if (r.clips.size() != 2) { continue; }
    const std::size_t want = (std::size_t)moss_sfx::pcm_samples(kSeconds);
    EXPECT_TRUE(r.clips[0].size() == want && r.clips[1].size() == want);
    EXPECT_TRUE(finite_nonzero_(r.clips[0]));
    EXPECT_TRUE(r.clips[0] == r.clips[1]);
    if (first.empty()) {
      first = r.clips[0];
    } else {
      EXPECT_TRUE(r.clips[0] == first);
    }
  }
}

// A stop mid-sample: the stage writes no sound, and the run is idle
// within a step or so of the request (the sample checks between steps).
TEST(moss_sfx_stage, a_stopped_sound_ends_cleanly)
{
  const std::string mp = env_("VPIPE_MOSS_SFX_TEST_MODEL_PATH");
  if (mp.empty()) { return; }
  const Run r = run_(mp, 1, 40, 2);
  std::printf("[moss-sfx-stage] stopped: launched %d, stop took %.2f s, "
              "%llu sound(s), %zu clip(s)\n",
              (int)r.launched, r.stop_s, (unsigned long long)r.songs,
              r.clips.size());
  EXPECT_TRUE(r.launched);
  EXPECT_TRUE(r.stop_s >= 0.0 && r.stop_s < 30.0);
  EXPECT_TRUE(r.songs == 0 && r.clips.empty());
}
