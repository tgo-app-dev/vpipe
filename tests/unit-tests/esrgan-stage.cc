// esrgan-upscale through a pipeline: two pictures larger than a tile, one
// after the other in one run. The second is the first byte for byte, the
// tiled picture is close to the whole-picture forward, and what the run
// grew -- on the device and on the host heap -- is within what the stage
// books. Then a picture too large for a (simulated) small box is dropped
// and the next one delivered. Needs VPIPE_ESRGAN_TEST_MODEL_PATH.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "generative-models/esrgan/metal-esrgan.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/weight-set.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/esrgan-upscale-stage.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

#include <malloc/malloc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

std::size_t
heap_()
{
  malloc_statistics_t st{};
  malloc_zone_statistics(nullptr, &st);
  return (std::size_t)st.size_in_use;
}

// A sampled peak above a base: the device's allocation or the heap's.
class Peak {
public:
  template <class F>
  explicit Peak(F read) : _read(read), _base(read()), _peak(_base)
  {
    _t = std::thread([this] {
      while (!_done.load()) {
        const std::size_t a = _read();
        if (a > _peak.load()) { _peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
  }
  ~Peak() { stop(); }
  std::size_t stop()
  {
    if (!_done.exchange(true)) {
      _t.join();
      const std::size_t a = _read();
      if (a > _peak.load()) { _peak.store(a); }
    }
    return _peak.load() - _base;
  }

private:
  std::function<std::size_t()> _read;
  std::size_t                  _base;
  std::atomic<std::size_t>     _peak;
  std::atomic<bool>            _done{false};
  std::thread                  _t;
};

// A deterministic picture: smooth gradients and a few hard edges.
std::vector<std::uint8_t>
picture_(int h, int w)
{
  std::vector<std::uint8_t> p((std::size_t)3 * h * w);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        int v = (x * (c + 1) * 3 + y * (3 - c) * 2) % 256;
        if (((x / 37) + (y / 29)) % 3 == 0) { v = 255 - v; }
        p[((std::size_t)c * h + y) * w + x] = (std::uint8_t)v;
      }
    }
  }
  return p;
}

// One u8 picture a beat, each of the sizes in turn.
class PicSource : public TypedStage<PicSource> {
public:
  static constexpr const char* kTypeName = "ut-esrgan-source";
  using TypedStage::TypedStage;

  std::vector<std::pair<int, int>> sizes;   // (h, w)

  Job
  process(RuntimeContext& ctx) override
  {
    for (const auto& [h, w] : sizes) {
      const std::vector<std::uint8_t> p = picture_(h, w);
      auto t = std::make_unique<TensorBeatPayload>();
      t->dtype = TensorBeat::DType::U8;
      t->shape = {3, (std::int64_t)h, (std::int64_t)w};
      t->resize_contiguous(p.size());
      std::memcpy(t->as_u8(), p.data(), p.size());
      co_await ctx.write(0, std::move(t));
    }
    ctx.signal_done();
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class PicTap : public TypedStage<PicTap> {
public:
  static constexpr const char* kTypeName = "ut-esrgan-tap";
  using TypedStage::TypedStage;

  struct Pic {
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> u8;
  };
  std::vector<Pic> pics;

  Job
  process(RuntimeContext& ctx) override
  {
    auto b = co_await ctx.read(0);
    if (!b) { ctx.signal_done(); co_return; }
    const auto* t = dynamic_cast<const TensorBeatPayload*>(b.get());
    if (t == nullptr || t->dtype != TensorBeat::DType::U8) { co_return; }
    Pic p;
    p.shape = t->shape;
    std::size_t n = 1;
    for (auto d : t->shape) { n *= (std::size_t)d; }
    p.u8.assign(t->as_u8(), t->as_u8() + n);
    pics.push_back(std::move(p));
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

constexpr int kTile = 128;

struct Run {
  bool launched = false;
  std::vector<PicTap::Pic> pics;
  std::size_t dev_grew = 0, heap_grew = 0;
  std::size_t weights_booked = 0;   // the claim's held bytes
  // What the plan still counts for the stage after the stream: weights
  // and arena, both withdrawn at its end.
  std::size_t weights_after = 0, arena_after = 0;
  int loads = 0;
};

Run
run_(const std::string& model, const std::vector<std::pair<int, int>>& sz,
     int scale_guess)
{
  Run r;
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return r; }
  Pipeline pl("esrgan-stage", &sess);
  auto src_u = std::make_unique<PicSource>(
      &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
  src_u->sizes = sz;
  src_u->allocate_oports(1);
  auto* src = pl.insert_stage(std::move(src_u));
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(model));
  cfg.as_object().insert_or_assign("tile", FlexData::make_int(kTile));
  cfg.as_object().insert_or_assign("autotune", FlexData::make_bool(false));
  auto* esr = static_cast<EsrganUpscaleStage*>(pl.insert_stage(
      std::make_unique<EsrganUpscaleStage>(
          &sess, "esr", std::vector<InEdge>{{src, 0}}, std::move(cfg))));
  auto* tap = static_cast<PicTap*>(pl.insert_stage(
      std::make_unique<PicTap>(&sess, "tap", std::vector<InEdge>{{esr, 0}},
                               FlexData::make_object())));
  // Drain the allocator's cached blocks of every canvas size the run will
  // ask for: a cached freed block up to twice a request's size serves it
  // and is counted whole (see kandinsky_image_sr's heap test).
  std::vector<void*> decoys;
  for (const auto& [h, w] : sz) {
    const std::size_t oh = (std::size_t)h * scale_guess;
    const std::size_t ow = (std::size_t)w * scale_guess;
    for (std::size_t bytes :
         {(std::size_t)3 * h * w * 4, 3 * oh * ow * 4, oh * ow * 4,
          3 * oh * ow, (std::size_t)3 * kTile * kTile * 4,
          (std::size_t)3 * kTile * kTile * scale_guess * scale_guess * 4}) {
      for (int i = 0; i < 64; ++i) {
        const std::size_t a = heap_();
        decoys.push_back(std::malloc(bytes));
        if (heap_() - a <= bytes + 16384) { break; }
      }
    }
  }
  // Build the GPU's pipelines first: a first dispatch at a geometry
  // compiles ~1 MB of them on matrix cores, held by no buffer the stage
  // could book. A throwaway model, gone before the baseline.
  {
    EsrganAccel accel;
    accel.autotune = false;
    std::string err;
    auto warm = MetalEsrgan::load(
        WeightSet::open(MetalEsrgan::resolve_file(model), nullptr), mc,
        accel, &err);
    if (warm && warm->prepare(kTile, kTile, &err)) {
      std::vector<float> a((std::size_t)3 * kTile * kTile, 0.5f);
      std::vector<float> b(a.size() * scale_guess * scale_guess);
      (void)warm->forward(a.data(), kTile, kTile, b.data(), &err);
    }
  }
  Peak dev([mc] { return mc->memory_budget().allocated; });
  Peak heap([] { return heap_(); });
  PipelineRuntime rt(&pl, &sess);
  r.launched = rt.launch();
  if (r.launched) {
    // The arena's last revision is read before the end of stream
    // withdraws nothing it books (the scratch stays stated).
    rt.wait_idle();
  }
  if (auto* mgr = sess.generative_model_manager()) {
    r.weights_after =
        mgr->planned_weight_bytes(MetalEsrgan::resolve_file(model));
    r.arena_after = mgr->declared_scratch("esrgan-upscale:esr");
  }
  for (const ResourceClaim& c : esr->declare_resources()) {
    if (c.kind == model_memory::kWeightsKind) {
      r.weights_booked += (std::size_t)bag::integer(
          c.extra, model_memory::kClaimHeldBytes, 0);
    }
  }
  r.loads = esr->loads();
  rt.stop();
  r.dev_grew = dev.stop();
  r.heap_grew = heap.stop();
  for (void* d : decoys) { std::free(d); }
  r.pics = tap->pics;
  return r;
}

}  // namespace

// Two pictures larger than a 128 px tile (edge windows partial), one run.
TEST(esrgan_stage, two_pictures_hold_what_they_book)
{
  const std::string model = env_("VPIPE_ESRGAN_TEST_MODEL_PATH");
  if (model.empty()) { return; }
  const int H = 220, W = 300;
  EsrganArch arch;
  std::string err;
  const std::string file = MetalEsrgan::resolve_file(model);
  ASSERT_TRUE(MetalEsrgan::read_arch(file, &arch, &err));
  const int S = arch.scale;
  const Run r = run_(model, {{H, W}, {H, W}}, S);
  const std::size_t dev_scratch =
      MetalEsrgan::plan_scratch_bytes(arch, kTile, kTile, -1);
  // u8 in, so u8 out ("auto").
  const std::size_t host_booked = (std::size_t)
      EsrganUpscaleStage::host_bytes(H, W, S, kTile, false);
  std::printf("[esrgan-stage] %dx%d x%d twice: launched %d, %d load(s), "
              "%zu picture(s); device grew %.2f MB against %.2f booked "
              "(weights %.2f + scratch %.2f); heap grew %.2f MB against "
              "%.2f booked\n", W, H, S, (int)r.launched, r.loads,
              r.pics.size(), r.dev_grew / 1048576.0,
              (r.weights_booked + dev_scratch) / 1048576.0,
              r.weights_booked / 1048576.0, dev_scratch / 1048576.0,
              r.heap_grew / 1048576.0, host_booked / 1048576.0);
  EXPECT_TRUE(r.launched && r.loads == 1);
  ASSERT_TRUE(r.pics.size() == 2);
  if (r.pics.size() != 2) { return; }
  const std::vector<std::int64_t> want = {3, (std::int64_t)H * S,
                                          (std::int64_t)W * S};
  EXPECT_TRUE(r.pics[0].shape == want && r.pics[1].shape == want);
  EXPECT_TRUE(r.pics[0].u8 == r.pics[1].u8);
  EXPECT_TRUE(r.dev_grew <= r.weights_booked + dev_scratch);
  std::printf("[esrgan-stage] after the stream: weights %.2f MB, arena "
              "%.2f MB\n", r.weights_after / 1048576.0,
              r.arena_after / 1048576.0);
  EXPECT_TRUE(r.weights_after == 0 && r.arena_after == 0);
  // The heap also carries what this stage does not book: the source's
  // two input beats, the tap's copies of both outputs, and the
  // pipeline's own bookkeeping (2 MB).
  const std::size_t others = (std::size_t)2 * 3 * H * W +
                             (std::size_t)2 * 3 * H * S * W * S;
  EXPECT_TRUE(r.heap_grew <= host_booked + others + (2u << 20));

  // The tiles against one forward over the whole picture.
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  EsrganAccel accel;
  accel.autotune = false;
  auto net = MetalEsrgan::load(WeightSet::open(file, nullptr), mc, accel,
                               &err);
  ASSERT_TRUE(net != nullptr);
  if (!net) { return; }
  ASSERT_TRUE(net->prepare(H, W, &err));
  const std::vector<std::uint8_t> p = picture_(H, W);
  std::vector<float> in(p.size());
  for (std::size_t i = 0; i < p.size(); ++i) { in[i] = p[i] / 255.0f; }
  std::vector<float> out((std::size_t)3 * H * S * W * S);
  ASSERT_TRUE(net->forward(in.data(), H, W, out.data(), &err));
  double se = 0.0, bias = 0.0;
  int worst = 0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    const float v = std::min(std::max(out[i], 0.0f), 1.0f);
    const int q = (int)std::lround(v * 255.0f);
    const int d = std::abs(q - (int)r.pics[0].u8[i]);
    worst = std::max(worst, d);
    se += (double)d * d;
    bias += (double)r.pics[0].u8[i] - (double)v * 255.0;
  }
  const double mse = se / (double)out.size();
  const double psnr =
      mse > 0 ? 10.0 * std::log10(255.0 * 255.0 / mse) : 99.0;
  bias /= (double)out.size();
  std::printf("[esrgan-stage] tiles vs whole: PSNR %.2f dB, worst %d "
              "levels, bias %.3f\n", psnr, worst, bias);
  EXPECT_TRUE(psnr > 35.0);
  // Rounded, not truncated (which reads -0.5).
  EXPECT_TRUE(std::fabs(bias) < 0.1);
}

// A picture whose canvas does not fit the box is dropped, said, and the
// next one delivered.
TEST(esrgan_stage, a_picture_too_large_is_dropped)
{
  const std::string model = env_("VPIPE_ESRGAN_TEST_MODEL_PATH");
  if (model.empty()) { return; }
  EsrganArch arch;
  std::string err;
  ASSERT_TRUE(MetalEsrgan::read_arch(MetalEsrgan::resolve_file(model),
                                     &arch, &err));
  // A 2000^2 picture at x4 is ~1.3 GB of canvas; a 1 GB box holds the
  // model and its window but not that.
  setenv("VPIPE_RAM_LIMIT_MB", "1024", 1);
  const Run r = run_(model, {{2000, 2000}, {96, 80}}, arch.scale);
  unsetenv("VPIPE_RAM_LIMIT_MB");
  std::printf("[esrgan-stage] too large: launched %d, %zu picture(s)\n",
              (int)r.launched, r.pics.size());
  EXPECT_TRUE(r.launched);
  ASSERT_TRUE(r.pics.size() == 1);
  if (r.pics.size() != 1) { return; }
  const std::vector<std::int64_t> want = {
      3, (std::int64_t)96 * arch.scale, (std::int64_t)80 * arch.scale};
  EXPECT_TRUE(r.pics[0].shape == want);
}

// Its report, and Stop. Three pictures of 64 windows: the host's progress
// lists "esrgan upscale" counted in windows, and a stop asked for then
// ends the run inside that picture -- none written, the ones behind it let
// go with no report of their own.
TEST(esrgan_stage, reports_its_windows_and_stops_between_them)
{
  const std::string model = env_("VPIPE_ESRGAN_TEST_MODEL_PATH");
  if (model.empty()) { return; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  Pipeline pl("esrgan-stop", &sess);
  auto src_u = std::make_unique<PicSource>(
      &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
  src_u->sizes = {{900, 900}, {900, 900}, {900, 900}};
  src_u->allocate_oports(1);
  auto* src = pl.insert_stage(std::move(src_u));
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(model));
  cfg.as_object().insert_or_assign("tile", FlexData::make_int(kTile));
  cfg.as_object().insert_or_assign("autotune", FlexData::make_bool(false));
  auto* esr = pl.insert_stage(std::make_unique<EsrganUpscaleStage>(
      &sess, "esr", std::vector<InEdge>{{src, 0}}, std::move(cfg)));
  auto* tap = static_cast<PicTap*>(pl.insert_stage(
      std::make_unique<PicTap>(&sess, "tap", std::vector<InEdge>{{esr, 0}},
                               FlexData::make_object())));
  // The report as a host reads it: {done, total, id}, or zeros.
  struct Seen { std::uint64_t done = 0, total = 0, id = 0; };
  auto read = [&sess]() {
    Seen s;
    for (const auto& i : sess.ui_delegate().progress_snapshot()) {
      if (i.desc == "esrgan upscale") { s = {i.done, i.total, i.id}; }
    }
    return s;
  };
  PipelineRuntime rt(&pl, &sess);
  ASSERT_TRUE(rt.launch());
  Seen at;
  const auto t0 = std::chrono::steady_clock::now();
  auto secs = [&t0] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         t0).count();
  };
  while (at.done < 2 && secs() < 60.0) {
    at = read();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  // How far it gets once asked: a stop left to the picture's end would be
  // seen at its last windows.
  std::atomic<bool> over{false};
  std::uint64_t last = at.done;
  std::thread watch([&] {
    while (!over.load()) {
      last = std::max(last, read().done);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  const double asked = secs();
  rt.stop();
  const double took = secs() - asked;
  over.store(true);
  watch.join();
  std::printf("[esrgan-stage] stop at window %llu of %llu: at %llu after "
              "%.0f ms, %zu picture(s) out, report %s\n",
              (unsigned long long)at.done, (unsigned long long)at.total,
              (unsigned long long)last, took * 1000.0, tap->pics.size(),
              read().id == 0 ? "closed" : "OPEN");
  EXPECT_TRUE(at.total == 64 && at.done >= 2 && at.done < at.total);
  EXPECT_TRUE(last < at.total / 2);
  EXPECT_TRUE(tap->pics.empty() && read().id == 0);
}
