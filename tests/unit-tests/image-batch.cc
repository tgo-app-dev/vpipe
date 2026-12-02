// image-batch.cc -- generate-image's BATCHES (`batch_size`, `batch_mode`).
//
// One input beat makes N pictures, each the generation a chrono-driven
// run would make: picture b takes the seed of generation g + b. SERIAL
// makes them one after another; PARALLEL steps them together (every
// picture's step i before step i + 1), sharing the DiT, so each picture is
// the generation its seed would have made alone -- what the Z-Image tier
// holds byte for byte. `stop_images` stops pictures of the running batch;
// a stopped one comes out as a `batch_stopped` marker vae-decode paints
// all zero, so the batch keeps its count and order.
//
// Tiers:
//   image_pictures.*    the stepping helper, no model
//   image_batch.*       a stub family (no model): count, seeds, tags,
//                       stops, the commands, vae-decode's zero picture
//   image_batch_zimage.*  VPIPE_Z_IMAGE_TEST_MODEL_PATH (a Z-Image root):
//                       parallel == serial byte for byte, a stopped
//                       picture, the preview mosaic, the plan's booking
//                       (+ VPIPE_Z_IMAGE_PREVIEW_TAE, a taef1, for the
//                       mosaic)
//
//   vpipe_test --filter 'image_*'

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/flex-data.h"
#include "common/perf-event.h"
#include "common/perf-flops.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/image-model-registry.h"
#include "generative-models/vae-model-registry.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/stage-command.h"
#include "pipeline/typed-stage.h"
#include "stages/generate-image-stage.h"
#include "stages/image-pictures.h"
#include "stages/latent-preview.h"
#include "stages/model-memory.h"
#include "stages/vae-decode-stage.h"

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "generative-models/z-image/metal-z-image-transformer.h"
#endif

#include <malloc/malloc.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace vpipe;

namespace {

// minitest's ASSERT_TRUE does NOT abort the test.
#define IB_REQUIRE(cond)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      report_expect_true_failure(#cond, __FILE__, __LINE__);               \
      return;                                                              \
    }                                                                      \
  } while (0)

}  // namespace

// ---- the stepping helper ------------------------------------------------

// Step i of every live picture, in picture order, then step i + 1; a
// picture stopped mid-way is passed over from its next step on.
TEST(image_pictures, steps_every_picture_before_the_next_step)
{
  ImagePictures p;
  p.seeds = {10, 11, 12};
  std::vector<int> stopped(3, 0);
  p.live = [&](int b) { return stopped[(std::size_t)b] == 0; };
  std::vector<std::pair<int, int>> ran;   // (step, picture)
  std::vector<std::pair<int, int>> at;
  p.at_step = [&](int s, int n) { at.emplace_back(s, n); };
  std::vector<int> done;
  const bool ok = p.step(1, 4, [&](int b, int i) {
    ran.emplace_back(i, b);
    if (i == 2 && b == 0) { stopped[1] = 1; }   // stop picture 1 mid-step
    return true;
  }, [&](int i) { done.push_back(i); });
  EXPECT_TRUE(ok);
  const std::vector<std::pair<int, int>> want = {
      {1, 0}, {1, 1}, {1, 2}, {2, 0}, {2, 2}, {3, 0}, {3, 2}};
  EXPECT_TRUE(ran == want);
  EXPECT_TRUE(done == std::vector<int>({1, 2, 3}));
  EXPECT_TRUE(at == (std::vector<std::pair<int, int>>{{1, 3}, {2, 3},
                                                      {3, 3}}));
  // Results: the stopped picture's is EMPTY, the others unpacked.
  const std::vector<std::vector<float>> xs = {{1.f}, {2.f}, {3.f}};
  const auto r = p.results(xs, [](const std::vector<float>& v) {
    return std::vector<float>{v[0] * 10.f};
  });
  IB_REQUIRE(r.size() == 3);
  EXPECT_TRUE(r[0] == std::vector<float>({10.f}));
  EXPECT_TRUE(r[1].empty());
  EXPECT_TRUE(r[2] == std::vector<float>({30.f}));
  // A fault ends the generation at once.
  int calls = 0;
  EXPECT_FALSE(p.step(0, 3, [&](int, int) { return ++calls < 2; },
                      [](int) {}));
  EXPECT_TRUE(calls == 2);
}

// ---- the stage, on a stub family ----------------------------------------

namespace {

const char* const kMarker = "ut-image-batch.marker";

bool
marked_(const std::string& root)
{
  std::error_code ec;
  return std::filesystem::exists(std::filesystem::path(root) / kMarker, ec);
}

// What the stub saw, and what it does while it "denoises".
struct Hooks {
  std::mutex mu;
  std::vector<std::uint64_t> seeds;
  // Called inside generate(); false makes the generation report a cancel.
  std::function<bool(const genai::ImageGenRequest&)> during;
};
Hooks g_hooks;

class StubGenerator : public genai::ImageGenerator {
public:
  int latent_channels() const override { return 4; }
  int spatial_compression() const override { return 8; }
  bool
  generate(const genai::ImageGenRequest& req,
           genai::ImageGenResult* out) override
  {
    {
      std::lock_guard<std::mutex> g(g_hooks.mu);
      g_hooks.seeds.push_back(req.seed);
    }
    if (g_hooks.during && !g_hooks.during(req)) { return false; }
    const int h = req.height / 8, w = req.width / 8;
    // The seed IS the picture: every value carries it.
    out->latent.assign((std::size_t)4 * h * w, (float)req.seed);
    out->shape = {4, h, w};
    return true;
  }
};

class StubImageFamily : public genai::ImageModelFamily {
public:
  std::string_view tag() const noexcept override { return "ut-image-batch"; }
  bool
  claims(const std::string& root, const std::string&) const override
  {
    return marked_(root);
  }
  std::unique_ptr<genai::ImageGenerator>
  load(const genai::ImageModelCreateArgs&) override
  {
    return std::make_unique<StubGenerator>();
  }
};

class StubDecoder : public genai::VaeDecoder {
public:
  int latent_channels() const override { return 4; }
  int spatial_compression() const override { return 8; }
  bool
  decode(const genai::VaeDecodeRequest&, const genai::VaeFrameSink&,
         std::string* err) override
  {
    if (err != nullptr) { *err = "the stub decodes nothing"; }
    return false;
  }
};

class StubVaeFamily : public genai::VaeModelFamily {
public:
  std::string_view tag() const noexcept override { return "ut-image-batch"; }
  bool
  claims(const std::string& root, const std::string&,
         const std::string&) const override
  {
    return marked_(root);
  }
  std::unique_ptr<genai::VaeDecoder>
  load_decoder(const genai::VaeModelCreateArgs&) override
  {
    return std::make_unique<StubDecoder>();
  }
};

void
register_()
{
  static const bool once = [] {
    genai::ImageModelRegistry::get().add(std::make_unique<StubImageFamily>());
    genai::VaeModelRegistry::get().add(std::make_unique<StubVaeFamily>());
    return true;
  }();
  (void)once;
}

std::filesystem::path
root_()
{
  const auto root =
      std::filesystem::temp_directory_path() / "vpipe-ut-image-batch";
  std::filesystem::create_directories(root);
  std::ofstream(root / kMarker) << "x";
  return root;
}

// Sends its beats, then ends its stream.
class Beats : public TypedStage<Beats> {
public:
  static constexpr const char* kTypeName = "ut-image-batch-src";
  using TypedStage::TypedStage;
  std::vector<std::unique_ptr<BeatPayloadIntf>> beats;
  std::size_t next = 0;
  Job
  process(RuntimeContext& ctx) override
  {
    if (next < beats.size()) {
      co_await ctx.write(0, std::move(beats[next++]));
      co_return;
    }
    ctx.signal_done();
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {{.name = "out", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class Sink : public TypedStage<Sink> {
public:
  static constexpr const char* kTypeName = "ut-image-batch-sink";
  using TypedStage::TypedStage;
  std::mutex mu;
  std::vector<std::unique_ptr<TensorBeatPayload>> captured;
  Job
  process(RuntimeContext& ctx) override
  {
    auto p = co_await ctx.read(0);
    if (!p) { ctx.signal_done(); co_return; }
    if (auto* t = dynamic_cast<TensorBeatPayload*>(p.get())) {
      p.release();
      std::lock_guard<std::mutex> g(mu);
      captured.emplace_back(t);
    }
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

std::unique_ptr<TensorBeatPayload>
cond_beat_(int rows, int dim, TensorBeat::DType dt, unsigned seed)
{
  auto c = std::make_unique<TensorBeatPayload>();
  c->dtype = dt;
  c->shape = {rows, dim};
  c->resize_contiguous((std::size_t)rows * dim);
  auto* d = reinterpret_cast<std::uint16_t*>(c->as_u8());
  unsigned st = seed;
  for (std::size_t i = 0; i < (std::size_t)rows * dim; ++i) {
    st = st * 1664525u + 1013904223u;
    const float v = ((float)((st >> 8) & 0xffff) / 32768.0f - 1.0f) * 0.5f;
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    d[i] = (std::uint16_t)(u >> 16);       // bf16
  }
  return c;
}

struct Run {
  std::vector<std::unique_ptr<TensorBeatPayload>> latents;
  std::vector<std::unique_ptr<TensorBeatPayload>> previews;
};

// One generate-image fed `beats` on its conditioning port (and `mcfg` on
// its model_config port), its latents -- and with `previews`, its preview
// port -- collected. `during_run` runs on a thread of its own while the
// pipeline runs, handed the stage.
Run
run_(Session& sess, std::vector<std::unique_ptr<BeatPayloadIntf>> beats,
     FlexData cfg, const FlexData* mcfg = nullptr, bool previews = false,
     const std::function<void(Stage&)>& during_run = {},
     Stage** stage_out = nullptr)
{
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto su = std::make_unique<Beats>(&sess, "src", std::vector<InEdge>{},
                                    FlexData::make_object());
  su->beats = std::move(beats);
  su->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(su));
  Stage* cfgsrc = nullptr;
  if (mcfg != nullptr) {
    auto cs = std::make_unique<Beats>(&sess, "mcfg", std::vector<InEdge>{},
                                      FlexData::make_object());
    auto fb = std::make_unique<FlexDataPayload>();
    fb->data = *mcfg;
    cs->beats.push_back(std::move(fb));
    cs->allocate_oports(1);
    cfgsrc = pl->insert_stage(std::move(cs));
  }
  std::vector<InEdge> in(9, InEdge{nullptr, 0});
  in[0] = {src, 0};
  if (cfgsrc != nullptr) { in[7] = {cfgsrc, 0}; }
  auto* gi = pl->insert_stage(std::make_unique<GenerateImageStage>(
      &sess, "gi", std::move(in), std::move(cfg)));
  auto* sink = static_cast<Sink*>(pl->insert_stage(std::make_unique<Sink>(
      &sess, "sink", std::vector<InEdge>{{gi, 0}},
      FlexData::make_object())));
  Sink* psink = nullptr;
  if (previews) {
    psink = static_cast<Sink*>(pl->insert_stage(std::make_unique<Sink>(
        &sess, "psink", std::vector<InEdge>{{gi, 2}},
        FlexData::make_object())));
  }
  if (stage_out != nullptr) { *stage_out = gi; }
  PipelineRuntime rt(pl.get(), &sess);
  Run r;
  if (rt.launch()) {
    std::thread side;
    if (during_run) { side = std::thread([&] { during_run(*gi); }); }
    rt.wait_idle();
    if (side.joinable()) { side.join(); }
    rt.stop();
  }
  r.latents = std::move(sink->captured);
  if (psink != nullptr) { r.previews = std::move(psink->captured); }
  return r;
}

FlexData
stub_cfg_(const std::filesystem::path& root, int batch, const char* mode,
          std::int64_t seed = 100)
{
  FlexData c = FlexData::make_object();
  auto o = c.as_object();
  o.insert_or_assign("hf_dir", FlexData::make_string(root.string()));
  o.insert_or_assign("width", FlexData::make_int(64));
  o.insert_or_assign("height", FlexData::make_int(48));
  o.insert_or_assign("steps", FlexData::make_int(2));
  o.insert_or_assign("seed", FlexData::make_int(seed));
  o.insert_or_assign("batch_size", FlexData::make_int(batch));
  o.insert_or_assign("batch_mode", FlexData::make_string(mode));
  return c;
}

std::int64_t
sb_int_(const TensorBeatPayload& tb, std::string_view k, std::int64_t d = -1)
{
  if (!tb.sideband.is_object()) { return d; }
  FlexData sb = tb.sideband;               // as_object() is a view: keep it
  auto o = sb.as_object();
  return o.contains(k) ? o.at(k).as_int(d) : d;
}

bool
sb_bool_(const TensorBeatPayload& tb, std::string_view k)
{
  if (!tb.sideband.is_object()) { return false; }
  FlexData sb = tb.sideband;               // as_object() is a view: keep it
  auto o = sb.as_object();
  return o.contains(k) && o.at(k).as_bool(false);
}

bool
stopped_marker_(const TensorBeatPayload& tb, int w, int h)
{
  return tb.shape == std::vector<std::int64_t>({1, 1, 1}) &&
         sb_bool_(tb, sideband::kBatchStopped) &&
         sb_int_(tb, sideband::kRefusalWidth) == w &&
         sb_int_(tb, sideband::kRefusalHeight) == h;
}

FlexData
images_(std::initializer_list<int> ks, std::int64_t batch = 0)
{
  FlexData a = FlexData::make_object();
  FlexData arr = FlexData::make_array();
  for (int k : ks) { arr.as_array().push_back(FlexData::make_int(k)); }
  a.as_object().insert_or_assign("images", std::move(arr));
  if (batch != 0) {
    a.as_object().insert_or_assign("batch", FlexData::make_int(batch));
  }
  return a;
}

}  // namespace

// ONE BEAT, N PICTURES, AS A CHRONO WOULD MAKE THEM: seeds g .. g + N - 1,
// each tagged with its place -- and a second beat's carry on from g + N.
// A parallel batch on a family whose loop is not the stage's (this stub,
// a registered family) is made serially, with the same seeds.
TEST(image_batch, one_beat_makes_n_pictures_with_chrono_seeds)
{
  register_();
  const auto root = root_();
  for (const char* mode : {"serial", "parallel"}) {
    Session sess;
    g_hooks.seeds.clear();
    g_hooks.during = {};
    std::vector<std::unique_ptr<BeatPayloadIntf>> beats;
    beats.push_back(cond_beat_(2, 8, TensorBeat::DType::Bf16, 1));
    beats.push_back(cond_beat_(2, 8, TensorBeat::DType::Bf16, 2));
    Run r = run_(sess, std::move(beats), stub_cfg_(root, 3, mode));
    IB_REQUIRE(r.latents.size() == 6);
    EXPECT_TRUE(g_hooks.seeds ==
                std::vector<std::uint64_t>({100, 101, 102, 103, 104, 105}));
    for (int i = 0; i < 6; ++i) {
      const TensorBeatPayload& tb = *r.latents[(std::size_t)i];
      EXPECT_TRUE(tb.shape == std::vector<std::int64_t>({4, 6, 8}));
      EXPECT_TRUE(tb.as_f32()[0] == (float)(100 + i));
      EXPECT_TRUE(sb_int_(tb, sideband::kBatchId) == 1 + i / 3);
      EXPECT_TRUE(sb_int_(tb, sideband::kBatchIndex) == i % 3);
      EXPECT_TRUE(sb_int_(tb, sideband::kBatchSize) == 3);
    }
  }
  // `keep`: every picture on the one seed, as a chrono run keeps it.
  {
    Session sess;
    g_hooks.seeds.clear();
    FlexData c = stub_cfg_(root, 2, "serial");
    c.as_object().insert_or_assign("seed_sequence",
                                   FlexData::make_string("keep"));
    std::vector<std::unique_ptr<BeatPayloadIntf>> beats;
    beats.push_back(cond_beat_(2, 8, TensorBeat::DType::Bf16, 1));
    Run r = run_(sess, std::move(beats), std::move(c));
    EXPECT_TRUE(r.latents.size() == 2);
    EXPECT_TRUE(g_hooks.seeds == std::vector<std::uint64_t>({100, 100}));
  }
  // A batch of one is what the stage always made: no batch keys.
  {
    Session sess;
    std::vector<std::unique_ptr<BeatPayloadIntf>> beats;
    beats.push_back(cond_beat_(2, 8, TensorBeat::DType::Bf16, 1));
    Run r = run_(sess, std::move(beats), stub_cfg_(root, 1, "serial"));
    IB_REQUIRE(r.latents.size() == 1);
    EXPECT_TRUE(sb_int_(*r.latents[0], sideband::kBatchId) == -1);
  }
  std::filesystem::remove_all(root);
}

// STOPS: one asked while picture 0 runs stops pictures 2 and 3 before they
// start (no generation at all for them), and one asked while picture 1
// runs stops IT -- each sent on as the all-zero picture's marker. A
// REGISTERED FAMILY IS NOT TOLD: its progress callback still answers true
// (the installed contract: false means the pipeline is stopping), the
// picture finishes and is replaced. The commands' refusals are said.
TEST(image_batch, stopped_pictures_come_out_as_zero_markers)
{
  register_();
  const auto root = root_();
  Session sess;
  g_hooks.seeds.clear();
  Stage* stage = nullptr;
  std::vector<std::shared_ptr<StageCommand>> cmds;
  bool told_cancel = false;
  g_hooks.during = [&](const genai::ImageGenRequest& req) {
    if (req.seed == 100) {
      // Picture 0 (of 4): stop 2 and 3 before they start; a picture out
      // of the batch, a batch that is not this one, the status.
      cmds.push_back(open_stage_command(*stage, "stop_images",
                                        images_({2, 3, 9}), {}));
      cmds.push_back(open_stage_command(*stage, "stop_images",
                                        images_({1}, 7), {}));
      cmds.push_back(open_stage_command(*stage, "batch_status",
                                        FlexData::make_object(), {}));
      return req.progress(1, 2);       // served here; picture 0 goes on
    }
    if (req.seed == 101) {
      // Picture 1 is stopped while it runs; the family goes on.
      cmds.push_back(open_stage_command(*stage, "stop_images",
                                        images_({1}, 1), {}));
      const bool on = req.progress(1, 2) && req.block_progress(1, 4);
      told_cancel = !on;
      return true;
    }
    return true;
  };
  std::vector<std::unique_ptr<BeatPayloadIntf>> beats;
  beats.push_back(cond_beat_(2, 8, TensorBeat::DType::Bf16, 1));
  Run r = run_(sess, std::move(beats), stub_cfg_(root, 4, "serial"),
               nullptr, false, {}, &stage);
  g_hooks.during = {};
  IB_REQUIRE(r.latents.size() == 4);
  // Pictures 2 and 3 never reached the family; picture 1's was not
  // cancelled.
  EXPECT_TRUE(g_hooks.seeds == std::vector<std::uint64_t>({100, 101}));
  EXPECT_FALSE(told_cancel);
  EXPECT_TRUE(r.latents[0]->shape == std::vector<std::int64_t>({4, 6, 8}));
  EXPECT_TRUE(r.latents[0]->as_f32()[0] == 100.0f);
  for (int i = 1; i < 4; ++i) {
    EXPECT_TRUE(stopped_marker_(*r.latents[(std::size_t)i], 64, 48));
    EXPECT_TRUE(sb_int_(*r.latents[(std::size_t)i], sideband::kBatchIndex) ==
                i);
  }
  IB_REQUIRE(cmds.size() == 4);
  // {2, 3, 9}: 2 and 3 stopped, 9 refused.
  EXPECT_TRUE(cmds[0]->wait(3000) == CommandState::Replied);
  {
    const FlexData res = cmds[0]->result();
    FlexData rr = res;
    auto o = rr.as_object();
    FlexData stopped = o.at("stopped");
    FlexData refused = o.at("refused");
    EXPECT_TRUE(stopped.as_array().size() == 2);
    EXPECT_TRUE(refused.as_array().size() == 1 &&
                refused.as_array().at(0).as_int(0) == 9);
    EXPECT_TRUE(o.at("batch").as_int(0) == 1);
  }
  // A batch that is not the running one: refused, by name.
  EXPECT_TRUE(cmds[1]->wait(3000) == CommandState::Failed);
  EXPECT_TRUE(cmds[1]->error().find("batch 7 is not running") !=
              std::string::npos);
  // The status: four pictures, their seeds, the stops so far.
  EXPECT_TRUE(cmds[2]->wait(3000) == CommandState::Replied);
  {
    FlexData rr = cmds[2]->result();
    auto o = rr.as_object();
    EXPECT_TRUE(o.at("batch_size").as_int(0) == 4);
    EXPECT_TRUE(o.at("running").as_bool(false));
    EXPECT_TRUE(o.at("mode").as_string("") == "serial");
    FlexData seeds = o.at("seeds");
    EXPECT_TRUE(seeds.as_array().size() == 4 &&
                seeds.as_array().at(3).as_uint(0) == 103);
  }
  EXPECT_TRUE(cmds[3]->wait(3000) == CommandState::Replied);
  std::filesystem::remove_all(root);
}

// A STOP FOR A BATCH THAT HAS ENDED is refused, never applied to the next
// one -- even one asked between the two, answered when the next begins.
TEST(image_batch, a_stop_for_an_ended_batch_is_refused)
{
  register_();
  const auto root = root_();
  Session sess;
  g_hooks.seeds.clear();
  Stage* stage = nullptr;
  std::vector<std::shared_ptr<StageCommand>> cmds;
  g_hooks.during = [&](const genai::ImageGenRequest& req) {
    if (req.seed == 102) {         // batch 2's first picture
      cmds.push_back(open_stage_command(*stage, "stop_images",
                                        images_({1}, 1), {}));
      return req.progress(1, 2);
    }
    return true;
  };
  std::vector<std::unique_ptr<BeatPayloadIntf>> beats;
  beats.push_back(cond_beat_(2, 8, TensorBeat::DType::Bf16, 1));
  beats.push_back(cond_beat_(2, 8, TensorBeat::DType::Bf16, 2));
  Run r = run_(sess, std::move(beats), stub_cfg_(root, 2, "serial"),
               nullptr, false, {}, &stage);
  g_hooks.during = {};
  IB_REQUIRE(r.latents.size() == 4);
  for (const auto& l : r.latents) {
    EXPECT_TRUE(l->shape == std::vector<std::int64_t>({4, 6, 8}));
  }
  IB_REQUIRE(cmds.size() == 1);
  EXPECT_TRUE(cmds[0]->wait(3000) == CommandState::Failed);
  EXPECT_TRUE(cmds[0]->error().find("batch 1 is not running (batch 2 is)") !=
              std::string::npos);
  std::filesystem::remove_all(root);
}

// vae-decode paints a stopped picture's marker ALL ZERO at the size it
// carries (non-square, so a transposed h/w fails), decoding nothing, and
// keeps the picture's place in its batch.
TEST(image_batch, vae_decode_paints_a_stopped_picture_zero)
{
  register_();
  const auto root = root_();
  Session sess;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto su = std::make_unique<Beats>(&sess, "src", std::vector<InEdge>{},
                                    FlexData::make_object());
  {
    auto m = std::make_unique<TensorBeatPayload>();
    m->dtype = TensorBeat::DType::F32;
    m->shape = {1, 1, 1};
    m->resize_contiguous(1);
    m->as_f32()[0] = 0.0f;
    FlexData sb = FlexData::make_object();
    auto o = sb.as_object();
    o.insert_or_assign(sideband::kBatchStopped, FlexData::make_bool(true));
    o.insert_or_assign(sideband::kRefusalHeight, FlexData::make_int(48));
    o.insert_or_assign(sideband::kRefusalWidth, FlexData::make_int(64));
    o.insert_or_assign(sideband::kBatchIndex, FlexData::make_int(2));
    o.insert_or_assign(sideband::kBatchSize, FlexData::make_int(4));
    m->sideband = std::move(sb);
    su->beats.push_back(std::move(m));
  }
  su->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(su));
  FlexData c = FlexData::make_object();
  c.as_object().insert_or_assign("hf_dir",
                                 FlexData::make_string(root.string()));
  auto* vae = pl->insert_stage(std::make_unique<VaeDecodeStage>(
      &sess, "vae", std::vector<InEdge>{{src, 0}}, std::move(c)));
  auto* sink = static_cast<Sink*>(pl->insert_stage(std::make_unique<Sink>(
      &sess, "sink", std::vector<InEdge>{{vae, 0}},
      FlexData::make_object())));
  PipelineRuntime rt(pl.get(), &sess);
  if (rt.launch()) {
    rt.wait_idle();
    rt.stop();
  }
  std::filesystem::remove_all(root);
  IB_REQUIRE(sink->captured.size() == 1);
  const TensorBeatPayload& tb = *sink->captured[0];
  IB_REQUIRE(tb.dtype == TensorBeat::DType::U8);
  EXPECT_TRUE(tb.shape == std::vector<std::int64_t>({3, 48, 64}));
  const auto px = tb.materialize_contiguous();
  bool zero = px.size() == (std::size_t)3 * 48 * 64;
  for (const auto b : px) {
    if (b != 0) { zero = false; break; }
  }
  EXPECT_TRUE(zero);
  EXPECT_TRUE(sb_int_(tb, sideband::kBatchIndex) == 2);
}

// ---- the real thing: Z-Image ------------------------------------------

#ifdef VPIPE_BUILD_APPLE_SILICON

namespace {

std::string
zimage_root_()
{
  const char* r = std::getenv("VPIPE_Z_IMAGE_TEST_MODEL_PATH");
  return (r == nullptr || *r == '\0') ? std::string() : std::string(r);
}

FlexData
zimage_cfg_(const std::string& root, int batch, const char* mode, int px,
            int steps)
{
  FlexData c = FlexData::make_object();
  auto o = c.as_object();
  o.insert_or_assign("hf_dir", FlexData::make_string(root));
  o.insert_or_assign("width", FlexData::make_int(px));
  o.insert_or_assign("height", FlexData::make_int(px));
  o.insert_or_assign("steps", FlexData::make_int(steps));
  o.insert_or_assign("seed", FlexData::make_int(7));
  o.insert_or_assign("batch_size", FlexData::make_int(batch));
  o.insert_or_assign("batch_mode", FlexData::make_string(mode));
  // Tuners pinned: a timing vote would let two runs of one picture differ.
  o.insert_or_assign("autotune", FlexData::make_bool(false));
  // Handed warm from launch to launch, so the test pays one load.
  o.insert_or_assign("keep_loaded", FlexData::make_real(120.0));
  return c;
}

int
zimage_cap_dim_(const std::string& root)
{
  genai::MetalZImageTransformer::Config c;
  if (!genai::MetalZImageTransformer::Config::read_dims(
          (std::filesystem::path(root) / "transformer").string(), &c)) {
    return 0;
  }
  return c.cap_dim;
}

std::vector<std::unique_ptr<BeatPayloadIntf>>
zimage_beat_(int cap_dim)
{
  std::vector<std::unique_ptr<BeatPayloadIntf>> b;
  b.push_back(cond_beat_(24, cap_dim, TensorBeat::DType::Bf16, 5));
  return b;
}

bool
same_bytes_(const TensorBeatPayload& a, const TensorBeatPayload& b)
{
  if (a.shape != b.shape || a.dtype != b.dtype) { return false; }
  const auto x = a.materialize_contiguous();
  const auto y = b.materialize_contiguous();
  return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size()) == 0;
}

}  // namespace

// A PARALLEL PICTURE IS THE GENERATION ITS SEED MAKES ALONE: three
// pictures stepped together are byte for byte the three a serial batch
// makes, and picture 1 the one a batch of one with its seed makes.
TEST(image_batch_zimage, parallel_pictures_are_the_serial_ones)
{
  const std::string root = zimage_root_();
  if (root.empty()) { return; }
  const int cap = zimage_cap_dim_(root);
  IB_REQUIRE(cap > 0);
  Session sess;
  Run ser = run_(sess, zimage_beat_(cap),
                 zimage_cfg_(root, 3, "serial", 256, 3));
  Run par = run_(sess, zimage_beat_(cap),
                 zimage_cfg_(root, 3, "parallel", 256, 3));
  FlexData one_cfg = zimage_cfg_(root, 1, "serial", 256, 3);
  one_cfg.as_object().insert_or_assign("seed", FlexData::make_int(8));
  Run one = run_(sess, zimage_beat_(cap), std::move(one_cfg));
  IB_REQUIRE(ser.latents.size() == 3 && par.latents.size() == 3 &&
             one.latents.size() == 1);
  for (int b = 0; b < 3; ++b) {
    const auto& s = *ser.latents[(std::size_t)b];
    const auto& p = *par.latents[(std::size_t)b];
    EXPECT_TRUE(s.shape == std::vector<std::int64_t>({16, 32, 32}));
    EXPECT_TRUE(same_bytes_(s, p));
    EXPECT_TRUE(sb_int_(p, sideband::kBatchIndex) == b);
  }
  EXPECT_TRUE(same_bytes_(*ser.latents[1], *one.latents[0]));
  // ...and the three are three pictures, not one.
  EXPECT_FALSE(same_bytes_(*par.latents[0], *par.latents[1]));
}

// A STOPPED PARALLEL PICTURE: picture 1, stopped once the batch is
// running, comes out as the zero marker; the others are untouched (the
// serial ones, byte for byte); its preview cell goes black and the rest
// reach the last step.
TEST(image_batch_zimage, a_stopped_picture_leaves_the_rest_unchanged)
{
  const std::string root = zimage_root_();
  if (root.empty()) { return; }
  const int cap = zimage_cap_dim_(root);
  IB_REQUIRE(cap > 0);
  const char* tae = std::getenv("VPIPE_Z_IMAGE_PREVIEW_TAE");
  const bool previews = tae != nullptr && *tae != '\0';
  FlexData mcfg = FlexData::make_object();
  if (previews) {
    mcfg.as_object().insert_or_assign("preview_vae",
                                      FlexData::make_string(tae));
    mcfg.as_object().insert_or_assign("preview_every", FlexData::make_int(1));
  }
  Session sess;
  const int S = 6;
  Run ser = run_(sess, zimage_beat_(cap),
                 zimage_cfg_(root, 3, "serial", 256, S));
  std::shared_ptr<StageCommand> stop, status;
  int stopped_at = -1;
  Run par = run_(
      sess, zimage_beat_(cap), zimage_cfg_(root, 3, "parallel", 256, S),
      previews ? &mcfg : nullptr, previews, [&](Stage& st) {
        // Once the batch is running and past its first step.
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 <
               std::chrono::seconds(600)) {
          auto s = open_stage_command(st, "batch_status",
                                      FlexData::make_object(), {});
          if (s->wait(60000) != CommandState::Replied) { break; }
          FlexData r = s->result();
          auto o = r.as_object();
          if (o.at("running").as_bool(false) &&
              o.at("step").as_int(0) >= 2) {
            stopped_at = (int)o.at("step").as_int(0);
            stop = open_stage_command(st, "stop_images", images_({1}), {});
            stop->wait(60000);
            status = open_stage_command(st, "batch_status",
                                        FlexData::make_object(), {});
            status->wait(60000);
            return;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
      });
  IB_REQUIRE(stop != nullptr);
  std::printf("[image_batch] picture 1 stopped at step %d of %d\n",
              stopped_at, S);
  EXPECT_TRUE(stop->state() == CommandState::Replied);
  IB_REQUIRE(ser.latents.size() == 3 && par.latents.size() == 3);
  EXPECT_TRUE(same_bytes_(*ser.latents[0], *par.latents[0]));
  EXPECT_TRUE(stopped_marker_(*par.latents[1], 256, 256));
  EXPECT_TRUE(same_bytes_(*ser.latents[2], *par.latents[2]));
  {
    FlexData r = status->result();
    auto o = r.as_object();
    FlexData st = o.at("stopped");
    EXPECT_TRUE(st.as_array().size() == 1 &&
                st.as_array().at(0).as_int(-1) == 1);
    EXPECT_TRUE(o.at("mode").as_string("") == "parallel");
  }
  if (!previews) { return; }
  // THE MOSAIC: one beat a render, every picture in it; the last one
  // shows pictures 0 and 2 at the last step and picture 1's cell black.
  IB_REQUIRE(!par.previews.empty());
  const TensorBeatPayload& m = *par.previews.back();
  FlexData sb = m.sideband;
  auto o = sb.as_object();
  EXPECT_TRUE(o.at("pictures").as_int(0) == 3);
  const int cols = (int)o.at("columns").as_int(0);
  const int cw = (int)o.at("cell_width").as_int(0);
  const int ch = (int)o.at("cell_height").as_int(0);
  const int gap = (int)o.at("gap").as_int(0);
  EXPECT_TRUE(cols == 2 && cw > 0 && ch > 0);
  FlexData steps = o.at("picture_steps");
  FlexData stopped = o.at("picture_stopped");
  EXPECT_TRUE(steps.as_array().at(0).as_int(0) == S);
  EXPECT_TRUE(steps.as_array().at(2).as_int(0) == S);
  EXPECT_TRUE(stopped.as_array().at(1).as_bool(false));
  EXPECT_FALSE(stopped.as_array().at(0).as_bool(true));
  EXPECT_TRUE(m.shape[1] == 2 * ch + gap && m.shape[2] == 2 * cw + gap);
  // Picture 1's cell (column 1, row 0): every sample zero.
  const auto px = m.materialize_contiguous();
  const int W = (int)m.shape[2], H = (int)m.shape[1];
  bool black = true;
  for (int c = 0; c < 3 && black; ++c) {
    for (int y = 0; y < ch && black; ++y) {
      for (int x = 0; x < cw; ++x) {
        if (px[((std::size_t)c * H + y) * W + cw + gap + x] != 0) {
          black = false;
          break;
        }
      }
    }
  }
  EXPECT_TRUE(black);
  // The batch's keys ride the preview too.
  EXPECT_TRUE(o.contains(sideband::kBatchId) &&
              o.at(sideband::kBatchSize).as_int(0) == 3);
}

// THE PLAN BOOKS A PARALLEL BATCH: every picture's host state in the
// denoise phase and its latent, queued for vae-decode, in the decode --
// at the configured size, nothing for a serial batch -- and the preview
// mosaic's cells and mailboxes beside one picture's preview.
//
// MEASURED: the heap's peak growth over a warm 1024^2 batch of 8 against
// a batch of 1. What the eight hold beyond one is within what is booked
// beyond one -- and at least a third of it, so the measurement is not
// vacuous (measured over a first batch, the DiT's streamed reads set the
// peak whatever the batch, and the check passed with 0 MB measured).
TEST(image_batch_zimage, the_plan_books_what_a_parallel_batch_holds)
{
  const std::string root = zimage_root_();
  if (root.empty()) { return; }
  Session sess;
  struct Booked {
    std::size_t denoise = 0, decode = 0, preview = 0;
  };
  auto booked = [&](int batch, const char* mode, int px,
                    const FlexData* mcfg = nullptr) {
    std::vector<InEdge> in(9, InEdge{nullptr, 0});
    GenerateImageStage st(&sess, "gi", std::move(in),
                          zimage_cfg_(root, batch, mode, px, 3));
    if (mcfg != nullptr) { st.apply_constant(7, *mcfg); }
    Booked b;
    for (const ResourceClaim& c : st.declare_resources()) {
      if (c.kind != model_memory::kScratchKind) { continue; }
      const std::size_t bytes = std::strtoull(
          c.key.substr(c.key.rfind('|') + 1).c_str(), nullptr, 10);
      if (c.key.rfind("batch:gi|", 0) == 0) {
        EXPECT_TRUE(c.phase == model_memory::kPhaseDenoise);
        b.denoise = bytes;
      } else if (c.key.rfind("batch-latents:gi|", 0) == 0) {
        EXPECT_TRUE(c.phase == model_memory::kPhaseDecode);
        b.decode = bytes;
      } else if (c.key.rfind("gi-preview|", 0) == 0) {
        b.preview = bytes;
      }
    }
    return b;
  };
  // 16 channels at H/8 x W/8, f32; (4 + UniPC's 4) latents a picture in
  // the denoise, one in the decode.
  const std::size_t lat1024 = (std::size_t)16 * 128 * 128 * 4;
  const Booked p4 = booked(4, "parallel", 1024);
  EXPECT_TRUE(p4.denoise == 4 * 8 * lat1024);
  EXPECT_TRUE(p4.decode == 4 * lat1024);
  const Booked s4 = booked(4, "serial", 1024);
  EXPECT_TRUE(s4.denoise == 0 && s4.decode == 0);
  const Booked p1 = booked(1, "parallel", 1024);
  EXPECT_TRUE(p1.denoise == 0 && p1.decode == 0);
  // The preview: taef1 decodes 1024^2 at 8x, a 512 edge halves it.
  if (const char* tae = std::getenv("VPIPE_Z_IMAGE_PREVIEW_TAE")) {
    FlexData mcfg = FlexData::make_object();
    mcfg.as_object().insert_or_assign("preview_vae",
                                      FlexData::make_string(tae));
    const Booked one = booked(1, "parallel", 1024, &mcfg);
    const Booked four = booked(4, "parallel", 1024, &mcfg);
    const std::size_t cell = (std::size_t)3 * 512 * 512;
    const LatentPreviewMosaic m = LatentPreviewMosaic::of(4, 512, 512);
    const std::size_t want =
        (5 * cell + 2 * 3 * (std::size_t)m.width * m.height + 4 * lat1024) -
        2 * cell;
    std::printf("[image_batch] preview booked: 1 picture %.1f MB, a mosaic "
                "of 4 %.1f MB\n", one.preview / 1048576.0,
                four.preview / 1048576.0);
    EXPECT_TRUE(one.preview > 0 && four.preview == one.preview + want);
  }

  const int cap = zimage_cap_dim_(root);
  IB_REQUIRE(cap > 0);
  auto heap = [] {
    malloc_statistics_t st{};
    malloc_zone_statistics(nullptr, &st);
    return (std::size_t)st.size_in_use;
  };
  // The peak above the heap at the start of the SECOND batch of a launch:
  // the first warms the DiT -- every block promoted on this box -- so the
  // second runs no streamed read, and none of the per-block host
  // transients of the first (this checkpoint is F32, narrowed to bf16
  // through host memory per block: ~150 MB at a time, which set the
  // peak of a first batch whatever its size). Sampled from the side
  // thread run_ hands the stage to.
  auto batch_growth = [&](int batch) {
    // The sampler runs on its own: the status poller below waits on each
    // reply, and the last comes only after the batch's results and beats
    // -- the peak -- are made and written.
    std::atomic<bool> started{false}, done{false};
    std::atomic<std::size_t> base{0}, peak{0};
    std::thread sampler([&] {
      while (!done.load()) {
        if (started.load()) {
          const std::size_t h = heap();
          if (h > peak.load()) { peak = h; }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    std::vector<std::unique_ptr<BeatPayloadIntf>> beats;
    beats.push_back(cond_beat_(24, cap, TensorBeat::DType::Bf16, 5));
    beats.push_back(cond_beat_(24, cap, TensorBeat::DType::Bf16, 6));
    Run r = run_(sess, std::move(beats),
                 zimage_cfg_(root, batch, "parallel", 1024, 1), nullptr,
                 false, [&](Stage& st) {
      // The base: as batch 1 is seen over (answered at the top of the
      // call that starts batch 2, before it allocates) -- or, if this
      // poll is answered later, as batch 2 is first seen.
      for (;;) {
        auto s = open_stage_command(st, "batch_status",
                                    FlexData::make_object(), {});
        if (s->wait(60000) != CommandState::Replied) { return; }
        FlexData res = s->result();
        auto o = res.as_object();
        const std::int64_t id = o.at("batch").as_int(0);
        const bool running = o.at("running").as_bool(false);
        if ((id == 1 && !running) || id == 2) {
          base = heap();
          peak = base.load();
          started = true;
          return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
    });
    done = true;
    sampler.join();
    EXPECT_TRUE(started.load() && (int)r.latents.size() == 2 * batch);
    return peak.load() > base.load() ? peak.load() - base.load() : 0;
  };
  const std::size_t g1 = batch_growth(1);
  const std::size_t g8 = batch_growth(8);
  // Euler keeps no history: 4 latents a picture booked; a picture holds
  // 3 here (its state, its result, the beat the sink keeps -- no preview,
  // no x0) -- 2 if the base was read late, after its state was made.
  const std::size_t booked_extra = 7 * 4 * lat1024;
  const std::size_t measured_extra = g8 > g1 ? g8 - g1 : 0;
  std::printf("[image_batch] heap growth over a warm batch: 1 picture "
              "%.1f MB, 8 pictures %.1f MB -- %.1f MB beyond one, %.1f MB "
              "booked beyond one\n", g1 / 1048576.0, g8 / 1048576.0,
              measured_extra / 1048576.0, booked_extra / 1048576.0);
  EXPECT_TRUE(measured_extra <= booked_extra);
  EXPECT_TRUE(measured_extra >= booked_extra / 3);
}

// THE METER, THE BAR AND THE PERF LANE FOLLOW THE FORWARDS, in either
// mode. Four runs of one 256^2 prompt, 3 steps: one picture; a serial
// batch of 3; a parallel batch of 3; and a parallel batch of 3 with
// picture 1 stopped once it is past step 1.
//
//   THE METER (perf-flops): every forward credits the GPU the same FLOPs
//   (counted from the shapes), so a batch of 3 credits exactly 3x one
//   picture, serial or parallel, and a stopped batch exactly its
//   forwards' share.
//   THE BAR: one "denoise" bar a picture serially ("picture k of 3"),
//   one for the whole batch in parallel ("3 pictures", three pictures'
//   forwards a step) -- each monotonic and ending at its total, the
//   stopped batch's too (a step's skipped forwards are counted done).
//   THE PERF LANE: one dit-denoise begin/end pair per forward, never
//   overlapping, each carrying the joint sequence length.
TEST(image_batch_zimage, the_meter_the_bar_and_the_perf_lane_follow_the_forwards)
{
  const std::string root = zimage_root_();
  if (root.empty()) { return; }
  const int cap = zimage_cap_dim_(root);
  IB_REQUIRE(cap > 0);
  constexpr int S = 3;
  struct Bar {
    std::string detail;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> seen;  // done/total
  };
  struct Seen {
    std::uint64_t flops = 0;
    double series_sum = 0.0;   // the meter's time series over the run
    double rate = 0.0;         // TFLOP/s over the bins the GPU was busy
    int begins = 0, ends = 0;
    bool paired = true;
    bool values_ok = true;
    std::map<std::uint64_t, Bar> bars;     // by progress id
  };
  // The GPU's credited total once the last completion handler has run:
  // credit is at retire, after the wait that ended the forward.
  auto settled = [] {
    auto t = perf_flops::totals(perf_flops::kGpu);
    for (int i = 0; i < 50; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      const auto u = perf_flops::totals(perf_flops::kGpu);
      if (u.flops == t.flops && u.records == t.records) { return u; }
      t = u;
    }
    return t;
  };
  auto run_one = [&](int batch, const char* mode, bool stop1) {
    Seen seen;
    Session sess;
    EXPECT_TRUE(sess.enable_profiling(1 << 16).code == 0);
    // EVERY CHANGE OF EVERY "denoise" bar, spinning on the registry's
    // version: a bar closes as its generation returns, so a poller that
    // sleeps can miss its last update.
    std::atomic<bool> done{false};
    std::thread sampler([&] {
      std::uint64_t ver = 0;
      while (!done.load()) {
        const std::uint64_t v = sess.ui_delegate().progress_version();
        if (v == ver) { std::this_thread::yield(); continue; }
        ver = v;
        for (const auto& it : sess.ui_delegate().progress_snapshot()) {
          // A bar is indeterminate (total 0) until its first report.
          if (it.desc != "denoise" || it.total == 0) { continue; }
          Bar& b = seen.bars[it.id];
          b.detail = it.detail;
          if (b.seen.empty() || b.seen.back().first != it.done ||
              b.seen.back().second != it.total) {
            b.seen.emplace_back(it.done, it.total);
          }
        }
      }
    });
    const auto f0 = settled();
    const std::uint64_t t0 = perf_flops::now_ns();
    std::function<void(Stage&)> stopper;
    if (stop1) {
      stopper = [&](Stage& st) {
        for (;;) {
          auto s = open_stage_command(st, "batch_status",
                                      FlexData::make_object(), {});
          if (s->wait(60000) != CommandState::Replied) { return; }
          FlexData res = s->result();
          if (res.as_object().at("step").as_int(0) >= 2) {
            open_stage_command(st, "stop_images", images_({1}), {})
                ->wait(60000);
            return;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      };
    }
    Run r = run_(sess, zimage_beat_(cap),
                 zimage_cfg_(root, batch, mode, 256, S), nullptr, false,
                 stopper);
    done = true;
    sampler.join();
    EXPECT_TRUE((int)r.latents.size() == batch);
    seen.flops = settled().flops - f0.flops;
    // THE READING A VIEWER PLOTS: the series over the run, in 50 ms bins
    // (what GET /api/profiler/flops returns), sums to what was credited.
    {
      const std::uint64_t t1 = perf_flops::now_ns();
      const std::uint64_t bin = 50'000'000ull;
      const std::size_t n = (std::size_t)((t1 - t0) / bin + 2);
      std::vector<double> out(n, 0.0);
      perf_flops::series(perf_flops::kGpu, t1, bin, n, out.data());
      int busy = 0;
      for (double v : out) {
        seen.series_sum += v;
        if (v > 0.0) { ++busy; }
      }
      seen.rate = busy > 0 ? seen.series_sum / (busy * 0.05) / 1e12 : 0.0;
    }
    // The perf lane, from the session's dump.
    const std::string dump =
        (std::filesystem::temp_directory_path() /
         ("vpipe-ut-image-batch-perf-" + std::to_string(::getpid()) + ".bin"))
            .string();
    EXPECT_TRUE(sess.dump_profiling(dump).code == 0);
    std::ifstream in(dump, std::ios::binary);
    std::ostringstream buf;
    buf << in.rdbuf();
    in.close();
    std::filesystem::remove(dump);
    FlexData droot = FlexData::from_binary(buf.str());
    if (!droot.is_object()) { seen.paired = false; return seen; }
    FlexData threads_v = droot.as_object().at("threads");
    auto threads = threads_v.as_array();
    for (std::size_t i = 0; i < threads.size(); ++i) {
      FlexData entry_v = threads.at(i);
      if (!entry_v.is_object() ||
          !entry_v.as_object().contains("events")) {
        continue;
      }
      FlexData events_v = entry_v.as_object().at("events");
      FlexData types_v = events_v.as_object().at("type");
      FlexData gvids_v = events_v.as_object().at("stage_gvid");
      FlexData values_v = events_v.as_object().at("value");
      auto types = types_v.as_array();
      auto gvids = gvids_v.as_array();
      auto values = values_v.as_array();
      bool open = false;
      for (std::size_t k = 0; k < types.size(); ++k) {
        if (gvids.at(k).get_uint() != kGvidLlmDit) { continue; }
        const std::uint64_t ty = types.at(k).get_uint();
        // 256^2: 16 x 16 image tokens and 24 caption rows padded to 32.
        if (values.at(k).get_uint() != 256 + 32) { seen.values_ok = false; }
        if (ty == kPerfLlmDitBegin) {
          if (open) { seen.paired = false; }
          open = true;
          ++seen.begins;
        } else if (ty == kPerfLlmDitBegin + 1u) {
          if (!open) { seen.paired = false; }
          open = false;
          ++seen.ends;
        }
      }
      if (open) { seen.paired = false; }
    }
    return seen;
  };
  auto bar_ok = [](const Bar& b, std::uint64_t total) {
    if (b.seen.empty()) { return false; }
    for (std::size_t i = 0; i < b.seen.size(); ++i) {
      if (b.seen[i].second != total) { return false; }
      if (i > 0 && b.seen[i].first < b.seen[i - 1].first) { return false; }
    }
    return b.seen.back().first == total;
  };

  const Seen one = run_one(1, "serial", false);
  const Seen ser = run_one(3, "serial", false);
  const Seen par = run_one(3, "parallel", false);
  const Seen stp = run_one(3, "parallel", true);
  for (const Seen* r : {&one, &ser, &par, &stp}) {
    EXPECT_TRUE(r->paired && r->values_ok && r->begins == r->ends);
  }
  std::printf("[image_batch] forwards on the perf lane: %d / %d / %d / %d; "
              "GFLOP credited: %.3f / %.3f / %.3f / %.3f (one / serial 3 / "
              "parallel 3 / parallel 3, one stopped)\n", one.begins,
              ser.begins, par.begins, stp.begins, one.flops / 1e9,
              ser.flops / 1e9, par.flops / 1e9, stp.flops / 1e9);
  // THE PERF LANE: a forward a step a picture (Turbo: no guidance pass);
  // the stopped picture, stopped in step 2, ran 1 or 2 of its 3 steps
  // (it finishes a step it has begun).
  EXPECT_TRUE(one.begins == S && ser.begins == 3 * S && par.begins == 3 * S);
  EXPECT_TRUE(stp.begins >= 2 * S + 1 && stp.begins <= 3 * S - 1);
  std::printf("[image_batch] TFLOP/s over the busy bins: %.2f / %.2f / "
              "%.2f / %.2f\n", one.rate, ser.rate, par.rate, stp.rate);
  for (const Seen* r : {&one, &ser, &par, &stp}) {
    EXPECT_TRUE(std::abs(r->series_sum - (double)r->flops) <=
                1e-6 * (double)r->flops);
  }
  // THE METER: exactly per forward.
  IB_REQUIRE(one.flops > 0 && one.flops % S == 0);
  const std::uint64_t per_forward = one.flops / S;
  EXPECT_TRUE(ser.flops == 3 * one.flops);
  EXPECT_TRUE(par.flops == 3 * one.flops);
  EXPECT_TRUE(stp.flops == (std::uint64_t)stp.begins * per_forward);
  // THE BAR.
  IB_REQUIRE(one.bars.size() == 1);
  const std::uint64_t t1 = one.bars.begin()->second.seen.back().second;
  EXPECT_TRUE(t1 > 0 && t1 % S == 0);
  EXPECT_TRUE(bar_ok(one.bars.begin()->second, t1));
  EXPECT_TRUE(one.bars.begin()->second.detail.empty());
  IB_REQUIRE(ser.bars.size() == 3);
  int k = 1;
  for (const auto& [id, b] : ser.bars) {   // ids in opening order
    EXPECT_TRUE(bar_ok(b, t1));
    EXPECT_TRUE(b.detail == "picture " + std::to_string(k++) + " of 3");
  }
  std::printf("[image_batch] bars: one picture %zu updates to %llu; serial "
              "3 x %zu updates; parallel %zu updates to %llu, stopped %zu "
              "updates\n", one.bars.begin()->second.seen.size(),
              (unsigned long long)t1, ser.bars.begin()->second.seen.size(),
              par.bars.empty() ? 0 : par.bars.begin()->second.seen.size(),
              par.bars.empty()
                  ? 0ull
                  : (unsigned long long)
                        par.bars.begin()->second.seen.back().second,
              stp.bars.empty() ? 0 : stp.bars.begin()->second.seen.size());
  IB_REQUIRE(par.bars.size() == 1 && stp.bars.size() == 1);
  EXPECT_TRUE(bar_ok(par.bars.begin()->second, 3 * t1));
  EXPECT_TRUE(par.bars.begin()->second.detail == "3 pictures");
  EXPECT_TRUE(bar_ok(stp.bars.begin()->second, 3 * t1));
}

#endif  // VPIPE_BUILD_APPLE_SILICON
