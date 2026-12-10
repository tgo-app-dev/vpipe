// vidu-s3-generate through a pipeline: the release's parts resolved off
// the repository, every model claimed in its phase at what it holds, and
// both tasks run end to end from files on disk -- a picture and its
// soundtrack (Avatar), a source clip and an instruction on the prompt
// port (Editing) -- into frames at 24 fps and Avatar's muxed soundtrack.
//
// The caption rows come from the stage's test seam (random rows at the
// backbone's width) unless VPIPE_VIDU_S3_STAGE_TEXT is set, which runs
// T5Gemma itself (the real 9B: VPIPE_VIDU_S3_T5GEMMA_PATH); the backbone
// and the refiner run a layer subset unless VPIPE_VIDU_S3_STAGE_FULL is
// set, which runs the whole stack and holds each phase's device growth to
// its booking.
//
// Env: VPIPE_VIDU_S3_TEST_MODEL_PATH (the repository's root),
// VPIPE_WAN22_VAE_PATH (Wan2.2_VAE.pth), VPIPE_WAV2VEC2_TEST_MODEL_PATH,
// VPIPE_VIDU_S3_T5GEMMA_PATH (a T5Gemma config: the synthetic one does,
// with the seam).

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/vidu-s3/metal-vidu-s3-backbone.h"
#include "generative-models/vidu-s3/metal-vidu-s3-refiner.h"
#include "generative-models/vidu-s3/metal-vidu-s3-text.h"
#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"
#include "generative-models/vidu-s3/vidu-s3-media.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/audio-video/vidu-s3-generate-stage.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
namespace fs = std::filesystem;
namespace vs = genai::vidu_s3;

namespace {

const char*
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

struct Env {
  std::string root, wan, w2v, t5;
};

bool
env_ok_(Env* e)
{
  const char* r = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* w = env_("VPIPE_WAN22_VAE_PATH");
  const char* a = env_("VPIPE_WAV2VEC2_TEST_MODEL_PATH");
  const char* t = env_("VPIPE_VIDU_S3_T5GEMMA_PATH");
  if (r == nullptr || w == nullptr || a == nullptr || t == nullptr) {
    std::printf("[vidu_s3_stage] SKIP: set VPIPE_VIDU_S3_TEST_MODEL_PATH, "
                "VPIPE_WAN22_VAE_PATH, VPIPE_WAV2VEC2_TEST_MODEL_PATH and "
                "VPIPE_VIDU_S3_T5GEMMA_PATH\n");
    return false;
  }
  *e = {r, w, a, t};
  return true;
}

fs::path
scratch_dir_(const char* name)
{
  fs::path d = fs::temp_directory_path() / "vpipe-vidu-s3-stage" / name;
  std::error_code ec;
  fs::remove_all(d, ec);
  fs::create_directories(d, ec);
  return d;
}

// A picture with structure (gradients and a disc) as a binary PPM.
void
write_ppm_(const fs::path& p, int w, int h, int seed)
{
  std::ofstream f(p, std::ios::binary);
  f << "P6\n" << w << " " << h << "\n255\n";
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const double dx = x - 0.5 * w, dy = y - 0.45 * h;
      const bool disc = dx * dx + dy * dy < 0.08 * w * h;
      const unsigned char px[3] = {
          (unsigned char)(disc ? 220 : (x * 255) / w),
          (unsigned char)(disc ? 180 : (y * 255) / h),
          (unsigned char)((x + y + 37 * seed) & 0xff)};
      f.write((const char*)px, 3);
    }
  }
}

// A 16-bit PCM WAV of a tone that glides, `ch` channels.
void
write_wav_(const fs::path& p, int rate, int ch, double secs)
{
  const std::uint32_t n = (std::uint32_t)(rate * secs);
  const std::uint32_t data = n * ch * 2;
  std::ofstream f(p, std::ios::binary);
  auto u32 = [&](std::uint32_t v) { f.write((const char*)&v, 4); };
  auto u16 = [&](std::uint16_t v) { f.write((const char*)&v, 2); };
  f.write("RIFF", 4);
  u32(36 + data);
  f.write("WAVEfmt ", 8);
  u32(16);
  u16(1);
  u16((std::uint16_t)ch);
  u32((std::uint32_t)rate);
  u32((std::uint32_t)rate * ch * 2);
  u16((std::uint16_t)(ch * 2));
  u16(16);
  f.write("data", 4);
  u32(data);
  double ph = 0.0;
  for (std::uint32_t i = 0; i < n; ++i) {
    const double t = (double)i / rate;
    ph += 2.0 * M_PI * (220.0 + 180.0 * t) / rate;
    const double v = 0.3 * std::sin(ph) * (0.6 + 0.4 * std::sin(7.0 * t));
    for (int c = 0; c < ch; ++c) {
      u16((std::uint16_t)(std::int16_t)std::lround(v * 32767.0));
    }
  }
}

// A YUV4MPEG2 clip (yuv420p) of a disc moving across a gradient.
void
write_y4m_(const fs::path& p, int w, int h, int frames, int fps)
{
  std::ofstream f(p, std::ios::binary);
  f << "YUV4MPEG2 W" << w << " H" << h << " F" << fps
    << ":1 Ip A1:1 C420jpeg\n";
  std::vector<unsigned char> Y((std::size_t)w * h),
      U((std::size_t)(w / 2) * (h / 2)), V(U.size());
  for (int t = 0; t < frames; ++t) {
    const double cx = (0.2 + 0.6 * t / std::max(1, frames - 1)) * w;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const double dx = x - cx, dy = y - 0.5 * h;
        Y[(std::size_t)y * w + x] =
            dx * dx + dy * dy < 0.04 * w * h
                ? 230
                : (unsigned char)(40 + (x * 150) / w);
      }
    }
    for (int y = 0; y < h / 2; ++y) {
      for (int x = 0; x < w / 2; ++x) {
        U[(std::size_t)y * (w / 2) + x] = (unsigned char)(100 + y);
        V[(std::size_t)y * (w / 2) + x] = (unsigned char)(150 - x / 2);
      }
    }
    f << "FRAME\n";
    f.write((const char*)Y.data(), (std::streamsize)Y.size());
    f.write((const char*)U.data(), (std::streamsize)U.size());
    f.write((const char*)V.data(), (std::streamsize)V.size());
  }
}

// One beat on the prompt port, then the end.
class PromptSource : public TypedStage<PromptSource> {
public:
  static constexpr const char* kTypeName = "ut-vidu-s3-prompt";
  using TypedStage::TypedStage;
  FlexData beat;
  bool sent = false;
  void reset_run_state() override { sent = false; }
  Job
  process(RuntimeContext& ctx) override
  {
    if (sent) {
      ctx.signal_done();
      co_return;
    }
    sent = true;
    co_await ctx.write(0, std::make_unique<FlexDataPayload>(beat));
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
        {.name = "prompt", .doc = "", .type = &typeid(FlexDataPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .oports = op};
    return s;
  }
};

class Sink : public TypedStage<Sink> {
public:
  static constexpr const char* kTypeName = "ut-vidu-s3-sink";
  using TypedStage::TypedStage;
  std::vector<std::unique_ptr<TensorBeatPayload>> beats;
  void reset_run_state() override { beats.clear(); }
  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    if (auto* t = dynamic_cast<TensorBeatPayload*>(in.get())) {
      in.release();
      beats.emplace_back(t);
    }
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
        {.name = "in", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .iports = ip};
    return s;
  }
};

const ResourceClaim*
claim_(const std::vector<ResourceClaim>& cs, const std::string& key)
{
  for (const auto& c : cs) {
    if (c.key == key) { return &c; }
  }
  return nullptr;
}

std::size_t
arena_(const std::vector<ResourceClaim>& cs, const std::string& label)
{
  for (const auto& c : cs) {
    if (c.key.rfind(label + "|", 0) == 0) {
      return (std::size_t)std::stoull(c.key.substr(label.size() + 1));
    }
  }
  return 0;
}

FlexData
cfg_(const Env& e, const char* task)
{
  FlexData c = FlexData::make_object();
  auto o = c.as_object();
  o.insert_or_assign("hf_dir", FlexData::make_string(e.root));
  o.insert_or_assign("task", FlexData::make_string(task));
  o.insert_or_assign("text_encoder_dir", FlexData::make_string(e.t5));
  o.insert_or_assign("video_vae", FlexData::make_string(e.wan));
  o.insert_or_assign("wav2vec_dir", FlexData::make_string(e.w2v));
  // VPIPE_VIDU_S3_STAGE_CFG: a JSON object of further keys for an arm of
  // the clip tests (e.g. {"sage_attn": true, "sage_pv8": true}).
  if (const char* x = env_("VPIPE_VIDU_S3_STAGE_CFG")) {
    const FlexData more = FlexData::from_json(std::string(x));
    if (more.is_object()) {
      for (const auto& [k, v] : more.as_object()) {
        o.insert_or_assign(std::string(k), FlexData(v));
      }
    }
  }
  return c;
}

// The clip tests' preset: 384, or VPIPE_VIDU_S3_STAGE_RES (the stage's
// spelling: 384 / 512 / 768 / 360p / 480p / 540p / 720p / 1080p).
std::pair<std::string, int>
preset_()
{
  const char* r = env_("VPIPE_VIDU_S3_STAGE_RES");
  const std::string s = r != nullptr ? r : "384";
  const int v = s == "360p"    ? 480
                : s == "480p"  ? 640
                : s == "540p"  ? 720
                : s == "720p"  ? 960
                : s == "1080p" ? 1440
                               : std::atoi(s.c_str());
  return {s, v};
}

// Caption rows at the backbone's width, a few tokens a prompt, the same
// for the same text (none with VPIPE_VIDU_S3_STAGE_TEXT: T5Gemma runs).
void
install_hooks_(int text_dim, bool full, bool mini = false)
{
  auto& h = ViduS3GenerateStage::test_hooks();
  if (env_("VPIPE_VIDU_S3_STAGE_TEXT") == nullptr) {
    h.caption = [text_dim](const std::string& text,
                           std::vector<float>* rows, int* tokens) {
      *tokens = 6 + (int)(text.size() % 7);
      std::mt19937 g((std::uint32_t)std::hash<std::string>{}(text));
      std::normal_distribution<float> d(0.0f, 0.2f);
      rows->resize((std::size_t)*tokens * text_dim);
      for (float& v : *rows) { v = d(g); }
      return true;
    };
  }
  if (full) {
    h.backbone_layers.clear();
    h.refiner_layers.clear();
  } else {
    // The first two blocks and the last (Mini's last has no caption
    // update; Pro's last MoE block is 28).
    h.backbone_layers = mini ? std::vector<int>{0, 1, 23}
                             : std::vector<int>{0, 1, 28};
    h.refiner_layers = {0, 23};
  }
}

void
clear_hooks_()
{
  ViduS3GenerateStage::test_hooks() = {};
}

// The device's peak growth over each phase the stage enters, and the
// most the plan booked for that phase while it ran (the backbone's
// declaration is revised to what it holds once it loads, and withdrawn
// before the next phase starts).
struct PhaseMeter {
  metal_compute::MetalCompute* mc = nullptr;
  genai::GenerativeModelManager* mgr = nullptr;
  std::map<std::string, std::size_t> peak;     // over the phase's start
  std::map<std::string, std::size_t> booked;   // the plan's, at its most
  std::mutex mu;
  std::string cur;
  std::size_t base = 0;
  std::atomic<std::size_t> hi{0};
  std::atomic<bool> going{true};
  std::thread th;

  std::size_t allocated() const { return mc->memory_budget().allocated; }
  void
  book_()
  {
    if (mgr == nullptr) { return; }
    std::vector<std::pair<std::string, std::size_t>> by;
    mgr->phase_peak(&by);
    std::lock_guard<std::mutex> g(mu);
    for (const auto& [ph, b] : by) {
      if (ph == cur) { booked[cur] = std::max(booked[cur], b); }
    }
  }
  void
  start()
  {
    th = std::thread([this] {
      for (int i = 0; going.load(); ++i) {
        const std::size_t a = allocated();
        if (a > hi.load()) { hi.store(a); }
        if (i % 16 == 0) { book_(); }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });
    ViduS3GenerateStage::test_hooks().phase = [this](const char* ph) {
      close_();
      {
        std::lock_guard<std::mutex> g(mu);
        cur = ph;
      }
      base = allocated();
      hi.store(base);
      book_();
    };
  }
  void
  close_()
  {
    book_();
    std::lock_guard<std::mutex> g(mu);
    if (!cur.empty() && cur != "end") {
      const std::size_t a = allocated();
      if (a > hi.load()) { hi.store(a); }
      peak[cur] = hi.load() > base ? hi.load() - base : 0;
    }
    cur.clear();
  }
  void
  stop()
  {
    close_();
    going.store(false);
    if (th.joinable()) { th.join(); }
  }
};

}  // namespace

// The parts resolved off the repository (root + task, or the task's
// folder), the wrong ones refused, each model claimed in its phase at what
// it holds -- the VAE's halves at their f16 layout, the backbone at its
// trunk and two expert slots -- and the arenas growing with the preset.
TEST(vidu_s3_stage, resolves_the_release_and_claims_its_phases)
{
  Env e;
  if (!env_ok_(&e)) { return; }
  Session sess;
  for (const char* task : {"avatar", "editing"}) {
    ViduS3GenerateStage st(&sess, "v", {}, cfg_(e, task));
    ASSERT_TRUE(st.config_error().empty());
    ViduS3GenerateStage::Paths p;
    std::string err;
    ASSERT_TRUE(st.paths(&p, &err));
    if (!err.empty()) { std::printf("  %s\n", err.c_str()); }
    EXPECT_TRUE(p.task == task);
    EXPECT_TRUE(fs::path(p.backbone).filename() == "quantized");
    EXPECT_TRUE(p.lightvae ==
                (fs::path(e.root) / "lightvae/decoder.safetensors").string());
    EXPECT_TRUE(p.video_vae == e.wan);
    EXPECT_TRUE(p.audio_vae.empty() == (std::string(task) == "editing"));
    const auto cs = st.declare_resources();
    const ResourceClaim* bb = claim_(cs, p.backbone);
    ASSERT_TRUE(bb != nullptr);
    const std::uint64_t eb =
        genai::MetalViduS3Backbone::expert_block_bytes(p.backbone);
    const std::uint64_t trunk =
        genai::MetalViduS3Backbone::trunk_bytes(p.backbone);
    std::printf("[vidu_s3_stage] %s: backbone trunk %.1f GB, %d MoE blocks "
                "of %.2f GB, floor %.1f GB (phase %s)\n", task,
                trunk / 1e9, genai::MetalViduS3Backbone::moe_blocks(p.backbone),
                eb / 1e9, bb->floor_bytes / 1e9, bb->phase.c_str());
    EXPECT_TRUE(bb->floor_bytes == trunk + 2 * eb);
    EXPECT_TRUE(bb->phase == model_memory::kPhaseDenoise);
    const ResourceClaim* rf = claim_(cs, p.refiner);
    ASSERT_TRUE(rf != nullptr);
    EXPECT_TRUE(rf->phase == model_memory::kPhaseDecode);
    const ResourceClaim* te = claim_(cs, p.text_encoder);
    ASSERT_TRUE(te != nullptr);
    EXPECT_TRUE(te->phase == model_memory::kPhaseCondition);
    const ResourceClaim* ve = claim_(cs, p.video_vae);
    const ResourceClaim* vd = claim_(cs, p.lightvae);
    ASSERT_TRUE(ve != nullptr && vd != nullptr);
    EXPECT_TRUE(bag::integer(ve->extra, model_memory::kClaimHeldBytes, 0) ==
                (std::int64_t)genai::MetalViduS3Vae::weight_bytes(e.wan, ""));
    EXPECT_TRUE(
        bag::integer(vd->extra, model_memory::kClaimHeldBytes, 0) ==
        (std::int64_t)genai::MetalViduS3Vae::weight_bytes("", p.lightvae));
    const std::size_t d384 = [&] {
      FlexData c = cfg_(e, task);
      c.as_object().insert_or_assign("resolution",
                                     FlexData::make_string("384"));
      ViduS3GenerateStage s(&sess, "v", {}, c);
      return arena_(s.declare_resources(), "vidu-s3:v:denoise");
    }();
    std::size_t d768 = 0, x768 = 0, c768 = 0;
    {
      FlexData c = cfg_(e, task);
      c.as_object().insert_or_assign("resolution",
                                     FlexData::make_string("768"));
      ViduS3GenerateStage s(&sess, "v", {}, c);
      const auto cl = s.declare_resources();
      d768 = arena_(cl, "vidu-s3:v:denoise");
      x768 = arena_(cl, "vidu-s3:v:decode");
      c768 = arena_(cl, "vidu-s3:v:condition");
    }
    std::printf("  denoise arena 384: %.1f MB, 768: %.1f MB; decode 768 "
                "%.1f, condition 768 %.1f (decode at the default preset "
                "%.1f)\n", d384 / 1e6, d768 / 1e6, x768 / 1e6, c768 / 1e6,
                arena_(cs, "vidu-s3:v:decode") / 1e6);
    EXPECT_TRUE(d384 > 0 && d768 > d384);
  }
  {
    // A task folder names its own task; asking the other is refused.
    FlexData c = cfg_(e, "editing");
    c.as_object().insert_or_assign(
        "hf_dir",
        FlexData::make_string((fs::path(e.root) / "avatar-pro").string()));
    ViduS3GenerateStage st(&sess, "v", {}, c);
    std::string err;
    EXPECT_TRUE(!st.paths(nullptr, &err));
    EXPECT_TRUE(err.find("avatar") != std::string::npos);
    c.as_object().insert_or_assign("task", FlexData::make_string(""));
    ViduS3GenerateStage ok(&sess, "v", {}, c);
    ViduS3GenerateStage::Paths p;
    EXPECT_TRUE(ok.paths(&p, &err) && p.task == "avatar");
  }
  // Mini: the root with `variant`, or the task's folder. Its backbone has
  // no experts -- claimed at its trunk, held whole -- and the refiner,
  // VAEs and encoders are Pro's.
  for (const char* task : {"avatar", "editing"}) {
    const std::string folder = std::string(task) + "-mini";
    FlexData c = cfg_(e, task);
    c.as_object().insert_or_assign("variant", FlexData::make_string("mini"));
    c.as_object().insert_or_assign("resolution", FlexData::make_string("384"));
    ViduS3GenerateStage st(&sess, "v", {}, c);
    ASSERT_TRUE(st.config_error().empty());
    ViduS3GenerateStage::Paths p;
    std::string err;
    ASSERT_TRUE(st.paths(&p, &err));
    if (!err.empty()) { std::printf("  %s\n", err.c_str()); }
    EXPECT_TRUE(p.task == task && p.variant == "mini");
    EXPECT_TRUE(fs::path(p.task_dir).filename() == folder);
    EXPECT_TRUE(p.backbone ==
                (fs::path(e.root) / folder / "backbone/quantized").string());
    EXPECT_TRUE(p.refiner == (fs::path(e.root) / "refiner" / task /
                              "quantized").string());
    EXPECT_TRUE(genai::MetalViduS3Backbone::moe_blocks(p.backbone) == 0);
    EXPECT_TRUE(genai::MetalViduS3Backbone::expert_block_bytes(p.backbone) ==
                0);
    const auto cs = st.declare_resources();
    const ResourceClaim* bb = claim_(cs, p.backbone);
    ASSERT_TRUE(bb != nullptr);
    const std::uint64_t trunk =
        genai::MetalViduS3Backbone::trunk_bytes(p.backbone);
    std::printf("  %s: backbone trunk %.2f GB, floor %.2f GB, held %.2f GB "
                "(phase %s)\n", folder.c_str(), trunk / 1e9,
                bb->floor_bytes / 1e9,
                bag::integer(bb->extra, model_memory::kClaimHeldBytes, 0) /
                    1e9,
                bb->phase.c_str());
    EXPECT_TRUE(bb->floor_bytes == trunk);
    EXPECT_TRUE(bag::integer(bb->extra, model_memory::kClaimHeldBytes, 0) ==
                (std::int64_t)trunk);
    EXPECT_TRUE(bb->phase == model_memory::kPhaseDenoise);
    const ResourceClaim* rf = claim_(cs, p.refiner);
    ASSERT_TRUE(rf != nullptr);
    EXPECT_TRUE(rf->phase == model_memory::kPhaseDecode);
    EXPECT_TRUE(arena_(cs, "vidu-s3:v:denoise") > 0);
    {
      FlexData c768 = c;
      c768.as_object().insert_or_assign("resolution",
                                        FlexData::make_string("768"));
      ViduS3GenerateStage s768(&sess, "v", {}, c768);
      const auto c7 = s768.declare_resources();
      std::printf("  %s: denoise arena 384 %.1f MB, 768 %.1f MB; decode "
                  "768 %.1f, condition 768 %.1f\n", folder.c_str(),
                  arena_(cs, "vidu-s3:v:denoise") / 1e6,
                  arena_(c7, "vidu-s3:v:denoise") / 1e6,
                  arena_(c7, "vidu-s3:v:decode") / 1e6,
                  arena_(c7, "vidu-s3:v:condition") / 1e6);
    }
    // The folder alone, with no `variant`.
    FlexData f = cfg_(e, "");
    f.as_object().insert_or_assign(
        "hf_dir", FlexData::make_string((fs::path(e.root) / folder)
                                            .string()));
    ViduS3GenerateStage sf(&sess, "v", {}, f);
    ViduS3GenerateStage::Paths pf;
    EXPECT_TRUE(sf.paths(&pf, &err) && pf.task == task &&
                pf.variant == "mini" && pf.backbone == p.backbone);
    // The folder asked as Pro is refused, naming it.
    f.as_object().insert_or_assign("variant", FlexData::make_string("pro"));
    ViduS3GenerateStage sp(&sess, "v", {}, f);
    EXPECT_TRUE(!sp.paths(nullptr, &err));
    std::printf("  %s asked as pro: %s\n", folder.c_str(), err.c_str());
    EXPECT_TRUE(err.find("mini") != std::string::npos);
  }
  {
    // At a root holding both, no `variant` is Pro; an unknown one is a
    // config error.
    ViduS3GenerateStage st(&sess, "v", {}, cfg_(e, "avatar"));
    ViduS3GenerateStage::Paths p;
    EXPECT_TRUE(st.paths(&p) && p.variant == "pro");
    FlexData c = cfg_(e, "avatar");
    c.as_object().insert_or_assign("variant", FlexData::make_string("max"));
    ViduS3GenerateStage bad(&sess, "v", {}, c);
    EXPECT_TRUE(!bad.config_error().empty());
  }
  {
    FlexData c = cfg_(e, "avatar");
    c.as_object().insert_or_assign("resolution",
                                   FlexData::make_string("4k"));
    ViduS3GenerateStage st(&sess, "v", {}, c);
    EXPECT_TRUE(!st.config_error().empty());
  }
  {
    // The M5's keys. An unknown tier is refused; T5Gemma is claimed at
    // what its tier holds (int8 on a holding tier, where there are matrix
    // cores; as stored elsewhere); SageAttention's operands are booked in
    // the denoise and the decode where the matrix cores run them, and
    // nowhere else.
    const bool mx = sess.metal_compute() != nullptr &&
                    sess.metal_compute()->supports_matrix_cores();
    FlexData bad = cfg_(e, "avatar");
    bad.as_object().insert_or_assign("i8_gemm", FlexData::make_bool(true));
    bad.as_object().insert_or_assign("i8_gemm_tier",
                                     FlexData::make_string("fastest"));
    ViduS3GenerateStage b(&sess, "v", {}, bad);
    EXPECT_TRUE(!b.config_error().empty());
    genai::MetalViduS3TextEncoder::Config tc;
    ASSERT_TRUE(genai::MetalViduS3TextEncoder::config_from_dir(e.t5, &tc,
                                                               nullptr));
    auto te_held = [&](const FlexData& c) {
      ViduS3GenerateStage st(&sess, "v", {}, c);
      ViduS3GenerateStage::Paths p;
      std::string err;
      if (!st.paths(&p, &err)) { return std::int64_t{-1}; }
      const auto cs = st.declare_resources();
      const ResourceClaim* te = claim_(cs, p.text_encoder);
      return te == nullptr
                 ? std::int64_t{-1}
                 : bag::integer(te->extra, model_memory::kClaimHeldBytes, 0);
    };
    FlexData tok = cfg_(e, "avatar");
    tok.as_object().insert_or_assign("i8_gemm", FlexData::make_bool(true));
    tok.as_object().insert_or_assign("i8_gemm_tier",
                                     FlexData::make_string("token"));
    const std::int64_t plain = te_held(cfg_(e, "avatar"));
    const std::int64_t held8 = te_held(tok);
    std::printf("  T5Gemma claimed %.1f MB, %.1f MB on 'token'\n",
                plain / 1e6, held8 / 1e6);
    EXPECT_TRUE(plain == (std::int64_t)
                    genai::MetalViduS3TextEncoder::weight_bytes(tc, -1));
    EXPECT_TRUE(held8 == (std::int64_t)
                    genai::MetalViduS3TextEncoder::weight_bytes(
                        tc, mx ? 2 : -1));
    EXPECT_TRUE(mx ? held8 < plain : held8 == plain);
    // Sage takes a call from 4096 query rows: the refiner's windows at
    // every preset, the backbone's chunks only at the large ones (at
    // 384, 570-1710 rows; at 1080p 4500-13700).
    for (const char* task : {"avatar", "editing"}) {
      for (const char* res : {"384", "1080p"}) {
        FlexData c = cfg_(e, task);
        c.as_object().insert_or_assign("resolution",
                                       FlexData::make_string(res));
        FlexData sg = c;
        sg.as_object().insert_or_assign("sage_attn",
                                        FlexData::make_bool(true));
        sg.as_object().insert_or_assign("sage_pv8",
                                        FlexData::make_bool(true));
        ViduS3GenerateStage off(&sess, "v", {}, c);
        ViduS3GenerateStage on(&sess, "v", {}, sg);
        const auto c0 = off.declare_resources();
        const auto c1 = on.declare_resources();
        const std::size_t d0 = arena_(c0, "vidu-s3:v:denoise");
        const std::size_t d1 = arena_(c1, "vidu-s3:v:denoise");
        const std::size_t r0 = arena_(c0, "vidu-s3:v:decode");
        const std::size_t r1 = arena_(c1, "vidu-s3:v:decode");
        std::printf("  %s %s, sage: denoise %.1f -> %.1f MB, decode %.1f "
                    "-> %.1f MB\n", task, res, d0 / 1e6, d1 / 1e6,
                    r0 / 1e6, r1 / 1e6);
        const bool big = std::string(res) == "1080p";
        EXPECT_TRUE(r0 > 0);
        EXPECT_TRUE(mx ? r1 > r0 : r1 == r0);
        EXPECT_TRUE(mx && big ? d1 > d0 : d1 == d0);
      }
    }
  }
}

namespace {

struct RunOut {
  bool ok = false;
  std::vector<std::unique_ptr<TensorBeatPayload>> frames, audio;
  std::map<std::string, std::size_t> grown, booked;
  std::uint64_t retained = 0;
};

RunOut
run_(Session& sess, FlexData cfg, const FlexData* prompt)
{
  RunOut r;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  std::vector<InEdge> in;
  if (prompt != nullptr) {
    auto src = std::make_unique<PromptSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src->beat = *prompt;
    src->allocate_oports(1);
    in.push_back({pl->insert_stage(std::move(src)), 0});
  }
  auto* v = pl->insert_stage(
      std::make_unique<ViduS3GenerateStage>(&sess, "v", in, std::move(cfg)));
  auto* fr = static_cast<Sink*>(pl->insert_stage(std::make_unique<Sink>(
      &sess, "frames", std::vector<InEdge>{{v, 0}}, FlexData::make_object())));
  auto* au = static_cast<Sink*>(pl->insert_stage(std::make_unique<Sink>(
      &sess, "audio", std::vector<InEdge>{{v, 1}}, FlexData::make_object())));
  PhaseMeter meter;
  meter.mc = sess.metal_compute();
  meter.mgr = sess.services()->generative_model_manager();
  meter.start();
  {
    PipelineRuntime rt(pl.get(), &sess);
    r.ok = rt.launch();
    if (r.ok) { rt.wait_idle(); }
    meter.stop();
    if (r.ok) { rt.stop(); }
  }
  ViduS3GenerateStage::test_hooks().phase = nullptr;
  r.grown = meter.peak;
  r.booked = meter.booked;
  r.ok = r.ok && static_cast<ViduS3GenerateStage*>(v)->generations() == 1;
  r.retained = static_cast<ViduS3GenerateStage*>(v)->retained_bytes();
  r.frames = std::move(fr->beats);
  r.audio = std::move(au->beats);
  return r;
}

// VPIPE_VIDU_S3_STAGE_DUMP=<dir>: the first, middle and last frames as
// PPMs, to look at.
void
dump_(const RunOut& r, const char* tag)
{
  const char* d = env_("VPIPE_VIDU_S3_STAGE_DUMP");
  if (d == nullptr || r.frames.empty()) { return; }
  const std::size_t n = r.frames.size();
  for (std::size_t f : {std::size_t{0}, n / 2, n - 1}) {
    const auto& t = *r.frames[f];
    const int H = (int)t.shape[1], W = (int)t.shape[2];
    const fs::path p = fs::path(d) / (std::string(tag) + "-" +
                                      std::to_string(f) + ".ppm");
    std::ofstream o(p, std::ios::binary);
    o << "P6\n" << W << " " << H << "\n255\n";
    const std::uint8_t* u = t.as_u8();
    const std::size_t px = (std::size_t)H * W;
    for (std::size_t i = 0; i < px; ++i) {
      const char c[3] = {(char)u[i], (char)u[px + i], (char)u[2 * px + i]};
      o.write(c, 3);
    }
  }
}

bool
frames_ok_(const RunOut& r, int n, int H, int W)
{
  if ((int)r.frames.size() != n) {
    std::printf("  %zu frames, %d expected\n", r.frames.size(), n);
    return false;
  }
  double prev_mean = -1.0, moved = 0.0, first = 0.0;
  for (int f = 0; f < n; ++f) {
    const auto& t = *r.frames[(std::size_t)f];
    if (t.dtype != TensorBeat::DType::U8 || t.shape.size() != 3 ||
        t.shape[0] != 3 || t.shape[1] != H || t.shape[2] != W) {
      std::printf("  frame %d: bad shape\n", f);
      return false;
    }
    if (bag::integer(t.sideband, sideband::kFrame, -1) != f ||
        bag::integer(t.sideband, sideband::kFrames, -1) != n ||
        bag::integer(t.sideband, sideband::kFpsNum, -1) != 24 ||
        bag::integer(t.sideband, sideband::kFpsDen, -1) != 1) {
      std::printf("  frame %d: bad sideband %s\n", f,
                  t.sideband.to_json().c_str());
      return false;
    }
    const std::uint8_t* p = t.as_u8();
    const std::size_t m = (std::size_t)3 * H * W;
    double s = 0.0, s2 = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      s += p[i];
      s2 += (double)p[i] * p[i];
    }
    const double mean = s / m, sd = std::sqrt(std::max(0.0, s2 / m -
                                                             mean * mean));
    if (sd < 1.0) {
      std::printf("  frame %d is flat (sd %.2f)\n", f, sd);
      return false;
    }
    if (prev_mean >= 0.0) { moved += std::fabs(mean - prev_mean); }
    if (f == 0) { first = mean; }
    prev_mean = mean;
  }
  std::printf("  %d frames %d x %d, first mean %.1f, mean drift %.2f\n", n,
              W, H, first, moved);
  return true;
}

void
report_memory_(const RunOut& r, bool full, bool* ok)
{
  for (const auto& [ph, g] : r.grown) {
    // The plan books the backbone at its floor; the experts it kept past
    // it are the room the plan left, beside the denoise.
    const auto it = r.booked.find(ph);
    std::size_t booked = it == r.booked.end() ? 0 : it->second;
    if (ph == model_memory::kPhaseDenoise) { booked += r.retained; }
    std::printf("  %s: device grew %.1f MB, the plan's phase %.1f MB%s\n",
                ph.c_str(), g / 1e6, booked / 1e6,
                ph == model_memory::kPhaseDenoise && r.retained > 0
                    ? " with the retained experts"
                    : "");
    if (full && booked > 0 && g > booked) { *ok = false; }
  }
}

}  // namespace

// Avatar from a 320 x 200 picture and a 1.4 s mono WAV at 44.1 kHz: one
// second at the 384 preset, a two-segment prompt timeline and a reference
// change half way. 25 frames at twice the grid's pixels, every one of
// them carrying its index; the soundtrack resampled to 48 kHz, one frame
// of silence ahead, cut to the clip.
// A clip helper's checks (minitest's own record against a TEST body):
// STAGE_CHECK notes a failure and goes on, STAGE_REQUIRE returns.
#define STAGE_CHECK(c)                                                     \
  if (!(c)) {                                                              \
    std::printf("[vidu_s3_stage] FAILED: %s (line %d)\n", #c, __LINE__);  \
    ok = false;                                                            \
  }
#define STAGE_REQUIRE(c)                                                   \
  if (!(c)) {                                                              \
    std::printf("[vidu_s3_stage] FAILED: %s (line %d)\n", #c, __LINE__);  \
    return false;                                                          \
  }

namespace {

bool
avatar_clip_(const std::string& variant)
{
  bool ok = true;
  Env e;
  if (!env_ok_(&e)) { return true; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return true; }
  const bool full = env_("VPIPE_VIDU_S3_STAGE_FULL") != nullptr;
  const std::string tag = "avatar-" + variant;
  vs::Config bc;
  std::string err;
  STAGE_REQUIRE(vs::config_from_dir(
      (fs::path(e.root) / tag / "backbone/quantized").string(), &bc,
      &err));
  install_hooks_(bc.text_dim, full, bc.mini());
  const fs::path d = scratch_dir_(tag.c_str());
  write_ppm_(d / "face.ppm", 320, 200, 1);
  write_ppm_(d / "ref.ppm", 240, 240, 2);
  write_wav_(d / "voice.wav", 44100, 1, 1.4);
  {
    std::ofstream tl(d / "refs.json");
    tl << R"([{"start": 0.5, "images": ["ref.ppm"]}])";
  }
  FlexData c = cfg_(e, "avatar");
  auto o = c.as_object();
  o.insert_or_assign("variant", FlexData::make_string(variant));
  o.insert_or_assign("image", FlexData::make_string((d / "face.ppm").string()));
  o.insert_or_assign("audio",
                     FlexData::make_string((d / "voice.wav").string()));
  o.insert_or_assign("duration", FlexData::make_real(1.0));
  const auto [res, area] = preset_();
  o.insert_or_assign("resolution", FlexData::make_string(res));
  o.insert_or_assign(
      "prompt",
      FlexData::make_string(
          R"([{"start": 0, "end": 0.5, "prompt": "a person talks"},)"
          R"( {"start": 0.5, "end": 1.0, "prompt": "they smile"}])"));
  o.insert_or_assign("reference_timeline",
                     FlexData::make_string((d / "refs.json").string()));
  int hp = 0, wp = 0;
  vs::avatar_resolution(area, 320, 200, &hp, &wp);
  const auto t0 = std::chrono::steady_clock::now();
  RunOut r = run_(sess, c, nullptr);
  const double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0).count();
  clear_hooks_();
  std::printf("[vidu_s3_stage] %s (%s): %.1f s, grid %d x %d\n",
              tag.c_str(), full ? "full stack" : "layer subsets", secs,
              wp / 16, hp / 16);
  STAGE_REQUIRE(r.ok);
  STAGE_CHECK(frames_ok_(r, 25, 2 * hp, 2 * wp));
  dump_(r, tag.c_str());
  STAGE_REQUIRE(r.audio.size() == 1);
  if (r.audio.size() == 1) {
    const auto& a = *r.audio[0];
    STAGE_CHECK(a.dtype == TensorBeat::DType::F32 && a.shape.size() == 2 &&
                a.shape[0] == 2 && a.shape[1] == 25 * 2000);
    STAGE_CHECK(bag::integer(a.sideband, "sample_rate", 0) == 48000);
    const float* s = reinterpret_cast<const float*>(a.data.data());
    double lead = 0.0, body = 0.0;
    for (int i = 0; i < 2000; ++i) { lead += std::fabs(s[i]); }
    for (int i = 2000; i < 50000; ++i) { body += std::fabs(s[i]); }
    std::printf("  soundtrack: lead %.3g, body mean |x| %.3f\n", lead,
                body / 48000);
    STAGE_CHECK(lead == 0.0 && body / 48000 > 0.05);
  }
  bool mem = true;
  report_memory_(r, full, &mem);
  STAGE_CHECK(mem);
  return ok;
}

}  // namespace

TEST(vidu_s3_stage, an_avatar_clip_from_its_picture_and_soundtrack)
{
  EXPECT_TRUE(avatar_clip_("pro"));
}

// Mini, the same clip: its dense backbone, Pro's refiner.
TEST(vidu_s3_stage, a_mini_avatar_clip_from_its_picture_and_soundtrack)
{
  EXPECT_TRUE(avatar_clip_("mini"));
}

// A clip as the environment asks, for measurements: VPIPE_VIDU_S3_STAGE_CLIP
// is a JSON object of the stage's keys (task, image, audio, video,
// prompt, duration, resolution, seed, ...) laid over the test's paths and
// VPIPE_VIDU_S3_STAGE_CFG, run with the whole stacks unless it sets
// "layers": "subset". With VPIPE_VIDU_S3_STAGE_DUMP the clip is written
// there as raw RGB (clip.rgb, interleaved, W x H x frames in clip.txt)
// and its soundtrack as a 48 kHz stereo f32 WAV (clip.wav).
TEST(vidu_s3_stage, a_clip_as_the_environment_asks)
{
  const char* x = env_("VPIPE_VIDU_S3_STAGE_CLIP");
  if (x == nullptr) {
    std::printf("[vidu_s3_stage] VPIPE_VIDU_S3_STAGE_CLIP unset: skipped\n");
    return;
  }
  Env e;
  if (!env_ok_(&e)) { return; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  const FlexData ask = FlexData::from_json(std::string(x));
  ASSERT_TRUE(ask.is_object());
  if (!ask.is_object()) { return; }
  const std::string task = std::string(bag::text(ask, "task", "avatar"));
  const std::string variant =
      std::string(bag::text(ask, "variant", "pro"));
  const bool full = bag::text(ask, "layers") != "subset";
  vs::Config bc;
  std::string err;
  ASSERT_TRUE(vs::config_from_dir(
      (fs::path(e.root) / (task + "-" + variant) / "backbone" / "quantized")
          .string(),
      &bc, &err));
  install_hooks_(bc.text_dim, full, bc.mini());
  FlexData c = cfg_(e, task.c_str());
  auto o = c.as_object();
  for (const auto& [k, v] : ask.as_object()) {
    if (std::string(k) != "layers") {
      o.insert_or_assign(std::string(k), FlexData(v));
    }
  }
  std::printf("[vidu_s3_stage] the clip: %s\n", c.to_json().c_str());
  const auto t0 = std::chrono::steady_clock::now();
  RunOut r = run_(sess, c, nullptr);
  const double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0).count();
  clear_hooks_();
  ASSERT_TRUE(r.ok);
  ASSERT_TRUE(!r.frames.empty());
  if (r.frames.empty()) { return; }
  const int H = (int)r.frames[0]->shape[1], W = (int)r.frames[0]->shape[2];
  std::printf("[vidu_s3_stage] %s: %zu frames %d x %d in %.1f s (%s)\n",
              task.c_str(), r.frames.size(), W, H, secs,
              full ? "full stacks" : "layer subsets");
  EXPECT_TRUE(frames_ok_(r, (int)r.frames.size(), H, W));
  bool mem = true;
  report_memory_(r, full, &mem);
  EXPECT_TRUE(mem);
  const char* d = env_("VPIPE_VIDU_S3_STAGE_DUMP");
  if (d == nullptr) { return; }
  {
    std::ofstream v(fs::path(d) / "clip.rgb", std::ios::binary);
    const std::size_t px = (std::size_t)H * W;
    std::vector<std::uint8_t> row(3 * px);
    for (const auto& f : r.frames) {
      const std::uint8_t* u = f->as_u8();
      for (std::size_t i = 0; i < px; ++i) {
        row[3 * i] = u[i];
        row[3 * i + 1] = u[px + i];
        row[3 * i + 2] = u[2 * px + i];
      }
      v.write(reinterpret_cast<const char*>(row.data()),
              (std::streamsize)row.size());
    }
    std::ofstream t(fs::path(d) / "clip.txt");
    t << W << " " << H << " " << r.frames.size() << "\n";
  }
  if (r.audio.size() == 1) {
    const auto& a = *r.audio[0];
    const int ch = (int)a.shape[0];
    const std::size_t n = (std::size_t)a.shape[1];
    const float* sp = reinterpret_cast<const float*>(a.data.data());
    std::ofstream w(fs::path(d) / "clip.wav", std::ios::binary);
    auto u32 = [&](std::uint32_t v) { w.write((const char*)&v, 4); };
    auto u16 = [&](std::uint16_t v) { w.write((const char*)&v, 2); };
    const std::uint32_t bytes = (std::uint32_t)(n * ch * 4);
    w.write("RIFF", 4);
    u32(36 + bytes);
    w.write("WAVEfmt ", 8);
    u32(16);
    u16(3);
    u16((std::uint16_t)ch);
    u32(48000);
    u32(48000u * ch * 4);
    u16((std::uint16_t)(ch * 4));
    u16(32);
    w.write("data", 4);
    u32(bytes);
    std::vector<float> il(n * ch);
    for (std::size_t i = 0; i < n; ++i) {
      for (int k = 0; k < ch; ++k) { il[i * ch + k] = sp[k * n + i]; }
    }
    w.write(reinterpret_cast<const char*>(il.data()), (std::streamsize)bytes);
  }
}

// Editing on the prompt port: a 20-frame 30 fps clip (16 frames at 24
// fps) with an instruction and the seed in the beat. 16 frames out at
// twice the grid's pixels, no soundtrack.
namespace {

bool
edit_clip_(const std::string& variant)
{
  bool ok = true;
  Env e;
  if (!env_ok_(&e)) { return true; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return true; }
  const bool full = env_("VPIPE_VIDU_S3_STAGE_FULL") != nullptr;
  const std::string tag = "editing-" + variant;
  vs::Config bc;
  std::string err;
  STAGE_REQUIRE(vs::config_from_dir(
      (fs::path(e.root) / tag / "backbone/quantized").string(), &bc,
      &err));
  install_hooks_(bc.text_dim, full, bc.mini());
  const fs::path d = scratch_dir_(tag.c_str());
  write_y4m_(d / "clip.y4m", 320, 180, 20, 30);
  write_ppm_(d / "hat.ppm", 200, 160, 3);
  FlexData beat = FlexData::make_object();
  auto b = beat.as_object();
  b.insert_or_assign("prompt",
                     FlexData::make_string("make the disc a red hat"));
  b.insert_or_assign("video", FlexData::make_string((d / "clip.y4m").string()));
  b.insert_or_assign("seed", FlexData::make_int(7));
  FlexData refs = FlexData::make_array();
  refs.as_array().push_back(FlexData::make_string((d / "hat.ppm").string()));
  b.insert_or_assign("reference_images", refs);
  FlexData c = cfg_(e, "editing");
  c.as_object().insert_or_assign("variant", FlexData::make_string(variant));
  const auto [res, area] = preset_();
  c.as_object().insert_or_assign("resolution", FlexData::make_string(res));
  int hp = 0, wp = 0;
  vs::editing_resolution(area, 320, 180, &hp, &wp);
  const auto t0 = std::chrono::steady_clock::now();
  RunOut r = run_(sess, c, &beat);
  const double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0).count();
  clear_hooks_();
  std::printf("[vidu_s3_stage] %s (%s): %.1f s, grid %d x %d\n",
              tag.c_str(), full ? "full stack" : "layer subsets", secs,
              wp / 16, hp / 16);
  STAGE_REQUIRE(r.ok);
  STAGE_CHECK(frames_ok_(r, 16, 2 * hp, 2 * wp));
  dump_(r, tag.c_str());
  STAGE_CHECK(r.audio.empty());
  bool mem = true;
  report_memory_(r, full, &mem);
  STAGE_CHECK(mem);
  return ok;
}

}  // namespace

TEST(vidu_s3_stage, an_edit_of_a_clip_through_the_prompt_port)
{
  EXPECT_TRUE(edit_clip_("pro"));
}

// Mini, the same edit: its dense backbone, Pro's refiner.
TEST(vidu_s3_stage, a_mini_edit_of_a_clip_through_the_prompt_port)
{
  EXPECT_TRUE(edit_clip_("mini"));
}

// The watermark keys, read and checked at construction: the release's
// mark by default, the options taken, out-of-range ones refused by name
// (with the mark on), anything goes with it off. No model needed.
TEST(vidu_s3_stage, the_watermark_keys_are_checked)
{
  Session sess;
  auto make = [&sess](std::initializer_list<std::pair<const char*,
                                                      FlexData>> kv) {
    FlexData c = FlexData::make_object();
    auto o = c.as_object();
    o.insert_or_assign("hf_dir", FlexData::make_string("GensPI/x"));
    for (const auto& [k, v] : kv) { o.insert_or_assign(k, v); }
    return std::make_unique<ViduS3GenerateStage>(&sess, "v",
                                                 std::vector<InEdge>{}, c);
  };
  using F = FlexData;
  EXPECT_TRUE(make({})->config_error().empty());
  EXPECT_TRUE(make({{"watermark_text", F::make_string("made by AI")},
                    {"watermark_size", F::make_int(30)},
                    {"watermark_opacity", F::make_real(0.4)},
                    {"watermark_position", F::make_string("top_left")},
                    {"watermark_margin", F::make_int(0)}})
                  ->config_error().empty());
  auto refused = [&](const char* k, FlexData v, const char* says) {
    const std::string e = make({{k, v}})->config_error();
    std::printf("[vidu_s3_stage] %s: %s\n", k, e.c_str());
    return e.find(says) != std::string::npos;
  };
  EXPECT_TRUE(refused("watermark_text", F::make_string(""), "empty"));
  EXPECT_TRUE(refused("watermark_text", F::make_string("a\nb"), "one line"));
  EXPECT_TRUE(refused("watermark_size", F::make_int(-3), "size"));
  EXPECT_TRUE(refused("watermark_size", F::make_int(1LL << 40), "size"));
  EXPECT_TRUE(refused("watermark_opacity", F::make_real(0.0), "opacity"));
  EXPECT_TRUE(refused("watermark_opacity", F::make_real(2.0), "opacity"));
  EXPECT_TRUE(refused("watermark_margin", F::make_int(-1), "margin"));
  EXPECT_TRUE(refused("watermark_position", F::make_string("centre"),
                      "watermark_position"));
  // Off, the drawing keys are not read.
  EXPECT_TRUE(make({{"watermark", F::make_bool(false)},
                    {"watermark_text", F::make_string("")},
                    {"watermark_opacity", F::make_real(0.0)}})
                  ->config_error().empty());
}

// The Sol-Attn keys, read at construction: a full set taken, each bad
// value refused by name, nothing read while sol_attn is off. No model.
TEST(vidu_s3_stage, the_sol_keys_are_checked)
{
  Session sess;
  auto make = [&sess](std::initializer_list<std::pair<const char*,
                                                      FlexData>> kv) {
    FlexData c = FlexData::make_object();
    auto o = c.as_object();
    o.insert_or_assign("hf_dir", FlexData::make_string("GensPI/x"));
    for (const auto& [k, v] : kv) { o.insert_or_assign(k, v); }
    return std::make_unique<ViduS3GenerateStage>(&sess, "v",
                                                 std::vector<InEdge>{}, c);
  };
  using F = FlexData;
  const auto on = std::make_pair("sol_attn", F::make_bool(true));
  EXPECT_TRUE(make({on})->config_error().empty());
  EXPECT_TRUE(make({on, {"sol_tau", F::make_real(1.75)},
                    {"sol_tau_steps", F::make_string("0.5, 1,1.75")},
                    {"sol_dense_layers", F::make_int(0)},
                    {"sol_dense_steps", F::make_int(1)},
                    {"sol_key_block", F::make_int(32)},
                    {"sol_threshold", F::make_string("exact")},
                    {"sol_local_radius", F::make_int(2)}})
                  ->config_error().empty());
  auto refused = [&](const char* k, FlexData v, const char* says) {
    const std::string e = make({on, {k, v}})->config_error();
    std::printf("[vidu_s3_stage] %s: %s\n", k, e.c_str());
    return e.find(says) != std::string::npos;
  };
  EXPECT_TRUE(refused("sol_key_block", F::make_int(48), "sol_key_block"));
  EXPECT_TRUE(refused("sol_threshold", F::make_string("full"),
                      "sol_threshold"));
  EXPECT_TRUE(refused("sol_tau", F::make_real(-1.0), "sol_tau"));
  EXPECT_TRUE(refused("sol_tau_steps", F::make_string("1,,2"),
                      "sol_tau_steps"));
  EXPECT_TRUE(refused("sol_tau_steps", F::make_string("1,x"),
                      "sol_tau_steps"));
  // Off, the keys are not read.
  EXPECT_TRUE(make({{"sol_key_block", F::make_int(48)},
                    {"sol_tau_steps", F::make_string("x")}})
                  ->config_error().empty());
  // The refiner's: its own tau and layers, the shared block, threshold
  // and radius read when it alone is on.
  const auto ron = std::make_pair("refine_sol_attn", F::make_bool(true));
  EXPECT_TRUE(make({ron, {"refine_sol_tau", F::make_real(0.5)},
                    {"refine_sol_dense_layers", F::make_int(0)},
                    {"refine_sol_exact_reference", F::make_bool(false)},
                    {"sol_key_block", F::make_int(32)}})
                  ->config_error().empty());
  auto rrefused = [&](const char* k, FlexData v, const char* says) {
    const std::string e = make({ron, {k, v}})->config_error();
    std::printf("[vidu_s3_stage] %s: %s\n", k, e.c_str());
    return e.find(says) != std::string::npos;
  };
  EXPECT_TRUE(rrefused("refine_sol_tau", F::make_real(-1.0),
                       "refine_sol_tau"));
  EXPECT_TRUE(rrefused("sol_key_block", F::make_int(48), "sol_key_block"));
  EXPECT_TRUE(rrefused("sol_threshold", F::make_string("full"),
                       "sol_threshold"));
  // The backbone's tau is not read for the refiner alone.
  EXPECT_TRUE(make({ron, {"sol_tau", F::make_real(-1.0)}})
                  ->config_error().empty());
}

// The stage draws what the keys say, and nothing else: an Avatar clip
// made with `watermark` false, then with a mark of its own (another text,
// size, opacity and corner) -- the second's every frame is the first's
// with vidu_s3::Watermark of those options drawn on it, byte for byte. A
// mark too big for the clip is refused before the backbone runs.
TEST(vidu_s3_stage, the_clip_carries_the_mark_the_keys_ask)
{
  Env e;
  if (!env_ok_(&e)) { return; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  const bool full = env_("VPIPE_VIDU_S3_STAGE_FULL") != nullptr;
  vs::Config bc;
  std::string err;
  ASSERT_TRUE(vs::config_from_dir(
      (fs::path(e.root) / "avatar-pro/backbone/quantized").string(), &bc,
      &err));
  const fs::path d = scratch_dir_("watermark");
  write_ppm_(d / "face.ppm", 320, 200, 1);
  write_wav_(d / "voice.wav", 44100, 1, 1.2);
  const auto [res, area] = preset_();
  auto cfg = [&](std::initializer_list<std::pair<const char*, FlexData>>
                     kv) {
    FlexData c = cfg_(e, "avatar");
    auto o = c.as_object();
    o.insert_or_assign("image",
                       FlexData::make_string((d / "face.ppm").string()));
    o.insert_or_assign("audio",
                       FlexData::make_string((d / "voice.wav").string()));
    o.insert_or_assign("duration", FlexData::make_real(1.0));
    o.insert_or_assign("resolution", FlexData::make_string(res));
    o.insert_or_assign("prompt", FlexData::make_string("a person talks"));
    for (const auto& [k, v] : kv) { o.insert_or_assign(k, v); }
    return c;
  };
  int hp = 0, wp = 0;
  vs::avatar_resolution(area, 320, 200, &hp, &wp);
  const int H = 2 * hp, W = 2 * wp;
  using F = FlexData;
  install_hooks_(bc.text_dim, full);
  RunOut bare = run_(sess, cfg({{"watermark", F::make_bool(false)}}),
                     nullptr);
  clear_hooks_();
  vs::WatermarkOptions mo;
  mo.text = "vpipe test";
  mo.size = 30;
  mo.opacity = 0.6;
  mo.corner = vs::WatermarkOptions::Corner::kTopLeft;
  mo.margin = 4;
  install_hooks_(bc.text_dim, full);
  RunOut own = run_(sess,
                    cfg({{"watermark_text", F::make_string(mo.text)},
                         {"watermark_size", F::make_int(mo.size)},
                         {"watermark_opacity", F::make_real(mo.opacity)},
                         {"watermark_position", F::make_string("top_left")},
                         {"watermark_margin", F::make_int(mo.margin)}}),
                    nullptr);
  clear_hooks_();
  ASSERT_TRUE(bare.ok && own.ok);
  EXPECT_TRUE(frames_ok_(bare, 25, H, W) && frames_ok_(own, 25, H, W));
  dump_(own, "watermark");
  if (bare.frames.size() == 25 && own.frames.size() == 25) {
    vs::Watermark wm(mo);
    int same = 0, touched = 0;
    for (std::size_t f = 0; f < 25; ++f) {
      const auto& b = *bare.frames[f];
      std::vector<std::uint8_t> px(b.as_u8(),
                                   b.as_u8() + (std::size_t)3 * H * W);
      const std::vector<std::uint8_t> raw = px;
      EXPECT_TRUE(wm.apply(px.data(), H, W));
      touched += px != raw ? 1 : 0;
      same += std::memcmp(px.data(), own.frames[f]->as_u8(), px.size()) ==
                      0
                  ? 1
                  : 0;
    }
    std::printf("[vidu_s3_stage] own mark: %d of 25 frames the bare "
                "frames marked, %d touched by it\n", same, touched);
    EXPECT_TRUE(same == 25 && touched == 25);
  }
  // Too big: refused at the clip's shape, the backbone never started.
  install_hooks_(bc.text_dim, full);
  RunOut big = run_(sess, cfg({{"watermark_size", F::make_int(4000)}}),
                    nullptr);
  clear_hooks_();
  std::printf("[vidu_s3_stage] a 4000 px mark: ok %d, %zu frames, "
              "denoise %s\n", (int)big.ok, big.frames.size(),
              big.grown.count(std::string(model_memory::kPhaseDenoise)) ? "ran"
                                                          : "not run");
  EXPECT_TRUE(!big.ok && big.frames.empty() &&
              big.grown.count(std::string(model_memory::kPhaseDenoise)) == 0);
}

namespace {

// TWO RANKS IN ONE PROCESS, through a transport registered as
// "ut-vidu-s3-stage-pair": each exchange leaves this rank's partial under
// its `seq` and takes the peer's of the same `seq`; the first two opens
// share a link, the next two the next.
struct StagePairLink {
  std::mutex mu;
  std::condition_variable cv;
  struct Entry {
    std::vector<std::uint8_t> part[2];
    bool has[2] = {false, false};
    int taken = 0;
  };
  std::map<std::uint64_t, Entry> at;
  std::atomic<int> mismatched{0};
};

struct StagePairChannel final : genai::TpChannel {
  std::shared_ptr<StagePairLink> link;
  int me = 0;
  std::atomic<std::uint64_t> next{0};
  std::atomic<int> out_of_step{0};
  bool exchange(const void* partial, void* others, std::size_t bytes,
                genai::TpDType, std::uint64_t seq, std::string* err) override
  {
    if (seq != next.fetch_add(1)) { out_of_step.fetch_add(1); }
    const auto* p = static_cast<const std::uint8_t*>(partial);
    std::unique_lock<std::mutex> lk(link->mu);
    StagePairLink::Entry& e = link->at[seq];
    e.part[me].assign(p, p + bytes);
    e.has[me] = true;
    link->cv.notify_all();
    if (!link->cv.wait_for(lk, std::chrono::seconds(120),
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
    if (++e.taken == 2) { link->at.erase(seq); }
    return true;
  }
};

struct StagePairTransport final : genai::TpTransport {
  std::mutex mu;
  std::shared_ptr<StagePairLink> link;
  int opened = 0;
  std::vector<genai::TpShare> shares;
  std::vector<std::shared_ptr<StagePairChannel>> channels;
  std::string_view name() const override { return "ut-vidu-s3-stage-pair"; }
  std::shared_ptr<genai::TpChannel> open(const FlexData&,
                                         const genai::TpShare& share,
                                         std::string*) override
  {
    std::lock_guard<std::mutex> lk(mu);
    if (!link || opened == 2) {
      link = std::make_shared<StagePairLink>();
      opened = 0;
    }
    ++opened;
    shares.push_back(share);
    auto ch = std::make_shared<StagePairChannel>();
    ch->link = link;
    ch->me = share.rank;
    channels.push_back(ch);
    return ch;
  }
  void
  clear()
  {
    std::lock_guard<std::mutex> lk(mu);
    link.reset();
    opened = 0;
    shares.clear();
    channels.clear();
  }
};

StagePairTransport*
stage_pair_()
{
  static StagePairTransport* t = []() {
    auto u = std::make_unique<StagePairTransport>();
    StagePairTransport* p = u.get();
    genai::register_tp_transport(std::move(u));
    return p;
  }();
  return t;
}

FlexData
tp_bag_(int rank, const char* transport, int h0 = -1, int h1 = -1)
{
  FlexData b = FlexData::make_object();
  auto o = b.as_object();
  o.insert_or_assign("rank", FlexData::make_int(rank));
  o.insert_or_assign("ranks", FlexData::make_int(2));
  o.insert_or_assign("transport", FlexData::make_string(transport));
  o.insert_or_assign(genai::tp_extra::kCheckpointId,
                     FlexData::make_bool(true));
  if (h0 >= 0) {
    FlexData hs = FlexData::make_array();
    hs.as_array().push_back(FlexData::make_int(h0));
    hs.as_array().push_back(FlexData::make_int(h1));
    o.insert_or_assign("heads", hs);
  }
  return b;
}

// One rank's clip, in a session of its own (no phase meter: the hook is
// the process's).
struct RankOut {
  RunOut r;
  long exchanges = 0;
  std::string error;
};

RankOut
run_rank_(FlexData cfg)
{
  RankOut o;
  Session sess;
  if (sess.metal_compute() == nullptr) { return o; }
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto* v = static_cast<ViduS3GenerateStage*>(pl->insert_stage(
      std::make_unique<ViduS3GenerateStage>(&sess, "v",
                                            std::vector<InEdge>{},
                                            std::move(cfg))));
  o.error = v->config_error();
  if (!o.error.empty()) { return o; }
  auto* fr = static_cast<Sink*>(pl->insert_stage(std::make_unique<Sink>(
      &sess, "frames", std::vector<InEdge>{{v, 0}}, FlexData::make_object())));
  auto* au = static_cast<Sink*>(pl->insert_stage(std::make_unique<Sink>(
      &sess, "audio", std::vector<InEdge>{{v, 1}}, FlexData::make_object())));
  {
    PipelineRuntime rt(pl.get(), &sess);
    o.r.ok = rt.launch();
    if (o.r.ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  o.r.ok = o.r.ok && v->generations() == 1;
  o.exchanges = v->tp_exchanges();
  o.r.frames = std::move(fr->beats);
  o.r.audio = std::move(au->beats);
  return o;
}

double
psnr_(const RunOut& a, const RunOut& b)
{
  double se = 0.0;
  std::size_t n = 0;
  for (std::size_t f = 0; f < a.frames.size() && f < b.frames.size(); ++f) {
    const auto& x = *a.frames[f];
    const auto& y = *b.frames[f];
    const std::size_t m = (std::size_t)x.shape[0] * x.shape[1] * x.shape[2];
    for (std::size_t i = 0; i < m; ++i) {
      const double d = (double)x.as_u8()[i] - (double)y.as_u8()[i];
      se += d * d;
    }
    n += m;
  }
  return n == 0 ? 0.0 : se == 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 *
                                                            n / se);
}

bool
same_frames_(const RunOut& a, const RunOut& b)
{
  if (a.frames.size() != b.frames.size()) { return false; }
  for (std::size_t f = 0; f < a.frames.size(); ++f) {
    const auto& x = *a.frames[f];
    const auto& y = *b.frames[f];
    if (x.shape != y.shape ||
        std::memcmp(x.as_u8(), y.as_u8(),
                    (std::size_t)x.shape[0] * x.shape[1] * x.shape[2]) !=
            0) {
      return false;
    }
  }
  return true;
}

}  // namespace

// TWO RANKS MAKE THE UNSPLIT CLIP (`tensor_parallel`): two stages, each
// in a session of its own, one rank of the backbone and the refiner each
// -- Pro at whole quarters, Mini at an uneven 12 / 20 -- through a
// transport a test registers. The ranks' clips BIT-IDENTICAL to each
// other, every exchange paired, one channel a clip on each rank, and the
// clip within a picture of the unsplit one (a partial rounded to bf16 is
// the one difference); each rank booking its share -- the backbone's
// floor and the refiner's holding under the unsplit model's -- and the
// refusals: a transport nobody registered, a Pro share off the release's
// quarters, an `ffn` range.
TEST(vidu_s3_stage, two_ranks_make_the_unsplit_clip)
{
  Env e;
  if (!env_ok_(&e)) { return; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  StagePairTransport* tr = stage_pair_();
  const auto [res, area] = preset_();
  for (const std::string variant : {"pro", "mini"}) {
    const std::string tag = "avatar-" + variant;
    vs::Config bc;
    std::string err;
    ASSERT_TRUE(vs::config_from_dir(
        (fs::path(e.root) / tag / "backbone/quantized").string(), &bc,
        &err));
    const fs::path d = scratch_dir_(("tp-" + tag).c_str());
    write_ppm_(d / "face.ppm", 320, 200, 1);
    write_wav_(d / "voice.wav", 44100, 1, 1.2);
    auto cfg = [&](const FlexData* tp) {
      FlexData c = cfg_(e, "avatar");
      auto o = c.as_object();
      o.insert_or_assign("variant", FlexData::make_string(variant));
      o.insert_or_assign("image",
                         FlexData::make_string((d / "face.ppm").string()));
      o.insert_or_assign("audio",
                         FlexData::make_string((d / "voice.wav").string()));
      o.insert_or_assign("duration", FlexData::make_real(1.0));
      o.insert_or_assign("resolution", FlexData::make_string(res));
      o.insert_or_assign("prompt", FlexData::make_string("a person talks"));
      if (tp != nullptr) { o.insert_or_assign("tensor_parallel", *tp); }
      return c;
    };
    const bool mini = variant == "mini";
    const int h = mini ? 12 : 16;
    // Each rank books its share.
    {
      const FlexData b0 = tp_bag_(0, "ut-vidu-s3-stage-pair", 0, h);
      ViduS3GenerateStage whole(&sess, "v", {}, cfg(nullptr));
      ViduS3GenerateStage rank(&sess, "v", {}, cfg(&b0));
      ViduS3GenerateStage::Paths p;
      ASSERT_TRUE(whole.paths(&p, &err));
      const auto cw = whole.declare_resources();
      const auto cr = rank.declare_resources();
      const ResourceClaim* bw = claim_(cw, p.backbone);
      const ResourceClaim* br = claim_(cr, p.backbone);
      const ResourceClaim* rw = claim_(cw, p.refiner);
      const ResourceClaim* rr = claim_(cr, p.refiner);
      ASSERT_TRUE(bw && br && rw && rr);
      const auto rheld = bag::integer(rr->extra, model_memory::kClaimHeldBytes,
                                      0);
      std::printf("[vidu_s3_stage] %s rank 0 (heads [0, %d)): backbone floor "
                  "%.2f GB of the unsplit %.2f, refiner held %.2f GB\n",
                  tag.c_str(), h, br->floor_bytes / 1e9,
                  bw->floor_bytes / 1e9, rheld / 1e9);
      EXPECT_TRUE(br->floor_bytes < bw->floor_bytes);
      EXPECT_TRUE(rheld > 0);
      vs::RefinerConfig rc;
      ASSERT_TRUE(vs::refiner_config_from_dir(p.refiner, &rc, &err));
      EXPECT_TRUE((std::uint64_t)rheld <
                  genai::MetalViduS3Refiner::weight_bytes(p.refiner, rc));
    }
    install_hooks_(bc.text_dim, false, mini);
    RunOut whole = run_(sess, cfg(nullptr), nullptr);
    tr->clear();
    RankOut r[2];
    {
      const FlexData b0 = tp_bag_(0, "ut-vidu-s3-stage-pair", 0, h);
      const FlexData b1 = tp_bag_(1, "ut-vidu-s3-stage-pair", h, 32);
      std::thread t([&]() { r[1] = run_rank_(cfg(&b1)); });
      r[0] = run_rank_(cfg(&b0));
      t.join();
    }
    clear_hooks_();
    ASSERT_TRUE(whole.ok && r[0].r.ok && r[1].r.ok);
    const bool same = same_frames_(r[0].r, r[1].r);
    const bool audio = r[0].r.audio.size() == 1 && whole.audio.size() == 1 &&
                       r[0].r.audio[0]->data == whole.audio[0]->data;
    int oos = 0, mismatched = 0;
    for (const auto& ch : tr->channels) {
      oos += ch->out_of_step.load();
      mismatched += ch->link->mismatched.load();
    }
    const double db = psnr_(r[0].r, whole);
    std::printf("[vidu_s3_stage] %s split %d/%d: ranks' clips %s, %zu "
                "frames, %.1f dB from the unsplit clip; %ld / %ld "
                "exchanges, %zu channels, out of step %d, mismatched %d, "
                "soundtrack %s\n",
                tag.c_str(), h, 32 - h, same ? "IDENTICAL" : "DIFFER",
                r[0].r.frames.size(), db, r[0].exchanges, r[1].exchanges,
                tr->channels.size(), oos, mismatched,
                audio ? "the unsplit one's" : "DIFFERS");
    EXPECT_TRUE(same && r[0].r.frames.size() == whole.frames.size());
    EXPECT_TRUE(r[0].exchanges > 0 && r[0].exchanges == r[1].exchanges);
    EXPECT_TRUE(tr->channels.size() == 2 && oos == 0 && mismatched == 0);
    EXPECT_TRUE(audio);
    EXPECT_TRUE(db > 30.0);
  }
  // Refused before anything loads.
  {
    install_hooks_(1, false);
    const std::string tag = "avatar-pro";
    const fs::path d = scratch_dir_("tp-refused");
    write_ppm_(d / "face.ppm", 320, 200, 1);
    write_wav_(d / "voice.wav", 44100, 1, 1.2);
    auto rank = [&](FlexData tp) {
      FlexData c = cfg_(e, "avatar");
      auto o = c.as_object();
      o.insert_or_assign("image",
                         FlexData::make_string((d / "face.ppm").string()));
      o.insert_or_assign("audio",
                         FlexData::make_string((d / "voice.wav").string()));
      o.insert_or_assign("duration", FlexData::make_real(1.0));
      o.insert_or_assign("resolution", FlexData::make_string(res));
      o.insert_or_assign("tensor_parallel", tp);
      return run_rank_(c);
    };
    tr->clear();
    const RankOut nobody = rank(tp_bag_(0, "ut-vidu-s3-nobody"));
    const RankOut off = rank(tp_bag_(0, "ut-vidu-s3-stage-pair", 0, 12));
    FlexData with_ffn = tp_bag_(0, "ut-vidu-s3-stage-pair");
    {
      FlexData f = FlexData::make_array();
      f.as_array().push_back(FlexData::make_int(0));
      f.as_array().push_back(FlexData::make_int(16));
      with_ffn.as_object().insert_or_assign("ffn", f);
    }
    const RankOut ffn = rank(with_ffn);
    clear_hooks_();
    std::printf("[vidu_s3_stage] refused: no transport %d clips, a Pro "
                "share of 12 heads %d clips, an `ffn` range '%s'; channels "
                "opened %zu\n",
                (int)nobody.r.ok, (int)off.r.ok, ffn.error.c_str(),
                tr->channels.size());
    EXPECT_TRUE(!nobody.r.ok && nobody.r.frames.empty());
    EXPECT_TRUE(!off.r.ok && off.r.frames.empty());
    EXPECT_TRUE(ffn.error.find("ffn") != std::string::npos);
    EXPECT_TRUE(tr->channels.empty());
  }
}
