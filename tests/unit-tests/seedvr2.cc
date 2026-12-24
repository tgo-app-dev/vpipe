// SeedVR2 (Comfy-Org/SeedVR2): the DiT, the causal video VAE and the
// seedvr2-upscale stage.
//
// Goldens come from tools/dump_seedvr2_golden.py, a plain-torch
// restatement of ComfyUI's comfy/ldm/seedvr (read as data): fp32 on the
// CPU is the truth, the reference's own bf16 (DiT) / fp16 (VAE) run its
// bar. VPIPE_SEEDVR2_GOLDEN names the dir of cases (dit*/, vae*/), each a
// meta.json naming its checkpoint beside raw little-endian f32 arrays.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/seedvr2/metal-seedvr2-dit.h"
#include "generative-models/seedvr2/metal-seedvr2-vae.h"
#include "generative-models/seedvr2/seedvr2-stream.h"
#include "generative-models/seedvr2/seedvr2-windows.h"
#include "generative-models/weight-set.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/job.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/pil-resize.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/audio-video/seedvr2-upscale-stage.h"
#include "stages/model-detect.h"

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <thread>

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vpipe;
using genai::MetalSeedVr2Dit;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
namespace fs = std::filesystem;

namespace {

const char*
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

FlexData
read_json_(const fs::path& p)
{
  std::ifstream f(p);
  if (!f) { return FlexData{}; }
  return FlexData::from_json(f);
}

std::vector<float>
read_f32_(const fs::path& p)
{
  std::ifstream f(p, std::ios::binary);
  std::vector<float> v;
  if (!f) { return v; }
  f.seekg(0, std::ios::end);
  const std::size_t n = (std::size_t)f.tellg() / 4;
  f.seekg(0);
  v.resize(n);
  f.read((char*)v.data(), (std::streamsize)(n * 4));
  return v;
}

double
rel_(const float* a, const float* b, std::size_t n)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

std::vector<fs::path>
cases_(const char* prefix)
{
  std::vector<fs::path> out;
  const char* g = env_("VPIPE_SEEDVR2_GOLDEN");
  if (g == nullptr) { return out; }
  if (fs::exists(fs::path(g) / "meta.json")) {
    if (fs::path(g).filename().string().rfind(prefix, 0) == 0) {
      out.push_back(g);
    }
    return out;
  }
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(g, ec)) {
    if (e.is_directory() &&
        e.path().filename().string().rfind(prefix, 0) == 0 &&
        fs::exists(e.path() / "meta.json")) {
      out.push_back(e.path());
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::string
str_(const FlexData& m, const char* k)
{
  return m.is_object() && m.as_object().contains(k)
             ? std::string(m.as_object().at(k).as_string(""))
             : std::string();
}

double
num_(const FlexData& m, const char* k)
{
  return m.is_object() && m.as_object().contains(k)
             ? m.as_object().at(k).as_real(0.0)
             : 0.0;
}

std::vector<double>
nums_(const FlexData& m, const char* k)
{
  std::vector<double> v;
  if (!m.is_object() || !m.as_object().contains(k)) { return v; }
  const FlexData a = m.as_object().at(k);
  if (!a.is_array()) { return v; }
  for (const FlexData& e : a.as_array()) { v.push_back(e.as_real(0.0)); }
  return v;
}

SharedBuffer
upload_(MetalCompute* mc, const std::vector<float>& v)
{
  SharedBuffer b = mc->make_shared_buffer(v.size() * 4);
  std::memcpy(b.contents(), v.data(), v.size() * 4);
  return b;
}

}  // namespace

// The window rules, at the shapes whose arithmetic is tight: the 720p
// reference area (one window a third of each side), a grid that does not
// divide (the last window short), and one frame.
TEST(seedvr2, windows_follow_the_reference_rules)
{
  using genai::seedvr2::plain_windows;
  using genai::seedvr2::shifted_windows;
  // 45 x 80 tokens, 21 frames: windows of ceil(21 / 4) = 6 frames, 15 x
  // 27 tokens (80 / 3 = 26.7 -> 27): 4 x 3 x 3 of them.
  auto p = plain_windows(21, 45, 80);
  EXPECT_TRUE(p.size() == 36);
  EXPECT_TRUE(p[0].t1 == 6 && p[0].h1 == 15 && p[0].w1 == 27);
  EXPECT_TRUE(p.back().t0 == 18 && p.back().t1 == 21 &&
              p.back().w0 == 54 && p.back().w1 == 80);
  // Shifted by half a window on each split axis: 5 x 4 x 4 candidates,
  // the empty fifth in time dropped -- 64 (the restatement's count).
  auto s = shifted_windows(21, 45, 80);
  EXPECT_TRUE(s.size() == 64);
  EXPECT_TRUE(s[0].t1 == 3 && s[0].h1 == 7 && s[0].w1 == 13);
  EXPECT_TRUE(s.back().t0 == 15 && s.back().h0 == 37 && s.back().w0 == 67);
  // Every token in exactly one window, both kinds.
  for (const auto* wins : {&p, &s}) {
    std::vector<int> hit(21 * 45 * 80, 0);
    for (const auto& w : *wins) {
      for (int t = w.t0; t < w.t1; ++t) {
        for (int h = w.h0; h < w.h1; ++h) {
          for (int x = w.w0; x < w.w1; ++x) { ++hit[(t * 45 + h) * 80 + x]; }
        }
      }
    }
    EXPECT_TRUE(std::all_of(hit.begin(), hit.end(),
                            [](int v) { return v == 1; }));
  }
  // One frame, a small picture: the area scales UP past the grid, so one
  // window is the whole of it.
  auto one = plain_windows(1, 12, 16);
  EXPECT_TRUE(one.size() == 1 && one[0].h1 == 12 && one[0].w1 == 16);
  // torch.linspace(-1, 1, n): the two ends exact, the middle 0.
  EXPECT_TRUE(genai::seedvr2::linspace_m11(5, 0) == -1.0f &&
              genai::seedvr2::linspace_m11(5, 4) == 1.0f &&
              genai::seedvr2::linspace_m11(5, 2) == 0.0f &&
              genai::seedvr2::linspace_m11(1, 0) == -1.0f);
}

// THE TRANSFORMER against the restatement, each golden's blocks at their
// own indices: the velocity and every block's residual against fp32,
// beside the reference's own bf16 distance.
TEST(seedvr2, dit_matches_reference)
{
  const std::vector<fs::path> cases = cases_("dit");
  if (cases.empty()) {
    std::printf("  [skip] VPIPE_SEEDVR2_GOLDEN has no dit* case\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  for (const fs::path& dir : cases) {
    const FlexData meta = read_json_(dir / "meta.json");
    std::string ckpt = str_(meta, "ckpt");
    // VPIPE_SEEDVR2_DIT_FILE: another file of the same model (an int8
    // ConvRot repack) run against the fp16 golden -- its distance is the
    // quantization's, held to a gross bar.
    double bar_mul = 1.0;
    if (const char* o = env_("VPIPE_SEEDVR2_DIT_FILE")) {
      const bool is7 = std::string(o).find("7b") != std::string::npos;
      if (is7 != (ckpt.find("7b") != std::string::npos)) { continue; }
      ckpt = o;
      bar_mul = 8.0;
    }
    if (!fs::exists(ckpt)) {
      std::printf("  [skip] %s: no %s\n", dir.filename().c_str(),
                  ckpt.c_str());
      continue;
    }
    auto ws = genai::WeightSet::open(ckpt, nullptr);
    ASSERT_TRUE(ws != nullptr);
    MetalSeedVr2Dit::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalSeedVr2Dit::config_from_weights(ws->src(), &cfg, &err));
    for (double b : nums_(meta, "blocks")) {
      cfg.only_blocks.push_back((int)b);
    }
    const bool full = (int)cfg.only_blocks.size() == cfg.blocks;
    auto dit = MetalSeedVr2Dit::load(ws, mc, cfg, &err);
    if (!dit) { std::printf("  load: %s\n", err.c_str()); }
    ASSERT_TRUE(dit != nullptr);
    if (full) {
      // Held as booked, to the byte (int8 kept as its codes).
      std::printf("    held %llu, booked %llu (int8 %d)\n",
                  (unsigned long long)dit->held_bytes(),
                  (unsigned long long)MetalSeedVr2Dit::weight_bytes(cfg),
                  (int)cfg.int8);
      EXPECT_TRUE(dit->held_bytes() == MetalSeedVr2Dit::weight_bytes(cfg));
    }
    const std::vector<double> grid = nums_(meta, "grid");
    ASSERT_TRUE(grid.size() == 3);
    MetalSeedVr2Dit::Grid g;
    g.t = (int)grid[0];
    g.h = (int)grid[1];
    g.w = (int)grid[2];
    const std::vector<float> noise = read_f32_(dir / "noise.f32");
    const std::vector<float> cond = read_f32_(dir / "cond.f32");
    const std::vector<float> want = read_f32_(dir / "v_f32.f32");
    dit->keep_taps(true);
    SharedBuffer out;
    const bool ok = dit->forward(upload_(mc, noise), upload_(mc, cond), g,
                                 1000.0f, false, &out, &err);
    if (!ok) { std::printf("  forward: %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    const double r = rel_((const float*)out.contents(), want.data(),
                          want.size());
    const double bar = num_(meta, "bf16_rel");
    std::printf("  %s: velocity %.5f from fp32 (ref bf16 %.5f, %.2fx); "
                "matrix cores %d, NAX attention %d\n",
                dir.filename().c_str(), r, bar, r / bar,
                (int)dit->uses_matrix_cores(),
                (int)dit->attention_on_matrix_cores());
    const std::vector<double> tb = nums_(meta, "bf16_tap_rel");
    for (std::size_t j = 0; j < dit->taps().size() && j < tb.size(); ++j) {
      const std::vector<float> tw =
          read_f32_(dir / fmt("tap{}_f32.f32", j)());
      const double tr = rel_(dit->taps()[j].data(), tw.data(), tw.size());
      if (j < 4 || j + 2 >= dit->taps().size()) {
        std::printf("    block %d: %.5f (ref bf16 %.5f)\n",
                    cfg.only_blocks[j], tr, tb[j]);
      }
      EXPECT_TRUE(tr <= bar_mul * 1.5 * tb[j] + 1e-4);
    }
    std::printf("    int8 GEMMs %ld, dense %ld; int8 file %d\n",
                dit->i8_gemms(), dit->dense_gemms(),
                (int)dit->config().int8);
    EXPECT_TRUE(r <= bar_mul * (full ? 1.5 : 1.25) * bar + 1e-4);
  }
}

// THE VAE against the restatement: the encode's latent (posterior mean x
// 0.9152) of a smooth clip, and the decode of a random latent, each frame
// streamed through the causal windows, against fp32 beside the
// reference's own fp16 distance.
TEST(seedvr2, vae_matches_reference)
{
  const std::vector<fs::path> cases = cases_("vae");
  if (cases.empty()) {
    std::printf("  [skip] VPIPE_SEEDVR2_GOLDEN has no vae* case\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  for (const fs::path& dir : cases) {
    const FlexData meta = read_json_(dir / "meta.json");
    const std::string ckpt = str_(meta, "ckpt");
    if (!fs::exists(ckpt)) {
      std::printf("  [skip] %s: no %s\n", dir.filename().c_str(),
                  ckpt.c_str());
      continue;
    }
    auto ws = genai::WeightSet::open(ckpt, nullptr);
    ASSERT_TRUE(ws != nullptr);
    std::string err;
    auto vae = genai::MetalSeedVr2Vae::load(ws, mc, true, true, &err);
    if (!vae) { std::printf("  load: %s\n", err.c_str()); }
    ASSERT_TRUE(vae != nullptr);
    const int T = (int)num_(meta, "frames");
    const std::vector<double> sz = nums_(meta, "size");
    ASSERT_TRUE(sz.size() == 2);
    const int H = (int)sz[0], W = (int)sz[1];
    const std::vector<float> clip = read_f32_(dir / "clip.f32");
    const std::vector<float> want_m = read_f32_(dir / "mean_f32.f32");
    SharedBuffer lat;
    const std::size_t plane = (std::size_t)H * W;
    const bool ok = vae->encode(
        T, H, W,
        [&](int t, float* dst) {
          for (int c = 0; c < 3; ++c) {
            std::memcpy(dst + c * plane,
                        clip.data() + ((std::size_t)c * T + t) * plane,
                        plane * 4);
          }
          return true;
        },
        &lat, &err);
    if (!ok) { std::printf("  encode: %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    const double rm = rel_((const float*)lat.contents(), want_m.data(),
                           want_m.size());
    const double bm = num_(meta, "f16_mean_rel");
    std::printf("  %s: encode %.5f from fp32 (ref fp16 %.5f, %.2fx); "
                "matrix cores %d\n",
                dir.filename().c_str(), rm, bm, rm / bm,
                (int)vae->uses_matrix_cores());
    EXPECT_TRUE(rm <= 1.25 * bm + 1e-5);
    // The decode of the golden's latent.
    const std::vector<float> lv = read_f32_(dir / "latent.f32");
    const std::vector<float> want_f = read_f32_(dir / "frames_f32.f32");
    const int Tl = (T - 1) / 4 + 1;
    SharedBuffer lb = upload_(mc, lv);
    std::vector<float> got(want_f.size(), 0.0f);
    int nout = 0;
    const bool dok = vae->decode(
        lb, Tl, H / 8, W / 8,
        [&](int t, const float* src) {
          for (int c = 0; c < 3; ++c) {
            std::memcpy(got.data() + ((std::size_t)c * T + t) * plane,
                        src + c * plane, plane * 4);
          }
          ++nout;
          return true;
        },
        &err);
    if (!dok) { std::printf("  decode: %s\n", err.c_str()); }
    ASSERT_TRUE(dok);
    EXPECT_TRUE(nout == T);
    const double rf = rel_(got.data(), want_f.data(), want_f.size());
    const double bf = num_(meta, "f16_frames_rel");
    std::printf("  %s: decode %d frames %.5f from fp32 (ref fp16 %.5f, "
                "%.2fx)\n",
                dir.filename().c_str(), nout, rf, bf, rf / bf);
    EXPECT_TRUE(rf <= 1.25 * bf + 1e-5);
  }
}

// THE CHAIN, as ComfyUI's SeedVR2 workflow runs it from the resized
// frames: pad, 1 + 4n frames, encode, chunks (noise per chunk at the
// seed), one step, merge, decode, crop, colour -- streamed a frame at a
// time against the restatement's whole-clip run, beside its own bf16 /
// fp16 distance.
TEST(seedvr2, the_stream_is_the_reference_chain)
{
  const std::vector<fs::path> cases = cases_("e2e");
  if (cases.empty()) {
    std::printf("  [skip] VPIPE_SEEDVR2_GOLDEN has no e2e* case\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  for (const fs::path& dir : cases) {
    const FlexData meta = read_json_(dir / "meta.json");
    const std::string dit_f = str_(meta, "dit"), vae_f = str_(meta, "vae");
    if (!fs::exists(dit_f) || !fs::exists(vae_f)) {
      std::printf("  [skip] %s: no checkpoint\n", dir.filename().c_str());
      continue;
    }
    auto ws_d = genai::WeightSet::open(dit_f, nullptr);
    auto ws_v = genai::WeightSet::open(vae_f, nullptr);
    ASSERT_TRUE(ws_d != nullptr && ws_v != nullptr);
    MetalSeedVr2Dit::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalSeedVr2Dit::config_from_weights(ws_d->src(), &cfg,
                                                     &err));
    auto dit = MetalSeedVr2Dit::load(ws_d, mc, cfg, &err);
    auto vae = genai::MetalSeedVr2Vae::load(ws_v, mc, true, true, &err);
    if (!dit || !vae) { std::printf("  load: %s\n", err.c_str()); }
    ASSERT_TRUE(dit != nullptr && vae != nullptr);
    genai::Seedvr2Stream::Options o;
    o.chunk_latents = (int)num_(meta, "chunk");
    o.overlap = (int)num_(meta, "overlap");
    o.seed = (std::uint64_t)num_(meta, "seed");
    const std::string col = str_(meta, "color");
    o.color = col == "wavelet" ? genai::Seedvr2Stream::Color::kWavelet
              : col == "adain" ? genai::Seedvr2Stream::Color::kAdain
                               : genai::Seedvr2Stream::Color::kNone;
    if (meta.as_object().contains("tile")) {
      o.tile = (int)num_(meta, "tile");
      o.tile_overlap = (int)num_(meta, "tile_overlap");
    }
    genai::Seedvr2Stream st(dit.get(), vae.get(), mc, o);
    const int T = (int)num_(meta, "frames");
    const std::vector<double> sz = nums_(meta, "size");
    const int h = (int)sz[0], w = (int)sz[1];
    const std::vector<float> in = read_f32_(dir / "input.f32");
    const std::vector<float> want = read_f32_(dir / "out_f32.f32");
    const int h2 = h - h % 2, w2 = w - w % 2;
    const std::size_t fo = (std::size_t)3 * h2 * w2;
    std::vector<float> got(want.size(), -9.0f);
    int nout = 0;
    auto drain = [&]() {
      genai::Seedvr2Stream::Frame f;
      while (st.next(&f)) {
        EXPECT_TRUE(f.index == nout && f.h == h2 && f.w == w2);
        std::memcpy(got.data() + (std::size_t)f.index * fo, f.px, fo * 4);
        ++nout;
      }
    };
    for (int t = 0; t < T; ++t) {
      const bool ok = st.push(in.data() + (std::size_t)t * 3 * h * w, h, w,
                              &err);
      if (!ok) { std::printf("  push: %s\n", err.c_str()); }
      ASSERT_TRUE(ok);
      drain();
    }
    const bool fin = st.finish(&err);
    if (!fin) { std::printf("  finish: %s\n", err.c_str()); }
    ASSERT_TRUE(fin);
    drain();
    EXPECT_TRUE(nout == T);
    EXPECT_TRUE(st.chunks() == (int)num_(meta, "chunks"));
    const double r = rel_(got.data(), want.data(), want.size());
    const double bar = num_(meta, "bf16_rel");
    std::printf("  %s: %d frames, %d chunk(s), %.5f from fp32 (ref bf16 "
                "%.5f, %.2fx)\n",
                dir.filename().c_str(), nout, st.chunks(), r, bar, r / bar);
    EXPECT_TRUE(r <= 1.25 * bar);
  }
}

namespace {

// Frames for the stage: smooth u8 pictures, each beat carrying its index.
class Sv2Source : public TypedStage<Sv2Source> {
public:
  static constexpr const char* kTypeName = "ut-seedvr2-source";
  using TypedStage::TypedStage;
  std::vector<std::pair<int, int>> sizes;   // a frame's h, w
  int n = 0;
  std::function<void()> before;

  void reset_run_state() override { n = 0; }

  static std::vector<std::uint8_t>
  frame(int i, int h, int w)
  {
    std::vector<std::uint8_t> d((std::size_t)3 * h * w);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const double v = 128 + 70 * std::sin(0.21 * x + 0.5 * c + 0.3 * i) *
                                     std::cos(0.17 * y - 0.2 * i) +
                           25 * std::sin(0.9 * x * y / (w + 3.0));
          d[((std::size_t)c * h + y) * w + x] =
              (std::uint8_t)std::clamp(v, 0.0, 255.0);
        }
      }
    }
    return d;
  }

  Job
  process(RuntimeContext& ctx) override
  {
    if (n >= (int)sizes.size()) { ctx.signal_done(); co_return; }
    if (n == 0 && before) { before(); }
    const auto [h, w] = sizes[(std::size_t)n];
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, h, w};
    const std::vector<std::uint8_t> f = frame(n, h, w);
    b->resize_contiguous(f.size());
    std::memcpy(b->as_u8(), f.data(), f.size());
    FlexData sb = FlexData::make_object();
    bag::set_integer(sb, "i", n);
    b->sideband = std::move(sb);
    ++n;
    co_await ctx.write(0, std::move(b));
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
        {.name = "frames", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class Sv2Sink : public TypedStage<Sv2Sink> {
public:
  static constexpr const char* kTypeName = "ut-seedvr2-sink";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> got;
  std::vector<std::vector<std::int64_t>> shapes;
  bool ordered = true;
  std::size_t booked = 0;

  void
  reset_run_state() override
  {
    got.clear();
    shapes.clear();
    ordered = true;
    booked = 0;
  }

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    if (tb == nullptr || tb->dtype != TensorBeat::DType::U8) {
      ordered = false;
      co_return;
    }
    ordered = ordered &&
              bag::integer(tb->sideband, "i", -1) == (std::int64_t)got.size();
    // The most the run booked by this frame (a picture of its own size
    // revises it).
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = std::max(booked, mgr->declared_scratch("seedvr2-upscale:sv"));
    }
    const std::uint8_t* p = tb->as_u8();
    got.emplace_back(p, p + (std::size_t)3 * tb->shape[1] * tb->shape[2]);
    shapes.push_back(tb->shape);
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
        {.name = "frames", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

// The stage's frames by hand: Pillow's Lanczos, the stream, 255 x
// truncated.
std::vector<std::vector<std::uint8_t>>
by_hand_(MetalSeedVr2Dit* dit, genai::MetalSeedVr2Vae* vae, MetalCompute* mc,
         const std::vector<std::pair<int, int>>& sizes, double scale,
         bool pictures, int cl, int overlap, int tile)
{
  std::vector<std::vector<std::uint8_t>> out;
  std::unique_ptr<genai::Seedvr2Stream> st;
  auto drain = [&]() {
    genai::Seedvr2Stream::Frame f;
    while (st->next(&f)) {
      const std::size_t n = (std::size_t)3 * f.h * f.w;
      std::vector<std::uint8_t> b(n);
      for (std::size_t i = 0; i < n; ++i) {
        b[i] = (std::uint8_t)std::clamp(255.0f * f.px[i], 0.0f, 255.0f);
      }
      out.push_back(std::move(b));
    }
  };
  genai::Seedvr2Stream::Options o;
  o.chunk_latents = cl;
  o.overlap = overlap;
  o.tile = tile;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const auto [h, w] = sizes[i];
    const std::vector<std::uint8_t> f = Sv2Source::frame((int)i, h, w);
    int oh = 0, ow = 0;
    Seedvr2UpscaleStage::output_size(h, w, scale, 0, 0, &oh, &ow);
    std::vector<std::uint8_t> r((std::size_t)3 * oh * ow);
    genai::pil_resize_u8(f.data(), 3, h, w, r.data(), oh, ow,
                         genai::PilFilter::kLanczos);
    std::vector<float> fl(r.size());
    for (std::size_t k = 0; k < r.size(); ++k) { fl[k] = r[k] / 255.0f; }
    if (!st) { st = std::make_unique<genai::Seedvr2Stream>(dit, vae, mc, o); }
    std::string err;
    if (!st->push(fl.data(), oh, ow, &err)) { return {}; }
    drain();
    if (pictures) {
      st->finish(&err);
      drain();
      st.reset();
    }
  }
  if (st) {
    std::string err;
    st->finish(&err);
    drain();
  }
  return out;
}

}  // namespace

// A chunk's steps are told as they go -- its frames read, its blocks
// restoring it, its frames decoded, over the clip's own frames -- without
// changing what comes out; a stop inside a chunk (between its blocks, or
// between the latents decoded) ends it there, no error, nothing more out.
TEST(seedvr2, a_chunk_is_told_as_it_goes_and_stops_inside)
{
  const char* root = env_("VPIPE_SEEDVR2_TEST_MODEL_PATH");
  if (root == nullptr) {
    std::printf("  [skip] VPIPE_SEEDVR2_TEST_MODEL_PATH (Comfy-Org/SeedVR2) "
                "unset\n");
    return;
  }
  Seedvr2UpscaleStage::Files files;
  std::string err;
  ASSERT_TRUE(Seedvr2UpscaleStage::resolve_files(root, "3b", "fp16", &files,
                                                 &err));
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto wd = genai::WeightSet::open(files.dit, nullptr);
  auto wv = genai::WeightSet::open(files.vae, nullptr);
  MetalSeedVr2Dit::Config cfg;
  ASSERT_TRUE(MetalSeedVr2Dit::config_from_weights(wd->src(), &cfg, &err));
  auto dit = MetalSeedVr2Dit::load(wd, mc, cfg, &err);
  auto vae = genai::MetalSeedVr2Vae::load(wv, mc, true, true, &err);
  ASSERT_TRUE(dit && vae);
  const int h = 24, w = 30, T = 13;   // latents 0..3: chunks of 2
  std::vector<std::vector<float>> in;
  for (int i = 0; i < T; ++i) {
    std::vector<float> f((std::size_t)3 * h * w);
    for (std::size_t k = 0; k < f.size(); ++k) {
      f[k] = 0.5f + 0.4f * (float)std::sin(0.37 * (double)k + 0.9 * i);
    }
    in.push_back(std::move(f));
  }
  using St = genai::Seedvr2Stream;
  struct Ev {
    St::Step s;
    int done, total;
    std::int64_t first, last;
  };
  // A run: every frame pushed, each frame out kept; `stop_at` the event
  // (by its place among the events) after which stop() says yes.
  // The frames given go on coming after a stop, as a stage's queue
  // delivers them: none is encoded (`encoded`: the encode's GFLOP once a
  // stop was heard, and at the end).
  auto run = [&](bool told, int stop_at, std::vector<Ev>* evs,
                 std::vector<std::vector<float>>* out, int overlap = 0,
                 int frames = T, double* encoded = nullptr) {
    St::Options o;
    o.chunk_latents = overlap > 0 ? 3 : 2;
    o.overlap = overlap;
    St st(dit.get(), vae.get(), mc, o);
    bool stopping = false;
    if (told) {
      st.set_progress([&](St::Step s, int d, int n, std::int64_t f0,
                          std::int64_t f1) {
        evs->push_back({s, d, n, f0, f1});
        if (stop_at >= 0 && (int)evs->size() > stop_at) { stopping = true; }
      });
    }
    auto stop = [&] { return stopping; };
    auto drain = [&] {
      St::Frame f;
      while (st.next(&f)) {
        out->emplace_back(f.px, f.px + (std::size_t)3 * f.h * f.w);
      }
    };
    double at_stop = -1;
    for (int i = 0; i < frames; ++i) {
      if (stopping && at_stop < 0) { at_stop = st.encode_meter().gflop; }
      std::string e;
      EXPECT_TRUE(st.push(in[(std::size_t)i].data(), h, w, &e, stop));
      EXPECT_TRUE(e.empty());
      drain();
    }
    if (stopping && at_stop < 0) { at_stop = st.encode_meter().gflop; }
    std::string e;
    EXPECT_TRUE(st.finish(&e, stop));
    drain();
    if (encoded != nullptr) {
      encoded[0] = at_stop;
      encoded[1] = st.encode_meter().gflop;
    }
  };
  std::vector<Ev> none;
  std::vector<std::vector<float>> plain, told_out;
  run(false, -1, &none, &plain);
  ASSERT_TRUE((int)plain.size() == T);
  std::vector<Ev> evs;
  run(true, -1, &evs, &told_out);
  ASSERT_TRUE(told_out.size() == plain.size());
  for (std::size_t i = 0; i < plain.size(); ++i) {
    EXPECT_TRUE(told_out[i] == plain[i]);   // telling changes nothing
  }
  // Each chunk: read to its total, its blocks 0 .. all, its frames all
  // decoded; the chunks' frames 1-5 and 6-13 (0-based 0..4, 5..12).
  const std::int64_t firsts[] = {0, 5}, lasts[] = {4, 12};
  for (int c = 0; c < 2; ++c) {
    bool read = false, restored = false, decoded = false;
    for (const Ev& e : evs) {
      if (e.first != firsts[c]) { continue; }
      if (e.s == St::Step::kEncode && e.total > 0 && e.done == e.total) {
        read = true;
      }
      if (e.s == St::Step::kRestore && e.total == cfg.blocks &&
          e.done == cfg.blocks && e.last == lasts[c]) {
        restored = true;
      }
      if (e.s == St::Step::kDecode && e.done == e.total &&
          e.total == lasts[c] - firsts[c] + 1 && e.last == lasts[c]) {
        decoded = true;
      }
    }
    std::printf("  chunk %d: read %d restored %d decoded %d\n", c, read,
                restored, decoded);
    EXPECT_TRUE(restored && decoded);
    if (c == 1) { EXPECT_TRUE(read); }
  }
  // Nothing goes backwards within a step of a chunk.
  for (std::size_t i = 1; i < evs.size(); ++i) {
    const Ev& a = evs[i - 1];
    const Ev& b = evs[i];
    if (a.s == b.s && a.first == b.first && a.total == b.total) {
      EXPECT_TRUE(b.done >= a.done);
    }
  }
  // A stop between the second chunk's blocks: its forward abandoned, the
  // first chunk's frames alone out, no error.
  std::size_t mid = 0;
  for (std::size_t i = 0; i < evs.size(); ++i) {
    if (evs[i].s == St::Step::kRestore && evs[i].first == 5 &&
        evs[i].done == 3) {
      mid = i;
      break;
    }
  }
  ASSERT_TRUE(mid > 0);
  std::vector<Ev> e2;
  std::vector<std::vector<float>> o2;
  double enc[2] = {-1, -1};
  run(true, (int)mid, &e2, &o2, 0, T, enc);
  std::printf("  stopped in a forward: %zu frames out; encode %.3f GFLOP "
              "at the stop, %.3f at the end\n", o2.size(), enc[0], enc[1]);
  EXPECT_TRUE(o2.size() == 5);
  EXPECT_TRUE(enc[0] >= 0 && enc[1] == enc[0]);   // nothing encoded after
  // A stop inside the FIRST chunk of an 11-frame clip: six frames still
  // come, and the end pads two -- none of them encoded, nothing out.
  std::size_t early = 0;
  for (std::size_t i = 0; i < evs.size(); ++i) {
    if (evs[i].s == St::Step::kRestore && evs[i].first == 0 &&
        evs[i].done == 3) {
      early = i;
      break;
    }
  }
  ASSERT_TRUE(early > 0);
  std::vector<Ev> e6;
  std::vector<std::vector<float>> o6;
  double enc6[2] = {-1, -1};
  run(true, (int)early, &e6, &o6, 0, 11, enc6);
  std::printf("  stopped in the first chunk of 11 frames: %zu out; encode "
              "%.3f GFLOP at the stop, %.3f at the end\n", o6.size(),
              enc6[0], enc6[1]);
  EXPECT_TRUE(o6.empty());
  EXPECT_TRUE(enc6[0] >= 0 && enc6[1] == enc6[0]);
  // A stop right after the 7th frame is read (7 in: the end would pad
  // two): the end encodes nothing.
  std::size_t read7 = 0;
  for (std::size_t i = 0; i < evs.size(); ++i) {
    if (evs[i].s == St::Step::kEncode && evs[i].first == 5 &&
        evs[i].done == 2) {
      read7 = i;
      break;
    }
  }
  ASSERT_TRUE(read7 > 0);
  std::vector<Ev> e7;
  std::vector<std::vector<float>> o7;
  double enc7[2] = {-1, -1};
  run(true, (int)read7, &e7, &o7, 0, T, enc7);
  std::printf("  stopped after 7 frames read: %zu out; encode %.3f GFLOP at "
              "the stop, %.3f at the end\n", o7.size(), enc7[0], enc7[1]);
  EXPECT_TRUE(o7.size() == 5);
  EXPECT_TRUE(enc7[0] >= 0 && enc7[1] == enc7[0]);
  for (const Ev& e : e2) {
    if (e.s == St::Step::kRestore && e.first == 5) {
      EXPECT_TRUE(e.done <= 3);   // no block after the stop
    }
  }
  // A stop between the first chunk's latents decoded: the frames of the
  // latents decoded before it alone.
  std::size_t dec = 0;
  for (std::size_t i = 0; i < evs.size(); ++i) {
    if (evs[i].s == St::Step::kDecode && evs[i].first == 0 &&
        evs[i].done > 0 && evs[i].done < evs[i].total) {
      dec = i;
      break;
    }
  }
  ASSERT_TRUE(dec > 0);
  std::vector<Ev> e3;
  std::vector<std::vector<float>> o3;
  run(true, (int)dec, &e3, &o3);
  std::printf("  stopped in a decode: %zu frames out\n", o3.size());
  EXPECT_TRUE(o3.size() == (std::size_t)evs[dec].done);
  // Chunks overlapping (3 latents, 1 shared): each restore over its own
  // frames, the second's reaching back into the first's -- 1-9, 6-13.
  std::vector<Ev> e4;
  std::vector<std::vector<float>> o4;
  run(true, -1, &e4, &o4, 1);
  EXPECT_TRUE((int)o4.size() == T);
  bool r0 = false, r1 = false;
  for (const Ev& e : e4) {
    if (e.s != St::Step::kRestore || e.done != e.total) { continue; }
    r0 = r0 || (e.first == 0 && e.last == 8);
    r1 = r1 || (e.first == 5 && e.last == 12);
  }
  std::printf("  overlapping chunks: 1-9 %d, 6-13 %d\n", r0, r1);
  EXPECT_TRUE(r0 && r1);
  // ...a 9-frame clip, its one chunk ending with it: no read told for a
  // chunk that will not run (the next start points back into the
  // overlap, frames 6-9).
  std::vector<Ev> e8;
  std::vector<std::vector<float>> o8;
  run(true, -1, &e8, &o8, 1, 9);
  EXPECT_TRUE(o8.size() == 9);
  bool ghost = false;
  for (const Ev& e : e8) {
    ghost = ghost || (e.s == St::Step::kEncode && e.first == 5);
  }
  std::printf("  a chunk ending with the clip, a read after it: %d\n",
              ghost);
  EXPECT_TRUE(!ghost);
  // A short last chunk (11 frames: the second chunk 6-11, padded): its
  // read reaches its frames' end, not a full chunk's.
  std::vector<Ev> e5;
  std::vector<std::vector<float>> o5;
  run(true, -1, &e5, &o5, 0, 11);
  EXPECT_TRUE(o5.size() == 11);
  bool read_whole = false;
  for (const Ev& e : e5) {
    if (e.s == St::Step::kEncode && e.first == 5 && e.last == 10 &&
        e.done == e.total && e.total == 6) {
      read_whole = true;
    }
  }
  std::printf("  a short last chunk read whole: %d\n", read_whole);
  EXPECT_TRUE(read_whole);
}

// A STOP between the transformer's blocks abandons its forward, on the
// STREAMED path too -- the slot pair, the pending keep, the q|k|v staged
// ahead: the next forward is the same to the bit as one on a fresh load.
// Abandoned after the first block and before the last, every block
// streamed with residency keeping them; at the keep's wait
// (VPIPE_SEEDVR2_PROMOTE_INLINE) and with no slots.
TEST(seedvr2, an_abandoned_streamed_forward_leaves_the_next_whole)
{
  const char* root = env_("VPIPE_SEEDVR2_TEST_MODEL_PATH");
  if (root == nullptr) {
    std::printf("  [skip] VPIPE_SEEDVR2_TEST_MODEL_PATH (Comfy-Org/SeedVR2) "
                "unset\n");
    return;
  }
  Seedvr2UpscaleStage::Files files;
  std::string err;
  ASSERT_TRUE(Seedvr2UpscaleStage::resolve_files(root, "3b", "fp16", &files,
                                                 &err));
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MetalSeedVr2Dit::Grid g;
  g.t = 2;
  g.h = 6;
  g.w = 8;
  const std::size_t n = (std::size_t)16 * g.cells();
  auto buf = [&](double k) {
    SharedBuffer b = mc->make_shared_buffer(n * 4);
    float* f = (float*)b.contents();
    for (std::size_t i = 0; i < n; ++i) {
      f[i] = (float)std::sin(k * (double)i + 0.3);
    }
    return b;
  };
  const SharedBuffer noise = buf(0.731), cond = buf(1.917);
  auto load = [&] {
    auto wd = genai::WeightSet::open(files.dit, nullptr);
    MetalSeedVr2Dit::Config cfg;
    EXPECT_TRUE(MetalSeedVr2Dit::config_from_weights(wd->src(), &cfg, &err));
    cfg.autotune = false;
    cfg.resident_blocks = 0;
    auto d = MetalSeedVr2Dit::load(wd, mc, cfg, &err);
    if (d) {
      d->set_residency_reserve(0);
      d->set_residency_schedule(4);
    }
    return d;
  };
  auto full = [&](MetalSeedVr2Dit* d) {
    SharedBuffer out;
    std::string e;
    EXPECT_TRUE(d->forward(noise, cond, g, 1000.0f, true, &out, &e));
    const float* f = (const float*)out.contents();
    return std::vector<float>(f, f + n);
  };
  std::vector<float> want;
  {
    auto d = load();
    ASSERT_TRUE(d != nullptr && d->streams());
    want = full(d.get());
  }
  struct Arm {
    const char* name;
    const char* env;
  };
  const Arm arms[] = {{"slots", nullptr},
                      {"promoted inline", "VPIPE_SEEDVR2_PROMOTE_INLINE"},
                      {"no slots", "VPIPE_SEEDVR2_NO_SLOTS"}};
  for (const Arm& a : arms) {
    if (a.env != nullptr) { ::setenv(a.env, "1", 1); }
    for (int at : {1, -1}) {
      auto d = load();
      ASSERT_TRUE(d != nullptr && d->streams());
      int nrun = 0, last = 0;
      SharedBuffer out;
      std::string e;
      const bool done = d->forward(
          noise, cond, g, 1000.0f, true, &out, &e, [&](int k, int total) {
            nrun = total;
            last = k;
            return k < (at > 0 ? at : total - 1);
          });
      EXPECT_TRUE(!done && e.empty());
      const std::vector<float> got = full(d.get());
      const bool same = std::memcmp(got.data(), want.data(), n * 4) == 0;
      std::printf("  %s, abandoned after block %d of %d: next forward %s; "
                  "%d kept\n", a.name, last, nrun,
                  same ? "IDENTICAL" : "DIFFERENT", d->kept_blocks());
      EXPECT_TRUE(same);
    }
    if (a.env != nullptr) { ::unsetenv(a.env); }
  }
}

// THE STAGE: frames in, the restored frames out in order with their
// sideband, each the library's (resize + stream) BYTE FOR BYTE -- a clip
// in chunks with an overlap, and pictures of two sizes, each alone; a
// second launch the first's; the working set booked at the first frame
// at least what the device grows by, and nothing left booked after.
TEST(seedvr2, the_stage_restores_as_the_library)
{
  const char* root = env_("VPIPE_SEEDVR2_TEST_MODEL_PATH");
  if (root == nullptr) {
    std::printf("  [skip] VPIPE_SEEDVR2_TEST_MODEL_PATH (Comfy-Org/SeedVR2) "
                "unset\n");
    return;
  }
  Seedvr2UpscaleStage::Files files;
  std::string err;
  ASSERT_TRUE(Seedvr2UpscaleStage::resolve_files(root, "3b", "fp16", &files,
                                                 &err));
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  struct Arm {
    const char* name;
    std::vector<std::pair<int, int>> sizes;
    bool pictures;
    int chunk_frames, overlap;
    double scale;
    int tile;
  };
  const std::vector<std::pair<int, int>> clip(9, {24, 30});
  const Arm arms[] = {
      {"clip, chunks of 5 overlapping 1", clip, false, 5, 1, 2.0, 0},
      {"pictures of two sizes", {{20, 26}, {33, 21}}, true, 0, 0, 1.5, 0},
      {"a picture in 128-pixel VAE tiles", {{100, 140}}, true, 0, 0, 2.0,
       128},
      {"a clip in 128-pixel VAE tiles", std::vector<std::pair<int, int>>(
                                             6, {90, 110}),
       false, 5, 0, 2.0, 128},
  };
  for (const Arm& a : arms) {
    std::vector<std::vector<std::uint8_t>> want;
    {
      auto wd = genai::WeightSet::open(files.dit, nullptr);
      auto wv = genai::WeightSet::open(files.vae, nullptr);
      MetalSeedVr2Dit::Config cfg;
      ASSERT_TRUE(MetalSeedVr2Dit::config_from_weights(wd->src(), &cfg,
                                                       &err));
      auto dit = MetalSeedVr2Dit::load(wd, mc, cfg, &err);
      auto vae = genai::MetalSeedVr2Vae::load(wv, mc, true, true, &err);
      ASSERT_TRUE(dit && vae);
      // The weights as the plan books them, to the byte.
      std::printf("  held: DiT %llu / %llu booked, VAE %llu / %llu\n",
                  (unsigned long long)dit->held_bytes(),
                  (unsigned long long)MetalSeedVr2Dit::weight_bytes(cfg),
                  (unsigned long long)vae->held_bytes(),
                  (unsigned long long)genai::MetalSeedVr2Vae::weight_bytes(
                      true, true));
      EXPECT_TRUE(dit->held_bytes() == MetalSeedVr2Dit::weight_bytes(cfg));
      EXPECT_TRUE(vae->held_bytes() ==
                  genai::MetalSeedVr2Vae::weight_bytes(true, true));
      want = by_hand_(dit.get(), vae.get(), mc, a.sizes, a.scale, a.pictures,
                      a.pictures ? 1 : (a.chunk_frames - 1) / 4 + 1,
                      a.overlap, a.tile);
    }
    ASSERT_TRUE(want.size() == a.sizes.size());
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<Sv2Source>(
        &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
    src_u->sizes = a.sizes;
    src_u->allocate_oports(1);
    auto* srcp = src_u.get();
    auto* src = pl->insert_stage(std::move(src_u));
    FlexData cfg = FlexData::make_object();
    auto o = cfg.as_object();
    o.insert_or_assign("hf_dir", FlexData::make_string(root));
    o.insert_or_assign("dit_format", FlexData::make_string("fp16"));
    o.insert_or_assign("scale", FlexData::make_real(a.scale));
    o.insert_or_assign("mode", FlexData::make_string(a.pictures ? "pictures"
                                                                : "video"));
    o.insert_or_assign("chunk_frames", FlexData::make_int(a.chunk_frames));
    o.insert_or_assign("temporal_overlap", FlexData::make_int(a.overlap));
    o.insert_or_assign("vae_tile", FlexData::make_int(a.tile > 0 ? a.tile
                                                                 : -1));
    auto* sv = static_cast<Seedvr2UpscaleStage*>(pl->insert_stage(
        std::make_unique<Seedvr2UpscaleStage>(
            &sess, "sv", std::vector<InEdge>{{src, 0}}, cfg)));
    ASSERT_TRUE(sv->config_error().empty());
    auto* sink = static_cast<Sv2Sink*>(pl->insert_stage(
        std::make_unique<Sv2Sink>(&sess, "sink",
                                  std::vector<InEdge>{{sv, 0}},
                                  FlexData::make_object())));
    std::vector<std::vector<std::uint8_t>> first;
    for (int launch = 0; launch < 2; ++launch) {
      std::atomic<std::size_t> base{0}, peak{0};
      std::atomic<bool> armed{false}, going{true};
      srcp->before = [&]() {
        base.store(mc->memory_budget().allocated);
        peak.store(base.load());
        armed.store(true);
      };
      std::thread sampler([&] {
        while (going.load()) {
          if (armed.load()) {
            const std::size_t now = mc->memory_budget().allocated;
            if (now > peak.load()) { peak.store(now); }
          }
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
      });
      bool ok = false;
      {
        PipelineRuntime rt(pl.get(), &sess);
        ok = rt.launch();
        if (ok) { rt.wait_idle(); }
        going.store(false);
        sampler.join();
        if (ok) { rt.stop(); }
      }
      ASSERT_TRUE(ok);
      EXPECT_TRUE(sink->ordered);
      EXPECT_TRUE(sink->got.size() == a.sizes.size());
      bool same = sink->got.size() == want.size();
      for (std::size_t i = 0; same && i < want.size(); ++i) {
        same = sink->got[i] == want[i];
      }
      const double grew = (double)(peak.load() - base.load()) / (1 << 20);
      // The blocks residency keeps arrive during the run: inside the
      // weights' claim (the whole stack on this box), not the scratch's.
      const double kept = (double)sv->kept_bytes() / (1 << 20);
      std::printf("  %s, launch %d: %zu frames, the library's %s; device "
                  "grew %.1f MB, booked %.1f + %.1f of blocks kept; left "
                  "booked %zu\n",
                  a.name, launch, sink->got.size(), same ? "IDENTICAL" : "NO",
                  grew, sink->booked / (double)(1 << 20), kept,
                  mgr->declared_scratch("seedvr2-upscale:sv"));
      EXPECT_TRUE(same);
      EXPECT_TRUE(grew <= sink->booked / (double)(1 << 20) + kept + 1.0);
      EXPECT_TRUE(mgr->declared_scratch("seedvr2-upscale:sv") == 0);
      if (launch == 0) {
        first = sink->got;
      } else {
        EXPECT_TRUE(first == sink->got);
      }
      EXPECT_TRUE(sv->loads() == launch + 1);
    }
  }
}

// A print of the bookings at sizes (no model): VPIPE_SEEDVR2_BOOK=1.
TEST(seedvr2, bookings_at_sizes)
{
  if (env_("VPIPE_SEEDVR2_BOOK") == nullptr) { return; }
  MetalSeedVr2Dit::Config c;
  c.dim = 2560; c.heads = 20; c.blocks = 32; c.mm_layers = 10;
  c.ffn = 6912; c.swiglu = true; c.out_norm = true;
  for (auto [h, w] : std::vector<std::pair<int, int>>{
           {1536, 2304}, {1080, 1920}, {2160, 3840}, {1024, 1024}}) {
    for (int T : {1, 21}) {
      MetalSeedVr2Dit::Grid g;
      g.t = (T - 1) / 4 + 1;
      g.h = (h + 15) / 16 * 2;
      g.w = (w + 15) / 16 * 2;
      std::printf("  %dx%d x%d: dit %.0f MB, enc %.0f, dec %.0f, run %.0f\n",
                  w, h, T, MetalSeedVr2Dit::scratch_bytes(c, g) / 1048576.0,
                  genai::MetalSeedVr2Vae::encode_bytes(T, g.h * 8, g.w * 8) /
                      1048576.0,
                  genai::MetalSeedVr2Vae::decode_bytes(g.t, g.h, g.w) /
                      1048576.0,
                  genai::Seedvr2Stream::run_bytes(c, h, w, g.t, T,
                      genai::Seedvr2Stream::Color::kNone) / 1048576.0);
    }
  }
}

// The files a graph names resolve as the stage reads them, and model-detect
// tags them `seedvr2`: ComfyUI's repo root (a variant and format picked),
// one of its DiT files (the VAE in the sibling vae/). Empty files: only
// the names are read.
TEST(seedvr2, files_resolve_and_are_detected)
{
  const fs::path root =
      fs::temp_directory_path() / ("seedvr2-files-" + std::to_string(getpid()));
  fs::create_directories(root / "diffusion_models");
  fs::create_directories(root / "vae");
  for (const char* f : {"diffusion_models/seedvr2_3b_int8_convrot."
                        "safetensors",
                        "diffusion_models/seedvr2_7b_fp16.safetensors",
                        "vae/seedvr2_ema_vae_fp16.safetensors"}) {
    std::ofstream(root / f) << "x";
  }
  Seedvr2UpscaleStage::Files f;
  std::string err;
  EXPECT_TRUE(Seedvr2UpscaleStage::resolve_files(root.string(), "3b", "auto",
                                                 &f, &err));
  EXPECT_TRUE(fs::path(f.dit).filename() ==
              "seedvr2_3b_int8_convrot.safetensors");
  EXPECT_TRUE(fs::path(f.vae).filename() ==
              "seedvr2_ema_vae_fp16.safetensors");
  // 3b in fp16 is not there; 7b sharp neither.
  EXPECT_FALSE(Seedvr2UpscaleStage::resolve_files(root.string(), "3b",
                                                  "fp16", &f, &err));
  EXPECT_TRUE(err.find("seedvr2_3b_") != std::string::npos);
  EXPECT_FALSE(Seedvr2UpscaleStage::resolve_files(root.string(), "7b_sharp",
                                                  "auto", &f, &err));
  // A DiT file finds the VAE one folder up.
  Seedvr2UpscaleStage::Files g;
  EXPECT_TRUE(Seedvr2UpscaleStage::resolve_files(
      (root / "diffusion_models/seedvr2_7b_fp16.safetensors").string(), "3b",
      "auto", &g, &err));
  EXPECT_TRUE(fs::path(g.dit).filename() == "seedvr2_7b_fp16.safetensors" &&
              !g.vae.empty());
  for (const fs::path& p :
       {root, root / "diffusion_models/seedvr2_7b_fp16.safetensors"}) {
    const DetectedModel d = detect_model_dir(p.string(), "");
    std::printf("  %s: '%s' by %s, %s %s\n", p.filename().c_str(),
                d.model_type.c_str(), d.detected_by.c_str(), d.family.c_str(),
                d.version.c_str());
    EXPECT_TRUE(d.model_type == "seedvr2" && d.family == "SeedVR2");
  }
  // Python's round, half to even: 2.5 -> 2, 3.5 -> 4.
  int oh = 0, ow = 0;
  Seedvr2UpscaleStage::output_size(5, 7, 0.5, 0, 0, &oh, &ow);
  EXPECT_TRUE(oh == 2 && ow == 4);
  Seedvr2UpscaleStage::output_size(5, 7, 0.5, 64, 32, &oh, &ow);
  EXPECT_TRUE(oh == 32 && ow == 64);
  fs::remove_all(root);
}

// THE ACCELERATION ARMS (matrix cores only): the int8 tiers on the DiT's
// block projections and SageAttention in its window attention, over the
// full 3B stack's golden -- engaged, held == booked, a forward's device
// growth under scratch_bytes, and the velocity within a gross bar of the
// reference's bf16 distance. VPIPE_SEEDVR2_ACCEL_ARMS lists the arms
// ("accurate,fast,token,token_plain,sage,pv8,token+pv8"); unset, all.
TEST(seedvr2, dit_acceleration_arms)
{
  const std::vector<fs::path> cases = cases_("dit3b-full");
  if (cases.empty()) {
    std::printf("  [skip] VPIPE_SEEDVR2_GOLDEN has no dit3b-full case\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) {
    std::printf("  [skip] no matrix cores\n");
    return;
  }
  std::string arms =
      "none,accurate,fast,token,token_plain,sage,pv8,token+pv8";
  if (const char* e = env_("VPIPE_SEEDVR2_ACCEL_ARMS")) { arms = e; }
  const fs::path dir = cases.front();
  const FlexData meta = read_json_(dir / "meta.json");
  const std::string ckpt = str_(meta, "ckpt");
  if (!fs::exists(ckpt)) { return; }
  const std::vector<double> grid = nums_(meta, "grid");
  MetalSeedVr2Dit::Grid g;
  g.t = (int)grid[0];
  g.h = (int)grid[1];
  g.w = (int)grid[2];
  const std::vector<float> noise = read_f32_(dir / "noise.f32");
  const std::vector<float> cond = read_f32_(dir / "cond.f32");
  const std::vector<float> want = read_f32_(dir / "v_f32.f32");
  const double bar = num_(meta, "bf16_rel");
  std::size_t a = 0;
  while (a < arms.size()) {
    const std::size_t b = std::min(arms.find(',', a), arms.size());
    const std::string arm = arms.substr(a, b - a);
    a = b + 1;
    auto ws = genai::WeightSet::open(ckpt, nullptr);
    MetalSeedVr2Dit::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalSeedVr2Dit::config_from_weights(ws->src(), &cfg, &err));
    const std::string tier = arm.substr(0, arm.find('+'));
    const int t = tier == "accurate" ? 0 : tier == "fast" ? 1
                  : tier == "token" ? 2 : tier == "token_plain" ? 3 : -1;
    cfg.i8_tier = genai::relayvsr::effective_i8_tier(t, true);
    cfg.sage_attn = arm.find("sage") != std::string::npos ||
                    arm.find("pv8") != std::string::npos;
    cfg.sage_pv8 = arm.find("pv8") != std::string::npos;
    cfg.autotune = false;
    auto dit = MetalSeedVr2Dit::load(ws, mc, cfg, &err);
    if (!dit) { std::printf("  %s: load: %s\n", arm.c_str(), err.c_str()); }
    ASSERT_TRUE(dit != nullptr);
    if (!dit) { continue; }
    const SharedBuffer nb = upload_(mc, noise), cb = upload_(mc, cond);
    // The first forward, which makes the scratch (its output allocated
    // before, so it is not counted).
    SharedBuffer out = mc->make_shared_buffer(want.size() * 4);
    const std::size_t base = mc->memory_budget().allocated;
    std::atomic<std::size_t> peak{base};
    std::atomic<bool> going{true};
    std::thread sampler([&] {
      while (going.load()) {
        const std::size_t now = mc->memory_budget().allocated;
        if (now > peak.load()) { peak.store(now); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    const bool ok = dit->forward(nb, cb, g, 1000.0f, false, &out, &err);
    going.store(false);
    sampler.join();
    ASSERT_TRUE(ok);
    const double r = rel_((const float*)out.contents(), want.data(),
                          want.size());
    const double grew = (double)(peak.load() - base) / 1e6;
    const double booked = MetalSeedVr2Dit::scratch_bytes(dit->config(), g) /
                          1e6;
    std::printf("  %s: velocity %.5f from fp32 (%.2fx the ref bf16); int8 "
                "GEMMs %ld, Sage %ld; held %llu / booked %llu; forward grew "
                "%.1f MB, booked %.1f\n",
                arm.c_str(), r, r / bar, dit->i8_gemms(),
                dit->sage_attentions(),
                (unsigned long long)dit->held_bytes(),
                (unsigned long long)MetalSeedVr2Dit::weight_bytes(
                    dit->config()),
                grew, booked);
    EXPECT_TRUE(r <= 6.0 * bar);
    if (t >= 0) { EXPECT_TRUE(dit->i8_gemms() > 0); }
    if (cfg.sage_attn) { EXPECT_TRUE(dit->sage_attentions() > 0); }
    EXPECT_TRUE(dit->held_bytes() ==
                MetalSeedVr2Dit::weight_bytes(dit->config()));
    // A few MB of pipelines and tables the first use of a kernel makes.
    EXPECT_TRUE(grew <= booked + 8.0);
  }
}

// THE SPEED, through the stream as the stage drives it: a picture
// (VPIPE_SEEDVR2_BENCH=pic, 384x576 resized 4x to 1536x2304, the VAE in
// 512-pixel tiles where it does not fit whole) or a clip (=clip, 21 frames
// of 960x544, one chunk). VPIPE_SEEDVR2_BENCH_ARMS as the acceleration
// test's ("none,token,token+pv8"); VPIPE_SEEDVR2_BENCH_DIT a DiT file.
TEST(seedvr2, bench)
{
  const char* what = env_("VPIPE_SEEDVR2_BENCH");
  const char* root = env_("VPIPE_SEEDVR2_TEST_MODEL_PATH");
  if (what == nullptr || root == nullptr) {
    std::printf("  [skip] VPIPE_SEEDVR2_BENCH / _TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  Seedvr2UpscaleStage::Files files;
  std::string err;
  ASSERT_TRUE(Seedvr2UpscaleStage::resolve_files(root, "3b", "fp16", &files,
                                                 &err));
  if (const char* d = env_("VPIPE_SEEDVR2_BENCH_DIT")) { files.dit = d; }
  const bool pic = std::string(what) == "pic";
  const int H = pic ? 1536 : 544, W = pic ? 2304 : 960;
  const int frames = pic ? 1 : 21;
  std::string arms = "none";
  if (mc->supports_matrix_cores()) { arms = "none,token,token+pv8"; }
  if (const char* e = env_("VPIPE_SEEDVR2_BENCH_ARMS")) { arms = e; }
  auto wv = genai::WeightSet::open(files.vae, nullptr);
  auto vae = genai::MetalSeedVr2Vae::load(wv, mc, true, true, &err);
  ASSERT_TRUE(vae != nullptr);
  // A smooth, structured picture (gradients and stripes), moving a little.
  std::vector<float> px((std::size_t)3 * H * W);
  std::size_t a = 0;
  while (a < arms.size()) {
    const std::size_t b = std::min(arms.find(',', a), arms.size());
    const std::string arm = arms.substr(a, b - a);
    a = b + 1;
    auto ws = genai::WeightSet::open(files.dit, nullptr);
    MetalSeedVr2Dit::Config cfg;
    ASSERT_TRUE(MetalSeedVr2Dit::config_from_weights(ws->src(), &cfg, &err));
    const std::string tier = arm.substr(0, arm.find('+'));
    const int t = tier == "accurate" ? 0 : tier == "fast" ? 1
                  : tier == "token" ? 2 : tier == "token_plain" ? 3 : -1;
    cfg.i8_tier = genai::relayvsr::effective_i8_tier(t, true);
    cfg.sage_attn = arm.find("pv8") != std::string::npos ||
                    arm.find("sage") != std::string::npos;
    cfg.sage_pv8 = arm.find("pv8") != std::string::npos;
    cfg.autotune = false;
    auto dit = MetalSeedVr2Dit::load(ws, mc, cfg, &err);
    ASSERT_TRUE(dit != nullptr);
    if (!dit) { continue; }
    genai::Seedvr2Stream::Options o;
    o.chunk_latents = pic ? 1 : (frames + 2) / 4 + 1;
    const std::uint64_t wset =
        (std::uint64_t)(mc->memory_budget().recommended * 0.9);
    o.tile = genai::Seedvr2Stream::run_bytes(dit->config(), H, W,
                                             o.chunk_latents, frames,
                                             o.color) < wset
                 ? 0
                 : 512;
    genai::Seedvr2Stream st(dit.get(), vae.get(), mc, o);
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; ++f) {
      for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < H; ++y) {
          for (int x = 0; x < W; ++x) {
            px[((std::size_t)c * H + y) * W + x] =
                0.5f + 0.25f * std::sin(0.05f * (x + 3 * f) + c) *
                           std::cos(0.031f * y) +
                0.15f * (float)((x / 7 + y / 11) % 2);
          }
        }
      }
      ASSERT_TRUE(st.push(px.data(), H, W, &err));
      genai::Seedvr2Stream::Frame fr;
      while (st.next(&fr)) {}
    }
    ASSERT_TRUE(st.finish(&err));
    genai::Seedvr2Stream::Frame fr;
    while (st.next(&fr)) {}
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
    auto m = [](const genai::Seedvr2Stream::Meter& x) {
      return fmt("{:.1f} s {:.1f} TFLOP/s", x.s,
                 x.s > 0 ? x.gflop * 1e-3 / x.s : 0.0)();
    };
    std::printf("  %s %dx%d x %d, VAE %s: %.1f s -- DiT %s, encode %s, "
                "decode %s\n",
                arm.c_str(), W, H, frames,
                o.tile > 0 ? "in 512-px tiles" : "whole", s,
                m(st.dit_meter()).c_str(), m(st.encode_meter()).c_str(),
                m(st.decode_meter()).c_str());
  }
}

namespace {

// One forward of a full-stack DiT golden under `cfg`'s settings.
struct DitRun {
  std::vector<float> v;
  std::uint64_t held = 0, booked = 0;
  int hits = 0, relaid = 0, resident = 0, staged = 0, deferred = 0;
  long ane = 0, ane_qkv = 0;
  bool ok = false;
};

DitRun
run_dit_(MetalCompute* mc, const fs::path& dir, const std::string& ckpt,
         const std::function<void(MetalSeedVr2Dit::Config&)>& set,
         int forwards = 1, bool residency = false)
{
  DitRun out;
  const FlexData meta = read_json_(dir / "meta.json");
  auto ws = genai::WeightSet::open(ckpt, nullptr);
  MetalSeedVr2Dit::Config cfg;
  std::string err;
  if (!ws || !MetalSeedVr2Dit::config_from_weights(ws->src(), &cfg, &err)) {
    return out;
  }
  set(cfg);
  auto dit = MetalSeedVr2Dit::load(ws, mc, cfg, &err);
  if (!dit) {
    std::printf("    load: %s\n", err.c_str());
    return out;
  }
  const std::vector<double> grid = nums_(meta, "grid");
  MetalSeedVr2Dit::Grid g;
  g.t = (int)grid[0];
  g.h = (int)grid[1];
  g.w = (int)grid[2];
  const SharedBuffer nb = upload_(mc, read_f32_(dir / "noise.f32"));
  const SharedBuffer cb = upload_(mc, read_f32_(dir / "cond.f32"));
  if (residency) {
    dit->set_residency_reserve(0);
    dit->set_residency_schedule(4);
  }
  SharedBuffer o;
  for (int f = 0; f < forwards; ++f) {
    if (!dit->forward(nb, cb, g, 1000.0f, false, &o, &err)) {
      std::printf("    forward: %s\n", err.c_str());
      return out;
    }
  }
  const float* p = (const float*)o.contents();
  out.v.assign(p, p + (std::size_t)g.cells() * 16);
  out.held = dit->held_bytes();
  out.booked = MetalSeedVr2Dit::weight_bytes(dit->config());
  out.hits = dit->prefetch_hits();
  out.relaid = dit->slot_relayouts();
  out.resident = dit->resident_blocks();
  out.ane = dit->ane_rows();
  out.ane_qkv = dit->ane_qkv_rows();
  out.staged = dit->ane_staged_ahead();
  out.deferred = dit->deferred_keeps();
  out.ok = true;
  return out;
}

}  // namespace

// BLOCK STREAMING: the first K blocks held, the rest through the slot pair
// -- BIT-IDENTICAL to every block held, at K across the 3B's separate /
// shared boundary (the slots rebuilt there), with the slots off
// (VPIPE_SEEDVR2_NO_SLOTS: a block read per acquire), and twice in a row
// (the second forward's reads all ahead); held == booked to the byte. Over
// every full-stack golden, the fp16 3B and 7B; VPIPE_SEEDVR2_DIT_FILE runs
// another file of the model (the int8 ConvRot repack). On matrix cores the
// int8 tiers too, where a streamed slot rebuilds its held layout after
// each read: VPIPE_SEEDVR2_STREAM_TIERS lists them (default
// "none,accurate,fast,token").
TEST(seedvr2, streamed_blocks_are_the_resident_ones)
{
  const std::vector<fs::path> cases = cases_("dit");
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  std::string tiers = "none";
  if (mc->supports_matrix_cores()) { tiers = "none,accurate,fast,token"; }
  if (const char* e = env_("VPIPE_SEEDVR2_STREAM_TIERS")) { tiers = e; }
  int ran = 0;
  for (const fs::path& dir : cases) {
    if (dir.filename().string().find("full") == std::string::npos) {
      continue;
    }
    const FlexData meta = read_json_(dir / "meta.json");
    std::string ckpt = str_(meta, "ckpt");
    if (const char* o = env_("VPIPE_SEEDVR2_DIT_FILE")) {
      const bool is7 = std::string(o).find("7b") != std::string::npos;
      if (is7 != (ckpt.find("7b") != std::string::npos)) { continue; }
      ckpt = o;
    }
    if (!fs::exists(ckpt)) { continue; }
    std::size_t a = 0;
    while (a < tiers.size()) {
      const std::size_t b = std::min(tiers.find(',', a), tiers.size());
      const std::string tier = tiers.substr(a, b - a);
      a = b + 1;
      const int t = tier == "accurate" ? 0 : tier == "fast" ? 1
                    : tier == "token" ? 2 : tier == "token_plain" ? 3 : -1;
      auto with = [&](int K) {
        return [=](MetalSeedVr2Dit::Config& c) {
          c.i8_tier = genai::relayvsr::effective_i8_tier(t, true);
          c.autotune = false;
          c.resident_blocks = K;
        };
      };
      const DitRun want = run_dit_(mc, dir, ckpt, with(-1));
      ASSERT_TRUE(want.ok && want.held == want.booked);
      for (int K : {0, 5, 12}) {
        const DitRun got = run_dit_(mc, dir, ckpt, with(K), 2);
        ASSERT_TRUE(got.ok);
        const bool same = got.v.size() == want.v.size() &&
                          std::memcmp(got.v.data(), want.v.data(),
                                      want.v.size() * 4) == 0;
        std::printf("  %s %s, %d held: %s; held %llu, booked %llu; %d "
                    "reads ahead, %d slot rebuilds\n",
                    dir.filename().c_str(), tier.c_str(), K,
                    same ? "IDENTICAL" : "DIFFERENT",
                    (unsigned long long)got.held,
                    (unsigned long long)got.booked, got.hits, got.relaid);
        EXPECT_TRUE(same);
        // Booked at the widest slot; a slot rebuilt for the 3B's shared
        // blocks ends the forward smaller.
        EXPECT_TRUE(got.relaid > 0 ? got.held <= got.booked
                                   : got.held == got.booked);
        EXPECT_TRUE(got.hits > 0);
        EXPECT_TRUE(got.resident == K);
      }
      // The slots off: every streamed block read per acquire.
      ::setenv("VPIPE_SEEDVR2_NO_SLOTS", "1", 1);
      const DitRun ns = run_dit_(mc, dir, ckpt, with(3), 2);
      ::unsetenv("VPIPE_SEEDVR2_NO_SLOTS");
      const bool same = ns.ok && std::memcmp(ns.v.data(), want.v.data(),
                                             want.v.size() * 4) == 0;
      std::printf("  %s %s, no slots: %s\n", dir.filename().c_str(),
                  tier.c_str(), same ? "IDENTICAL" : "DIFFERENT");
      EXPECT_TRUE(same);
      ++ran;
    }
  }
  if (ran == 0) {
    std::printf("  [skip] VPIPE_SEEDVR2_GOLDEN has no full-stack dit case\n");
  }
}

// BLOCK RESIDENCY: every block streamed (resident_blocks 0), residency
// keeping each one it admits after it ran -- a reserve of 0, a schedule of
// several forwards -- over four forwards, each BIT-IDENTICAL to every block
// held at load; the stack whole after two forwards (a 64 GB box: the
// wired pool's probe takes it all on the first), the slot pair given back,
// and what the model holds within a page a buffer of the resident load's
// figure (MEASURED: equal). Kept blocks given back (release_kept_blocks)
// stream again and are kept again as the ratchet allows, the answer the
// same. Each kept block is finished under the NEXT block's GPU work (out
// of its slot into a spare at its wait, copied after the next commit):
// counted, and the same bits kept at the wait (VPIPE_SEEDVR2_PROMOTE_
// INLINE) and kept by a move out of the spare (VPIPE_SEEDVR2_KEEP_MOVE).
// Without slots (VPIPE_SEEDVR2_NO_SLOTS) the block MOVES out of the
// per-block read. Never reserve set: nothing kept. The tiers as
// streamed_blocks_are_the_resident_ones (VPIPE_SEEDVR2_STREAM_TIERS).
TEST(seedvr2, residency_keeps_the_streamed_blocks)
{
  const std::vector<fs::path> cases = cases_("dit");
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  std::string tiers = "none";
  if (mc->supports_matrix_cores()) { tiers = "none,accurate,fast,token"; }
  if (const char* e = env_("VPIPE_SEEDVR2_STREAM_TIERS")) { tiers = e; }
  int ran = 0;
  for (const fs::path& dir : cases) {
    if (dir.filename().string().find("full") == std::string::npos) {
      continue;
    }
    const FlexData meta = read_json_(dir / "meta.json");
    std::string ckpt = str_(meta, "ckpt");
    if (const char* o = env_("VPIPE_SEEDVR2_DIT_FILE")) {
      const bool is7 = std::string(o).find("7b") != std::string::npos;
      if (is7 != (ckpt.find("7b") != std::string::npos)) { continue; }
      ckpt = o;
    }
    if (!fs::exists(ckpt)) { continue; }
    const std::vector<double> grid = nums_(meta, "grid");
    MetalSeedVr2Dit::Grid g;
    g.t = (int)grid[0];
    g.h = (int)grid[1];
    g.w = (int)grid[2];
    const SharedBuffer nb = upload_(mc, read_f32_(dir / "noise.f32"));
    const SharedBuffer cb = upload_(mc, read_f32_(dir / "cond.f32"));
    std::size_t a = 0;
    while (a < tiers.size()) {
      const std::size_t b = std::min(tiers.find(',', a), tiers.size());
      const std::string tier = tiers.substr(a, b - a);
      a = b + 1;
      const int t = tier == "accurate" ? 0 : tier == "fast" ? 1
                    : tier == "token" ? 2 : tier == "token_plain" ? 3 : -1;
      auto with = [&](int K) {
        return [=](MetalSeedVr2Dit::Config& c) {
          c.i8_tier = genai::relayvsr::effective_i8_tier(t, true);
          c.autotune = false;
          c.resident_blocks = K;
        };
      };
      const DitRun want = run_dit_(mc, dir, ckpt, with(-1));
      ASSERT_TRUE(want.ok);
      if (!want.ok) { return; }
      auto same = [&](const SharedBuffer& o) {
        return o.byte_size() >= want.v.size() * 4 &&
               std::memcmp(o.contents(), want.v.data(),
                           want.v.size() * 4) == 0;
      };
      for (int arm = 0; arm < 5; ++arm) {
        const bool no_slots = arm == 1;
        const bool no_reserve = arm == 2;
        const bool inline_keep = arm == 3;
        const bool move_keep = arm == 4;
        if (no_slots) { ::setenv("VPIPE_SEEDVR2_NO_SLOTS", "1", 1); }
        if (inline_keep) {
          ::setenv("VPIPE_SEEDVR2_PROMOTE_INLINE", "1", 1);
        }
        if (move_keep) { ::setenv("VPIPE_SEEDVR2_KEEP_MOVE", "1", 1); }
        auto ws = genai::WeightSet::open(ckpt, nullptr);
        MetalSeedVr2Dit::Config cfg;
        std::string err;
        ASSERT_TRUE(ws && MetalSeedVr2Dit::config_from_weights(ws->src(),
                                                               &cfg, &err));
        with(0)(cfg);
        auto dit = MetalSeedVr2Dit::load(ws, mc, cfg, &err);
        ASSERT_TRUE(dit != nullptr);
        if (!dit) { ::unsetenv("VPIPE_SEEDVR2_NO_SLOTS"); return; }
        if (!no_reserve) { dit->set_residency_reserve(0); }
        dit->set_residency_schedule(4);
        SharedBuffer o;
        bool all_same = true;
        std::vector<int> kept;
        auto step = [&](int f) {
          const bool ok = dit->forward(nb, cb, g, 1000.0f, false, &o, &err);
          ASSERT_TRUE(ok);
          if (!same(o)) { std::printf("    forward %d differs\n", f); }
          all_same = all_same && ok && same(o);
          kept.push_back(dit->kept_blocks());
        };
        step(0);
        const int deferred0 = dit->deferred_keeps();
        step(1);
        // Every block kept: the pair given back (at forward 1's top, or
        // here), the holding the resident load's.
        const std::uint64_t slots_freed = dit->release_idle_slots();
        const std::uint64_t held = dit->held_bytes();
        const int nbk = cfg.blocks;
        // Half the kept blocks given back: streamed again (the pair
        // rebuilt), and kept again as the ratchet lets it.
        int after_release = 0;
        if (!no_reserve) {
          const std::uint64_t give = dit->kept_block_bytes() / 2;
          EXPECT_TRUE(dit->release_kept_blocks(give) >= give);
          after_release = dit->kept_blocks();
        }
        step(2);
        step(3);
        ::unsetenv("VPIPE_SEEDVR2_NO_SLOTS");
        ::unsetenv("VPIPE_SEEDVR2_PROMOTE_INLINE");
        ::unsetenv("VPIPE_SEEDVR2_KEEP_MOVE");
        std::printf("  %s %s%s: %s; kept %d %d (%d under the next block), "
                    "%d after release, %d %d of %d; held %llu (resident load "
                    "%llu), slots freed %llu\n",
                    dir.filename().c_str(), tier.c_str(),
                    no_slots ? ", no slots"
                    : no_reserve ? ", no reserve"
                    : inline_keep ? ", kept at the wait"
                    : move_keep ? ", kept by a move" : "",
                    all_same ? "IDENTICAL" : "DIFFERENT", kept[0], kept[1],
                    deferred0, after_release, kept[2], kept[3], nbk,
                    (unsigned long long)held,
                    (unsigned long long)want.held,
                    (unsigned long long)slots_freed);
        EXPECT_TRUE(all_same);
        if (no_reserve) {
          EXPECT_TRUE(kept[3] == 0);
          continue;
        }
        EXPECT_TRUE(kept[0] > 0);
        EXPECT_TRUE(kept[1] == nbk);
        // With a slot pair every kept block is finished under the next
        // block's GPU work; without, or inline, none.
        EXPECT_TRUE(no_slots || inline_keep ? deferred0 == 0
                                            : deferred0 == kept[0]);
        // Each kept buffer paged on its own: at most a page a buffer over
        // the resident load's figure (paged by projection), never under.
        const std::uint64_t slack = (std::uint64_t)nbk * 32 * 16384;
        EXPECT_TRUE(held >= want.held && held <= want.held + slack);
        EXPECT_TRUE(after_release < nbk && kept[2] >= after_release &&
                    kept[3] >= kept[2]);
      }
      ++ran;
    }
  }
  if (ran == 0) {
    std::printf("  [skip] VPIPE_SEEDVR2_GOLDEN has no full-stack dit case\n");
  }
}

// THE NEURAL ENGINE: the video's feed-forward and q|k|v split with the GPU
// at a pinned half (512-row chunks, VPIPE_SEEDVR2_ANE_CHUNK: the golden's
// 1920 rows are under one default 2048-row chunk, where the tier declines).
// Engaged (rows on the ANE, both modules), within the reference's bf16
// distance of fp32 by a margin, the same streamed as held, and the modules
// holding what ane_runtime_bytes books. VPIPE_SEEDVR2_ANE_TEST=1 (CoreML
// builds take a minute the first time).
TEST(seedvr2, ane_tiers_stay_close)
{
  if (env_("VPIPE_SEEDVR2_ANE_TEST") == nullptr) {
    std::printf("  [skip] VPIPE_SEEDVR2_ANE_TEST unset\n");
    return;
  }
  const std::vector<fs::path> cases = cases_("dit");
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  ::setenv("VPIPE_SEEDVR2_ANE_CHUNK", "512", 1);
  for (const fs::path& dir : cases) {
    if (dir.filename().string().find("full") == std::string::npos) {
      continue;
    }
    const FlexData meta = read_json_(dir / "meta.json");
    std::string ckpt = str_(meta, "ckpt");
    if (const char* o = env_("VPIPE_SEEDVR2_DIT_FILE")) {
      const bool is7 = std::string(o).find("7b") != std::string::npos;
      if (is7 != (ckpt.find("7b") != std::string::npos)) { continue; }
      ckpt = o;
    }
    if (!fs::exists(ckpt)) { continue; }
    const std::vector<float> want = read_f32_(dir / "v_f32.f32");
    const double bar = num_(meta, "bf16_rel");
    const DitRun gpu = run_dit_(mc, dir, ckpt,
                                [](MetalSeedVr2Dit::Config&) {});
    ASSERT_TRUE(gpu.ok);
    std::vector<float> held_ane;
    for (int arm = 0; arm < 4; ++arm) {
      auto set = [arm](MetalSeedVr2Dit::Config& c) {
        c.ane_ffn = true;
        c.ane_qkv = arm >= 1;
        c.ane_rows = 0.5f;
        if (arm == 2) { c.resident_blocks = 4; }
        if (arm == 3) { c.resident_blocks = 0; }
      };
      // Two forwards: the first builds the modules, the second runs them.
      // Arm 3 keeps every block under residency on the first.
      const DitRun got = run_dit_(mc, dir, ckpt, set, 2, arm == 3);
      ASSERT_TRUE(got.ok);
      const double r = rel_(got.v.data(), want.data(), want.size());
      const double rg = rel_(got.v.data(), gpu.v.data(), want.size());
      std::printf("  %s %s: velocity %.5f from fp32 (%.2fx the ref bf16), "
                  "%.5f from GPU-only; ANE rows ff %ld, qkv %ld\n",
                  dir.filename().c_str(),
                  arm == 0 ? "ane ffn"
                  : arm == 1 ? "ane ffn + qkv"
                  : arm == 2 ? "ane ffn + qkv, streamed"
                             : "ane ffn + qkv, streamed and kept",
                  r, r / bar, rg, got.ane, got.ane_qkv);
      std::printf("    streamed q|k|v staged ahead %d, kept under the next "
                  "block %d\n", got.staged, got.deferred);
      EXPECT_TRUE(got.ane > 0);
      if (arm >= 1) { EXPECT_TRUE(got.ane_qkv > 0); }
      EXPECT_TRUE(r <= 1.5 * bar);
      // Streamed, the ANE stages the slot's weights -- each streamed
      // block's q|k|v staged during the block before it -- and kept, the
      // copies: the held run's bits.
      if (arm == 2) { EXPECT_TRUE(got.staged > 0); }
      if (arm == 3) { EXPECT_TRUE(got.resident >= 32); }
      if (arm == 1) { held_ane = got.v; }
      if (arm >= 2) {
        EXPECT_TRUE(std::memcmp(got.v.data(), held_ane.data(),
                                held_ane.size() * 4) == 0);
      }
    }
  }
  ::unsetenv("VPIPE_SEEDVR2_ANE_CHUNK");
}
