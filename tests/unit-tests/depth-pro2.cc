// Depth Pro 2 (generative-models/depth-pro-2/, the depth-pro2 stage)
// against an fp32 restatement of the reference.
//
// Goldens come from tools/dump_depth_pro2_golden.py, which restates
// apple/ml-depth-pro-2's network and streaming (read, not run) over timm's
// DINOv3 modules: fp32 on the CPU is the truth, the reference's own bf16
// (and fp16) autocast run the bar.
//
//   VPIPE_DEPTH_PRO2_GOLDEN            the dumper's --out root (s-image,
//       b-image, l-image, h-image, s-clip, s-cache, s-stream, fov-a, ...).
//   VPIPE_DEPTH_PRO2_TEST_MODEL_PATH   apple/DepthPro2-S (or the folder
//       holding the -S / -B / -L / -H checkpoints side by side, named as
//       released: DepthPro2-S, ...).
//   VPIPE_DEPTH_PRO2_FOCAL_PATH        apple/DepthPro2-focal.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/job.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/depth-pro-2/depth-pro2-stream.h"
#include "generative-models/depth-pro-2/metal-depth-pro2.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/model-detect.h"
#include "stages/vision/depth-estimate-stage.h"
#include "stages/vision/depth-pro2-model-config-stage.h"
#include "stages/vision/turbo-colormap.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include <unistd.h>
#include <vector>

using namespace vpipe;
using genai::MetalDepthPro2;
using metal_compute::MetalCompute;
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

template <typename T>
bool
golden_(const fs::path& dir, const std::string& name, std::vector<T>* out,
        std::vector<int>* shape = nullptr)
{
  const FlexData meta = read_json_(dir / "meta.json");
  if (!meta.is_object()) { return false; }
  const auto o = meta.as_object();
  if (!o.contains(name)) { return false; }
  const FlexData e = o.at(name);
  const FlexData sh = e.as_object().at("shape");
  std::size_t n = 1;
  std::vector<int> s;
  for (const auto& d : sh.as_array()) {
    s.push_back((int)d.as_int());
    n *= (std::size_t)d.as_int();
  }
  std::ifstream f(dir / (name + ".bin"), std::ios::binary);
  if (!f) { return false; }
  out->resize(n);
  f.read(reinterpret_cast<char*>(out->data()),
         (std::streamsize)(n * sizeof(T)));
  if (shape != nullptr) { *shape = s; }
  return (std::size_t)f.gcount() == n * sizeof(T);
}

double
meta_num_(const fs::path& dir, const std::string& key)
{
  const FlexData meta = read_json_(dir / "meta.json");
  if (!meta.is_object() || !meta.as_object().contains(key)) { return NAN; }
  const FlexData v = meta.as_object().at(key);
  return v.is_scalar() ? v.as_real(NAN) : NAN;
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

// The checkpoint of a size: the env path itself when it is one (a
// config.json and model.safetensors in it), else <path>/DepthPro2-<S>.
std::string
model_dir_(const char* size)
{
  const char* p = env_("VPIPE_DEPTH_PRO2_TEST_MODEL_PATH");
  if (p == nullptr) { return {}; }
  const fs::path base(p);
  const std::string want = std::string("DepthPro2-") + size;
  if (base.filename() == want) { return base.string(); }
  for (const fs::path& c :
       {base / want, base.parent_path() / want}) {
    if (fs::exists(c / "model.safetensors")) { return c.string(); }
  }
  return {};
}

std::unique_ptr<MetalDepthPro2>
load_(MetalCompute* mc, const std::string& dir)
{
  MetalDepthPro2::Config cfg;
  std::string err;
  if (!MetalDepthPro2::config_from_dir(dir, &cfg, &err)) {
    std::printf("[depth_pro2] config: %s\n", err.c_str());
    return nullptr;
  }
  auto m = MetalDepthPro2::load(genai::WeightSet::open(dir, nullptr), mc,
                                cfg, &err);
  if (!m) { std::printf("[depth_pro2] load: %s\n", err.c_str()); }
  return m;
}

// rgb [h, w, 3] bytes -> planar [3, h, w].
std::vector<std::uint8_t>
planar_(const std::vector<std::uint8_t>& rgb, int h, int w)
{
  std::vector<std::uint8_t> p(rgb.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < 3; ++c) {
        p[((std::size_t)c * h + y) * w + x] =
            rgb[((std::size_t)y * w + x) * 3u + c];
      }
    }
  }
  return p;
}

struct Dist {
  double ours = 0.0, bf16 = 0.0, fp16 = 0.0;
};

Dist
dist_(const fs::path& dir, const std::string& name, const float* ours,
      std::size_t n)
{
  std::vector<float> f32, b16, h16;
  Dist d;
  if (!golden_(dir, name + "_fp32", &f32) || f32.size() != n) {
    d.ours = INFINITY;
    return d;
  }
  d.ours = rel_l2_(ours, f32.data(), n);
  if (golden_(dir, name + "_bf16", &b16) && b16.size() == n) {
    d.bf16 = rel_l2_(b16.data(), f32.data(), n);
  }
  if (golden_(dir, name + "_fp16", &h16) && h16.size() == n) {
    d.fp16 = rel_l2_(h16.data(), f32.data(), n);
  }
  std::printf("[depth_pro2] %-18s ours %.5f  ref bf16 %.5f  ref fp16 %.5f"
              "  (x bf16 %.2f)\n",
              name.c_str(), d.ours, d.bf16, d.fp16,
              d.bf16 > 0 ? d.ours / d.bf16 : 0.0);
  return d;
}

}  // namespace

// One picture through each released size: the taps, fusion 0's output and
// the inverse depth against fp32, held to the reference's bf16 distance.
TEST(depth_pro2, a_picture_matches_reference)
{
  const char* g = env_("VPIPE_DEPTH_PRO2_GOLDEN");
  if (g == nullptr || env_("VPIPE_DEPTH_PRO2_TEST_MODEL_PATH") == nullptr) {
    std::printf("[depth_pro2] SKIP: golden / model unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  const char* sizes = env_("VPIPE_DEPTH_PRO2_SIZES");
  const std::string want = sizes != nullptr ? sizes : "S";
  int ran = 0;
  for (const char* size : {"S", "B", "L", "H"}) {
    if (want.find(size) == std::string::npos) { continue; }
    std::string lower(1, (char)std::tolower(size[0]));
    const fs::path dir = fs::path(g) / (lower + "-image");
    const std::string md = model_dir_(size);
    if (!fs::exists(dir) || md.empty()) {
      std::printf("[depth_pro2] %s: no golden or model, skipped\n", size);
      continue;
    }
    auto m = load_(mc, md);
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    const int h = (int)meta_num_(dir, "h"), w = (int)meta_num_(dir, "w");
    std::vector<std::uint8_t> rgb;
    ASSERT_TRUE(golden_(dir, "rgb", &rgb));
    const auto pl = planar_(rgb, h, w);
    MetalDepthPro2::Debug dbg;
    m->set_debug(&dbg);
    MetalDepthPro2::Picture pic;
    pic.data = pl.data();
    std::vector<float> inv;
    std::string err;
    const bool ok = m->predict({pic}, h, w, nullptr, &inv, &err);
    if (!ok) { std::printf("[depth_pro2] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    ++ran;
    for (int k = 0; k < 4; ++k) {
      const Dist d = dist_(dir, fmt("tap{}", k)(), dbg.taps[k].data(),
                           dbg.taps[k].size());
      EXPECT_TRUE(d.ours <= 1.25 * std::max(d.bf16, d.fp16));
    }
    const Dist dd =
        dist_(dir, "decoded", dbg.decoded.data(), dbg.decoded.size());
    EXPECT_TRUE(dd.ours <= 1.25 * std::max(dd.bf16, dd.fp16));
    const Dist di = dist_(dir, "inverse_depth", inv.data(), inv.size());
    EXPECT_TRUE(di.ours <= 1.25 * std::max(di.bf16, di.fp16));
  }
  std::printf("[depth_pro2] %d size(s) run\n", ran);
}

namespace {

// The frames of a video golden, planar, each its own buffer.
std::vector<std::vector<std::uint8_t>>
frames_(const fs::path& dir, int* F, int* h, int* w)
{
  *F = (int)meta_num_(dir, "frames");
  *h = (int)meta_num_(dir, "h");
  *w = (int)meta_num_(dir, "w");
  std::vector<std::uint8_t> rgb;
  std::vector<std::vector<std::uint8_t>> out;
  if (!golden_(dir, "rgb", &rgb)) { return out; }
  const std::size_t px = (std::size_t)*h * *w * 3u;
  for (int f = 0; f < *F; ++f) {
    std::vector<std::uint8_t> one(rgb.begin() + (std::ptrdiff_t)(f * px),
                                  rgb.begin() + (std::ptrdiff_t)((f + 1) *
                                                                 px));
    out.push_back(planar_(one, *h, *w));
  }
  return out;
}

std::vector<MetalDepthPro2::Picture>
pictures_(const std::vector<std::vector<std::uint8_t>>& fr)
{
  std::vector<MetalDepthPro2::Picture> p(fr.size());
  for (std::size_t i = 0; i < fr.size(); ++i) { p[i].data = fr[i].data(); }
  return p;
}

}  // namespace

// BUFFERED video: a clip as ONE forward (its cross-frame blocks attend
// every frame's patches beside the frames' averaged prefix).
TEST(depth_pro2, a_clip_matches_reference)
{
  const char* g = env_("VPIPE_DEPTH_PRO2_GOLDEN");
  const std::string md = model_dir_("S");
  if (g == nullptr || md.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path dir = fs::path(g) / "s-clip";
  int F, h, w;
  const auto fr = frames_(dir, &F, &h, &w);
  ASSERT_TRUE((int)fr.size() == F && F > 1);
  auto m = load_(mc, md);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  std::vector<float> inv;
  std::string err;
  ASSERT_TRUE(m->predict(pictures_(fr), h, w, nullptr, &inv, &err));
  const Dist d = dist_(dir, "inverse_depth", inv.data(), inv.size());
  EXPECT_TRUE(d.ours <= 1.25 * std::max(d.bf16, d.fp16));
  // Each frame alone is another answer (the clip matters).
  std::vector<float> alone;
  ASSERT_TRUE(m->predict(pictures_({fr[1]}), h, w, nullptr, &alone, &err));
  std::vector<float> ref;
  ASSERT_TRUE(golden_(dir, "inverse_depth_fp32", &ref));
  const std::size_t hw = (std::size_t)h * w;
  const double apart = rel_l2_(alone.data(), ref.data() + hw, hw);
  std::printf("[depth_pro2] frame 1 alone %.5f from the clip's\n", apart);
  EXPECT_TRUE(apart > 5.0 * d.ours);
}

// UNBUFFERED video: a frame at a time through the rings (window 3 over 5
// frames: the rings wrap).
TEST(depth_pro2, cached_frames_match_reference)
{
  const char* g = env_("VPIPE_DEPTH_PRO2_GOLDEN");
  const std::string md = model_dir_("S");
  if (g == nullptr || md.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path dir = fs::path(g) / "s-cache";
  int F, h, w;
  const auto fr = frames_(dir, &F, &h, &w);
  const int W = (int)meta_num_(dir, "window");
  ASSERT_TRUE((int)fr.size() == F && W > 0);
  auto m = load_(mc, md);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  MetalDepthPro2::Cache cache(W);
  std::vector<float> inv;
  std::string err;
  // Fed in two calls, as a stream would: the rings carry across.
  std::vector<float> a, b;
  ASSERT_TRUE(m->predict(pictures_({fr[0], fr[1]}), h, w, &cache, &a, &err));
  ASSERT_TRUE(m->predict(pictures_({fr.begin() + 2, fr.end()}), h, w, &cache,
                         &b, &err));
  inv = a;
  inv.insert(inv.end(), b.begin(), b.end());
  EXPECT_TRUE(cache.seen() == F);
  const Dist d = dist_(dir, "inverse_depth", inv.data(), inv.size());
  EXPECT_TRUE(d.ours <= 1.25 * std::max(d.bf16, d.fp16));
  // A frame's answer depends on the ones before it: the last frame with
  // a fresh cache is another answer.
  MetalDepthPro2::Cache fresh(W);
  std::vector<float> alone;
  ASSERT_TRUE(m->predict(pictures_({fr.back()}), h, w, &fresh, &alone,
                         &err));
  const std::size_t hw = (std::size_t)h * w;
  const double apart =
      rel_l2_(alone.data(), inv.data() + (std::size_t)(F - 1) * hw, hw);
  std::printf("[depth_pro2] last frame alone %.5f from the stream's\n",
              apart);
  EXPECT_TRUE(apart > 5.0 * d.ours);
}

// THE FOCAL ESTIMATOR: the resize, the 16:9 crop, the trunk's tokens, the
// head's logits, the angles and the focal length.
TEST(depth_pro2, the_focal_estimator_matches_reference)
{
  const char* g = env_("VPIPE_DEPTH_PRO2_GOLDEN");
  const char* fd = env_("VPIPE_DEPTH_PRO2_FOCAL_PATH");
  if (g == nullptr || fd == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto m = load_(mc, fd);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  int ran = 0;
  for (const char* c : {"fov-a", "fov-wide", "fov-tall"}) {
    const fs::path dir = fs::path(g) / c;
    if (!fs::exists(dir)) { continue; }
    int F, h, w;
    const auto fr = frames_(dir, &F, &h, &w);
    ASSERT_TRUE((int)fr.size() == F);
    MetalDepthPro2::Debug dbg;
    m->set_debug(&dbg);
    std::vector<std::array<float, 2>> fov;
    std::string err;
    const bool ok = m->fov(pictures_(fr), h, w, &fov, &err);
    if (!ok) { std::printf("[depth_pro2] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    ++ran;
    std::printf("[depth_pro2] %s (%d x %d)\n", c, w, h);
    std::vector<float> rs;
    ASSERT_TRUE(golden_(dir, "resized", &rs));
    const double rd =
        rs.size() == dbg.resized.size()
            ? rel_l2_(dbg.resized.data(), rs.data(), rs.size())
            : INFINITY;
    std::printf("[depth_pro2] %-18s ours %.2e\n", "resized", rd);
    EXPECT_TRUE(rd < 1e-5);
    const Dist dt = dist_(dir, "tokens", dbg.tokens.data(),
                          dbg.tokens.size());
    EXPECT_TRUE(dt.ours <= 1.25 * std::max(dt.bf16, dt.fp16));
    std::vector<float> flat;
    for (const auto& a : fov) { flat.push_back(a[0]); flat.push_back(a[1]); }
    const Dist df = dist_(dir, "fov", flat.data(), flat.size());
    EXPECT_TRUE(df.ours <= 1.25 * std::max(df.bf16, df.fp16) + 1e-6);
    const double fpx = MetalDepthPro2::median_focal_px(fov, h, w);
    const double r32 = meta_num_(dir, "f_px_fp32");
    const double rb = meta_num_(dir, "f_px_bf16");
    std::printf("[depth_pro2] f_px ours %.4f  fp32 %.4f  bf16 %.4f\n", fpx,
                r32, rb);
    EXPECT_TRUE(std::fabs(fpx - r32) <=
                std::max(1.25 * std::fabs(rb - r32), 0.05));
  }
  ASSERT_TRUE(ran > 0);
}

// THE STREAM: when each frame comes out and what it is, buffered (clips
// overlapping, cross-faded) and unbuffered (rings), against the
// reference's DepthStream over the same frames (fp32: no bar of the
// reference's own, so the depth model's fp16 distance from the clip test
// is the scale: 1e-2 is ~10x it).
TEST(depth_pro2, the_stream_emits_as_the_reference)
{
  const char* g = env_("VPIPE_DEPTH_PRO2_GOLDEN");
  const std::string md = model_dir_("S");
  if (g == nullptr || md.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path dir = fs::path(g) / "s-stream";
  int F, h, w;
  const auto fr = frames_(dir, &F, &h, &w);
  const int W = (int)meta_num_(dir, "window");
  const int O = (int)meta_num_(dir, "overlap");
  ASSERT_TRUE((int)fr.size() == F && W > 1);
  auto m = load_(mc, md);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const FlexData meta = read_json_(dir / "meta.json");
  const std::size_t hw = (std::size_t)h * w;
  for (const char* mode : {"buffered", "unbuffered"}) {
    genai::DepthPro2Stream st(m.get(), nullptr, W, O, 0.0f,
                              std::string(mode) == "buffered");
    std::vector<genai::DepthPro2Stream::Prediction> out;
    std::vector<int> when;
    std::string err;
    for (int f = 0; f < F; ++f) {
      genai::DepthPro2Stream::Frame in;
      in.pic.data = fr[(std::size_t)f].data();
      in.tag = (std::uint64_t)f;
      const std::size_t before = out.size();
      ASSERT_TRUE(st.step(std::move(in), h, w, &out, &err));
      when.insert(when.end(), out.size() - before, f);
    }
    const std::size_t before = out.size();
    ASSERT_TRUE(st.flush(&out, &err));
    when.insert(when.end(), out.size() - before, F);
    ASSERT_TRUE((int)out.size() == F);
    if ((int)out.size() != F) { continue; }
    std::vector<int> want;
    const FlexData wa = meta.as_object().at(
        std::string("emitted_after_") + mode);
    for (const auto& e : wa.as_array()) { want.push_back((int)e.as_int()); }
    EXPECT_TRUE(want == when);
    std::vector<float> got, ref;
    for (int f = 0; f < F; ++f) {
      EXPECT_TRUE(out[(std::size_t)f].tag == (std::uint64_t)f);
      got.insert(got.end(), out[(std::size_t)f].inv.begin(),
                 out[(std::size_t)f].inv.end());
    }
    ASSERT_TRUE(golden_(dir, std::string("inverse_depth_") + mode, &ref));
    const double d = rel_l2_(got.data(), ref.data(), (std::size_t)F * hw);
    double worst = 0.0;
    for (int f = 0; f < F; ++f) {
      worst = std::max(worst, rel_l2_(got.data() + (std::size_t)f * hw,
                                      ref.data() + (std::size_t)f * hw, hw));
    }
    std::printf("[depth_pro2] stream %-10s %.5f (worst frame %.5f)\n",
                mode, d, worst);
    EXPECT_TRUE(worst < 1e-2);
  }
}

namespace {

template <typename Fn>
std::size_t
device_peak_of_(MetalCompute* mc, Fn&& fn)
{
  const std::size_t base = mc->memory_budget_settled().allocated;
  std::atomic<std::size_t> peak{base};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t a = mc->memory_budget().allocated;
      if (a > peak.load()) { peak.store(a); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  fn();
  done.store(true);
  sampler.join();
  const std::size_t top = std::max(peak.load(), mc->memory_budget().allocated);
  return top > base ? top - base : 0;
}

}  // namespace

// MEMORY: a load holds what weight_bytes() books off the headers, and a
// call's device growth stays within scratch_bytes() -- a picture, a clip,
// a cached stream and the focal estimator, each from a fresh working set.
TEST(depth_pro2, a_run_holds_what_it_books)
{
  const std::string md = model_dir_("S");
  const char* fd = env_("VPIPE_DEPTH_PRO2_FOCAL_PATH");
  if (md.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::vector<std::string> dirs = {md};
  if (fd != nullptr) { dirs.push_back(fd); }
  for (const std::string& d : dirs) {
    MetalDepthPro2::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalDepthPro2::config_from_dir(d, &cfg, &err));
    const std::uint64_t booked = MetalDepthPro2::weight_bytes(d);
    // A throwaway load first: the kernel libraries and their pipelines are
    // the process's (made once), not the model's.
    load_(mc, d);
    std::unique_ptr<MetalDepthPro2> m;
    const std::size_t base = mc->memory_budget_settled().allocated;
    const std::size_t grew = device_peak_of_(mc, [&] { m = load_(mc, d); });
    const std::size_t now = mc->memory_budget_settled().allocated;
    const std::size_t kept = now > base ? now - base : 0;
    const std::uint64_t brief = MetalDepthPro2::load_transient_bytes(d);
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    std::printf("[depth_pro2] %s: held %.3f MB, booked %.3f, device kept "
                "%.3f, grew at most %.3f (a tensor's read %.3f)\n",
                fs::path(d).filename().c_str(), m->held_bytes() / 1048576.0,
                booked / 1048576.0, kept / 1048576.0, grew / 1048576.0,
                brief / 1048576.0);
    // H+'s stacked fc1_g | fc1_x is one buffer of two tensors: a page
    // less where the two would round apart.
    EXPECT_TRUE(cfg.swiglu ? m->held_bytes() <= booked
                           : m->held_bytes() == booked);
    // What stays is the booking; while it loads, one tensor's raw read
    // more at most (a sampler at 200 us sees it on some boxes only).
    EXPECT_TRUE(kept <= booked && brief > 0);
    EXPECT_TRUE(grew <= booked + brief);
    const bool focal = cfg.kind == MetalDepthPro2::Config::Kind::kFocal;
    struct Arm { int F, h, w; bool cached; int window; };
    const Arm arms[] = {{1, 500, 740, false, 1}, {3, 200, 240, false, 3},
                        {4, 200, 240, true, 3}, {1, 1080, 1920, false, 1}};
    for (const Arm& a : arms) {
      if (focal && a.cached) { continue; }
      std::vector<std::vector<std::uint8_t>> fr(
          (std::size_t)a.F,
          std::vector<std::uint8_t>((std::size_t)3 * a.h * a.w));
      for (std::size_t i = 0; i < fr.size(); ++i) {
        for (std::size_t j = 0; j < fr[i].size(); ++j) {
          fr[i][j] = (std::uint8_t)((j * 31 + i * 7) & 255);
        }
      }
      bool ok = true;
      auto run = [&] {
        if (focal) {
          std::vector<std::array<float, 2>> fov;
          ok = m->fov(pictures_(fr), a.h, a.w, &fov, &err);
        } else if (a.cached) {
          MetalDepthPro2::Cache c(a.window);
          std::vector<float> inv;
          ok = m->predict(pictures_(fr), a.h, a.w, &c, &inv, &err);
        } else {
          std::vector<float> inv;
          ok = m->predict(pictures_(fr), a.h, a.w, nullptr, &inv, &err);
        }
      };
      // Once first: the pipelines a geometry specializes are the
      // process's, not the working set's.
      run();
      m->release_scratch();
      const std::uint64_t want = MetalDepthPro2::scratch_bytes(
          cfg, a.cached ? 1 : a.F, a.h, a.w, a.cached, a.window);
      const std::size_t g = device_peak_of_(mc, run);
      ASSERT_TRUE(ok);
      std::printf("[depth_pro2]   %d x %dx%d%s: grew %.2f MB, held %.2f, "
                  "booked %.2f\n", a.F, a.w, a.h, a.cached ? " cached" : "",
                  g / 1048576.0, m->scratch_held() / 1048576.0,
                  want / 1048576.0);
      EXPECT_TRUE(g <= want);
      EXPECT_TRUE(m->scratch_held() <= want);
    }
  }
}

namespace {

// An accelerated arm: the int8 tier (-1 none) and SageAttention.
struct Accel {
  const char* name;
  int tier;
  int sage;   // 0 off, 1 QK, 2 QK and P*V
};

constexpr Accel kAccelArms[] = {
    {"accurate", 0, 0},      {"fast", 1, 0},       {"token", 2, 0},
    {"token_plain", 3, 0},   {"sage", -1, 1},      {"sage+pv8", -1, 2},
    {"token+sage+pv8", 2, 2},
};

std::unique_ptr<MetalDepthPro2>
load_accel_(MetalCompute* mc, const std::string& dir, const Accel& a,
            bool autotune = false)
{
  MetalDepthPro2::Config cfg;
  std::string err;
  if (!MetalDepthPro2::config_from_dir(dir, &cfg, &err)) { return nullptr; }
  cfg.i8_tier = a.tier;
  cfg.autotune = autotune;
  cfg.sage_attn = a.sage >= 1;
  cfg.sage_pv8 = a.sage >= 2;
  auto m = MetalDepthPro2::load(genai::WeightSet::open(dir, nullptr), mc,
                                cfg, &err);
  if (!m) { std::printf("[depth_pro2] load: %s\n", err.c_str()); }
  return m;
}

// SageAttention's row floor, lowered for a test (it is read per call) and
// put back.
struct SageFloor {
  std::string old;
  bool had = false;
  explicit SageFloor(int rows)
  {
    if (const char* e = std::getenv("VPIPE_DEPTH_PRO2_SAGE_MIN_ROWS")) {
      old = e;
      had = true;
    }
    setenv("VPIPE_DEPTH_PRO2_SAGE_MIN_ROWS", std::to_string(rows).c_str(),
           1);
  }
  ~SageFloor()
  {
    if (had) {
      setenv("VPIPE_DEPTH_PRO2_SAGE_MIN_ROWS", old.c_str(), 1);
    } else {
      unsetenv("VPIPE_DEPTH_PRO2_SAGE_MIN_ROWS");
    }
  }
};

}  // namespace

// THE INT8 TIERS AND SAGEATTENTION (matrix cores only: elsewhere every
// arm declines and runs f16, which is asserted). Each arm against the
// goldens as a multiple of the reference's bf16 distance from fp32, with
// ENGAGEMENT counted: the picture (1541 rows a block) with Sage's floor
// lowered to 1024 rows, the clip (3 frames of 229 rows a block, a
// cross-frame block of 677) and the cache (224 query rows over the window)
// with it at 128 -- so a batch of frames runs Sage a frame at a time.
TEST(depth_pro2, the_int8_tiers_and_sage_stay_close)
{
  const char* g = env_("VPIPE_DEPTH_PRO2_GOLDEN");
  if (g == nullptr || env_("VPIPE_DEPTH_PRO2_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const bool mx = mc->supports_matrix_cores();
  const char* sizes = env_("VPIPE_DEPTH_PRO2_SIZES");
  const std::string want = sizes != nullptr ? sizes : "S";
  const char* only = env_("VPIPE_DEPTH_PRO2_ACCEL_ARMS");
  for (const char* size : {"S", "B", "L", "H"}) {
    if (want.find(size) == std::string::npos) { continue; }
    const std::string md = model_dir_(size);
    std::string lower(1, (char)std::tolower(size[0]));
    const fs::path dir = fs::path(g) / (lower + "-image");
    if (md.empty() || !fs::exists(dir)) { continue; }
    const int h = (int)meta_num_(dir, "h"), w = (int)meta_num_(dir, "w");
    std::vector<std::uint8_t> rgb;
    ASSERT_TRUE(golden_(dir, "rgb", &rgb));
    const auto pl = planar_(rgb, h, w);
    for (const Accel& a : kAccelArms) {
      if (only != nullptr && std::string(only).find(a.name) ==
                                 std::string::npos) {
        continue;
      }
      auto m = load_accel_(mc, md, a);
      ASSERT_TRUE(m != nullptr);
      if (!m) { continue; }
      if (!mx) {
        // Declined: the f16 model, nothing int8.
        EXPECT_TRUE(m->i8_tier() == -1 && m->sage_mode() == 0);
        continue;
      }
      EXPECT_TRUE(m->i8_tier() == a.tier);
      EXPECT_TRUE(m->sage_mode() == a.sage);
      std::string err;
      // The picture.
      {
        SageFloor fl(1024);
        MetalDepthPro2::Picture pic;
        pic.data = pl.data();
        MetalDepthPro2::Debug dbg;
        m->set_debug(&dbg);
        std::vector<float> inv;
        ASSERT_TRUE(m->predict({pic}, h, w, nullptr, &inv, &err));
        m->set_debug(nullptr);
        std::printf("[depth_pro2] %s %-15s int8 %ld dense %ld sage %ld "
                    "pv8 %ld\n", size, a.name, m->i8_gemms(),
                    m->dense_gemms(), m->sage_calls(), m->sage_pv8_calls());
        if (a.tier >= 0) { EXPECT_TRUE(m->i8_gemms() > 0); }
        if (a.tier < 0) { EXPECT_TRUE(m->i8_gemms() == 0); }
        // Every block's attention (one frame, one call a block).
        EXPECT_TRUE(a.sage == 0 ? m->sage_calls() == 0
                                : m->sage_calls() ==
                                      (long)m->config().depth);
        EXPECT_TRUE(m->sage_pv8_calls() ==
                    (a.sage == 2 ? m->sage_calls() : 0));
        double worst = 0.0;
        for (int k = 0; k < 4; ++k) {
          const Dist d = dist_(dir, fmt("tap{}", k)(), dbg.taps[k].data(),
                               dbg.taps[k].size());
          worst = std::max(worst, d.ours / std::max(d.bf16, d.fp16));
        }
        const Dist di = dist_(dir, "inverse_depth", inv.data(), inv.size());
        const double x = di.ours / std::max(di.bf16, di.fp16);
        std::printf("[depth_pro2] %s %-15s inverse depth x bar %.2f, worst "
                    "tap %.2f\n", size, a.name, x, worst);
        // A gross bar: random activations are not these, and the int8
        // floor of each tier is its own (token_plain unrotated).
        EXPECT_TRUE(x <= (a.tier == 3 ? 12.0 : 6.0));
      }
      if (std::string(size) != "S") { continue; }
      // The clip and the cache (S's goldens).
      SageFloor fl(128);
      const long sage0 = m->sage_calls();
      {
        const fs::path cd = fs::path(g) / "s-clip";
        int F, ch, cw;
        const auto fr = frames_(cd, &F, &ch, &cw);
        std::vector<float> inv;
        ASSERT_TRUE(m->predict(pictures_(fr), ch, cw, nullptr, &inv, &err));
        const Dist d = dist_(cd, "inverse_depth", inv.data(), inv.size());
        const double x = d.ours / std::max(d.bf16, d.fp16);
        std::printf("[depth_pro2] S %-15s clip x bar %.2f\n", a.name, x);
        EXPECT_TRUE(x <= (a.tier == 3 ? 12.0 : 6.0));
        // A batch of 3 frames is 3 calls; a cross-frame block one.
        const long cross = (long)m->config().cross.size();
        const long calls = (long)(m->config().depth - cross) * F + cross;
        EXPECT_TRUE(a.sage == 0 ? m->sage_calls() == sage0
                                : m->sage_calls() - sage0 == calls);
      }
      {
        const fs::path cd = fs::path(g) / "s-cache";
        int F, ch, cw;
        const auto fr = frames_(cd, &F, &ch, &cw);
        MetalDepthPro2::Cache cache((int)meta_num_(cd, "window"));
        std::vector<float> inv;
        ASSERT_TRUE(m->predict(pictures_(fr), ch, cw, &cache, &inv, &err));
        const Dist d = dist_(cd, "inverse_depth", inv.data(), inv.size());
        const double x = d.ours / std::max(d.bf16, d.fp16);
        std::printf("[depth_pro2] S %-15s cache x bar %.2f\n", a.name, x);
        EXPECT_TRUE(x <= (a.tier == 3 ? 12.0 : 6.0));
      }
    }
  }
}

// MEMORY, ACCELERATED: a load holds what weight_bytes(dir, tier) books,
// and a call's device growth stays within scratch_bytes() with the
// arm's int8 and Sage scratch (each tuned arm too: its split tuner's
// rows and planes).
TEST(depth_pro2, an_accelerated_run_holds_what_it_books)
{
  const std::string md = model_dir_("S");
  if (md.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) {
    std::printf("[depth_pro2] SKIP: no matrix cores\n");
    return;
  }
  std::vector<std::string> dirs = {md};
  for (const char* sz : {"B", "L", "H"}) {
    const char* sizes = env_("VPIPE_DEPTH_PRO2_SIZES");
    if (sizes != nullptr && std::strchr(sizes, sz[0]) != nullptr &&
        !model_dir_(sz).empty()) {
      dirs.push_back(model_dir_(sz));
    }
  }
  SageFloor fl(1024);
  for (const std::string& d : dirs) {
    for (const Accel& a : kAccelArms) {
      for (const bool tuned : {false, true}) {
        if (tuned && a.tier != 0) { continue; }
        // A throwaway load and run first: the pipelines are the
        // process's, not the model's.
        auto warm = load_accel_(mc, d, a, tuned);
        MetalDepthPro2::Config cfg;
        std::string err;
        ASSERT_TRUE(MetalDepthPro2::config_from_dir(d, &cfg, &err));
        cfg.i8_tier = a.tier;
        cfg.autotune = tuned;
        cfg.sage_attn = a.sage >= 1;
        cfg.sage_pv8 = a.sage >= 2;
        const int h = 500, w = 740;
        std::vector<std::uint8_t> px((std::size_t)3 * h * w);
        for (std::size_t j = 0; j < px.size(); ++j) {
          px[j] = (std::uint8_t)((j * 31) & 255);
        }
        MetalDepthPro2::Picture pic;
        pic.data = px.data();
        std::vector<float> inv;
        if (warm) {
          warm->predict({pic}, h, w, nullptr, &inv, &err);
          warm.reset();
        }
        const std::uint64_t booked = MetalDepthPro2::weight_bytes(d, a.tier);
        std::unique_ptr<MetalDepthPro2> m;
        const std::size_t base = mc->memory_budget_settled().allocated;
        const std::size_t grew = device_peak_of_(
            mc, [&] { m = load_accel_(mc, d, a, tuned); });
        const std::size_t now = mc->memory_budget_settled().allocated;
        const std::size_t kept = now > base ? now - base : 0;
        const std::uint64_t brief =
            MetalDepthPro2::load_transient_bytes(d, a.tier);
        ASSERT_TRUE(m != nullptr);
        if (!m) { continue; }
        bool ok = true;
        auto run = [&] {
          ok = m->predict({pic}, h, w, nullptr, &inv, &err);
        };
        run();
        m->release_scratch();
        const std::uint64_t want = MetalDepthPro2::scratch_bytes(cfg, 1, h,
                                                                 w);
        const std::size_t g = device_peak_of_(mc, run);
        ASSERT_TRUE(ok);
        std::printf("[depth_pro2] %s %-15s%s: held %.3f MB, booked %.3f, "
                    "kept %.3f, load grew %.3f (+%.3f); run grew %.2f, "
                    "held %.2f, booked %.2f\n",
                    fs::path(d).filename().c_str(), a.name,
                    tuned ? " tuned" : "", m->held_bytes() / 1048576.0,
                    booked / 1048576.0, kept / 1048576.0, grew / 1048576.0,
                    brief / 1048576.0, g / 1048576.0,
                    m->scratch_held() / 1048576.0, want / 1048576.0);
        EXPECT_TRUE(cfg.swiglu ? m->held_bytes() <= booked
                               : m->held_bytes() == booked);
        EXPECT_TRUE(kept <= booked);
        EXPECT_TRUE(grew <= booked + brief);
        EXPECT_TRUE(g <= want);
      }
    }
  }
}

namespace {

// Frames u8 [3, h, w], each tagged in its sideband, and (when `f35` > 0)
// a metadata beat a frame carrying that EXIF 35mm focal length.
class Dp2Source : public TypedStage<Dp2Source> {
public:
  static constexpr const char* kTypeName = "ut-dp2-source";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> frames;
  int h = 0, w = 0;
  double f35 = 0.0;
  // Rows padded to this many elements (a decoder's line alignment): the
  // frame strided, not contiguous. 0: packed.
  int row_pitch = 0;
  std::size_t next = 0;

  void reset_run_state() override { next = 0; }

  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= frames.size()) { ctx.signal_done(); co_return; }
    const auto& px = frames[next];
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, h, w};
    if (row_pitch > w) {
      b->resize_contiguous((std::size_t)3 * h * row_pitch);
      std::memset(b->as_u8(), 0xA5, (std::size_t)3 * h * row_pitch);
      for (int r = 0; r < 3 * h; ++r) {
        std::memcpy(b->as_u8() + (std::size_t)r * row_pitch,
                    px.data() + (std::size_t)r * w, (std::size_t)w);
      }
      b->strides = {(std::int64_t)h * row_pitch, row_pitch, 1};
    } else {
      b->resize_contiguous(px.size());
      std::memcpy(b->as_u8(), px.data(), px.size());
    }
    FlexData sb = FlexData::make_object();
    bag::set_integer(sb, "tag", (std::int64_t)(100 + next));
    b->sideband = std::move(sb);
    co_await ctx.write(0, std::move(b));
    if (ctx.has_consumers(1)) {
      FlexData m = FlexData::make_object();
      FlexData ex = FlexData::make_object();
      if (f35 > 0.0) {
        ex.as_object().insert_or_assign("FocalLengthIn35mmFilm",
                                        FlexData::make_real(f35));
      }
      m.as_object().insert_or_assign("exif", std::move(ex));
      co_await ctx.write(1, make_payload<FlexDataPayload>(std::move(m)));
    }
    ++next;
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)},
      {.name = "metadata", .doc = "", .type = &typeid(FlexDataPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class Dp2Sink : public TypedStage<Dp2Sink> {
public:
  static constexpr const char* kTypeName = "ut-dp2-sink";
  using TypedStage::TypedStage;
  struct Got {
    std::vector<float> f;
    std::vector<std::uint8_t> u;
    std::vector<std::int64_t> shape;
    std::int64_t tag = -1;
    double f_px = 0.0;
    std::string units;
  };
  std::vector<Got> got;
  std::string label;
  std::size_t booked = 0;

  void reset_run_state() override { got.clear(); }

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    if (tb == nullptr) { co_return; }
    Got g;
    g.shape.assign(tb->shape.begin(), tb->shape.end());
    std::size_t n = 1;
    for (const auto d : tb->shape) { n *= (std::size_t)d; }
    if (tb->dtype == TensorBeat::DType::U8) {
      g.u.assign(tb->as_u8(), tb->as_u8() + n);
    } else {
      g.f.assign(tb->as_f32(), tb->as_f32() + n);
    }
    g.tag = bag::integer(tb->sideband, "tag", -1);
    g.f_px = bag::real(tb->sideband, "focal_length_px", 0.0);
    g.units = bag::text(tb->sideband, "depth_units", "");
    got.push_back(std::move(g));
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = mgr->declared_scratch(label);
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "in", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

struct StageRun {
  bool ok = false;
  std::vector<Dp2Sink::Got> depth, inv, color;
  std::size_t booked = 0, after = 0;
  int loads = 0;
  std::uint64_t run_bytes = 0;
  bool focal = false;
};

// `model_cfg` an object: a depth-pro2-model-config source with those keys
// on the model_config iport, one beat for the run -- or with `triggered`
// one a frame (its trigger on the frames), which the stage drains beside
// the frames (a source's config is a constant either way: the model is
// configured before the launch's plan).
StageRun
run_stage_(const std::vector<std::vector<std::uint8_t>>& fr, int h, int w,
           FlexData cfg, double f35, bool wire_meta,
           FlexData model_cfg = FlexData{}, bool triggered = false,
           int row_pitch = 0)
{
  StageRun r;
  Session sess;
  if (sess.metal_compute() == nullptr) { return r; }
  auto* mgr = sess.services()->generative_model_manager();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<Dp2Source>(&sess, "src",
                                           std::vector<InEdge>{},
                                           FlexData::make_object());
  src_u->frames = fr;
  src_u->h = h;
  src_u->w = w;
  src_u->f35 = f35;
  src_u->row_pitch = row_pitch;
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  std::vector<InEdge> ins{{src, 0}};
  ins.push_back(wire_meta ? InEdge{src, 1} : InEdge{nullptr, 0});
  if (model_cfg.is_object()) {
    std::vector<InEdge> trig;
    if (triggered) { trig.push_back({src, 0}); }
    auto* mcs = pl->insert_stage(std::make_unique<DepthPro2ModelConfigStage>(
        &sess, "dp-cfg", std::move(trig), std::move(model_cfg)));
    ins.push_back({mcs, 0});
  }
  auto* st = static_cast<DepthEstimateStage*>(pl->insert_stage(
      std::make_unique<DepthEstimateStage>(&sess, "dp", ins,
                                           std::move(cfg))));
  Dp2Sink* sinks[3];
  for (unsigned o = 0; o < 3; ++o) {
    sinks[o] = static_cast<Dp2Sink*>(pl->insert_stage(
        std::make_unique<Dp2Sink>(&sess, fmt("sink{}", o)(),
                                  std::vector<InEdge>{{st, o}},
                                  FlexData::make_object())));
    sinks[o]->label = "depth-estimate:dp";
  }
  {
    PipelineRuntime rt(pl.get(), &sess);
    r.ok = rt.launch();
    if (r.ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  r.depth = sinks[0]->got;
  r.inv = sinks[1]->got;
  r.color = sinks[2]->got;
  r.booked = sinks[1]->booked;
  r.after = mgr->declared_scratch("depth-estimate:dp");
  r.loads = st->loads();
  r.run_bytes = st->run_bytes(h, w);
  return r;
}

// The stage's outputs from the library's prediction: inverse depth in 1/m,
// depth, the Turbo colours at the reference's scale.
bool
outputs_agree_(const StageRun& r, std::size_t k, const std::vector<float>& p,
               float f_px, int w, float scale, std::size_t* off)
{
  const std::size_t n = p.size();
  if (k >= r.inv.size() || k >= r.depth.size() || k >= r.color.size() ||
      r.inv[k].f.size() != n || r.depth[k].f.size() != n ||
      r.color[k].u.size() != 3 * n) {
    return false;
  }
  const float ws = (float)((double)w / (double)f_px);
  const float fw = f_px / (float)w;
  const float kk = (float)(256.0 / (double)scale);
  for (std::size_t i = 0; i < n; ++i) {
    const float im = p[i] * ws;
    const float d = p[i] > 0.0f ? fw / p[i]
                                : std::numeric_limits<float>::infinity();
    const float v = std::min(std::max(im * kk, 0.0f), 255.0f);
    const std::uint8_t* rgb = kTurbo[(int)v];
    if (r.inv[k].f[i] != im || r.depth[k].f[i] != d ||
        r.color[k].u[i] != rgb[0] || r.color[k].u[n + i] != rgb[1] ||
        r.color[k].u[2 * n + i] != rgb[2]) {
      ++*off;
    }
  }
  return true;
}

FlexData
stage_cfg_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

}  // namespace

// THE STAGE: the stream golden's 8 frames through a pipeline, every
// output the library's own run of the same frames BIT FOR BIT -- inverse
// depth in 1/m, depth in metres, the Turbo colours at the first frame's
// scale -- in order with each input's sideband, the focal length given /
// from EXIF / estimated, the arena booked at the frames' size while it
// runs and nothing after.
TEST(depth_pro2, the_stage_runs_as_the_library)
{
  const char* gd = env_("VPIPE_DEPTH_PRO2_GOLDEN");
  const std::string dir = model_dir_("S");
  if (gd == nullptr || dir.empty()) { return; }
  const char* focal_dir = env_("VPIPE_DEPTH_PRO2_FOCAL_PATH");
  int F = 0, h = 0, w = 0;
  const auto fr = frames_(fs::path(gd) / "s-stream", &F, &h, &w);
  ASSERT_TRUE(F == 8 && (int)fr.size() == F);
  if ((int)fr.size() != F) { return; }
  struct Arm {
    const char* name;
    const char* mode;
    float f_px;
    double f35;
    bool meta, focal;
    // The stage's i8_gemm token + sage_attn + sage_pv8 (matrix cores
    // only), the library's model loaded the same; Sage's floor lowered so
    // these small frames take it.
    bool accel = false;
    // The model config's source emits a beat a frame, every one read.
    bool triggered = false;
    // The frames' rows padded (strided beats, as a decoder's).
    bool padded = false;
  };
  const Arm arms[] = {
    {"buffered, f_px given", "buffered", 600.0f, 0.0, false, false},
    {"unbuffered, f_px given", "unbuffered", 600.0f, 0.0, false, false},
    {"picture, EXIF", "picture", 0.0f, 28.0, true, false},
    {"buffered, estimated", "buffered", 0.0f, 0.0, false, true},
    {"picture, estimated", "picture", 0.0f, 0.0, true, true},
    {"buffered, estimated, a triggered model config", "buffered", 0.0f,
     0.0, false, true, false, true},
    {"unbuffered, f_px given, rows padded", "unbuffered", 600.0f, 0.0,
     false, false, false, false, true},
    {"buffered, int8 + Sage", "buffered", 0.0f, 0.0, false, true, true},
    {"unbuffered, int8 + Sage", "unbuffered", 600.0f, 0.0, false, false,
     true},
  };
  bool mx = false;
  {
    Session ps;
    mx = ps.metal_compute() != nullptr &&
         ps.metal_compute()->supports_matrix_cores();
  }
  const Accel kStageAccel = {"token+sage+pv8", 2, 2};
  for (const Arm& a : arms) {
    if (a.focal && focal_dir == nullptr) { continue; }
    if (a.accel && !mx) { continue; }
    std::unique_ptr<SageFloor> floor;
    if (a.accel) { floor = std::make_unique<SageFloor>(128); }
    const bool picture = std::string(a.mode) == "picture";
    // The library's run.
    std::vector<genai::DepthPro2Stream::Prediction> want;
    {
      Session ls;
      MetalCompute* mc = ls.metal_compute();
      if (mc == nullptr) { return; }
      auto d = a.accel ? load_accel_(mc, dir, kStageAccel, true)
                       : load_(mc, dir);
      std::unique_ptr<MetalDepthPro2> f;
      if (a.focal) {
        f = a.accel ? load_accel_(mc, focal_dir, kStageAccel, true)
                    : load_(mc, focal_dir);
      }
      ASSERT_TRUE(d != nullptr && (!a.focal || f != nullptr));
      if (!d || (a.focal && !f)) { return; }
      float f_px = a.f_px;
      if (a.f35 > 0.0) {
        f_px = (float)(a.f35 * std::sqrt((double)w * w + (double)h * h) /
                       std::sqrt(36.0 * 36.0 + 24.0 * 24.0));
      }
      std::unique_ptr<genai::DepthPro2Stream> s;
      std::string err;
      for (int i = 0; i < F; ++i) {
        if (!s) {
          s = std::make_unique<genai::DepthPro2Stream>(
              d.get(), f.get(), picture ? 1 : 3, picture ? 0 : 1, f_px,
              std::string(a.mode) != "unbuffered");
        }
        genai::DepthPro2Stream::Frame x;
        x.pic.data = fr[(std::size_t)i].data();
        x.tag = (std::uint64_t)i;
        ASSERT_TRUE(s->step(std::move(x), h, w, &want, &err));
        if (picture) {
          ASSERT_TRUE(s->flush(&want, &err));
          s.reset();
        }
      }
      if (s) { ASSERT_TRUE(s->flush(&want, &err)); }
    }
    // The task's keys on the stage, the model's on its model config.
    FlexData cfg = stage_cfg_({
        {"hf_dir", FlexData::make_string(dir)},
        {"f_px", FlexData::make_real(a.f_px)},
        {"mode", FlexData::make_string(picture ? "picture" : "video")}});
    FlexData mcfg = stage_cfg_({
        {"focal_dir", FlexData::make_string(a.focal ? focal_dir : "none")},
        {"window", FlexData::make_int(3)},
        {"overlap", FlexData::make_int(1)}});
    if (!picture) {
      mcfg.as_object().insert_or_assign("video_mode",
                                        FlexData::make_string(a.mode));
    }
    if (a.accel) {
      auto o = cfg.as_object();
      o.insert_or_assign("i8_gemm", FlexData::make_bool(true));
      o.insert_or_assign("i8_gemm_tier", FlexData::make_string("token"));
      o.insert_or_assign("sage_attn", FlexData::make_bool(true));
      o.insert_or_assign("sage_pv8", FlexData::make_bool(true));
    }
    const StageRun r = run_stage_(fr, h, w, std::move(cfg), a.f35, a.meta,
                                  std::move(mcfg), a.triggered,
                                  a.padded ? (w + 64) & ~63 : 0);
    ASSERT_TRUE(r.ok);
    std::size_t off = 0, order = 0, units = 0;
    bool shaped = (int)want.size() == F && (int)r.inv.size() == F &&
                  (int)r.depth.size() == F && (int)r.color.size() == F;
    float scale = 0.0f;
    for (std::size_t k = 0; shaped && k < want.size(); ++k) {
      const auto& p = want[k];
      const float ws = (float)((double)w / (double)p.f_px);
      if (picture || k == 0) {
        float hi = 0.0f;
        for (float v : p.inv) { hi = std::max(hi, v * ws); }
        scale = hi > 0.0f ? (float)((double)hi * 1.2) : 1.0f;
      }
      shaped = outputs_agree_(r, k, p.inv, p.f_px, w, scale, &off);
      for (const auto* g : {&r.depth[k], &r.inv[k], &r.color[k]}) {
        order += g->tag == (std::int64_t)(100 + p.tag) ? 0 : 1;
        units += g->units == "m" &&
                         std::fabs(g->f_px - (double)p.f_px) < 1e-3
                     ? 0
                     : 1;
      }
    }
    std::printf("[depth_pro2] stage, %s: %zu / %zu / %zu beats, %zu "
                "values off the library's, %zu out of order, %zu without "
                "the focal length (%.1f px); arena %.2f MB while it ran "
                "(the frames' figure %.2f), %.2f after; loads %d\n",
                a.name, r.depth.size(), r.inv.size(), r.color.size(), off,
                order, units, want.empty() ? 0.0 : (double)want[0].f_px,
                r.booked / 1048576.0, r.run_bytes / 1048576.0,
                r.after / 1048576.0, r.loads);
    EXPECT_TRUE(shaped && off == 0 && order == 0 && units == 0);
    EXPECT_TRUE(r.booked == r.run_bytes && r.run_bytes > 0);
    EXPECT_TRUE(r.after == 0 && r.loads == 1);
  }
  // No focal length anywhere: relative depth, 1 / inverse depth.
  const StageRun r = run_stage_(
      fr, h, w, stage_cfg_({{"hf_dir", FlexData::make_string(dir)}}), 0.0,
      false, stage_cfg_({{"focal_dir", FlexData::make_string("none")}}));
  ASSERT_TRUE(r.ok && (int)r.depth.size() == F);
  bool rel = (int)r.depth.size() == F;
  for (const auto& g : r.depth) { rel = rel && g.units == "relative"; }
  EXPECT_TRUE(rel);
}

// The stage's keys: each refused at construction where it is not a value
// the stage runs.
TEST(depth_pro2, the_stage_checks_its_config)
{
  Session sess;
  auto make = [&](std::initializer_list<std::pair<const char*, FlexData>> kv) {
    FlexData c = FlexData::make_object();
    c.as_object().insert_or_assign("hf_dir",
                                   FlexData::make_string("/no/such/model"));
    for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
    DepthEstimateStage st(&sess, "dp", std::vector<InEdge>{}, std::move(c));
    return st.config_error();
  };
  // The model's own keys, on its model config's source.
  auto make_mc =
      [&](std::initializer_list<std::pair<const char*, FlexData>> kv) {
        FlexData c = FlexData::make_object();
        for (const auto& [k, v] : kv) {
          c.as_object().insert_or_assign(k, v);
        }
        DepthPro2ModelConfigStage st(&sess, "c", std::vector<InEdge>{},
                                     std::move(c));
        return st.config_error();
      };
  EXPECT_TRUE(make({}).empty());
  EXPECT_TRUE(make({{"mode", FlexData::make_string("video")}}).empty());
  EXPECT_TRUE(!make({{"mode", FlexData::make_string("buffered")}}).empty());
  EXPECT_TRUE(!make({{"f_px", FlexData::make_real(-1.0)}}).empty());
  EXPECT_TRUE(make_mc({}).empty());
  EXPECT_TRUE(!make_mc({{"window", FlexData::make_int(0)}}).empty());
  EXPECT_TRUE(!make_mc({{"overlap", FlexData::make_int(16)}}).empty());
  EXPECT_TRUE(!make_mc({{"video_mode", FlexData::make_string("clips")}})
                   .empty());
  EXPECT_TRUE(!make_mc({{"focal_dir", FlexData::make_string("")}})
                   .empty());
  EXPECT_TRUE(make_mc({{"video_mode", FlexData::make_string("unbuffered")},
                       {"window", FlexData::make_int(8)},
                       {"overlap", FlexData::make_int(16)}})
                  .empty());
  // The source emits only what is set, under its family.
  {
    DepthPro2ModelConfigStage st(
        &sess, "c", std::vector<InEdge>{},
        stage_cfg_({{"window", FlexData::make_int(8)}}));
    const FlexData b = st.resolved_config();
    EXPECT_TRUE(model_config::family_of(b) == "depth-pro2" &&
                b.as_object().contains("window") &&
                !b.as_object().contains("overlap") &&
                !b.as_object().contains("focal_dir"));
  }
  EXPECT_TRUE(make({{"i8_gemm", FlexData::make_bool(true)},
                    {"i8_gemm_tier", FlexData::make_string("token")},
                    {"sage_attn", FlexData::make_bool(true)},
                    {"sage_pv8", FlexData::make_bool(true)}})
                  .empty());
  EXPECT_TRUE(!make({{"i8_gemm", FlexData::make_bool(true)},
                     {"i8_gemm_tier", FlexData::make_string("int4")}})
                   .empty());
  // The tier is read only when i8_gemm asks for one.
  EXPECT_TRUE(make({{"i8_gemm_tier", FlexData::make_string("int4")}})
                  .empty());
  // A model config for another family: its keys not applied.
  {
    DepthEstimateStage st(&sess, "dp", std::vector<InEdge>{},
                          stage_cfg_({{"hf_dir", FlexData::make_string(
                                                     "/no/such/model")}}));
    FlexData beat = model_config::make_config("some-other-depth");
    beat.as_object().insert_or_assign("focal_dir",
                                      FlexData::make_string("none"));
    beat.as_object().insert_or_assign("window", FlexData::make_int(3));
    st.apply_constant(2, beat);
    EXPECT_TRUE(st.depth_pro2_params().window == 16 &&
                st.depth_pro2_params().focal_dir == "auto");
    // Its own family's: applied at once, for the launch's plan, and kept
    // across the reset that follows a constant's delivery.
    DepthPro2ModelConfigStage src(&sess, "c", std::vector<InEdge>{},
                                  stage_cfg_({{"window",
                                               FlexData::make_int(5)},
                                              {"video_mode",
                                               FlexData::make_string(
                                                   "unbuffered")}}));
    st.apply_constant(2, src.resolved_config());
    st.reset_run_state();
    EXPECT_TRUE(st.depth_pro2_params().window == 5 &&
                !st.depth_pro2_params().buffered);
    // A run without it: the release's defaults again.
    st.reset_run_state();
    EXPECT_TRUE(st.depth_pro2_params().window == 16 &&
                st.depth_pro2_params().buffered);
  }
}

// Both kinds of checkpoint are told by their tensors: a size as the depth
// model (image / video in and out), the estimator as an attachment.
TEST(depth_pro2, the_checkpoints_are_detected)
{
  const std::string dir = model_dir_("S");
  const char* focal = env_("VPIPE_DEPTH_PRO2_FOCAL_PATH");
  if (dir.empty() || focal == nullptr) { return; }
  // Under names the catalogue does not know, so the tensors decide.
  const fs::path root = fs::temp_directory_path() /
                        fmt("vpipe-dp2-detect-{}", (long long)::getpid())();
  std::error_code ec;
  fs::remove_all(root, ec);
  for (const auto& [from, to] : {std::pair<std::string, const char*>{
                                     dir, "a"},
                                 {std::string(focal), "b"}}) {
    fs::create_directories(root / to);
    for (const char* n : {"config.json", "model.safetensors"}) {
      fs::create_symlink(fs::path(from) / n, root / to / n, ec);
    }
  }
  const DetectedModel d = detect_model_dir((root / "a").string());
  const DetectedModel f = detect_model_dir((root / "b").string());
  const DetectedModel c = detect_model_dir(dir);
  fs::remove_all(root, ec);
  EXPECT_TRUE(c.model_type == "depth-pro2");
  std::printf("[depth_pro2] detected '%s' by %s (%s %s), '%s' by %s\n",
              d.model_type.c_str(), d.detected_by.c_str(),
              d.family.c_str(), d.version.c_str(), f.model_type.c_str(),
              f.detected_by.c_str());
  EXPECT_TRUE(d.model_type == "depth-pro2" &&
              d.detected_by == "depth-pro2-tensors" &&
              d.family == "Depth Pro" && d.version == "2");
  EXPECT_TRUE(d.inputs == (std::vector<std::string>{"image", "video"}));
  EXPECT_TRUE(f.model_type == "depth-pro2" &&
              f.detected_by == "depth-pro2-focal-tensors" &&
              f.outputs.empty());
}

// VPIPE_DEPTH_PRO2_BENCH=<W>x<H>: each size's prediction of one picture
// (and the estimator's), best of 5 after a warm-up, with its TFLOP/s.
TEST(depth_pro2, bench)
{
  const char* b = env_("VPIPE_DEPTH_PRO2_BENCH");
  if (b == nullptr) { return; }
  int w = 0, h = 0;
  if (std::sscanf(b, "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::vector<std::uint8_t> px((std::size_t)3 * h * w);
  for (std::size_t i = 0; i < px.size(); ++i) {
    px[i] = (std::uint8_t)((i * 2654435761u) >> 24);
  }
  std::vector<std::string> dirs;
  for (const char* s : {"S", "B", "L", "H"}) {
    const std::string d = model_dir_(s);
    if (!d.empty()) { dirs.push_back(d); }
  }
  if (const char* f = env_("VPIPE_DEPTH_PRO2_FOCAL_PATH")) {
    dirs.push_back(f);
  }
  // VPIPE_DEPTH_PRO2_BENCH_ARMS: a comma list of the accelerated arms'
  // names ("none" the f16 model), each timed in turn.
  std::vector<Accel> arms = {{"none", -1, 0}};
  if (const char* e = env_("VPIPE_DEPTH_PRO2_BENCH_ARMS")) {
    arms.clear();
    std::string list = std::string(",") + e + ",";
    if (list.find(",none,") != std::string::npos) {
      arms.push_back({"none", -1, 0});
    }
    for (const Accel& a : kAccelArms) {
      if (list.find(std::string(",") + a.name + ",") != std::string::npos) {
        arms.push_back(a);
      }
    }
  }
  for (const std::string& d : dirs) {
    for (const Accel& arm : arms) {
      auto m = load_accel_(mc, d, arm);
      if (!m) { continue; }
      MetalDepthPro2::Picture pic;
      pic.data = px.data();
      double best = 1e30, fl = 0.0;
      for (int r = 0; r < 6; ++r) {
        std::vector<float> out;
        std::vector<std::array<float, 2>> fov;
        std::string err;
        const double f0 = (double)m->flops_counted();
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok =
            m->config().kind == MetalDepthPro2::Config::Kind::kFocal
                ? m->fov({pic}, h, w, &fov, &err)
                : m->predict({pic}, h, w, nullptr, &out, &err);
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        if (!ok) {
          std::printf("[depth_pro2] bench %s: %s\n", d.c_str(), err.c_str());
          break;
        }
        if (r > 0 && s < best) {
          best = s;
          fl = (double)m->flops_counted() - f0;
        }
      }
      std::printf("[depth_pro2] bench %s %-15s %dx%d: %.1f ms, %.3f TFLOP, "
                  "%.2f TFLOP/s%s\n", fs::path(d).filename().c_str(),
                  arm.name, w, h, best * 1e3, fl * 1e-12, fl * 1e-12 / best,
                  m->uses_matrix_cores() ? " (matrix cores)" : "");
    }
  }
}
