// Sapiens 2 (facebookresearch/sapiens2): the pose and normal models, the
// pose family's Sapiens 2 checkpoints and the normal-estimate stage.
//
// Goldens come from tools/dump_sapiens2_golden.py, which restates the
// backbone and both heads (the repository read as data, never run):
// VPIPE_SAPIENS2_GOLDEN names a dir of cases (or a case itself), each
// holding meta.json ("kind": "pose" | "normal", "ckpt") and .npy arrays.

#include "minitest.h"
#include "pose-stage-harness.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/sapiens2/metal-sapiens2.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/model-detect.h"
#include "stages/vision/normal-estimate-stage.h"
#include "stages/vision/normal-family.h"
#include "stages/vision/pose-estimate-stage.h"
#include "stages/vision/pose-family.h"
#include "stages/vision/pose-topdown.h"
#include "stages/vision/sapiens-pose-model-config-stage.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::pose_test;
using genai::MetalSapiens2;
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

// A little-endian .npy (version 1 / 2 header) of u1 or f4, C order.
struct Npy {
  std::vector<int> shape;
  std::string dtype;
  std::vector<std::uint8_t> raw;
  std::size_t n = 0;

  double at(std::size_t i) const
  {
    if (dtype == "u1") { return raw[i]; }
    float v;
    std::memcpy(&v, raw.data() + i * 4, 4);
    return v;
  }
};

bool
read_npy_(const fs::path& p, Npy* out)
{
  std::ifstream f(p, std::ios::binary);
  if (!f) { return false; }
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { return false; }
  std::uint32_t hl = 0;
  if (magic[6] == 1) {
    std::uint16_t h16 = 0;
    f.read(reinterpret_cast<char*>(&h16), 2);
    hl = h16;
  } else {
    f.read(reinterpret_cast<char*>(&hl), 4);
  }
  std::string hdr(hl, '\0');
  f.read(hdr.data(), hl);
  const auto d = hdr.find("'descr': '");
  out->dtype = hdr.substr(d + 11, 2);
  if (out->dtype != "u1" && out->dtype != "f4") { return false; }
  const auto s0 = hdr.find('(', hdr.find("'shape'"));
  const auto s1 = hdr.find(')', s0);
  std::string sh = hdr.substr(s0 + 1, s1 - s0 - 1);
  out->shape.clear();
  out->n = 1;
  std::size_t pos = 0;
  while (pos < sh.size()) {
    while (pos < sh.size() && (sh[pos] == ' ' || sh[pos] == ',')) { ++pos; }
    if (pos >= sh.size()) { break; }
    const int v = std::atoi(sh.c_str() + pos);
    out->shape.push_back(v);
    out->n *= (std::size_t)v;
    while (pos < sh.size() && sh[pos] != ',') { ++pos; }
  }
  out->raw.resize(out->n * (out->dtype == "u1" ? 1 : 4));
  f.read(reinterpret_cast<char*>(out->raw.data()),
         (std::streamsize)out->raw.size());
  return (std::size_t)f.gcount() == out->raw.size();
}

std::vector<fs::path>
cases_(const char* kind)
{
  std::vector<fs::path> out;
  const char* g = env_("VPIPE_SAPIENS2_GOLDEN");
  if (g == nullptr) { return out; }
  auto take = [&](const fs::path& d) {
    const FlexData m = read_json_(d / "meta.json");
    if (m.is_object() && m.as_object().contains("kind") &&
        m.as_object().at("kind").as_string("") == kind) {
      out.push_back(d);
    }
  };
  const fs::path root(g);
  if (fs::exists(root / "meta.json")) {
    take(root);
    return out;
  }
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(root, ec)) {
    if (fs::exists(e.path() / "meta.json")) { take(e.path()); }
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::string
checkpoint_(const FlexData& meta)
{
  const FlexData c = meta.as_object().at("ckpt");
  return c.is_string() ? std::string(c.as_string()) : std::string();
}

double
rel_l2_(const float* a, const Npy& b)
{
  double num = 0, den = 0;
  for (std::size_t i = 0; i < b.n; ++i) {
    const double r = b.at(i);
    const double d = (double)a[i] - r;
    num += d * d;
    den += r * r;
  }
  return den > 0 ? std::sqrt(num / den) : INFINITY;
}

double
rel_l2_(const Npy& a, const Npy& b)
{
  std::vector<float> v(a.n);
  for (std::size_t i = 0; i < a.n; ++i) { v[i] = (float)a.at(i); }
  return rel_l2_(v.data(), b);
}

// The configuration off the checkpoint, cut to the golden's blocks.
bool
config_(const std::string& file, const FlexData& meta,
        MetalSapiens2::Config* cfg, std::string* err)
{
  if (!MetalSapiens2::config_from_file(file, cfg, err)) { return false; }
  const int layers = (int)meta.as_object().at("layers").as_int(0);
  if (layers > 0 && layers < cfg->depth) {
    cfg->depth = layers;
    cfg->kv.resize((std::size_t)layers);
  }
  return true;
}

// Whether `ours` is within `bar` x the reference's own bf16 distance
// from its fp32 (a golden that lacks the array: true, said).
bool
check_(const fs::path& dir, const char* name, const std::vector<float>& ours,
       double bar)
{
  Npy f32, b16;
  if (!read_npy_(dir / (std::string(name) + ".npy"), &f32) ||
      !read_npy_(dir / (std::string(name) + "_bf16.npy"), &b16)) {
    std::printf("[sapiens2] %s: not in the golden\n", name);
    return true;
  }
  if (ours.size() != f32.n) {
    std::printf("[sapiens2] %s: %zu values against %zu\n", name,
                ours.size(), f32.n);
    return false;
  }
  const double o = rel_l2_(ours.data(), f32);
  const double b = rel_l2_(b16, f32);
  std::printf("[sapiens2] %-9s ours %.5f  ref bf16 %.5f  (x %.2f)\n", name,
              o, b, b > 0 ? o / b : 0.0);
  return o <= bar * b;
}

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
  const std::size_t top =
      std::max(peak.load(), mc->memory_budget().allocated);
  return top > base ? top - base : 0;
}

}  // namespace

// THE POSE NETWORK against the reference's fp32: the stream after block
// 0, the backbone's map, the heatmaps of the crop alone and flip-averaged,
// each within 1.25x the reference's own bf16 distance.
TEST(sapiens2, the_pose_network_matches_reference)
{
  const auto cs = cases_("pose");
  if (cs.empty()) {
    std::printf("[sapiens2] SKIP: VPIPE_SAPIENS2_GOLDEN has no pose case\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  for (const auto& dir : cs) {
    const FlexData meta = read_json_(dir / "meta.json");
    const std::string file = checkpoint_(meta);
    if (file.empty() || !fs::exists(file)) {
      std::printf("[sapiens2] %s: no checkpoint, skipped\n",
                  dir.filename().c_str());
      continue;
    }
    MetalSapiens2::Config cfg;
    std::string err;
    const bool cok = config_(file, meta, &cfg, &err);
    if (!cok) { std::printf("[sapiens2] %s\n", err.c_str()); }
    ASSERT_TRUE(cok);
    if (!cok) { continue; }
    std::printf("[sapiens2] %s: dim %d depth %d heads %d (hd %d at %d) "
                "ffn %d keypoints %d\n",
                fs::path(file).filename().c_str(), cfg.dim, cfg.depth,
                cfg.heads, cfg.hd, cfg.head_pad(), cfg.ffn, cfg.keypoints);
    auto m = MetalSapiens2::load(genai::WeightSet::open(file, nullptr), mc,
                                 cfg, &err);
    if (!m) { std::printf("[sapiens2] load: %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    Npy crop;
    ASSERT_TRUE(read_npy_(dir / "crop.npy", &crop));
    std::vector<std::uint8_t> pl(crop.raw.begin(), crop.raw.end());
    MetalSapiens2::Probe pr;
    const bool ok = m->probe(pl.data(), 0, 0, 0, &pr, &err);
    if (!ok) { std::printf("[sapiens2] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    EXPECT_TRUE(check_(dir, "layer0", pr.layer0, 1.25));
    EXPECT_TRUE(check_(dir, "backbone", pr.backbone, 1.25));
    EXPECT_TRUE(check_(dir, "heat", pr.head, 1.25));
    std::vector<float> avg;
    const bool hok = m->heatmaps({pl.data()}, &avg, &err);
    ASSERT_TRUE(hok);
    if (hok) { EXPECT_TRUE(check_(dir, "heat_flip", avg, 1.25)); }
    std::printf("[sapiens2] held %.1f MB, %.1f GFLOP, matrix cores %d, "
                "hw convs %ld, gather %ld\n", m->held_bytes() / 1048576.0,
                m->flops_counted() / 1e9, (int)m->uses_matrix_cores(),
                m->hw_convs(), m->gather_convs());
  }
}

// THE NORMAL NETWORK: the canvas the picture is laid on (cv2.resize's
// coordinates, its pixels within a level of OpenCV's -- this tree's ARM
// build of cv2 resizes u8 in neither of its documented fixed-point forms),
// the stream after block 0, the backbone, the unit normals at 1024 x 768
// and the normals cut and resized to the picture, each within 1.25x the
// reference's bf16; and the network ALONE, fed the reference's own
// canvas, within 0.75x (the level of the canvas is most of what is left).
TEST(sapiens2, the_normal_network_matches_reference)
{
  const auto cs = cases_("normal");
  if (cs.empty()) {
    std::printf("[sapiens2] SKIP: VPIPE_SAPIENS2_GOLDEN has no normal "
                "case\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  for (const auto& dir : cs) {
    const FlexData meta = read_json_(dir / "meta.json");
    const std::string file = checkpoint_(meta);
    if (file.empty() || !fs::exists(file)) { continue; }
    MetalSapiens2::Config cfg;
    std::string err;
    const bool cok = config_(file, meta, &cfg, &err);
    if (!cok) { std::printf("[sapiens2] %s\n", err.c_str()); }
    ASSERT_TRUE(cok);
    if (!cok) { continue; }
    auto m = MetalSapiens2::load(genai::WeightSet::open(file, nullptr), mc,
                                 cfg, &err);
    if (!m) { std::printf("[sapiens2] load: %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    Npy pic, canvas;
    ASSERT_TRUE(read_npy_(dir / "picture.npy", &pic));
    ASSERT_TRUE(read_npy_(dir / "canvas.npy", &canvas));
    const int h = pic.shape[1], w = pic.shape[2];
    const MetalSapiens2::Fit f = MetalSapiens2::fit(h, w);
    const auto o = meta.as_object();
    EXPECT_TRUE(f.rw == (int)o.at("rw").as_int() &&
                f.rh == (int)o.at("rh").as_int() &&
                f.left == (int)o.at("left").as_int() &&
                f.top == (int)o.at("top").as_int());
    MetalSapiens2::Probe pr;
    const bool ok = m->probe(pic.raw.data(), w, h, (std::size_t)w, &pr,
                             &err);
    if (!ok) { std::printf("[sapiens2] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    std::size_t diff = 0, big = 0;
    for (std::size_t i = 0; i < canvas.n; ++i) {
      const int d = std::abs((int)pr.canvas[i] - (int)canvas.raw[i]);
      if (d > 0) { ++diff; }
      if (d > 1) { ++big; }
    }
    std::printf("[sapiens2] canvas: %zu of %zu bytes differ, %zu by more "
                "than a level\n", diff, canvas.n, big);
    EXPECT_TRUE(big == 0);
    EXPECT_TRUE(check_(dir, "layer0", pr.layer0, 1.25));
    EXPECT_TRUE(check_(dir, "backbone", pr.backbone, 1.25));
    EXPECT_TRUE(check_(dir, "normal", pr.head, 1.25));
    {
      // The normals inside the picture's rectangle (what is cut and
      // resized), and our resize of the REFERENCE's own normals against
      // its final: the resize alone.
      Npy f32n, b16n, fin32;
      if (read_npy_(dir / "normal.npy", &f32n) &&
          read_npy_(dir / "normal_bf16.npy", &b16n) &&
          read_npy_(dir / "final.npy", &fin32)) {
        double no = 0, nb = 0, d = 0;
        for (int c = 0; c < 3; ++c) {
          for (int y = f.top; y < f.top + f.rh; ++y) {
            for (int x = f.left; x < f.left + f.rw; ++x) {
              const std::size_t i =
                  ((std::size_t)c * 1024 + y) * 768 + (std::size_t)x;
              const double r = f32n.at(i);
              no += (pr.head[i] - r) * (pr.head[i] - r);
              nb += (b16n.at(i) - r) * (b16n.at(i) - r);
              d += r * r;
            }
          }
        }
        std::printf("[sapiens2] normal in the picture: ours %.5f  ref bf16 "
                    "%.5f\n", std::sqrt(no / d), std::sqrt(nb / d));
      }
    }
    {
      // The network alone: the reference's own canvas in (a 768 x 1024
      // picture is the canvas itself), so cv2's resize is not in it.
      MetalSapiens2::Probe pc;
      if (m->probe(canvas.raw.data(), 768, 1024, 768, &pc, &err)) {
        Npy f32n, b16n;
        if (read_npy_(dir / "normal.npy", &f32n) &&
            read_npy_(dir / "normal_bf16.npy", &b16n)) {
          const double o = rel_l2_(pc.head.data(), f32n);
          const double b = rel_l2_(b16n, f32n);
          std::printf("[sapiens2] normal from the reference's canvas: ours "
                      "%.5f  ref bf16 %.5f  (x %.2f)\n", o, b, o / b);
          EXPECT_TRUE(o <= 0.75 * b);
        }
      }
    }
    std::vector<float> fin((std::size_t)3 * h * w);
    std::vector<std::uint8_t> col((std::size_t)3 * h * w);
    const bool nok = m->normals(pic.raw.data(), w, h, (std::size_t)w,
                                fin.data(), col.data(), &err);
    ASSERT_TRUE(nok);
    if (nok) { EXPECT_TRUE(check_(dir, "final", fin, 1.25)); }
    // The colour picture is (n + 1) / 2 * 255 truncated.
    std::size_t bad = 0;
    for (std::size_t i = 0; i < fin.size(); ++i) {
      const int want = (int)std::min(255.0f, std::max(0.0f,
                                     (fin[i] + 1.0f) * 0.5f * 255.0f));
      if (std::abs(want - (int)col[i]) > 1) { ++bad; }
    }
    EXPECT_TRUE(bad == 0);
    std::printf("[sapiens2] held %.1f MB, %.1f GFLOP, matrix cores %d, "
                "hw convs %ld, gather %ld\n", m->held_bytes() / 1048576.0,
                m->flops_counted() / 1e9, (int)m->uses_matrix_cores(),
                m->hw_convs(), m->gather_convs());
  }
}

// MEMORY: a load holds what weight_bytes() books off the checkpoint's
// header, and a forward's device growth stays within scratch_bytes() --
// pose with one person and a batch of two, normal at two picture sizes.
TEST(sapiens2, a_run_holds_what_it_books)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  for (const char* kind : {"pose", "normal"}) {
    const auto cs = cases_(kind);
    if (cs.empty()) { continue; }
    const std::string file = checkpoint_(read_json_(cs[0] / "meta.json"));
    if (file.empty() || !fs::exists(file)) { continue; }
    MetalSapiens2::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalSapiens2::config_from_file(file, &cfg, &err));
    cfg.batch = 2;
    const std::uint64_t booked = MetalSapiens2::weight_bytes(file, -1, &err);
    const std::uint64_t brief =
        MetalSapiens2::load_transient_bytes(file, -1, &err);
    std::vector<std::uint8_t> img((std::size_t)3 * 1024 * 768);
    for (std::size_t i = 0; i < img.size(); ++i) {
      img[i] = (std::uint8_t)((i * 31) & 255);
    }
    const bool pose = cfg.head == MetalSapiens2::Head::kPose;
    auto forward = [&](MetalSapiens2& m, int n, int h, int w) {
      if (pose) {
        std::vector<float> hm;
        std::vector<const std::uint8_t*> in((std::size_t)n, img.data());
        return m.heatmaps(in, &hm, &err);
      }
      std::vector<float> out((std::size_t)3 * h * w);
      return m.normals(img.data(), w, h, (std::size_t)w, out.data(),
                       nullptr, &err);
    };
    {
      // A throwaway load and forward first: the kernel libraries and the
      // pipelines are the process's.
      auto t = MetalSapiens2::load(genai::WeightSet::open(file, nullptr), mc,
                                   cfg, &err);
      ASSERT_TRUE(t != nullptr);
      if (t) { forward(*t, 2, 512, 512); }
    }
    std::unique_ptr<MetalSapiens2> m;
    const std::size_t base = mc->memory_budget_settled().allocated;
    const std::size_t grew = device_peak_of_(mc, [&] {
      m = MetalSapiens2::load(genai::WeightSet::open(file, nullptr), mc, cfg,
                              &err);
    });
    const std::size_t now = mc->memory_budget_settled().allocated;
    const std::size_t kept = now > base ? now - base : 0;
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    std::printf("[sapiens2] %s: held %.3f MB, booked %.3f, device kept "
                "%.3f, grew at most %.3f (transient %.3f)\n", kind,
                m->held_bytes() / 1048576.0, booked / 1048576.0,
                kept / 1048576.0, grew / 1048576.0, brief / 1048576.0);
    EXPECT_TRUE(m->held_bytes() == booked);
    EXPECT_TRUE(kept <= booked);
    EXPECT_TRUE(grew <= booked + brief);
    const std::vector<std::pair<int, int>> sizes =
        pose ? std::vector<std::pair<int, int>>{{1, 0}, {2, 0}}
             : std::vector<std::pair<int, int>>{{512, 512}, {768, 1024}};
    for (const auto& [a, b] : sizes) {
      const int n = pose ? a : 1, h = pose ? 0 : a, w = pose ? 0 : b;
      bool ok = true;
      auto run = [&] { ok = forward(*m, n, h, w); };
      run();
      m->release_scratch();
      const std::uint64_t want = MetalSapiens2::scratch_bytes(cfg, n, h, w);
      const std::size_t g = device_peak_of_(mc, run);
      ASSERT_TRUE(ok);
      std::printf("[sapiens2]   %s %d x %d: grew %.2f MB, held %.2f, "
                  "booked %.2f\n", kind, a, b, g / 1048576.0,
                  m->scratch_held() / 1048576.0, want / 1048576.0);
      EXPECT_TRUE(g <= want);
      EXPECT_TRUE(m->scratch_held() <= want);
    }
  }
}

namespace {

// The picture of the first normal case (planar RGB), its dims out.
std::vector<std::uint8_t>
picture_(int* h, int* w)
{
  const auto cs = cases_("normal");
  Npy pic;
  if (cs.empty() || !read_npy_(cs[0] / "picture.npy", &pic)) { return {}; }
  *h = pic.shape[1];
  *w = pic.shape[2];
  return pic.raw;
}

class NormalSink : public TypedStage<NormalSink> {
public:
  static constexpr const char* kTypeName = "ut-normal-sink";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> data;
  std::vector<std::vector<std::int64_t>> shapes;
  std::vector<FlexData> sidebands;
  std::size_t booked = 0;

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      shapes.emplace_back(tb->shape.begin(), tb->shape.end());
      data.emplace_back(tb->as_u8(), tb->as_u8() + tb->byte_size());
      sidebands.push_back(tb->sideband);
    }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = mgr->declared_scratch("normal-estimate:ne");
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

}  // namespace

// THE NORMAL STAGE: the picture through a pipeline, its normals and colour
// picture the library's BIT FOR BIT (contiguous rows and rows padded), the
// normals' sideband the picture's with normal_frame "camera", the arena
// booked at the picture's size while it runs and nothing after, one load.
TEST(sapiens2, the_normal_stage_runs_as_the_library)
{
  const auto cs = cases_("normal");
  if (cs.empty()) { return; }
  const std::string file = checkpoint_(read_json_(cs[0] / "meta.json"));
  if (file.empty() || !fs::exists(file)) { return; }
  int h = 0, w = 0;
  const std::vector<std::uint8_t> px = picture_(&h, &w);
  ASSERT_TRUE(!px.empty());
  if (px.empty()) { return; }
  const std::size_t hw = (std::size_t)h * w;
  std::vector<float> want_n(3 * hw);
  std::vector<std::uint8_t> want_c(3 * hw);
  {
    Session ls;
    std::string err;
    auto r = normal::sapiens2_normal_family().load(&ls, file,
                                                   normal::Accel{}, &err);
    ASSERT_TRUE(r != nullptr);
    if (!r) { return; }
    ASSERT_TRUE(r->estimate(px.data(), w, h, (std::size_t)w, want_n.data(),
                            want_c.data(), &err));
    std::printf("[sapiens2] %s\n", r->describe().c_str());
  }
  for (int padded = 0; padded < 2; ++padded) {
    Session sess;
    auto* mgr = sess.services()->generative_model_manager();
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<PoseSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->px = px;
    src_u->h = h;
    src_u->w = w;
    src_u->beats = 2;
    src_u->row_pitch = padded ? (w + 64) & ~63 : 0;
    src_u->allocate_oports(2);
    auto* src = pl->insert_stage(std::move(src_u));
    auto* st = static_cast<NormalEstimateStage*>(pl->insert_stage(
        std::make_unique<NormalEstimateStage>(
            &sess, "ne", std::vector<InEdge>{{src, 0}},
            cfg_({{"hf_dir", FlexData::make_string(file)}}))));
    NormalSink* sinks[2];
    for (unsigned o = 0; o < 2; ++o) {
      sinks[o] = static_cast<NormalSink*>(pl->insert_stage(
          std::make_unique<NormalSink>(&sess, fmt("sink{}", o)(),
                                       std::vector<InEdge>{{st, o}},
                                       FlexData::make_object())));
    }
    bool ok = false;
    {
      PipelineRuntime rt(pl.get(), &sess);
      ok = rt.launch();
      if (ok) {
        rt.wait_idle();
        rt.stop();
      }
    }
    ASSERT_TRUE(ok);
    std::size_t off = 0;
    for (const auto& d : sinks[0]->data) {
      const bool bad = d.size() != want_n.size() * 4 ||
                       std::memcmp(d.data(), want_n.data(), d.size()) != 0;
      if (bad && d.size() == want_n.size() * 4) {
        const auto* f = reinterpret_cast<const float*>(d.data());
        double m = 0;
        std::size_t n = 0;
        for (std::size_t i = 0; i < want_n.size(); ++i) {
          const double e = std::fabs((double)f[i] - want_n[i]);
          n += e > 0;
          m = std::max(m, e);
        }
        std::printf("[sapiens2]   normals: %zu values differ, max %.3g\n",
                    n, m);
      }
      off += bad;
    }
    for (const auto& d : sinks[1]->data) {
      const bool bad = d.size() != want_c.size() ||
                       std::memcmp(d.data(), want_c.data(), d.size()) != 0;
      if (bad) { std::printf("[sapiens2]   colour differs\n"); }
      off += bad;
    }
    std::size_t shape = 0;
    for (std::size_t k = 0; k < sinks[0]->shapes.size(); ++k) {
      const auto& s = sinks[0]->shapes[k];
      const FlexData& sb = sinks[0]->sidebands[k];
      shape += !(s.size() == 3 && s[0] == 3 && s[1] == h && s[2] == w &&
                 bag::integer(sb, "tag", -1) == (std::int64_t)(100 + k) &&
                 bag::text(sb, "normal_frame", "") == "camera");
    }
    const std::uint64_t run = st->run_bytes(h, w);
    const std::size_t after = mgr->declared_scratch("normal-estimate:ne");
    std::printf("[sapiens2] normal stage%s: %zu / %zu beats, %zu off the "
                "library, %zu shapes off; arena %.2f MB (the picture's "
                "%.2f), %.2f after; loads %d\n", padded ? ", rows padded" : "",
                sinks[0]->data.size(), sinks[1]->data.size(), off, shape,
                sinks[0]->booked / 1048576.0, run / 1048576.0,
                after / 1048576.0, st->loads());
    EXPECT_TRUE(sinks[0]->data.size() == 2 && sinks[1]->data.size() == 2);
    EXPECT_TRUE(off == 0 && shape == 0);
    EXPECT_TRUE(sinks[0]->booked == run && run > 0);
    EXPECT_TRUE(after == 0 && st->loads() == 1);
  }
}

// THE POSE STAGE over a Sapiens 2 checkpoint: pose-estimate (the Sapiens
// pose family) runs it as the family's runner does, bit for bit.
TEST(sapiens2, the_pose_stage_runs_sapiens2)
{
  const auto cs = cases_("pose");
  if (cs.empty()) { return; }
  const std::string file = checkpoint_(read_json_(cs[0] / "meta.json"));
  if (file.empty() || !fs::exists(file)) { return; }
  int h = 0, w = 0;
  const std::vector<std::uint8_t> px = picture_(&h, &w);
  if (px.empty()) { return; }
  EXPECT_TRUE(pose::sapiens_pose_family().recognizes(file));
  EXPECT_TRUE(pose::family_for(file) == &pose::sapiens_pose_family());
  const FlexData mcfg = cfg_({{"flip_test", FlexData::make_bool(true)}});
  std::vector<pose::Person> want(1);
  want[0].box = {0.0f, 0.0f, (float)w, (float)h};
  {
    Session ls;
    std::string err;
    auto r = pose::sapiens_pose_family().load(&ls, file, mcfg, pose::Accel{},
                                              &err);
    if (!r) { std::printf("[sapiens2] %s\n", err.c_str()); }
    ASSERT_TRUE(r != nullptr);
    if (!r) { return; }
    std::printf("[sapiens2] %s\n", r->describe().c_str());
    ASSERT_TRUE(r->estimate(px.data(), w, h, (std::size_t)w, &want, &err));
  }
  const PoseRun r = run_pose_stage_<SapiensPoseModelConfigStage>(
      px, h, w, cfg_({{"hf_dir", FlexData::make_string(file)}}), FlexData{},
      mcfg);
  ASSERT_TRUE(r.ok);
  std::size_t off = 0;
  for (const FlexData& g : r.records) { off += poses_off_(g, want); }
  std::printf("[sapiens2] pose stage: %zu beats, %zu values off; arena "
              "%.2f MB (%.2f), %.2f after; loads %d\n", r.records.size(),
              off, r.booked / 1048576.0, r.run_bytes / 1048576.0,
              r.after / 1048576.0, r.loads);
  EXPECT_TRUE(r.records.size() == 2 && off == 0);
  EXPECT_TRUE(r.booked == r.run_bytes && r.run_bytes > 0);
  EXPECT_TRUE(r.after == 0 && r.loads == 1);
}

// DETECTION: each head's checkpoint, as a file and as a folder (with HF's
// model.safetensors twin beside it), reads as its stage's model type; the
// folder's checkpoint is the release's own name.
TEST(sapiens2, a_checkpoint_is_detected)
{
  int ran = 0;
  for (const char* kind : {"pose", "normal"}) {
    const auto cs = cases_(kind);
    if (cs.empty()) { continue; }
    const std::string file = checkpoint_(read_json_(cs[0] / "meta.json"));
    if (file.empty() || !fs::exists(file)) { continue; }
    ++ran;
    const bool pose = std::string(kind) == "pose";
    const std::string want = pose ? "sapiens-pose" : "sapiens2-normal";
    const auto head = pose ? MetalSapiens2::Head::kPose
                           : MetalSapiens2::Head::kNormal;
    const std::string dir = fs::path(file).parent_path().string();
    const DetectedModel f = detect_model_dir(file);
    const DetectedModel d = detect_model_dir(dir);
    std::string e;
    const std::string picked = MetalSapiens2::checkpoint_file(dir, head, &e);
    const auto other = pose ? MetalSapiens2::Head::kNormal
                            : MetalSapiens2::Head::kPose;
    const std::string none = MetalSapiens2::checkpoint_file(file, other, &e);
    std::printf("[sapiens2] %s: file '%s' (%s %s) by %s, folder '%s', "
                "picked %s\n", kind, f.model_type.c_str(), f.family.c_str(),
                f.version.c_str(), f.detected_by.c_str(),
                d.model_type.c_str(), fs::path(picked).filename().c_str());
    EXPECT_TRUE(f.model_type == want && f.detected_by == "sapiens2-tensors");
    // A folder holding both heads reads as the pose model's (the first
    // asked); one holding this head alone as its own.
    const bool both =
        !MetalSapiens2::checkpoint_file(dir, other, &e).empty();
    EXPECT_TRUE(d.model_type == (both ? std::string("sapiens-pose") : want));
    EXPECT_TRUE(fs::path(picked).filename().string().rfind("sapiens2_", 0) ==
                0);
    EXPECT_TRUE(none.empty());
    EXPECT_TRUE(f.outputs == (std::vector<std::string>{pose ? "pose"
                                                             : "normals"}));
  }
  if (ran == 0) { std::printf("[sapiens2] SKIP: no golden\n"); }
}

// THE TIERS (matrix cores): each int8 GEMM tier and SageAttention against
// the reference's fp32 -- pose's flip-averaged heatmaps, normal's unit
// normals from the reference's own canvas -- engaged, the load holding
// what weight_bytes() books at its tier and a forward growing within
// scratch_bytes(). Without matrix cores the f16 arm alone runs.
TEST(sapiens2, the_accelerated_tiers_hold_their_bars)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const bool mx = mc->supports_matrix_cores();
  struct Arm {
    const char* name;
    int tier;
    bool sage, pv8;
    double bar;  // x the reference's bf16 distance
  };
  const Arm arms[] = {
    {"f16", -1, false, false, 1.25},
    {"accurate", 0, false, false, 3.0},
    {"fast", 1, false, false, 4.0},
    {"token", 2, false, false, 4.0},
    {"token_plain", 3, false, false, 20.0},
    {"sage", -1, true, false, 3.0},
    {"sage+pv8", -1, true, true, 4.0},
    {"token+sage+pv8", 2, true, true, 6.0},
  };
  const char* only = env_("VPIPE_SAPIENS2_ACCEL_ARMS");
  for (const char* kind : {"pose", "normal"}) {
    const auto cs = cases_(kind);
    if (cs.empty()) { continue; }
    const fs::path dir = cs[0];
    const FlexData meta = read_json_(dir / "meta.json");
    const std::string file = checkpoint_(meta);
    if (file.empty() || !fs::exists(file)) { continue; }
    const bool pose = std::string(kind) == "pose";
    Npy in, f32, b16;
    ASSERT_TRUE(read_npy_(dir / (pose ? "crop.npy" : "canvas.npy"), &in));
    const char* ref = pose ? "heat_flip" : "normal";
    ASSERT_TRUE(read_npy_(dir / (std::string(ref) + ".npy"), &f32) &&
                read_npy_(dir / (std::string(ref) + "_bf16.npy"), &b16));
    const double bar = rel_l2_(b16, f32);
    for (const Arm& a : arms) {
      if (!mx && (a.tier >= 0 || a.sage)) { continue; }
      if (only != nullptr &&
          (std::string(",") + only + ",").find(std::string(",") + a.name +
                                               ",") == std::string::npos) {
        continue;
      }
      MetalSapiens2::Config cfg;
      std::string err;
      ASSERT_TRUE(config_(file, meta, &cfg, &err));
      cfg.i8_tier = genai::relayvsr::effective_i8_tier(a.tier, mx);
      cfg.sage_attn = a.sage;
      cfg.sage_pv8 = a.pv8;
      const std::uint64_t booked =
          MetalSapiens2::weight_bytes(file, cfg.i8_tier, &err);
      std::vector<float> out;
      auto run = [&](MetalSapiens2& m) {
        out.clear();
        if (pose) { return m.heatmaps({in.raw.data()}, &out, &err); }
        out.resize((std::size_t)3 * 1024 * 768);
        return m.normals(in.raw.data(), 768, 1024, 768, out.data(), nullptr,
                         &err);
      };
      {
        // Warm the pipelines first: the process's, not the model's.
        auto t = MetalSapiens2::load(genai::WeightSet::open(file, nullptr),
                                     mc, cfg, &err);
        ASSERT_TRUE(t != nullptr);
        if (t) { run(*t); }
      }
      auto m = MetalSapiens2::load(genai::WeightSet::open(file, nullptr), mc,
                                   cfg, &err);
      ASSERT_TRUE(m != nullptr);
      if (!m) { continue; }
      bool ok = run(*m);
      ASSERT_TRUE(ok && out.size() == f32.n);
      if (!ok || out.size() != f32.n) { continue; }
      const double d = rel_l2_(out.data(), f32);
      double ms = 1e30;
      for (int i = 0; i < 2; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> keep = out;
        run(*m);
        out.swap(keep);
        ms = std::min(ms, std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count());
      }
      m->release_scratch();
      const std::size_t grew = device_peak_of_(mc, [&] { run(*m); });
      const std::uint64_t want =
          pose ? MetalSapiens2::scratch_bytes(cfg, 1)
               : MetalSapiens2::scratch_bytes(cfg, 1, 1024, 768);
      std::printf("[sapiens2] %-6s %-15s x %.2f the ref bf16; int8 GEMMs "
                  "%ld, Sage %ld, hw convs %ld (gather %ld); held %.1f MB "
                  "(booked %.1f), grew %.1f MB (booked %.1f); %.0f ms\n",
                  kind, a.name, bar > 0 ? d / bar : 0.0, m->i8_gemms(),
                  m->sage_calls(), m->hw_convs(), m->gather_convs(),
                  m->held_bytes() / 1048576.0, booked / 1048576.0,
                  grew / 1048576.0, want / 1048576.0, ms);
      EXPECT_TRUE(d <= a.bar * bar);
      EXPECT_TRUE(m->held_bytes() == booked);
      EXPECT_TRUE(grew <= want);
      EXPECT_TRUE(cfg.i8_tier < 0 || m->i8_gemms() > 0);
      EXPECT_TRUE(!a.sage || m->sage_calls() > 0);
      // Every head conv on the hardware convolution where it is wanted.
      const bool hw = MetalSapiens2::hw_conv_wanted(mc);
      EXPECT_TRUE(hw ? m->hw_convs() > 0 && m->gather_convs() == 0
                     : m->hw_convs() == 0);
    }
  }
}
