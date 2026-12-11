// Sapiens pose (facebookresearch/sapiens) and the top-down host pieces
// every top-down pose family shares (stages/vision/pose-topdown.h).
//
// Goldens come from tools/dump_sapiens_pose_golden.py, which restates
// mmpose's crop, the network and the UDP decode (the repository read as
// data, never run): VPIPE_SAPIENS_POSE_GOLDEN names a dir of cases (or a
// case itself), each holding meta.json and .npy arrays.

#include "minitest.h"
#include "pose-stage-harness.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/model-config-source.h"
#include "stages/model-detect.h"
#include "stages/vision/pose-estimate-stage.h"
#include "stages/vision/pose-family.h"
#include "stages/vision/sapiens-pose-model-config-stage.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/sapiens/metal-sapiens-pose.h"
#include "generative-models/weight-set.h"
#include "common/session.h"
#include "stages/vision/pose-topdown.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

using namespace vpipe;
using namespace vpipe::pose_test;
using genai::MetalSapiensPose;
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

// A little-endian .npy (version 1 / 2 header) of u1, f4 or f8, as f64 or
// bytes. Shape out.
struct Npy {
  std::vector<int> shape;
  std::string dtype;
  std::vector<std::uint8_t> raw;
  std::size_t n = 0;

  double at(std::size_t i) const
  {
    if (dtype == "u1") { return raw[i]; }
    if (dtype == "f4") {
      float v;
      std::memcpy(&v, raw.data() + i * 4, 4);
      return v;
    }
    double v;
    std::memcpy(&v, raw.data() + i * 8, 8);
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
  const bool fortran = hdr.find("'fortran_order': True") != std::string::npos;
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
  const std::size_t es =
      out->dtype == "u1" ? 1 : out->dtype == "f4" ? 4 : 8;
  out->raw.resize(out->n * es);
  f.read(reinterpret_cast<char*>(out->raw.data()),
         (std::streamsize)out->raw.size());
  if ((std::size_t)f.gcount() != out->raw.size()) { return false; }
  if (fortran && out->shape.size() > 1) {
    // column-major: reorder into row-major (2-D only)
    if (out->shape.size() != 2) { return false; }
    const std::size_t R = (std::size_t)out->shape[0];
    const std::size_t C = (std::size_t)out->shape[1];
    std::vector<std::uint8_t> t(out->raw.size());
    for (std::size_t i = 0; i < R; ++i) {
      for (std::size_t j = 0; j < C; ++j) {
        std::memcpy(t.data() + (i * C + j) * es,
                    out->raw.data() + (j * R + i) * es, es);
      }
    }
    out->raw.swap(t);
  }
  return true;
}

// The golden cases under VPIPE_SAPIENS_POSE_GOLDEN: the dir itself when it
// holds meta.json, else each subdir that does.
std::vector<fs::path>
cases_()
{
  std::vector<fs::path> out;
  const char* g = env_("VPIPE_SAPIENS_POSE_GOLDEN");
  if (g == nullptr) { return out; }
  const fs::path root(g);
  if (fs::exists(root / "meta.json")) {
    out.push_back(root);
    return out;
  }
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(root, ec)) {
    if (fs::exists(e.path() / "meta.json")) { out.push_back(e.path()); }
  }
  std::sort(out.begin(), out.end());
  return out;
}

// The first case the network ran on (its meta names the checkpoint);
// crop-only cases carry no keypoints.
fs::path
net_case_()
{
  for (const fs::path& c : cases_()) {
    const FlexData m = read_json_(c / "meta.json");
    if (m.is_object() && m.as_object().contains("keypoints")) { return c; }
  }
  return fs::path();
}

pose::Box
box_(const FlexData& meta)
{
  const FlexData bd = meta.as_object().at("box");
  const auto b = bd.as_array();
  return pose::Box{(float)b[0].as_real(), (float)b[1].as_real(),
                   (float)b[2].as_real(), (float)b[3].as_real()};
}

}  // namespace

// THE CROP: mmpose's centre / scale / UDP matrix and cv2.warpAffine,
// byte for byte against OpenCV's own output.
TEST(sapiens_pose, the_crop_is_opencvs)
{
  const auto cs = cases_();
  if (cs.empty()) {
    std::printf("[sapiens_pose] SKIP: VPIPE_SAPIENS_POSE_GOLDEN unset\n");
    return;
  }
  for (const auto& dir : cs) {
    const FlexData meta = read_json_(dir / "meta.json");
    ASSERT_TRUE(meta.is_object());
    const pose::Crop c = pose::udp_crop(box_(meta), 768, 1024);
    const auto o = meta.as_object();
    const FlexData ce = o.at("center"), sc = o.at("scale"),
                   wp = o.at("warp");
    const auto cea = ce.as_array(), sca = sc.as_array(),
               wpa = wp.as_array();
    for (int i = 0; i < 2; ++i) {
      EXPECT_TRUE(c.center[i] == (float)cea[i].as_real());
      EXPECT_TRUE(c.scale[i] == (float)sca[i].as_real());
    }
    for (int i = 0; i < 6; ++i) {
      EXPECT_TRUE(c.warp[i] == (float)wpa[i].as_real());
    }
    Npy img, crop;
    ASSERT_TRUE(read_npy_(dir / "image.npy", &img));
    ASSERT_TRUE(read_npy_(dir / "crop.npy", &crop));
    const int h = img.shape[0], w = img.shape[1];
    // interleaved [h, w, 3] -> planar
    std::vector<std::uint8_t> planar((std::size_t)3 * w * h);
    for (std::size_t i = 0; i < (std::size_t)w * h; ++i) {
      for (int ch = 0; ch < 3; ++ch) {
        planar[(std::size_t)ch * w * h + i] = img.raw[i * 3 + ch];
      }
    }
    std::vector<std::uint8_t> out((std::size_t)3 * 768 * 1024);
    pose::warp_linear_u8(planar.data(), w, h, 3, (std::size_t)w,
                         (std::size_t)w * h, c, out.data());
    std::size_t diff = 0, maxd = 0;
    for (std::size_t i = 0; i < (std::size_t)768 * 1024; ++i) {
      for (int ch = 0; ch < 3; ++ch) {
        const int a = out[(std::size_t)ch * 768 * 1024 + i];
        const int b = crop.raw[i * 3 + ch];
        if (a != b) {
          ++diff;
          maxd = std::max(maxd, (std::size_t)std::abs(a - b));
        }
      }
    }
    std::printf("[sapiens_pose] %s crop: %zu of %d bytes differ "
                "(max %zu)\n",
                dir.filename().c_str(), diff, 3 * 768 * 1024, maxd);
    EXPECT_TRUE(diff == 0);
  }
}

// THE DECODE: UDPHeatmap's DARK-UDP refinement from the reference's own
// heatmaps, against its keypoints.
TEST(sapiens_pose, the_decode_is_mmposes)
{
  const auto cs = cases_();
  if (cs.empty()) {
    std::printf("[sapiens_pose] SKIP: VPIPE_SAPIENS_POSE_GOLDEN unset\n");
    return;
  }
  for (const auto& dir : cs) {
    Npy heat, kp;
    if (!read_npy_(dir / "heat_avg.npy", &heat) ||
        !read_npy_(dir / "kpts.npy", &kp)) {
      continue;
    }
    const FlexData meta = read_json_(dir / "meta.json");
    const pose::Crop c = pose::udp_crop(box_(meta), 768, 1024);
    const int K = heat.shape[0], H = heat.shape[1], W = heat.shape[2];
    std::vector<float> h(heat.n);
    for (std::size_t i = 0; i < heat.n; ++i) { h[i] = (float)heat.at(i); }
    const auto got = pose::decode_udp(h.data(), K, H, W, c);
    double worst = 0, sworst = 0;
    for (int k = 0; k < K; ++k) {
      const double dx = got[k].x - kp.at((std::size_t)k * 3);
      const double dy = got[k].y - kp.at((std::size_t)k * 3 + 1);
      worst = std::max(worst, std::hypot(dx, dy));
      sworst = std::max(sworst, std::fabs(got[k].score -
                                          kp.at((std::size_t)k * 3 + 2)));
    }
    std::printf("[sapiens_pose] %s decode: worst %.3g px, score %.3g\n",
                dir.filename().c_str(), worst, sworst);
    EXPECT_TRUE(worst < 1e-2);
    EXPECT_TRUE(sworst == 0.0);
  }
}

namespace {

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

// The checkpoint: VPIPE_SAPIENS_POSE_TEST_MODEL_PATH (a file or a dir),
// else the golden's own.
std::string
checkpoint_(const FlexData& meta)
{
  std::string err;
  if (const char* p = env_("VPIPE_SAPIENS_POSE_TEST_MODEL_PATH")) {
    const FlexData kp = meta.as_object().at("keypoints");
    const char* sk = MetalSapiensPose::skeleton_of((int)kp.as_int());
    return MetalSapiensPose::checkpoint_file(p, sk, &err);
  }
  const FlexData c = meta.as_object().at("ckpt");
  return c.is_string() ? std::string(c.as_string()) : std::string();
}

std::vector<std::uint8_t>
planar_(const Npy& rgb)
{
  const int h = rgb.shape[0], w = rgb.shape[1];
  std::vector<std::uint8_t> p(rgb.n);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < 3; ++c) {
        p[((std::size_t)c * h + y) * w + x] =
            rgb.raw[((std::size_t)y * w + x) * 3u + c];
      }
    }
  }
  return p;
}

}  // namespace

// THE NETWORK against the reference's fp32: the stream after block 0, the
// backbone's map, the head's deconvs, the heatmaps of the crop alone and
// flip-averaged -- each within 1.25x the reference's own bf16 distance --
// and the decoded keypoints.
TEST(sapiens_pose, the_network_matches_reference)
{
  const auto cs = cases_();
  if (cs.empty()) {
    std::printf("[sapiens_pose] SKIP: VPIPE_SAPIENS_POSE_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  int ran = 0;
  for (const auto& dir : cs) {
    if (!fs::exists(dir / "layer0.npy")) { continue; }
    const FlexData meta = read_json_(dir / "meta.json");
    const std::string file = checkpoint_(meta);
    if (file.empty() || !fs::exists(file)) {
      std::printf("[sapiens_pose] %s: no checkpoint, skipped\n",
                  dir.filename().c_str());
      continue;
    }
    MetalSapiensPose::Config cfg;
    std::string err;
    const bool cok = MetalSapiensPose::config_from_file(file, &cfg, &err);
    if (!cok) { std::printf("[sapiens_pose] %s\n", err.c_str()); }
    ASSERT_TRUE(cok);
    if (!cok) { continue; }
    std::printf("[sapiens_pose] %s: dim %d depth %d heads %d (hd %d at "
                "%d) ffn %d keypoints %d\n",
                fs::path(file).filename().c_str(), cfg.dim, cfg.depth,
                cfg.heads, cfg.head_dim(), cfg.head_pad(), cfg.ffn,
                cfg.keypoints);
    auto m = MetalSapiensPose::load(genai::WeightSet::open(file, nullptr),
                                    mc, cfg, &err);
    if (!m) { std::printf("[sapiens_pose] load: %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    Npy crop;
    ASSERT_TRUE(read_npy_(dir / "crop.npy", &crop));
    const auto pl = planar_(crop);
    MetalSapiensPose::Probe pr;
    const bool ok = m->probe(pl.data(), &pr, &err);
    if (!ok) { std::printf("[sapiens_pose] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    ++ran;
    auto check = [&](const char* name, const std::vector<float>& ours) {
      Npy f32, b16;
      if (!read_npy_(dir / (std::string(name) + ".npy"), &f32) ||
          !read_npy_(dir / (std::string(name) + "_bf16.npy"), &b16)) {
        return;
      }
      ASSERT_TRUE(ours.size() == f32.n);
      if (ours.size() != f32.n) { return; }
      const double o = rel_l2_(ours.data(), f32);
      const double b = rel_l2_(b16, f32);
      std::printf("[sapiens_pose] %-8s ours %.5f  ref bf16 %.5f  (x %.2f)\n",
                  name, o, b, b > 0 ? o / b : 0.0);
      EXPECT_TRUE(o <= 1.25 * b);
    };
    check("layer0", pr.layer0);
    check("backbone", pr.backbone);
    check("deconv", pr.deconv);
    check("heat", pr.heat);
    std::vector<float> avg;
    const bool hok = m->heatmaps({pl.data()}, &avg, &err);
    ASSERT_TRUE(hok);
    if (!hok) { continue; }
    check("heat_avg", avg);
    // The keypoints decoded from our heatmaps against the reference's.
    Npy kp, kb;
    if (read_npy_(dir / "kpts.npy", &kp) &&
        read_npy_(dir / "kpts_bf16.npy", &kb)) {
      const pose::Crop c = pose::udp_crop(box_(meta), 768, 1024);
      const auto got = pose::decode_udp(avg.data(), cfg.keypoints,
                                        MetalSapiensPose::kHeatH,
                                        MetalSapiensPose::kHeatW, c);
      std::vector<double> d, db;
      for (int k = 0; k < cfg.keypoints; ++k) {
        const std::size_t i = (std::size_t)k * 3;
        d.push_back(std::hypot(got[k].x - kp.at(i),
                               got[k].y - kp.at(i + 1)));
        db.push_back(std::hypot(kb.at(i) - kp.at(i),
                                kb.at(i + 1) - kp.at(i + 1)));
      }
      std::sort(d.begin(), d.end());
      std::sort(db.begin(), db.end());
      const std::size_t mid = d.size() / 2;
      std::printf("[sapiens_pose] keypoints: median %.3f px, max %.3f "
                  "(ref bf16 %.3f / %.3f)\n",
                  d[mid], d.back(), db[mid], db.back());
      EXPECT_TRUE(d[mid] <= 1.25 * db[mid] + 0.05);
    }
    std::printf("[sapiens_pose] held %.1f MB, scratch %.1f MB (booked "
                "%.1f), %.1f GFLOP, matrix cores %d\n",
                m->held_bytes() / 1048576.0, m->scratch_held() / 1048576.0,
                MetalSapiensPose::scratch_bytes(cfg, 1) / 1048576.0,
                m->flops_counted() / 1e9, (int)m->uses_matrix_cores());
  }
  EXPECT_TRUE(ran > 0 || env_("VPIPE_SAPIENS_POSE_TEST_MODEL_PATH") ==
                             nullptr);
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
  const std::size_t top =
      std::max(peak.load(), mc->memory_budget().allocated);
  return top > base ? top - base : 0;
}

}  // namespace

// MEMORY: a load holds what weight_bytes() books off the checkpoint's
// index, and a forward's device growth stays within scratch_bytes() --
// one person and a batch of two, from a fresh working set.
TEST(sapiens_pose, a_run_holds_what_it_books)
{
  const fs::path nc = net_case_();
  if (nc.empty()) { return; }
  const std::string file = checkpoint_(read_json_(nc / "meta.json"));
  if (file.empty() || !fs::exists(file)) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MetalSapiensPose::Config cfg;
  std::string err;
  ASSERT_TRUE(MetalSapiensPose::config_from_file(file, &cfg, &err));
  cfg.batch = 2;
  const std::uint64_t booked = MetalSapiensPose::weight_bytes(file, -1,
                                                              &err);
  const std::uint64_t brief =
      MetalSapiensPose::load_transient_bytes(file, -1, &err);
  std::vector<std::uint8_t> crop((std::size_t)3 * 1024 * 768);
  for (std::size_t i = 0; i < crop.size(); ++i) {
    crop[i] = (std::uint8_t)((i * 31) & 255);
  }
  {
    // A throwaway load and forward first: the kernel libraries and the
    // pipelines are the process's, not the model's.
    auto t = MetalSapiensPose::load(genai::WeightSet::open(file, nullptr),
                                    mc, cfg, &err);
    ASSERT_TRUE(t != nullptr);
    std::vector<float> h;
    if (t) { t->heatmaps({crop.data(), crop.data()}, &h, &err); }
  }
  std::unique_ptr<MetalSapiensPose> m;
  const std::size_t base = mc->memory_budget_settled().allocated;
  const std::size_t grew = device_peak_of_(mc, [&] {
    m = MetalSapiensPose::load(genai::WeightSet::open(file, nullptr), mc,
                               cfg, &err);
  });
  const std::size_t now = mc->memory_budget_settled().allocated;
  const std::size_t kept = now > base ? now - base : 0;
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  std::printf("[sapiens_pose] held %.3f MB, booked %.3f, device kept %.3f,"
              " grew at most %.3f (a tensor's read %.3f)\n",
              m->held_bytes() / 1048576.0, booked / 1048576.0,
              kept / 1048576.0, grew / 1048576.0, brief / 1048576.0);
  EXPECT_TRUE(m->held_bytes() == booked);
  EXPECT_TRUE(kept <= booked);
  EXPECT_TRUE(grew <= booked + brief);
  for (int persons : {1, 2}) {
    std::vector<const std::uint8_t*> in((std::size_t)persons, crop.data());
    std::vector<float> h;
    bool ok = true;
    auto run = [&] {
      h.clear();
      ok = m->heatmaps(in, &h, &err);
    };
    run();
    m->release_scratch();
    const std::uint64_t want = MetalSapiensPose::scratch_bytes(cfg, persons);
    const std::size_t g = device_peak_of_(mc, run);
    ASSERT_TRUE(ok);
    std::printf("[sapiens_pose]   %d person(s): grew %.2f MB, held %.2f, "
                "booked %.2f\n",
                persons, g / 1048576.0, m->scratch_held() / 1048576.0,
                want / 1048576.0);
    EXPECT_TRUE(g <= want);
    EXPECT_TRUE(m->scratch_held() <= want);
  }
}


// THE STAGE: the golden's picture through a pipeline, each record the
// family's runner's own estimate of the same persons BIT FOR BIT -- the
// whole picture with no boxes wired, the persons of a detection record
// (scaled from its frame size, others' classes and low scores left out,
// the track id carried) when wired -- the overlay at the picture's size
// with its sideband, the arena booked at the picture's size while it runs
// and nothing after, one load.
TEST(sapiens_pose, the_stage_runs_as_the_family)
{
  const fs::path dir = net_case_();
  if (dir.empty()) { return; }
  const FlexData meta = read_json_(dir / "meta.json");
  const std::string file = checkpoint_(meta);
  if (file.empty() || !fs::exists(file)) { return; }
  Npy img;
  ASSERT_TRUE(read_npy_(dir / "image.npy", &img));
  const int h = img.shape[0], w = img.shape[1];
  const std::vector<std::uint8_t> px = planar_(img);
  // A record from a detector run at half size: a person, a dog, a person
  // under the score line.
  FlexData rec = FlexData::make_object();
  {
    auto o = rec.as_object();
    o.insert("frame_width", FlexData::make_int(w / 2));
    o.insert("frame_height", FlexData::make_int(h / 2));
    FlexData dets = FlexData::make_array();
    auto a = dets.as_array();
    auto det = [&](const char* cls, double s, double x1, double y1,
                   double x2, double y2, int track) {
      FlexData d = FlexData::make_object();
      auto dd = d.as_object();
      dd.insert("class_name", FlexData::make_string(cls));
      dd.insert("score", FlexData::make_real(s));
      dd.insert("x1", FlexData::make_real(x1));
      dd.insert("y1", FlexData::make_real(y1));
      dd.insert("x2", FlexData::make_real(x2));
      dd.insert("y2", FlexData::make_real(y2));
      if (track >= 0) { dd.insert("track_id", FlexData::make_int(track)); }
      a.push_back(std::move(d));
    };
    det("dog", 0.95, 10, 10, 200, 200, -1);
    det("person", 0.9, w / 2 * 0.1, h / 2 * 0.1, w / 2 * 0.9,
        h / 2 * 0.95, 7);
    det("person", 0.1, 0, 0, 100, 100, -1);
    o.insert("detections", std::move(dets));
  }
  struct Arm {
    const char* name;
    bool boxed;
    bool triggered;
    bool padded;
    bool flip;
  };
  const Arm arms[] = {
    {"whole picture", false, false, false, true},
    {"a detection record", true, false, false, true},
    {"no flip test, a triggered model config", false, true, false, false},
    {"rows padded", false, false, true, true},
  };
  for (const Arm& a : arms) {
    FlexData mcfg = cfg_({{"flip_test", FlexData::make_bool(a.flip)}});
    // The library: the family's runner over the same persons.
    std::vector<pose::Person> want(1);
    if (a.boxed) {
      want[0].box = {(float)(w / 2 * 0.1 * 2.0), (float)(h / 2 * 0.1 * 2.0),
                     (float)(w / 2 * 0.9 * 2.0),
                     (float)(h / 2 * 0.95 * 2.0)};
      want[0].track_id = 7;
      want[0].box_score = 0.9f;
    } else {
      want[0].box = {0.0f, 0.0f, (float)w, (float)h};
    }
    {
      Session ls;
      std::string err;
      SapiensPoseModelConfigStage src(&ls, "c", std::vector<InEdge>{},
                                      mcfg);
      auto r = pose::sapiens_pose_family().load(
          &ls, file, src.resolved_config(), pose::Accel{}, &err);
      ASSERT_TRUE(r != nullptr);
      if (!r) { return; }
      ASSERT_TRUE(r->estimate(px.data(), w, h, (std::size_t)w, &want,
                              &err));
    }
    const PoseRun r = run_pose_stage_<SapiensPoseModelConfigStage>(
        px, h, w, cfg_({{"hf_dir", FlexData::make_string(file)}}),
        a.boxed ? rec : FlexData{}, mcfg, a.triggered,
        a.padded ? (w + 64) & ~63 : 0);
    ASSERT_TRUE(r.ok);
    std::size_t off = 0, shape = 0;
    for (const FlexData& g : r.records) {
      off += poses_off_(g, want);
      shape += g.as_object().at("frame_width").as_int() == w &&
                       g.as_object().at("frame_height").as_int() == h &&
                       g.as_object().at("keypoint_count").as_int() ==
                           (std::int64_t)want[0].keypoints.size()
                   ? 0
                   : 1;
    }
    for (std::size_t k = 0; k < r.overlay_shapes.size(); ++k) {
      const auto& s = r.overlay_shapes[k];
      shape += s.size() == 3 && s[0] == 3 && s[1] == h && s[2] == w &&
                       r.overlay_tags[k] == (std::int64_t)(100 + k)
                   ? 0
                   : 1;
    }
    std::printf("[sapiens_pose] stage, %s: %zu / %zu beats, %zu values off "
                "the family's, %zu shapes off; arena %.2f MB while it ran "
                "(the picture's figure %.2f), %.2f after; loads %d\n",
                a.name, r.records.size(), r.overlay_shapes.size(), off,
                shape, r.booked / 1048576.0, r.run_bytes / 1048576.0,
                r.after / 1048576.0, r.loads);
    EXPECT_TRUE(r.records.size() == 2 && r.overlay_shapes.size() == 2);
    EXPECT_TRUE(off == 0 && shape == 0);
    EXPECT_TRUE(r.booked == r.run_bytes && r.run_bytes > 0);
    EXPECT_TRUE(r.after == 0 && r.loads == 1);
  }
}

// The stage's keys and its model config's: each refused at construction
// where it is not a value they run; the source emits only what is set;
// another family's config not applied; the launch's constant kept across
// the reset that follows it.
TEST(sapiens_pose, the_stages_check_their_config)
{
  Session sess;
  auto make = [&](std::initializer_list<std::pair<const char*, FlexData>>
                      kv) {
    FlexData c = cfg_({{"hf_dir", FlexData::make_string("/no/such")}});
    for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
    PoseEstimateStage st(&sess, "pe", std::vector<InEdge>{}, std::move(c));
    return st.config_error();
  };
  auto make_mc =
      [&](std::initializer_list<std::pair<const char*, FlexData>> kv) {
        FlexData c = FlexData::make_object();
        for (const auto& [k, v] : kv) {
          c.as_object().insert_or_assign(k, v);
        }
        SapiensPoseModelConfigStage st(&sess, "c", std::vector<InEdge>{},
                                       std::move(c));
        return st.config_error();
      };
  EXPECT_TRUE(make({}).empty());
  EXPECT_TRUE(!make({{"radius", FlexData::make_int(-1)}}).empty());
  EXPECT_TRUE(!make({{"thickness", FlexData::make_int(65)}}).empty());
  EXPECT_TRUE(!make({{"max_persons", FlexData::make_int(-2)}}).empty());
  EXPECT_TRUE(!make({{"i8_gemm", FlexData::make_bool(true)},
                     {"i8_gemm_tier", FlexData::make_string("int4")}})
                   .empty());
  EXPECT_TRUE(make({{"i8_gemm", FlexData::make_bool(true)},
                    {"i8_gemm_tier", FlexData::make_string("token")},
                    {"sage_attn", FlexData::make_bool(true)},
                    {"sage_pv8", FlexData::make_bool(true)}})
                  .empty());
  EXPECT_TRUE(make_mc({}).empty());
  EXPECT_TRUE(
      make_mc({{"keypoints", FlexData::make_string("coco_wholebody")},
               {"batch", FlexData::make_int(4)},
               {"box_padding", FlexData::make_real(1.5)},
               {"flip_test", FlexData::make_bool(false)}})
          .empty());
  EXPECT_TRUE(!make_mc({{"keypoints", FlexData::make_string("mpii")}})
                   .empty());
  EXPECT_TRUE(!make_mc({{"batch", FlexData::make_int(0)}}).empty());
  EXPECT_TRUE(!make_mc({{"batch", FlexData::make_int(17)}}).empty());
  EXPECT_TRUE(!make_mc({{"box_padding", FlexData::make_real(0.5)}})
                   .empty());
  EXPECT_TRUE(!make_mc({{"flip_test", FlexData::make_string("yes")}})
                   .empty());
  {
    SapiensPoseModelConfigStage st(&sess, "c", std::vector<InEdge>{},
                                   cfg_({{"batch", FlexData::make_int(2)}}));
    const FlexData b = st.resolved_config();
    EXPECT_TRUE(model_config::family_of(b) == "sapiens-pose" &&
                b.as_object().contains("batch") &&
                !b.as_object().contains("flip_test") &&
                !b.as_object().contains("keypoints"));
  }
  // The model config held: another family's not applied (needs a
  // checkpoint the family recognizes to tell).
  const fs::path nc = net_case_();
  if (nc.empty()) { return; }
  const std::string file = checkpoint_(read_json_(nc / "meta.json"));
  if (file.empty() || !fs::exists(file)) { return; }
  PoseEstimateStage st(&sess, "pe", std::vector<InEdge>{},
                       cfg_({{"hf_dir", FlexData::make_string(file)}}));
  FlexData other = model_config::make_config("dwpose");
  other.as_object().insert_or_assign("batch", FlexData::make_int(3));
  st.apply_constant(2, other);
  st.reset_run_state();
  // Not applied: the stage plans as the release's (one person a forward).
  const std::uint64_t plain = st.run_bytes(1080, 1920);
  SapiensPoseModelConfigStage src(&sess, "c", std::vector<InEdge>{},
                                  cfg_({{"batch", FlexData::make_int(4)}}));
  st.apply_constant(2, src.resolved_config());
  st.reset_run_state();
  const std::uint64_t four = st.run_bytes(1080, 1920);
  EXPECT_TRUE(model_config::family_of(st.model_config()) == "sapiens-pose");
  // A run without it: the release's defaults again.
  st.reset_run_state();
  const std::uint64_t again = st.run_bytes(1080, 1920);
  std::printf("[sapiens_pose] the plan at 1920x1080: batch 1 %.1f MB, "
              "batch 4 %.1f, after the reset %.1f\n", plain / 1048576.0,
              four / 1048576.0, again / 1048576.0);
  EXPECT_TRUE(four > plain && again == plain);
  EXPECT_TRUE(st.model_config().is_null());
}

// DETECTION: the checkpoint file, a folder holding it, and a folder
// holding another model's .pth (not taken).
TEST(sapiens_pose, a_checkpoint_is_detected)
{
  const fs::path nc = net_case_();
  if (nc.empty()) { return; }
  const std::string file = checkpoint_(read_json_(nc / "meta.json"));
  if (file.empty() || !fs::exists(file)) { return; }
  std::error_code ec;
  const fs::path root =
      fs::temp_directory_path() / fmt("sapiens-detect-{}", ::getpid())();
  fs::remove_all(root, ec);
  fs::create_directories(root / "a");
  fs::create_directories(root / "b");
  fs::create_symlink(file, root / "a" / fs::path(file).filename(), ec);
  {
    std::ofstream o(root / "b" / "other.pth", std::ios::binary);
    o << "not a torch zip";
  }
  const DetectedModel f = detect_model_dir(file);
  const DetectedModel a = detect_model_dir((root / "a").string());
  const DetectedModel b = detect_model_dir((root / "b").string());
  fs::remove_all(root, ec);
  std::printf("[sapiens_pose] detected '%s' by %s (%s %s), folder '%s', "
              "other '%s'\n", f.model_type.c_str(), f.detected_by.c_str(),
              f.family.c_str(), f.version.c_str(), a.model_type.c_str(),
              b.model_type.c_str());
  EXPECT_TRUE(f.model_type == "sapiens-pose" &&
              f.detected_by == "sapiens-pose-tensors" &&
              f.family == "Sapiens" && f.version == "pose");
  EXPECT_TRUE(f.outputs == (std::vector<std::string>{"pose"}));
  EXPECT_TRUE(a.model_type == "sapiens-pose");
  EXPECT_TRUE(b.model_type != "sapiens-pose");
}

// THE ACCELERATED TIERS (matrix cores only): each int8 tier and
// SageAttention against the reference's fp32 heatmaps (flip-averaged) and
// keypoints, a gross bar each -- the tiers' own distance, not a port's --
// with the load held at weight_bytes(tier) to the byte and a forward's
// device growth within scratch_bytes(). VPIPE_SAPIENS_POSE_ACCEL_ARMS
// picks arms by name.
TEST(sapiens_pose, the_accelerated_tiers_hold_their_bars)
{
  const fs::path dir = net_case_();
  if (dir.empty()) { return; }
  const FlexData meta = read_json_(dir / "meta.json");
  const std::string file = checkpoint_(meta);
  if (file.empty() || !fs::exists(file)) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  // Without matrix cores the tiers decline: the f16 arm alone runs.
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
  const char* only = env_("VPIPE_SAPIENS_POSE_ACCEL_ARMS");
  Npy crop, f32, b16;
  ASSERT_TRUE(read_npy_(dir / "crop.npy", &crop));
  ASSERT_TRUE(read_npy_(dir / "heat_avg.npy", &f32) &&
              read_npy_(dir / "heat_avg_bf16.npy", &b16));
  const auto pl = planar_(crop);
  const double bar = rel_l2_(b16, f32);
  Npy kp;
  const bool have_kp = read_npy_(dir / "kpts.npy", &kp);
  for (const Arm& a : arms) {
    if (!mx && a.tier >= 0) { continue; }
    if (!mx && a.sage) { continue; }
    if (only != nullptr &&
        (std::string(",") + only + ",").find(std::string(",") + a.name +
                                             ",") == std::string::npos) {
      continue;
    }
    MetalSapiensPose::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalSapiensPose::config_from_file(file, &cfg, &err));
    cfg.i8_tier = genai::relayvsr::effective_i8_tier(a.tier, mx);
    cfg.sage_attn = a.sage;
    cfg.sage_pv8 = a.pv8;
    const std::uint64_t booked =
        MetalSapiensPose::weight_bytes(file, cfg.i8_tier, &err);
    std::unique_ptr<MetalSapiensPose> m;
    {
      // Warm the pipelines first: the process's, not the model's.
      auto t = MetalSapiensPose::load(
          genai::WeightSet::open(file, nullptr), mc, cfg, &err);
      ASSERT_TRUE(t != nullptr);
      std::vector<float> h;
      if (t) { t->heatmaps({pl.data()}, &h, &err); }
    }
    m = MetalSapiensPose::load(genai::WeightSet::open(file, nullptr), mc,
                               cfg, &err);
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    std::vector<float> avg;
    bool ok = m->heatmaps({pl.data()}, &avg, &err);
    ASSERT_TRUE(ok && avg.size() == f32.n);
    if (!ok || avg.size() != f32.n) { continue; }
    // A warm forward timed (crop and its flip).
    double ms = 1e30;
    for (int i = 0; i < 2; ++i) {
      std::vector<float> t;
      const auto t0 = std::chrono::steady_clock::now();
      m->heatmaps({pl.data()}, &t, &err);
      ms = std::min(ms, std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count());
    }
    m->release_scratch();
    std::vector<float> again;
    const std::size_t grew = device_peak_of_(mc, [&] {
      m->heatmaps({pl.data()}, &again, &err);
    });
    const std::uint64_t want = MetalSapiensPose::scratch_bytes(cfg, 1);
    const double d = rel_l2_(avg.data(), f32);
    double med = 0.0;
    if (have_kp) {
      const pose::Crop c = pose::udp_crop(box_(meta), 768, 1024);
      const auto got = pose::decode_udp(avg.data(), cfg.keypoints,
                                        MetalSapiensPose::kHeatH,
                                        MetalSapiensPose::kHeatW, c);
      std::vector<double> dd;
      for (int k = 0; k < cfg.keypoints; ++k) {
        dd.push_back(std::hypot(got[k].x - kp.at((std::size_t)k * 3),
                                got[k].y - kp.at((std::size_t)k * 3 + 1)));
      }
      std::sort(dd.begin(), dd.end());
      med = dd[dd.size() / 2];
    }
    std::printf("[sapiens_pose] %-15s heat_avg x %.2f the ref bf16, "
                "keypoints median %.3f px; held %.1f MB (booked %.1f), "
                "grew %.1f MB (booked %.1f); %.0f ms\n",
                a.name, bar > 0 ? d / bar : 0.0, med,
                m->held_bytes() / 1048576.0, booked / 1048576.0,
                grew / 1048576.0, want / 1048576.0, ms);
    EXPECT_TRUE(d <= a.bar * bar);
    EXPECT_TRUE(m->held_bytes() == booked);
    EXPECT_TRUE(grew <= want);
  }
}
