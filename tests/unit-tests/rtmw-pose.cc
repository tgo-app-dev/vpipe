// RTMW (open-mmlab/mmpose's whole-body RTMPose; generative-models/rtmw/)
// on the GPU against tools/dump_rtmw_golden.py, which restates mmpose's
// crop, CSPNeXt + CSPNeXtPAFPN + RTMWHead and the SimCC decode (the
// repository read as data, never run), fp32 the truth and every weight
// and activation in bf16 the bar.
//
// VPIPE_RTMW_GOLDEN names the goldens' dir (warps.json and one dir a
// case: x384-full, x384-edge, m256-small, l256-full);
// VPIPE_RTMW_TEST_MODEL_PATH the dir holding rtmw-{m,l,x}-* (akore's
// safetensors repacks).

#include "minitest.h"
#include "pose-stage-harness.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/pose/pose-skeleton.h"
#include "generative-models/rtmw/metal-rtmw.h"
#include "generative-models/weight-set.h"
#include "stages/model-config-source.h"
#include "stages/model-detect.h"
#include "stages/vision/pose-estimate-stage.h"
#include "stages/vision/rtmw-pose-model-config-stage.h"
#include "stages/vision/pose-family.h"
#include "stages/vision/pose-topdown.h"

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

#include <unistd.h>

using namespace vpipe;
using namespace vpipe::pose_test;
using genai::MetalRtmw;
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


fs::path
golden_()
{
  const char* g = env_("VPIPE_RTMW_GOLDEN");
  return g != nullptr ? fs::path(g) : fs::path();
}

// A case's checkpoint folder: its meta's, else by its name's size and
// input (x384 -> rtmw-x-384x288), under VPIPE_RTMW_TEST_MODEL_PATH.
std::string
model_dir_(const fs::path& c)
{
  const char* m = env_("VPIPE_RTMW_TEST_MODEL_PATH");
  if (m == nullptr) { return {}; }
  const std::string n = c.filename().string();
  const std::string sz = n.substr(0, 1);
  const std::string in = n.substr(1, 3) == "384" ? "384x288" : "256x192";
  return (fs::path(m) / fmt("rtmw-{}-{}", sz, in)()).string();
}

std::vector<fs::path>
cases_()
{
  std::vector<fs::path> out;
  const fs::path root = golden_();
  if (root.empty()) { return out; }
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(root, ec)) {
    if (fs::exists(e.path() / "pred_x.npy")) { out.push_back(e.path()); }
  }
  std::sort(out.begin(), out.end());
  return out;
}

pose::Box
box_(const FlexData& meta)
{
  const FlexData bd = meta.as_object().at("box");
  const auto b = bd.as_array();
  return pose::Box{(float)b[0].as_real(), (float)b[1].as_real(),
                   (float)b[2].as_real(), (float)b[3].as_real()};
}

double
rel_l2_(const std::vector<float>& a, const Npy& b)
{
  double n = 0, d = 0;
  for (std::size_t i = 0; i < b.n && i < a.size(); ++i) {
    const double r = b.at(i);
    n += (a[i] - r) * (a[i] - r);
    d += r * r;
  }
  return std::sqrt(n / std::max(d, 1e-30));
}

double
rel_l2_(const Npy& a, const Npy& b)
{
  double n = 0, d = 0;
  for (std::size_t i = 0; i < b.n; ++i) {
    const double r = b.at(i);
    n += (a.at(i) - r) * (a.at(i) - r);
    d += r * r;
  }
  return std::sqrt(n / std::max(d, 1e-30));
}

// The picture planar [3, h, w] from image.npy [h, w, 3].
std::vector<std::uint8_t>
planar_rgb_(const Npy& img)
{
  const int h = img.shape[0], w = img.shape[1];
  std::vector<std::uint8_t> p((std::size_t)3 * h * w);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < 3; ++c) {
        p[((std::size_t)c * h + y) * w + x] =
            img.raw[((std::size_t)y * w + x) * 3 + c];
      }
    }
  }
  return p;
}

MetalRtmw::Person
person_(const pose::Box& box, const MetalRtmw::Config& c)
{
  const pose::Crop cr = pose::topdown_crop(box, c.in_w, c.in_h);
  MetalRtmw::Person p;
  pose::inverse_warp(cr, p.minv);
  p.center[0] = cr.center[0];
  p.center[1] = cr.center[1];
  p.scale[0] = cr.scale[0];
  p.scale[1] = cr.scale[1];
  return p;
}

std::unique_ptr<MetalRtmw>
load_(MetalCompute* mc, const std::string& dir, MetalRtmw::Config* cfg,
      std::string* err)
{
  if (!MetalRtmw::config_from_dir(dir, cfg, err)) { return nullptr; }
  const auto* sk = genai::pose::skeleton_for(cfg->keypoints);
  if (sk == nullptr) { return nullptr; }
  return MetalRtmw::load(genai::WeightSet::open(dir, nullptr), mc, *cfg,
                         genai::pose::flip_index(*sk), err);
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

// THE CROP MATRIX: mmpose's centre / scale and cv2.getAffineTransform,
// to the bit, over 400 boxes of either input.
TEST(rtmw_pose, the_crop_is_opencvs)
{
  const fs::path g = golden_();
  if (g.empty() || !fs::exists(g / "warps.json")) {
    std::printf("[rtmw_pose] SKIP: VPIPE_RTMW_GOLDEN unset\n");
    return;
  }
  const FlexData all = read_json_(g / "warps.json");
  ASSERT_TRUE(all.is_array());
  int n = 0, bad = 0;
  for (const auto& e : all.as_array()) {
    const auto o = e.as_object();
    const FlexData bd = o.at("box"), in = o.at("input"), wh = o.at("warp_hex");
    const FlexData ce = o.at("center"), sc = o.at("scale");
    const auto b = bd.as_array();
    const pose::Box box{(float)b[0].as_real(), (float)b[1].as_real(),
                        (float)b[2].as_real(), (float)b[3].as_real()};
    const pose::Crop cr = pose::topdown_crop(
        box, (int)in.as_array()[0].as_real(), (int)in.as_array()[1].as_real());
    bool ok = cr.has_warp_d;
    for (int i = 0; i < 6; ++i) {
      const std::string hx(wh.as_array()[(std::size_t)i].as_string(""));
      ok = ok && cr.warp_d[i] == std::strtod(hx.c_str(), nullptr);
    }
    for (int i = 0; i < 2; ++i) {
      ok = ok && cr.center[i] == (float)ce.as_array()[(std::size_t)i].as_real()
           && cr.scale[i] == (float)sc.as_array()[(std::size_t)i].as_real();
    }
    bad += ok ? 0 : 1;
    ++n;
  }
  std::printf("[rtmw_pose] %d boxes, %d off cv2's matrix\n", n, bad);
  EXPECT_TRUE(n >= 100);
  EXPECT_TRUE(bad == 0);
}

// THE NETWORK: each case's crop on the GPU byte for byte cv2's, every
// stage's tensor and the SimCC vectors within the reference's own bf16
// distance from fp32, the keypoints by median.
TEST(rtmw_pose, the_network_matches_reference)
{
  const auto cs = cases_();
  if (cs.empty() || env_("VPIPE_RTMW_TEST_MODEL_PATH") == nullptr) {
    std::printf("[rtmw_pose] SKIP: VPIPE_RTMW_GOLDEN or "
                "VPIPE_RTMW_TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  int ran = 0;
  for (const auto& dir : cs) {
    const std::string md = model_dir_(dir);
    if (!fs::exists(fs::path(md) / "model.safetensors")) {
      std::printf("[rtmw_pose] %s: no checkpoint at %s, skipped\n",
                  dir.filename().c_str(), md.c_str());
      continue;
    }
    const FlexData meta = read_json_(dir / "meta.json");
    MetalRtmw::Config cfg;
    std::string err;
    cfg.flip_test = true;
    auto m = load_(mc, md, &cfg, &err);
    if (!m) { std::printf("[rtmw_pose] load: %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    if (meta.as_object().contains("flip")) {
      const FlexData fl = meta.as_object().at("flip");
      const auto want = genai::pose::flip_index(
          *genai::pose::skeleton_for(cfg.keypoints));
      bool same = (int)fl.as_array().size() == (int)want.size();
      for (std::size_t i = 0; same && i < want.size(); ++i) {
        same = (int)fl.as_array()[i].as_real() == want[i];
      }
      EXPECT_TRUE(same);
    }
    Npy img, crop;
    ASSERT_TRUE(read_npy_(dir / "image.npy", &img));
    ASSERT_TRUE(read_npy_(dir / "crop.npy", &crop));
    const auto pl = planar_rgb_(img);
    const int h = img.shape[0], w = img.shape[1];
    MetalRtmw::Probe probe;
    std::vector<float> kp;
    ASSERT_TRUE(m->estimate(pl.data(), w, h, (std::size_t)w,
                            {person_(box_(meta), cfg)}, &kp, &err, &probe));
    // The crop, planar against cv2's HWC.
    int off = 0;
    for (int y = 0; y < cfg.in_h; ++y) {
      for (int x = 0; x < cfg.in_w; ++x) {
        for (int c = 0; c < 3; ++c) {
          off += probe.crop[((std::size_t)c * cfg.in_h + y) * cfg.in_w + x] !=
                 crop.raw[((std::size_t)y * cfg.in_w + x) * 3 + c];
        }
      }
    }
    std::printf("[rtmw_pose] %s (%s): crop %d bytes off cv2's; "
                "convolutions and GEMMs %s\n", dir.filename().c_str(),
                cfg.size_name(), off,
                m->matrix_cores() ? "on the matrix cores" : "on the ALU");
    EXPECT_TRUE(off == 0);
    for (const char* t :
         {"stem", "stage1", "stage2", "stage3", "stage4", "neck_b",
          "neck_t", "feats", "gau", "pred_x", "pred_y", "flip_x", "flip_y",
          "avg_x", "avg_y"}) {
      Npy ref, b16;
      ASSERT_TRUE(read_npy_(dir / fmt("{}.npy", t)(), &ref));
      ASSERT_TRUE(read_npy_(dir / fmt("{}_bf16.npy", t)(), &b16));
      const auto& v = probe.t[t];
      ASSERT_TRUE(v.size() == ref.n);
      const double ours = rel_l2_(v, ref), bar = rel_l2_(b16, ref);
      std::printf("[rtmw_pose]   %-7s %.5f (bf16 %.5f, %.2fx)\n", t, ours,
                  bar, ours / bar);
      EXPECT_TRUE(ours <= bar);
    }
    Npy kr, kb;
    ASSERT_TRUE(read_npy_(dir / "kpts.npy", &kr));
    ASSERT_TRUE(read_npy_(dir / "kpts_bf16.npy", &kb));
    const int K = cfg.keypoints;
    std::vector<double> eo, eb, es;
    for (int k = 0; k < K; ++k) {
      eo.push_back(std::hypot(kp[k * 3] - kr.at(k * 3),
                              kp[k * 3 + 1] - kr.at(k * 3 + 1)));
      eb.push_back(std::hypot(kb.at(k * 3) - kr.at(k * 3),
                              kb.at(k * 3 + 1) - kr.at(k * 3 + 1)));
      es.push_back(std::fabs(kp[k * 3 + 2] - kr.at(k * 3 + 2)));
    }
    auto med = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    const int exact = (int)std::count(eo.begin(), eo.end(), 0.0);
    std::printf("[rtmw_pose]   keypoints: median %.3f px (bf16 %.3f), %d of "
                "%d exact, score median off %.2e\n", med(eo), med(eb), exact,
                K, med(es));
    EXPECT_TRUE(med(eo) <= std::max(med(eb), 0.5));
    ++ran;
  }
  EXPECT_TRUE(ran > 0);
}

// MEMORY: a load holds what weight_bytes() books, a forward's device
// growth stays within scratch_bytes() -- one person and a batch of three.
TEST(rtmw_pose, a_run_holds_what_it_books)
{
  const auto cs = cases_();
  if (cs.empty()) { return; }
  const fs::path c = cs.front();
  const std::string md = model_dir_(c);
  if (!fs::exists(fs::path(md) / "model.safetensors")) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  Npy img;
  ASSERT_TRUE(read_npy_(c / "image.npy", &img));
  const auto pl = planar_rgb_(img);
  const int h = img.shape[0], w = img.shape[1];
  const FlexData meta = read_json_(c / "meta.json");
  MetalRtmw::Config cfg;
  std::string err;
  cfg.batch = 3;
  {
    auto t = load_(mc, md, &cfg, &err);
    ASSERT_TRUE(t != nullptr);
    std::vector<float> kp;
    if (t) {
      t->estimate(pl.data(), w, h, (std::size_t)w,
                  {person_(box_(meta), cfg)}, &kp, &err);
    }
  }
  const std::uint64_t booked = MetalRtmw::weight_bytes(md, &err);
  std::unique_ptr<MetalRtmw> m;
  const std::size_t base = mc->memory_budget_settled().allocated;
  const std::size_t grew = device_peak_of_(mc, [&] {
    m = load_(mc, md, &cfg, &err);
  });
  const std::size_t now = mc->memory_budget_settled().allocated;
  const std::size_t kept = now > base ? now - base : 0;
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  std::printf("[rtmw_pose] held %.3f MB, booked %.3f, device kept %.3f, "
              "grew at most %.3f\n", m->held_bytes() / 1048576.0,
              booked / 1048576.0, kept / 1048576.0, grew / 1048576.0);
  EXPECT_TRUE(m->held_bytes() == booked);
  EXPECT_TRUE(kept <= booked);
  for (int persons : {1, 3}) {
    std::vector<MetalRtmw::Person> ps((std::size_t)persons,
                                      person_(box_(meta), cfg));
    std::vector<float> kp;
    bool ok = true;
    auto run = [&] {
      kp.clear();
      ok = m->estimate(pl.data(), w, h, (std::size_t)w, ps, &kp, &err);
    };
    m->release_scratch();
    const std::size_t g = device_peak_of_(mc, run);
    const std::uint64_t want =
        MetalRtmw::scratch_bytes(cfg, std::min(persons, cfg.batch), w, h);
    ASSERT_TRUE(ok);
    std::printf("[rtmw_pose]   %d person(s): grew %.2f MB, booked %.2f\n",
                persons, g / 1048576.0, want / 1048576.0);
    EXPECT_TRUE(g <= want);
  }
}

// THE METER: a forward's FLOPs, counted at encode, are what the meter
// is credited at retire; a forward of three persons counts three of one
// (a forward is linear in its persons: the crop, the flip and the head are
// per person); and on a GPU with matrix cores the convolutions and head
// GEMMs take them (engaged: dispatches counted) and count what the ALU
// route counts -- VPIPE_RTMW_NO_NAX=1 for the second load -- with the
// keypoints within a tenth of a pixel of it.
TEST(rtmw_pose, a_forward_credits_what_it_counts)
{
  namespace pf = vpipe::perf_flops;
  const auto cs = cases_();
  if (cs.empty()) { return; }
  const fs::path c = cs.front();
  const std::string md = model_dir_(c);
  if (!fs::exists(fs::path(md) / "model.safetensors")) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  Npy img;
  ASSERT_TRUE(read_npy_(c / "image.npy", &img));
  const auto pl = planar_rgb_(img);
  const int h = img.shape[0], w = img.shape[1];
  const FlexData meta = read_json_(c / "meta.json");
  MetalRtmw::Config cfg;
  std::string err;
  cfg.batch = 4;
  auto m = load_(mc, md, &cfg, &err);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const bool nax = mc->supports_matrix_cores();
  EXPECT_TRUE(m->matrix_cores() == nax);
  // One forward of `n` persons: what it counted and what was credited.
  auto run = [&](MetalRtmw* r, int n, std::vector<float>* kp,
                 std::uint64_t* counted, std::uint64_t* credited) {
    const std::vector<MetalRtmw::Person> ps((std::size_t)n,
                                            person_(box_(meta), cfg));
    const pf::Totals g0 = pf::totals(pf::kGpu);
    const std::uint64_t c0 = r->flops_counted();
    kp->clear();
    const bool ok = r->estimate(pl.data(), w, h, (std::size_t)w, ps, kp,
                                &err);
    *counted = r->flops_counted() - c0;
    // The last buffer's handler may run after the wait that saw it.
    for (int i = 0; i < 400 &&
                    pf::totals(pf::kGpu).flops - g0.flops < *counted; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    *credited = pf::totals(pf::kGpu).flops - g0.flops;
    return ok;
  };
  std::vector<float> k1, k3;
  std::uint64_t c1 = 0, r1 = 0, c3 = 0, r3 = 0;
  ASSERT_TRUE(run(m.get(), 1, &k1, &c1, &r1));
  const std::uint64_t d0 = m->nax_dispatches();
  ASSERT_TRUE(run(m.get(), 3, &k3, &c3, &r3));
  const std::uint64_t engaged = m->nax_dispatches() - d0;
  std::printf("[rtmw_pose] %s: one person counted %.6f GFLOP, credited "
              "%.6f; three %.6f / %.6f; %llu matrix-core dispatches a "
              "forward\n", cfg.size_name(), c1 / 1e9, r1 / 1e9, c3 / 1e9,
              r3 / 1e9, (unsigned long long)engaged);
  EXPECT_TRUE(c1 > 0);
  EXPECT_TRUE(r1 == c1);
  EXPECT_TRUE(r3 == c3);
  EXPECT_TRUE(c3 == 3 * c1);
  EXPECT_TRUE(nax ? engaged > 0 : engaged == 0);
  if (!nax) { return; }
  // The ALU route on the same GPU: the same count, the same keypoints to
  // a tenth of a pixel.
  setenv("VPIPE_RTMW_NO_NAX", "1", 1);
  MetalRtmw::Config ca = cfg;
  auto a = load_(mc, md, &ca, &err);
  unsetenv("VPIPE_RTMW_NO_NAX");
  ASSERT_TRUE(a != nullptr);
  if (!a) { return; }
  EXPECT_TRUE(!a->matrix_cores());
  std::vector<float> ka;
  std::uint64_t ca1 = 0, ra1 = 0;
  ASSERT_TRUE(run(a.get(), 1, &ka, &ca1, &ra1));
  double worst = 0.0;
  for (int k = 0; k < cfg.keypoints; ++k) {
    const double d = std::hypot(ka[k * 3] - k1[k * 3],
                                ka[k * 3 + 1] - k1[k * 3 + 1]);
    worst = std::max(worst, d);
  }
  std::printf("[rtmw_pose]   ALU route counted %.6f GFLOP, credited "
              "%.6f; keypoints at most %.4f px from the matrix cores'\n",
              ca1 / 1e9, ra1 / 1e9, worst);
  EXPECT_TRUE(ca1 == c1);
  EXPECT_TRUE(ra1 == ca1);
  EXPECT_TRUE(worst <= 0.1);
}

// THE STAGE: the golden's picture through pose-estimate with an
// rtmw-pose-model-config source, each record the family's runner's own
// estimate of the same persons BIT FOR BIT -- the whole picture, a
// detection record's persons (a batch of three, two forwards), no flip
// test from a triggered source, rows padded -- the arena booked at the
// picture's figure while it runs and nothing after, one load.
TEST(rtmw_pose, the_stage_runs_as_the_family)
{
  const auto cs = cases_();
  if (cs.empty()) { return; }
  const fs::path dir = cs.back();
  const std::string md = model_dir_(dir);
  if (!fs::exists(fs::path(md) / "model.safetensors")) { return; }
  Npy img;
  ASSERT_TRUE(read_npy_(dir / "image.npy", &img));
  const int h = img.shape[0], w = img.shape[1];
  const std::vector<std::uint8_t> px = planar_rgb_(img);
  // A record at half size: four persons (one under the score line), a
  // dog.
  FlexData rec = FlexData::make_object();
  std::vector<pose::Person> boxed;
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
      if (std::string(cls) == "person" && s >= 0.3) {
        pose::Person p;
        p.box = {(float)(x1 * 2.0), (float)(y1 * 2.0), (float)(x2 * 2.0),
                 (float)(y2 * 2.0)};
        p.box_score = (float)s;
        p.track_id = track;
        boxed.push_back(p);
      }
    };
    // Highest score first: the stage keeps the record's persons in score
    // order.
    det("person", 0.95, w / 2 * 0.1, h / 2 * 0.1, w / 2 * 0.9,
        h / 2 * 0.95, 7);
    det("dog", 0.9, 10, 10, 200, 200, -1);
    det("person", 0.8, 20, 300, 300, 700, 3);
    det("person", 0.7, w / 2 * 0.5, h / 2 * 0.2, w / 2 * 0.98,
        h / 2 * 0.6, -1);
    det("person", 0.6, 0, 0, w / 2 * 0.3, h / 2 * 0.4, 11);
    det("person", 0.1, 0, 0, 100, 100, -1);
    o.insert("detections", std::move(dets));
  }
  struct Arm {
    const char* name;
    bool boxed, triggered, padded, flip;
  };
  const Arm arms[] = {
    {"whole picture", false, false, false, true},
    {"a detection record, batch 3", true, false, false, true},
    {"no flip test, a triggered model config", false, true, false, false},
    {"rows padded", false, false, true, true},
  };
  for (const Arm& a : arms) {
    FlexData mcfg = cfg_({{"flip_test", FlexData::make_bool(a.flip)},
                          {"batch", FlexData::make_int(3)}});
    std::vector<pose::Person> want(1);
    if (a.boxed) {
      want = boxed;
    } else {
      want[0].box = {0.0f, 0.0f, (float)w, (float)h};
    }
    {
      Session ls;
      std::string err;
      RtmwPoseModelConfigStage src(&ls, "c", std::vector<InEdge>{}, mcfg);
      auto r = pose::rtmw_pose_family().load(&ls, md, src.resolved_config(),
                                             pose::Accel{}, &err);
      ASSERT_TRUE(r != nullptr);
      if (!r) { return; }
      ASSERT_TRUE(r->estimate(px.data(), w, h, (std::size_t)w, &want,
                              &err));
    }
    const PoseRun r = run_pose_stage_<RtmwPoseModelConfigStage>(
        px, h, w, cfg_({{"hf_dir", FlexData::make_string(md)}}),
        a.boxed ? rec : FlexData{}, mcfg, a.triggered,
        a.padded ? (w + 64) & ~63 : 0);
    ASSERT_TRUE(r.ok);
    std::size_t off = 0, shape = 0;
    for (const FlexData& g : r.records) {
      off += poses_off_(g, want);
      shape += g.as_object().at("keypoint_count").as_int() == 133 ? 0 : 1;
    }
    for (std::size_t k = 0; k < r.overlay_shapes.size(); ++k) {
      const auto& sh = r.overlay_shapes[k];
      shape += sh.size() == 3 && sh[1] == h && sh[2] == w ? 0 : 1;
    }
    std::printf("[rtmw_pose] stage, %s: %zu persons, %zu / %zu beats, %zu "
                "values off the family's, %zu shapes off; arena %.2f MB "
                "while it ran (the picture's figure %.2f), %.2f after; "
                "loads %d\n", a.name, want.size(), r.records.size(),
                r.overlay_shapes.size(), off, shape, r.booked / 1048576.0,
                r.run_bytes / 1048576.0, r.after / 1048576.0, r.loads);
    EXPECT_TRUE(r.records.size() == 2 && r.overlay_shapes.size() == 2);
    EXPECT_TRUE(off == 0 && shape == 0);
    EXPECT_TRUE(r.booked == r.run_bytes && r.run_bytes > 0);
    EXPECT_TRUE(r.after == 0 && r.loads == 1);
  }
}

// The model config's keys refused where they are not values RTMW runs;
// the source emits only what is set; pose-estimate plans a batch from it.
TEST(rtmw_pose, the_stages_check_their_config)
{
  Session sess;
  auto make_mc =
      [&](std::initializer_list<std::pair<const char*, FlexData>> kv) {
        FlexData c = FlexData::make_object();
        for (const auto& [k, v] : kv) {
          c.as_object().insert_or_assign(k, v);
        }
        RtmwPoseModelConfigStage st(&sess, "c", std::vector<InEdge>{},
                                    std::move(c));
        return st.config_error();
      };
  EXPECT_TRUE(make_mc({}).empty());
  EXPECT_TRUE(make_mc({{"batch", FlexData::make_int(8)},
                       {"box_padding", FlexData::make_real(1.5)},
                       {"flip_test", FlexData::make_bool(false)}})
                  .empty());
  EXPECT_TRUE(!make_mc({{"batch", FlexData::make_int(0)}}).empty());
  EXPECT_TRUE(!make_mc({{"batch", FlexData::make_int(17)}}).empty());
  EXPECT_TRUE(!make_mc({{"box_padding", FlexData::make_real(4.0)}})
                   .empty());
  EXPECT_TRUE(!make_mc({{"flip_test", FlexData::make_int(1)}}).empty());
  {
    RtmwPoseModelConfigStage st(&sess, "c", std::vector<InEdge>{},
                                cfg_({{"batch", FlexData::make_int(2)}}));
    const FlexData b = st.resolved_config();
    EXPECT_TRUE(model_config::family_of(b) == "rtmw" &&
                b.as_object().contains("batch") &&
                !b.as_object().contains("flip_test"));
  }
  const auto cs = cases_();
  if (cs.empty()) { return; }
  const std::string md = model_dir_(cs.back());
  if (!fs::exists(fs::path(md) / "model.safetensors")) { return; }
  PoseEstimateStage st(&sess, "pe", std::vector<InEdge>{},
                       cfg_({{"hf_dir", FlexData::make_string(md)}}));
  const std::uint64_t four = st.run_bytes(1080, 1920);
  RtmwPoseModelConfigStage src(&sess, "c", std::vector<InEdge>{},
                               cfg_({{"batch", FlexData::make_int(8)}}));
  st.apply_constant(2, src.resolved_config());
  st.reset_run_state();
  const std::uint64_t eight = st.run_bytes(1080, 1920);
  const std::uint64_t big = st.run_bytes(2160, 3840);
  std::printf("[rtmw_pose] the plan: 1920x1080 batch 4 %.1f MB, batch 8 "
              "%.1f, 3840x2160 batch 8 %.1f\n", four / 1048576.0,
              eight / 1048576.0, big / 1048576.0);
  EXPECT_TRUE(eight > four && big > eight);
}

// DETECTION: a checkpoint folder (config.json model_type rtmw beside
// model.safetensors) and its model.safetensors are RTMW, and pose-estimate
// picks the RTMW family for either.
TEST(rtmw_pose, a_checkpoint_is_detected)
{
  const auto cs = cases_();
  if (cs.empty()) { return; }
  const std::string md = model_dir_(cs.back());
  if (!fs::exists(fs::path(md) / "model.safetensors")) { return; }
  const DetectedModel d = detect_model_dir(md);
  const std::string f = (fs::path(md) / "model.safetensors").string();
  std::printf("[rtmw_pose] detected '%s' by %s (%s %s)\n",
              d.model_type.c_str(), d.detected_by.c_str(), d.family.c_str(),
              d.version.c_str());
  EXPECT_TRUE(d.model_type == "rtmw");
  EXPECT_TRUE(d.outputs == (std::vector<std::string>{"pose"}));
  EXPECT_TRUE(pose::family_for(md) == &pose::rtmw_pose_family());
  EXPECT_TRUE(pose::family_for(f) == &pose::rtmw_pose_family());
  EXPECT_TRUE(pose::family_for("/no/such") == nullptr);
  // Off the catalogue's paths: by its config.json alone; a config of
  // another model_type beside the same tensors is not taken.
  std::error_code ec;
  const fs::path root =
      fs::temp_directory_path() / fmt("rtmw-detect-{}", ::getpid())();
  fs::remove_all(root, ec);
  fs::create_directories(root / "a");
  fs::create_directories(root / "b");
  for (const char* sub : {"a", "b"}) {
    fs::create_symlink(f, root / sub / "model.safetensors", ec);
  }
  fs::copy_file(fs::path(md) / "config.json", root / "a" / "config.json",
                ec);
  {
    std::ofstream o(root / "b" / "config.json");
    o << "{\"model_type\": \"rtmpose\"}";
  }
  const DetectedModel a = detect_model_dir((root / "a").string());
  const DetectedModel b = detect_model_dir((root / "b").string());
  const bool fa = pose::family_for((root / "a").string()) ==
                  &pose::rtmw_pose_family();
  const bool fb = pose::family_for((root / "b").string()) == nullptr;
  fs::remove_all(root, ec);
  std::printf("[rtmw_pose] off the catalogue: '%s' by %s, the other '%s'\n",
              a.model_type.c_str(), a.detected_by.c_str(),
              b.model_type.c_str());
  EXPECT_TRUE(a.model_type == "rtmw" && a.detected_by == "rtmw-config");
  EXPECT_TRUE(a.outputs == (std::vector<std::string>{"pose"}));
  EXPECT_TRUE(b.model_type != "rtmw");
  EXPECT_TRUE(fa && fb);
}

// BENCH (VPIPE_RTMW_BENCH=1): every size the golden root holds, one
// person and a batch of 8, flip test on and off -- ms a person (whole
// estimate: warp, network, decode, the read back) and TFLOP/s counted.
TEST(rtmw_pose, bench)
{
  if (env_("VPIPE_RTMW_BENCH") == nullptr) { return; }
  const char* re = env_("VPIPE_RTMW_TEST_MODEL_PATH");
  if (re == nullptr) { return; }
  const std::string root = re;
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const int W = 1920, H = 1080;
  std::vector<std::uint8_t> px((std::size_t)3 * W * H);
  for (std::size_t i = 0; i < px.size(); ++i) {
    px[i] = (std::uint8_t)((i * 2654435761u) >> 24);
  }
  for (const char* name : {"rtmw-m-256x192", "rtmw-l-256x192",
                           "rtmw-x-256x192", "rtmw-l-384x288",
                           "rtmw-x-384x288"}) {
    const std::string dir = (fs::path(root) / name).string();
    if (!fs::exists(fs::path(dir) / "model.safetensors")) { continue; }
    for (bool flip : {true, false}) {
      for (int n : {1, 8}) {
        MetalRtmw::Config c;
        std::string err;
        if (!MetalRtmw::config_from_dir(dir, &c, &err)) { continue; }
        c.flip_test = flip;
        c.batch = n;
        const auto* sk = genai::pose::skeleton_for(c.keypoints);
        auto m = MetalRtmw::load(genai::WeightSet::open(dir, nullptr), mc,
                                 c, genai::pose::flip_index(*sk), &err);
        ASSERT_TRUE(m != nullptr);
        if (!m) { return; }
        std::vector<MetalRtmw::Person> ps;
        for (int i = 0; i < n; ++i) {
          const float x0 = 40.0f + 200.0f * i;
          ps.push_back(person_({x0, 100.0f, x0 + 300.0f, 1000.0f}, c));
        }
        std::vector<float> out;
        for (int r = 0; r < 3; ++r) {
          ASSERT_TRUE(m->estimate(px.data(), W, H, (std::size_t)W, ps,
                                  &out, &err));
        }
        const std::uint64_t f0 = m->flops_counted();
        const int reps = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
          m->estimate(px.data(), W, H, (std::size_t)W, ps, &out, &err);
        }
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        const double fl = (double)(m->flops_counted() - f0);
        std::printf("[rtmw_pose] bench %s flip %d, %d a forward: %.2f ms "
                    "a person, %.2f TFLOP/s\n", name, (int)flip, n,
                    1e3 * s / reps / n, fl / s / 1e12);
      }
    }
  }
}
