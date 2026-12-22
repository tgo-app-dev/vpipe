// TripoSplat (VAST-AI-Research/TripoSplat, MIT) against
// tools/dump_triposplat_golden.py: the reference in fp32 is the truth, its
// own fp16 (MPS) the bar -- DINOv3 and the VAE's encode against their bf16.
//
// VPIPE_TRIPOSPLAT_GOLDEN           the dumper's --out root (prep/, sobol/,
//                                   encode/, flow/, sample/, decode/)
// VPIPE_TRIPOSPLAT_TEST_MODEL_PATH  VAST-AI/TripoSplat

#include "minitest.h"

#include "common/perf-flops.h"
#include "common/vpipe-format.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/session.h"
#include "generative-models/flux2/metal-flux2-vae.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/trellis2/metal-dinov3.h"
#include "generative-models/triposplat/metal-triposplat-decoder.h"
#include "generative-models/triposplat/metal-triposplat-flow.h"
#include "generative-models/triposplat/triposplat-pipeline.h"

#include <malloc/malloc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
namespace fs = std::filesystem;

namespace {

fs::path
golden_(const char* sub)
{
  const char* r = std::getenv("VPIPE_TRIPOSPLAT_GOLDEN");
  if (r == nullptr) { return {}; }
  const fs::path d = fs::path(r) / sub;
  std::error_code ec;
  return fs::is_directory(d, ec) ? d : fs::path();
}

template <class T>
std::vector<T>
get_(const fs::path& dir, const std::string& n)
{
  std::vector<T> v;
  std::ifstream f(dir / (n + ".bin"), std::ios::binary);
  if (!f) { return v; }
  f.seekg(0, std::ios::end);
  v.resize((std::size_t)f.tellg() / sizeof(T));
  f.seekg(0);
  f.read((char*)v.data(), (std::streamsize)(v.size() * sizeof(T)));
  return v;
}

double
rel_(const float* a, const float* b, std::size_t n)
{
  double num = 0, den = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = (double)a[i] - b[i];
    num += d * d;
    den += (double)b[i] * b[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

// HWC -> planar.
std::vector<std::uint8_t>
planar_(const std::vector<std::uint8_t>& hwc, int h, int w, int c)
{
  std::vector<std::uint8_t> p(hwc.size());
  const std::size_t P = (std::size_t)h * w;
  for (std::size_t i = 0; i < P; ++i) {
    for (int k = 0; k < c; ++k) { p[k * P + i] = hwc[i * c + k]; }
  }
  return p;
}

// The distance from the truth against the bar (the reference's own
// lower-precision run's), printed.
bool
within_(const char* what, const std::vector<float>& got,
        const std::vector<float>& truth, const std::vector<float>& bar,
        double factor)
{
  if (got.size() != truth.size() || bar.size() != truth.size()) {
    std::printf("[triposplat] %s: sizes %zu / %zu / %zu\n", what, got.size(),
                truth.size(), bar.size());
    return false;
  }
  const double e = rel_(got.data(), truth.data(), got.size());
  const double b = rel_(bar.data(), truth.data(), got.size());
  std::printf("[triposplat] %s: %.4g from fp32 (ref low precision %.4g, "
              "%.2fx)\n", what, e, b, e / std::max(b, 1e-30));
  return e <= factor * b;
}

// Per-row distances from fp32 (median, p90) for ours and the reference's
// low-precision run, and the share of our squared error the worst 1% of
// rows carry: tells a few rows from a spread.
bool
rows_(const char* what, const std::vector<float>& got,
      const std::vector<float>& truth, const std::vector<float>& bar,
      std::size_t rows)
{
  if (rows == 0 || got.size() != truth.size() || got.size() % rows) {
    return false;
  }
  const std::size_t c = got.size() / rows;
  std::vector<double> a(rows), b(rows), sq(rows);
  double tot = 0;
  for (std::size_t r = 0; r < rows; ++r) {
    double n = 0, ea = 0, eb = 0;
    for (std::size_t j = 0; j < c; ++j) {
      const double t = truth[r * c + j];
      n += t * t;
      ea += (got[r * c + j] - t) * (got[r * c + j] - t);
      eb += (bar[r * c + j] - t) * (bar[r * c + j] - t);
    }
    a[r] = std::sqrt(ea / std::max(n, 1e-30));
    b[r] = std::sqrt(eb / std::max(n, 1e-30));
    sq[r] = ea;
    tot += ea;
  }
  auto q = [](std::vector<double> v, double f) {
    std::sort(v.begin(), v.end());
    return v[(std::size_t)(f * (double)(v.size() - 1))];
  };
  std::vector<double> s2 = sq;
  std::sort(s2.rbegin(), s2.rend());
  double top = 0;
  for (std::size_t i = 0; i < std::max<std::size_t>(1, rows / 100); ++i) {
    top += s2[i];
  }
  std::printf("[triposplat] %s rows: median %.3g / %.3g (%.2fx), p90 %.3g "
              "/ %.3g (%.2fx); worst 1%% of rows carry %.0f%% of ours\n",
              what, q(a, 0.5), q(b, 0.5), q(a, 0.5) / q(b, 0.5), q(a, 0.9),
              q(b, 0.9), q(a, 0.9) / q(b, 0.9), 100 * top / tot);
  return q(a, 0.5) <= 1.1 * q(b, 0.5) && q(a, 0.9) <= 1.1 * q(b, 0.9);
}

struct Model {
  Session sess;
  std::unique_ptr<TripoSplat> ts;
  bool ok = false;
  explicit Model(int tier = -1, bool autotune = false)
  {
    const char* root = std::getenv("VPIPE_TRIPOSPLAT_TEST_MODEL_PATH");
    if (root == nullptr) { return; }
    TripoSplat::Paths p;
    std::string err;
    if (!TripoSplat::resolve(root, {}, {}, &p, &err)) {
      std::printf("[triposplat] %s\n", err.c_str());
      return;
    }
    ts = TripoSplat::open(p, sess.metal_compute(), nullptr, tier, autotune,
                          &err);
    if (!ts) { std::printf("[triposplat] %s\n", err.c_str()); }
    ok = ts != nullptr;
  }
};

}  // namespace

TEST(triposplat, the_sobol_points_are_torchs)
{
  const fs::path d = golden_("sobol");
  if (d.empty()) { std::printf("[triposplat] golden unset\n"); return; }
  const auto want = get_<float>(d, "pos");
  const auto got = MetalTripoSplatFlow::sobol_points((int)want.size() / 3);
  ASSERT_TRUE(got.size() == want.size());
  std::size_t bad = 0;
  for (std::size_t i = 0; i < got.size(); ++i) { bad += got[i] != want[i]; }
  std::printf("[triposplat] sobol: %zu of %zu differ\n", bad, got.size());
  EXPECT_TRUE(bad == 0);
}

TEST(triposplat, the_noise_and_schedule_are_the_references)
{
  // torch.randn((1, 1, 5), generator=g) after the two large draws takes
  // the scalar path; the large draws are TorchCpuRandn's own test's.
  TorchCpuRandn g(42);
  (void)g.randn(16);
  const auto c = g.randn_serial(5);
  EXPECT_TRUE(c.size() == 5);
  for (float v : c) { EXPECT_TRUE(std::isfinite(v) && std::fabs(v) < 8.0f); }
  const auto t = TripoSplat::schedule(20, 3.0);
  EXPECT_TRUE(t.size() == 21 && t.front() == 1.0 && t.back() == 0.0);
  // shift 3 at linspace 0.5: 1.5 / 2.
  const auto t2 = TripoSplat::schedule(2, 3.0);
  EXPECT_TRUE(std::fabs(t2[1] - 0.75) < 1e-15);
  int n = 0;
  std::string err;
  EXPECT_TRUE(TripoSplat::gaussian_count(100001, &n, &err) && n == 100000);
  EXPECT_TRUE(!TripoSplat::gaussian_count(1000, &n, &err));
  EXPECT_TRUE(!TripoSplat::gaussian_count(300000, &n, &err));
}

TEST(triposplat, the_picture_is_prepared_as_pillow_prepares_it)
{
  const fs::path d = golden_("prep");
  if (d.empty()) { std::printf("[triposplat] golden unset\n"); return; }
  struct C { const char* name; int h, w; };
  for (const C& c : {C{"example", 1024, 1024}, C{"tall", 1201, 813},
                     C{"corner", 700, 900}}) {
    const auto in = get_<std::uint8_t>(d, std::string(c.name) + "_in");
    const auto want = get_<std::uint8_t>(d, std::string(c.name) + "_out");
    ASSERT_TRUE(in.size() == (std::size_t)c.h * c.w * 4);
    std::vector<std::uint8_t> got;
    std::string err;
    const bool ok = TripoSplat::preprocess(
        planar_(in, c.h, c.w, 4).data(), c.h, c.w, 1, &got, &err);
    ASSERT_TRUE(ok);
    if (!ok) {
      std::printf("[triposplat] %s\n", err.c_str());
      continue;
    }
    const auto w = planar_(want, 1024, 1024, 3);
    std::size_t bad = 0;
    int worst = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
      const int dv = std::abs((int)got[i] - (int)w[i]);
      bad += dv != 0;
      worst = std::max(worst, dv);
    }
    std::printf("[triposplat] prep %s: %zu of %zu bytes differ (worst %d)\n",
                c.name, bad, w.size(), worst);
    EXPECT_TRUE(bad == 0);
  }
  // An opaque picture is refused (no background removal here).
  std::vector<std::uint8_t> opaque((std::size_t)4 * 64 * 64, 255);
  std::vector<std::uint8_t> out;
  std::string err;
  EXPECT_TRUE(!TripoSplat::preprocess(opaque.data(), 64, 64, 1, &out, &err));
  EXPECT_TRUE(err.find("transparency") != std::string::npos);
}

TEST(triposplat, the_encoders_are_the_references)
{
  const fs::path d = golden_("encode");
  Model m;
  if (d.empty() || !m.ok) {
    std::printf("[triposplat] golden / model unset\n");
    return;
  }
  const auto img = planar_(get_<std::uint8_t>(d, "image"), 1024, 1024, 3);
  const auto noise = get_<float>(d, "noise");
  std::vector<float> f1, f2;
  std::string err;
  ASSERT_TRUE(m.ts->encode(img, noise, &f1, &f2, &err));
  EXPECT_TRUE(within_("DINOv3 features", f1, get_<float>(d, "feature1"),
                      get_<float>(d, "feature1_bf16"), 1.25));
  EXPECT_TRUE(within_("VAE tokens", f2, get_<float>(d, "feature2"),
                      get_<float>(d, "feature2_bf16"), 1.25));
}

TEST(triposplat, the_flow_model_is_the_references)
{
  const fs::path d = golden_("flow"), e = golden_("encode");
  Model m;
  if (d.empty() || e.empty() || !m.ok) {
    std::printf("[triposplat] golden / model unset\n");
    return;
  }
  MetalTripoSplatFlow* f = m.ts->flow();
  const auto f1 = get_<float>(e, "feature1"), f2 = get_<float>(e, "feature2");
  std::string err;
  ASSERT_TRUE(f->set_cond(f1, f2, (int)(f1.size() / 1280), &err));
  const auto x = get_<float>(d, "x"), cam = get_<float>(d, "cam");
  for (const char* sign : {"cond", "neg"}) {
    std::vector<float> v, vc;
    ASSERT_TRUE(f->forward(x, cam, 0.7, sign[0] == 'n', &v, &vc, &err));
    const std::string s(sign);
    EXPECT_TRUE(within_((s + " velocity").c_str(), v, get_<float>(d, s + "_v"),
                        get_<float>(d, s + "_v_f16"), 1.25));
    EXPECT_TRUE(within_((s + " camera").c_str(), vc,
                        get_<float>(d, s + "_cam"),
                        get_<float>(d, s + "_cam_f16"), 2.0));
  }
  f->release_cond();
}

TEST(triposplat, the_sampler_is_the_references)
{
  const fs::path d = golden_("sample"), e = golden_("encode");
  Model m;
  if (d.empty() || e.empty() || !m.ok) {
    std::printf("[triposplat] golden / model unset\n");
    return;
  }
  const auto f1 = get_<float>(e, "feature1"), f2 = get_<float>(e, "feature2");
  std::string err;
  ASSERT_TRUE(m.ts->flow()->set_cond(f1, f2, (int)(f1.size() / 1280), &err));
  TripoSplat::Options o;
  o.steps = 2;
  std::vector<float> lat, cam;
  ASSERT_TRUE(m.ts->sample(get_<float>(d, "noise"),
                           get_<float>(d, "noise_cam"), o, &lat, &cam, &err));
  m.ts->flow()->release_cond();
  EXPECT_TRUE(within_("2-step latent", lat, get_<float>(d, "latent"),
                      get_<float>(d, "latent_f16"), 1.25));
  EXPECT_TRUE(within_("2-step camera", cam, get_<float>(d, "camera"),
                      get_<float>(d, "camera_f16"), 2.0));
}

TEST(triposplat, the_decoder_is_the_references)
{
  const fs::path d = golden_("decode");
  Model m;
  if (d.empty() || !m.ok) {
    std::printf("[triposplat] golden / model unset\n");
    return;
  }
  MetalTripoSplatDecoder* dec = m.ts->decoder();
  const auto lat = get_<float>(d, "latent");
  std::string err;
  ASSERT_TRUE(dec->set_latent(lat, 8192, &err));
  // Each octree level on the reference's parents.
  for (int lv = 0; lv < 8; ++lv) {
    const std::string p = "level" + std::to_string(lv);
    const auto par = get_<float>(d, p + "_parents");
    std::vector<float> lg;
    ASSERT_TRUE(dec->octree_logits(par, 2 << lv, &lg, &err));
    EXPECT_TRUE(within_((p + " logits").c_str(), lg,
                        get_<float>(d, p + "_logits"),
                        get_<float>(d, p + "_logits_f16"), 1.5));
  }
  // The sampling replayed: the reference's probabilities and draws give
  // its points.
  {
    const auto draws = get_<float>(d, "draws");
    std::size_t at = 0;
    auto uniform = [&]() { return at < draws.size() ? draws[at++] : 0.5f; };
    int level = 0;
    auto probs = [&](const std::vector<float>& parents, int,
                     std::vector<float>* pr, std::string*) {
      const std::string p = "level" + std::to_string(level++);
      const auto want = get_<float>(d, p + "_parents");
      if (want.size() != parents.size() ||
          rel_(parents.data(), want.data(), want.size()) > 1e-7) {
        std::printf("[triposplat] %s: parents differ\n", p.c_str());
      }
      *pr = get_<float>(d, p + "_probs");
      return pr->size() == parents.size() / 3 * 8;
    };
    std::vector<float> pts;
    ASSERT_TRUE(dec->sample_points(2048, uniform, &pts, &err, probs));
    const auto want = get_<float>(d, "points");
    ASSERT_TRUE(pts.size() == want.size());
    const double e = rel_(pts.data(), want.data(), want.size());
    std::printf("[triposplat] points: %.3g (draws %zu of %zu)\n", e, at,
                draws.size());
    EXPECT_TRUE(e < 1e-6 && at == draws.size());
  }
  // The Gaussian decoder on the reference's points, and the Gaussians from
  // its features.
  const auto pts = get_<float>(d, "points");
  std::vector<float> feats;
  ASSERT_TRUE(dec->gaussian_features(pts, &feats, &err));
  // Held by ROWS: the worst 1% of points carry ~80% of the squared error
  // on every route (the reference's own fp16 run has them too), so the
  // whole output reads 0.9-1.5x by route while every typical row agrees.
  // The typical rows to 1.1x, the whole to 2x.
  EXPECT_TRUE(rows_("Gaussian features", feats, get_<float>(d, "features"),
                    get_<float>(d, "features_f16"), pts.size() / 3));
  EXPECT_TRUE(within_("Gaussian features", feats, get_<float>(d, "features"),
                      get_<float>(d, "features_f16"), 2.0));
  MetalTripoSplatDecoder::Gaussians g;
  dec->assemble(pts, get_<float>(d, "features"), &g);
  struct F { const char* n; const std::vector<float>* v; };
  for (const F& f : {F{"xyz", &g.xyz}, F{"scaling", &g.scale},
                     F{"rotation", &g.rot}, F{"opacity", &g.opacity},
                     F{"features_dc", &g.dc}}) {
    const auto want = get_<float>(d, f.n);
    const double e = want.size() == f.v->size()
                         ? rel_(f.v->data(), want.data(), want.size())
                         : 1.0;
    std::printf("[triposplat] %s: %.3g\n", f.n, e);
    EXPECT_TRUE(e < 1e-5);
  }
  dec->release_latent();
}

TEST(triposplat, a_load_holds_what_the_plan_books)
{
  Model m;
  if (!m.ok) { std::printf("[triposplat] model unset\n"); return; }
  std::vector<std::pair<std::string, std::uint64_t>> plan;
  std::string err;
  TripoSplat::Paths p;
  ASSERT_TRUE(TripoSplat::resolve(
      std::getenv("VPIPE_TRIPOSPLAT_TEST_MODEL_PATH"), {}, {}, &p, &err));
  ASSERT_TRUE(TripoSplat::plan_weights(p, -1, &plan, &err));
  const auto held = m.ts->holdings();
  ASSERT_TRUE(held.size() == plan.size());
  for (std::size_t i = 0; i < held.size(); ++i) {
    std::printf("[triposplat] %s: held %llu, booked %llu bytes\n",
                fs::path(held[i].first).filename().c_str(),
                (unsigned long long)held[i].second,
                (unsigned long long)plan[i].second);
    EXPECT_TRUE(held[i].second == plan[i].second);
  }
}

TEST(triposplat, a_run_allocates_what_the_plan_books)
{
  const fs::path g = golden_("prep");
  Model m;
  if (g.empty() || !m.ok) {
    std::printf("[triposplat] golden / model unset\n");
    return;
  }
  const auto in = get_<std::uint8_t>(g, "example_in");
  const auto rgba = planar_(in, 1024, 1024, 4);
  metal_compute::MetalCompute* mc = m.sess.metal_compute();
  auto heap = [] {
    malloc_statistics_t st{};
    malloc_zone_statistics(nullptr, &st);
    return (std::size_t)st.size_in_use;
  };
  for (int n : {32768, 262144}) {
    const std::size_t base = mc->memory_budget().allocated;
    const std::size_t hbase = heap();
    std::atomic<std::size_t> peak{base}, hpeak{hbase};
    std::atomic<bool> done{false};
    std::thread sampler([&]() {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        const std::size_t h = heap();
        if (h > hpeak.load()) { hpeak.store(h); }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });
    TripoSplat::Options o;
    o.steps = 1;
    o.gaussians = n;
    TripoSplat::Result r;
    std::string err;
    const bool ok = m.ts->run(rgba.data(), 1024, 1024, o, &r, &err);
    done.store(true);
    sampler.join();
    ASSERT_TRUE(ok);
    const std::size_t grown =
        std::max(peak.load(), mc->memory_budget().allocated) - base;
    const std::uint64_t booked = TripoSplat::run_bytes(n);
    std::printf("[triposplat] %d Gaussians: the device grew %.1f MB, "
                "booked %.1f MB (counted %.2f TFLOP); heap peak +%.1f MB\n",
                n, grown / 1048576.0, booked / 1048576.0, r.flops * 1e-12,
                (hpeak.load() - hbase) / 1048576.0);
    EXPECT_TRUE(r.gaussians.count() == (std::size_t)n);
    // The device and the host together (each at its own peak), against
    // the booking and the picture's copies the family books beside it
    // (generate-gaussians' plan: 12 bytes a source pixel).
    const std::size_t hgrown = hpeak.load() - hbase;
    EXPECT_TRUE(grown + hgrown <= booked + (std::uint64_t)1024 * 1024 * 12);
  }
}

// The int8 tiers (matrix cores): each engaged in both models, held ==
// booked at the tier, a run inside run_bytes at the tier (tuned too), the
// FLOPs counted == credited, and the flow's velocity and the decoder's
// features within a gross bar of fp32 (int8's own error, against the
// reference's fp16 distance).
TEST(triposplat, the_int8_tiers_hold_their_bars)
{
  const fs::path fl = golden_("flow"), en = golden_("encode"),
                 de = golden_("decode"), pr = golden_("prep");
  if (fl.empty() || en.empty() || de.empty() || pr.empty() ||
      std::getenv("VPIPE_TRIPOSPLAT_TEST_MODEL_PATH") == nullptr) {
    std::printf("[triposplat] golden / model unset\n");
    return;
  }
  {
    Session s;
    if (s.metal_compute() == nullptr ||
        !s.metal_compute()->supports_matrix_cores()) {
      // No int8 pipe: the tier is declined and the models stay f16.
      Model m(2);
      ASSERT_TRUE(m.ok);
      EXPECT_TRUE(m.ts->flow()->i8_tier() < 0);
      std::printf("[triposplat] no matrix cores: the int8 tiers decline\n");
      return;
    }
  }
  static const char* const kName[] = {"accurate", "fast", "token",
                                      "token_plain"};
  // Gross bars on the tiers' own error, which the reference never had,
  // against its fp16 run (8x tighter than a bf16 bar). MEASURED on the
  // M5 Ultra, velocity / the decoder's features: accurate 7.4x / 16.4x,
  // fast 9.5 / 18.7, token 11.2 / 16.7, token_plain 18.5 / 46.8 -- int8's
  // floor (velocity 2.1-5.2% from fp32); the 20-step cloud 0.012-0.022
  // (chamfer) from the f16 one, against 0.073 for another seed.
  static const double kBarV[] = {10.0, 13.0, 15.0, 25.0};
  static const double kBarF[] = {25.0, 25.0, 25.0, 65.0};
  const auto f1 = get_<float>(en, "feature1"), f2 = get_<float>(en, "feature2");
  const auto x = get_<float>(fl, "x"), cam = get_<float>(fl, "cam");
  const auto lat = get_<float>(de, "latent"), pts = get_<float>(de, "points");
  const auto rgba = planar_(get_<std::uint8_t>(pr, "example_in"), 1024, 1024,
                            4);
  struct Arm { int tier; bool tune; };
  for (const Arm a : {Arm{0, false}, Arm{0, true}, Arm{1, false},
                      Arm{2, false}, Arm{3, false}}) {
    Model m(a.tier, a.tune);
    ASSERT_TRUE(m.ok);
    if (!m.ok) { continue; }
    std::printf("[triposplat] == %s%s\n", kName[a.tier],
                a.tune ? " (tuned)" : "");
    MetalTripoSplatFlow* f = m.ts->flow();
    EXPECT_TRUE(f->i8_tier() == a.tier);
    // Held == booked at the tier.
    TripoSplat::Paths p;
    std::string err;
    std::vector<std::pair<std::string, std::uint64_t>> plan;
    ASSERT_TRUE(TripoSplat::resolve(
        std::getenv("VPIPE_TRIPOSPLAT_TEST_MODEL_PATH"), {}, {}, &p, &err));
    ASSERT_TRUE(TripoSplat::plan_weights(p, a.tier, &plan, &err));
    const auto held = m.ts->holdings();
    ASSERT_TRUE(held.size() == plan.size());
    for (std::size_t i = 0; i < held.size() && i < plan.size(); ++i) {
      std::printf("[triposplat] %s: held %llu, booked %llu\n",
                  fs::path(held[i].first).filename().c_str(),
                  (unsigned long long)held[i].second,
                  (unsigned long long)plan[i].second);
      EXPECT_TRUE(held[i].second == plan[i].second);
    }
    // The flow model.
    ASSERT_TRUE(f->set_cond(f1, f2, (int)(f1.size() / 1280), &err));
    const long g0 = f->i8_gemms();
    std::vector<float> v, vc;
    ASSERT_TRUE(f->forward(x, cam, 0.7, false, &v, &vc, &err));
    const long fg = f->i8_gemms() - g0;
    f->release_cond();
    f->release_scratch();
    EXPECT_TRUE(fg > 0);
    EXPECT_TRUE(within_("cond velocity", v, get_<float>(fl, "cond_v"),
                        get_<float>(fl, "cond_v_f16"), kBarV[a.tier]));
    // The decoder on the reference's points.
    MetalTripoSplatDecoder* dec = m.ts->decoder();
    ASSERT_TRUE(dec->set_latent(lat, 8192, &err));
    const long d0 = dec->i8_gemms();
    std::vector<float> feats;
    ASSERT_TRUE(dec->gaussian_features(pts, &feats, &err));
    const long dg = dec->i8_gemms() - d0;
    dec->release_latent();
    dec->release_scratch();
    EXPECT_TRUE(dg > 0);
    rows_("Gaussian features", feats, get_<float>(de, "features"),
          get_<float>(de, "features_f16"), pts.size() / 3);
    EXPECT_TRUE(within_("Gaussian features", feats,
                        get_<float>(de, "features"),
                        get_<float>(de, "features_f16"), kBarF[a.tier]));
    std::printf("[triposplat] int8 GEMMs: flow %ld a forward, decoder %ld\n",
                fg, dg);
    // A whole run inside its booking, counted == credited.
    metal_compute::MetalCompute* mc = m.sess.metal_compute();
    const std::size_t base = mc->memory_budget().allocated;
    std::atomic<std::size_t> peak{base};
    std::atomic<bool> done{false};
    std::thread sampler([&]() {
      while (!done.load()) {
        const std::size_t al = mc->memory_budget().allocated;
        if (al > peak.load()) { peak.store(al); }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });
    TripoSplat::Options o;
    o.steps = 2;
    o.i8_tier = a.tier;
    o.autotune = a.tune;
    const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
    TripoSplat::Result r;
    const bool ok = m.ts->run(rgba.data(), 1024, 1024, o, &r, &err);
    const double credited =
        (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops);
    done.store(true);
    sampler.join();
    ASSERT_TRUE(ok);
    const std::size_t grown =
        std::max(peak.load(), mc->memory_budget().allocated) - base;
    const std::uint64_t booked =
        TripoSplat::run_bytes(o.gaussians, a.tier, a.tune);
    std::printf("[triposplat] run: grew %.1f MB, booked %.1f MB; %.3f "
                "TFLOP counted, %.3f credited; %ld int8 GEMMs\n",
                grown / 1048576.0, booked / 1048576.0, r.flops * 1e-12,
                credited * 1e-12, r.i8_gemms);
    EXPECT_TRUE(grown <= booked);
    EXPECT_TRUE(std::fabs(r.flops - credited) <= 1e-6 * r.flops);
    EXPECT_TRUE(r.i8_gemms > 0);
  }
}

namespace {

// Symmetric mean nearest-neighbour distance between two clouds' centres,
// on every 64th Gaussian of each.
double
chamfer_(const std::vector<float>& a, const std::vector<float>& b)
{
  auto one = [](const std::vector<float>& p, const std::vector<float>& q) {
    double sum = 0;
    std::size_t n = 0;
    for (std::size_t i = 0; i < p.size() / 3; i += 64, ++n) {
      double best = 1e30;
      for (std::size_t j = 0; j < q.size() / 3; j += 64) {
        double d = 0;
        for (int k = 0; k < 3; ++k) {
          const double t = p[i * 3 + k] - q[j * 3 + k];
          d += t * t;
        }
        best = std::min(best, d);
      }
      sum += std::sqrt(best);
    }
    return sum / (double)std::max<std::size_t>(n, 1);
  };
  return 0.5 * (one(a, b) + one(b, a));
}

}  // namespace

// VPIPE_TRIPOSPLAT_BENCH=1: the release's run (20 steps, 262,144
// Gaussians) on the golden's picture per arm -- f16, then each int8 tier
// -- its phases' seconds, its 20-step latent from the reference's noise
// against the f16 arm's, and its cloud's chamfer distance from the f16
// cloud beside the f16 cloud's from another seed (the spread a seed
// makes).
TEST(triposplat, bench)
{
  if (std::getenv("VPIPE_TRIPOSPLAT_BENCH") == nullptr) { return; }
  const fs::path pr = golden_("prep"), sa = golden_("sample"),
                 en = golden_("encode");
  if (pr.empty() || sa.empty() || en.empty()) { return; }
  const auto rgba = planar_(get_<std::uint8_t>(pr, "example_in"), 1024, 1024,
                            4);
  const auto f1 = get_<float>(en, "feature1"), f2 = get_<float>(en, "feature2");
  static const char* const kName[] = {"f16", "accurate", "fast", "token",
                                      "token_plain"};
  std::vector<float> lat0, pos0;
  for (int t = -1; t <= 3; ++t) {
    Model m(t);
    if (!m.ok) { return; }
    if (t >= 0 && m.ts->flow()->i8_tier() < 0) { return; }
    std::string err;
    TripoSplat::Options o;
    o.i8_tier = t;
    o.autotune = false;
    TripoSplat::Result r;
    // Warm once (pipelines), then time.
    TripoSplat::Options w = o;
    w.steps = 1;
    m.ts->run(rgba.data(), 1024, 1024, w, &r, &err);
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(m.ts->run(rgba.data(), 1024, 1024, o, &r, &err));
    const double secs = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    std::string ph;
    for (const auto& p : r.phases) {
      ph += vpipe::fmt(" {} {:.2f} s ({:.1f} TFLOP/s)", p.name, p.seconds,
                p.seconds > 0 ? p.flops * 1e-12 / p.seconds : 0.0)();
    }
    ASSERT_TRUE(m.ts->flow()->set_cond(f1, f2, (int)(f1.size() / 1280),
                                       &err));
    std::vector<float> lat, cam;
    ASSERT_TRUE(m.ts->sample(get_<float>(sa, "noise"),
                             get_<float>(sa, "noise_cam"), o, &lat, &cam,
                             &err));
    m.ts->flow()->release_cond();
    m.ts->flow()->release_scratch();
    if (t < 0) {
      lat0 = lat;
      pos0 = r.gaussians.xyz;
      TripoSplat::Options s2 = o;
      s2.seed = 43;
      TripoSplat::Result r2;
      ASSERT_TRUE(m.ts->run(rgba.data(), 1024, 1024, s2, &r2, &err));
      std::printf("[triposplat] bench f16: %.2f s:%s; seed 43's cloud %.4f "
                  "from seed 42's\n", secs, ph.c_str(),
                  chamfer_(pos0, r2.gaussians.xyz));
      continue;
    }
    std::printf("[triposplat] bench %s: %.2f s:%s; 20-step latent %.4f "
                "from f16's, cloud %.4f\n", kName[t + 1], secs, ph.c_str(),
                rel_(lat.data(), lat0.data(), lat.size()),
                chamfer_(r.gaussians.xyz, pos0));
  }
}
