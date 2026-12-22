// Pixal3D (TencentARC/Pixal3D, MIT) against tools/dump_pixal3d_golden.py:
// a restatement of the reference in fp32 is the truth, the reference's own
// precision (flow models' blocks bf16) the bar.
//
// VPIPE_PIXAL3D_GOLDEN       the dumper's --out root (dit-*/, cond-*/,
//                            quant/)
// VPIPE_PIXAL3D_TEST_MODEL_PATH   TencentARC/Pixal3D (pipeline_mv.json,
//                            ckpts/)
// VPIPE_PIXAL3D_VIEWS        a transforms.json directory (the reference's
//                            assets/mv_images/example, the goldens' views)
// VPIPE_NAF_TEST_MODEL_PATH  valeoai/NAF's naf_release.pth
// VPIPE_DINOV3_TEST_MODEL_PATH  facebook/dinov3-vitl16-pretrain-lvd1689m
// VPIPE_PIXAL3D_E2E=1        the whole cascade on the views (minutes)
// VPIPE_PIXAL3D_STEPS        its steps a stage (default 3)

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "generative-models/pixal3d/metal-pixal3d-condition.h"
#include "generative-models/trellis2/metal-dinov3.h"
#include "generative-models/trellis2/metal-trellis2-dit.h"
#include "generative-models/trellis2/trellis2-pipeline.h"
#include "generative-models/weight-set.h"
#include "stages/mesh/pixal3d-views.h"
#include "heap-peak.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
namespace fs = std::filesystem;

namespace {

struct Golden {
  fs::path dir;
  FlexData meta;
  bool ok = false;
  explicit Golden(const char* sub)
  {
    const char* root = std::getenv("VPIPE_PIXAL3D_GOLDEN");
    if (root == nullptr) { return; }
    dir = fs::path(root) / sub;
    std::ifstream f(dir / "meta.json");
    if (!f) { return; }
    std::stringstream ss;
    ss << f.rdbuf();
    meta = FlexData::from_json(ss.str());
    ok = meta.is_object();
  }
  template <class T>
  std::vector<T> get(const std::string& n) const
  {
    std::vector<T> v;
    std::ifstream f(dir / (n + ".bin"), std::ios::binary);
    f.seekg(0, std::ios::end);
    v.resize((std::size_t)f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char*)v.data(), (std::streamsize)(v.size() * sizeof(T)));
    return v;
  }
  double info(const std::string& k) const
  {
    const FlexData i = meta.as_object().at("_info");
    return i.as_object().contains(k) ? i.as_object().at(k).as_real(0) : 0;
  }
};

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

}  // namespace

namespace {

template <typename Fn>
std::size_t
device_growth_(metal_compute::MetalCompute* mc, Fn&& fn)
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

TEST(pixal3d, the_flow_models_are_the_references)
{
  const char* root = std::getenv("VPIPE_PIXAL3D_TEST_MODEL_PATH");
  if (root == nullptr) { std::printf("[pixal3d] model unset\n"); return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  // VPIPE_PIXAL3D_ACCEL_ARMS: none,accurate,fast,token,token_plain,sage,
  // pv8,token+pv8 (matrix cores only; default "none").
  std::string arms_s = std::getenv("VPIPE_PIXAL3D_ACCEL_ARMS") != nullptr
                           ? std::getenv("VPIPE_PIXAL3D_ACCEL_ARMS")
                           : "none";
  if (!mc->supports_matrix_cores()) { arms_s = "none"; }
  setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "1024", 1);
  struct Arm {
    std::string name;
    int tier, sage;
  };
  std::vector<Arm> arms;
  {
    std::stringstream ss(arms_s);
    std::string a;
    while (std::getline(ss, a, ',')) {
      Arm r{a, -1, 0};
      const std::string tn = a.substr(0, a.find('+'));
      r.tier = tn == "accurate" ? 0 : tn == "fast" ? 1 : tn == "token" ? 2
               : tn == "token_plain" ? 3 : -1;
      if (a.find("pv8") != std::string::npos) {
        r.sage = 2;
      } else if (a.find("sage") != std::string::npos) {
        r.sage = 1;
      }
      arms.push_back(r);
    }
  }
  struct C { const char* sub; const char* file; int proj_in; };
  for (const C& c :
       {C{"dit-ss", "ss_flow_img_dit_1_3B_64_bf16_mv", 1024},
        C{"dit-shape512", "slat_flow_img2shape_dit_1_3B_512_bf16_mv", 2048},
        C{"dit-tex1024", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv",
          2048}}) {
    Golden g(c.sub);
    if (!g.ok) { std::printf("[pixal3d] golden %s unset\n", c.sub); continue; }
    const std::string file =
        (fs::path(root) / "ckpts" / (std::string(c.file) + ".safetensors"))
            .string();
    const auto xyz = g.get<std::int32_t>("coords");
    const auto x = g.get<float>("x");
    const auto glob = g.get<float>("glob");
    const auto proj = g.get<float>("proj");
    const int n = (int)(xyz.size() / 3);
    const double t = g.info("t");
    for (const Arm& a : arms) {
      MetalTrellis2Dit::Config cfg;
      std::string err;
      ASSERT_TRUE(MetalTrellis2Dit::config_from_file(file, &cfg, &err));
      EXPECT_TRUE(cfg.proj_in == c.proj_in);
      cfg.i8_tier = a.tier;
      cfg.sage = a.sage;
      cfg.autotune = false;
      std::unique_ptr<MetalTrellis2Dit> dit;
      const std::size_t load_grew = device_growth_(mc, [&] {
        dit = MetalTrellis2Dit::load(open_weight_set(file, nullptr), mc,
                                     cfg, &err);
      });
      if (dit == nullptr) { std::printf("[pixal3d] %s\n", err.c_str()); }
      ASSERT_TRUE(dit != nullptr);
      if (dit == nullptr) { return; }
      // Read before set_cond / set_proj: those hold what cond_bytes and
      // scratch_bytes book.
      const std::uint64_t held = dit->held_bytes();
      const std::uint64_t booked = MetalTrellis2Dit::weight_bytes(cfg);
      const int ct = (int)(glob.size() / 1024);
      ASSERT_TRUE(dit->set_cond(glob, ct, &err));
      ASSERT_TRUE(dit->set_proj(proj, n, &err));
      const std::uint64_t scratch = MetalTrellis2Dit::scratch_bytes(
          cfg, (std::uint64_t)n, (std::uint64_t)ct);
      for (const char* tag : {"pos", "neg"}) {
        const bool neg = std::string(tag) == "neg";
        std::vector<float> v;
        const long i8_0 = dit->i8_gemms();
        const long s0 = dit->sage_calls(1) + dit->sage_calls(2);
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t grew = device_growth_(mc, [&] {
          EXPECT_TRUE(dit->forward(x, xyz, t, neg, &v, &err));
        });
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        if (!err.empty()) { std::printf("[pixal3d] %s\n", err.c_str()); }
        const auto want = g.get<float>(std::string("v_") + tag);
        const auto bar = g.get<float>(std::string("vref_") + tag);
        ASSERT_TRUE(v.size() == want.size());
        if (v.size() != want.size()) { continue; }
        const double e = rel_(v.data(), want.data(), want.size());
        const double eb = rel_(bar.data(), want.data(), want.size());
        const long i8 = dit->i8_gemms() - i8_0;
        const long sg = dit->sage_calls(1) + dit->sage_calls(2) - s0;
        std::printf("[pixal3d] %s %-11s %s: %.4g from fp32 = %.2fx the ref "
                    "bf16, %d tokens, %.0f ms; int8 GEMMs %ld, Sage %ld; "
                    "load grew %.1f MB, forward grew %.1f / booked %.1f "
                    "MB\n", c.sub, a.name.c_str(), tag, e, e / eb, n, ms,
                    i8, sg, load_grew / 1048576.0, grew / 1048576.0,
                    scratch / 1048576.0);
        const double bar_x = a.tier < 0 ? (a.sage == 0 ? 1.5 : 3.0)
                             : a.tier == 3 ? 12.0 : 6.0;
        EXPECT_TRUE(e < bar_x * eb);
        if (a.tier >= 0) { EXPECT_TRUE(i8 >= 6L * cfg.blocks); }
        if (a.tier < 0) { EXPECT_TRUE(i8 == 0); }
        if (a.sage == 0) { EXPECT_TRUE(sg == 0); }
        if (!neg) { EXPECT_TRUE(grew <= scratch + (4u << 20)); }
      }
      std::printf("[pixal3d] %s %s held %.2f MB, weight_bytes %.2f MB\n",
                  c.sub, a.name.c_str(), held / 1048576.0,
                  booked / 1048576.0);
      EXPECT_TRUE(held == booked);
    }
  }
  unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS");
}

namespace {

bool
read_views_(const fs::path& dir, int num,
            std::vector<MetalPixal3dCondition::View>* out, float* scale)
{
  std::string err;
  const bool ok = read_pixal3d_views(dir.string(), num, out, scale, &err);
  if (!ok) { std::printf("[pixal3d] %s\n", err.c_str()); }
  return ok;
}

}  // namespace

TEST(pixal3d, the_condition_is_the_references)
{
  const char* vdir = std::getenv("VPIPE_PIXAL3D_VIEWS");
  const char* naf = std::getenv("VPIPE_NAF_TEST_MODEL_PATH");
  const char* dd = std::getenv("VPIPE_DINOV3_TEST_MODEL_PATH");
  if (vdir == nullptr || naf == nullptr || dd == nullptr) {
    std::printf("[pixal3d] views / NAF / DINOv3 unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  std::string err;
  MetalDinov3::Config dc;
  ASSERT_TRUE(MetalDinov3::config_from_dir(dd, &dc, &err));
  auto dino = MetalDinov3::load(open_weight_set(dd, nullptr), mc, dc, &err);
  ASSERT_TRUE(dino != nullptr);
  auto cond = MetalPixal3dCondition::load(open_weight_set(naf, nullptr), mc,
                                          &err);
  if (cond == nullptr) { std::printf("[pixal3d] %s\n", err.c_str()); }
  ASSERT_TRUE(cond != nullptr);
  if (dino == nullptr || cond == nullptr) { return; }
  EXPECT_TRUE(cond->held_bytes() == MetalPixal3dCondition::weight_bytes());
  for (const char* sub : {"cond-ss", "cond-shape512", "cond-shape1024"}) {
    Golden g(sub);
    if (!g.ok) { std::printf("[pixal3d] golden %s unset\n", sub); continue; }
    const int V = (int)g.info("views"), size = (int)g.info("size");
    const int grid = (int)g.info("grid"), target = (int)g.info("target");
    std::vector<MetalPixal3dCondition::View> views;
    float ms = 1;
    ASSERT_TRUE(read_views_(vdir, V, &views, &ms));
    // The pictures as to_cond_tensor makes them.
    const auto imgs = g.get<float>("images");
    double worst = 0;
    for (int v = 0; v < V; ++v) {
      const auto p = MetalPixal3dCondition::picture(views[(std::size_t)v],
                                                    size);
      const std::size_t m = p.size();
      for (std::size_t i = 0; i < m; ++i) {
        worst = std::max(worst, (double)std::fabs(p[i] - imgs[v * m + i]));
      }
    }
    std::printf("[pixal3d] %s pictures: worst %.3g\n", sub, worst);
    EXPECT_TRUE(worst < 1e-6);
    // The relative cameras and a view's points.
    const auto calc = MetalPixal3dCondition::relative_cameras(views);
    const auto want_c = g.get<float>("calc");
    double cw = 0;
    for (int v = 0; v < V; ++v) {
      for (int i = 0; i < 16; ++i) {
        cw = std::max(cw, (double)std::fabs(calc[(std::size_t)v][i] -
                                            want_c[v * 16 + i]));
      }
    }
    EXPECT_TRUE(cw < 1e-5);
    const auto xyz = g.get<std::int32_t>("coords");
    const auto ip = MetalPixal3dCondition::project(
        calc[0], views[0].fov, ms, grid, size, xyz);
    const auto want_ip = g.get<float>("ipts0");
    double pw = 0;
    for (std::size_t i = 0; i < ip.size(); ++i) {
      pw = std::max(pw, (double)std::fabs(ip[i] - want_ip[i]));
    }
    std::printf("[pixal3d] %s cameras %.3g, points %.3g px\n", sub, cw, pw);
    EXPECT_TRUE(pw < 1e-3);
    ASSERT_TRUE(cond->set_views(views, ms, &err));
    std::vector<float> glob, proj;
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = cond->encode(*dino, size, &err);
    // The condition's device growth within its booking (the encode is
    // DINOv3's, booked apart).
    const std::size_t grew = device_growth_(mc, [&] {
      ok = ok && cond->condition(size, grid, target, xyz, &glob, &proj,
                                 &err);
    });
    const std::uint64_t booked = MetalPixal3dCondition::scratch_bytes(
        size, target, (std::uint64_t)(xyz.size() / 3));
    std::printf("[pixal3d] %s condition grew %.2f MB, booked %.2f MB\n",
                sub, grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(grew <= booked);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
    if (!ok) { std::printf("[pixal3d] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    const auto wg = g.get<float>("global"), wp = g.get<float>("proj");
    const auto bg = g.get<float>("ref_global"), bp = g.get<float>("ref_proj");
    ASSERT_TRUE(proj.size() == wp.size() && glob.size() == wg.size());
    if (proj.size() != wp.size()) { continue; }
    const double eg = rel_(glob.data(), wg.data(), wg.size());
    const double ep = rel_(proj.data(), wp.data(), wp.size());
    const double bgr = rel_(bg.data(), wg.data(), wg.size());
    const double bpr = rel_(bp.data(), wp.data(), wp.size());
    // The halves apart: the patch map's and NAF's.
    const std::size_t C = target ? 2048 : 1024, N = xyz.size() / 3;
    double hr = 0;
    if (target) {
      double num = 0, den = 0;
      for (std::size_t n = 0; n < N; ++n) {
        for (std::size_t c = 1024; c < 2048; ++c) {
          const double d = (double)proj[n * C + c] - wp[n * C + c];
          num += d * d;
          den += (double)wp[n * C + c] * wp[n * C + c];
        }
      }
      hr = std::sqrt(num / den);
    }
    std::printf("[pixal3d] %s V=%d: global %.4g (ref bf16 %.4g), proj %.4g "
                "(ref bf16 %.4g; NAF half %.4g), %zu points, %.2f s\n", sub,
                V, eg, bgr, ep, bpr, hr, N, s);
    EXPECT_TRUE(eg < 1.5 * bgr);
    EXPECT_TRUE(ep < 1.5 * bpr);
  }
  // The host side of a run's condition (host_bytes): every view encoded at
  // both sizes, then the widest condition (1024, NAF to 1024), its
  // features handed back -- against the heap's peak growth.
  {
    Golden g("cond-shape1024");
    if (!g.ok) { return; }
    std::vector<MetalPixal3dCondition::View> views;
    float ms = 1;
    ASSERT_TRUE(read_views_(vdir, 0, &views, &ms));
    const int V = (int)views.size();
    ASSERT_TRUE(cond->set_views(std::move(views), ms, &err));
    const auto xyz = g.get<std::int32_t>("coords");
    const std::uint64_t N = xyz.size() / 3;
    const std::uint64_t booked = MetalPixal3dCondition::host_bytes(V, N);
    std::vector<float> glob, proj;
    test::CachedBlockDrain drain({(std::size_t)1024 * 1024 * 12,
                                  (std::size_t)N * 2048 * 4,
                                  (std::size_t)4101 * 1024 * 4});
    bool ok = true;
    const std::size_t grew = test::heap_peak_growth([&] {
      ok = cond->encode(*dino, 512, &err) && cond->encode(*dino, 1024, &err) &&
           cond->condition(1024, (int)g.info("grid"), 1024, xyz, &glob,
                           &proj, &err);
    });
    if (!ok) { std::printf("[pixal3d] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    std::printf("[pixal3d] host: %d views, %llu points: heap grew %.2f MB, "
                "booked %.2f MB\n", V, (unsigned long long)N,
                grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(grew <= booked);
  }
}

TEST(pixal3d, the_cascade_quantizes_as_the_reference)
{
  Golden g("quant");
  if (!g.ok) { std::printf("[pixal3d] golden quant unset\n"); return; }
  const auto hr = g.get<std::int32_t>("hr");
  for (int res : {1024, 1152, 1280, 1408, 1536}) {
    const auto want = g.get<std::int32_t>("q" + std::to_string(res));
    const auto got = Trellis2::cascade_coords(hr, res, true);
    std::printf("[pixal3d] quant %d: %zu voxels (reference %zu)\n", res,
                got.size() / 3, want.size() / 3);
    EXPECT_TRUE(got == want);
  }
}

// THE CASCADE on the views (VPIPE_PIXAL3D_E2E): a mesh comes out at the
// 1024 cascade, every model's FLOPs counted, and the device never grows
// past what run_bytes books for its structure (a few steps a stage: the
// steps move the time, not the working set). texture: none keeps it short
// unless VPIPE_PIXAL3D_TEXTURE=1.
TEST(pixal3d, the_views_become_a_mesh)
{
  const char* root = std::getenv("VPIPE_PIXAL3D_TEST_MODEL_PATH");
  const char* vdir = std::getenv("VPIPE_PIXAL3D_VIEWS");
  if (root == nullptr || vdir == nullptr ||
      std::getenv("VPIPE_PIXAL3D_E2E") == nullptr) {
    std::printf("[pixal3d] VPIPE_PIXAL3D_E2E unset\n");
    return;
  }
  auto env = [](const char* k) {
    const char* v = std::getenv(k);
    return std::string(v != nullptr ? v : "");
  };
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  Trellis2::Paths paths;
  std::string err;
  const bool rok = Trellis2::resolve(root, "",
                                     env("VPIPE_DINOV3_TEST_MODEL_PATH"),
                                     &paths, &err,
                                     env("VPIPE_NAF_TEST_MODEL_PATH"));
  if (!rok) { std::printf("[pixal3d] %s\n", err.c_str()); }
  ASSERT_TRUE(rok && paths.pixal3d);
  auto t = Trellis2::open(paths, mc, nullptr, &err);
  ASSERT_TRUE(t != nullptr);
  if (t == nullptr) { return; }
  Trellis2::Options o = t->defaults();
  EXPECT_TRUE(o.pipeline == "1536_cascade");   // pipeline_mv.json's
  // VPIPE_PIXAL3D_PIPELINE: 1024_cascade by default (minutes on an M4).
  o.pipeline = env("VPIPE_PIXAL3D_PIPELINE").empty()
                   ? "1024_cascade"
                   : env("VPIPE_PIXAL3D_PIPELINE");
  const int steps = std::getenv("VPIPE_PIXAL3D_STEPS") != nullptr
                        ? std::atoi(std::getenv("VPIPE_PIXAL3D_STEPS"))
                        : 3;
  o.ss.steps = o.shape.steps = o.tex.steps = steps;
  o.texture = std::getenv("VPIPE_PIXAL3D_TEXTURE") != nullptr;
  // VPIPE_PIXAL3D_I8_TIER (0..3) / VPIPE_PIXAL3D_SAGE (1 QK, 2 + P*V):
  // the flow models' accelerated modes (matrix cores).
  if (!env("VPIPE_PIXAL3D_I8_TIER").empty()) {
    o.i8_tier = std::atoi(env("VPIPE_PIXAL3D_I8_TIER").c_str());
  }
  if (!env("VPIPE_PIXAL3D_SAGE").empty()) {
    o.sage = std::atoi(env("VPIPE_PIXAL3D_SAGE").c_str());
  }
  std::vector<MetalPixal3dCondition::View> views;
  float ms = 1;
  ASSERT_TRUE(read_views_(vdir, 0, &views, &ms));
  // A picture-taking run is refused on Pixal3D, and the other way round.
  Trellis2::Result r;
  std::vector<std::uint8_t> px(4 * 64 * 64, 255);
  EXPECT_TRUE(!t->run(px.data(), 64, 64, o, &r, &err));
  const int V = (int)views.size();
  std::size_t tokens = 0;
  o.structure = [&](std::size_t n) { tokens = n; };
  bool ok = false;
  const auto t0 = std::chrono::steady_clock::now();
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
  const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
  ok = t->run_views(std::move(views), ms, o, &r, &err);
  const double meter =
      (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops);
  done.store(true);
  sampler.join();
  if (!ok) { std::printf("[pixal3d] %s\n", err.c_str()); }
  ASSERT_TRUE(ok);
  if (!ok) { return; }
  const double s = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0).count();
  const std::size_t grew = peak.load() > base ? peak.load() - base : 0;
  const std::uint64_t booked =
      Trellis2::run_bytes(tokens, o.texture, o.i8_tier, o.autotune, o.sage,
                          V);
  std::printf("[pixal3d] %zu vertices, %zu triangles at %d^3 (%zu tokens), "
              "%d views, %d steps, %.1f s, %.1f TFLOP; device grew %.0f MB, "
              "booked %.0f MB\n", r.mesh.positions.size() / 3,
              r.mesh.indices.size() / 3, r.resolution, r.tokens, V, steps, s,
              r.flops / 1e12, grew / 1048576.0, booked / 1048576.0);
  for (const auto& ph : r.phases) {
    std::printf("[pixal3d]   %-10s %7.1f s %9.2f TFLOP\n", ph.name,
                ph.seconds, ph.flops / 1e12);
  }
  EXPECT_TRUE(r.resolution ==
              (o.pipeline == "1536_cascade" ? 1536
               : o.pipeline == "512" ? 512 : 1024));
  EXPECT_TRUE(r.mesh.indices.size() > 3000);
  // Counted == the phases' sum == credited to the meter.
  double sum = 0;
  for (const auto& ph : r.phases) { sum += ph.flops; }
  std::printf("[pixal3d] counted %.4f TFLOP, phases %.4f, meter %.4f\n",
              r.flops / 1e12, sum / 1e12, meter / 1e12);
  EXPECT_TRUE(r.flops > 0);
  EXPECT_TRUE(std::fabs(sum - r.flops) <= 1e-9 * r.flops);
  EXPECT_TRUE(std::fabs(meter - r.flops) <= 1e-6 * r.flops);
  EXPECT_TRUE(grew <= booked);
}
