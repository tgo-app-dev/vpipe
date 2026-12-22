// TRELLIS.2 (microsoft/TRELLIS.2, MIT) against tools/dump_trellis2_golden.py:
// a restatement of the reference in fp32 is the truth, the reference's own
// precision (flow models bf16, decoders fp16) the bar.
//
// VPIPE_TRELLIS2_GOLDEN     the dumper's --out root (guide/, ssdec/, sdec/,
//                           dit-*/)
// VPIPE_TRELLIS2_TEST_MODEL_PATH   microsoft/TRELLIS.2-4B (pipeline.json,
//                           ckpts/)
// VPIPE_TRELLIS2_SS_DEC     microsoft/TRELLIS-image-large (its ckpts/
//                           ss_dec_conv3d_16l8_fp16)

#include "minitest.h"

#include "common/perf-flops.h"
#include <algorithm>

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "generative-models/trellis2/metal-trellis2-decoder.h"
#include "generative-models/trellis2/metal-trellis2-dit.h"
#include "generative-models/trellis2/metal-dinov3.h"
#include "generative-models/trellis2/trellis2-pipeline.h"
#include "stages/mesh/gltf-io.h"
#include "stages/mesh/mesh-format.h"
#include "generative-models/trellis2/trellis2-voxels.h"
#include "generative-models/weight-set.h"

#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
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
    const char* root = std::getenv("VPIPE_TRELLIS2_GOLDEN");
    if (root == nullptr) { return; }
    dir = fs::path(root) / sub;
    std::ifstream f(dir / "meta.json");
    if (!f) { return; }
    std::stringstream ss;
    ss << f.rdbuf();
    meta = FlexData::from_json(ss.str());
    ok = meta.is_object();
  }
  bool has(const std::string& n) const
  {
    return meta.as_object().contains(n);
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

const char*
env_(const char* k)
{
  return std::getenv(k);
}

std::string
env_or_empty_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr ? v : "";
}

}  // namespace

TEST(trellis2, the_sampler_is_the_references)
{
  Golden g("guide");
  if (!g.ok) { std::printf("[trellis2] golden unset\n"); return; }
  for (const auto& [steps, r] : {std::pair{12, 5.0}, std::pair{12, 3.0},
                                 std::pair{7, 1.0}}) {
    char nm[64];
    std::snprintf(nm, sizeof nm, "sched_%d_%g", steps, r);
    const auto want = g.get<float>(nm);
    const auto got = trellis2::schedule(steps, r);
    ASSERT_TRUE(want.size() == got.size());
    double worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      worst = std::max(worst, std::fabs(got[i] - (double)want[i]));
    }
    EXPECT_TRUE(worst < 1e-6);
  }
  const auto xt = g.get<float>("x_t");
  const auto pp = g.get<float>("pred_pos");
  const auto pn = g.get<float>("pred_neg");
  struct C { float t, s, r; const char* n; };
  for (const C& c : {C{0.8f, 7.5f, 0.7f, "guided_0.8_7.5_0.7"},
                     C{0.9f, 7.5f, 0.0f, "guided_0.9_7.5_0"},
                     C{0.7f, 3.0f, 0.5f, "guided_0.7_3_0.5"}}) {
    trellis2::Guidance gd;
    gd.strength = c.s;
    gd.rescale = c.r;
    std::vector<float> p = pp;
    trellis2::guide(gd, c.t, xt.data(), p.data(), pn.data(), p.size());
    const auto want = g.get<float>(c.n);
    const double e = rel_(p.data(), want.data(), p.size());
    std::printf("[trellis2] %s: %.3g\n", c.n, e);
    EXPECT_TRUE(e < 1e-5);
  }
}

TEST(trellis2, the_dual_grid_mesh_is_the_references)
{
  Golden g("sdec");
  if (!g.ok) { std::printf("[trellis2] golden unset\n"); return; }
  const auto xyz = g.get<std::int32_t>("level4");
  const auto f = g.get<float>("shape_out");
  const auto wv = g.get<float>("mesh_vertices");
  const auto wf = g.get<std::int32_t>("mesh_faces");
  const auto m = trellis2::dual_grid_mesh(xyz, f.data(), 256);
  EXPECT_TRUE(m.positions.size() == wv.size());
  EXPECT_TRUE(rel_(m.positions.data(), wv.data(), wv.size()) < 1e-6);
  // Faces: the same set in the same order (one quad per edge, voxel order).
  bool same = m.indices.size() == wf.size();
  for (std::size_t i = 0; same && i < wf.size(); ++i) {
    same = m.indices[i] == (std::uint32_t)wf[i];
  }
  std::printf("[trellis2] mesh %zu vertices, %zu triangles (golden %zu)\n",
              m.positions.size() / 3, m.indices.size() / 3, wf.size() / 3);
  EXPECT_TRUE(same);
  // Made afresh (a copy would come at its size whatever compact does).
  auto c = trellis2::dual_grid_mesh(xyz, f.data(), 256);
  trellis2::compact(&c);
  std::printf("[trellis2] compacted: %zu vertices\n", c.positions.size() / 3);
  EXPECT_TRUE(c.indices.size() == m.indices.size());
  // Handed to the export at their size (generate-mesh books it so).
  EXPECT_TRUE(c.indices.capacity() == c.indices.size());
  EXPECT_TRUE(c.positions.capacity() == c.positions.size());
}

TEST(trellis2, the_decoders_are_the_references)
{
  Golden g("sdec");
  const char* root = env_("VPIPE_TRELLIS2_TEST_MODEL_PATH");
  if (!g.ok || root == nullptr) {
    std::printf("[trellis2] golden / model unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  const auto xyz = g.get<std::int32_t>("coords");
  std::vector<std::vector<std::uint8_t>> subs;
  for (int i = 0; i < 4; ++i) {
    subs.push_back(g.get<std::uint8_t>("sub" + std::to_string(i)));
  }
  for (const char* which : {"shape", "tex"}) {
    const std::string file =
        (fs::path(root) / "ckpts" /
         (std::string(which) + "_dec_next_dc_f16c32_fp16.safetensors"))
            .string();
    MetalTrellis2Decoder::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalTrellis2Decoder::config_from_file(file, &cfg, &err));
    auto dec = MetalTrellis2Decoder::load(open_weight_set(file, nullptr),
                                          mc, cfg, &err);
    if (dec == nullptr) { std::printf("[trellis2] %s\n", err.c_str()); }
    ASSERT_TRUE(dec != nullptr);
    if (dec == nullptr) { return; }
    const auto lat = g.get<float>(std::string(which) + "_lat");
    MetalTrellis2Decoder::Result r;
    // The truth's subdivisions forced (the bar's own run flips some).
    EXPECT_TRUE(dec->decode(xyz, lat, &subs, 0, &r, &err));
    if (!err.empty()) { std::printf("[trellis2] %s\n", err.c_str()); }
    const auto want = g.get<float>(std::string(which) + "_out");
    const auto bar = g.get<float>(std::string(which) + "_out_ref");
    ASSERT_TRUE(r.feats.size() == want.size());
    if (r.feats.size() != want.size()) { continue; }
    const double e = rel_(r.feats.data(), want.data(), want.size());
    const double eb = rel_(bar.data(), want.data(), want.size());
    std::printf("[trellis2] %s decoder: %.4g from fp32 (ref fp16 %.4g), "
                "%zu voxels, %.2f GFLOP, held %.1f MB\n",
                which, e, eb, r.xyz.size() / 3, dec->flops_counted() / 1e9,
                dec->held_bytes() / 1048576.0);
    EXPECT_TRUE(e < 1.5 * eb);
    // On the matrix cores where the GPU has them.
    std::printf("[trellis2] %s decoder convs on the matrix cores: %ld\n",
                which, dec->nax_convs());
    EXPECT_TRUE(dec->conv_on_matrix_cores() ==
                (mc->supports_matrix_cores() &&
                 std::getenv("VPIPE_TRELLIS2_NO_NAX_CONV") == nullptr));
    EXPECT_TRUE(!dec->conv_on_matrix_cores() || dec->nax_convs() > 0);
    EXPECT_TRUE(r.xyz == g.get<std::int32_t>("level4"));
    if (std::string(which) == "shape") {
      // Free: its own subdivisions, against the truth's.
      MetalTrellis2Decoder::Result fr;
      EXPECT_TRUE(dec->decode(xyz, lat, nullptr, 0, &fr, &err));
      // Level 0 alone compares cell for cell: a flip there moves every
      // later level's voxels.
      int flips = 0;
      for (std::size_t k = 0; k < subs[0].size(); ++k) {
        flips += fr.subs[0][k] != subs[0][k];
      }
      std::printf("[trellis2] shape decoder free: %d of %zu level-0 cells "
                  "flipped (the reference's fp16: 1)\n", flips,
                  subs[0].size());
      EXPECT_TRUE(flips <= 4);
      // Upsampling only: the voxels of level 4, no features.
      MetalTrellis2Decoder::Result up;
      EXPECT_TRUE(dec->decode(xyz, lat, &subs, 4, &up, &err));
      EXPECT_TRUE(up.feats.empty() &&
                  up.xyz == g.get<std::int32_t>("level4"));
      MetalTrellis2Decoder::Result up2;
      EXPECT_TRUE(dec->decode(xyz, lat, &subs, 2, &up2, &err));
      EXPECT_TRUE(up2.feats.empty() &&
                  up2.xyz == g.get<std::int32_t>("level2"));
    }
  }
}

TEST(trellis2, the_sparse_structure_decoder_is_the_references)
{
  Golden g("ssdec");
  const char* root = env_("VPIPE_TRELLIS2_SS_DEC");
  if (!g.ok || root == nullptr) {
    std::printf("[trellis2] golden / model unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  const std::string file = (fs::path(root) / "ckpts" /
                            "ss_dec_conv3d_16l8_fp16.safetensors")
                               .string();
  MetalTrellis2Decoder::Config cfg;
  std::string err;
  ASSERT_TRUE(MetalTrellis2Decoder::config_from_file(file, &cfg, &err));
  auto dec = MetalTrellis2Decoder::load(open_weight_set(file, nullptr),
                                        mc, cfg, &err);
  if (dec == nullptr) { std::printf("[trellis2] %s\n", err.c_str()); }
  ASSERT_TRUE(dec != nullptr);
  if (dec == nullptr) { return; }
  std::vector<float> logits;
  EXPECT_TRUE(dec->decode_ss(g.get<float>("z"), &logits, &err));
  const auto want = g.get<float>("logits");
  const auto bar = g.get<float>("logits_ref");
  ASSERT_TRUE(logits.size() == want.size());
  if (logits.size() != want.size()) { return; }
  const double e = rel_(logits.data(), want.data(), want.size());
  const double eb = rel_(bar.data(), want.data(), want.size());
  std::printf("[trellis2] ss decoder: %.4g from fp32 (ref fp16 %.4g), "
              "%.2f GFLOP, %ld convs on the matrix cores\n", e, eb,
              dec->flops_counted() / 1e9, dec->nax_convs());
  EXPECT_TRUE(!dec->conv_on_matrix_cores() || dec->nax_convs() > 0);
  // The input and output convs are fp16 here, f32 in the reference.
  EXPECT_TRUE(e < 3.0 * eb + 1e-4);
}

TEST(trellis2, the_flow_models_are_the_references)
{
  const char* root = env_("VPIPE_TRELLIS2_TEST_MODEL_PATH");
  if (root == nullptr) { std::printf("[trellis2] model unset\n"); return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  struct C { const char* sub; const char* file; };
  for (const C& c : {C{"dit-ss", "ss_flow_img_dit_1_3B_64_bf16"},
                     C{"dit-tex512",
                       "slat_flow_imgshape2tex_dit_1_3B_512_bf16"}}) {
    Golden g(c.sub);
    if (!g.ok) { std::printf("[trellis2] golden %s unset\n", c.sub); continue; }
    const std::string file =
        (fs::path(root) / "ckpts" / (std::string(c.file) + ".safetensors"))
            .string();
    MetalTrellis2Dit::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalTrellis2Dit::config_from_file(file, &cfg, &err));
    auto dit = MetalTrellis2Dit::load(open_weight_set(file, nullptr), mc, cfg,
                                      &err);
    if (dit == nullptr) { std::printf("[trellis2] %s\n", err.c_str()); }
    ASSERT_TRUE(dit != nullptr);
    if (dit == nullptr) { return; }
    const auto xyz = g.get<std::int32_t>("coords");
    const auto x = g.get<float>("x");
    const auto cond = g.get<float>("cond");
    ASSERT_TRUE(dit->set_cond(cond, (int)(cond.size() / 1024), &err));
    const double t = g.info("t");
    for (const char* tag : {"pos", "neg"}) {
      std::vector<float> v;
      const auto t0 = std::chrono::steady_clock::now();
      EXPECT_TRUE(dit->forward(x, xyz, t, std::string(tag) == "neg", &v,
                               &err));
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      if (!err.empty()) { std::printf("[trellis2] %s\n", err.c_str()); }
      const auto want = g.get<float>(std::string("v_") + tag);
      const auto bar = g.get<float>(std::string("vref_") + tag);
      ASSERT_TRUE(v.size() == want.size());
      if (v.size() != want.size()) { continue; }
      const double e = rel_(v.data(), want.data(), want.size());
      const double eb = rel_(bar.data(), want.data(), want.size());
      std::printf("[trellis2] %s %s: %.4g from fp32 (ref bf16 %.4g), %zu "
                  "tokens, %.0f ms\n", c.sub, tag, e, eb, xyz.size() / 3, ms);
      EXPECT_TRUE(e < 1.5 * eb);
    }
  }
}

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

// THE ACCELERATED MODES on the matrix cores (an M5; a skip elsewhere):
// each int8 GEMM tier and SageAttention's int8 QK / P*V on both flow
// goldens, held to the reference's bf16 distance from fp32 (the int8 arms
// at a gross bar: their error is the tier's), engaged, the load held at
// weight_bytes and a forward's device growth under scratch_bytes.
// VPIPE_TRELLIS2_ACCEL_ARMS picks arms ("none,accurate,fast,token,
// token_plain,sage,pv8,token+pv8" the default). The texture golden's 1500
// tokens are under Sage's 4096-row line: the test lowers it to 1024
// (VPIPE_RELAYVSR_XSAGE_MIN_ROWS), as a real run's 18k never needs.
TEST(trellis2, the_flow_models_take_the_accelerated_modes)
{
  const char* root = env_("VPIPE_TRELLIS2_TEST_MODEL_PATH");
  if (root == nullptr) { std::printf("[trellis2] model unset\n"); return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("[trellis2] no matrix cores: the accelerated modes are "
                "declined here\n");
    return;
  }
  setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "1024", 1);
  const std::string arms_s =
      env_("VPIPE_TRELLIS2_ACCEL_ARMS") != nullptr
          ? env_("VPIPE_TRELLIS2_ACCEL_ARMS")
          : "none,accurate,fast,token,token_plain,sage,pv8,token+pv8";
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
      const std::string t = a.substr(0, a.find('+'));
      r.tier = t == "accurate" ? 0 : t == "fast" ? 1 : t == "token" ? 2
               : t == "token_plain" ? 3 : -1;
      if (a.find("pv8") != std::string::npos) {
        r.sage = 2;
      } else if (a.find("sage") != std::string::npos) {
        r.sage = 1;
      }
      arms.push_back(r);
    }
  }
  struct C { const char* sub; const char* file; };
  for (const C& c : {C{"dit-ss", "ss_flow_img_dit_1_3B_64_bf16"},
                     C{"dit-tex512",
                       "slat_flow_imgshape2tex_dit_1_3B_512_bf16"}}) {
    Golden g(c.sub);
    if (!g.ok) { std::printf("[trellis2] golden %s unset\n", c.sub); continue; }
    const std::string file =
        (fs::path(root) / "ckpts" / (std::string(c.file) + ".safetensors"))
            .string();
    const auto xyz = g.get<std::int32_t>("coords");
    const auto x = g.get<float>("x");
    const auto cond = g.get<float>("cond");
    const int n = (int)(xyz.size() / 3), ct = (int)(cond.size() / 1024);
    const double t = g.info("t");
    for (const Arm& a : arms) {
      MetalTrellis2Dit::Config cfg;
      std::string err;
      ASSERT_TRUE(MetalTrellis2Dit::config_from_file(file, &cfg, &err));
      cfg.i8_tier = a.tier;
      cfg.sage = a.sage;
      cfg.autotune = false;
      std::unique_ptr<MetalTrellis2Dit> dit;
      const std::size_t load_grew = device_growth_(mc, [&] {
        dit = MetalTrellis2Dit::load(open_weight_set(file, nullptr), mc, cfg,
                                     &err);
      });
      if (dit == nullptr) { std::printf("[trellis2] %s\n", err.c_str()); }
      ASSERT_TRUE(dit != nullptr);
      if (dit == nullptr) { return; }
      const std::uint64_t held = dit->held_bytes();
      const std::uint64_t booked = MetalTrellis2Dit::weight_bytes(cfg);
      ASSERT_TRUE(dit->set_cond(cond, ct, &err));
      const std::uint64_t scratch =
          MetalTrellis2Dit::scratch_bytes(cfg, (std::uint64_t)n,
                                          (std::uint64_t)ct);
      for (const char* tag : {"pos", "neg"}) {
        const bool neg = std::string(tag) == "neg";
        std::vector<float> v;
        const long i8_0 = dit->i8_gemms();
        const long s0 = dit->sage_calls(1) + dit->sage_calls(2);
        const std::size_t grew = device_growth_(mc, [&] {
          EXPECT_TRUE(dit->forward(x, xyz, t, neg, &v, &err));
        });
        if (!err.empty()) { std::printf("[trellis2] %s\n", err.c_str()); }
        const auto want = g.get<float>(std::string("v_") + tag);
        const auto bar = g.get<float>(std::string("vref_") + tag);
        ASSERT_TRUE(v.size() == want.size());
        if (v.size() != want.size()) { continue; }
        const double e = rel_(v.data(), want.data(), want.size());
        const double eb = rel_(bar.data(), want.data(), want.size());
        const long i8 = dit->i8_gemms() - i8_0;
        const long sg = dit->sage_calls(1) + dit->sage_calls(2) - s0;
        std::printf("[trellis2] %s %-14s %s: %.4g from fp32 = %.2fx the ref "
                    "bf16; int8 GEMMs %ld, Sage %ld; held %.1f / booked %.1f "
                    "MB (load grew %.1f); forward grew %.1f / booked %.1f "
                    "MB\n", c.sub, a.name.c_str(), tag, e, e / eb, i8, sg,
                    held / 1048576.0, booked / 1048576.0,
                    load_grew / 1048576.0, grew / 1048576.0,
                    scratch / 1048576.0);
        // bf16 / Sage: the reference's precision. int8: a gross bar --
        // token_plain (unrotated) widest.
        const double bar_x = a.tier < 0 ? (a.sage == 0 ? 1.5 : 3.0)
                             : a.tier == 3 ? 12.0 : 6.0;
        EXPECT_TRUE(e < bar_x * eb);
        // Engaged: every block's six projections a forward; Sage on the
        // self-attention, and the cross one but the zero condition's.
        if (a.tier >= 0) { EXPECT_TRUE(i8 == 6L * cfg.blocks); }
        if (a.tier < 0) { EXPECT_TRUE(i8 == 0); }
        if (a.sage > 0) {
          EXPECT_TRUE(sg == (neg ? 1L : 2L) * cfg.blocks);
        } else {
          EXPECT_TRUE(sg == 0);
        }
        if (!neg) { EXPECT_TRUE(grew <= scratch + (4u << 20)); }
      }
      if (held != booked) {
        std::printf("[trellis2]   held %llu, booked %llu bytes\n",
                    (unsigned long long)held, (unsigned long long)booked);
      }
      EXPECT_TRUE(held == booked);
    }
  }
  unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS");
}

// VPIPE_DINOV3_TEST_MODEL_PATH: facebook/dinov3-vitl16-pretrain-lvd1689m.
TEST(trellis2, the_image_encoder_is_the_references)
{
  const char* dir = env_("VPIPE_DINOV3_TEST_MODEL_PATH");
  if (dir == nullptr) { std::printf("[trellis2] dinov3 unset\n"); return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  MetalDinov3::Config cfg;
  std::string err;
  ASSERT_TRUE(MetalDinov3::config_from_dir(dir, &cfg, &err));
  auto enc = MetalDinov3::load(open_weight_set(dir, nullptr), mc, cfg, &err);
  if (enc == nullptr) { std::printf("[trellis2] %s\n", err.c_str()); }
  ASSERT_TRUE(enc != nullptr);
  if (enc == nullptr) { return; }
  for (const char* sub : {"dino-512", "dino-1024"}) {
    Golden g(sub);
    if (!g.ok) { continue; }
    const int size = (int)g.info("size");
    std::vector<float> f;
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_TRUE(enc->features(g.get<float>("pixels"), size, &f, &err));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    const auto want = g.get<float>("feat");
    const auto bar = g.get<float>("feat_ref");
    ASSERT_TRUE(f.size() == want.size());
    if (f.size() != want.size()) { continue; }
    const double e = rel_(f.data(), want.data(), want.size());
    const double eb = rel_(bar.data(), want.data(), want.size());
    std::printf("[trellis2] dinov3 %d: %.4g from fp32 (ref bf16 %.4g), "
                "%.0f ms, held %.1f MB\n", size, e, eb, ms,
                enc->held_bytes() / 1048576.0);
    EXPECT_TRUE(e < 1.5 * eb);
  }
}

TEST(trellis2, the_picture_is_cropped_as_the_reference_crops_it)
{
  for (const char* sub : {"prep-boar", "prep-tank"}) {
    Golden g(sub);
    if (!g.ok) { std::printf("[trellis2] golden %s unset\n", sub); continue; }
    const auto rgba = g.get<std::uint8_t>("rgba");
    const FlexData sh = g.meta.as_object().at("rgba").as_object().at("shape");
    const int h = (int)sh.as_array()[1].as_int(0);
    const int w = (int)sh.as_array()[2].as_int(0);
    std::vector<std::uint8_t> rgb;
    int side = 0;
    std::string err;
    ASSERT_TRUE(Trellis2::preprocess(rgba.data(), h, w, &rgb, &side, &err));
    const auto want = g.get<std::uint8_t>("crop");
    std::size_t off = 0;
    for (std::size_t i = 0; i < want.size() && i < rgb.size(); ++i) {
      off += rgb[i] != want[i];
    }
    std::printf("[trellis2] %s: %dx%d -> %d, %zu of %zu bytes off\n", sub,
                w, h, side, off, want.size());
    EXPECT_TRUE(rgb.size() == want.size() && off == 0);
    for (int sz : {512, 1024}) {
      const auto px = Trellis2::dino_pixels(rgb, side, sz);
      const auto wp = g.get<float>("pixels" + std::to_string(sz));
      EXPECT_TRUE(px.size() == wp.size() &&
                  rel_(px.data(), wp.data(), wp.size()) < 1e-6);
    }
  }
  // No transparency: refused by name.
  std::vector<std::uint8_t> opaque(4 * 8 * 8, 255);
  std::vector<std::uint8_t> rgb;
  int side = 0;
  std::string err;
  EXPECT_TRUE(!Trellis2::preprocess(opaque.data(), 8, 8, &rgb, &side, &err) &&
              err.find("transparency") != std::string::npos);
}

// The whole cascade on the boar; VPIPE_TRELLIS2_OUT=<dir> writes its GLB.
// VPIPE_TRELLIS2_PICTURE: the prep golden to run (prep-boar, the
// default; prep-tank). VPIPE_TRELLIS2_ACCEL: the flow models' accelerated
// modes, an arm as the_flow_models_take_the_accelerated_modes spells them
// (accurate | fast | token | token_plain, + sage | + pv8).
TEST(trellis2, a_picture_becomes_a_textured_mesh)
{
  Golden g(env_("VPIPE_TRELLIS2_PICTURE") != nullptr
               ? env_("VPIPE_TRELLIS2_PICTURE")
               : "prep-boar");
  const char* root = env_("VPIPE_TRELLIS2_TEST_MODEL_PATH");
  if (!g.ok || root == nullptr || env_("VPIPE_TRELLIS2_E2E") == nullptr) {
    std::printf("[trellis2] VPIPE_TRELLIS2_E2E unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  Trellis2::Paths paths;
  std::string err;
  ASSERT_TRUE(Trellis2::resolve(root, env_or_empty_("VPIPE_TRELLIS2_SS_DEC"),
                                env_or_empty_("VPIPE_DINOV3_TEST_MODEL_PATH"),
                                &paths, &err));
  if (!err.empty()) { std::printf("[trellis2] %s\n", err.c_str()); }
  auto t = Trellis2::open(paths, mc, nullptr, &err);
  ASSERT_TRUE(t != nullptr);
  if (t == nullptr) { return; }
  Trellis2::Options o = t->defaults();
  if (const char* p = env_("VPIPE_TRELLIS2_PIPELINE")) { o.pipeline = p; }
  if (const char* a = env_("VPIPE_TRELLIS2_ACCEL")) {
    const std::string arm = a;
    const std::string tier = arm.substr(0, arm.find('+'));
    o.i8_tier = tier == "accurate" ? 0 : tier == "fast" ? 1
                : tier == "token" ? 2 : tier == "token_plain" ? 3 : -1;
    o.sage = arm.find("pv8") != std::string::npos    ? 2
             : arm.find("sage") != std::string::npos ? 1
                                                     : 0;
    if (!mc->supports_matrix_cores()) { o.i8_tier = -1; o.sage = 0; }
  }
  const auto rgba = g.get<std::uint8_t>("rgba");
  const FlexData sh = g.meta.as_object().at("rgba").as_object().at("shape");
  const int h = (int)sh.as_array()[1].as_int(0);
  const int w = (int)sh.as_array()[2].as_int(0);
  Trellis2::Result r;
  const auto t0 = std::chrono::steady_clock::now();
  double last = -1;
  const bool ok = t->run(rgba.data(), h, w, o, &r, &err,
                         [&](double f, const char* what) {
                           if (f - last >= 0.05 || f >= 1.0) {
                             last = f;
                             std::printf("[trellis2] %3.0f%% %s (%.1f s)\n",
                                         f * 100, what,
                                         std::chrono::duration<double>(
                                             std::chrono::steady_clock::now()
                                             - t0).count());
                           }
                         });
  if (!ok) { std::printf("[trellis2] %s\n", err.c_str()); }
  ASSERT_TRUE(ok);
  if (!ok) { return; }
  const double s = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0).count();
  std::printf("[trellis2] %zu vertices, %zu triangles at %d^3 (%zu tokens) "
              "in %.1f s, %.1f TFLOP\n", r.mesh.positions.size() / 3,
              r.mesh.indices.size() / 3, r.resolution, r.tokens, s,
              r.flops / 1e12);
  for (const auto& ph : r.phases) {
    std::printf("[trellis2]   %-10s %7.1f s %9.2f TFLOP %6.2f TFLOP/s\n",
                ph.name, ph.seconds, ph.flops / 1e12,
                ph.seconds > 0 ? ph.flops / 1e12 / ph.seconds : 0.0);
  }
  std::printf("[trellis2] int8 GEMMs %ld, Sage %ld QK / %ld QK + P*V, "
              "decoder convs on the matrix cores %ld\n", r.i8_gemms,
              r.sage_qk, r.sage_pv8, r.nax_convs);
  if (o.i8_tier >= 0) { EXPECT_TRUE(r.i8_gemms > 0); }
  if (o.sage > 0) { EXPECT_TRUE(r.sage_qk + r.sage_pv8 > 0); }
  EXPECT_TRUE(r.mesh.indices.size() > 3000);
  EXPECT_TRUE(r.attrs.size() == r.mesh.positions.size() / 3 * 6);
  if (const char* dir = env_("VPIPE_TRELLIS2_OUT")) {
    TensorListPayload m;
    m.sideband = mesh::make_header("trellis2");
    const std::int64_t V = (std::int64_t)(r.mesh.positions.size() / 3);
    const std::int64_t F = (std::int64_t)(r.mesh.indices.size() / 3);
    TensorBeat pos = mesh::make_item(mesh::kPositions, TensorBeat::DType::F32,
                                     {V, 3});
    auto* pp = (float*)pos.bytes_();
    for (std::int64_t i = 0; i < V; ++i) {   // +Z up -> glTF's +Y up
      pp[i * 3] = r.mesh.positions[(std::size_t)i * 3];
      pp[i * 3 + 1] = r.mesh.positions[(std::size_t)i * 3 + 2];
      pp[i * 3 + 2] = -r.mesh.positions[(std::size_t)i * 3 + 1];
    }
    TensorBeat idx = mesh::make_item(mesh::kIndices, TensorBeat::DType::U32,
                                     {F, 3});
    std::memcpy(idx.bytes_(), r.mesh.indices.data(), (std::size_t)F * 12);
    TensorBeat col = mesh::make_item(mesh::kColors, TensorBeat::DType::U8,
                                     {V, 4});
    auto* cp = col.bytes_();
    for (std::int64_t i = 0; i < V; ++i) {
      for (int c = 0; c < 3; ++c) {
        const float v = r.attrs[(std::size_t)i * 6 + c];   // sRGB
        const float lin = v <= 0.04045f ? v / 12.92f
                                        : std::pow((v + 0.055f) / 1.055f,
                                                   2.4f);
        cp[i * 4 + c] = (std::uint8_t)std::lround(lin * 255.0f);
      }
      cp[i * 4 + 3] = 255;
    }
    mesh::put_item(m, std::move(pos));
    mesh::put_item(m, std::move(idx));
    mesh::put_item(m, std::move(col));
    std::vector<std::uint8_t> glb;
    ASSERT_TRUE(mesh::write_glb(m, mesh::GlbWriteOptions{}, &glb, &err));
    const std::string f =
        (fs::path(dir) /
         (std::string(env_("VPIPE_TRELLIS2_ACCEL") != nullptr
                          ? env_("VPIPE_TRELLIS2_ACCEL")
                          : "none") +
          ".glb"))
            .string();
    std::ofstream(f, std::ios::binary)
        .write((const char*)glb.data(), (std::streamsize)glb.size());
    std::printf("[trellis2] wrote %s (%zu bytes)\n", f.c_str(), glb.size());
  }
}

// Progress and the FLOP meter on one cheap picture (the 512 pipeline, two
// steps a flow): the bar never moves back and ends at 1, every phase is
// labelled, the phases' FLOPs sum to the run's, the meter credited exactly
// what the models counted, and a stop asked mid-run ends it with no error.
TEST(trellis2, a_run_reports_its_progress_and_flops)
{
  Golden g("prep-boar");
  const char* root = env_("VPIPE_TRELLIS2_TEST_MODEL_PATH");
  if (!g.ok || root == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  Trellis2::Paths paths;
  std::string err;
  ASSERT_TRUE(Trellis2::resolve(root, env_or_empty_("VPIPE_TRELLIS2_SS_DEC"),
                                env_or_empty_("VPIPE_DINOV3_TEST_MODEL_PATH"),
                                &paths, &err));
  auto t = Trellis2::open(paths, mc, nullptr, &err);
  ASSERT_TRUE(t != nullptr);
  if (t == nullptr) { return; }
  Trellis2::Options o = t->defaults();
  o.pipeline = "512";
  o.ss.steps = o.shape.steps = o.tex.steps = 2;
  const auto rgba = g.get<std::uint8_t>("rgba");
  const FlexData sh = g.meta.as_object().at("rgba").as_object().at("shape");
  const int h = (int)sh.as_array()[1].as_int(0);
  const int w = (int)sh.as_array()[2].as_int(0);
  std::vector<std::pair<double, std::string>> seen;
  Trellis2::Result r;
  const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
  const bool ok = t->run(rgba.data(), h, w, o, &r, &err,
                         [&](double f, const char* what) {
                           seen.emplace_back(f, what);
                         });
  ASSERT_TRUE(ok);
  if (!ok) { return; }
  const double meter =
      (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops);
  bool monotone = true;
  for (std::size_t i = 1; i < seen.size(); ++i) {
    monotone = monotone && seen[i].first >= seen[i - 1].first;
  }
  std::printf("  %zu reports, last %.3f '%s'\n", seen.size(),
              seen.back().first, seen.back().second.c_str());
  EXPECT_TRUE(monotone);
  EXPECT_TRUE(seen.back().first == 1.0);
  std::vector<std::string> labels;
  for (const auto& s : seen) {
    if (labels.empty() || labels.back() != s.second) {
      labels.push_back(s.second);
    }
  }
  for (const char* want : {"encoding the picture", "sampling the structure",
                           "sampling the shape", "sampling the texture",
                           "decoding the shape", "decoding the texture"}) {
    EXPECT_TRUE(std::find(labels.begin(), labels.end(), want) !=
                labels.end());
  }
  double sum = 0;
  std::vector<std::string> names;
  for (const auto& ph : r.phases) {
    std::printf("  %-10s %6.2f s %8.3f TFLOP\n", ph.name, ph.seconds,
                ph.flops / 1e12);
    sum += ph.flops;
    names.push_back(ph.name);
  }
  EXPECT_TRUE((names == std::vector<std::string>{
                   "encode", "structure", "shape512", "texture", "decode"}));
  std::printf("  counted %.4f TFLOP, phases %.4f, meter %.4f\n",
              r.flops / 1e12, sum / 1e12, meter / 1e12);
  EXPECT_TRUE(r.flops > 0);
  EXPECT_TRUE(std::fabs(sum - r.flops) <= 1e-9 * r.flops);
  EXPECT_TRUE(std::fabs(meter - r.flops) <= 1e-6 * r.flops);

  // A stop once the shape is being sampled.
  bool asked = false;
  const auto ts = std::chrono::steady_clock::now();
  double at = 0;
  err = "x";
  const bool ok2 = t->run(
      rgba.data(), h, w, o, &r, &err,
      [&](double f, const char* what) {
        if (!asked && std::string(what) == "sampling the shape") {
          asked = true;
          at = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                             - ts).count();
        }
      },
      [&]() { return asked; });
  const double end = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - ts).count();
  std::printf("  stop asked at %.2f s, returned at %.2f s\n", at, end);
  EXPECT_TRUE(asked && !ok2 && err.empty());
  EXPECT_TRUE(end - at < 5.0);
}
