// vpipe.gaussians/1, its files and the generate-gaussians stage.
//
// VPIPE_TRIPOSPLAT_GOLDEN           tools/dump_triposplat_golden.py's root
//                                   (decode/: the reference's Gaussians and
//                                   its gaussians.ply / gaussians.splat)
// VPIPE_TRIPOSPLAT_TEST_MODEL_PATH  VAST-AI/TripoSplat (the stage tests)

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/job.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/gaussians/gaussians-family.h"
#include "stages/gaussians/gaussians-format.h"
#include "stages/gaussians/generate-gaussians-stage.h"
#include "stages/gaussians/save-gaussians-stage.h"
#include "stages/gaussians/triposplat-model-config-stage.h"
#include "stages/mesh/save-mesh-stage.h"

#include <atomic>
#include <thread>
#include <malloc/malloc.h>
#include <mach-o/dyld.h>
#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace vpipe;
namespace fs = std::filesystem;
namespace gs = vpipe::gaussians;

namespace {

gs::Cloud
random_cloud_(std::size_t n, int degree, unsigned seed)
{
  std::mt19937 g(seed);
  std::normal_distribution<float> nd;
  std::uniform_real_distribution<float> ud(0.02f, 0.98f);
  gs::Cloud c;
  c.sh_degree = degree;
  const int K = (degree + 1) * (degree + 1);
  for (std::size_t i = 0; i < n; ++i) {
    for (int a = 0; a < 3; ++a) {
      c.positions.push_back(nd(g));
      c.scales.push_back(std::exp(nd(g) - 3.0f));
    }
    float q[4], l = 0;
    for (float& v : q) {
      v = nd(g);
      l += v * v;
    }
    l = std::sqrt(l);
    for (float v : q) { c.rotations.push_back(v / l); }
    c.opacities.push_back(ud(g));
    for (int k = 0; k < K * 3; ++k) { c.sh.push_back(0.3f * nd(g)); }
  }
  return c;
}

// The same with motion (times, variances, velocities, opacity SH).
gs::Cloud
moving_cloud_(std::size_t n, int degree, unsigned seed)
{
  gs::Cloud c = random_cloud_(n, degree, seed);
  std::mt19937 g(seed + 1);
  std::normal_distribution<float> nd;
  std::uniform_real_distribution<float> ud(0.0f, 1.0f);
  const int K = (degree + 1) * (degree + 1);
  c.times.resize(n);
  c.time_variances.resize(n);
  for (auto* v : {&c.vel_fwd, &c.vel_bwd, &c.omega_fwd, &c.omega_bwd}) {
    v->resize(n * 3);
    for (float& x : *v) { x = 0.2f * nd(g); }
  }
  c.opacity_sh.resize(n * (std::size_t)K);
  for (std::size_t i = 0; i < n; ++i) {
    c.times[i] = ud(g);
    c.time_variances[i] = 0.01f + 0.1f * ud(g);
  }
  for (float& x : c.opacity_sh) { x = 0.1f * nd(g); }
  return c;
}

// 3DGS's real SH basis (eval_sh's constants and order), at a unit
// direction.
void
sh_basis_(const float d[3], float* y)
{
  const float x = d[0], yy = d[1], z = d[2];
  const float C0 = 0.28209479177387814f, C1 = 0.4886025119029199f;
  const float C2[5] = {1.0925484305920792f, -1.0925484305920792f,
                       0.31539156525252005f, -1.0925484305920792f,
                       0.5462742152960396f};
  const float C3[7] = {-0.5900435899266435f, 2.890611442640554f,
                       -0.4570457994644658f, 0.3731763325901154f,
                       -0.4570457994644658f, 1.445305721320277f,
                       -0.5900435899266435f};
  const float xx = x * x, y2 = yy * yy, zz = z * z;
  y[0] = C0;
  y[1] = -C1 * yy;
  y[2] = C1 * z;
  y[3] = -C1 * x;
  y[4] = C2[0] * x * yy;
  y[5] = C2[1] * yy * z;
  y[6] = C2[2] * (2 * zz - xx - y2);
  y[7] = C2[3] * x * z;
  y[8] = C2[4] * (xx - y2);
  y[9] = C3[0] * yy * (3 * xx - y2);
  y[10] = C3[1] * x * yy * z;
  y[11] = C3[2] * yy * (4 * zz - xx - y2);
  y[12] = C3[3] * z * (2 * zz - 3 * xx - 3 * y2);
  y[13] = C3[4] * x * (4 * zz - xx - y2);
  y[14] = C3[5] * z * (xx - y2);
  y[15] = C3[6] * x * (xx - 3 * y2);
}

// Covariance R diag(s^2) R^T of a Gaussian (wxyz).
void
cov_(const float* q, const float* s, double out[9])
{
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                       2 * (x * z + w * y),     2 * (x * y + w * z),
                       1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                       2 * (x * z - w * y),     2 * (y * z + w * x),
                       1 - 2 * (x * x + y * y)};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double v = 0;
      for (int k = 0; k < 3; ++k) {
        v += R[i * 3 + k] * (double)s[k] * s[k] * R[j * 3 + k];
      }
      out[i * 3 + j] = v;
    }
  }
}

template <class T>
std::vector<T>
get_(const fs::path& dir, const std::string& n)
{
  std::vector<T> v;
  std::ifstream f(dir / n, std::ios::binary);
  if (!f) { return v; }
  f.seekg(0, std::ios::end);
  v.resize((std::size_t)f.tellg() / sizeof(T));
  f.seekg(0);
  f.read((char*)v.data(), (std::streamsize)(v.size() * sizeof(T)));
  return v;
}

}  // namespace

TEST(gaussians, a_record_and_its_ply_round_trip)
{
  for (int deg = 0; deg <= 3; ++deg) {
    const gs::Cloud c = random_cloud_(257, deg, 7u + (unsigned)deg);
    TensorListPayload m = gs::make_record(c, "test");
    std::string err;
    EXPECT_TRUE(gs::validate(m, &err));
    EXPECT_TRUE(gs::count(m) == 257 && gs::sh_degree(m) == deg);
    gs::Cloud back;
    EXPECT_TRUE(gs::read_record(m, &back, &err));
    EXPECT_TRUE(back.positions == c.positions && back.sh == c.sh &&
                back.rotations == c.rotations &&
                back.opacities == c.opacities && back.scales == c.scales);
    // Through the PLY in either frame: the cloud again (the activations'
    // inverses round once each way).
    for (gs::Frame f : {gs::Frame::kOpenCv, gs::Frame::kGltf}) {
      const auto b = gs::ply_bytes(c, f);
      gs::Cloud r;
      EXPECT_TRUE(gs::read_ply_bytes(b.data(), b.size(), f, &r, &err));
      double worst = 0;
      for (std::size_t i = 0; i < c.positions.size(); ++i) {
        worst = std::max(worst, (double)std::fabs(r.positions[i] -
                                                  c.positions[i]));
        worst = std::max(worst, (double)std::fabs(r.scales[i] /
                                                  c.scales[i] - 1));
      }
      for (std::size_t i = 0; i < c.opacities.size(); ++i) {
        worst = std::max(worst, (double)std::fabs(r.opacities[i] -
                                                  c.opacities[i]));
      }
      for (std::size_t i = 0; i < c.sh.size(); ++i) {
        worst = std::max(worst, (double)std::fabs(r.sh[i] - c.sh[i]));
      }
      for (std::size_t i = 0; i < c.count(); ++i) {
        // q and -q are one rotation.
        double d0 = 0, d1 = 0;
        for (int a = 0; a < 4; ++a) {
          d0 += std::fabs(r.rotations[i * 4 + a] - c.rotations[i * 4 + a]);
          d1 += std::fabs(r.rotations[i * 4 + a] + c.rotations[i * 4 + a]);
        }
        worst = std::max(worst, std::min(d0, d1));
      }
      std::printf("[gaussians] degree %d %s PLY: worst %.3g\n", deg,
                  f == gs::Frame::kOpenCv ? "opencv" : "gltf", worst);
      EXPECT_TRUE(worst < 2e-6);
    }
  }
  // Refusals: a record without its SH, an SH of the wrong width.
  TensorListPayload m = gs::make_record(random_cloud_(4, 1, 1), "t");
  m.items.pop_back();
  std::string err;
  EXPECT_TRUE(!gs::validate(m, &err) && err.find("sh") != std::string::npos);
  TensorListPayload m2 = gs::make_record(random_cloud_(4, 1, 2), "t");
  // Degree 2's header over degree 1's coefficients.
  m2.sideband.as_object().insert_or_assign(gs::kKeyShDegree,
                                           FlexData::make_int(2));
  EXPECT_TRUE(!gs::validate(m2, &err));
}

TEST(gaussians, the_opencv_frame_keeps_every_gaussian_and_its_colours)
{
  const gs::Cloud c = random_cloud_(64, 3, 11u);
  gs::Cloud o = c;
  gs::convert_frame(&o, gs::Frame::kOpenCv);
  std::mt19937 g(5);
  std::normal_distribution<float> nd;
  double worst_cov = 0, worst_col = 0;
  for (std::size_t i = 0; i < c.count(); ++i) {
    // The covariance S C S, S = diag(1, -1, -1).
    double a[9], b[9];
    cov_(&c.rotations[i * 4], &c.scales[i * 3], a);
    cov_(&o.rotations[i * 4], &o.scales[i * 3], b);
    const double S[3] = {1, -1, -1};
    for (int r = 0; r < 3; ++r) {
      for (int k = 0; k < 3; ++k) {
        worst_cov = std::max(worst_cov,
                             std::fabs(S[r] * S[k] * a[r * 3 + k] -
                                       b[r * 3 + k]));
      }
    }
    // The colour seen along d in glTF's frame is the colour along S d.
    for (int t = 0; t < 8; ++t) {
      float d[3] = {nd(g), nd(g), nd(g)};
      const float l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      for (float& v : d) { v /= l; }
      const float e[3] = {d[0], -d[1], -d[2]};
      float ya[16], yb[16];
      sh_basis_(d, ya);
      sh_basis_(e, yb);
      for (int ch = 0; ch < 3; ++ch) {
        double ca = 0, cb = 0;
        for (int k = 0; k < 16; ++k) {
          ca += ya[k] * c.sh[i * 48 + k * 3 + ch];
          cb += yb[k] * o.sh[i * 48 + k * 3 + ch];
        }
        worst_col = std::max(worst_col, std::fabs(ca - cb));
      }
    }
  }
  std::printf("[gaussians] opencv frame: covariance %.3g, colour %.3g\n",
              worst_cov, worst_col);
  EXPECT_TRUE(worst_cov < 1e-6 && worst_col < 1e-5);
  // And back: the same cloud.
  gs::convert_frame(&o, gs::Frame::kOpenCv);
  EXPECT_TRUE(o.positions == c.positions && o.sh == c.sh);
}

TEST(gaussians, triposplat_writes_the_references_files)
{
  const char* r = std::getenv("VPIPE_TRIPOSPLAT_GOLDEN");
  if (r == nullptr) { std::printf("[gaussians] golden unset\n"); return; }
  const fs::path d = fs::path(r) / "decode";
  auto xyz = get_<float>(d, "xyz.bin");
  if (xyz.empty()) { std::printf("[gaussians] no decode golden\n"); return; }
  gs::Cloud c;
  gs::triposplat_to_gltf(std::move(xyz), get_<float>(d, "scaling.bin"),
                         get_<float>(d, "rotation.bin"),
                         get_<float>(d, "opacity.bin"),
                         get_<float>(d, "features_dc.bin"), &c);
  // The PLY, OpenCV's frame: the reference's file (its transform
  // (x, -z, y) is OpenCV's of glTF's), value for value.
  const auto want = get_<std::uint8_t>(d, "gaussians.ply");
  const auto got = gs::ply_bytes(c, gs::Frame::kOpenCv);
  gs::Cloud a, b;
  std::string err;
  ASSERT_TRUE(gs::read_ply_bytes(want.data(), want.size(), gs::Frame::kGltf,
                                 &a, &err));
  ASSERT_TRUE(gs::read_ply_bytes(got.data(), got.size(), gs::Frame::kGltf,
                                 &b, &err));
  ASSERT_TRUE(a.count() == b.count() && a.count() == c.count());
  double wp = 0, ws = 0, wo = 0, wr = 0, wc = 0;
  for (std::size_t i = 0; i < a.count(); ++i) {
    for (int k = 0; k < 3; ++k) {
      wp = std::max(wp, (double)std::fabs(a.positions[i * 3 + k] -
                                          b.positions[i * 3 + k]));
      ws = std::max(ws, (double)std::fabs(a.scales[i * 3 + k] /
                                          b.scales[i * 3 + k] - 1));
      wc = std::max(wc, (double)std::fabs(a.sh[i * 3 + k] - b.sh[i * 3 + k]));
    }
    wo = std::max(wo, (double)std::fabs(a.opacities[i] - b.opacities[i]));
    // The rotation compared as what it renders, the covariance: the
    // reference's quaternions go through a matrix and back, imprecise in
    // float32 near a half turn.
    double ca[9], cb[9], sc = 0;
    cov_(&a.rotations[i * 4], &a.scales[i * 3], ca);
    cov_(&b.rotations[i * 4], &b.scales[i * 3], cb);
    for (int k = 0; k < 3; ++k) {
      sc = std::max(sc, (double)a.scales[i * 3 + k] * a.scales[i * 3 + k]);
    }
    for (int k = 0; k < 9; ++k) {
      wr = std::max(wr, std::fabs(ca[k] - cb[k]) / sc);
    }
  }
  std::printf("[gaussians] PLY vs the reference's: positions %.3g, scales "
              "%.3g, opacity %.3g, covariance %.3g, colour %.3g\n", wp, ws,
              wo, wr, wc);
  EXPECT_TRUE(wp == 0 && ws < 1e-6 && wo < 1e-6 && wr < 2e-3 && wc == 0);
  // The .splat: the reference's 32-byte records. numpy's argsort is not
  // stable, and the key (opacity x the scales' product) ties exactly
  // where scales sit at their floor: the records are compared as a set,
  // the order as the key's.
  const auto ws_ = get_<std::uint8_t>(d, "gaussians.splat");
  const auto gs_ = gs::splat_bytes(c, gs::Frame::kOpenCv);
  ASSERT_TRUE(ws_.size() == gs_.size() && ws_.size() % 32 == 0);
  const std::size_t n = ws_.size() / 32;
  auto recs = [n](const std::vector<std::uint8_t>& v) {
    std::vector<std::array<std::uint8_t, 32>> r(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::memcpy(r[i].data(), v.data() + i * 32, 32);
    }
    return r;
  };
  auto ra = recs(ws_), rb = recs(gs_);
  std::size_t moved = 0;
  for (std::size_t i = 0; i < n; ++i) { moved += ra[i] != rb[i]; }
  // Matched on position, scale and colour; the rotation's bytes within
  // two steps (the reference's quaternion is a float32 matrix round trip).
  auto head = [](const std::array<std::uint8_t, 32>& x,
                 const std::array<std::uint8_t, 32>& y) {
    return std::memcmp(x.data(), y.data(), 28) < 0;
  };
  std::sort(ra.begin(), ra.end(), head);
  std::sort(rb.begin(), rb.end(), head);
  std::size_t bad = 0, rot = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (std::memcmp(ra[i].data(), rb[i].data(), 28) != 0) {
      ++bad;
      continue;
    }
    int w = 0;
    for (int k = 28; k < 32; ++k) {
      w = std::max(w, std::abs((int)ra[i][k] - (int)rb[i][k]));
    }
    rot += w > 0;
    bad += w > 2;
    if (w > 2) {
      std::printf("[gaussians] rotation bytes %d %d %d %d vs %d %d %d %d\n",
                  ra[i][28], ra[i][29], ra[i][30], ra[i][31], rb[i][28],
                  rb[i][29], rb[i][30], rb[i][31]);
    }
  }
  std::printf("[gaussians] .splat vs the reference's: %zu of %zu records "
              "differ as a set, %zu by a rotation step (%zu in other "
              "places: ties)\n", bad, n, rot, moved);
  EXPECT_TRUE(bad == 0 && rot < n / 1000 && moved < n / 100);
}

// ---- the stages ----------------------------------------------------------

namespace {

class RgbaSource : public TypedStage<RgbaSource> {
public:
  static constexpr const char* kTypeName = "ut-gs-src";
  using TypedStage::TypedStage;
  std::vector<std::uint8_t> px;   // planar [4, h, w]
  int h = 0, w = 0, beats = 1, next = 0;
  void reset_run_state() override { next = 0; }
  Job process(RuntimeContext& ctx) override
  {
    if (next >= beats) {
      ctx.signal_done();
      co_return;
    }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {4, h, w};
    b->resize_contiguous(px.size());
    std::memcpy(b->as_u8(), px.data(), px.size());
    co_await ctx.write(0, std::move(b));
    ++next;
  }
  const StageSpec& spec() const noexcept override
  {
    static const PortSpec op[] = {
        {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class ListSink : public TypedStage<ListSink> {
public:
  static constexpr const char* kTypeName = "ut-gs-sink";
  using TypedStage::TypedStage;
  std::vector<TensorListPayload> clouds;
  std::size_t booked = 0;
  void reset_run_state() override { clouds.clear(); }
  Job process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    if (const auto* l = dynamic_cast<const TensorListPayload*>(in.get())) {
      clouds.push_back(*l);
    }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = mgr->declared_scratch("generate-gaussians:gg");
    }
  }
  const StageSpec& spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

FlexData
obj_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

}  // namespace

TEST(gaussians, the_stages_check_their_config)
{
  Session sess;
  auto bad = [&](FlexData cfg) {
    TripoSplatModelConfigStage s(&sess, "c", {}, std::move(cfg));
    return !s.config_error().empty();
  };
  EXPECT_TRUE(!bad(FlexData::make_object()));
  EXPECT_TRUE(!bad(obj_({{"steps", FlexData::make_int(8)},
                         {"gaussians", FlexData::make_int(65536)}})));
  EXPECT_TRUE(bad(obj_({{"gaussians", FlexData::make_int(1000)}})));
  EXPECT_TRUE(bad(obj_({{"steps", FlexData::make_int(0)}})));
  EXPECT_TRUE(bad(obj_({{"guidance_scale", FlexData::make_real(0.5)}})));
  // A config beat names its family and only the keys set.
  TripoSplatModelConfigStage s(&sess, "c", {},
                               obj_({{"steps", FlexData::make_int(8)}}));
  const FlexData r = s.resolved_config();
  EXPECT_TRUE(r.as_object().at("model_family").as_string() == "triposplat");
  EXPECT_TRUE(r.as_object().contains("steps") &&
              !r.as_object().contains("shift"));
  SaveGaussiansStage sv(&sess, "s", {},
                        obj_({{"path", FlexData::make_string("/tmp/x.q")},
                              {"frame", FlexData::make_string("up")}}));
  EXPECT_TRUE(!sv.config_error().empty());
}

TEST(gaussians, a_picture_becomes_a_cloud_on_disk)
{
  const char* root = std::getenv("VPIPE_TRIPOSPLAT_TEST_MODEL_PATH");
  const char* gold = std::getenv("VPIPE_TRIPOSPLAT_GOLDEN");
  if (root == nullptr || gold == nullptr) {
    std::printf("[gaussians] model / golden unset\n");
    return;
  }
  const auto hwc = get_<std::uint8_t>(fs::path(gold) / "prep",
                                      "example_in.bin");
  ASSERT_TRUE(hwc.size() == (std::size_t)1024 * 1024 * 4);
  const int h = 1024, w = 1024;
  std::vector<std::uint8_t> px(hwc.size());
  for (std::size_t i = 0; i < (std::size_t)h * w; ++i) {
    for (int c = 0; c < 4; ++c) {
      px[c * (std::size_t)h * w + i] = hwc[i * 4 + c];
    }
  }
  const fs::path out = fs::temp_directory_path() / "vpipe-gaussians-test";
  fs::create_directories(out);
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<RgbaSource>(&sess, "src",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  src_u->px = px;
  src_u->h = h;
  src_u->w = w;
  src_u->beats = 2;
  src_u->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(src_u));
  auto* mcs = pl->insert_stage(std::make_unique<TripoSplatModelConfigStage>(
      &sess, "tsc", std::vector<InEdge>{},
      obj_({{"steps", FlexData::make_int(2)},
            {"gaussians", FlexData::make_int(32768)}})));
  auto* gg = static_cast<GenerateGaussiansStage*>(pl->insert_stage(
      std::make_unique<GenerateGaussiansStage>(
          &sess, "gg",
          std::vector<InEdge>{{src, 0}, {nullptr, 0}, {nullptr, 0},
                              {mcs, 0}},
          obj_({{"hf_dir", FlexData::make_string(root)},
                {"seed_sequence", FlexData::make_string("keep")}}))));
  auto* sink = static_cast<ListSink*>(pl->insert_stage(
      std::make_unique<ListSink>(&sess, "sink",
                                 std::vector<InEdge>{{gg, 0}},
                                 FlexData::make_object())));
  const std::string ply = (out / "cloud.ply").string();
  auto* sv = static_cast<SaveGaussiansStage*>(pl->insert_stage(
      std::make_unique<SaveGaussiansStage>(
          &sess, "save", std::vector<InEdge>{{gg, 0}},
          obj_({{"path", FlexData::make_string(ply)},
                {"numbered", FlexData::make_bool(true)}}))));
  bool ok;
  {
    PipelineRuntime rt(pl.get(), &sess);
    ok = rt.launch();
    if (ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  ASSERT_TRUE(ok);
  ASSERT_TRUE(sink->clouds.size() == 2);
  if (sink->clouds.size() != 2) { return; }
  std::string err;
  for (const auto& c : sink->clouds) {
    EXPECT_TRUE(gs::validate(c, &err) && gs::count(c) == 32768);
  }
  // The same picture and seed: the same cloud.
  gs::Cloud a, b;
  EXPECT_TRUE(gs::read_record(sink->clouds[0], &a, &err));
  EXPECT_TRUE(gs::read_record(sink->clouds[1], &b, &err));
  EXPECT_TRUE(a.positions == b.positions && a.sh == b.sh);
  // Its file, read back.
  EXPECT_TRUE(sv->written() == 2);
  gs::Cloud f;
  EXPECT_TRUE(gs::read_ply(SaveMeshStage::numbered_path(ply, 1),
                           gs::Frame::kOpenCv, &f, &err));
  EXPECT_TRUE(f.count() == 32768);
  // The object inside the reference's box, its centre near the origin.
  double lo = 1e9, hi = -1e9, mean = 0;
  for (float v : a.positions) {
    lo = std::min(lo, (double)v);
    hi = std::max(hi, (double)v);
    mean += v;
  }
  mean /= (double)a.positions.size();
  std::printf("[gaussians] cloud bounds [%.3f, %.3f], mean %.3f; booked "
              "%.1f MB (run_bytes %.1f), after %zu\n", lo, hi, mean,
              sink->booked / 1048576.0,
              gg->run_bytes(1, h, w) / 1048576.0,
              mgr->declared_scratch("generate-gaussians:gg"));
  EXPECT_TRUE(lo > -1.0 && hi < 1.0 && std::fabs(mean) < 0.2);
  EXPECT_TRUE(sink->booked == gg->run_bytes(1, h, w));
  EXPECT_TRUE(mgr->declared_scratch("generate-gaussians:gg") == 0);
  EXPECT_TRUE(gg->loads() == 1);
}

TEST(gaussians, an_opaque_picture_is_refused_by_name)
{
  gs::Requirements r = gs::triposplat_family().requirements(FlexData{});
  EXPECT_TRUE(r.needs_alpha && r.min_views == 1 && r.max_views == 1);
  std::vector<gs::Camera> cams(2);
  cams[0].width = 640;
  cams[0].height = 480;
  cams[0].has_intrinsics = true;
  cams[0].K[0] = 500;
  cams[1].has_extrinsics = true;
  cams[1].w2c[15] = 1;
  std::vector<gs::Camera> back;
  std::string err;
  EXPECT_TRUE(gs::cameras_from_flex(gs::cameras_to_flex(cams), &back, &err));
  EXPECT_TRUE(back.size() == 2 && back[0].has_intrinsics &&
              !back[0].has_extrinsics && back[0].K[0] == 500 &&
              back[1].has_extrinsics && back[1].w2c[15] == 1);
}

// Writing holds on the host what save-gaussians books: the heap's peak
// growth over the record (as the beat holds it) through read_record and
// each writer, against write_bytes -- SH degree 0 and 3, both formats.
namespace {

// One arm of a_write_holds_what_it_books, measured in THIS process: the
// record made, the write's sizes drained, then the heap's peak growth over
// read_record and each writer (a moving cloud: two frames baked).
bool
write_arm_(int arm, bool ply, std::uint64_t* grew)
{
  auto heap = [] {
    malloc_statistics_t st{};
    malloc_zone_statistics(nullptr, &st);
    return (std::size_t)st.size_in_use;
  };
  const int deg = arm % 10;
  const bool moving = arm >= 10;
  const fs::path dir = fs::temp_directory_path() / "vpipe-gaussians-heap";
  fs::create_directories(dir);
  const TensorListPayload m = gs::make_record(
      moving ? moving_cloud_(262144, deg, 3u)
             : random_cloud_(262144, deg, 3u), "t");
  // libmalloc serves a request from a cached FREED block up to about
  // twice its size and counts the whole block (the cloud's push_backs
  // leave such blocks): drain every size the write asks for first --
  // decoys held until they come back at their own size (a moving cloud
  // asks for several blocks of a size).
  const std::size_t N = 262144, K = (std::size_t)(deg + 1) * (deg + 1);
  std::vector<void*> decoys;
  for (const std::size_t bytes :
       {N * 3 * 4, N * 4 * 4, N * 4, N * K * 3 * 4, N * K * 4,
        N * (6 + 3 * K + 1 + 3 + 4) * 4 + 4096, N * 32}) {
    const int want = moving ? 8 : 1;
    for (int i = 0, exact = 0; i < 256 && exact < want; ++i) {
      const std::size_t a = heap();
      decoys.push_back(std::malloc(bytes));
      if (heap() - a <= bytes + 16384) { ++exact; }
    }
  }
  const std::size_t base = heap();
  std::atomic<std::size_t> peak{base};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t a = heap();
      if (a > peak.load()) { peak.store(a); }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  });
  std::string err;
  bool ok;
  {
    gs::Cloud c;
    ok = gs::read_record(m, &c, &err);
    const std::string p =
        (dir / fmt("c{}{}", arm, ply ? ".ply" : ".splat")()).string();
    // A moving cloud as save-gaussians writes its frames: each baked
    // (nothing dropped, the most it can hold) and written.
    for (int f = 0; f < (moving ? 2 : 1) && ok; ++f) {
      gs::Cloud baked;
      const gs::Cloud* w = &c;
      if (moving) {
        gs::bake_at_time(c, 0.5f * (float)f, 0.0f, &baked);
        w = &baked;
      }
      ok = ply ? gs::write_ply(*w, p, gs::Frame::kOpenCv, &err)
               : gs::write_splat(*w, p, gs::Frame::kOpenCv, &err);
    }
    std::error_code ec;
    fs::remove(p, ec);
  }
  done.store(true);
  sampler.join();
  for (void* d : decoys) { std::free(d); }
  *grew = (std::uint64_t)(peak.load() - base);
  return ok;
}

std::string
self_path_()
{
  char buf[4096];
  std::uint32_t n = sizeof(buf);
  if (_NSGetExecutablePath(buf, &n) != 0) { return {}; }
  return buf;
}

}  // namespace

TEST(gaussians, a_write_holds_what_it_books)
{
  // A CHILD: one arm, measured, its result on stdout.
  if (const char* a = std::getenv("VPIPE_GAUSSIANS_WRITE_ARM")) {
    const int v = std::atoi(a);
    std::uint64_t grew = 0;
    const bool ok = write_arm_(v / 2, v % 2 == 1, &grew);
    std::printf("WRITE-ARM %llu %d\n", (unsigned long long)grew, ok ? 1 : 0);
    return;
  }
  // Each arm in a FRESH PROCESS (this binary again, this test alone):
  // measured in a long run, or a forked child of one, an arm met every
  // block the tests before it freed, and libmalloc counts a whole cached
  // block it serves a smaller request from -- up to ~15 MB over, the test
  // passing alone and failing in a suite.
  const std::string self = self_path_();
  ASSERT_TRUE(!self.empty());
  if (self.empty()) { return; }
  for (int arm : {0, 3, 10, 13}) {
    const int deg = arm % 10;
    const bool moving = arm >= 10;
    for (bool ply : {true, false}) {
      const std::string cmd =
          fmt("VPIPE_GAUSSIANS_WRITE_ARM={} '{}' --filter "
              "'gaussians.a_write_holds_what_it_books' 2>/dev/null",
              arm * 2 + (ply ? 1 : 0), self)();
      FILE* f = popen(cmd.c_str(), "r");
      ASSERT_TRUE(f != nullptr);
      if (f == nullptr) { continue; }
      unsigned long long grew = 0;
      int ok = 0;
      bool got = false;
      char line[512];
      while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::sscanf(line, "WRITE-ARM %llu %d", &grew, &ok) == 2) {
          got = true;
        }
      }
      const int st = pclose(f);
      const std::uint64_t booked =
          SaveGaussiansStage::write_bytes(262144, deg, ply, moving);
      std::printf("[gaussians] write degree %d%s %s: heap peak +%.2f MB, "
                  "booked %.2f MB\n", deg, moving ? " moving" : "",
                  ply ? "PLY" : "splat", grew / 1048576.0,
                  booked / 1048576.0);
      EXPECT_TRUE(got && ok == 1 && st == 0);
      EXPECT_TRUE(grew <= booked);
    }
  }
}
