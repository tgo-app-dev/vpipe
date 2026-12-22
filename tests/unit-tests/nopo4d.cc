// NoPo4D (MetalDepthAnything3's NoPo4D variant) against the reference's
// own encoder.
//
// Goldens come from tools/dump_nopo4d_golden.py: NoPo4D's encoder on its
// pinned Depth Anything 3, fp32 on the CPU the truth, run as the release
// runs it (the backbone bf16, the heads fp32) the bar.
//
//   VPIPE_NOPO4D_GOLDEN           the dumper's --out (small / two / full)
//   VPIPE_NOPO4D_TEST_MODEL_PATH  bralani01/nopo4d's folder

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/depth-anything-3/metal-depth-anything3.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vpipe;
using genai::MetalDepthAnything3;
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
  const FlexData meta = read_json_(dir / (name + ".json"));
  if (!meta.is_object()) { return false; }
  const FlexData sh = meta.as_object().at("shape");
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
  return meta.as_object().at(key).as_real(NAN);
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

// [V, C, H, W] (the reference's channel-first maps) as [V, H, W, C].
std::vector<float>
channels_last_(const std::vector<float>& a, const std::vector<int>& sh)
{
  const int V = sh[0], C = sh[1];
  const std::size_t hw = (std::size_t)sh[2] * sh[3];
  std::vector<float> o(a.size());
  for (int v = 0; v < V; ++v) {
    for (int c = 0; c < C; ++c) {
      for (std::size_t p = 0; p < hw; ++p) {
        o[((std::size_t)v * hw + p) * C + c] =
            a[((std::size_t)v * C + c) * hw + p];
      }
    }
  }
  return o;
}

// Ours within `bar` times the reference's bf16 distance from fp32 (at
// least `floor`). `cl`: the golden is channel-first, ours channel-last.
bool
held_(const fs::path& dir, const std::string& name,
      const std::vector<float>& ours, double bar = 1.25,
      double floor = 0.0, bool cl = false)
{
  std::vector<float> f32, b16;
  std::vector<int> sh;
  if (!golden_(dir, name, &f32, &sh) || f32.size() != ours.size()) {
    std::printf("[n4] %-14s missing or %zu != %zu\n", name.c_str(),
                f32.size(), ours.size());
    return false;
  }
  double b = 0.0;
  if (golden_(dir / "bf16", name, &b16) && b16.size() == f32.size()) {
    if (cl) { b16 = channels_last_(b16, sh); }
    if (cl) { f32 = channels_last_(f32, sh); }
    b = rel_l2_(b16.data(), f32.data(), f32.size());
  } else if (cl) {
    f32 = channels_last_(f32, sh);
  }
  const double d = rel_l2_(ours.data(), f32.data(), f32.size());
  std::printf("[n4] %-14s ours %.5f  ref bf16 %.5f  (x bf16 %.2f)\n",
              name.c_str(), d, b, b > 0 ? d / b : 0.0);
  return d <= std::max(bar * b, floor);
}

template <std::size_t N>
std::vector<float>
flat_(const std::vector<std::array<float, N>>& v)
{
  std::vector<float> o;
  for (const auto& a : v) { o.insert(o.end(), a.begin(), a.end()); }
  return o;
}

std::vector<std::vector<std::uint8_t>>
views_(const fs::path& dir, int* V, int* h, int* w)
{
  std::vector<std::uint8_t> in;
  std::vector<int> sh;
  std::vector<std::vector<std::uint8_t>> out;
  if (!golden_(dir, "input", &in, &sh) || sh.size() != 4) { return out; }
  *V = sh[0];
  *h = sh[1];
  *w = sh[2];
  const std::size_t hw = (std::size_t)*h * *w;
  for (int v = 0; v < *V; ++v) {
    std::vector<std::uint8_t> p(hw * 3);
    for (std::size_t i = 0; i < hw; ++i) {
      for (int c = 0; c < 3; ++c) {
        p[(std::size_t)c * hw + i] = in[((std::size_t)v * hw + i) * 3 + c];
      }
    }
    out.push_back(std::move(p));
  }
  return out;
}

std::unique_ptr<MetalDepthAnything3>
load_(MetalCompute* mc, const std::string& dir,
      MetalDepthAnything3::Config* cfg_io, bool keep_cfg = false)
{
  std::string err;
  MetalDepthAnything3::Config cfg;
  if (!MetalDepthAnything3::config_from_dir(dir, &cfg, &err)) {
    std::printf("[n4] config: %s\n", err.c_str());
    return nullptr;
  }
  if (keep_cfg) {
    cfg.voxel_size = cfg_io->voxel_size;
  }
  *cfg_io = cfg;
  auto m = MetalDepthAnything3::load(genai::WeightSet::open(dir, nullptr),
                                     mc, cfg, &err);
  if (!m) { std::printf("[n4] load: %s\n", err.c_str()); }
  return m;
}

struct Case {
  fs::path dir;
  std::vector<std::vector<std::uint8_t>> pics;
  std::vector<float> ts;
  MetalDepthAnything3::Input in;
};

bool
case_(const fs::path& dir, Case* c)
{
  int V = 0, h = 0, w = 0;
  c->dir = dir;
  c->pics = views_(dir, &V, &h, &w);
  if (c->pics.empty() || !golden_(dir, "timestamps", &c->ts)) {
    return false;
  }
  c->in = MetalDepthAnything3::Input{};
  c->in.h = h;
  c->in.w = w;
  for (const auto& p : c->pics) {
    MetalDepthAnything3::Picture pic;
    pic.data = p.data();
    c->in.views.push_back(pic);
  }
  c->in.timestamps = c->ts;
  c->in.cameras = (int)meta_num_(dir, "cameras");
  c->in.dynamic = true;
  c->in.force_ref = (int)meta_num_(dir, "ref_index");
  return true;
}

}  // namespace

// Each case, one Gaussian a pixel: the taps, depth and cameras, the motion
// encoder's tokens, the velocity and Gaussian heads, and the Gaussians as
// the adapter assembles them, against fp32 beside the reference's bf16.
TEST(nopo4d, matches_reference)
{
  const char* g = env_("VPIPE_NOPO4D_GOLDEN");
  const char* md = env_("VPIPE_NOPO4D_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) {
    std::printf("[n4] SKIP: VPIPE_NOPO4D_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  MetalDepthAnything3::Config cfg;
  cfg.voxel_size = 0;   // one Gaussian a pixel: the flat golden
  auto m = load_(mc, md, &cfg, true);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const std::uint64_t booked = MetalDepthAnything3::weight_bytes(md, -1);
  std::printf("[n4] held %.1f MB, booked %.1f MB\n",
              m->held_bytes() / 1048576.0, booked / 1048576.0);
  EXPECT_TRUE(m->held_bytes() == booked);
  int ran = 0;
  for (const char* c : {"two", "small", "full"}) {
    Case k;
    if (!fs::exists(fs::path(g) / c) || !case_(fs::path(g) / c, &k)) {
      continue;
    }
    const fs::path& dir = k.dir;
    MetalDepthAnything3::Debug dbg;
    m->set_debug(&dbg);
    MetalDepthAnything3::Result r;
    std::string err;
    const bool ok = m->predict(k.in, &r, &err);
    if (!ok) { std::printf("[n4] %s: %s\n", c, err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    ++ran;
    const int ref = k.in.force_ref;
    std::printf("[n4] case %s: %zu views %dx%d, %d cameras, reference view "
                "%d (ours %d)\n",
                c, k.in.views.size(), k.in.w, k.in.h, k.in.cameras, ref,
                r.natural_ref_view);
    if (ref >= 0) { EXPECT_TRUE(r.natural_ref_view == ref); }
    for (int t = 0; t < 4; ++t) {
      EXPECT_TRUE(held_(dir, fmt("tap{}", t)(), dbg.taps[t]));
    }
    EXPECT_TRUE(held_(dir, "camtok3", dbg.cam_tokens[3]));
    EXPECT_TRUE(held_(dir, "depth", r.depth));
    EXPECT_TRUE(held_(dir, "conf", r.conf));
    EXPECT_TRUE(held_(dir, "pose_raw", dbg.pose_raw, 1.25, 1e-3));
    EXPECT_TRUE(held_(dir, "extrinsics", flat_(r.w2c), 1.25, 1e-3));
    EXPECT_TRUE(held_(dir, "intrinsics", flat_(r.K), 1.25, 1e-3));
    for (int t = 0; t < 4; ++t) {
      if (dbg.mfwd.size() < 4) { break; }
      EXPECT_TRUE(held_(dir, fmt("mfwd{}", t)(), dbg.mfwd[t]));
      EXPECT_TRUE(held_(dir, fmt("mbwd{}", t)(), dbg.mbwd[t]));
    }
    EXPECT_TRUE(held_(dir, "vel_raw_fwd", dbg.vel_fwd, 1.25, 0, true));
    EXPECT_TRUE(held_(dir, "vel_raw_bwd", dbg.vel_bwd, 1.25, 0, true));
    EXPECT_TRUE(held_(dir, "raw_gs", dbg.raw_gs, 1.25, 0, true));
    EXPECT_TRUE(held_(dir, "anchor", dbg.anchor, 1.25, 0, true));
    EXPECT_TRUE(held_(dir, "points", dbg.points));
    if (const char* dd = env_("VPIPE_NOPO4D_DUMP")) {
      auto put = [&](const char* n, const std::vector<float>& a) {
        std::ofstream o(fs::path(dd) / (std::string(c) + "_" + n + ".f32"),
                        std::ios::binary);
        o.write(reinterpret_cast<const char*>(a.data()),
                (std::streamsize)(a.size() * 4));
      };
      put("raw_gs", dbg.raw_gs);
      put("vel_fwd", dbg.vel_fwd);
    }
    const auto& d = r.dynamic;
    EXPECT_TRUE(held_(dir, "flat_means", d.means));
    EXPECT_TRUE(held_(dir, "flat_scales", d.scales));
    EXPECT_TRUE(held_(dir, "flat_rotations", d.rotations));
    EXPECT_TRUE(held_(dir, "flat_harmonics", d.sh));
    EXPECT_TRUE(held_(dir, "flat_opacities", d.opacities));
    EXPECT_TRUE(held_(dir, "flat_opacity_sh", d.opacity_sh));
    EXPECT_TRUE(held_(dir, "flat_t", d.t, 1.25, 1e-7));
    // cov_t follows one channel of the velocity head alone, where our f16
    // head's error is the reference bf16 backbone's size (2-4e-4, against
    // 0.1x the bar on every other output): held to a floor.
    EXPECT_TRUE(held_(dir, "flat_cov_t", d.cov_t, 1.25, 1e-3));
    EXPECT_TRUE(held_(dir, "flat_ms3_fwd", d.ms3_fwd));
    EXPECT_TRUE(held_(dir, "flat_ms3_bwd", d.ms3_bwd));
    EXPECT_TRUE(held_(dir, "flat_omega_fwd", d.omega_fwd, 1.25, 1e-7));
  }
  std::printf("[n4] %d case(s) run\n", ran);
  EXPECT_TRUE(ran > 0);
}

// The voxel fusion fed the reference's own per-pixel features, points and
// confidences: the same voxels in the same order, each the same weighted
// sum (the adapter after it is the flat path's).
TEST(nopo4d, the_fusion_is_the_references)
{
  const char* g = env_("VPIPE_NOPO4D_GOLDEN");
  if (g == nullptr) {
    std::printf("[n4] SKIP: VPIPE_NOPO4D_GOLDEN unset\n");
    return;
  }
  int ran = 0;
  for (const char* c : {"two", "small", "full"}) {
    const fs::path dir = fs::path(g) / c;
    std::vector<float> anchor, pts, conf, ts, vm, vt, vo, vs;
    std::vector<int> ash;
    if (!golden_(dir, "anchor", &anchor, &ash) ||
        !golden_(dir, "points", &pts) || !golden_(dir, "vconf", &conf) ||
        !golden_(dir, "timestamps", &ts) ||
        !golden_(dir, "vox_means", &vm) || !golden_(dir, "vox_t", &vt) ||
        !golden_(dir, "vox_opacities", &vo) ||
        !golden_(dir, "vox_scales", &vs)) {
      continue;
    }
    ++ran;
    const int V = ash[0], C = ash[1];
    const std::size_t hw = (std::size_t)ash[2] * ash[3];
    const std::vector<float> feats = channels_last_(anchor, ash);
    std::vector<float> times((std::size_t)V * hw);
    for (int v = 0; v < V; ++v) {
      std::fill_n(times.begin() + (std::ptrdiff_t)((std::size_t)v * hw), hw,
                  ts[(std::size_t)v]);
    }
    const int frames = V / (int)meta_num_(dir, "cameras");
    std::vector<float> of, op, ot;
    MetalDepthAnything3::nopo4d_voxelize(
        feats.data(), C, pts.data(), conf.data(), times.data(), frames,
        (std::size_t)V * hw, 0.002f, &of, &op, &ot);
    const std::size_t G = op.size() / 3;
    std::printf("[n4] %s: %zu pixels -> %zu voxels (reference %zu)\n", c,
                (std::size_t)V * hw, G, vo.size());
    ASSERT_TRUE(G == vo.size());
    if (G != vo.size()) { continue; }
    std::vector<float> opa(G), sc(G * 3);
    for (std::size_t i = 0; i < G; ++i) {
      opa[i] = 1.0f / (1.0f + std::exp(-of[i * C]));
      for (int k = 0; k < 3; ++k) { sc[i * 3 + k] = of[i * C + 1 + k]; }
    }
    const double dm = rel_l2_(op.data(), vm.data(), vm.size());
    const double dt = rel_l2_(ot.data(), vt.data(), vt.size());
    const double dop = rel_l2_(opa.data(), vo.data(), vo.size());
    const double ds = rel_l2_(sc.data(), vs.data(), vs.size());
    std::printf("[n4]   means %.2e  t %.2e  opacities %.2e  scales %.2e\n",
                dm, dt, dop, ds);
    EXPECT_TRUE(dm < 1e-6 && dt < 1e-6 && dop < 1e-6 && ds < 1e-6);
  }
  EXPECT_TRUE(ran > 0);
}

// ---- the record and its baking ----------------------------------------------

#include "stages/gaussians/gaussians-format.h"

namespace gs = vpipe::gaussians;

// The reference's own time transform (Gaussians.transform_to_target_time)
// of its fused Gaussians at t = 0, 0.5, 1, against bake_at_time fed the
// same Gaussians with no opacity SH (the transform leaves it to the
// renderer); then a record round trip keeps every motion item.
TEST(nopo4d, a_cloud_bakes_as_the_reference_moves_it)
{
  const char* g = env_("VPIPE_NOPO4D_GOLDEN");
  if (g == nullptr) {
    std::printf("[n4] SKIP: VPIPE_NOPO4D_GOLDEN unset\n");
    return;
  }
  const fs::path dir = fs::path(g) / "small";
  gs::Cloud c;
  std::vector<float> harm, osh;
  std::vector<int> hsh;
  ASSERT_TRUE(golden_(dir, "vox_means", &c.positions) &&
              golden_(dir, "vox_scales", &c.scales) &&
              golden_(dir, "vox_rotations", &c.rotations) &&
              golden_(dir, "vox_opacities", &c.opacities) &&
              golden_(dir, "vox_harmonics", &harm, &hsh) &&
              golden_(dir, "vox_t", &c.times) &&
              golden_(dir, "vox_cov_t", &c.time_variances) &&
              golden_(dir, "vox_ms3_fwd", &c.vel_fwd) &&
              golden_(dir, "vox_ms3_bwd", &c.vel_bwd) &&
              golden_(dir, "vox_omega_fwd", &c.omega_fwd) &&
              golden_(dir, "vox_omega_bwd", &c.omega_bwd) &&
              golden_(dir, "vox_opacity_sh", &osh));
  const std::size_t N = c.count();
  const int K = hsh[2];
  c.sh_degree = (int)std::lround(std::sqrt((double)K)) - 1;
  c.sh.resize(N * (std::size_t)K * 3);
  for (std::size_t i = 0; i < N; ++i) {
    for (int k = 0; k < K; ++k) {
      for (int ch = 0; ch < 3; ++ch) {
        c.sh[(i * K + k) * 3 + ch] = harm[(i * 3 + ch) * K + k];
      }
    }
  }
  // A record carries the motion through, and reads back the same.
  {
    gs::Cloud full = c;
    full.opacity_sh = osh;
    gs::Cloud back;
    std::string err;
    const TensorListPayload rec = gs::make_record(full, "test");
    ASSERT_TRUE(gs::read_record(rec, &back, &err));
    EXPECT_TRUE(back.temporal() && back.times == c.times &&
                back.vel_bwd == c.vel_bwd && back.opacity_sh == osh);
    // The frame change twice is no change.
    gs::convert_frame(&back, gs::Frame::kOpenCv);
    gs::convert_frame(&back, gs::Frame::kOpenCv);
    EXPECT_TRUE(rel_l2_(back.vel_fwd.data(), c.vel_fwd.data(), N * 3) == 0);
  }
  c.opacity_sh.assign(N * (std::size_t)K, 0.0f);
  for (int i = 0; i < 3; ++i) {
    std::vector<float> m, r, o;
    ASSERT_TRUE(golden_(dir, fmt("at{}_means", i)(), &m) &&
                golden_(dir, fmt("at{}_rotations", i)(), &r) &&
                golden_(dir, fmt("at{}_opacities", i)(), &o));
    gs::Cloud b = c;
    gs::bake_at_time(&b, 0.5f * (float)i);
    ASSERT_TRUE(b.count() == N && !b.temporal());
    const double dm = rel_l2_(b.positions.data(), m.data(), m.size());
    const double dr = rel_l2_(b.rotations.data(), r.data(), r.size());
    const double dop = rel_l2_(b.opacities.data(), o.data(), o.size());
    std::printf("[n4] at t=%.1f: means %.2e  rotations %.2e  opacities "
                "%.2e\n", 0.5 * i, dm, dr, dop);
    EXPECT_TRUE(dm < 1e-6 && dr < 1e-6 && dop < 1e-6);
  }
}

// ---- through generate-gaussians ---------------------------------------------

#include "apple-silicon/tensor-beat.h"
#include "common/job.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/gaussians/generate-gaussians-stage.h"
#include "stages/gaussians/nopo4d-model-config-stage.h"
#include "stages/gaussians/save-gaussians-stage.h"

#include <cstring>

namespace {

class N4Views : public TypedStage<N4Views> {
public:
  static constexpr const char* kTypeName = "ut-n4-src";
  using TypedStage::TypedStage;
  std::vector<std::uint8_t> px;   // planar [V, 3, h, w]
  int V = 0, h = 0, w = 0, beats = 1, next = 0;
  void reset_run_state() override { next = 0; }
  Job process(RuntimeContext& ctx) override
  {
    if (next >= beats) {
      ctx.signal_done();
      co_return;
    }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {V, 3, h, w};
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

class N4Sink : public TypedStage<N4Sink> {
public:
  static constexpr const char* kTypeName = "ut-n4-sink";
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
  FlexData o = FlexData::make_object();
  for (const auto& [k, v] : kv) { o.as_object().insert_or_assign(k, v); }
  return o;
}

}  // namespace

// The small case (2 cameras x 3 frames) through generate-gaussians, one
// Gaussian a pixel, into save-gaussians writing 3 frames: the record is
// the adapter's Gaussians with their motion (back in OpenCV's frame), the
// plan's booking is the run's, and each frame file is the record baked.
TEST(nopo4d, the_stage_makes_the_references_cloud)
{
  const char* g = env_("VPIPE_NOPO4D_GOLDEN");
  const char* md = env_("VPIPE_NOPO4D_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) {
    std::printf("[n4] SKIP: VPIPE_NOPO4D_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  const fs::path dir = fs::path(g) / "small";
  int V = 0, h = 0, w = 0;
  const auto pics = views_(dir, &V, &h, &w);
  ASSERT_TRUE(!pics.empty());
  if (pics.empty()) { return; }
  const int cams = (int)meta_num_(dir, "cameras");
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  const fs::path out = fs::temp_directory_path() / "vpipe-n4-stage";
  fs::create_directories(out);
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<N4Views>(&sess, "src",
                                         std::vector<InEdge>{},
                                         FlexData::make_object());
  for (const auto& p : pics) {
    src_u->px.insert(src_u->px.end(), p.begin(), p.end());
  }
  src_u->V = V;
  src_u->h = h;
  src_u->w = w;
  src_u->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(src_u));
  auto* mcs = pl->insert_stage(std::make_unique<NoPo4DModelConfigStage>(
      &sess, "n4c", std::vector<InEdge>{},
      obj_({{"cameras", FlexData::make_int(cams)},
            {"process_res", FlexData::make_int(std::max(h, w))},
            {"voxel_size", FlexData::make_real(0.0)}})));
  auto* gg = static_cast<GenerateGaussiansStage*>(pl->insert_stage(
      std::make_unique<GenerateGaussiansStage>(
          &sess, "gg",
          std::vector<InEdge>{{src, 0}, {nullptr, 0}, {nullptr, 0},
                              {mcs, 0}},
          obj_({{"hf_dir", FlexData::make_string(md)}}))));
  // Before a beat, the launch books the release's 16 views (a 1024^2
  // source resized to 448), not one.
  {
    const std::uint64_t launch = gg->declare_memory().scratch;
    std::printf("[n4] launch books %.1f MB (16 views %.1f, one %.1f)\n",
                launch / 1048576.0, gg->run_bytes(16, 1024, 1024) / 1048576.0,
                gg->run_bytes(1, 1024, 1024) / 1048576.0);
    EXPECT_TRUE(launch == gg->run_bytes(16, 1024, 1024));
  }
  auto* sink = static_cast<N4Sink*>(pl->insert_stage(
      std::make_unique<N4Sink>(&sess, "sink", std::vector<InEdge>{{gg, 0}},
                               FlexData::make_object())));
  auto* save = static_cast<SaveGaussiansStage*>(pl->insert_stage(
      std::make_unique<SaveGaussiansStage>(
          &sess, "save", std::vector<InEdge>{{gg, 0}},
          obj_({{"path", FlexData::make_string((out / "c.ply").string())},
                {"frames", FlexData::make_int(3)},
                {"frame", FlexData::make_string("opencv")}}))));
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
  ASSERT_TRUE(sink->clouds.size() == 1);
  if (sink->clouds.size() != 1) { return; }
  gs::Cloud c;
  std::string err;
  ASSERT_TRUE(gs::read_record(sink->clouds[0], &c, &err));
  const std::size_t N = (std::size_t)V * h * w;
  EXPECT_TRUE(c.count() == N && c.sh_degree == 1 && c.temporal());
  gs::Cloud cv = c;
  gs::convert_frame(&cv, gs::Frame::kOpenCv);
  // OpenCV -> glTF -> OpenCV turns a quaternion to -q (the same rotation).
  for (float& q : cv.rotations) { q = -q; }
  EXPECT_TRUE(held_(dir, "flat_means", cv.positions));
  EXPECT_TRUE(held_(dir, "flat_scales", cv.scales));
  EXPECT_TRUE(held_(dir, "flat_rotations", cv.rotations));
  EXPECT_TRUE(held_(dir, "flat_opacities", cv.opacities));
  EXPECT_TRUE(held_(dir, "flat_t", cv.times, 1.25, 1e-7));
  EXPECT_TRUE(held_(dir, "flat_cov_t", cv.time_variances, 1.25, 1e-3));
  EXPECT_TRUE(held_(dir, "flat_ms3_fwd", cv.vel_fwd));
  EXPECT_TRUE(held_(dir, "flat_ms3_bwd", cv.vel_bwd));
  EXPECT_TRUE(held_(dir, "flat_opacity_sh", cv.opacity_sh));
  std::printf("[n4] booked %.1f MB (run_bytes %.1f), after %zu\n",
              sink->booked / 1048576.0, gg->run_bytes(V, h, w) / 1048576.0,
              mgr->declared_scratch("generate-gaussians:gg"));
  EXPECT_TRUE(sink->booked == gg->run_bytes(V, h, w));
  EXPECT_TRUE(mgr->declared_scratch("generate-gaussians:gg") == 0);
  // Each frame file: the record baked at 0, 0.5, 1 (the frame the file
  // keeps), the same Gaussians kept.
  EXPECT_TRUE(save->written() == 1);
  for (int f = 0; f < 3; ++f) {
    const std::string p =
        SaveGaussiansStage::frame_path((out / "c.ply").string(), f);
    gs::Cloud fc, want = c;
    gs::bake_at_time(&want, 0.5f * (float)f, 0.004f);
    const bool rd = gs::read_ply(p, gs::Frame::kOpenCv, &fc, &err);
    ASSERT_TRUE(rd);
    if (!rd) { continue; }
    std::printf("[n4] %s: %zu Gaussians (of %zu)\n", p.c_str(), fc.count(),
                N);
    EXPECT_TRUE(fc.count() == want.count() && fc.count() > 0);
    if (fc.count() == want.count()) {
      EXPECT_TRUE(rel_l2_(fc.positions.data(), want.positions.data(),
                          want.positions.size()) < 1e-6);
      EXPECT_TRUE(rel_l2_(fc.opacities.data(), want.opacities.data(),
                          want.opacities.size()) < 1e-5);
    }
  }
  fs::remove_all(out);
}

// ---- memory -------------------------------------------------------------------

#include <atomic>
#include <chrono>
#include <thread>

namespace {

template <typename Fn>
std::size_t
n4_device_peak_(MetalCompute* mc, Fn&& fn)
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

// MEMORY: a load holds what weight_bytes() books, and a 4-D run's device
// growth stays within nopo4d_scratch_bytes() -- a camera's video, several
// cameras, a still scene, the 16-view full size.
TEST(nopo4d, a_run_holds_what_it_books)
{
  const char* md = env_("VPIPE_NOPO4D_TEST_MODEL_PATH");
  if (md == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MetalDepthAnything3::Config cfg;
  load_(mc, md, &cfg);   // the libraries and pipelines: the process's
  const std::uint64_t booked = MetalDepthAnything3::weight_bytes(md, -1);
  std::unique_ptr<MetalDepthAnything3> m;
  const std::size_t base = mc->memory_budget_settled().allocated;
  const std::size_t grew =
      n4_device_peak_(mc, [&] { m = load_(mc, md, &cfg); });
  const std::size_t now = mc->memory_budget_settled().allocated;
  const std::size_t kept = now > base ? now - base : 0;
  const std::uint64_t brief =
      MetalDepthAnything3::load_transient_bytes(md, -1);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  std::printf("[n4] held %.3f MB, booked %.3f, device kept %.3f, grew at "
              "most %.3f (a tensor's read %.3f)\n",
              m->held_bytes() / 1048576.0, booked / 1048576.0,
              kept / 1048576.0, grew / 1048576.0, brief / 1048576.0);
  EXPECT_TRUE(m->held_bytes() == booked);
  EXPECT_TRUE(kept <= booked);
  EXPECT_TRUE(grew <= booked + brief);
  struct Arm { int C, F, h, w; bool still; };
  const Arm arms[] = {{1, 4, 224, 392, false}, {3, 2, 280, 280, false},
                      {2, 1, 336, 336, true}, {4, 4, 448, 448, false}};
  for (const Arm& a : arms) {
    const int V = a.C * a.F;
    std::vector<std::vector<std::uint8_t>> pv(
        (std::size_t)V,
        std::vector<std::uint8_t>((std::size_t)3 * a.h * a.w));
    for (std::size_t i = 0; i < pv.size(); ++i) {
      for (std::size_t j = 0; j < pv[i].size(); ++j) {
        pv[i][j] = (std::uint8_t)((j * 31 + i * 7 + j / 977) & 255);
      }
    }
    MetalDepthAnything3::Input in;
    in.h = a.h;
    in.w = a.w;
    in.cameras = a.C;
    in.dynamic = true;
    for (const auto& p : pv) {
      MetalDepthAnything3::Picture pic;
      pic.data = p.data();
      in.views.push_back(pic);
    }
    if (!a.still) {
      for (int c = 0; c < a.C; ++c) {
        for (int f = 0; f < a.F; ++f) {
          in.timestamps.push_back(a.F > 1 ? (float)f / (a.F - 1) : 0.0f);
        }
      }
    }
    bool ok = true;
    std::string err;
    MetalDepthAnything3::Result r;
    auto run = [&] { ok = m->predict(in, &r, &err); };
    run();
    m->release_scratch();
    const std::uint64_t want =
        MetalDepthAnything3::nopo4d_scratch_bytes(cfg, V, a.C, a.h, a.w);
    const std::size_t g = n4_device_peak_(mc, run);
    if (!ok) { std::printf("[n4] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    std::printf("[n4]   %d x %d x %dx%d%s: grew %.2f MB, held %.2f, booked "
                "%.2f, %zu Gaussians\n", a.C, a.F, a.w, a.h,
                a.still ? " still" : "", g / 1048576.0,
                m->scratch_held() / 1048576.0, want / 1048576.0,
                r.dynamic.count());
    EXPECT_TRUE(g <= want);
    EXPECT_TRUE(m->scratch_held() <= want);
  }
}

#include <malloc/malloc.h>

namespace {

std::size_t
n4_heap_()
{
  malloc_statistics_t st{};
  malloc_zone_statistics(nullptr, &st);
  return (std::size_t)st.size_in_use;
}

}  // namespace

// MEMORY, the whole run through generate-gaussians: 2 cameras x 4 frames
// of a moving disc at 640 x 360 (resized to 448), fused by voxel -- the
// device's growth plus the host heap's (less what the test's source and
// sink hold) within the weights the plan books plus the run's booking.
TEST(nopo4d, a_whole_run_holds_what_it_books)
{
  const char* md = env_("VPIPE_NOPO4D_TEST_MODEL_PATH");
  if (md == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const int C = 2, F = 4, V = C * F, h = 360, w = 640;
  const std::size_t hw = (std::size_t)h * w;
  const std::uint64_t wb = MetalDepthAnything3::weight_bytes(md, -1);
  auto make = [&](std::unique_ptr<Pipeline>* pl, N4Sink** sink,
                  GenerateGaussiansStage** gg_out) {
    *pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<N4Views>(&sess, "src",
                                           std::vector<InEdge>{},
                                           FlexData::make_object());
    for (int c = 0; c < C; ++c) {
      for (int f = 0; f < F; ++f) {
        for (int ch = 0; ch < 3; ++ch) {
          for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
              const int cx = w / 3 + f * 30 + c * 40, cy = h / 2;
              const bool disc = (x - cx) * (x - cx) + (y - cy) * (y - cy) <
                                (h / 5) * (h / 5);
              const int v = ch == 0 ? (disc ? 220 : x * 255 / w)
                            : ch == 1 ? (disc ? 60 : y * 255 / h)
                                      : ((x ^ y) & 0x3f);
              src_u->px.push_back((std::uint8_t)v);
            }
          }
        }
      }
    }
    src_u->V = V;
    src_u->h = h;
    src_u->w = w;
    src_u->allocate_oports(1);
    auto* src = (*pl)->insert_stage(std::move(src_u));
    auto* mcs = (*pl)->insert_stage(std::make_unique<NoPo4DModelConfigStage>(
        &sess, "n4c", std::vector<InEdge>{},
        obj_({{"cameras", FlexData::make_int(C)}})));
    auto* gg = static_cast<GenerateGaussiansStage*>((*pl)->insert_stage(
        std::make_unique<GenerateGaussiansStage>(
            &sess, "gg",
            std::vector<InEdge>{{src, 0}, {nullptr, 0}, {nullptr, 0},
                                {mcs, 0}},
            obj_({{"hf_dir", FlexData::make_string(md)}}))));
    *sink = static_cast<N4Sink*>((*pl)->insert_stage(std::make_unique<N4Sink>(
        &sess, "sink", std::vector<InEdge>{{gg, 0}},
        FlexData::make_object())));
    *gg_out = gg;
  };
  auto run = [&](Pipeline* pl) {
    PipelineRuntime rt(pl, &sess);
    bool ok = rt.launch();
    if (ok) {
      rt.wait_idle();
      rt.stop();
    }
    return ok;
  };
  {
    // The pipelines and libraries a first run builds are the process's.
    std::unique_ptr<Pipeline> pl;
    N4Sink* s = nullptr;
    GenerateGaussiansStage* gg = nullptr;
    make(&pl, &s, &gg);
    run(pl.get());
  }
  std::unique_ptr<Pipeline> pl;
  N4Sink* sink = nullptr;
  GenerateGaussiansStage* gg = nullptr;
  make(&pl, &sink, &gg);
  const std::size_t d0 = mc->memory_budget_settled().allocated;
  const std::size_t h0 = n4_heap_();
  std::atomic<std::size_t> dp{d0}, hp{h0};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t a = mc->memory_budget().allocated;
      const std::size_t hh = n4_heap_();
      if (a > dp.load()) { dp.store(a); }
      if (hh > hp.load()) { hp.store(hh); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  const bool ok = run(pl.get());
  done.store(true);
  sampler.join();
  const std::size_t dev = dp.load() - d0, host = hp.load() - h0;
  std::size_t own = (std::size_t)V * hw * 3 * 2;   // the source's, a beat
  for (const auto& c : sink->clouds) {
    for (const auto& t : c.items) { own += t.byte_size(); }
  }
  const std::size_t used = dev + (host > own ? host - own : 0);
  std::printf("[n4] generate-gaussians, %d x %d x %dx%d: device +%.1f MB, "
              "host +%.1f (the test's own %.1f) = %.1f against weights %.1f "
              "+ booked %.1f; %lld Gaussians\n", C, F, w, h,
              dev / 1048576.0, host / 1048576.0, own / 1048576.0,
              used / 1048576.0, wb / 1048576.0, sink->booked / 1048576.0,
              sink->clouds.empty() ? 0ll
                                   : (long long)gs::count(sink->clouds[0]));
  EXPECT_TRUE(ok && sink->clouds.size() == 1);
  EXPECT_TRUE(used <= wb + sink->booked);
}
