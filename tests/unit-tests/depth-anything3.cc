// Depth Anything 3 (generative-models/depth-anything-3/) against the
// reference's own network.
//
// Goldens come from tools/dump_depth_anything3_golden.py: the reference's
// modules built from the checkpoint's config.json, fp32 on the CPU the
// truth, its bf16 autocast (the backbone bf16, the heads fp32) the bar.
//
//   VPIPE_DA3_GOLDEN           the dumper's --out for one checkpoint (its
//                              unposed / posed / two cases)
//   VPIPE_DA3_TEST_MODEL_PATH  that checkpoint's folder (DA3-SMALL,
//                              DA3-GIANT-1.1, ...)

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

// <dir>/<name>.bin with its .json (dtype, shape), as f32 (or bytes).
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

std::unique_ptr<MetalDepthAnything3>
load_(MetalCompute* mc, const std::string& dir,
      MetalDepthAnything3::Config* cfg_out = nullptr)
{
  MetalDepthAnything3::Config cfg;
  std::string err;
  if (!MetalDepthAnything3::config_from_dir(dir, &cfg, &err)) {
    std::printf("[da3] config: %s\n", err.c_str());
    return nullptr;
  }
  if (cfg_out != nullptr) { *cfg_out = cfg; }
  auto m = MetalDepthAnything3::load(genai::WeightSet::open(dir, nullptr),
                                     mc, cfg, &err);
  if (!m) { std::printf("[da3] load: %s\n", err.c_str()); }
  return m;
}

// Ours, and the reference's bf16, against fp32: ours within `bar` times
// the bf16 distance (at least `floor`).
bool
held_(const fs::path& dir, const std::string& name,
      const std::vector<float>& ours, double bar = 1.25,
      double floor = 0.0)
{
  std::vector<float> f32, b16;
  if (!golden_(dir, name, &f32) || f32.size() != ours.size()) {
    std::printf("[da3] %-12s missing or %zu != %zu\n", name.c_str(),
                f32.size(), ours.size());
    return false;
  }
  const double d = rel_l2_(ours.data(), f32.data(), f32.size());
  double b = 0.0;
  if (golden_(dir / "bf16", name, &b16) && b16.size() == f32.size()) {
    b = rel_l2_(b16.data(), f32.data(), f32.size());
  }
  std::printf("[da3] %-12s ours %.5f  ref bf16 %.5f  (x bf16 %.2f)\n",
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

// The views of a case, planar [3, h, w] each.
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

}  // namespace

// Each case: the taps and camera tokens, depth and confidence, the cameras
// and -- on the Giant -- the Gaussian head and the Gaussians, against fp32
// beside the reference's bf16.
TEST(depth_anything3, matches_reference)
{
  const char* g = env_("VPIPE_DA3_GOLDEN");
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) {
    std::printf("[da3] SKIP: VPIPE_DA3_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  MetalDepthAnything3::Config cfg;
  auto m = load_(mc, md, &cfg);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  std::string err;
  const std::uint64_t booked = MetalDepthAnything3::weight_bytes(md, -1);
  std::printf("[da3] held %.1f MB, booked %.1f MB\n",
              m->held_bytes() / 1048576.0, booked / 1048576.0);
  EXPECT_TRUE(m->held_bytes() == booked);
  int ran = 0;
  for (const char* c : {"unposed", "two", "posed", "one", "posed1"}) {
    const fs::path dir = fs::path(g) / c;
    if (!fs::exists(dir)) { continue; }
    int V = 0, h = 0, w = 0;
    const auto pics = views_(dir, &V, &h, &w);
    ASSERT_TRUE(!pics.empty());
    if (pics.empty()) { continue; }
    MetalDepthAnything3::Input in;
    in.h = h;
    in.w = w;
    for (const auto& p : pics) {
      MetalDepthAnything3::Picture pic;
      pic.data = p.data();
      in.views.push_back(pic);
    }
    const int ref = (int)meta_num_(dir, "ref_index");
    in.force_ref = ref;
    // One posed view: the reference's Gaussians are NaN there (Umeyama on
    // one camera has no scale), ours as theirs -- not held.
    in.gaussians = cfg.gs && std::string(c) != "posed1";
    const bool given = std::string(c) == "posed" ||
                       std::string(c) == "posed1";
    if (given) {
      std::vector<float> e, k;
      if (!golden_(dir, "given_extrinsics", &e) ||
          !golden_(dir, "given_intrinsics", &k)) {
        continue;
      }
      for (int v = 0; v < V; ++v) {
        std::array<float, 16> a;
        std::array<float, 9> b;
        std::copy(e.begin() + v * 16, e.begin() + v * 16 + 16, a.begin());
        std::copy(k.begin() + v * 9, k.begin() + v * 9 + 9, b.begin());
        in.w2c.push_back(a);
        in.K.push_back(b);
      }
    }
    MetalDepthAnything3::Debug dbg;
    m->set_debug(&dbg);
    MetalDepthAnything3::Result r;
    const bool ok = m->predict(in, &r, &err);
    if (!ok) { std::printf("[da3] %s: %s\n", c, err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    ++ran;
    std::printf("[da3] case %s: %d views %dx%d, reference view %d (ours "
                "%d, fp32 %d)\n",
                c, V, w, h, r.ref_view, r.natural_ref_view, ref);
    if (ref >= 0) { EXPECT_TRUE(r.natural_ref_view == ref); }
    for (int k = 0; k < 4; ++k) {
      EXPECT_TRUE(held_(dir, fmt("tap{}", k)(), dbg.taps[k]));
    }
    EXPECT_TRUE(held_(dir, "camtok3", dbg.cam_tokens[3]));
    if (!dbg.enc_tokens.empty()) {
      EXPECT_TRUE(held_(dir, "enc_tokens", dbg.enc_tokens, 1.25, 2e-3));
      std::vector<float> ne;
      if (golden_(dir, "normalized_extrinsics", &ne)) {
        const auto ours = flat_(dbg.normalized_w2c);
        EXPECT_TRUE(rel_l2_(ours.data(), ne.data(), ne.size()) < 1e-5);
      }
    }
    EXPECT_TRUE(held_(dir, "depth", r.depth));
    if (cfg.head == MetalDepthAnything3::Config::Head::kDpt) {
      // The mono / metric head: no confidence, no cameras; the head's own
      // depth, its sky, and the reference's sky step on the reference's
      // own planes (exact: under 100,000 pixels it draws no sample).
      EXPECT_TRUE(r.conf.empty() && r.w2c.empty() && r.K.empty());
      EXPECT_TRUE(held_(dir, "depth_raw", r.raw_depth));
      // The sky by its mask (a picture with none reads near 0 everywhere,
      // where a relative distance means nothing): ours and the bf16 run
      // each against fp32's pixels at or past the threshold.
      std::vector<float> sky32, sky16;
      if (golden_(dir, "sky", &sky32) && sky32.size() == r.sky.size()) {
        auto flips = [&](const std::vector<float>& a) {
          std::size_t f = 0;
          for (std::size_t i = 0; i < a.size(); ++i) {
            f += (a[i] >= MetalDepthAnything3::kSkyThreshold) !=
                         (sky32[i] >= MetalDepthAnything3::kSkyThreshold)
                     ? 1
                     : 0;
          }
          return (double)f / (double)a.size();
        };
        const double fo = flips(r.sky);
        const double fb = golden_(dir / "bf16", "sky", &sky16) &&
                                  sky16.size() == sky32.size()
                              ? flips(sky16)
                              : 0.0;
        std::printf("[da3] sky mask: ours %.5f of pixels flipped, ref bf16 "
                    "%.5f\n", fo, fb);
        EXPECT_TRUE(fo <= std::max(1.25 * fb, 1e-3));
        std::size_t n32 = 0;
        for (float v : sky32) {
          n32 += v >= MetalDepthAnything3::kSkyThreshold ? 1 : 0;
        }
        if (n32 * 100 >= sky32.size()) {
          EXPECT_TRUE(held_(dir, "sky", r.sky));
        }
      } else {
        EXPECT_TRUE(false);
      }
      std::vector<float> raw, sky, after;
      if (golden_(dir, "depth_raw", &raw) && golden_(dir, "sky", &sky) &&
          golden_(dir, "depth", &after)) {
        std::size_t n_sky = 0;
        for (float v : sky) {
          n_sky += v >= MetalDepthAnything3::kSkyThreshold ? 1 : 0;
        }
        MetalDepthAnything3::sky_to_far(sky, &raw);
        const double d = rel_l2_(raw.data(), after.data(), after.size());
        std::printf("[da3] sky step: %zu of %zu pixels sky, %.3g from "
                    "the reference's\n", n_sky, sky.size(), d);
        EXPECT_TRUE(d < 1e-6);
      }
    } else {
      EXPECT_TRUE(held_(dir, "conf", r.conf));
      EXPECT_TRUE(held_(dir, "extrinsics", flat_(r.w2c), 1.25, 1e-3));
      EXPECT_TRUE(held_(dir, "intrinsics", flat_(r.K), 1.25, 1e-3));
    }
    if (in.gaussians) {
      EXPECT_TRUE(held_(dir, "raw_gs", dbg.raw_gs));
      EXPECT_TRUE(held_(dir, "densities", dbg.densities));
      const auto& gg = r.gaussians;
      EXPECT_TRUE(held_(dir, "means", gg.means));
      EXPECT_TRUE(held_(dir, "scales", gg.scales));
      EXPECT_TRUE(held_(dir, "rotations", gg.rotations));
      EXPECT_TRUE(held_(dir, "harmonics", gg.sh));
      EXPECT_TRUE(held_(dir, "opacities", gg.opacities));
      const double ps = meta_num_(dir, "pose_scale");
      std::printf("[da3] pose scale ours %.5f, fp32 %.5f\n", r.pose_scale,
                  ps);
    }
  }
  std::printf("[da3] %d case(s) run\n", ran);
  EXPECT_TRUE(ran > 0);
}

// ---- through generate-gaussians --------------------------------------------

#include "apple-silicon/tensor-beat.h"
#include "common/job.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/camera-record.h"
#include "stages/vision/camera-join.h"
#include "stages/gaussians/gaussians-format.h"
#include "stages/gaussians/generate-gaussians-stage.h"
#include "stages/gaussians/save-gaussians-stage.h"
#include "stages/vision/depth-anything-3-model-config-stage.h"

#include <cstring>

namespace {

namespace gs = vpipe::gaussians;

class ViewsSource : public TypedStage<ViewsSource> {
public:
  static constexpr const char* kTypeName = "ut-da3-src";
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

class CloudSink : public TypedStage<CloudSink> {
public:
  static constexpr const char* kTypeName = "ut-da3-sink";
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

TEST(depth_anything3, the_config_stage_checks_its_keys)
{
  Session sess;
  auto bad = [&](FlexData cfg) {
    DepthAnything3ModelConfigStage s(&sess, "c", {}, std::move(cfg));
    return !s.config_error().empty();
  };
  EXPECT_TRUE(!bad(FlexData::make_object()));
  EXPECT_TRUE(!bad(obj_({{"process_res", FlexData::make_int(378)},
                         {"sh_degree", FlexData::make_int(2)}})));
  EXPECT_TRUE(bad(obj_({{"process_res", FlexData::make_int(100)}})));
  EXPECT_TRUE(bad(obj_({{"process_res_method",
                         FlexData::make_string("fit")}})));
  EXPECT_TRUE(bad(obj_({{"depth_percentile", FlexData::make_real(0)}})));
  EXPECT_TRUE(bad(obj_({{"prune_border", FlexData::make_int(1)}})));
  // A video's overlap under half its window (a frame shared with the
  // clip before is never held again for the clip after).
  auto clips = [](int win, int ov) {
    return obj_({{"window", FlexData::make_int(win)},
                 {"overlap", FlexData::make_int(ov)}});
  };
  EXPECT_TRUE(!bad(clips(5, 2)) && !bad(clips(3, 1)) && !bad(clips(1, 4)));
  EXPECT_TRUE(bad(clips(4, 2)) && bad(clips(2, 1)) && bad(clips(8, 8)));
  DepthAnything3ModelConfigStage s(
      &sess, "c", {}, obj_({{"process_res", FlexData::make_int(378)}}));
  const FlexData r = s.resolved_config();
  EXPECT_TRUE(r.as_object().at("model_family").as_string() ==
              "depth-anything-3");
  EXPECT_TRUE(r.as_object().contains("process_res") &&
              !r.as_object().contains("sh_degree"));
  // The reference's sizes: 1920 x 1080 to 504 x 280 (283.5 -> 284 -> 280),
  // 640 x 480 to 504 x 378, a crop flooring.
  genai::DepthAnything3Params p;
  int ph = 0, pw = 0;
  p.processed_size(1080, 1920, &ph, &pw);
  EXPECT_TRUE(ph == 280 && pw == 504);
  p.processed_size(480, 640, &ph, &pw);
  EXPECT_TRUE(ph == 378 && pw == 504);
  p.process_res_method = "lower_bound_crop";
  p.processed_size(480, 640, &ph, &pw);
  EXPECT_TRUE(ph == 504 && pw == 672);
}

// The unposed Giant case through generate-gaussians with nothing pruned
// and every harmonic kept: the cloud is the adapter's Gaussians (back in
// OpenCV's frame), and the plan's booking is the run's.
TEST(depth_anything3, the_stage_makes_the_references_cloud)
{
  const char* g = env_("VPIPE_DA3_GOLDEN");
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) {
    std::printf("[da3] SKIP: VPIPE_DA3_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  MetalDepthAnything3::Config cfg;
  if (!MetalDepthAnything3::config_from_dir(md, &cfg, nullptr) || !cfg.gs) {
    std::printf("[da3] SKIP: not a Giant (no Gaussian head)\n");
    return;
  }
  const fs::path dir = fs::path(g) / "unposed";
  int V = 0, h = 0, w = 0;
  const auto pics = views_(dir, &V, &h, &w);
  ASSERT_TRUE(!pics.empty());
  if (pics.empty()) { return; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<ViewsSource>(&sess, "src",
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
  auto* mcs =
      pl->insert_stage(std::make_unique<DepthAnything3ModelConfigStage>(
          &sess, "dac", std::vector<InEdge>{},
          obj_({{"process_res", FlexData::make_int(std::max(h, w))},
                {"sh_degree", FlexData::make_int(2)},
                {"prune_border", FlexData::make_bool(false)},
                {"depth_percentile", FlexData::make_real(1.0)}})));
  auto* gg = static_cast<GenerateGaussiansStage*>(pl->insert_stage(
      std::make_unique<GenerateGaussiansStage>(
          &sess, "gg",
          std::vector<InEdge>{{src, 0}, {nullptr, 0}, {nullptr, 0},
                              {mcs, 0}},
          obj_({{"hf_dir", FlexData::make_string(md)}}))));
  // Before a beat, the launch books 12 views (a 1024^2 source resized),
  // not one.
  {
    const std::uint64_t launch = gg->declare_memory().scratch;
    std::printf("[da3] launch books %.1f MB (12 views %.1f, one %.1f)\n",
                launch / 1048576.0, gg->run_bytes(12, 1024, 1024) / 1048576.0,
                gg->run_bytes(1, 1024, 1024) / 1048576.0);
    EXPECT_TRUE(launch == gg->run_bytes(12, 1024, 1024));
  }
  auto* sink = static_cast<CloudSink*>(pl->insert_stage(
      std::make_unique<CloudSink>(&sess, "sink",
                                  std::vector<InEdge>{{gg, 0}},
                                  FlexData::make_object())));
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
  EXPECT_TRUE(c.count() == N && c.sh_degree == 2);
  gs::convert_frame(&c, gs::Frame::kOpenCv);
  EXPECT_TRUE(held_(dir, "means", c.positions));
  EXPECT_TRUE(held_(dir, "scales", c.scales));
  EXPECT_TRUE(held_(dir, "opacities", c.opacities));
  // The record's SH is [N, K, 3]; the golden's [N, 3, K].
  std::vector<float> sh(c.sh.size());
  const int K = 9;
  for (std::size_t i = 0; i < N; ++i) {
    for (int k = 0; k < K; ++k) {
      for (int ch = 0; ch < 3; ++ch) {
        sh[(i * 3 + ch) * K + k] = c.sh[(i * K + k) * 3 + ch];
      }
    }
  }
  EXPECT_TRUE(held_(dir, "harmonics", sh));
  std::printf("[da3] booked %.1f MB (run_bytes %.1f), after %zu\n",
              sink->booked / 1048576.0, gg->run_bytes(V, h, w) / 1048576.0,
              mgr->declared_scratch("generate-gaussians:gg"));
  EXPECT_TRUE(sink->booked == gg->run_bytes(V, h, w));
  EXPECT_TRUE(mgr->declared_scratch("generate-gaussians:gg") == 0);
}

#include <atomic>
#include <chrono>
#include <thread>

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

// MEMORY: a load holds what weight_bytes() books off the header, and a
// call's device growth stays within scratch_bytes() -- views of a few
// sizes, posed and not, the Gaussians where the model has them.
TEST(depth_anything3, a_run_holds_what_it_books)
{
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (md == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MetalDepthAnything3::Config cfg;
  ASSERT_TRUE(MetalDepthAnything3::config_from_dir(md, &cfg, nullptr));
  const std::uint64_t booked = MetalDepthAnything3::weight_bytes(md, -1);
  load_(mc, md);   // the libraries and pipelines: the process's
  std::unique_ptr<MetalDepthAnything3> m;
  const std::size_t base = mc->memory_budget_settled().allocated;
  const std::size_t grew = device_peak_of_(mc, [&] { m = load_(mc, md); });
  const std::size_t now = mc->memory_budget_settled().allocated;
  const std::size_t kept = now > base ? now - base : 0;
  const std::uint64_t brief =
      MetalDepthAnything3::load_transient_bytes(md, -1);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  std::printf("[da3] held %.3f MB, booked %.3f, device kept %.3f, grew at "
              "most %.3f (a tensor's read %.3f)\n",
              m->held_bytes() / 1048576.0, booked / 1048576.0,
              kept / 1048576.0, grew / 1048576.0, brief / 1048576.0);
  EXPECT_TRUE(m->held_bytes() == booked);
  EXPECT_TRUE(kept <= booked);
  EXPECT_TRUE(grew <= booked + brief);
  struct Arm { int V, h, w; bool posed; };
  const Arm arms[] = {{1, 280, 504, false}, {4, 210, 378, false},
                      {3, 378, 504, true}, {2, 504, 504, false}};
  for (const Arm& a : arms) {
    std::vector<std::vector<std::uint8_t>> pv(
        (std::size_t)a.V,
        std::vector<std::uint8_t>((std::size_t)3 * a.h * a.w));
    for (std::size_t i = 0; i < pv.size(); ++i) {
      for (std::size_t j = 0; j < pv[i].size(); ++j) {
        pv[i][j] = (std::uint8_t)((j * 31 + i * 7 + j / 977) & 255);
      }
    }
    MetalDepthAnything3::Input in;
    in.h = a.h;
    in.w = a.w;
    in.gaussians = cfg.gs;
    for (const auto& p : pv) {
      MetalDepthAnything3::Picture pic;
      pic.data = p.data();
      in.views.push_back(pic);
    }
    if (a.posed) {
      for (int v = 0; v < a.V; ++v) {
        std::array<float, 16> e{};
        e[0] = e[5] = e[10] = e[15] = 1.0f;
        e[3] = 0.3f * (float)v;
        std::array<float, 9> K{};
        K[0] = K[4] = 0.8f * (float)a.w;
        K[2] = a.w / 2.0f;
        K[5] = a.h / 2.0f;
        K[8] = 1.0f;
        in.w2c.push_back(e);
        in.K.push_back(K);
      }
    }
    bool ok = true;
    std::string err;
    MetalDepthAnything3::Result r;
    auto run = [&] { ok = m->predict(in, &r, &err); };
    run();
    m->release_scratch();
    const std::uint64_t want =
        MetalDepthAnything3::scratch_bytes(cfg, a.V, a.h, a.w, cfg.gs);
    const std::size_t g = device_peak_of_(mc, run);
    if (!ok) { std::printf("[da3] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    std::printf("[da3]   %d x %dx%d%s: grew %.2f MB, held %.2f, booked "
                "%.2f\n", a.V, a.w, a.h, a.posed ? " posed" : "",
                g / 1048576.0, m->scratch_held() / 1048576.0,
                want / 1048576.0);
    EXPECT_TRUE(g <= want);
    EXPECT_TRUE(m->scratch_held() <= want);
  }
}

// THE EXPORT: the stage's defaults (border trimmed, each view's depth kept
// to its 0.9 quantile, the DC term) written by save-gaussians as a 3DGS
// PLY, against the reference's save_gaussian_ply mask (export_mask.bin,
// written beside the golden by its lines run over the golden's fp32
// depth) and the golden's fp32 Gaussians at the kept pixels, in order.
TEST(depth_anything3, the_export_keeps_the_references_gaussians)
{
  const char* g = env_("VPIPE_DA3_GOLDEN");
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) { return; }
  MetalDepthAnything3::Config cfg;
  if (!MetalDepthAnything3::config_from_dir(md, &cfg, nullptr) || !cfg.gs) {
    return;
  }
  const fs::path dir = fs::path(g) / "unposed";
  std::vector<std::uint8_t> mask;
  {
    std::ifstream f(dir / "export_mask.bin", std::ios::binary);
    mask.assign(std::istreambuf_iterator<char>(f),
                std::istreambuf_iterator<char>());
  }
  if (mask.empty()) {
    std::printf("[da3] SKIP: no export_mask.bin beside the golden\n");
    return;
  }
  int V = 0, h = 0, w = 0;
  const auto pics = views_(dir, &V, &h, &w);
  ASSERT_TRUE(mask.size() == (std::size_t)V * h * w);
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  const fs::path out = fs::temp_directory_path() / "vpipe-da3-test";
  fs::create_directories(out);
  const std::string ply = (out / "export.ply").string();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<ViewsSource>(&sess, "src",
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
  auto* mcs =
      pl->insert_stage(std::make_unique<DepthAnything3ModelConfigStage>(
          &sess, "dac", std::vector<InEdge>{},
          obj_({{"process_res", FlexData::make_int(std::max(h, w))}})));
  auto* gg = pl->insert_stage(std::make_unique<GenerateGaussiansStage>(
      &sess, "gg",
      std::vector<InEdge>{{src, 0}, {nullptr, 0}, {nullptr, 0}, {mcs, 0}},
      obj_({{"hf_dir", FlexData::make_string(md)}})));
  pl->insert_stage(std::make_unique<SaveGaussiansStage>(
      &sess, "save", std::vector<InEdge>{{gg, 0}},
      obj_({{"path", FlexData::make_string(ply)}})));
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
  gs::Cloud c;
  std::string err;
  ASSERT_TRUE(gs::read_ply(ply, gs::Frame::kOpenCv, &c, &err));
  // read_ply hands back glTF's frame; the golden is OpenCV's.
  gs::convert_frame(&c, gs::Frame::kOpenCv);
  std::size_t kept = 0;
  for (std::uint8_t m : mask) { kept += m != 0; }
  std::printf("[da3] exported %zu Gaussians, the reference's mask %zu\n",
              c.count(), kept);
  EXPECT_TRUE(c.sh_degree == 0);
  // Our depth decides pixels within a hair of a view's quantile; a few
  // may go the other way.
  const double off = std::fabs((double)c.count() - (double)kept);
  EXPECT_TRUE(off <= 1e-3 * (double)kept);
  // The PLY's Gaussians against the reference's kept pixels, both in
  // raster order: a banded alignment (each side may skip a few -- the
  // pixels at a view's quantile our depth puts the other way), a match
  // costing its distance over the mean's length, a skip 1.
  std::vector<float> gm, gop;
  ASSERT_TRUE(golden_(dir, "means", &gm) && golden_(dir, "opacities", &gop));
  std::vector<std::size_t> ks;
  for (std::size_t i = 0; i < mask.size(); ++i) {
    if (mask[i] != 0) { ks.push_back(i); }
  }
  constexpr int kBand = 64;                // j - i in [-kBand, kBand]
  constexpr int kW = 2 * kBand + 1;
  const std::size_t n = c.count(), m = ks.size();
  auto cost = [&](std::size_t i, std::size_t j) {
    const float* q = &c.positions[i * 3];
    const float* r = &gm[ks[j] * 3];
    return (double)std::hypot(q[0] - r[0], q[1] - r[1], q[2] - r[2]) /
           std::max(1e-6, (double)std::hypot(r[0], r[1], r[2]));
  };
  // D[i][k]: the best cost of PLY[0, i) against kept[0, i + k - kBand);
  // the move into each cell (0 match, 1 skip PLY, 2 skip kept).
  std::vector<float> D((n + 1) * kW, INFINITY);
  std::vector<std::uint8_t> mv((n + 1) * kW, 0);
  auto at = [&](std::size_t i, int k) -> float& { return D[i * kW + k]; };
  for (int k = kBand; k < kW && (std::size_t)(k - kBand) <= m; ++k) {
    at(0, k) = 1.0f * (float)(k - kBand);
    mv[k] = 2;
  }
  for (std::size_t i = 1; i <= n; ++i) {
    for (int k = 0; k < kW; ++k) {
      const long long j = (long long)i + k - kBand;
      if (j < 0 || j > (long long)m) { continue; }
      float best = INFINITY;
      std::uint8_t how = 0;
      if (j >= 1 && at(i - 1, k) < INFINITY) {           // match
        best = at(i - 1, k) + (float)cost(i - 1, (std::size_t)j - 1);
      }
      if (k + 1 < kW && at(i - 1, k + 1) + 1.0 < best) {   // skip PLY
        best = at(i - 1, k + 1) + 1.0;
        how = 1;
      }
      if (k >= 1 && at(i, k - 1) + 1.0 < best) {           // skip kept
        best = at(i, k - 1) + 1.0;
        how = 2;
      }
      at(i, k) = best;
      mv[i * kW + k] = how;
    }
  }
  const int kend = (int)((long long)m - (long long)n) + kBand;
  ASSERT_TRUE(kend >= 0 && kend < kW && at(n, kend) < INFINITY);
  if (kend < 0 || kend >= kW) { return; }
  std::vector<float> ours, means, opa, opg;
  std::size_t differ = 0;
  {
    std::size_t i = n;
    int k = kend;
    while (i > 0 || k != kBand) {
      const std::uint8_t how = mv[i * kW + k];
      const std::size_t j = (std::size_t)((long long)i + k - kBand);
      if (how == 0 && i > 0) {
        for (int t = 2; t >= 0; --t) {
          ours.push_back(c.positions[(i - 1) * 3 + t]);
          means.push_back(gm[ks[j - 1] * 3 + t]);
        }
        opa.push_back(c.opacities[i - 1]);
        opg.push_back(gop[ks[j - 1]]);
        --i;
      } else if (how == 1) {
        ++differ;
        --i;
        ++k;
      } else {
        ++differ;
        --k;
      }
    }
  }
  const double dm = rel_l2_(ours.data(), means.data(), means.size());
  const double dop = rel_l2_(opa.data(), opg.data(), opg.size());
  std::printf("[da3] the kept Gaussians: %zu pixels kept on one side only; "
              "means %.5f, opacities %.5f from fp32\n", differ, dm, dop);
  EXPECT_TRUE(differ <= 1 + kept / 1000);
  EXPECT_TRUE(dm < 0.01 && dop < 0.01);
}

#include "generative-models/relayvsr/relayvsr-ops.h"

// THE M5 TIERS: matrix cores on every arm, then each int8 tier and
// SageAttention (QK, + P*V) on the unposed case -- engaged, the weights
// held as booked, a call's growth within its booking, and depth / the
// Gaussians within a gross bar of the reference's bf16 distance (the int8
// arms are lossy by design; the bar catches a broken route, not a tier's
// rounding).
TEST(depth_anything3, the_m5_tiers_hold_their_bars)
{
  const char* g = env_("VPIPE_DA3_GOLDEN");
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) {
    std::printf("[da3] SKIP: no matrix cores\n");
    return;
  }
  const fs::path dir = fs::path(g) / "unposed";
  int V = 0, h = 0, w = 0;
  const auto pics = views_(dir, &V, &h, &w);
  ASSERT_TRUE(!pics.empty());
  if (pics.empty()) { return; }
  struct Arm {
    const char* name;
    int tier;
    bool sage, pv8;
    double bar;
  };
  const Arm arms[] = {{"f16", -1, false, false, 1.25},
                      {"accurate", 0, false, false, 4.0},
                      {"fast", 1, false, false, 6.0},
                      {"token", 2, false, false, 6.0},
                      {"token_plain", 3, false, false, 12.0},
                      {"sage", -1, true, false, 4.0},
                      {"sage+pv8", -1, true, true, 6.0},
                      {"token+sage+pv8", 2, true, true, 8.0}};
  const char* only = env_("VPIPE_DA3_ARMS");
  for (const Arm& a : arms) {
    if (only != nullptr &&
        std::string(only).find(a.name) == std::string::npos) {
      continue;
    }
    MetalDepthAnything3::Config cfg;
    ASSERT_TRUE(MetalDepthAnything3::config_from_dir(md, &cfg, nullptr));
    cfg.i8_tier = a.tier < 0 ? -1
                             : genai::relayvsr::effective_i8_tier(a.tier, true);
    cfg.sage_attn = a.sage;
    cfg.sage_pv8 = a.pv8;
    cfg.autotune = false;
    // The golden's attention (4 x 406 rows across the views) is under
    // Sage's 2048-row line: the Sage arms lower it so Sage runs.
    if (a.sage) {
      setenv("VPIPE_DA3_SAGE_MIN_ROWS", "256", 1);
      std::printf("[da3] %s: VPIPE_DA3_SAGE_MIN_ROWS=256 (the golden's "
                  "attention is under the 2048-row line)\n", a.name);
    } else {
      unsetenv("VPIPE_DA3_SAGE_MIN_ROWS");
    }
    std::string err;
    auto m = MetalDepthAnything3::load(genai::WeightSet::open(md, nullptr),
                                       mc, cfg, &err);
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    const std::uint64_t booked =
        MetalDepthAnything3::weight_bytes(md, cfg.i8_tier);
    MetalDepthAnything3::Input in;
    in.h = h;
    in.w = w;
    in.gaussians = cfg.gs;
    in.force_ref = (int)meta_num_(dir, "ref_index");
    for (const auto& p : pics) {
      MetalDepthAnything3::Picture pic;
      pic.data = p.data();
      in.views.push_back(pic);
    }
    MetalDepthAnything3::Result r;
    bool ok = m->predict(in, &r, &err);   // the pipelines: the process's
    m->release_scratch();
    const std::size_t grew =
        device_peak_of_(mc, [&] { ok = m->predict(in, &r, &err); });
    const std::uint64_t want =
        MetalDepthAnything3::scratch_bytes(m->config(), V, h, w, cfg.gs);
    if (!ok) { std::printf("[da3] %s: %s\n", a.name, err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    std::printf("[da3] %-15s matrix cores %d, int8 GEMMs %ld, Sage %ld "
                "(+P*V %ld); held %.1f MB booked %.1f; grew %.1f MB of "
                "%.1f\n", a.name, (int)m->uses_matrix_cores(),
                m->i8_gemms(), m->sage_calls(), m->sage_pv8_calls(),
                m->held_bytes() / 1048576.0, booked / 1048576.0,
                grew / 1048576.0, want / 1048576.0);
    EXPECT_TRUE(m->uses_matrix_cores());
    EXPECT_TRUE(a.tier < 0 || m->i8_gemms() > 0);
    EXPECT_TRUE(!a.sage || m->sage_calls() > 0);
    EXPECT_TRUE(!a.pv8 || m->sage_pv8_calls() > 0);
    EXPECT_TRUE(m->held_bytes() == booked);
    EXPECT_TRUE(grew <= want);
    EXPECT_TRUE(held_(dir, "depth", r.depth, a.bar));
    if (cfg.gs) {
      EXPECT_TRUE(held_(dir, "means", r.gaussians.means, a.bar));
      EXPECT_TRUE(held_(dir, "opacities", r.gaussians.opacities, a.bar));
    }
  }
  unsetenv("VPIPE_DA3_SAGE_MIN_ROWS");
}

#include "stages/vision/depth-estimate-stage.h"

namespace {

// One planar [3, h, w] frame a beat.
class FramesSource : public TypedStage<FramesSource> {
public:
  static constexpr const char* kTypeName = "ut-da3-frames";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> frames;
  int h = 0, w = 0;
  std::size_t next = 0;
  void reset_run_state() override { next = 0; }
  Job process(RuntimeContext& ctx) override
  {
    if (next >= frames.size()) {
      ctx.signal_done();
      co_return;
    }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, h, w};
    b->resize_contiguous(frames[next].size());
    std::memcpy(b->as_u8(), frames[next].data(), frames[next].size());
    b->sideband = FlexData::make_object();
    b->sideband.as_object().insert_or_assign(
        "frame", FlexData::make_uint(next));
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

class PlaneSink : public TypedStage<PlaneSink> {
public:
  static constexpr const char* kTypeName = "ut-da3-planes";
  using TypedStage::TypedStage;
  std::vector<std::vector<float>> got;
  std::vector<FlexData> sb;
  std::size_t booked = 0;
  void reset_run_state() override
  {
    got.clear();
    sb.clear();
  }
  Job process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    if (const auto* t = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      const float* f = t->as_f32();
      std::size_t n = 1;
      for (auto d : t->shape) { n *= (std::size_t)d; }
      got.emplace_back(f, f + n);
      sb.push_back(t->sideband);
    }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = mgr->declared_scratch("depth-estimate:de");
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

// Each beat's FlexData (depth-estimate's cameras).
class FlexSink : public TypedStage<FlexSink> {
public:
  static constexpr const char* kTypeName = "ut-da3-flex";
  using TypedStage::TypedStage;
  std::vector<FlexData> got;
  void reset_run_state() override { got.clear(); }
  Job process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    if (const auto* f = dynamic_cast<const FlexDataPayload*>(in.get())) {
      got.push_back(f->data);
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

struct DepthRun {
  bool ok = false;
  std::vector<std::vector<float>> depth, conf, sky;
  std::vector<FlexData> sb, cams;
  std::size_t booked = 0, after = 1, run_bytes = 0;
  int loads = 0;
};

DepthRun
run_depth_(const std::string& md,
           const std::vector<std::vector<std::uint8_t>>& frames, int h,
           int w, const char* mode, FlexData mcfg, float f_px = 0.0f)
{
  DepthRun r;
  Session sess;
  if (sess.metal_compute() == nullptr) { return r; }
  auto* mgr = sess.services()->generative_model_manager();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<FramesSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
  src_u->frames = frames;
  src_u->h = h;
  src_u->w = w;
  src_u->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(src_u));
  auto* mcs =
      pl->insert_stage(std::make_unique<DepthAnything3ModelConfigStage>(
          &sess, "dac", std::vector<InEdge>{}, std::move(mcfg)));
  auto* de = static_cast<DepthEstimateStage*>(pl->insert_stage(
      std::make_unique<DepthEstimateStage>(
          &sess, "de",
          std::vector<InEdge>{{src, 0}, {nullptr, 0}, {mcs, 0}},
          obj_({{"hf_dir", FlexData::make_string(md)},
                {"mode", FlexData::make_string(mode)},
                {"f_px", FlexData::make_real(f_px)}}))));
  auto* sd = static_cast<PlaneSink*>(pl->insert_stage(
      std::make_unique<PlaneSink>(&sess, "sd", std::vector<InEdge>{{de, 0}},
                                  FlexData::make_object())));
  auto* sc = static_cast<PlaneSink*>(pl->insert_stage(
      std::make_unique<PlaneSink>(&sess, "sc", std::vector<InEdge>{{de, 3}},
                                  FlexData::make_object())));
  auto* sk = static_cast<FlexSink*>(pl->insert_stage(
      std::make_unique<FlexSink>(&sess, "sk", std::vector<InEdge>{{de, 4}},
                                 FlexData::make_object())));
  auto* ss = static_cast<PlaneSink*>(pl->insert_stage(
      std::make_unique<PlaneSink>(&sess, "ss", std::vector<InEdge>{{de, 5}},
                                  FlexData::make_object())));
  {
    PipelineRuntime rt(pl.get(), &sess);
    r.ok = rt.launch();
    if (r.ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  r.depth = std::move(sd->got);
  r.conf = std::move(sc->got);
  r.sb = std::move(sd->sb);
  r.cams = std::move(sk->got);
  r.sky = std::move(ss->got);
  r.booked = sd->booked;
  r.after = mgr->declared_scratch("depth-estimate:de");
  r.run_bytes = de->run_bytes(h, w);
  r.loads = de->loads();
  return r;
}

// The library's depth and confidence of these views as one clip.
bool
predict_(MetalDepthAnything3* m,
         const std::vector<std::vector<std::uint8_t>>& views, int h, int w,
         MetalDepthAnything3::Result* r)
{
  MetalDepthAnything3::Input in;
  in.h = h;
  in.w = w;
  for (const auto& v : views) {
    MetalDepthAnything3::Picture p;
    p.data = v.data();
    in.views.push_back(p);
  }
  std::string err;
  const bool ok = m->predict(in, r, &err);
  if (!ok) { std::printf("[da3] predict: %s\n", err.c_str()); }
  return ok;
}

bool
same_(const std::vector<float>& a, const float* b, std::size_t n)
{
  return a.size() == n && std::memcmp(a.data(), b, n * sizeof(float)) == 0;
}

}  // namespace

// depth-estimate over Depth Anything 3 (stages/vision/depth-anything3-
// depth-family.cc): at the processed size the stage's resize is the
// identity, so its outputs are the library's BIT FOR BIT -- a picture its
// own view, a video of one clip the clip's, each frame once and in order;
// a video of two clips keeps the first clip's frames before the overlap.
// The clip against the reference's fp32 too, and the bookings.
TEST(depth_anything3, depth_estimate_runs_the_library)
{
  const char* g = env_("VPIPE_DA3_GOLDEN");
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) { return; }
  const fs::path dir = fs::path(g) / "unposed";
  if (!fs::exists(dir)) {
    std::printf("[da3] SKIP: no \"unposed\" case under %s\n", g);
    return;
  }
  int V = 0, h = 0, w = 0;
  const auto pics = views_(dir, &V, &h, &w);
  ASSERT_TRUE(V >= 4);
  if (V < 4) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MetalDepthAnything3::Config cfg;
  auto m = load_(mc, md, &cfg);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  if (cfg.head == MetalDepthAnything3::Config::Head::kDpt) {
    // The mono / metric models: depth_estimate_takes_a_given_camera.
    std::printf("[da3] SKIP: an any-view model's test\n");
    return;
  }
  const std::size_t hw = (std::size_t)h * w;
  const FlexData res = FlexData::make_int(std::max(h, w));

  // A picture: each frame alone.
  {
    DepthRun r = run_depth_(md, pics, h, w, "picture",
                            obj_({{"process_res", res}}));
    ASSERT_TRUE(r.ok && r.depth.size() == pics.size() &&
                r.conf.size() == pics.size());
    std::size_t same = 0;
    for (std::size_t v = 0; v < pics.size() && v < r.depth.size(); ++v) {
      MetalDepthAnything3::Result lr;
      ASSERT_TRUE(predict_(m.get(), {pics[v]}, h, w, &lr));
      same += same_(r.depth[v], lr.depth.data(), hw) &&
              same_(r.conf[v], lr.conf.data(), hw);
    }
    const FlexData& sb = r.sb.empty() ? FlexData{} : r.sb[0];
    const bool rel = sb.is_object() && sb.as_object().contains("depth_units") &&
                     sb.as_object().at("depth_units").as_string() ==
                         "relative" &&
                     sb.as_object().contains("intrinsics");
    std::printf("[da3] depth-estimate picture: %zu of %zu frames the "
                "library's; booked %.1f MB == run_bytes %.1f, after %zu\n",
                same, pics.size(), r.booked / 1048576.0,
                r.run_bytes / 1048576.0, r.after);
    EXPECT_TRUE(same == pics.size() && rel);
    EXPECT_TRUE(r.booked == r.run_bytes && r.after == 0 && r.loads == 1);
  }
  // A video of one clip: the clip's.
  MetalDepthAnything3::Result clip;
  ASSERT_TRUE(predict_(m.get(), pics, h, w, &clip));
  {
    DepthRun r;
    // The run's device growth past its weights, against its booking.
    const std::size_t grew = device_peak_of_(mc, [&] {
      r = run_depth_(md, pics, h, w, "video",
                     obj_({{"process_res", res},
                           {"window", FlexData::make_int(V)},
                           {"overlap", FlexData::make_int(0)}}));
    });
    const std::uint64_t wb =
        MetalDepthAnything3::weight_bytes(md, -1, nullptr);
    std::printf("[da3] depth-estimate video: grew %.1f MB = weights %.1f + "
                "%.1f, booked %.1f\n", grew / 1048576.0, wb / 1048576.0,
                (grew > wb ? grew - wb : 0) / 1048576.0,
                r.booked / 1048576.0);
    EXPECT_TRUE(grew <= wb + r.booked);
    ASSERT_TRUE(r.ok && r.depth.size() == pics.size());
    std::size_t same = 0, order = 0;
    std::vector<float> all;
    for (std::size_t v = 0; v < r.depth.size(); ++v) {
      same += same_(r.depth[v], clip.depth.data() + v * hw, hw) &&
              same_(r.conf[v], clip.conf.data() + v * hw, hw);
      order += r.sb[v].as_object().at("frame").as_uint() == v;
      all.insert(all.end(), r.depth[v].begin(), r.depth[v].end());
    }
    std::printf("[da3] depth-estimate video, one clip: %zu of %zu frames "
                "the library's, %zu in order\n", same, pics.size(), order);
    EXPECT_TRUE(same == pics.size() && order == pics.size());
    EXPECT_TRUE(held_(dir, "depth", all));
    EXPECT_TRUE(r.booked == r.run_bytes && r.after == 0);
  }
  // Two clips of 3 sharing a frame: the first clip's first two frames as
  // they are, the shared one cross-faded, the last scaled to the first.
  {
    DepthRun r = run_depth_(md, pics, h, w, "video",
                            obj_({{"process_res", res},
                                  {"window", FlexData::make_int(3)},
                                  {"overlap", FlexData::make_int(1)}}));
    ASSERT_TRUE(r.ok && r.depth.size() == pics.size());
    MetalDepthAnything3::Result c0;
    ASSERT_TRUE(predict_(m.get(), {pics[0], pics[1], pics[2]}, h, w, &c0));
    bool head = r.depth.size() >= 2 &&
                same_(r.depth[0], c0.depth.data(), hw) &&
                same_(r.depth[1], c0.depth.data() + hw, hw);
    // The stitched video against the one-clip prediction, up to one scale.
    std::vector<float> all, ref(clip.depth.begin(), clip.depth.end());
    for (const auto& d : r.depth) { all.insert(all.end(), d.begin(), d.end()); }
    double num = 0, den = 0;
    for (std::size_t i = 0; i < all.size() && i < ref.size(); ++i) {
      num += (double)all[i] * ref[i];
      den += (double)all[i] * all[i];
    }
    const double s = den > 0 ? num / den : 1.0;
    for (float& x : all) { x = (float)(x * s); }
    const double d = all.size() == ref.size()
                         ? rel_l2_(all.data(), ref.data(), ref.size())
                         : 1.0;
    std::printf("[da3] depth-estimate video, clips of 3 overlapping 1: the "
                "first frames the library's %d; %zu frames, %.4f from the "
                "one-clip depth up to a scale\n", (int)head, r.depth.size(),
                d);
    EXPECT_TRUE(head && d < 0.1);
    EXPECT_TRUE(r.booked == r.run_bytes && r.after == 0);
  }
}

namespace {

// A cameras beat's one view, read as vpipe.cameras/1: K [9] and w2c [16]
// (false: not one view of h x w with both).
bool
camera_of_(const FlexData& fd, int h, int w, std::array<double, 9>* K,
           std::array<double, 16>* E)
{
  std::vector<camera_record::Camera> c;
  if (!camera_record::cameras_from_flex(fd, &c, nullptr) || c.size() != 1 ||
      c[0].width != w || c[0].height != h || !c[0].has_intrinsics ||
      !c[0].has_extrinsics) {
    return false;
  }
  for (int i = 0; i < 9; ++i) { (*K)[i] = c[0].K[i]; }
  for (int i = 0; i < 16; ++i) { (*E)[i] = c[0].w2c[i]; }
  return true;
}

using D16 = std::array<double, 16>;

D16
mul16_(const D16& a, const D16& b)
{
  D16 c{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) {
        c[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
      }
    }
  }
  return c;
}

D16
inv16_(const D16& m)
{
  D16 r{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      r[i * 4 + j] = m[j * 4 + i];
      r[i * 4 + 3] -= m[j * 4 + i] * m[j * 4 + 3];
    }
  }
  r[15] = 1;
  return r;
}

// The angle (degrees) between two rotations.
double
angle_(const D16& a, const D16& b)
{
  double tr = 0;
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) { tr += a[i * 4 + k] * b[i * 4 + k]; }
  }
  return std::acos(std::clamp((tr - 1) / 2, -1.0, 1.0)) * 180.0 / M_PI;
}

// The library's view j relative to its view 0.
D16
rel_(const MetalDepthAnything3::Result& r, std::size_t j)
{
  D16 a{}, b{};
  for (int i = 0; i < 16; ++i) {
    a[i] = r.w2c[j][(std::size_t)i];
    b[i] = r.w2c[0][(std::size_t)i];
  }
  return mul16_(a, inv16_(b));
}

}  // namespace

// depth-estimate's CAMERAS (oport4): a picture's the identity with the
// library's K; a video of one clip the library's cameras relative to its
// first frame; a video of clips of 3 sharing a frame joined into one world
// -- against the one-clip cameras, its rotations within degrees and its
// camera path the same up to one scale.
TEST(depth_anything3, depth_estimate_writes_the_cameras)
{
  const char* g = env_("VPIPE_DA3_GOLDEN");
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) { return; }
  const fs::path dir = fs::path(g) / "unposed";
  if (!fs::exists(dir)) {
    std::printf("[da3] SKIP: no \"unposed\" case under %s\n", g);
    return;
  }
  int V = 0, h = 0, w = 0;
  const auto pics = views_(dir, &V, &h, &w);
  ASSERT_TRUE(V >= 6);
  if (V < 6) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto m = load_(mc, md);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const FlexData res = FlexData::make_int(std::max(h, w));
  std::array<double, 9> K{};
  D16 E{};

  {
    DepthRun r = run_depth_(md, pics, h, w, "picture",
                            obj_({{"process_res", res}}));
    ASSERT_TRUE(r.ok && r.cams.size() == pics.size());
    double ke = 0, ee = 0;
    std::size_t read = 0;
    for (std::size_t v = 0; v < r.cams.size(); ++v) {
      if (!camera_of_(r.cams[v], h, w, &K, &E)) { continue; }
      ++read;
      MetalDepthAnything3::Result lr;
      ASSERT_TRUE(predict_(m.get(), {pics[v]}, h, w, &lr));
      for (int i = 0; i < 9; ++i) {
        ke = std::max(ke, std::abs(K[i] - lr.K[0][(std::size_t)i]));
      }
      for (int i = 0; i < 16; ++i) {
        ee = std::max(ee, std::abs(E[i] - (i % 5 == 0 ? 1.0 : 0.0)));
      }
    }
    std::printf("[da3] cameras, pictures: %zu of %zu read, K %.2e from the "
                "library's, extrinsics %.2e from the identity\n", read,
                pics.size(), ke, ee);
    EXPECT_TRUE(read == pics.size() && ke < 1e-3 && ee < 1e-5);
  }
  MetalDepthAnything3::Result clip;
  ASSERT_TRUE(predict_(m.get(), pics, h, w, &clip));
  ASSERT_TRUE(clip.w2c.size() == pics.size());
  {
    DepthRun r = run_depth_(md, pics, h, w, "video",
                            obj_({{"process_res", res},
                                  {"window", FlexData::make_int(V)},
                                  {"overlap", FlexData::make_int(0)}}));
    ASSERT_TRUE(r.ok && r.cams.size() == pics.size());
    double ee = 0;
    std::size_t read = 0;
    for (std::size_t v = 0; v < r.cams.size(); ++v) {
      if (!camera_of_(r.cams[v], h, w, &K, &E)) { continue; }
      ++read;
      const D16 want = rel_(clip, v);
      for (int i = 0; i < 16; ++i) {
        ee = std::max(ee, std::abs(E[i] - want[i]));
      }
    }
    std::printf("[da3] cameras, one clip: %zu read, %.2e from the "
                "library's relative to frame 0\n", read, ee);
    EXPECT_TRUE(read == pics.size() && ee < 1e-4);
  }
  {
    DepthRun r = run_depth_(md, pics, h, w, "video",
                            obj_({{"process_res", res},
                                  {"window", FlexData::make_int(3)},
                                  {"overlap", FlexData::make_int(1)}}));
    ASSERT_TRUE(r.ok && r.cams.size() == pics.size());
    std::vector<D16> got;
    for (const FlexData& fd : r.cams) {
      if (camera_of_(fd, h, w, &K, &E)) { got.push_back(E); }
    }
    ASSERT_TRUE(got.size() == pics.size());
    if (got.size() != pics.size()) { return; }
    // Rotations; then camera centres, one scale fitted.
    double worst = 0, num = 0, den = 0;
    std::vector<std::array<double, 3>> cg, cw;
    for (std::size_t v = 0; v < got.size(); ++v) {
      const D16 want = rel_(clip, v);
      worst = std::max(worst, angle_(got[v], want));
      const D16 a = inv16_(got[v]), b = inv16_(want);
      cg.push_back({a[3], a[7], a[11]});
      cw.push_back({b[3], b[7], b[11]});
      for (int i = 0; i < 3; ++i) {
        num += cg.back()[(std::size_t)i] * cw.back()[(std::size_t)i];
        den += cg.back()[(std::size_t)i] * cg.back()[(std::size_t)i];
      }
    }
    const double s = den > 0 ? num / den : 1.0;
    double err = 0, mag = 0;
    for (std::size_t v = 0; v < cg.size(); ++v) {
      for (int i = 0; i < 3; ++i) {
        const double d = cg[v][(std::size_t)i] * s - cw[v][(std::size_t)i];
        err += d * d;
        mag += cw[v][(std::size_t)i] * cw[v][(std::size_t)i];
      }
    }
    const double rel = mag > 0 ? std::sqrt(err / mag) : 0.0;
    double id = 0;
    for (int i = 0; i < 16; ++i) {
      id = std::max(id, std::abs(got[0][i] - (i % 5 == 0 ? 1.0 : 0.0)));
    }
    // The path is compared only where the cameras move: a path under 2%
    // of the scene's depth is a turn, its centres noise. (A clip's
    // translations are scaled as its depth; the clips of 3 disagree with
    // the one clip of 8 by more than their scales move here, so that
    // scale is not tested.)
    std::vector<float> med(clip.depth.begin(), clip.depth.end());
    std::nth_element(med.begin(), med.begin() + (long)(med.size() / 2),
                     med.end());
    const bool moves = std::sqrt(mag / (double)cg.size()) >
                       0.02 * med[med.size() / 2];
    std::printf("[da3] cameras, clips of 3 overlapping 1: rotations within "
                "%.2f deg of the one clip's, centres %.3f from them up to a "
                "scale (%.3f; %s); frame 0 %.2e from the identity\n", worst,
                rel, s, moves ? "the cameras move" : "a turn: not compared",
                id);
    EXPECT_TRUE(worst < 3.0 && id < 1e-5);
    if (moves) { EXPECT_TRUE(rel < 0.1); }
  }
  // Clips of 5 sharing 2 (frames 0-4, 3-7): the joined clip's baseline
  // between its two shared frames over the clip before's (camera_join on
  // the sideband) -- about 1 when the cameras are in the depth's units,
  // 1 / s were a clip's translations not scaled as its depth. And the
  // shared frame before the anchor, frame 3, is the two clips' cameras
  // cross-faded a third of the way, as its depth.
  {
    DepthRun r = run_depth_(md, pics, h, w, "video",
                            obj_({{"process_res", res},
                                  {"window", FlexData::make_int(5)},
                                  {"overlap", FlexData::make_int(2)}}));
    ASSERT_TRUE(r.ok && r.cams.size() == pics.size());
    std::vector<std::pair<double, double>> joins;   // (scale, ratio)
    double last_scale = 0;
    for (const FlexData& sb : r.sb) {
      if (!sb.is_object() || !sb.as_object().contains("camera_join")) {
        continue;
      }
      const FlexData j = sb.as_object().at("camera_join");
      const double sc = j.as_object().at("clip_scale").as_real();
      if (sc == last_scale || !j.as_object().contains("baseline_ratio")) {
        continue;
      }
      last_scale = sc;
      joins.emplace_back(sc, j.as_object().at("baseline_ratio").as_real());
    }
    std::string line;
    double worst = 0;
    for (const auto& [sc, ra] : joins) {
      line += fmt(" s {:.3f} ratio {:.3f};", sc, ra)();
      worst = std::max(worst, std::abs(std::log(ra)));
    }
    // Only where the camera moves (as above): the one clip's path against
    // its median depth. A turn's baselines are noise. The clips of 4
    // disagree up to ~20% on a step; a missing scale is 1 / s on top.
    double path = 0;
    for (std::size_t v = 0; v < pics.size(); ++v) {
      const D16 c = inv16_(rel_(clip, v));
      path += c[3] * c[3] + c[7] * c[7] + c[11] * c[11];
    }
    std::vector<float> med(clip.depth.begin(), clip.depth.end());
    std::nth_element(med.begin(), med.begin() + (long)(med.size() / 2),
                     med.end());
    const bool moves = std::sqrt(path / (double)pics.size()) >
                       0.02 * med[med.size() / 2];
    std::printf("[da3] cameras, clips of 5 overlapping 2:%s (%s)\n",
                line.c_str(),
                moves ? "the cameras move" : "a turn: not compared");
    EXPECT_TRUE(!joins.empty());
    if (moves) { EXPECT_TRUE(worst < std::log(1.25)); }
    // Frame 3 from the two clips themselves, joined as the stream joins
    // them (camera-join.h), the second at its depth scale.
    if (!joins.empty() && pics.size() == 8) {
      MetalDepthAnything3::Result ca, cb;
      ASSERT_TRUE(predict_(m.get(), {pics[0], pics[1], pics[2], pics[3],
                                     pics[4]}, h, w, &ca));
      ASSERT_TRUE(predict_(m.get(), {pics[3], pics[4], pics[5], pics[6],
                                     pics[7]}, h, w, &cb));
      std::vector<vpipe::depth::Pose> oa, ob;
      for (const auto& e : ca.w2c) { oa.push_back(vpipe::depth::pose_of(e)); }
      for (const auto& e : cb.w2c) { ob.push_back(vpipe::depth::pose_of(e)); }
      const auto ja = vpipe::depth::join_clip(oa, 1.0, {});
      const auto jb = vpipe::depth::join_clip(
          ob, joins[0].first, {{true, ja[3]}, {true, ja[4]}});
      const auto want = vpipe::depth::pose_blend(ja[3], jb[0], 1.0 / 3.0);
      double e3 = 1, e4 = 1, apart = 0;
      if (camera_of_(r.cams[3], h, w, &K, &E)) {
        e3 = 0;
        for (int i = 0; i < 16; ++i) {
          e3 = std::max(e3, std::abs(E[i] - want[(std::size_t)i]));
          apart = std::max(apart, std::abs(ja[3][(std::size_t)i] -
                                           jb[0][(std::size_t)i]));
        }
      }
      if (camera_of_(r.cams[4], h, w, &K, &E)) {
        e4 = 0;
        for (int i = 0; i < 16; ++i) {
          e4 = std::max(e4, std::abs(E[i] - ja[4][(std::size_t)i]));
        }
      }
      std::printf("[da3] cameras, the shared frames: frame 3 %.2e from the "
                  "cross-fade (the clips' cameras %.2e apart), frame 4 "
                  "(the anchor) %.2e from the first clip's\n", e3, apart,
                  e4);
      EXPECT_TRUE(e3 < 1e-4 && e4 < 1e-4 && apart > 10 * e3);
    }
  }
}

#include <malloc/malloc.h>

namespace {

std::size_t
heap_in_use_()
{
  malloc_statistics_t st{};
  malloc_zone_statistics(nullptr, &st);
  return (std::size_t)st.size_in_use;
}

// The peaks of the device's allocation and the host heap over fn(), each
// past its start.
template <typename Fn>
std::pair<std::size_t, std::size_t>
peaks_of_(MetalCompute* mc, Fn&& fn)
{
  const std::size_t d0 = mc->memory_budget_settled().allocated;
  const std::size_t h0 = heap_in_use_();
  std::atomic<std::size_t> dp{d0}, hp{h0};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t a = mc->memory_budget().allocated;
      const std::size_t h = heap_in_use_();
      if (a > dp.load()) { dp.store(a); }
      if (h > hp.load()) { hp.store(h); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  fn();
  done.store(true);
  sampler.join();
  return {dp.load() - d0, hp.load() - h0};
}

// Frames that look like a scene (a gradient, a few shapes), planar u8.
std::vector<std::vector<std::uint8_t>>
synthetic_frames_(int n, int h, int w)
{
  std::vector<std::vector<std::uint8_t>> out;
  const std::size_t hw = (std::size_t)h * w;
  for (int f = 0; f < n; ++f) {
    std::vector<std::uint8_t> p(3 * hw);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int cx = w / 3 + f * 9, cy = h / 2;
        const bool disc = (x - cx) * (x - cx) + (y - cy) * (y - cy) <
                          (h / 5) * (h / 5);
        const std::size_t i = (std::size_t)y * w + x;
        p[i] = (std::uint8_t)(disc ? 220 : (x * 255) / w);
        p[hw + i] = (std::uint8_t)(disc ? 60 : (y * 255) / h);
        p[2 * hw + i] = (std::uint8_t)((x ^ y) & 0x3f);
      }
    }
    out.push_back(std::move(p));
  }
  return out;
}

}  // namespace

// depth-estimate with a GIVEN focal length, and the mono / metric
// models. A one-view picture (the golden's "one" case) at its processed
// size, so the stage's resize is the identity and its planes are the
// library's BIT FOR BIT:
//  - every model: no f_px -> the library's own run; with f_px the cameras
//    port carries K = [f, 0, W/2; 0, f, H/2] at the identity;
//  - an any-view model with the camera encoder: CONDITIONED on that
//    camera (the library run with it given), depth unlike the unposed
//    run's;
//  - DPT: the sky port is the library's sky, no confidence, the depth the
//    library's after its sky step; DA3METRIC with f_px in metres
//    (depth f / 300), DA3MONO relative whatever.
TEST(depth_anything3, depth_estimate_takes_a_given_camera)
{
  const char* g = env_("VPIPE_DA3_GOLDEN");
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (g == nullptr || md == nullptr) { return; }
  const fs::path dir = fs::path(g) / "one";
  if (!fs::exists(dir)) {
    std::printf("[da3] SKIP: no \"one\" case under %s\n", g);
    return;
  }
  int V = 0, h = 0, w = 0;
  const auto pics = views_(dir, &V, &h, &w);
  ASSERT_TRUE(V == 1);
  if (V != 1) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MetalDepthAnything3::Config cfg;
  auto m = load_(mc, md, &cfg);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const bool dpt = cfg.head == MetalDepthAnything3::Config::Head::kDpt;
  const std::size_t hw = (std::size_t)h * w;
  const FlexData res = FlexData::make_int(std::max(h, w));
  const float f = 0.9f * (float)w;
  auto units_of = [](const DepthRun& r) {
    if (r.sb.empty() || !r.sb[0].is_object() ||
        !r.sb[0].as_object().contains("depth_units")) {
      return std::string();
    }
    return std::string(r.sb[0].as_object().at("depth_units").as_string());
  };

  // No focal length: the library's own run.
  MetalDepthAnything3::Result own;
  ASSERT_TRUE(predict_(m.get(), pics, h, w, &own));
  DepthRun r0 = run_depth_(md, pics, h, w, "picture",
                           obj_({{"process_res", res}}));
  ASSERT_TRUE(r0.ok && r0.depth.size() == 1);
  if (!r0.ok || r0.depth.size() != 1) { return; }
  EXPECT_TRUE(same_(r0.depth[0], own.depth.data(), hw));
  if (dpt) {
    EXPECT_TRUE(r0.conf.empty() && r0.cams.empty());
    EXPECT_TRUE(r0.sky.size() == 1 &&
                same_(r0.sky[0], own.sky.data(), hw));
    EXPECT_TRUE(units_of(r0) == "relative");
  }
  std::printf("[da3] given camera: %s, no f_px: depth %s the library's, "
              "%zu camera(s), %zu sky plane(s), units %s\n",
              dpt ? (cfg.metric ? "metric" : "mono") : "any-view",
              same_(r0.depth[0], own.depth.data(), hw) ? "==" : "!=",
              r0.cams.size(), r0.sky.size(), units_of(r0).c_str());

  // f_px given.
  DepthRun r1 = run_depth_(md, pics, h, w, "picture",
                           obj_({{"process_res", res}}), f);
  ASSERT_TRUE(r1.ok && r1.depth.size() == 1 && r1.cams.size() == 1);
  if (!r1.ok || r1.depth.size() != 1 || r1.cams.size() != 1) { return; }
  std::array<double, 9> K{};
  std::array<double, 16> E{};
  const bool cam = camera_of_(r1.cams[0], h, w, &K, &E);
  const std::array<double, 9> want = {f, 0, 0.5 * w, 0, f, 0.5 * h,
                                      0, 0, 1};
  double kerr = 0.0, eerr = 0.0;
  for (int i = 0; i < 9; ++i) {
    kerr = std::max(kerr, std::fabs(K[i] - want[i]));
  }
  for (int i = 0; i < 16; ++i) {
    eerr = std::max(eerr, std::fabs(E[i] - (i % 5 == 0 ? 1.0 : 0.0)));
  }
  std::printf("[da3] given camera: f_px %.1f -> K off by %.2g, w2c off "
              "the identity by %.2g\n", f, kerr, eerr);
  EXPECT_TRUE(cam && kerr < 1e-3 && eerr == 0.0);
  MetalDepthAnything3::Result want_r;
  {
    MetalDepthAnything3::Input in;
    in.h = h;
    in.w = w;
    MetalDepthAnything3::Picture pic;
    pic.data = pics[0].data();
    in.views.push_back(pic);
    if (cfg.cam_enc) {
      in.K.push_back({f, 0, 0.5f * w, 0, f, 0.5f * h, 0, 0, 1});
      in.w2c.push_back({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
    }
    std::string err;
    ASSERT_TRUE(m->predict(in, &want_r, &err));
  }
  if (dpt && cfg.metric) {
    for (float& d : want_r.depth) { d *= f / 300.0f; }
  }
  const bool eq = same_(r1.depth[0], want_r.depth.data(), hw);
  const double moved =
      rel_l2_(r1.depth[0].data(), own.depth.data(), hw);
  std::printf("[da3] given camera: depth %s the library's %s (%.4f from "
              "the unposed run), units %s\n", eq ? "==" : "!=",
              cfg.cam_enc ? "conditioned on it" : "scaled",
              moved, units_of(r1).c_str());
  EXPECT_TRUE(eq);
  if (cfg.cam_enc) { EXPECT_TRUE(moved > 1e-4); }
  if (dpt) {
    EXPECT_TRUE(units_of(r1) == (cfg.metric ? "m" : "relative"));
    if (!cfg.metric) { EXPECT_TRUE(moved == 0.0); }
  }
}

// MEMORY, the whole run: a depth-estimate run (a picture at a time, then a
// video of two clips) and a generate-gaussians run of 1280 x 720 frames,
// the device's growth plus the host heap's -- less what the test's own
// source and sinks hold -- within the weights the plan books plus the
// run's booking. (Each peak is taken on its own, so their sum can only
// read high.)
TEST(depth_anything3, a_whole_run_holds_what_it_books)
{
  const char* md = env_("VPIPE_DA3_TEST_MODEL_PATH");
  if (md == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const int h = 720, w = 1280, n = 10;
  const std::size_t hw = (std::size_t)h * w;
  const auto frames = synthetic_frames_(n, h, w);
  const std::uint64_t wb = MetalDepthAnything3::weight_bytes(md, -1, nullptr);
  // The pipelines and libraries a first run builds are the process's.
  run_depth_(md, {frames[0]}, h, w, "picture", obj_({}));
  for (const char* mode : {"picture", "video"}) {
    DepthRun r;
    const auto [dev, host] = peaks_of_(mc, [&] {
      r = run_depth_(md, frames, h, w, mode,
                     obj_({{"window", FlexData::make_int(6)},
                           {"overlap", FlexData::make_int(2)}}));
    });
    // The source's copy of the frames and its beats (it does not wait:
    // every frame can be queued on the edge at once), the sinks' planes.
    const std::size_t own = (std::size_t)n * hw * 3 * 2 +
                            (r.depth.size() + r.conf.size()) * hw * 4;
    const std::size_t used = dev + (host > own ? host - own : 0);
    std::printf("[da3] depth-estimate %s, %d x %dx%d: device +%.1f MB, "
                "host +%.1f (the test's own %.1f) = %.1f against weights "
                "%.1f + booked %.1f\n", mode, n, w, h, dev / 1048576.0,
                host / 1048576.0, own / 1048576.0, used / 1048576.0,
                wb / 1048576.0, r.booked / 1048576.0);
    EXPECT_TRUE(r.ok && r.depth.size() == (std::size_t)n);
    EXPECT_TRUE(used <= wb + r.booked && r.after == 0);
  }
  MetalDepthAnything3::Config cfg;
  if (!MetalDepthAnything3::config_from_dir(md, &cfg, nullptr) || !cfg.gs) {
    return;
  }
  // generate-gaussians: four of the frames as one beat of views.
  const int V = 4;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<ViewsSource>(&sess, "src",
                                             std::vector<InEdge>{},
                                             FlexData::make_object());
  for (int v = 0; v < V; ++v) {
    src_u->px.insert(src_u->px.end(), frames[v].begin(), frames[v].end());
  }
  src_u->V = V;
  src_u->h = h;
  src_u->w = w;
  src_u->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(src_u));
  auto* gg = static_cast<GenerateGaussiansStage*>(pl->insert_stage(
      std::make_unique<GenerateGaussiansStage>(
          &sess, "gg", std::vector<InEdge>{{src, 0}},
          obj_({{"hf_dir", FlexData::make_string(md)}}))));
  auto* sink = static_cast<CloudSink*>(pl->insert_stage(
      std::make_unique<CloudSink>(&sess, "sink",
                                  std::vector<InEdge>{{gg, 0}},
                                  FlexData::make_object())));
  bool ok = false;
  const auto [dev, host] = peaks_of_(mc, [&] {
    PipelineRuntime rt(pl.get(), &sess);
    ok = rt.launch();
    if (ok) {
      rt.wait_idle();
      rt.stop();
    }
  });
  std::size_t own = (std::size_t)V * hw * 3 * 2;   // the source's, a beat
  for (const auto& c : sink->clouds) {
    for (const auto& t : c.items) { own += t.byte_size(); }
  }
  const std::size_t used = dev + (host > own ? host - own : 0);
  std::printf("[da3] generate-gaussians, %d x %dx%d: device +%.1f MB, host "
              "+%.1f (the test's own %.1f) = %.1f against weights %.1f + "
              "booked %.1f\n", V, w, h, dev / 1048576.0, host / 1048576.0,
              own / 1048576.0, used / 1048576.0, wb / 1048576.0,
              sink->booked / 1048576.0);
  EXPECT_TRUE(ok && sink->clouds.size() == 1);
  EXPECT_TRUE(used <= wb + sink->booked);
}
