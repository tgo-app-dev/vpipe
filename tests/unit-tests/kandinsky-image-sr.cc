// Kandinsky ImageSR 2.0 (generative-models/kandinsky-sr/, the
// kandinsky-image-sr stage) against an fp32 restatement of the reference.
//
// Goldens come from tools/dump_kandinsky_image_sr_golden.py, which restates
// kandinskylab/kandinsky-image-sr's pipeline and baked transformer and
// diffusers' AutoencoderKL in plain torch (read, not run): fp32 on the CPU
// is the truth, the reference's own bf16 run on MPS the bar.
//
//   VPIPE_KANDINSKY_SR_GOLDEN           the dumper's --out root (tiling/,
//       vae/, dit/, e2e/).
//   VPIPE_KANDINSKY_SR_TEST_MODEL_PATH  the bundle root
//       (kandinskylab/Kandinsky-ImageSR-2.0: model_index.json,
//       transformer/, vae/).
//
// presets_and_plans and the_stage_checks_its_config need neither;
// tiling_matches_reference needs the golden alone.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/flux2/metal-flux2-vae.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/kandinsky-sr/kandinsky-sr.h"
#include "generative-models/kandinsky-sr/metal-kandinsky-sr-dit.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/ane-ffn.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/kandinsky-image-sr-stage.h"
#include "stages/model-detect.h"
#include "stages/model-memory.h"

#include <malloc/malloc.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using genai::KandinskySr;
using genai::MetalKandinskySrDit;
namespace ksr = genai::kandinsky_sr;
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

// A golden array by its meta.json entry: its shape and its bytes, read as
// `T` (the caller names the dtype the dumper wrote).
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

double
psnr_(const float* a, const float* b, std::size_t n)
{
  double se = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = (double)a[i] - (double)b[i];
    se += d * d;
  }
  return se > 0.0 ? 10.0 * std::log10((double)n / se) : 99.0;
}

std::vector<float>
u8_to_f32_(const std::vector<std::uint8_t>& u)
{
  std::vector<float> f(u.size());
  for (std::size_t i = 0; i < u.size(); ++i) { f[i] = (float)u[i] / 255.0f; }
  return f;
}

// The model loaded as the stage loads it, without a session (private
// weight sets): the tuners off, so two loads run the same kernels.
std::unique_ptr<KandinskySr>
load_model_(MetalCompute* mc, const std::string& root,
            MetalKandinskySrDit::Config* cfg_out = nullptr,
            int i8_tier = -1, int vae_i8_tier = -1)
{
  ksr::Files f;
  MetalKandinskySrDit::Config dc;
  std::string err;
  if (!ksr::resolve(root, &f, &err) || !KandinskySr::configs(f, &dc, &err)) {
    std::printf("[kandinsky_image_sr] %s\n", err.c_str());
    return nullptr;
  }
  dc.autotune = false;
  dc.i8_tier = i8_tier;
  auto m = KandinskySr::load(genai::WeightSet::open(f.transformer, nullptr),
                             genai::WeightSet::open(f.vae, nullptr), mc, dc,
                             /*autotune=*/false, &err, vae_i8_tier);
  if (!m) { std::printf("[kandinsky_image_sr] load: %s\n", err.c_str()); }
  if (m && cfg_out != nullptr) { *cfg_out = m->dit().config(); }
  return m;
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

// The meter's GPU total once `want` more than `g0` is in, or after ~2 s:
// credit is at retire, after the wait that ended the forward.
std::uint64_t
credited_since_(const perf_flops::Totals& g0, std::uint64_t want)
{
  for (int i = 0; i < 400 &&
                  perf_flops::totals(perf_flops::kGpu).flops - g0.flops <
                      want;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return perf_flops::totals(perf_flops::kGpu).flops - g0.flops;
}

// One forward's arithmetic, from the shapes: the 50 blocks' q, k, v, out
// and feed-forward GEMMs and their self-attention, the patch embedding and
// the head.
std::uint64_t
derived_flops_(const MetalKandinskySrDit::Config& c)
{
  const std::uint64_t n = (std::uint64_t)c.tokens(), D = c.dim, F = c.ffn;
  const std::uint64_t C4 = 4u * (std::uint64_t)c.in_ch;
  const std::uint64_t per_block = 4u * 2u * n * D * D + 2u * 2u * n * F * D +
                                  4u * (std::uint64_t)c.heads * n * n *
                                      (std::uint64_t)c.head_dim;
  return (std::uint64_t)c.blocks * per_block + 2u * 2u * n * D * C4;
}

}  // namespace

// THE PIPELINE'S CONSTANTS: the creativity rows and their level 4 the
// bundle's defaults, the tiles a 1024 px picture takes at each factor
// (1 / 9 / 25), the window's shape, and the release's legacy x1 row.
TEST(kandinsky_image_sr, presets_and_plans)
{
  ksr::Bundle b;
  b.default_t = {{1, 0.05f}, {2, 0.15f}, {4, 0.244f}};
  float t = 0.0f;
  bool ok = true;
  for (int f : {1, 2, 4}) {
    ok = ok && ksr::creativity_timestep(b, f, 4, &t) &&
         std::fabs(t - b.default_t[f]) < 1e-7f;
  }
  EXPECT_TRUE(ok);
  EXPECT_TRUE(ksr::creativity_timestep(b, 4, 0, &t) && t == 0.17f);
  EXPECT_TRUE(ksr::creativity_timestep(b, 2, 8, &t) && t == 0.30f);
  EXPECT_TRUE(!ksr::creativity_timestep(b, 3, 4, &t));
  EXPECT_TRUE(!ksr::creativity_timestep(b, 4, 9, &t));
  ksr::Bundle legacy = b;
  legacy.default_t[1] = 0.035f;
  EXPECT_TRUE(ksr::creativity_timestep(legacy, 1, 4, &t) && t == 0.025f);
  EXPECT_TRUE(ksr::creativity_timestep(b, 1, 4, &t) && t == 0.05f);
  const int want[3] = {1, 9, 25};
  for (int i = 0; i < 3; ++i) {
    const int f = 1 << i;
    const ksr::Plan p = ksr::plan(1024, 1024, f, 1024, 0.25f);
    std::printf("[kandinsky_image_sr] 1024 px at x%d: %d tile(s), lq tile "
                "%d stride %d\n", f, p.tiles(), p.lq_tile, p.stride);
    EXPECT_TRUE(p.tiles() == want[i]);
    EXPECT_TRUE(p.out_h() == 1024 * f && p.out_w() == 1024 * f);
  }
  // A picture smaller than one tile is padded to one and cut back.
  const ksr::Plan small = ksr::plan(100, 300, 4, 1024, 0.25f);
  EXPECT_TRUE(small.ph == 256 && small.pw == 300 && small.tiles() == 2 &&
              small.out_h() == 400 && small.out_w() == 1200);
  EXPECT_TRUE(ksr::tile_positions(29, 16, 12) ==
              (std::vector<int>{0, 12, 13}));
  const std::vector<float> w = ksr::window(8, false, false);
  EXPECT_TRUE(w[0] == 0.0f && std::fabs(w[4] - 1.0f) < 1e-7f);
  const std::vector<float> lo = ksr::window(8, true, false);
  EXPECT_TRUE(lo[0] == 1.0f && lo[3] == 1.0f && lo[4] == w[4]);
}

// A BUNDLE IS KNOWN BY ITS model_index.json: a directory naming
// KandinskyImageSRPipeline beside transformer/ and vae/ registers as
// kandinsky-image-sr (an image in, an image out); without the pipeline's
// class, or without either part, it is not one.
TEST(kandinsky_image_sr, the_bundle_is_detected)
{
  const fs::path root =
      fs::temp_directory_path() /
      fmt("vpipe-ksr-detect-{}", (long long)::getpid())();
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "transformer");
  fs::create_directories(root / "vae");
  auto write = [&](const std::string& cls) {
    std::ofstream(root / "model_index.json")
        << "{\"_class_name\": \"" << cls << "\", \"upscale_factors\": "
           "[1, 2, 4], \"one_step_t_by_factor\": {\"1\": 0.05, \"2\": 0.15, "
           "\"4\": 0.244}, \"tile_size\": 1024, \"overlap\": 0.25}";
  };
  write("KandinskyImageSRPipeline");
  const DetectedModel d = detect_model_dir(root.string());
  ksr::Bundle b;
  const bool read = ksr::read_bundle(root.string(), &b);
  std::printf("[kandinsky_image_sr] detected '%s' (%s %s), in %zu out %zu; "
              "bundle x%zu factors, tile %d\n", d.model_type.c_str(),
              d.family.c_str(), d.version.c_str(), d.inputs.size(),
              d.outputs.size(), b.factors.size(), b.tile);
  EXPECT_TRUE(d.model_type == "kandinsky-image-sr" &&
              d.family == "Kandinsky" && d.version == "ImageSR 2.0");
  EXPECT_TRUE(d.inputs == std::vector<std::string>{"image"} &&
              d.outputs == std::vector<std::string>{"image"});
  EXPECT_TRUE(read && b.factors == (std::vector<int>{1, 2, 4}) &&
              b.tile == 1024 && std::fabs(b.default_t[4] - 0.244f) < 1e-7f);
  ksr::Files f;
  EXPECT_TRUE(ksr::resolve(root.string(), &f) &&
              f.transformer == (root / "transformer").string());
  write("SomeOtherPipeline");
  EXPECT_TRUE(!ksr::is_root(root.string()) &&
              detect_model_dir(root.string()).model_type !=
                  "kandinsky-image-sr");
  write("KandinskyImageSRPipeline");
  fs::remove_all(root / "vae", ec);
  EXPECT_TRUE(!ksr::is_root(root.string()));
  fs::remove_all(root, ec);
}

// THE TILING AGAINST THE REFERENCE'S, the model replaced by the identity
// (a tile's output is its upsampled input): the positions, the replicate
// padding, torch's bicubic per tile, the boundary-aware Hanning windows,
// the blend and the cut, at small tiles -- x4 over nine tiles, a picture
// padded to one, x1 over four, x2 at half overlap. And one bicubic
// upsample alone, a crop at an offset to a size no whole multiple of it.
TEST(kandinsky_image_sr, tiling_matches_reference)
{
  const char* g = env_("VPIPE_KANDINSKY_SR_GOLDEN");
  if (g == nullptr) { return; }
  const fs::path d = fs::path(g) / "tiling";
  const FlexData meta = read_json_(d / "meta.json");
  ASSERT_TRUE(meta.is_object());
  if (!meta.is_object()) { return; }
  const FlexData cases = meta.as_object().at("cases");
  int ran = 0;
  for (const auto& c : cases.as_array()) {
    const auto co = c.as_object();
    const std::string name(co.at("name").as_string(""));
    const int h = (int)co.at("h").as_int(), w = (int)co.at("w").as_int();
    const int f = (int)co.at("factor").as_int();
    const int tile = (int)co.at("tile").as_int();
    const float ov = (float)co.at("overlap").as_real();
    std::vector<std::uint8_t> u8;
    std::vector<float> want;
    ASSERT_TRUE(golden_(d, name + "_in", &u8));
    ASSERT_TRUE(golden_(d, name + "_out", &want));
    const std::vector<float> in = u8_to_f32_(u8);
    const ksr::Plan p = ksr::plan(h, w, f, tile, ov);
    ksr::Canvas cv;
    const std::size_t T2 = (std::size_t)3 * tile * tile;
    const bool ok = ksr::upscale(
        in.data(), p,
        [&](int, int, const float* a, float* b) {
          std::memcpy(b, a, T2 * 4);
          return true;
        },
        &cv);
    double worst = 0.0;
    const bool shaped = ok && cv.h == h * f && cv.w == w * f &&
                        cv.rgb.size() == want.size();
    if (shaped) {
      for (std::size_t i = 0; i < want.size(); ++i) {
        worst = std::max(worst, (double)std::fabs(cv.rgb[i] - want[i]));
      }
    }
    std::printf("[kandinsky_image_sr] tiling %s: %d tile(s) (the reference "
                "%d), %dx%d -> %dx%d, worst %.3g\n", name.c_str(),
                p.tiles(), (int)co.at("tiles").as_int(), w, h, cv.w, cv.h,
                worst);
    EXPECT_TRUE(shaped && p.tiles() == (int)co.at("tiles").as_int());
    EXPECT_TRUE(worst < 2e-6);
    ++ran;
  }
  EXPECT_TRUE(ran == 4);
  {
    std::vector<float> src, want;
    std::vector<int> sh;
    ASSERT_TRUE(golden_(d, "bicubic_in", &src, &sh));
    ASSERT_TRUE(golden_(d, "bicubic_out", &want));
    if (sh.size() == 3 && want.size() == (std::size_t)3 * 50 * 50) {
      std::vector<float> out((std::size_t)3 * 50 * 50);
      ksr::bicubic_tile(src.data(), sh[1], sh[2], 1, 2, 13, out.data(), 50);
      double worst = 0.0;
      for (std::size_t i = 0; i < out.size(); ++i) {
        const float c = std::min(std::max(want[i], 0.0f), 1.0f);
        worst = std::max(worst, (double)std::fabs(out[i] - c));
      }
      // A scale that is no whole number puts the cubic's offset t off the
      // binary grid, where torch's compiled polynomial (contracted into
      // FMAs) and this one round apart by ~10 ulp at 1.0; the pipeline's
      // own scales (2 and 4) land t on exact values, and the tiling cases
      // above hold it there to a few ulp.
      std::printf("[kandinsky_image_sr] bicubic 13 -> 50 at (1, 2): worst "
                  "%.3g from torch's\n", worst);
      EXPECT_TRUE(worst < 4e-6);
    } else {
      ASSERT_TRUE(false);
    }
  }
}

// THE STAGE'S CONFIG, refused at construction where it can be: a factor,
// a creativity level, a timestep, an overlap, a dtype or a tier outside
// what the stage runs.
// A PASS HOLDS ON THE HOST WHAT THE PLAN BOOKS: the heap's peak growth
// over the picture handed in (f32) and upscale() with a tile function that
// allocates nothing, against kandinsky_sr::host_bytes -- a picture smaller
// than one tile (upscale() pads a copy of it beside the original) and one
// that is not, each after the other. No model: the tile is copied through.
//
// TRAP: libmalloc hands a request a cached FREED block up to about twice
// its size and counts the whole block (MEASURED: a 15 MB canvas served
// from an earlier pass's 28.8 MB one counted 28.8), and
// malloc_zone_pressure_relief does not empty that cache. So before each
// pass every size it will ask for is drained: decoys allocated and held
// until one comes back at its own size, i.e. no cached block left to
// serve it.
TEST(kandinsky_image_sr, a_pass_holds_on_the_host_what_it_books)
{
  auto heap = [] {
    malloc_statistics_t st{};
    malloc_zone_statistics(nullptr, &st);
    return (std::size_t)st.size_in_use;
  };
  struct Case { int h, w, factor; };
  for (const Case c : {Case{700, 900, 2}, Case{200, 320, 4},
                       Case{700, 900, 2}}) {
    const ksr::Plan p = ksr::plan(c.h, c.w, c.factor, 1024, 0.25f);
    std::vector<void*> decoys;
    int taken = 0;
    for (const std::size_t bytes :
         {(std::size_t)3 * c.h * c.w * 4, (std::size_t)3 * p.ph * p.pw * 4,
          (std::size_t)3 * p.ph * p.pw * c.factor * c.factor * 4,
          (std::size_t)p.ph * p.pw * c.factor * c.factor * 4,
          (std::size_t)3 * 1024 * 1024 * 4}) {
      for (int i = 0; i < 64; ++i) {
        const std::size_t a = heap();
        decoys.push_back(std::malloc(bytes));
        if (heap() - a <= bytes + 16384) { break; }
        ++taken;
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
    bool ok = false;
    {
      std::vector<float> in((std::size_t)3 * c.h * c.w, 0.5f);
      ksr::Canvas cv;
      ok = ksr::upscale(in.data(), p,
                        [&](int, int, const float* a, float* b) {
                          std::memcpy(b, a, (std::size_t)3 * 1024 * 1024 *
                                                sizeof(float));
                          // Long enough for the sampler to see the pass
                          // at its widest.
                          std::this_thread::sleep_for(
                              std::chrono::milliseconds(2));
                          return true;
                        },
                        &cv);
    }
    done.store(true);
    sampler.join();
    for (void* d : decoys) { std::free(d); }
    const std::size_t grew = peak.load() - base;
    const std::uint64_t booked = ksr::host_bytes(p);
    std::printf("[kandinsky_image_sr] %dx%d x%d (padded %dx%d, %d tiles): "
                "heap peak +%.3f MB against %.3f booked (%d cached "
                "blocks drained first)\n", c.w, c.h, c.factor, p.pw, p.ph,
                p.tiles(), grew / 1048576.0, booked / 1048576.0, taken);
    EXPECT_TRUE(ok);
    // The allocator rounds each buffer up to its page: allowed for the
    // dozen the pass holds at most at once, nothing else.
    EXPECT_TRUE(grew <= booked + 12u * 16384u);
    EXPECT_TRUE((double)grew >= 0.97 * (double)booked);
  }
}

TEST(kandinsky_image_sr, the_stage_checks_its_config)
{
  Session sess;
  auto make = [&](std::initializer_list<std::pair<const char*, FlexData>> kv) {
    FlexData c = FlexData::make_object();
    c.as_object().insert_or_assign("hf_dir",
                                   FlexData::make_string("/no/such/model"));
    for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
    KandinskyImageSrStage st(&sess, "ksr", std::vector<InEdge>{},
                             std::move(c));
    return st.config_error();
  };
  EXPECT_TRUE(make({}).empty());
  EXPECT_TRUE(!make({{"upscale_factor", FlexData::make_int(3)}}).empty());
  EXPECT_TRUE(!make({{"creativity", FlexData::make_int(9)}}).empty());
  EXPECT_TRUE(!make({{"timestep", FlexData::make_real(1.0)}}).empty());
  EXPECT_TRUE(!make({{"overlap", FlexData::make_real(0.95)}}).empty());
  EXPECT_TRUE(!make({{"output_dtype", FlexData::make_string("f16")}})
                   .empty());
  EXPECT_TRUE(!make({{"i8_gemm", FlexData::make_bool(true)},
                     {"i8_gemm_tier", FlexData::make_string("x")}})
                   .empty());
  // vae_i8_gemm reads the same tier, so a bad one is refused there too.
  EXPECT_TRUE(!make({{"vae_i8_gemm", FlexData::make_bool(true)},
                     {"i8_gemm_tier", FlexData::make_string("x")}})
                   .empty());
  EXPECT_TRUE(make({{"vae_i8_gemm", FlexData::make_bool(true)},
                    {"i8_gemm_tier", FlexData::make_string("token")}})
                  .empty());
  EXPECT_TRUE(make({{"upscale_factor", FlexData::make_int(1)},
                    {"creativity", FlexData::make_int(0)},
                    {"timestep", FlexData::make_real(0.244)},
                    {"overlap", FlexData::make_real(0.5)}})
                  .empty());
}

// THE VAE AS THE PIPELINE WHITENS IT: FLUX.1's AutoencoderKL with the
// latent z * scaling_factor and NO shift -- the photo's tile encoded
// against the restatement's fp32 posterior mean, and that mean decoded,
// each held to the reference's own bf16 VAE's distance from fp32 (ours
// runs f16: MEASURED, the restatement itself in f16 lands where ours does,
// 0.0185 on the encode). The shift the config states (0.1159) is told apart
// by the MEAN offset it puts on every latent element, -0.1159 x 0.3611 =
// -0.0419, which precision does not: rel-L2 alone barely separates them
// (0.0186 against 0.0374).
TEST(kandinsky_image_sr, vae_whitens_by_scale_alone)
{
  const char* g = env_("VPIPE_KANDINSKY_SR_GOLDEN");
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (g == nullptr || root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path d = fs::path(g) / "vae";
  std::vector<std::uint8_t> in;
  std::vector<float> lat, dec, lat_b, dec_b;
  ASSERT_TRUE(golden_(d, "in", &in) && golden_(d, "lat", &lat) &&
              golden_(d, "dec", &dec) && golden_(d, "lat_bf16", &lat_b) &&
              golden_(d, "dec_bf16", &dec_b));
  if (lat.empty() || lat_b.size() != lat.size() ||
      dec_b.size() != dec.size()) {
    return;
  }
  const int T = 1024, L = 128;
  const double enc_bar = rel_l2_(lat_b.data(), lat.data(), lat.size());
  const double dec_bar = rel_l2_(dec_b.data(), dec.data(), dec.size());
  double rel[2] = {0.0, 0.0}, mean[2] = {0.0, 0.0};
  float shift_scale = 0.0f;
  for (int shift = 0; shift < 2; ++shift) {
    genai::MetalFlux2Vae::Config vc;
    vc.autotune = false;
    vc.apply_shift = shift == 1;
    auto vae = genai::MetalFlux2Vae::load(
        genai::WeightSet::open((fs::path(root) / "vae").string(), nullptr),
        mc, vc, true);
    ASSERT_TRUE(vae != nullptr);
    if (!vae) { return; }
    shift_scale =
        vae->config().shift_factor * vae->config().scaling_factor;
    SharedBuffer img = mc->make_shared_buffer((std::size_t)3 * T * T * 2);
    auto* p = (_Float16*)img.contents();
    for (std::size_t i = 0; i < in.size(); ++i) {
      p[i] = (_Float16)((float)in[i] / 255.0f * 2.0f - 1.0f);
    }
    const SharedBuffer z = vae->encode(img, T, T);
    ASSERT_TRUE(!z.empty());
    if (z.empty()) { return; }
    std::vector<float> zf(lat.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < zf.size(); ++i) {
      zf[i] = (float)((const _Float16*)z.contents())[i];
      sum += (double)zf[i] - (double)lat[i];
    }
    rel[shift] = rel_l2_(zf.data(), lat.data(), lat.size());
    mean[shift] = sum / (double)zf.size();
    if (shift == 0) {
      SharedBuffer zh = mc->make_shared_buffer(lat.size() * 2);
      for (std::size_t i = 0; i < lat.size(); ++i) {
        ((_Float16*)zh.contents())[i] = (_Float16)lat[i];
      }
      std::string err;
      const SharedBuffer px = vae->decode(zh, L, L, &err);
      ASSERT_TRUE(!px.empty());
      if (px.empty()) { return; }
      std::vector<float> o(dec.size());
      for (std::size_t i = 0; i < o.size(); ++i) {
        const float v = (float)((const _Float16*)px.contents())[i];
        o[i] = (std::min(std::max(v, -1.0f), 1.0f) + 1.0f) * 0.5f;
      }
      const double dr = rel_l2_(o.data(), dec.data(), dec.size());
      std::printf("[kandinsky_image_sr] vae decode of the golden latent: "
                  "%.5f from fp32, %.2f dB (the reference's bf16 %.5f, "
                  "%.2f dB)\n", dr, psnr_(o.data(), dec.data(), dec.size()),
                  dec_bar, psnr_(dec_b.data(), dec.data(), dec.size()));
      EXPECT_TRUE(dr < dec_bar);
    }
  }
  std::printf("[kandinsky_image_sr] vae encode: z * scale %.5f from fp32 "
              "(the reference's bf16 %.5f), mean offset %+.5f; with the "
              "config's shift %.5f, mean offset %+.5f (-shift x scale "
              "%+.5f)\n", rel[0], enc_bar, mean[0], rel[1], mean[1],
              -shift_scale);
  EXPECT_TRUE(rel[0] < enc_bar);
  EXPECT_TRUE(std::fabs(mean[0]) < 0.1 * shift_scale);
  EXPECT_TRUE(std::fabs(mean[1] + shift_scale) < 0.1 * shift_scale);
}

// THE TRANSFORMER: the photo's latent (the restatement's fp32 encode)
// through one step at each factor's default timestep (0.05, 0.15, 0.244),
// x0 held against the fp32 reference with the reference's own bf16 run's
// distance from it as the bar.
TEST(kandinsky_image_sr, dit_matches_reference)
{
  const char* g = env_("VPIPE_KANDINSKY_SR_GOLDEN");
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (g == nullptr || root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path d = fs::path(g) / "dit";
  std::vector<float> lq;
  ASSERT_TRUE(golden_(d, "lq", &lq));
  const FlexData meta = read_json_(d / "meta.json");
  auto m = load_model_(mc, root);
  ASSERT_TRUE(m != nullptr && !lq.empty());
  if (!m || lq.empty()) { return; }
  MetalKandinskySrDit& dit = m->dit();
  SharedBuffer lqb = mc->make_shared_buffer(lq.size() * 4);
  std::memcpy(lqb.contents(), lq.data(), lq.size() * 4);
  const FlexData ts = meta.as_object().at("timesteps");
  int i = 0;
  for (const auto& tv : ts.as_array()) {
    const float t = (float)tv.as_real();
    const int ti = dit.timestep_index(t);
    ASSERT_TRUE(ti >= 0);
    std::vector<float> f32, b16;
    ASSERT_TRUE(golden_(d, fmt("x0_fp32_{}", i)(), &f32) &&
                golden_(d, fmt("x0_bf16_{}", i)(), &b16));
    SharedBuffer x0, x0h;
    std::string err;
    const perf_flops::Totals g0 = perf_flops::totals(perf_flops::kGpu);
    const std::uint64_t f0 = dit.gpu_flops().flushed();
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = dit.forward(lqb, ti, &x0, &x0h, &err);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    ASSERT_TRUE(ok);
    // THE METER: counted as encoded == derived from the shapes == credited
    // as the buffers retired.
    {
      const std::uint64_t counted = dit.gpu_flops().flushed() - f0;
      const std::uint64_t want = derived_flops_(dit.config());
      const std::uint64_t credited = credited_since_(g0, counted);
      std::printf("[kandinsky_image_sr] dit t %.3f: counted %.4f TFLOP, "
                  "derived %.4f, credited %.4f (%.1f TFLOP/s)\n", t,
                  counted / 1e12, want / 1e12, credited / 1e12,
                  counted / ms / 1e9);
      EXPECT_TRUE(counted == want);
      EXPECT_TRUE(credited == counted);
      EXPECT_TRUE(MetalKandinskySrDit::forward_flops(dit.config()) == want);
      EXPECT_TRUE(dit.gpu_flops().pending() == 0);
    }
    if (!ok || f32.empty()) {
      std::printf("[kandinsky_image_sr] %s\n", err.c_str());
      return;
    }
    const double ours = rel_l2_((const float*)x0.contents(), f32.data(),
                                f32.size());
    const double bar = rel_l2_(b16.data(), f32.data(), f32.size());
    std::printf("[kandinsky_image_sr] dit t %.3f: x0 %.5f from fp32 (the "
                "reference's bf16 %.5f, %.2fx), %.0f ms, %s, %ld dense "
                "GEMMs\n", t, ours, bar, ours / bar, ms,
                dit.uses_matrix_cores() ? "matrix cores" : "steel",
                dit.dense_gemms());
    EXPECT_TRUE(ours < 1.25 * bar);
    ++i;
  }
  EXPECT_TRUE(i == 3);
  // PROGRESS AND A STOP (the blocks are not waited for one by one): a
  // forward reports 1 .. blocks in turn; one abandoned at block 7 returns
  // false with no error, and the next is the uninterrupted one bit for bit.
  {
    const int ti = dit.timestep_index(0.244f);
    const int blocks = dit.config().blocks;
    SharedBuffer x0, x0h, y0, y0h;
    std::string err;
    std::vector<int> seen;
    auto record = [&](int done, int total) {
      seen.push_back(done);
      return total == blocks;
    };
    ASSERT_TRUE(dit.forward(lqb, ti, &x0, &x0h, &err, record));
    bool in_turn = (int)seen.size() == blocks;
    for (std::size_t k = 0; in_turn && k < seen.size(); ++k) {
      in_turn = seen[k] == (int)k + 1;
    }
    EXPECT_TRUE(in_turn);
    std::vector<float> want((const float*)x0.contents(),
                            (const float*)x0.contents() +
                                x0.byte_size() / 4);
    int last = 0;
    err.clear();
    const bool stopped = !dit.forward(lqb, ti, &y0, &y0h, &err,
                                      [&](int done, int) {
                                        last = done;
                                        return done < 7;
                                      });
    EXPECT_TRUE(stopped && err.empty() && last == 7);
    ASSERT_TRUE(dit.forward(lqb, ti, &y0, &y0h, &err));
    const bool same = y0.byte_size() >= want.size() * 4 &&
                      std::memcmp(y0.contents(), want.data(),
                                  want.size() * 4) == 0;
    std::printf("[kandinsky_image_sr] progress %zu calls in turn %d; "
                "stopped at block %d; the next forward %s\n", seen.size(),
                (int)in_turn, last, same ? "IDENTICAL" : "DIFFERENT");
    EXPECT_TRUE(same);
  }
}

// THE ACCELERATED ARMS, matrix cores only (an M5): each int8 tier of the
// blocks' projections and SageAttention's int8 QK (and P*V), the
// transformer's x0 at x4's default timestep against fp32 -- engaged (int8
// GEMMs counted; SageAttention's attention on the matrix cores) and within
// a gross bar of the reference's own bf16 distance. LOSSY by design: the
// figures are the measurement, the bar only catches a broken arm.
TEST(kandinsky_image_sr, accelerated_arms_stay_close)
{
  const char* g = env_("VPIPE_KANDINSKY_SR_GOLDEN");
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (g == nullptr || root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("[kandinsky_image_sr] no matrix cores: the int8 tiers and "
                "SageAttention decline here; SKIPPED\n");
    return;
  }
  const fs::path d = fs::path(g) / "dit";
  std::vector<float> lq, f32, b16;
  ASSERT_TRUE(golden_(d, "lq", &lq) && golden_(d, "x0_fp32_2", &f32) &&
              golden_(d, "x0_bf16_2", &b16));
  if (lq.empty() || f32.empty()) { return; }
  const double bar = rel_l2_(b16.data(), f32.data(), f32.size());
  ksr::Files f;
  std::string err;
  ASSERT_TRUE(ksr::resolve(root, &f, &err));
  struct Arm {
    const char* name;
    int tier, sage;
  };
  const Arm arms[] = {{"bf16", -1, 0},       {"accurate", 0, 0},
                      {"fast", 1, 0},        {"token", 2, 0},
                      {"token_plain", 3, 0}, {"sage QK", -1, 1},
                      {"sage QK + P*V", -1, 2}};
  for (const Arm& a : arms) {
    MetalKandinskySrDit::Config cfg;
    ASSERT_TRUE(MetalKandinskySrDit::config_from_dir(f.transformer, &cfg,
                                                     &err));
    cfg.i8_tier = a.tier;
    cfg.autotune = false;
    cfg.sage_attn = a.sage > 0;
    cfg.sage_pv8 = a.sage > 1;
    auto dit = MetalKandinskySrDit::load(
        genai::WeightSet::open(f.transformer, nullptr), mc, cfg, &err);
    ASSERT_TRUE(dit != nullptr);
    if (!dit) {
      std::printf("[kandinsky_image_sr] %s: %s\n", a.name, err.c_str());
      return;
    }
    SharedBuffer lqb = mc->make_shared_buffer(lq.size() * 4);
    std::memcpy(lqb.contents(), lq.data(), lq.size() * 4);
    SharedBuffer x0, x0h;
    const int ti = dit->timestep_index(0.244f);
    // Once to warm (the tuners off, the pipelines built), then timed.
    ASSERT_TRUE(dit->forward(lqb, ti, &x0, &x0h, &err));
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(dit->forward(lqb, ti, &x0, &x0h, &err));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    const double ours = rel_l2_((const float*)x0.contents(), f32.data(),
                                f32.size());
    std::printf("[kandinsky_image_sr] %-13s x0 %.5f from fp32 (%.2fx the "
                "reference's bf16), %.0f ms a tile, %ld int8 / %ld dense "
                "GEMMs, %.0f MB held, attention on %s\n", a.name, ours,
                ours / bar, ms, dit->i8_gemms(), dit->dense_gemms(),
                dit->held_bytes() / 1048576.0,
                dit->attention_on_matrix_cores() ? "the matrix cores"
                                                 : "steel");
    EXPECT_TRUE(ours < (a.tier < 0 && a.sage == 0 ? 1.25 : 6.0) * bar);
    EXPECT_TRUE(a.tier < 0 ? dit->i8_gemms() == 0 : dit->i8_gemms() > 0);
    EXPECT_TRUE(dit->uses_matrix_cores());
    if (a.tier >= 1) {
      EXPECT_TRUE(dit->held_bytes() <
                  MetalKandinskySrDit::weight_bytes([&] {
                    MetalKandinskySrDit::Config c = cfg;
                    c.i8_tier = -1;
                    return c;
                  }()));
    }
  }
}

namespace {

// One GELU module's ANE rows of a [rows, hidden] input: up [ffn, hidden]
// and down [hidden, ffn] bf16, the share pinned at half (one chunk of
// `rows / 2`). The module's output rows, as f32; empty when no module.
std::vector<float>
ane_gelu_rows_(Session& sess, bool exact, int rows, int hidden, int ffn,
               const std::vector<float>& x, const std::vector<float>& wu,
               const std::vector<float>& wd, int* r0)
{
  namespace rv = genai::relayvsr;
  MetalCompute* mc = sess.metal_compute();
  genai::AneFeedForward::Options o;
  o.session    = &sess;
  o.mc         = mc;
  o.tag        = exact ? "ut-gelu-exact" : "ut-gelu-tanh";
  o.hidden     = hidden;
  o.ffn        = ffn;
  o.seq        = rows;
  o.rows       = 0.5f;
  o.chunk      = rows / 2;
  o.gelu       = true;
  o.gelu_exact = exact;
  auto ane = genai::AneFeedForward::create(o);
  if (!ane) { return {}; }
  auto up = [&](const std::vector<float>& v) {
    SharedBuffer b = mc->make_shared_buffer(v.size() * 2);
    for (std::size_t i = 0; i < v.size(); ++i) {
      ((std::uint16_t*)b.contents())[i] = rv::to_bf16(v[i]);
    }
    return b;
  };
  SharedBuffer xb = up(x), ub = up(wu), db = up(wd);
  SharedBuffer yb = mc->make_shared_buffer((std::size_t)rows * hidden * 2);
  genai::AneFfnSource su, sd;
  su.w = &ub;
  sd.w = &db;
  ane->stage(0, std::vector<genai::AneFfnSource>{su, sd}, 0);
  if (!ane->join_stage(0)) { return {}; }
  const int n = ane->begin(xb, yb, rows);
  const bool ok = ane->finish(0, rows, 1.0, 0.0);
  if (!ok || n <= 0) { return {}; }
  *r0 = rows - n;
  std::vector<float> out((std::size_t)n * hidden);
  const auto* p = (const std::uint16_t*)yb.contents() +
                  (std::size_t)*r0 * hidden;
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = rv::from_bf16(p[i]);
  }
  return out;
}

double
gelu_ref_(double v, bool exact)
{
  return exact ? 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)))
               : 0.5 * v * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) *
                                            (v + 0.044715 * v * v * v)));
}

}  // namespace

// THE NEURAL ENGINE'S EXACT GELU (AneGraphSpec::gelu_exact). With identity
// weights a GELU module's output IS its activation, so over inputs spread
// across [-4, 4] each module is held against the model's exact GELU in
// f64. The two forms differ by 1.5e-4 (rel-L2) -- UNDER the module's own
// fp16 evaluation of either (MEASURED, M4 Pro: 2.7e-3 for the exact form
// spelled out, 3.8e-3 for the tanh form), so which formula a module runs
// cannot be read off its output; what can is how close it lands to the
// GELU the model was trained with, and the exact module must land closer
// than the tanh one. (The compiler's own `gelu` op in mode EXACT,
// VPIPE_ANE_GELU_OP=1, measured 2.8e-3 here and 4.6e-3 on the dense case
// below, against the spelled-out form's 3.2e-3.) And with dense random
// weights the exact module is a feed-forward to fp16's precision.
TEST(kandinsky_image_sr, ane_exact_gelu_is_the_exact_gelu)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  constexpr int R = 1024, H = 256;
  std::vector<float> x((std::size_t)R * H), eye((std::size_t)H * H, 0.0f);
  for (std::size_t i = 0; i < x.size(); ++i) {
    // bf16 values across [-4, 4], each exact in the module's fp16.
    x[i] = genai::relayvsr::round_elt(
        -4.0f + 8.0f * (float)((i * 2654435761u) % 65536) / 65535.0f, true);
  }
  for (int i = 0; i < H; ++i) { eye[(std::size_t)i * H + i] = 1.0f; }
  double err[2] = {0.0, 0.0};     // [module exact?], against exact GELU
  int r0 = 0;
  for (int e = 0; e < 2; ++e) {
    const std::vector<float> y =
        ane_gelu_rows_(sess, e == 1, R, H, H, x, eye, eye, &r0);
    if (y.empty()) {
      std::printf("[kandinsky_image_sr] no ANE module here; SKIPPED\n");
      return;
    }
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double ge = gelu_ref_(x[(std::size_t)r0 * H + i], true);
      num += (y[i] - ge) * (y[i] - ge);
      den += ge * ge;
    }
    err[e] = std::sqrt(num / den);
  }
  std::printf("[kandinsky_image_sr] ANE GELU, identity weights, against "
              "exact GELU: the exact module %.3g, the tanh module %.3g\n",
              err[1], err[0]);
  EXPECT_TRUE(err[1] < err[0]);
  EXPECT_TRUE(err[1] < 5e-3);
  double num = 0.0, den = 0.0;
  // A dense feed-forward: up [F, H], down [H, F], against f64.
  constexpr int F = 1024;
  std::vector<float> wu((std::size_t)F * H), wd((std::size_t)H * F);
  for (std::size_t i = 0; i < wu.size(); ++i) {
    wu[i] = genai::relayvsr::round_elt(
        0.12f * ((float)((i * 2246822519u) % 2001) / 1000.0f - 1.0f), true);
  }
  for (std::size_t i = 0; i < wd.size(); ++i) {
    wd[i] = genai::relayvsr::round_elt(
        0.06f * ((float)((i * 3266489917u) % 2001) / 1000.0f - 1.0f), true);
  }
  const std::vector<float> yd = ane_gelu_rows_(sess, true, R, H, F, x, wu,
                                               wd, &r0);
  ASSERT_TRUE(!yd.empty());
  if (yd.empty()) { return; }
  std::vector<double> h((std::size_t)F);
  for (int r = 0; r < R - r0; ++r) {
    const float* xr = &x[(std::size_t)(r0 + r) * H];
    for (int f = 0; f < F; ++f) {
      double a = 0.0;
      for (int k = 0; k < H; ++k) {
        a += (double)xr[k] * wu[(std::size_t)f * H + k];
      }
      h[(std::size_t)f] = gelu_ref_(a, true);
    }
    for (int c = 0; c < H; ++c) {
      double a = 0.0;
      for (int f = 0; f < F; ++f) {
        a += h[(std::size_t)f] * wd[(std::size_t)c * F + f];
      }
      const double v = yd[(std::size_t)r * H + c];
      num += (v - a) * (v - a);
      den += a * a;
    }
  }
  const double rel = std::sqrt(num / den);
  std::printf("[kandinsky_image_sr] ANE exact-GELU feed-forward %dx%d: "
              "%.3g from f64\n", H, F, rel);
  EXPECT_TRUE(rel < 1e-2);
}

// THE NEURAL ENGINE ON THE TRANSFORMER: the feed-forward and q / k / v
// split by rows with the GPU (the share pinned at half, so both split in
// every block), x0 at x4's timestep against fp32 -- engaged (the ANE's
// rows counted), within 1.25x the reference's own bf16 distance, and its
// distance from the GPU-only forward reported. Then the auto share's
// speed against the GPU alone. An M4-class Mac's lever; SKIPPED where no
// module builds.
TEST(kandinsky_image_sr, ane_tiers_stay_close)
{
  const char* g = env_("VPIPE_KANDINSKY_SR_GOLDEN");
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (g == nullptr || root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path d = fs::path(g) / "dit";
  std::vector<float> lq, f32, b16;
  ASSERT_TRUE(golden_(d, "lq", &lq) && golden_(d, "x0_fp32_2", &f32) &&
              golden_(d, "x0_bf16_2", &b16));
  if (lq.empty() || f32.empty()) { return; }
  const double bar = rel_l2_(b16.data(), f32.data(), f32.size());
  ksr::Files f;
  std::string err;
  ASSERT_TRUE(ksr::resolve(root, &f, &err));
  SharedBuffer lqb = mc->make_shared_buffer(lq.size() * 4);
  std::memcpy(lqb.contents(), lq.data(), lq.size() * 4);
  struct Arm {
    const char* name;
    bool ffn, qkv, int8;
    float rows;
  };
  const Arm arms[] = {{"GPU only", false, false, false, 0.0f},
                      {"ffn (half)", true, false, false, 0.5f},
                      {"ffn + qkv (half)", true, true, false, 0.5f},
                      {"ffn + qkv int8 (half)", true, true, true, 0.5f},
                      {"ffn + qkv (auto)", true, true, false, 0.0f}};
  std::vector<float> gpu;
  for (const Arm& a : arms) {
    MetalKandinskySrDit::Config cfg;
    ASSERT_TRUE(MetalKandinskySrDit::config_from_dir(f.transformer, &cfg,
                                                     &err));
    cfg.autotune = false;
    cfg.ane_ffn = a.ffn;
    cfg.ane_qkv = a.qkv;
    cfg.ane_int8 = a.int8;
    cfg.ane_rows = a.rows;
    auto dit = MetalKandinskySrDit::load(
        genai::WeightSet::open(f.transformer, nullptr), mc, cfg, &err);
    ASSERT_TRUE(dit != nullptr);
    if (!dit) { return; }
    SharedBuffer x0, x0h;
    const int ti = dit->timestep_index(0.244f);
    // A few forwards: the first builds the modules (and the auto share
    // measures both engines), the last is the one timed and compared.
    double ms = 0.0;
    const int runs = a.ffn && a.rows <= 0.0f ? 6 : 2;
    perf_flops::Totals g0{}, a0{};
    std::uint64_t f0 = 0;
    for (int r = 0; r < runs; ++r) {
      // The last forward's credit: GPU and ANE.
      (void)credited_since_(perf_flops::totals(perf_flops::kGpu), 0);
      g0 = perf_flops::totals(perf_flops::kGpu);
      a0 = perf_flops::totals(perf_flops::kAne);
      f0 = dit->gpu_flops().flushed();
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(dit->forward(lqb, ti, &x0, &x0h, &err));
      ms = std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count();
    }
    // THE SPLIT MOVES NO FLOPS: what the GPU credits and what the ANE
    // credits for its rows add up to the whole forward.
    {
      const std::uint64_t counted = dit->gpu_flops().flushed() - f0;
      const std::uint64_t gpu_cr = credited_since_(g0, counted);
      const std::uint64_t ane_cr =
          perf_flops::totals(perf_flops::kAne).flops - a0.flops;
      const std::uint64_t want = derived_flops_(dit->config());
      std::printf("[kandinsky_image_sr] %-22s GPU %.4f + ANE %.4f TFLOP "
                  "(the forward %.4f)\n", a.name, gpu_cr / 1e12,
                  ane_cr / 1e12, want / 1e12);
      EXPECT_TRUE(gpu_cr == counted);
      if (a.ffn && a.rows > 0.0f) {
        EXPECT_TRUE(ane_cr > 0);
        EXPECT_TRUE(gpu_cr + ane_cr == want);
      }
      if (!a.ffn) { EXPECT_TRUE(gpu_cr == want && ane_cr == 0); }
    }
    if (a.ffn && !dit->ane_armed()) {
      std::printf("[kandinsky_image_sr] no ANE module here; SKIPPED\n");
      return;
    }
    const float* y = (const float*)x0.contents();
    if (!a.ffn) { gpu.assign(y, y + f32.size()); }
    const double ours = rel_l2_(y, f32.data(), f32.size());
    const double vs_gpu =
        gpu.empty() ? 0.0 : rel_l2_(y, gpu.data(), gpu.size());
    std::printf("[kandinsky_image_sr] %-22s x0 %.5f from fp32 (%.2fx the "
                "reference's bf16), %.5f from GPU-only, %.0f ms a tile, ANE "
                "rows %ld ffn / %ld qkv\n", a.name, ours, ours / bar,
                vs_gpu, ms, dit->ane_rows(), dit->ane_qkv_rows());
    EXPECT_TRUE(ours < 1.25 * bar);
    if (a.ffn && a.rows > 0.0f) {
      EXPECT_TRUE(dit->ane_rows() > 0);
      EXPECT_TRUE(!a.qkv || dit->ane_qkv_rows() > 0);
    }
  }
}

// THE STAGE BOOKS THE ANE: with ane_ffn (and ane_qkv) one CoreML claim for
// both modules at MetalKandinskySrDit::ane_runtime_bytes; ane_qkv and
// ane_int8 alone, without ane_ffn, ask for nothing.
TEST(kandinsky_image_sr, the_stage_books_the_ane)
{
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (root == nullptr) { return; }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  ksr::Files f;
  MetalKandinskySrDit::Config cfg;
  std::string err;
  ASSERT_TRUE(ksr::resolve(root, &f, &err) &&
              KandinskySr::configs(f, &cfg, &err));
  auto claimed = [&](bool ffn, bool qkv) {
    FlexData c = FlexData::make_object();
    c.as_object().insert_or_assign("hf_dir", FlexData::make_string(root));
    c.as_object().insert_or_assign("ane_ffn", FlexData::make_bool(ffn));
    c.as_object().insert_or_assign("ane_qkv", FlexData::make_bool(qkv));
    KandinskyImageSrStage st(&sess, "ksr", std::vector<InEdge>{},
                             std::move(c));
    std::size_t bytes = 0;
    int n = 0;
    for (const ResourceClaim& rc : st.declare_resources()) {
      std::string label;
      std::size_t unit = 0;
      int units = 0;
      if (model_memory::parse_coreml_claim(rc, &label, &unit, &units)) {
        bytes = unit * (std::size_t)units;
        ++n;
      }
    }
    return std::pair{n, bytes};
  };
  MetalKandinskySrDit::Config ff = cfg, both = cfg;
  ff.ane_ffn = true;
  both.ane_ffn = both.ane_qkv = true;
  const auto [n0, b0] = claimed(false, true);
  const auto [n1, b1] = claimed(true, false);
  const auto [n2, b2] = claimed(true, true);
  std::printf("[kandinsky_image_sr] ANE claims: none %d (%zu), ffn %d "
              "(%.1f MB), ffn + qkv %d (%.1f MB)\n", n0, b0, n1,
              b1 / 1048576.0, n2, b2 / 1048576.0);
  EXPECT_TRUE(n0 == 0);
  EXPECT_TRUE(n1 == 1 && b1 == MetalKandinskySrDit::ane_runtime_bytes(ff));
  EXPECT_TRUE(n2 == 1 &&
              b2 == MetalKandinskySrDit::ane_runtime_bytes(both) && b2 > b1);
}

// THE PIPELINE END TO END, against the reference's: x4 over two tiles, x1
// padded to one, x2 over two at creativity 6 -- the picture held against
// the fp32 run with the reference's bf16 run's distance as the bar (its
// VAE in bf16 is most of it; ours runs f16).
namespace {

// One case of the e2e golden through upscale(): the picture's distance
// from the reference's fp32 (`ours`) and the reference's own bf16 (`bar`).
// False (and a line) where it did not run.
bool
run_e2e_case_(KandinskySr* m, const fs::path& d, const FlexData& c,
              const char* arm, double* ours, double* bar)
{
  const auto co = c.as_object();
  const std::string name(co.at("name").as_string(""));
  const int h = (int)co.at("h").as_int(), w = (int)co.at("w").as_int();
  const int f = (int)co.at("factor").as_int();
  const float t = (float)co.at("t").as_real();
  std::vector<std::uint8_t> u8;
  std::vector<float> f32, b16;
  if (!golden_(d, name + "_in", &u8) || !golden_(d, name + "_fp32", &f32) ||
      !golden_(d, name + "_bf16", &b16)) {
    std::printf("[kandinsky_image_sr] %s: no golden\n", name.c_str());
    return false;
  }
  const int ti = m->dit().timestep_index(t);
  if (ti < 0) { return false; }
  const std::vector<float> in = u8_to_f32_(u8);
  const ksr::Plan p = ksr::plan(h, w, f, m->tile_pixels(), 0.25f);
  ksr::Canvas cv;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = ksr::upscale(
      in.data(), p,
      [&](int, int, const float* a, float* b) {
        return m->tile(a, b, ti, &err);
      },
      &cv);
  const double s = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  if (!ok || cv.rgb.size() != f32.size()) {
    std::printf("[kandinsky_image_sr] %s: %s\n", name.c_str(), err.c_str());
    return false;
  }
  *ours = rel_l2_(cv.rgb.data(), f32.data(), f32.size());
  *bar = rel_l2_(b16.data(), f32.data(), f32.size());
  std::printf("[kandinsky_image_sr] e2e%s %s (x%d, t %.4g, %d tile(s)): "
              "%.5f from fp32, %.2f dB (the reference's bf16 %.5f, %.2f "
              "dB), %.1f s\n", arm, name.c_str(), f, t, p.tiles(), *ours,
              psnr_(cv.rgb.data(), f32.data(), f32.size()), *bar,
              psnr_(b16.data(), f32.data(), f32.size()), s);
  return true;
}

}  // namespace

TEST(kandinsky_image_sr, upscales_as_the_reference)
{
  const char* g = env_("VPIPE_KANDINSKY_SR_GOLDEN");
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (g == nullptr || root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path d = fs::path(g) / "e2e";
  const FlexData meta = read_json_(d / "meta.json");
  auto m = load_model_(mc, root);
  ASSERT_TRUE(m != nullptr && meta.is_object());
  if (!m || !meta.is_object()) { return; }
  const FlexData cases = meta.as_object().at("cases");
  int ran = 0;
  for (const auto& c : cases.as_array()) {
    double ours = 0.0, bar = 0.0;
    const bool ok = run_e2e_case_(m.get(), d, c, "", &ours, &bar);
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    EXPECT_TRUE(ours < bar);
    ++ran;
  }
  EXPECT_TRUE(ran == 3);
}

// THE ACCELERATED PICTURE, matrix cores only (an M5): each int8 tier of
// i8_gemm on the transformer's projections, the VAE f16 -- the whole
// picture within 1.5x the reference's own bf16 distance; and vae_i8_gemm
// on top (KandinskySr::load's vae_i8_tier: the VAE DECODER's 3x3 convs
// int8, the encode f16) on 'accurate' and 'token', within 2x: on a
// restoration (x1, the transformer moving the picture least) the codec's
// int8 is the larger loss, which is why the stage asks it apart.
// VPIPE_KANDINSKY_SR_VAE_I8=2 takes the encode too, and fails that bar.
// Engaged -- int8 GEMMs and int8 convs counted, none in the f16 VAE. LOSSY
// by design: the figures are the measurement.
TEST(kandinsky_image_sr, int8_pictures_stay_close)
{
  const char* g = env_("VPIPE_KANDINSKY_SR_GOLDEN");
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (g == nullptr || root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("[kandinsky_image_sr] no matrix cores: the int8 picture is "
                "not offered here; SKIPPED\n");
    return;
  }
  const fs::path d = fs::path(g) / "e2e";
  const FlexData meta = read_json_(d / "meta.json");
  ASSERT_TRUE(meta.is_object());
  if (!meta.is_object()) { return; }
  const FlexData cases = meta.as_object().at("cases");
  const char* names[] = {"accurate", "fast", "token", "token_plain"};
  struct Arm {
    int tier, vae;
  };
  const Arm arms[] = {{0, -1}, {1, -1}, {2, -1}, {3, -1}, {0, 0}, {2, 2}};
  for (const Arm& a : arms) {
    auto m = load_model_(mc, root, nullptr, a.tier, a.vae);
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    const std::string arm =
        fmt(" int8 {}{}", names[a.tier],
            a.vae >= 0 ? " + VAE decode" : "")();
    int ran = 0;
    for (const auto& c : cases.as_array()) {
      double ours = 0.0, bar = 0.0;
      const bool ok = run_e2e_case_(m.get(), d, c, arm.c_str(), &ours, &bar);
      ASSERT_TRUE(ok);
      if (!ok) { continue; }
      EXPECT_TRUE(ours < (a.vae >= 0 ? 2.0 : 1.5) * bar);
      ++ran;
    }
    std::printf("[kandinsky_image_sr]%s: %ld int8 GEMMs and %d int8 VAE "
                "convs over the pictures [%s]\n", arm.c_str(),
                m->dit().i8_gemms(), m->vae().i8_convs(),
                m->vae().accel_note().c_str());
    EXPECT_TRUE(ran == 3);
    EXPECT_TRUE(m->dit().config().i8_tier == a.tier);
    EXPECT_TRUE(m->dit().i8_gemms() > 0);
    EXPECT_TRUE(a.vae >= 0 ? m->vae().i8_convs() > 0
                           : m->vae().i8_convs() == 0);
  }
}

// THE PLAN BOOKS WHAT A RUN HOLDS: the device's peak allocation over a load
// and one tile against the weights as held and a tile's working set -- the
// transformer's forward and buffers (KandinskySr::tile_bytes) and the VAE's
// working set off its config (model_memory::vae_decode_scratch_bytes) --
// in every arm the stage runs on this GPU: untuned, and tuned as the stage
// runs by default (the tuners' scratch); without matrix cores the ANE's
// modules, whose chunk buffers are Metal's and booked in the CoreML claim
// (what CoreML wires beside them is printed, not asserted: other
// processes move the system's figure); on the matrix cores every int8
// tier, SageAttention and vae_i8_gemm (the decoder's int8 convolution,
// its quantized copies inside the decode's figure). And the
// transformer's load alone is held to its
// figure. The VAE's is printed against its file, which is what the stage
// (as every MetalFlux2Vae holder) claims it at: MetalFlux2Vae holds more
// -- 3.3 MB on an M4 (its GroupNorm partials, layouts), TWICE on matrix
// cores (each 3x3 weight in the gather's layout and as the hardware
// convolution's HWIO twin) -- which the arena's decode figure covers here.
TEST(kandinsky_image_sr, allocates_what_it_books)
{
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  ksr::Files f;
  std::string err;
  ASSERT_TRUE(ksr::resolve(root, &f, &err));
  MetalKandinskySrDit::Config base;
  ASSERT_TRUE(KandinskySr::configs(f, &base, &err));
  const int T = base.tile * 8;
  {
    MetalKandinskySrDit::Config c = base;
    c.autotune = false;
    const std::size_t a0 = mc->memory_budget_settled().allocated;
    auto dit = MetalKandinskySrDit::load(
        genai::WeightSet::open(f.transformer, nullptr), mc, c, &err);
    ASSERT_TRUE(dit != nullptr);
    const std::size_t a1 = mc->memory_budget().allocated;
    genai::MetalFlux2Vae::Config vc;
    vc.autotune = false;
    vc.apply_shift = false;
    auto vae = genai::MetalFlux2Vae::load(
        genai::WeightSet::open(f.vae, nullptr), mc, vc, true);
    ASSERT_TRUE(vae != nullptr);
    const std::size_t a2 = mc->memory_budget().allocated;
    const std::size_t wd = MetalKandinskySrDit::weight_bytes(c);
    const std::size_t wv = model_memory::dir_weights_bytes(f.vae);
    std::printf("[kandinsky_image_sr] the transformer's load %.2f MB "
                "against %.2f booked (of it %.2f on the host); the VAE's "
                "%.2f against its file's %.2f\n", (a1 - a0) / 1048576.0,
                wd / 1048576.0,
                (double)c.timesteps.size() * 2 * c.dim * 4 / 1048576.0,
                (a2 - a1) / 1048576.0, wv / 1048576.0);
    EXPECT_TRUE(a1 - a0 <= wd);
  }
  const bool mx = mc->supports_matrix_cores();
  struct Arm {
    const char* name;
    int tier;
    bool tuned, sage, pv8, ane, qkv, int8;
    int vae = -1;               // vae_i8_gemm's tier (the decoder), -1 off
  };
  std::vector<Arm> arms = {
    {"untuned", -1, false, false, false, false, false, false},
    {"tuned", -1, true, false, false, false, false, false}};
  if (mx) {
    arms.push_back({"accurate, tuned", 0, true, false, false, false, false,
                    false});
    arms.push_back({"fast", 1, true, false, false, false, false, false});
    arms.push_back({"token", 2, true, false, false, false, false, false});
    arms.push_back({"token_plain", 3, true, false, false, false, false,
                    false});
    arms.push_back({"sage qk + pv", -1, true, true, true, false, false,
                    false});
    arms.push_back({"token + sage qk + pv", 2, true, true, true, false,
                    false, false});
    arms.push_back({"accurate + vae, tuned", 0, true, false, false, false,
                    false, false, 0});
    arms.push_back({"token + vae", 2, true, false, false, false, false,
                    false, 2});
  } else {
    arms.push_back({"ane ffn + qkv", -1, true, false, false, true, true,
                    false});
    arms.push_back({"ane ffn + qkv int8", -1, true, false, false, true,
                    true, true});
  }
  std::vector<float> in((std::size_t)3 * T * T), out(in.size());
  for (std::size_t i = 0; i < in.size(); ++i) {
    in[i] = (float)((i * 2654435761u >> 13) % 256) / 255.0f;
  }
  for (const Arm& a : arms) {
    MetalKandinskySrDit::Config cfg = base;
    cfg.autotune = a.tuned;
    cfg.i8_tier = a.tier;
    cfg.sage_attn = a.sage;
    cfg.sage_pv8 = a.pv8;
    cfg.ane_ffn = a.ane;
    cfg.ane_qkv = a.qkv;
    cfg.ane_int8 = a.int8;
    cfg.ane_rows = a.ane ? 0.5f : 0.0f;
    std::unique_ptr<KandinskySr> m;
    std::size_t held = 0, loaded = 0, wired0 = 0, wired1 = 0;
    MetalKandinskySrDit::Config ran = cfg;
    const std::size_t peak = device_peak_of_(mc, [&] {
      const std::size_t a0 = mc->memory_budget().allocated;
      wired0 = mc->memory_budget().wired;
      m = KandinskySr::load(genai::WeightSet::open(f.transformer, nullptr),
                            genai::WeightSet::open(f.vae, nullptr), mc, cfg,
                            a.tuned, &err, a.vae);
      if (!m) { return; }
      const std::size_t a1 = mc->memory_budget().allocated;
      loaded = a1 > a0 ? a1 - a0 : 0;
      held = m->dit().held_bytes();
      ran = m->dit().config();
      (void)m->tile(in.data(), out.data(), m->dit().timestep_index(0.244f),
                    &err);
      wired1 = mc->memory_budget().wired;
    });
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    // As the stage books it: the transformer at the layout the load took,
    // the VAE as stored, the run's arena at one tile, the ANE's claim.
    const std::size_t wb = MetalKandinskySrDit::weight_bytes(ran) +
                           model_memory::dir_weights_bytes(f.vae);
    const std::size_t rb =
        KandinskySr::tile_bytes(ran) +
        model_memory::vae_decode_scratch_bytes(f.root, T, T);
    const std::size_t ane = MetalKandinskySrDit::ane_runtime_bytes(ran);
    const std::size_t ane_held = m->dit().ane_held_bytes();
    const std::size_t wired = wired1 > wired0 ? wired1 - wired0 : 0;
    std::printf("[kandinsky_image_sr] %-21s load %.1f MB against %.1f "
                "booked; load + one tile %.1f against %.1f (weights %.1f, "
                "a tile %.1f%s)", a.name, loaded / 1048576.0,
                wb / 1048576.0, peak / 1048576.0,
                (wb + rb + ane) / 1048576.0, wb / 1048576.0,
                rb / 1048576.0,
                ane > 0 ? fmt(", the ANE's claim {:.1f}",
                              ane / 1048576.0)().c_str()
                        : "");
    if (a.ane) {
      std::printf("; ANE rows %ld / %ld, modules %s / %s, held %.1f MB, "
                  "system wired +%.1f MB", m->dit().ane_rows(),
                  m->dit().ane_qkv_rows(),
                  m->dit().ane_armed() ? "built" : "declined",
                  m->dit().ane_qkv_armed() ? "built" : "declined",
                  ane_held / 1048576.0, wired / 1048576.0);
    }
    std::printf("\n");
    EXPECT_TRUE(held == MetalKandinskySrDit::weight_bytes(ran));
    EXPECT_TRUE(peak <= wb + rb + ane);
    EXPECT_TRUE(ran.i8_tier == cfg.i8_tier);
    EXPECT_TRUE(!a.ane || (m->dit().ane_armed() && ane_held <= ane));
    EXPECT_TRUE(a.vae < 0 ? m->vae().i8_convs() == 0
                          : m->vae().i8_convs() > 0);
    m.reset();
  }
}

namespace {

// One picture, u8 [3, h, w], tagged in its sideband.
class KsrSource : public TypedStage<KsrSource> {
public:
  static constexpr const char* kTypeName = "ut-ksr-source";
  using TypedStage::TypedStage;
  std::vector<std::uint8_t> px;
  int h = 0, w = 0;
  bool sent = false;
  std::function<void()> before;   // run once, ahead of the picture

  void reset_run_state() override { sent = false; }

  Job
  process(RuntimeContext& ctx) override
  {
    if (sent) { ctx.signal_done(); co_return; }
    if (before) { before(); }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, h, w};
    b->resize_contiguous(px.size());
    std::memcpy(b->as_u8(), px.data(), px.size());
    FlexData sb = FlexData::make_object();
    bag::set_integer(sb, "tag", 7);
    b->sideband = std::move(sb);
    sent = true;
    co_await ctx.write(0, std::move(b));
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class KsrSink : public TypedStage<KsrSink> {
public:
  static constexpr const char* kTypeName = "ut-ksr-sink";
  using TypedStage::TypedStage;
  std::vector<std::uint8_t> got;
  std::vector<std::int64_t> shape;
  bool u8 = false;
  std::int64_t tag = -1;
  std::size_t booked = 0;
  int beats = 0;

  void reset_run_state() override { beats = 0; }

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    if (tb != nullptr) {
      u8 = tb->dtype == TensorBeat::DType::U8;
      shape.assign(tb->shape.begin(), tb->shape.end());
      std::size_t n = 1;
      for (const auto d : tb->shape) { n *= (std::size_t)d; }
      if (u8) { got.assign(tb->as_u8(), tb->as_u8() + n); }
      tag = bag::integer(tb->sideband, "tag", -1);
    }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = mgr->declared_scratch("kandinsky-image-sr:ksr");
    }
    ++beats;
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

}  // namespace

// THE STAGE: a u8 picture in, x4 out -- the same bytes as the library's
// own run of that picture (both untuned, so they run the same kernels),
// the input's sideband carried, the arena booked at the picture's size
// while it runs, and everything given back at the end of the stream.
TEST(kandinsky_image_sr, the_stage_upscales_a_picture)
{
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (root == nullptr) { return; }
  constexpr int H = 200, W = 320, F = 4;
  std::vector<std::uint8_t> px((std::size_t)3 * H * W);
  for (std::size_t i = 0; i < px.size(); ++i) {
    // A smooth picture with an edge: something an upscaler has to draw.
    const int c = (int)(i / ((std::size_t)H * W));
    const int y = (int)(i / W % H), x = (int)(i % W);
    px[i] = (std::uint8_t)(x < W / 2 ? 40 + c * 60 + y / 4
                                     : 200 - c * 50 + x / 8);
  }
  // The library's run of the picture.
  std::vector<std::uint8_t> want;
  {
    Session ls;
    MetalCompute* mc = ls.metal_compute();
    if (mc == nullptr) { return; }
    auto m = load_model_(mc, root);
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    const std::vector<float> in = u8_to_f32_(px);
    ksr::Canvas cv;
    std::string err;
    const int ti = m->dit().timestep_index(0.244f);
    ASSERT_TRUE(ksr::upscale(in.data(),
                             ksr::plan(H, W, F, m->tile_pixels(), 0.25f),
                             [&](int, int, const float* a, float* b) {
                               return m->tile(a, b, ti, &err);
                             },
                             &cv));
    want.resize(cv.rgb.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      want[i] = (std::uint8_t)std::min(std::max(cv.rgb[i] * 255.0f, 0.0f),
                                       255.0f);
    }
  }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<KsrSource>(&sess, "src",
                                           std::vector<InEdge>{},
                                           FlexData::make_object());
  src_u->px = px;
  src_u->h = H;
  src_u->w = W;
  src_u->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(src_u));
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(root));
  cfg.as_object().insert_or_assign("autotune", FlexData::make_bool(false));
  // Loaded at the picture, as a pixel upscaler between a draft and its
  // refine is: everything booked in the condition phase.
  cfg.as_object().insert_or_assign("defer_load", FlexData::make_bool(true));
  auto* st = static_cast<KandinskyImageSrStage*>(pl->insert_stage(
      std::make_unique<KandinskyImageSrStage>(
          &sess, "ksr", std::vector<InEdge>{{src, 0}}, cfg)));
  auto* sink = static_cast<KsrSink*>(pl->insert_stage(
      std::make_unique<KsrSink>(&sess, "sink", std::vector<InEdge>{{st, 0}},
                                FlexData::make_object())));
  for (const ResourceClaim& c : st->declare_resources()) {
    EXPECT_TRUE(c.phase == model_memory::kPhaseCondition);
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
  std::size_t same = 0;
  const bool shaped = sink->beats == 1 && sink->u8 &&
                      sink->shape ==
                          std::vector<std::int64_t>{3, F * H, F * W} &&
                      sink->got.size() == want.size();
  if (shaped) {
    for (std::size_t i = 0; i < want.size(); ++i) {
      same += sink->got[i] == want[i] ? 1 : 0;
    }
  }
  std::printf("[kandinsky_image_sr] stage: %d beat(s), [3, %lld, %lld] %s, "
              "%zu of %zu bytes the library's, tag %lld; arena %.1f MB "
              "while it ran, %.1f after; loads %d, timestep %.4g\n",
              sink->beats,
              sink->shape.size() == 3 ? (long long)sink->shape[1] : 0LL,
              sink->shape.size() == 3 ? (long long)sink->shape[2] : 0LL,
              sink->u8 ? "u8" : "?", same, want.size(),
              (long long)sink->tag, sink->booked / 1048576.0,
              mgr->declared_scratch("kandinsky-image-sr:ksr") / 1048576.0,
              st->loads(), st->timestep());
  EXPECT_TRUE(shaped && same == want.size());
  EXPECT_TRUE(sink->tag == 7);
  // The arena as the picture needs it, booked before it ran: a tile's
  // device working set, the host's (the input -- here smaller than a tile,
  // so padded too -- a tile in and out, the canvas) and a u8 beat.
  {
    ksr::Files fl;
    MetalKandinskySrDit::Config dc;
    std::string e;
    ASSERT_TRUE(ksr::resolve(root, &fl, &e) &&
                KandinskySr::configs(fl, &dc, &e));
    const int T = dc.tile * 8;
    const ksr::Plan p = ksr::plan(H, W, F, T, 0.25f);
    const std::uint64_t want_arena =
        KandinskySr::tile_bytes(dc) +
        (std::uint64_t)model_memory::vae_decode_scratch_bytes(fl.root, T, T) +
        ksr::host_bytes(p) + (std::uint64_t)3 * F * H * F * W;
    std::printf("[kandinsky_image_sr] stage arena %.3f MB, the picture's "
                "figure %.3f (padded %dx%d of %dx%d)\n",
                sink->booked / 1048576.0, want_arena / 1048576.0, p.ph,
                p.pw, H, W);
    EXPECT_TRUE(p.ph != H && sink->booked == want_arena);
  }
  EXPECT_TRUE(mgr->declared_scratch("kandinsky-image-sr:ksr") == 0);
  EXPECT_TRUE(st->loads() == 1 && std::fabs(st->timestep() - 0.244f) < 1e-7f);
}

// WHERE A PICTURE'S TIME GOES (a bench: VPIPE_KANDINSKY_SR_BENCH=1 with the
// model). A 448 px picture at x4 -- four 1024 px tiles, 1792 px out --
// through upscale() as the stage runs it, each tile's phases from
// KandinskySr::last_times, the host's own (bicubic, blend) the rest. The
// transformer's FLOPs are counted from its shapes; the VAE's are what it
// credits to the meter. _BENCH_TIER none | accurate | fast | token |
// token_plain, _BENCH_VAE_TIER the same names (vae_i8_gemm: the decode;
// VPIPE_KANDINSKY_SR_VAE_I8=2 the encode too), _BENCH_SAGE 0 | 1 | 2,
// _BENCH_TUNE 0 | 1 (default 1, as the stage), _BENCH_ROUNDS (default 3),
// _BENCH_PX (default 448).
TEST(kandinsky_image_sr, tile_bench)
{
  if (env_("VPIPE_KANDINSKY_SR_BENCH") == nullptr) { return; }
  const char* root = env_("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (root == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto env_int = [](const char* k, int d) {
    const char* v = env_(k);
    return v != nullptr ? std::atoi(v) : d;
  };
  auto tier_of = [](const char* k) {
    const char* t = env_(k);
    if (t == nullptr) { return -1; }
    const std::string s(t);
    return s == "accurate" ? 0 : s == "fast" ? 1 : s == "token" ? 2
         : s == "token_plain" ? 3 : -1;
  };
  const int tier = tier_of("VPIPE_KANDINSKY_SR_BENCH_TIER");
  const int vae_tier = tier_of("VPIPE_KANDINSKY_SR_BENCH_VAE_TIER");
  const int sage = env_int("VPIPE_KANDINSKY_SR_BENCH_SAGE", 0);
  const bool tune = env_int("VPIPE_KANDINSKY_SR_BENCH_TUNE", 1) != 0;
  const int rounds = env_int("VPIPE_KANDINSKY_SR_BENCH_ROUNDS", 3);
  const int px = env_int("VPIPE_KANDINSKY_SR_BENCH_PX", 448);
  ksr::Files f;
  MetalKandinskySrDit::Config dc;
  std::string err;
  ASSERT_TRUE(ksr::resolve(root, &f, &err) &&
              KandinskySr::configs(f, &dc, &err));
  dc.autotune = tune;
  dc.i8_tier = mc->supports_matrix_cores() ? tier : -1;
  dc.sage_attn = mc->supports_matrix_cores() && sage > 0;
  dc.sage_pv8 = dc.sage_attn && sage > 1;
  auto m = KandinskySr::load(genai::WeightSet::open(f.transformer, nullptr),
                             genai::WeightSet::open(f.vae, nullptr), mc, dc,
                             tune, &err, vae_tier);
  ASSERT_TRUE(m != nullptr);
  if (!m) {
    std::printf("[kandinsky_image_sr] %s\n", err.c_str());
    return;
  }
  if (!m->vae().accel_note().empty()) {
    std::printf("[kandinsky_image_sr] vae: %s\n",
                m->vae().accel_note().c_str());
  }
  // A picture with structure at every scale: gradients and a ripple.
  std::vector<float> in((std::size_t)3 * px * px);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < px; ++y) {
      for (int x = 0; x < px; ++x) {
        const float v = 0.5f + 0.25f * std::sin(0.11f * x + 0.7f * c) *
                                   std::cos(0.07f * y) +
                        0.2f * ((float)(x + y) / (2.0f * px) - 0.5f);
        in[((std::size_t)c * px + y) * px + x] = v;
      }
    }
  }
  const int ti = m->dit().timestep_index(0.244f);
  const MetalKandinskySrDit::Config& c = m->dit().config();
  const long long n = c.tokens(), D = c.dim, F = c.ffn;
  const double dit_flops =
      (double)c.blocks *
          (4.0 * genai::gemm_flops(n, D, D) + genai::gemm_flops(n, F, D) +
           genai::gemm_flops(n, D, F) +
           (double)genai::attention_flops(c.heads, n * n, c.head_dim)) +
      (double)genai::gemm_flops(n, D, 4 * c.in_ch) +
      (double)genai::gemm_flops(n, 4 * c.in_ch, D);
  const ksr::Plan p = ksr::plan(px, px, 4, m->tile_pixels(), 0.25f);
  for (int r = 0; r <= rounds; ++r) {
    KandinskySr::TileTimes sum;
    const std::uint64_t vae0 = m->vae().gpu_flops().flushed();
    const std::uint64_t dit0 = m->dit().gpu_flops().flushed();
    const perf_flops::Totals g0 = perf_flops::totals(perf_flops::kGpu);
    ksr::Canvas cv;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = ksr::upscale(
        in.data(), p,
        [&](int, int, const float* a, float* b) {
          const bool k = m->tile(a, b, ti, &err);
          const KandinskySr::TileTimes& t = m->last_times();
          sum.in += t.in; sum.encode += t.encode; sum.latent += t.latent;
          sum.dit += t.dit; sum.decode += t.decode; sum.out += t.out;
          return k;
        },
        &cv);
    const double wall = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    ASSERT_TRUE(ok);
    if (!ok) {
      std::printf("[kandinsky_image_sr] %s\n", err.c_str());
      return;
    }
    const double vae_flops =
        (double)(m->vae().gpu_flops().flushed() - vae0);
    const double dit_counted =
        (double)(m->dit().gpu_flops().flushed() - dit0);
    {
      // What a decode's memory read waits for: the footprint above the
      // device's allocation, and the settled read's time.
      const MetalCompute::MemoryBudget b = mc->memory_budget();
      const auto s0 = std::chrono::steady_clock::now();
      (void)mc->memory_budget_settled();
      std::printf("[kandinsky_image_sr] footprint %.0f MB, allocated %.0f "
                  "MB: a settled read %.0f ms\n",
                  b.self_graphics / 1048576.0, b.allocated / 1048576.0,
                  std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - s0).count());
    }
    const int nt = p.tiles();
    const double all = dit_flops * nt + vae_flops;
    const double metered =
        (double)credited_since_(g0, (std::uint64_t)(dit_counted + vae_flops));
    std::printf("[kandinsky_image_sr] the meter: %.2f TFLOP credited over "
                "the picture (dit %.2f + vae %.2f counted; dit derived "
                "%.2f): %.1f TFLOP/s\n", metered / 1e12, dit_counted / 1e12,
                vae_flops / 1e12, dit_flops * nt / 1e12, metered / wall / 1e9);
    EXPECT_TRUE(dit_counted == dit_flops * nt);
    std::printf("[kandinsky_image_sr] bench%s %dx%d x4 (%d tiles): %.0f ms "
                "= a tile in %.1f encode %.1f latent %.1f dit %.1f "
                "decode %.1f out %.1f, host rest %.1f (ms per tile); "
                "dit %.1f TFLOP/s (%.2f TFLOP a tile), vae %.1f TFLOP/s "
                "(%.2f TFLOP a tile), whole %.1f TFLOP/s\n",
                r == 0 ? " (warm-up)" : "", px, px, nt, wall, sum.in / nt,
                sum.encode / nt, sum.latent / nt, sum.dit / nt,
                sum.decode / nt, sum.out / nt, (wall - sum.total()) / nt,
                dit_flops / (sum.dit / nt) / 1e9, dit_flops / 1e12,
                vae_flops / (sum.encode + sum.decode) / 1e9,
                vae_flops / nt / 1e12, all / wall / 1e9);
  }
}

// A DEFERRED LOAD THAT FAILS gives back what the plan booked: the
// transformer's config is unreadable by the picture (hard links: the
// release is not touched).
TEST(kandinsky_image_sr, a_deferred_load_that_fails_withdraws)
{
  namespace fs = std::filesystem;
  const char* root = std::getenv("VPIPE_KANDINSKY_SR_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  const fs::path dir = fs::temp_directory_path() / "ut-ksr-gone";
  std::error_code ec;
  fs::remove_all(dir, ec);
  for (const char* sub : {"transformer", "vae"}) {
    fs::create_directories(dir / sub, ec);
    for (const auto& f : fs::directory_iterator(fs::path(root) / sub, ec)) {
      if (!f.is_regular_file()) { continue; }
      fs::create_hard_link(fs::canonical(f.path()),
                           dir / sub / f.path().filename(), ec);
      if (ec) {
        std::printf("[kandinsky_image_sr] no hard links into %s; "
                    "skipping\n", dir.c_str());
        fs::remove_all(dir, ec);
        return;
      }
    }
  }
  fs::copy_file(fs::path(root) / "model_index.json",
                dir / "model_index.json", ec);
  ksr::Files fl;
  std::string err;
  ASSERT_TRUE(ksr::resolve(dir.string(), &fl, &err));
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<KsrSource>(
      &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
  src_u->h = src_u->w = 64;
  src_u->px.assign(3 * 64 * 64, 90);
  std::size_t booked = 0;
  src_u->before = [&] {
    booked = mgr->planned_weight_bytes(fl.transformer);
    const fs::path c = dir / "transformer" / "config.json";
    std::error_code e;
    fs::remove(c, e);                      // the link alone
    std::ofstream(c) << "gone";
  };
  src_u->allocate_oports(1);
  auto* src = pl->insert_stage(std::move(src_u));
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir",
                                   FlexData::make_string(dir.string()));
  cfg.as_object().insert_or_assign("defer_load", FlexData::make_bool(true));
  auto* st = static_cast<KandinskyImageSrStage*>(pl->insert_stage(
      std::make_unique<KandinskyImageSrStage>(
          &sess, "ksr", std::vector<InEdge>{{src, 0}}, cfg)));
  {
    PipelineRuntime rt(pl.get(), &sess);
    if (rt.launch()) {
      rt.wait_idle();
      rt.stop();
    }
  }
  std::printf("[kandinsky_image_sr] a deferred load that fails: %zu MB "
              "booked before it, %zu + %zu MB after\n", booked >> 20,
              mgr->planned_weight_bytes(fl.transformer) >> 20,
              mgr->planned_weight_bytes(fl.vae) >> 20);
  EXPECT_TRUE(booked > 0 && st->loads() == 0);
  EXPECT_TRUE(mgr->planned_weight_bytes(fl.transformer) == 0 &&
              mgr->planned_weight_bytes(fl.vae) == 0 &&
              mgr->declared_scratch("kandinsky-image-sr:ksr") == 0);
  fs::remove_all(dir, ec);
}
