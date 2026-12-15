// RRDB ESRGAN (generative-models/esrgan/, the esrgan-upscale stage)
// against an fp32 restatement of the nearest-neighbour network.
//
// Goldens come from tools/dump_esrgan_golden.py: fp32 on the CPU is the
// truth, and the port runs f16. The picture is the network's unclamped
// output; the stage clamps only when it emits.
//
//   VPIPE_ESRGAN_TEST_MODEL_PATH  the checkpoint directory or its
//       safetensors (Kim2091/UltraSharp).
//   VPIPE_ESRGAN_GOLDEN           the dumper's --out directory
//       (input.f32, output.f32, meta.json).
//
// catalog_names_ultrasharp, the_stage_checks_its_config and
// plans_its_scratch need neither.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "generative-models/esrgan/metal-esrgan.h"
#include "generative-models/weight-set.h"
#include "stages/esrgan-upscale-stage.h"
#include "stages/model-catalog.h"
#include "stages/model-detect.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vpipe;
using metal_compute::MetalCompute;
using genai::EsrganAccel;
using genai::EsrganArch;
using genai::MetalEsrgan;

namespace fs = std::filesystem;

namespace {

const char*
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

bool
read_f32_(const fs::path& p, std::size_t n, std::vector<float>* out)
{
  std::ifstream f(p, std::ios::binary);
  if (!f) { return false; }
  out->resize(n);
  f.read(reinterpret_cast<char*>(out->data()),
         (std::streamsize)(n * sizeof(float)));
  return (std::size_t)f.gcount() == n * sizeof(float);
}

FlexData
read_json_(const fs::path& p)
{
  std::ifstream f(p);
  if (!f) { return FlexData{}; }
  return FlexData::from_json(f);
}

double
num_(const FlexData& o, const char* k, double dflt)
{
  FlexData c = o;
  if (!c.is_object() || !c.as_object().contains(k)) { return dflt; }
  return c.as_object().at(k).as_real(dflt);
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& b)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

bool
finite_(const std::vector<float>& a)
{
  for (float v : a) {
    if (!std::isfinite(v)) { return false; }
  }
  return true;
}

std::unique_ptr<MetalEsrgan>
open_net_(MetalCompute* mc, const std::string& path, const EsrganAccel& accel,
          std::string* err)
{
  const std::string file = MetalEsrgan::resolve_file(path);
  if (file.empty()) {
    if (err != nullptr) { *err = "not an RRDB checkpoint"; }
    return nullptr;
  }
  auto ws = genai::WeightSet::open(file, nullptr);
  if (!ws) {
    if (err != nullptr) { *err = "cannot open " + file; }
    return nullptr;
  }
  auto net = MetalEsrgan::load(ws, mc, accel, err);
  ws.reset();
  return net;
}

EsrganAccel
f16_accel_()
{
  EsrganAccel a;
  a.i8_tier = -1;
  a.hw_conv = true;
  a.autotune = false;
  return a;
}

}  // namespace

TEST(esrgan, catalog_names_ultrasharp)
{
  const ModelCatalogEntry* e = catalog_by_path("Kim2091/UltraSharp");
  ASSERT_TRUE(e != nullptr);
  EXPECT_TRUE(e->model_type == "esrgan");
  EXPECT_TRUE(e->family == "ESRGAN");
  EXPECT_TRUE(e->files.size() == 1);
  EXPECT_TRUE(e->files.size() == 1 &&
              e->files[0] == "4x-UltraSharp.safetensors");
  std::vector<std::string> in, out;
  catalog_default_io("esrgan", in, out);
  EXPECT_TRUE(in == std::vector<std::string>{"image"});
  EXPECT_TRUE(out == std::vector<std::string>{"image"});
}

TEST(esrgan, the_stage_checks_its_config)
{
  Session sess;
  auto make = [&](std::initializer_list<std::pair<const char*, FlexData>> kv) {
    FlexData c = FlexData::make_object();
    c.as_object().insert_or_assign("hf_dir",
                                   FlexData::make_string("/no/such/model"));
    for (const auto& [k, v] : kv) {
      c.as_object().insert_or_assign(k, v);
    }
    EsrganUpscaleStage st(&sess, "esr", std::vector<InEdge>{}, std::move(c));
    return st.config_error();
  };
  EXPECT_TRUE(make({}).empty());
  EXPECT_TRUE(!make({{"hf_dir", FlexData::make_string("")}}).empty());
  EXPECT_TRUE(!make({{"tile", FlexData::make_int(4)}}).empty());
  EXPECT_TRUE(!make({{"tile", FlexData::make_int(2048)}}).empty());
  EXPECT_TRUE(!make({{"overlap", FlexData::make_int(-1)}}).empty());
  EXPECT_TRUE(!make({{"overlap", FlexData::make_int(80)}}).empty());
  EXPECT_TRUE(!make({{"output_dtype", FlexData::make_string("f16")}})
                   .empty());
  EXPECT_TRUE(!make({{"i8_gemm", FlexData::make_bool(true)},
                     {"i8_gemm_tier", FlexData::make_string("wide")}})
                   .empty());
  EXPECT_TRUE(make({{"i8_gemm", FlexData::make_bool(true)},
                    {"i8_gemm_tier", FlexData::make_string("token_plain")},
                    {"sage_attn", FlexData::make_bool(true)},
                    {"sage_pv8", FlexData::make_bool(true)},
                    {"autotune", FlexData::make_bool(false)}})
                  .empty());
}

TEST(esrgan, plans_its_scratch)
{
  EsrganArch a;
  a.in_ch = 3;
  a.out_ch = 3;
  a.nf = 64;
  a.gc = 32;
  a.blocks = 23;
  a.scale = 4;
  const int h = 32, w = 32;
  const std::size_t off = MetalEsrgan::plan_scratch_bytes(a, h, w, -1);
  const std::size_t acc = MetalEsrgan::plan_scratch_bytes(a, h, w, 0);
  const std::size_t fast = MetalEsrgan::plan_scratch_bytes(a, h, w, 1);
  const std::size_t K = 9u * (64u + 4u * 32u);
  const std::size_t col = (std::size_t)h * (std::size_t)w * K * 2u;
  EXPECT_TRUE(off > 0);
  EXPECT_TRUE(acc > off);
  EXPECT_TRUE(acc - off >= col);
  // The accurate tier's context bound is the 512 MB budget. Fast has a
  // smaller bound, and still the im2col.
  EXPECT_TRUE(acc - off >= (std::size_t)512 << 20);
  EXPECT_TRUE(fast > off);
  EXPECT_TRUE(fast - off >= col);
  // token_plain also int8-convolves the HR conv (K = 9*nf, % 64).
  // That im2col is the upscaled picture, not the input.
  const std::size_t plain = MetalEsrgan::plan_scratch_bytes(a, h, w, 3);
  const std::size_t hr_px =
      (std::size_t)h * (std::size_t)w * (std::size_t)a.scale * a.scale;
  const std::size_t hr_col = hr_px * 9u * 64u * 2u;
  EXPECT_TRUE(plain - off >= hr_col);
  EXPECT_TRUE(hr_col > col);
  // The int8 hardware conv's activation is the upscaled picture, int8.
  EXPECT_TRUE(acc - off >= ((std::size_t)512 << 20) + hr_px * 64u);
  EXPECT_TRUE(MetalEsrgan::weight_bytes(a, true) >=
              MetalEsrgan::weight_bytes(a, false));
  EXPECT_TRUE(MetalEsrgan::weight_bytes(a, false) > 0);
}

TEST(esrgan, matches_the_fp32_restatement)
{
  const char* model = env_("VPIPE_ESRGAN_TEST_MODEL_PATH");
  const char* golden = env_("VPIPE_ESRGAN_GOLDEN");
  if (model == nullptr || golden == nullptr) { return; }
  const FlexData meta = read_json_(fs::path(golden) / "meta.json");
  const int side = (int)num_(meta, "side", 32);
  const int scale = (int)num_(meta, "scale", 4);
  const std::size_t n_in = 3ull * (std::size_t)side * (std::size_t)side;
  const int oh = side * scale, ow = side * scale;
  const std::size_t n_out = 3ull * (std::size_t)oh * (std::size_t)ow;
  std::vector<float> in, ref;
  ASSERT_TRUE(read_f32_(fs::path(golden) / "input.f32", n_in, &in));
  ASSERT_TRUE(read_f32_(fs::path(golden) / "output.f32", n_out, &ref));

  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto net = open_net_(mc, model, f16_accel_(), &err);
  ASSERT_TRUE(net != nullptr);
  ASSERT_TRUE(net->prepare(side, side, &err));
  const EsrganArch& arch = net->arch();
  EXPECT_TRUE(arch.blocks == 23);
  EXPECT_TRUE(arch.scale == scale);
  EXPECT_TRUE(arch.nf == 64 && arch.gc == 32);
  EXPECT_TRUE(arch.old_keys);
  EXPECT_TRUE(!arch.pixel_shuffle);
  EXPECT_TRUE(net->effective_i8_tier() < 1);
  EXPECT_TRUE(net->resident_bytes() ==
              MetalEsrgan::weight_bytes(arch, net->uses_hw_conv()));
  EXPECT_TRUE(net->scratch_bytes() ==
              MetalEsrgan::plan_scratch_bytes(arch, side, side,
                                             net->effective_i8_tier()));

  std::vector<float> out(n_out), again(n_out);
  ASSERT_TRUE(net->forward(in.data(), side, side, out.data(), &err));
  ASSERT_TRUE(net->forward(in.data(), side, side, again.data(), &err));
  EXPECT_TRUE(std::memcmp(out.data(), again.data(), n_out * 4) == 0);
  EXPECT_TRUE(finite_(out));
  double abs = 0.0;
  for (float v : out) { abs += std::fabs((double)v); }
  EXPECT_TRUE(abs > 1.0);
  const double rel = rel_l2_(out, ref);
  std::printf("[esrgan] %dx%d x%d f16 vs fp32 rel-L2 %.6f "
              "(hw %d, %.2f MB resident, %.2f MB scratch)\n",
              side, side, scale, rel, (int)net->uses_hw_conv(),
              net->resident_bytes() / 1048576.0,
              net->scratch_bytes() / 1048576.0);
  // Measured 0.000734 on an M4 Pro (gather, f16). A wrong residual
  // scale lands near 1.
  EXPECT_TRUE(rel < 0.002);

  EsrganAccel sage = f16_accel_();
  sage.sage_attn = true;
  sage.sage_pv8 = true;
  auto sage_net = open_net_(mc, model, sage, &err);
  ASSERT_TRUE(sage_net != nullptr);
  EXPECT_TRUE(sage_net->sage_asked());
  EXPECT_TRUE(!sage_net->sage_applies());
  std::vector<float> sage_out(n_out);
  ASSERT_TRUE(sage_net->prepare(side, side, &err));
  ASSERT_TRUE(sage_net->forward(in.data(), side, side, sage_out.data(),
                                &err));
  EXPECT_TRUE(std::memcmp(out.data(), sage_out.data(), n_out * 4) == 0);

  const std::string file = MetalEsrgan::resolve_file(model);
  const DetectedModel bare = detect_model_dir(file);
  EXPECT_TRUE(bare.model_type == "esrgan");
  EXPECT_TRUE(bare.detected_by == "esrgan-tensors");
  EXPECT_TRUE(bare.inputs == std::vector<std::string>{"image"} &&
              bare.outputs == std::vector<std::string>{"image"});

  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(model));
  cfg.as_object().insert_or_assign("autotune", FlexData::make_bool(false));
  EsrganUpscaleStage st(&sess, "esr", std::vector<InEdge>{}, std::move(cfg));
  EXPECT_TRUE(st.config_error().empty());
  const StageMemory mem = st.declare_memory();
  ASSERT_TRUE(mem.holdings.size() == 1);
  const bool hw = MetalEsrgan::hw_conv_wanted(mc);
  EXPECT_TRUE(mem.holdings[0].preload ==
              MetalEsrgan::weight_bytes(arch, hw));
  const std::size_t gpu =
      MetalEsrgan::plan_scratch_bytes(arch, 128, 128, -1);
  std::printf("[esrgan] booked %.2f MB weights, %.2f MB scratch "
              "(one 128px window is %.2f MB of that)\n",
              mem.holdings[0].preload / 1048576.0,
              mem.scratch / 1048576.0, gpu / 1048576.0);
  // One window and a 1024^2 picture's canvas (f32 out: "auto" plans
  // for a float input), not the int8 context's 512 MB.
  EXPECT_TRUE(mem.scratch ==
              gpu + EsrganUpscaleStage::host_bytes(1024, 1024, arch.scale,
                                                   128, true));
  EXPECT_TRUE(st.declare_resources().size() >= 2);
}

TEST(esrgan, matrix_core_paths)
{
  const char* model = env_("VPIPE_ESRGAN_TEST_MODEL_PATH");
  const char* golden = env_("VPIPE_ESRGAN_GOLDEN");
  if (model == nullptr || golden == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  const FlexData meta = read_json_(fs::path(golden) / "meta.json");
  const int side = (int)num_(meta, "side", 32);
  const int scale = (int)num_(meta, "scale", 4);
  const std::size_t n_in = 3ull * (std::size_t)side * (std::size_t)side;
  const int oh = side * scale;
  const std::size_t n_out = 3ull * (std::size_t)oh * (std::size_t)oh;
  std::vector<float> in, ref, out(n_out);
  ASSERT_TRUE(read_f32_(fs::path(golden) / "input.f32", n_in, &in));
  ASSERT_TRUE(read_f32_(fs::path(golden) / "output.f32", n_out, &ref));

  const char* tiers[] = {"accurate", "fast", "token", "token_plain"};
  const int tier_i[] = {0, 1, 2, 3};
  for (int i = 0; i < 4; ++i) {
    EsrganAccel accel;
    accel.i8_tier = tier_i[i];
    accel.hw_conv = true;
    accel.autotune = false;
    accel.sage_attn = true;
    accel.sage_pv8 = true;
    std::string err;
    auto net = open_net_(mc, model, accel, &err);
    ASSERT_TRUE(net != nullptr);
    ASSERT_TRUE(net->prepare(side, side, &err));
    EXPECT_TRUE(net->uses_hw_conv());
    EXPECT_TRUE(!net->sage_applies());
    // Held == the claim at this tier: where a tier holds the int8 layout
    // beside the f16 weights, the f16 figure alone falls short of it.
    {
      const std::size_t booked = MetalEsrgan::weight_bytes(
          net->arch(), true, net->effective_i8_tier());
      const std::size_t f16 = MetalEsrgan::weight_bytes(net->arch(), true);
      std::printf("[esrgan] %s: held %.2f MB, booked %.2f MB (f16 %.2f)\n",
                  tiers[i], net->resident_bytes() / 1048576.0,
                  booked / 1048576.0, f16 / 1048576.0);
      // UltraSharp: no K = 9 cin is a multiple of 256, so fast and token
      // hold nothing more (held == f16); token_plain holds every conv.
      EXPECT_TRUE(net->resident_bytes() == booked);
    }
    const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ran = net->forward(in.data(), side, side, out.data(), &err);
    if (!ran) {
      std::printf("[esrgan] %s: forward failed: %s\n", tiers[i],
                  err.c_str());
    }
    ASSERT_TRUE(ran);
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    const double rel = rel_l2_(out, ref);
    const double tflop = (double)net->flops_flushed() / 1.0e12;
    const double meter =
        (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops) /
        1.0e12;
    std::printf("[esrgan] %s: rel-L2 %.6f, nax %d i8 %d hw %d "
                "gather %d, %.3f TFLOP in %.3f s "
                "(%.1f TFLOP/s, meter %.1f)\n",
                tiers[i], rel, net->nax_i8(), net->i8_gemms(),
                net->hw_convs(), net->gather_convs(), tflop, wall,
                wall > 0.0 ? tflop / wall : 0.0,
                wall > 0.0 ? meter / wall : 0.0);
    EXPECT_TRUE(finite_(out));
    // Measured 0.029015 on an M5 Ultra (int8 hardware conv).
    EXPECT_TRUE(rel < 0.08);
    EXPECT_TRUE(tflop > 0.0);
    int ups = 0;
    for (int s = net->arch().scale; s > 1; s >>= 1) { ++ups; }
    const int nax_n = net->arch().blocks * 15 + 2;
    EXPECT_TRUE(net->nax_i8() == nax_n);
    EXPECT_TRUE(net->i8_gemms() == 0);
    EXPECT_TRUE(net->hw_convs() == 0);
    EXPECT_TRUE(net->gather_convs() == 2 + ups);
    if (i == 0) {
      EXPECT_TRUE(net->scratch_bytes() ==
                  MetalEsrgan::plan_scratch_bytes(
                      net->arch(), side, side, net->effective_i8_tier()));
    }
  }

  // One 128 px window, so a rate has a geometry. Not a threshold.
  EsrganAccel accel = f16_accel_();
  accel.hw_conv = true;
  std::string err;
  auto net = open_net_(mc, model, accel, &err);
  ASSERT_TRUE(net != nullptr);
  ASSERT_TRUE(net->prepare(128, 128, &err));
  std::vector<float> big(3ull * 128 * 128, 0.5f);
  std::vector<float> big_out(3ull * 512 * 512);
  const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_TRUE(net->forward(big.data(), 128, 128, big_out.data(), &err));
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  const double tflop = (double)net->flops_flushed() / 1.0e12;
  const double meter =
      (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops) /
      1.0e12;
  std::printf("[esrgan] 128x128 x4 hw %d: %.3f TFLOP in %.3f s "
              "(%.1f TFLOP/s counted, meter %.1f), i8 %d hw %d gather %d\n",
              (int)net->uses_hw_conv(), tflop, wall,
              wall > 0.0 ? tflop / wall : 0.0,
              wall > 0.0 ? meter / wall : 0.0, net->i8_gemms(),
              net->hw_convs(), net->gather_convs());
  EXPECT_TRUE(net->uses_hw_conv());
  EXPECT_TRUE(net->hw_convs() > 0);
  EXPECT_TRUE(tflop > 0.0);
  EXPECT_TRUE(finite_(big_out));

  // The same window with the int8 tiers that actually fire. The 32px
  // rates above are launch-bound; this geometry is the one to quote.
  const int wide_tier[] = {0, 3};
  const char* wide_name[] = {"accurate", "token_plain"};
  for (int i = 0; i < 2; ++i) {
    EsrganAccel a128;
    a128.i8_tier = wide_tier[i];
    a128.hw_conv = true;
    a128.autotune = false;
    std::string e128;
    auto n128 = open_net_(mc, model, a128, &e128);
    ASSERT_TRUE(n128 != nullptr);
    ASSERT_TRUE(n128->prepare(128, 128, &e128));
    const auto g0 = perf_flops::totals(perf_flops::kGpu);
    const auto t1 = std::chrono::steady_clock::now();
    ASSERT_TRUE(
        n128->forward(big.data(), 128, 128, big_out.data(), &e128));
    const double w1 = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t1)
                          .count();
    const double tf = (double)n128->flops_flushed() / 1.0e12;
    const double mt =
        (double)(perf_flops::totals(perf_flops::kGpu).flops - g0.flops) /
        1.0e12;
    std::printf(
        "[esrgan] 128x128 x4 %s: %.3f TFLOP in %.3f s "
        "(%.1f TFLOP/s counted, meter %.1f), nax %d i8 %d hw %d "
        "gather %d\n",
        wide_name[i], tf, w1, w1 > 0.0 ? tf / w1 : 0.0,
        w1 > 0.0 ? mt / w1 : 0.0, n128->nax_i8(), n128->i8_gemms(),
        n128->hw_convs(), n128->gather_convs());
    EXPECT_TRUE(tf > 0.0);
    const int nax_n = n128->arch().blocks * 15 + 2;
    EXPECT_TRUE(n128->nax_i8() == nax_n);
    EXPECT_TRUE(n128->i8_gemms() == 0);
    EXPECT_TRUE(finite_(big_out));
  }
}
