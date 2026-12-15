// MOSS-SoundEffect v2: the sampling protocol (no weights), catalogue and
// detection, and -- when VPIPE_MOSS_SFX_TEST_MODEL_PATH names the
// repository -- a VAE decode, a DiT forward and a text-encoder prefill.
//
// A forward shorter than 1024 rows does not prove the accurate int8
// tier. The weight test runs that tier at the real 1500-frame clip when
// the GPU has matrix cores. fast is checked at 64 rows, which is above
// the matmul2d floor and below the accurate int8 floor.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "generative-models/model-loader.h"
#include "generative-models/moss-sfx/metal-moss-sfx-dit.h"
#include "generative-models/moss-sfx/metal-moss-sfx-vae.h"
#include "generative-models/moss-sfx/moss-sfx-protocol.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"
#include "stages/generate-audio-stage.h"
#include "stages/model-catalog.h"
#include "stages/model-detect.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using metal_compute::MetalCompute;

namespace {

std::string
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr ? std::string(v) : std::string();
}

bool
near_(double a, double b, double tol = 1e-5)
{
  return std::fabs(a - b) <= tol;
}

bool
finite_vec_(const std::vector<float>& v)
{
  if (v.empty()) { return false; }
  for (float x : v) {
    if (!std::isfinite(x)) { return false; }
  }
  return true;
}

float
bf16_f32_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

TEST(moss_sfx, protocol)
{
  namespace ms = moss_sfx;
  EXPECT_TRUE(ms::kDefaultHop == 960);
  EXPECT_TRUE(ms::latent_frames(960) == 1500);
  EXPECT_TRUE(ms::pcm_samples(10.0) == 480000);
  EXPECT_TRUE(near_(ms::clamp_seconds(0.0), 10.0));
  EXPECT_TRUE(near_(ms::clamp_seconds(100.0), 30.0));
  EXPECT_TRUE(near_(ms::round_tenth(1.25), 1.2));
  EXPECT_TRUE(near_(ms::round_tenth(1.35), 1.4));
  EXPECT_TRUE(ms::format_prompt("  a   dog\n", 10.0) ==
              "a dog duration: 10.0s");
  EXPECT_TRUE(ms::format_prompt("", 10.0, false).empty());

  const ms::Schedule s = ms::make_schedule(4, 5.0f);
  EXPECT_TRUE(s.sigmas.size() == 4);
  EXPECT_TRUE(s.timesteps.size() == 4);
  EXPECT_TRUE(near_(s.sigmas[0], 1.0));
  EXPECT_TRUE(near_(s.sigmas[1], 0.9375));
  EXPECT_TRUE(near_(s.sigmas[2], 5.0 / 6.0));
  EXPECT_TRUE(near_(s.sigmas[3], 0.625));
  EXPECT_TRUE(near_(s.timesteps[0], 1000.0));
  EXPECT_TRUE(near_(s.timesteps[3], 625.0));

  std::vector<float> x = {1.0f, 2.0f};
  const std::vector<float> pred = {0.5f, -1.0f};
  ms::euler_step(&x, pred, 0.5f, 0.25f);
  EXPECT_TRUE(near_(x[0], 1.0f + 0.5f * (0.25f - 0.5f)));
  EXPECT_TRUE(near_(x[1], 2.0f + -1.0f * (0.25f - 0.5f)));
  std::vector<float> y;
  ms::apply_cfg({2.0f}, {1.0f}, 4.0f, &y);
  EXPECT_TRUE(y.size() == 1 && near_(y[0], 5.0));
  EXPECT_TRUE(MetalMossSfxVae::plan_scratch_bytes(1500) > 0);
  MetalMossSfxDit::Config dc;
  EXPECT_TRUE(MetalMossSfxDit::plan_scratch_bytes(dc, -1) > 0);
}

TEST(moss_sfx, wiring)
{
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / "vpipe-moss-sfx-wiring";
  fs::remove_all(dir);
  fs::create_directories(dir / "transformer");
  {
    std::ofstream mi(dir / "model_index.json");
    mi << "{\"_class_name\":\"MossSoundEffectPipeline\"}\n";
    std::ofstream tc(dir / "transformer" / "config.json");
    tc << "{\"_class_name\":\"WanAudioModel\"}\n";
  }
  Session sess;
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign(
      "hf_dir", FlexData::make_string(dir.string()));
  GenerateAudioStage stage(&sess, "ga", {}, cfg);
  EXPECT_TRUE(stage.family() == GenerateAudioStage::Family::kMossSfx);

  const DetectedModel d = detect_model_dir(dir.string());
  EXPECT_TRUE(d.model_type == "moss-soundeffect");
  EXPECT_TRUE(d.detected_by == "model-index");
  bool text_in = false, audio_out = false;
  for (const std::string& s : d.inputs) {
    if (s == "text") { text_in = true; }
  }
  for (const std::string& s : d.outputs) {
    if (s == "audio") { audio_out = true; }
  }
  EXPECT_TRUE(text_in);
  EXPECT_TRUE(audio_out);

  const ModelCatalogEntry* e =
      catalog_by_path("OpenMOSS-Team/MOSS-SoundEffect-v2.0");
  EXPECT_TRUE(e != nullptr);
  if (e != nullptr) {
    EXPECT_TRUE(e->model_type == "moss-soundeffect");
    EXPECT_TRUE(e->family == "MOSS");
    EXPECT_TRUE(e->files.empty());
  }
  fs::remove_all(dir);
}

TEST(moss_sfx, weights)
{
  const std::string mp = env_("VPIPE_MOSS_SFX_TEST_MODEL_PATH");
  if (mp.empty()) { return; }
  namespace fs = std::filesystem;
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) {
    std::printf("[moss-sfx] no metal device\n");
    return;
  }
  const bool cores = mc->supports_matrix_cores();
  std::printf("[moss-sfx] matrix cores: %s\n", cores ? "yes" : "no");
  // The process-wide meter. 0 when this binary has no perf-flops.
  auto gpu_now = []() -> std::uint64_t {
    if (!perf_flops::available()) { return 0; }
    return perf_flops::totals(perf_flops::kGpu).flops;
  };

  {
    std::string err;
    // the checkpoint FILE, as the VAE family opens it
    const std::string vd =
        (fs::path(mp) / "vae" / "vae_128d_48k.pth").string();
    auto vae = MetalMossSfxVae::load(WeightSet::open(vd, nullptr), mc,
                                     &err);
    if (!vae) { std::printf("[moss-sfx] vae: %s\n", err.c_str()); }
    ASSERT_TRUE(vae != nullptr);
    if (!vae) { return; }
    EXPECT_TRUE(vae->hop() == moss_sfx::kDefaultHop);
    std::printf("[moss-sfx] VAE hop %d, mma %s, %.2f GB held\n",
                vae->hop(), vae->uses_mma() ? "yes" : "no",
                (double)vae->resident_bytes() / 1e9);
    EXPECT_TRUE(vae->uses_mma() ==
                (cores && std::getenv("VPIPE_MOSS_SFX_NO_MMA2") == nullptr));
    std::vector<float> z((std::size_t)128 * 8, 0.01f);
    std::vector<float> pcm;
    ASSERT_TRUE(vae->decode(z.data(), 8, 0, &pcm, {}, &err));
    EXPECT_TRUE((int)pcm.size() == 8 * vae->hop());
    EXPECT_TRUE(finite_vec_(pcm));
    if (vae->uses_mma()) { EXPECT_TRUE(vae->mma_gemms() > 0); }
    std::printf("[moss-sfx] VAE decode 8 frames -> %zu samples, %lld "
                "matmul2d GEMMs\n", pcm.size(), vae->mma_gemms());
    ASSERT_TRUE(vae->decode(z.data(), 8, 100, &pcm, {}, &err));
    EXPECT_TRUE(pcm.size() == 100);
    if (cores && env_("VPIPE_MOSS_SFX_SKIP_LONG").empty()) {
      const int F = moss_sfx::latent_frames(moss_sfx::kDefaultHop);
      std::vector<float> big((std::size_t)128 * F, 0.01f);
      ASSERT_TRUE(vae->decode(big.data(), F, 0, &pcm, {}, &err));
      const auto f0 = vae->gpu_flops().flushed();
      const auto g0 = gpu_now();
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(vae->decode(big.data(), F, 0, &pcm, {}, &err));
      const double sec = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
      const double tf =
          (double)(vae->gpu_flops().flushed() - f0) * 1e-12;
      const double mg = (double)(gpu_now() - g0) * 1e-12;
      EXPECT_TRUE((int)pcm.size() == F * vae->hop());
      std::printf("[moss-sfx] VAE %d frames -> %zu samples, counted "
                  "%.3f TFLOP in %.3f s, %.1f TFLOP/s; meter %.3f "
                  "TFLOP, %lld matmul2d\n",
                  F, pcm.size(), tf, sec, sec > 0.0 ? tf / sec : 0.0,
                  mg, vae->mma_gemms());
    }
  }

  auto load_dit = [&](int tier, std::string* err) {
    MetalMossSfxDit::Config c;
    if (!MetalMossSfxDit::config_from_dir(mp, &c, err)) { return
        std::unique_ptr<MetalMossSfxDit>(); }
    c.i8_tier = tier;
    c.autotune = false;
    const std::string td = (fs::path(mp) / "transformer").string();
    return MetalMossSfxDit::load(WeightSet::open(td, nullptr), mc, c, err);
  };
  auto noise = [](int n, std::vector<float>* v) {
    v->resize((std::size_t)n);
    std::uint32_t s = 1;
    for (int i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      (*v)[(std::size_t)i] = ((s >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
  };
  const int tier0 = cores ? 0 : -1;
  std::string err;
  auto dit = load_dit(tier0, &err);
  if (!dit) { std::printf("[moss-sfx] dit: %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  if (!dit) { return; }
  std::printf("[moss-sfx] DiT tier %s, mma %s, nax %s, %.2f GB\n",
              MetalMossSfxDit::i8_tier_name(dit->i8_tier()),
              dit->uses_mma() ? "yes" : "no",
              dit->uses_attn_nax() ? "yes" : "no",
              (double)dit->resident_bytes() / 1e9);
  EXPECT_TRUE(dit->uses_mma() ==
              (cores && std::getenv("VPIPE_MOSS_SFX_NO_MMA2") == nullptr));
  EXPECT_TRUE(dit->i8_tier() == tier0);

  std::vector<float> ctx((std::size_t)moss_sfx::kTextLen * moss_sfx::kTextDim,
                         0.0f);
  ctx[0] = 0.1f;
  auto run_forward = [&](int T) {
    std::vector<float> x, y;
    noise(moss_sfx::kLatentDim * T, &x);
    const auto f0 = dit->gpu_flops().flushed();
    const auto g0 = gpu_now();
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = dit->forward(x, 500.0f, ctx, &y, &err);
    const double sec = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    const double tf =
        (double)(dit->gpu_flops().flushed() - f0) * 1e-12;
    const double mg = (double)(gpu_now() - g0) * 1e-12;
    if (!ok) {
      std::printf("[moss-sfx] forward T=%d: %s\n", T, err.c_str());
    }
    EXPECT_TRUE(ok);
    EXPECT_TRUE((int)y.size() == moss_sfx::kLatentDim * T);
    EXPECT_TRUE(finite_vec_(y));
    std::printf("[moss-sfx] forward T=%d i8_gemms %lld (tier %s) "
                "counted %.3f TFLOP in %.3f s, %.1f TFLOP/s; meter "
                "%.3f TFLOP\n",
                T, dit->i8_gemms(),
                MetalMossSfxDit::i8_tier_name(dit->i8_tier()), tf, sec,
                sec > 0.0 ? tf / sec : 0.0, mg);
    return ok;
  };
  // 64 rows: matmul2d engages, accurate int8 does not.
  if (const long long m0 = dit->mma_gemms(); run_forward(64)) {
    // matmul2d where the GPU has it (64 rows clears its floor), none else
    EXPECT_TRUE(dit->uses_mma() ? dit->mma_gemms() > m0
                                : dit->mma_gemms() == m0);
    if (dit->i8_tier() == 0) { EXPECT_TRUE(dit->i8_gemms() == 0); }
  }
  std::vector<float> a, b;
  ASSERT_TRUE(dit->sample(ctx, ctx, 64, 1, 1, 1.0f, moss_sfx::kDefaultShift,
                          &a, {}, &err));
  ASSERT_TRUE(dit->sample(ctx, ctx, 64, 1, 1, 1.0f, moss_sfx::kDefaultShift,
                          &b, {}, &err));
  EXPECT_TRUE(a.size() == b.size() && a == b);
  std::printf("[moss-sfx] two samples at T=64 agree (%zu values)\n",
              a.size());

  if (cores && env_("VPIPE_MOSS_SFX_SKIP_LONG").empty()) {
    // The first pass warms the large dispatch. The later ones are the
    // rate. Accurate int8 is proven only at 1500 rows.
    for (int pass = 0; pass < 3; ++pass) {
      if (!run_forward(1500)) { break; }
      if (pass == 0 && dit->i8_tier() == 0) {
        EXPECT_TRUE(dit->i8_gemms() > 0);
      }
    }
  } else if (!cores) {
    std::printf("[moss-sfx] accurate int8 not proven: this GPU has no "
                "matrix cores\n");
  }
  dit.reset();

  if (cores) {
    auto fast = load_dit(1, &err);
    if (!fast) { std::printf("[moss-sfx] fast: %s\n", err.c_str()); }
    ASSERT_TRUE(fast != nullptr);
    if (fast) {
      dit = std::move(fast);
      if (run_forward(64)) { EXPECT_TRUE(dit->i8_gemms() > 0); }
      if (env_("VPIPE_MOSS_SFX_SKIP_LONG").empty()) {
        (void)run_forward(1500);
        (void)run_forward(1500);
      }
      dit.reset();
      auto tok = load_dit(2, &err);
      if (!tok) { std::printf("[moss-sfx] token: %s\n", err.c_str()); }
      ASSERT_TRUE(tok != nullptr);
      if (tok) {
        dit = std::move(tok);
        EXPECT_TRUE(dit->i8_tier() == 2);
        if (run_forward(64)) { EXPECT_TRUE(dit->i8_gemms() > 0); }
        if (env_("VPIPE_MOSS_SFX_SKIP_LONG").empty()) {
          (void)run_forward(1500);
          (void)run_forward(1500);
        }
      }
    }
  }

  {
    const std::string ed = (fs::path(mp) / "text_encoder").string();
    ModelLoader loader(&sess);
    const auto mcfg = loader.load_config(ed);
    ASSERT_TRUE(mcfg.has_value());
    if (!mcfg) { return; }
    MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
    EXPECT_TRUE(c.hidden == moss_sfx::kTextDim);
    c.use_bf16 = true;
    c.backbone_only = false;
    c.zero_centered_norm = false;
    c.attn_output_gate = false;
    c.weight_prefix = "model.";
    c.model_seg = "";
    c.max_seq = 1024;
    c.autotune = false;
    auto lm = MetalQwenModel::load(WeightSet::open(ed, nullptr), mc, c);
    ASSERT_TRUE(lm != nullptr);
    if (!lm) { return; }
    if (cores) {
      lm->set_i8_tier(0);
      lm->set_i8_gemm(true);
    }
    auto tok = Tokenizer::from_huggingface_json(
        (fs::path(mp) / "tokenizer" / "tokenizer.json").string(), &sess);
    ASSERT_TRUE(tok != nullptr);
    if (!tok) { return; }
    const std::string text = moss_sfx::format_prompt("a door slam", 1.0);
    auto ids = tok->encode(text);
    EXPECT_TRUE(!ids.empty());
    EXPECT_TRUE((int)ids.size() <= moss_sfx::kTextLen);
    auto* cm = lm->context_manager();
    ASSERT_TRUE(cm != nullptr);
    const auto root = cm->acquire_root();
    const auto child = cm->branch(root);
    auto emb = lm->embed_text_buf(ids);
    if (emb.empty()) {
      std::printf("[moss-sfx] text embedding is empty\n");
    }
    ASSERT_TRUE(!emb.empty());
    if (emb.empty()) { return; }
    auto hid = lm->forward_embeddings_hidden_all(child, emb, (int)ids.size());
    cm->release(child);
    cm->release(root);
    if (hid.empty()) {
      std::printf("[moss-sfx] text hidden is empty\n");
    }
    ASSERT_TRUE(!hid.empty());
    if (hid.empty()) { return; }
    const auto* s = static_cast<const std::uint16_t*>(hid.contents());
    float sum = 0.0f;
    const int n = (int)ids.size() * c.hidden;
    for (int i = 0; i < n; ++i) { sum += std::fabs(bf16_f32_(s[i])); }
    EXPECT_TRUE(sum > 0.0f);
    std::printf("[moss-sfx] text encoder %d tokens, hidden abs %.3f, "
                "i8_gemms %llu (expect 0 under 1024 rows)\n",
                (int)ids.size(), sum, (unsigned long long)lm->i8_gemm_count());
    EXPECT_TRUE(lm->i8_gemm_count() == 0);

    // What generate-audio books for the encode (MetalQwenModel::run_bytes
    // at the 512-token cap, a root and a branch, this Config) against
    // the device's growth over a prompt and its negative at that cap.
    std::vector<std::int32_t> full;
    while ((int)full.size() < moss_sfx::kTextLen) {
      full.insert(full.end(), ids.begin(), ids.end());
    }
    full.resize((std::size_t)moss_sfx::kTextLen);
    const std::size_t booked = MetalQwenModel::run_bytes(
        c, moss_sfx::kTextLen, 2, true, true, cores, moss_sfx::kTextLen,
        true, cores, 0);
    std::size_t grown = 0;
    {
      const std::size_t base = mc->memory_budget().allocated;
      std::atomic<std::size_t> top{base};
      std::atomic<bool> done{false};
      std::thread watch([&] {
        while (!done.load()) {
          const std::size_t a = mc->memory_budget().allocated;
          if (a > top.load()) { top.store(a); }
          std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
      });
      for (int pass = 0; pass < 2; ++pass) {
        const auto r2 = cm->acquire_root();
        const auto c2 = cm->branch(r2);
        auto e2 = lm->embed_text_buf(full);
        auto h2 = lm->forward_embeddings_hidden_all(c2, e2,
                                                    (int)full.size());
        EXPECT_TRUE(!h2.empty());
        cm->release(c2);
        cm->release(r2);
      }
      done.store(true);
      watch.join();
      grown = top.load() - base;
    }
    std::printf("[moss-sfx] text encoder at %d tokens: grew %.1f MB, "
                "booked %.1f MB\n", moss_sfx::kTextLen, grown / 1e6,
                booked / 1e6);
    EXPECT_TRUE(grown <= booked);
  }
}
