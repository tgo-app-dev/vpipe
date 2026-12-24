// lm-run-memory.cc -- what a language model RUNS in beside its weights
// (genai::lm_run_bytes, the figure the LM stages book), against the device.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-bag.h"
#include "common/session.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/lm-run-memory.h"
#include "generative-models/loaded-language-model.h"
#include "generative-models/model-loader.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/shared/stream-sizing.h"
#include "generative-models/shared/gguf-convert.h"
#include "pipeline/resource-claim-delivery.h"
#include "pipeline/resource-plan.h"
#include "stages/model-memory-host.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>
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

}  // namespace

// THE PLAN'S FIGURE FOR A LANGUAGE MODEL'S RUN, against what it allocates:
// each family here loaded through the manager into a 17-page pool (8704
// tokens), a prompt that fills one 8192-row prefill piece, then 8 decode
// steps -- the peak device allocation over all of it, sampled from a
// thread, beside lm_run_bytes for that pool and one context. The tuners
// are pinned (their probes are transient buffers of their own). The
// load's warm-up builds the persistent scratch -- the decode buffers,
// Gemma's materialized global scores (170 MB here) -- before the
// baseline, so the figure sits above the measurement by those. MEASURED
// on the M4 Pro: Qwen3.5-4B 1781 MB against 1895 booked, Qwen3.6-35B-A3B
// 1949 / 2072, Ministral-3 14B 2964 / 3250, Gemma-4 e4b 1837 / 2275; on
// a 16 GB base M5, the 35B's experts cached, 1997 / 2089.
// Env: VPIPE_QWEN35_TEST_MODEL_PATH (hybrid), VPIPE_QWEN35_MOE_TEST_MODEL_
// PATH (MoE), VPIPE_MINISTRAL3_TEST_MODEL_PATH (dense, head dim 128),
// VPIPE_GEMMA4_TEST_MODEL_PATH (one-pass prefill, sliding rings),
// VPIPE_QWEN4_EXP_TEST_MODEL_PATH (hyper-connections; its pieces as wide
// as the box allows, hc_piece_rows), VPIPE_QWEN4_TEST_MODEL_PATH (the
// same in bf16 as published: dense projections, unquantized experts),
// VPIPE_LFM3_TEST_MODEL_PATH (LFM3: conv state, 2048-row pieces),
// VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH (a GGUF file: 2048-row pieces).
TEST(lm_run_memory, a_prefill_allocates_what_the_plan_books)
{
  const char* envs[] = {"VPIPE_QWEN35_TEST_MODEL_PATH",
                        "VPIPE_QWEN35_MOE_TEST_MODEL_PATH",
                        "VPIPE_MINISTRAL3_TEST_MODEL_PATH",
                        "VPIPE_GEMMA4_TEST_MODEL_PATH",
                        "VPIPE_QWEN4_EXP_TEST_MODEL_PATH",
                        "VPIPE_QWEN4_TEST_MODEL_PATH",
                        "VPIPE_LFM3_TEST_MODEL_PATH",
                        "VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH"};
  ::setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  ::setenv("VPIPE_QWEN_PREFILL_AUTOTUNE", "0", 1);
  ::setenv("VPIPE_GEMMA_ATTN_AUTOTUNE", "0", 1);
  const int kPrompt = 8192, kSteps = 8;
  for (const char* e : envs) {
    const std::string dir = env_(e);
    if (dir.empty()) { continue; }
    Session sess;
    MetalCompute* mc = sess.metal_compute();
    auto* mgr = sess.generative_model_manager();
    ASSERT_TRUE(mc != nullptr && mgr != nullptr);
    if (mc == nullptr || mgr == nullptr) { return; }
    (void)mc->memory_budget_settled(15000);
    LoadSpec spec;
    spec.hf_dir = dir;
    spec.page_tokens = 512;
    spec.max_pages = 17;
    // VPIPE_LM_RUN_DRAFT=1: Muse Glimmer with its own DFlash drafter
    // attached (text-chat's mtp), booked with draft_head
    const bool draft =
        std::getenv("VPIPE_LM_RUN_DRAFT") != nullptr &&
        std::string(e) == "VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH";
    if (draft) {
      bag::set_text(spec.extra, load_spec::kMtpDir,
                    MetalMuseGlimmerModel::find_drafter(dir));
    }
    auto lm = mgr->load(spec);
    ASSERT_TRUE(lm && lm->valid());
    if (!lm || !lm->valid()) { continue; }
    LmRunShape shape;
    shape.page_tokens = spec.page_tokens;
    shape.max_pages = spec.max_pages;
    shape.kv_tokens = (std::int64_t)spec.page_tokens * spec.max_pages;
    shape.draft_head = draft;
    if (draft) { ASSERT_TRUE(!lm->spec_drafter().empty()); }
    const std::size_t booked = lm_run_bytes(&sess, dir, shape);
    std::vector<std::int32_t> ids((std::size_t)kPrompt);
    for (int i = 0; i < kPrompt; ++i) {
      ids[(std::size_t)i] = 1000 + (std::int32_t)((i * 7919) % 20000);
    }
    const std::size_t alloc0 = mc->memory_budget().allocated;
    std::atomic<std::size_t> peak{alloc0};
    std::atomic<bool> done{false};
    std::thread sampler([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    auto ctx = lm->make_context();
    std::int32_t t = lm->prefill(ctx, ids);
    for (int i = 0; i < kSteps && t >= 0; ++i) {
      t = lm->next_token_greedy(ctx);
    }
    done.store(true);
    sampler.join();
    ASSERT_TRUE(t >= 0);
    if (std::getenv("VPIPE_LM_RUN_DEBUG") != nullptr) {
      std::printf("[lm-run] kv %.1f MB, alloc0 %.1f MB\n",
                  mgr->resident_kv_bytes() / 1048576.0, alloc0 / 1048576.0);
    }
    const std::size_t top =
        std::max(peak.load(), mc->memory_budget().allocated);
    const std::size_t grew = top > alloc0 ? top - alloc0 : 0;
    std::printf("[lm-run] %s: %d-token prefill + %d steps peaked %.1f MB "
                "past the load; lm_run_bytes books %.1f MB (%.3fx)\n",
                dir.c_str(), kPrompt, kSteps, grew / 1048576.0,
                booked / 1048576.0,
                grew > 0 ? (double)booked / (double)grew : 0.0);
    // The sampled peak can only under-read the true one; 2 MB covers
    // the per-step parameter blocks the figure leaves out.
    EXPECT_TRUE(grew > 0);
    EXPECT_TRUE(booked + ((std::size_t)2 << 20) >= grew);
    // With the int8 prefill on (VPIPE_I8_GEMM=1), the booking also holds
    // the split tuner's output and its planes' budget (576 MB at most),
    // which one prefill -- its shapes recorded, not yet tuned -- never
    // allocates. MEASURED, Qwen4 on the M5 Ultra: 2790 MB grown without
    // int8, 2852 with it, booked 3145 / 3798.
    const char* i8e = std::getenv("VPIPE_I8_GEMM");
    const double tuned =
        i8e != nullptr && std::atoi(i8e) != 0 ? (double)(576u << 20) : 0.0;
    EXPECT_TRUE((double)booked <= 1.3 * (double)grew + (32 << 20) + tuned);
  }
  ::unsetenv("VPIPE_QWEN_GQA_AUTOTUNE");
  ::unsetenv("VPIPE_QWEN_PREFILL_AUTOTUNE");
  ::unsetenv("VPIPE_GEMMA_ATTN_AUTOTUNE");
}

// A Mixture-of-Experts model sizes its routed-expert cache beside the plan
// -- every peer's weights and arenas -- and beside its own run, which the
// LM stage's plan books under lm_run_label: that claim must not be counted
// a second time as a peer's, and a peer's must be. Env:
// VPIPE_QWEN35_MOE_TEST_MODEL_PATH (its config and shard headers only;
// nothing loads), under a 24 GB box so the experts are cached.
TEST(lm_run_memory, the_expert_cache_leaves_its_own_run_out)
{
  const std::string dir = env_("VPIPE_QWEN35_MOE_TEST_MODEL_PATH");
  if (dir.empty()) { return; }
  Session sess;
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  if (mgr == nullptr) { return; }
  ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(dir);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  ASSERT_TRUE(c.is_moe());
  LmRunShape shape;
  shape.page_tokens = 512;
  shape.max_pages = 64;
  shape.kv_tokens = 512 * 64;
  c.page_tokens = shape.page_tokens;
  c.max_pages = (int)shape.max_pages;
  const std::size_t run = lm_run_bytes(&sess, dir, shape);
  ::setenv("VPIPE_RAM_LIMIT_MB", "24576", 1);
  const std::size_t alone =
      MetalQwenModel::lm_expert_cache_bytes(&sess, dir, c, run);
  mgr->declare_scratch(lm_run_label(dir), run, std::string());
  const std::size_t own =
      MetalQwenModel::lm_expert_cache_bytes(&sess, dir, c, run);
  const std::size_t peer = alone / 4;
  mgr->declare_scratch("peer", peer, std::string());
  const std::size_t beside =
      MetalQwenModel::lm_expert_cache_bytes(&sess, dir, c, run);
  ::unsetenv("VPIPE_RAM_LIMIT_MB");
  std::printf("[lm-run] runs in %zu MB; cache alone %zu MB, with its own "
              "run booked %zu MB, beside a peer's %zu MB arena %zu MB\n",
              run >> 20, alone >> 20, own >> 20, peer >> 20, beside >> 20);
  EXPECT_TRUE(alone > 0);
  EXPECT_TRUE(own == alone);
  EXPECT_TRUE(beside + peer == alone);
}

// The host's limit (load_spec::kMemoryLimitMb) reaches the PLAN its peers
// size against: the stage's claim books the checkpoint at what its cache,
// sized within the limit, leaves it holding -- the limit less the run,
// never under the floor -- the weights planner honours it as the runtime
// delivers the claim, and the cache sized beside that plan leaves out
// exactly its own share: beside a peer's weights on a box that binds
// before the limit, the session-free figure on that box less the peer.
// Env: VPIPE_QWEN35_MOE_TEST_MODEL_PATH (config and shard headers only).
TEST(lm_run_memory, a_hosts_limit_reaches_the_plan)
{
  const std::string dir = env_("VPIPE_QWEN35_MOE_TEST_MODEL_PATH");
  if (dir.empty()) { return; }
  Session sess;
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  if (mgr == nullptr) { return; }
  ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(dir);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  ASSERT_TRUE(c.is_moe());
  auto w = MetalLlamaWeights::open_model(dir);
  ASSERT_TRUE(w.has_value());
  if (!w.has_value()) { return; }
  const std::size_t ex = MetalQwenModel::routed_expert_bytes(*w, c);
  LmRunShape shape;
  shape.page_tokens = 512;
  shape.max_pages = 64;
  shape.kv_tokens = 512 * 64;
  c.page_tokens = shape.page_tokens;
  c.max_pages = (int)shape.max_pages;
  const std::size_t run = lm_run_bytes(&sess, dir, shape);
  const auto plain = model_memory::lm_claims(&sess, dir, "chat", shape, -1);
  ASSERT_TRUE(!plain.empty() && plain[0].floor_bytes > 0);
  if (plain.empty()) { return; }
  const std::size_t floor = plain[0].floor_bytes;
  EXPECT_TRUE(bag::integer(plain[0].extra, model_memory::kClaimHeldBytes,
                           0) == 0);
  // a limit that leaves the model its floor and a quarter of the experts
  const std::size_t held = floor + ex / 4;
  const std::size_t limit = run + held;
  const auto claims =
      model_memory::lm_claims(&sess, dir, "chat", shape, -1, 0, limit);
  EXPECT_TRUE(bag::integer(claims[0].extra, model_memory::kClaimHeldBytes,
                           0) == (std::int64_t)held);
  const std::size_t preload = model_memory::dir_weights_bytes(dir);
  ASSERT_TRUE(held < preload);
  auto& reg = ResourcePlannerRegistry::get();
  for (std::string_view k :
       {model_memory::kWeightsKind, model_memory::kScratchKind}) {
    if (ResourcePlanner* p = reg.find(k)) { p->begin_plan(&sess); }
  }
  for (const ResourceClaim& cl : claims) {
    if (ResourcePlanner* p = reg.find(cl.kind)) {
      DeliveringResourceClaim d(cl);
      p->claim(&sess, cl.key, cl.phase, cl.last_phase, cl.floor_bytes);
    }
  }
  EXPECT_TRUE(mgr->planned_weight_bytes(dir) == held);
  EXPECT_TRUE(mgr->phase_footprint(std::string()) == held);
  // beside a peer's weights, the box binding at an eighth of the experts
  const std::size_t peer = (std::size_t)4 << 30;
  mgr->declare_weights(dir + "/a-peer", peer);
  const std::size_t box =
      (((std::size_t)8 << 30) + run + floor + ex / 8) >> 20;
  ::setenv("VPIPE_RAM_LIMIT_MB", std::to_string(box + (peer >> 20)).c_str(),
           1);
  const std::size_t got =
      MetalQwenModel::lm_expert_cache_bytes(&sess, dir, c, run, limit);
  ::setenv("VPIPE_RAM_LIMIT_MB", std::to_string(box).c_str(), 1);
  const std::size_t alone =
      MetalQwenModel::lm_expert_cache_bytes(nullptr, dir, c, run, limit);
  ::unsetenv("VPIPE_RAM_LIMIT_MB");
  std::printf("[lm-run] a %zu MB limit: held %zu MB (floor %zu, on disk "
              "%zu); beside the plan and a %zu MB peer a %zu MB cache, "
              "alone on the box less the peer %zu MB\n", limit >> 20,
              held >> 20, floor >> 20, preload >> 20, peer >> 20, got >> 20,
              alone >> 20);
  EXPECT_TRUE(alone > 0 && alone < ex / 4);
  EXPECT_TRUE(got == alone);
}

// The cache the host ASKS for (load_spec::kExpertCacheMb) on a Qwen MoE:
// at most that, within the limit and the box -- every expert resident
// where it holds them all, never under a layer's experts -- and the claim
// booking the rest of the model and that cache (every expert at most),
// the smaller under a limit, which the weights planner honours.
// Env: VPIPE_QWEN35_MOE_TEST_MODEL_PATH (config and shard headers only;
// a box that holds it whole -- 64 GB for the 35B-A3B 4-bit).
TEST(lm_run_memory, the_cache_is_at_most_what_the_host_asks)
{
  const std::string dir = env_("VPIPE_QWEN35_MOE_TEST_MODEL_PATH");
  if (dir.empty()) { return; }
  Session sess;
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  if (mgr == nullptr) { return; }
  ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(dir);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  ASSERT_TRUE(c.is_moe());
  auto w = MetalLlamaWeights::open_model(dir);
  ASSERT_TRUE(w.has_value());
  if (!w.has_value()) { return; }
  // The experts as the loader and the claim hold them: a GGUF's in their
  // own blocks (gguf_native_expert_bytes), else the view's.
  const std::size_t viewed = MetalQwenModel::routed_expert_bytes(*w, c);
  const std::size_t native =
      w->is_gguf() ? MetalQwenModel::gguf_native_expert_bytes(dir, c) : 0;
  const std::size_t ex = native > 0 ? native : viewed;
  const std::size_t layer = ex / (std::size_t)std::max(1, c.n_layers);
  LmRunShape shape;
  shape.page_tokens = 512;
  shape.max_pages = 64;
  shape.kv_tokens = 512 * 64;
  c.page_tokens = shape.page_tokens;
  c.max_pages = (int)shape.max_pages;
  const std::size_t run = lm_run_bytes(&sess, dir, shape);
  auto cache = [&](std::size_t limit, std::size_t asked) {
    return MetalQwenModel::lm_expert_cache_bytes(nullptr, dir, c, run,
                                                 limit, asked);
  };
  const auto plain = model_memory::lm_claims(&sess, dir, "chat", shape, -1);
  ASSERT_TRUE(!plain.empty() && plain[0].floor_bytes > layer);
  if (plain.empty()) { return; }
  const std::size_t floor = plain[0].floor_bytes;
  const std::size_t rest = floor - layer;
  if (cache(0, 0) != 0) {
    std::printf("[lm-run] this box does not hold the model whole: the "
                "loader's arms are skipped\n");
  } else {
    // what is asked, at most
    EXPECT_TRUE(cache(0, ex / 2) == ex / 2);
    EXPECT_TRUE(cache(0, ex / 4) == ex / 4);
    // every expert, or more: all of them resident
    EXPECT_TRUE(cache(0, ex) == 0);
    EXPECT_TRUE(cache(0, 2 * ex) == 0);
    // less than a layer's experts: a layer's
    EXPECT_TRUE(cache(0, 1) == layer);
    // within a limit leaving about a quarter of the experts: the smaller
    // of the two
    const std::size_t lim = run + floor + ex / 4;
    const std::size_t tight = cache(lim, 0);
    ASSERT_TRUE(tight > layer && tight < ex / 2);
    EXPECT_TRUE(cache(lim, ex / 2) == tight);
    EXPECT_TRUE(cache(lim, tight / 2) == tight / 2);
  }
  // the plan: the rest of the model and the cache asked for
  auto booked = [&](std::size_t limit, std::size_t asked) {
    return bag::integer(model_memory::lm_claims(&sess, dir, "chat", shape,
                                                -1, 0, limit,
                                                asked)[0].extra,
                        model_memory::kClaimHeldBytes, -1);
  };
  EXPECT_TRUE(booked(0, 0) == -1);
  EXPECT_TRUE(booked(0, ex / 2) == (std::int64_t)(rest + ex / 2));
  EXPECT_TRUE(booked(0, 1) == (std::int64_t)floor);
  EXPECT_TRUE(booked(0, 2 * ex) == (std::int64_t)(rest + ex));
  // under a limit, the smaller
  EXPECT_TRUE(booked(run + rest + ex * 3 / 4, ex / 2) ==
              (std::int64_t)(rest + ex / 2));
  EXPECT_TRUE(booked(run + rest + ex / 2, ex * 3 / 4) ==
              (std::int64_t)(rest + ex / 2));
  // delivered as the runtime does
  const auto claims =
      model_memory::lm_claims(&sess, dir, "chat", shape, -1, 0, 0, ex / 2);
  auto& reg = ResourcePlannerRegistry::get();
  for (std::string_view k :
       {model_memory::kWeightsKind, model_memory::kScratchKind}) {
    if (ResourcePlanner* p = reg.find(k)) { p->begin_plan(&sess); }
  }
  for (const ResourceClaim& cl : claims) {
    if (ResourcePlanner* p = reg.find(cl.kind)) {
      DeliveringResourceClaim d(cl);
      p->claim(&sess, cl.key, cl.phase, cl.last_phase, cl.floor_bytes);
    }
  }
  std::printf("[lm-run] half the experts asked: booked %zu MB (floor %zu, "
              "experts %zu)\n", mgr->planned_weight_bytes(dir) >> 20,
              floor >> 20, ex >> 20);
  EXPECT_TRUE(mgr->planned_weight_bytes(dir) == rest + ex / 2);
  mgr->clear_declarations();
}

// A cache ASKED FOR on a box too small for the model is the asker's
// trade: it passes the irreversible headroom Auto keeps back, up to what
// the GPU keeps resident beside the run -- more than Auto gives where the
// GPU holds more -- and, with no GPU named, stays within Auto's budget, as
// before. A limit bounds it either way.
// Env: VPIPE_QWEN35_MOE_TEST_MODEL_PATH (config and shard headers only;
// a Qwen4-35B-A3B GGUF serves).
TEST(lm_run_memory, a_cache_asked_for_passes_autos_headroom)
{
  const std::string dir = env_("VPIPE_QWEN35_MOE_TEST_MODEL_PATH");
  if (dir.empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(dir);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  ASSERT_TRUE(c.is_moe());
  auto w = MetalLlamaWeights::open_model(dir);
  ASSERT_TRUE(w.has_value());
  if (!w.has_value()) { return; }
  const std::size_t ex = MetalQwenModel::routed_expert_bytes(*w, c);
  LmRunShape shape;
  shape.page_tokens = 512;
  shape.max_pages = 64;
  shape.kv_tokens = 512 * 64;
  c.page_tokens = shape.page_tokens;
  c.max_pages = (int)shape.max_pages;
  const std::size_t run = lm_run_bytes(&sess, dir, shape);

  auto cache = [&](const MetalCompute* m, std::size_t limit,
                   std::size_t asked) {
    return MetalQwenModel::lm_expert_cache_bytes(nullptr, dir, c, run,
                                                 limit, asked, m);
  };
  // a 24 GB box: Auto keeps 8 GB of it back; its GPU's working set
  // scaled to it
  ::setenv("VPIPE_RAM_LIMIT_MB", "24576", 1);
  const std::size_t rec =
      stream_gpu_working_set(mc->memory_budget().recommended);
  const std::size_t aut = cache(mc, 0, 0);
  const std::size_t twice = cache(mc, 0, 2 * aut);
  const std::size_t plain = cache(nullptr, 0, 2 * aut);
  const std::size_t most = cache(mc, 0, (std::size_t)1 << 50);
  const std::size_t lim = run + (std::size_t)(6) * ((std::size_t)1 << 30);
  const std::size_t under = cache(mc, lim, 2 * aut);
  const std::size_t under_plain = cache(nullptr, lim, 2 * aut);
  ::unsetenv("VPIPE_RAM_LIMIT_MB");
  std::printf("[lm-run] a 24 GB box, the GPU keeping %zu MB: Auto %zu MB; "
              "twice asked %zu MB (no GPU named %zu); the most %zu MB; "
              "under a %zu MB limit %zu (%zu)\n", rec >> 20, aut >> 20,
              twice >> 20, plain >> 20, most >> 20, lim >> 20,
              under >> 20, under_plain >> 20);
  ASSERT_TRUE(aut > 0);
  if (aut == 0) { return; }
  // no GPU named: Auto's budget bounds it, as before
  EXPECT_TRUE(plain == aut);
  // never under Auto's when asked for more (0: every expert resident)
  EXPECT_TRUE(twice == 0 || (twice >= aut && twice <= 2 * aut));
  // at most what the scaled working set keeps beside the run -- or
  // Auto's, where its budget is the larger (or every expert resident)
  EXPECT_TRUE(most == 0 || most == aut || most + run <= rec);
  EXPECT_TRUE(twice != 0 || most == 0);
  EXPECT_TRUE(most == 0 || most >= twice);
  if (rec > ((std::size_t)16 << 30) && twice != 0 && 2 * aut < ex) {
    // the GPU holds more than Auto's budget: more than Auto
    EXPECT_TRUE(twice > aut);
  }
  // a limit bounds it either way
  EXPECT_TRUE(under == under_plain);
}

// A stack's route, read off the checkpoint before it loads
// (MetalQwenModel::dense_checkpoint, the loader's probe): a bf16 stack
// reads dense, an MLX pack does not -- and a dense stack books no dequant
// scratch but the band tuner's probe (its q|k|v weight) on matrix cores
// past kMmaBand rows, where a quantized one books its widest unpacked
// projection. minimax_h3_text_enc.a_request_allocates_what_it_books
// holds the dense figure to a real prefill (MiniMax-H3's encoder, past
// the band line too). Env: VPIPE_QWEN_DENSE_TEST_MODEL_PATH (a bf16
// Qwen-path stack, an LM or an encoder) and / or
// VPIPE_QWEN35_TEST_MODEL_PATH (an MLX pack); configs and headers only.
TEST(lm_run_memory, a_dense_stack_books_no_dequant_scratch)
{
  bool ran = false;
  for (const char* e : {"VPIPE_QWEN_DENSE_TEST_MODEL_PATH",
                        "VPIPE_QWEN35_TEST_MODEL_PATH"}) {
    const std::string dir = env_(e);
    if (dir.empty()) { continue; }
    const bool want_dense =
        std::string(e) == "VPIPE_QWEN_DENSE_TEST_MODEL_PATH";
    ModelLoader loader(nullptr);
    const auto mc = loader.load_config(dir);
    ASSERT_TRUE(mc.has_value());
    if (!mc.has_value()) { continue; }
    MetalQwenModel::Config c = MetalQwenModel::config_from(*mc);
    auto wts = MetalLlamaWeights::open_model(dir);
    ASSERT_TRUE(wts.has_value());
    if (!wts.has_value()) { continue; }
    bool dense = false, found = false;
    for (const std::string& stem :
         {c.weight_prefix + c.model_seg, std::string("model.language_model."),
          std::string("model."), std::string("language_model.")}) {
      if (wts->has(stem + "layers.0.mlp.down_proj.weight")) {
        dense = MetalQwenModel::dense_checkpoint(*wts, stem + "layers.");
        found = true;
        break;
      }
    }
    ASSERT_TRUE(found);
    for (const bool cores : {false, true}) {
      const std::size_t probe = ((c.attn_output_gate ? 2 : 1) *
                                     (std::size_t)c.qd() +
                                 2 * (std::size_t)c.kd()) *
                                (std::size_t)c.hidden * 2;
      const std::size_t lo_d = MetalQwenModel::run_bytes(
          c, 2048, 1, true, true, cores, 0, true);
      const std::size_t lo_q = MetalQwenModel::run_bytes(
          c, 2048, 1, true, true, cores, 0, false);
      const std::size_t hi_d = MetalQwenModel::run_bytes(
          c, 8192, 1, true, true, cores, 0, true);
      const std::size_t hi_q = MetalQwenModel::run_bytes(
          c, 8192, 1, true, true, cores, 0, false);
      std::printf("[lm-run] %s: %s%s; one pass, dense / quantized: 2048 "
                  "rows %.1f / %.1f MB, 8192 rows %.1f / %.1f MB\n",
                  dir.c_str(), dense ? "dense" : "packed",
                  cores ? " (matrix cores)" : "", lo_d / 1048576.0,
                  lo_q / 1048576.0, hi_d / 1048576.0, hi_q / 1048576.0);
      // Below the band line a dense stack books no scratch at all; past
      // it, on matrix cores, exactly the probe's weight comes back.
      EXPECT_TRUE(lo_d < lo_q && hi_d < hi_q);
      EXPECT_TRUE((hi_q - hi_d) + (cores ? probe : 0) == (lo_q - lo_d));
    }
    EXPECT_TRUE(dense == want_dense);
    ran = true;
  }
  if (!ran) {
    std::printf("  SKIP: VPIPE_QWEN_DENSE_TEST_MODEL_PATH / "
                "VPIPE_QWEN35_TEST_MODEL_PATH unset\n");
  }
}

// A GGUF MoE's VISION TOWER is its projector beside it (an mmproj*.gguf),
// which its own tensors leave out: the expert cache is sized with it in
// the rest, so under a memory limit the cache gives up exactly the
// tower's bytes (two an element) -- it went over the limit by them. The
// checkpoint's shards linked into two folders, one with a projector.
// Env: VPIPE_QWEN4_EXP_GGUF_TEST_MODEL_PATH (a Flash-Next GGUF's folder;
// its headers alone are read).
TEST(lm_run_memory, a_gguf_moe_sizes_its_cache_beside_its_projector)
{
  namespace fs = std::filesystem;
  const std::string src = env_("VPIPE_QWEN4_EXP_GGUF_TEST_MODEL_PATH");
  if (src.empty()) { return; }
  const fs::path root = fs::temp_directory_path() /
                        ("vpipe-lm-mmproj-" + std::to_string(::getpid()));
  const fs::path bare = root / "bare", eyed = root / "eyed";
  // Gone at the end, a failed check's return too: the links and the
  // 128 MiB projector.
  struct Gone {
    fs::path p;
    ~Gone() {
      std::error_code e;
      fs::remove_all(p, e);
    }
  } gone{root};
  fs::create_directories(bare);
  fs::create_directories(eyed);
  std::error_code ec;
  const std::string first = find_gguf_in_dir(src);
  ASSERT_TRUE(!first.empty());
  if (first.empty()) { return; }
  // The quantization's shards (beside its first: same stem), linked.
  const std::string stem = fs::path(first).filename().string().substr(
      0, fs::path(first).filename().string().find("-00001-of-"));
  for (const auto& e : fs::directory_iterator(fs::path(first).parent_path(),
                                              ec)) {
    const std::string n = e.path().filename().string();
    if (n.rfind(stem, 0) == 0 && n.ends_with(".gguf")) {
      fs::create_symlink(e.path(), bare / n, ec);
      fs::create_symlink(e.path(), eyed / n, ec);
    }
  }
  // A projector of one F16 tensor, 64 Mi elements: 128 MiB held.
  constexpr std::uint64_t kN = 64ull << 20;
  {
    std::vector<std::uint8_t> b;
    auto u32 = [&](std::uint32_t v) {
      for (int i = 0; i < 4; ++i) { b.push_back((std::uint8_t)(v >> 8 * i)); }
    };
    auto u64 = [&](std::uint64_t v) {
      for (int i = 0; i < 8; ++i) { b.push_back((std::uint8_t)(v >> 8 * i)); }
    };
    auto str = [&](const std::string& s) {
      u64(s.size());
      b.insert(b.end(), s.begin(), s.end());
    };
    b.insert(b.end(), {'G', 'G', 'U', 'F'});
    u32(3);
    u64(1);   // tensors
    u64(2);   // keys
    str("general.alignment");
    u32(4);
    u32(32);
    str("general.architecture");
    u32(8);
    str("clip");
    str("v.blk.0.attn_qkv.weight");
    u32(2);
    u64(8192);
    u64(kN / 8192);
    u32(1);   // F16
    u64(0);
    while (b.size() % 32 != 0) { b.push_back(0); }
    std::FILE* f = std::fopen((eyed / "mmproj-F16.gguf").c_str(), "wb");
    ASSERT_TRUE(f != nullptr);
    if (f == nullptr) { return; }
    std::fwrite(b.data(), 1, b.size(), f);
    std::vector<std::uint8_t> zeros(1 << 20, 0);
    for (std::uint64_t left = kN * 2; left > 0;) {
      const std::size_t n = (std::size_t)std::min<std::uint64_t>(
          left, zeros.size());
      std::fwrite(zeros.data(), 1, n, f);
      left -= n;
    }
    std::fclose(f);
  }
  ASSERT_TRUE(mmproj_served_bytes(eyed.string()) == kN * 2);
  ASSERT_TRUE(mmproj_served_bytes(bare.string()) == 0);

  ModelLoader loader(nullptr);
  const auto mcfg = loader.load_config(bare.string());
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  ASSERT_TRUE(c.is_moe());
  c.page_tokens = 512;
  c.max_pages = 64;
  auto w = MetalLlamaWeights::open_model(bare.string());
  ASSERT_TRUE(w.has_value());
  if (!w.has_value()) { return; }
  const std::size_t ex = MetalQwenModel::routed_expert_bytes(*w, c);
  // A limit that holds a part of the experts: the cache limit-bound.
  const std::size_t run = (std::size_t)2 << 30;
  const std::size_t limit = (std::size_t)24 << 30;
  const std::size_t without = MetalQwenModel::lm_expert_cache_bytes(
      nullptr, bare.string(), c, run, limit);
  const std::size_t with = MetalQwenModel::lm_expert_cache_bytes(
      nullptr, eyed.string(), c, run, limit);
  std::printf("[lm-run] %s under a %zu MB limit: a %zu MB cache bare, "
              "%zu MB beside a %llu MB projector (experts %zu MB)\n",
              stem.c_str(), limit >> 20, without >> 20, with >> 20,
              (unsigned long long)((kN * 2) >> 20), ex >> 20);
  EXPECT_TRUE(without > 0 && without < ex);
  EXPECT_TRUE(without - with == kN * 2);
}
