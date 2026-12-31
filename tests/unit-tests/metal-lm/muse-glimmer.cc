// muse-glimmer.cc -- Muse Glimmer 1.5 30B (a llama.cpp GGUF of it) against
// a numpy restatement of transformers' modeling_muse_glimmer.py over the
// same file's weights (tools/dump_muse_glimmer_golden.py), float32 the
// reference, its every-op-bf16 run the bar.
//
// Env (absolute paths; unset -> the test skips):
//   VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH  the .gguf FILE
//   VPIPE_MUSE_GLIMMER_GOLDEN           the dumper's `text` output for it

#include "metal-lm-test-common.h"

#include <atomic>
#include <chrono>
#include <thread>

#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"
#include "generative-models/i8-prefill-tier.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-model-exec.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-vision.h"
#include "generative-models/weight-set.h"
#include "generative-models/pil-resize.h"
#include "common/perf-flops.h"
#include "generative-models/sampler.h"
#include "generative-models/speculative-decode.h"
#include "common/media-line.h"
#include "common/flex-bag.h"
#include "stages/model-memory.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/chat-template.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/shared/ggml-blocks.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"

#include <array>
#include <queue>
#include <random>

namespace {

const char*
env_(const char* k)
{
  const char* p = std::getenv(k);
  return (p && *p) ? p : nullptr;
}

std::vector<float>
read_f32_(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  std::vector<float> v;
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const auto n = (std::size_t)in.tellg() / sizeof(float);
  in.seekg(0);
  v.resize(n);
  in.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
  return v;
}

std::vector<std::int32_t>
read_i32_(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  std::vector<std::int32_t> v;
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const auto n = (std::size_t)in.tellg() / 4;
  in.seekg(0);
  v.resize(n);
  in.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
  return v;
}

double
rel_l2_(const float* a, const float* b, std::size_t n)
{
  double d = 0.0, r = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double x = (double)a[i] - (double)b[i];
    d += x * x;
    r += (double)b[i] * (double)b[i];
  }
  return r > 0.0 ? std::sqrt(d / r) : 0.0;
}

std::vector<std::uint8_t>
read_u8_(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& b)
{
  return rel_l2_(a.data(), b.data(), std::min(a.size(), b.size()));
}

int
argmax_(const float* v, int n)
{
  int b = 0;
  for (int i = 1; i < n; ++i) {
    if (v[i] > v[b]) { b = i; }
  }
  return b;
}

double
margin_(const float* v, int n)
{
  const int a = argmax_(v, n);
  float s = -1e30f;
  for (int i = 0; i < n; ++i) {
    if (i != a) { s = std::max(s, v[i]); }
  }
  return (double)v[a] - (double)s;
}

double
median_(std::vector<double> v)
{
  if (v.empty()) { return 0.0; }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

std::unique_ptr<genai::MetalMuseGlimmerModel>
load_model_(metal_compute::MetalCompute* mc, const char* path)
{
  auto g = genai::GgufFile::open(path);
  if (!g) { return nullptr; }
  genai::MetalMuseGlimmerModel::Config cfg;
  std::string err;
  if (!genai::MetalMuseGlimmerModel::Config::from_gguf(*g, &cfg, &err)) {
    std::printf("[muse] %s\n", err.c_str());
    return nullptr;
  }
  auto m = genai::MetalMuseGlimmerModel::load(
      genai::open_weight_set(path, nullptr), path, mc, cfg, &err);
  if (!m) { std::printf("[muse] %s\n", err.c_str()); }
  // VPIPE_MUSE_GLIMMER_I8=<tier>: the goldens with the int8 prefill on
  if (const char* t8 = std::getenv("VPIPE_MUSE_GLIMMER_I8"); m && t8 &&
      *t8 != 0) {
    m->set_i8_gemm(true);
    m->set_i8_tier(genai::i8_prefill_tier::parse(t8));
  }
  return m;
}

struct Golden {
  std::vector<std::int32_t> ids;
  std::vector<float> logits, logits_bf, resid, resid_bf;
  int keep = 0;
  bool ok = false;
};

Golden
golden_(const char* gd)
{
  Golden g;
  const std::string d(gd);
  g.ids = read_i32_(d + "/ids.i32");
  g.logits = read_f32_(d + "/logits.f32");
  g.logits_bf = read_f32_(d + "/logits_bf16.f32");
  g.resid = read_f32_(d + "/resid.f32");
  g.resid_bf = read_f32_(d + "/resid_bf16.f32");
  g.ok = !g.ids.empty() && !g.logits.empty();
  return g;
}

// rows' distances from the reference, beside its bf16 run's
struct Cmp {
  double median = 0.0, bar = 0.0, worst = 0.0;
  int decisive = 0, agree = 0;
  int bf_agree = -1;   // the reference's own bf16 on those rows
};

Cmp
compare_(const char* tag, const Golden& g, const std::vector<float>& lg,
         int V)
{
  Cmp c;
  const int rows = (int)(g.logits.size() / (std::size_t)V);
  std::vector<double> d, b;
  for (int r = 0; r < rows; ++r) {
    const float* a = lg.data() + (std::size_t)r * V;
    const float* ref = g.logits.data() + (std::size_t)r * V;
    d.push_back(rel_l2_(a, ref, (std::size_t)V));
    c.worst = std::max(c.worst, d.back());
    if (g.logits_bf.size() == g.logits.size()) {
      b.push_back(rel_l2_(g.logits_bf.data() + (std::size_t)r * V, ref,
                          (std::size_t)V));
    }
    if (margin_(ref, V) >= 0.5) {
      ++c.decisive;
      c.agree += argmax_(a, V) == argmax_(ref, V) ? 1 : 0;
      if (g.logits_bf.size() == g.logits.size()) {
        c.bf_agree = std::max(c.bf_agree, 0) +
            (argmax_(g.logits_bf.data() + (std::size_t)r * V, V) ==
                     argmax_(ref, V) ? 1 : 0);
      }
    }
  }
  c.median = median_(d);
  c.bar = median_(b);
  std::printf("[muse] %s: %d rows, logits rel-L2 median %.4f worst %.4f "
              "(ref bf16 %.4f), decisive picks %d / %d (ref bf16 %d)\n",
              tag, rows, c.median, c.worst, c.bar, c.agree, c.decisive,
              c.bf_agree);
  return c;
}

}  // namespace

TEST(muse_glimmer, prefill_matches_reference)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* gd = env_("VPIPE_MUSE_GLIMMER_GOLDEN");
  if (!mp || !gd) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  const Golden g = golden_(gd);
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const int V = m->config().vocab, H = m->config().hidden;
  const int n = (int)g.ids.size();
  const int keep = (int)(g.logits.size() / (std::size_t)V);
  const genai::ContextId cid = m->context_manager()->acquire_root();
  const genai::MetalMuseGlimmerModel::Segment s{cid, 0, n};
  std::vector<float> lg;
  std::vector<std::vector<float>> cap;
  ASSERT_TRUE(m->forward(
      std::span<const genai::MetalMuseGlimmerModel::Segment>(&s, 1), g.ids,
      nullptr, n - keep, &lg, &cap));
  // the last row's residual after every layer
  if (g.resid.size() == cap.size() * (std::size_t)H) {
    std::vector<double> d;
    for (std::size_t L = 0; L < cap.size(); ++L) {
      d.push_back(rel_l2_(cap[L].data() + (std::size_t)(n - 1) * H,
                          g.resid.data() + L * H, (std::size_t)H));
    }
    std::printf("[muse] residual after layers 0 / 1 / 3 / %zu: %.5f / "
                "%.5f / %.5f / %.5f\n", cap.size() - 1, d[0], d[1], d[3],
                d.back());
  }
  const Cmp c = compare_("prefill", g, lg, V);
  EXPECT_TRUE(c.bar <= 0.0 || c.median <= 1.25 * c.bar);
  EXPECT_TRUE(c.agree == c.decisive);
}

// The int8 prefill tiers (VPIPE_MUSE_GLIMMER_I8_TIERS=1; the golden must
// clear the context's 1024-row floor -- the long one): each engaged on a
// matrix-core GPU, the last rows' logits against fp32 within a bar of the
// reference's own bf16 distance, the decisive picks kept. token_plain
// (no rotation: the hidden states' outlier channels set a row's scale)
// gets a gross bar.
TEST(muse_glimmer, int8_prefill_tiers_stay_close)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* gd = env_("VPIPE_MUSE_GLIMMER_GOLDEN");
  if (!mp || !gd || !env_("VPIPE_MUSE_GLIMMER_I8_TIERS")) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  const Golden g = golden_(gd);
  ASSERT_TRUE(g.ok && g.ids.size() >= 1024);
  if (!g.ok || g.ids.size() < 1024) { return; }
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const int V = m->config().vocab;
  const int n = (int)g.ids.size();
  const int keep = (int)(g.logits.size() / (std::size_t)V);
  m->set_i8_gemm(true);
  const bool cores = mc->supports_matrix_cores();
  for (const char* tier : {"accurate", "fast", "token", "token_plain"}) {
    m->set_i8_tier(genai::i8_prefill_tier::parse(tier));
    const long before = m->i8_gemms();
    const genai::ContextId cid = m->context_manager()->acquire_root();
    const genai::MetalMuseGlimmerModel::Segment s{cid, 0, n};
    std::vector<float> lg;
    ASSERT_TRUE(m->forward(
        std::span<const genai::MetalMuseGlimmerModel::Segment>(&s, 1),
        g.ids, nullptr, n - keep, &lg, nullptr));
    m->context_manager()->release(cid);
    const long used = m->i8_gemms() - before;
    std::printf("[muse] %s: %ld int8 GEMMs\n", tier, used);
    const Cmp c = compare_(tier, g, lg, V);
    if (!cores) {
      EXPECT_TRUE(used == 0);
      continue;
    }
    EXPECT_TRUE(used > 0);
    const bool plain = std::string(tier) == "token_plain";
    EXPECT_TRUE(c.bar <= 0.0 || c.median <= (plain ? 10.0 : 1.6) * c.bar);
    EXPECT_TRUE(c.agree >= c.decisive - (plain ? 2 : 0));
  }
}

// The golden's prompt prefilled in two pieces (the first past kFewRows, so
// the prefill kernels run), then its last rows decoded one at a time.
TEST(muse_glimmer, decode_matches_reference)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* gd = env_("VPIPE_MUSE_GLIMMER_GOLDEN");
  if (!mp || !gd) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  const Golden g = golden_(gd);
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const int V = m->config().vocab;
  const int n = (int)g.ids.size();
  const int keep = (int)(g.logits.size() / (std::size_t)V);
  // whole prefill: every kept row's logits from one forward of n rows
  ASSERT_TRUE(n > genai::MetalMuseGlimmerModel::kFewRows);
  {
    const genai::ContextId cid = m->context_manager()->acquire_root();
    const genai::MetalMuseGlimmerModel::Segment s{cid, 0, n};
    std::vector<float> lg;
    ASSERT_TRUE(m->forward(
        std::span<const genai::MetalMuseGlimmerModel::Segment>(&s, 1),
        g.ids, nullptr, n - keep, &lg));
    const Cmp c = compare_("prefill", g, lg, V);
    EXPECT_TRUE(c.median <= 1.25 * c.bar);
    EXPECT_TRUE(c.agree == c.decisive);
    m->context_manager()->release(cid);
  }
  // decode: the first n - keep + 1 rows prefilled, the rest a token a step
  const genai::ContextId cid = m->context_manager()->acquire_root();
  const int pre = n - keep + 1;
  std::vector<float> all, lg;
  ASSERT_TRUE(m->prefill(cid, std::span<const std::int32_t>(
                                  g.ids.data(), (std::size_t)pre),
                         nullptr, &lg));
  all = lg;
  for (int i = pre; i < n; ++i) {
    const genai::MetalMuseGlimmerModel::Segment s{cid, 0, 1};
    ASSERT_TRUE(m->forward(
        std::span<const genai::MetalMuseGlimmerModel::Segment>(&s, 1),
        std::span<const std::int32_t>(&g.ids[(std::size_t)i], 1), nullptr,
        0, &lg));
    all.insert(all.end(), lg.begin(), lg.end());
  }
  const Cmp c = compare_("decode", g, all, V);
  EXPECT_TRUE(c.median <= 1.25 * c.bar);
  EXPECT_TRUE(c.agree == c.decisive);
}

// The FLOPs a meter credits for what ran: polled until the retired
// buffers' completion handlers have run (they credit after the wait).
static std::uint64_t
credited_since_(std::uint64_t base, std::uint64_t want)
{
  std::uint64_t got = 0;
  for (int i = 0; i < 200; ++i) {
    got = perf_flops::totals(perf_flops::kGpu).flops - base;
    if (got >= want) { break; }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return got;
}

// DFlash 2: the speculative decode keeps the plain decode's tokens, greedy
// and sampled (every verify row a decode row, drawn in order). Env
// VPIPE_MUSE_GLIMMER_DRAFTER: the drafter's .gguf.
TEST(muse_glimmer, dflash_decode_keeps_the_plain_tokens)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* gd = env_("VPIPE_MUSE_GLIMMER_GOLDEN");
  const char* dp = env_("VPIPE_MUSE_GLIMMER_DRAFTER");
  if (!mp || !gd || !dp) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  const Golden g = golden_(gd);
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  genai::MetalMuseGlimmerModelExec ex(mp, mc, 256, 0, &sess, dp);
  ASSERT_TRUE(ex.valid());
  if (!ex.valid()) { return; }
  ASSERT_TRUE(ex.drafter() == genai::spec_decode::kDrafterDFlash2);
  const int N = 96;
  // the FLOP meter over everything below, the drafter's work included
  const std::uint64_t m_base = perf_flops::totals(perf_flops::kGpu).flops;
  const std::uint64_t f_base = ex.model()->flops_counted();
  std::uint64_t spec_flops = 0;
  for (int arm = 0; arm < 2; ++arm) {
    genai::GpuSamplerParams sp;
    sp.greedy = arm == 0;
    sp.temperature = 0.8f;
    sp.top_k = 40;
    sp.top_p = 0.95f;
    sp.seed = 1234;
    // plain: the host sampler a token, as generate() draws
    std::vector<std::int32_t> plain;
    {
      genai::SamplerParams hp;
      hp.temperature = sp.greedy ? 0.0f : sp.temperature;
      hp.top_k = sp.top_k;
      hp.top_p = sp.top_p;
      hp.seed = sp.seed;
      genai::Sampler smp(hp);
      const genai::ContextId c{100u + (unsigned)arm};
      // the first token greedy in both arms (generate() takes it given)
      std::int32_t t = ex.prefill(c, g.ids);
      ASSERT_TRUE(t >= 0);
      if (!sp.greedy) {
        smp.prime(g.ids);
        smp.prime(std::span<const std::int32_t>(&t, 1));
      }
      plain.push_back(t);
      while ((int)plain.size() < N) {
        std::int32_t nx = ex.decode_one(c, t);
        if (!sp.greedy) {
          std::vector<float> lg = ex.last_logits_host();
          nx = smp.sample(lg);
        }
        t = nx;
        plain.push_back(t);
      }
      ex.release_context(c);
    }
    // speculative: the same first token, then generate()
    std::vector<std::int32_t> spec;
    genai::SpecDecodeResult res;
    {
      const genai::ContextId c{200u + (unsigned)arm};
      ASSERT_TRUE(ex.prefill(c, g.ids) >= 0);
      genai::SpecDecodeRequest rq;
      rq.ctx = c;
      rq.first_token = plain[0];
      rq.max_tokens = N;
      rq.sampler = sp;
      rq.prime = g.ids;
      std::function<bool(std::span<const std::int32_t>)> on =
          [&](std::span<const std::int32_t> t) {
            spec.insert(spec.end(), t.begin(), t.end());
            return true;
          };
      rq.on_tokens = &on;
      const std::uint64_t f0 = ex.model()->flops_counted();
      ASSERT_TRUE(ex.generate(rq, &res));
      spec_flops += ex.model()->flops_counted() - f0;
      ex.release_context(c);
    }
    int same = 0;
    while (same < N && same < (int)spec.size() &&
           spec[(std::size_t)same] == plain[(std::size_t)same]) {
      ++same;
    }
    std::printf("[muse] dflash %s: %d of %d tokens the plain decode's, "
                "%ld rounds, %ld of %ld drafts kept (%.2f a round)\n",
                sp.greedy ? "greedy" : "sampled", same, N, res.rounds,
                res.accepted, res.drafted,
                res.rounds > 0 ? (double)res.produced / res.rounds : 0.0);
    EXPECT_TRUE(same == N);
  }
  // one draft on its own, straight after a prefill: its count at least
  // the target's head over its rows (the drafter's layers on top)
  {
    const genai::ContextId c{300u};
    ASSERT_TRUE(ex.prefill(c, g.ids) >= 0);
    const auto& dc = ex.model()->drafter()->config();
    const int L = dc.block_size;
    std::vector<std::int32_t> dr;
    const std::uint64_t d0 = ex.model()->flops_counted();
    const bool ok =
        ex.model()->draft(ex.model_context(c), g.ids.back(), L, &dr);
    const std::uint64_t one = ex.model()->flops_counted() - d0;
    const std::uint64_t head = genai::gemm_flops(
        L - 1, ex.model()->config().vocab, dc.hidden);
    std::printf("[muse] one draft of %d rows (%s): %.4f TFLOP counted "
                "(the target's head over it %.4f)\n", L,
                ok ? "drafted" : "NOT drafted", one / 1e12, head / 1e12);
    EXPECT_TRUE(ok && one > head);
    ex.release_context(c);
  }
  {
    const std::uint64_t counted = ex.model()->flops_counted() - f_base;
    const std::uint64_t credited = credited_since_(m_base, counted);
    std::printf("[muse] meter: %.4f TFLOP counted (the speculative "
                "decodes %.4f), %.4f credited\n", counted / 1e12,
                spec_flops / 1e12, credited / 1e12);
    EXPECT_TRUE(credited == counted);
  }
  // the drafter after drafting still inside what the plan books its file
  if (const genai::MetalDFlashDrafter* d =
          ex.model() != nullptr ? ex.model()->drafter() : nullptr) {
    const std::size_t dbook = model_memory::dir_weights_bytes(dp);
    std::printf("[muse] drafter after drafting held %.1f MB, the plan "
                "%.1f MB\n", d->resident_bytes() / 1048576.0,
                dbook / 1048576.0);
    EXPECT_TRUE(d->resident_bytes() <= dbook);
  }
}

// VPIPE_MUSE_GLIMMER_BENCH=1: a forward's ms at 1 .. 16 rows (a decode
// step, a verify's block), and a prefill's tok/s.
TEST(muse_glimmer, bench)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  if (!mp || !env_("VPIPE_MUSE_GLIMMER_BENCH")) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto m = load_model_(mc, mp);
  // VPIPE_MUSE_GLIMMER_BENCH_I8=<tier>: the int8 prefill at that tier
  // (accurate / fast / token / token_plain)
  if (const char* t8 = env_("VPIPE_MUSE_GLIMMER_BENCH_I8"); m && t8) {
    m->set_i8_gemm(true);
    m->set_i8_tier(genai::i8_prefill_tier::parse(t8));
  }
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  for (int which = 0; which < 3; ++which) {
    for (int R : {1, 2, 4, 8}) {
      m->bench_gemv(which, R, 4);
      const double t = m->bench_gemv(which, R, 40);
      std::printf("[muse] gemv %s at %d rows: %.3f ms\n",
                  which == 0 ? "ffn_gate" : which == 1 ? "ffn_down" : "q",
                  R, t / 40);
    }
  }
  if (env_("VPIPE_MUSE_GLIMMER_BENCH_GEMV_ONLY")) { return; }
  auto* cm = m->context_manager();
  const char* pt = env_("VPIPE_MUSE_GLIMMER_BENCH_TOKENS");
  std::vector<std::int32_t> ids(pt != nullptr ? std::atoi(pt) : 2048);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids[i] = (std::int32_t)(1000 + (i * 7919) % 50000);
  }
  for (int pass = 0; pass < 2; ++pass) {
    const genai::ContextId cid = cm->acquire_root();
    std::vector<float> lg;
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(m->prefill(cid, ids, nullptr, &lg));
    const double s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("[muse] prefill %zu tokens (%ld int8 GEMMs): %.2f s, "
                "%.0f tok/s\n", ids.size(), m->i8_gemms(), s,
                (double)ids.size() / s);
    for (int R : {1, 2, 4, 8, 16}) {
      double best = 1e9;
      for (int it = 0; it < 4; ++it) {
        const genai::MetalMuseGlimmerModel::Segment sg{cid, 0, R};
        const auto a = std::chrono::steady_clock::now();
        ASSERT_TRUE(m->forward(
            std::span<const genai::MetalMuseGlimmerModel::Segment>(&sg, 1),
            std::span<const std::int32_t>(ids.data(), (std::size_t)R),
            nullptr, 0, &lg));
        best = std::min(best, std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - a).count());
        cm->kv_rollback(cid, R);
      }
      std::printf("[muse] %2d rows: %.1f ms\n", R, best);
    }
    cm->release(cid);
  }
}

// The chat template and the tokenizer against the checkpoint's
// chat_template.jinja rendered by jinja2 and tokenized by its
// tokenizer.json (the scratch tool's cases: plain, effort, an image, the
// tools, a history, a tool turn). Env VPIPE_MUSE_GLIMMER_TEMPLATE_CASES:
// that JSON. Model-free but for the GGUF's tokenizer.
TEST(muse_glimmer, chat_template_renders_the_reference)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* cp = env_("VPIPE_MUSE_GLIMMER_TEMPLATE_CASES");
  if (!mp || !cp) { return; }
  auto g = genai::GgufFile::open(mp);
  ASSERT_TRUE(g.has_value());
  if (!g) { return; }
  auto tok = genai::Tokenizer::from_gguf(*g, nullptr);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) { return; }
  std::ifstream in(cp);
  const FlexData cases = FlexData::from_json(in);
  ASSERT_TRUE(cases.is_object());
  if (!cases.is_object()) { return; }
  auto ref = [&](const char* k) {
    std::vector<std::int32_t> v;
    const FlexData c = cases.as_object().at(k);
    const FlexData ids = c.as_object().at("ids");
    for (const auto& x : ids.as_array()) {
      v.push_back((std::int32_t)x.as_int(-1));
    }
    return v;
  };
  auto check = [&](const char* k, const std::vector<std::int32_t>& got) {
    const auto want = ref(k);
    std::size_t d = 0;
    while (d < want.size() && d < got.size() && want[d] == got[d]) { ++d; }
    const bool same = want == got;
    std::printf("[muse] template %s: %zu ids, %s", k, got.size(),
                same ? "the reference's\n" : "DIFFERS at ");
    if (!same) {
      std::printf("%zu (want %zu ids): ...%s | %s\n", d, want.size(),
                  tok->decode(std::span<const std::int32_t>(
                      want.data() + d,
                      std::min<std::size_t>(12, want.size() - d))).c_str(),
                  tok->decode(std::span<const std::int32_t>(
                      got.data() + std::min(d, got.size()),
                      std::min<std::size_t>(12, got.size() -
                                                std::min(d, got.size()))))
                      .c_str());
    }
    EXPECT_TRUE(same);
  };
  const std::string arch = "MuseGlimmerForConditionalGeneration";
  {
    auto t = genai::make_chat_template(arch, *tok);
    std::vector<std::int32_t> ids;
    t->render_reasoning_system_turn(&ids);
    t->render_user_turn("Hello <|x|> world", true, &ids);
    check("plain", ids);
  }
  {
    auto t = genai::make_chat_template(arch, *tok, std::nullopt, "low");
    std::vector<std::int32_t> ids;
    t->render_reasoning_system_turn(&ids);
    t->render_user_turn("Hi", true, &ids);
    check("effort", ids);
  }
  {
    auto t = genai::make_chat_template(arch, *tok);
    std::vector<std::int32_t> ids;
    t->render_reasoning_system_turn(&ids);
    const int n = 4;
    t->render_user_turn_vlm("What is it?", std::span<const int>(&n, 1),
                            true, &ids);
    check("image", ids);
  }
  const std::string tools =
      "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Weather for a city\", \"parameters\": {\"type\": "
      "\"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, "
      "\"required\": [\"city\"]}}}";
  {
    auto t = genai::make_chat_template(arch, *tok);
    std::vector<std::int32_t> ids;
    t->render_tools_system_turn(tools, true, &ids);
    t->render_user_turn("Weather in Paris?", true, &ids);
    check("tools", ids);
  }
  {
    auto t = genai::make_chat_template(arch, *tok);
    std::vector<std::int32_t> ids;
    t->render_system_message("Be brief.", {}, true, &ids);
    t->render_message("user", "Hi", false, &ids);
    const std::string turn = std::string(media_line::kThinkStart) +
                             "greet" + std::string(media_line::kThinkEnd) +
                             "Hello!";
    t->render_message("assistant", turn, false, &ids);
    t->render_message("user", "Bye", false, &ids);
    t->render_generation_prompt(&ids);
    check("history", ids);
  }
  {
    auto t = genai::make_chat_template(arch, *tok);
    std::vector<std::int32_t> ids;
    t->render_system_message({}, tools, true, &ids);
    t->render_message("user", "Weather in Paris?", false, &ids);
    t->render_message("assistant",
                      "<atem:function_calls>\n<atem:invoke name=\""
                      "get_weather\">\n<atem:parameter name=\"city\">Paris"
                      "</atem:parameter>\n</atem:invoke>\n"
                      "</atem:function_calls>", false, &ids);
    const std::string names[1] = {"get_weather"};
    const std::string res[1] = {"sunny"};
    t->render_tool_results_turn(names, res, &ids);
    check("toolturn", ids);
    const auto calls = t->parse_tool_calls(
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>");
    ASSERT_TRUE(calls.size() == 1);
    if (calls.size() == 1) {
      std::printf("[muse] parsed call %s %s\n", calls[0].name.c_str(),
                  calls[0].arguments_json.c_str());
      EXPECT_TRUE(calls[0].name == "get_weather");
    }
  }
  // the headed decode: a generation's reasoning and answer messages
  {
    std::vector<std::int32_t> ids = tok->encode(" to=self");
    ids.push_back(tok->special_token_id("<|message|>"));
    for (auto x : tok->encode("thinking it over")) { ids.push_back(x); }
    ids.push_back(tok->special_token_id("<|eom|>"));
    ids.push_back(tok->special_token_id("<|start|>"));
    for (auto x : tok->encode("assistant to=user")) { ids.push_back(x); }
    ids.push_back(tok->special_token_id("<|message|>"));
    for (auto x : tok->encode("Paris.")) { ids.push_back(x); }
    ids.push_back(tok->special_token_id("<|eot|>"));
    const std::string d = tok->decode(ids);
    std::printf("[muse] headed decode: %s\n", d.c_str());
    EXPECT_TRUE(d == std::string(media_line::kThinkStart) +
                         "thinking it over" +
                         std::string(media_line::kThinkEnd) + "Paris.");
  }
}

// The vision tower against the dumper's `vision` golden (an fp32
// restatement of MuseGlimmerVisionModel + adapter + the perception norm
// over the mmproj; its bf16 the bar): the processor's resize byte for
// byte against torchvision's, then the merged rows and the output. Env
// VPIPE_MUSE_GLIMMER_MMPROJ (the mmproj file), VPIPE_MUSE_GLIMMER_VISION_
// GOLDEN (one dir, or several joined by ':').
TEST(muse_glimmer, vision_tower_matches_reference)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_MMPROJ");
  const char* gp = env_("VPIPE_MUSE_GLIMMER_VISION_GOLDEN");
  if (!mp || !gp) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (!mc) { return; }
  std::string err;
  auto tw = genai::MetalMuseGlimmerVisionEncoder::load(
      genai::WeightSet::open(mp, nullptr), mp, mc, &err);
  if (!tw) { std::printf("[muse] tower: %s\n", err.c_str()); }
  ASSERT_TRUE(tw != nullptr);
  if (!tw) { return; }
  std::printf("[muse] tower held %.1f MB (booked %.1f), matrix cores %d\n",
              tw->held_bytes() / 1048576.0,
              genai::MetalMuseGlimmerVisionEncoder::weight_bytes(mp) /
                  1048576.0,
              (int)tw->uses_matrix_cores());
  const std::size_t booked =
      genai::MetalMuseGlimmerVisionEncoder::weight_bytes(mp);
  if (tw->held_bytes() != booked) {
    std::printf("[muse] held %zu B, booked %zu B\n", tw->held_bytes(),
                booked);
  }
  EXPECT_TRUE(tw->held_bytes() == booked);
  std::string all(gp);
  for (std::size_t at = 0; at <= all.size();) {
    const std::size_t e = std::min(all.find(':', at), all.size());
    const std::string dir = all.substr(at, e - at);
    at = e + 1;
    if (dir.empty()) { continue; }
    std::ifstream mf(dir + "/meta.json");
    const FlexData meta = FlexData::from_json(mf);
    const int H = (int)meta.as_object().at("H").as_int(0);
    const int W = (int)meta.as_object().at("W").as_int(0);
    const int h = (int)meta.as_object().at("h").as_int(0);
    const int w = (int)meta.as_object().at("w").as_int(0);
    const int cap = (int)meta.as_object().at("max_tokens").as_int(4096);
    const auto img = read_u8_(dir + "/image.u8");
    const auto rsz = read_u8_(dir + "/resized.u8");
    int th = 0, tw_ = 0;
    tw->target_size(H, W, cap, &th, &tw_);
    EXPECT_TRUE(th == h && tw_ == w);
    std::vector<std::uint8_t> mine((std::size_t)3 * h * w);
    genai::MetalMuseGlimmerVisionEncoder::resize_u8(img.data(), H, W,
                                                    mine.data(), h, w);
    std::size_t off = 0;
    for (std::size_t i = 0; i < mine.size() && i < rsz.size(); ++i) {
      off += mine[i] != rsz[i];
    }
    std::printf("[muse] %s: %dx%d -> %dx%d, resize %zu of %zu bytes off\n",
                dir.c_str(), H, W, h, w, off, mine.size());
    EXPECT_TRUE(off == 0 && rsz.size() == mine.size());
    std::vector<float> px;
    int ph = 0, pw = 0;
    tw->preprocess(img.data(), H, W, cap, &px, &ph, &pw);
    std::vector<float> vit, out;
    // the encode's device growth against what the plan books for it
    (void)mc->memory_budget_settled(5000);
    const std::size_t a0 = mc->memory_budget().allocated;
    std::atomic<std::size_t> peak{a0};
    std::atomic<bool> done{false};
    std::thread smp([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    auto r = tw->encode_normalized(px.data(), ph, pw, &vit, &out);
    done.store(true);
    smp.join();
    const std::size_t grew = peak.load() - a0;
    const std::size_t booked =
        genai::MetalMuseGlimmerVisionEncoder::encode_scratch_bytes(
            tw->config(), (std::int64_t)r.n_tokens);
    std::printf("[muse]   encode grew %.1f MB, booked %.1f MB\n",
                grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(grew <= booked);
    ASSERT_TRUE(r.n_tokens > 0);
    if (r.n_tokens <= 0) { continue; }
    const auto gv = read_f32_(dir + "/vit.f32");
    const auto go = read_f32_(dir + "/out.f32");
    const auto bv = read_f32_(dir + "/vit_bf16.f32");
    const auto bo = read_f32_(dir + "/out_bf16.f32");
    ASSERT_TRUE(gv.size() == vit.size() && go.size() == out.size());
    if (gv.size() != vit.size() || go.size() != out.size()) { continue; }
    const double dv = rel_l2_(vit, gv), dob = rel_l2_(out, go);
    const double rv = rel_l2_(bv, gv), ro = rel_l2_(bo, go);
    std::printf("[muse]   %d tokens: merged rows %.4f (ref bf16 %.4f), "
                "out %.4f (ref bf16 %.4f)\n", r.n_tokens, dv, rv, dob, ro);
    EXPECT_TRUE(dv < 0.5 * rv);
    EXPECT_TRUE(dob < 0.5 * ro);
  }
}


// A VIDEO through the tower against the dumper's `video` golden (an fp32
// restatement of Meta's SGLang 1.5 path: frame pairs through both
// temporal slabs, a segment a pair, the 2 x 2 pool before the merge; its
// bf16 the bar): Pillow's LANCZOS resize byte for byte, the pooled merged
// rows and the output; the encode's FLOPs counted == the shapes' ==
// credited, and its rate. Env VPIPE_MUSE_GLIMMER_MMPROJ, VPIPE_MUSE_
// GLIMMER_VIDEO_GOLDEN (dirs joined by ':').
TEST(muse_glimmer, video_tower_matches_reference)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_MMPROJ");
  const char* gp = env_("VPIPE_MUSE_GLIMMER_VIDEO_GOLDEN");
  if (!mp || !gp) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (!mc) { return; }
  std::string err;
  auto tw = genai::MetalMuseGlimmerVisionEncoder::load(
      genai::WeightSet::open(mp, nullptr), mp, mc, &err);
  ASSERT_TRUE(tw != nullptr && tw->encodes_video());
  if (!tw || !tw->encodes_video()) { return; }
  EXPECT_TRUE(tw->held_bytes() ==
              genai::MetalMuseGlimmerVisionEncoder::weight_bytes(mp));
  const auto& c = tw->config();
  std::string all(gp);
  for (std::size_t at = 0; at <= all.size();) {
    const std::size_t e = std::min(all.find(':', at), all.size());
    const std::string dir = all.substr(at, e - at);
    at = e + 1;
    if (dir.empty()) { continue; }
    std::ifstream mf(dir + "/meta.json");
    const FlexData meta = FlexData::from_json(mf);
    const auto& mo = meta.as_object();
    const int F = (int)mo.at("frames").as_int(0);
    const int H = (int)mo.at("H").as_int(0), W = (int)mo.at("W").as_int(0);
    const int T = (int)mo.at("T").as_int(0);
    const int h = (int)mo.at("h").as_int(0), w = (int)mo.at("w").as_int(0);
    const int cap = (int)mo.at("max_tokens").as_int(256);
    const auto frames = read_u8_(dir + "/frames.u8");
    const auto rsz = read_u8_(dir + "/resized.u8");
    int th = 0, tw_ = 0;
    tw->video_target_size(H, W, cap, &th, &tw_);
    EXPECT_TRUE(th == h && tw_ == w);
    // the resize, byte for byte against Pillow's (the odd count's last
    // frame repeated, as the processor pads)
    const std::size_t src = (std::size_t)3 * H * W, dst = (std::size_t)3 * h * w;
    std::vector<std::uint8_t> mine((std::size_t)T * dst);
    for (int t = 0; t < T; ++t) {
      for (int ch = 0; ch < 3; ++ch) {
        genai::pil_resize_u8(
            frames.data() + (std::size_t)std::min(t, F - 1) * src +
                (std::size_t)ch * H * W,
            1, H, W,
            mine.data() + (std::size_t)t * dst + (std::size_t)ch * h * w, h,
            w, genai::PilFilter::kLanczos);
      }
    }
    std::size_t off = 0;
    for (std::size_t i = 0; i < mine.size() && i < rsz.size(); ++i) {
      off += mine[i] != rsz[i];
    }
    std::printf("[muse] %s: %d frames %dx%d -> %d x %dx%d, resize %zu of "
                "%zu bytes off\n", dir.c_str(), F, H, W, T, h, w, off,
                mine.size());
    EXPECT_TRUE(off == 0 && rsz.size() == mine.size());
    std::vector<float> px(mine.size());
    for (std::size_t i = 0; i < mine.size(); ++i) {
      px[i] = ((float)mine[i] / 255.0f - 0.5f) / 0.5f;
    }
    std::vector<float> vit, out;
    (void)mc->memory_budget_settled(5000);
    const std::size_t a0 = mc->memory_budget().allocated;
    std::atomic<std::size_t> peak{a0};
    std::atomic<bool> done{false};
    std::thread smp([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    const std::uint64_t f0 = tw->flops_counted();
    const std::uint64_t m0 = perf_flops::totals(perf_flops::kGpu).flops;
    int groups = 0;
    auto r = tw->encode_video_normalized(px.data(), T, h, w, &vit, &out,
                                         &groups);
    done.store(true);
    smp.join();
    const std::uint64_t counted = tw->flops_counted() - f0;
    const std::uint64_t credited = credited_since_(m0, counted);
    // the shapes: patches N = groups x n, tokens t, per layer the four
    // projections, the attention over each group (full) or window
    const long long P = c.patch, C = c.hidden, Fh = c.ffn;
    const long long n = (long long)(h / P) * (w / P), N = n * groups;
    const long long t = r.n_tokens, S2C = 4 * C;
    auto win_pairs = [&](long long gh, long long gw) {
      long long s = 0;
      for (long long y = 0; y < gh; y += c.window) {
        for (long long x = 0; x < gw; x += c.window) {
          const long long a = std::min<long long>(c.window, gh - y) *
                              std::min<long long>(c.window, gw - x);
          s += a * a;
        }
      }
      return s;
    };
    const long long wp = win_pairs(h / P, w / P) * groups;
    const long long fp = n * n * groups;
    long long want = 2 * N * C * 6 * P * P;
    for (int L = 0; L < c.layers; ++L) {
      want += 2 * N * C * (3 * C + C + 2 * Fh);
      want += 4LL * c.n_heads * (c.full_layer(L) ? fp : wp) * c.head_dim();
    }
    want += 2 * t * (S2C * c.proj_hidden + (long long)c.proj_hidden *
                     c.proj_hidden + (long long)c.proj_hidden * c.out_hidden);
    std::printf("[muse]   %d pairs, %d tokens: %.4f TFLOP counted, %.4f "
                "from the shapes, %.4f credited\n", groups, r.n_tokens,
                counted / 1e12, want / 1e12, credited / 1e12);
    EXPECT_TRUE(counted == (std::uint64_t)want);
    EXPECT_TRUE(credited == counted);
    const std::size_t grew = peak.load() - a0;
    const std::size_t booked =
        genai::MetalMuseGlimmerVisionEncoder::video_scratch_bytes(
            c, (std::int64_t)r.n_tokens);
    std::printf("[muse]   encode grew %.1f MB, booked %.1f MB\n",
                grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(grew <= booked);
    ASSERT_TRUE(r.n_tokens > 0 && groups == T / 2);
    if (r.n_tokens <= 0) { continue; }
    const auto gv = read_f32_(dir + "/vit.f32");
    const auto go = read_f32_(dir + "/out.f32");
    const auto bv = read_f32_(dir + "/vit_bf16.f32");
    const auto bo = read_f32_(dir + "/out_bf16.f32");
    ASSERT_TRUE(gv.size() == vit.size() && go.size() == out.size());
    if (gv.size() != vit.size() || go.size() != out.size()) { continue; }
    const double dv = rel_l2_(vit, gv), dob = rel_l2_(out, go);
    const double rv = rel_l2_(bv, gv), ro = rel_l2_(bo, go);
    std::printf("[muse]   pooled merged rows %.4f (ref bf16 %.4f), out "
                "%.4f (ref bf16 %.4f)\n", dv, rv, dob, ro);
    EXPECT_TRUE(dv < 0.5 * rv);
    EXPECT_TRUE(dob < 0.5 * ro);
    // the whole path from the frames (encode_video) is the same encode
    const auto r2 = tw->encode_video(frames.data(), F, H, W, cap);
    ASSERT_TRUE(r2.n_tokens == r.n_tokens);
    if (r2.n_tokens == r.n_tokens) {
      EXPECT_TRUE(std::memcmp(r2.embeddings.contents(),
                              r.embeddings.contents(),
                              (std::size_t)r.n_tokens * c.out_hidden * 2) ==
                  0);
    }
  }
}

// A picture turn: the dumper's `text --image-golden` (the vision golden's
// rows at the <|patch|> placeholders) against our tower's rows spliced in
// the same places, through the model's prefill. Env
// VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH, VPIPE_MUSE_GLIMMER_MMPROJ,
// VPIPE_MUSE_GLIMMER_IMAGE_GOLDEN (the text golden) and
// VPIPE_MUSE_GLIMMER_VISION_GOLDEN (its picture's: the first dir).
TEST(muse_glimmer, image_turn_matches_reference)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* pp = env_("VPIPE_MUSE_GLIMMER_MMPROJ");
  const char* gd = env_("VPIPE_MUSE_GLIMMER_IMAGE_GOLDEN");
  const char* vg = env_("VPIPE_MUSE_GLIMMER_VISION_GOLDEN");
  if (!mp || !pp || !gd || !vg) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  const Golden g = golden_(gd);
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  std::string vdir(vg);
  vdir = vdir.substr(0, vdir.find(':'));
  std::ifstream mf(vdir + "/meta.json");
  const FlexData meta = FlexData::from_json(mf);
  const int H0 = (int)meta.as_object().at("H").as_int(0);
  const int W0 = (int)meta.as_object().at("W").as_int(0);
  const int cap = (int)meta.as_object().at("max_tokens").as_int(4096);
  const auto img = read_u8_(vdir + "/image.u8");
  std::string err;
  auto tw = genai::MetalMuseGlimmerVisionEncoder::load(
      genai::WeightSet::open(pp, nullptr), pp, mc, &err);
  ASSERT_TRUE(tw != nullptr);
  if (!tw) { return; }
  const auto r = tw->encode(img.data(), H0, W0,
                            (std::int64_t)cap * tw->cell_pixels() *
                                tw->cell_pixels());
  ASSERT_TRUE(r.n_tokens > 0);
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m || r.n_tokens <= 0) { return; }
  const int V = m->config().vocab, H = m->config().hidden;
  const int n = (int)g.ids.size();
  const int keep = (int)(g.logits.size() / (std::size_t)V);
  std::vector<float> emb = m->embed_rows(g.ids);
  const auto* rows = static_cast<const _Float16*>(r.embeddings.contents());
  int k = 0;
  for (int i = 0; i < n; ++i) {
    if (g.ids[(std::size_t)i] != 200092) { continue; }
    ASSERT_TRUE(k < r.n_tokens);
    if (k >= r.n_tokens) { return; }
    for (int c = 0; c < H; ++c) {
      emb[(std::size_t)i * H + c] = (float)rows[(std::size_t)k * H + c];
    }
    ++k;
  }
  ASSERT_TRUE(k == r.n_tokens);
  const genai::ContextId cid = m->context_manager()->acquire_root();
  const genai::MetalMuseGlimmerModel::Segment s{cid, 0, n};
  std::vector<float> lg;
  ASSERT_TRUE(m->forward(
      std::span<const genai::MetalMuseGlimmerModel::Segment>(&s, 1), {},
      &emb, n - keep, &lg));
  const Cmp c = compare_("image turn", g, lg, V);
  EXPECT_TRUE(c.bar <= 0.0 || c.median <= 1.25 * c.bar);
  // a picture's first rows are chaotic: the reference's own bf16 flips
  // a pick of fp32 margin 1.18 there (0.25 from fp32 on that row), so
  // hold the picks to what it keeps
  EXPECT_TRUE(c.agree >= (c.bf_agree >= 0 ? c.bf_agree : c.decisive));
}

// VPIPE_MUSE_GEMV_KBENCH=1 (+ VPIPE_MC_CMDBUF_SPLIT=0): the decode GEMV's
// candidates at the model's shapes over synthetic Q4_K weights -- the
// native mg_gemv, the lossless affine-w4-g32 repack under the Qwen
// path's affine_qmv_w4g32, and the repack under the matrix-unit rows
// (qmv_nax_w4g32, M5). GB/s counts the bytes each reads. Model-free.
static double
rel_(const metal_compute::SharedBuffer& a, const metal_compute::SharedBuffer& b,
     int n)
{
  const auto* p = (const __fp16*)a.contents();
  const auto* q = (const __fp16*)b.contents();
  double d = 0, s = 0;
  for (int i = 0; i < n; ++i) {
    d += ((double)p[i] - q[i]) * ((double)p[i] - q[i]);
    s += (double)p[i] * p[i];
  }
  return std::sqrt(d / std::max(s, 1e-30));
}

TEST(muse_glimmer, gemv_kernels_bench)
{
  if (!env_("VPIPE_MUSE_GEMV_KBENCH")) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  using metal_compute::SharedBuffer;
  auto lib = mc->load_library("muse_glimmer");
  auto elt = mc->load_library("llm_elementwise");
  auto qmv = mc->load_library("affine_qmv");
  const bool mx = mc->supports_matrix_cores();
  metal_compute::ComputeLibrary nax;
  if (mx) { nax = mc->load_library("qmv_nax_rows"); }
  metal_compute::FunctionConstants fc;
  fc.set_uint(0, 12u);
  const auto tabv = vpipe::genai::ggml::gpu_iq_tables_native();
  SharedBuffer tab = mc->make_shared_buffer(tabv.size() * 8);
  std::memcpy(tab.contents(), tabv.data(), tabv.size() * 8);
  auto f_rep = elt.function("repack_q4k_to_affine_g32");
  auto f_aff = qmv.function("affine_qmv_w4g32");
  ASSERT_TRUE(f_rep.valid() && f_aff.valid());
  if (mx && nax.valid()) {
    for (const char* fnm : {"qmv_nax_q4u_s16", "qmv_nax_q4w_s16"}) {
      auto f = nax.function(fnm);
      if (f.valid()) {
        std::printf("[muse-kb] %-18s max threads %u, tg mem %u\n", fnm,
                    f.max_total_threads_per_threadgroup(),
                    f.static_threadgroup_memory_length());
      }
    }
  }
  for (const char* fnm : {"affine_qmv_ks1_w4g32", "affine_qmv_ks4_w4g32"}) {
    auto f = qmv.function(fnm);
    if (f.valid()) {
      std::printf("[muse-kb] %-18s max threads %u\n", fnm,
                  f.max_total_threads_per_threadgroup());
    }
  }
  struct Shape { const char* name; int N, K; };
  const Shape shapes[] = {{"gate", 19968, 6656}, {"down", 6656, 19968},
                          {"q", 4096, 6656}};
  std::mt19937 rng(7);
  constexpr int kCopies = 4, kIters = 24;
  for (const Shape& sh : shapes) {
    const int N = sh.N, K = sh.K;
    const std::size_t qb = (std::size_t)N * (K / 256) * 144;
    const std::size_t ab = (std::size_t)N * K / 2 + (std::size_t)N * K / 8;
    SharedBuffer w[kCopies], aw[kCopies], as[kCopies], abuf[kCopies];
    for (int c = 0; c < kCopies; ++c) {
      w[c] = mc->make_shared_buffer(qb);
      auto* p = (std::uint8_t*)w[c].contents();
      for (std::size_t i = 0; i < qb; ++i) { p[i] = (std::uint8_t)rng(); }
      for (std::size_t b = 0; b < qb; b += 144) {
        const std::uint16_t d = 0x2000 + (rng() & 0xff);   // ~0.008
        std::memcpy(p + b, &d, 2);
        std::memcpy(p + b + 2, &d, 2);
      }
      aw[c] = mc->make_shared_buffer((std::size_t)N * K / 2);
      as[c] = mc->make_shared_buffer((std::size_t)N * (K / 32) * 2);
      abuf[c] = mc->make_shared_buffer((std::size_t)N * (K / 32) * 2);
      auto st = mc->make_command_stream();
      { auto enc = st.begin_compute();
        enc.set_function(f_rep);
        enc.set_buffer(0, w[c]); enc.set_buffer(1, aw[c]);
        enc.set_buffer(2, as[c]); enc.set_buffer(3, abuf[c]);
        enc.set_constant(4, K); enc.set_constant(5, N);
        enc.dispatch({(unsigned)(K / 256), (unsigned)N, 1},
                     {(unsigned)(K / 256), 1, 1});
      }
      ASSERT_TRUE(st.commit().wait_ok());
    }
    SharedBuffer qu[kCopies];
    auto f_pack = lib.function("mg_q4u_pack");
    ASSERT_TRUE(f_pack.valid());
    const std::size_t ub = (std::size_t)N * K / 2 + (std::size_t)N * K / 16
                         + (std::size_t)N * K / 64;
    const std::size_t rrb = ((std::size_t)K / 2 + K / 16 + K / 64 + 15) /
                            16 * 16;
    SharedBuffer qr[kCopies];
    (void)ub; (void)qu;
    for (int c = 0; c < kCopies; ++c) {
      SharedBuffer& dst = qr[c];
      dst = mc->make_shared_buffer(rrb * N);
      auto st = mc->make_command_stream();
      { auto enc = st.begin_compute();
        enc.set_function(f_pack);
        enc.set_buffer(0, w[c]); enc.set_buffer(1, dst);
        enc.set_constant(2, K); enc.set_constant(3, N);
        enc.dispatch({(unsigned)(K / 256), (unsigned)N, 1}, {1, 64, 1});
      }
      ASSERT_TRUE(st.commit().wait_ok());
    }
    SharedBuffer x = mc->make_shared_buffer((std::size_t)16 * K * 2);
    {
      auto* h = (__fp16*)x.contents();
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (int i = 0; i < 16 * K; ++i) { h[i] = (__fp16)nd(rng); }
    }
    SharedBuffer y[4];
    for (auto& b : y) { b = mc->make_shared_buffer((std::size_t)16 * N * 2); }
    auto stream = mc->make_command_stream();
    auto timed = [&](auto&& one) {
      for (int rep = 0; rep < 3; ++rep) {
        { auto enc = stream.begin_compute();
          for (int i = 0; i < kIters; ++i) { one(enc, i % kCopies); } }
        stream.commit().wait();
      }
      const auto t0 = std::chrono::steady_clock::now();
      { auto enc = stream.begin_compute();
        for (int i = 0; i < kIters; ++i) { one(enc, i % kCopies); } }
      stream.commit().wait();
      return std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - t0).count() / kIters;
    };
    for (int R : {1, 2, 4, 8, 16}) {
      const int ri = R <= 1 ? 0 : R <= 2 ? 1 : R <= 4 ? 2 : 3;
      const char* rr[4] = {"1", "2", "4", "8"};
      auto f_mg = lib.function(std::string("mg_gemv") + rr[ri], fc);
      ASSERT_TRUE(f_mg.valid());
      if (R > 8) {
        auto f_nax = mx ? nax.function("qmv_nax_w4g32_s8_r16")
                        : metal_compute::ComputeFunction{};
        if (f_nax.valid()) {
          const double t = timed([&](metal_compute::ComputeEncoder& enc,
                                     int c) {
            enc.set_function(f_nax);
            enc.set_buffer(0, aw[c]); enc.set_buffer(1, as[c]);
            enc.set_buffer(2, abuf[c]); enc.set_buffer(3, x);
            enc.set_buffer(4, y[2]);
            enc.set_constant(5, K); enc.set_constant(6, N);
            enc.set_constant(7, R);
            enc.dispatch({256u, (unsigned)((N + 31) / 32), 1}, {256u, 1, 1});
          });
          std::printf("[muse-kb] %-4s R%d nax s8 r16 %7.1f us\n", sh.name, R,
                      t);
        }
      }
      const double t_mg = R > 8 ? 0.0 : timed(
          [&](metal_compute::ComputeEncoder& enc,
                                    int c) {
        const float one = 1.0f, zero = 0.0f;
        enc.set_function(f_mg);
        enc.set_buffer(0, w[c]); enc.set_buffer(1, tab);
        enc.set_buffer(2, x); enc.set_buffer(3, y[0]);
        enc.set_constant(4, 12u); enc.set_constant(5, K);
        enc.set_constant(6, N); enc.set_constant(7, R);
        enc.set_constant(8, K); enc.set_constant(9, N);
        enc.set_constant(10, one); enc.set_constant(11, zero);
        enc.dispatch({32, (unsigned)(((N + 15) / 16) * 4), 1}, {32, 4, 1});
      });
      const double t_aff = R > 8 ? 0.0 : timed(
          [&](metal_compute::ComputeEncoder& enc,
                                     int c) {
        for (int m = 0; m < R; ++m) {
          enc.set_function(f_aff);
          enc.set_buffer(0, aw[c]); enc.set_buffer(1, as[c]);
          enc.set_buffer(2, abuf[c]);
          enc.set_buffer(3, x, (std::size_t)m * K * 2);
          enc.set_buffer(4, y[1], (std::size_t)m * N * 2);
          enc.set_constant(5, K); enc.set_constant(6, N);
          enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
        }
      });
      double t_ks = -1.0;
      const char* ks_best = "";
      for (const char* kn : R > 8 ? std::initializer_list<const char*>{}
                            : std::initializer_list<const char*>{
                             "affine_qmv_ks1_w4g32", "affine_qmv_ks1k4_w4g32",
                             "affine_qmv_ks2_w4g32", "affine_qmv_ks4_w4g32",
                             "affine_qmv_ks4k4_w4g32"}) {
        const int M = std::strstr(kn, "ks1") ? 1 : std::strstr(kn, "ks2")
            ? 2 : 4;
        const int KP = std::strstr(kn, "k4_") ? 4 : 2;
        if (M > R && M != 1 && !(M == 4 && R > 2)) { continue; }
        if (R >= 4 && M < 4 && R > 2) { if (M == 1) { continue; } }
        auto f = qmv.function(kn);
        if (!f.valid()) { continue; }
        const double t = timed([&](metal_compute::ComputeEncoder& enc,
                                   int c) {
          enc.set_function(f);
          enc.set_buffer(0, aw[c]); enc.set_buffer(1, as[c]);
          enc.set_buffer(2, abuf[c]); enc.set_buffer(3, x);
          enc.set_buffer(4, y[1]);
          enc.set_constant(5, K); enc.set_constant(6, N);
          enc.set_constant(7, R);
          enc.dispatch({32u * KP, (unsigned)(N / 4),
                        (unsigned)((R + M - 1) / M)}, {32u * KP, 1, 1});
        });
        if (t_ks < 0 || t < t_ks) { t_ks = t; ks_best = kn; }
      }
      std::printf("[muse-kb] %-4s R%d ks best %s %7.1f us %6.0f GB/s\n",
                  sh.name, R, ks_best, t_ks, ab / t_ks / 1e3);
      struct V { int M, NR; const char* ku; };
      const V vs[] = {{1, 4, "2_u2"}, {2, 4, "2_u2"}, {4, 2, "2_u2"}};
      for (const V& v : vs) {
        const int M = v.M, NR = v.NR;
        if (M > 2 * R || (M < R && M < 4)) { continue; }
        {
          const char* ku = v.ku;
          const int KP = ku[0] - '0';
          const std::string nm = "mg_q4u_m" + std::to_string(M) + "_n" +
                                 std::to_string(NR) + "_k" + ku;
          auto f = lib.function(nm);
          ASSERT_TRUE(f.valid());
          const double t = timed([&](metal_compute::ComputeEncoder& enc,
                                     int c) {
            const float one = 1.0f, zero = 0.0f;
            enc.set_function(f);
            enc.set_buffer(0, qr[c]); enc.set_buffer(1, qr[c]);
            enc.set_buffer(2, x); enc.set_buffer(3, y[3]);
            enc.set_constant(4, K); enc.set_constant(5, N);
            enc.set_constant(6, R); enc.set_constant(7, K);
            enc.set_constant(8, N); enc.set_constant(9, one);
            enc.set_constant(10, zero);
            enc.dispatch({32u * KP, (unsigned)(N / NR),
                          (unsigned)((R + M - 1) / M)}, {32u * KP, 1, 1});
          });
          const auto* p = (const __fp16*)y[0].contents();
          const auto* q = (const __fp16*)y[3].contents();
          double d = 0, n = 0;
          for (int i = 0; i < R * N; ++i) {
            d += ((double)p[i] - q[i]) * ((double)p[i] - q[i]);
            n += (double)p[i] * p[i];
          }
          std::printf("[muse-kb] %-4s R%d %-22s %7.1f us %6.0f GB/s "
                      "(rel %.1e)\n", sh.name, R, nm.c_str() + 7, t,
                      rrb * N / t / 1e3, std::sqrt(d / std::max(n, 1e-30)));
        }
      }
      double t_nax = -1.0;
      int sk_best = 0;
      if (mx && nax.valid() && R <= 8) {
        for (int sk : {1, 2, 4, 8}) {
          auto f_nax = nax.function("qmv_nax_w4g32_s" + std::to_string(sk));
          if (!f_nax.valid()) { continue; }
          const double t = timed([&](metal_compute::ComputeEncoder& enc,
                                     int c) {
            enc.set_function(f_nax);
            enc.set_buffer(0, aw[c]); enc.set_buffer(1, as[c]);
            enc.set_buffer(2, abuf[c]); enc.set_buffer(3, x);
            enc.set_buffer(4, y[2]);
            enc.set_constant(5, K); enc.set_constant(6, N);
            enc.set_constant(7, R);
            enc.dispatch({32u * sk, (unsigned)((N + 31) / 32), 1},
                         {32u * sk, 1, 1});
          });
          if (t_nax < 0 || t < t_nax) { t_nax = t; sk_best = sk; }
        }
      }
      // q4u on the matrix units (the verify's kernel), at every split
      if (mx && nax.valid()) {
        double tb = -1.0;
        int skb = 0;
        const char* vn[] = {"q4u", "q4w"};
        for (int code : {8, 16, 108, 116}) {
          int sk = code % 100;
          const char* vname = vn[code / 100];
          auto f = nax.function(std::string("qmv_nax_") + vname + "_s" +
                                std::to_string(sk) + (R > 8 ? "_r16" : ""));
          if (!f.valid()) { continue; }
          const double t = timed([&](metal_compute::ComputeEncoder& enc,
                                     int c) {
            const float one = 1.0f, zero = 0.0f;
            enc.set_function(f);
            enc.set_buffer(0, qr[c]); enc.set_buffer(1, qr[c]);
            enc.set_buffer(2, qr[c]); enc.set_buffer(3, x);
            enc.set_buffer(4, y[3]);
            enc.set_constant(5, K); enc.set_constant(6, N);
            enc.set_constant(7, R); enc.set_constant(8, one);
            enc.set_constant(9, zero);
            enc.dispatch({32u * sk, (unsigned)((N + 31) / 32), 1},
                         {32u * sk, 1, 1});
          });
          std::printf("[muse-kb] %-4s R%d nax %-5s s%-2d %7.1f us %6.0f "
                      "GB/s (rel %.1e)\n", sh.name, R, vname,
                      sk, t, rrb * N / t / 1e3, R <= 8 ? rel_(y[0], y[3], R * N)
                      : 0.0);
          if (tb < 0 || t < tb) { tb = t; skb = sk; }
        }
        (void)skb;
      }
      // the three agree (copy kIters % kCopies - 1 ran last)
      auto rel = [&](const SharedBuffer& a, const SharedBuffer& b) {
        const auto* p = (const __fp16*)a.contents();
        const auto* q = (const __fp16*)b.contents();
        double d = 0, n = 0;
        for (int i = 0; i < R * N; ++i) {
          d += ((double)p[i] - q[i]) * ((double)p[i] - q[i]);
          n += (double)p[i] * p[i];
        }
        return std::sqrt(d / std::max(n, 1e-30));
      };
      std::printf("[muse-kb] %-4s %5dx%-5d R%d  mg %7.1f us %6.0f GB/s | "
                  "affine %7.1f us %6.0f GB/s (rel %.1e) | nax s%d "
                  "%7.1f us %6.0f GB/s (rel %.1e)\n",
                  sh.name, N, K, R, t_mg, qb / t_mg / 1e3, t_aff,
                  ab / t_aff / 1e3 * R, rel(y[0], y[1]), sk_best, t_nax,
                  t_nax > 0 ? ab / t_nax / 1e3 : 0.0,
                  t_nax > 0 ? rel(y[0], y[2]) : 0.0);
    }
  }
}

// A coding answer through the manager as text-chat loads it (the DFlash 2
// drafter beside the model, kMtpDir), the template's prompt, greedy: the
// plain decode, then DFlash 2 at the measured block and at fixed blocks,
// each against the plain tokens.
//   VPIPE_MUSE_GLIMMER_CODE_BENCH=<max new tokens>
//   VPIPE_MUSE_GLIMMER_CODE_PROMPT   one prompt of your own
//   VPIPE_MUSE_GLIMMER_CODE_BLOCKS   "0,4,8,16" (0: the measured block)
// The drafter is VPIPE_MUSE_GLIMMER_DRAFTER (its file).
TEST(muse_glimmer, coding_bench)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* dp = env_("VPIPE_MUSE_GLIMMER_DRAFTER");
  const char* bn = env_("VPIPE_MUSE_GLIMMER_CODE_BENCH");
  if (!mp || !dp || !bn) { return; }
  const int N = std::max(16, std::atoi(bn));
  Session sess;
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  if (!mgr) { return; }
  genai::LoadSpec spec;
  spec.hf_dir = mp;
  spec.page_tokens = 256;
  spec.max_pages = 64;
  bag::set_text(spec.extra, genai::load_spec::kMtpDir, dp);
  auto lm = mgr->load(spec);
  ASSERT_TRUE(lm != nullptr && lm->valid());
  if (!lm) { return; }
  ASSERT_TRUE(lm->spec_decode_available());
  const auto tpl = genai::make_chat_template(lm->config(), lm->tokenizer(),
                                             std::nullopt,
                                             std::string_view());
  ASSERT_TRUE(tpl != nullptr);
  if (!tpl) { return; }
  std::vector<std::string> prompts = {
      "Write a Python class LRUCache with O(1) get and put, using a "
      "dict and a doubly linked list. Include type hints, docstrings and "
      "a few unit tests with unittest.",
      "Implement an iterative quicksort in C++17 over std::vector<int> "
      "with median-of-three pivots and an insertion sort for small "
      "ranges, and a main() that checks it against std::sort on random "
      "input.",
      "Write a TypeScript function debounce<T extends (...args: any[]) "
      "=> void>(fn: T, wait: number) that returns a debounced function "
      "with cancel() and flush() methods, plus Jest tests.",
  };
  if (const char* p = env_("VPIPE_MUSE_GLIMMER_CODE_PROMPT")) {
    prompts = {p};
  }
  std::vector<int> blocks = {0, 4, 8, 16};
  if (const char* b = env_("VPIPE_MUSE_GLIMMER_CODE_BLOCKS")) {
    blocks.clear();
    std::string s = b;
    for (std::size_t at = 0; at <= s.size();) {
      std::size_t e = s.find(',', at);
      if (e == std::string::npos) { e = s.size(); }
      blocks.push_back(std::atoi(s.substr(at, e - at).c_str()));
      at = e + 1;
    }
  }
  auto secs = [](auto a, auto b) {
    return std::chrono::duration<double>(b - a).count();
  };
  const std::function<bool(std::int32_t)> is_stop =
      [&](std::int32_t t) { return tpl->is_stop_token(t); };
  genai::SamplerParams greedy;
  greedy.temperature = 0.0f;
  auto render = [&](const std::string& p) {
    std::vector<std::int32_t> ids;
    (void)tpl->render_reasoning_system_turn(&ids);
    tpl->render_user_turn(p, true, &ids);
    (void)tpl->render_generation_prompt(&ids);
    return ids;
  };
  {   // a warm-up: pipelines, scratch, the measured block's first rounds
    auto ctx = lm->make_context();
    const std::vector<std::int32_t> ids = render(prompts[0]);
    const std::int32_t t = lm->prefill(ctx, ids);
    (void)lm->spec_generate(ctx, t, 64, greedy, is_stop, nullptr);
  }
  for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
    const std::vector<std::int32_t> ids = render(prompts[pi]);
    std::vector<std::int32_t> want;
    double pf_s = 0.0, dec_s = 0.0;
    {
      auto ctx = lm->make_context();
      const auto a = std::chrono::steady_clock::now();
      std::int32_t t = lm->prefill(ctx, ids);
      const auto b = std::chrono::steady_clock::now();
      while (t >= 0 && (int)want.size() < N && !tpl->is_stop_token(t)) {
        want.push_back(t);
        t = lm->next_token(ctx);
      }
      pf_s = secs(a, b);
      dec_s = secs(b, std::chrono::steady_clock::now());
    }
    std::printf("[muse.code] prompt %zu: %zu tokens, prefill %.1f ms; "
                "plain %zu tokens, %.2f ms a token (%.1f tok/s)\n", pi,
                ids.size(), pf_s * 1e3, want.size(),
                dec_s * 1e3 / std::max<std::size_t>(want.size(), 1),
                want.size() / dec_s);
    for (int block : blocks) {
      auto ctx = lm->make_context();
      const std::int32_t first = lm->prefill(ctx, ids);
      std::vector<std::int32_t> got;
      const std::function<bool(std::span<const std::int32_t>)> on =
          [&](std::span<const std::int32_t> t) {
            got.insert(got.end(), t.begin(), t.end());
            return true;
          };
      genai::SpecDecodeResult r;
      int produced = 0;
      bool hit = false;
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(lm->spec_generate(ctx, first, N, greedy, is_stop, on,
                                    &produced, &hit, ids, block, &r));
      const double all = secs(t0, std::chrono::steady_clock::now());
      int same = 0;
      while (same < (int)std::min(got.size(), want.size()) &&
             got[(std::size_t)same] == want[(std::size_t)same]) {
        ++same;
      }
      std::printf("[muse.code]   dflash block %d: %d tokens in %ld rounds "
                  "(%.2f a round), %.1f tok/s, %.2f ms a round; the first "
                  "%d the plain's\n", block, produced, r.rounds,
                  r.rounds > 0 ? (double)produced / r.rounds : 0.0,
                  produced / all, all * 1e3 / std::max<long>(r.rounds, 1),
                  same);
    }
  }
}

// VPIPE_MUSE_GLIMMER_VIS_BENCH=1: the tower's rate -- a picture at the
// bound (4096 tokens, 1792 x 1792) and a 32-frame clip at a pair's bound
// (256 tokens, 896 x 896), warm, the TFLOP the encode counted over its
// wall time. Env VPIPE_MUSE_GLIMMER_MMPROJ.
TEST(muse_glimmer, vision_bench)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_MMPROJ");
  if (!mp || !env_("VPIPE_MUSE_GLIMMER_VIS_BENCH")) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (!mc) { return; }
  auto tw = genai::MetalMuseGlimmerVisionEncoder::load(
      genai::WeightSet::open(mp, nullptr), mp, mc, nullptr);
  ASSERT_TRUE(tw != nullptr);
  if (!tw) { return; }
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  auto run = [&](const char* what, int T, int h, int w) {
    std::vector<float> px((std::size_t)std::max(T, 1) * 3 * h * w);
    for (auto& v : px) { v = u(rng); }
    for (int pass = 0; pass < 3; ++pass) {
      const std::uint64_t f0 = tw->flops_counted();
      const auto t0 = std::chrono::steady_clock::now();
      int groups = 0;
      const auto r = T == 0
          ? tw->encode_normalized(px.data(), h, w)
          : tw->encode_video_normalized(px.data(), T, h, w, nullptr,
                                        nullptr, &groups);
      const double s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0).count();
      const double tf = (tw->flops_counted() - f0) / 1e12;
      if (pass > 0) {
        std::printf("[muse] tower %s: %d tokens in %.1f ms, %.3f TFLOP, "
                    "%.2f TFLOP/s\n", what, r.n_tokens, s * 1e3, tf,
                    tf / s);
      }
    }
  };
  run("picture 1792x1792", 0, 1792, 1792);
  run("picture 896x896", 0, 896, 896);
  run("video 32 frames 896x896", 32, 896, 896);
}

// The FLOP meter on the LM: a prefill and decode steps, each forward's
// FLOPs counted == the shapes' (the linears at 2 rows N K, the attention
// at the pairs each row reads: a sliding layer's window, a global
// layer's prefix, the head at the logits' rows) == what the meter
// credited. Env VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH.
TEST(muse_glimmer, the_meter_credits_what_the_model_counts)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  if (!mp) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (!mc) { return; }
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const auto& c = m->config();
  auto g = genai::GgufFile::open(genai::find_gguf_in_dir(mp));
  ASSERT_TRUE(g.has_value());
  if (!g) { return; }
  // the linears' N K from the file's tensor shapes
  long long lin = 0;
  for (const auto& t : g->tensors()) {
    const std::string& n = t.name;
    if (n.rfind("blk.", 0) != 0 || n.size() < 7 ||
        n.compare(n.size() - 7, 7, ".weight") != 0 || t.dims.size() != 2) {
      continue;
    }
    if (n.find("norm") != std::string::npos) { continue; }
    lin += (long long)t.dims[0] * t.dims[1];
  }
  const genai::GgufFile::Tensor* out = g->tensor("output.weight");
  if (out == nullptr) { out = g->tensor("token_embd.weight"); }
  ASSERT_TRUE(out != nullptr);
  if (!out) { return; }
  const long long head = (long long)out->dims[0] * out->dims[1];
  int n_slide = 0;
  for (bool sl : c.sliding) { n_slide += sl ? 1 : 0; }
  const int n_layers = (int)c.sliding.size();
  auto want = [&](long long p0, int rows, int nlog) {
    long long ps = 0, pg = 0;
    for (int r = 0; r < rows; ++r) {
      pg += p0 + r + 1;
      ps += std::min<long long>(p0 + r + 1, c.window);
    }
    return 2LL * rows * lin + 2LL * nlog * head +
           4LL * c.n_heads * c.head_dim *
               (ps * n_slide + pg * (n_layers - n_slide));
  };
  auto* cm = m->context_manager();
  const genai::ContextId cid = cm->acquire_root();
  std::vector<std::int32_t> ids(2600);   // past the window
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids[i] = (std::int32_t)(1000 + (i * 7919) % 50000);
  }
  const std::uint64_t base = perf_flops::totals(perf_flops::kGpu).flops;
  const std::uint64_t f0 = m->flops_counted();
  std::vector<float> lg;
  ASSERT_TRUE(m->prefill(cid, ids, nullptr, &lg));
  long long expect = 0;
  for (int p0 = 0; p0 < (int)ids.size();
       p0 += genai::MetalMuseGlimmerModel::kPieceRows) {
    const int rows = std::min<int>(genai::MetalMuseGlimmerModel::kPieceRows,
                                   (int)ids.size() - p0);
    expect += want(p0, rows, p0 + rows == (int)ids.size() ? 1 : 0);
  }
  std::int32_t t = 1000;
  for (int k = 0; k < 4; ++k) {
    const genai::MetalMuseGlimmerModel::Segment sg{cid, 0, 1};
    ASSERT_TRUE(m->forward({&sg, 1}, {&t, 1}, nullptr, 0, &lg));
    expect += want((long long)ids.size() + k, 1, 1);
  }
  const std::uint64_t counted = m->flops_counted() - f0;
  const std::uint64_t credited = credited_since_(base, counted);
  std::printf("[muse] meter: %.6f TFLOP counted, %.6f from the shapes, "
              "%.6f credited\n", counted / 1e12, expect / 1e12,
              credited / 1e12);
  EXPECT_TRUE(counted == (std::uint64_t)expect);
  EXPECT_TRUE(credited == counted);
  cm->release(cid);
}

// The weights' plan: the model holds what held_bytes() says off the file
// (the Q4_K projections as q4u, the rest as stored) and the plan books
// that, the tower beside it; the drafter (w8 in memory) within what the
// plan books for its file.
TEST(muse_glimmer, the_plan_books_what_the_weights_hold)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  if (!mp) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto g = genai::GgufFile::open(mp);
  ASSERT_TRUE(g.has_value());
  if (!g) { return; }
  const std::size_t want = genai::MetalMuseGlimmerModel::held_bytes(*g);
  g.reset();
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const std::size_t booked = model_memory::dir_weights_bytes(mp);
  const std::string mm =
      genai::MetalMuseGlimmerVisionEncoder::find_mmproj(mp);
  const std::size_t tower =
      mm.empty() ? 0 : genai::MetalMuseGlimmerVisionEncoder::weight_bytes(mm);
  std::printf("[muse] weights held %.1f MB, held_bytes %.1f MB, the plan "
              "%.1f MB (tower %.1f MB)\n", m->weight_bytes() / 1048576.0,
              want / 1048576.0, booked / 1048576.0, tower / 1048576.0);
  EXPECT_TRUE(m->weight_bytes() <= want);
  EXPECT_TRUE(want - m->weight_bytes() < ((std::size_t)1 << 20));
  EXPECT_TRUE(booked >= want + tower);
  // (the drafter's file is booked at its bf16 decode: the bound for any
  // loader of a dflash GGUF -- Qwen's takes the stage's draft bits --
  // where Muse holds it w8)
  if (const char* dp = env_("VPIPE_MUSE_GLIMMER_DRAFTER")) {
    genai::MetalMuseGlimmerModelExec ex(mp, mc, 256, 0, &sess, dp);
    ASSERT_TRUE(ex.valid());
    const genai::MetalDFlashDrafter* d =
        ex.model() != nullptr ? ex.model()->drafter() : nullptr;
    ASSERT_TRUE(d != nullptr);
    if (d == nullptr) { return; }
    const std::size_t dbook = model_memory::dir_weights_bytes(dp);
    std::printf("[muse] drafter held %.1f MB, the plan %.1f MB\n",
                d->resident_bytes() / 1048576.0, dbook / 1048576.0);
    EXPECT_TRUE(d->resident_bytes() <= dbook);
  }
}

// Batched DFlash 2 rounds (spec_round_batch: every turn's drafts in one
// drafter forward, every turn's rows in one verify of up to kVerifyRows
// rows, context copy where a turn's tail occurred before) against each
// context decoded alone: token for token. The prompts are random tokens
// with a block repeated, so the model copies and the copy path runs.
// VPIPE_MUSE_GLIMMER_BATCH_N contexts (3), _TOKENS (128).
TEST(muse_glimmer, batched_rounds_keep_each_contexts_tokens)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* dp = env_("VPIPE_MUSE_GLIMMER_DRAFTER");
  if (!mp || !dp) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  genai::MetalMuseGlimmerModelExec ex(mp, mc, 512, 0, &sess, dp);
  ASSERT_TRUE(ex.valid());
  if (!ex.valid()) { return; }
  // a cache per conversation, as multi-chat keeps them: every turn's
  // block then drafts in one forward (VPIPE_DFLASH_DRAFT_MANY=0 the A/B)
  ex.set_drafter_contexts(8);
  int B = 3, N = 128;
  if (const char* e = env_("VPIPE_MUSE_GLIMMER_BATCH_N")) {
    B = std::clamp(std::atoi(e), 1, 16);
  }
  if (const char* e = env_("VPIPE_MUSE_GLIMMER_BATCH_TOKENS")) {
    N = std::max(8, std::atoi(e));
  }
  std::mt19937 rng(77);
  std::uniform_int_distribution<int> tok(1000, 60000);
  std::vector<std::vector<std::int32_t>> prompts((std::size_t)B);
  for (int b = 0; b < B; ++b) {
    std::vector<std::int32_t> blk(96 + 32 * b);
    for (auto& v : blk) { v = tok(rng); }
    auto& p = prompts[(std::size_t)b];
    p = blk;
    p.insert(p.end(), blk.begin(), blk.begin() + (std::ptrdiff_t)
                                       (blk.size() / 2));
  }
  // each alone
  std::vector<std::vector<std::int32_t>> plain((std::size_t)B);
  for (int b = 0; b < B; ++b) {
    const genai::ContextId c{300u + (unsigned)b};
    std::int32_t t = ex.prefill(c, prompts[(std::size_t)b]);
    ASSERT_TRUE(t >= 0);
    auto& o = plain[(std::size_t)b];
    o.push_back(t);
    while ((int)o.size() < N) {
      t = ex.decode_one(c, t);
      o.push_back(t);
    }
    ex.release_context(c);
  }
  // together, in rounds
  std::vector<genai::ContextId> cx((std::size_t)B);
  std::vector<std::vector<std::int32_t>> got((std::size_t)B);
  std::vector<std::vector<std::int32_t>> hist((std::size_t)B);
  for (int b = 0; b < B; ++b) {
    cx[(std::size_t)b] = genai::ContextId{400u + (unsigned)b};
    const std::int32_t t = ex.prefill(cx[(std::size_t)b],
                                      prompts[(std::size_t)b]);
    ASSERT_TRUE(t >= 0);
    got[(std::size_t)b].push_back(t);
    hist[(std::size_t)b] = prompts[(std::size_t)b];
  }
  int rounds = 0;
  long toks = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    std::vector<genai::LmSpecTurn> turns;
    std::vector<int> who;
    for (int b = 0; b < B; ++b) {
      const auto& o = got[(std::size_t)b];
      if ((int)o.size() >= N) { continue; }
      genai::LmSpecTurn u;
      u.ctx = cx[(std::size_t)b];
      u.anchor = o.back();
      u.history = hist[(std::size_t)b];
      u.max_tokens = N - (int)o.size() + 1;
      turns.push_back(std::move(u));
      who.push_back(b);
    }
    if (turns.empty()) { break; }
    ASSERT_TRUE(ex.spec_round_batch(turns.data(), (int)turns.size(),
                                    nullptr, 0));
    ++rounds;
    for (std::size_t i = 0; i < turns.size(); ++i) {
      const auto& u = turns[i];
      auto& o = got[(std::size_t)who[i]];
      auto& h = hist[(std::size_t)who[i]];
      ASSERT_TRUE(u.ran && !u.kept.empty());
      h.insert(h.end(), u.kept.begin(), u.kept.end());
      o.insert(o.end(), u.kept.begin() + 1, u.kept.end());
      o.push_back(u.next);
      toks += (long)u.kept.size();
    }
  }
  const double s = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0).count();
  int same = 0;
  for (int b = 0; b < B; ++b) {
    auto& o = got[(std::size_t)b];
    o.resize((std::size_t)N);
    const auto& p = plain[(std::size_t)b];
    int k = 0;
    while (k < N && o[(std::size_t)k] == p[(std::size_t)k]) { ++k; }
    if (k == N) {
      ++same;
    } else {
      std::printf("[muse] context %d differs at token %d\n", b, k);
    }
    ex.release_context(cx[(std::size_t)b]);
  }
  std::printf("[muse] %d contexts x %d tokens: %d rounds, %.2f tokens a "
              "round, %.0f tok/s; %d of %d the plain decode's\n", B, N,
              rounds, (double)toks / std::max(rounds, 1),
              (double)toks / std::max(s, 1e-9), same, B);
  EXPECT_TRUE(same == B);
}

// The Q6_K rows on the matrix units (qmv_nax_q6k_*: GGUF's blocks read in
// place) against ggml's own dequant in f64, at every split and row count
// a forward uses; every row the same bits alone as among 16, and the f32
// head form's scale and cap. Rows of 5 blocks (1050 bytes) put every
// other row 2 bytes off a word, as the 210-byte blocks do inside a row.
TEST(muse_glimmer, q6k_rows_match_f64)
{
  Session sess;
  auto* mc = sess.services()->metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  using metal_compute::CommandStream;
  using metal_compute::ComputeEncoder;
  using metal_compute::SharedBuffer;
  auto lib = mc->load_library("qmv_nax_rows");
  ASSERT_TRUE(lib.valid());
  if (!lib.valid()) { return; }
  CommandStream st = mc->make_command_stream();
  std::mt19937 rng(5);
  for (const int K : {1024, 1280}) {
    const int N = 96, nb = K / 256;
    std::vector<std::uint8_t> w((std::size_t)N * nb * 210);
    for (auto& b : w) { b = (std::uint8_t)(rng() & 0xFF); }
    for (int r = 0; r < N * nb; ++r) {   // d: a small positive f16
      const _Float16 d = (_Float16)(0.0005f + 0.002f * (rng() % 1000) /
                                                  1000.0f);
      std::memcpy(&w[(std::size_t)r * 210 + 208], &d, 2);
    }
    std::vector<float> wd((std::size_t)N * K);
    ASSERT_TRUE(genai::ggml::decode(genai::ggml::kQ6_K, w.data(),
                                    (std::int64_t)N * K, wd.data()));
    const int R = 16;
    std::vector<_Float16> xh((std::size_t)R * K);
    for (auto& v : xh) {
      v = (_Float16)(((rng() >> 8) / 16777216.0 - 0.5) * 4.0);
    }
    SharedBuffer wb = mc->make_shared_buffer(w.size());
    std::memcpy(wb.contents(), w.data(), w.size());
    SharedBuffer x = mc->make_shared_buffer(xh.size() * 2);
    std::memcpy(x.contents(), xh.data(), xh.size() * 2);
    SharedBuffer y = mc->make_shared_buffer((std::size_t)R * N * 4);
    SharedBuffer y1 = mc->make_shared_buffer((std::size_t)N * 4);
    auto run = [&](const std::string& nm, const SharedBuffer& out,
                   std::size_t xoff, int rows, float sc, float cap,
                   int sk) {
      auto fn = lib.function(nm);
      ASSERT_TRUE(fn.valid());
      if (!fn.valid()) { return; }
      std::memset(out.contents(), 0xFF, out.byte_size());
      {
        ComputeEncoder enc = st.begin_compute();
        enc.set_function(fn);
        enc.set_buffer(0, wb);
        enc.set_buffer(3, x, xoff);
        enc.set_buffer(4, out);
        enc.set_constant(5, K);
        enc.set_constant(6, N);
        enc.set_constant(7, rows);
        enc.set_constant(8, sc);
        enc.set_constant(9, cap);
        const unsigned t = 32u * (unsigned)sk;
        enc.dispatch({t, (unsigned)((N + 31) / 32), 1}, {t, 1, 1});
      }
      EXPECT_TRUE(st.commit().wait_ok());
    };
    for (const int sk : {1, 2, 4, 8, 16}) {
      for (const bool f32 : {false, true}) {
        const float sc = f32 ? 0.5f : 1.0f, cap = f32 ? 3.0f : 0.0f;
        for (const int rows : {1, 3, 8, 9, 16}) {
          const std::string nm = "qmv_nax_q6k_s" + std::to_string(sk) +
                                 (rows > 8 ? "_r16" : "") +
                                 (f32 ? "_f32" : "");
          run(nm, y, 0, rows, sc, cap, sk);
          double e2 = 0.0, r2 = 0.0;
          int alone_off = 0;
          for (int m = 0; m < rows; ++m) {
            // the same row alone, at the one-row kernel
            run("qmv_nax_q6k_s" + std::to_string(sk) + (f32 ? "_f32" : ""),
                y1, (std::size_t)m * K * 2, 1, sc, cap, sk);
            for (int n = 0; n < N; ++n) {
              double ref = 0.0;
              for (int k = 0; k < K; ++k) {
                ref += (double)xh[(std::size_t)m * K + k] *
                       (double)wd[(std::size_t)n * K + k];
              }
              if (f32) { ref = cap * std::tanh(ref * sc / cap); }
              double got, one;
              if (f32) {
                got = ((const float*)y.contents())[(std::size_t)m * N + n];
                one = ((const float*)y1.contents())[n];
              } else {
                got = (double)((const _Float16*)
                                   y.contents())[(std::size_t)m * N + n];
                one = (double)((const _Float16*)y1.contents())[n];
              }
              alone_off += got != one;
              e2 += (got - ref) * (got - ref);
              r2 += ref * ref;
            }
          }
          const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
          if (rel > 2e-3 || alone_off != 0) {
            std::printf("[q6k] K %d sk %d rows %d f32 %d: rel %.2e, %d "
                        "differ alone\n", K, sk, rows, (int)f32, rel,
                        alone_off);
          }
          EXPECT_TRUE(rel < 2e-3);
          EXPECT_TRUE(alone_off == 0);
        }
      }
    }
  }
}

// WOULD A DRAFT TREE KEEP MORE? (a study, VPIPE_MUSE_GLIMMER_TREE_SIM=1)
// At every position of a greedy decode the drafter drafts a block of 16;
// its 16 candidates a position and selector inputs are read back, and
// against the true continuation (the greedy decode itself) two drafts
// are scored: the CHAIN the selector walks (what a round verifies now)
// and a TREE grown best first by path probability -- each child's share
// the softmax of its position's 16 selector scores given ITS parent --
// to a budget of rows. A round keeps the drafts the truth walks into it,
// plus the target's own next token. _TREE_SIM_TOKENS a prompt (192).
TEST(muse_glimmer, draft_tree_study)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* dp = env_("VPIPE_MUSE_GLIMMER_DRAFTER");
  if (!mp || !dp || !env_("VPIPE_MUSE_GLIMMER_TREE_SIM")) { return; }
  int N = 192;
  if (const char* e = env_("VPIPE_MUSE_GLIMMER_TREE_SIM_TOKENS")) {
    N = std::max(32, std::atoi(e));
  }
  const std::vector<std::string> asks = {
      "Write a Python class LRUCache with O(1) get and put, using a "
      "dict and a doubly linked list. Include type hints, docstrings and "
      "a few unit tests with unittest.",
      "Implement an iterative quicksort in C++17 over std::vector<int> "
      "with median-of-three pivots and an insertion sort for small "
      "ranges, and a main() that checks it against std::sort on random "
      "input.",
      "Explain in a few paragraphs how a hash map handles collisions, "
      "comparing chaining with open addressing.",
  };
  std::vector<std::vector<std::int32_t>> prompts;
  {
    Session s0;
    genai::LoadSpec spec;
    spec.hf_dir = mp;
    auto lm = s0.generative_model_manager()->load(spec);
    ASSERT_TRUE(lm != nullptr && lm->valid());
    if (!lm) { return; }
    const auto tpl = genai::make_chat_template(
        lm->config(), lm->tokenizer(), std::nullopt, std::string_view());
    for (const auto& a : asks) {
      std::vector<std::int32_t> ids;
      (void)tpl->render_reasoning_system_turn(&ids);
      tpl->render_user_turn(a, true, &ids);
      (void)tpl->render_generation_prompt(&ids);
      prompts.push_back(std::move(ids));
    }
  }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  genai::MetalMuseGlimmerModelExec ex(mp, mc, 512, 0, &sess, dp);
  ASSERT_TRUE(ex.valid());
  if (!ex.valid()) { return; }
  auto* model = ex.model();
  auto* dfl = model->drafter();
  ASSERT_TRUE(dfl != nullptr && dfl->config().v2());
  if (dfl == nullptr || !dfl->config().v2()) { return; }
  const int L = std::min(16, dfl->config().block_size), R = L - 1;
  const int rank = dfl->config().selector_rank;
  const int K = 16;
  auto bf = [](std::uint16_t u) {
    const std::uint32_t w = (std::uint32_t)u << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
  };
  const auto* pred = (const std::uint16_t*)
      dfl->predecessor_codebook().contents();
  const auto* succ = (const std::uint16_t*)
      dfl->successor_codebook().contents();
  const std::vector<int> chains = {7, 15};
  const std::vector<int> budgets = {7, 15, 23, 31};
  std::vector<double> chain_kept(chains.size()), tree_kept(budgets.size());
  // rounds as decoding takes them: from the first position, each round
  // advancing by what it kept -- [config][rounds, tokens]
  std::vector<std::array<long, 2>> chain_walk(chains.size(), {0, 0}),
      tree_walk(budgets.size(), {0, 0});
  long evals = 0, sel_same = 0;
  for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
    const genai::ContextId c{600u + (unsigned)pi};
    std::vector<std::int32_t> T;
    std::int32_t t = ex.prefill(c, prompts[pi]);
    ASSERT_TRUE(t >= 0);
    const genai::ContextId mcid = ex.model_context(c);
    struct Cand { std::vector<float> val; std::vector<int> idx, draft;
                  std::vector<float> hp; };
    std::vector<Cand> at;
    T.push_back(t);
    while ((int)T.size() < N + R + 1) {
      Cand cd;
      std::vector<std::int32_t> d;
      ASSERT_TRUE(model->draft(mcid, T.back(), L, &d));
      const auto* cv = (const float*)dfl->last_cand_val().contents();
      const auto* ci = (const int*)dfl->last_cand_idx().contents();
      const auto* hh = (const std::uint16_t*)
          dfl->last_selector_hidden().contents();
      cd.val.assign(cv, cv + R * K);
      cd.idx.assign(ci, ci + R * K);
      cd.hp.resize((std::size_t)R * rank);
      for (int i = 0; i < R * rank; ++i) { cd.hp[(std::size_t)i] = bf(hh[i]); }
      cd.draft.assign(d.begin(), d.end());
      at.push_back(std::move(cd));
      T.push_back(ex.decode_one(c, T.back()));
    }
    ex.release_context(c);
    // children of parent token a at position p: shares over the 16
    auto shares = [&](const Cand& cd, int p, int a, float* sh) {
      float sc[16];
      float mx = -INFINITY;
      for (int k = 0; k < K; ++k) {
        const int b = cd.idx[(std::size_t)(p * K + k)];
        if (b < 0) { sc[k] = -INFINITY; continue; }
        float s = 0.0f;
        for (int r = 0; r < rank; ++r) {
          s += bf(pred[(std::size_t)a * rank + r]) *
               cd.hp[(std::size_t)p * rank + r] *
               bf(succ[(std::size_t)b * rank + r]);
        }
        sc[k] = cd.val[(std::size_t)(p * K + k)] + s;
        mx = std::max(mx, sc[k]);
      }
      float z = 0.0f;
      for (int k = 0; k < K; ++k) {
        sh[k] = std::isfinite(sc[k]) ? std::exp(sc[k] - mx) : 0.0f;
        z += sh[k];
      }
      for (int k = 0; k < K; ++k) { sh[k] /= z; }
    };
    // kept[config][s]: what a round anchored at position s keeps
    const int S = std::min(N, (int)T.size() - R);
    std::vector<std::vector<int>> ck(chains.size(), std::vector<int>(S)),
        tk(budgets.size(), std::vector<int>(S));
    for (int s = 0; s < S; ++s) {
      const Cand& cd = at[(std::size_t)s];
      const std::int32_t* truth = T.data() + s + 1;
      ++evals;
      // the selector's path, recomputed (a check of the scoring)
      {
        int a = T[(std::size_t)s], same = 1;
        for (int p = 0; p < R; ++p) {
          float sh[16];
          shares(cd, p, a, sh);
          const int k = (int)(std::max_element(sh, sh + K) - sh);
          a = cd.idx[(std::size_t)(p * K + k)];
          same = same && a == cd.draft[(std::size_t)p];
        }
        sel_same += same;
      }
      for (std::size_t ci = 0; ci < chains.size(); ++ci) {
        int k = 0;
        while (k < chains[ci] && cd.draft[(std::size_t)k] == truth[k]) { ++k; }
        chain_kept[ci] += k + 1;
        ck[ci][(std::size_t)s] = k + 1;
      }
      for (std::size_t bi = 0; bi < budgets.size(); ++bi) {
        struct Node { int tok, depth, parent; double prob; };
        std::vector<Node> tree;   // [0] the anchor
        tree.push_back({T[(std::size_t)s], -1, -1, 1.0});
        struct Pend { double prob; int tok, depth, parent; };
        auto cmp = [](const Pend& x, const Pend& y) { return x.prob < y.prob; };
        std::priority_queue<Pend, std::vector<Pend>, decltype(cmp)> q(cmp);
        auto expand = [&](int ni) {
          const Node& n = tree[(std::size_t)ni];
          const int p = n.depth + 1;
          if (p >= R) { return; }
          float sh[16];
          shares(cd, p, n.tok, sh);
          for (int k = 0; k < K; ++k) {
            const int b = cd.idx[(std::size_t)(p * K + k)];
            if (b >= 0) { q.push({n.prob * sh[k], b, p, ni}); }
          }
        };
        expand(0);
        while ((int)tree.size() - 1 < budgets[bi] && !q.empty()) {
          const Pend e = q.top();
          q.pop();
          tree.push_back({e.tok, e.depth, e.parent, e.prob});
          expand((int)tree.size() - 1);
        }
        int cur = 0, kept = 0;
        for (;;) {
          int nx = -1;
          for (std::size_t i = 1; i < tree.size(); ++i) {
            if (tree[i].parent == cur && tree[i].tok == truth[kept]) {
              nx = (int)i;
              break;
            }
          }
          if (nx < 0) { break; }
          cur = nx;
          ++kept;
        }
        tree_kept[bi] += kept + 1;
        tk[bi][(std::size_t)s] = kept + 1;
      }
    }
    auto walk = [&](const std::vector<int>& k, std::array<long, 2>& w) {
      for (int pos = 0; pos < S; pos += k[(std::size_t)pos]) {
        ++w[0];
        w[1] += std::min(k[(std::size_t)pos], S - pos);
      }
    };
    for (std::size_t ci = 0; ci < chains.size(); ++ci) {
      walk(ck[ci], chain_walk[ci]);
    }
    for (std::size_t bi = 0; bi < budgets.size(); ++bi) {
      walk(tk[bi], tree_walk[bi]);
    }
  }
  std::printf("[tree] %ld positions; the selector's path recomputed on the "
              "host %ld of %ld\n", evals, sel_same, evals);
  for (std::size_t ci = 0; ci < chains.size(); ++ci) {
    std::printf("[tree] chain of %2d drafts (%2d rows): %.3f tokens a "
                "round at every position, %.3f as decoding walks\n",
                chains[ci], chains[ci] + 1,
                chain_kept[ci] / std::max(evals, 1L),
                (double)chain_walk[ci][1] / std::max(chain_walk[ci][0], 1L));
  }
  for (std::size_t bi = 0; bi < budgets.size(); ++bi) {
    std::printf("[tree] tree of %2d nodes  (%2d rows): %.3f tokens a "
                "round at every position, %.3f as decoding walks\n",
                budgets[bi], budgets[bi] + 1,
                tree_kept[bi] / std::max(evals, 1L),
                (double)tree_walk[bi][1] / std::max(tree_walk[bi][0], 1L));
  }
  EXPECT_TRUE(evals > 0);
}

// DRAFT TREES keep the plain decode's tokens: a request spec-decoded in
// tree rounds (set_tree_rows) against the same request with no drafts
// (block 1: each round a plain step), greedy and sampled (the draws in
// the plain decode's order), on a code and a prose prompt, at 16 and 7
// rows. Env _TEST_MODEL_PATH + _DRAFTER; _TREE_TOKENS (160).
TEST(muse_glimmer, tree_rounds_keep_the_plain_tokens)
{
  const char* mp = env_("VPIPE_MUSE_GLIMMER_TEST_MODEL_PATH");
  const char* dp = env_("VPIPE_MUSE_GLIMMER_DRAFTER");
  if (!mp || !dp) { return; }
  int N = 160;
  if (const char* e = env_("VPIPE_MUSE_GLIMMER_TREE_TOKENS")) {
    N = std::max(16, std::atoi(e));
  }
  const std::vector<std::string> asks = {
      "Write a Python function that merges two sorted lists, with a "
      "docstring and three doctests.",
      "Describe a walk through a pine forest in early autumn, in two "
      "paragraphs.",
  };
  std::vector<std::vector<std::int32_t>> prompts;
  std::vector<std::int32_t> stops;
  {
    Session s0;
    genai::LoadSpec spec;
    spec.hf_dir = mp;
    auto lm = s0.generative_model_manager()->load(spec);
    ASSERT_TRUE(lm != nullptr && lm->valid());
    if (!lm) { return; }
    const auto tpl = genai::make_chat_template(
        lm->config(), lm->tokenizer(), std::nullopt, std::string_view());
    for (const auto& a : asks) {
      std::vector<std::int32_t> ids;
      (void)tpl->render_reasoning_system_turn(&ids);
      tpl->render_user_turn(a, true, &ids);
      (void)tpl->render_generation_prompt(&ids);
      prompts.push_back(std::move(ids));
    }
    for (std::int32_t t = 0; t < lm->config().vocab_size; ++t) {
      if (tpl->is_stop_token(t)) { stops.push_back(t); }
    }
  }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  genai::MetalMuseGlimmerModelExec ex(mp, mc, 512, 0, &sess, dp);
  ASSERT_TRUE(ex.valid());
  if (!ex.valid()) { return; }
  ASSERT_TRUE(ex.model()->drafter() != nullptr &&
              ex.model()->drafter()->config().v2());
  const std::function<bool(std::int32_t)> is_stop = [&](std::int32_t t) {
    return std::find(stops.begin(), stops.end(), t) != stops.end();
  };
  unsigned next_ctx = 700;
  auto run = [&](const std::vector<std::int32_t>& p, bool greedy, int block,
                 long* rounds) {
    const genai::ContextId c{next_ctx++};
    std::vector<std::int32_t> got;
    const std::int32_t first = ex.prefill(c, p);
    if (first < 0) { return got; }
    const std::function<bool(std::span<const std::int32_t>)> on =
        [&](std::span<const std::int32_t> t) {
          got.insert(got.end(), t.begin(), t.end());
          return true;
        };
    genai::SpecDecodeRequest rq;
    rq.ctx = c;
    rq.first_token = first;
    rq.max_tokens = N;
    rq.sampler.greedy = greedy;
    rq.sampler.temperature = 0.8f;
    rq.sampler.top_p = 0.95f;
    rq.sampler.seed = 7;
    rq.prime = p;
    rq.is_stop = &is_stop;
    rq.on_tokens = &on;
    rq.block = block;
    genai::SpecDecodeResult r;
    if (!ex.generate(rq, &r)) { got.clear(); }
    if (rounds != nullptr) { *rounds = r.rounds; }
    ex.release_context(c);
    return got;
  };
  for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
    for (bool greedy : {true, false}) {
      const std::vector<std::int32_t> want =
          run(prompts[pi], greedy, 1, nullptr);
      ASSERT_TRUE(!want.empty());
      for (int rows : {16, 7}) {
        ex.set_tree_rows(rows);
        long rounds = 0;
        const std::vector<std::int32_t> got =
            run(prompts[pi], greedy, 0, &rounds);
        std::size_t same = 0;
        while (same < std::min(got.size(), want.size()) &&
               got[same] == want[same]) {
          ++same;
        }
        std::printf("[muse.tree] prompt %zu %s, %2d rows: %zu tokens in "
                    "%ld rounds (%.2f a round); %zu of %zu the plain "
                    "decode's\n", pi, greedy ? "greedy " : "sampled", rows,
                    got.size(), rounds,
                    rounds > 0 ? (double)got.size() / rounds : 0.0, same,
                    want.size());
        EXPECT_TRUE(got == want);
        EXPECT_TRUE(rounds > 0 && rounds < (long)got.size());
      }
    }
  }
}
