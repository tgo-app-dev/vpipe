// Spark-Attn in the real MiniMax-H3 stack.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/session.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/shared/spark-attention.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using namespace vpipe::metal_compute;
namespace h3 = vpipe::genai::minimax_h3;

namespace {

float
bf16_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

SharedBuffer
ramp_(MetalCompute* mc, std::size_t n, float k)
{
  SharedBuffer b = mc->make_shared_buffer(n * 2);
  if (b.empty()) { return b; }
  auto* o = static_cast<std::uint16_t*>(b.contents());
  for (std::size_t i = 0; i < n; ++i) {
    const float f = std::sin((float)i * k) * 0.5f;
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    o[i] = (std::uint16_t)(u >> 16);
  }
  return b;
}

int
envi_(const char* k, int d)
{
  const char* v = std::getenv(k);
  return (v != nullptr && *v != '\0') ? std::atoi(v) : d;
}

double
rms_(const std::vector<std::uint16_t>& x, std::size_t* non_finite)
{
  double l2 = 0.0;
  *non_finite = 0;
  for (std::uint16_t h : x) {
    const float f = bf16_(h);
    if (!std::isfinite(f)) { ++(*non_finite); }
    else { l2 += (double)f * (double)f; }
  }
  return std::sqrt(l2 / (double)(x.empty() ? 1 : x.size()));
}

// Relative L2 of `x` against `ref`, both bf16 velocity fields.
double
rel_(const std::vector<std::uint16_t>& x,
     const std::vector<std::uint16_t>& ref)
{
  if (x.size() != ref.size() || ref.empty()) { return -1.0; }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = bf16_(x[i]), b = bf16_(ref[i]);
    num += (a - b) * (a - b);
    den += b * b;
  }
  return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

}  // namespace


// Spark-Attn INSIDE the real MiniMax-H3 stack: the wiring, not the method
// (spark-attention.cc pins that). Keeping every key block it must be the
// dense stack to within rounding; at the release's share it must change
// the answer and stay attention; it must be reproducible; and the banded
// forward, which runs it once a layer into the q window, must equal the
// whole one.
//
// Env: VPIPE_MINIMAX_H3_TEST_MODEL_PATH = the FL2VA partition dir.
TEST(spark_attention_h3, spark_runs_in_the_stack)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  const int latf = envi_("VPIPE_H3_SPARK_LATF", 20);
  ::setenv("VPIPE_H3_NO_QMM_AUTOTUNE", "1", 1);
  ::setenv("VPIPE_H3_NO_ATTN_TILE_AUTOTUNE", "1", 1);
  struct Unpin {
    ~Unpin() {
      ::unsetenv("VPIPE_H3_NO_QMM_AUTOTUNE");
      ::unsetenv("VPIPE_H3_NO_ATTN_TILE_AUTOTUNE");
      ::unsetenv("VPIPE_H3_BAND_ROWS");
    }
  } unpin;
  MetalMiniMaxH3Transformer::Config cfg;
  std::string cerr;
  if (!MetalMiniMaxH3Transformer::config_from_json(root, cfg, &cerr)) {
    std::printf("[h3_spark] config: %s\n", cerr.c_str());
    return;
  }
  cfg.n_layers = envi_("VPIPE_H3_SPARK_LAYERS", 2);
  h3::PackedLayout L;
  const int ntext = 16, naud = 40;
  const std::vector<int> text_tags((std::size_t)ntext, h3::kTextTag);
  ASSERT_TRUE(h3::build_packed_sequence(
      text_tags, latf, 16, 16, naud, cfg.patch_h, cfg.patch_w,
      h3::kAudioChannels, {h3::Anchor::kFirst}, &L));
  std::printf("[h3_spark] seq %d, video rows %d from %d (%d blocks)\n",
              L.seq_len, L.num_video_rows, L.video_start,
              L.num_video_rows / 64);
  std::vector<float> uniq;
  std::vector<int> row_idx;
  h3::build_row_timesteps(L, 0.7f, 0.5f, 0.0f, &uniq, &row_idx);
  const SharedBuffer vb = ramp_(
      mc, (std::size_t)L.video_indices.size() * cfg.video_patch_elems(),
      0.017f);
  const SharedBuffer ab = ramp_(
      mc, (std::size_t)L.audio_indices.size() * cfg.audio_channels, 0.031f);
  const SharedBuffer tb =
      ramp_(mc, (std::size_t)ntext * cfg.text_dim, 0.005f);
  ASSERT_TRUE(!vb.empty() && !ab.empty() && !tb.empty());

  auto run_arm = [&](const spark::Config& sc, const char* what,
                     std::vector<std::uint16_t>* out) {
    MetalMiniMaxH3Transformer::Config c = cfg;
    c.spark = sc;
    auto m = MetalMiniMaxH3Transformer::load(root, mc, c);
    if (m == nullptr) {
      std::printf("[h3_spark] %s: DiT load failed\n", what);
      return false;
    }
    MetalMiniMaxH3Transformer::Step step;
    step.video = &vb; step.audio = &ab; step.text = &tb;
    step.layout = &L;
    step.timesteps = &uniq;
    step.row_timestep_index = &row_idx;
    std::string ferr;
    (void)m->forward(step, &ferr);
    const auto t0 = std::chrono::steady_clock::now();
    MetalMiniMaxH3Transformer::Velocity v = m->forward(step, &ferr);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    if (v.empty()) {
      std::printf("[h3_spark] %s: %s\n", what, ferr.c_str());
      return false;
    }
    const auto* p = static_cast<const std::uint16_t*>(v.video.contents());
    out->assign(p, p + v.video.byte_size() / 2);
    // WHAT IT HOLDS IS WHAT THE PLAN BOOKS: the preflight books Spark at
    // spark_scratch_bytes(seq, the layout's video rows); the Spark object
    // holds its scratch through sol_held_bytes(), to the byte but for the
    // small parameter buffers, and gives it back at
    // release_forward_scratch().
    if (sc.enabled) {
      const std::size_t booked =
          m->spark_scratch_bytes(L.seq_len, L.num_video_rows);
      const std::size_t held = m->sol_held_bytes();
      std::printf("[h3_spark] %-22s spark held %.3f MB, booked %.3f MB\n",
                  what, held / 1048576.0, booked / 1048576.0);
      EXPECT_TRUE(held > 0 && held <= booked &&
                  booked <= held + (1u << 20));
      (void)m->release_forward_scratch();
      EXPECT_TRUE(m->sol_held_bytes() == 0);
    }
    std::size_t bad = 0;
    const double r = rms_(*out, &bad);
    std::printf("[h3_spark] %-22s rms %.6f non-finite %zu %8.1f ms\n",
                what, r, bad, ms);
    EXPECT_TRUE(bad == 0);
    return bad == 0;
  };

  spark::Config off;
  std::vector<std::uint16_t> dense;
  if (!run_arm(off, "dense", &dense)) { return; }

  spark::Config all;
  all.enabled = true;
  all.min_tokens = 0;
  all.topk_ratio = 1.0f;
  std::vector<std::uint16_t> kept;
  if (!run_arm(all, "spark, every block", &kept)) { return; }
  const double e_all = rel_(kept, dense);
  std::printf("[h3_spark] every block kept vs dense: rel-L2 %.5f\n", e_all);
  EXPECT_TRUE(e_all >= 0.0 && e_all < 0.01);

  spark::Config on = all;
  on.topk_ratio = 0.1f;
  std::vector<std::uint16_t> sp;
  if (!run_arm(on, "spark 10%", &sp)) { return; }
  std::size_t differ = 0;
  for (std::size_t i = 0; i < sp.size() && i < dense.size(); ++i) {
    differ += sp[i] != dense[i] ? 1 : 0;
  }
  const double e = rel_(sp, dense);
  std::printf("[h3_spark] 10%% vs dense: rel-L2 %.4f, differs %zu/%zu\n", e,
              differ, dense.size());
  EXPECT_TRUE(differ > dense.size() / 100);
  EXPECT_TRUE(e > 0.0 && e < 0.5);

  for (const char* mode : {"topk_only", "reblock_only", "reweight_only"}) {
    spark::Config m = on;
    spark::parse_mode(mode, &m.reblock, &m.reweight);
    std::vector<std::uint16_t> o;
    if (run_arm(m, mode, &o)) {
      std::printf("[h3_spark] %-13s vs dense: rel-L2 %.4f\n", mode,
                  rel_(o, dense));
    }
  }

  // SAGE ON SPARK'S EXACT HALF (matrix cores): QK, then QK + P*V.
  if (mc->supports_matrix_cores()) {
    for (int pv8 = 0; pv8 < 2; ++pv8) {
      MetalMiniMaxH3Transformer::Config c2 = cfg;
      c2.sage.enabled = true;
      c2.sage.dense_layers = 0;
      c2.sage.pv8 = pv8 == 1;
      c2.sage.pv8_from_step = 0;
      const MetalMiniMaxH3Transformer::Config keep = cfg;
      cfg = c2;
      std::vector<std::uint16_t> o;
      if (run_arm(on, pv8 ? "spark 10% + sage pv8" : "spark 10% + sage",
                  &o)) {
        const double es = rel_(o, sp);
        std::printf("[h3_spark] %s vs spark alone: rel-L2 %.4f, vs dense "
                    "%.4f\n", pv8 ? "sage pv8" : "sage qk", es,
                    rel_(o, dense));
        EXPECT_TRUE(es > 0.0 && es < 0.1);
      }
      cfg = keep;
    }
  }

  std::vector<std::uint16_t> again;
  if (!run_arm(on, "spark 10% again", &again)) { return; }
  EXPECT_TRUE(again.size() == sp.size() &&
              std::memcmp(again.data(), sp.data(), sp.size() * 2) == 0);

  // The banded forward: bands of 1024 rows.
  ::setenv("VPIPE_H3_BAND_ROWS", "512", 1);
  {
    MetalMiniMaxH3Transformer::Config c = cfg;
    c.spark = on;
    const int band =
        MetalMiniMaxH3Transformer::band_for(c, L.seq_len, ntext);
    std::printf("[h3_spark] banded arm: bands of %d rows\n", band);
    EXPECT_TRUE(band > 0 && band < L.seq_len);
  }
  std::vector<std::uint16_t> banded;
  if (!run_arm(on, "spark 10% banded", &banded)) { return; }
  const double eb = rel_(banded, sp);
  std::printf("[h3_spark] banded vs whole: rel-L2 %.3e\n", eb);
  // On matrix cores a band's GEMMs take other routes than the whole
  // sequence's (the dense stack moves too), so the bar is the dense
  // stack's own banded-vs-whole distance; on the M4 both are 0.
  std::vector<std::uint16_t> dense_b;
  if (run_arm(off, "dense banded", &dense_b)) {
    const double ed = rel_(dense_b, dense);
    std::printf("[h3_spark] dense banded vs whole: rel-L2 %.3e\n", ed);
    EXPECT_TRUE(eb >= 0.0 && eb <= std::max(1e-7, 3.0 * ed));
  }
}
