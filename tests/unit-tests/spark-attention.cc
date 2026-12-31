// Spark-Attn (shared/spark-attention.h): the CPU oracle against dense
// attention, and the GPU path against the oracle.
//
// THE GPU IS HELD TO THE ORACLE IN TWO STEPS, because the reblocking is a
// sequence of argmax decisions that fp32 on the GPU and fp64 on the host
// may take differently at a near tie. So: (1) the orders the GPU built
// are checked for what an order must be (a permutation per head and side,
// the remainder the rows of largest norm, each node's rows kept whole),
// and their agreement with the host's is REPORTED; (2) the attention is
// checked against the oracle run on the GPU's OWN orders, which is then a
// pure arithmetic comparison.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/session.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/metal-spark-attention.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/shared/spark-attention.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using namespace vpipe::metal_compute;

namespace {

std::uint32_t
rnd_(std::uint32_t& s)
{
  s = s * 1664525u + 1013904223u;
  return s;
}

float
gauss_(std::uint32_t& s)
{
  const float u1 = ((rnd_(s) >> 8) + 1.0f) / 16777217.0f;
  const float u2 = (rnd_(s) >> 8) / 16777216.0f;
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

// Tokens drawn from `clusters` centres, SHUFFLED through the sequence,
// so a block in raster order mixes clusters and a reblocked one need not.
void
clustered_(std::vector<float>& q, std::vector<float>& k,
           std::vector<float>& v, int H, int T, int D, int clusters,
           float noise, std::uint32_t seed)
{
  std::uint32_t s = seed;
  q.assign((std::size_t)H * T * D, 0.0f);
  k = q;
  v = q;
  for (int h = 0; h < H; ++h) {
    std::vector<float> cq((std::size_t)clusters * D), ck(cq.size());
    for (float& x : cq) { x = gauss_(s) * 1.5f; }
    for (float& x : ck) { x = gauss_(s) * 1.5f; }
    for (int t = 0; t < T; ++t) {
      const int c = (int)(rnd_(s) % (std::uint32_t)clusters);
      for (int d = 0; d < D; ++d) {
        const std::size_t o = ((std::size_t)h * T + t) * D + d;
        q[o] = cq[(std::size_t)c * D + d] + noise * gauss_(s);
        k[o] = ck[(std::size_t)c * D + d] + noise * gauss_(s);
        v[o] = gauss_(s);
      }
    }
  }
}

double
rel_(const std::vector<float>& a, const std::vector<float>& b)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * b[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : -1.0;
}

// The values as the GPU sees them (rounded to f16), so the oracle and the
// GPU start from the same operands.
void
round_f16_(std::vector<float>& x)
{
  for (float& f : x) { f = (float)(_Float16)f; }
}

SharedBuffer
up_(MetalCompute* mc, const std::vector<float>& x)
{
  SharedBuffer b = mc->make_shared_buffer(x.size() * 2);
  if (b.empty()) { return b; }
  auto* p = static_cast<_Float16*>(b.contents());
  for (std::size_t i = 0; i < x.size(); ++i) { p[i] = (_Float16)x[i]; }
  return b;
}

std::vector<float>
down_(const SharedBuffer& b, std::size_t n)
{
  std::vector<float> x(n);
  const auto* p = static_cast<const _Float16*>(b.contents());
  for (std::size_t i = 0; i < n; ++i) { x[i] = (float)p[i]; }
  return x;
}

bool
is_permutation_(const int* o, int n)
{
  std::vector<char> seen((std::size_t)n, 0);
  for (int i = 0; i < n; ++i) {
    if (o[i] < 0 || o[i] >= n || seen[(std::size_t)o[i]]) { return false; }
    seen[(std::size_t)o[i]] = 1;
  }
  return true;
}

}  // namespace

TEST(spark_attention, topk_count_rounds_half_to_even)
{
  EXPECT_TRUE(spark::topk_count(0.1f, 25) == 2);   // 2.5 -> 2
  EXPECT_TRUE(spark::topk_count(0.1f, 35) == 4);   // 3.5 -> 4
  EXPECT_TRUE(spark::topk_count(0.1f, 3) == 1);    // at least one
  EXPECT_TRUE(spark::topk_count(1.0f, 7) == 7);
  EXPECT_TRUE(spark::topk_count(2.0f, 7) == 7);    // at most all
}

TEST(spark_attention, the_tree_places_every_block_once)
{
  for (int nb : {2, 3, 5, 16, 37, 100}) {
    const auto plan = spark::plan_tree(nb);
    // Leaves: every block exactly once.
    std::vector<int> leaves(nb, 0);
    std::vector<spark::Node> stack = {{0, nb, 0}};
    std::vector<spark::Node> splits;
    for (const auto& l : plan) {
      for (const auto& n : l) { splits.push_back(n); }
    }
    int covered = 0;
    for (const auto& n : splits) {
      const int r = n.blocks - n.left;
      if (n.left == 1) { ++leaves[n.start / 64]; ++covered; }
      if (r == 1) { ++leaves[(n.start + n.left * 64) / 64]; ++covered; }
    }
    EXPECT_TRUE(covered == nb);
    EXPECT_TRUE(std::all_of(leaves.begin(), leaves.end(),
                            [](int c) { return c == 1; }));
  }
}

// Keeping every key block, the method is dense attention: the reblocking
// and the summaries then change nothing.
TEST(spark_attention, the_oracle_keeping_everything_is_dense)
{
  const int H = 2, T = 700, D = 32, seg0 = 60, n = 600;
  std::vector<float> q, k, v;
  clustered_(q, k, v, H, T, D, 6, 0.4f, 0x5ba7c001u);
  std::vector<float> dense((std::size_t)H * T * D), got(dense.size());
  const float scale = 1.0f / std::sqrt((float)D);
  spark::dense(q.data(), k.data(), v.data(), H, T, D, scale, dense.data());
  spark::Config cfg;
  cfg.enabled = true;
  cfg.topk_ratio = 1.0f;
  spark::Stats st;
  spark::forward(q.data(), k.data(), v.data(), H, T, D, seg0, n, scale, cfg,
                 got.data(), nullptr, &st);
  const double e = rel_(got, dense);
  std::printf("[spark] oracle, every block kept vs dense: %.3e\n", e);
  EXPECT_TRUE(e >= 0.0 && e < 1e-6);
  EXPECT_TRUE(st.exact_blocks == st.total_blocks);
  // And the orders are permutations with the remainder last.
  const spark::Orders o =
      spark::reblock(q.data(), k.data(), H, T, D, seg0, n, cfg);
  for (int h = 0; h < H; ++h) {
    EXPECT_TRUE(is_permutation_(o.q.data() + (std::size_t)h * n, n));
    EXPECT_TRUE(is_permutation_(o.k.data() + (std::size_t)h * n, n));
  }
}

// At a real share the reweighted tail should do no worse than the plain
// mean, and reblocking should help on shuffled clusters.
TEST(spark_attention, the_components_approximate_dense)
{
  const int H = 2, T = 1600, D = 64, seg0 = 64, n = 1500;
  std::vector<float> q, k, v;
  clustered_(q, k, v, H, T, D, 10, 0.5f, 0x5ba7c002u);
  std::vector<float> dense((std::size_t)H * T * D), got(dense.size());
  const float scale = 1.0f / std::sqrt((float)D);
  spark::dense(q.data(), k.data(), v.data(), H, T, D, scale, dense.data());
  double err[4];
  const char* names[4] = {"topk_only", "reblock_only", "reweight_only",
                          "full"};
  for (int m = 0; m < 4; ++m) {
    spark::Config cfg;
    cfg.enabled = true;
    cfg.topk_ratio = 0.1f;
    spark::parse_mode(names[m], &cfg.reblock, &cfg.reweight);
    spark::forward(q.data(), k.data(), v.data(), H, T, D, seg0, n, scale,
                   cfg, got.data());
    err[m] = rel_(got, dense);
    std::printf("[spark] oracle %-13s at 10%%: rel-L2 %.4f\n", names[m],
                err[m]);
  }
  EXPECT_TRUE(err[1] < err[0]);   // reblocking helps on shuffled clusters
  EXPECT_TRUE(err[3] < err[0]);
  EXPECT_TRUE(err[3] < 0.5);
}

TEST(spark_attention, the_gpu_is_the_oracle)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  const int H = 4, T = 2400, D = 128, seg0 = 300, n = 2040;  // rem 56
  std::vector<float> q, k, v;
  clustered_(q, k, v, H, T, D, 12, 0.5f, 0x5ba7c003u);
  round_f16_(q); round_f16_(k); round_f16_(v);
  const float scale = 1.0f / std::sqrt((float)D);
  std::vector<float> dense((std::size_t)H * T * D);
  spark::dense(q.data(), k.data(), v.data(), H, T, D, scale, dense.data());

  for (int arm = 0; arm < 2; ++arm) {
    const bool want_nax = arm == 1;
    if (want_nax && !mc->supports_matrix_cores()) { break; }
    if (!want_nax) { ::setenv("VPIPE_SPARK_NO_NAX", "1", 1); }
    else           { ::unsetenv("VPIPE_SPARK_NO_NAX"); }
    std::string err;
    auto sp = MetalSparkAttention::load(mc, /*bf16=*/false, &err);
    if (!sp) { std::printf("[spark] %s\n", err.c_str()); }
    ASSERT_TRUE(sp != nullptr);
    if (!sp) { return; }
    EXPECT_TRUE(sp->uses_matrix_cores() == want_nax);
    SharedBuffer bq = up_(mc, q), bk = up_(mc, k), bv = up_(mc, v);
    SharedBuffer out = mc->make_shared_buffer(q.size() * 2);
    ASSERT_TRUE(!bq.empty() && !out.empty());
    const char* names[4] = {"full", "topk_only", "reblock_only",
                            "reweight_only"};
    for (float ratio : {1.0f, 0.1f}) {
      for (int m = 0; m < 4; ++m) {
        if (ratio == 1.0f && m > 0) { break; }
        spark::Config cfg;
        cfg.enabled = true;
        cfg.topk_ratio = ratio;
        spark::parse_mode(names[m], &cfg.reblock, &cfg.reweight);
        {
          CommandStream st = mc->make_command_stream();
          {
            ComputeEncoder e = st.begin_compute();
            ASSERT_TRUE(sp->encode(e, bq, bk, bv, out, H, T, D, seg0, n,
                                   scale, cfg, &err));
          }
          ASSERT_TRUE(st.commit().wait_ok(&err));
        }
        const std::vector<float> got = down_(out, q.size());
        const spark::Orders go = sp->orders();
        bool perms = go.q.size() == (std::size_t)H * n;
        for (int h = 0; perms && h < H; ++h) {
          perms = is_permutation_(go.q.data() + (std::size_t)h * n, n) &&
                  is_permutation_(go.k.data() + (std::size_t)h * n, n);
        }
        EXPECT_TRUE(perms);
        if (!perms) { continue; }
        // The orders against the host's: share of rows a head and side
        // placed in the same 64-row block.
        const spark::Orders ho =
            spark::reblock(q.data(), k.data(), H, T, D, seg0, n, cfg);
        long long same = 0, all = 0;
        for (std::size_t i = 0; i < go.q.size(); ++i) {
          const std::size_t h = i / n, p = i % n;
          (void)h;
          const int blk = (int)(p / 64);
          // block of the same row in the host's order
          const int* hq = ho.q.data() + (i - p);
          const int* gq = go.q.data() + (i - p);
          const int row = gq[p];
          int hp = 0;
          while (hq[hp] != row) { ++hp; }
          same += (hp / 64) == blk ? 1 : 0;
          ++all;
        }
        std::vector<float> ref(q.size());
        spark::forward(q.data(), k.data(), v.data(), H, T, D, seg0, n,
                       scale, cfg, ref.data(), &go);
        const double e_ref = rel_(got, ref);
        const double e_dense = rel_(got, dense);
        std::printf("[spark] %s %-13s %3.0f%%: vs oracle %.2e, vs dense "
                    "%.4f, q rows in the host's block %.1f%%\n",
                    want_nax ? "nax" : "alu", names[m], ratio * 100.0,
                    e_ref, e_dense, 100.0 * same / std::max(all, 1LL));
        EXPECT_TRUE(e_ref >= 0.0 && e_ref < 3e-3);
        if (ratio == 1.0f) { EXPECT_TRUE(e_dense < 3e-3); }
      }
    }
  }
  ::unsetenv("VPIPE_SPARK_NO_NAX");
}

// PER-HEAD SINKS (MAGI-2's attention): with every key block kept, Spark
// with sinks is dense attention whose softmax carries exp(sink) besides --
// the sink in the merge of the two halves and in the dense rows' kernel
// (rows [0, seg0) and the remainder outside the segment). Both arms.
TEST(spark_attention, sinks_join_the_softmax)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  const int H = 4, T = 1200, D = 128, seg0 = 150, n = 1020;  // rem 60
  std::vector<float> q, k, v;
  clustered_(q, k, v, H, T, D, 12, 0.5f, 0x5ba7c0a1u);
  round_f16_(q); round_f16_(k); round_f16_(v);
  const float scale = 1.0f / std::sqrt((float)D);
  std::vector<float> sinks = {3.0f, 6.0f, 1.0f, 9.0f};
  round_f16_(sinks);
  // f64 reference.
  std::vector<float> ref((std::size_t)H * T * D);
  std::vector<double> sc(T), acc(D);
  for (int h = 0; h < H; ++h) {
    for (int i = 0; i < T; ++i) {
      const float* qi = q.data() + ((std::size_t)h * T + i) * D;
      double m = sinks[h];
      for (int j = 0; j < T; ++j) {
        const float* kj = k.data() + ((std::size_t)h * T + j) * D;
        double d = 0;
        for (int c = 0; c < D; ++c) { d += (double)qi[c] * kj[c]; }
        sc[j] = d * scale;
        m = std::max(m, sc[j]);
      }
      double l = std::exp((double)sinks[h] - m);
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int j = 0; j < T; ++j) {
        const double p = std::exp(sc[j] - m);
        l += p;
        const float* vj = v.data() + ((std::size_t)h * T + j) * D;
        for (int c = 0; c < D; ++c) { acc[c] += p * vj[c]; }
      }
      float* o = ref.data() + ((std::size_t)h * T + i) * D;
      for (int c = 0; c < D; ++c) { o[c] = (float)(acc[c] / l); }
    }
  }
  std::vector<float> plain((std::size_t)H * T * D);
  spark::dense(q.data(), k.data(), v.data(), H, T, D, scale, plain.data());
  for (int arm = 0; arm < 2; ++arm) {
    const bool want_nax = arm == 1;
    if (want_nax && !mc->supports_matrix_cores()) { break; }
    if (!want_nax) { ::setenv("VPIPE_SPARK_NO_NAX", "1", 1); }
    else           { ::unsetenv("VPIPE_SPARK_NO_NAX"); }
    std::string err;
    auto sp = MetalSparkAttention::load(mc, /*bf16=*/false, &err);
    ASSERT_TRUE(sp != nullptr);
    if (!sp) { return; }
    if (!sp->sinks_available()) {
      std::printf("[spark] no sink merge on this host -- SKIPPED\n");
      break;
    }
    SharedBuffer bq = up_(mc, q), bk = up_(mc, k), bv = up_(mc, v);
    SharedBuffer bs = up_(mc, sinks);
    SharedBuffer out = mc->make_shared_buffer(q.size() * 2);
    spark::Config cfg;
    cfg.enabled = true;
    cfg.topk_ratio = 1.0f;
    sp->set_sinks(&bs);
    {
      CommandStream st = mc->make_command_stream();
      {
        ComputeEncoder e = st.begin_compute();
        ASSERT_TRUE(sp->encode(e, bq, bk, bv, out, H, T, D, seg0, n, scale,
                               cfg, &err));
      }
      ASSERT_TRUE(st.commit().wait_ok(&err));
    }
    sp->set_sinks(nullptr);
    const std::vector<float> got = down_(out, q.size());
    // The rows outside the segment (dense kernel) and inside it (merge)
    // apart, so a sink missing from either shows.
    std::vector<float> go, gi, ro, ri;
    for (int h = 0; h < H; ++h) {
      for (int t = 0; t < T; ++t) {
        const bool in = t >= seg0 && t < seg0 + n - (n % 64);
        for (int c = 0; c < D; ++c) {
          const std::size_t x = ((std::size_t)h * T + t) * D + c;
          (in ? gi : go).push_back(got[x]);
          (in ? ri : ro).push_back(ref[x]);
        }
      }
    }
    const double e_in = rel_(gi, ri), e_out = rel_(go, ro);
    const double moved = rel_(plain, ref);
    std::printf("[spark] %s sinks: segment %.2e, dense rows %.2e (the sinks "
                "move the attention %.3f)\n", want_nax ? "nax" : "alu",
                e_in, e_out, moved);
    EXPECT_TRUE(moved > 0.05);
    EXPECT_TRUE(e_in < 3e-3 && e_out < 3e-3);
  }
  ::unsetenv("VPIPE_SPARK_NO_NAX");
}

// A RECTANGULAR CALL: queries that are not its keys (MiniMax-H3's video
// attention map runs one per run of frames). The GPU against the
// rectangular oracle on the GPU's own orders; the square call is the
// rectangular one at q == k, BIT FOR BIT; and two geometries encoded in
// one command buffer each read their own host state.
TEST(spark_attention, a_rectangular_call_is_its_oracle)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  const int H = 4, D = 128;
  using Side = MetalSparkAttention::Side;
  const Side qs{1500, 200, 1240};    // query remainder 24
  const Side ks{2600, 300, 2100};    // key remainder 52
  std::vector<float> q, k, v, qx, kx, vx;
  clustered_(qx, kx, vx, H, qs.tokens, D, 12, 0.5f, 0x5ba7c011u);
  clustered_(q, k, v, H, ks.tokens, D, 12, 0.5f, 0x5ba7c012u);
  q = qx;   // queries [H, 1500, D]; keys / values [H, 2600, D]
  round_f16_(q); round_f16_(k); round_f16_(v);
  const float scale = 1.0f / std::sqrt((float)D);
  for (int arm = 0; arm < 2; ++arm) {
    const bool want_nax = arm == 1;
    if (want_nax && !mc->supports_matrix_cores()) { break; }
    if (!want_nax) { ::setenv("VPIPE_SPARK_NO_NAX", "1", 1); }
    else           { ::unsetenv("VPIPE_SPARK_NO_NAX"); }
    std::string err;
    auto sp = MetalSparkAttention::load(mc, /*bf16=*/false, &err);
    ASSERT_TRUE(sp != nullptr && sp->rect_available());
    if (!sp || !sp->rect_available()) { return; }
    SharedBuffer bq = up_(mc, q), bk = up_(mc, k), bv = up_(mc, v);
    SharedBuffer out = mc->make_shared_buffer(q.size() * 2);
    const char* names[2] = {"full", "topk_only"};
    for (float ratio : {1.0f, 0.1f}) {
      for (int m = 0; m < 2; ++m) {
        if (ratio == 1.0f && m > 0) { break; }
        spark::Config cfg;
        cfg.enabled = true;
        cfg.topk_ratio = ratio;
        spark::parse_mode(names[m], &cfg.reblock, &cfg.reweight);
        {
          CommandStream st = mc->make_command_stream();
          {
            ComputeEncoder e = st.begin_compute();
            ASSERT_TRUE(sp->encode_rect(e, bq, bk, bv, out, H, D, qs, ks,
                                        scale, cfg, &err));
          }
          ASSERT_TRUE(st.commit().wait_ok(&err));
        }
        const std::vector<float> got = down_(out, q.size());
        const spark::Orders go = sp->orders();
        bool perms = go.q.size() == (std::size_t)H * qs.n &&
                     go.k.size() == (std::size_t)H * ks.n;
        for (int h = 0; perms && h < H; ++h) {
          perms = is_permutation_(go.q.data() + (std::size_t)h * qs.n,
                                  qs.n) &&
                  is_permutation_(go.k.data() + (std::size_t)h * ks.n,
                                  ks.n);
        }
        EXPECT_TRUE(perms);
        if (!perms) { continue; }
        std::vector<float> ref(q.size());
        spark::forward_rect(q.data(), qs.tokens, qs.seg0, qs.n, k.data(),
                            v.data(), ks.tokens, ks.seg0, ks.n, H, D, scale,
                            cfg, ref.data(), &go);
        const double e_ref = rel_(got, ref);
        std::printf("[spark-rect] %s %-9s %3.0f%%: vs oracle %.2e\n",
                    want_nax ? "nax" : "alu", names[m], ratio * 100.0,
                    e_ref);
        EXPECT_TRUE(e_ref >= 0.0 && e_ref < 3e-3);
      }
    }
    // The square call is the rectangular one at q == k.
    {
      const int T = 2400, seg0 = 300, n = 2040;
      std::vector<float> sq, sk, sv;
      clustered_(sq, sk, sv, H, T, D, 12, 0.5f, 0x5ba7c003u);
      SharedBuffer a = up_(mc, sq), b = up_(mc, sk), c = up_(mc, sv);
      SharedBuffer o1 = mc->make_shared_buffer(sq.size() * 2);
      SharedBuffer o2 = mc->make_shared_buffer(sq.size() * 2);
      spark::Config cfg;
      cfg.enabled = true;
      cfg.topk_ratio = 0.1f;
      auto sq_sp = MetalSparkAttention::load(mc, false, &err);
      ASSERT_TRUE(sq_sp != nullptr);
      CommandStream st = mc->make_command_stream();
      {
        ComputeEncoder e = st.begin_compute();
        ASSERT_TRUE(sq_sp->encode(e, a, b, c, o1, H, T, D, seg0, n, scale,
                                  cfg, &err));
        ASSERT_TRUE(sp->encode_rect(e, a, b, c, o2, H, D,
                                    Side{T, seg0, n}, Side{T, seg0, n},
                                    scale, cfg, &err));
      }
      ASSERT_TRUE(st.commit().wait_ok(&err));
      const bool same =
          std::memcmp(o1.contents(), o2.contents(), sq.size() * 2) == 0;
      std::printf("[spark-rect] %s square == rect at q == k: %s\n",
                  want_nax ? "nax" : "alu", same ? "IDENTICAL" : "DIFFER");
      EXPECT_TRUE(same);
    }
    // Two geometries back to back in one command buffer, each its own.
    {
      spark::Config cfg;
      cfg.enabled = true;
      cfg.topk_ratio = 0.1f;
      const Side qs2{900, 0, 900};
      SharedBuffer o_a = mc->make_shared_buffer(q.size() * 2);
      SharedBuffer o_b = mc->make_shared_buffer(q.size() * 2);
      SharedBuffer o_a1 = mc->make_shared_buffer(q.size() * 2);
      SharedBuffer o_b1 = mc->make_shared_buffer(q.size() * 2);
      ASSERT_TRUE(sp->reserve_rect(H, qs, ks, D, &err));
      ASSERT_TRUE(sp->reserve_rect(H, qs2, ks, D, &err));
      {
        CommandStream st = mc->make_command_stream();
        {
          ComputeEncoder e = st.begin_compute();
          ASSERT_TRUE(sp->encode_rect(e, bq, bk, bv, o_a, H, D, qs, ks,
                                      scale, cfg, &err));
          ASSERT_TRUE(sp->encode_rect(e, bq, bk, bv, o_b, H, D, qs2, ks,
                                      scale, cfg, &err));
        }
        ASSERT_TRUE(st.commit().wait_ok(&err));
      }
      for (int which = 0; which < 2; ++which) {
        CommandStream st = mc->make_command_stream();
        {
          ComputeEncoder e = st.begin_compute();
          ASSERT_TRUE(sp->encode_rect(e, bq, bk, bv,
                                      which == 0 ? o_a1 : o_b1, H, D,
                                      which == 0 ? qs : qs2, ks, scale, cfg,
                                      &err));
        }
        ASSERT_TRUE(st.commit().wait_ok(&err));
      }
      const std::size_t nb2 = (std::size_t)H * qs.tokens * D * 2;
      // The second call reads the buffers as [H, 900, D] (its own
      // extent), so it writes the first H * 900 rows.
      const bool same_a =
          std::memcmp(o_a.contents(), o_a1.contents(), nb2) == 0;
      const bool same_b =
          std::memcmp(o_b.contents(), o_b1.contents(),
                      (std::size_t)H * qs2.tokens * D * 2) == 0;
      std::printf("[spark-rect] %s two geometries in one buffer: %s / %s\n",
                  want_nax ? "nax" : "alu", same_a ? "IDENTICAL" : "DIFFER",
                  same_b ? "IDENTICAL" : "DIFFER");
      EXPECT_TRUE(same_a && same_b);
      // Booked >= held.
      const std::size_t booked = MetalSparkAttention::rect_scratch_max(
          H,
          {{qs, ks}, {qs2, ks}, {Side{2400, 300, 2040}, Side{2400, 300, 2040}}},
          D, sp->uses_matrix_cores());
      std::printf("[spark-rect] held %.2f MB, booked %.2f MB\n",
                  sp->resident_bytes() / 1048576.0, booked / 1048576.0);
      EXPECT_TRUE(sp->resident_bytes() <= booked);
    }
  }
  ::unsetenv("VPIPE_SPARK_NO_NAX");
}

// SAGE ON THE EXACT HALF (matrix cores only): the int8 QK, and the int8
// P*V, engaged and held to the oracle on the GPU's own orders at Sage's
// own error scale.
TEST(spark_attention, sage_composes_on_the_exact_half)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid() || !mc->supports_matrix_cores()) {
    return;
  }
  const int H = 4, T = 2400, D = 128, seg0 = 300, n = 2040;
  std::vector<float> q, k, v;
  clustered_(q, k, v, H, T, D, 12, 0.5f, 0x5ba7c005u);
  round_f16_(q); round_f16_(k); round_f16_(v);
  const float scale = 1.0f / std::sqrt((float)D);
  std::string err;
  auto sp = MetalSparkAttention::load(mc, false, &err);
  auto sg = MetalSageAttention::load(mc, false, &err);
  ASSERT_TRUE(sp != nullptr && sg != nullptr);
  if (!sp || !sg) { return; }
  SharedBuffer bq = up_(mc, q), bk = up_(mc, k), bv = up_(mc, v);
  SharedBuffer out = mc->make_shared_buffer(q.size() * 2);
  double base = -1.0;
  for (int arm = 0; arm < 3; ++arm) {
    if (arm == 2 && !sg->pv8_available()) { break; }
    sage::Config sc;
    sc.enabled = true;
    sc.pv8 = arm == 2;
    sp->set_sage(arm == 0 ? nullptr : sg.get(), sc);
    spark::Config cfg;
    cfg.enabled = true;
    cfg.topk_ratio = 0.1f;
    {
      CommandStream st = mc->make_command_stream();
      {
        ComputeEncoder e = st.begin_compute();
        ASSERT_TRUE(sp->encode(e, bq, bk, bv, out, H, T, D, seg0, n, scale,
                               cfg, &err));
      }
      ASSERT_TRUE(st.commit().wait_ok(&err));
    }
    EXPECT_TRUE(sp->sage_engaged() == (arm != 0));
    const spark::Orders go = sp->orders();
    std::vector<float> ref(q.size());
    spark::forward(q.data(), k.data(), v.data(), H, T, D, seg0, n, scale,
                   cfg, ref.data(), &go);
    const double e = rel_(down_(out, q.size()), ref);
    std::printf("[spark] sage arm %d (%s) vs oracle: rel-L2 %.3e\n", arm,
                arm == 0 ? "f16" : arm == 1 ? "int8 QK" : "int8 QK + P*V",
                e);
    if (arm == 0) { base = e; }
    EXPECT_TRUE(e >= 0.0 && e < (arm == 0 ? 3e-3 : 3e-2));
    if (arm > 0) { EXPECT_TRUE(e > base); }   // it did something
  }
}

// Opt-in (VPIPE_SPARK_BENCH=<rows>, default heads 8): Spark's call against
// the dense steel kernel at the same geometry, the segment all but 512
// leading rows.
// WHAT A CALL ALLOCATES IS WHAT THE PLAN BOOKS: the device's allocation,
// sampled through an encode from a baseline with the pipelines built and
// the scratch given back, against scratch_bytes() -- which the launch plan
// (generate-video's h3_forward_scratch_bytes_) and the per-clip preflight
// (MetalMiniMaxH3Transformer::sol_scratch_bytes) both book. And what the
// object then holds (resident_bytes(), the transformer's sol_held_bytes()
// term) under it too. Geometries past MetalCompute's 64 KB small-buffer
// heap, a remainder, a short and a long segment; both routes where the GPU
// has matrix cores (the tile sizes move the geometry).
TEST(spark_attention, a_call_allocates_what_it_books)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  struct Case { int H, T, D, seg0, n; };
  const Case cases[] = {{8, 9000, 128, 600, 8360},
                        {16, 4200, 128, 100, 4096},
                        {8, 16000, 64, 2000, 6000}};
  int off = 0;
  for (int arm = 0; arm < 2; ++arm) {
    const bool want_nax = arm == 1;
    if (want_nax && !mc->supports_matrix_cores()) { break; }
    if (!want_nax) { ::setenv("VPIPE_SPARK_NO_NAX", "1", 1); }
    else           { ::unsetenv("VPIPE_SPARK_NO_NAX"); }
    std::string err;
    auto sp = MetalSparkAttention::load(mc, /*bf16=*/true, &err);
    ASSERT_TRUE(sp != nullptr);
    if (!sp) { break; }
    for (const Case& c : cases) {
      std::vector<float> q, k, v;
      clustered_(q, k, v, c.H, c.T, c.D, 8, 0.5f, 0x5eed0001u);
      SharedBuffer bq = up_(mc, q), bk = up_(mc, k), bv = up_(mc, v);
      SharedBuffer out = mc->make_shared_buffer(q.size() * 2);
      ASSERT_TRUE(!bq.empty() && !out.empty());
      spark::Config cfg;
      cfg.enabled = true;
      cfg.topk_ratio = 0.1f;
      const float scale = 1.0f / std::sqrt((float)c.D);
      auto run = [&]() {
        CommandStream st = mc->make_command_stream();
        {
          ComputeEncoder e = st.begin_compute();
          if (!sp->encode(e, bq, bk, bv, out, c.H, c.T, c.D, c.seg0, c.n,
                          scale, cfg, &err)) {
            return false;
          }
        }
        return st.commit().wait_ok(&err);
      };
      // Pipelines built, the scratch given back: the baseline.
      ASSERT_TRUE(run());
      sp->release_scratch();
      const std::size_t base = mc->memory_budget_settled().allocated;
      std::atomic<bool> stop{false};
      std::atomic<std::size_t> peak{base};
      std::thread sampler([&] {
        while (!stop.load()) {
          const std::size_t a = mc->memory_budget().allocated;
          if (a > peak.load()) { peak.store(a); }
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
      });
      const bool ok = run();
      const std::size_t held = mc->memory_budget().allocated;
      stop.store(true);
      sampler.join();
      const std::size_t booked = MetalSparkAttention::scratch_bytes(
          c.H, c.T, c.n, c.D, sp->uses_matrix_cores());
      const std::size_t grew = std::max(held, peak.load()) - base;
      std::printf("[spark] %s H %d T %d n %d D %d: grew %.3f MB, held "
                  "%.3f MB, booked %.3f MB\n", want_nax ? "nax" : "alu",
                  c.H, c.T, c.n, c.D, grew / 1048576.0,
                  sp->resident_bytes() / 1048576.0, booked / 1048576.0);
      off += !ok;
      off += grew > booked;
      off += sp->resident_bytes() > booked;
      // And not over by more than the small parameter buffers' rounding:
      // the figure is exact for the segment it is given.
      off += booked > sp->resident_bytes() + (1u << 20);
      sp->release_scratch();
      off += sp->resident_bytes() != 0;
    }
  }
  ::unsetenv("VPIPE_SPARK_NO_NAX");
  EXPECT_TRUE(off == 0);
}

TEST(spark_attention, bench)
{
  const char* e = std::getenv("VPIPE_SPARK_BENCH");
  if (e == nullptr || *e == '\0') { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  const int T = std::max(4096, std::atoi(e));
  const int H = 8, D = 128, seg0 = 512, n = T - seg0;
  std::vector<float> q, k, v;
  clustered_(q, k, v, H, T, D, 32, 0.6f, 0x5ba7c004u);
  SharedBuffer bq = up_(mc, q), bk = up_(mc, k), bv = up_(mc, v);
  SharedBuffer out = mc->make_shared_buffer(q.size() * 2);
  const float scale = 1.0f / std::sqrt((float)D);
  std::string err;
  auto sp = MetalSparkAttention::load(mc, false, &err);
  ASSERT_TRUE(sp != nullptr);
  if (!sp) { return; }
  // Dense: the same steel kernel, unspecialised.
  const bool nax = sp->uses_matrix_cores();
  ComputeLibrary lib = mc->load_library(nax ? "attn_steel_nax" : "attn_steel");
  FunctionConstants fc;
  fc.set_bool(200, T % 64 == 0).set_bool(201, T % 32 == 0)
      .set_bool(300, false).set_bool(301, false).set_bool(302, false);
  ComputeFunction fd = lib.function(
      nax ? "attn_steel_nax_h_bd128" : "attn_steel_h_bd128", fc);
  ASSERT_TRUE(fd.valid());
  struct AttnP {
    int B, H, D, qL, kL, gqa;
    float scale;
    int NQ, NK, NQa, NKa, qL_rem, kL_rem, qL_off;
    std::int64_t Qs[3], Ks[3], Vs[3], Os[3];
  };
  const int tq = nax ? 64 : 32, bkk = nax ? 32 : 16;
  SharedBuffer pb = mc->make_shared_buffer(sizeof(AttnP));
  auto* p = static_cast<AttnP*>(pb.contents());
  *p = AttnP{};
  p->B = 1; p->H = H; p->D = D; p->qL = T; p->kL = T; p->gqa = 1;
  p->scale = scale;
  p->NQ = (T + tq - 1) / tq; p->NK = (T + bkk - 1) / bkk;
  p->NQa = T / tq; p->NKa = T / bkk;
  p->qL_rem = T - p->NQa * tq; p->kL_rem = T - p->NKa * bkk;
  const std::int64_t st[3] = {(std::int64_t)H * T * D, (std::int64_t)T * D,
                              D};
  for (int i = 0; i < 3; ++i) {
    p->Qs[i] = p->Ks[i] = p->Vs[i] = p->Os[i] = st[i];
  }
  auto time_ = [&](auto&& body) {
    double best = 1e30;
    for (int r = 0; r < 4; ++r) {
      CommandStream s = mc->make_command_stream();
      const auto t0 = std::chrono::steady_clock::now();
      {
        ComputeEncoder enc = s.begin_compute();
        body(enc);
      }
      if (!s.commit().wait_ok(&err)) { return -1.0; }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      if (r > 0) { best = std::min(best, ms); }
    }
    return best;
  };
  const double dms = time_([&](ComputeEncoder& enc) {
    enc.set_function(fd);
    enc.set_buffer(0, bq); enc.set_buffer(1, bk); enc.set_buffer(2, bv);
    enc.set_buffer(3, out); enc.set_buffer(4, pb);
    enc.dispatch({32u * (unsigned)p->NQ, 4u * (unsigned)H, 1}, {32, 4, 1});
  });
  std::printf("[spark] bench %s %d x %d rows: dense %.2f ms\n",
              nax ? "nax" : "alu", H, T, dms);
  for (const char* mode : {"full", "topk_only"}) {
    for (float ratio : {0.05f, 0.1f, 0.2f}) {
      spark::Config cfg;
      cfg.enabled = true;
      cfg.topk_ratio = ratio;
      spark::parse_mode(mode, &cfg.reblock, &cfg.reweight);
      const double sms = time_([&](ComputeEncoder& enc) {
        sp->encode(enc, bq, bk, bv, out, H, T, D, seg0, n, scale, cfg,
                   &err);
      });
      std::printf("[spark] bench %-9s %3.0f%%: %.2f ms (%.2fx dense)\n",
                  mode, ratio * 100.0, sms, sms > 0 ? dms / sms : 0.0);
    }
  }
}
