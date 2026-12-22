#ifndef GENERATIVE_MODELS_SHARED_SPARK_ATTENTION_H
#define GENERATIVE_MODELS_SHARED_SPARK_ATTENTION_H

#include "generative-models/shared/accel-settings.h"

// Spark-Attn: adaptive block-sparse attention by REBLOCKING and
// REWEIGHTING (Tang et al. 2026, arXiv:2611.24256; zechengtang/Spark-H3,
// Apache-2.0). A from-scratch implementation of the published method
// against that repository's sources and documents (docs/reblock_overview,
// docs/spark_reweight_derivation, h3_sparse_attention/README); no code is
// copied.
//
// THE IDEA, AGAINST SOL'S. Sol-Attn routes 64-token blocks in the
// sequence's own order and summarises a skipped block by its centroid.
// Spark keeps the block sparsity and changes what a block IS and what a
// skipped one SAYS:
//
//   * REBLOCK. Per head, the sparse segment's queries and keys are each
//     permuted so a 64-row block holds rows that attend alike: queries
//     under the KEYS' second moment, keys under the QUERIES' (so a
//     distance is a difference in attention scores, not in geometry),
//     cosine, split recursively at exact block capacity. Q and K get
//     their own orders; V follows K. Output rows go back to the caller's
//     order.
//   * ROUTE. Each query block keeps a fixed share (`topk_ratio`, 10%) of
//     the segment's key blocks exactly, by the block means' scores. No
//     local band: after reblocking there is no locality to protect.
//   * REWEIGHT. A skipped key block enters the softmax as ONE term built
//     around a representative query `a` (the mean of every sparse query
//     of the head): p = softmax(a.k_i / sqrt d) over the block,
//
//       AK = sum p_i k_i,   AV = sum p_i v_i,
//       LM = logsumexp(a.k_i / sqrt d) - a.AK / sqrt d,
//
//     and a query q weighs it exp(q.AK / sqrt d + LM) with value AV. At
//     q = a that is the block's exact log-mass and its value AND the
//     log-mass gradient; elsewhere a first-order expansion. LM is the
//     entropy of p: the effective number of keys the term stands for.
//
// WHAT STAYS EXACT, as in the release's MiniMax-H3 integration: every
// row outside the sparse SEGMENT (H3: the prompt, soundtrack and
// conditioning before the target video) is an exact key for every query
// and a dense query row; so are the segment's REMAINDER rows -- the n %
// 64 a whole-block layout cannot place, chosen as the rows of largest
// metric norm (the release's rule), on each side separately.
//
// WHAT DIFFERS FROM THE RELEASE, DELIBERATELY. The release splits a node
// into up to 16 children at once through a 15-node binary PROXY tree fit
// on one set of 32 landmarks. Here every binary split fits its own 32
// landmarks -- the same fit (farthest-pair seeds, two capacity-weighted
// mean updates, a normalised-centre difference as the direction) at
// every level -- which is the same tree with fresher landmarks below the
// first split of each group. The M2 samples are the midpoints of the
// segment's 64-row blocks in raster order (the release takes them along
// a Hilbert curve). Neither is a bitwise reproduction; both are the
// method.
//
// Sequence layout is HEAD-MAJOR [H, T, D] throughout, as Sol's.

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace spark {

// The block size is the method's: routing, summaries and reblocking all
// place rows in 64s.
inline constexpr int kBlock = 64;

struct Config {
  bool  enabled      = false;
  // Key blocks a query block keeps exactly, as a share of the segment's
  // whole blocks: max(1, round-half-even(ratio * blocks)).
  float topk_ratio   = 0.1f;
  // Leading transformer blocks left dense (the release: 0).
  int   dense_layers = 0;
  // A forward shorter than this is left dense (the release: 8192 packed
  // tokens -- the fused path's crossover there).
  int   min_tokens   = 8192;
  // The two components (the release's four public modes are these two
  // switches: topk_only, reblock_only, reweight_only, full).
  bool  reblock      = true;
  bool  reweight     = true;
  // The landmark fit.
  int   landmarks    = 32;
  int   iterations   = 2;
  // Trace-scaled ridge on the second moments: M + eps * tr(M) / D * I.
  float ridge        = 1e-3f;
};

// The keys (accel-settings.h) read out of a bag; header-only, as Sol's.
inline Config
config_from_flex(const FlexData* bag)
{
  Config c;
  c.enabled    = accel::flag(bag, accel::kSparkAttn, c.enabled);
  c.topk_ratio =
      (float)accel::real(bag, accel::kSparkTopk, (double)c.topk_ratio);
  c.dense_layers =
      (int)accel::integer(bag, accel::kSparkDenseLayers, c.dense_layers);
  c.min_tokens =
      (int)accel::integer(bag, accel::kSparkMinTokens, c.min_tokens);
  const std::string mode = accel::text(bag, accel::kSparkMode, "full");
  c.reblock  = mode == "full" || mode == "reblock_only";
  c.reweight = mode == "full" || mode == "reweight_only";
  return c;
}

// "full" | "reblock_only" | "reweight_only" | "topk_only".
bool parse_mode(const std::string& name, bool* reblock, bool* reweight);

// Key blocks a query block keeps: max(1, round-half-even(ratio * n)),
// at most n.
int topk_count(float ratio, int blocks);

// ---- the reblocking tree, which the host plans and the GPU runs -------
//
// A node is a contiguous run of the permuted order, a whole number of
// blocks long. Level 0 is the root over the segment's `blocks` whole
// blocks; a node of b >= 2 blocks splits into ceil(b/2) and floor(b/2).
// The plan is the same for every head and both sides.
struct Node {
  int start;    // first row of the node, in the permuted order
  int blocks;   // blocks it holds
  int left;     // blocks its left child takes
};
// Nodes that SPLIT at each level, level by level (leaves are not listed).
std::vector<std::vector<Node>> plan_tree(int blocks);

// ---- the CPU oracle ---------------------------------------------------

// Per-head row orders over the segment's n rows (segment-local indices):
// [blocks * 64 placed rows | n % 64 remainder rows, ascending].
struct Orders {
  std::vector<int> q;   // [H, n]
  std::vector<int> k;   // [H, n]
};

// The reblocking alone. q/k head-major [H, T, D] fp32; the segment is
// rows [seg0, seg0 + n). Without cfg.reblock the order is the identity
// (the remainder the segment's last n % 64 rows).
Orders reblock(const float* q, const float* k, int heads, int tokens,
               int d, int seg0, int n, const Config& cfg);

// What a forward routed.
struct Stats {
  long long exact_blocks = 0;   // (query block, video key block) pairs
  long long total_blocks = 0;
};

// The whole forward: q/k/v/out head-major [H, T, D] fp32. `orders`, when
// given, replaces the reblocking (so the GPU's orders can be checked
// apart from its attention).
void forward(const float* q, const float* k, const float* v, int heads,
             int tokens, int d, int seg0, int n, float scale,
             const Config& cfg, float* out, const Orders* orders = nullptr,
             Stats* stats = nullptr);

// RECTANGULAR: queries that are not the keys. q/out head-major
// [H, q_tokens, D], the query segment rows [q_seg0, q_seg0 + nq); k/v
// [H, k_tokens, D], the key segment [k_seg0, k_seg0 + nk). Query rows
// outside their segment (and the query remainder) are dense over every
// key; key rows outside theirs (and the key remainder) exact for every
// sparse query. Orders: q [H, nq], k [H, nk]. The square forms are these
// at q == k and equal sides.
Orders reblock_rect(const float* q, int q_tokens, int q_seg0, int nq,
                    const float* k, int k_tokens, int k_seg0, int nk,
                    int heads, int d, const Config& cfg);
void forward_rect(const float* q, int q_tokens, int q_seg0, int nq,
                  const float* k, const float* v, int k_tokens, int k_seg0,
                  int nk, int heads, int d, float scale, const Config& cfg,
                  float* out, const Orders* orders = nullptr,
                  Stats* stats = nullptr);

// Dense attention, for the tests.
void dense(const float* q, const float* k, const float* v, int heads,
           int tokens, int d, float scale, float* out);

}  // namespace spark
}  // namespace genai
}  // namespace vpipe

#endif  // GENERATIVE_MODELS_SHARED_SPARK_ATTENTION_H
