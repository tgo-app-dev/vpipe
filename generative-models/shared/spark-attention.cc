#include "generative-models/shared/spark-attention.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

namespace vpipe {
namespace genai {
namespace spark {

bool
parse_mode(const std::string& name, bool* reblock, bool* reweight)
{
  if (name == "full") { *reblock = true; *reweight = true; return true; }
  if (name == "reblock_only") {
    *reblock = true; *reweight = false; return true;
  }
  if (name == "reweight_only") {
    *reblock = false; *reweight = true; return true;
  }
  if (name == "topk_only") {
    *reblock = false; *reweight = false; return true;
  }
  return false;
}

int
topk_count(float ratio, int blocks)
{
  if (blocks <= 0) { return 0; }
  // Python's round(): half to even, as the release's.
  // The ratio as the decimal it was written as (a float 0.1 is 0.1000000015,
  // which would turn 0.1 * 25 into 3 where the release's double gives 2).
  const double r6 = std::round((double)ratio * 1e6) / 1e6;
  const double x = r6 * (double)blocks;
  const double r = std::nearbyint(x);   // the default mode: half to even
  const int k = std::max(1, (int)r);
  return std::min(k, blocks);
}

std::vector<std::vector<Node>>
plan_tree(int blocks)
{
  std::vector<std::vector<Node>> levels;
  std::vector<Node> cur;
  if (blocks >= 2) { cur.push_back({0, blocks, (blocks + 1) / 2}); }
  while (!cur.empty()) {
    levels.push_back(cur);
    std::vector<Node> next;
    for (const Node& n : cur) {
      const int r = n.blocks - n.left;
      if (n.left >= 2) {
        next.push_back({n.start, n.left, (n.left + 1) / 2});
      }
      if (r >= 2) {
        next.push_back({n.start + n.left * kBlock, r, (r + 1) / 2});
      }
    }
    cur.swap(next);
  }
  return levels;
}

namespace {

// Second moment of rows `rows` of x (each D long), ridged.
std::vector<double>
moment(const float* x, int d, const std::vector<int>& rows, float ridge)
{
  std::vector<double> m((std::size_t)d * d, 0.0);
  for (int r : rows) {
    const float* xr = x + (std::size_t)r * d;
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j < d; ++j) {
        m[(std::size_t)i * d + j] += (double)xr[i] * (double)xr[j];
      }
    }
  }
  const double inv = rows.empty() ? 0.0 : 1.0 / (double)rows.size();
  double tr = 0.0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) { m[(std::size_t)i * d + j] *= inv; }
    tr += m[(std::size_t)i * d + i];
  }
  const double add = (double)ridge * tr / (double)d;
  for (int i = 0; i < d; ++i) { m[(std::size_t)i * d + i] += add; }
  return m;
}

// One side's order over the segment under metric M. x points at the
// head's [T, D] rows; the segment starts at row seg0.
std::vector<int>
order_side(const float* x, int d, int seg0, int n,
           const std::vector<double>& M, const Config& cfg)
{
  const int nb = n / kBlock;
  const int r = n - nb * kBlock;
  // ||x||_M^2 for every segment row.
  std::vector<double> n2((std::size_t)n, 0.0);
  std::vector<double> mx((std::size_t)d);
  for (int t = 0; t < n; ++t) {
    const float* xr = x + (std::size_t)(seg0 + t) * d;
    double s = 0.0;
    for (int i = 0; i < d; ++i) {
      double a = 0.0;
      for (int j = 0; j < d; ++j) {
        a += M[(std::size_t)i * d + j] * (double)xr[j];
      }
      s += a * (double)xr[i];
    }
    n2[(std::size_t)t] = s;
  }
  // The remainder: the r rows of largest norm, ties to the lower index.
  std::vector<int> idx((std::size_t)n);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<char> excluded((std::size_t)n, 0);
  if (r > 0) {
    std::vector<int> by = idx;
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) {
      return n2[(std::size_t)a] > n2[(std::size_t)b];
    });
    for (int i = 0; i < r; ++i) { excluded[(std::size_t)by[i]] = 1; }
  }
  std::vector<int> order;
  order.reserve((std::size_t)n);
  for (int t = 0; t < n; ++t) {
    if (!excluded[(std::size_t)t]) { order.push_back(t); }
  }
  for (int t = 0; t < n; ++t) {
    if (excluded[(std::size_t)t]) { order.push_back(t); }
  }
  const int L = cfg.landmarks;
  std::vector<int> tmp((std::size_t)nb * kBlock);
  for (const std::vector<Node>& level : plan_tree(nb)) {
    for (const Node& nd : level) {
      const int len = nd.blocks * kBlock;
      const int m = std::min(L, len);
      // Landmarks: the midpoints of m equal runs, weighted by run length.
      std::vector<int> lrow((std::size_t)m);
      std::vector<double> w((std::size_t)m);
      for (int i = 0; i < m; ++i) {
        const long lo = (long)i * len / m, hi = (long)(i + 1) * len / m;
        const long mid = ((long)(2 * i + 1) * len) / (2L * m);
        lrow[(std::size_t)i] = order[(std::size_t)(nd.start + mid)];
        w[(std::size_t)i] = (double)(hi - lo);
      }
      // P = M X^T (d x m), G = X P (m x m).
      std::vector<double> P((std::size_t)d * m, 0.0);
      for (int i = 0; i < d; ++i) {
        for (int c = 0; c < m; ++c) {
          const float* xr = x + (std::size_t)(seg0 + lrow[(std::size_t)c]) * d;
          double a = 0.0;
          for (int j = 0; j < d; ++j) {
            a += M[(std::size_t)i * d + j] * (double)xr[j];
          }
          P[(std::size_t)i * m + c] = a;
        }
      }
      std::vector<double> G((std::size_t)m * m, 0.0);
      for (int a = 0; a < m; ++a) {
        const float* xa = x + (std::size_t)(seg0 + lrow[(std::size_t)a]) * d;
        for (int c = 0; c < m; ++c) {
          double s = 0.0;
          for (int i = 0; i < d; ++i) {
            s += (double)xa[i] * P[(std::size_t)i * m + c];
          }
          G[(std::size_t)a * m + c] = s;
        }
      }
      std::vector<double> g((std::size_t)m);
      for (int a = 0; a < m; ++a) {
        g[(std::size_t)a] =
            std::sqrt(std::max(G[(std::size_t)a * m + a], 1e-30));
      }
      // Farthest pair by cosine.
      int sa = 0, sb = 1;
      double best = -1.0;
      for (int a = 0; a < m; ++a) {
        for (int b = a + 1; b < m; ++b) {
          const double cs = G[(std::size_t)a * m + b] /
                            (g[(std::size_t)a] * g[(std::size_t)b]);
          const double dist = 1.0 - cs;
          if (dist > best) { best = dist; sa = a; sb = b; }
        }
      }
      std::vector<double> cl((std::size_t)m, 0.0), cr((std::size_t)m, 0.0);
      cl[(std::size_t)sa] = 1.0;
      cr[(std::size_t)sb] = 1.0;
      auto cnorm = [&](const std::vector<double>& c) {
        double s = 0.0;
        for (int a = 0; a < m; ++a) {
          for (int b = 0; b < m; ++b) {
            s += c[(std::size_t)a] * G[(std::size_t)a * m + b] *
                 c[(std::size_t)b];
          }
        }
        return std::sqrt(std::max(s, 1e-30));
      };
      const double cap = (double)(nd.left * kBlock);
      for (int it = 0; it < cfg.iterations; ++it) {
        const double nl = cnorm(cl), nr = cnorm(cr);
        std::vector<double> dif((std::size_t)m);
        for (int a = 0; a < m; ++a) {
          double gl = 0.0, gr = 0.0;
          for (int b = 0; b < m; ++b) {
            gl += G[(std::size_t)a * m + b] * cl[(std::size_t)b];
            gr += G[(std::size_t)a * m + b] * cr[(std::size_t)b];
          }
          dif[(std::size_t)a] = (gl / nl - gr / nr) / g[(std::size_t)a];
        }
        std::vector<int> by((std::size_t)m);
        std::iota(by.begin(), by.end(), 0);
        std::stable_sort(by.begin(), by.end(), [&](int a, int b) {
          return dif[(std::size_t)a] > dif[(std::size_t)b];
        });
        double left = cap, sl = 0.0, sr = 0.0;
        std::vector<double> al((std::size_t)m, 0.0), ar((std::size_t)m, 0.0);
        for (int a : by) {
          const double take = std::min(w[(std::size_t)a], left);
          left -= take;
          al[(std::size_t)a] = take;
          ar[(std::size_t)a] = w[(std::size_t)a] - take;
          sl += take;
          sr += w[(std::size_t)a] - take;
        }
        for (int a = 0; a < m; ++a) {
          cl[(std::size_t)a] = sl > 0.0 ? al[(std::size_t)a] / sl : 0.0;
          cr[(std::size_t)a] = sr > 0.0 ? ar[(std::size_t)a] / sr : 0.0;
        }
      }
      const double nl = cnorm(cl), nr = cnorm(cr);
      std::vector<double> u((std::size_t)d, 0.0);
      for (int i = 0; i < d; ++i) {
        double s = 0.0;
        for (int c = 0; c < m; ++c) {
          s += P[(std::size_t)i * m + c] *
               (cl[(std::size_t)c] / nl - cr[(std::size_t)c] / nr);
        }
        u[(std::size_t)i] = s;
      }
      // Score the node's rows; the left child takes the nd.left * 64
      // largest, ties to the earlier position; both keep their order.
      std::vector<double> sc((std::size_t)len);
      for (int p = 0; p < len; ++p) {
        const int t = order[(std::size_t)(nd.start + p)];
        const float* xr = x + (std::size_t)(seg0 + t) * d;
        double s = 0.0;
        for (int i = 0; i < d; ++i) { s += (double)xr[i] * u[(std::size_t)i]; }
        sc[(std::size_t)p] =
            s / std::sqrt(std::max(n2[(std::size_t)t], 1e-30));
      }
      std::vector<int> by((std::size_t)len);
      std::iota(by.begin(), by.end(), 0);
      std::stable_sort(by.begin(), by.end(), [&](int a, int b) {
        return sc[(std::size_t)a] > sc[(std::size_t)b];
      });
      std::vector<char> is_left((std::size_t)len, 0);
      for (int i = 0; i < nd.left * kBlock; ++i) {
        is_left[(std::size_t)by[(std::size_t)i]] = 1;
      }
      int wl = 0, wr = nd.left * kBlock;
      for (int p = 0; p < len; ++p) {
        const int t = order[(std::size_t)(nd.start + p)];
        if (is_left[(std::size_t)p]) { tmp[(std::size_t)wl++] = t; }
        else                         { tmp[(std::size_t)wr++] = t; }
      }
      std::copy(tmp.begin(), tmp.begin() + len,
                order.begin() + nd.start);
    }
  }
  return order;
}

}  // namespace

Orders
reblock_rect(const float* q, int q_tokens, int q_seg0, int nq,
             const float* k, int k_tokens, int k_seg0, int nk, int heads,
             int d, const Config& cfg)
{
  Orders o;
  o.q.resize((std::size_t)heads * nq);
  o.k.resize((std::size_t)heads * nk);
  const int nbq = nq / kBlock, nbk = nk / kBlock;
  for (int h = 0; h < heads; ++h) {
    int* oq = o.q.data() + (std::size_t)h * nq;
    int* ok = o.k.data() + (std::size_t)h * nk;
    if (!cfg.reblock || nbq < 1 || nbk < 1) {
      std::iota(oq, oq + nq, 0);
      std::iota(ok, ok + nk, 0);
      continue;
    }
    const float* qh = q + (std::size_t)h * q_tokens * d;
    const float* kh = k + (std::size_t)h * k_tokens * d;
    std::vector<int> qrows, krows;
    for (int b = 0; b < nbq; ++b) {
      qrows.push_back(q_seg0 + b * kBlock + 32);
    }
    for (int b = 0; b < nbk; ++b) {
      krows.push_back(k_seg0 + b * kBlock + 32);
    }
    const std::vector<double> mq = moment(qh, d, qrows, cfg.ridge);
    const std::vector<double> mk = moment(kh, d, krows, cfg.ridge);
    const std::vector<int> a = order_side(qh, d, q_seg0, nq, mk, cfg);
    const std::vector<int> b = order_side(kh, d, k_seg0, nk, mq, cfg);
    std::copy(a.begin(), a.end(), oq);
    std::copy(b.begin(), b.end(), ok);
  }
  return o;
}

Orders
reblock(const float* q, const float* k, int heads, int tokens, int d,
        int seg0, int n, const Config& cfg)
{
  return reblock_rect(q, tokens, seg0, n, k, tokens, seg0, n, heads, d,
                      cfg);
}

void
dense(const float* q, const float* k, const float* v, int heads,
      int tokens, int d, float scale, float* out)
{
  std::vector<double> s((std::size_t)tokens);
  for (int h = 0; h < heads; ++h) {
    const float* qh = q + (std::size_t)h * tokens * d;
    const float* kh = k + (std::size_t)h * tokens * d;
    const float* vh = v + (std::size_t)h * tokens * d;
    for (int i = 0; i < tokens; ++i) {
      double mx = -1e300;
      for (int j = 0; j < tokens; ++j) {
        double a = 0.0;
        for (int c = 0; c < d; ++c) {
          a += (double)qh[(std::size_t)i * d + c] *
               (double)kh[(std::size_t)j * d + c];
        }
        s[(std::size_t)j] = a * scale;
        mx = std::max(mx, s[(std::size_t)j]);
      }
      double den = 0.0;
      std::vector<double> acc((std::size_t)d, 0.0);
      for (int j = 0; j < tokens; ++j) {
        const double p = std::exp(s[(std::size_t)j] - mx);
        den += p;
        for (int c = 0; c < d; ++c) {
          acc[(std::size_t)c] += p * (double)vh[(std::size_t)j * d + c];
        }
      }
      for (int c = 0; c < d; ++c) {
        out[((std::size_t)h * tokens + i) * d + c] =
            (float)(acc[(std::size_t)c] / den);
      }
    }
  }
}

namespace {

// Rows a query attends exactly, over keys [0, tokens) with keys `keys`:
// the plain softmax, into `o`.
void
dense_row_(const float* qr, const float* kh, const float* vh, int tokens,
           int d, float scale, float* o)
{
  std::vector<double> s((std::size_t)tokens);
  double mx = -1e300;
  for (int j = 0; j < tokens; ++j) {
    double a = 0.0;
    for (int c = 0; c < d; ++c) {
      a += (double)qr[c] * (double)kh[(std::size_t)j * d + c];
    }
    s[(std::size_t)j] = a * scale;
    mx = std::max(mx, s[(std::size_t)j]);
  }
  double den = 0.0;
  std::vector<double> acc((std::size_t)d, 0.0);
  for (int j = 0; j < tokens; ++j) {
    const double p = std::exp(s[(std::size_t)j] - mx);
    den += p;
    for (int c = 0; c < d; ++c) {
      acc[(std::size_t)c] += p * (double)vh[(std::size_t)j * d + c];
    }
  }
  for (int c = 0; c < d; ++c) { o[c] = (float)(acc[(std::size_t)c] / den); }
}

}  // namespace

void
forward_rect(const float* q, int q_tokens, int q_seg0, int nq,
             const float* k, const float* v, int k_tokens, int k_seg0,
             int nk, int heads, int d, float scale, const Config& cfg,
             float* out, const Orders* orders, Stats* stats)
{
  const int nbq = nq / kBlock, nbk = nk / kBlock;
  if (nbq < 1 || nbk < 1) {
    for (int h = 0; h < heads; ++h) {
      for (int t = 0; t < q_tokens; ++t) {
        dense_row_(q + ((std::size_t)h * q_tokens + t) * d,
                   k + (std::size_t)h * k_tokens * d,
                   v + (std::size_t)h * k_tokens * d, k_tokens, d, scale,
                   out + ((std::size_t)h * q_tokens + t) * d);
      }
    }
    return;
  }
  Orders own;
  if (orders == nullptr) {
    own = reblock_rect(q, q_tokens, q_seg0, nq, k, k_tokens, k_seg0, nk,
                       heads, d, cfg);
    orders = &own;
  }
  const int kk = topk_count(cfg.topk_ratio, nbk);
  const int qplaced = nbq * kBlock, kplaced = nbk * kBlock;
  for (int h = 0; h < heads; ++h) {
    const float* qh = q + (std::size_t)h * q_tokens * d;
    const float* kh = k + (std::size_t)h * k_tokens * d;
    const float* vh = v + (std::size_t)h * k_tokens * d;
    float* oh = out + (std::size_t)h * q_tokens * d;
    const int* pq = orders->q.data() + (std::size_t)h * nq;
    const int* pk = orders->k.data() + (std::size_t)h * nk;
    auto krow = [&](int b, int i) {   // key row of key i in block b
      return k_seg0 + pk[b * kBlock + i];
    };
    // Exact keys every sparse query reads: outside the key segment, and
    // the key remainder.
    std::vector<int> sinks;
    for (int t = 0; t < k_tokens; ++t) {
      if (t < k_seg0 || t >= k_seg0 + nk) { sinks.push_back(t); }
    }
    for (int i = kplaced; i < nk; ++i) { sinks.push_back(k_seg0 + pk[i]); }
    // Block means: the query blocks' (and their mean, the anchor) and the
    // key blocks'.
    std::vector<double> qc((std::size_t)nbq * d, 0.0);
    std::vector<double> kc((std::size_t)nbk * d, 0.0);
    std::vector<double> anchor((std::size_t)d, 0.0);
    for (int b = 0; b < nbq; ++b) {
      for (int i = 0; i < kBlock; ++i) {
        const float* qr = qh + (std::size_t)(q_seg0 + pq[b * kBlock + i]) * d;
        for (int c = 0; c < d; ++c) { qc[(std::size_t)b * d + c] += qr[c]; }
      }
      for (int c = 0; c < d; ++c) {
        qc[(std::size_t)b * d + c] /= kBlock;
        anchor[(std::size_t)c] += qc[(std::size_t)b * d + c] / nbq;
      }
    }
    for (int b = 0; b < nbk; ++b) {
      for (int i = 0; i < kBlock; ++i) {
        const float* kr = kh + (std::size_t)krow(b, i) * d;
        for (int c = 0; c < d; ++c) { kc[(std::size_t)b * d + c] += kr[c]; }
      }
      for (int c = 0; c < d; ++c) { kc[(std::size_t)b * d + c] /= kBlock; }
    }
    // Summaries.
    std::vector<double> ak((std::size_t)nbk * d), av((std::size_t)nbk * d);
    std::vector<double> lm((std::size_t)nbk);
    for (int b = 0; b < nbk; ++b) {
      if (!cfg.reweight) {
        for (int c = 0; c < d; ++c) {
          ak[(std::size_t)b * d + c] = kc[(std::size_t)b * d + c];
          double s = 0.0;
          for (int i = 0; i < kBlock; ++i) {
            s += vh[(std::size_t)krow(b, i) * d + c];
          }
          av[(std::size_t)b * d + c] = s / kBlock;
        }
        lm[(std::size_t)b] = std::log((double)kBlock);
        continue;
      }
      double z[kBlock];
      double mx = -1e300;
      for (int i = 0; i < kBlock; ++i) {
        const float* kr = kh + (std::size_t)krow(b, i) * d;
        double s = 0.0;
        for (int c = 0; c < d; ++c) { s += anchor[(std::size_t)c] * kr[c]; }
        z[i] = s * scale;
        mx = std::max(mx, z[i]);
      }
      double den = 0.0;
      for (int i = 0; i < kBlock; ++i) {
        z[i] = std::exp(z[i] - mx);
        den += z[i];
      }
      double dot = 0.0;
      for (int c = 0; c < d; ++c) {
        double sk = 0.0, sv = 0.0;
        for (int i = 0; i < kBlock; ++i) {
          sk += z[i] * kh[(std::size_t)krow(b, i) * d + c];
          sv += z[i] * vh[(std::size_t)krow(b, i) * d + c];
        }
        ak[(std::size_t)b * d + c] = sk / den;
        av[(std::size_t)b * d + c] = sv / den;
        dot += anchor[(std::size_t)c] * sk / den;
      }
      lm[(std::size_t)b] = mx + std::log(den) - dot * scale;
    }
    // Routing and the merged softmax, query block by query block.
    std::vector<double> rs((std::size_t)nbk);
    std::vector<int> ord((std::size_t)nbk);
    std::vector<char> keep((std::size_t)nbk);
    for (int qb = 0; qb < nbq; ++qb) {
      for (int b = 0; b < nbk; ++b) {
        double s = 0.0;
        for (int c = 0; c < d; ++c) {
          s += qc[(std::size_t)qb * d + c] * kc[(std::size_t)b * d + c];
        }
        rs[(std::size_t)b] = s;
      }
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return rs[(std::size_t)a] > rs[(std::size_t)b];
      });
      std::fill(keep.begin(), keep.end(), 0);
      for (int i = 0; i < kk; ++i) {
        keep[(std::size_t)ord[(std::size_t)i]] = 1;
      }
      if (stats != nullptr) {
        stats->exact_blocks += kk;
        stats->total_blocks += nbk;
      }
      for (int i = 0; i < kBlock; ++i) {
        const int row = q_seg0 + pq[qb * kBlock + i];
        const float* qr = qh + (std::size_t)row * d;
        std::vector<double> lg;
        std::vector<const double*> vd;
        std::vector<const float*> vf;
        auto dotk = [&](const float* kr) {
          double s = 0.0;
          for (int c = 0; c < d; ++c) { s += (double)qr[c] * kr[c]; }
          return s * scale;
        };
        for (int b = 0; b < nbk; ++b) {
          if (keep[(std::size_t)b]) {
            for (int j = 0; j < kBlock; ++j) {
              const float* kr = kh + (std::size_t)krow(b, j) * d;
              lg.push_back(dotk(kr));
              vf.push_back(vh + (std::size_t)krow(b, j) * d);
              vd.push_back(nullptr);
            }
          } else {
            double s = 0.0;
            for (int c = 0; c < d; ++c) {
              s += (double)qr[c] * ak[(std::size_t)b * d + c];
            }
            lg.push_back(s * scale + lm[(std::size_t)b]);
            vf.push_back(nullptr);
            vd.push_back(&av[(std::size_t)b * d]);
          }
        }
        for (int t : sinks) {
          lg.push_back(dotk(kh + (std::size_t)t * d));
          vf.push_back(vh + (std::size_t)t * d);
          vd.push_back(nullptr);
        }
        double mx = -1e300;
        for (double x : lg) { mx = std::max(mx, x); }
        double den = 0.0;
        std::vector<double> acc((std::size_t)d, 0.0);
        for (std::size_t j = 0; j < lg.size(); ++j) {
          const double p = std::exp(lg[j] - mx);
          den += p;
          for (int c = 0; c < d; ++c) {
            acc[(std::size_t)c] +=
                p * (vf[j] != nullptr ? (double)vf[j][c] : vd[j][c]);
          }
        }
        for (int c = 0; c < d; ++c) {
          oh[(std::size_t)row * d + c] = (float)(acc[(std::size_t)c] / den);
        }
      }
    }
    // Dense rows: outside the query segment, and the query remainder.
    std::vector<int> drows;
    for (int t = 0; t < q_tokens; ++t) {
      if (t < q_seg0 || t >= q_seg0 + nq) { drows.push_back(t); }
    }
    for (int i = qplaced; i < nq; ++i) { drows.push_back(q_seg0 + pq[i]); }
    for (int row : drows) {
      dense_row_(qh + (std::size_t)row * d, kh, vh, k_tokens, d, scale,
                 oh + (std::size_t)row * d);
    }
  }
}

void
forward(const float* q, const float* k, const float* v, int heads,
        int tokens, int d, int seg0, int n, float scale, const Config& cfg,
        float* out, const Orders* orders, Stats* stats)
{
  if (n / kBlock < 1) {
    dense(q, k, v, heads, tokens, d, scale, out);
    return;
  }
  forward_rect(q, tokens, seg0, n, k, v, tokens, seg0, n, heads, d, scale,
               cfg, out, orders, stats);
}

}  // namespace spark
}  // namespace genai
}  // namespace vpipe
