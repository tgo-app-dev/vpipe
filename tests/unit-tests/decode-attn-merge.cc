// decode-attn-merge.cc -- the decode GQA attention set's merges and the
// set itself over a paged context.
//
// merge3_merges_as_f64: sdpa_gqa_merge3_f16 (the wide merge vec2 takes)
//   and sdpa_gqa_merge2_f16 against an f64 merge of the same partials, at
//   every split count the set runs (32 .. kMaxSplit), with blocks that saw
//   no key (m = -inf) and one head where every block did not; f16 / bf16.
// the_set_attends_a_paged_context: DecodeGqaAttnSet (untuned: vec2 at its
//   split for the position) over a pool of partial, out-of-order pages
//   against an f64 attention, at positions in each split regime -- and
//   dispatch_rows' rows equal to one-row dispatches bit for bit.

#include "minitest.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/session.h"
#include "generative-models/shared/kernel-autotune.h"
#include "generative-models/shared/kernel-sets/decode-gqa-attn-set.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::metal_compute;

namespace {

std::uint16_t enc_(float f, bool bf16)
{
  if (bf16) {
    std::uint32_t x; std::memcpy(&x, &f, 4);
    x += 0x7fffu + ((x >> 16) & 1u);
    return (std::uint16_t)(x >> 16);
  }
  _Float16 h = (_Float16)f;
  std::uint16_t u; std::memcpy(&u, &h, 2); return u;
}
float dec_(std::uint16_t u, bool bf16)
{
  if (bf16) {
    std::uint32_t x = (std::uint32_t)u << 16;
    float f; std::memcpy(&f, &x, 4); return f;
  }
  _Float16 h; std::memcpy(&h, &u, 2); return (float)h;
}

double rel_(const std::vector<float>& a, const std::vector<double>& b)
{
  double n = 0, d = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    const double e = a[i] - b[i];
    n += e * e; d += b[i] * b[i];
  }
  return std::sqrt(n / std::max(d, 1e-300));
}

MetalCompute* mc_(Session& s)
{
  MetalCompute* mc = s.metal_compute();
  return (mc != nullptr && mc->valid()) ? mc : nullptr;
}

}  // namespace

TEST(decode_attn_merge, merge3_merges_as_f64)
{
  Session sess;
  MetalCompute* mc = mc_(sess);
  if (mc == nullptr) { return; }
  const int D = 256, heads = 24;
  for (const bool bf16 : {false, true}) {
    ComputeLibrary lib = mc->load_library(bf16 ? "sdpa_bf16" : "sdpa");
    ComputeFunction m2 = lib.function("sdpa_gqa_merge2_f16");
    ComputeFunction m3 = lib.function("sdpa_gqa_merge3_f16");
    ASSERT_TRUE(m2.valid() && m3.valid());
    if (!m2.valid() || !m3.valid()) { return; }
    for (const int S : {32, 128, 256, 512}) {
      std::mt19937 rng(17 + S);
      std::normal_distribution<float> nd(0.f, 1.f);
      std::vector<float> o((std::size_t)heads * S * D), m(heads * S),
          l(heads * S);
      for (int h = 0; h < heads; ++h) {
        for (int b = 0; b < S; ++b) {
          const std::size_t i = (std::size_t)h * S + b;
          // a quarter of the blocks saw no key; head 5 none at all
          const bool empty = h == 5 || (b % 4) == 3;
          m[i] = empty ? -INFINITY : 3.0f * nd(rng);
          l[i] = empty ? 0.f : 1.f + 20.f * std::abs(nd(rng));
          for (int d = 0; d < D; ++d) {
            o[i * D + d] = empty ? 0.f : l[i] * nd(rng);
          }
        }
      }
      std::vector<double> ref((std::size_t)heads * D, 0.0);
      for (int h = 0; h < heads; ++h) {
        double mx = -INFINITY;
        for (int b = 0; b < S; ++b) { mx = std::max(mx, (double)m[h * S + b]); }
        if (!(mx > -INFINITY)) { continue; }
        double se = 0;
        for (int b = 0; b < S; ++b) {
          se += std::exp((double)m[h * S + b] - mx) * l[h * S + b];
        }
        for (int d = 0; d < D; ++d) {
          double acc = 0;
          for (int b = 0; b < S; ++b) {
            const std::size_t i = (std::size_t)h * S + b;
            acc += std::exp((double)m[i] - mx) * o[i * D + d];
          }
          ref[(std::size_t)h * D + d] = acc / se;
        }
      }
      auto f32 = [&](const std::vector<float>& x) {
        SharedBuffer b = mc->make_shared_buffer(x.size() * 4);
        std::memcpy(b.contents(), x.data(), x.size() * 4);
        return b;
      };
      SharedBuffer ob = f32(o), mb = f32(m), lb = f32(l);
      double rr[2] = {0, 0};
      for (int which = 0; which < 2; ++which) {
        SharedBuffer out = mc->make_shared_buffer((std::size_t)heads * D * 2);
        CommandStream st = mc->make_command_stream();
        {
          ComputeEncoder enc = st.begin_compute();
          enc.set_function(which == 0 ? m2 : m3);
          enc.set_buffer(0, ob); enc.set_buffer(1, lb); enc.set_buffer(2, mb);
          enc.set_buffer(3, out);
          enc.set_constant(4, D); enc.set_constant(5, S);
          if (which == 0) {
            enc.dispatch({1024, (unsigned)heads, 1}, {1024, 1, 1});
          } else {
            enc.dispatch({(unsigned)D, (unsigned)(heads * 16), 1},
                         {32, 16, 1});
          }
        }
        ASSERT_TRUE(st.commit().wait_ok());
        std::vector<float> got((std::size_t)heads * D);
        const auto* u = static_cast<const std::uint16_t*>(out.contents());
        bool zero5 = true;
        for (std::size_t i = 0; i < got.size(); ++i) {
          got[i] = dec_(u[i], bf16);
          if (i / D == 5 && got[i] != 0.f) { zero5 = false; }
        }
        // A head no block saw writes 0, not NaN -- merge3 only: merge2
        // reads exp(-inf - -inf) there. The set never makes one (every
        // block below the position sees a key), so merge2 is held to the
        // other heads.
        if (which == 1) { EXPECT_TRUE(zero5); }
        if (which == 0) {
          for (int d = 0; d < D; ++d) { got[(std::size_t)5 * D + d] = 0.f; }
        }
        rr[which] = rel_(got, ref);
      }
      std::printf("[decode_attn_merge] %s S %3d: from f64 merge2 %.2e  "
                  "merge3 %.2e\n", bf16 ? "bf16" : "f16 ", S, rr[0], rr[1]);
      // both at the output's rounding
      const double bar = bf16 ? 4e-3 : 5e-4;
      EXPECT_TRUE(rr[0] < bar);
      EXPECT_TRUE(rr[1] < bar);
    }
  }
}

TEST(decode_attn_merge, the_set_attends_a_paged_context)
{
  Session sess;
  MetalCompute* mc = mc_(sess);
  if (mc == nullptr) { return; }
  const int D = 256, Hq = 16, Hkv = 2, G = Hq / Hkv, PT = 512;
  const int max_pos = 20000;           // past the 512-split line (16k)
  const int n_pages = (max_pos + PT - 1) / PT + 2;
  for (const bool bf16 : {false, true}) {
    ComputeLibrary lib = mc->load_library(bf16 ? "sdpa_bf16" : "sdpa");
    genai::DecodeGqaAttnSet set;
    ASSERT_TRUE(set.load(lib, bf16));
    genai::TuningReport rep;
    set.prepare(mc, {D, Hq, Hkv}, rep, /*measure=*/false);
    ASSERT_TRUE(set.ready());
    if (!set.ready()) { return; }
    // pages out of order, the first two partial (a branch's shared prefix
    // ends mid-page; its own tokens start on a fresh one)
    std::vector<int> table;
    std::vector<int> page_of_pos(max_pos + 1), slot_of_pos(max_pos + 1);
    {
      int pos = 0, pg = 0;
      std::vector<int> pids(n_pages);
      for (int i = 0; i < n_pages; ++i) { pids[i] = (i * 7) % n_pages; }
      while (pos <= max_pos) {
        const int nvalid = pg == 0 ? 300 : (pg == 1 ? 17 : PT);
        const int take = std::min(nvalid, max_pos + 1 - pos);
        table.push_back(pids[pg]); table.push_back(take);
        table.push_back(pos);
        for (int t = 0; t < take; ++t) {
          page_of_pos[pos + t] = pids[pg]; slot_of_pos[pos + t] = t;
        }
        pos += take; ++pg;
      }
    }
    const int pages_used = (int)table.size() / 3;
    const std::size_t pool = (std::size_t)n_pages * Hkv * PT * D;
    std::mt19937 rng(bf16 ? 5 : 3);
    std::normal_distribution<float> nd(0.f, 1.f);
    SharedBuffer kb = mc->make_shared_buffer(pool * 2);
    SharedBuffer vb = mc->make_shared_buffer(pool * 2);
    auto* ku = static_cast<std::uint16_t*>(kb.contents());
    auto* vu = static_cast<std::uint16_t*>(vb.contents());
    for (std::size_t i = 0; i < pool; ++i) {
      ku[i] = enc_(nd(rng), bf16); vu[i] = enc_(nd(rng), bf16);
    }
    SharedBuffer pgt = mc->make_shared_buffer(table.size() * 4);
    std::memcpy(pgt.contents(), table.data(), table.size() * 4);
    const int rows = 4;
    SharedBuffer qb = mc->make_shared_buffer((std::size_t)rows * Hq * D * 2);
    auto* qu = static_cast<std::uint16_t*>(qb.contents());
    for (int i = 0; i < rows * Hq * D; ++i) {
      qu[i] = enc_(2.0f * nd(rng), bf16);
    }
    const float scale = 1.0f / 16.0f;
    const std::size_t rp = (std::size_t)rows * Hq *
                           genai::DecodeGqaAttnSet::kMaxSplit;
    SharedBuffer ro = mc->make_shared_buffer(rp * D * 4);
    SharedBuffer rm = mc->make_shared_buffer(rp * 4);
    SharedBuffer rl = mc->make_shared_buffer(rp * 4);
    for (const int pos : {900, 6000, 12000, 16500, max_pos - rows}) {
      SharedBuffer one = mc->make_shared_buffer((std::size_t)rows * Hq * D * 2);
      SharedBuffer all = mc->make_shared_buffer((std::size_t)rows * Hq * D * 2);
      CommandStream st = mc->make_command_stream();
      {
        ComputeEncoder enc = st.begin_compute();
        genai::DecodeGqaAttnSet::Attn a;
        a.kpool = &kb; a.vpool = &vb; a.page_table = &pgt;
        a.page_tokens = PT; a.n_pages = pages_used; a.scale = scale;
        a.q = &qb; a.out = &one;
        for (int r = 0; r < rows; ++r) {
          a.q_off = a.out_off = (std::size_t)r * Hq * D * 2;
          a.pos = pos + r;
          set.dispatch(enc, a);
        }
        a.q_off = a.out_off = 0; a.pos = pos; a.out = &all;
        set.dispatch_rows(enc, a, rows, ro, rm, rl);
      }
      ASSERT_TRUE(st.commit().wait_ok());
      // f64 attention for row 0
      std::vector<double> ref((std::size_t)Hq * D);
      for (int h = 0; h < Hq; ++h) {
        const int kv = h / G;
        std::vector<double> sc(pos + 1);
        double mx = -INFINITY;
        for (int t = 0; t <= pos; ++t) {
          const std::size_t base =
              ((std::size_t)page_of_pos[t] * Hkv + kv) * PT * D +
              (std::size_t)slot_of_pos[t] * D;
          double s = 0;
          for (int d = 0; d < D; ++d) {
            s += (double)dec_(qu[h * D + d], bf16) * dec_(ku[base + d], bf16);
          }
          sc[t] = s * scale; mx = std::max(mx, sc[t]);
        }
        double se = 0;
        for (int t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); se += sc[t]; }
        for (int d = 0; d < D; ++d) {
          double acc = 0;
          for (int t = 0; t <= pos; ++t) {
            const std::size_t base =
                ((std::size_t)page_of_pos[t] * Hkv + kv) * PT * D +
                (std::size_t)slot_of_pos[t] * D;
            acc += sc[t] * dec_(vu[base + d], bf16);
          }
          ref[(std::size_t)h * D + d] = acc / se;
        }
      }
      const auto* o1 = static_cast<const std::uint16_t*>(one.contents());
      const auto* oa = static_cast<const std::uint16_t*>(all.contents());
      std::vector<float> got((std::size_t)Hq * D);
      for (std::size_t i = 0; i < got.size(); ++i) { got[i] = dec_(o1[i], bf16); }
      const double r = rel_(got, ref);
      const bool same = std::memcmp(o1, oa, (std::size_t)rows * Hq * D * 2) == 0;
      std::printf("[decode_attn_merge] %s pos %5d (%s@%d): from f64 %.2e, "
                  "rows == one-row dispatches %s\n", bf16 ? "bf16" : "f16 ",
                  pos, set.kernel_name(pos), set.split_for(pos), r,
                  same ? "yes" : "NO");
      EXPECT_TRUE(r < (bf16 ? 6e-3 : 1e-3));
      EXPECT_TRUE(same);
    }
  }
}
