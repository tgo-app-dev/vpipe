// Vidu-S3 Pro's W4A8 kernels (gpu-kernels/metal/quant/vidu_w4a8.metal)
// held BIT FOR BIT to a host restatement of the release's arithmetic
// (triton_ops/w4a8.py and moe.py, read as data): the activation quantizer
// (f32 smoothing, IEEE division, ties to even) and the GEMM (an int32 dot,
// then (acc * row scale) * channel scale in f32, one rounding). Synthetic
// weights in the stored layout: a dense projection at a depth past the
// f32 flush (2304) and one at a K the 128-padding zeroes (300); a
// row-split one in four segments; and the routed experts -- fc1 column-
// split with its ranks outside the experts, the GELU fused, then fc2
// row-split in four segments -- over the sort's padded tiles. No
// checkpoint.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/session.h"
#include "generative-models/relayvsr/relayvsr-ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#pragma clang fp contract(off)

using namespace vpipe;
using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::ComputeLibrary;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

struct QuantParams {
  int  rows, k, ks, nseg;
  long ldx;
  int  ks_in, gather, grouped, maxm;
  long inv_e, inv_s;
};

struct GemmParams {
  int  m, n, ks, nseg, nr;
  long ldy;
  long w_s, w_r, w_e;
  long g_s, g_r, g_e;
  long c_s, c_r, c_e;
  int  grouped, epi;
};

constexpr float kInv127 = 0.007874015718698502f;

std::uint16_t
to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  const std::uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
  return (std::uint16_t)((u + r) >> 16);
}

float
from_bf16_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Rng {
  std::uint32_t s;
  std::uint32_t next()
  {
    s = s * 1664525u + 1013904223u;
    return s;
  }
  float unif() { return (float)((next() >> 8) * (1.0 / 16777216.0)); }
};

// One stored W4A8 matrix block: rows x ks (padded) with its scales.
struct Block {
  std::vector<std::uint8_t> w, g;
  std::vector<float> c;
};

Block
make_block_(Rng& r, int rows, int ks, int k, int gmax = 17)
{
  Block b;
  b.w.resize((std::size_t)rows * ks / 2);
  b.g.resize((std::size_t)rows * ks / 16);
  b.c.resize((std::size_t)rows);
  for (auto& v : b.w) { v = (std::uint8_t)(r.next() >> 24); }
  for (auto& v : b.g) { v = (std::uint8_t)(1 + r.next() % (unsigned)gmax); }
  for (auto& v : b.c) { v = 1e-3f * (0.5f + r.unif()); }
  // Padded columns hold zero weights, as the release's do.
  for (int n = 0; n < rows; ++n) {
    for (int kk = k; kk < ks; ++kk) {
      const int byte = (kk / 128) * 64 + kk % 64;
      std::uint8_t& v = b.w[(std::size_t)n * ks / 2 + byte];
      v = (kk % 128) < 64 ? (std::uint8_t)(v & 0xF0) : (std::uint8_t)(v & 0x0F);
    }
  }
  return b;
}

int
weight_(const Block& b, int ks, int n, int k)
{
  const int byte = (k / 128) * 64 + k % 64;
  const int v = b.w[(std::size_t)n * ks / 2 + byte];
  const int nib = (v >> (((k % 128) / 64) * 4)) & 15;
  const int mag = (nib & 7) * (int)b.g[(std::size_t)n * ks / 16 + k / 16];
  return (int)(std::int8_t)((nib & 8) ? -mag : mag);
}

// The quantizer: one segment of a row, from bf16 values.
float
quant_seg_(const std::uint16_t* x, const float* inv, int k, int ks,
           std::int8_t* q)
{
  float amax = 0.0f;
  for (int c = 0; c < k; ++c) {
    amax = std::fmax(amax, std::fabs(from_bf16_(x[c]) * inv[c]));
  }
  const float scale = std::fmax(amax, 1e-8f) * kInv127;
  for (int c = 0; c < ks; ++c) {
    float v = 0.0f;
    if (c < k) {
      const float d = (from_bf16_(x[c]) * inv[c]) / scale;
      v = std::fmin(std::fmax(std::nearbyint(d), -127.0f), 127.0f);
    }
    q[c] = (std::int8_t)v;
  }
  return scale;
}

std::uint16_t
gelu_bf16_(std::uint16_t h)
{
  const double a = from_bf16_(h);
  return to_bf16_((float)(0.5 * a * (1.0 + std::erf(a / std::sqrt(2.0)))));
}

SharedBuffer
upload_(MetalCompute* mc, const void* p, std::size_t n)
{
  SharedBuffer b = mc->make_shared_buffer(n == 0 ? 4 : n);
  if (n != 0) { std::memcpy(b.contents(), p, n); }
  return b;
}

template <class T>
SharedBuffer
upload_v_(MetalCompute* mc, const std::vector<T>& v)
{
  return upload_(mc, v.data(), v.size() * sizeof(T));
}

struct Fns {
  ComputeFunction quant, g32, g64;
  bool valid() const { return quant.valid() && g32.valid() && g64.valid(); }
};

// A GEMM route: the simdgroup kernel at row tile `bm`, or (nax) the
// matrix-core twin of WM x WN simdgroups (32 x 32 each).
struct Route {
  bool nax = false;
  int bm = 32;          // the row tile
  int wn = 0;           // nax: simdgroups across the columns
  ComputeFunction fn;   // nax: the twin
  const char* name = "";
  // The second form (vidu_w4a8_nax2_*): a rank's rows a multiple of 32,
  // a segment's K of 128.
  bool two = false;
  bool takes(int nr, int ks) const
  {
    return !two || (nr % 32 == 0 && ks % 128 == 0);
  }
};

// The routes this GPU runs at row tile `bm` (dense: every tile; grouped:
// the sort's): the simdgroup kernel, and on matrix cores the twin.
std::vector<Route>
routes_(MetalCompute* mc, const ComputeLibrary& nax, bool dense, int bm)
{
  std::vector<Route> out;
  Route a;
  a.bm = bm;
  a.name = bm == 64 ? "simdgroup BM 64" : "simdgroup BM 32";
  out.push_back(std::move(a));
  if (!mc->supports_matrix_cores()) { return out; }
  struct T {
    int bm, wn;
    const char* fn;
    const char* name;
    bool two;
  };
  const T ts[] = {
      {32, 4, "vidu_w4a8_nax_m32", "matrix cores 32 x 128", false},
      {64, 4, "vidu_w4a8_nax_m64", "matrix cores 64 x 128", false},
      {128, 2, "vidu_w4a8_nax_m128", "matrix cores 128 x 64", false},
      {32, 2, "vidu_w4a8_nax2_m32n64", "second form 32 x 64", true},
      {64, 2, "vidu_w4a8_nax2_m64", "second form 64 x 64", true}};
  for (const T& t : ts) {
    // Dense: the 32-row tiles at bm 32, every taller one at 64; grouped:
    // the sort's tile.
    if (dense ? (bm == 32) != (t.bm == 32) : t.bm != bm) { continue; }
    if (dense && !t.two && bm == 64 && t.bm != 128) { continue; }
    Route r;
    r.nax = true;
    r.bm = t.bm;
    r.wn = t.wn;
    r.fn = nax.function(t.fn);
    r.name = t.name;
    r.two = t.two;
    out.push_back(std::move(r));
  }
  return out;
}

void
encode_quant_(ComputeEncoder& enc, const Fns& f, const SharedBuffer& x,
              const SharedBuffer& inv, const SharedBuffer& q,
              const SharedBuffer& rs, const SharedBuffer& srow,
              const SharedBuffer& t2e, const QuantParams& p)
{
  enc.set_function(f.quant);
  enc.set_buffer(0, x); enc.set_buffer(1, inv); enc.set_buffer(2, q);
  enc.set_buffer(3, rs); enc.set_buffer(4, srow); enc.set_buffer(5, t2e);
  enc.set_constant(6, p);
  enc.dispatch({(unsigned)p.rows * 256u, (unsigned)p.nseg, 1}, {256, 1, 1});
}

void
encode_gemm_(ComputeEncoder& enc, const Fns& f, const Route& rt,
             const SharedBuffer& q, const SharedBuffer& rs,
             const SharedBuffer& w, const SharedBuffer& g,
             const SharedBuffer& c, const SharedBuffer& y,
             const SharedBuffer& t2e, const GemmParams& p, int mtiles)
{
  enc.set_function(rt.nax ? rt.fn : rt.bm == 64 ? f.g64 : f.g32);
  enc.set_buffer(0, q); enc.set_buffer(1, rs); enc.set_buffer(2, w);
  enc.set_buffer(3, g); enc.set_buffer(4, c); enc.set_buffer(5, y);
  enc.set_buffer(6, t2e);
  enc.set_constant(7, p);
  if (rt.nax) {
    const unsigned tg = 32u * (unsigned)(rt.bm / 32) * (unsigned)rt.wn;
    const int bn = 32 * rt.wn;
    enc.dispatch({(unsigned)((p.n + bn - 1) / bn) * tg, (unsigned)mtiles, 1},
                 {tg, 1, 1});
    return;
  }
  enc.dispatch({(unsigned)((p.n + 63) / 64) * 128u, (unsigned)mtiles, 1},
               {128, 1, 1});
}

}  // namespace

// A dense projection (one segment) and a row-split one (four), each at
// both row tiles.
TEST(vidu_s3_kernels, w4a8_dense_is_the_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto lib = mc->load_library("vidu_w4a8_bf16");
  const Fns f{lib.function("vidu_w4a8_quant"),
              lib.function("vidu_w4a8_gemm_m32"),
              lib.function("vidu_w4a8_gemm_m64")};
  ASSERT_TRUE(f.valid());
  if (!f.valid()) { return; }
  ComputeLibrary nax;
  if (mc->supports_matrix_cores()) {
    nax = mc->load_library("vidu_w4a8_nax_bf16");
  }
  int nax_arms = 0;
  // The last case's scales pass 127 / 7, so a code's product passes a
  // byte and wraps as the reference's int8 cast does.
  struct Case { int M, N, K, KS, nseg, gmax; const char* name; };
  const Case cases[] = {
      {37, 200, 2304, 2304, 1, 17, "dense K 2304"},
      {70, 130, 300, 384, 1, 17, "dense K 300"},
      {45, 130, 256, 256, 4, 17, "row-split 4 x 256"},
      {150, 96, 512, 512, 1, 255, "dense K 512, wrapping codes"},
      {70, 160, 1152, 1152, 1, 17, "dense K 1152, N 160"},
      {45, 192, 384, 384, 4, 255, "row-split 4 x 384, N 192"}};
  for (const Case& cs : cases) {
    Rng r{20261207u + (std::uint32_t)cs.K};
    const int W = cs.nseg * cs.K;   // x's columns
    std::vector<std::uint16_t> x((std::size_t)cs.M * W);
    for (auto& v : x) {
      float a = 2.0f * r.unif() - 1.0f;
      if (r.next() % 97u == 0) { a *= 30.0f; }
      v = to_bf16_(a);
    }
    std::vector<float> inv((std::size_t)cs.nseg * cs.KS, 1.0f);
    for (int s = 0; s < cs.nseg; ++s) {
      for (int c = 0; c < cs.K; ++c) {
        inv[(std::size_t)s * cs.KS + c] = 0.25f + 2.0f * r.unif();
      }
    }
    std::vector<Block> blk;
    for (int s = 0; s < cs.nseg; ++s) {
      blk.push_back(make_block_(r, cs.N, cs.KS, cs.K, cs.gmax));
    }
    std::vector<std::uint8_t> w, g;
    std::vector<float> c;
    for (const Block& b : blk) {
      w.insert(w.end(), b.w.begin(), b.w.end());
      g.insert(g.end(), b.g.begin(), b.g.end());
      c.insert(c.end(), b.c.begin(), b.c.end());
    }
    // Host: quantize, then the GEMM.
    std::vector<std::int8_t> qh((std::size_t)cs.M * cs.nseg * cs.KS);
    std::vector<float> rh((std::size_t)cs.M * cs.nseg);
    for (int m = 0; m < cs.M; ++m) {
      for (int s = 0; s < cs.nseg; ++s) {
        rh[(std::size_t)m * cs.nseg + s] = quant_seg_(
            &x[(std::size_t)m * W + (std::size_t)s * cs.K],
            &inv[(std::size_t)s * cs.KS], cs.K, cs.KS,
            &qh[((std::size_t)m * cs.nseg + s) * cs.KS]);
      }
    }
    std::vector<std::uint16_t> yh((std::size_t)cs.M * cs.N);
    for (int m = 0; m < cs.M; ++m) {
      for (int n = 0; n < cs.N; ++n) {
        float fs = 0.0f;
        for (int s = 0; s < cs.nseg; ++s) {
          std::int64_t acc = 0;
          const std::int8_t* qr = &qh[((std::size_t)m * cs.nseg + s) * cs.KS];
          for (int k = 0; k < cs.KS; ++k) {
            acc += (std::int64_t)qr[k] * weight_(blk[s], cs.KS, n, k);
          }
          const float t = ((float)acc * rh[(std::size_t)m * cs.nseg + s])
                          * blk[s].c[n];
          fs = fs + t;
        }
        yh[(std::size_t)m * cs.N + n] = to_bf16_(fs);
      }
    }
    std::vector<Route> rts = routes_(mc, nax, true, 32);
    for (Route& rt : routes_(mc, nax, true, 64)) {
      rts.push_back(std::move(rt));
    }
    for (const Route& rt : rts) {
      if (!rt.takes(cs.N, cs.KS)) { continue; }
      if (rt.nax) {
        ASSERT_TRUE(rt.fn.valid());
        if (!rt.fn.valid()) { continue; }
        ++nax_arms;
      }
      const SharedBuffer bx = upload_v_(mc, x), binv = upload_v_(mc, inv),
                         bw = upload_v_(mc, w), bg = upload_v_(mc, g),
                         bc = upload_v_(mc, c);
      SharedBuffer bq = mc->make_shared_buffer(qh.size()),
                   br = mc->make_shared_buffer(rh.size() * 4),
                   by = mc->make_shared_buffer(yh.size() * 2),
                   dummy = mc->make_shared_buffer(16);
      std::memset(by.contents(), 0xff, yh.size() * 2);
      const QuantParams qp{cs.M, cs.K, cs.KS, cs.nseg, (long)W, cs.K,
                           0, 0, 1, 0, (long)cs.KS};
      GemmParams gp{};
      gp.m = cs.M; gp.n = cs.N; gp.ks = cs.KS; gp.nseg = cs.nseg;
      gp.nr = cs.N; gp.ldy = cs.N;
      gp.w_s = (long)cs.N * cs.KS / 2;
      gp.g_s = (long)cs.N * cs.KS / 16;
      gp.c_s = cs.N;
      CommandStream st = mc->make_command_stream();
      {
        ComputeEncoder enc = st.begin_compute();
        encode_quant_(enc, f, bx, binv, bq, br, dummy, dummy, qp);
        enc.memory_barrier();
        encode_gemm_(enc, f, rt, bq, br, bw, bg, bc, by, dummy, gp,
                     (cs.M + rt.bm - 1) / rt.bm);
      }
      ASSERT_TRUE(st.commit().wait_ok());
      const bool q_same =
          std::memcmp(bq.contents(), qh.data(), qh.size()) == 0 &&
          std::memcmp(br.contents(), rh.data(), rh.size() * 4) == 0;
      int diff = 0;
      const auto* yg = static_cast<const std::uint16_t*>(by.contents());
      for (std::size_t i = 0; i < yh.size(); ++i) {
        if (yg[i] != yh[i]) { ++diff; }
      }
      std::printf("[vidu_w4a8] %s, %s: quantizer %s, %d of %zu outputs "
                  "differ\n", cs.name, rt.name,
                  q_same ? "identical" : "DIFFERS", diff, yh.size());
      EXPECT_TRUE(q_same);
      EXPECT_TRUE(diff == 0);
    }
  }
  // On matrix cores every case ran both twins (32 x 128, 128 x 64).
  EXPECT_TRUE(!mc->supports_matrix_cores() || nax_arms == 18);
}

// The routed experts: fc1 column-split, its ranks outside the experts
// ([4, E, nr, KS / 2]), GELU fused; fc2 row-split in four segments
// ([4, E, H, KS2 / 2], smoothing [4, E, KS2]); over the sort's tiles.
TEST(vidu_s3_kernels, w4a8_experts_are_the_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto lib = mc->load_library("vidu_w4a8_bf16");
  const Fns f{lib.function("vidu_w4a8_quant"),
              lib.function("vidu_w4a8_gemm_m32"),
              lib.function("vidu_w4a8_gemm_m64")};
  ASSERT_TRUE(f.valid());
  if (!f.valid()) { return; }
  ComputeLibrary nax;
  if (mc->supports_matrix_cores()) {
    nax = mc->load_library("vidu_w4a8_nax_bf16");
  }
  int nax_arms = 0;
  constexpr int E = 5, T = 41, TOPK = 3, H = 256, R = 4, NR = 128;
  constexpr int F1 = R * NR, KS2 = NR;   // fc1 width; fc2's segment
  Rng r{77u};
  std::vector<std::uint16_t> x((std::size_t)T * H);
  for (auto& v : x) { v = to_bf16_(2.0f * r.unif() - 1.0f); }
  std::vector<float> inv1((std::size_t)E * H), inv2((std::size_t)R * E * KS2);
  for (auto& v : inv1) { v = 0.25f + 2.0f * r.unif(); }
  for (auto& v : inv2) { v = 0.25f + 2.0f * r.unif(); }
  // fc1 stored [R, E, NR, H / 2]; fc2 [R, E, H, KS2 / 2].
  std::vector<std::vector<Block>> b1(R), b2(R);
  std::vector<std::uint8_t> w1, g1, w2, g2;
  std::vector<float> c1, c2;
  for (int rk = 0; rk < R; ++rk) {
    for (int e = 0; e < E; ++e) {
      b1[rk].push_back(make_block_(r, NR, H, H));
      const Block& b = b1[rk].back();
      w1.insert(w1.end(), b.w.begin(), b.w.end());
      g1.insert(g1.end(), b.g.begin(), b.g.end());
      c1.insert(c1.end(), b.c.begin(), b.c.end());
    }
  }
  for (int rk = 0; rk < R; ++rk) {
    for (int e = 0; e < E; ++e) {
      b2[rk].push_back(make_block_(r, H, KS2, KS2));
      const Block& b = b2[rk].back();
      w2.insert(w2.end(), b.w.begin(), b.w.end());
      g2.insert(g2.end(), b.g.begin(), b.g.end());
      c2.insert(c2.end(), b.c.begin(), b.c.end());
    }
  }
  std::vector<int> eid((std::size_t)T * TOPK);
  for (int t = 0; t < T; ++t) {
    for (int j = 0; j < TOPK; ++j) {
      // Distinct picks a token; expert 4 rare (mostly padding).
      const int v = (int)(r.next() % 9u);
      eid[(std::size_t)t * TOPK + j] = (v < 8 ? v % 4 + j : 4) % E;
    }
  }
  // The sort: per expert its pairs padded to MAXM-row tiles -- both of
  // the model's (32, and 64 from 8192 pairs).
  for (const int MAXM : {32, 64}) {
  std::vector<int> srow, sdst, t2e;
  for (int e = 0; e < E; ++e) {
    std::vector<int> ps;
    for (int p = 0; p < T * TOPK; ++p) {
      if (eid[p] == e) { ps.push_back(p); }
    }
    const int tiles = ((int)ps.size() + MAXM - 1) / MAXM;
    for (int t = 0; t < tiles; ++t) { t2e.push_back(e); }
    for (int k = 0; k < tiles * MAXM; ++k) {
      srow.push_back(k < (int)ps.size() ? ps[k] / TOPK : -1);
      sdst.push_back(k < (int)ps.size() ? ps[k] : -1);
    }
  }
  t2e.push_back(-1);
  for (int k = 0; k < MAXM; ++k) { srow.push_back(-1); sdst.push_back(-1); }
  const int npad = (int)srow.size(), ntiles = (int)t2e.size();
  // Host restatement in slot order.
  std::vector<std::uint16_t> h1((std::size_t)npad * F1, 0);
  std::vector<std::int8_t> q1((std::size_t)H), q2((std::size_t)R * KS2);
  for (int sl = 0; sl < npad; ++sl) {
    const int e = t2e[sl / MAXM];
    if (srow[sl] < 0 || e < 0) { continue; }
    const float r1 = quant_seg_(&x[(std::size_t)srow[sl] * H],
                                &inv1[(std::size_t)e * H], H, H, q1.data());
    for (int n = 0; n < F1; ++n) {
      const int rk = n / NR, nl = n % NR;
      std::int64_t acc = 0;
      for (int k = 0; k < H; ++k) {
        acc += (std::int64_t)q1[k] * weight_(b1[rk][e], H, nl, k);
      }
      const float t = ((float)acc * r1) * b1[rk][e].c[nl];
      h1[(std::size_t)sl * F1 + n] = gelu_bf16_(to_bf16_(t));
    }
  }
  std::vector<std::uint16_t> first1, first2;
  for (const Route& rt : routes_(mc, nax, false, MAXM)) {
  if (rt.nax) {
    ASSERT_TRUE(rt.fn.valid());
    if (!rt.fn.valid()) { continue; }
    ++nax_arms;
  }
  const SharedBuffer bx = upload_v_(mc, x), bi1 = upload_v_(mc, inv1),
                     bi2 = upload_v_(mc, inv2), bw1 = upload_v_(mc, w1),
                     bg1 = upload_v_(mc, g1), bc1 = upload_v_(mc, c1),
                     bw2 = upload_v_(mc, w2), bg2 = upload_v_(mc, g2),
                     bc2 = upload_v_(mc, c2), bsrow = upload_v_(mc, srow),
                     bt2e = upload_v_(mc, t2e);
  SharedBuffer bq1 = mc->make_shared_buffer((std::size_t)npad * H),
               br1 = mc->make_shared_buffer((std::size_t)npad * 4),
               bh1 = mc->make_shared_buffer((std::size_t)npad * F1 * 2),
               bq2 = mc->make_shared_buffer((std::size_t)npad * R * KS2),
               br2 = mc->make_shared_buffer((std::size_t)npad * R * 4),
               by2 = mc->make_shared_buffer((std::size_t)npad * H * 2);
  std::memset(bh1.contents(), 0, (std::size_t)npad * F1 * 2);
  std::memset(by2.contents(), 0xff, (std::size_t)npad * H * 2);
  const QuantParams qp1{npad, H, H, 1, (long)H, H, 1, 1, MAXM, (long)H, 0};
  GemmParams gp1{};
  gp1.m = npad; gp1.n = F1; gp1.ks = H; gp1.nseg = 1; gp1.nr = NR;
  gp1.ldy = F1;
  gp1.w_r = (long)E * NR * H / 2; gp1.w_e = (long)NR * H / 2;
  gp1.g_r = (long)E * NR * H / 16; gp1.g_e = (long)NR * H / 16;
  gp1.c_r = (long)E * NR; gp1.c_e = NR;
  gp1.grouped = 1; gp1.epi = 1;
  const QuantParams qp2{npad, KS2, KS2, R, (long)F1, KS2, 0, 1, MAXM,
                        (long)KS2, (long)E * KS2};
  GemmParams gp2{};
  gp2.m = npad; gp2.n = H; gp2.ks = KS2; gp2.nseg = R; gp2.nr = H;
  gp2.ldy = H;
  gp2.w_s = (long)E * H * KS2 / 2; gp2.w_e = (long)H * KS2 / 2;
  gp2.g_s = (long)E * H * KS2 / 16; gp2.g_e = (long)H * KS2 / 16;
  gp2.c_s = (long)E * H; gp2.c_e = H;
  gp2.grouped = 1; gp2.epi = 0;
  CommandStream st = mc->make_command_stream();
  {
    ComputeEncoder enc = st.begin_compute();
    encode_quant_(enc, f, bx, bi1, bq1, br1, bsrow, bt2e, qp1);
    enc.memory_barrier();
    encode_gemm_(enc, f, rt, bq1, br1, bw1, bg1, bc1, bh1, bt2e, gp1,
                 ntiles);
    enc.memory_barrier();
    encode_quant_(enc, f, bh1, bi2, bq2, br2, bsrow, bt2e, qp2);
    enc.memory_barrier();
    encode_gemm_(enc, f, rt, bq2, br2, bw2, bg2, bc2, by2, bt2e, gp2,
                 ntiles);
  }
  ASSERT_TRUE(st.commit().wait_ok());
  int d1 = 0, d2 = 0, gelu_off = 0, live = 0;
  const auto* g1v = static_cast<const std::uint16_t*>(bh1.contents());
  const auto* g2v = static_cast<const std::uint16_t*>(by2.contents());
  for (int sl = 0; sl < npad; ++sl) {
    const int e = t2e[sl / MAXM];
    if (srow[sl] < 0 || e < 0) { continue; }
    ++live;
    for (int n = 0; n < F1; ++n) {
      const std::uint16_t a = g1v[(std::size_t)sl * F1 + n],
                          b = h1[(std::size_t)sl * F1 + n];
      if (a != b) {
        ++d1;
        // The kernel's erf is A&S 7.1.26 (1.5e-7): an ulp at most.
        if (std::abs((int)a - (int)b) > 1) { ++gelu_off; }
      }
    }
    // fc2 restated over the GPU's own fc1 output, so it is held exactly.
    float r2[R];
    for (int s = 0; s < R; ++s) {
      r2[s] = quant_seg_(&g1v[(std::size_t)sl * F1 + (std::size_t)s * KS2],
                         &inv2[((std::size_t)s * E + e) * KS2], KS2, KS2,
                         &q2[(std::size_t)s * KS2]);
    }
    for (int n = 0; n < H; ++n) {
      float fs = 0.0f;
      for (int s = 0; s < R; ++s) {
        std::int64_t acc = 0;
        for (int k = 0; k < KS2; ++k) {
          acc += (std::int64_t)q2[(std::size_t)s * KS2 + k] *
                 weight_(b2[s][e], KS2, n, k);
        }
        const float t = ((float)acc * r2[s]) * b2[s][e].c[n];
        fs = fs + t;
      }
      if (g2v[(std::size_t)sl * H + n] != to_bf16_(fs)) { ++d2; }
    }
  }
  // Every route's outputs the first's, byte for byte (fc1 included: the
  // GELU's ulps are the same ulps).
  const std::size_t n1 = (std::size_t)npad * F1, n2 = (std::size_t)npad * H;
  bool same = true;
  if (first1.empty()) {
    first1.assign(g1v, g1v + n1);
    first2.assign(g2v, g2v + n2);
  } else {
    same = std::memcmp(first1.data(), g1v, n1 * 2) == 0 &&
           std::memcmp(first2.data(), g2v, n2 * 2) == 0;
  }
  std::printf("[vidu_w4a8] experts, %s: %d live slots of %d; fc1+gelu %d of "
              "%d differ (%d past an ulp), fc2 %d of %d differ; %s the "
              "first route\n", rt.name, live, npad, d1, live * F1,
              gelu_off, d2, live * H, same ? "identical to" : "DIFFERS from");
  EXPECT_TRUE(live == T * TOPK);
  EXPECT_TRUE(gelu_off == 0);
  EXPECT_TRUE(d1 * 100 < live * F1);   // a few erf ulps, no more
  EXPECT_TRUE(d2 == 0);
  EXPECT_TRUE(same);
  }
  }
  EXPECT_TRUE(!mc->supports_matrix_cores() || nax_arms == 4);
}

// The refiner's groupwise W8A8 (vidu_i8_quant, vidu_i8_gemm_* and the
// matrix-core twin vidu_i8_nax_m64 over vidu_i8_quant_gm's group-major
// scales): the quantizer per (row, group) held to its restatement, and
// the GEMM -- an int32 dot a group, folded group after group as fma(dot,
// a_scale * w_scale, acc), rounded once -- over the GPU's own codes,
// BIT-EXACT on every route, at both groups, partial tiles included.
TEST(vidu_s3_kernels, w8a8_groupwise_is_the_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto lib = mc->load_library("vidu_w4a8_bf16");
  const ComputeFunction fq = lib.function("vidu_i8_quant");
  const ComputeFunction fqg = lib.function("vidu_i8_quant_gm");
  const ComputeFunction f32 = lib.function("vidu_i8_gemm_m32");
  const ComputeFunction f64 = lib.function("vidu_i8_gemm_m64");
  ASSERT_TRUE(fq.valid() && fqg.valid() && f32.valid() && f64.valid());
  if (!fq.valid() || !fqg.valid() || !f32.valid() || !f64.valid()) {
    return;
  }
  ComputeLibrary nax;
  ComputeFunction n64;
  if (mc->supports_matrix_cores()) {
    nax = mc->load_library("vidu_w4a8_nax_bf16");
    n64 = nax.function("vidu_i8_nax_m64");
    ASSERT_TRUE(n64.valid());
  }
  struct QP { int rows, k, g; long ldx; int swiglu, f; };
  struct GP { int m, n, k, g; long ldy; };
  struct Arm { const ComputeFunction* fn; bool gm; const char* name; };
  std::vector<Arm> arms = {{&f32, false, "simdgroup BM 32"},
                           {&f64, false, "simdgroup BM 64"}};
  if (n64.valid()) {
    arms.push_back({&n64, true, "matrix cores 64 x 64"});
  }
  for (const int G : {64, 128}) {
    constexpr int M = 150, N = 200, K = 1024;
    const int ng = K / G;
    Rng r{4242u + (std::uint32_t)G};
    std::vector<std::uint16_t> x((std::size_t)M * K);
    for (auto& v : x) {
      float a = 2.0f * r.unif() - 1.0f;
      if (r.next() % 61u == 0) { a *= 40.0f; }
      v = to_bf16_(a);
    }
    std::vector<std::int8_t> w((std::size_t)N * K);
    for (auto& v : w) { v = (std::int8_t)((int)(r.next() % 255u) - 127); }
    std::vector<float> wsc((std::size_t)N * ng);
    for (auto& v : wsc) { v = 1e-3f * (0.5f + r.unif()); }
    std::vector<float> wsg(wsc.size());   // group-major, [ng, N]
    for (int n = 0; n < N; ++n) {
      for (int gi = 0; gi < ng; ++gi) {
        wsg[(std::size_t)gi * N + n] = wsc[(std::size_t)n * ng + gi];
      }
    }
    // The quantizer's restatement.
    std::vector<std::int8_t> qh((std::size_t)M * K);
    std::vector<float> sh((std::size_t)M * ng);
    for (int m = 0; m < M; ++m) {
      for (int gi = 0; gi < ng; ++gi) {
        float amax = 0.0f;
        for (int c = 0; c < G; ++c) {
          const float v = from_bf16_(x[(std::size_t)m * K + gi * G + c]);
          amax = std::fmax(amax, std::fabs(v));
        }
        const float sc = std::fmax(amax, 1e-6f) * kInv127;
        sh[(std::size_t)m * ng + gi] = sc;
        for (int c = 0; c < G; ++c) {
          const std::size_t i = (std::size_t)m * K + gi * G + c;
          const float d = std::nearbyint(from_bf16_(x[i]) / sc);
          qh[i] = (std::int8_t)std::fmin(std::fmax(d, -127.0f), 127.0f);
        }
      }
    }
    std::vector<std::uint16_t> first;
    for (const Arm& arm : arms) {
      const SharedBuffer bx = upload_v_(mc, x), bw = upload_v_(mc, w),
                         bws = upload_v_(mc, arm.gm ? wsg : wsc);
      SharedBuffer bq = mc->make_shared_buffer(qh.size()),
                   bs = mc->make_shared_buffer(sh.size() * 4),
                   by = mc->make_shared_buffer((std::size_t)M * N * 2);
      std::memset(by.contents(), 0xff, (std::size_t)M * N * 2);
      const QP qp{M, K, G, (long)K, 0, 0};
      const GP gp{M, N, K, G, (long)N};
      CommandStream st = mc->make_command_stream();
      {
        ComputeEncoder enc = st.begin_compute();
        enc.set_function(arm.gm ? fqg : fq);
        enc.set_buffer(0, bx); enc.set_buffer(1, bq); enc.set_buffer(2, bs);
        enc.set_constant(3, qp);
        enc.dispatch({(unsigned)((ng + 7) / 8) * 256u, (unsigned)M, 1},
                     {256, 1, 1});
        enc.memory_barrier();
        enc.set_function(*arm.fn);
        enc.set_buffer(0, bq); enc.set_buffer(1, bs); enc.set_buffer(2, bw);
        enc.set_buffer(3, bws); enc.set_buffer(4, by);
        enc.set_constant(5, gp);
        const int bm = arm.fn == &f32 ? 32 : 64;
        enc.dispatch({(unsigned)((N + 63) / 64) * 128u,
                      (unsigned)((M + bm - 1) / bm), 1},
                     {128, 1, 1});
      }
      ASSERT_TRUE(st.commit().wait_ok());
      // The GPU's scales back in the row-major layout.
      std::vector<float> sr(sh.size());
      const auto* sgpu = static_cast<const float*>(bs.contents());
      for (int m = 0; m < M; ++m) {
        for (int gi = 0; gi < ng; ++gi) {
          sr[(std::size_t)m * ng + gi] =
              arm.gm ? sgpu[(std::size_t)gi * M + m]
                     : sgpu[(std::size_t)m * ng + gi];
        }
      }
      const bool q_same =
          std::memcmp(bq.contents(), qh.data(), qh.size()) == 0 &&
          std::memcmp(sr.data(), sh.data(), sh.size() * 4) == 0;
      // The GEMM over the GPU's own codes and scales.
      const auto* qg = static_cast<const std::int8_t*>(bq.contents());
      const float* sg = sr.data();
      const auto* yg = static_cast<const std::uint16_t*>(by.contents());
      int diff = 0;
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          float acc = 0.0f;
          for (int gi = 0; gi < ng; ++gi) {
            std::int64_t dot = 0;
            for (int c = 0; c < G; ++c) {
              const int k = gi * G + c;
              dot += (std::int64_t)qg[(std::size_t)m * K + k] *
                     w[(std::size_t)n * K + k];
            }
            const float sc = sg[(std::size_t)m * ng + gi] *
                             wsc[(std::size_t)n * ng + gi];
            acc = std::fma((float)dot, sc, acc);
          }
          if (yg[(std::size_t)m * N + n] != to_bf16_(acc)) { ++diff; }
        }
      }
      bool same = true;
      if (first.empty()) {
        first.assign(yg, yg + (std::size_t)M * N);
      } else {
        same = std::memcmp(first.data(), yg, (std::size_t)M * N * 2) == 0;
      }
      std::printf("[vidu_w8a8] group %d, %s: quantizer %s, %d of %d outputs "
                  "differ; %s the first route\n", G, arm.name,
                  q_same ? "identical" : "DIFFERS", diff, M * N,
                  same ? "identical to" : "DIFFERS from");
      EXPECT_TRUE(q_same);
      EXPECT_TRUE(diff == 0);
      EXPECT_TRUE(same);
    }
  }
}

// ---------------------------------------------------------------------
// The small ops of gpu-kernels/metal/ops/vidu_s3.metal against a double
// restatement: each rounds once from f32 arithmetic, so a bf16 output is
// within one bf16 ulp of the exact value (sums in another order move the
// last f32 bits only); the combine's f32 fmas in pick order and the
// router's picks are held EXACTLY.

namespace {

struct RowP {
  int  rows, h;
  long ldx, ldy;
  int  sel_row0 = 0;
  long s_ld = 0;
};
struct HeadP {
  int  rows, heads;
  long src_ld;
  int  src_hs, src_off;
  long dst_ld;
  int  norm, naxes, aw[3], tab_ld, ident, ident_id, style, dst_hs;
};
struct RouterP {
  int rows, E, R, KR, K, forced;
};
struct CombineP {
  int  rows, h, K;
  long ldo;
};

// bf16 values as their ordered integers: the ulp distance of two.
int
ulps_(std::uint16_t a, std::uint16_t b)
{
  auto key = [](std::uint16_t v) {
    return (v & 0x8000u) ? -(int)(v & 0x7FFFu) : (int)v;
  };
  return std::abs(key(a) - key(b));
}

std::vector<std::uint16_t>
rand_bf16_(Rng& r, std::size_t n, float scale)
{
  std::vector<std::uint16_t> v(n);
  for (auto& x : v) { x = to_bf16_(scale * (2.0f * r.unif() - 1.0f)); }
  return v;
}

// The worst ulp distance of a GPU bf16 buffer from the restatement.
int
worst_ulps_(const SharedBuffer& g, const std::vector<std::uint16_t>& ref)
{
  const auto* p = static_cast<const std::uint16_t*>(g.contents());
  int w = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    w = std::max(w, ulps_(p[i], ref[i]));
  }
  return w;
}

}  // namespace

// The q / k preparation: the head's RMSNorm, the rotary over three axes
// of 32 / 48 / 48, and the reference identity row -- by a per-row id (the
// references: id i + 1 for the i-th) and by one id for every row (the
// generated rows: id 0). Read from a slot of a fused [rows, heads, 3, 128]
// projection, as the forward reads q, k and v. And the editing model's
// two rotations: the FUSED spatial one (fma(own, cos, f32(other sin)))
// and the LOW-precision segment rotation over the whole head (both
// products and their sum rounded to bf16) off one broadcast table row.
TEST(vidu_s3_kernels, head_prep_is_the_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto lib = mc->load_library("vidu_s3_bf16");
  const ComputeFunction fn = lib.function("vidu_head_prep");
  ASSERT_TRUE(fn.valid());
  if (!fn.valid()) { return; }
  const int rows = 41, heads = 8, D = 128, TL = 64;
  const int aw[3] = {32, 48, 48};
  Rng r{77u};
  const std::vector<std::uint16_t> src =
      rand_bf16_(r, (std::size_t)rows * heads * 3 * D, 3.0f);
  const std::vector<std::uint16_t> w = rand_bf16_(r, D, 1.5f);
  const std::vector<std::uint16_t> ident = rand_bf16_(r, 8 * D, 0.5f);
  std::vector<float> tc((std::size_t)rows * TL), ts(tc.size());
  for (std::size_t i = 0; i < tc.size(); ++i) {
    const float a = 10.0f * r.unif();
    tc[i] = (float)std::cos((double)a);
    ts[i] = (float)std::sin((double)a);
  }
  std::vector<int> ids(rows);
  for (int i = 0; i < rows; ++i) { ids[i] = 1 + (int)(r.next() % 7u); }
  SharedBuffer bsrc = upload_v_(mc, src), bw = upload_v_(mc, w);
  SharedBuffer bid = upload_v_(mc, ident), bids = upload_v_(mc, ids);
  SharedBuffer btc = upload_v_(mc, tc), bts = upload_v_(mc, ts);
  struct Case {
    int norm, naxes, ident, ident_id, slot, style;
    bool wide, bcast;
    const char* name;
  };
  const Case cases[] = {
      {1, 3, 1, 0, 128, 0, false, false, "k: norm, rotary, per-row id"},
      {1, 3, 2, 0, 0, 0, false, false, "q: norm, rotary, id 0"},
      {1, 1, 0, 0, 128, 0, false, false, "audio k: norm, one axis"},
      {0, 0, 0, 0, 256, 0, false, false, "v: a copy"},
      {1, 3, 0, 0, 128, 1, false, false, "k: norm, fused rotary"},
      {0, 1, 0, 0, 0, 2, true, true, "segment: low, one row"}};
  for (const Case& cs : cases) {
    const int caw[3] = {cs.wide ? 128 : aw[0], aw[1], aw[2]};
    // The restatement, in double.
    std::vector<std::uint16_t> ref((std::size_t)rows * heads * D);
    for (int row = 0; row < rows; ++row) {
      for (int h = 0; h < heads; ++h) {
        const std::uint16_t* s =
            src.data() + ((std::size_t)row * heads + h) * 3 * D + cs.slot;
        double v[128];
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
          v[d] = from_bf16_(s[d]);
          ss += v[d] * v[d];
        }
        if (cs.norm) {
          const double inv = 1.0 / std::sqrt(ss / D + 1e-6);
          for (int d = 0; d < D; ++d) { v[d] *= inv * from_bf16_(w[d]); }
        }
        const int id = cs.ident == 1 ? ids[row] : cs.ident_id;
        for (int d = 0; d < D; ++d) {
          double o = v[d];
          int a0 = 0;
          for (int a = 0; a < cs.naxes; ++a) {
            const int half = caw[a] / 2;
            if (d < a0 + caw[a]) {
              const int j = d - a0;
              const std::size_t col =
                  (std::size_t)(cs.bcast ? 0 : row) * TL + a0 / 2 +
                  j % half;
              const double c = tc[col], sn = ts[col];
              const double other = j < half ? -v[d + half] : v[d - half];
              if (cs.style == 1) {
                // fma(own, c, f32(other sn)): the product rounded once.
                o = v[d] * c + (double)(float)(other * sn);
              } else if (cs.style == 2) {
                // Each product in f32, then bf16; their f32 sum.
                const float pa = (float)v[d] * (float)c;
                const float pb = (float)other * (float)sn;
                o = (double)(from_bf16_(to_bf16_(pa)) +
                             from_bf16_(to_bf16_(pb)));
              } else {
                o = v[d] * c + other * sn;
              }
              break;
            }
            a0 += caw[a];
          }
          if (cs.ident != 0) { o += from_bf16_(ident[id * D + d]); }
          ref[((std::size_t)row * heads + h) * D + d] = to_bf16_((float)o);
        }
      }
    }
    SharedBuffer out = mc->make_shared_buffer(ref.size() * 2);
    HeadP p{};
    p.rows = rows; p.heads = heads; p.src_ld = (long)heads * 3 * D;
    p.src_hs = 3 * D; p.src_off = cs.slot; p.dst_ld = (long)heads * D;
    p.norm = cs.norm; p.naxes = cs.naxes;
    for (int a = 0; a < 3; ++a) { p.aw[a] = caw[a]; }
    p.tab_ld = cs.bcast ? 0 : TL;
    p.ident = cs.ident; p.ident_id = cs.ident_id;
    p.style = cs.style;
    CommandStream st = mc->make_command_stream();
    {
      ComputeEncoder enc = st.begin_compute();
      enc.set_function(fn);
      enc.set_buffer(0, bsrc); enc.set_buffer(1, bw);
      enc.set_buffer(2, btc); enc.set_buffer(3, bts);
      enc.set_buffer(4, bid); enc.set_buffer(5, bids);
      enc.set_buffer(6, out);
      enc.set_constant(7, p);
      enc.dispatch({32u * heads, (unsigned)rows, 1}, {128, 1, 1});
    }
    ASSERT_TRUE(st.commit().wait_ok());
    const int u = worst_ulps_(out, ref);
    std::printf("[vidu_s3_ops] head prep, %s: worst %d ulp\n", cs.name, u);
    EXPECT_TRUE(u <= 1);
  }
}

// The row RMSNorm times a vector, and the gated residual x += rms(v) * g,
// each with the selector: rows from `sel_row0` on read the scale s_ld on.
TEST(vidu_s3_kernels, row_norms_are_the_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto lib = mc->load_library("vidu_s3_bf16");
  const ComputeFunction frs = lib.function("vidu_rms_scale");
  const ComputeFunction fgr = lib.function("vidu_gate_res");
  ASSERT_TRUE(frs.valid() && fgr.valid());
  if (!frs.valid() || !fgr.valid()) { return; }
  const int rows = 9, h = 4096, ld = 4100;
  Rng r{91u};
  const std::vector<std::uint16_t> x = rand_bf16_(r, (std::size_t)rows * ld,
                                                  20.0f);
  const std::vector<std::uint16_t> v = rand_bf16_(r, (std::size_t)rows * ld,
                                                  4.0f);
  // Two scale rows: rows from `sel` on read the second (the refiner's
  // selector -- frames past it take the t = 0.5 tables).
  const int sel = 4;
  std::vector<float> s(2 * h);
  for (float& e : s) { e = 2.0f * r.unif() - 0.5f; }
  std::vector<std::uint16_t> ref_rs((std::size_t)rows * h), ref_gr = x;
  for (int i = 0; i < rows; ++i) {
    double ssx = 0.0, ssv = 0.0;
    for (int c = 0; c < h; ++c) {
      const double a = from_bf16_(x[(std::size_t)i * ld + c]);
      const double b = from_bf16_(v[(std::size_t)i * ld + c]);
      ssx += a * a;
      ssv += b * b;
    }
    const double ix = 1.0 / std::sqrt(ssx / h + 1e-6);
    const double iv = 1.0 / std::sqrt(ssv / h + 1e-6);
    const float* si = s.data() + (i >= sel ? h : 0);
    for (int c = 0; c < h; ++c) {
      const std::size_t k = (std::size_t)i * ld + c;
      ref_rs[(std::size_t)i * h + c] =
          to_bf16_((float)(from_bf16_(x[k]) * ix * si[c]));
      ref_gr[k] = to_bf16_((float)(from_bf16_(x[k]) +
                                   from_bf16_(v[k]) * iv * si[c]));
    }
  }
  SharedBuffer bx = upload_v_(mc, x), bv = upload_v_(mc, v);
  SharedBuffer bs = upload_v_(mc, s);
  SharedBuffer by = mc->make_shared_buffer(ref_rs.size() * 2);
  CommandStream st = mc->make_command_stream();
  {
    ComputeEncoder enc = st.begin_compute();
    RowP p{rows, h, ld, h, sel, h};
    enc.set_function(frs);
    enc.set_buffer(0, bx); enc.set_buffer(1, bs); enc.set_buffer(2, by);
    enc.set_constant(3, p);
    enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
    enc.memory_barrier();
    RowP q{rows, h, ld, ld, sel, h};
    enc.set_function(fgr);
    enc.set_buffer(0, bx); enc.set_buffer(1, bv); enc.set_buffer(2, bs);
    enc.set_constant(3, q);
    enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
  }
  ASSERT_TRUE(st.commit().wait_ok());
  // The residual's padding columns untouched.
  const int urs = worst_ulps_(by, ref_rs), ugr = worst_ulps_(bx, ref_gr);
  std::printf("[vidu_s3_ops] rms * scale worst %d ulp, gated residual "
              "worst %d ulp\n", urs, ugr);
  EXPECT_TRUE(urs <= 1);
  EXPECT_TRUE(ugr <= 1);
}

// The router: its own picks (the top-k of sigmoid + bias; an exact tie to
// the lower expert) and their weights, and the forced picks' weights.
TEST(vidu_s3_kernels, router_picks_as_the_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto lib = mc->load_library("vidu_s3_bf16");
  const ComputeFunction fn = lib.function("vidu_router");
  const ComputeFunction ftk = lib.function("vidu_router_topk");
  const ComputeFunction fgs = lib.function("vidu_gelu_split");
  ASSERT_TRUE(fn.valid() && ftk.valid() && fgs.valid());
  if (!fn.valid() || !ftk.valid() || !fgs.valid()) { return; }
  // And on the matrix cores: the features split hi + lo, each rank's f32
  // logits by vidu_router_logits_nax_k1024, the top-k over them.
  ComputeLibrary nax;
  ComputeFunction flg;
  if (mc->supports_matrix_cores()) {
    nax = mc->load_library("vidu_w4a8_nax_bf16");
    flg = nax.function("vidu_router_logits_nax_k1024");
    ASSERT_TRUE(flg.valid());
  }
  const int rows = 133, E = 256, R = 4, KR = 1024, K = 8;
  Rng r{5150u};
  const std::vector<std::uint16_t> feat =
      rand_bf16_(r, (std::size_t)rows * R * KR, 3.0f);
  std::vector<std::uint16_t> gate =
      rand_bf16_(r, (std::size_t)R * E * KR, 0.04f);
  std::vector<float> bias(E);
  for (float& b : bias) { b = 0.2f * (2.0f * r.unif() - 1.0f); }
  // Experts 3 and 7: no gate (a score of exactly 0.5), one large bias --
  // the first two picks of every row, tied, the lower first.
  for (int rk = 0; rk < R; ++rk) {
    for (const int e : {3, 7}) {
      for (int j = 0; j < KR; ++j) {
        gate[((std::size_t)rk * E + e) * KR + j] = 0;
      }
    }
  }
  bias[3] = bias[7] = 4.0f;
  std::vector<double> score((std::size_t)rows * E);
  for (int i = 0; i < rows; ++i) {
    std::vector<double> f(R * KR);
    for (int c = 0; c < R * KR; ++c) {
      const double a = from_bf16_(feat[(std::size_t)i * R * KR + c]);
      f[c] = 0.5 * a * (1.0 + std::erf(a / std::sqrt(2.0)));
    }
    for (int e = 0; e < E; ++e) {
      double lg = 0.0;
      for (int rk = 0; rk < R; ++rk) {
        for (int j = 0; j < KR; ++j) {
          lg += f[rk * KR + j] *
                from_bf16_(gate[((std::size_t)rk * E + e) * KR + j]);
        }
      }
      score[(std::size_t)i * E + e] = 1.0 / (1.0 + std::exp(-lg));
    }
  }
  std::vector<int> forced((std::size_t)rows * K);
  for (int i = 0; i < rows; ++i) {
    for (int k = 0; k < K; ++k) {
      forced[(std::size_t)i * K + k] = (i * 37 + k * 29) % E;
    }
  }
  SharedBuffer bf = upload_v_(mc, feat), bg = upload_v_(mc, gate);
  SharedBuffer bb = upload_v_(mc, bias), bfo = upload_v_(mc, forced);
  std::vector<float> w_arm[2];
  for (int arm = 0; arm < (flg.valid() ? 2 : 1); ++arm)
  for (const int fo : {0, 1}) {
    SharedBuffer be = mc->make_shared_buffer((std::size_t)rows * K * 4);
    SharedBuffer bp = mc->make_shared_buffer((std::size_t)rows * K * 4);
    RouterP p{rows, E, R, KR, K, fo};
    CommandStream st = mc->make_command_stream();
    {
      ComputeEncoder enc = st.begin_compute();
      if (arm == 0) {
        enc.set_function(fn);
        enc.set_buffer(0, bf); enc.set_buffer(1, bg);
      } else {
        const int F = R * KR, nf = rows * F;
        SharedBuffer hi = upload_v_(mc, feat);
        SharedBuffer lo = mc->make_shared_buffer((std::size_t)nf * 4);
        SharedBuffer lg =
            mc->make_shared_buffer((std::size_t)R * rows * E * 4);
        enc.set_function(fgs);
        enc.set_buffer(0, hi); enc.set_buffer(1, lo);
        enc.set_constant(2, nf);
        enc.dispatch({(unsigned)nf, 1, 1}, {256, 1, 1});
        enc.set_function(flg);
        enc.set_buffer(0, hi); enc.set_buffer(1, bg); enc.set_buffer(2, lg);
        enc.set_constant(3, F); enc.set_constant(4, E);
        enc.set_constant(5, rows); enc.set_buffer(6, lo);
        enc.dispatch({(unsigned)((E + 63) / 64) * 128u,
                      (unsigned)((rows + 63) / 64), (unsigned)R},
                     {128, 1, 1});
        enc.set_function(ftk);
        enc.set_buffer(0, lg);
      }
      enc.set_buffer(2, bb);
      enc.set_buffer(3, be); enc.set_buffer(4, bp); enc.set_buffer(5, bfo);
      enc.set_constant(6, p);
      enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
    }
    ASSERT_TRUE(st.commit().wait_ok());
    if (fo) {
      const float* pw = static_cast<const float*>(bp.contents());
      w_arm[arm].assign(pw, pw + (std::size_t)rows * K);
    }
    const int* eid = static_cast<const int*>(be.contents());
    const float* prob = static_cast<const float*>(bp.contents());
    int checked = 0, wrong = 0, ties = 0;
    double worst_w = 0.0;
    for (int i = 0; i < rows; ++i) {
      const double* sc = &score[(std::size_t)i * E];
      std::vector<int> want(K);
      if (fo) {
        for (int k = 0; k < K; ++k) {
          want[k] = forced[(std::size_t)i * K + k];
        }
      } else {
        std::vector<int> idx(E);
        for (int e = 0; e < E; ++e) { idx[e] = e; }
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
          return sc[a] + bias[a] > sc[b] + bias[b];
        });
        // A row whose K-th and (K+1)-th keys sit within f32's reach of
        // each other is not held to an order.
        const double gap = (sc[idx[K - 1]] + bias[idx[K - 1]]) -
                           (sc[idx[K]] + bias[idx[K]]);
        if (gap < 1e-5) { continue; }
        for (int k = 0; k < K; ++k) { want[k] = idx[k]; }
        if (eid[(std::size_t)i * K] == 3 && eid[(std::size_t)i * K + 1] == 7) {
          ++ties;
        }
      }
      ++checked;
      double sum = 0.0;
      for (int k = 0; k < K; ++k) { sum += sc[want[k]]; }
      for (int k = 0; k < K; ++k) {
        if (eid[(std::size_t)i * K + k] != want[k]) { ++wrong; }
        const double wt = sc[want[k]] / sum;
        worst_w = std::max(worst_w,
                           std::fabs(prob[(std::size_t)i * K + k] - wt) / wt);
      }
    }
    std::printf("[vidu_s3_ops] router %s (%s): %d of %d rows checked, %d "
                "picks wrong, %d tied pairs in order, weights %.1e\n",
                arm ? "on the matrix cores" : "one kernel",
                fo ? "forced" : "own", checked, rows, wrong, ties, worst_w);
    EXPECT_TRUE(checked >= rows - 2);
    EXPECT_TRUE(wrong == 0);
    EXPECT_TRUE(worst_w < 1e-5);
    if (!fo) { EXPECT_TRUE(ties == checked); }
  }
  if (!w_arm[1].empty()) {
    double worst = 0.0;
    for (std::size_t i = 0; i < w_arm[0].size(); ++i) {
      worst = std::max(worst, (double)std::fabs(w_arm[1][i] - w_arm[0][i]) /
                                  std::max(1e-30f, w_arm[0][i]));
    }
    std::printf("[vidu_s3_ops] router: the two routes' forced weights "
                "%.1e apart\n", worst);
    EXPECT_TRUE(worst < 1e-5);
  }
}

// The sorted pairs' slots inverted, then each row's K outputs combined by
// f32 fmas in pick order: BIT-EXACT.
TEST(vidu_s3_kernels, combine_is_the_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto lib = mc->load_library("vidu_s3_bf16");
  const ComputeFunction finv = lib.function("vidu_moe_invert");
  const ComputeFunction fcmb = lib.function("vidu_moe_combine");
  ASSERT_TRUE(finv.valid() && fcmb.valid());
  if (!finv.valid() || !fcmb.valid()) { return; }
  const int rows = 19, K = 8, h = 1024, ldo = 1040;
  const int np = rows * K, npad = np + 45;
  Rng r{4242u};
  // sdst: a permutation of the pairs over npad slots, the rest padding.
  std::vector<int> sdst(npad, -1), slots(npad);
  for (int i = 0; i < npad; ++i) { slots[i] = i; }
  for (int i = npad - 1; i > 0; --i) {
    std::swap(slots[i], slots[r.next() % (std::uint32_t)(i + 1)]);
  }
  for (int pr = 0; pr < np; ++pr) { sdst[slots[pr]] = pr; }
  const std::vector<std::uint16_t> Y = rand_bf16_(r, (std::size_t)npad * h,
                                                  6.0f);
  std::vector<float> prob(np);
  for (float& p : prob) { p = r.unif(); }
  std::vector<std::uint16_t> ref((std::size_t)rows * ldo, 0);
  for (int m = 0; m < rows; ++m) {
    for (int c = 0; c < h; ++c) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        const int s = slots[m * K + k];
        acc = std::fma(from_bf16_(Y[(std::size_t)s * h + c]),
                       prob[m * K + k], acc);
      }
      ref[(std::size_t)m * ldo + c] = to_bf16_(acc);
    }
  }
  SharedBuffer bs = upload_v_(mc, sdst), by = upload_v_(mc, Y);
  SharedBuffer bp = upload_v_(mc, prob);
  SharedBuffer bpos = mc->make_shared_buffer((std::size_t)np * 4);
  SharedBuffer bo = upload_v_(mc, std::vector<std::uint16_t>(ref.size(), 0));
  CommandStream st = mc->make_command_stream();
  {
    ComputeEncoder enc = st.begin_compute();
    enc.set_function(finv);
    enc.set_buffer(0, bs); enc.set_buffer(1, bpos);
    enc.set_constant(2, npad);
    enc.dispatch({(unsigned)npad, 1, 1}, {256, 1, 1});
    enc.memory_barrier();
    CombineP p{rows, h, K, ldo};
    enc.set_function(fcmb);
    enc.set_buffer(0, by); enc.set_buffer(1, bpos); enc.set_buffer(2, bp);
    enc.set_buffer(3, bo);
    enc.set_constant(4, p);
    enc.dispatch({(unsigned)h / 4u, (unsigned)rows, 1}, {256, 1, 1});
  }
  ASSERT_TRUE(st.commit().wait_ok());
  const bool same =
      std::memcmp(bo.contents(), ref.data(), ref.size() * 2) == 0;
  std::printf("[vidu_s3_ops] invert + combine: %s\n",
              same ? "identical" : "DIFFERS");
  EXPECT_TRUE(same);
}

// THE M5'S PATHS AT THE RELEASE'S SHAPES (VPIPE_VIDU_BENCH=1): the W4A8
// and W8A8 GEMMs on the simdgroup kernels against their matrix-core twins,
// and the attention dense against SageAttention's int8 QK and P*V (its
// distance from dense printed beside). Random operands; times only.
TEST(vidu_s3_kernels, m5_paths_bench)
{
  if (std::getenv("VPIPE_VIDU_BENCH") == nullptr) {
    std::printf("[vidu_bench] VPIPE_VIDU_BENCH unset: skipped\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (!mc->supports_matrix_cores()) {
    std::printf("[vidu_bench] no matrix cores: skipped\n");
    return;
  }
  ComputeLibrary lib = mc->load_library("vidu_w4a8_bf16");
  ComputeLibrary nax = mc->load_library("vidu_w4a8_nax_bf16");
  CommandStream st = mc->make_command_stream();
  auto time_ = [&](const std::function<void(ComputeEncoder&)>& body,
                   int reps) {
    double best = 1e30;
    for (int round = 0; round < 4; ++round) {
      ComputeEncoder enc = st.begin_compute();
      for (int i = 0; i < reps; ++i) { body(enc); }
      enc.end();
      const auto t0 = std::chrono::steady_clock::now();
      (void)st.commit().wait_ok(nullptr);
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count() /
                        reps;
      if (round > 0) { best = std::min(best, ms); }
    }
    return best;
  };
  Rng r{7};
  // VPIPE_VIDU_BENCH_W4 / _W8 = "m:n:k,..." pick the shapes;
  // VPIPE_VIDU_BENCH_ATTN=0 skips the attention.
  struct S { int m, n, k; };
  auto shapes_ = [](const char* var, std::vector<S> d) {
    const char* e = std::getenv(var);
    if (e == nullptr || e[0] == '\0') { return d; }
    std::vector<S> out;
    const std::string want = e;
    for (std::size_t b = 0; b < want.size();) {
      std::size_t end = want.find(',', b);
      if (end == std::string::npos) { end = want.size(); }
      S s{};
      if (std::sscanf(want.substr(b, end - b).c_str(), "%d:%d:%d", &s.m,
                      &s.n, &s.k) == 3) {
        out.push_back(s);
      }
      b = end + 1;
    }
    return out;
  };
  // ---- W4A8: [M, 4096] x [4096, N] ----------------------------------------
  {
    Fns f;
    f.quant = lib.function("vidu_w4a8_quant");
    f.g32 = lib.function("vidu_w4a8_gemm_m32");
    f.g64 = lib.function("vidu_w4a8_gemm_m64");
    ASSERT_TRUE(f.valid());
    for (const S s : shapes_("VPIPE_VIDU_BENCH_W4",
                             {S{3072, 4096, 4096}, S{3072, 12288, 4096},
                              S{6912, 4096, 4096}, S{1024, 24576, 4096}})) {
      const Block b = make_block_(r, s.n, s.k, s.k);
      SharedBuffer w = upload_v_(mc, b.w), g = upload_v_(mc, b.g),
                   c = upload_v_(mc, b.c);
      std::vector<std::int8_t> q((std::size_t)s.m * s.k);
      for (auto& v : q) { v = (std::int8_t)(r.next() >> 24); }
      std::vector<float> rs((std::size_t)s.m, 1e-2f);
      SharedBuffer qb = upload_v_(mc, q), rb = upload_v_(mc, rs);
      SharedBuffer y = mc->make_shared_buffer((std::size_t)s.m * s.n * 2);
      SharedBuffer d = mc->make_shared_buffer(256);
      GemmParams p{};
      p.m = s.m; p.n = s.n; p.ks = s.k; p.nseg = 1; p.nr = s.n;
      p.ldy = s.n;
      const double flop = 2.0 * s.m * s.n * s.k;
      std::vector<Route> rts;
      for (const int bm : {32, 64}) {
        for (Route& rt : routes_(mc, nax, true, bm)) {
          rts.push_back(std::move(rt));
        }
      }
      {
        Route rt;
        rt.nax = true; rt.bm = 64; rt.wn = 4;
        rt.fn = nax.function("vidu_w4a8_nax_m64");
        rt.name = "matrix cores 64 x 128";
        rts.push_back(std::move(rt));
      }
      {
        for (const Route& rt : rts) {
          const int rb_ = rt.nax ? rt.bm : rt.bm;
          const int tiles = (s.m + rb_ - 1) / rb_;
          const double ms = time_([&](ComputeEncoder& e) {
            encode_gemm_(e, f, rt, qb, rb, w, g, c, y, d, p, tiles);
          }, 8);
          std::printf("[vidu_bench] w4a8 %5d x %5d x %4d %-22s %7.3f ms "
                      "%6.1f TOP/s\n", s.m, s.n, s.k, rt.name, ms,
                      flop / ms / 1e9);
        }
      }
    }
  }
  // ---- W8A8 (the refiner): [M, K] x [K, N], groups of 64 and 128 ---------
  {
    ComputeFunction a32 = lib.function("vidu_i8_gemm_m32");
    ComputeFunction a64 = lib.function("vidu_i8_gemm_m64");
    ComputeFunction n64 = nax.function("vidu_i8_nax_m64");
    ASSERT_TRUE(a32.valid() && a64.valid() && n64.valid());
    for (const S s : shapes_("VPIPE_VIDU_BENCH_W8",
                             {S{32640, 12288, 4096}, S{32640, 4096, 4096},
                              S{32640, 21760, 4096}, S{32640, 4096, 10880}})) {
      for (const int G : {64, 128}) {
        std::vector<std::int8_t> w((std::size_t)s.n * s.k),
            q((std::size_t)s.m * s.k);
        for (auto& v : w) { v = (std::int8_t)(r.next() >> 24); }
        for (auto& v : q) { v = (std::int8_t)(r.next() >> 24); }
        // Constant scales: the same buffers serve either layout.
        std::vector<float> ws((std::size_t)s.n * (s.k / G), 1e-3f),
            qs((std::size_t)s.m * (s.k / G), 1e-2f);
        SharedBuffer wb = upload_v_(mc, w), qb = upload_v_(mc, q),
                     wsb = upload_v_(mc, ws), qsb = upload_v_(mc, qs);
        SharedBuffer y = mc->make_shared_buffer((std::size_t)s.m * s.n * 2);
        struct P { int m, n, k, g; long ldy; } p{s.m, s.n, s.k, G, s.n};
        const double flop = 2.0 * s.m * s.n * s.k;
        struct A {
          const ComputeFunction* fn;
          int rb;
          const char* name;
        };
        for (const A a : {A{&a32, 32, "simdgroup BM 32"},
                          A{&a64, 64, "simdgroup BM 64"},
                          A{&n64, 64, "matrix cores 64 x 64"}}) {
          const double ms = time_([&](ComputeEncoder& e) {
            e.set_function(*a.fn);
            e.set_buffer(0, qb); e.set_buffer(1, qsb); e.set_buffer(2, wb);
            e.set_buffer(3, wsb); e.set_buffer(4, y);
            e.set_constant(5, p);
            e.dispatch({(unsigned)((s.n + 63) / 64) * 128u,
                        (unsigned)((s.m + a.rb - 1) / a.rb), 1},
                       {128, 1, 1});
          }, 4);
          std::printf("[vidu_bench] w8a8 %5d x %5d x %5d g%-3d %-22s "
                      "%7.3f ms %6.1f TOP/s\n", s.m, s.n, s.k, G, a.name,
                      ms, flop / ms / 1e9);
        }
      }
    }
  }
  if (const char* e = std::getenv("VPIPE_VIDU_BENCH_ATTN");
      e != nullptr && e[0] == '0') {
    return;
  }
  // ---- the attention: 32 heads of 128, dense / int8 QK / + P*V ------------
  {
    setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "0", 1);
    genai::relayvsr::Ops ops;
    std::string e;
    ASSERT_TRUE(ops.load(mc, true, &e));
    const int H = 32, HD = 128;
    struct S { int n, kn; const char* what; };
    for (const S s : {S{1024, 24576, "editing 512, a chunk"},
                      S{2048, 26624, "editing 720p, a chunk"},
                      S{3072, 28672, "avatar 512, a chunk"},
                      S{6912, 64512, "avatar 768, a chunk"},
                      S{16384, 16411, "refiner avatar 512"},
                      S{36864, 36891, "refiner avatar 768"}}) {
      const std::size_t ld = (std::size_t)H * HD;
      std::vector<std::uint16_t> qh((std::size_t)s.n * ld),
          kh((std::size_t)s.kn * ld), vh((std::size_t)s.kn * ld);
      std::vector<float> mean(ld);
      for (auto& m : mean) { m = 2.0f * (r.unif() - 0.5f); }
      for (std::size_t i = 0; i < qh.size(); ++i) {
        qh[i] = to_bf16_(2.0f * (r.unif() - 0.5f));
      }
      for (std::size_t i = 0; i < kh.size(); ++i) {
        kh[i] = to_bf16_(mean[i % ld] + 2.0f * (r.unif() - 0.5f));
        vh[i] = to_bf16_(2.0f * (r.unif() - 0.5f));
      }
      SharedBuffer q = upload_v_(mc, qh), k = upload_v_(mc, kh),
                   v = upload_v_(mc, vh);
      SharedBuffer o[3];
      for (auto& b : o) { b = mc->make_shared_buffer(qh.size() * 2); }
      (void)ops.reserve_cross_int8(H, s.n, s.kn, 2);
      double ms[3];
      for (int mode = 0; mode < 3; ++mode) {
        ms[mode] = time_([&](ComputeEncoder& en) {
          ops.cross_attention(en, q, s.n, k, v, s.kn, o[mode], H, mode);
        }, 2);
      }
      auto dist = [&](const SharedBuffer& a) {
        const auto* x = (const std::uint16_t*)a.contents();
        const auto* y = (const std::uint16_t*)o[0].contents();
        double num = 0, den = 0;
        for (std::size_t i = 0; i < qh.size(); ++i) {
          const double d = (double)from_bf16_(x[i]) - from_bf16_(y[i]);
          num += d * d;
          den += (double)from_bf16_(y[i]) * from_bf16_(y[i]);
        }
        return std::sqrt(num / std::max(den, 1e-30));
      };
      std::printf("[vidu_bench] attn %5d x %5d (%s): dense %.2f ms, QK8 "
                  "%.2f (%.2fx, %.4f from dense), +PV8 %.2f (%.2fx, "
                  "%.4f)\n", s.n, s.kn, s.what, ms[0], ms[1],
                  ms[0] / ms[1], dist(o[1]), ms[2], ms[0] / ms[2],
                  dist(o[2]));
    }
    unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS");
  }
}
