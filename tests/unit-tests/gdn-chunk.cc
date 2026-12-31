// gdn-chunk.cc -- the gated-DeltaNet prefill recurrence in chunks
// (qwen3_5_gated_delta_chunk8_f16 on simdgroup matrices, every GPU;
// qwen3_5_gated_delta_chunk16_nax on the matrix cores) against an f64
// restatement of the recurrence and against the recurrent step.
//
// matches_the_recurrence: y and the final state from f64, beside the
//   recurrent ndv4 step's distance from the same f64 -- every head mapping
//   the family has (Hk 16 / Hv 16, 32, 48; a GGUF's strided Hk < 0), a tail
//   that is not a whole chunk, the state read and written in place, f16 and
//   bf16. No model.
// bench (VPIPE_GDN_CHUNK_BENCH=1; VPIPE_GDN_T, VPIPE_GDN_HV): ms a layer of
//   the step's ndv2 / ndv4 and both chunked kernels, 24 layers a commit on
//   one reused stream.

#include "minitest.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::metal_compute;

namespace {

constexpr int kD = 128;

std::uint16_t to_h_(float f) {
  _Float16 h = (_Float16)f;
  std::uint16_t u; std::memcpy(&u, &h, 2); return u;
}
float from_h_(std::uint16_t u) {
  _Float16 h; std::memcpy(&h, &u, 2); return (float)h;
}
std::uint16_t to_bf_(float f) {
  std::uint32_t x; std::memcpy(&x, &f, 4);
  x += 0x7fffu + ((x >> 16) & 1u);
  return (std::uint16_t)(x >> 16);
}
float from_bf_(std::uint16_t u) {
  std::uint32_t x = (std::uint32_t)u << 16;
  float f; std::memcpy(&f, &x, 4); return f;
}

struct Case {
  int T, Hk, Hv;   // Hk < 0: v-head h reads k-head h % |Hk|
  bool in_place;
};

struct Inputs {
  int T, Hk, Hv;
  std::vector<float> q, k, v, g, beta, s0;   // element values as rounded
};

Inputs make_inputs_(int T, int Hk_arg, int Hv, bool bf16, unsigned seed)
{
  const int Hk = std::abs(Hk_arg);
  Inputs in{T, Hk_arg, Hv, {}, {}, {}, {}, {}, {}};
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  auto round_ = [&](float f) {
    return bf16 ? from_bf_(to_bf_(f)) : from_h_(to_h_(f));
  };
  // q, k L2-normalised per head (q / sqrt(D) as the model scales it)
  auto heads = [&](std::vector<float>& x, int H, float scale) {
    x.resize((size_t)T * H * kD);
    for (int t = 0; t < T * H; ++t) {
      double ss = 0;
      float* r = x.data() + (size_t)t * kD;
      for (int d = 0; d < kD; ++d) { r[d] = nd(rng); ss += r[d] * r[d]; }
      const float inv = (float)(scale / std::sqrt(ss + 1e-6));
      for (int d = 0; d < kD; ++d) { r[d] = round_(r[d] * inv); }
    }
  };
  heads(in.q, Hk, 1.f / std::sqrt((float)kD));
  heads(in.k, Hk, 1.f);
  in.v.resize((size_t)T * Hv * kD);
  for (auto& e : in.v) { e = round_(nd(rng)); }
  in.g.resize((size_t)T * Hv);
  in.beta.resize((size_t)T * Hv);
  for (auto& e : in.g) { e = std::exp(-0.5f * ud(rng) * ud(rng)); }
  for (auto& e : in.beta) { e = 1.f / (1.f + std::exp(-2.f * nd(rng))); }
  in.s0.resize((size_t)Hv * kD * kD);
  for (auto& e : in.s0) { e = 0.1f * nd(rng); }
  return in;
}

// f64 recurrence: S <- g S; delta = (v - S k) beta; S += delta k^T;
// y = S q. S is [Hv][dv][dk].
void reference_(const Inputs& in, std::vector<double>& y,
                std::vector<double>& s)
{
  const int Hk = std::abs(in.Hk), Hv = in.Hv, T = in.T;
  y.assign((size_t)T * Hv * kD, 0.0);
  s.assign(in.s0.begin(), in.s0.end());
  for (int h = 0; h < Hv; ++h) {
    const int hk = in.Hk < 0 ? h % Hk : h / (Hv / Hk);
    double* S = s.data() + (size_t)h * kD * kD;
    for (int t = 0; t < T; ++t) {
      const float* q = in.q.data() + ((size_t)t * Hk + hk) * kD;
      const float* k = in.k.data() + ((size_t)t * Hk + hk) * kD;
      const float* v = in.v.data() + ((size_t)t * Hv + h) * kD;
      const double g = in.g[(size_t)t * Hv + h];
      const double b = in.beta[(size_t)t * Hv + h];
      for (int i = 0; i < kD; ++i) {
        double* r = S + (size_t)i * kD;
        double km = 0;
        for (int j = 0; j < kD; ++j) { r[j] *= g; km += r[j] * k[j]; }
        const double dl = (v[i] - km) * b;
        double o = 0;
        for (int j = 0; j < kD; ++j) { r[j] += dl * k[j]; o += r[j] * q[j]; }
        y[((size_t)t * Hv + h) * kD + i] = o;
      }
    }
  }
}

struct Run {
  std::vector<float> y, s;
};

bool run_(MetalCompute* mc, const ComputeFunction& fn, int dvy,
          const Inputs& in, bool bf16, bool in_place, Run& out)
{
  const int Hk = std::abs(in.Hk), Hv = in.Hv, T = in.T;
  auto elt = [&](const std::vector<float>& x) {
    SharedBuffer b = mc->make_shared_buffer(x.size() * 2);
    auto* u = static_cast<std::uint16_t*>(b.contents());
    for (size_t i = 0; i < x.size(); ++i) {
      u[i] = bf16 ? to_bf_(x[i]) : to_h_(x[i]);
    }
    return b;
  };
  auto f32 = [&](const std::vector<float>& x) {
    SharedBuffer b = mc->make_shared_buffer(x.size() * 4);
    std::memcpy(b.contents(), x.data(), x.size() * 4);
    return b;
  };
  SharedBuffer qb = elt(in.q), kb = elt(in.k), vb = elt(in.v);
  SharedBuffer gb = f32(in.g), bb = f32(in.beta), si = f32(in.s0);
  SharedBuffer so_own =
      in_place ? SharedBuffer{} : mc->make_shared_buffer(in.s0.size() * 4);
  const SharedBuffer& so = in_place ? si : so_own;
  SharedBuffer yb = mc->make_shared_buffer((size_t)T * Hv * kD * 2);
  (void)Hk;
  CommandStream st = mc->make_command_stream();
  {
    ComputeEncoder enc = st.begin_compute();
    enc.set_function(fn);
    enc.set_buffer(0, qb); enc.set_buffer(1, kb); enc.set_buffer(2, vb);
    enc.set_buffer(3, gb); enc.set_buffer(4, bb); enc.set_buffer(5, si);
    enc.set_buffer(6, yb); enc.set_buffer(7, so);
    enc.set_constant(8, T); enc.set_constant(9, in.Hk);
    enc.set_constant(10, Hv);
    enc.dispatch({32, (unsigned)dvy, (unsigned)Hv}, {32, 4, 1});
  }
  if (!st.commit().wait_ok()) { return false; }
  out.y.resize((size_t)T * Hv * kD);
  const auto* u = static_cast<const std::uint16_t*>(yb.contents());
  for (size_t i = 0; i < out.y.size(); ++i) {
    out.y[i] = bf16 ? from_bf_(u[i]) : from_h_(u[i]);
  }
  out.s.resize(in.s0.size());
  std::memcpy(out.s.data(), so.contents(), out.s.size() * 4);
  return true;
}

template <typename A>
double rel_(const A& a, const std::vector<double>& b)
{
  double n = 0, d = 0;
  for (size_t i = 0; i < b.size(); ++i) {
    const double e = (double)a[i] - b[i];
    n += e * e; d += b[i] * b[i];
  }
  return std::sqrt(n / std::max(d, 1e-300));
}

// VPIPE_GDN_NAX_SP=0|29: an A/B arm of the matrix-core kernel
std::string nax_name_()
{
  const char* e = std::getenv("VPIPE_GDN_NAX_SP");
  std::string n = "qwen3_5_gated_delta_chunk16_nax";
  if (e != nullptr && *e != 0) {
    n += std::string("_s") + e;
  }
  return n;
}

MetalCompute* mc_(Session& s)
{
  MetalCompute* mc = s.metal_compute();
  return (mc != nullptr && mc->valid()) ? mc : nullptr;
}

}  // namespace

TEST(gdn_chunk, matches_the_recurrence)
{
  Session sess;
  MetalCompute* mc = mc_(sess);
  if (mc == nullptr) { return; }
  const std::vector<Case> cases = {
      {37, 16, 32, false},  {64, 16, 16, true},  {200, 16, 48, false},
      {515, -16, 32, true}, {1029, 16, 32, true}, {9, 16, 32, false},
  };
  for (const bool bf16 : {false, true}) {
    const std::string sfx = bf16 ? "_bf16" : "";
    ComputeLibrary lib = mc->load_library("qwen3_5_gated_delta" + sfx);
    ComputeFunction step = lib.function("qwen3_5_gated_delta_step_ndv4_f16");
    ComputeFunction c8 = lib.function("qwen3_5_gated_delta_chunk8_f16");
    ASSERT_TRUE(step.valid() && c8.valid());
    if (!step.valid() || !c8.valid()) { return; }
    ComputeFunction c16;
    if (mc->supports_matrix_cores()) {
      ComputeLibrary nl = mc->load_library("gdn_chunk_nax" + sfx);
      c16 = nl.function(nax_name_());
      ASSERT_TRUE(c16.valid());
    }
    for (const Case& cs : cases) {
      const Inputs in = make_inputs_(cs.T, cs.Hk, cs.Hv, bf16,
                                     1234u + cs.T);
      std::vector<double> ry, rs;
      reference_(in, ry, rs);
      Run a, b, c;
      ASSERT_TRUE(run_(mc, step, kD / 4, in, bf16, cs.in_place, a));
      ASSERT_TRUE(run_(mc, c8, kD / 8, in, bf16, cs.in_place, b));
      const double sy = rel_(a.y, ry), ss = rel_(a.s, rs);
      const double y8 = rel_(b.y, ry), s8 = rel_(b.s, rs);
      double y16 = -1, s16 = -1;
      if (c16.valid()) {
        ASSERT_TRUE(run_(mc, c16, kD / 16, in, bf16, cs.in_place, c));
        y16 = rel_(c.y, ry); s16 = rel_(c.s, rs);
      }
      std::printf("[gdn_chunk] %s T %4d Hk %3d Hv %2d%s: y / state from "
                  "f64  step %.2e / %.2e  chunk8 %.2e / %.2e  chunk16 "
                  "%.2e / %.2e\n", bf16 ? "bf16" : "f16 ", cs.T, cs.Hk,
                  cs.Hv, cs.in_place ? " in place" : "", sy, ss, y8, s8,
                  y16, s16);
      // The output rounds to the element type: the chunked forms are held
      // to that rounding (a bar over the step's), the state, kept f32, to
      // a small multiple of the step's own f32 error.
      const double ybar = std::max(1.25 * sy, bf16 ? 6e-3 : 1e-3);
      const double sbar = std::max(4.0 * ss, 2e-5);
      EXPECT_TRUE(y8 < ybar);
      EXPECT_TRUE(s8 < sbar);
      // The matrix units: the split operands keep y within 2.5x the step's
      // and the state under 6e-4 (MEASURED 2.06x / 4.2e-4 in f16; MLX's
      // unsplit kernel, VPIPE_GDN_NAX_SP=0, reads 5.5x / 7.8e-4 and fails).
      if (c16.valid()) {
        EXPECT_TRUE(y16 < 2.5 * sy);
        EXPECT_TRUE(s16 < 6e-4);
      }
    }
  }
}

TEST(gdn_chunk, bench)
{
  if (std::getenv("VPIPE_GDN_CHUNK_BENCH") == nullptr) { return; }
  Session sess;
  MetalCompute* mc = mc_(sess);
  if (mc == nullptr) { return; }
  ComputeLibrary lib = mc->load_library("qwen3_5_gated_delta");
  struct Arm { const char* tag; ComputeFunction fn; int dvy; };
  std::vector<Arm> arms;
  arms.push_back({"ndv2", lib.function("qwen3_5_gated_delta_step_ndv2_f16"),
                  kD / 2});
  arms.push_back({"ndv4", lib.function("qwen3_5_gated_delta_step_ndv4_f16"),
                  kD / 4});
  arms.push_back({"chunk8", lib.function("qwen3_5_gated_delta_chunk8_f16"),
                  kD / 8});
  ComputeLibrary nl;
  if (mc->supports_matrix_cores()) {
    nl = mc->load_library("gdn_chunk_nax");
    arms.push_back(
        {"chunk16", nl.function(nax_name_()), kD / 16});
  }
  std::vector<int> Ts = {1024, 4096};
  if (const char* e = std::getenv("VPIPE_GDN_T")) { Ts = {std::atoi(e)}; }
  std::vector<int> Hvs = {32, 48};
  if (const char* e = std::getenv("VPIPE_GDN_HV")) { Hvs = {std::atoi(e)}; }
  const int layers = 24;
  CommandStream st = mc->make_command_stream();
  for (const int T : Ts) {
    for (const int Hv : Hvs) {
      const Inputs in = make_inputs_(T, 16, Hv, false, 99u);
      auto elt = [&](const std::vector<float>& x) {
        SharedBuffer b = mc->make_shared_buffer(x.size() * 2);
        auto* u = static_cast<std::uint16_t*>(b.contents());
        for (size_t i = 0; i < x.size(); ++i) { u[i] = to_h_(x[i]); }
        return b;
      };
      auto f32 = [&](const std::vector<float>& x) {
        SharedBuffer b = mc->make_shared_buffer(x.size() * 4);
        std::memcpy(b.contents(), x.data(), x.size() * 4);
        return b;
      };
      SharedBuffer qb = elt(in.q), kb = elt(in.k), vb = elt(in.v);
      SharedBuffer gb = f32(in.g), bb = f32(in.beta), sb = f32(in.s0);
      SharedBuffer yb = mc->make_shared_buffer((size_t)T * Hv * kD * 2);
      for (const Arm& a : arms) {
        if (!a.fn.valid()) { continue; }
        auto once = [&] {
          {
            ComputeEncoder enc = st.begin_compute();
            for (int l = 0; l < layers; ++l) {
              enc.set_function(a.fn);
              enc.set_buffer(0, qb); enc.set_buffer(1, kb);
              enc.set_buffer(2, vb); enc.set_buffer(3, gb);
              enc.set_buffer(4, bb); enc.set_buffer(5, sb);
              enc.set_buffer(6, yb); enc.set_buffer(7, sb);
              enc.set_constant(8, T); enc.set_constant(9, 16);
              enc.set_constant(10, Hv);
              enc.dispatch({32, (unsigned)a.dvy, (unsigned)Hv}, {32, 4, 1});
            }
          }
          st.commit().wait();
        };
        for (int w = 0; w < 3; ++w) { once(); }
        double best = 1e30;
        for (int r = 0; r < 5; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < 4; ++i) { once(); }
          const double ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0).count() / (4 * layers);
          best = std::min(best, ms);
        }
        std::printf("[gdn_chunk] bench T %5d Hv %2d %-8s %.3f ms a layer\n",
                    T, Hv, a.tag, best);
      }
    }
  }
}
