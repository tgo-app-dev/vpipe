// minimax-h3-pruned.cc -- ComfyUI's PRUNED MiniMax-H3 (its "curve form":
// an `adaln_t_table` and 8-wide AdaLN projections, no timestep MLP)
// against the released model it was pruned from.
//
// A small synthetic released DiT R is written, and its EXACT pruning P:
// the table holds the top-8 principal coordinates of R's curve
// t -> silu(temb(t)) on the 1025-knot grid, V their directions and m the
// mean, and each AdaLN projection is W8 = W V, b8 = b + W m. P must then
// run as R does -- alone, and under what moves the AdaLN:
//
//   - a full-model adapter's AdaLN modules, ported onto the curve;
//   - an adapter on the timestep MLP, and a flow map, whose embedding
//     leaves the curve: projected onto it, the rest baked through R's
//     AdaLN (Config::time_mlp_dir = R);
//
// and a ComfyUI `.diff` / `.diff_b` patch must be the patched file, bit
// for bit, and nothing at strength 0.
//
// Self-contained: writes its own files, loads no checkpoint.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/session.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/minimax-h3-scheduler.h"
#include "generative-models/shared/fp8-expand.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/tensor-parallel.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;

namespace {

namespace fs = std::filesystem;
namespace h3 = vpipe::genai::minimax_h3;
using H3 = MetalMiniMaxH3Transformer;

struct T {
  std::string               name;
  std::string               dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

bool
write_st_(const fs::path& p, const std::vector<T>& ts,
          const std::map<std::string, std::string>& meta = {})
{
  std::string hdr = "{";
  if (!meta.empty()) {
    hdr += "\"__metadata__\":{";
    bool first = true;
    for (const auto& [k, v] : meta) {
      std::string esc;
      for (char c : v) {
        if (c == '"' || c == '\\') { esc += '\\'; }
        esc += c;
      }
      hdr += (first ? "" : ",") + std::string("\"") + k + "\":\"" + esc +
             "\"";
      first = false;
    }
    hdr += "}";
    if (!ts.empty()) { hdr += ","; }
  }
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < ts.size(); ++i) {
    std::string shp;
    for (std::size_t d = 0; d < ts[i].shape.size(); ++d) {
      shp += (d ? "," : "") + std::to_string(ts[i].shape[d]);
    }
    hdr += (i ? "," : "") + std::string("\"") + ts[i].name +
           "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" + shp +
           "],\"data_offsets\":[" + std::to_string(off) + "," +
           std::to_string(off + ts[i].bytes.size()) + "]}";
    off += ts[i].bytes.size();
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) { hdr += ' '; }
  std::ofstream f(p, std::ios::binary);
  if (!f) { return false; }
  const std::uint64_t n = hdr.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(hdr.data(), (std::streamsize)hdr.size());
  for (const T& t : ts) {
    f.write(reinterpret_cast<const char*>(t.bytes.data()),
            (std::streamsize)t.bytes.size());
  }
  return f.good();
}

fs::path
tmp_(const std::string& name)
{
  return fs::temp_directory_path() /
         ("vpipe-h3-pruned-" + std::to_string(::getpid()) + "-" + name);
}

std::uint16_t
rne_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float
bf16f_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

T
f32_(const std::string& nm, std::vector<std::int64_t> shape,
     const std::vector<float>& v)
{
  T t{nm, "F32", std::move(shape), std::vector<std::uint8_t>(v.size() * 4)};
  std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
  return t;
}

// BF16, and `v` replaced by the values it holds.
T
bf16_(const std::string& nm, std::vector<std::int64_t> shape,
      std::vector<float>& v)
{
  T t{nm, "BF16", std::move(shape), std::vector<std::uint8_t>(v.size() * 2)};
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t b = rne_(v[i]);
    std::memcpy(&t.bytes[i * 2], &b, 2);
    v[i] = bf16f_(b);
  }
  return t;
}

// Symmetric eigenvectors by cyclic Jacobi: `a` [n, n] destroyed, `v`
// [n, n] the vectors as COLUMNS, `w` the values.
void
jacobi_(std::vector<double>& a, int n, std::vector<double>* v,
        std::vector<double>* w)
{
  v->assign((std::size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) { (*v)[(std::size_t)i * n + i] = 1.0; }
  auto A = [&](int i, int j) -> double& { return a[(std::size_t)i * n + j]; };
  auto V = [&](int i, int j) -> double& {
    return (*v)[(std::size_t)i * n + j];
  };
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) { off += A(i, j) * A(i, j); }
    }
    if (off < 1e-30) { break; }
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        if (std::fabs(A(p, q)) < 1e-300) { continue; }
        const double th = (A(q, q) - A(p, p)) / (2.0 * A(p, q));
        const double t = (th >= 0 ? 1.0 : -1.0) /
                         (std::fabs(th) + std::sqrt(th * th + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < n; ++k) {
          const double akp = A(k, p), akq = A(k, q);
          A(k, p) = c * akp - s * akq;
          A(k, q) = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          const double apk = A(p, k), aqk = A(q, k);
          A(p, k) = c * apk - s * aqk;
          A(q, k) = s * apk + c * aqk;
        }
        for (int k = 0; k < n; ++k) {
          const double vkp = V(k, p), vkq = V(k, q);
          V(k, p) = c * vkp - s * vkq;
          V(k, q) = s * vkp + c * vkq;
        }
      }
    }
  }
  w->resize((std::size_t)n);
  for (int i = 0; i < n; ++i) { (*w)[(std::size_t)i] = A(i, i); }
}

double
rel_(const std::vector<std::uint16_t>& x, const std::vector<std::uint16_t>& y)
{
  if (x.empty() || x.size() != y.size()) { return 1e9; }
  double d = 0.0, n = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double a = bf16f_(x[i]), b = bf16f_(y[i]);
    d += (a - b) * (a - b);
    n += b * b;
  }
  return std::sqrt(d / std::max(n, 1e-30));
}

// The two outputs' DIFFERENCE from a base, compared: how well P carries
// what an adapter does to R.
double
rel_delta_(const std::vector<std::uint16_t>& xp,
           const std::vector<std::uint16_t>& p,
           const std::vector<std::uint16_t>& xr,
           const std::vector<std::uint16_t>& r)
{
  if (xp.empty() || xp.size() != p.size() || xr.size() != r.size() ||
      xp.size() != xr.size()) {
    return 1e9;
  }
  double d = 0.0, n = 0.0;
  for (std::size_t i = 0; i < xp.size(); ++i) {
    const double dp = (double)bf16f_(xp[i]) - bf16f_(p[i]);
    const double dr = (double)bf16f_(xr[i]) - bf16f_(r[i]);
    d += (dp - dr) * (dp - dr);
    n += dr * dr;
  }
  return std::sqrt(d / std::max(n, 1e-30));
}

struct Env {
  const char* k;
  Env(const char* key, const char* v) : k(key) { ::setenv(key, v, 1); }
  ~Env() { ::unsetenv(k); }
};

// TWO RANKS IN ONE PROCESS (as tensor-parallel.cc's): each exchange
// leaves this rank's partial under its seq and takes the peer's.
struct PairLink {
  std::mutex              mu;
  std::condition_variable cv;
  struct Entry {
    std::vector<std::uint8_t> part[2];
    bool has[2] = {false, false};
    int  taken = 0;
  };
  std::map<std::uint64_t, Entry> at;
};
struct PairChannel final : TpChannel {
  std::shared_ptr<PairLink>  link;
  int                        me = 0;
  std::atomic<std::uint64_t> exchanges{0};
  PairChannel(std::shared_ptr<PairLink> l, int r) : link(std::move(l)), me(r)
  {
  }
  bool exchange(const void* partial, void* others, std::size_t bytes,
                TpDType, std::uint64_t seq, std::string* err) override
  {
    const auto* p = static_cast<const std::uint8_t*>(partial);
    std::unique_lock<std::mutex> lk(link->mu);
    PairLink::Entry& e = link->at[seq];
    e.part[me].assign(p, p + bytes);
    e.has[me] = true;
    link->cv.notify_all();
    if (!link->cv.wait_for(lk, std::chrono::seconds(60),
                           [&]() { return e.has[1 - me]; }) ||
        e.part[1 - me].size() != bytes) {
      if (err != nullptr) { *err = "the ranks are out of step"; }
      return false;
    }
    std::memcpy(others, e.part[1 - me].data(), bytes);
    exchanges.fetch_add(1);
    if (++e.taken == 2) { link->at.erase(seq); }
    return true;
  }
};

}  // namespace

// Run at ComfyUI's centred 8-wide curve, then at EverWorld-Omni's: a
// 12-wide table, an uncentred SVD of the released curve (its converter's
// compute_adaln_curve_basis), the AdaLN bias as released. RW the table's
// width; `centred` ComfyUI's form (the curve's mean in the bias).
TEST(minimax_h3_pruned, runs_as_the_released_model_it_was_pruned_from)
{
  auto pruned_case_ = [this](int RW, bool centred) {
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  Env noqmm("VPIPE_H3_NO_QMM_AUTOTUNE", "1");
  Env notile("VPIPE_H3_NO_ATTN_TILE_AUTOTUNE", "1");

  // hidden 256, 2 heads of 128, ffn 512, text 256; the released time MLP
  // 256 -> 64 -> 64; two main blocks and one refiner block.
  const int H = 256, A = 256, F = 512, TXT = 256, FREQ = 256, TH = 64,
            M = 64, LAYERS = 2, REFINER = 1, GRID = 1025, D = 18 * H,
            FD = 2 * H, RANK = 4;
  const std::string P = "model.diffusion_model.";
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto rnd = [&](std::size_t n, float sd, float mean = 0.0f) {
    std::vector<float> v(n);
    for (float& x : v) { x = mean + sd * nd(rng); }
    return v;
  };

  std::vector<T> shared;   // both files
  std::vector<T> rel;      // R alone
  auto add = [&](T t) {
    t.name = P + t.name;
    shared.push_back(std::move(t));
  };
  {
    std::vector<float> v;
    add(f32_("video_patch_proj.weight", {H, 96}, rnd(H * 96, 0.05f)));
    add(f32_("video_patch_proj.bias", {H}, rnd(H, 0.01f)));
    add(f32_("audio_patch_proj.weight", {H, 32}, rnd(H * 32, 0.05f)));
    add(f32_("audio_patch_proj.bias", {H}, rnd(H, 0.01f)));
    v = rnd((std::size_t)H * TXT, 0.03f);
    add(bf16_("condition_proj.weight", {H, TXT}, v));
    v = rnd(H, 0.01f);
    add(bf16_("condition_proj.bias", {H}, v));
    std::vector<float> inv(16);
    for (int i = 0; i < 16; ++i) {
      inv[(std::size_t)i] = 1.0f / std::pow(10000.0f, (float)(2 * i) / 32.0f);
    }
    add(f32_("rope.inv_freq", {16}, inv));
    for (int L = 0; L < LAYERS + REFINER; ++L) {
      const std::string b = L < LAYERS
          ? "blocks." + std::to_string(L) + "."
          : "token_refiner.blocks." + std::to_string(L - LAYERS) + ".";
      v = rnd(H, 0.02f, 1.0f); add(bf16_(b + "norm1.weight", {H}, v));
      v = rnd(H, 0.02f, 1.0f); add(bf16_(b + "norm2.weight", {H}, v));
      v = rnd(128, 0.02f, 1.0f); add(bf16_(b + "attn.q_norm.weight", {128}, v));
      v = rnd(128, 0.02f, 1.0f); add(bf16_(b + "attn.k_norm.weight", {128}, v));
      v = rnd((std::size_t)3 * A * H, 0.04f);
      add(bf16_(b + "attn.qkv_proj.weight", {3 * A, H}, v));
      v = rnd((std::size_t)H * A, 0.04f);
      add(bf16_(b + "attn.out_proj.weight", {H, A}, v));
      v = rnd((std::size_t)2 * F * H, 0.04f);
      add(bf16_(b + "mlp.fc1.weight", {2 * F, H}, v));
      v = rnd((std::size_t)H * F, 0.04f);
      add(bf16_(b + "mlp.fc2.weight", {H, F}, v));
    }
    v = rnd(H, 0.02f, 1.0f);
    add(bf16_("token_refiner.final_norm.weight", {H}, v));
    v = rnd(H, 0.02f, 1.0f);
    add(bf16_("final_layer.norm.weight", {H}, v));
    add(f32_("final_layer.video_out.weight", {96, H}, rnd(96 * H, 0.05f)));
    add(f32_("final_layer.video_out.bias", {96}, rnd(96, 0.01f)));
    add(f32_("final_layer.audio_out.weight", {32, H}, rnd(32 * H, 0.05f)));
    add(f32_("final_layer.audio_out.bias", {32}, rnd(32, 0.01f)));
  }
  // R's timestep MLP (F32, as released) and AdaLN (BF16).
  const std::vector<float> w1 = rnd((std::size_t)TH * FREQ, 0.15f);
  const std::vector<float> b1 = rnd(TH, 0.2f);
  const std::vector<float> w2 = rnd((std::size_t)M * TH, 0.3f);
  const std::vector<float> b2 = rnd(M, 0.2f);
  rel.push_back(f32_(P + "time_embedder.proj_in.weight", {TH, FREQ}, w1));
  rel.push_back(f32_(P + "time_embedder.proj_in.bias", {TH}, b1));
  rel.push_back(f32_(P + "time_embedder.proj_out.weight", {M, TH}, w2));
  rel.push_back(f32_(P + "time_embedder.proj_out.bias", {M}, b2));
  std::vector<std::vector<float>> aw(LAYERS + 1), ab(LAYERS + 1);
  for (int L = 0; L <= LAYERS; ++L) {
    const int n = L < LAYERS ? D : FD;
    const std::string nm = L < LAYERS
        ? "blocks." + std::to_string(L) + ".adaln_proj.linear"
        : std::string("final_layer.adaln_proj.linear");
    aw[(std::size_t)L] = rnd((std::size_t)n * M, 0.08f);
    ab[(std::size_t)L] = rnd((std::size_t)n, 0.05f);
    rel.push_back(bf16_(P + nm + ".weight", {n, M}, aw[(std::size_t)L]));
    rel.push_back(bf16_(P + nm + ".bias", {n}, ab[(std::size_t)L]));
  }

  // R's curve on the grid, in double as the model's own MLP runs it.
  std::vector<double> S((std::size_t)GRID * M);
  for (int g = 0; g < GRID; ++g) {
    const double t = (double)g / (GRID - 1);
    std::vector<double> e(FREQ), h(TH);
    for (int i = 0; i < FREQ / 2; ++i) {
      const double fr = std::exp(-std::log(1e4) * i / (FREQ / 2));
      e[(std::size_t)i] = std::cos(t * fr);
      e[(std::size_t)(FREQ / 2 + i)] = std::sin(t * fr);
    }
    for (int o = 0; o < TH; ++o) {
      double a = b1[(std::size_t)o];
      for (int i = 0; i < FREQ; ++i) {
        a += (double)w1[(std::size_t)o * FREQ + i] * e[(std::size_t)i];
      }
      h[(std::size_t)o] = a / (1.0 + std::exp(-a));
    }
    for (int o = 0; o < M; ++o) {
      double a = b2[(std::size_t)o];
      for (int i = 0; i < TH; ++i) {
        a += (double)w2[(std::size_t)o * TH + i] * h[(std::size_t)i];
      }
      S[(std::size_t)g * M + o] = a / (1.0 + std::exp(-a));
    }
  }
  // Its principal directions -- about its mean (ComfyUI's), or about 0
  // (an uncentred SVD, EverWorld-Omni's converter's).
  std::vector<double> mean((std::size_t)M, 0.0), cov((std::size_t)M * M, 0.0);
  if (centred) {
    for (int g = 0; g < GRID; ++g) {
      for (int j = 0; j < M; ++j) {
        mean[(std::size_t)j] += S[(std::size_t)g * M + j];
      }
    }
    for (double& x : mean) { x /= GRID; }
  }
  for (int g = 0; g < GRID; ++g) {
    for (int a = 0; a < M; ++a) {
      const double ca = S[(std::size_t)g * M + a] - mean[(std::size_t)a];
      for (int b = 0; b < M; ++b) {
        cov[(std::size_t)a * M + b] +=
            ca * (S[(std::size_t)g * M + b] - mean[(std::size_t)b]);
      }
    }
  }
  std::vector<double> vec, val;
  jacobi_(cov, M, &vec, &val);
  std::vector<int> order((std::size_t)M);
  for (int i = 0; i < M; ++i) { order[(std::size_t)i] = i; }
  std::sort(order.begin(), order.end(), [&](int x, int y) {
    return val[(std::size_t)x] > val[(std::size_t)y];
  });
  double all = 0.0, rest = 0.0;
  for (int i = 0; i < M; ++i) {
    all += std::max(0.0, val[(std::size_t)order[(std::size_t)i]]);
    if (i >= RW) {
      rest += std::max(0.0, val[(std::size_t)order[(std::size_t)i]]);
    }
  }
  std::printf("[minimax_h3_pruned] %d wide, %s: the synthetic curve: %.3g of "
              "its energy outside %d dimensions\n", RW,
              centred ? "centred" : "uncentred", rest / all, RW);
  ASSERT_TRUE(rest / all < 1e-7);
  if (!(rest / all < 1e-7)) { return; }
  // V [M, RW], the table T = (S - m) V (m 0 uncentred).
  std::vector<double> V((std::size_t)M * RW);
  for (int j = 0; j < M; ++j) {
    for (int k = 0; k < RW; ++k) {
      V[(std::size_t)j * RW + k] =
          vec[(std::size_t)j * M + order[(std::size_t)k]];
    }
  }
  std::vector<float> table((std::size_t)GRID * RW);
  for (int g = 0; g < GRID; ++g) {
    for (int k = 0; k < RW; ++k) {
      double a = 0.0;
      for (int j = 0; j < M; ++j) {
        a += (S[(std::size_t)g * M + j] - mean[(std::size_t)j]) *
             V[(std::size_t)j * RW + k];
      }
      table[(std::size_t)g * RW + k] = (float)a;
    }
  }
  // P's AdaLN: W' = W V, b' = b + W m, F32.
  std::vector<std::vector<float>> pw(LAYERS + 1), pb(LAYERS + 1);
  for (int L = 0; L <= LAYERS; ++L) {
    const int n = L < LAYERS ? D : FD;
    const std::vector<float>& w = aw[(std::size_t)L];
    pw[(std::size_t)L].resize((std::size_t)n * RW);
    pb[(std::size_t)L].resize((std::size_t)n);
    for (int r = 0; r < n; ++r) {
      double bm = ab[(std::size_t)L][(std::size_t)r];
      for (int j = 0; j < M; ++j) {
        bm += (double)w[(std::size_t)r * M + j] * mean[(std::size_t)j];
      }
      pb[(std::size_t)L][(std::size_t)r] = (float)bm;
      for (int k = 0; k < RW; ++k) {
        double a = 0.0;
        for (int j = 0; j < M; ++j) {
          a += (double)w[(std::size_t)r * M + j] * V[(std::size_t)j * RW + k];
        }
        pw[(std::size_t)L][(std::size_t)r * RW + k] = (float)a;
      }
    }
  }
  auto pruned_file = [&](const fs::path& p,
                         const std::vector<std::vector<float>>& w,
                         const std::vector<std::vector<float>>& b) {
    std::vector<T> ts = shared;
    ts.push_back(f32_(P + "adaln_t_table", {GRID, RW}, table));
    for (int L = 0; L <= LAYERS; ++L) {
      const int n = L < LAYERS ? D : FD;
      const std::string nm = L < LAYERS
          ? "blocks." + std::to_string(L) + ".adaln_proj.linear"
          : std::string("final_layer.adaln_proj.linear");
      ts.push_back(f32_(P + nm + ".weight", {n, RW}, w[(std::size_t)L]));
      ts.push_back(f32_(P + nm + ".bias", {n}, b[(std::size_t)L]));
    }
    return write_st_(p, ts);
  };
  const fs::path fr = tmp_(std::to_string(RW) + "-released.safetensors");
  const fs::path fp = tmp_(std::to_string(RW) + "-pruned.safetensors");
  {
    std::vector<T> ts = shared;
    for (T& t : rel) { ts.push_back(t); }
    ASSERT_TRUE(write_st_(fr, ts));
  }
  ASSERT_TRUE(pruned_file(fp, pw, pb));
  // The same file with BARE names, as Comfy-Org's official pruned files
  // ship (no model prefix, no metadata): read as ComfyUI's, qkv flat.
  const fs::path fbare = tmp_(std::to_string(RW) + "-pruned-bare.safetensors");
  {
    std::vector<T> ts = shared;
    ts.push_back(f32_(P + "adaln_t_table", {GRID, RW}, table));
    for (int L = 0; L <= LAYERS; ++L) {
      const int n = L < LAYERS ? D : FD;
      const std::string nm = L < LAYERS
          ? "blocks." + std::to_string(L) + ".adaln_proj.linear"
          : std::string("final_layer.adaln_proj.linear");
      ts.push_back(f32_(P + nm + ".weight", {n, RW}, pw[(std::size_t)L]));
      ts.push_back(f32_(P + nm + ".bias", {n}, pb[(std::size_t)L]));
    }
    for (T& t : ts) { t.name = t.name.substr(P.size()); }
    ASSERT_TRUE(write_st_(fbare, ts));
  }

  // ---- the adapters ---------------------------------------------------
  auto factors = [&](std::vector<T>* ts, const std::string& mod, int n,
                     int k, float sa, float sb) {
    std::vector<float> a = rnd((std::size_t)RANK * k, sa);
    std::vector<float> b = rnd((std::size_t)n * RANK, sb);
    ts->push_back(bf16_(mod + ".lora_A.weight", {RANK, k}, a));
    ts->push_back(bf16_(mod + ".lora_B.weight", {n, RANK}, b));
  };
  // A full-model adapter on the AdaLN.
  const fs::path la = tmp_(std::to_string(RW) + "-lora-adaln.safetensors");
  {
    std::vector<T> ts;
    for (int L = 0; L < LAYERS; ++L) {
      factors(&ts, "blocks." + std::to_string(L) + ".adaln_proj.linear", D,
              M, 0.3f, 0.3f);
    }
    factors(&ts, "final_layer.adaln_proj.linear", FD, M, 0.3f, 0.3f);
    ASSERT_TRUE(write_st_(la, ts));
  }
  // One on the timestep MLP.
  const fs::path lt = tmp_(std::to_string(RW) + "-lora-time.safetensors");
  {
    std::vector<T> ts;
    factors(&ts, "time_embedder.proj_out", M, TH, 0.4f, 0.4f);
    ASSERT_TRUE(write_st_(lt, ts));
  }
  // A flow map: both embedders adapted, a header.
  const fs::path lf = tmp_(std::to_string(RW) + "-lora-flow.safetensors");
  {
    std::vector<T> ts;
    factors(&ts, "time_embedder.proj_in", TH, FREQ, 0.2f, 0.2f);
    factors(&ts, "time_embedder.proj_out", M, TH, 0.2f, 0.2f);
    factors(&ts, "endpoint_time_embedder.proj_in", TH, FREQ, 0.3f, 0.3f);
    factors(&ts, "endpoint_time_embedder.proj_out", M, TH, 0.3f, 0.3f);
    ASSERT_TRUE(write_st_(lf, ts,
                          {{"hyperflow", "true"},
                           {"hyperflow_gate", "0.25"},
                           {"hyperflow_sigmas", "[1.0, 0.5, 0.0]"}}));
  }
  // ComfyUI weight diffs, and the file they patch.
  const float ks = 0.7f;
  const fs::path ld = tmp_(std::to_string(RW) + "-lora-diff.safetensors");
  const fs::path fpd = tmp_(std::to_string(RW) + "-pruned-patched.safetensors");
  {
    std::vector<T> ts;
    std::vector<std::vector<float>> w2p = pw, b2p = pb;
    for (int L = 0; L <= LAYERS; ++L) {
      const int n = L < LAYERS ? D : FD;
      const std::string nm = L < LAYERS
          ? "blocks." + std::to_string(L) + ".adaln_proj.linear"
          : std::string("final_layer.adaln_proj.linear");
      const std::vector<float> dw = rnd((std::size_t)n * RW, 0.05f);
      const std::vector<float> db = rnd((std::size_t)n, 0.02f);
      ts.push_back(f32_("diffusion_model." + nm + ".diff", {n, RW}, dw));
      ts.push_back(f32_("diffusion_model." + nm + ".diff_b", {n}, db));
      for (std::size_t i = 0; i < dw.size(); ++i) {
        w2p[(std::size_t)L][i] = std::fma(ks, dw[i], pw[(std::size_t)L][i]);
      }
      for (std::size_t i = 0; i < db.size(); ++i) {
        b2p[(std::size_t)L][i] = std::fma(ks, db[i], pb[(std::size_t)L][i]);
      }
    }
    ASSERT_TRUE(write_st_(ld, ts));
    ASSERT_TRUE(pruned_file(fpd, w2p, b2p));
  }

  // ---- runs -----------------------------------------------------------
  H3::Config rc, pc;
  std::string err;
  ASSERT_TRUE(H3::config_from_json(fr.string(), rc, &err));
  ASSERT_TRUE(H3::config_from_json(fp.string(), pc, &err));
  EXPECT_TRUE(!rc.pruned() && pc.pruned() && pc.curve_grid == GRID &&
              pc.time_dim == RW && rc.time_dim == M);
  // A RANK of the pruned DiT holds its share and the AdaLN projections
  // whole, as stored, and no tables (a pruned DiT never bakes): what the
  // plan books for it (tp_held_bytes), to the byte, held and streamed,
  // whatever schedule the plan bounds its bake by.
  for (const bool stream : {false, true}) {
    for (int r = 0; r < 2; ++r) {
      H3::Config c = pc;
      c.tp = TpShare{};
      c.tp.rank = r;
      c.tp.ranks = 2;
      c.tp.n_heads = pc.n_heads;
      c.tp.n_ffn = pc.ffn;
      c.tp.head0 = r == 0 ? 0 : 1;
      c.tp.head1 = r == 0 ? 1 : pc.n_heads;
      c.tp.ffn0 = r == 0 ? 0 : F / 2;
      c.tp.ffn1 = r == 0 ? F / 2 : F;
      std::unique_ptr<H3> m = H3::load(fp.string(), mc, c, stream, {});
      ASSERT_TRUE(m != nullptr);
      if (m == nullptr) { return; }
      const std::size_t held = m->held_bytes();
      std::size_t floor = 0;
      const std::size_t booked =
          H3::tp_held_bytes(fp.string(), c, 24, mc, &floor);
      // Streamed and before a forward, it holds the floor less the two
      // blocks a forward runs and reads under it.
      std::printf("[minimax_h3_pruned] %d-wide rank %d%s: held %zu, "
                  "booked %zu (floor %zu) bytes\n", RW, r,
                  stream ? " streamed" : "", held, booked, floor);
      EXPECT_TRUE(stream ? held <= floor && held > floor / 3
                         : held == booked);
    }
  }
  const int latf = 2, lath = 8, latw = 8, naud = 8, ntext = 8;
  h3::PackedLayout lay;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  ASSERT_TRUE(h3::build_packed_sequence(tags, latf, lath, latw, naud,
                                        rc.patch_h, rc.patch_w,
                                        h3::kAudioChannels,
                                        {h3::Anchor::kFirst}, &lay));
  auto input = [&](std::size_t n, float k) {
    metal_compute::SharedBuffer b = mc->make_shared_buffer(n * 2);
    auto* p = static_cast<std::uint16_t*>(b.contents());
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = rne_(std::sin((float)i * k) * 0.5f);
    }
    return b;
  };
  const metal_compute::SharedBuffer vb = input(
      lay.video_indices.size() * (std::size_t)rc.video_patch_elems(), 0.017f);
  const metal_compute::SharedBuffer abuf = input(
      (std::size_t)lay.num_audio_rows * (std::size_t)rc.audio_channels,
      0.031f);
  const metal_compute::SharedBuffer tb =
      input((std::size_t)ntext * rc.text_dim, 0.005f);
  const float kV[] = {0.85f, 0.4f};
  const float kA[] = {0.75f, 0.35f};
  std::vector<std::vector<float>> uniqs(2), ends(2);
  std::vector<std::vector<int>> ridx(2);
  for (int i = 0; i < 2; ++i) {
    h3::build_row_timesteps(lay, kV[i], kA[i], 1.0f, &uniqs[(std::size_t)i],
                            &ridx[(std::size_t)i]);
    for (float t : uniqs[(std::size_t)i]) {
      ends[(std::size_t)i].push_back(std::min(1.0f, t + 0.15f));
    }
  }
  struct Out {
    std::vector<std::uint16_t> v;
    std::vector<std::uint16_t> v1;   // rank 1's, split
    std::uint64_t exchanges = 0;
    int modules = 0;
    bool loaded = false;
  };
  // Two forwards (the second compared), baked over both when asked --
  // which a pruned DiT under a moved embedding requires. SPLIT: two
  // ranks in this process (one head and half the feed-forward each),
  // each its own forward on its own thread, the AdaLN whole on both.
  auto run = [&](const fs::path& file, H3::Config cfg,
                 const std::vector<H3::LoraSpec>& loras, bool bake,
                 bool flow, float live = -1.0f, bool split = false,
                 bool stream = false) -> Out {
    Out o;
    const int nr = split ? 2 : 1;
    std::unique_ptr<H3> m[2];
    auto link = std::make_shared<PairLink>();
    std::shared_ptr<PairChannel> ch[2];
    for (int r = 0; r < nr; ++r) {
      H3::Config c = cfg;
      if (split) {
        c.tp = TpShare{};
        c.tp.rank = r;
        c.tp.ranks = 2;
        c.tp.n_heads = cfg.n_heads;
        c.tp.n_ffn = cfg.ffn;
        c.tp.head0 = r == 0 ? 0 : 1;
        c.tp.head1 = r == 0 ? 1 : cfg.n_heads;
        c.tp.ffn0 = r == 0 ? 0 : cfg.ffn / 2;
        c.tp.ffn1 = r == 0 ? cfg.ffn / 2 : cfg.ffn;
      }
      try {
        m[r] = H3::load(file.string(), mc, c, stream, loras);
      } catch (const std::exception& e) {
        std::printf("[minimax_h3_pruned] refused: %s\n", e.what());
      }
      if (m[r] == nullptr) { return o; }
      if (live >= 0.0f) { m[r]->set_lora_scale(0, live); }
      m[r]->set_gemm_route(H3::GemmRoute::kSteelBm32);
      std::string berr;
      if (bake && !m[r]->bake_adaln(uniqs, &berr, flow ? &ends : nullptr)) {
        std::printf("[minimax_h3_pruned] bake: %s\n", berr.c_str());
        return o;
      }
      if (split) {
        ch[r] = std::make_shared<PairChannel>(link, r);
        if (!m[r]->begin_tp_generation(ch[r], &berr)) {
          std::printf("[minimax_h3_pruned] begin: %s\n", berr.c_str());
          return o;
        }
      }
    }
    o.loaded = true;
    o.modules = loras.empty() ? 0 : m[0]->lora_modules(0);
    std::vector<std::uint16_t>* got[2] = {&o.v, &o.v1};
    bool ok[2] = {false, false};
    auto fwd = [&](int r) {
      H3::Velocity out;
      for (int i = 0; i < 2; ++i) {
        H3::Step st;
        st.video = &vb;
        st.audio = &abuf;
        st.text = &tb;
        st.layout = &lay;
        st.timesteps = &uniqs[(std::size_t)i];
        st.row_timestep_index = &ridx[(std::size_t)i];
        if (flow) { st.endpoints = &ends[(std::size_t)i]; }
        if (bake) { st.schedule_index = i; }
        std::string ferr;
        out = m[r]->forward(st, &ferr);
        if (out.empty()) {
          std::printf("[minimax_h3_pruned] forward %d: %s\n", r,
                      ferr.c_str());
          return;
        }
      }
      const auto* p =
          static_cast<const std::uint16_t*>(out.video.contents());
      got[r]->assign(p, p + out.video.byte_size() / 2);
      ok[r] = true;
    };
    if (split) {
      std::thread t1([&]() { fwd(1); });
      fwd(0);
      t1.join();
      o.exchanges = ch[0]->exchanges.load();
    } else {
      fwd(0);
    }
    if (!ok[0] || (split && !ok[1])) { o.v.clear(); }
    return o;
  };
  H3::Config pcm = pc;
  pcm.time_mlp_dir = fr.string();

  const Out r0 = run(fr, rc, {}, false, false);
  const Out p0 = run(fp, pcm, {}, false, false);
  H3::Config bc;
  const bool bare_read = H3::config_from_json(fbare.string(), bc, &err) &&
                         bc.pruned() && !bc.qkv_per_head;
  const Out pbare = bare_read ? run(fbare, bc, {}, false, false) : Out{};
  ASSERT_TRUE(!r0.v.empty() && !p0.v.empty());
  const double base = rel_(p0.v, r0.v);

  // A full-model AdaLN adapter: R binds factors, P ports them.
  const Out ra = run(fr, rc, {{la.string(), 1.0f}}, false, false);
  const Out pa = run(fp, pcm, {{la.string(), 1.0f}}, false, false);
  // On the timestep MLP, and a flow map: P projects and bakes the rest.
  // At strength 0.25: at 1 this adapter drives the synthetic forward
  // where a 0.4% change of its strength moves R 1.1%, 3.3x the linear
  // share -- and P against R grows with it (8.6%), the two models'
  // rounding amplified rather than any part missing; it falls to the
  // pruning's own 1% as the strength does (3.1 / 1.5 / 1.0% at 0.5 /
  // 0.25 / 0.1).
  const float kts = 0.25f;
  const Out rt = run(fr, rc, {{lt.string(), kts}}, true, false);
  const Out pt = run(fp, pcm, {{lt.string(), kts}}, true, false);
  const Out rf = run(fr, rc, {{lf.string(), 1.0f}}, true, true);
  const Out pf = run(fp, pcm, {{lf.string(), 1.0f}}, true, true);
  // Without the released MLP an adapter of the timestep MLP alone binds
  // nothing and is refused, and so is a flow map.
  const Out pt_none = run(fp, pc, {{lt.string(), 1.0f}}, false, false);
  const Out pf_none = run(fp, pc, {{lf.string(), 1.0f}}, true, true);
  // A ComfyUI patch, against the patched file; and at strength 0.
  const Out pd = run(fp, pc, {{ld.string(), ks}}, false, false);
  const Out pdt = run(fpd, pc, {}, false, false);
  const Out pd0 = run(fp, pc, {{ld.string(), ks}}, false, false, 0.0f);

  const double da = rel_delta_(pa.v, p0.v, ra.v, r0.v);
  const double dt = rel_(pt.v, rt.v);
  const double df = rel_(pf.v, rf.v);
  std::printf("[minimax_h3_pruned] (%d wide) P against R: alone %.3g; under a "
              "full-model AdaLN adapter, its effect carried to %.3g (it "
              "moves R %.3g); under a timestep-MLP adapter %.3g (it moves "
              "R %.3g); under a flow map %.3g (it moves R %.3g)\n", RW,
              base, da, rel_(ra.v, r0.v), dt, rel_(rt.v, r0.v), df,
              rel_(rf.v, r0.v));
  std::printf("[minimax_h3_pruned] ComfyUI .diff: %s the patched file, %s "
              "the base at strength 0 (%d module(s)); with no released "
              "MLP the timestep adapter %s, the flow map %s\n",
              pd.v == pdt.v ? "IDENTICAL to" : "DIFFERENT from",
              pd0.v == p0.v ? "IDENTICAL to" : "DIFFERENT from", pd.modules,
              pt_none.loaded ? "LOADED" : "refused",
              pf_none.loaded ? "LOADED" : "refused");
  // The pruning is exact up to the curve's 8-dimensional fit and the
  // forward's rounding; each adapter must move R well past that, and P
  // must carry the move to within a few percent of it.
  EXPECT_TRUE(base < 2e-2);
  EXPECT_TRUE(rel_(ra.v, r0.v) > 5.0 * base && da < 5e-2);
  EXPECT_TRUE(rel_(rt.v, r0.v) > 5.0 * base && dt < 2.5 * base);
  EXPECT_TRUE(rel_(rf.v, r0.v) > 5.0 * base &&
              df < 0.1 * rel_(rf.v, r0.v));
  EXPECT_TRUE(pd.modules > 0 && !pd.v.empty() && pd.v == pdt.v);
  EXPECT_TRUE(pd0.v == p0.v);
  EXPECT_TRUE(!pt_none.loaded && !pf_none.loaded);
  // SPLIT across two ranks, the AdaLN whole on each: alone, under the
  // timestep adapter and under the flow map (both of which bake the
  // off-curve remainder on every rank), loaded whole and streamed. The
  // ranks agree bit for bit; against the unsplit model the split is the
  // bf16 rounding of two partial sums in place of one.
  struct SplitArm {
    const char* name;
    std::vector<H3::LoraSpec> lo;
    bool bake, flow;
    const Out* whole;
  };
  const SplitArm arms[] = {
      {"alone", {}, false, false, &p0},
      {"timestep adapter", {{lt.string(), kts}}, true, false, &pt},
      {"flow map", {{lf.string(), 1.0f}}, true, true, &pf},
  };
  double split_base = 0.0;
  for (const SplitArm& a : arms) {
    for (const bool stream : {false, true}) {
      const Out sp = run(fp, pcm, a.lo, a.bake, a.flow, -1.0f, true, stream);
      const double d = sp.v.empty() ? 1.0 : rel_(sp.v, a.whole->v);
      const double moved =
          a.whole == &p0 ? 0.0 : rel_(a.whole->v, p0.v);
      if (a.whole == &p0 && !stream) { split_base = d; }
      std::printf("[minimax_h3_pruned] (%d wide) split, %s%s: ranks %s, "
                  "%llu exchanges, against unsplit %.3g (the adapter moves "
                  "the base %.3g)\n", RW, a.name, stream ? ", streamed" : "",
                  !sp.v.empty() && sp.v == sp.v1 ? "IDENTICAL" : "DIFFER",
                  (unsigned long long)sp.exchanges, d, moved);
      EXPECT_TRUE(sp.loaded && !sp.v.empty() && sp.v == sp.v1 &&
                  sp.exchanges > 0);
      // Within a few times the split's own rounding, and far under what
      // the adapter moves.
      EXPECT_TRUE(d < 1e-2);
      if (a.whole != &p0) {
        EXPECT_TRUE(d < 0.1 * moved && d < 4.0 * split_base + 2e-3);
      }
    }
  }
  std::printf("[minimax_h3_pruned] bare names (Comfy-Org's official form): "
              "%s, %s the prefixed file\n", bare_read ? "read flat" : "REFUSED",
              pbare.v == p0.v ? "IDENTICAL to" : "DIFFERENT from");
  EXPECT_TRUE(bare_read && pbare.v == p0.v);
  for (const fs::path& f : {fr, fp, fbare, la, lt, lf, ld, fpd}) {
    fs::remove(f);
  }
  };
  pruned_case_(8, true);
  pruned_case_(12, false);
}

// pi-H3 (Lakonik/pi-H3): a LoRA plus WHOLE-TENSOR OVERWRITES in the
// diffusers spelling -- every block's pruned AdaLN, one block's out /
// fc1 / fc2, the output AdaLN, norm and heads -- applied whole while the
// adapter is live, and a pi-Flow sampling contract read off its header
// and its name. Against the same DiT with those tensors PATCHED IN (the
// Comfy names, fc1's halves swapped as ComfyUI-piFlow's key map swaps
// them) and the LoRA in this model's own names.
TEST(minimax_h3_pruned, pi_flow_overwrites_are_the_patched_file)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  Env noqmm("VPIPE_H3_NO_QMM_AUTOTUNE", "1");
  Env notile("VPIPE_H3_NO_ATTN_TILE_AUTOTUNE", "1");
  const int H = 256, A = 256, F = 512, TXT = 256, LAYERS = 2, REFINER = 1,
            GRID = 1025, D = 18 * H, FD = 2 * H, RANK = 4;
  const std::string P = "model.diffusion_model.";
  std::mt19937 rng(23);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto rnd = [&](std::size_t n, float sd, float mean = 0.0f) {
    std::vector<float> v(n);
    for (float& x : v) { x = mean + sd * nd(rng); }
    return v;
  };
  // F16, and `v` replaced by the values it holds.
  auto f16 = [](const std::string& nm, std::vector<std::int64_t> shape,
                std::vector<float>& v) {
    T t{nm, "F16", std::move(shape), std::vector<std::uint8_t>(v.size() * 2)};
    for (std::size_t i = 0; i < v.size(); ++i) {
      const _Float16 h = (_Float16)v[i];
      std::memcpy(&t.bytes[i * 2], &h, 2);
      v[i] = (float)h;
    }
    return t;
  };
  // The base DiT, by name: what the patched file replaces.
  std::map<std::string, T> base;
  auto put = [&](T t) { base[t.name] = std::move(t); };
  {
    std::vector<float> v;
    put(f32_("video_patch_proj.weight", {H, 96}, rnd(H * 96, 0.05f)));
    put(f32_("video_patch_proj.bias", {H}, rnd(H, 0.01f)));
    put(f32_("audio_patch_proj.weight", {H, 32}, rnd(H * 32, 0.05f)));
    put(f32_("audio_patch_proj.bias", {H}, rnd(H, 0.01f)));
    v = rnd((std::size_t)H * TXT, 0.03f);
    put(bf16_("condition_proj.weight", {H, TXT}, v));
    v = rnd(H, 0.01f);
    put(bf16_("condition_proj.bias", {H}, v));
    std::vector<float> inv(16);
    for (int i = 0; i < 16; ++i) {
      inv[(std::size_t)i] = 1.0f / std::pow(10000.0f, (float)(2 * i) / 32.0f);
    }
    put(f32_("rope.inv_freq", {16}, inv));
    for (int L = 0; L < LAYERS + REFINER; ++L) {
      const std::string b = L < LAYERS
          ? "blocks." + std::to_string(L) + "."
          : "token_refiner.blocks." + std::to_string(L - LAYERS) + ".";
      v = rnd(H, 0.02f, 1.0f); put(bf16_(b + "norm1.weight", {H}, v));
      v = rnd(H, 0.02f, 1.0f); put(bf16_(b + "norm2.weight", {H}, v));
      v = rnd(128, 0.02f, 1.0f); put(bf16_(b + "attn.q_norm.weight", {128}, v));
      v = rnd(128, 0.02f, 1.0f); put(bf16_(b + "attn.k_norm.weight", {128}, v));
      v = rnd((std::size_t)3 * A * H, 0.04f);
      put(bf16_(b + "attn.qkv_proj.weight", {3 * A, H}, v));
      v = rnd((std::size_t)H * A, 0.04f);
      put(bf16_(b + "attn.out_proj.weight", {H, A}, v));
      v = rnd((std::size_t)2 * F * H, 0.04f);
      put(bf16_(b + "mlp.fc1.weight", {2 * F, H}, v));
      v = rnd((std::size_t)H * F, 0.04f);
      put(bf16_(b + "mlp.fc2.weight", {H, F}, v));
      if (L < LAYERS) {
        put(f32_(b + "adaln_proj.linear.weight", {D, 8}, rnd(D * 8, 0.1f)));
        put(f32_(b + "adaln_proj.linear.bias", {D}, rnd(D, 0.05f)));
      }
    }
    v = rnd(H, 0.02f, 1.0f);
    put(bf16_("token_refiner.final_norm.weight", {H}, v));
    v = rnd(H, 0.02f, 1.0f);
    put(bf16_("final_layer.norm.weight", {H}, v));
    put(f32_("final_layer.video_out.weight", {96, H}, rnd(96 * H, 0.05f)));
    put(f32_("final_layer.video_out.bias", {96}, rnd(96, 0.01f)));
    put(f32_("final_layer.audio_out.weight", {32, H}, rnd(32 * H, 0.05f)));
    put(f32_("final_layer.audio_out.bias", {32}, rnd(32, 0.01f)));
    put(f32_("final_layer.adaln_proj.linear.weight", {FD, 8},
             rnd(FD * 8, 0.1f)));
    put(f32_("final_layer.adaln_proj.linear.bias", {FD}, rnd(FD, 0.05f)));
    put(f32_("adaln_t_table", {GRID, 8}, rnd(GRID * 8, 0.3f)));
  }
  auto write_dit = [&](const fs::path& p, const std::map<std::string, T>& m) {
    std::vector<T> ts;
    for (const auto& [nm, t] : m) {
      ts.push_back(t);
      ts.back().name = P + nm;
    }
    return write_st_(p, ts);
  };
  // The adapter (diffusers names) and the patched DiT beside it.
  std::vector<T> ad;        // pi-H3's spelling
  std::vector<T> ad_lora;   // its LoRA, this model's names
  // The whole adapter in this model's own spelling, F16 as `ad` holds it
  // (DWD UltraFrame's): fc1 in the model's [gate; value] order.
  std::vector<T> ad_own;
  std::map<std::string, T> patched = base;
  auto over = [&](const std::string& dname, const std::string& cname,
                  std::vector<std::int64_t> shape, float sd, bool swap) {
    std::size_t n = 1;
    for (auto d : shape) { n *= (std::size_t)d; }
    std::vector<float> v = rnd(n, sd);
    ad.push_back(f16(dname, shape, v));
    if (swap) {
      const std::size_t h = n / 2;
      std::rotate(v.begin(), v.begin() + (std::ptrdiff_t)h, v.end());
    }
    {
      std::vector<float> o = v;
      ad_own.push_back(f16(cname, shape, o));
    }
    // The patched file stores it as the base did: F32 or BF16.
    const std::string dt = base.at(cname).dtype;
    patched[cname] = dt == "F32" ? f32_(cname, shape, v)
                                 : bf16_(cname, shape, v);
  };
  for (int L = 0; L < LAYERS; ++L) {
    const std::string d = "transformer_blocks." + std::to_string(L) + ".";
    const std::string c = "blocks." + std::to_string(L) + ".";
    over(d + "adaln_proj.linear.weight", c + "adaln_proj.linear.weight",
         {D, 8}, 0.1f, false);
  }
  // Block 1 fine-tuned whole, its AdaLN bias too (pi-H3's last four).
  over("transformer_blocks.1.adaln_proj.linear.bias",
       "blocks.1.adaln_proj.linear.bias", {D}, 0.05f, false);
  over("transformer_blocks.1.attn.to_out.0.weight", "blocks.1.attn.out_proj"
       ".weight", {H, A}, 0.04f, false);
  over("transformer_blocks.1.ff.net.0.proj.weight", "blocks.1.mlp.fc1.weight",
       {2 * F, H}, 0.04f, true);
  over("transformer_blocks.1.ff.net.2.weight", "blocks.1.mlp.fc2.weight",
       {H, F}, 0.04f, false);
  over("norm_out.linear.weight", "final_layer.adaln_proj.linear.weight",
       {FD, 8}, 0.1f, false);
  over("norm_out.linear.bias", "final_layer.adaln_proj.linear.bias", {FD},
       0.05f, false);
  over("proj_out.weight", "final_layer.video_out.weight", {96, H}, 0.05f,
       false);
  over("proj_out.bias", "final_layer.video_out.bias", {96}, 0.01f, false);
  over("audio_proj_out.weight", "final_layer.audio_out.weight", {32, H},
       0.05f, false);
  over("audio_proj_out.bias", "final_layer.audio_out.bias", {32}, 0.01f,
       false);
  // The output norm's weight sits near 1, as a norm's does.
  {
    std::vector<float> v = rnd(H, 0.02f, 1.0f);
    ad.push_back(f16("norm_out.norm.weight", {H}, v));
    ad_own.push_back(f16("final_layer.norm.weight", {H}, v));
    patched["final_layer.norm.weight"] =
        bf16_("final_layer.norm.weight", {H}, v);
  }
  // Block 0's LoRA, both spellings: fc1's B halves swapped for this
  // model's [gate; value].
  auto lora = [&](const std::string& dmod, const std::string& cmod, int n,
                  int k, bool swap) {
    std::vector<float> a = rnd((std::size_t)RANK * k, 0.3f);
    std::vector<float> b = rnd((std::size_t)n * RANK, 0.3f);
    ad.push_back(f16(dmod + ".lora_A.weight", {RANK, k}, a));
    ad.push_back(f16(dmod + ".lora_B.weight", {n, RANK}, b));
    if (swap) {
      std::rotate(b.begin(), b.begin() + (std::ptrdiff_t)(b.size() / 2),
                  b.end());
    }
    ad_lora.push_back(bf16_(cmod + ".lora_A.weight", {RANK, k}, a));
    ad_lora.push_back(bf16_(cmod + ".lora_B.weight", {n, RANK}, b));
    ad_own.push_back(f16(cmod + ".lora_A.weight", {RANK, k}, a));
    ad_own.push_back(f16(cmod + ".lora_B.weight", {n, RANK}, b));
  };
  lora("transformer_blocks.0.attn.to_out.0", "blocks.0.attn.out_proj", H, A,
       false);
  lora("transformer_blocks.0.ff.net.0.proj", "blocks.0.mlp.fc1", 2 * F, H,
       true);
  lora("transformer_blocks.0.ff.net.2", "blocks.0.mlp.fc2", H, F, false);

  const std::map<std::string, std::string> policy = {
      {"policy_config", "{\"image\": {\"mode\": \"grid\", \"type\": \"DX\"}, "
                        "\"audio\": {\"mode\": \"grid\", \"type\": \"DX\"}}"}};
  const fs::path fdit = tmp_("pi-base.safetensors");
  const fs::path fpat = tmp_("pi-patched.safetensors");
  const fs::path dir = tmp_("pi_h3_4step_adapter");
  fs::create_directories(dir);
  const fs::path fad = dir / "diffusion_pytorch_model.safetensors";
  const fs::path flo = tmp_("pi-lora.safetensors");
  ASSERT_TRUE(write_dit(fdit, base));
  ASSERT_TRUE(write_dit(fpat, patched));
  ASSERT_TRUE(write_st_(fad, ad, policy));
  ASSERT_TRUE(write_st_(flo, ad_lora));
  // Refusals: an unplaced whole tensor; a DWD head without its
  // modulation; a step count the release states no grid for.
  // DWD: the same adapter with dwd_norm_out and a (stand-in) pixel head
  // tensor -- zero, so the features are the plain LayerNorm; and random.
  const fs::path fdz = tmp_("pi_h3_4step_dwd_zero.safetensors");
  const fs::path fdr = tmp_("pi_h3_4step_dwd_rand.safetensors");
  std::vector<float> dwd_w, dwd_b;
  {
    std::vector<float> hv = rnd(16, 0.01f);
    for (int k = 0; k < 2; ++k) {
      std::vector<T> ts = ad;
      std::vector<float> w = k == 0 ? std::vector<float>((std::size_t)FD * 8)
                                    : rnd((std::size_t)FD * 8, 0.2f);
      std::vector<float> b = k == 0 ? std::vector<float>((std::size_t)FD)
                                    : rnd((std::size_t)FD, 0.1f);
      ts.push_back(f16("dwd_norm_out.linear.weight", {FD, 8}, w));
      ts.push_back(f16("dwd_norm_out.linear.bias", {FD}, b));
      std::vector<float> h = hv;
      ts.push_back(f16("dwd_pixel_refiner.norm_out.weight", {16}, h));
      ASSERT_TRUE(write_st_(k == 0 ? fdz : fdr, ts, policy));
      if (k == 1) { dwd_w = w; dwd_b = b; }
    }
  }
  const fs::path fodd = tmp_("pi_h3_4step_odd.safetensors");
  const fs::path fdwd = tmp_("pi_h3_4step_dwd.safetensors");
  const fs::path f3 = tmp_("pi_h3_3step.safetensors");
  const fs::path fcy = tmp_("pi_h3_4step_mixed.safetensors");
  const fs::path fcy2 = tmp_("pi_h3_4step_mixed_whole.safetensors");
  const fs::path fcy3 = tmp_("pi_h3_4step_mixed_sets_only.safetensors");
  {
    std::vector<T> ts = ad;
    std::vector<float> v = rnd((std::size_t)A * H, 0.01f);
    ts.push_back(f16("transformer_blocks.0.attn.to_q.weight", {A, H}, v));
    ASSERT_TRUE(write_st_(fodd, ts, policy));
    ts = ad;
    v = rnd(16, 0.01f);
    ts.push_back(f16("dwd_pixel_refiner.norm_out.weight", {16}, v));
    ASSERT_TRUE(write_st_(fdwd, ts, policy));
    ASSERT_TRUE(write_st_(f3, ad, policy));
    // The two spellings MIXED: diffusers' overwrites with this model's
    // factors (one half would bind, the other be dropped), and whole
    // tensors in both -- each refused.
    std::vector<T> cy = ad;
    cy.insert(cy.end(), ad_lora.begin(), ad_lora.end());
    ASSERT_TRUE(write_st_(fcy, cy, policy));
    cy = ad;
    v = rnd((std::size_t)D * 8, 0.1f);
    cy.push_back(f16("blocks.0.adaln_proj.linear.weight", {D, 8}, v));
    ASSERT_TRUE(write_st_(fcy2, cy, policy));
    // And with no factors at all: an adapter of whole tensors alone binds
    // before any factor is read, so only the spelling of its whole
    // tensors can refuse it.
    std::vector<T> sets_only;
    for (const T& t : cy) {
      if (t.name.find(".lora_") == std::string::npos &&
          t.name.find(".alpha") == std::string::npos) {
        sets_only.push_back(t);
      }
    }
    ASSERT_TRUE(write_st_(fcy3, sets_only, policy));
  }
  // The same adapter in this model's own names (DWD UltraFrame's
  // spelling), and that one with block 1's fc2 as ComfyUI's int8 a row
  // (codes, a row's scale, its comfy_quant record) beside its twin, the
  // int8 decoded to bf16 by the host -- what the bind must widen it to.
  const fs::path fown = tmp_("pi_h3_4step_own.safetensors");
  const fs::path fi8 = tmp_("pi_h3_4step_own_i8.safetensors");
  const fs::path fi8t = tmp_("pi_h3_4step_own_i8_twin.safetensors");
  ASSERT_TRUE(write_st_(fown, ad_own, policy));
  {
    std::vector<T> ts;
    std::vector<double> w;
    for (const T& t : ad_own) {
      if (t.name != "blocks.1.mlp.fc2.weight") {
        ts.push_back(t);
        continue;
      }
      for (std::size_t i = 0; i < t.bytes.size() / 2; ++i) {
        _Float16 h;
        std::memcpy(&h, &t.bytes[i * 2], 2);
        w.push_back((double)h);
      }
    }
    ASSERT_TRUE(w.size() == (std::size_t)H * F);
    T codes{"blocks.1.mlp.fc2.weight", "I8", {H, F},
            std::vector<std::uint8_t>((std::size_t)H * F)};
    T scale{"blocks.1.mlp.fc2.weight_scale", "F32", {H, 1},
            std::vector<std::uint8_t>((std::size_t)H * 4)};
    for (int r = 0; r < H; ++r) {
      double m = 0.0;
      for (int c = 0; c < F; ++c) {
        m = std::max(m, std::abs(w[(std::size_t)r * F + c]));
      }
      const float sc = (float)(m / 127.0);
      std::memcpy(&scale.bytes[(std::size_t)r * 4], &sc, 4);
      for (int c = 0; c < F; ++c) {
        const double q = std::round(w[(std::size_t)r * F + c] / sc);
        const auto k = (std::int8_t)std::clamp(q, -127.0, 127.0);
        std::memcpy(&codes.bytes[(std::size_t)r * F + c], &k, 1);
      }
    }
    const std::string rec = "{\"format\": \"int8_tensorwise\"}";
    T qrec{"blocks.1.mlp.fc2.comfy_quant", "U8",
           {(std::int64_t)rec.size()},
           std::vector<std::uint8_t>(rec.begin(), rec.end())};
    std::vector<T> qi = ts;
    qi.push_back(codes);
    qi.push_back(scale);
    qi.push_back(qrec);
    ASSERT_TRUE(write_st_(fi8, qi, policy));
    auto wq = MetalLlamaWeights::open(fi8.string());
    ASSERT_TRUE(wq.has_value());
    if (!wq) { return; }
    T twin{"blocks.1.mlp.fc2.weight", "BF16", {H, F},
           std::vector<std::uint8_t>((std::size_t)H * F * 2)};
    std::string derr;
    ASSERT_TRUE(fp8::decode_tensor_bf16(
        *wq, "blocks.1.mlp.fc2.weight",
        reinterpret_cast<std::uint16_t*>(twin.bytes.data()),
        (std::size_t)H * F, &derr));
    ts.push_back(twin);
    ASSERT_TRUE(write_st_(fi8t, ts, policy));
  }

  H3::Config pc;
  std::string err;
  ASSERT_TRUE(H3::config_from_json(fdit.string(), pc, &err));
  ASSERT_TRUE(pc.pruned());
  const int latf = 2, lath = 8, latw = 8, naud = 8, ntext = 8;
  h3::PackedLayout lay;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  ASSERT_TRUE(h3::build_packed_sequence(tags, latf, lath, latw, naud,
                                        pc.patch_h, pc.patch_w,
                                        h3::kAudioChannels,
                                        {h3::Anchor::kFirst}, &lay));
  auto input = [&](std::size_t n, float k) {
    metal_compute::SharedBuffer b = mc->make_shared_buffer(n * 2);
    auto* p = static_cast<std::uint16_t*>(b.contents());
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = rne_(std::sin((float)i * k) * 0.5f);
    }
    return b;
  };
  const metal_compute::SharedBuffer vb = input(
      lay.video_indices.size() * (std::size_t)pc.video_patch_elems(), 0.017f);
  const metal_compute::SharedBuffer abuf = input(
      (std::size_t)lay.num_audio_rows * (std::size_t)pc.audio_channels,
      0.031f);
  const metal_compute::SharedBuffer tb =
      input((std::size_t)ntext * pc.text_dim, 0.005f);
  std::vector<float> uniq;
  std::vector<int> ridx;
  h3::build_row_timesteps(lay, 0.6f, 0.45f, 0.999f, &uniq, &ridx);
  struct Out {
    std::vector<std::uint16_t> v, a, f;
    std::vector<float> pts;
    bool loaded = false;
    int modules = 0;
    bool contract = false;
    std::vector<double> sigmas;
    std::size_t lora_bytes = 0;
    std::size_t lora_cached = 0;
  };
  auto run = [&](const fs::path& file, const std::vector<H3::LoraSpec>& lo,
                 bool stream, float live = -1.0f, bool dwd = false) -> Out {
    Out o;
    std::unique_ptr<H3> m;
    try {
      m = H3::load(file.string(), mc, pc, stream, lo);
    } catch (const std::exception& e) {
      std::printf("[minimax_h3_pruned] refused: %s\n", e.what());
    }
    if (m == nullptr) { return o; }
    o.loaded = true;
    o.modules = lo.empty() ? 0 : m->lora_modules(0);
    o.lora_bytes = m->lora_bytes();
    o.lora_cached = m->lora_cached_bytes();
    if (live >= 0.0f) { m->set_lora_scale(0, live); }
    if (const auto* sc = m->sampling_contract()) {
      o.contract = true;
      o.sigmas = sc->sigmas;
    }
    m->set_gemm_route(H3::GemmRoute::kSteelBm32);
    H3::Step st;
    st.video = &vb;
    st.audio = &abuf;
    st.text = &tb;
    st.layout = &lay;
    st.timesteps = &uniq;
    st.row_timestep_index = &ridx;
    st.dwd_features = dwd;
    if (dwd) { (void)m->time_embedding(uniq, nullptr, &o.pts); }
    std::string ferr;
    H3::Velocity out = m->forward(st, &ferr);
    if (out.empty()) {
      std::printf("[minimax_h3_pruned] forward: %s\n", ferr.c_str());
      return o;
    }
    const auto* p = static_cast<const std::uint16_t*>(out.video.contents());
    o.v.assign(p, p + out.video.byte_size() / 2);
    const auto* q = static_cast<const std::uint16_t*>(out.audio.contents());
    o.a.assign(q, q + out.audio.byte_size() / 2);
    if (dwd && !out.features.empty()) {
      const auto* f =
          static_cast<const std::uint16_t*>(out.features.contents());
      o.f.assign(f, f + out.features.byte_size() / 2);
    }
    return o;
  };
  const Out b0 = run(fdit, {}, false);
  const Out x1 = run(fdit, {{fad.string(), 1.0f}}, false);
  const Out x1s = run(fdit, {{fad.string(), 1.0f}}, true);
  const Out q1 = run(fpat, {{flo.string(), 1.0f}}, false);
  const Out xh = run(fdit, {{fad.string(), 0.5f}}, false);
  const Out qh = run(fpat, {{flo.string(), 0.5f}}, false);
  const Out x0 = run(fdit, {{fad.string(), 1.0f}}, false, 0.0f);
  const Out odd = run(fdit, {{fodd.string(), 1.0f}}, false);
  const Out dwd = run(fdit, {{fdwd.string(), 1.0f}}, false);
  const Out s3 = run(fdit, {{f3.string(), 1.0f}}, false);
  const Out cyo = run(fdit, {{fcy.string(), 1.0f}}, false);
  const Out cyo2 = run(fdit, {{fcy2.string(), 1.0f}}, false);
  const Out cyo3 = run(fdit, {{fcy3.string(), 1.0f}}, false);
  const Out own = run(fdit, {{fown.string(), 1.0f}}, false);
  const Out owns = run(fdit, {{fown.string(), 1.0f}}, true);
  const Out oi8 = run(fdit, {{fi8.string(), 1.0f}}, false);
  const Out oi8t = run(fdit, {{fi8t.string(), 1.0f}}, false);
  ASSERT_TRUE(b0.loaded && x1.loaded && q1.loaded && !b0.v.empty());
  const double moved = rel_(x1.v, b0.v);
  const double vs = rel_(x1.v, q1.v), vsa = rel_(x1.a, q1.a);
  const double half = rel_(xh.v, qh.v);
  std::printf("[minimax_h3_pruned] pi-H3's overwrites + LoRA: %d modules, "
              "against the patched file %.3g (audio %.3g; at strength 0.5 "
              "%.3g), the adapter moves the base %.3g; streamed %s; at 0 %s "
              "the base\n", x1.modules, vs, vsa, half, moved,
              x1s.v == x1.v ? "IDENTICAL" : "DIFFERENT",
              x0.v == b0.v ? "IDENTICAL to" : "DIFFERENT from");
  // The patched file holds the overwrites' exact values; the adapter adds
  // the AdaLN's as its difference from the trunk's in f32, one rounding
  // apart at most -- so agreement to well inside the adapter's effect.
  EXPECT_TRUE(moved > 0.1);
  EXPECT_TRUE(vs < 2e-3 && vsa < 2e-3 && half < 2e-3);
  EXPECT_TRUE(x1s.v == x1.v);
  EXPECT_TRUE(x0.v == b0.v);
  // SPLIT: the same adapter on two ranks -- a head each, half the
  // feed-forward rows each -- its overwrites of block 1's projections cut
  // as the weights are, its AdaLN, norm and heads whole on both. The two
  // ranks' velocities are the same; against the unsplit model the split
  // differs by the bf16 rounding of two partial sums in place of one.
  struct Split {
    std::vector<std::uint16_t> v[2];
    std::uint64_t exchanges = 0;
    bool ok = false;
    std::size_t lora_bytes[2] = {0, 0};
    std::size_t lora_cached[2] = {0, 0};
    TpShare tp[2];
  };
  auto split_run = [&](const std::vector<H3::LoraSpec>& lo,
                       const fs::path& dit) {
    Split sp;
    auto link = std::make_shared<PairLink>();
    std::shared_ptr<PairChannel> ch[2];
    std::unique_ptr<H3> m[2];
    bool loaded = true;
    for (int r = 0; r < 2 && loaded; ++r) {
      H3::Config c = pc;
      c.tp = TpShare{};
      c.tp.rank = r;
      c.tp.ranks = 2;
      c.tp.n_heads = pc.n_heads;
      c.tp.n_ffn = pc.ffn;
      c.tp.head0 = r == 0 ? 0 : 1;
      c.tp.head1 = r == 0 ? 1 : pc.n_heads;
      c.tp.ffn0 = r == 0 ? 0 : F / 2;
      c.tp.ffn1 = r == 0 ? F / 2 : F;
      try {
        m[r] = H3::load(dit.string(), mc, c, false, lo);
      } catch (const std::exception& e) {
        std::printf("[minimax_h3_pruned] split refused: %s\n", e.what());
      }
      loaded = m[r] != nullptr;
      if (!loaded) { break; }
      sp.lora_bytes[r] = m[r]->lora_bytes();
      sp.lora_cached[r] = m[r]->lora_cached_bytes();
      sp.tp[r] = c.tp;
      m[r]->set_gemm_route(H3::GemmRoute::kSteelBm32);
      ch[r] = std::make_shared<PairChannel>(link, r);
      std::string berr;
      loaded = m[r]->begin_tp_generation(ch[r], &berr);
      if (!loaded) { std::printf("  begin: %s\n", berr.c_str()); }
    }
    if (!loaded) { return sp; }
    std::vector<std::uint16_t>* sv = sp.v;
    bool ok[2] = {false, false};
    auto fwd = [&](int r) {
      H3::Step st;
      st.video = &vb;
      st.audio = &abuf;
      st.text = &tb;
      st.layout = &lay;
      st.timesteps = &uniq;
      st.row_timestep_index = &ridx;
      std::string ferr;
      H3::Velocity out = m[r]->forward(st, &ferr);
      if (out.empty()) {
        std::printf("[minimax_h3_pruned] split forward %d: %s\n", r,
                    ferr.c_str());
        return;
      }
      const auto* p = static_cast<const std::uint16_t*>(out.video.contents());
      sv[r].assign(p, p + out.video.byte_size() / 2);
      ok[r] = true;
    };
    std::thread t1([&]() { fwd(1); });
    fwd(0);
    t1.join();
    sp.ok = ok[0] && ok[1];
    sp.exchanges = ch[0]->exchanges.load();
    return sp;
  };
  {
    // The split's own cost, the base alone: the bf16 rounding of two
    // partial sums in place of one. The adapter's split is held to it.
    // ...and the PATCHED file's (the overwrites written into the DiT, its
    // LoRA alone): what splitting this very model costs, nothing cut but
    // the weights -- the adapter's cut overwrites are held to that.
    const Split sb = split_run({}, fdit);
    const Split sa = split_run({{fad.string(), 1.0f}}, fdit);
    const Split sq = split_run({{flo.string(), 1.0f}}, fpat);
    ASSERT_TRUE(sb.ok && sa.ok && sq.ok);
    const double base_split = rel_(sb.v[0], b0.v);
    const double split = rel_(sa.v[0], x1.v);
    const double patched_split = rel_(sq.v[0], q1.v);
    const double split_vs_patched = rel_(sa.v[0], sq.v[0]);
    std::printf("[minimax_h3_pruned] the patched file split %.3g from its "
                "own; the adapter's split %.3g from the patched file's "
                "split\n", patched_split, split_vs_patched);
    std::printf("[minimax_h3_pruned] pi-H3 split over two ranks: %s, "
                "%.3g from the unsplit model -- the base's split %.3g from "
                "its own (the adapter moves the base %.3g), %llu "
                "exchanges\n",
                sa.v[0] == sa.v[1] ? "the ranks IDENTICAL"
                                   : "the ranks DIFFER",
                split, base_split, moved,
                (unsigned long long)sa.exchanges);
    EXPECT_TRUE(sa.v[0] == sa.v[1]);
    EXPECT_TRUE(split < 1.5 * patched_split + 1e-3 && split < moved / 20);
    EXPECT_TRUE(split_vs_patched < 2e-3);
    EXPECT_TRUE(sa.exchanges > 0);
    // A RANK holds its cut of each overwrite alone (bind_sets_ reads them
    // uncached), and lora_footprint books that share -- not the whole
    // tensors beside the cuts.
    for (int r = 0; r < 2; ++r) {
      const auto fr = H3::lora_footprint(fad.string(), LAYERS, &pc,
                                         &sa.tp[r]);
      const std::size_t patch = (std::size_t)D * 9 * 4;
      std::printf("[minimax_h3_pruned] rank %d booked %zu = held %zu + "
                  "patch %zu\n", r, fr.whole, sa.lora_bytes[r], patch);
      EXPECT_TRUE(fr.whole == sa.lora_bytes[r] + patch);
    }
    // ...and its slot's weight set caches none of those overwrites whole:
    // what the unsplit model's set keeps, less block 1's out, fc1 and fc2
    // (lora_bytes() sees the cuts either way, never the set's cache).
    const std::size_t whole_proj =
        ((std::size_t)H * (std::size_t)pc.inner() +
         (std::size_t)2 * F * H + (std::size_t)H * F) *
        2;
    for (int r = 0; r < 2; ++r) {
      std::printf("[minimax_h3_pruned] rank %d's set caches %zu, the "
                  "unsplit model's %zu, the projection overwrites %zu\n",
                  r, sa.lora_cached[r], x1.lora_cached, whole_proj);
      EXPECT_TRUE(sa.lora_cached[r] + whole_proj == x1.lora_cached);
    }
  }
  // Overwrites: 2 AdaLN weights + 1 bias, 3 projections, final AdaLN
  // weight + bias, norm, 4 head tensors = 13; LoRA 3.
  EXPECT_TRUE(x1.modules == 13 + 3);
  // The release's 4-step grid, and its schedules as the reference runs
  // them (torch float32): video at shift 12, audio at 3.
  const std::vector<float> g = H3::pi_flow_raw_grid(4);
  ASSERT_TRUE(x1.contract && g.size() == 5 && x1.sigmas.size() == 5);
  std::printf("[minimax_h3_pruned] pi-Flow 4-step raw grid %.6f %.6f %.6f "
              "%.6f %.6f\n", g[0], g[1], g[2], g[3], g[4]);
  MiniMaxH3Scheduler sv(12.0), sa(3.0);
  ASSERT_TRUE(sv.set_sigmas(g) && sa.set_sigmas(g));
  const float kV[] = {0.99654f, 0.96445f, 0.8993f, 0.69565f, 0.0f};
  const float kA[] = {0.9863f, 0.87151f, 0.69065f, 0.36364f, 0.0f};
  bool grid_ok = sv.sigmas().size() == 5 && sa.sigmas().size() == 5;
  for (int i = 0; grid_ok && i < 5; ++i) {
    grid_ok = std::fabs(sv.sigmas()[(std::size_t)i] - kV[i]) < 6e-6 &&
              std::fabs(sa.sigmas()[(std::size_t)i] - kA[i]) < 6e-6 &&
              (double)g[(std::size_t)i] == x1.sigmas[(std::size_t)i];
  }
  EXPECT_TRUE(grid_ok);
  const std::vector<float> g2 = H3::pi_flow_raw_grid(2);
  EXPECT_TRUE(g2.size() == 3 && H3::pi_flow_raw_grid(3).empty());
  // pi-H3 1.5's grids (max_raw_t 1.0, final_step_size_scale 0.5 at both
  // counts), told from 1.0's by the path alone, and their schedules as
  // the reference runs them.
  // The step count and the release read from one name: the release a
  // version token right before the count, nothing else.
  auto name_of = [](const char* path) {
    const H3::PiFlowName n = H3::pi_flow_name_of(path);
    return std::to_string(n.steps) + "/" + n.release +
           (n.why.empty() ? "" : "!");
  };
  const std::pair<const char*, const char*> kNames[] = {
      {"/m/Lakonik/pi-H3/pi_h3_1_5_4step_dwd_adapter/"
       "diffusion_pytorch_model.safetensors", "4/1.5"},
      {"/m/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", "2/1.5"},
      {"/m/pi-h3-v1.5-4step.safetensors", "4/1.5"},
      {"/m/pi_h3_1_0_2step_adapter/x.safetensors", "2/1.0"},
      {"/v1.5/Lakonik/pi-H3/pi_h3_4step_adapter/"
       "diffusion_pytorch_model.safetensors", "4/1.0"},
      // The count's component, not the file's (`pi_flow_step` names none).
      {"/m/pi_h3_1_5_4step_dwd_adapter/pi_flow_step.safetensors", "4/1.5"},
      // 1.5 after the count, or not a token of its own: 1.0.
      {"/m/pi_h3_4step_dwd_x1.5.safetensors", "4/1.0"},
      {"/m/pi_h3_4step_lr1-5e-5.safetensors", "4/1.0"},
      {"/m/pi_h3_4step_2026-1-5.safetensors", "4/1.0"},
      {"/m/pi_h3_4step_strength1.5.safetensors", "4/1.0"},
      {"/m/pi_h3_x1_5_4step.safetensors", "4/1.0"},
      // A release with no grid here: refused, not run on another's.
      {"/m/pi_h3_11_5_4step.safetensors", "4/1.0!"},
      {"/m/pi_h3_1_6_4step.safetensors", "4/1.0!"},
      {"/m/pi_h3_2_0_4step_dwd_adapter/x.safetensors", "4/1.0!"},
      {"/m/adapter.safetensors", "0/1.0"},
  };
  bool names_ok = true;
  for (const auto& [path, want] : kNames) {
    const std::string got = name_of(path);
    if (got != want) {
      std::printf("[minimax_h3_pruned] '%s' read %s, want %s\n", path,
                  got.c_str(), want);
      names_ok = false;
    }
  }
  EXPECT_TRUE(names_ok);
  // The contract passes the release through: the same adapter in a 1.5
  // folder runs 1.5's grid; in one naming an unknown release, refused.
  {
    const fs::path d15 = tmp_("pi_h3_1_5_4step_adapter");
    fs::create_directories(d15);
    const fs::path f15 = d15 / "diffusion_pytorch_model.safetensors";
    ASSERT_TRUE(write_st_(f15, ad, policy));
    H3::SamplingContract c15, c10;
    std::string e15;
    ASSERT_TRUE(H3::pi_flow_contract_of(f15.string(), &c15, &e15));
    ASSERT_TRUE(H3::pi_flow_contract_of(fad.string(), &c10, &e15));
    const std::vector<float> want15 = H3::pi_flow_raw_grid(4, "1.5");
    bool same = c15.sigmas.size() == want15.size();
    for (std::size_t i = 0; same && i < want15.size(); ++i) {
      same = c15.sigmas[i] == (double)want15[i];
    }
    EXPECT_TRUE(same && c15.release == "pi-H3 1.5 4-step" &&
                c10.release == "pi-H3 1.0 4-step");
    const fs::path d16 = tmp_("pi_h3_1_6_4step_adapter");
    fs::create_directories(d16);
    const fs::path f16f = d16 / "diffusion_pytorch_model.safetensors";
    ASSERT_TRUE(write_st_(f16f, ad, policy));
    EXPECT_TRUE(!H3::pi_flow_contract_of(f16f.string(), nullptr, &e15) &&
                e15.find("release 1.6") != std::string::npos);
    // A RELEASED file by its weights: 1.5 4-step's audio_proj_out.bias
    // (its 64 bytes, as published), under a name that says nothing, or
    // says otherwise -- 1.5 4-step either way.
    const char* kBias15x4 =
        "62962d275a215421511d7ea63619d3a281a2c81f47250a1f7e1800a27b24bb22"
        "9a21eb9955a1139eea1f7fa00c9528a219a5dd1d451f069c1b98bf20a921029e";
    std::vector<T> known = ad;
    for (T& t : known) {
      if (t.name != "audio_proj_out.bias") { continue; }
      t.bytes.clear();
      for (int i = 0; i < 64; ++i) {
        t.bytes.push_back((std::uint8_t)std::strtoul(
            std::string(kBias15x4 + 2 * i, 2).c_str(), nullptr, 16));
      }
    }
    const fs::path fr = tmp_("renamed.safetensors");
    const fs::path fw = tmp_("pi_h3_2step_adapter.safetensors");
    ASSERT_TRUE(write_st_(fr, known, policy));
    ASSERT_TRUE(write_st_(fw, known, policy));
    int ks = 0;
    std::string kr;
    EXPECT_TRUE(H3::pi_flow_known_file(fr.string(), &ks, &kr) && ks == 4 &&
                kr == "1.5");
    EXPECT_TRUE(!H3::pi_flow_known_file(fad.string(), &ks, &kr));
    H3::SamplingContract cr, cw;
    ASSERT_TRUE(H3::pi_flow_contract_of(fr.string(), &cr, &e15));
    ASSERT_TRUE(H3::pi_flow_contract_of(fw.string(), &cw, &e15));
    EXPECT_TRUE(cr.release == "pi-H3 1.5 4-step" &&
                cw.release == "pi-H3 1.5 4-step" &&
                cw.sigmas.size() == want15.size());
  }
  {
    const std::vector<float> h4 = H3::pi_flow_raw_grid(4, "1.5");
    const std::vector<float> h2 = H3::pi_flow_raw_grid(2, "1.5");
    const float kR4[] = {1.0f, 0.71428573f, 0.42857143f, 0.14285715f, 0.0f};
    const float kV4[] = {1.0f, 0.96774f, 0.9f, 0.66667f, 0.0f};
    const float kA4[] = {1.0f, 0.88235f, 0.69231f, 0.33333f, 0.0f};
    const float kR2[] = {1.0f, 0.33333334f, 0.0f};
    const float kV2[] = {1.0f, 0.85714f, 0.0f};
    const float kA2[] = {1.0f, 0.6f, 0.0f};
    MiniMaxH3Scheduler v4(12.0), a4(3.0), v2(12.0), a2(3.0);
    bool ok15 = h4.size() == 5 && h2.size() == 3 && v4.set_sigmas(h4) &&
                a4.set_sigmas(h4) && v2.set_sigmas(h2) && a2.set_sigmas(h2);
    for (int i = 0; ok15 && i < 5; ++i) {
      const auto u = (std::size_t)i;
      ok15 = h4[u] == kR4[i] && std::fabs(v4.sigmas()[u] - kV4[i]) < 6e-6 &&
             std::fabs(a4.sigmas()[u] - kA4[i]) < 6e-6;
    }
    for (int i = 0; ok15 && i < 3; ++i) {
      const auto u = (std::size_t)i;
      ok15 = h2[u] == kR2[i] && std::fabs(v2.sigmas()[u] - kV2[i]) < 6e-6 &&
             std::fabs(a2.sigmas()[u] - kA2[i]) < 6e-6;
    }
    std::printf("[minimax_h3_pruned] pi-H3 1.5 raw grids 4: %.6f %.6f "
                "%.6f %.6f, 2: %.6f %.6f\n", h4.size() == 5 ? h4[0] : -1,
                h4.size() == 5 ? h4[1] : -1, h4.size() == 5 ? h4[2] : -1,
                h4.size() == 5 ? h4[3] : -1, h2.size() == 3 ? h2[0] : -1,
                h2.size() == 3 ? h2[1] : -1);
    EXPECT_TRUE(ok15);
  }
  std::printf("[minimax_h3_pruned] refused: an unplaced tensor %s, a DWD "
              "head with no modulation %s, a 3-step grid %s, diffusers' "
              "overwrites with this model's factors %s, whole tensors in "
              "both spellings %s (with no factors %s)\n",
              odd.loaded ? "LOADED" : "refused",
              dwd.loaded ? "LOADED" : "refused",
              s3.loaded ? "LOADED" : "refused",
              cyo.loaded ? "LOADED" : "refused",
              cyo2.loaded ? "LOADED" : "refused",
              cyo3.loaded ? "LOADED" : "refused");
  EXPECT_TRUE(!odd.loaded && !dwd.loaded && !s3.loaded && !cyo.loaded &&
              !cyo2.loaded && !cyo3.loaded);
  // This model's own spelling (DWD UltraFrame's) is the diffusers one's
  // forward to the bit, resident and streamed, its contract the same; an
  // int8 overwrite is its host-decoded twin's to the bit, and it moves
  // the forward (the int8 rounding is not nothing).
  const bool own_same = own.loaded && owns.loaded && own.v == x1.v &&
                        own.a == x1.a && owns.v == x1.v &&
                        own.modules == x1.modules &&
                        own.sigmas == x1.sigmas && own.contract;
  const bool i8_same = oi8.loaded && oi8t.loaded && oi8.v == oi8t.v &&
                       oi8.a == oi8t.a;
  const double i8_moved =
      oi8.loaded && own.loaded ? rel_(oi8.v, own.v) : -1.0;
  std::printf("[minimax_h3_pruned] own spelling %s the diffusers one (%d "
              "modules, streamed %s); an int8 fc2 %s its decoded twin, "
              "%.3e from the F16 one\n",
              own_same ? "IS" : "is NOT", own.modules,
              owns.v == x1.v ? "the same" : "DIFFERENT",
              i8_same ? "IS" : "is NOT", i8_moved);
  EXPECT_TRUE(own_same);
  EXPECT_TRUE(i8_same);
  EXPECT_TRUE(i8_moved > 0.0);
  // Booked as held: the overwrites, the AdaLN differences and the LoRA,
  // and the patch scratch once beside them.
  const auto fp = H3::lora_footprint(fad.string(), LAYERS, &pc);
  const std::size_t patch = (std::size_t)D * 9 * 4;
  std::printf("[minimax_h3_pruned] booked %zu = held %zu + patch %zu\n",
              fp.whole, x1.lora_bytes, patch);
  EXPECT_TRUE(fp.whole == x1.lora_bytes + patch);

  // DWD's features: the video rows' last hidden states, LayerNormed
  // without an affine, then (1 + scale) x + shift with [scale | shift] =
  // W silu(bf16(c)) + b at each row's timestep. Zero W and b give the
  // plain norm; the random arm is held to it through the host's formula.
  const Out dz = run(fdit, {{fdz.string(), 1.0f}}, false, -1.0f, true);
  const Out dr = run(fdit, {{fdr.string(), 1.0f}}, false, -1.0f, true);
  const Out dno = run(fdit, {{fad.string(), 1.0f}}, false, -1.0f, true);
  const std::size_t nv = lay.video_indices.size();
  ASSERT_TRUE(dz.loaded && dr.loaded && dz.f.size() == nv * H &&
              dr.f.size() == nv * H && dr.v == dz.v);
  if (dz.f.size() == nv * H && dr.f.size() == nv * H &&
      dr.pts.size() == uniq.size() * 8) {
    double mean_err = 0.0, var_err = 0.0;
    for (std::size_t r = 0; r < nv; ++r) {
      double m1 = 0.0, m2 = 0.0;
      for (int c = 0; c < H; ++c) {
        const double x = bf16f_(dz.f[r * H + (std::size_t)c]);
        m1 += x;
        m2 += x * x;
      }
      m1 /= H;
      mean_err = std::max(mean_err, std::fabs(m1));
      var_err = std::max(var_err, std::fabs(m2 / H - m1 * m1 - 1.0));
    }
    double d = 0.0, n = 0.0;
    for (std::size_t r = 0; r < nv; ++r) {
      const int ti = ridx[(std::size_t)lay.video_indices[r]];
      float sv[8];
      for (int k = 0; k < 8; ++k) {
        const float p = bf16f_(rne_(dr.pts[(std::size_t)ti * 8 + k]));
        sv[k] = bf16f_(rne_(p / (1.0f + std::exp(-p))));
      }
      for (int c = 0; c < H; ++c) {
        double sc = dwd_b[(std::size_t)c], sh = dwd_b[(std::size_t)(H + c)];
        for (int k = 0; k < 8; ++k) {
          sc += (double)dwd_w[(std::size_t)c * 8 + k] * sv[k];
          sh += (double)dwd_w[(std::size_t)(H + c) * 8 + k] * sv[k];
        }
        const double want =
            (1.0 + sc) * bf16f_(dz.f[r * H + (std::size_t)c]) + sh;
        const double got = bf16f_(dr.f[r * H + (std::size_t)c]);
        d += (got - want) * (got - want);
        n += want * want;
      }
    }
    const double rel = std::sqrt(d / std::max(n, 1e-30));
    std::printf("[minimax_h3_pruned] DWD features: the plain norm's rows "
                "mean <= %.2g, var - 1 <= %.2g; modulated %.3g from the "
                "host's formula; the velocity the adapter's own; a "
                "non-DWD adapter asked for them %s\n", mean_err, var_err,
                rel, dno.loaded && dno.v.empty() ? "REFUSED" : "ran");
    EXPECT_TRUE(mean_err < 2e-2 && var_err < 3e-2 && rel < 6e-3);
  }
  EXPECT_TRUE(dno.loaded && dno.v.empty());
  for (const fs::path& f :
       {fdit, fpat, fad, flo, fodd, fdwd, f3, fdz, fdr, fcy, fcy2, fcy3,
        fown, fi8, fi8t}) {
    fs::remove(f);
  }
  fs::remove(dir);
}

// pi-H3 SPLIT ON THE REAL FILES: Comfy-Org's PRUNED FL2VA DiT in int8
// ConvRot -- its codes cut by rows, and on the rotation's 256-column group
// edges, with their row scales -- under Lakonik's 4-step DWD adapter, its
// block overwrites cut as the weights are, on the int8 Per Token tier the
// codes run as stored. Two ranks (28 heads and 7,168 feed-forward rows
// each) over an in-process link against the unsplit model, with the
// adapter and without: the ranks' velocities the same.
//
// Both sides run the codes NATIVELY, as most of a clip's rows do: a
// rank's bands are at least kTpMinBand, past the int8 GEMM's row floor;
// this small clip's 72 rows are not, so the floor is lowered to take
// them. Below it a projection runs dense from the codes widened per GEMM
// -- exact on a rank too. A real clip does take
// it: a rank's last band need only clear half a band (9,654 rows: 7 x
// 1,280 + 694), so every main block's last band widens there while the
// unsplit model runs those rows natively.
//
// The split is held to the error the int8 file carries anyway: with the
// bf16 pruned DiT given, the split's distance from it within 1.5 times
// the unsplit int8 model's (measured on the M5 Max: 0.152 against 0.169
// plain, 0.247 against 0.319 under the adapter); else within twice what
// the tier itself does to the model against its widened forward (1.56
// times plain, measured). A small clip: 2 x 8 x 8 latents, 8 audio rows,
// 8 text rows; preloaded (VPIPE_PI_H3_STREAM: streamed, as generate-video
// runs them -- on a 64 GB Mac stream the bf16 DiT: it is 40 GB).
// Env: VPIPE_PI_H3_PRUNED_DIT (minimax_h3_fl2va_pruned_int8_convrot.
// safetensors), VPIPE_PI_H3_ADAPTER (pi_h3_4step_dwd_adapter/diffusion_
// pytorch_model.safetensors), VPIPE_PI_H3_BF16_DIT (optional: the bf16
// pruned DiT).
TEST(minimax_h3_pruned, pi_h3_splits_over_the_int8_convrot_dit)
{
  const char* dit = std::getenv("VPIPE_PI_H3_PRUNED_DIT");
  const char* adp = std::getenv("VPIPE_PI_H3_ADAPTER");
  if (dit == nullptr || adp == nullptr) {
    std::printf("  SKIP: VPIPE_PI_H3_PRUNED_DIT / VPIPE_PI_H3_ADAPTER "
                "unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  Env noqmm("VPIPE_H3_NO_QMM_AUTOTUNE", "1");
  Env notile("VPIPE_H3_NO_ATTN_TILE_AUTOTUNE", "1");
  Env minm("VPIPE_I8_GEMM_MIN_M", "1");   // a clip's native path
  const bool stream = std::getenv("VPIPE_PI_H3_STREAM") != nullptr;
  H3::Config pc;
  std::string err;
  ASSERT_TRUE(H3::config_from_json(dit, pc, &err));
  ASSERT_TRUE(pc.pruned());
  pc.i8_gemm = true;
  pc.i8_tier = 2;   // token: ConvRot's codes as stored
  pc.autotune = false;
  const int latf = 2, lath = 8, latw = 8, naud = 8, ntext = 8;
  h3::PackedLayout lay;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  ASSERT_TRUE(h3::build_packed_sequence(tags, latf, lath, latw, naud,
                                        pc.patch_h, pc.patch_w,
                                        h3::kAudioChannels,
                                        {h3::Anchor::kFirst}, &lay));
  auto input = [&](std::size_t n, float k) {
    metal_compute::SharedBuffer b = mc->make_shared_buffer(n * 2);
    auto* p = static_cast<std::uint16_t*>(b.contents());
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = rne_(std::sin((float)i * k) * 0.5f);
    }
    return b;
  };
  const metal_compute::SharedBuffer vb = input(
      lay.video_indices.size() * (std::size_t)pc.video_patch_elems(), 0.017f);
  const metal_compute::SharedBuffer abuf = input(
      (std::size_t)lay.num_audio_rows * (std::size_t)pc.audio_channels,
      0.031f);
  const metal_compute::SharedBuffer tb =
      input((std::size_t)ntext * pc.text_dim, 0.005f);
  std::vector<float> uniq;
  std::vector<int> ridx;
  h3::build_row_timesteps(lay, 0.6f, 0.45f, 0.999f, &uniq, &ridx);
  auto step = [&]() {
    H3::Step st;
    st.video = &vb;
    st.audio = &abuf;
    st.text = &tb;
    st.layout = &lay;
    st.timesteps = &uniq;
    st.row_timestep_index = &ridx;
    return st;
  };
  auto read = [](const H3::Velocity& v) {
    const auto* p = static_cast<const std::uint16_t*>(v.video.contents());
    return std::vector<std::uint16_t>(p, p + v.video.byte_size() / 2);
  };
  std::uint64_t whole_native = 0;
  auto whole = [&](const std::vector<H3::LoraSpec>& lo, bool i8 = true,
                   H3::GemmRoute route = H3::GemmRoute::kSteelBm32) {
    H3::Config cw = pc;
    if (!i8) {
      cw.i8_gemm = false;   // ConvRot widened per GEMM: no int8 tier
      cw.i8_tier = 0;
    }
    std::unique_ptr<H3> m = H3::load(dit, mc, cw, stream, lo);
    if (m == nullptr) { return std::vector<std::uint16_t>{}; }
    m->set_gemm_route(route);
    std::string ferr;
    H3::Velocity v = m->forward(step(), &ferr);
    if (i8) { whole_native += m->convrot_native_gemms(); }
    if (v.empty()) { std::printf("  whole: %s\n", ferr.c_str()); }
    return v.empty() ? std::vector<std::uint16_t>{} : read(v);
  };
  const int h = pc.n_heads / 2, f = pc.ffn / 2;
  struct Ranks {
    std::vector<std::uint16_t> v[2];
    std::uint64_t exchanges = 0;
    std::uint64_t native = 0;
  };
  auto split = [&](const std::vector<H3::LoraSpec>& lo,
                   const char* path = nullptr,
                   const H3::Config* base = nullptr) {
    if (path == nullptr) { path = dit; }
    if (base == nullptr) { base = &pc; }
    Ranks out;
    auto link = std::make_shared<PairLink>();
    std::shared_ptr<PairChannel> ch[2];
    std::unique_ptr<H3> m[2];
    for (int r = 0; r < 2; ++r) {
      H3::Config c = *base;
      c.tp = TpShare{};
      c.tp.rank = r;
      c.tp.ranks = 2;
      c.tp.n_heads = pc.n_heads;
      c.tp.n_ffn = pc.ffn;
      c.tp.head0 = r == 0 ? 0 : h;
      c.tp.head1 = r == 0 ? h : pc.n_heads;
      c.tp.ffn0 = r == 0 ? 0 : f;
      c.tp.ffn1 = r == 0 ? f : pc.ffn;
      m[r] = H3::load(path, mc, c, stream, lo);
      if (m[r] == nullptr) { return out; }
      m[r]->set_gemm_route(H3::GemmRoute::kSteelBm32);
      ch[r] = std::make_shared<PairChannel>(link, r);
      std::string berr;
      if (!m[r]->begin_tp_generation(ch[r], &berr)) {
        std::printf("  begin: %s\n", berr.c_str());
        return out;
      }
    }
    auto fwd = [&](int r) {
      std::string ferr;
      H3::Velocity v = m[r]->forward(step(), &ferr);
      if (v.empty()) {
        std::printf("  rank %d: %s\n", r, ferr.c_str());
        return;
      }
      out.v[r] = read(v);
    };
    std::thread t1([&]() { fwd(1); });
    fwd(0);
    t1.join();
    out.native = m[0]->convrot_native_gemms();
    out.exchanges = ch[0]->exchanges.load();
    return out;
  };
  auto minus = [](const std::vector<std::uint16_t>& a,
                  const std::vector<std::uint16_t>& b) {
    std::vector<std::uint16_t> d(a.size());
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
      d[i] = rne_(bf16f_(a[i]) - bf16f_(b[i]));
    }
    return d;
  };
  const std::vector<H3::LoraSpec> lo = {{adp, 1.0f}};
  const std::vector<std::uint16_t> wb = whole({}), wa = whole(lo);
  // What the tier itself does to the model: the Per Token forward
  // against the widened one.
  const std::vector<std::uint16_t> wbw = whole({}, false);
  const std::vector<std::uint16_t> waw = whole(lo, false);
  // VPIPE_PI_H3_BF16_DIT: the same pruned DiT in bf16, run whole with no
  // int8 -- the reference both int8 forwards are measured from.
  std::vector<std::uint16_t> fb, fa;
  const char* bf = std::getenv("VPIPE_PI_H3_BF16_DIT");
  H3::Config cb;
  if (bf != nullptr) {
    std::string berr;
    ASSERT_TRUE(H3::config_from_json(bf, cb, &berr));
    cb.i8_gemm = false;
    cb.i8_tier = 0;
    cb.autotune = false;
    auto run = [&](const std::vector<H3::LoraSpec>& l,
                   H3::GemmRoute route = H3::GemmRoute::kSteelBm32) {
      std::unique_ptr<H3> m = H3::load(bf, mc, cb, stream, l);
      if (m == nullptr) { return std::vector<std::uint16_t>{}; }
      m->set_gemm_route(route);
      std::string ferr;
      H3::Velocity v = m->forward(step(), &ferr);
      return v.empty() ? std::vector<std::uint16_t>{} : read(v);
    };
    fb = run({});
    fa = run(lo);
    ASSERT_TRUE(!fb.empty() && !fa.empty());
    // SENSITIVITY: the same unsplit forward with only its GEMMs' order of
    // summation changed (the MMA tile in place of steel's) -- what any
    // reordering of a sum moves each model by, a split's included.
    const auto mma = H3::GemmRoute::kMma128;
    const std::vector<std::uint16_t> fbm = run({}, mma), fam = run(lo, mma);
    const std::vector<std::uint16_t> wbm = whole({}, false, mma);
    const std::vector<std::uint16_t> wam = whole(lo, false, mma);
    ASSERT_TRUE(!fbm.empty() && !fam.empty() && !wbm.empty() &&
                !wam.empty());
    std::printf("[minimax_h3_pruned] a GEMM route changed, unsplit: the "
                "bf16 DiT moves %.3g plain, %.3g under the adapter; the "
                "int8 file widened %.3g, %.3g\n", rel_(fbm, fb),
                rel_(fam, fa), rel_(wbm, wbw), rel_(wam, waw));
  }
  // WEIGHT EXACTNESS: a projection widened as a band under the int8 row
  // floor runs it, on each rank and unsplit -- each rank's bytes the
  // whole one's rows (q|k|v, fc1) or columns (out, fc2), to the bit.
  {
    H3::Config cw = pc;
    std::unique_ptr<H3> mw = H3::load(dit, mc, cw, true, lo);
    std::unique_ptr<H3> mr[2];
    H3::Config cr[2];
    for (int r = 0; r < 2; ++r) {
      cr[r] = pc;
      cr[r].tp = TpShare{};
      cr[r].tp.rank = r;
      cr[r].tp.ranks = 2;
      cr[r].tp.n_heads = pc.n_heads;
      cr[r].tp.n_ffn = pc.ffn;
      cr[r].tp.head0 = r == 0 ? 0 : h;
      cr[r].tp.head1 = r == 0 ? h : pc.n_heads;
      cr[r].tp.ffn0 = r == 0 ? 0 : f;
      cr[r].tp.ffn1 = r == 0 ? f : pc.ffn;
      mr[r] = H3::load(dit, mc, cr[r], true, lo);
    }
    ASSERT_TRUE(mw != nullptr && mr[0] != nullptr && mr[1] != nullptr);
    const int HD = pc.head_dim, I = pc.inner(), F = pc.ffn;
    int checked = 0, same = 0;
    for (const int blk : {0, 19, 47}) {
      for (int which = 0; which < 4; ++which) {
        int wn = 0, wk = 0;
        const std::vector<std::uint16_t> w =
            mw->widened_for_test(blk, which, &wn, &wk);
        for (int r = 0; r < 2; ++r) {
          int sn = 0, sk = 0;
          const std::vector<std::uint16_t> sv =
              mr[r]->widened_for_test(blk, which, &sn, &sk);
          const TpShare& t = cr[r].tp;
          // The whole's rows and columns the share should hold.
          std::vector<std::pair<int, int>> rows;
          int k0 = 0, k1 = wk;
          if (which == 0) {
            if (pc.qkv_per_head) {
              rows = {{t.head0 * 3 * HD, t.head1 * 3 * HD}};
            } else {
              for (int part = 0; part < 3; ++part) {
                rows.push_back({part * I + t.head0 * HD,
                                part * I + t.head1 * HD});
              }
            }
          } else if (which == 2) {
            rows = {{t.ffn0, t.ffn1}, {F + t.ffn0, F + t.ffn1}};
          } else {
            rows = {{0, wn}};
            k0 = which == 1 ? t.head0 * HD : t.ffn0;
            k1 = which == 1 ? t.head1 * HD : t.ffn1;
          }
          bool eq = !w.empty() && !sv.empty() && sk == k1 - k0;
          int sr = 0;
          for (const auto& [ra, rb] : rows) {
            for (int row = ra; row < rb && eq; ++row, ++sr) {
              eq = sr < sn &&
                   std::memcmp(&sv[(std::size_t)sr * sk],
                               &w[(std::size_t)row * wk + k0],
                               (std::size_t)sk * 2) == 0;
            }
          }
          eq = eq && sr == sn;
          ++checked;
          if (eq) { ++same; }
          if (!eq) {
            std::printf("  block %d projection %d rank %d: %dx%d share of "
                        "%dx%d DIFFERS\n", blk, which, r, sn, sk, wn, wk);
          }
        }
      }
    }
    std::printf("[minimax_h3_pruned] widened shares: %d / %d IDENTICAL to "
                "the whole projection's rows or columns (blocks 0, 19, 47, "
                "under the adapter)\n", same, checked);
    EXPECT_TRUE(checked == 24 && same == checked);
  }
  const Ranks sb = split({}), sa = split(lo);
  ASSERT_TRUE(!wb.empty() && !wa.empty() && !wbw.empty() && !waw.empty() &&
              !sb.v[0].empty() && !sb.v[1].empty() && !sa.v[0].empty() &&
              !sa.v[1].empty());
  const double plain = rel_(sb.v[0], wb), adapted = rel_(sa.v[0], wa);
  const double moved = rel_(wa, wb);
  const double delta = rel_(minus(sa.v[0], sb.v[0]), minus(wa, wb));
  const double own = rel_(wb, wbw), own_a = rel_(wa, waw);
  std::printf("[minimax_h3_pruned] pi-H3 on the int8 ConvRot pruned DiT, "
              "split %d / %d heads, %d / %d ffn rows%s: the ranks %s; the "
              "plain split %.3g from the unsplit model, under the adapter "
              "%.3g (it moves the model %.3g, its delta split vs unsplit "
              "%.3g); the tier itself %.3g / %.3g from the widened model; "
              "%llu exchanges, %llu / %llu native int8 GEMMs\n", h,
              pc.n_heads - h, f, pc.ffn - f, stream ? ", streamed" : "",
              sa.v[0] == sa.v[1] && sb.v[0] == sb.v[1] ? "IDENTICAL"
                                                       : "DIFFER",
              plain, adapted, moved, delta, own, own_a,
              (unsigned long long)sa.exchanges,
              (unsigned long long)whole_native,
              (unsigned long long)(sb.native + sa.native));
  EXPECT_TRUE(sa.v[0] == sa.v[1] && sb.v[0] == sb.v[1]);
  EXPECT_TRUE(sa.exchanges > 0);
  EXPECT_TRUE(whole_native > 0 && sb.native > 0 && sa.native > 0);
  if (!fb.empty()) {
    const double wf = rel_(wb, fb), wfa = rel_(wa, fa);
    const double sf = rel_(sb.v[0], fb), sfa = rel_(sa.v[0], fa);
    std::printf("[minimax_h3_pruned] from the bf16 DiT: unsplit %.3g "
                "plain, %.3g under the adapter; split %.3g, %.3g\n", wf,
                wfa, sf, sfa);
    EXPECT_TRUE(sf < 1.5 * wf);
    EXPECT_TRUE(sfa < 1.5 * wfa);
    // THE CONTROL: the bf16 DiT itself split, dense on both ranks -- what
    // a rank's widened rows run (the codes widened per GEMM are dense
    // bf16 too). Its distance from its own unsplit forward is what two
    // bf16 partial sums cost under this DiT's activations, with no int8
    // anywhere.
    const Ranks cbs = split({}, bf, &cb), cas = split(lo, bf, &cb);
    ASSERT_TRUE(!cbs.v[0].empty() && !cas.v[0].empty());
    const double cp = rel_(cbs.v[0], fb), ca = rel_(cas.v[0], fa);
    std::printf("[minimax_h3_pruned] the bf16 DiT split, dense: %.3g "
                "plain, %.3g under the adapter from its unsplit forward; "
                "the ranks %s\n", cp, ca,
                cbs.v[0] == cbs.v[1] && cas.v[0] == cas.v[1] ? "IDENTICAL"
                                                             : "DIFFER");
    EXPECT_TRUE(cbs.v[0] == cbs.v[1] && cas.v[0] == cas.v[1]);
  } else {
    EXPECT_TRUE(plain < std::max(1e-2, 2.0 * own));
    EXPECT_TRUE(adapted < std::max(1e-2, 2.0 * own_a));
  }
}
