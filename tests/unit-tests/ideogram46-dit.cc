// Ideogram 4.6's DiT against the reference's restatement
// (tools/dump_ideogram46_golden.py `dit`): synthetic checkpoints at the
// real block shape (head dim 256, mRoPE 24/20/20), fp32 the truth, the
// reference's own bf16 run the bar.
//
// Env: VPIPE_IDEOGRAM46_GOLDEN -> the dumper's --out dir (small/ and
// wide/ checkpoints beside their *_manifest.json). Unset, every test
// here skips vacuously -- check that they RAN.

#include "minitest.h"
#include "ane-int8-expected.h"
#include "tp-pair-channel.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "generative-models/ideogram46/ideogram46-layout.h"
#include "generative-models/ideogram46/metal-ideogram46-transformer.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/quantize/model-quantizer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/tp-overlap.h"
#include "generative-models/tensor-parallel.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
namespace ig = vpipe::genai::ideogram46;

namespace {

namespace fs = std::filesystem;

fs::path
golden_dir_()
{
  const char* v = std::getenv("VPIPE_IDEOGRAM46_GOLDEN");
  return (v == nullptr || *v == '\0') ? fs::path() : fs::path(v);
}

bool
read_json_(const fs::path& p, FlexData* out)
{
  std::ifstream in(p);
  if (!in) { return false; }
  try {
    *out = FlexData::from_json(in);
  } catch (...) {
    return false;
  }
  return out->is_object();
}

template <typename T>
std::vector<T>
read_raw_(const fs::path& p)
{
  std::vector<T> v;
  std::ifstream in(p, std::ios::binary);
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  in.seekg(0, std::ios::beg);
  v.resize((std::size_t)n / sizeof(T));
  in.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

FlexData
at_(const FlexData& o, const char* key)
{
  return o.as_object().at(key);
}

FlexData
el_(const FlexData& a, std::size_t i)
{
  return a.as_array().at(i);
}

std::size_t
len_(const FlexData& a)
{
  return a.as_array().size();
}

fs::path
file_(const fs::path& dir, const FlexData& man, const char* key)
{
  const FlexData files = at_(man, "files");
  const FlexData f = at_(files, key);
  return dir / std::string(at_(f, "file").as_string(""));
}

std::uint16_t
bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  const std::uint32_t r = (u >> 16) & 1u;
  return (std::uint16_t)((u + 0x7fffu + r) >> 16);
}

float
f32_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

SharedBuffer
upload_(MetalCompute* mc, const float* v, std::size_t n)
{
  SharedBuffer b = mc->make_shared_buffer(n * 2);
  if (b.empty()) { return b; }
  auto* d = static_cast<std::uint16_t*>(b.contents());
  for (std::size_t i = 0; i < n; ++i) { d[i] = bf16_(v[i]); }
  return b;
}

std::vector<float>
widen_(const std::uint16_t* p, std::size_t n)
{
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) { v[i] = f32_(p[i]); }
  return v;
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& ref)
{
  if (a.size() != ref.size() || a.empty()) { return 1e9; }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)ref[i];
    num += d * d;
    den += (double)ref[i] * (double)ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct Golden {
  bool ok = false;
  std::string tag;
  fs::path dir;
  FlexData man;
  ig::Layout lay;
  int text = 0, llm_dim = 0;
  std::vector<float> llm, x, ref;    // [L, *] as the dumper wrote them
};

Golden
load_golden_(const char* tag)
{
  Golden G;
  G.tag = tag;
  G.dir = golden_dir_();
  if (G.dir.empty()) { return G; }
  if (!read_json_(G.dir / (std::string(tag) + "_manifest.json"), &G.man)) {
    return G;
  }
  G.text = (int)at_(G.man, "text").as_int();
  const FlexData grid = at_(G.man, "grid");
  std::vector<ig::RefGrid> refs;
  const FlexData rl = at_(G.man, "refs");
  for (std::size_t i = 0; i < len_(rl); ++i) {
    const FlexData r = el_(rl, i);
    refs.push_back({(int)el_(r, 0).as_int(), (int)el_(r, 1).as_int()});
  }
  std::string err;
  if (!ig::build_layout(G.text, refs, (int)el_(grid, 0).as_int(),
                        (int)el_(grid, 1).as_int(), &G.lay, &err)) {
    return G;
  }
  const FlexData cfg = at_(G.man, "cfg");
  G.llm_dim = (int)at_(cfg, "llm_features_dim").as_int();
  G.llm = read_raw_<float>(file_(G.dir, G.man, "llm"));
  G.x = read_raw_<float>(file_(G.dir, G.man, "x"));
  G.ref = read_raw_<float>(file_(G.dir, G.man, "ref"));
  const std::size_t L = (std::size_t)G.lay.rows();
  G.ok = G.lay.rows() == (int)at_(G.man, "L").as_int() &&
         G.lay.img0() == (int)at_(G.man, "cond").as_int() &&
         G.llm.size() == L * (std::size_t)G.llm_dim &&
         G.x.size() == L * 128 && G.ref.size() == L * 512;
  return G;
}

struct Run {
  std::vector<float> out;
  std::map<std::string, std::vector<float>> taps;
  std::string err;
};

Run
run_(MetalIdeogram46Transformer* m, MetalCompute* mc, const Golden& G,
     bool taps)
{
  Run r;
  const ig::Layout& lay = G.lay;
  SharedBuffer llm = upload_(mc, G.llm.data(),
                             (std::size_t)lay.text * G.llm_dim);
  SharedBuffer img = upload_(mc, G.x.data() + (std::size_t)lay.img0() * 128,
                             (std::size_t)lay.img_rows() * 128);
  SharedBuffer ref;
  if (lay.ref_rows > 0) {
    ref = upload_(mc, G.ref.data() + (std::size_t)lay.ref0() * 512,
                  (std::size_t)lay.ref_rows * 512);
  }
  MetalIdeogram46Transformer::Request req;
  req.llm = &llm;
  req.img = &img;
  req.ref = lay.ref_rows > 0 ? &ref : nullptr;
  req.layout = &lay;
  req.t = (float)at_(G.man, "t").as_real();
  if (taps) {
    req.trace = [&](const char* name, const std::uint16_t* d,
                    std::size_t n) { r.taps[name] = widen_(d, n); };
  }
  SharedBuffer v = m->forward(req, &r.err);
  if (v.empty()) { return r; }
  r.out = widen_(static_cast<const std::uint16_t*>(v.contents()),
                 (std::size_t)lay.img_rows() * 128);
  return r;
}

#define IG_REQUIRE(c)        \
  do {                       \
    const bool ok_ = (c);    \
    ASSERT_TRUE(ok_);        \
    if (!ok_) { return; }    \
  } while (0)

}  // namespace

// Every intermediate the golden records, then the velocity: ours from
// fp32 within 1.25x the reference's own bf16 distance from fp32 (1.10x
// on the release's own blocks).
TEST(ideogram46_dit, forward_matches_reference)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  // `real`: four of the release's own blocks (0, 1, 16, 33) with its
  // embedders and head, at 512^2 with one picture to edit (the dumper's
  // `dit --real <transformer/> --tag real`); skipped where not dumped.
  for (const char* tag : {"small", "wide", "real"}) {
    if (std::strcmp(tag, "real") == 0 &&
        !std::filesystem::exists(golden_dir_() / "real_manifest.json")) {
      std::printf("  [skip] no real golden (dumper: dit --real "
                  "<transformer/> --tag real)\n");
      continue;
    }
    const Golden G = load_golden_(tag);
    IG_REQUIRE(G.ok);
    const std::string ckpt = (G.dir / std::string(tag)).string();
    MetalIdeogram46Transformer::Config cfg;
    IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, false);
    IG_REQUIRE(m != nullptr);
    if (mc->supports_matrix_cores()) {
      EXPECT_TRUE(m->uses_mma2());
      EXPECT_TRUE(m->uses_attn_nax());
      EXPECT_TRUE(G.lay.rows() >= 64);
    }
    const Run r = run_(m.get(), mc, G, /*taps=*/true);
    if (r.out.empty()) {
      std::printf("[ideogram46_dit] %s forward failed: %s\n", tag,
                  r.err.c_str());
    }
    IG_REQUIRE(!r.out.empty());
    struct Cmp { const char* tap; const char* f32; const char* f16; };
    const Cmp cmps[] = {{"t_cond", "t_cond32", "t_cond16"},
                        {"adaln", "adaln32", "adaln16"},
                        {"h0", "h032", "h016"},
                        {"h1", "h132", "h116"},
                        {nullptr, "out32", "out16"}};
    for (const Cmp& c : cmps) {
      const std::vector<float> want = read_raw_<float>(
          file_(G.dir, G.man, c.f32));
      const std::vector<float> bar = read_raw_<float>(
          file_(G.dir, G.man, c.f16));
      const std::vector<float>* got = &r.out;
      if (c.tap != nullptr) {
        auto it = r.taps.find(c.tap);
        IG_REQUIRE(it != r.taps.end());
        got = &it->second;
      }
      IG_REQUIRE(got->size() == want.size());
      const double ours = rel_l2_(*got, want);
      const double ref = rel_l2_(bar, want);
      const double vs16 = rel_l2_(*got, bar);
      std::printf("[ideogram46_dit] %-5s %-7s ours %.5f  ref bf16 %.5f "
                  "(%.2fx)  ours vs ref bf16 %.5f\n", tag,
                  c.tap != nullptr ? c.tap : "out", ours, ref,
                  ref > 0.0 ? ours / ref : 0.0, vs16);
      // The sequence-wide taps by segment ([text | refs | image]), so a
      // ratio that moves names the input it moves on.
      const int L = (int)at_(G.man, "L").as_int();
      if (c.tap != nullptr && L > 0 && want.size() % (std::size_t)L == 0 &&
          want.size() / (std::size_t)L > 8) {
        const std::size_t W = want.size() / (std::size_t)L;
        const int b[4] = {(int)at_(G.man, "text0").as_int(),
                          (int)at_(G.man, "ref0").as_int(),
                          (int)at_(G.man, "cond").as_int(), L};
        const char* nm[3] = {"text", "refs", "image"};
        for (int k = 0; k < 3; ++k) {
          if (b[k + 1] <= b[k]) { continue; }
          const std::size_t o = (std::size_t)b[k] * W;
          const std::size_t n = (std::size_t)(b[k + 1] - b[k]) * W;
          auto seg = [&](const std::vector<float>& v) {
            return std::vector<float>(v.begin() + (std::ptrdiff_t)o,
                                      v.begin() + (std::ptrdiff_t)(o + n));
          };
          const auto sw = seg(want);
          const double so = rel_l2_(seg(*got), sw);
          const double sr = rel_l2_(seg(bar), sw);
          std::printf("[ideogram46_dit] %-5s %-7s   %-5s ours %.5f  ref "
                      "bf16 %.5f (%.2fx)\n", tag, c.tap, nm[k], so, sr,
                      sr > 0.0 ? so / sr : 0.0);
        }
      }
      // The release's own blocks are held closer: a bias added in a
      // pass after its GEMM (two roundings) read 1.17-1.23x there by the
      // first block, and 1.00x added before the one rounding.
      const double k = std::string(tag) == "real" ? 1.10 : 1.25;
      EXPECT_TRUE(ours <= k * ref + 1e-4);
    }
  }
}

// A streamed stack is the held one bit for bit: through the slot pair
// with nothing kept, and promoted (every block kept after pass 0).
TEST(ideogram46_dit, streamed_is_preloaded)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  const std::string ckpt = (G.dir / "wide").string();
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  std::vector<float> held;
  {
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, false);
    IG_REQUIRE(m != nullptr);
    held = run_(m.get(), mc, G, false).out;
  }
  IG_REQUIRE(!held.empty());
  for (const std::size_t reserve :
       {(std::size_t)0, (std::size_t)1 << 40}) {
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, true);
    IG_REQUIRE(m != nullptr);
    IG_REQUIRE(m->streams_blocks());
    m->set_residency_reserve(reserve);
    m->set_residency_schedule(2);
    for (int pass = 0; pass < 2; ++pass) {
      const Run r = run_(m.get(), mc, G, false);
      IG_REQUIRE(r.out.size() == held.size());
      const bool same = std::memcmp(r.out.data(), held.data(),
                                    held.size() * sizeof(float)) == 0;
      std::printf("[ideogram46_dit] streamed (%s) pass %d: %s, %d "
                  "blocks resident\n",
                  reserve == 0 ? "every block kept" : "none kept", pass,
                  same ? "IDENTICAL" : "DIFFERENT",
                  m->resident_block_count());
      EXPECT_TRUE(same);
      // The reserve is room left to others: 0 keeps every block after
      // the first pass, a reserve past the box keeps none.
      EXPECT_TRUE(m->resident_block_count() ==
                  (reserve == 0 ? cfg.n_layers : 0));
    }
  }
}

// Runtime LoRA against the reference's own forward of the model with the
// factors FUSED into its weights (the dumper's --lora: rank 8 on every
// block's seven projections, diffusers / peft spelling, alpha == rank).
// Three things, each a different failure:
//   * the adapter BOUND every module (an adapter for another model binds
//     none and runs the base, saying nothing);
//   * the adapted forward is within the reference's bf16 bar of the fused
//     fp32 one, and the adapter MOVES the base far beyond that bar (else
//     "matches" is vacuous);
//   * at strength 0 the output is the base model's BIT FOR BIT.
// Wide golden: 1163 rows, so the GEMMs take the matmul2d route on an M5
// (kMmaMinM 64) and the adapter's own GEMMs follow.
TEST(ideogram46_dit, lora_matches_the_fused_reference)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  if (!G.man.as_object().contains("lora")) {
    std::printf("  [skip] the wide golden carries no adapter (re-run the "
                "dumper with --lora 8)\n");
    return;
  }
  const std::string ckpt = (G.dir / "wide").string();
  const fs::path adapter =
      G.dir / std::string(at_(at_(G.man, "lora"), "file").as_string(""));
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  std::vector<float> base;
  {
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, false);
    IG_REQUIRE(m != nullptr);
    base = run_(m.get(), mc, G, false).out;
  }
  IG_REQUIRE(!base.empty());
  auto m = MetalIdeogram46Transformer::load(
      ckpt, mc, cfg, false, {{adapter.string(), 1.0f}});
  IG_REQUIRE(m != nullptr);
  const int bound = m->lora_modules(0);
  const std::vector<float> got = run_(m.get(), mc, G, false).out;
  IG_REQUIRE(got.size() == base.size());
  const std::vector<float> want =
      read_raw_<float>(file_(G.dir, G.man, "lora_out32"));
  const std::vector<float> bar16 =
      read_raw_<float>(file_(G.dir, G.man, "lora_out16"));
  const std::vector<float> base32 =
      read_raw_<float>(file_(G.dir, G.man, "out32"));
  IG_REQUIRE(want.size() == got.size() && bar16.size() == got.size());
  const double ours = rel_l2_(got, want);
  const double bar = rel_l2_(bar16, want);
  const double moves = rel_l2_(want, base32);
  m->set_lora_scale(0, 0.0f);
  const std::vector<float> zero = run_(m.get(), mc, G, false).out;
  IG_REQUIRE(zero.size() == base.size());
  const bool same = std::memcmp(zero.data(), base.data(),
                                base.size() * sizeof(float)) == 0;
  std::printf("[ideogram46_dit] lora: %d of %d modules bound; %.5f from the "
              "fused fp32 (its bf16 %.5f, %.2fx); the adapter moves the "
              "velocity %.4f; strength 0 %s the base\n", bound,
              7 * cfg.n_layers, ours, bar, bar > 0.0 ? ours / bar : 0.0,
              moves, same ? "IS" : "is NOT");
  EXPECT_TRUE(bound == 7 * cfg.n_layers);
  EXPECT_TRUE(ours <= 1.25 * bar + 1e-4);
  EXPECT_TRUE(moves > 5.0 * bar);
  EXPECT_TRUE(same);
}

// The adapter on EVERY linear an all-linear peft target reaches (the
// dumper's --lora-all): the blocks' seven projections plus each block's
// adaln_modulation and the model-level embedders, time MLP, adaln_proj
// and final layer, against the model with all of them FUSED. Asserts the
// count bound, the bar, that the extra modules MOVE the block adapter's
// output well past it (else the bar is vacuous for them), strength 0 the
// base bit for bit, and the meter: each module's two GEMMs at its rows
// (one for the time path and the modulations), on top of the base's.
TEST(ideogram46_dit, lora_on_every_linear_matches_the_fused_reference)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  if (!G.man.as_object().contains("lora_all")) {
    std::printf("  [skip] the wide golden carries no every-linear adapter "
                "(re-run the dumper with --lora 8 --lora-all)\n");
    return;
  }
  const std::string ckpt = (G.dir / "wide").string();
  const FlexData lo = at_(G.man, "lora_all");
  const fs::path adapter =
      G.dir / std::string(at_(lo, "file").as_string(""));
  const long long rk = (long long)at_(lo, "rank").as_int(0);
  const int mods = (int)at_(lo, "modules").as_int(0);
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  std::vector<float> base;
  std::uint64_t base_flops = 0;
  {
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, false);
    IG_REQUIRE(m != nullptr);
    base = run_(m.get(), mc, G, false).out;
    base_flops = m->gpu_flops().flushed();
  }
  IG_REQUIRE(!base.empty());
  auto m = MetalIdeogram46Transformer::load(
      ckpt, mc, cfg, false, {{adapter.string(), 1.0f}});
  IG_REQUIRE(m != nullptr);
  const int bound = m->lora_modules(0);
  const std::vector<float> got = run_(m.get(), mc, G, false).out;
  IG_REQUIRE(got.size() == base.size());
  const std::uint64_t counted = m->gpu_flops().flushed();
  const std::vector<float> want =
      read_raw_<float>(file_(G.dir, G.man, "lora_all_out32"));
  const std::vector<float> bar16 =
      read_raw_<float>(file_(G.dir, G.man, "lora_all_out16"));
  const std::vector<float> blocks32 =
      read_raw_<float>(file_(G.dir, G.man, "lora_out32"));
  IG_REQUIRE(want.size() == got.size() && bar16.size() == got.size() &&
             blocks32.size() == got.size());
  const double ours = rel_l2_(got, want);
  const double bar = rel_l2_(bar16, want);
  const double moves = rel_l2_(want, blocks32);
  m->set_lora_scale(0, 0.0f);
  const std::vector<float> zero = run_(m.get(), mc, G, false).out;
  IG_REQUIRE(zero.size() == base.size());
  const bool same = std::memcmp(zero.data(), base.data(),
                                base.size() * sizeof(float)) == 0;

  const ig::Layout& lay = G.lay;
  const long long H = cfg.hidden, F = cfg.ffn, A = cfg.adaln_dim;
  const long long R = lay.rows(), I = lay.img_rows();
  auto lg = [&](long long M, long long N, long long K) {
    return gemm_flops(M, rk, K) + gemm_flops(M, N, rk);
  };
  std::uint64_t derived =
      (std::uint64_t)cfg.n_layers *
          (4 * lg(R, H, H) + 2 * lg(R, F, H) + lg(R, H, F) +
           lg(1, 4 * H, A)) +
      lg(lay.text, H, cfg.llm_dim) + lg(I, H, cfg.in_channels) +
      2 * lg(1, H, H) + lg(1, A, H) + lg(1, H, A) +
      lg(I, cfg.in_channels, H);
  if (lay.ref_rows > 0) { derived += lg(lay.ref_rows, H, cfg.ref_in_channels); }
  std::printf("[ideogram46_dit] every-linear lora: %d of %d modules bound; "
              "%.5f from the fused fp32 (its bf16 %.5f, %.2fx); the extra "
              "modules move it %.4f; strength 0 %s the base; the "
              "adapters' GEMMs counted %.6f GFLOP, derived %.6f\n", bound,
              mods, ours, bar, bar > 0.0 ? ours / bar : 0.0, moves,
              same ? "IS" : "is NOT", (counted - base_flops) / 1e9,
              derived / 1e9);
  EXPECT_TRUE(bound == mods);
  EXPECT_TRUE(ours <= 1.25 * bar + 1e-4);
  EXPECT_TRUE(moves > 5.0 * bar);
  EXPECT_TRUE(same);
  EXPECT_TRUE(counted - base_flops == derived);
}

namespace {

// One tensor of an adapter file the test writes.
struct StTensor {
  std::string               name;
  std::string               dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

bool
write_st_(const fs::path& p, const std::vector<StTensor>& ts)
{
  std::string hdr = "{";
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
  for (const StTensor& t : ts) {
    f.write(reinterpret_cast<const char*>(t.bytes.data()),
            (std::streamsize)t.bytes.size());
  }
  return (bool)f;
}

}  // namespace

// The wide golden's block adapter (diffusers' spelling) rewritten into the
// other spellings published for this model, each one adapter:
//   * `transformer.` and `diffusion_model.` prefixes, peft's
//     `.lora_A.default.weight` infix -- names only;
//   * kohya / musubi-tuner: `lora_unet_<flattened>.lora_down / lora_up`
//     with an `.alpha` of rank / 2 and the up factor doubled (both exact
//     in bf16, so the product is the same bits);
//   * the original repository's fused `attention.qkv` (A the three
//     stacked on the rank axis, B block-diagonal -- what a fusion of the
//     split adapters is) and `attention.o`, which diffusers' own
//     Ideogram converter reads.
// Each forward must be the diffusers spelling's BIT FOR BIT: a name
// misread binds nothing and runs the base; a fused band put on the wrong
// projection runs another adapter.
TEST(ideogram46_dit, lora_spellings_are_one_adapter)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  if (!G.man.as_object().contains("lora")) {
    std::printf("  [skip] the wide golden carries no adapter\n");
    return;
  }
  const std::string ckpt = (G.dir / "wide").string();
  const fs::path src = G.dir / std::string(at_(at_(G.man, "lora"),
                                               "file").as_string(""));
  const int rk = (int)at_(at_(G.man, "lora"), "rank").as_int(0);
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  const int H = cfg.hidden;

  // The source's factors by module.
  auto w = MetalLlamaWeights::open(src.string());
  IG_REQUIRE(w.has_value());
  struct Fac {
    StTensor a, b;
  };
  std::map<std::string, Fac> fac;
  const std::string kA = ".lora_A.weight", kB = ".lora_B.weight";
  for (const std::string& n : w->tensor_names()) {
    const bool isa = n.size() > kA.size() &&
                     n.compare(n.size() - kA.size(), kA.size(), kA) == 0;
    const bool isb = n.size() > kB.size() &&
                     n.compare(n.size() - kB.size(), kB.size(), kB) == 0;
    if (!isa && !isb) { continue; }
    const auto* ti = w->info(n);
    IG_REQUIRE(ti != nullptr && ti->dtype == "BF16");
    StTensor t{n, ti->dtype, ti->shape,
               std::vector<std::uint8_t>((std::size_t)ti->nbytes)};
    IG_REQUIRE(w->read_into(n, t.bytes.data(), t.bytes.size()));
    const std::string mod = n.substr(0, n.size() - kA.size());
    (isa ? fac[mod].a : fac[mod].b) = std::move(t);
  }
  IG_REQUIRE((int)fac.size() == 7 * cfg.n_layers);

  const fs::path dir =
      fs::temp_directory_path() / "vpipe-ideogram46-lora-spellings";
  std::error_code ec;
  fs::create_directories(dir, ec);
  auto named = [&](const std::string& pre, const std::string& infix) {
    std::vector<StTensor> ts;
    for (const auto& [mod, f] : fac) {
      StTensor a = f.a, b = f.b;
      a.name = pre + mod + ".lora_A" + infix + ".weight";
      b.name = pre + mod + ".lora_B" + infix + ".weight";
      ts.push_back(std::move(a));
      ts.push_back(std::move(b));
    }
    return ts;
  };
  auto kohya = [&]() {
    std::vector<StTensor> ts;
    for (const auto& [mod, f] : fac) {
      std::string flat = "lora_unet_" + mod;
      for (std::size_t i = 10; i < flat.size(); ++i) {
        if (flat[i] == '.') { flat[i] = '_'; }
      }
      StTensor a = f.a, b = f.b;
      a.name = flat + ".lora_down.weight";
      b.name = flat + ".lora_up.weight";
      auto* bp = reinterpret_cast<std::uint16_t*>(b.bytes.data());
      for (std::size_t i = 0; i < b.bytes.size() / 2; ++i) {
        bp[i] = bf16_(2.0f * f32_(bp[i]));
      }
      const float alpha = 0.5f * (float)rk;
      StTensor al{flat + ".alpha", "F32", {}, std::vector<std::uint8_t>(4)};
      std::memcpy(al.bytes.data(), &alpha, 4);
      ts.push_back(std::move(a));
      ts.push_back(std::move(b));
      ts.push_back(std::move(al));
    }
    return ts;
  };
  auto original = [&]() {
    std::vector<StTensor> ts;
    for (int L = 0; L < cfg.n_layers; ++L) {
      const std::string p = "layers." + std::to_string(L) + ".";
      const char* qkv[3] = {"attention.to_q", "attention.to_k",
                            "attention.to_v"};
      StTensor a{p + "attention.qkv.lora_A.weight", "BF16",
                 {3 * rk, H}, {}};
      StTensor b{p + "attention.qkv.lora_B.weight", "BF16",
                 {3 * H, 3 * rk},
                 std::vector<std::uint8_t>((std::size_t)9 * H * rk * 2)};
      auto* bd = reinterpret_cast<std::uint16_t*>(b.bytes.data());
      for (int i = 0; i < 3; ++i) {
        const Fac& f = fac.at(p + qkv[i]);
        a.bytes.insert(a.bytes.end(), f.a.bytes.begin(), f.a.bytes.end());
        const auto* bs =
            reinterpret_cast<const std::uint16_t*>(f.b.bytes.data());
        for (int r = 0; r < H; ++r) {
          for (int c = 0; c < rk; ++c) {
            bd[(std::size_t)(i * H + r) * (3 * rk) + i * rk + c] =
                bs[(std::size_t)r * rk + c];
          }
        }
      }
      ts.push_back(std::move(a));
      ts.push_back(std::move(b));
      for (const char* m : {"attention.to_out.0", "feed_forward.w1",
                            "feed_forward.w3", "feed_forward.w2"}) {
        const Fac& f = fac.at(p + m);
        const std::string mm = std::string(m) == "attention.to_out.0"
                                   ? std::string("attention.o")
                                   : std::string(m);
        StTensor ta = f.a, tb = f.b;
        ta.name = p + mm + ".lora_A.weight";
        tb.name = p + mm + ".lora_B.weight";
        ts.push_back(std::move(ta));
        ts.push_back(std::move(tb));
      }
    }
    return ts;
  };
  struct Case {
    const char* name;
    std::vector<StTensor> ts;
    int modules;
  };
  std::vector<Case> cases;
  cases.push_back({"transformer.", named("transformer.", ""),
                   7 * cfg.n_layers});
  cases.push_back({"diffusion_model.", named("diffusion_model.", ""),
                   7 * cfg.n_layers});
  cases.push_back({"peft .default", named("", ".default"),
                   7 * cfg.n_layers});
  cases.push_back({"kohya", kohya(), 7 * cfg.n_layers});
  cases.push_back({"fused qkv", original(), 5 * cfg.n_layers});

  std::vector<float> want;
  {
    auto m = MetalIdeogram46Transformer::load(
        ckpt, mc, cfg, false, {{src.string(), 1.0f}});
    IG_REQUIRE(m != nullptr);
    IG_REQUIRE(m->lora_modules(0) == 7 * cfg.n_layers);
    want = run_(m.get(), mc, G, false).out;
  }
  IG_REQUIRE(!want.empty());
  int k = 0;
  for (const Case& c : cases) {
    const fs::path f = dir / ("spelling" + std::to_string(k++) +
                              ".safetensors");
    IG_REQUIRE(write_st_(f, c.ts));
    auto m = MetalIdeogram46Transformer::load(
        ckpt, mc, cfg, false, {{f.string(), 1.0f}});
    IG_REQUIRE(m != nullptr);
    const int bound = m->lora_modules(0);
    const std::vector<float> got = run_(m.get(), mc, G, false).out;
    IG_REQUIRE(got.size() == want.size());
    const bool same = std::memcmp(got.data(), want.data(),
                                  want.size() * sizeof(float)) == 0;
    std::printf("[ideogram46_dit] lora spelling %-17s %2d modules bound "
                "(want %d), %s (%.3g from the diffusers spelling)\n",
                c.name, bound, c.modules,
                same ? "IDENTICAL" : "DIFFERENT", rel_l2_(got, want));
    EXPECT_TRUE(bound == c.modules);
    EXPECT_TRUE(same);
  }
  fs::remove_all(dir, ec);
}

// The forward's arithmetic as the FLOP/s meter is credited with it
// (common/perf-flops.h, shared/dit-flops.h): counted at encode EXACTLY
// the figure derived here from the structure, and credited whole once the
// buffers retire. Every GEMM and the attention over all L rows; the time
// path's three one-row linears and each block's modulation count too.
TEST(ideogram46_dit, forward_credits_its_flops)
{
  namespace pf = vpipe::perf_flops;
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  const std::string ckpt = (G.dir / "wide").string();
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, false);
  IG_REQUIRE(m != nullptr);

  const ig::Layout& lay = G.lay;
  const long long H = cfg.hidden, F = cfg.ffn, A = cfg.adaln_dim;
  const long long R = lay.rows();
  const std::uint64_t block =
      gemm_flops(1, 4 * H, A) + 4 * gemm_flops(R, H, H) +
      2 * gemm_flops(R, F, H) + gemm_flops(R, H, F) +
      attention_flops(cfg.n_heads, R * R, cfg.head_dim);
  const std::uint64_t want =
      2 * gemm_flops(1, H, H) + gemm_flops(1, A, H) +
      gemm_flops(lay.text, H, cfg.llm_dim) +
      gemm_flops(lay.ref_rows, H, cfg.ref_in_channels) +
      gemm_flops(lay.img_rows(), H, cfg.in_channels) +
      (std::uint64_t)cfg.n_layers * block + gemm_flops(1, H, A) +
      gemm_flops(lay.img_rows(), cfg.in_channels, H);

  const pf::Totals g0 = pf::totals(pf::kGpu);
  const auto t0 = std::chrono::steady_clock::now();
  const Run r = run_(m.get(), mc, G, false);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  IG_REQUIRE(!r.out.empty());
  const std::uint64_t counted = m->gpu_flops().flushed();
  // The last buffer's handler may run after the wait that saw it.
  for (int i = 0; i < 400 && pf::totals(pf::kGpu).flops - g0.flops <
                                 counted; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const std::uint64_t credited = pf::totals(pf::kGpu).flops - g0.flops;
  std::printf("[ideogram46_dit] %lld rows, %d blocks: counted %.6f GFLOP, "
              "derived %.6f, credited %.6f (%.0f ms)\n", R, cfg.n_layers,
              counted / 1e9, want / 1e9, credited / 1e9, ms);
  EXPECT_TRUE(counted == want);
  EXPECT_TRUE(credited == counted);

  // WITH AN ADAPTER: each bound projection adds its two GEMMs at the
  // adapter's rank, t = x A^T and y += t B^T -- and at strength 0 the
  // adapter is not run, so it is not counted.
  if (!G.man.as_object().contains("lora")) { return; }
  const FlexData lo = at_(G.man, "lora");
  const long long rk = (long long)at_(lo, "rank").as_int(0);
  IG_REQUIRE(rk > 0);
  const fs::path adapter =
      G.dir / std::string(at_(lo, "file").as_string(""));
  auto ml = MetalIdeogram46Transformer::load(
      ckpt, mc, cfg, false, {{adapter.string(), 1.0f}});
  IG_REQUIRE(ml != nullptr);
  auto lgemm = [&](long long N, long long K) {
    return gemm_flops(R, rk, K) + gemm_flops(R, N, rk);
  };
  const std::uint64_t lora_block =
      4 * lgemm(H, H) + 2 * lgemm(F, H) + lgemm(H, F);
  const std::uint64_t want_l =
      want + (std::uint64_t)cfg.n_layers * lora_block;
  const pf::Totals l0 = pf::totals(pf::kGpu);
  IG_REQUIRE(!run_(ml.get(), mc, G, false).out.empty());
  const std::uint64_t counted_l = ml->gpu_flops().flushed();
  for (int i = 0; i < 400 && pf::totals(pf::kGpu).flops - l0.flops <
                                 counted_l; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const std::uint64_t credited_l = pf::totals(pf::kGpu).flops - l0.flops;
  ml->set_lora_scale(0, 0.0f);
  IG_REQUIRE(!run_(ml.get(), mc, G, false).out.empty());
  // flushed() is everything ever flushed: this forward's is the rise.
  const std::uint64_t counted_0 = ml->gpu_flops().flushed() - counted_l;
  std::printf("[ideogram46_dit] with a rank-%lld adapter: counted %.6f "
              "GFLOP, derived %.6f, credited %.6f; at strength 0 %.6f\n",
              rk, counted_l / 1e9, want_l / 1e9, credited_l / 1e9,
              counted_0 / 1e9);
  EXPECT_TRUE(counted_l == want_l);
  EXPECT_TRUE(credited_l == counted_l);
  EXPECT_TRUE(counted_0 == want);
}

// A stop fired ON A TIMER from another thread, a third of the way into a
// forward, lands inside that forward: it returns empty with NO error, and
// well before the forward would have finished. Tripping the flag on the
// Nth check cannot see the difference between a held stack (one commit, a
// check only at the next forward) and one that drains every few blocks
// with a stop installed (kStopDrainBlocks) -- a timer can. Both holds:
// resident and streamed with nothing kept. The deep golden's model
// (16 blocks, 2344 rows) so a forward spans many drains.
TEST(ideogram46_dit, a_timed_stop_lands_inside_a_forward)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("deep");
  if (!G.ok) {
    std::printf("  [skip] no deep golden (dumper: dit --tag deep --layers "
                "16 --text 40 --grid 48x48 --refs \"\")\n");
    return;
  }
  const std::string ckpt = (G.dir / "deep").string();
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  for (const bool stream : {false, true}) {
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, stream);
    IG_REQUIRE(m != nullptr);
    if (stream) {
      m->set_residency_reserve((std::size_t)1 << 40);   // keep nothing
      m->set_residency_schedule(4);
    }
    // Warm (pipelines, the stream's first reads), then time a whole one.
    (void)run_(m.get(), mc, G, false);
    std::atomic<bool> flag{false};
    m->set_stream_stop([&flag] { return flag.load(); });
    auto t0 = std::chrono::steady_clock::now();
    const Run whole = run_(m.get(), mc, G, false);
    const double whole_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    IG_REQUIRE(!whole.out.empty());
    const auto delay = std::chrono::microseconds(
        (long long)(whole_ms * 1000.0 / 3.0));
    std::chrono::steady_clock::time_point fired;
    std::thread timer([&] {
      std::this_thread::sleep_for(delay);
      fired = std::chrono::steady_clock::now();
      flag.store(true);
    });
    t0 = std::chrono::steady_clock::now();
    const Run stopped = run_(m.get(), mc, G, false);
    const auto t1 = std::chrono::steady_clock::now();
    timer.join();
    const double total_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double after_ms =
        std::chrono::duration<double, std::milli>(t1 - fired).count();
    std::printf("[ideogram46_dit] %s: a forward %.1f ms; a stop at %.1f "
                "ms returned at %.1f (%.1f ms after the flag), %s, err "
                "'%s'\n", stream ? "streamed" : "resident", whole_ms,
                whole_ms / 3.0, total_ms, after_ms,
                stopped.out.empty() ? "empty" : "A WHOLE VELOCITY",
                stopped.err.c_str());
    EXPECT_TRUE(stopped.out.empty());
    EXPECT_TRUE(stopped.err.empty());
    EXPECT_TRUE(total_ms < 0.9 * whole_ms);
    m->set_stream_stop({});
    flag.store(false);
    const Run again = run_(m.get(), mc, G, false);
    IG_REQUIRE(again.out.size() == whole.out.size());
    EXPECT_TRUE(std::memcmp(again.out.data(), whole.out.data(),
                            whole.out.size() * sizeof(float)) == 0);
  }
}

// THE PLAN'S FIGURE FOR A FORWARD against the device: generate-image
// books forward_scratch_bytes (+ the adapters' scratch, once loaded) in
// the denoise phase and revises it to the run's rows; this holds that to
// what one forward actually allocates at the wide golden's geometry --
// the device's allocated size sampled from a thread through a forward,
// less the test's own uploads. A warm forward first: pipelines built at a
// first dispatch are not the forward's. With and without an adapter.
TEST(ideogram46_dit, a_forward_allocates_what_the_plan_books)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  const std::string ckpt = (G.dir / "wide").string();
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  const ig::Layout& lay = G.lay;
  const std::size_t uploads =
      (std::size_t)lay.text * G.llm_dim * 2 +
      (std::size_t)lay.img_rows() * 128 * 2 +
      (std::size_t)lay.ref_rows * 512 * 2;
  const bool with_lora = G.man.as_object().contains("lora");
  // Arms: plain, an adapter, and on matrix cores i8_gemm's accurate tier
  // tuned (its context books the split tuner's rows and plane budget,
  // which an untuned forward never makes: there the booking need only
  // cover the forward), its token tier, and Sage with the int8 P*V.
  for (const int arm : {0, 1, 2, 3, 4}) {
    const bool lora = arm == 1;
    const bool i8 = arm == 2 || arm == 3;
    const bool sage = arm == 4;
    if (lora && !with_lora) { continue; }
    if ((i8 || sage) && !mc->supports_matrix_cores()) { continue; }
    std::vector<MetalIdeogram46Transformer::LoraSpec> specs;
    if (lora) {
      specs.push_back({(G.dir / std::string(at_(at_(G.man, "lora"), "file")
                                               .as_string(""))).string(),
                       1.0f});
    }
    MetalIdeogram46Transformer::Config c = cfg;
    c.i8_gemm = i8;
    c.i8_tier = arm == 3 ? 2 : 0;
    c.sage.enabled = sage;
    c.sage.pv8 = sage;
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, c, false, specs);
    IG_REQUIRE(m != nullptr);
    if (sage) { IG_REQUIRE(m->uses_sage_attn() && m->sage_pv8()); }
    IG_REQUIRE(!run_(m.get(), mc, G, false).out.empty());
    m->release_forward_scratch();
    const std::size_t lora_kept = m->lora_scratch_bytes(lay.rows());
    // The adapters' scratch is kept from the warm forward: the measured
    // forward's growth excludes it, so it is added back below.
    const std::size_t a0 = mc->memory_budget().allocated;
    std::atomic<bool> done{false};
    std::atomic<std::size_t> peak{a0};
    std::thread sampler([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        std::size_t p = peak.load();
        while (a > p && !peak.compare_exchange_weak(p, a)) {}
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    const Run r = run_(m.get(), mc, G, false);
    done.store(true);
    sampler.join();
    IG_REQUIRE(!r.out.empty());
    const std::size_t top =
        std::max(peak.load(), mc->memory_budget().allocated);
    const std::size_t grew =
        (top > a0 + uploads ? top - a0 - uploads : 0) + lora_kept;
    const std::size_t booked =
        MetalIdeogram46Transformer::forward_scratch_bytes(
            c, lay.rows(), lay.text, lay.img_rows(), false,
            mc->supports_matrix_cores()) +
        m->lora_scratch_bytes(lay.rows());
    std::printf("[ideogram46_dit] %s: one forward's peak allocation %.2f "
                "MB; the plan books %.2f MB (%.3fx)\n",
                lora   ? "with an adapter"
                : arm == 2 ? "i8 accurate, tuned"
                : arm == 3 ? "i8 token, tuned"
                : sage     ? "sage + int8 P*V"
                           : "no adapter",
                grew / 1048576.0,
                booked / 1048576.0,
                grew > 0 ? (double)booked / (double)grew : 0.0);
    // The sampled peak can only under-read the true one, so the booking
    // must cover it outright.
    EXPECT_TRUE(grew > 0);
    EXPECT_TRUE(booked >= grew);
    if (!i8) {
      EXPECT_TRUE((double)booked <= 1.25 * (double)grew + (1 << 20));
    }
    if (sage) { EXPECT_TRUE(m->sage_attentions() == cfg.n_layers); }
  }
}

// i8_gemm's ACCURATE tier on matrix cores (the only tier this family
// implements): ENGAGED on every block projection that clears the int8
// context's floors -- K >= 1024 and 1024 rows; the wide golden's 1163
// rows at hidden 1024 clear both, so q, k, v, out, w1, w3 and w2 of both
// blocks (14) -- and within a gross bar of the reference: random weights
// put the int8 floor itself at a few times bf16's rounding, so the bar
// is 5x the reference's bf16 distance (the accuracy claim is the GEMM
// oracle's, gemm_i8.*). Untuned, so the run repeats bit for bit.
TEST(ideogram46_dit, the_int8_tier_engages_and_stays_close)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("  [skip] no matrix cores: the int8 context declines\n");
    return;
  }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  const std::string ckpt = (G.dir / "wide").string();
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  cfg.i8_gemm = true;
  cfg.autotune = false;
  auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, false);
  IG_REQUIRE(m != nullptr);
  IG_REQUIRE(m->uses_i8_gemm());
  const Run r = run_(m.get(), mc, G, false);
  IG_REQUIRE(!r.out.empty());
  const int engaged = m->i8_gemms();
  const Run again = run_(m.get(), mc, G, false);
  IG_REQUIRE(again.out.size() == r.out.size());
  const std::vector<float> want =
      read_raw_<float>(file_(G.dir, G.man, "out32"));
  const std::vector<float> bar16 =
      read_raw_<float>(file_(G.dir, G.man, "out16"));
  IG_REQUIRE(want.size() == r.out.size());
  const double ours = rel_l2_(r.out, want);
  const double bar = rel_l2_(bar16, want);
  const bool repeat = std::memcmp(again.out.data(), r.out.data(),
                                  r.out.size() * sizeof(float)) == 0;
  std::printf("[ideogram46_dit] i8 accurate: %d GEMMs int8 (%lld rows); "
              "%.5f from fp32 (the reference's bf16 %.5f, %.2fx); a second "
              "forward %s\n", engaged, (long long)G.lay.rows(), ours, bar,
              bar > 0.0 ? ours / bar : 0.0,
              repeat ? "IDENTICAL" : "DIFFERENT");
  EXPECT_TRUE(engaged >= 7 * cfg.n_layers);
  EXPECT_TRUE(ours <= 5.0 * bar);
  EXPECT_TRUE(repeat);
}

namespace {

// The wide golden's checkpoint as model-quantize packs it for this family
// (its recipe: the seven block projections, the model-level weights
// dense), at `bits` -- or mixed w4 / w8 by block (mixed_frac 0.5 of the
// two blocks) -- with bf16 scales. Made once under the temp dir and kept.
std::string
wide_pack_(MetalCompute* mc, const fs::path& ckpt, const char* kind)
{
  const fs::path dst =
      fs::temp_directory_path() / "vpipe-ideogram46-packs" / kind;
  std::error_code ec;
  if (fs::exists(dst / "config.json", ec)) { return dst.string(); }
  QuantizeOptions opt;
  const std::string k = kind;
  opt.bits = k == "w8" ? 8 : 4;
  opt.group = 64;
  opt.quant_linears = {"to_q", "to_k", "to_v", "0", "w1", "w2", "w3"};
  opt.quant_exclude = {"input_proj", "ref_latent_proj", "llm_cond_proj",
                       "t_embedding.", "adaln_proj", "final_layer."};
  opt.dit_family = "ideogram46";
  opt.run_dtype = QuantizeOptions::RunDtype::kBf16;
  if (k == "mixed") {
    opt.mixed = true;
    opt.high_bits = 8;
    opt.mixed_frac = 0.5f;
    opt.n_layers = 2;
    opt.layer_prefix = "layers.";
  }
  ModelQuantizer q(mc);
  std::string err;
  if (!q.run(ckpt.string(), dst.string(), opt, &err)) {
    std::printf("[ideogram46_dit] quantizing the %s pack failed: %s\n", kind,
                err.c_str());
    return {};
  }
  return dst.string();
}

}  // namespace

// THE FAST / TOKEN TIERS (i8_gemm_tier fast, token, token_plain) on matrix
// cores: the blocks' seven sequence projections in the int8 layout, from
// the dense wide checkpoint and from w8 / w4 / mixed packs of it.
//   * ENGAGED: every projection of both blocks on the layout (fast_gemms
//     counts each, the shared quantizer's and the fused down's included),
//     and a pack's widths both in it (fast_weights(4) / (8));
//   * every HOLD byte-identical to preloaded: streamed with nothing kept,
//     streamed with no slots, and promoted (every block kept after the
//     first pass) -- a dense source quantized after each refill, a pack's
//     codes converted in place, a w4 layout converted per GEMM or held
//     (Config::i8_hold_w4, also at promotion);
//   * within a gross bar of the reference (random weights put the int8
//     floor itself at several times bf16's rounding): 5x the reference's
//     bf16 distance from fp32, 10x for token_plain (unrotated).
// Untuned, so every run repeats bit for bit.
TEST(ideogram46_dit, the_fast_tiers_hold_their_layout)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("  [skip] no matrix cores: the int8 context declines\n");
    return;
  }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  const fs::path wide = G.dir / "wide";
  const std::vector<float> want =
      read_raw_<float>(file_(G.dir, G.man, "out32"));
  const std::vector<float> bar16 =
      read_raw_<float>(file_(G.dir, G.man, "out16"));
  const double bar = rel_l2_(bar16, want);
  for (const char* kind : {"dense", "w8", "w4", "mixed"}) {
    const std::string ckpt = std::string(kind) == "dense"
                                 ? wide.string()
                                 : wide_pack_(mc, wide, kind);
    IG_REQUIRE(!ckpt.empty());
    MetalIdeogram46Transformer::Config cfg;
    IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
    cfg.autotune = false;
    for (const int tier : {1, 2, 3}) {
      MetalIdeogram46Transformer::Config c = cfg;
      c.i8_gemm = true;
      c.i8_tier = tier;
      const char* tn =
          tier == 1 ? "fast" : tier == 2 ? "token" : "token_plain";
      std::vector<float> pre;
      int engaged = 0, w4 = 0, w8 = 0;
      {
        auto m = MetalIdeogram46Transformer::load(ckpt, mc, c, false);
        IG_REQUIRE(m != nullptr);
        IG_REQUIRE(m->uses_fast_tier());
        const Run r = run_(m.get(), mc, G, false);
        IG_REQUIRE(!r.out.empty());
        pre = r.out;
        engaged = m->fast_gemms();
        w4 = m->fast_weights(4);
        w8 = m->fast_weights(8);
      }
      const double ours = rel_l2_(pre, want);
      std::printf("[ideogram46_dit] %s %s: %d fast GEMMs (w4 %d, w8 %d "
                  "weights); %.5f from fp32 (%.2fx the reference's bf16)\n",
                  kind, tn, engaged, w4, w8, ours,
                  bar > 0.0 ? ours / bar : 0.0);
      EXPECT_TRUE(engaged == 7 * cfg.n_layers);
      EXPECT_TRUE(ours <= (tier == 3 ? 10.0 : 5.0) * bar);
      const std::string k = kind;
      if (k == "w4" || k == "mixed") { EXPECT_TRUE(w4 > 0); }
      if (k == "w8" || k == "mixed" || k == "dense") {
        EXPECT_TRUE(w8 > 0);
      }
      auto same = [&](const std::vector<float>& o) {
        return o.size() == pre.size() &&
               std::memcmp(o.data(), pre.data(),
                           pre.size() * sizeof(float)) == 0;
      };
      // The holds. A w4 pack also with its layout HELD, preloaded and
      // promoted.
      for (const bool hold : {false, true}) {
        if (hold && k != "w4" && k != "mixed") { continue; }
        MetalIdeogram46Transformer::Config hc = c;
        hc.i8_hold_w4 = hold;
        if (hold) {
          auto m = MetalIdeogram46Transformer::load(ckpt, mc, hc, false);
          IG_REQUIRE(m != nullptr);
          const Run r = run_(m.get(), mc, G, false);
          std::printf("[ideogram46_dit]   %s %s w4 held, preloaded: %s\n",
                      kind, tn, same(r.out) ? "IDENTICAL" : "DIFFERENT");
          EXPECT_TRUE(same(r.out));
        }
        for (const int arm : {0, 1, 2}) {
          // 0: nothing kept; 1: no slots; 2: every block promoted.
          if (arm == 1) { setenv("VPIPE_IDEOGRAM46_NO_SLOTS", "1", 1); }
          auto m = MetalIdeogram46Transformer::load(ckpt, mc, hc, true);
          if (arm == 1) { unsetenv("VPIPE_IDEOGRAM46_NO_SLOTS"); }
          IG_REQUIRE(m != nullptr);
          IG_REQUIRE(m->streams_blocks());
          m->set_residency_reserve(arm == 2 ? 0 : (std::size_t)1 << 40);
          m->set_residency_schedule(2);
          for (int pass = 0; pass < (arm == 2 ? 2 : 1); ++pass) {
            const Run r = run_(m.get(), mc, G, false);
            const char* an = arm == 0   ? "streamed"
                             : arm == 1 ? "no slots"
                             : pass == 0 ? "streamed, promoting"
                                         : "promoted";
            std::printf("[ideogram46_dit]   %s %s%s %s: %s (%d kept, %d "
                        "fast GEMMs)\n", kind, tn,
                        hold ? " w4 held," : "", an,
                        same(r.out) ? "IDENTICAL" : "DIFFERENT",
                        m->resident_block_count(), m->fast_gemms());
            EXPECT_TRUE(same(r.out));
            EXPECT_TRUE(m->fast_gemms() == 7 * cfg.n_layers);
          }
          if (arm == 2) {
            EXPECT_TRUE(m->resident_block_count() == cfg.n_layers);
          }
        }
      }
    }
  }
}

// THE ADAPTER ON EVERY ROUTE A MATRIX-CORE BOX TAKES: the every-linear
// adapter (the dumper's --lora-all) over the dense matmul2d forward, each
// int8 tier and Sage with the int8 P*V. Per route, against the route's
// own error without the adapter: the adapted forward from the fused fp32
// within 1.5x of max(the route's own distance, the reference's bf16 bar);
// the adapter MOVES that route's forward as it moves the reference (half
// of it at least -- a route that dropped it would read the base); at
// strength 0 the route's own base bit for bit; and the int8 tiers still
// run every block projection on int8 (an adapter turns the shared
// quantizer off, never the tier).
TEST(ideogram46_dit, lora_rides_every_route)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("  [skip] no matrix cores\n");
    return;
  }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  if (!G.man.as_object().contains("lora_all")) {
    std::printf("  [skip] the wide golden carries no every-linear adapter\n");
    return;
  }
  const std::string ckpt = (G.dir / "wide").string();
  const fs::path adapter = G.dir / std::string(
      at_(at_(G.man, "lora_all"), "file").as_string(""));
  const std::vector<float> base32 =
      read_raw_<float>(file_(G.dir, G.man, "out32"));
  const std::vector<float> want =
      read_raw_<float>(file_(G.dir, G.man, "lora_all_out32"));
  const std::vector<float> bar16 =
      read_raw_<float>(file_(G.dir, G.man, "lora_all_out16"));
  const double bar = rel_l2_(bar16, want);
  const double moves_ref = rel_l2_(want, base32);
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  cfg.autotune = false;
  // -1 dense; 0 accurate, 1 fast, 2 token; 9 Sage + int8 P*V.
  for (const int arm : {-1, 0, 1, 2, 9}) {
    MetalIdeogram46Transformer::Config c = cfg;
    if (arm >= 0 && arm <= 2) {
      c.i8_gemm = true;
      c.i8_tier = arm;
    }
    if (arm == 9) {
      c.sage.enabled = true;
      c.sage.pv8 = true;
    }
    const char* an = arm == -1  ? "dense"
                     : arm == 0 ? "i8 accurate"
                     : arm == 1 ? "i8 fast"
                     : arm == 2 ? "i8 token"
                                : "sage + int8 P*V";
    std::vector<float> b;
    {
      auto m = MetalIdeogram46Transformer::load(ckpt, mc, c, false);
      IG_REQUIRE(m != nullptr);
      b = run_(m.get(), mc, G, false).out;
    }
    IG_REQUIRE(b.size() == want.size());
    auto m = MetalIdeogram46Transformer::load(
        ckpt, mc, c, false, {{adapter.string(), 1.0f}});
    IG_REQUIRE(m != nullptr);
    const std::vector<float> l = run_(m.get(), mc, G, false).out;
    IG_REQUIRE(l.size() == want.size());
    const int i8 = m->i8_gemms();
    const int fast = m->fast_gemms();
    const int sage = m->sage_attentions();
    m->set_lora_scale(0, 0.0f);
    const std::vector<float> z = run_(m.get(), mc, G, false).out;
    IG_REQUIRE(z.size() == b.size());
    const bool same = std::memcmp(z.data(), b.data(),
                                  b.size() * sizeof(float)) == 0;
    const double own = rel_l2_(b, base32);
    const double err = rel_l2_(l, want);
    const double moved = rel_l2_(l, b);
    std::printf("[ideogram46_dit] lora on %-15s %.5f from the fused fp32 "
                "(the route alone %.5f from the base's, bar %.5f); moves "
                "it %.4f (the reference %.4f); strength 0 %s; %d int8 / %d "
                "fast GEMMs, %d sage\n", an, err, own, bar, moved,
                moves_ref, same ? "IDENTICAL" : "DIFFERENT", i8, fast,
                sage);
    EXPECT_TRUE(err <= 1.5 * std::max(own, bar) + 1e-4);
    EXPECT_TRUE(moved > 0.5 * moves_ref);
    EXPECT_TRUE(same);
    if (arm == 1 || arm == 2) { EXPECT_TRUE(fast == 7 * cfg.n_layers); }
    if (arm == 0) { EXPECT_TRUE(i8 > 0); }
    if (arm == 9) { EXPECT_TRUE(sage == cfg.n_layers); }
  }
}

// SAGE AT HEAD DIM 256, on the NAX flash kernel with its prologue through
// MetalSageAttention's head-dim-256 quantizers: the int8 QK, and with
// pv8 the int8 P*V too. ENGAGED on every block (the wide golden's 1163
// rows clear the 512-row floor; 4 heads of 256), from sage_dense_layers
// on; within 2x the reference's bf16 distance of fp32 (the dense kernel
// sits at ~0.95x); the scratch built ONCE over two forwards and held at
// what MetalSageAttention::scratch_bytes says; and a host without the
// 256 quantizers (VPIPE_SAGE_NO_D256) runs the attention dense, the
// forward the dense one bit for bit.
TEST(ideogram46_dit, sage_attention_engages_and_stays_close)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("  [skip] no matrix cores: Sage declines\n");
    return;
  }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  const std::string ckpt = (G.dir / "wide").string();
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(ckpt, &cfg));
  const std::vector<float> want =
      read_raw_<float>(file_(G.dir, G.man, "out32"));
  const std::vector<float> bar16 =
      read_raw_<float>(file_(G.dir, G.man, "out16"));
  const double bar = rel_l2_(bar16, want);
  std::vector<float> dense_out;
  {
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, cfg, false);
    IG_REQUIRE(m != nullptr && !m->uses_sage_attn());
    const Run r = run_(m.get(), mc, G, false);
    IG_REQUIRE(!r.out.empty());
    dense_out = r.out;
    std::printf("[ideogram46_dit] dense: %.5f from fp32 (%.2fx the "
                "reference's bf16)\n", rel_l2_(r.out, want),
                rel_l2_(r.out, want) / bar);
  }
  const int NH = cfg.n_heads, Hd = cfg.head_dim, R = G.lay.rows();
  for (const bool pv8 : {false, true}) {
    MetalIdeogram46Transformer::Config c = cfg;
    c.sage.enabled = true;
    c.sage.pv8 = pv8;
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, c, false);
    IG_REQUIRE(m != nullptr);
    IG_REQUIRE(m->uses_sage_attn());
    IG_REQUIRE(m->sage_pv8() == pv8);
    const Run r = run_(m.get(), mc, G, false);
    IG_REQUIRE(!r.out.empty());
    const int calls = m->sage_attentions();
    const Run again = run_(m.get(), mc, G, false);
    IG_REQUIRE(again.out.size() == r.out.size());
    const double ours = rel_l2_(r.out, want);
    const double from_dense = rel_l2_(r.out, dense_out);
    const bool repeat = std::memcmp(again.out.data(), r.out.data(),
                                    r.out.size() * sizeof(float)) == 0;
    const std::size_t book = MetalSageAttention::scratch_bytes(
        NH, NH, R, R, Hd, MetalSageAttention::nax_query_block(),
        MetalSageAttention::nax_key_block(), pv8);
    std::printf("[ideogram46_dit] sage %s: %d of %d attentions int8; "
                "%.5f from fp32 (%.2fx the reference's bf16), %.5f from "
                "dense; scratch built %d time(s), held %zu B, booked %zu "
                "B; a second forward %s\n",
                pv8 ? "QK + P*V" : "QK", calls, cfg.n_layers, ours,
                ours / bar, from_dense, m->sage_scratch_builds(),
                m->sage_scratch_held(), book,
                repeat ? "IDENTICAL" : "DIFFERENT");
    EXPECT_TRUE(calls == cfg.n_layers);
    EXPECT_TRUE(ours <= 2.0 * bar);
    EXPECT_TRUE(from_dense > 0.0);
    EXPECT_TRUE(repeat);
    EXPECT_TRUE(m->sage_scratch_builds() == 1);
    EXPECT_TRUE(m->sage_scratch_held() <= book);
    EXPECT_TRUE(m->sage_scratch_held() > 0);
  }
  // sage_dense_layers: block 0 dense, the rest int8.
  {
    MetalIdeogram46Transformer::Config c = cfg;
    c.sage.enabled = true;
    c.sage.dense_layers = 1;
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, c, false);
    IG_REQUIRE(m != nullptr);
    IG_REQUIRE(!run_(m.get(), mc, G, false).out.empty());
    std::printf("[ideogram46_dit] sage, dense_layers 1: %d attentions "
                "int8\n", m->sage_attentions());
    EXPECT_TRUE(m->sage_attentions() == cfg.n_layers - 1);
  }
  // A host without the head-dim-256 quantizers: dense, bit for bit.
  {
    setenv("VPIPE_SAGE_NO_D256", "1", 1);
    MetalIdeogram46Transformer::Config c = cfg;
    c.sage.enabled = true;
    c.sage.pv8 = true;
    auto m = MetalIdeogram46Transformer::load(ckpt, mc, c, false);
    unsetenv("VPIPE_SAGE_NO_D256");
    IG_REQUIRE(m != nullptr);
    EXPECT_TRUE(!m->uses_sage_attn());
    const Run r = run_(m.get(), mc, G, false);
    IG_REQUIRE(r.out.size() == dense_out.size());
    const bool same = std::memcmp(r.out.data(), dense_out.data(),
                                  r.out.size() * sizeof(float)) == 0;
    std::printf("[ideogram46_dit] sage on a host without the 256 "
                "quantizers: %s the dense forward\n",
                same ? "IDENTICAL to" : "DIFFERENT from");
    EXPECT_TRUE(same);
  }
}

// ---- split across ranks (Config::tp) ------------------------------------

namespace {

using IG = MetalIdeogram46Transformer;

// Rank `r` of a two-rank split of `cfg`: heads [0, h) and [h, n), the
// feed-forward rows at the same fraction; `floor` > 0 the share's band
// floor (min_band_rows).
IG::Config
ig_rank_(const IG::Config& cfg, int r, int h, int floor)
{
  IG::Config c = cfg;
  const int F = cfg.ffn;
  const int f = F * h / cfg.n_heads;
  c.tp = TpShare{};
  c.tp.rank = r;
  c.tp.ranks = 2;
  c.tp.n_heads = cfg.n_heads;
  c.tp.n_ffn = F;
  c.tp.head0 = r == 0 ? 0 : h;
  c.tp.head1 = r == 0 ? h : cfg.n_heads;
  c.tp.ffn0 = r == 0 ? 0 : f;
  c.tp.ffn1 = r == 0 ? f : F;
  if (floor > 0) {
    c.tp.extra = FlexData::make_object();
    c.tp.extra.as_object().insert_or_assign(
        tp_extra::kMinBandRows, FlexData::make_int(floor));
  }
  return c;
}

// Two ranks over one PairLink, each running the golden's forward at once
// -- twice when streamed (every block kept after the first) or measured
// (the second sampled: the device's growth through it against both
// ranks' booking). Rank 0's: velocity, exchanges, int8-layout GEMMs,
// Sage's attentions, adapter modules, counted FLOPs, what it holds
// against what the plan books, its exchange buffers through the picture
// and after its channel went.
struct IgSplit {
  std::vector<float> v[2];
  std::uint64_t exchanges = 0;
  int out_of_step = 0, mismatched = 0;
  int kept = 0, fast = 0, i8 = 0, sage = 0, lora = 0;
  std::uint64_t flops = 0, held = 0;
  std::size_t booked = 0, exch_held = 0, exch_left = 0;
  std::size_t grew = 0, scratch_booked = 0;
};
bool
ig_split_(MetalCompute* mc, const std::string& ckpt, const Golden& G,
          const IG::Config& cfg, int h, bool stream, int floor, IgSplit* out,
          const std::vector<IG::LoraSpec>& loras = {}, bool measure = false)
{
  auto link = std::make_shared<PairLink>();
  std::shared_ptr<PairChannel> ch[2];
  std::unique_ptr<IG> m[2];
  for (int r = 0; r < 2; ++r) {
    m[r] = IG::load(ckpt, mc, ig_rank_(cfg, r, h, floor), stream, loras);
    if (m[r] == nullptr) { return false; }
    if (stream) {
      m[r]->set_residency_reserve(0);
      m[r]->set_residency_schedule(2);
    }
    ch[r] = std::make_shared<PairChannel>(link, r);
    std::string err;
    if (!m[r]->begin_tp_generation(ch[r], &err)) {
      std::printf("  begin: %s\n", err.c_str());
      return false;
    }
  }
  const ig::Layout& lay = G.lay;
  const std::size_t uploads =
      (std::size_t)lay.text * G.llm_dim * 2 +
      (std::size_t)lay.img_rows() * 128 * 2 +
      (std::size_t)lay.ref_rows * 512 * 2;
  const int passes = stream || measure ? 2 : 1;
  for (int p = 0; p < passes; ++p) {
    const std::uint64_t f0 = m[0]->gpu_flops().flushed();
    const bool sample = measure && p == passes - 1;
    if (sample) {
      for (auto& mm : m) { mm->release_forward_scratch(); }
    }
    const std::size_t a0 = mc->memory_budget().allocated;
    std::atomic<bool> done{false};
    std::atomic<std::size_t> peak{a0};
    std::thread sampler;
    if (sample) {
      sampler = std::thread([&] {
        while (!done.load()) {
          const std::size_t a = mc->memory_budget().allocated;
          std::size_t q = peak.load();
          while (a > q && !peak.compare_exchange_weak(q, a)) {}
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
      });
    }
    Run r1;
    std::thread t([&]() { r1 = run_(m[1].get(), mc, G, false); });
    const Run r0 = run_(m[0].get(), mc, G, false);
    t.join();
    done.store(true);
    if (sampler.joinable()) { sampler.join(); }
    if (r0.out.empty() || r1.out.empty()) {
      std::printf("  rank 0: %s / rank 1: %s\n", r0.err.c_str(),
                  r1.err.c_str());
      return false;
    }
    out->v[0] = r0.out;
    out->v[1] = r1.out;
    out->flops = m[0]->gpu_flops().flushed() - f0;
    if (sample) {
      // Kept from the warm forward, so outside the growth: added back.
      std::size_t kept = 0;
      for (auto& mm : m) {
        kept += mm->tp_exchange_bytes() + mm->lora_scratch_bytes(lay.rows());
      }
      const std::size_t top =
          std::max(peak.load(), mc->memory_budget().allocated);
      out->grew = (top > a0 + 2 * uploads ? top - a0 - 2 * uploads : 0) +
                  kept;
      for (int r = 0; r < 2; ++r) {
        out->scratch_booked +=
            IG::forward_scratch_bytes(
                ig_rank_(cfg, r, h, floor), lay.rows(), lay.text,
                lay.img_rows(), m[r]->quant_bits() > 0,
                mc->supports_matrix_cores()) +
            m[r]->lora_scratch_bytes(lay.rows());
      }
    }
  }
  out->fast = m[0]->fast_gemms();
  out->i8 = m[0]->i8_gemms();
  out->sage = m[0]->sage_attentions();
  out->lora = m[0]->lora_modules(0);
  // The exchange buffers: held through the picture, gone with its
  // channel (end_tp_generation). MUTATION: kept -- fails.
  out->exch_held = m[0]->tp_exchange_bytes();
  for (auto& mm : m) { mm->end_tp_generation(); }
  out->exch_left = m[0]->tp_exchange_bytes() + m[1]->tp_exchange_bytes();
  out->exchanges = ch[0]->exchanges.load();
  out->out_of_step = ch[0]->out_of_step.load() + ch[1]->out_of_step.load();
  out->mismatched = link->mismatched.load();
  out->held = m[0]->resident_bytes();
  out->booked = IG::tp_held_bytes(ckpt, ig_rank_(cfg, 0, h, floor), mc);
  out->kept = m[0]->resident_block_count();
  return true;
}

bool
ig_same_(const std::vector<float>& a, const std::vector<float>& b)
{
  return a.size() == b.size() && !a.empty() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct IgEnv {
  std::string k;
  IgEnv(const char* key, const char* v) : k(key) { ::setenv(key, v, 1); }
  ~IgEnv() { ::unsetenv(k.c_str()); }
};

}  // namespace

// AN IDEOGRAM 4.6 DiT SPLIT BETWEEN TWO RANKS is the unsplit one. Each
// block is a rank's share: its heads (to_q / to_k / to_v by their rows,
// to_out.0 by its columns) and feed-forward rows (w1 and w3 by their
// rows, w2 by its columns); its modulation (the time step's alone) and
// every model-level linear run whole on each rank. The block is
// SANDWICH-normed, so each sublayer's partial is completed by the
// exchange BEFORE its post-norm: two exchanges a block (a band). On the
// wide golden (4 heads of 256, 2 blocks, 1,163 rows), arms:
//   - even (2 + 2 heads) and uneven (1 + 3) shares, preloaded, whole
//     blocks: both ranks' velocities IDENTICAL (a + b against b + a),
//     each from the reference's fp32 within its bf16 bar as the unsplit
//     model is; every exchange in step; what rank 0 holds is what the
//     plan books, to the byte; its FLOPs counted == derived at its share;
//     its exchange buffers held through the picture and given back;
//   - STREAMED, then kept: the preloaded rank's bits, every block kept;
//   - the share's rows READ alone against the whole weights read and cut
//     (VPIPE_TP_WHOLE_READ): the same bits;
//   - BANDED (floor 100): two exchanges a band, within the bar;
//     overlapped against band after band (VPIPE_IDEOGRAM46_TP_LAG=0) the
//     same bits;
//   - the device's growth through a forward of both ranks against both
//     ranks' booking (forward_scratch_bytes at the share);
//   - a w8 pack: codes, scales and biases cut by rows, and by whole groups
//     of columns for the out projection and w2;
//   - runtime LoRA, the block adapter and the every-linear one: bound at
//     the checkpoint's widths and cut as the weights, against the fused
//     reference's bar; every module bound on the rank;
//   - on matrix cores, the int8 tiers (accurate, fast, token) and Sage
//     with the int8 P*V on a rank, whole and banded: within the tier's
//     own distance from fp32, half again; engaged whole (the bands here
//     are under the int8 route's 1024-row floor, and run dense).
TEST(ideogram46_dit, a_split_forward_is_the_unsplit_one)
{
  if (golden_dir_().empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const Golden G = load_golden_("wide");
  IG_REQUIRE(G.ok);
  const fs::path wide = G.dir / "wide";
  const std::string ckpt = wide.string();
  IG::Config cfg;
  IG_REQUIRE(IG::Config::read_dims(ckpt, &cfg));
  cfg.autotune = false;
  const ig::Layout& lay = G.lay;
  const std::vector<float> want =
      read_raw_<float>(file_(G.dir, G.man, "out32"));
  const std::vector<float> bar16 =
      read_raw_<float>(file_(G.dir, G.man, "out16"));
  const double bar = rel_l2_(bar16, want);
  const int NL = cfg.n_layers;
  auto exchanges = [&](int floor) {
    return (std::uint64_t)2 * NL * tp_row_bands(lay.rows(), floor).size();
  };
  // The unsplit model: the velocity a split is printed against.
  auto unsplit = [&](const std::string& dir, const IG::Config& c,
                     const std::vector<IG::LoraSpec>& lo = {}) {
    auto m = IG::load(dir, mc, c, false, lo);
    return m != nullptr ? run_(m.get(), mc, G, false).out
                        : std::vector<float>{};
  };
  auto check = [&](const char* what, const IgSplit& x,
                   const std::vector<float>& whole,
                   const std::vector<float>& ref, double b,
                   std::uint64_t want_ex) {
    const double d = rel_l2_(x.v[0], ref);
    const double vs = rel_l2_(x.v[0], whole);
    const double wd = rel_l2_(whole, ref);
    std::printf("[ideogram46_dit] split %-26s %.5f from fp32 (unsplit "
                "%.5f, bar %.5f), %.5f from unsplit; ranks %s; %llu "
                "exchanges (want %llu)\n", what, d, wd, b, vs,
                ig_same_(x.v[0], x.v[1]) ? "IDENTICAL" : "DIFFER",
                (unsigned long long)x.exchanges,
                (unsigned long long)want_ex);
    EXPECT_TRUE(ig_same_(x.v[0], x.v[1]));
    EXPECT_TRUE(d <= b + 1e-4);
    EXPECT_TRUE(x.exchanges == want_ex);
    EXPECT_TRUE(x.out_of_step == 0 && x.mismatched == 0);
    EXPECT_TRUE(x.exch_held > 0 && x.exch_left == 0);
  };
  const std::vector<float> whole = unsplit(ckpt, cfg);
  IG_REQUIRE(!whole.empty());

  // Even and uneven shares, preloaded.
  IgSplit even;
  for (const int h : {2, 1}) {
    IgSplit x;
    IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, h, false, 0, &x));
    char nm[64];
    std::snprintf(nm, sizeof(nm), "%d + %d heads", h, cfg.n_heads - h);
    check(nm, x, whole, want, 1.25 * bar, exchanges(0));
    // The FLOPs rank 0 counts: its share of every block's sequence work,
    // the modulation and the model-level linears whole.
    const IG::Config rc = ig_rank_(cfg, 0, h, 0);
    const long long H = cfg.hidden, A = cfg.adaln_dim;
    const long long HI = (long long)rc.tp.heads() * cfg.head_dim;
    const long long f = rc.tp.ffn();
    const long long R = lay.rows();
    const std::uint64_t block =
        gemm_flops(1, 4 * H, A) + 3 * gemm_flops(R, HI, H) +
        gemm_flops(R, H, HI) + 2 * gemm_flops(R, f, H) +
        gemm_flops(R, H, f) +
        attention_flops(rc.tp.heads(), R * R, cfg.head_dim);
    const std::uint64_t derived =
        2 * gemm_flops(1, H, H) + gemm_flops(1, A, H) +
        gemm_flops(lay.text, H, cfg.llm_dim) +
        gemm_flops(lay.ref_rows, H, cfg.ref_in_channels) +
        gemm_flops(lay.img_rows(), H, cfg.in_channels) +
        (std::uint64_t)NL * block + gemm_flops(1, H, A) +
        gemm_flops(lay.img_rows(), cfg.in_channels, H);
    std::printf("[ideogram46_dit]   rank 0 holds %llu bytes, booked %zu; "
                "counted %.6f GFLOP, derived %.6f\n",
                (unsigned long long)x.held, x.booked, x.flops / 1e9,
                derived / 1e9);
    EXPECT_TRUE(x.held == x.booked && x.booked > 0);
    EXPECT_TRUE(x.flops == derived);
    if (h == 2) { even = x; }
  }
  IgSplit str;
  IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, 2, true, 0, &str));
  std::printf("[ideogram46_dit] split streamed: %s the preloaded rank's; "
              "%d of %d blocks kept, %llu bytes held\n",
              ig_same_(str.v[0], even.v[0]) ? "IDENTICAL to"
                                            : "DIFFERENT from",
              str.kept, NL, (unsigned long long)str.held);
  EXPECT_TRUE(ig_same_(str.v[0], even.v[0]));
  EXPECT_TRUE(ig_same_(str.v[0], str.v[1]));
  EXPECT_TRUE(str.kept == NL);
  EXPECT_TRUE(str.held == even.booked);
  {
    IgEnv e("VPIPE_TP_WHOLE_READ", "1");
    IgSplit wr;
    IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, 2, false, 0, &wr));
    std::printf("[ideogram46_dit] split, whole weights read and cut: %s "
                "the row reads\n",
                ig_same_(wr.v[0], even.v[0]) ? "IDENTICAL to"
                                              : "DIFFERENT from");
    EXPECT_TRUE(ig_same_(wr.v[0], even.v[0]));
  }
  IgSplit bd;
  IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, 2, false, 100, &bd));
  check("banded (floor 100)", bd, whole, want, 1.25 * bar, exchanges(100));
  {
    IgEnv e("VPIPE_IDEOGRAM46_TP_LAG", "0");
    IgSplit b0;
    IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, 2, false, 100, &b0));
    std::printf("[ideogram46_dit] split banded in turn: %s the overlapped "
                "bands\n", ig_same_(b0.v[0], bd.v[0]) ? "IDENTICAL to"
                                                      : "DIFFERENT from");
    EXPECT_TRUE(ig_same_(b0.v[0], bd.v[0]));
  }
  // The plan's figure for a forward of both ranks, whole and banded.
  for (const int floor : {0, 100}) {
    IgSplit ms;
    IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, 2, false, floor, &ms, {}, true));
    std::printf("[ideogram46_dit] split (floor %d): both ranks' forward "
                "grew %.2f MB; the plan books %.2f MB (%.3fx)\n", floor,
                ms.grew / 1048576.0, ms.scratch_booked / 1048576.0,
                ms.grew > 0 ? (double)ms.scratch_booked / (double)ms.grew
                            : 0.0);
    EXPECT_TRUE(ms.grew > 0 && ms.scratch_booked >= ms.grew);
  }

  // A w8 pack.
  {
    const std::string pk = wide_pack_(mc, wide, "w8");
    IG_REQUIRE(!pk.empty());
    IG::Config pc;
    IG_REQUIRE(IG::Config::read_dims(pk, &pc));
    pc.autotune = false;
    const std::vector<float> pw = unsplit(pk, pc);
    IG_REQUIRE(!pw.empty());
    IgSplit x;
    IG_REQUIRE(ig_split_(mc, pk, G, pc, 2, false, 0, &x));
    check("w8 pack", x, pw, want,
          std::max(1.25 * bar, 1.5 * rel_l2_(pw, want)), exchanges(0));
    std::printf("[ideogram46_dit]   rank 0 holds %llu bytes, booked %zu\n",
                (unsigned long long)x.held, x.booked);
    EXPECT_TRUE(x.held == x.booked && x.booked > 0);
  }

  // Runtime LoRA on a rank.
  for (const char* key : {"lora", "lora_all"}) {
    if (!G.man.as_object().contains(key)) {
      std::printf("  [skip] the wide golden carries no '%s' adapter\n", key);
      continue;
    }
    const FlexData lo = at_(G.man, key);
    const std::vector<IG::LoraSpec> specs{
        {(G.dir / std::string(at_(lo, "file").as_string(""))).string(),
         1.0f}};
    const std::string k = key;
    const std::vector<float> lw =
        read_raw_<float>(file_(G.dir, G.man, (k + "_out32").c_str()));
    const std::vector<float> l16 =
        read_raw_<float>(file_(G.dir, G.man, (k + "_out16").c_str()));
    int bound = 0;
    std::vector<float> lu;
    {
      auto m = IG::load(ckpt, mc, cfg, false, specs);
      IG_REQUIRE(m != nullptr);
      bound = m->lora_modules(0);
      lu = run_(m.get(), mc, G, false).out;
    }
    IG_REQUIRE(!lu.empty());
    IgSplit x;
    IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, 2, false, 0, &x, specs));
    check(key, x, lu, lw, 1.25 * rel_l2_(l16, lw), exchanges(0));
    std::printf("[ideogram46_dit]   %d modules bound on rank 0 (unsplit "
                "%d); the adapter moves the split %.4f from its base\n",
                x.lora, bound, rel_l2_(x.v[0], even.v[0]));
    EXPECT_TRUE(x.lora == bound && bound > 0);
    EXPECT_TRUE(rel_l2_(x.v[0], even.v[0]) > 5.0 * bar);
    IgSplit xb;
    IG_REQUIRE(ig_split_(mc, ckpt, G, cfg, 2, false, 100, &xb, specs));
    check((k + ", banded").c_str(), xb, lu, lw, 1.25 * rel_l2_(l16, lw),
          exchanges(100));
  }

  // The matrix-core tiers on a rank.
  if (!mc->supports_matrix_cores()) {
    std::printf("  [skip] no matrix cores: the int8 tiers and Sage\n");
    return;
  }
  struct Arm { const char* name; int tier; bool sage; };
  const Arm arms[] = {{"int8 accurate", 0, false},
                      {"int8 fast", 1, false},
                      {"int8 token", 2, false},
                      {"sage + int8 P*V", -1, true}};
  for (const Arm& a : arms) {
    IG::Config c = cfg;
    if (a.tier >= 0) {
      c.i8_gemm = true;
      c.i8_tier = a.tier;
    }
    c.sage.enabled = a.sage;
    c.sage.pv8 = a.sage;
    const std::vector<float> tw = unsplit(ckpt, c);
    IG_REQUIRE(!tw.empty());
    const double own = rel_l2_(tw, want);
    for (const int floor : {0, 100}) {
      IgSplit x;
      IG_REQUIRE(ig_split_(mc, ckpt, G, c, 2, false, floor, &x));
      char nm[64];
      std::snprintf(nm, sizeof(nm), "%s%s", a.name,
                    floor > 0 ? ", banded" : "");
      check(nm, x, tw, want, std::max(1.25 * bar, 1.5 * own),
            exchanges(floor));
      std::printf("[ideogram46_dit]   %d int8 GEMMs (%d fast), %d Sage "
                  "attentions; rank 0 holds %llu bytes, booked %zu\n",
                  x.i8, x.fast, x.sage, (unsigned long long)x.held,
                  x.booked);
      // Engagement where the rows clear the int8 route's floor (1024):
      // whole, every block projection; the test's bands (~145 rows) put
      // the banded GEMMs under it, dense, as in every family.
      if (a.tier >= 0 && floor == 0) { EXPECT_TRUE(x.i8 > 0); }
      if (a.tier >= 1 && floor == 0) { EXPECT_TRUE(x.fast == 7 * NL); }
      if (a.sage) { EXPECT_TRUE(x.sage == NL); }
      EXPECT_TRUE(x.held == x.booked && x.booked > 0);
    }
  }
}

// THE ANE TIERS (Config::ane_ffn / ane_qkv), on the release's own blocks:
// the `real` golden's checkpoint (blocks 0, 1, 16, 33 at the release's
// widths), or VPIPE_IDEOGRAM46_ANE_DIT (e.g. the release's transformer/).
// A 1024^2 picture's 4096 image rows and a 64-token prompt: past one
// 2048-row chunk, which the tier needs to split anything (a geometry under
// it declines and passes having run nothing -- hence ENGAGED first).
// Random inputs: the ANE's rows against the GPU's, not against a
// reference. Streamed with nothing kept by default (VPIPE_IDEOGRAM46_ANE_
// STREAM=0 preloads), so the stager reads its weights out of the slots.
// Arms: GPU-only, ff, ff + q/k/v (each split counted), the int8 modules
// rotated and plain, the GPU fallback forced on the first split and on a
// pinned share's second chunk, the FLOPs the two engines account, and a
// rank-8 adapter on q / k / v / w1 / w3 / w2 that must reach the ANE's
// rows. VPIPE_IDEOGRAM46_ANE_BENCH=<reps> times the three arms.
TEST(ideogram46_dit, ane_tiers_rows_are_right)
{
  namespace pf = vpipe::perf_flops;
  std::string dir;
  if (const char* e = std::getenv("VPIPE_IDEOGRAM46_ANE_DIT")) {
    dir = e;
  } else if (!golden_dir_().empty() &&
             fs::exists(golden_dir_() / "real" / "config.json")) {
    dir = (golden_dir_() / "real").string();
  }
  if (dir.empty()) {
    std::printf("  [skip] no release blocks (VPIPE_IDEOGRAM46_GOLDEN with "
                "its `real` checkpoint, or VPIPE_IDEOGRAM46_ANE_DIT)\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MetalIdeogram46Transformer::Config cfg;
  IG_REQUIRE(MetalIdeogram46Transformer::Config::read_dims(dir, &cfg));
  auto envi = [](const char* k, int d) {
    const char* v = std::getenv(k);
    return (v != nullptr && *v != '\0') ? std::atoi(v) : d;
  };
  const int px = envi("VPIPE_IDEOGRAM46_ANE_PX", 1024);
  const bool stream = envi("VPIPE_IDEOGRAM46_ANE_STREAM", 1) != 0;
  const int reps = envi("VPIPE_IDEOGRAM46_ANE_BENCH", 0);
  const int grid = px / ig::kTokenPixels;
  ig::Layout lay;
  std::string lerr;
  IG_REQUIRE(ig::build_layout(64, {}, grid, grid, &lay, &lerr));
  auto rnd = [&](std::size_t n, unsigned seed, float amp) {
    SharedBuffer b = mc->make_shared_buffer(n * 2);
    if (b.empty()) { return b; }
    auto* d = static_cast<std::uint16_t*>(b.contents());
    unsigned st = seed;
    for (std::size_t i = 0; i < n; ++i) {
      st = st * 1664525u + 1013904223u;
      d[i] = bf16_(((float)((st >> 8) & 0xffff) / 32768.0f - 1.0f) * amp);
    }
    return b;
  };
  const SharedBuffer llm =
      rnd((std::size_t)lay.text * cfg.llm_dim, 31u, 2.0f);
  const SharedBuffer img =
      rnd((std::size_t)lay.img_rows() * cfg.in_channels, 32u, 1.0f);
  IG_REQUIRE(!llm.empty() && !img.empty());
  MetalIdeogram46Transformer::Request req;
  req.llm = &llm;
  req.img = &img;
  req.layout = &lay;
  req.t = 0.6f;

  enum Arm { kGpu, kFf, kQkv, kArms };
  const char* const kName[kArms] = {"GPU-only", "ANE ff", "ANE ff+qkv"};
  auto load = [&](const MetalIdeogram46Transformer::Config& c,
                  const std::vector<MetalIdeogram46Transformer::LoraSpec>&
                      lo) {
    auto m = MetalIdeogram46Transformer::load(dir, mc, c, stream, lo);
    // A streamed stack admits nothing until a reserve is DECLARED; 1 TB
    // keeps every block on the read path, in every arm.
    if (m != nullptr && stream) {
      m->set_residency_reserve((std::size_t)1 << 40);
      m->set_residency_schedule(reps + 2);
    }
    return m;
  };
  auto make = [&](int arm,
                  const std::vector<MetalIdeogram46Transformer::LoraSpec>&
                      lo,
                  bool int8 = false, bool plain = false) {
    MetalIdeogram46Transformer::Config c = cfg;
    c.ane_ffn = arm != kGpu;
    c.ane_qkv = arm == kQkv;
    c.ane_int8 = int8;
    c.ane_int8_plain = int8 && plain;
    return load(c, lo);
  };
  const std::size_t n = (std::size_t)lay.img_rows() * cfg.in_channels;
  auto fwd = [&](MetalIdeogram46Transformer* m, std::vector<float>* out) {
    std::string ferr;
    const SharedBuffer o = m->forward(req, &ferr);
    if (o.empty() || o.byte_size() < n * 2) {
      std::printf("[ideogram46_dit] forward failed: %s\n", ferr.c_str());
      return false;
    }
    if (out != nullptr) {
      const auto* d = static_cast<const std::uint16_t*>(o.contents());
      out->resize(n);
      for (std::size_t i = 0; i < n; ++i) { (*out)[i] = f32_(d[i]); }
    }
    return true;
  };
  auto finite = [](const std::vector<float>& v) {
    for (float f : v) {
      if (!std::isfinite(f)) { return false; }
    }
    return !v.empty();
  };

  std::vector<float> out[kArms];
  std::uint64_t gpu_count[kArms] = {};
  std::uint64_t ane_credit[kArms] = {};
  {
    std::unique_ptr<MetalIdeogram46Transformer> m[kArms];
    for (int a = 0; a < kArms; ++a) {
      m[a] = make(a, {});
      IG_REQUIRE(m[a] != nullptr);
      const pf::Totals a0 = pf::totals(pf::kAne);
      const std::uint64_t g0 = m[a]->gpu_flops().flushed();
      IG_REQUIRE(fwd(m[a].get(), &out[a]));
      gpu_count[a] = m[a]->gpu_flops().flushed() - g0;
      ane_credit[a] = pf::totals(pf::kAne).flops - a0.flops;
      IG_REQUIRE(finite(out[a]));
    }
    // Asked AFTER the forward: the modules are built at the first one,
    // when the row count is known.
    EXPECT_TRUE(!m[kGpu]->ane_attempted() && !m[kGpu]->ane_armed());
    EXPECT_TRUE(!m[kFf]->ane_qkv_armed());
    if (!m[kFf]->ane_armed()) {
      // No ANE on this box, or the module would not compile: the tier
      // declining is a valid outcome, and not one to measure.
      std::printf("[ideogram46_dit] ANE did not arm at %dx%d -- "
                  "SKIPPED\n", px, px);
      return;
    }
    EXPECT_TRUE(m[kQkv]->ane_armed() && m[kQkv]->ane_qkv_armed());
    // ENGAGED: every block split (or probed, which runs the GPU alone).
    std::printf("[ideogram46_dit] %d rows, %d blocks%s: blocks split ff "
                "%d, ff+qkv %d / %d\n", lay.rows(), cfg.n_layers,
                stream ? " streamed" : "", m[kFf]->ane_splits(),
                m[kQkv]->ane_splits(), m[kQkv]->ane_qkv_splits());
    EXPECT_TRUE(m[kFf]->ane_splits() > 0);
    EXPECT_TRUE(m[kQkv]->ane_splits() > 0 && m[kQkv]->ane_qkv_splits() > 0);
    const double r_ff = rel_l2_(out[kFf], out[kGpu]);
    const double r_qkv = rel_l2_(out[kQkv], out[kGpu]);
    std::printf("[ideogram46_dit] ANE split vs GPU-only at %dx%d: rel-L2 "
                "%.4e ff, %.4e ff+qkv\n", px, px, r_ff, r_qkv);
    EXPECT_TRUE(r_ff < 0.05);
    EXPECT_TRUE(r_qkv < 0.05);
    // THE FLOPs: the GPU counts only its own rows, the ANE credits its
    // own (perf_flops::kAne), and the two add up to the GPU-only forward
    // -- a predict retried for fp16 headroom credits again, so at least.
    for (int a : {kFf, kQkv}) {
      std::printf("[ideogram46_dit] %s: GPU counted %.4f GFLOP + ANE "
                  "credited %.4f against GPU-only %.4f\n", kName[a],
                  gpu_count[a] / 1e9, ane_credit[a] / 1e9,
                  gpu_count[kGpu] / 1e9);
      EXPECT_TRUE(ane_credit[a] > 0);
      EXPECT_TRUE(gpu_count[a] < gpu_count[kGpu]);
      EXPECT_TRUE(gpu_count[a] + ane_credit[a] >= gpu_count[kGpu]);
    }

    // INT8 MODULES, rotated and plain: ENGAGED first -- a module that
    // cannot take it builds fp16 and would pass as itself -- then a gross
    // bar (plain is lossier).
    if (ane_int8_env_free()) {
      EXPECT_TRUE(m[kQkv]->ane_int8_modules() == 0);
    }
    for (const bool plain : {false, true}) {
      auto m8 = make(kQkv, {}, /*int8=*/true, plain);
      IG_REQUIRE(m8 != nullptr);
      std::vector<float> o8;
      IG_REQUIRE(fwd(m8.get(), &o8));
      const int n8 = m8->ane_int8_modules(plain);
      const double r8 = rel_l2_(o8, out[kGpu]);
      std::printf("[ideogram46_dit] ANE ff+qkv in %s int8 (%d of 2 "
                  "modules): rel-L2 %.4e against GPU-only (fp16 %.4e)\n",
                  plain ? "unrotated" : "rotated", n8, r8, r_qkv);
      if (ane_int8_expected()) {
        EXPECT_TRUE(n8 == 2 && m8->ane_int8_modules(!plain) == 0);
        EXPECT_TRUE(r8 < (plain ? 0.10 : 0.05));
      }
    }

    // THE GPU FALLBACK, forced (VPIPE_ANE_FAIL, read as the first forward
    // builds the tiers), both tiers at once. The FIRST split losing every
    // ANE row leaves the whole forward the GPU's -- matching the GPU arm
    // far closer than any split, which proves no later block split again.
    // A PINNED whole share losing only its SECOND chunk keeps the first
    // chunk's ANE rows and recomputes the rest.
    auto failing = [&](const char* spec, float rows,
                       std::vector<float>* outv, bool* latched) {
      MetalIdeogram46Transformer::Config c = cfg;
      c.ane_ffn = true;
      c.ane_qkv = true;
      c.ane_rows = rows;
      auto mf = load(c, {});
      if (!mf) { return false; }
      setenv("VPIPE_ANE_FAIL", spec, 1);
      const bool ok = fwd(mf.get(), outv);
      unsetenv("VPIPE_ANE_FAIL");
      *latched = mf->ane_gpu_only() && mf->ane_qkv_gpu_only();
      return ok;
    };
    std::vector<float> f0, f1;
    bool l0 = false, l1 = false;
    IG_REQUIRE(failing("0:0", 0.0f, &f0, &l0));
    IG_REQUIRE(failing("0:1", 1.0f, &f1, &l1));
    const double r_f0 = rel_l2_(f0, out[kGpu]);
    const double r_f1 = rel_l2_(f1, out[kGpu]);
    std::printf("[ideogram46_dit] ANE rows lost -> GPU: rel-L2 %.4e (first "
                "split, every row), %.4e (second chunk of a pinned share) "
                "against GPU-only\n", r_f0, r_f1);
    EXPECT_TRUE(l0);               // engaged: both tiers fell back
    EXPECT_TRUE(l1);
    EXPECT_TRUE(finite(f0));
    EXPECT_TRUE(finite(f1));
    EXPECT_TRUE(r_f0 < 1e-6);      // every row the GPU's
    EXPECT_TRUE(r_f0 < 0.01 * r_qkv);
    EXPECT_TRUE(r_f1 < 0.05);      // the right rows were recomputed
    EXPECT_TRUE(r_f1 > r_f0);      // and the ANE's first chunk kept

    if (reps > 0) {
      double t[kArms] = {};
      for (int k = 0; k < reps; ++k) {
        for (int j = 0; j < kArms; ++j) {
          const int a = (j + k) % kArms;
          const auto t0 = std::chrono::steady_clock::now();
          IG_REQUIRE(fwd(m[a].get(), nullptr));
          t[a] += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0).count();
        }
      }
      std::printf("[ideogram46_dit] ANE bench %dx%d%s, %d reps rotated: "
                  "%s %.0f, %s %.0f (%.3fx), %s %.0f ms/fwd (%.3fx)\n", px,
                  px, stream ? " streamed" : "", reps, kName[kGpu],
                  t[kGpu] / reps, kName[kFf], t[kFf] / reps,
                  t[kGpu] / t[kFf], kName[kQkv], t[kQkv] / reps,
                  t[kGpu] / t[kQkv]);
    }
  }

  // ---- the adapter reaches the ANE's rows ---------------------------
  // A synthetic rank-8 adapter on the six projections the tiers stage:
  // the ANE arm must move by what the GPU arm moves, and land on it.
  const int H = cfg.hidden, HI = cfg.n_heads * cfg.head_dim, F = cfg.ffn;
  const int RK = 8;
  unsigned st = 0x5eedu;
  auto fill = [&](std::size_t cnt, float amp) {
    std::vector<std::uint8_t> v(cnt * 2);
    auto* d = reinterpret_cast<std::uint16_t*>(v.data());
    for (std::size_t i = 0; i < cnt; ++i) {
      st = st * 1664525u + 1013904223u;
      d[i] = bf16_(((float)((st >> 8) & 0xffff) / 32768.0f - 1.0f) * amp);
    }
    return v;
  };
  // The effect scales with amp^2: too small and a missing adapter and a
  // present one read alike under the tiers' own rounding.
  const float kAmp = 0.13f;
  std::vector<StTensor> ts;
  for (int i = 0; i < cfg.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    struct M { const char* name; int n, k; };
    const M mods[] = {{"attention.to_q", HI, H}, {"attention.to_k", HI, H},
                      {"attention.to_v", HI, H}, {"feed_forward.w1", F, H},
                      {"feed_forward.w3", F, H}, {"feed_forward.w2", H, F}};
    for (const M& mo : mods) {
      ts.push_back({p + mo.name + ".lora_A.weight", "BF16",
                    {RK, mo.k}, fill((std::size_t)RK * mo.k, kAmp)});
      ts.push_back({p + mo.name + ".lora_B.weight", "BF16",
                    {mo.n, RK}, fill((std::size_t)mo.n * RK, kAmp)});
    }
  }
  const fs::path lp =
      fs::temp_directory_path() / "ideogram46_ane_lora.safetensors";
  IG_REQUIRE(write_st_(lp, ts));
  const std::vector<MetalIdeogram46Transformer::LoraSpec> lo = {
      {lp.string(), 1.0f}};
  std::vector<float> gl, al;
  int bound = 0;
  {
    auto m = make(kGpu, lo);
    IG_REQUIRE(m != nullptr);
    bound = m->lora_modules(0);
    IG_REQUIRE(fwd(m.get(), &gl));
  }
  {
    auto m = make(kQkv, lo);
    IG_REQUIRE(m != nullptr);
    IG_REQUIRE(fwd(m.get(), &al));
    EXPECT_TRUE(m->ane_armed() && m->ane_qkv_armed());
    EXPECT_TRUE(m->ane_splits() > 0 && m->ane_qkv_splits() > 0);
  }
  std::error_code ec;
  fs::remove(lp, ec);
  const double moved = rel_l2_(gl, out[kGpu]);
  const double r_lora = rel_l2_(al, gl);
  std::printf("[ideogram46_dit] adapter (%d modules): moves GPU-only by "
              "%.4e; ANE ff+qkv with it vs GPU-only with it %.4e\n", bound,
              moved, r_lora);
  EXPECT_TRUE(bound == 6 * cfg.n_layers);
  EXPECT_TRUE(moved > 0.12);
  EXPECT_TRUE(r_lora < 0.06);
}
