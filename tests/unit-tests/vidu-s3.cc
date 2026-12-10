// Vidu-S3 Pro's backbone (generative-models/vidu-s3/) against an fp32
// RESTATEMENT of the release's engine (tools/dump_vidu_s3_golden.py, the
// release's transformer read as data), on real blocks of the checkpoint:
// the avatar loop's prefill and nine chunks of three evaluations -- the
// first committed by the clean re-run while the history is inside the
// sink, the rest by their last evaluation, past the cache (sink 4, cache
// 19) from the ninth -- every forward with the history, the caption's and
// the reference's keys and values the run keeps. The routed experts take the
// fp32 run's picks (a test seam), so the bar -- the restatement's own bf16
// run held to the same picks -- is its roundings alone.
//
// And the editing loop: the static conditions (caption, two references
// of different shapes), nine chunks of a frame -- the first evaluation
// with its source frame, the second reusing the source's keys and
// committing -- so the history wraps past the cache (sink 1, cache 7) and
// the window's positions are re-rotated every forward.
//
// Env: VPIPE_VIDU_S3_TEST_MODEL_PATH (the GensPI/Vidu-S3 repository root)
// and VPIPE_VIDU_S3_GOLDEN (the dumper's output root; avatar-l0128 is
// `avatar --layers 0,1,28 --grid 8` (9 chunks), editing-l0128 `editing
// --layers 0,1,28 --grid 8`). Either unset: the test skips.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/vidu-s3/metal-vidu-s3-backbone.h"
#include "generative-models/vidu-s3/metal-vidu-s3-refiner.h"
#include "generative-models/vidu-s3/metal-vidu-s3-text.h"
#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"
#include "generative-models/vidu-s3/vidu-s3-audio.h"
#include "generative-models/vidu-s3/vidu-s3-media.h"
#include "generative-models/vidu-s3/vidu-s3-pipeline.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#pragma clang fp contract(off)

using namespace vpipe;
using genai::MetalViduS3Backbone;
using metal_compute::MetalCompute;
namespace fs = std::filesystem;

namespace {

const char*
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

bool
read_f32_(const fs::path& p, std::vector<float>* out)
{
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { return false; }
  const std::streamsize n = f.tellg();
  f.seekg(0);
  out->resize((std::size_t)n / 4);
  f.read(reinterpret_cast<char*>(out->data()), n);
  return (bool)f;
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& b)
{
  if (a.size() != b.size()) { return 1e9; }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct Golden {
  fs::path dir;
  FlexData meta;
  std::vector<int> layers;
  int gh = 0, gw = 0, caption = 0, audio_tokens = 0, chunks = 0;
  std::vector<float> times;
};

// THE FLOP METER: the GPU total the meter was credited since `meter0`
// moved by exactly `counted` (a model's flops_counted() across the work).
// A buffer's completion handler runs just after the wait that saw it, so
// the last credits get a moment to land.
std::uint64_t
meter_now_()
{
  return perf_flops::totals(perf_flops::kGpu).flops;
}

bool
meter_saw_(const char* what, std::uint64_t meter0, std::uint64_t counted)
{
  std::uint64_t got = 0;
  for (int i = 0; i < 400; ++i) {
    got = meter_now_() - meter0;
    if (got == counted) { break; }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  std::printf("[vidu_s3] %s: counted %.4f GFLOP, the meter credited %.4f\n",
              what, counted * 1e-9, got * 1e-9);
  return counted > 0 && got == counted;
}

bool
golden_(const fs::path& dir, Golden* g)
{
  std::ifstream f(dir / "meta.json");
  if (!f) { return false; }
  g->dir = dir;
  g->meta = FlexData::from_json(f);
  if (!g->meta.is_object()) { return false; }
  const auto o = g->meta.as_object();
  // Each value bound before its view is taken (a view of a temporary
  // dangles).
  const FlexData layers = o.at("layers");
  for (const auto& v : layers.as_array()) {
    g->layers.push_back((int)v.as_int());
  }
  const FlexData grid = o.at("grid");
  const auto ga = grid.as_array();
  g->gh = (int)ga.at(0).as_int();
  g->gw = (int)ga.at(1).as_int();
  g->caption = (int)o.at("caption").as_int();
  if (o.contains("audio_tokens")) {
    g->audio_tokens = (int)o.at("audio_tokens").as_int();
  }
  g->chunks = (int)o.at("chunks").as_int();
  const FlexData times = o.at("times");
  for (const auto& v : times.as_array()) {
    g->times.push_back((float)v.as_real());
  }
  return true;
}

}  // namespace

namespace {

// An arm of the golden tests: what it runs, and what it saw.
struct Arm {
  bool mini = false;  // Avatar / Editing Mini (their own goldens)
  bool nax = true;    // the int8 GEMMs' matrix-core twins, where there are
  int sage = 0;       // SageAttention: 1 the QK, 2 the P*V too
  genai::sol::Config sol;   // the backbones' (and refiners') Sol-Attn
  bool sol_route_commits = false;
  bool sol_exact_reference = true;   // the refiners' clean frames
  double bar = 1.25;  // the worst ratio to the reference's bf16 allowed
  // Out: every vector checked, in order, and the engagement counters.
  std::vector<std::vector<float>> seen;
  std::vector<double> ref_d;   // each one's reference bf16 distance
  long nax_gemms = 0, int8_attn = 0;
  MetalViduS3Backbone::SolStats sol_stats;
  double worst = 0.0;
  bool skipped = false;
  // A RANK of a split (tensor parallel): its share and its clip's
  // channel, and the device it runs on (else a session of its own).
  // Out: each seen vector's name (a block's keys are the rank's heads
  // alone), the exchanges it made, and its run's scratch and keys held
  // against what its share books.
  genai::TpShare tp;
  std::shared_ptr<genai::TpChannel> ch;
  MetalCompute* mc = nullptr;
  // A rank ALONE on its device (its peer a stand-in that answers zeros):
  // its numbers are not the model's, but its device growth is its own.
  bool alone = false;
  std::vector<std::string> names;
  long exchanges = 0;
  std::uint64_t run_held = 0, run_booked = 0;
};

// The columns [c0, c1) of every row of an [rows, ld] matrix: a rank's
// heads of a golden's keys.
std::vector<float>
cols_(const std::vector<float>& v, std::size_t ld, std::size_t c0,
      std::size_t c1)
{
  const std::size_t rows = ld > 0 ? v.size() / ld : 0;
  std::vector<float> o(rows * (c1 - c0));
  for (std::size_t r = 0; r < rows; ++r) {
    std::memcpy(&o[r * (c1 - c0)], &v[r * ld + c0], (c1 - c0) * 4);
  }
  return o;
}

// A failed requirement ends the helper with false (minitest's macros need
// a test's own scope).
#define VIDU_REQUIRE(c)                                                    \
  if (!(c)) {                                                              \
    std::printf("[vidu_s3] FAILED: %s (line %d)\n", #c, __LINE__);        \
    return false;                                                          \
  }

bool
avatar_case_(Arm* arm)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_VIDU_S3_GOLDEN unset: skipped\n");
    arm->skipped = true;
    return true;
  }
  Golden g;
  VIDU_REQUIRE(golden_(fs::path(gold) /
                           (arm->mini ? "mini-avatar-l0123" : "avatar-l0128"),
                       &g));
  if (g.layers.empty()) {
    arm->skipped = true;
    return true;
  }
  const std::string dir =
      (fs::path(root) / (arm->mini ? "avatar-mini" : "avatar-pro") /
       "backbone" / "quantized").string();
  genai::vidu_s3::Config cfg;
  std::string err;
  VIDU_REQUIRE(genai::vidu_s3::config_from_dir(dir, &cfg, &err));
  if (!err.empty()) {
    std::printf("[vidu_s3] %s\n", err.c_str());
    return false;
  }
  std::unique_ptr<Session> own;
  MetalCompute* mc = arm->mc;
  if (mc == nullptr) {
    own = std::make_unique<Session>();
    mc = own->metal_compute();
  }
  VIDU_REQUIRE(mc != nullptr);
  MetalViduS3Backbone::Options opt;
  opt.layers = g.layers;
  opt.times = g.times;
  opt.matrix_cores = arm->nax;
  opt.sage = arm->sage;
  opt.sol = arm->sol;
  opt.sol_route_commits = arm->sol_route_commits;
  opt.tp = arm->tp;
  auto m = MetalViduS3Backbone::load(genai::WeightSet::open(dir, nullptr),
                                     mc, cfg, opt, &err);
  if (!m) { std::printf("[vidu_s3] load: %s\n", err.c_str()); }
  VIDU_REQUIRE(m != nullptr);
  std::printf("[vidu_s3] %zu blocks, %.1f MB held\n", g.layers.size(),
              (double)m->resident_bytes() / 1e6);
  if (arm->tp.active()) {
    VIDU_REQUIRE(m->begin_tp_generation(arm->ch, {}, 0, &err));
  }
  // A rank's keys: its heads' columns of the golden's.
  const genai::vidu_s3::TpCut& cut = m->tp_cut();
  auto heads_of = [&](const std::vector<float>& v) {
    return cut.active
               ? cols_(v, (std::size_t)cfg.hidden, (std::size_t)cut.h0 * 128,
                       (std::size_t)cut.h1 * 128)
               : v;
  };

  // The AdaLN tables and the final scale (host f32 against the
  // restatement's f32 ops: a few ulps).
  double worst_mod = 0.0;
  for (std::size_t i = 0; i < g.layers.size(); ++i) {
    for (const char s : {'x', 'c', 'a'}) {
      std::vector<float> ref;
      const std::string nm =
          "mod_" + std::to_string(i) + "_" + std::string(1, s) +
          "_fp32.bin";
      VIDU_REQUIRE(read_f32_(g.dir / nm, &ref));
      worst_mod = std::max(worst_mod, rel_l2_(m->mod_table((int)i, s), ref));
    }
  }
  std::vector<float> fs_ref;
  VIDU_REQUIRE(read_f32_(g.dir / "fscale_fp32.bin", &fs_ref));
  const double fs_d = rel_l2_(m->final_scale(), fs_ref);
  std::printf("[vidu_s3] AdaLN tables %.2e, final scale %.2e from fp32\n",
              worst_mod, fs_d);
  VIDU_REQUIRE(worst_mod < 1e-5);
  VIDU_REQUIRE(fs_d < 1e-5);

  VIDU_REQUIRE(cfg.mini() == arm->mini);
  // The fp32 run's picks, in call order (Mini routes nothing).
  const int nroutes = arm->mini
                          ? 0
                          : (int)g.meta.as_object().at("routes").as_int();
  std::vector<std::vector<int>> routes;
  for (int i = 0; i < nroutes; ++i) {
    std::vector<float> r;
    VIDU_REQUIRE(read_f32_(g.dir / ("routes" + std::to_string(i) + ".bin"),
                          &r));
    std::vector<int> ri(r.size());
    for (std::size_t j = 0; j < r.size(); ++j) { ri[j] = (int)r[j]; }
    routes.push_back(std::move(ri));
  }
  if (!arm->mini) { m->force_routes(routes); }

  std::vector<float> caption, head, audio;
  VIDU_REQUIRE(read_f32_(g.dir / "caption.bin", &caption));
  VIDU_REQUIRE(read_f32_(g.dir / "head.bin", &head));
  VIDU_REQUIRE(read_f32_(g.dir / "audio.bin", &audio));
  // The references: Pro's golden one picture at the latent grid, Mini's
  // two of their own grids (meta "refs").
  std::vector<std::vector<float>> rlat;
  std::vector<MetalViduS3Backbone::Input::Ref> refs;
  if (arm->mini) {
    const FlexData rg = g.meta.as_object().at("refs");
    for (const auto& r : rg.as_array()) {
      const FlexData rr = r;
      const auto a = rr.as_array();
      rlat.emplace_back();
      VIDU_REQUIRE(read_f32_(
          g.dir / ("ref" + std::to_string(refs.size()) + ".bin"),
          &rlat.back()));
      MetalViduS3Backbone::Input::Ref rf;
      rf.grid = {(int)a.at(0).as_int(), (int)a.at(1).as_int(),
                 (int)a.at(2).as_int()};
      refs.push_back(rf);
    }
  } else {
    rlat.emplace_back();
    VIDU_REQUIRE(read_f32_(g.dir / "ref.bin", &rlat.back()));
    MetalViduS3Backbone::Input::Ref rf;
    rf.grid = {1, g.gh, g.gw};
    refs.push_back(rf);
  }
  for (std::size_t i = 0; i < refs.size(); ++i) {
    refs[i].lat = rlat[i].data();
  }
  const int AC = cfg.dac_ch + cfg.speech_ch;
  const int AT = g.audio_tokens;
  // The audio tokens [a, b) of [AC, AT].
  auto audio_slice = [&](int a, int b) {
    std::vector<float> s((std::size_t)AC * (b - a));
    for (int c = 0; c < AC; ++c) {
      for (int t = a; t < b; ++t) {
        s[(std::size_t)c * (b - a) + (t - a)] =
            audio[(std::size_t)c * AT + t];
      }
    }
    return s;
  };
  auto run = m->begin();
  int nf = 0;
  bool ok = true;
  std::string worst;
  double worst_ratio = 0.0;
  // A forward's velocity against the restatement's fp32 and bf16 (a
  // block's keys, `heads`, at a rank's heads).
  auto check = [&](const std::string& name, const std::vector<float>& v,
                   bool heads = false) {
    std::vector<float> f32, b16;
    if (!read_f32_(g.dir / (name + "_fp32.bin"), &f32) ||
        !read_f32_(g.dir / (name + "_bf16.bin"), &b16)) {
      std::printf("[vidu_s3] %s: no golden\n", name.c_str());
      worst_ratio = 1e9;
      return;
    }
    if (heads) {
      f32 = heads_of(f32);
      b16 = heads_of(b16);
    }
    arm->seen.push_back(v);
    arm->names.push_back(name);
    const double ours = rel_l2_(v, f32), bar = rel_l2_(b16, f32);
    arm->ref_d.push_back(bar);
    const double ratio = ours / bar;
    std::printf("[vidu_s3] %-7s %.4f from fp32 (ref bf16 %.4f, %.2fx)\n",
                name.c_str(), ours, bar, ratio);
    if (ratio > worst_ratio) {
      worst_ratio = ratio;
      worst = name;
    }
  };
  auto fwd = [&](const std::vector<float>& video, int frames, int step,
                 const std::vector<float>& au, int atok, bool commit,
                 std::vector<float>* vel) {
    MetalViduS3Backbone::Input in;
    in.video = video.data();
    in.grid = {frames, g.gh, g.gw};
    in.step = step;
    in.audio = au.data();
    in.audio_tokens = atok;
    in.caption = caption.data();
    in.caption_tokens = g.caption;
    in.refs = refs;
    in.commit = commit;
    std::string e;
    if (!m->forward(*run, in, vel, &e)) {
      std::printf("[vidu_s3] forward %d: %s\n", nf, e.c_str());
      ok = false;
    }
  };
  {
    std::vector<float> v;
    fwd(head, 1, 0, audio_slice(0, 8), 8, true, &v);
    VIDU_REQUIRE(ok);
    check("vel0", v);
    ++nf;
  }
  // The keys each block keeps for the run: the reference's (its identity
  // row added -- too small a term for the velocities to see) and the
  // caption's.
  for (std::size_t i = 0; i < g.layers.size(); ++i) {
    const auto& RB = run->blocks[i];
    for (const char* kind : {"refk", "capk"}) {
      const metal_compute::SharedBuffer& b =
          kind[0] == 'r' ? RB.rk : RB.ck;
      std::vector<float> ours(b.byte_size() / 2);
      const auto* h = static_cast<const std::uint16_t*>(b.contents());
      for (std::size_t j = 0; j < ours.size(); ++j) {
        const std::uint32_t u = (std::uint32_t)h[j] << 16;
        std::memcpy(&ours[j], &u, 4);
      }
      check(std::string(kind) + std::to_string(i), ours, true);
    }
  }
  const std::vector<float>& T = g.times;
  const int S = (int)T.size();
  for (int c = 1; c <= g.chunks && ok; ++c) {
    std::vector<float> video;
    VIDU_REQUIRE(read_f32_(g.dir / ("noise" + std::to_string(c) + ".bin"),
                          &video));
    const std::vector<float> au = audio_slice(8 + 25 * (c - 1), 8 + 25 * c);
    const bool clean = c <= (4 - 1) / 3;
    for (int i = S - 1; i >= 1 && ok; --i) {
      const float t = T[(std::size_t)i], nt = T[(std::size_t)i - 1];
      const bool commit = nt == 0.0f && !clean;
      std::vector<float> v;
      fwd(video, 3, i, au, 25, commit, &v);
      if (!ok) { break; }
      check("vel" + std::to_string(nf), v);
      ++nf;
      const float d = (float)((double)nt - (double)t);
      for (std::size_t j = 0; j < video.size(); ++j) {
        video[j] = video[j] + d * v[j];
      }
    }
    if (clean && ok) {
      std::vector<float> v;
      fwd(video, 3, 0, au, 25, true, &v);
      check("vel" + std::to_string(nf), v);
      ++nf;
    }
    check("video" + std::to_string(c), video);
  }
  VIDU_REQUIRE(ok);
  std::printf("[vidu_s3] worst %s at %.2fx the reference's bf16\n",
              worst.c_str(), worst_ratio);
  {
    MetalViduS3Backbone::RunShape shape;
    shape.grid_h = g.gh;
    shape.grid_w = g.gw;
    shape.caption_tokens = g.caption;
    for (const auto& r : refs) { shape.ref_tokens += r.grid.tokens(); }
    arm->run_held = m->run_held(*run);
    arm->run_booked = m->run_bytes(shape);
  }
  arm->exchanges = m->tp_exchanges();
  m->end_tp_generation();
  arm->worst = worst_ratio;
  arm->nax_gemms = m->matrix_core_gemms();
  arm->int8_attn = m->int8_attentions(1) + m->int8_attentions(2);
  arm->sol_stats = m->sol_stats();
  return worst_ratio < arm->bar;
}

}  // namespace

TEST(vidu_s3, avatar_matches_reference)
{
  Arm arm;
  EXPECT_TRUE(avatar_case_(&arm));
}

namespace {

// The fp32 run's picks, in call order.
bool
read_routes_(const Golden& g, std::vector<std::vector<int>>* routes)
{
  const int n = (int)g.meta.as_object().at("routes").as_int();
  for (int i = 0; i < n; ++i) {
    std::vector<float> r;
    if (!read_f32_(g.dir / ("routes" + std::to_string(i) + ".bin"), &r)) {
      return false;
    }
    std::vector<int> ri(r.size());
    for (std::size_t j = 0; j < r.size(); ++j) { ri[j] = (int)r[j]; }
    routes->push_back(std::move(ri));
  }
  return true;
}

// A bf16 buffer's first `n` values (all of it for n 0) as f32.
std::vector<float>
bf16_values_(const metal_compute::SharedBuffer& b, std::size_t n = 0)
{
  if (n == 0) { n = b.byte_size() / 2; }
  std::vector<float> out(n);
  const auto* h = static_cast<const std::uint16_t*>(b.contents());
  for (std::size_t j = 0; j < n; ++j) {
    const std::uint32_t u = (std::uint32_t)h[j] << 16;
    std::memcpy(&out[j], &u, 4);
  }
  return out;
}

}  // namespace

namespace {

bool
editing_case_(Arm* arm)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_VIDU_S3_GOLDEN unset: skipped\n");
    arm->skipped = true;
    return true;
  }
  Golden g;
  VIDU_REQUIRE(golden_(fs::path(gold) /
                           (arm->mini ? "mini-editing-l0123"
                                      : "editing-l0128"),
                       &g));
  if (g.layers.empty()) {
    arm->skipped = true;
    return true;
  }
  const std::string dir =
      (fs::path(root) / (arm->mini ? "editing-mini" : "editing-pro") /
       "backbone" / "quantized").string();
  genai::vidu_s3::Config cfg;
  std::string err;
  VIDU_REQUIRE(genai::vidu_s3::config_from_dir(dir, &cfg, &err));
  VIDU_REQUIRE(cfg.task == "editing");
  VIDU_REQUIRE(cfg.mini() == arm->mini);
  std::unique_ptr<Session> own;
  MetalCompute* mc = arm->mc;
  if (mc == nullptr) {
    own = std::make_unique<Session>();
    mc = own->metal_compute();
  }
  VIDU_REQUIRE(mc != nullptr);
  MetalViduS3Backbone::Options opt;
  opt.layers = g.layers;
  opt.times = g.times;
  opt.matrix_cores = arm->nax;
  opt.sage = arm->sage;
  opt.sol = arm->sol;
  opt.sol_route_commits = arm->sol_route_commits;
  opt.tp = arm->tp;
  auto m = MetalViduS3Backbone::load(genai::WeightSet::open(dir, nullptr),
                                     mc, cfg, opt, &err);
  if (!m) { std::printf("[vidu_s3] load: %s\n", err.c_str()); }
  VIDU_REQUIRE(m != nullptr);
  VIDU_REQUIRE(m->options().sink == 1 && m->options().cache == 7);
  if (arm->tp.active()) {
    VIDU_REQUIRE(m->begin_tp_generation(arm->ch, {}, 0, &err));
  }
  // A rank's keys: its heads' columns of the golden's, HA wide.
  const genai::vidu_s3::TpCut& cut = m->tp_cut();
  const int HA = cut.active ? cut.heads() * 128 : cfg.hidden;
  auto heads_of = [&](const std::vector<float>& v) {
    return cut.active
               ? cols_(v, (std::size_t)cfg.hidden, (std::size_t)cut.h0 * 128,
                       (std::size_t)cut.h1 * 128)
               : v;
  };
  std::printf("[vidu_s3] editing: %zu blocks, %.1f MB held\n",
              g.layers.size(), (double)m->resident_bytes() / 1e6);
  double worst_mod = 0.0;
  for (std::size_t i = 0; i < g.layers.size(); ++i) {
    for (const char s : {'x', 'c'}) {
      std::vector<float> ref;
      const std::string nm =
          "mod_" + std::to_string(i) + "_" + std::string(1, s) +
          "_fp32.bin";
      VIDU_REQUIRE(read_f32_(g.dir / nm, &ref));
      worst_mod = std::max(worst_mod, rel_l2_(m->mod_table((int)i, s), ref));
    }
  }
  std::vector<float> fs_ref;
  VIDU_REQUIRE(read_f32_(g.dir / "fscale_fp32.bin", &fs_ref));
  const double fs_d = rel_l2_(m->final_scale(), fs_ref);
  std::printf("[vidu_s3] AdaLN tables %.2e, final scale %.2e from fp32\n",
              worst_mod, fs_d);
  VIDU_REQUIRE(worst_mod < 1e-5);
  VIDU_REQUIRE(fs_d < 1e-5);

  if (!arm->mini) {
    std::vector<std::vector<int>> routes;
    VIDU_REQUIRE(read_routes_(g, &routes));
    m->force_routes(routes);
  }
  std::vector<float> caption, source, ref0, ref1;
  VIDU_REQUIRE(read_f32_(g.dir / "caption.bin", &caption));
  VIDU_REQUIRE(read_f32_(g.dir / "source.bin", &source));
  VIDU_REQUIRE(read_f32_(g.dir / "ref0.bin", &ref0));
  VIDU_REQUIRE(read_f32_(g.dir / "ref1.bin", &ref1));
  const int hw = g.gh * g.gw, C = cfg.video_ch;
  // The references' grids, off the golden.
  const FlexData rg = g.meta.as_object().at("refs");
  std::vector<MetalViduS3Backbone::Input::Ref> refs;
  {
    const std::vector<float>* lat[2] = {&ref0, &ref1};
    int i = 0;
    for (const auto& r : rg.as_array()) {
      const FlexData rr = r;
      const auto a = rr.as_array();
      MetalViduS3Backbone::Input::Ref rf;
      rf.lat = lat[i++]->data();
      rf.grid = {(int)a.at(0).as_int(), (int)a.at(1).as_int(),
                 (int)a.at(2).as_int()};
      refs.push_back(rf);
    }
  }
  VIDU_REQUIRE(refs.size() == 2);
  auto run = m->begin();
  bool ok = true;
  std::string worst;
  double worst_ratio = 0.0;
  auto check = [&](const std::string& name, const std::vector<float>& v,
                   bool heads = false) {
    std::vector<float> f32, b16;
    if (!read_f32_(g.dir / (name + "_fp32.bin"), &f32) ||
        !read_f32_(g.dir / (name + "_bf16.bin"), &b16)) {
      std::printf("[vidu_s3] %s: no golden\n", name.c_str());
      worst_ratio = 1e9;
      return;
    }
    if (heads) {
      f32 = heads_of(f32);
      b16 = heads_of(b16);
    }
    arm->seen.push_back(v);
    arm->names.push_back(name);
    const double ours = rel_l2_(v, f32), bar = rel_l2_(b16, f32);
    arm->ref_d.push_back(bar);
    const double ratio = ours / bar;
    std::printf("[vidu_s3] %-7s %.4f from fp32 (ref bf16 %.4f, %.2fx)\n",
                name.c_str(), ours, bar, ratio);
    if (ratio > worst_ratio) {
      worst_ratio = ratio;
      worst = name;
    }
  };
  const std::vector<float>& T = g.times;
  const int S = (int)T.size();
  int nf = 0;
  for (int c = 0; c < g.chunks && ok; ++c) {
    std::vector<float> video;
    VIDU_REQUIRE(read_f32_(g.dir / ("noise" + std::to_string(c) + ".bin"),
                          &video));
    // The source's frame c of [C, chunks, h, w].
    std::vector<float> src((std::size_t)C * hw);
    for (int ch = 0; ch < C; ++ch) {
      std::memcpy(&src[(std::size_t)ch * hw],
                  &source[((std::size_t)ch * g.chunks + c) * hw],
                  (std::size_t)hw * 4);
    }
    for (int i = S - 1; i >= 1 && ok; --i) {
      const float t = T[(std::size_t)i], nt = T[(std::size_t)i - 1];
      MetalViduS3Backbone::Input in;
      in.video = video.data();
      in.grid = {1, g.gh, g.gw};
      in.step = i;
      in.caption = caption.data();
      in.caption_tokens = g.caption;
      in.refs = refs;
      in.source = i == S - 1 ? src.data() : nullptr;
      in.commit = nt == 0.0f;
      std::vector<float> v;
      std::string e;
      if (!m->forward(*run, in, &v, &e)) {
        std::printf("[vidu_s3] forward %d: %s\n", nf, e.c_str());
        ok = false;
        break;
      }
      check("vel" + std::to_string(nf), v);
      if (nf == 0) {
        // The keys each block keeps: the references' (rotated, then
        // turned to segment 2), the caption's, the first source's
        // (segment 1).
        for (std::size_t b = 0; b < g.layers.size(); ++b) {
          const auto& RB = run->blocks[b];
          const std::string k = std::to_string(b);
          check("refk" + k, bf16_values_(RB.rk), true);
          check("capk" + k, bf16_values_(RB.ck), true);
          check("srck" + k, bf16_values_(RB.sk, (std::size_t)hw * HA),
                true);
        }
      }
      ++nf;
      const float d = (float)((double)nt - (double)t);
      for (std::size_t j = 0; j < video.size(); ++j) {
        video[j] = video[j] + d * v[j];
      }
    }
    check("video" + std::to_string(c), video);
  }
  VIDU_REQUIRE(ok);
  VIDU_REQUIRE(run->entries.size() == 7 && run->commits == g.chunks);
  std::printf("[vidu_s3] editing worst %s at %.2fx the reference's bf16\n",
              worst.c_str(), worst_ratio);
  {
    MetalViduS3Backbone::RunShape shape;
    shape.grid_h = g.gh;
    shape.grid_w = g.gw;
    shape.caption_tokens = g.caption;
    for (const auto& r : refs) { shape.ref_tokens += r.grid.tokens(); }
    arm->run_held = m->run_held(*run);
    arm->run_booked = m->run_bytes(shape);
  }
  arm->exchanges = m->tp_exchanges();
  m->end_tp_generation();
  arm->worst = worst_ratio;
  arm->nax_gemms = m->matrix_core_gemms();
  arm->int8_attn = m->int8_attentions(1) + m->int8_attentions(2);
  arm->sol_stats = m->sol_stats();
  return worst_ratio < arm->bar;
}

}  // namespace

TEST(vidu_s3, editing_matches_reference)
{
  Arm arm;
  EXPECT_TRUE(editing_case_(&arm));
}

// Avatar / Editing Mini (24 dense blocks at 4096, W8A8, SwiGLU) against
// the dumper's `mini-avatar` / `mini-editing` restatements
// (mini-avatar-l0123 / mini-editing-l0123: --layers 0,1,23 --grid 8
// --caption 24 --chunks 9) -- every forward of the release's loop, the
// cache's fill and its first trims.
TEST(vidu_s3, mini_avatar_matches_reference)
{
  Arm arm;
  arm.mini = true;
  EXPECT_TRUE(avatar_case_(&arm));
}

TEST(vidu_s3, mini_editing_matches_reference)
{
  Arm arm;
  arm.mini = true;
  EXPECT_TRUE(editing_case_(&arm));
}

// ---- the refiner ---------------------------------------------------------
//
// Vidu-S3 Pro's refiner (generative-models/vidu-s3/metal-vidu-s3-refiner.*)
// against the dumper's `refiner` restatement (avatar-l0123 / editing-l0123:
// `refiner --task <t> --layers 0,1,23 --grid 8,12`): the AdaLN tables and
// the final scale on the host, the latent upscaler against fp32 (the bar
// its tf32 run: the release's convolutions on cuDNN), the transformer's
// velocity from the restatement's fp32 state (the bar its bf16 run), and
// a whole refine step from the low-resolution window (the bar the bf16
// transformer after the tf32 upscaler). Env as above; the refiner's
// directory is refiner/<task>/quantized under the repository root.

namespace {

struct RefinerCase {
  int T = 0, prefix = 0, sel = 0, audio = 0;
};

bool
refiner_golden_(const fs::path& dir, std::vector<int>* layers, int* gh,
                int* gw, std::vector<RefinerCase>* cases)
{
  std::ifstream f(dir / "meta.json");
  if (!f) { return false; }
  const FlexData meta = FlexData::from_json(f);
  if (!meta.is_object()) { return false; }
  const auto o = meta.as_object();
  const FlexData ls = o.at("layers");
  for (const auto& v : ls.as_array()) { layers->push_back((int)v.as_int()); }
  const FlexData grid = o.at("grid");
  const auto ga = grid.as_array();
  *gh = (int)ga.at(0).as_int();
  *gw = (int)ga.at(1).as_int();
  const FlexData cs = o.at("cases");
  for (const auto& c : cs.as_array()) {
    const FlexData cc = c;
    const auto co = cc.as_object();
    RefinerCase r;
    r.T = (int)co.at("T").as_int();
    r.prefix = (int)co.at("prefix").as_int();
    r.sel = (int)co.at("sel").as_int();
    r.audio = (int)co.at("audio").as_int();
    cases->push_back(r);
  }
  return true;
}

bool
refiner_matches_(const char* task, Arm* arm)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_VIDU_S3_GOLDEN unset: skipped\n");
    arm->skipped = true;
    return true;
  }
  const fs::path gdir =
      fs::path(gold) / (std::string("refiner-") + task);
  std::vector<int> layers;
  int gh = 0, gw = 0;
  std::vector<RefinerCase> cases;
  VIDU_REQUIRE(refiner_golden_(gdir, &layers, &gh, &gw, &cases));
  if (cases.empty()) {
    arm->skipped = true;
    return true;
  }
  const std::string dir =
      (fs::path(root) / "refiner" / task / "quantized").string();
  genai::vidu_s3::RefinerConfig cfg;
  std::string err;
  VIDU_REQUIRE(genai::vidu_s3::refiner_config_from_dir(dir, &cfg, &err));
  if (!err.empty()) {
    std::printf("[vidu_s3] %s\n", err.c_str());
    return false;
  }
  std::unique_ptr<Session> own;
  MetalCompute* mc = arm->mc;
  if (mc == nullptr) {
    own = std::make_unique<Session>();
    mc = own->metal_compute();
  }
  VIDU_REQUIRE(mc != nullptr);
  // A rank: the device and the meter are shared with its peer, so its
  // growth and credits are judged by its own figures instead -- unless
  // it runs alone.
  const bool rank = arm->tp.active();
  const bool shared = rank && !arm->alone;
  genai::MetalViduS3Refiner::Options opt;
  opt.layers = layers;
  opt.matrix_cores = arm->nax;
  opt.sage = arm->sage;
  opt.sol = arm->sol;
  opt.sol_exact_reference = arm->sol_exact_reference;
  opt.tp = arm->tp;
  // One case's step into `out` (the inputs read from the golden).
  auto step_ = [&](genai::MetalViduS3Refiner& r, std::size_t ci,
                   std::vector<float>* out) -> bool {
    const RefinerCase& c = cases[ci];
    const std::string p = "c" + std::to_string(ci) + "_";
    std::vector<float> lr, ref, noise, dac;
    VIDU_REQUIRE(read_f32_(gdir / (p + "lr.bin"), &lr));
    VIDU_REQUIRE(read_f32_(gdir / (p + "noise.bin"), &noise));
    if (c.prefix > 0) {
      VIDU_REQUIRE(read_f32_(gdir / (p + "ref.bin"), &ref));
    }
    if (c.audio > 0) {
      VIDU_REQUIRE(read_f32_(gdir / (p + "dac.bin"), &dac));
    }
    genai::MetalViduS3Refiner::Input in;
    in.lr = lr.data();
    in.T = c.T;
    in.h = gh;
    in.w = gw;
    in.prefix = c.prefix;
    in.ref = c.prefix > 0 ? ref.data() : nullptr;
    in.noise = noise.data();
    in.audio = c.audio > 0 ? dac.data() : nullptr;
    in.audio_tokens = c.audio;
    in.sel = c.sel;
    const bool rok = r.refine(in, out, &err);
    if (!rok) { std::printf("[vidu_s3] refine: %s\n", err.c_str()); }
    return rok;
  };
  // Under Sol, a throwaway model's steps first, in this session: the
  // first encode of Sol's kernels (and Sage's beside them) at a geometry
  // specializes pipelines, device memory no buffer holds and no plan books
  // (MEASURED 7.9 MB on the M5's editing refiner with Sage, its buffers
  // within 0.1 MB of the booking). The session keeps them; what the
  // model makes -- Sage's operands among it -- the measured model makes
  // again. Unsplit on a rank: it only builds the pipelines, and a rank's
  // refine needs a clip's channel its peer would have to pair.
  if (arm->sol.enabled) {
    genai::MetalViduS3Refiner::Options wopt = opt;
    wopt.tp = genai::TpShare{};
    auto w = genai::MetalViduS3Refiner::load(
        genai::WeightSet::open(dir, nullptr), mc, cfg, wopt, &err);
    VIDU_REQUIRE(w != nullptr);
    w->reserve_scratch(gh, gw);
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
      std::vector<float> out;
      VIDU_REQUIRE(step_(*w, ci, &out));
    }
  }
  auto m = genai::MetalViduS3Refiner::load(
      genai::WeightSet::open(dir, nullptr), mc, cfg, opt, &err);
  if (!m) { std::printf("[vidu_s3] load: %s\n", err.c_str()); }
  VIDU_REQUIRE(m != nullptr);
  std::printf("[vidu_s3] refiner %s: %zu blocks, %.1f MB held\n", task,
              layers.size(), (double)m->resident_bytes() / 1e6);
  if (rank) {
    VIDU_REQUIRE(m->begin_tp_generation(arm->ch, {}, 0, &err));
  }
  // Its scratch reserved at the golden grid's widest window, as the stage
  // books it (SageAttention's operands too; a rank's exchanges).
  const std::uint64_t booked = genai::MetalViduS3Refiner::run_bytes(
      cfg, gh, gw, arm->sage, arm->sol, m->tp_cut());
  const std::size_t base = mc->memory_budget_settled().allocated;
  const std::size_t base_live =
      metal_compute::shared_buffer_memory_stats().live_bytes;
  m->reserve_scratch(gh, gw);
  std::size_t grew_step = 0, grew_live = 0;

  // The tables (host f32 against the restatement's f32: a few ulps).
  double worst_mod = 0.0;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    for (const char s : {'x', 'a'}) {
      if (s == 'a' && !cfg.avatar()) { continue; }
      std::vector<float> ref;
      const std::string nm = std::string(1, s) + "mod_" +
                             std::to_string(i) + "_fp32.bin";
      VIDU_REQUIRE(read_f32_(gdir / nm, &ref));
      worst_mod =
          std::max(worst_mod, rel_l2_(m->mod_table((int)i, s), ref));
    }
  }
  std::vector<float> fs_ref;
  VIDU_REQUIRE(read_f32_(gdir / "fscale_fp32.bin", &fs_ref));
  const double fs_d = rel_l2_(m->final_scale(), fs_ref);
  std::printf("[vidu_s3] tables %.2e, final scale %.2e from fp32\n",
              worst_mod, fs_d);
  VIDU_REQUIRE(worst_mod < 1e-5 && fs_d < 1e-5);

  double worst_ratio = 0.0;
  std::string worst;
  auto bar = [&](const std::string& name, const std::vector<float>& v,
                 const std::string& ref_name, const std::string& bar_name,
                 double* ratio_out) {
    std::vector<float> f32, b;
    if (!read_f32_(gdir / ref_name, &f32) ||
        !read_f32_(gdir / bar_name, &b)) {
      std::printf("[vidu_s3] %s: no golden\n", name.c_str());
      worst_ratio = 1e9;
      return;
    }
    arm->seen.push_back(v);
    arm->names.push_back(name);
    const double ours = rel_l2_(v, f32), lim = rel_l2_(b, f32);
    arm->ref_d.push_back(lim);
    const double ratio = ours / lim;
    std::printf("[vidu_s3] %-8s %.3e from fp32 (bar %.3e, %.2fx)\n",
                name.c_str(), ours, lim, ratio);
    if (ratio > worst_ratio) {
      worst_ratio = ratio;
      worst = name;
    }
    if (ratio_out != nullptr) { *ratio_out = ratio; }
  };
  // Two passes: every case's whole step first, so the growth measured is
  // the stage's path alone; then the upscaler and the transformer seams
  // (velocity() has an input slot of its own, which no plan books).
  int regrown_step = 0;
  // The FLOP meter over the whole steps: credited exactly what the model
  // counted (with Sol, its first forward's routed attention at its end).
  const std::uint64_t meter0 = meter_now_();
  const std::uint64_t c0 = m->flops_counted();
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1 && !shared) {
      VIDU_REQUIRE(meter_saw_(task, meter0, m->flops_counted() - c0));
    }
    if (pass == 1) {
      arm->run_held = m->scratch_bytes();
      arm->run_booked = booked;
    }
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
      const RefinerCase& c = cases[ci];
      const std::string p = "c" + std::to_string(ci) + "_";
      std::vector<float> lr, ref, noise, dac, state;
      VIDU_REQUIRE(read_f32_(gdir / (p + "lr.bin"), &lr));
      VIDU_REQUIRE(read_f32_(gdir / (p + "noise.bin"), &noise));
      VIDU_REQUIRE(read_f32_(gdir / (p + "state_fp32.bin"), &state));
      if (c.prefix > 0) {
        VIDU_REQUIRE(read_f32_(gdir / (p + "ref.bin"), &ref));
      }
      if (c.audio > 0) {
        VIDU_REQUIRE(read_f32_(gdir / (p + "dac.bin"), &dac));
      }
      if (pass == 0) {
        genai::MetalViduS3Refiner::Input in;
        in.lr = lr.data();
        in.T = c.T;
        in.h = gh;
        in.w = gw;
        in.prefix = c.prefix;
        in.ref = c.prefix > 0 ? ref.data() : nullptr;
        in.noise = noise.data();
        in.audio = c.audio > 0 ? dac.data() : nullptr;
        in.audio_tokens = c.audio;
        in.sel = c.sel;
        std::vector<float> out;
        const bool rok = m->refine(in, &out, &err);
        if (!rok) { std::printf("[vidu_s3] refine: %s\n", err.c_str()); }
        VIDU_REQUIRE(rok);
        bar(p + "out", out, p + "out_fp32.bin", p + "out_bf16.bin",
            nullptr);
        const std::size_t now = mc->memory_budget().allocated;
        grew_step = std::max(grew_step, now > base ? now - base : 0);
        const std::size_t live =
            metal_compute::shared_buffer_memory_stats().live_bytes;
        grew_live =
            std::max(grew_live, live > base_live ? live - base_live : 0);
        regrown_step = m->scratch_regrowths();
        continue;
      }
      // The upscaler alone.
      std::vector<float> up;
      VIDU_REQUIRE(m->upscale(lr.data(), c.T, gh, gw, &up, &err));
      bar(p + "up", up, p + "up_fp32.bin", p + "up_tf32.bin", nullptr);
      // The transformer from the fp32 state.
      std::vector<float> vel;
      const bool vok = m->velocity(state.data(), c.T, 2 * gh, 2 * gw,
                                   c.audio > 0 ? dac.data() : nullptr,
                                   c.audio, c.sel, &vel, &err);
      if (!vok) { std::printf("[vidu_s3] velocity: %s\n", err.c_str()); }
      VIDU_REQUIRE(vok);
      bar(p + "vel", vel, p + "vel_fp32.bin", p + "vel_bf16.bin", nullptr);
    }
  }
  std::printf("[vidu_s3] refiner %s worst %s at %.2fx its bar; scratch "
              "%.1f MB\n", task, worst.c_str(), worst_ratio,
              (double)m->scratch_bytes() / 1e6);
  std::printf("[vidu_s3] refiner %s: a step grew the device %.2f MB "
              "(buffers %.2f) against %.2f booked, %d regrown\n", task,
              grew_step / 1048576.0, grew_live / 1048576.0,
              booked / 1048576.0, regrown_step);
  VIDU_REQUIRE((shared || (grew_step <= booked && grew_live <= booked)) &&
               regrown_step == 0);
  arm->exchanges = m->tp_exchanges();
  m->end_tp_generation();
  arm->worst = worst_ratio;
  arm->nax_gemms = m->matrix_core_gemms();
  arm->int8_attn = m->int8_attentions(1) + m->int8_attentions(2);
  {
    const auto st = m->sol_stats();
    arm->sol_stats.calls = st.calls;
    arm->sol_stats.sage = st.sage;
    arm->sol_stats.kept = st.kept;
    arm->sol_stats.total = st.total;
    arm->sol_stats.sink = st.sink;
  }
  return worst_ratio < arm->bar;
}

}  // namespace

TEST(vidu_s3, avatar_refiner_matches_reference)
{
  Arm arm;
  EXPECT_TRUE(refiner_matches_("avatar", &arm));
}

TEST(vidu_s3, editing_refiner_matches_reference)
{
  Arm arm;
  EXPECT_TRUE(refiner_matches_("editing", &arm));
}

// ---- the M5's paths ---------------------------------------------------------
//
// THE MATRIX CORES: the int8 GEMMs (the backbone's W4A8, the refiner's
// W8A8) on their matrix-core twins are the simdgroup kernels BIT FOR BIT
// (one int32 sum, one fold): every vector each golden checks, compared by
// memcmp with the twins off (Options::matrix_cores), and the twins
// counted. SAGEATTENTION: the attention's int8 QK, then the P*V too, at
// the goldens' sizes (the 4096-row line lowered to 0 to reach them), held
// to a gross bar of the reference's bf16 distance -- and engaged. Env as
// the goldens'; matrix cores only.

namespace {

using CaseFn = bool (*)(Arm*);

bool
avatar_refiner_(Arm* a)
{
  return refiner_matches_("avatar", a);
}

bool
editing_refiner_(Arm* a)
{
  return refiner_matches_("editing", a);
}

bool
mini_avatar_case_(Arm* a)
{
  a->mini = true;
  return avatar_case_(a);
}

bool
mini_editing_case_(Arm* a)
{
  a->mini = true;
  return editing_case_(a);
}

struct Case {
  const char* name;
  CaseFn fn;
};

// Mini's refiners are Pro's: no cases of their own.
const Case kCases[] = {{"avatar", avatar_case_},
                       {"editing", editing_case_},
                       {"avatar refiner", avatar_refiner_},
                       {"editing refiner", editing_refiner_},
                       {"mini avatar", mini_avatar_case_},
                       {"mini editing", mini_editing_case_}};

bool
matrix_cores_here_()
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  return mc != nullptr && mc->supports_matrix_cores();
}

}  // namespace

TEST(vidu_s3, matrix_cores_are_the_simdgroup_kernels)
{
  if (!matrix_cores_here_()) {
    std::printf("[vidu_s3] no matrix cores: skipped\n");
    return;
  }
  for (const Case& c : kCases) {
    Arm on, off;
    off.nax = false;
    EXPECT_TRUE(c.fn(&on));
    EXPECT_TRUE(c.fn(&off));
    if (on.skipped || off.skipped) { continue; }
    std::size_t differ = 0;
    const bool same_count = on.seen.size() == off.seen.size();
    EXPECT_TRUE(same_count);
    for (std::size_t i = 0; same_count && i < on.seen.size(); ++i) {
      const auto& x = on.seen[i];
      const auto& y = off.seen[i];
      if (x.size() != y.size() ||
          std::memcmp(x.data(), y.data(), x.size() * 4) != 0) {
        ++differ;
      }
    }
    std::printf("[vidu_s3] %s: %zu vectors, %zu differ; %ld GEMMs on the "
                "matrix cores, %ld with them off\n", c.name,
                on.seen.size(), differ, on.nax_gemms, off.nax_gemms);
    EXPECT_TRUE(differ == 0);
    EXPECT_TRUE(on.nax_gemms > 0 && off.nax_gemms == 0);
  }
}

TEST(vidu_s3, sage_attention_stays_close)
{
  if (!matrix_cores_here_()) {
    std::printf("[vidu_s3] no matrix cores: skipped\n");
    return;
  }
  setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "0", 1);
  for (const Case& c : kCases) {
    for (const int mode : {1, 2}) {
      Arm a;
      a.sage = mode;
      a.bar = mode == 1 ? 2.0 : 3.0;
      const bool ok = c.fn(&a);
      if (a.skipped) { break; }
      std::printf("[vidu_s3] %s, sage %s: worst %.2fx the reference's "
                  "bf16, %ld int8 attentions\n", c.name,
                  mode == 1 ? "QK" : "QK + P*V", a.worst, a.int8_attn);
      EXPECT_TRUE(ok);
      EXPECT_TRUE(a.int8_attn > 0);
    }
  }
  unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS");
}

// SOL-ATTN on the backbones' attention of the video over every key, held
// three ways against the plain run of each golden (fp32's routes forced):
//   layout -- Sol loaded but routing nothing (every block dense): the keys
//     head-major and Avatar's references after the chunk. Editing's keys
//     keep their order, so its run must be the plain one BIT FOR BIT;
//     Avatar's is the same attention over the keys reordered (inside the
//     plain bar);
//   tau -inf -- every block kept: exact attention through Sol's steel
//     half, inside the plain bar, every block counted kept;
//   tau 1 -- the routing, a real approximation: fewer blocks kept than
//     offered, and a gross bar -- the goldens' tokens are noise on an
//     8 x 8 grid, whose attention is diffuse and the hardest a routing
//     can face (MEASURED on the M4 Pro: avatar 0.045 from the plain run
//     keeping 51% of key blocks, 6.1x the reference's bf16 distance;
//     editing 0.035 at 65%, 4.7x).
// THE REFINERS the same way, their video's queries over [audio | video]
// (Editing's: no audio, the keys in their order), the window's clean
// frame in the sink -- and once routed with the rest ("reference
// routed"), which reads far worse at a like share of blocks kept
// (MEASURED on the M4 Pro, avatar: tau 1 0.043 from plain keeping 50%,
// 5.4x; tau +inf 33% 12.5x; the reference routed 33% 18x; editing 3.4x /
// 7.3x / 13.6x) -- the reason refine_sol_exact_reference defaults on.
// Key blocks of 32 so that the goldens' 8 x 8 grid reaches Sol's 16-block
// floor from the first chunks. On the matrix cores the routed arm runs
// again with SageAttention's int8 on its exact half (the 4096-row line
// lowered), which must engage.
TEST(vidu_s3, sol_attention_stays_close)
{
  const bool mx = matrix_cores_here_();
  for (const Case& c : kCases) {
    const bool refiner =
        std::string(c.name).find("refiner") != std::string::npos;
    // The keys kept in the order they always were: Editing's (and its
    // refiner's, which has no audio ahead of the video).
    const bool same_order =
        std::string(c.name).find("editing") != std::string::npos;
    Arm plain;
    EXPECT_TRUE(c.fn(&plain));
    if (plain.skipped) { return; }
    // Vectors that differ from plain, and the farthest one's distance
    // from it in units of ITS reference bf16 distance from fp32 (Mini
    // Avatar's run 0.03-0.07 where Pro's run ~0.01: one bar for both).
    auto differ = [&](const Arm& a) {
      std::size_t d = 0;
      double far = 0.0;
      for (std::size_t i = 0;
           i < a.seen.size() && i < plain.seen.size(); ++i) {
        const auto& x = a.seen[i];
        const auto& y = plain.seen[i];
        if (x.size() != y.size() ||
            std::memcmp(x.data(), y.data(), x.size() * 4) != 0) {
          ++d;
        }
        if (x.size() == y.size() && i < plain.ref_d.size() &&
            plain.ref_d[i] > 0.0) {
          far = std::max(far, rel_l2_(x, y) / plain.ref_d[i]);
        }
      }
      return std::make_pair(d, far);
    };
    genai::sol::Config base;
    base.enabled = true;
    base.dense_layers = 0;
    base.key_block = 32;
    struct Run {
      const char* name;
      float tau;
      int dense_layers;
      int sage;
      double bar;
      bool route_commits = false;
      bool exact_reference = true;
    };
    std::vector<Run> runs = {{"layout", 1.0f, 1 << 20, 0, 1.25},
                             {"tau -inf", -1.0e30f, 0, 0, 1.25, true},
                             {"tau 1", 1.0f, 0, 0, 9.0},
                             {"tau 1, commits routed", 1.0f, 0, 0, 9.0,
                              true},
                             {"tau +inf", 1.0e30f, 0, 0, 1.0e9, true}};
    if (refiner) {
      // No history to commit to; the clean frames routed instead.
      runs.erase(runs.begin() + 3);
      runs.push_back({"tau 1, reference routed", 1.0f, 0, 0, 25.0, false,
                      false});
    }
    if (mx) { runs.push_back({"tau 1 + sage pv8", 1.0f, 0, 2, 10.0}); }
    long dense_commit_calls = -1;
    long long ref_sink = -1;
    for (const Run& r : runs) {
      Arm a;
      a.sol = base;
      a.sol.tau = r.tau;
      a.sol.dense_layers = r.dense_layers;
      a.sol_route_commits = r.route_commits;
      a.sol_exact_reference = r.exact_reference;
      a.sage = r.sage;
      a.bar = r.bar;
      if (r.sage > 0) { setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "0", 1); }
      const bool ok = c.fn(&a);
      unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS");
      const auto [d, far] = differ(a);
      const auto& st = a.sol_stats;
      std::printf("[vidu_s3] %s, Sol %s: worst %.2fx the reference's bf16 "
                  "(plain %.2fx); %zu of %zu vectors differ from plain "
                  "(farthest %.2fx its ref bf16); %ld Sol calls (%ld Sage), "
                  "%lld of %lld "
                  "key blocks kept (the conditioning %lld)\n", c.name,
                  r.name, a.worst, plain.worst, d, a.seen.size(), far,
                  st.calls, st.sage, st.kept, st.total, st.sink);
      EXPECT_TRUE(ok);
      EXPECT_TRUE(a.seen.size() == plain.seen.size());
      if (r.dense_layers > 1000) {
        EXPECT_TRUE(st.calls == 0);
        // Editing's keys are in the order they always were.
        if (same_order) { EXPECT_TRUE(d == 0); }
        continue;
      }
      EXPECT_TRUE(st.calls > 0);
      // Nothing routed in: what is kept is the local band and the
      // conditioning, which is exact whatever the routing says.
      if (r.tau > 1.0e20f) {
        EXPECT_TRUE(st.kept >= st.sink && st.sink > 0);
        EXPECT_TRUE(st.kept < st.total);
        continue;
      }
      if (r.tau < -1.0e20f) {
        EXPECT_TRUE(st.kept == st.total);
        // Every block exact: the layout arm's attention, through Sol's
        // steel half -- Editing's the plain run itself.
        if (same_order) { EXPECT_TRUE(d == 0); }
        EXPECT_TRUE(far < 2.5);
      } else {
        EXPECT_TRUE(st.kept < st.total);
        EXPECT_TRUE(far < r.bar);
      }
      if (r.sage > 0) { EXPECT_TRUE(st.sage > 0); }
      // The refiner's clean frames in the sink, or routed: fewer exact.
      if (refiner && r.tau == 1.0f && r.sage == 0) {
        if (r.exact_reference) {
          ref_sink = st.sink;
          EXPECT_TRUE(st.sink > 0);
        } else {
          EXPECT_TRUE(ref_sink > 0 && st.sink < ref_sink);
        }
      }
      // A committing forward runs dense unless asked: fewer calls.
      if (!refiner && r.tau == 1.0f && r.sage == 0) {
        if (!r.route_commits) {
          dense_commit_calls = st.calls;
        } else {
          EXPECT_TRUE(dense_commit_calls > 0 &&
                      dense_commit_calls < st.calls);
        }
      }
    }
  }
}

// ---- split across hosts ----------------------------------------------------
//
// A RANK PAIR (tensor parallel) IS THE WHOLE MODEL: two ranks of each
// golden case in one process, over an in-process channel, on two threads
// -- each backbone's whole loop and each refiner's steps and seams. An
// even share (16 heads a rank) on every case, an uneven one (8 / 24: a
// Pro rank takes whole quarters of the heads) on Avatar Pro, Mini Editing
// and the Avatar refiner. Every pair: its ranks' velocities, latents and
// refined windows BIT-IDENTICAL (each block's keys are a rank's own heads,
// checked against those columns of the golden's); each vector no farther
// from the unsplit model's than the reference's bf16 run is from its fp32
// -- the partials are rounded to bf16 before they are added, MAGI-2's and
// H3's exchange too -- and from fp32 within a gross bar (where the split's
// trajectory lands is a draw: Mini Editing 0.90x - 1.36x the reference's
// bf16 by the cut, 0.033 - 0.035 from unsplit either way); the exchanges
// in step; each rank's run holding no more than its share books.

namespace {

// TWO RANKS IN ONE PROCESS (tensor-parallel.h): each exchange leaves this
// rank's partial under its `seq` and takes the peer's of the same `seq`.
// A peer that never comes fails the exchange after a minute.
struct ViduPairLink {
  std::mutex              mu;
  std::condition_variable cv;
  struct Entry {
    std::vector<std::uint8_t> part[2];
    bool has[2] = {false, false};
    int  taken = 0;
  };
  std::map<std::uint64_t, Entry> at;
  std::atomic<int>               mismatched{0};
};

struct ViduPairChannel final : genai::TpChannel {
  std::shared_ptr<ViduPairLink> link;
  int                           me = 0;
  std::atomic<std::uint64_t>    next{0};
  std::atomic<int>              out_of_step{0};
  ViduPairChannel(std::shared_ptr<ViduPairLink> l, int r)
      : link(std::move(l)), me(r)
  {
  }
  bool exchange(const void* partial, void* others, std::size_t bytes,
                genai::TpDType, std::uint64_t seq, std::string* err) override
  {
    if (seq != next.fetch_add(1)) { out_of_step.fetch_add(1); }
    const auto* p = static_cast<const std::uint8_t*>(partial);
    std::unique_lock<std::mutex> lk(link->mu);
    ViduPairLink::Entry& e = link->at[seq];
    e.part[me].assign(p, p + bytes);
    e.has[me] = true;
    link->cv.notify_all();
    if (!link->cv.wait_for(lk, std::chrono::seconds(60),
                           [&]() { return e.has[1 - me]; })) {
      if (err != nullptr) { *err = "the peer never came"; }
      return false;
    }
    if (e.part[1 - me].size() != bytes) {
      link->mismatched.fetch_add(1);
      if (err != nullptr) { *err = "the ranks are out of step"; }
      return false;
    }
    std::memcpy(others, e.part[1 - me].data(), bytes);
    if (++e.taken == 2) { link->at.erase(seq); }
    return true;
  }
};

// Rank r of two over a model of `heads` heads: [0, h) / [h, heads). The
// share's ffn range follows the heads (the model reads only the heads).
genai::TpShare
vidu_share_(int r, int heads, int h)
{
  genai::TpShare s;
  s.rank = r;
  s.ranks = 2;
  s.n_heads = heads;
  s.head0 = r == 0 ? 0 : h;
  s.head1 = r == 0 ? h : heads;
  s.n_ffn = heads;
  s.ffn0 = s.head0;
  s.ffn1 = s.head1;
  // Every rank checks the others run its checkpoint (the identity the
  // generation's first exchange).
  s.extra = FlexData::make_object();
  s.extra.as_object().insert_or_assign(genai::tp_extra::kCheckpointId,
                                       FlexData::make_bool(true));
  return s;
}

// A STAND-IN PEER: every exchange answers zeros, so a rank runs alone on
// its device -- its outputs are not the model's, its memory and work are
// its share's.
struct ViduAloneChannel final : genai::TpChannel {
  std::atomic<long> exchanges{0};
  bool exchange(const void*, void* others, std::size_t bytes,
                genai::TpDType, std::uint64_t, std::string*) override
  {
    std::memset(others, 0, bytes);
    exchanges.fetch_add(1);
    return true;
  }
};

// vidu_share_ with no checkpoint check (a stand-in answers none).
genai::TpShare
vidu_alone_share_(int r, int heads, int h)
{
  genai::TpShare s = vidu_share_(r, heads, h);
  s.extra = FlexData();
  return s;
}

// A block's keys: a rank's own heads.
bool
per_rank_(const std::string& name)
{
  return name.rfind("refk", 0) == 0 || name.rfind("capk", 0) == 0 ||
         name.rfind("srck", 0) == 0;
}

}  // namespace

TEST(vidu_s3, a_split_model_is_the_unsplit_one)
{
  struct Split {
    const char* name;
    CaseFn fn;
    int h;
    bool sol = false;   // Sol-Attn at tau 1 (a head's routing its own)
    int sage = 0;       // SageAttention (matrix cores only): 2 + P*V
  };
  const Split kSplits[] = {{"avatar", avatar_case_, 16},
                           {"avatar", avatar_case_, 8},
                           {"avatar", avatar_case_, 16, true},
                           {"editing", editing_case_, 16},
                           {"mini avatar", mini_avatar_case_, 16},
                           {"mini editing", mini_editing_case_, 16},
                           {"mini editing", mini_editing_case_, 12},
                           {"avatar refiner", avatar_refiner_, 16},
                           {"avatar refiner", avatar_refiner_, 8},
                           {"avatar refiner", avatar_refiner_, 16, true},
                           {"editing refiner", editing_refiner_, 16},
                           {"avatar", avatar_case_, 16, false, 2},
                           {"mini editing", mini_editing_case_, 12, false,
                            2},
                           {"avatar refiner", avatar_refiner_, 16, false,
                            2}};
  const char* only = env_("VPIPE_VIDU_S3_TP_CASE");
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  constexpr int kHeads = 32;   // every Vidu-S3 model's
  for (const Split& c : kSplits) {
    if (only != nullptr && std::string(only) != c.name) { continue; }
    const char* hs = env_("VPIPE_VIDU_S3_TP_HEADS");
    if (hs != nullptr && std::atoi(hs) != c.h) { continue; }
    if (c.sage != 0 && !matrix_cores_here_()) { continue; }
    // Sage at the goldens' few rows: its line lowered (as
    // sage_attention_stays_close does), so the rank's int8 attention runs.
    struct SageLine {
      bool on;
      explicit SageLine(bool o) : on(o)
      {
        if (on) { setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "0", 1); }
      }
      ~SageLine()
      {
        if (on) { unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS"); }
      }
    } sage_line(c.sage != 0);
    genai::sol::Config sol;
    if (c.sol) {
      sol.enabled = true;
      sol.dense_layers = 0;
      sol.key_block = 32;
      sol.tau = 1.0f;
    }
    // Sol at tau 1 routes 5-7x the reference's bf16 distance from fp32
    // (sol_attention_stays_close holds that); here only the split's
    // distance from it is the question.
    const double arm_bar = c.sol ? 10.0 : c.sage != 0 ? 2.0 : Arm{}.bar;
    Arm whole;
    whole.mc = mc;
    whole.sol = sol;
    whole.sage = c.sage;
    whole.bar = arm_bar;
    EXPECT_TRUE(c.fn(&whole));
    if (whole.skipped) { continue; }
    auto link = std::make_shared<ViduPairLink>();
    Arm r[2];
    std::shared_ptr<ViduPairChannel> ch[2];
    for (int k = 0; k < 2; ++k) {
      ch[k] = std::make_shared<ViduPairChannel>(link, k);
      r[k].mc = mc;
      r[k].tp = vidu_share_(k, kHeads, c.h);
      r[k].ch = ch[k];
      r[k].sol = sol;
      r[k].sage = c.sage;
      r[k].bar = 1e9;   // judged below, against the unsplit case
    }
    bool ok1 = false;
    std::thread t([&]() { ok1 = c.fn(&r[1]); });
    const bool ok0 = c.fn(&r[0]);
    t.join();
    EXPECT_TRUE(ok0 && ok1);
    if (!ok0 || !ok1) { continue; }
    // The ranks' whole vectors bit for bit; their own heads' keys each
    // within the golden's bar.
    std::size_t same = 0, differ = 0, own = 0;
    const bool lined_up = r[0].names == r[1].names &&
                          r[0].names == whole.names &&
                          r[0].seen.size() == r[0].names.size() &&
                          r[1].seen.size() == r[1].names.size();
    EXPECT_TRUE(lined_up);
    for (std::size_t i = 0; lined_up && i < r[0].seen.size(); ++i) {
      if (per_rank_(r[0].names[i])) {
        ++own;
        continue;
      }
      const auto& x = r[0].seen[i];
      const auto& y = r[1].seen[i];
      if (x.size() == y.size() &&
          std::memcmp(x.data(), y.data(), x.size() * 4) == 0) {
        ++same;
      } else {
        ++differ;
      }
    }
    // The split against the unsplit model, vector by vector, each against
    // the reference's bf16 distance from fp32. A partial reaches the
    // residual as bf16(bf16(p0) + bf16(p1)) where the unsplit projection
    // rounds once (the release's own four ranks add bf16 partials too).
    // In the first forward that is all there is: held tight. Every later
    // one reads keys earlier forwards wrote (the references', the
    // history's), and the roundings compound through them as the
    // reference's own bf16 run's do (MEASURED, M5 Ultra, Mini Editing at
    // 16/16: a chunk's first step 1.15x -> 1.70x from fp32 over 8
    // chunks, the unsplit's 0.44-0.54x; 12/20 0.93x) -- a draw, held to
    // twice the reference's bf16 distance. A wrong exchange reads 37-69x.
    double fresh = 0.0, chained = 0.0;
    std::string fresh_at, chained_at;
    int outputs = 0;   // a backbone's velocities and chunks so far
    for (std::size_t i = 0; lined_up && i < r[0].seen.size(); ++i) {
      const std::string& nm = r[0].names[i];
      bool hist = false;
      if (nm.rfind("vel", 0) == 0 || nm.rfind("video", 0) == 0) {
        hist = outputs++ > 0;
      }
      if (per_rank_(nm) || i >= whole.ref_d.size()) { continue; }
      const double d =
          rel_l2_(r[0].seen[i], whole.seen[i]) / whole.ref_d[i];
      double& m = hist ? chained : fresh;
      if (d > m) {
        m = d;
        (hist ? chained_at : fresh_at) = nm;
      }
    }
    std::printf("[vidu_s3] split %s%s heads %d/%d: from the unsplit model "
                "%.2fx the reference's bf16 distance at worst in its first "
                "forward (%s), %.2fx after (%s); int8 attention calls %ld "
                "/ %ld (unsplit %ld), matrix-core GEMMs %ld / %ld\n",
                c.name, c.sol ? " + sol" : c.sage ? " + sage" : "", c.h,
                kHeads - c.h, fresh, fresh_at.c_str(), chained,
                chained_at.c_str(), r[0].int8_attn, r[1].int8_attn,
                whole.int8_attn, r[0].nax_gemms, r[1].nax_gemms);
    // From fp32 likewise a draw, either side of the unsplit one.
    const double bar = std::max(2.0, 1.25 * whole.worst);
    const double worst = std::max(r[0].worst, r[1].worst);
    const int oos = ch[0]->out_of_step.load() + ch[1]->out_of_step.load();
    std::printf("[vidu_s3] split %-15s heads %2d/%2d: %zu vectors "
                "IDENTICAL, %zu differ, %zu a rank's own keys; worst "
                "%.2fx ref bf16 (unsplit %.2fx, bar %.2f); %ld / %ld "
                "exchanges, out of step %d, mismatched %d; held %.1f / "
                "%.1f MB against %.1f / %.1f booked (unsplit %.1f / "
                "%.1f)\n",
                c.name, c.h, kHeads - c.h, same, differ, own, worst,
                whole.worst, bar, r[0].exchanges, r[1].exchanges, oos,
                link->mismatched.load(), r[0].run_held / 1048576.0,
                r[1].run_held / 1048576.0, r[0].run_booked / 1048576.0,
                r[1].run_booked / 1048576.0, whole.run_held / 1048576.0,
                whole.run_booked / 1048576.0);
    EXPECT_TRUE(differ == 0 && same > 0);
    EXPECT_TRUE(fresh > 0.0 && fresh < 1.25);
    EXPECT_TRUE(chained < 2.0);
    EXPECT_TRUE(worst < bar);
    EXPECT_TRUE(r[0].exchanges > 0 && r[0].exchanges == r[1].exchanges);
    EXPECT_TRUE(oos == 0 && link->mismatched.load() == 0);
    EXPECT_TRUE(whole.exchanges == 0);
    for (int k = 0; k < 2; ++k) {
      EXPECT_TRUE(r[k].run_held > 0 && r[k].run_held <= r[k].run_booked);
      if (c.sage != 0) { EXPECT_TRUE(r[k].int8_attn > 0); }
    }
  }
}

// ---- the video VAE ----------------------------------------------------------
//
// Wan2.2's causal encoder and the LightVAE decoder against the dumper's
// `vae` restatement (fp32 the truth, every op rounded to bf16 the bar):
// a synthetic 9-frame clip, a 5-frame pan across a photograph and one
// picture, encoded as the release streams them (a frame, then four at a
// time), and the first two clips' latents decoded a latent at a time.
// Env: VPIPE_WAN22_VAE_PATH (Wan-AI/Wan2.2-TI2V-5B's Wan2.2_VAE.pth),
// VPIPE_VIDU_S3_TEST_MODEL_PATH (for lightvae/decoder.safetensors) and
// VPIPE_VIDU_S3_GOLDEN (its vae/ directory).

namespace {

#define VIDU_REQUIRE(c)                                                    \
  if (!(c)) {                                                              \
    std::printf("[vidu_s3] FAILED: %s (line %d)\n", #c, __LINE__);        \
    return false;                                                          \
  }

struct VaeCase {
  int T = 0, H = 0, W = 0, Tz = 0;
};

// Frames [t0, t0 + n) of a planar [3, T, H, W] clip.
std::vector<float>
frames_(const std::vector<float>& clip, const VaeCase& c, int t0, int n)
{
  const std::size_t f = (std::size_t)c.H * c.W;
  std::vector<float> o((std::size_t)3 * n * f);
  for (int ch = 0; ch < 3; ++ch) {
    for (int t = 0; t < n; ++t) {
      std::memcpy(o.data() + ((std::size_t)ch * n + t) * f,
                  clip.data() + ((std::size_t)ch * c.T + t0 + t) * f,
                  f * 4);
    }
  }
  return o;
}

bool
vae_matches_()
{
  const char* enc = env_("VPIPE_WAN22_VAE_PATH");
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (enc == nullptr || root == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_WAN22_VAE_PATH / "
                "VPIPE_VIDU_S3_TEST_MODEL_PATH / VPIPE_VIDU_S3_GOLDEN "
                "unset: skipped\n");
    return true;
  }
  const fs::path gdir = fs::path(gold) / "vae";
  std::ifstream mf(gdir / "meta.json");
  VIDU_REQUIRE((bool)mf);
  const FlexData meta = FlexData::from_json(mf);
  VIDU_REQUIRE(meta.is_object());
  const FlexData cases_fd = meta.as_object().at("cases");
  std::vector<std::pair<std::string, VaeCase>> cases;
  for (const char* nm : {"v9", "p5", "i1"}) {
    const FlexData c = cases_fd.as_object().at(nm);
    const auto o = c.as_object();
    VaeCase v;
    v.T = (int)o.at("T").as_int();
    v.H = (int)o.at("H").as_int();
    v.W = (int)o.at("W").as_int();
    v.Tz = (int)o.at("Tz").as_int();
    cases.emplace_back(nm, v);
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  VIDU_REQUIRE(mc != nullptr);
  std::string err;
  const std::string dec =
      (fs::path(root) / "lightvae" / "decoder.safetensors").string();
  auto vae = genai::MetalViduS3Vae::load(genai::WeightSet::open(enc, nullptr),
                                         genai::WeightSet::open(dec, nullptr),
                                         mc, &err);
  if (!vae) { std::printf("[vidu_s3] vae load: %s\n", err.c_str()); }
  VIDU_REQUIRE(vae != nullptr);
  {
    // The plan's figure, off the files' headers, is what loaded -- each
    // half alone, and both.
    const std::uint64_t e = genai::MetalViduS3Vae::weight_bytes(enc, "");
    const std::uint64_t d = genai::MetalViduS3Vae::weight_bytes("", dec);
    const std::uint64_t both = genai::MetalViduS3Vae::weight_bytes(enc, dec);
    std::printf("[vidu_s3] vae: %.1f MB held, planned %.1f (encoder %.1f, "
                "decoder %.1f)\n", (double)vae->held_bytes() / 1e6,
                (double)both / 1e6, (double)e / 1e6, (double)d / 1e6);
    VIDU_REQUIRE(e > 0 && d > 0 && both == e + d);
    VIDU_REQUIRE(both == vae->held_bytes());
  }

  double worst = 0.0;
  auto bar = [&](const std::string& nm, const std::vector<float>& v,
                 const fs::path& f32p, const fs::path& b16p) {
    std::vector<float> f32, b16;
    if (!read_f32_(f32p, &f32) || !read_f32_(b16p, &b16)) {
      std::printf("[vidu_s3] %s: no golden\n", nm.c_str());
      worst = 1e9;
      return;
    }
    const double ours = rel_l2_(v, f32), lim = rel_l2_(b16, f32);
    std::printf("[vidu_s3] vae %-6s %.3e from fp32 (bar %.3e, %.2fx)\n",
                nm.c_str(), ours, lim, ours / lim);
    worst = std::max(worst, ours / lim);
  };

  for (const auto& [nm, c] : cases) {
    std::vector<float> clip;
    VIDU_REQUIRE(read_f32_(gdir / ("enc_" + nm + "_in.bin"), &clip));
    VIDU_REQUIRE(clip.size() == (std::size_t)3 * c.T * c.H * c.W);
    const int h = c.H / 16, w = c.W / 16, hw = h * w;
    std::vector<float> lat((std::size_t)48 * c.Tz * hw);
    std::vector<float> z((std::size_t)48 * hw), first;
    // Round 1 again, round 2 with every causal tap run (the dead leading
    // ones read zero frames: skipping them must leave the same bits).
    for (int round = 0; round < 3; ++round) {
      if (round == 2) { setenv("VPIPE_VIDU_VAE_ALL_TAPS", "1", 1); }
      VIDU_REQUIRE(vae->encode_begin(c.H, c.W, &err));
      if (round == 0) {
        const std::uint64_t planned =
            genai::MetalViduS3Vae::encode_scratch_bytes(c.H, c.W);
        std::printf("[vidu_s3] vae encode %s: scratch %.1f MB (planned "
                    "%.1f)\n", nm.c_str(),
                    (double)vae->scratch_bytes() / 1e6,
                    (double)planned / 1e6);
        VIDU_REQUIRE(vae->scratch_bytes() == planned);
      }
      int t0 = 0;
      for (int k = 0; k < c.Tz; ++k) {
        const int n = k == 0 ? 1 : 4;
        const std::vector<float> fr = frames_(clip, c, t0, n);
        const bool ok = vae->encode_chunk(fr.data(), n, z.data(), &err);
        if (!ok) { std::printf("[vidu_s3] encode: %s\n", err.c_str()); }
        VIDU_REQUIRE(ok);
        for (int ch = 0; ch < 48; ++ch) {
          std::memcpy(lat.data() + ((std::size_t)ch * c.Tz + k) * hw,
                      z.data() + (std::size_t)ch * hw, (std::size_t)hw * 4);
        }
        t0 += n;
      }
      vae->encode_end();
      unsetenv("VPIPE_VIDU_VAE_ALL_TAPS");
      if (round == 0) {
        bar("enc_" + nm, lat, gdir / ("enc_" + nm + "_fp32.bin"),
            gdir / ("enc_" + nm + "_bf16.bin"));
        first = lat;
      } else {
        // A second session starts from nothing carried: the same bits.
        const bool same =
            std::memcmp(lat.data(), first.data(), lat.size() * 4) == 0;
        std::printf("[vidu_s3] vae enc_%s %s: %s\n", nm.c_str(),
                    round == 1 ? "again" : "every tap run",
                    same ? "identical" : "DIFFERENT");
        VIDU_REQUIRE(same);
      }
    }
    if (c.T == 1) {
      VIDU_REQUIRE(vae->encode_image(clip.data(), c.H, c.W, z.data(), &err));
      bar("img_" + nm, z, gdir / ("enc_" + nm + "_fp32.bin"),
          gdir / ("enc_" + nm + "_bf16.bin"));
    }
  }

  for (const auto& [nm, c] : cases) {
    if (c.T == 1) { continue; }
    std::vector<float> zin;
    VIDU_REQUIRE(read_f32_(gdir / ("dec_" + nm + "_in.bin"), &zin));
    const int h = c.H / 16, w = c.W / 16, hw = h * w;
    const int T = 4 * c.Tz - 3;
    const std::size_t f = (std::size_t)c.H * c.W;
    std::vector<float> clip((std::size_t)3 * T * f);
    std::vector<float> z((std::size_t)48 * hw), fr((std::size_t)3 * 4 * f);
    std::vector<float> dfirst;
    for (int round = 0; round < 2; ++round) {
      if (round == 1) { setenv("VPIPE_VIDU_VAE_ALL_TAPS", "1", 1); }
      VIDU_REQUIRE(vae->decode_begin(h, w, &err));
      const std::uint64_t planned =
          genai::MetalViduS3Vae::decode_scratch_bytes(h, w);
      std::printf("[vidu_s3] vae decode %s: scratch %.1f MB (planned %.1f)\n",
                  nm.c_str(), (double)vae->scratch_bytes() / 1e6,
                  (double)planned / 1e6);
      VIDU_REQUIRE(vae->scratch_bytes() == planned);
      int t0 = 0;
      for (int k = 0; k < c.Tz; ++k) {
        for (int ch = 0; ch < 48; ++ch) {
          std::memcpy(z.data() + (std::size_t)ch * hw,
                      zin.data() + ((std::size_t)ch * c.Tz + k) * hw,
                      (std::size_t)hw * 4);
        }
        int n = 0;
        const bool ok = vae->decode_frame(z.data(), fr.data(), &n, &err);
        if (!ok) { std::printf("[vidu_s3] decode: %s\n", err.c_str()); }
        VIDU_REQUIRE(ok);
        VIDU_REQUIRE(n == (k == 0 ? 1 : 4));
        for (int ch = 0; ch < 3; ++ch) {
          std::memcpy(clip.data() + ((std::size_t)ch * T + t0) * f,
                      fr.data() + (std::size_t)ch * n * f,
                      (std::size_t)n * f * 4);
        }
        t0 += n;
      }
      vae->decode_end();
      unsetenv("VPIPE_VIDU_VAE_ALL_TAPS");
      if (round == 0) {
        bar("dec_" + nm, clip, gdir / ("dec_" + nm + "_fp32.bin"),
            gdir / ("dec_" + nm + "_bf16.bin"));
        dfirst = clip;
      } else {
        const bool same =
            std::memcmp(clip.data(), dfirst.data(), clip.size() * 4) == 0;
        std::printf("[vidu_s3] vae dec_%s every tap run: %s\n", nm.c_str(),
                    same ? "identical" : "DIFFERENT");
        VIDU_REQUIRE(same);
      }
    }
  }
  std::printf("[vidu_s3] vae worst %.2fx its bar; %lld convolutions on the "
              "matrix cores\n", worst, vae->matrix_core_convs());
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_VIDU_VAE_NO_NAX") == nullptr) {
    VIDU_REQUIRE(vae->matrix_core_convs() > 0);
  }
  return worst < 1.25;
}

#undef VIDU_REQUIRE

}  // namespace

// A RANK'S REFINE GROWS NO MORE THAN ITS SHARE BOOKS: the refiner at a
// rank's heads, alone on the device (a stand-in peer answering zeros, so
// its numbers are not the model's), a step's device growth against
// run_bytes at its cut -- its exchanges' buffers in -- and the meter's
// credits its own counts. With SageAttention on matrix cores too.
TEST(vidu_s3, a_rank_refines_in_what_it_books)
{
  struct Case {
    const char* task;
    int r, h;
    int sage;
  };
  const Case kCases[] = {{"avatar", 0, 16, 0}, {"editing", 1, 12, 0},
                         {"avatar", 1, 8, 2},  {"editing", 0, 20, 2}};
  for (const Case& c : kCases) {
    if (c.sage > 0 && !matrix_cores_here_()) { continue; }
    struct Line {
      bool on;
      explicit Line(bool o) : on(o)
      {
        if (on) { setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "0", 1); }
      }
      ~Line()
      {
        if (on) { unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS"); }
      }
    } line(c.sage > 0);
    Arm a;
    a.tp = vidu_alone_share_(c.r, 32, c.h);
    auto ch = std::make_shared<ViduAloneChannel>();
    a.ch = ch;
    a.alone = true;
    a.sage = c.sage;
    a.bar = 1e9;
    const bool ok = refiner_matches_(c.task, &a);
    if (a.skipped) { return; }
    std::printf("[vidu_s3] rank refiner %s %d of [0, %d) / [%d, 32), sage "
                "%d: %ld exchanges, %ld int8 attentions\n",
                c.task, c.r, c.h, c.h, c.sage, ch->exchanges.load(),
                a.int8_attn);
    EXPECT_TRUE(ok);
    EXPECT_TRUE(ch->exchanges.load() > 0);
    EXPECT_TRUE(c.sage == 0 || a.int8_attn > 0);
  }
}

TEST(vidu_s3, vae_matches_reference)
{
  EXPECT_TRUE(vae_matches_());
}

// The VAE's speed by route (VPIPE_VIDU_VAE_BENCH=<H>x<W>, pixels): a
// decode session of 6 latents and an encode of a first chunk (one frame)
// and a 4-frame one, each arm a fresh load -- steel's convolution and the
// matrix cores' -- timed after one warm session.
// Env as vae_matches_reference's (no golden needed).
TEST(vidu_s3, vae_bench)
{
  const char* sz = std::getenv("VPIPE_VIDU_VAE_BENCH");
  const char* enc = env_("VPIPE_WAN22_VAE_PATH");
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  if (sz == nullptr || enc == nullptr || root == nullptr) { return; }
  int H = 0, W = 0;
  if (std::sscanf(sz, "%dx%d", &H, &W) != 2 || H % 16 || W % 16) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  const std::string dec =
      (fs::path(root) / "lightvae" / "decoder.safetensors").string();
  const int h = H / 16, w = W / 16;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
  std::vector<float> z((std::size_t)48 * h * w);
  for (auto& v : z) { v = nd(rng); }
  std::vector<float> px((std::size_t)3 * 4 * H * W);
  for (auto& v : px) { v = ud(rng); }
  std::vector<float> out((std::size_t)3 * 4 * H * W), zo(z.size());
  struct Arm { const char* name; bool nax; };
  const Arm arms[] = {{"steel", false}, {"matrix cores", true}};
  using clk = std::chrono::steady_clock;
  for (const Arm& a : arms) {
    if (a.nax && !mc->supports_matrix_cores()) { continue; }
    if (!a.nax) { setenv("VPIPE_VIDU_VAE_NO_NAX", "1", 1); }
    std::string err;
    auto vae = genai::MetalViduS3Vae::load(
        genai::WeightSet::open(enc, nullptr),
        genai::WeightSet::open(dec, nullptr), mc, &err);
    unsetenv("VPIPE_VIDU_VAE_NO_NAX");
    ASSERT_TRUE(vae != nullptr);
    if (!vae) { continue; }
    double dms[2] = {0, 0}, e1 = 0, e4 = 0;
    for (int round = 0; round < 2; ++round) {
      int n = 0;
      ASSERT_TRUE(vae->decode_begin(h, w, &err));
      for (int k = 0; k < 6; ++k) {
        const auto t0 = clk::now();
        ASSERT_TRUE(vae->decode_frame(z.data(), out.data(), &n, &err));
        const double ms =
            std::chrono::duration<double, std::milli>(clk::now() - t0)
                .count();
        if (round == 1) { dms[k == 0 ? 0 : 1] += ms; }
      }
      vae->decode_end();
      ASSERT_TRUE(vae->encode_begin(H, W, &err));
      auto t0 = clk::now();
      ASSERT_TRUE(vae->encode_chunk(px.data(), 1, zo.data(), &err));
      auto t1 = clk::now();
      ASSERT_TRUE(vae->encode_chunk(px.data(), 4, zo.data(), &err));
      const auto t2 = clk::now();
      vae->encode_end();
      if (round == 1) {
        e1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
        e4 = std::chrono::duration<double, std::milli>(t2 - t1).count();
      }
    }
    std::printf("[vidu_s3] vae bench %dx%d %-17s decode first %7.1f ms, "
                "4 frames %7.1f ms; encode 1 frame %6.1f ms, 4 frames "
                "%7.1f ms (%lld convs on the matrix cores)\n", H, W, a.name,
                dms[0], dms[1] / 5.0, e1, e4, vae->matrix_core_convs());
  }
}

// ---- the avatar's audio conditioning ----------------------------------------
//
// The release's DAC latents and wav2vec2 features against the dumper's
// `audio` build (fp32 the truth; the release's bf16 the bar, though this
// path runs in f32 and is held well inside it): a spoken clip of 2 s and
// one of 2.75 s (padded to 3 s). Env: VPIPE_VIDU_S3_TEST_MODEL_PATH (its
// audio_vae/), VPIPE_WAV2VEC2_TEST_MODEL_PATH
// (facebook/wav2vec2-base-960h) and VPIPE_VIDU_S3_GOLDEN (its audio/).

namespace {

#define VIDU_REQUIRE(c)                                                    \
  if (!(c)) {                                                              \
    std::printf("[vidu_s3] FAILED: %s (line %d)\n", #c, __LINE__);        \
    return false;                                                          \
  }

bool
audio_matches_()
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* w2v = env_("VPIPE_WAV2VEC2_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || w2v == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_WAV2VEC2_TEST_MODEL_PATH / VPIPE_VIDU_S3_GOLDEN "
                "unset: skipped\n");
    return true;
  }
  const fs::path gdir = fs::path(gold) / "audio";
  std::ifstream mf(gdir / "meta.json");
  VIDU_REQUIRE((bool)mf);
  const FlexData meta = FlexData::from_json(mf);
  VIDU_REQUIRE(meta.is_object());
  const FlexData cases = meta.as_object().at("cases");
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  VIDU_REQUIRE(mc != nullptr);
  std::string err;
  const fs::path dac_dir = fs::path(root) / "audio_vae";
  auto enc = genai::ViduS3AudioEncoder::load(
      genai::WeightSet::open((dac_dir / "model.safetensors").string(),
                             nullptr),
      dac_dir.string(),
      genai::WeightSet::open(
          (fs::path(w2v) / "model.safetensors").string(), nullptr),
      mc, &err);
  if (!enc) { std::printf("[vidu_s3] audio load: %s\n", err.c_str()); }
  VIDU_REQUIRE(enc != nullptr);
  std::printf("[vidu_s3] audio: %.1f MB held\n",
              (double)enc->held_bytes() / 1e6);
  double worst = 0.0;
  for (const char* nm : {"s2", "s3"}) {
    const FlexData cfd = cases.as_object().at(nm);
    const auto o = cfd.as_object();
    const int n = (int)o.at("samples").as_int();
    const double dur = o.at("duration").as_real();
    const int T = (int)o.at("tokens").as_int();
    VIDU_REQUIRE(T == genai::ViduS3AudioEncoder::tokens(dur));
    std::vector<float> pcm;
    VIDU_REQUIRE(read_f32_(gdir / (std::string(nm) + "_in.bin"), &pcm));
    VIDU_REQUIRE(pcm.size() == (std::size_t)2 * n);
    std::vector<float> dac, sp, dac2, sp2;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = enc->encode(pcm.data(), n, dur, &dac, &sp, &err);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (!ok) { std::printf("[vidu_s3] audio encode: %s\n", err.c_str()); }
    VIDU_REQUIRE(ok);
    std::printf("[vidu_s3] audio %s: %d tokens in %.0f ms\n", nm, T, ms);
    for (const char* part : {"dac", "w2v"}) {
      const std::vector<float>& v = part[0] == 'd' ? dac : sp;
      std::vector<float> f32, b16;
      const std::string p = std::string(nm) + "_" + part;
      VIDU_REQUIRE(read_f32_(gdir / (p + "_fp32.bin"), &f32));
      VIDU_REQUIRE(read_f32_(gdir / (p + "_bf16.bin"), &b16));
      VIDU_REQUIRE(v.size() == f32.size());
      const double ours = rel_l2_(v, f32), lim = rel_l2_(b16, f32);
      std::printf("[vidu_s3] audio %-6s %.3e from fp32 (bar %.3e, %.4fx)\n",
                  p.c_str(), ours, lim, ours / lim);
      worst = std::max(worst, ours / lim);
    }
    VIDU_REQUIRE(enc->encode(pcm.data(), n, dur, &dac2, &sp2, &err));
    const bool same =
        dac2 == dac && sp2 == sp;
    std::printf("[vidu_s3] audio %s again: %s\n", nm,
                same ? "identical" : "DIFFERENT");
    VIDU_REQUIRE(same);
  }
  std::printf("[vidu_s3] audio worst %.4fx its bar\n", worst);
  // f32 throughout: far inside the release's own bf16 distance.
  return worst < 0.05;
}

#undef VIDU_REQUIRE

}  // namespace

TEST(vidu_s3, audio_matches_reference)
{
  EXPECT_TRUE(audio_matches_());
}

// ---- the caption: T5Gemma's encoder ---------------------------------------
//
// VPIPE_VIDU_S3_T5GEMMA_PATH: a T5Gemma checkpoint (the gated release, or
// the dumper's `t5gemma --synthetic` checkpoint); VPIPE_VIDU_S3_GOLDEN's
// t5gemma/ (or VPIPE_VIDU_S3_T5GEMMA_GOLDEN): transformers' own encoder run
// over it as the release runs it (sdpa: no softcap), fp32 the truth, bf16
// the bar. A real checkpoint's cases carry the text: the ids are checked
// against our tokenizer too.

namespace {

#define VIDU_REQUIRE(c)                                                    \
  if (!(c)) {                                                              \
    std::printf("[vidu_s3] FAILED: %s (line %d)\n", #c, __LINE__);        \
    return false;                                                          \
  }

bool
read_i32_(const fs::path& p, std::vector<std::int32_t>* out)
{
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { return false; }
  const std::streamsize n = f.tellg();
  f.seekg(0);
  out->resize((std::size_t)n / 4);
  f.read(reinterpret_cast<char*>(out->data()), n);
  return (bool)f;
}

// The q-quantile of the rows' distances |a - ref| / |ref|, rows of `w`.
double
row_quantile_(const std::vector<float>& a, const std::vector<float>& ref,
              int w, double q)
{
  const std::size_t rows = ref.size() / (std::size_t)w;
  std::vector<double> d(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    double e = 0.0, n = 0.0;
    for (int i = 0; i < w; ++i) {
      const double x = ref[r * w + i], y = a[r * w + i];
      e += (y - x) * (y - x);
      n += x * x;
    }
    d[r] = std::sqrt(e / std::max(n, 1e-30));
  }
  std::sort(d.begin(), d.end());
  return d[std::min(rows - 1, (std::size_t)(q * (double)(rows - 1) + 0.5))];
}

// `bar` holds the median and the 90th-percentile row: a few rows of a
// long prompt are hypersensitive to the order of a rounding (the
// reference's own bf16 put one row of the release's 631-token example
// 1.06 from fp32), and which ones is a draw, so the whole output's
// distance -- 36-74% of its square in five rows -- is held only to
// `gross`.
bool
t5gemma_matches_(int asked = -1, double bar = 1.1, double gross = 2.0)
{
  const char* root = env_("VPIPE_VIDU_S3_T5GEMMA_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_T5GEMMA_GOLDEN");
  const char* g2 = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || (gold == nullptr && g2 == nullptr)) {
    std::printf("[vidu_s3] SKIP: set VPIPE_VIDU_S3_T5GEMMA_PATH and "
                "VPIPE_VIDU_S3_T5GEMMA_GOLDEN (or VPIPE_VIDU_S3_GOLDEN)\n");
    return true;
  }
  const fs::path gdir =
      gold != nullptr ? fs::path(gold) : fs::path(g2) / "t5gemma";
  std::ifstream mf(gdir / "meta.json");
  VIDU_REQUIRE((bool)mf);
  const FlexData meta = FlexData::from_json(mf);
  const FlexData cases = meta.as_object().at("cases");
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  std::string err;
  const fs::path st = fs::path(root) / "model.safetensors";
  auto ws = genai::WeightSet::open(
      fs::exists(st) ? st.string() : std::string(root), nullptr);
  VIDU_REQUIRE(ws != nullptr);
  const int tier = genai::relayvsr::effective_i8_tier(
      asked, mc->supports_matrix_cores());
  if (asked >= 0 && tier < 0) {
    std::printf("[vidu_s3] t5gemma: no int8 tier here: skipped\n");
    return true;
  }
  const std::uint64_t before = mc->memory_budget().allocated;
  auto enc = genai::MetalViduS3TextEncoder::load(ws, root, mc, &err, tier,
                                                 false);
  if (!enc) { std::printf("[vidu_s3] t5gemma: %s\n", err.c_str()); }
  VIDU_REQUIRE(enc != nullptr);
  const auto& cfg = enc->config();
  const std::uint64_t held = enc->held_bytes();
  const std::uint64_t book =
      genai::MetalViduS3TextEncoder::weight_bytes(cfg, tier);
  std::printf("[vidu_s3] t5gemma %d layers x %d, int8 tier %d, held %.1f "
              "MB, booked %.1f MB, the load allocated %.1f MB\n",
              cfg.layers, cfg.hidden, tier, held / 1e6, book / 1e6,
              (mc->memory_budget().allocated - before) / 1e6);
  VIDU_REQUIRE(held == book);
  VIDU_REQUIRE(enc->i8_tier() == tier);
  double worst = 0.0, worst_whole = 0.0;
  for (const auto& [nmv, cfd] : cases.as_object()) {
    const std::string nm(nmv);
    const FlexData c = cfd;
    const auto o = c.as_object();
    std::vector<std::int32_t> ids;
    VIDU_REQUIRE(read_i32_(gdir / (nm + "_ids.bin"), &ids));
    VIDU_REQUIRE((int)ids.size() == (int)o.at("tokens").as_int());
    if (o.contains("text")) {
      std::vector<std::int32_t> ours;
      VIDU_REQUIRE(enc->tokenize(std::string(o.at("text").as_string()),
                                 &ours, &err));
      std::printf("[vidu_s3] t5gemma %s ids %s (%zu)\n", nm.c_str(),
                  ours == ids ? "identical" : "DIFFERENT", ids.size());
      VIDU_REQUIRE(ours == ids);
    }
    const std::uint64_t base = mc->memory_budget().allocated;
    std::vector<float> h, h2, f32, b16;
    const std::uint64_t meter0 = meter_now_();
    const std::uint64_t c0 = enc->flops_counted();
    const auto t0 = std::chrono::steady_clock::now();
    VIDU_REQUIRE(enc->encode_ids(ids, &h, &err));
    {
      // Derived from the shapes: q / k / v, o, gate / up / down at 2 n N K
      // a layer, the attention at 4 heads n^2 head_dim.
      const long long n = (long long)ids.size(), H = cfg.hidden;
      const long long NQ = (long long)cfg.heads * cfg.head_dim;
      const long long NKV = (long long)cfg.kv_heads * cfg.head_dim;
      const std::uint64_t derived =
          (std::uint64_t)cfg.layers *
          (2ULL * n * (H * (NQ + 2 * NKV) + NQ * H + 3 * H * cfg.ffn) +
           4ULL * cfg.heads * n * n * cfg.head_dim);
      const std::uint64_t counted = enc->flops_counted() - c0;
      VIDU_REQUIRE(counted == derived);
      VIDU_REQUIRE(meter_saw_("t5gemma", meter0, counted));
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    const std::uint64_t grew = mc->memory_budget().allocated - base;
    VIDU_REQUIRE(read_f32_(gdir / (nm + "_fp32.bin"), &f32));
    VIDU_REQUIRE(read_f32_(gdir / (nm + "_bf16.bin"), &b16));
    VIDU_REQUIRE(h.size() == f32.size());
    const double ours = rel_l2_(h, f32), lim = rel_l2_(b16, f32);
    const int W = cfg.hidden;
    const double med = row_quantile_(h, f32, W, 0.5) /
                       row_quantile_(b16, f32, W, 0.5);
    const double p90 = row_quantile_(h, f32, W, 0.9) /
                       row_quantile_(b16, f32, W, 0.9);
    const std::uint64_t sb = genai::MetalViduS3TextEncoder::scratch_bytes(
        cfg, (int)ids.size(), tier, false);
    std::printf("[vidu_s3] t5gemma %-5s %zu tokens: rows median %.3fx / "
                "p90 %.3fx the reference's bf16; whole %.4e from fp32 "
                "(%.3fx), %.1f ms; grew %.2f MB, held %.2f, booked %.2f\n",
                nm.c_str(), ids.size(), med, p90, ours, ours / lim, ms,
                grew / 1e6, enc->scratch_held() / 1e6, sb / 1e6);
    VIDU_REQUIRE(enc->scratch_held() <= sb);
    VIDU_REQUIRE(grew <= sb);
    worst = std::max(worst, std::max(med, p90));
    worst_whole = std::max(worst_whole, ours / lim);
    VIDU_REQUIRE(enc->encode_ids(ids, &h2, &err));
    VIDU_REQUIRE(h2 == h);
    enc->release_scratch();
    VIDU_REQUIRE(enc->scratch_held() == 0);
  }
  std::printf("[vidu_s3] t5gemma worst row quantile %.3fx (bar %.2f), "
              "whole %.3fx (bar %.2f), %ld GEMMs int8\n",
              worst, bar, worst_whole, gross, enc->int8_gemms());
  // A holding tier runs every projection int8 (each depth here is a
  // multiple of 256 under 16384); accurate keeps its 1024-row floor.
  if (tier >= 1) { VIDU_REQUIRE(enc->int8_gemms() > 0); }
  return worst < bar && worst_whole < gross;
}

#undef VIDU_REQUIRE

}  // namespace

TEST(vidu_s3, t5gemma_matches_reference)
{
  EXPECT_TRUE(t5gemma_matches_());
}

// T5Gemma's projections on the int8 tiers (matrix cores): held int8 on
// fast / token / token_plain, booked as held, run int8. MEASURED on the
// real encoder (M5 Ultra, the release's two example prompts and two short
// texts), rows' median / 90th percentile against the reference's bf16:
// fast 1.93-2.14x / 1.67-2.27x, token 3.37-3.61x / 2.53-3.65x -- held to
// 5x -- and token_plain 19-24x / 9-27x: one unrotated scale a token over
// Gemma's outlier channels, held only to 40x (engaged, not broken; the
// stage warns when it is chosen). On the synthetic checkpoint (random
// weights, no outlier channels) the three read 3.40x / 2.89x / 3.46x.
TEST(vidu_s3, t5gemma_int8_tiers_stay_close)
{
  EXPECT_TRUE(t5gemma_matches_(1, 5.0, 5.0));
  EXPECT_TRUE(t5gemma_matches_(2, 5.0, 5.0));
  EXPECT_TRUE(t5gemma_matches_(3, 40.0, 40.0));
}

// ---- the driver ----------------------------------------------------------
//
// generative-models/vidu-s3/vidu-s3-pipeline.*: the release's chunk loop
// (moe_backbone.py infer) and its refine windows (dense_refiner.py infer,
// refine_decode). The backbone's against the goldens above: their noise is
// the release's CPU stream from the seed, so the driver's chunks are the
// golden's finished videos. Env as above.

namespace {

// The golden's request for the driver (its inputs held by `keep`).
bool
backbone_request_(const Golden& g, const genai::vidu_s3::Config& cfg,
                  std::vector<std::vector<float>>* keep,
                  genai::vidu_s3::BackboneRequest* rq)
{
  keep->clear();
  keep->reserve(16);
  auto load = [&](const char* nm) -> const float* {
    keep->emplace_back();
    if (!read_f32_(g.dir / nm, &keep->back())) { return nullptr; }
    return keep->back().data();
  };
  rq->h = g.gh;
  rq->w = g.gw;
  rq->seed = (std::uint64_t)g.meta.as_object().at("seed").as_int();
  rq->caption = load("caption.bin");
  rq->caption_tokens = g.caption;
  if (rq->caption == nullptr) { return false; }
  // The references: ref<i>.bin at the grids meta "refs" names, or (Pro
  // Avatar's golden) one ref.bin at the latent grid.
  auto refs = [&]() {
    const auto o = g.meta.as_object();
    if (!o.contains("refs")) {
      genai::MetalViduS3Backbone::Input::Ref r;
      r.lat = load("ref.bin");
      r.grid = {1, g.gh, g.gw};
      rq->refs = {r};
      return r.lat != nullptr;
    }
    const FlexData rg = o.at("refs");
    for (const auto& r : rg.as_array()) {
      const FlexData rr = r;
      const auto a = rr.as_array();
      genai::MetalViduS3Backbone::Input::Ref rf;
      rf.lat = load(("ref" + std::to_string(rq->refs.size()) + ".bin")
                        .c_str());
      if (rf.lat == nullptr) { return false; }
      rf.grid = {(int)a.at(0).as_int(), (int)a.at(1).as_int(),
                 (int)a.at(2).as_int()};
      rq->refs.push_back(rf);
    }
    return true;
  };
  if (cfg.avatar()) {
    rq->head = load("head.bin");
    rq->audio = load("audio.bin");
    rq->audio_tokens = g.audio_tokens;
    return rq->head != nullptr && rq->audio != nullptr && refs();
  }
  rq->source = load("source.bin");
  rq->source_frames = g.chunks;
  return rq->source != nullptr && refs();
}

std::uint64_t
fnv_(const std::vector<std::vector<float>>& v)
{
  std::uint64_t h = 1469598103934665603ull;
  for (const auto& c : v) {
    const auto* b = reinterpret_cast<const unsigned char*>(c.data());
    for (std::size_t i = 0; i < c.size() * 4; ++i) {
      h = (h ^ b[i]) * 1099511628211ull;
    }
  }
  return h;
}

}  // namespace

// The preview's pace, no model: `limit` previews at most, the last always
// among them, spread over the run; with `playback`, none sooner than the
// one before takes to play (its frames at 24 fps).
TEST(vidu_s3, a_preview_is_paced_by_count_and_playback)
{
  using genai::vidu_s3::PreviewPacer;
  // A cap alone, every forward offered: at most 20 of 122, the last in.
  for (const int total : {1, 7, 20, 21, 29, 122, 365}) {
    PreviewPacer p;
    p.limit = 20;
    int n = 0, last = 0;
    for (int d = 1; d <= total; ++d) {
      if (p.due(d, total, 1, 0.0)) {
        ++n;
        last = d;
      }
    }
    std::printf("[vidu_s3] max 20 of %d forwards: %d previews\n", total, n);
    EXPECT_TRUE(last == total && n == p.shown());
    EXPECT_TRUE(n == std::min(total, 20));
  }
  // No cap, no pace: every forward.
  {
    PreviewPacer p;
    int n = 0;
    for (int d = 1; d <= 10; ++d) { n += p.due(d, 10, 1, 0.0) ? 1 : 0; }
    EXPECT_TRUE(n == 10);
  }
  // Playback: a 49-frame preview plays 49 / 24 s, so nothing until then
  // -- the last forward excepted.
  {
    PreviewPacer p;
    p.playback = true;
    EXPECT_TRUE(p.due(1, 100, 49, 0.0));        // the first at once
    EXPECT_FALSE(p.due(2, 100, 53, 1.0));       // 1 s < 2.04 s
    EXPECT_FALSE(p.due(3, 100, 53, 2.0));
    EXPECT_TRUE(p.due(4, 100, 57, 2.05));
    EXPECT_FALSE(p.due(5, 100, 61, 2.06));      // 57 frames: 2.375 s
    EXPECT_TRUE(p.due(100, 100, 241, 2.07));    // the last always
    EXPECT_TRUE(p.shown() == 3);
  }
  // Both: the cap's spacing and the playback wait, whichever is later.
  {
    PreviewPacer p;
    p.limit = 4;             // 10 forwards in spans [3, 5, 8, 10)
    p.playback = true;
    EXPECT_FALSE(p.due(2, 10, 5, 0.0));         // still span 0
    EXPECT_TRUE(p.due(3, 10, 13, 0.0));
    EXPECT_FALSE(p.due(4, 10, 17, 1.0));        // the same span
    EXPECT_FALSE(p.due(5, 10, 21, 0.1));        // a new span, playing
    EXPECT_TRUE(p.due(6, 10, 25, 1.0));
    EXPECT_TRUE(p.due(10, 10, 41, 1.01));       // the last always
    EXPECT_TRUE(p.shown() == 3);
  }
}

TEST(vidu_s3, refiner_noise_seeds_are_the_releases)
{
  // Python: int.from_bytes(sha256(key).digest()[:8], "little") % 2**63.
  using genai::vidu_s3::refiner_noise_seed;
  EXPECT_TRUE(refiner_noise_seed(42, 0) == 5201132375096166429ull);
  EXPECT_TRUE(refiner_noise_seed(42, 1) == 1114765514201735533ull);
  EXPECT_TRUE(refiner_noise_seed(42, 13) == 79910206373664253ull);
  EXPECT_TRUE(refiner_noise_seed(7, 4) == 3699679355541951204ull);
}

TEST(vidu_s3, the_driver_runs_the_release_loop)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_VIDU_S3_GOLDEN unset: skipped\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  // With Sol-Attn too: its routed attention counted at the previous
  // forward's kept share, the first forward's credited at its end -- the
  // count must still be what the meter was credited.
  // Mini (its own goldens) runs its loop in bf16 on Avatar.
  for (const bool mini : {false, true})
  for (const bool with_sol : {false, true})
  for (const char* task : {"avatar", "editing"}) {
    Golden g;
    ASSERT_TRUE(golden_(fs::path(gold) /
                            (mini ? "mini-" + std::string(task) + "-l0123"
                                  : std::string(task) + "-l0128"),
                        &g));
    const std::string dir =
        (fs::path(root) / (std::string(task) + (mini ? "-mini" : "-pro")) /
         "backbone" / "quantized")
            .string();
    genai::vidu_s3::Config cfg;
    std::string err;
    ASSERT_TRUE(genai::vidu_s3::config_from_dir(dir, &cfg, &err));
    ASSERT_TRUE(cfg.mini() == mini);
    MetalViduS3Backbone::Options opt;
    opt.layers = g.layers;
    opt.times = g.times;
    opt.sol.enabled = with_sol;
    opt.sol.dense_layers = 0;
    opt.sol.key_block = 32;
    auto m = MetalViduS3Backbone::load(genai::WeightSet::open(dir, nullptr),
                                       mc, cfg, opt, &err);
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    if (!mini) {
      std::vector<std::vector<int>> routes;
      ASSERT_TRUE(read_routes_(g, &routes));
      m->force_routes(routes);
    }
    std::vector<std::vector<float>> keep;
    genai::vidu_s3::BackboneRequest rq;
    ASSERT_TRUE(backbone_request_(g, cfg, &keep, &rq));
    int calls = 0, last = 0;
    rq.progress = [&](int done, int total) {
      ++calls;
      last = done;
      return done <= total;
    };
    // The preview due at the run's last forward alone (as a cadence that
    // skips the rest would have it): offered there, whether that forward
    // is a step to 0 or a clean commit, and it is the clip committed.
    int pv_calls = 0, pv_frames = 0;
    std::vector<float> pv_last;
    rq.preview_due = [](int done, int total, int) {
      return done == total;
    };
    rq.preview = [&](std::vector<float> lat, int f, int, int) {
      ++pv_calls;
      pv_frames = f;
      pv_last = std::move(lat);
    };
    std::vector<std::vector<float>> chunks;
    std::vector<int> frames;
    const std::uint64_t meter0 = meter_now_();
    const std::uint64_t c0 = m->flops_counted();
    ASSERT_TRUE(genai::vidu_s3::run_backbone(*m, rq, &chunks, &frames,
                                             &err));
    EXPECT_TRUE(meter_saw_(task, meter0, m->flops_counted() - c0));
    if (!err.empty()) { std::printf("[vidu_s3] %s\n", err.c_str()); }
    const int forwards = (int)g.meta.as_object().at("forwards").as_array()
                             .size();
    const int want = genai::vidu_s3::backbone_forwards(*m, rq);
    std::printf("[vidu_s3] %s%s: %zu chunks, %d forwards (golden %d)\n",
                mini ? "mini " : "", task, chunks.size(), want, forwards);
    EXPECT_TRUE(want == forwards && calls == forwards && last == forwards);
    const bool avatar = cfg.avatar();
    ASSERT_TRUE((int)chunks.size() ==
                (avatar ? 1 + g.chunks : g.chunks));
    double worst = 0.0;
    for (std::size_t c = avatar ? 1 : 0; c < chunks.size(); ++c) {
      std::vector<float> f32, b16;
      const std::string nm = "video" + std::to_string(c);
      ASSERT_TRUE(read_f32_(g.dir / (nm + "_fp32.bin"), &f32));
      ASSERT_TRUE(read_f32_(g.dir / (nm + "_bf16.bin"), &b16));
      const double r = rel_l2_(chunks[c], f32) / rel_l2_(b16, f32);
      std::printf("[vidu_s3]   %s %.2fx the reference's bf16\n", nm.c_str(),
                  r);
      worst = std::max(worst, r);
    }
    if (avatar) {
      EXPECT_TRUE(chunks[0].size() == keep[1].size() &&
                  std::memcmp(chunks[0].data(), keep[1].data(),
                              chunks[0].size() * 4) == 0);
    }
    // Routed at tau 1, the goldens' noise tokens read far from dense
    // (sol_attention_stays_close).
    EXPECT_TRUE(worst < (with_sol ? 9.0 : 1.25));
    // The last preview: every chunk laid out [C, frames, h, w] -- exact,
    // but where Mini's bf16 loop rounds the chunk after its step to 0.
    int all = 0;
    for (const int f : frames) { all += f; }
    EXPECT_TRUE(pv_calls == 1 && pv_frames == all);
    const std::size_t hw = (std::size_t)rq.h * rq.w;
    const std::size_t C = all > 0 ? pv_last.size() / ((std::size_t)all * hw)
                                  : 0;
    double num = 0.0, den = 0.0;
    if (C > 0 && pv_last.size() == C * (std::size_t)all * hw) {
      int at = 0;
      for (std::size_t i = 0; i < chunks.size(); ++i) {
        const std::size_t n = (std::size_t)frames[i] * hw;
        for (std::size_t c = 0; c < C; ++c) {
          const float* a = chunks[i].data() + c * n;
          const float* b = pv_last.data() + (c * all + at) * hw;
          for (std::size_t j = 0; j < n; ++j) {
            num += (double)(a[j] - b[j]) * (a[j] - b[j]);
            den += (double)a[j] * a[j];
          }
        }
        at += frames[i];
      }
    }
    const double pr = den > 0.0 ? std::sqrt(num / den) : 1.0;
    std::printf("[vidu_s3]   the last preview %.2e from the clip\n", pr);
    EXPECT_TRUE(pr <= (mini && avatar ? 4e-3 : 0.0));
    if (!avatar) { continue; }
    // AVATAR ENDING ON A CLEAN COMMIT: the soundtrack cut to two chunks
    // (the head and one half second), so chunk 1 is still in the sink on
    // Pro and on Mini and the run's last forward commits it clean. The
    // preview due there must be offered, and it is the committed clip
    // EXACTLY -- the clean forward's x is already rounded on Mini.
    {
      constexpr int kHead = 8, kChunk = 25;   // [dac + speech, 8 + 25 N]
      const int AC = cfg.dac_ch + cfg.speech_ch;
      const int n = kHead + kChunk;
      ASSERT_TRUE(rq.audio_tokens >= n);
      std::vector<float> cut((std::size_t)AC * n);
      for (int c = 0; c < AC; ++c) {
        std::copy(rq.audio + (std::size_t)c * rq.audio_tokens,
                  rq.audio + (std::size_t)c * rq.audio_tokens + n,
                  cut.data() + (std::size_t)c * n);
      }
      genai::vidu_s3::BackboneRequest two = rq;
      two.audio = cut.data();
      two.audio_tokens = n;
      ASSERT_TRUE(genai::vidu_s3::backbone_chunks(cfg, two) == 2);
      // The golden's forced routes are spent: route as the model does.
      m->force_routes({});
      pv_calls = 0;
      pv_frames = 0;
      pv_last.clear();
      std::vector<std::vector<float>> c2;
      std::vector<int> f2;
      ASSERT_TRUE(genai::vidu_s3::run_backbone(*m, two, &c2, &f2, &err));
      int all2 = 0;
      for (const int f : f2) { all2 += f; }
      std::size_t want_size = 0;
      for (const auto& c : c2) { want_size += c.size(); }
      EXPECT_TRUE(c2.size() == 2);
      EXPECT_TRUE(pv_calls == 1 && pv_frames == all2 &&
                  pv_last.size() == want_size);
      bool same = pv_last.size() == want_size && all2 > 0;
      if (same) {
        const std::size_t C2 = want_size / ((std::size_t)all2 * hw);
        int at = 0;
        for (std::size_t i = 0; i < c2.size() && same; ++i) {
          const std::size_t nn = (std::size_t)f2[i] * hw;
          for (std::size_t c = 0; c < C2 && same; ++c) {
            same = std::memcmp(c2[i].data() + c * nn,
                               pv_last.data() + (c * all2 + at) * hw,
                               nn * 4) == 0;
          }
          at += f2[i];
        }
      }
      std::printf("[vidu_s3]   two chunks (the last a clean commit): %d "
                  "preview(s), %s the clip\n", pv_calls,
                  same ? "exactly" : "NOT");
      EXPECT_TRUE(same);
    }
  }
}

// The streamed experts are the held ones: every MoE block held, none held
// (both slots reused), and one held; the same bits.
TEST(vidu_s3, streamed_experts_are_the_held_ones)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_VIDU_S3_GOLDEN unset: skipped\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  for (const char* task : {"avatar", "editing"}) {
    Golden g;
    ASSERT_TRUE(golden_(fs::path(gold) / (std::string(task) + "-l0128"),
                        &g));
    const std::string dir = (fs::path(root) / (std::string(task) + "-pro") /
                             "backbone" / "quantized")
                                .string();
    genai::vidu_s3::Config cfg;
    std::string err;
    ASSERT_TRUE(genai::vidu_s3::config_from_dir(dir, &cfg, &err));
    std::vector<std::vector<float>> keep;
    genai::vidu_s3::BackboneRequest rq;
    ASSERT_TRUE(backbone_request_(g, cfg, &keep, &rq));
    // Four MoE blocks: each slot used twice a forward.
    // (Held twice: the run itself repeats.)
    std::uint64_t first = 0;
    bool have = false;
    for (const int held : {-1, -1, 0, 1}) {
      MetalViduS3Backbone::Options opt;
      opt.layers = {0, 1, 2, 3, 28};
      opt.times = g.times;
      opt.resident_moe = held;
      std::shared_ptr<genai::WeightSet> ws =
          genai::WeightSet::open(dir, nullptr);
      auto m = MetalViduS3Backbone::load(ws, mc, cfg, opt, &err);
      if (!m) { std::printf("[vidu_s3] load: %s\n", err.c_str()); }
      ASSERT_TRUE(m != nullptr);
      if (!m) { return; }
      std::vector<std::vector<float>> chunks;
      std::vector<int> frames;
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(genai::vidu_s3::run_backbone(*m, rq, &chunks, &frames,
                                               &err));
      if (!err.empty()) { std::printf("[vidu_s3] %s\n", err.c_str()); }
      const double s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      const std::uint64_t d = fnv_(chunks);
      std::printf("[vidu_s3] %s held %d: %d held, %d streamed, %.1f MB, "
                  "%.1f s, digest %016llx\n",
                  task, held, m->held_moe(), m->streamed_moe(),
                  (double)m->resident_bytes() / 1e6, s,
                  (unsigned long long)d);
      EXPECT_TRUE(held < 0 ? m->streamed_moe() == 0
                           : m->held_moe() == held &&
                                 m->streamed_moe() == 4 - held);
      if (!have) {
        first = d;
        have = true;
      } else {
        EXPECT_TRUE(d == first);
      }
    }
  }
}

// A RUN HOLDS WHAT run_bytes() BOOKS: the device's peak growth over a
// driven run long enough that the history is trimmed several times (the
// golden's inputs repeated: 9 avatar chunks, 12 editing ones, the cache
// shortened to 4 frames past the sink), against the figure the stage books
// before it loads -- off the headers, and off the loaded model.
TEST(vidu_s3, a_run_holds_what_it_books)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* gold = env_("VPIPE_VIDU_S3_GOLDEN");
  if (root == nullptr || gold == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_VIDU_S3_GOLDEN unset: skipped\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  // With SageAttention too (matrix cores; the 4096-row line lowered to
  // reach it at the goldens' sizes): its scratch reserved at the run's
  // widest call and booked.
  // And with Sol-Attn (its arena and the head-major keys), alone and with
  // SageAttention on its exact half.
  // Mini (dense, W8A8; its own goldens) in every arm too. And a RANK of
  // a split, alone on the device (a stand-in peer answering zeros): its
  // share's heads, its exchanges' buffers (Pro whole quarters, 8 of 32
  // heads; Mini 20 of 32, any head).
  for (const bool split : {false, true})
  for (const bool mini : {false, true})
  for (const int arm : {0, 1, 2, 3})
  for (const char* task : {"avatar", "editing"}) {
    const int sage = arm == 1 || arm == 3 ? 2 : 0;
    const bool with_sol = arm >= 2;
    if (sage > 0 && !mc->supports_matrix_cores()) { break; }
    if (sage > 0) { setenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS", "0", 1); }
    Golden g;
    ASSERT_TRUE(golden_(fs::path(gold) /
                            (mini ? "mini-" + std::string(task) + "-l0123"
                                  : std::string(task) + "-l0128"),
                        &g));
    const std::string dir =
        (fs::path(root) / (std::string(task) + (mini ? "-mini" : "-pro")) /
         "backbone" / "quantized")
            .string();
    genai::vidu_s3::Config cfg;
    std::string err;
    ASSERT_TRUE(genai::vidu_s3::config_from_dir(dir, &cfg, &err));
    const bool avatar = cfg.avatar();
    MetalViduS3Backbone::Options opt;
    opt.layers = mini ? std::vector<int>{0, 1, 2, 23}
                      : std::vector<int>{0, 1, 2, 28};
    opt.times = g.times;
    opt.cache = avatar ? 8 : 4;
    opt.sage = sage;
    opt.sol.enabled = with_sol;
    opt.sol.dense_layers = 0;
    opt.sol.key_block = 32;
    auto alone = std::make_shared<ViduAloneChannel>();
    if (split) {
      opt.tp = mini ? vidu_alone_share_(1, 32, 12)
                    : vidu_alone_share_(0, 32, 8);
    }
    std::vector<std::vector<float>> keep;
    genai::vidu_s3::BackboneRequest rq;
    ASSERT_TRUE(backbone_request_(g, cfg, &keep, &rq));
    // The inputs repeated.
    std::vector<float> audio, source;
    const int AC = cfg.dac_ch + cfg.speech_ch;
    if (avatar) {
      const int n = 8 + 25 * 8;
      audio.resize((std::size_t)AC * n);
      for (int c = 0; c < AC; ++c) {
        for (int t = 0; t < n; ++t) {
          audio[(std::size_t)c * n + t] =
              rq.audio[(std::size_t)c * rq.audio_tokens +
                       t % rq.audio_tokens];
        }
      }
      rq.audio = audio.data();
      rq.audio_tokens = n;
    } else {
      const int n = 12;
      const std::size_t hw = (std::size_t)g.gh * g.gw;
      source.resize((std::size_t)cfg.video_ch * n * hw);
      for (int c = 0; c < cfg.video_ch; ++c) {
        for (int f = 0; f < n; ++f) {
          std::memcpy(source.data() + ((std::size_t)c * n + f) * hw,
                      rq.source + ((std::size_t)c * rq.source_frames +
                                   f % rq.source_frames) * hw,
                      hw * 4);
        }
      }
      rq.source = source.data();
      rq.source_frames = n;
    }
    MetalViduS3Backbone::RunShape shape;
    shape.grid_h = g.gh;
    shape.grid_w = g.gw;
    shape.caption_tokens = rq.caption_tokens;
    for (const auto& r : rq.refs) { shape.ref_tokens += r.grid.tokens(); }
    const std::uint64_t planned =
        MetalViduS3Backbone::run_bytes(dir, cfg, opt, shape);
    auto m = MetalViduS3Backbone::load(genai::WeightSet::open(dir, nullptr),
                                       mc, cfg, opt, &err);
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    const std::uint64_t booked = m->run_bytes(shape);
    if (split) {
      ASSERT_TRUE(m->begin_tp_generation(alone, {}, 0, &err));
    }
    // A first run builds the pipelines a run specializes (Sol's steel
    // half by its blocks' alignment, ~1 MB of code the device counts on
    // the avatar arm, once a session): not the run's memory, so it is
    // built before the measured run, its scratch given back.
    if (with_sol) {
      std::vector<std::vector<float>> c0;
      std::vector<int> f0;
      ASSERT_TRUE(genai::vidu_s3::run_backbone(*m, rq, &c0, &f0, &err));
      m->release_scratch();
    }
    const std::size_t base = mc->memory_budget_settled().allocated;
    std::atomic<std::size_t> peak{base};
    std::atomic<bool> done{false};
    std::thread sampler([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    std::vector<std::vector<float>> chunks;
    std::vector<int> frames;
    const bool ok =
        genai::vidu_s3::run_backbone(*m, rq, &chunks, &frames, &err);
    done.store(true);
    sampler.join();
    if (!ok) { std::printf("[vidu_s3] %s\n", err.c_str()); }
    ASSERT_TRUE(ok);
    const std::size_t top = std::max(peak.load(),
                                     mc->memory_budget().allocated);
    const std::size_t grew = top > base ? top - base : 0;
    const auto st = m->sol_stats();
    std::printf("[vidu_s3] %s%s%s, sage %d, sol %d: %zu chunks, device "
                "+%.2f MB against %.2f booked (%.2f off the headers), %d "
                "regrown, %ld int8 attentions, %ld Sol calls (%ld Sage), "
                "%ld exchanges\n",
                split ? "rank " : "", mini ? "mini " : "", task, sage,
                (int)with_sol,
                chunks.size(), grew / 1048576.0,
                booked / 1048576.0, planned / 1048576.0,
                m->scratch_regrowths(),
                m->int8_attentions(1) + m->int8_attentions(2), st.calls,
                st.sage, alone->exchanges.load());
    EXPECT_TRUE(!split || alone->exchanges.load() > 0);
    EXPECT_TRUE(sage == 0 || with_sol || m->int8_attentions(2) > 0);
    EXPECT_TRUE(!with_sol || st.calls > 0);
    EXPECT_TRUE(!with_sol || sage == 0 || st.sage > 0);
    EXPECT_TRUE(planned == booked);
    EXPECT_TRUE(grew <= booked);
    EXPECT_TRUE(m->scratch_regrowths() == 0);
    // Not wildly over: the history's bound reached.
    EXPECT_TRUE((double)grew >= 0.5 * (double)booked);
    m->end_tp_generation();
    m->release_scratch();
    unsetenv("VPIPE_RELAYVSR_XSAGE_MIN_ROWS");
  }
}

// MINI IS HELD AT ITS CLAIM: the whole dense backbone loaded, its held
// bytes against trunk_bytes() -- the figure the stage claims it at, held
// and floor alike (no experts to stream): every tensor as stored but the
// timestep MLP and AdaLN projections (tables in their place) and the null
// caption's embedding (never read). Within a MB: a norm vector read as
// f32 where it is stored bf16.
TEST(vidu_s3, a_mini_backbone_holds_its_claim)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  if (root == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH unset: skipped\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  for (const char* task : {"avatar", "editing"}) {
    const std::string dir = (fs::path(root) / (std::string(task) + "-mini") /
                             "backbone" / "quantized")
                                .string();
    genai::vidu_s3::Config cfg;
    std::string err;
    ASSERT_TRUE(genai::vidu_s3::config_from_dir(dir, &cfg, &err));
    ASSERT_TRUE(cfg.mini());
    const std::uint64_t trunk = MetalViduS3Backbone::trunk_bytes(dir);
    EXPECT_TRUE(MetalViduS3Backbone::moe_blocks(dir) == 0);
    MetalViduS3Backbone::Options opt;
    opt.times = genai::vidu_s3::schedule_times(cfg.avatar());
    {
      // A process's first load builds its pipelines (~2 MB on an M5's
      // matrix-core libraries), device memory no buffer holds: built
      // here by one block, so the measurement below sees buffers alone.
      MetalViduS3Backbone::Options warm = opt;
      warm.layers = {0};
      auto w = MetalViduS3Backbone::load(
          genai::WeightSet::open(dir, nullptr), mc, cfg, warm, &err);
      ASSERT_TRUE(w != nullptr);
    }
    const std::size_t base = mc->memory_budget_settled().allocated;
    const auto t0 = std::chrono::steady_clock::now();
    auto m = MetalViduS3Backbone::load(genai::WeightSet::open(dir, nullptr),
                                       mc, cfg, opt, &err);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    if (!m) { std::printf("[vidu_s3] load: %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (!m) { return; }
    const std::size_t top = mc->memory_budget_settled().allocated;
    const std::uint64_t held = m->resident_bytes();
    const std::size_t grew = top > base ? top - base : 0;
    std::printf("[vidu_s3] mini %s: %zu blocks in %.1f s, held %.3f GB, "
                "claimed %.3f GB, device +%.3f GB\n",
                task, (std::size_t)cfg.layers, s, held / 1e9, trunk / 1e9,
                grew / 1e9);
    EXPECT_TRUE(m->held_moe() == 0 && m->streamed_moe() == 0);
    const std::uint64_t off = held > trunk ? held - trunk : trunk - held;
    std::printf("[vidu_s3]   held - claimed %+.3f MB, grown - held "
                "%+.3f MB\n",
                ((double)held - (double)trunk) / 1048576.0,
                ((double)grew - (double)held) / 1048576.0);
    EXPECT_TRUE(off < (1ull << 20));
    EXPECT_TRUE(grew <= held + (1ull << 20));
  }
}

// A RANK IS HELD AT ITS CLAIM: each model loaded whole at a rank's share,
// its held bytes against the figure the stage claims it at -- the
// backbone's trunk and two expert slots (Pro: every MoE block streamed
// here, resident_moe 0, so held is the claimed floor; Mini: its trunk),
// the refiner's share -- and the device's growth against what is held.
// Pro's share is whole quarters of the heads (its W4A8 stored for four
// ranks) and keeps its dense W4A8 projections whole; Mini and the
// refiner cut at any head.
TEST(vidu_s3, a_rank_holds_its_claim)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  if (root == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH unset: skipped\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  struct Case {
    const char* model;   // a backbone's folder, or "refiner/<task>"
    int r, h;            // rank r of two at [0, h) / [h, 32)
  };
  const Case kCases[] = {{"avatar-pro", 0, 16},     {"editing-pro", 1, 8},
                         {"avatar-mini", 1, 12},    {"editing-mini", 0, 20},
                         {"refiner/avatar", 0, 16}, {"refiner/editing", 1, 12}};
  for (const Case& c : kCases) {
    const bool refiner = std::string(c.model).rfind("refiner/", 0) == 0;
    const std::string dir =
        refiner ? (fs::path(root) / c.model / "quantized").string()
                : (fs::path(root) / c.model / "backbone" / "quantized")
                      .string();
    const genai::TpShare sh = vidu_alone_share_(c.r, 32, c.h);
    std::string err;
    std::uint64_t claim = 0, held = 0;
    std::size_t base = 0, top = 0;
    int streamed = 0, held_moe = 0, moe = 0;
    if (refiner) {
      genai::vidu_s3::RefinerConfig rc;
      ASSERT_TRUE(genai::vidu_s3::refiner_config_from_dir(dir, &rc, &err));
      genai::vidu_s3::TpCut cut;
      ASSERT_TRUE(genai::vidu_s3::cut_of(sh, rc.heads, false, &cut, &err));
      claim = genai::MetalViduS3Refiner::weight_bytes(dir, rc, cut);
      genai::MetalViduS3Refiner::Options opt;
      opt.tp = sh;
      {
        // The pipelines a first load builds, outside the measurement.
        genai::MetalViduS3Refiner::Options warm = opt;
        warm.layers = {0};
        auto w = genai::MetalViduS3Refiner::load(
            genai::WeightSet::open(dir, nullptr), mc, rc, warm, &err);
        ASSERT_TRUE(w != nullptr);
      }
      base = mc->memory_budget_settled().allocated;
      auto m = genai::MetalViduS3Refiner::load(
          genai::WeightSet::open(dir, nullptr), mc, rc, opt, &err);
      if (!m) { std::printf("[vidu_s3] load: %s\n", err.c_str()); }
      ASSERT_TRUE(m != nullptr);
      if (!m) { return; }
      top = mc->memory_budget_settled().allocated;
      held = m->resident_bytes();
    } else {
      genai::vidu_s3::Config cfg;
      ASSERT_TRUE(genai::vidu_s3::config_from_dir(dir, &cfg, &err));
      moe = MetalViduS3Backbone::moe_blocks(dir);
      claim = MetalViduS3Backbone::trunk_bytes(dir, 0, sh) +
              (moe > 0 ? 2 * MetalViduS3Backbone::expert_block_bytes(dir, sh)
                       : 0);
      MetalViduS3Backbone::Options opt;
      opt.times = genai::vidu_s3::schedule_times(cfg.avatar());
      opt.resident_moe = 0;
      opt.tp = sh;
      {
        MetalViduS3Backbone::Options warm = opt;
        warm.layers = {0};
        auto w = MetalViduS3Backbone::load(
            genai::WeightSet::open(dir, nullptr), mc, cfg, warm, &err);
        ASSERT_TRUE(w != nullptr);
      }
      base = mc->memory_budget_settled().allocated;
      auto m = MetalViduS3Backbone::load(genai::WeightSet::open(dir, nullptr),
                                         mc, cfg, opt, &err);
      if (!m) { std::printf("[vidu_s3] load: %s\n", err.c_str()); }
      ASSERT_TRUE(m != nullptr);
      if (!m) { return; }
      top = mc->memory_budget_settled().allocated;
      held = m->resident_bytes();
      streamed = m->streamed_moe();
      held_moe = m->held_moe();
    }
    const std::size_t grew = top > base ? top - base : 0;
    std::printf("[vidu_s3] %s rank %d of [0, %d) / [%d, 32): held %.3f GB, "
                "claimed %.3f GB (held - claimed %+.3f MB), device +%.3f "
                "GB; MoE blocks %d, %d streamed, %d held\n",
                c.model, c.r, c.h, c.h, held / 1e9, claim / 1e9,
                ((double)held - (double)claim) / 1048576.0, grew / 1e9, moe,
                streamed, held_moe);
    const std::uint64_t off = held > claim ? held - claim : claim - held;
    EXPECT_TRUE(off < (1ull << 20));
    EXPECT_TRUE(grew <= held + (1ull << 20));
    EXPECT_TRUE(held_moe == 0 && streamed == moe);
  }
}

// ---- the refine pass's windows ---------------------------------------------
//
// run_refiner against each window rebuilt by hand from the models'
// pieces: the windows the release makes of the low-resolution chunks,
// each new frame's noise from its own seed, Avatar's DAC rows (25 a
// window, the last two of the previous one ahead of them), the frames a
// window keeps, the decode streamed across windows, and every later
// window's reference the previous window's last DECODED frame encoded
// again. One real refiner block (the arithmetic has its own test); the
// whole VAE. Env: VPIPE_VIDU_S3_TEST_MODEL_PATH, VPIPE_WAN22_VAE_PATH.

namespace {

#define VIDU_REQUIRE(c)                                                    \
  if (!(c)) {                                                              \
    std::printf("[vidu_s3] FAILED: %s (line %d)\n", #c, __LINE__);        \
    return false;                                                          \
  }

std::vector<float>
gauss_(std::size_t n, std::uint32_t seed, float sd)
{
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.0f, sd);
  std::vector<float> v(n);
  for (auto& x : v) { x = d(g); }
  return v;
}

// Frame t of a planar [C, T, hw] block.
std::vector<float>
frame_of_(const std::vector<float>& v, int C, int T, std::size_t hw, int t)
{
  std::vector<float> o((std::size_t)C * hw);
  for (int c = 0; c < C; ++c) {
    std::memcpy(o.data() + (std::size_t)c * hw,
                v.data() + ((std::size_t)c * T + t) * hw, hw * 4);
  }
  return o;
}

// Frames concatenated in time: each [C, T_i, hw].
std::vector<float>
cat_frames_(const std::vector<std::vector<float>>& parts,
            const std::vector<int>& ts, int C, std::size_t hw)
{
  int T = 0;
  for (const int t : ts) { T += t; }
  std::vector<float> o((std::size_t)C * T * hw);
  int t0 = 0;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    for (int c = 0; c < C; ++c) {
      std::memcpy(o.data() + ((std::size_t)c * T + t0) * hw,
                  parts[i].data() + (std::size_t)c * ts[i] * hw,
                  (std::size_t)ts[i] * hw * 4);
    }
    t0 += ts[i];
  }
  return o;
}

bool
refine_windows_follow_(const char* task)
{
  const char* root = env_("VPIPE_VIDU_S3_TEST_MODEL_PATH");
  const char* enc = env_("VPIPE_WAN22_VAE_PATH");
  if (root == nullptr || enc == nullptr) {
    std::printf("[vidu_s3] VPIPE_VIDU_S3_TEST_MODEL_PATH / "
                "VPIPE_WAN22_VAE_PATH unset: skipped\n");
    return true;
  }
  namespace vs = genai::vidu_s3;
  const std::string dir =
      (fs::path(root) / "refiner" / task / "quantized").string();
  vs::RefinerConfig cfg;
  std::string err;
  VIDU_REQUIRE(vs::refiner_config_from_dir(dir, &cfg, &err));
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  VIDU_REQUIRE(mc != nullptr);
  genai::MetalViduS3Refiner::Options opt;
  opt.layers = {0};
  auto r = genai::MetalViduS3Refiner::load(
      genai::WeightSet::open(dir, nullptr), mc, cfg, opt, &err);
  if (!r) { std::printf("[vidu_s3] refiner: %s\n", err.c_str()); }
  VIDU_REQUIRE(r != nullptr);
  const std::string dec =
      (fs::path(root) / "lightvae" / "decoder.safetensors").string();
  auto vae = genai::MetalViduS3Vae::load(
      genai::WeightSet::open(enc, nullptr),
      genai::WeightSet::open(dec, nullptr), mc, &err);
  if (!vae) { std::printf("[vidu_s3] vae: %s\n", err.c_str()); }
  VIDU_REQUIRE(vae != nullptr);

  const bool avatar = cfg.avatar();
  const int C = cfg.video_ch, h = 4, w = 6;
  const std::size_t hw = (std::size_t)h * w, hw2 = 4 * hw;
  const int H2 = 2 * h, W2 = 2 * w, PH = 16 * H2, PW = 16 * W2;
  const std::size_t plane = (std::size_t)PH * PW;
  std::vector<int> frames =
      avatar ? std::vector<int>{1, 3, 3} : std::vector<int>{1, 1, 1};
  std::vector<std::vector<float>> chunks;
  for (std::size_t i = 0; i < frames.size(); ++i) {
    chunks.push_back(gauss_((std::size_t)C * frames[i] * hw,
                            100 + (std::uint32_t)i, 0.8f));
  }
  const int dac_tokens = 8 + 25 * 2;
  const std::vector<float> dac =
      gauss_((std::size_t)cfg.dac_ch * dac_tokens, 7, 1.0f);
  const std::vector<float> hr_ref = gauss_((std::size_t)C * hw2, 9, 0.8f);
  const std::uint64_t seed = 1234;

  vs::RefineRequest rq;
  rq.seed = seed;
  if (avatar) {
    rq.hr_ref = hr_ref.data();
    rq.dac = dac.data();
    rq.dac_tokens = dac_tokens;
  }
  std::vector<std::vector<float>> got_pix;   // one [3, plane] a frame
  std::vector<int> got_at;
  rq.frames = [&](const float* rgb, int f0, int n, int H, int W) {
    if (H != PH || W != PW) { return false; }
    for (int f = 0; f < n; ++f) {
      std::vector<float> p((std::size_t)3 * plane);
      for (int c = 0; c < 3; ++c) {
        std::memcpy(p.data() + (std::size_t)c * plane,
                    rgb + ((std::size_t)c * n + f) * plane, plane * 4);
      }
      got_pix.push_back(std::move(p));
      got_at.push_back(f0 + f);
    }
    return true;
  };
  int windows_seen = 0;
  rq.progress = [&](int done, int total) {
    windows_seen = done;
    return total == vs::refine_windows(cfg, (int)chunks.size());
  };
  std::vector<float> hr;
  // The pass's device growth against what the stage books for it: the
  // refiner's widest window, the decode session and the reference's
  // encode (open together).
  const std::uint64_t booked =
      genai::MetalViduS3Refiner::run_bytes(cfg, h, w) +
      genai::MetalViduS3Vae::decode_scratch_bytes(2 * h, 2 * w) +
      genai::MetalViduS3Vae::encode_scratch_bytes(
          2 * h * genai::MetalViduS3Vae::kStride,
          2 * w * genai::MetalViduS3Vae::kStride);
  const std::size_t base = mc->memory_budget_settled().allocated;
  std::atomic<std::size_t> peak{base};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t a = mc->memory_budget().allocated;
      if (a > peak.load()) { peak.store(a); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  const std::uint64_t meter0 = meter_now_();
  const std::uint64_t rc0 = r->flops_counted(), vc0 = vae->flops_counted();
  vs::RefineTimes times;
  rq.times = &times;
  const bool ran =
      vs::run_refiner(*r, *vae, rq, chunks, frames, h, w, &hr, &err);
  done.store(true);
  sampler.join();
  {
    const std::uint64_t rf = r->flops_counted() - rc0;
    const std::uint64_t vf = vae->flops_counted() - vc0;
    std::printf("[vidu_s3] %s refine: %d windows, refiner %.3f s, decode "
                "%.3f s (%d frames), re-encode %.3f s, host %.3f s\n",
                task, times.windows, times.refine_s, times.decode_s,
                times.decoded, times.encode_s, times.host_s);
    VIDU_REQUIRE(meter_saw_(task, meter0, rf + vf));
    VIDU_REQUIRE(times.refine_flops == rf);
    VIDU_REQUIRE(times.decode_flops + times.encode_flops == vf);
    VIDU_REQUIRE(times.windows > 0 && times.decode_flops > 0);
  }
  if (!ran) {
    std::printf("[vidu_s3] run_refiner: %s\n", err.c_str());
    return false;
  }
  {
    const std::size_t top =
        std::max(peak.load(), mc->memory_budget().allocated);
    const std::size_t grew = top > base ? top - base : 0;
    std::printf("[vidu_s3] %s refine: device +%.2f MB against %.2f "
                "booked, %d regrown\n",
                task, grew / 1048576.0, booked / 1048576.0,
                r->scratch_regrowths());
    VIDU_REQUIRE(grew <= booked);
    VIDU_REQUIRE(r->scratch_regrowths() == 0);
  }
  const int nw = vs::refine_windows(cfg, (int)chunks.size());
  VIDU_REQUIRE(windows_seen == nw);
  int total_t = 0;
  for (const int t : frames) { total_t += t; }
  VIDU_REQUIRE(hr.size() == (std::size_t)C * total_t * hw2);
  // Pixel frames: 1 for the first latent, 4 a latent after.
  const int want_pix = 1 + 4 * (total_t - 1);
  std::printf("[vidu_s3] %s: %d windows, %d latent frames, %zu decoded\n",
              task, nw, total_t, got_pix.size());
  VIDU_REQUIRE((int)got_pix.size() == want_pix);
  for (int i = 0; i < want_pix; ++i) { VIDU_REQUIRE(got_at[i] == i); }

  // BY HAND. The windows of the low-resolution chunks.
  std::vector<std::vector<float>> win;
  std::vector<int> wt;
  if (avatar) {
    win.push_back(cat_frames_({chunks[0], chunks[1]}, {1, 3}, C, hw));
    wt.push_back(4);
    win.push_back(chunks[2]);
    wt.push_back(3);
  } else {
    win = chunks;
    wt = frames;
  }
  VIDU_REQUIRE((int)win.size() == nw);
  std::vector<float> ref = hr_ref, prev_lr;
  int start = 0, out_t = 0, pix0 = 0;
  for (int i = 0; i < nw; ++i) {
    const bool first = i == 0;
    const int T = wt[i];
    const int prefix = (avatar || !first) ? 1 : 0;
    const std::vector<float> lr =
        first ? win[i] : cat_frames_({prev_lr, win[i]}, {1, T}, C, hw);
    const int LT = first ? T : T + 1;
    const int first_new = start + ((avatar && first) ? 1 : 0);
    std::vector<std::vector<float>> nz;
    std::vector<int> ones;
    for (int o = 0; o < LT - prefix; ++o) {
      genai::TorchCpuRandn g(vs::refiner_noise_seed(seed, first_new + o));
      nz.push_back(g.randn((std::size_t)C * hw2));
      ones.push_back(1);
    }
    const std::vector<float> noise = cat_frames_(nz, ones, C, hw2);
    // Avatar: columns [8 + 25 i - 2, 8 + 25 (i + 1)) after the first
    // window, [8, 33) on it.
    std::vector<float> audio;
    int atok = 0;
    if (avatar) {
      const int a0 = first ? 8 : 8 + 25 * i - 2, a1 = 8 + 25 * (i + 1);
      atok = a1 - a0;
      audio.resize((std::size_t)cfg.dac_ch * atok);
      for (int c = 0; c < cfg.dac_ch; ++c) {
        std::memcpy(audio.data() + (std::size_t)c * atok,
                    dac.data() + (std::size_t)c * dac_tokens + a0,
                    (std::size_t)atok * 4);
      }
    }
    genai::MetalViduS3Refiner::Input in;
    in.lr = lr.data();
    in.T = LT;
    in.h = h;
    in.w = w;
    in.prefix = prefix;
    in.ref = prefix ? ref.data() : nullptr;
    in.noise = noise.data();
    in.audio = avatar ? audio.data() : nullptr;
    in.audio_tokens = atok;
    in.sel = avatar ? 1 : LT - 1;
    std::vector<float> out;
    VIDU_REQUIRE(r->refine(in, &out, &err));
    const int keep0 = (avatar && first) ? 0 : prefix;
    const int nk = LT - keep0;
    for (int f = 0; f < nk; ++f) {
      const std::vector<float> a = frame_of_(out, C, LT, hw2, keep0 + f);
      const std::vector<float> b = frame_of_(hr, C, total_t, hw2, out_t + f);
      VIDU_REQUIRE(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
    }
    // The decoded frames the callback saw: the window's latents decoded
    // in one session from the first window on (the stream's state carried).
    out_t += nk;
    pix0 += first ? 1 + 4 * (nk - 1) : 4 * nk;
    if (i + 1 < nw) {
      const std::vector<float>& last = got_pix[(std::size_t)pix0 - 1];
      ref.assign((std::size_t)C * hw2, 0.0f);
      VIDU_REQUIRE(vae->encode_image(last.data(), PH, PW, ref.data(), &err));
    }
    prev_lr = frame_of_(win[i], C, T, hw, T - 1);
    start += T;
  }
  // The decode itself, again in one session: the same frames.
  VIDU_REQUIRE(vae->decode_begin(H2, W2, &err));
  std::vector<float> pix((std::size_t)3 * 4 * plane);
  int seen = 0;
  for (int t = 0; t < total_t; ++t) {
    const std::vector<float> z = frame_of_(hr, C, total_t, hw2, t);
    int n = 0;
    VIDU_REQUIRE(vae->decode_frame(z.data(), pix.data(), &n, &err));
    for (int f = 0; f < n; ++f) {
      for (int c = 0; c < 3; ++c) {
        VIDU_REQUIRE(std::memcmp(
                         pix.data() + ((std::size_t)c * n + f) * plane,
                         got_pix[(std::size_t)seen].data() +
                             (std::size_t)c * plane,
                         plane * 4) == 0);
      }
      ++seen;
    }
  }
  vae->decode_end();
  VIDU_REQUIRE(seen == want_pix);
  std::printf("[vidu_s3] %s: every window and frame as rebuilt\n", task);
  return true;
}

#undef VIDU_REQUIRE

}  // namespace

TEST(vidu_s3, avatar_refine_windows_follow_the_release)
{
  EXPECT_TRUE(refine_windows_follow_("avatar"));
}

TEST(vidu_s3, editing_refine_windows_follow_the_release)
{
  EXPECT_TRUE(refine_windows_follow_("editing"));
}
