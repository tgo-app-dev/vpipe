// minimax-h3-controlnet.cc -- VideoX-Fun's MiniMax-H3 ControlNet
// (MetalMiniMaxH3Transformer::attach_control) against a restatement of
// the reference's forward.
//
// The golden (tools/dump_minimax_h3_controlnet_golden.py) is one forward
// of the FL2VA DiT cut to two main blocks, with the release's first two
// control blocks placed at 0 and 1, on a T2VA sequence [text | audio |
// video] with random condition rows; its fp32 run is the truth, its bf16
// run the bar -- and the same forward without the ControlNet, so the
// base is held to it too and the condition is seen to MOVE the output.
//
//   VPIPE_MINIMAX_H3_TEST_MODEL_PATH=<FL2VA, or its two-block cut>
//   VPIPE_MINIMAX_H3_CONTROLNET_PATH=<the release's .safetensors or dir>
//   VPIPE_MINIMAX_H3_CONTROLNET_GOLDEN=<dumper --out> vpipe_test \
//       --filter 'minimax_h3_controlnet*'
//
// The host half (minimax-h3-control-rows: the inpaint mask fitted to the
// clip, its visibility map, the condition rows) against the dumper's
// `rows` golden, which builds them with torch's own resizes as the
// release's pipeline does -- no weights:
//
//   VPIPE_MINIMAX_H3_CONTROLNET_ROWS_GOLDEN=<dumper rows --out>

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "plugin/plugin-abi.h"
#include "plugin/plugin-context.h"
#include "stages/model-detect.h"
#include "stages/vae-encode-stage.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-control-rows.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using metal_compute::SharedBuffer;
namespace h3t = vpipe::genai::minimax_h3;

namespace {

std::string
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr ? std::string(v) : std::string();
}

std::uint16_t
bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float
f32_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& b)
{
  if (a.size() != b.size() || a.empty()) { return 1e9; }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * b[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : 1e9;
}

struct Golden {
  std::filesystem::path dir;
  FlexData man;
  int geti(const char* k, int d) const
  {
    auto o = man.as_object();
    return o.contains(k) ? (int)o.at(k).as_int(d) : d;
  }
  double getr(const char* k, double d) const
  {
    auto o = man.as_object();
    return o.contains(k) ? o.at(k).as_real(d) : d;
  }
  template <typename T>
  std::vector<T>
  raw(const std::string& file) const
  {
    std::ifstream in(dir / file, std::ios::binary);
    std::vector<T> v;
    if (!in) { return v; }
    in.seekg(0, std::ios::end);
    const std::streamoff n = in.tellg();
    in.seekg(0, std::ios::beg);
    v.resize((std::size_t)n / sizeof(T));
    in.read(reinterpret_cast<char*>(v.data()), n);
    return v;
  }
  std::vector<float> f32(const std::string& nm) const
  {
    return raw<float>(nm + ".f32");
  }
};

bool
load_golden_(Golden* g)
{
  const std::string d = env_("VPIPE_MINIMAX_H3_CONTROLNET_GOLDEN");
  if (d.empty() || env_("VPIPE_MINIMAX_H3_TEST_MODEL_PATH").empty() ||
      env_("VPIPE_MINIMAX_H3_CONTROLNET_PATH").empty()) {
    return false;
  }
  g->dir = d;
  std::ifstream mf(g->dir / "control.json");
  if (!mf) { return false; }
  try {
    g->man = FlexData::from_json(mf);
  } catch (...) {
    return false;
  }
  return g->man.is_object();
}

SharedBuffer
up_bf16_(metal_compute::MetalCompute* mc, const std::vector<float>& v)
{
  SharedBuffer b =
      mc->make_shared_buffer(std::max<std::size_t>(v.size(), 1) * 2);
  auto* d = static_cast<std::uint16_t*>(b.contents());
  for (std::size_t i = 0; i < v.size(); ++i) { d[i] = bf16_(v[i]); }
  return b;
}

std::vector<int>
places_(const Golden& g)
{
  std::vector<int> p;
  auto o = g.man.as_object();
  if (!o.contains("places")) { return p; }
  const FlexData a = o.at("places");
  for (const auto& e : a.as_array()) { p.push_back((int)e.as_int(0)); }
  return p;
}

// One forward of the golden's sequence: the DiT (two blocks), its inputs,
// and the condition's embedding.
struct Rig {
  Session sess;
  metal_compute::MetalCompute* mc = nullptr;
  MetalMiniMaxH3Transformer::Config cfg;
  std::unique_ptr<MetalMiniMaxH3Transformer> model;
  h3t::PackedLayout L;
  SharedBuffer text, vx, ax, ctl;
  std::vector<float> uniq;
  std::vector<int> idx;

  bool
  load(const Golden& g, bool stream_dit)
  {
    mc = sess.metal_compute();
    const std::string root = env_("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
    if (mc == nullptr) { return false; }
    std::string cerr;
    if (!MetalMiniMaxH3Transformer::config_from_json(root, cfg, &cerr)) {
      std::printf("  config: %s\n", cerr.c_str());
      return false;
    }
    cfg.n_layers = g.geti("layers", 2);
    model = MetalMiniMaxH3Transformer::load(root, mc, cfg, stream_dit);
    if (model == nullptr) { return false; }
    // Steel's 32-row tile everywhere: two loads compare bit for bit.
    model->set_gemm_route(MetalMiniMaxH3Transformer::GemmRoute::kSteelBm32);
    const int nt = g.geti("n_text", 8);
    const std::vector<int> tags((std::size_t)nt, h3t::kTextTag);
    if (!h3t::build_packed_sequence(tags, g.geti("frames", 2),
                                    g.geti("lh", 12), g.geti("lw", 20),
                                    g.geti("audio_latents", 8), cfg.patch_h,
                                    cfg.patch_w, h3t::kAudioChannels, {},
                                    &L)) {
      return false;
    }
    text = up_bf16_(mc, g.f32("text"));
    vx = up_bf16_(mc, g.f32("video_x"));
    ax = up_bf16_(mc, g.f32("audio_x"));
    const float sv = (float)g.getr("sigma_video", 0.7);
    const float sa = (float)g.getr("sigma_audio", 0.5);
    h3t::build_row_timesteps(L, 1.0f - sv, 1.0f - sa, 1.0f, &uniq, &idx);
    return true;
  }

  bool
  attach(const Golden& g, bool stream_ctl, std::vector<int> places = {},
         bool apply_audio = false)
  {
    MetalMiniMaxH3Transformer::ControlConfig cc;
    cc.places = places.empty() ? places_(g) : std::move(places);
    cc.apply_audio = apply_audio;
    std::string err;
    if (!model->attach_control(env_("VPIPE_MINIMAX_H3_CONTROLNET_PATH"), cc,
                               stream_ctl, &err)) {
      std::printf("  attach: %s\n", err.c_str());
      return false;
    }
    const std::vector<float> rows = g.f32("control_rows");
    const int n = L.num_video_rows;
    const int cols = g.geti("control_cols", 196);
    if (rows.size() != (std::size_t)n * cols) { return false; }
    ctl = model->control_embedding(rows.data(), n, cols, &err);
    if (ctl.empty()) { std::printf("  embed: %s\n", err.c_str()); }
    return !ctl.empty();
  }

  // The forward's bf16 output words, video then audio.
  std::vector<std::uint16_t>
  forward(bool with_control, float scale = 1.0f,
          const std::vector<std::pair<const SharedBuffer*,
                                      float>>& more = {})
  {
    MetalMiniMaxH3Transformer::Step st;
    st.video = &vx;
    st.audio = &ax;
    st.text = &text;
    st.layout = &L;
    st.timesteps = &uniq;
    st.row_timestep_index = &idx;
    st.dense_attention = true;
    st.control = with_control ? &ctl : nullptr;
    st.control_scale = scale;
    for (const auto& [b, k] : more) {
      st.more_controls.push_back(b);
      st.more_control_scales.push_back(k);
    }
    std::string err;
    const auto out = model->forward(st, &err);
    std::vector<std::uint16_t> w;
    if (out.empty()) {
      std::printf("  forward: %s\n", err.c_str());
      return w;
    }
    const int VPE = cfg.video_patch_elems(), AC = cfg.audio_channels;
    const auto* pv = static_cast<const std::uint16_t*>(out.video.contents());
    const auto* pa = static_cast<const std::uint16_t*>(out.audio.contents());
    w.assign(pv, pv + (std::size_t)L.num_video_rows * VPE);
    w.insert(w.end(), pa, pa + (std::size_t)L.num_audio_rows * AC);
    return w;
  }

  std::vector<float>
  video_of(const std::vector<std::uint16_t>& w) const
  {
    const std::size_t n =
        (std::size_t)L.num_video_rows * cfg.video_patch_elems();
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n && i < w.size(); ++i) { v[i] = f32_(w[i]); }
    return v;
  }

  std::vector<float>
  audio_of(const std::vector<std::uint16_t>& w) const
  {
    const std::size_t nv =
        (std::size_t)L.num_video_rows * cfg.video_patch_elems();
    std::vector<float> a;
    for (std::size_t i = nv; i < w.size(); ++i) { a.push_back(f32_(w[i])); }
    return a;
  }
};

std::size_t
diff_(const std::vector<std::uint16_t>& a,
      const std::vector<std::uint16_t>& b)
{
  if (a.size() != b.size() || a.empty()) { return (std::size_t)-1; }
  std::size_t n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { n += a[i] != b[i]; }
  return n;
}

}  // namespace

// The layout the golden was dumped on is the one this builds.
TEST(minimax_h3_controlnet, the_golden_is_this_layout)
{
  Golden g;
  if (!load_golden_(&g)) { return; }
  Rig rig;
  ASSERT_TRUE(rig.load(g, false));
  const std::vector<double> pos = g.raw<double>("pos.f64");
  const std::vector<int> tags = g.raw<int>("tags.i32");
  ASSERT_TRUE(pos.size() == rig.L.position_ids.size());
  ASSERT_TRUE(tags.size() == rig.L.token_tags.size());
  double worst = 0.0;
  int off = 0;
  for (std::size_t i = 0; i < pos.size(); ++i) {
    worst = std::max(worst, std::fabs(pos[i] - rig.L.position_ids[i]));
  }
  for (std::size_t i = 0; i < tags.size(); ++i) {
    off += tags[i] != rig.L.token_tags[i];
  }
  std::printf("[minimax_h3_controlnet] layout: %d rows, positions max "
              "|d| %.3g, %d tags off\n", rig.L.seq_len, worst, off);
  EXPECT_TRUE(worst < 1e-9 && off == 0);
  EXPECT_TRUE(rig.L.seq_len == g.geti("seq", -1));
  EXPECT_TRUE(rig.L.video_start == g.geti("video_start", -1));
  // The row timesteps the reference ran.
  auto o = g.man.as_object();
  const FlexData tu = o.at("t_uniq");
  auto ta = tu.as_array();
  ASSERT_TRUE(ta.size() == rig.uniq.size());
  for (std::size_t i = 0; i < ta.size(); ++i) {
    EXPECT_TRUE((float)ta[i].as_real(0.0) == rig.uniq[i]);
  }
}

// THE FORWARD, against the reference: with the ControlNet, and the base
// without it (the same model); engagement first.
TEST(minimax_h3_controlnet, forward_matches_reference)
{
  Golden g;
  if (!load_golden_(&g)) { return; }
  Rig rig;
  ASSERT_TRUE(rig.load(g, false));
  const std::vector<std::uint16_t> base = rig.forward(false);
  ASSERT_TRUE(rig.attach(g, false));
  ASSERT_TRUE(rig.model->has_control());
  EXPECT_TRUE(rig.model->control_places() == places_(g));
  EXPECT_TRUE(rig.model->control_columns() == g.geti("control_cols", 0));
  const std::vector<std::uint16_t> live = rig.forward(true);
  ASSERT_TRUE(!base.empty() && !live.empty());

  const std::vector<float> rv = g.f32("pred_video_f32");
  const std::vector<float> ra = g.f32("pred_audio_f32");
  const std::vector<float> rb = g.f32("pred_video_base_f32");
  const double ev = rel_l2_(rig.video_of(live), rv);
  const double ea = rel_l2_(rig.audio_of(live), ra);
  const double eb = rel_l2_(rig.video_of(base), rb);
  const double bv = g.getr("pred_video_bf16_rel", 0.0);
  const double ba = g.getr("pred_audio_bf16_rel", 0.0);
  const double bb = g.getr("base_bf16_rel", 0.0);
  const double moves = rel_l2_(rig.video_of(base), rig.video_of(live));
  std::printf("[minimax_h3_controlnet] seq %d: video %.5f (ref bf16 %.5f, "
              "%.2fx), audio %.5f (%.5f, %.2fx); base %.5f (%.5f, %.2fx); "
              "the condition moves the video %.4f (reference %.4f)\n",
              rig.L.seq_len, ev, bv, ev / bv, ea, ba, ea / ba, eb, bb,
              eb / bb, moves, g.getr("control_moves", 0.0));
  EXPECT_TRUE(ev < 1.25 * bv);
  EXPECT_TRUE(ea < 1.25 * ba);
  EXPECT_TRUE(eb < 1.25 * bb);
  // Moved by far more than the arithmetic's own distance, or "matches the
  // reference" says nothing about the ControlNet.
  EXPECT_TRUE(moves > 10.0 * bv);

  // Scale 0: the hints vanish and the base comes back BIT FOR BIT.
  const std::vector<std::uint16_t> zero = rig.forward(true, 0.0f);
  EXPECT_TRUE(diff_(zero, base) == 0);
  // Held, every block kept: what the file's header says it holds.
  const std::size_t held = rig.model->control_bytes();
  const std::size_t file = MetalMiniMaxH3Transformer::control_file_bytes(
      env_("VPIPE_MINIMAX_H3_CONTROLNET_PATH"), false,
      (int)places_(g).size());
  std::printf("[minimax_h3_controlnet] held %zu B, the header %zu B\n",
              held, file);
  EXPECT_TRUE(held == file);
  // Detached: the base again.
  rig.model->detach_control();
  EXPECT_TRUE(!rig.model->has_control());
  EXPECT_TRUE(rig.model->control_bytes() == 0);
  EXPECT_TRUE(diff_(rig.forward(false), base) == 0);
}

// Every way the stacks can run gives the same bits: the control blocks
// streamed, the main stack streamed, the forward banded.
TEST(minimax_h3_controlnet, holds_and_bands_agree)
{
  Golden g;
  if (!load_golden_(&g)) { return; }
  std::vector<std::uint16_t> kept;
  {
    Rig rig;
    ASSERT_TRUE(rig.load(g, false));
    ASSERT_TRUE(rig.attach(g, false));
    kept = rig.forward(true);
    ASSERT_TRUE(!kept.empty());
  }
  {
    Rig rig;
    ASSERT_TRUE(rig.load(g, false));
    ASSERT_TRUE(rig.attach(g, true));
    const std::vector<std::uint16_t> w = rig.forward(true);
    const std::size_t held = rig.model->control_bytes();
    const std::size_t plan = MetalMiniMaxH3Transformer::control_file_bytes(
        env_("VPIPE_MINIMAX_H3_CONTROLNET_PATH"), true);
    std::printf("[minimax_h3_controlnet] control streamed: %zu differ; "
                "held %zu B, planned %zu B\n", diff_(w, kept), held, plan);
    EXPECT_TRUE(diff_(w, kept) == 0);
    EXPECT_TRUE(held < plan);
  }
  {
    Rig rig;
    ASSERT_TRUE(rig.load(g, true));
    ASSERT_TRUE(rig.attach(g, true));
    const std::vector<std::uint16_t> w = rig.forward(true);
    std::printf("[minimax_h3_controlnet] both streamed: %zu differ\n",
                diff_(w, kept));
    EXPECT_TRUE(diff_(w, kept) == 0);
  }
  // Banded: a band of 128 rows, where the sequence holds two.
  {
    Rig rig;
    ASSERT_TRUE(rig.load(g, false));
    ASSERT_TRUE(rig.attach(g, false));
    if (rig.L.seq_len < 256) {
      std::printf("[minimax_h3_controlnet] banded: SKIPPED, %d rows hold "
                  "no two bands (dump with --frames 3 --lh 16 --lw 40)\n",
                  rig.L.seq_len);
      return;
    }
    ::setenv("VPIPE_H3_BAND_ROWS", "128", 1);
    const std::vector<std::uint16_t> w = rig.forward(true);
    const int band = rig.model->last_band_rows();
    ::unsetenv("VPIPE_H3_BAND_ROWS");
    std::printf("[minimax_h3_controlnet] banded at %d rows: %zu differ\n",
                band, diff_(w, kept));
    EXPECT_TRUE(band > 0);
    EXPECT_TRUE(diff_(w, kept) == 0);
  }
}

// SEVERAL CONTROLS (a depth and a pose, chained as ComfyUI chains its
// ControlNets): each its own stream through the control blocks, the hints
// summed at their strengths. A second at strength 0 is the first alone,
// bit for bit; the first twice at 0.4 and 0.6 is it once at 1 (to bf16's
// rounding of the two hints); another condition moves the clip, banded
// as whole.
TEST(minimax_h3_controlnet, several_controls_add_their_hints)
{
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_SEVERAL_CONTROLS) ==
              "minimax-h3-several-controls/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-several-controls/1"));
  Golden g;
  if (!load_golden_(&g)) { return; }
  Rig rig;
  ASSERT_TRUE(rig.load(g, false));
  ASSERT_TRUE(rig.attach(g, false));
  const std::vector<std::uint16_t> base = rig.forward(false);
  const std::vector<std::uint16_t> one = rig.forward(true);
  ASSERT_TRUE(!base.empty() && !one.empty());
  const std::vector<std::uint16_t> plus_zero =
      rig.forward(true, 1.0f, {{&rig.ctl, 0.0f}});
  std::printf("[minimax_h3_controlnet] a second control at 0: %zu differ\n",
              diff_(plus_zero, one));
  EXPECT_TRUE(diff_(plus_zero, one) == 0);

  const std::vector<std::uint16_t> split =
      rig.forward(true, 0.4f, {{&rig.ctl, 0.6f}});
  const double moves = rel_l2_(rig.video_of(base), rig.video_of(one));
  const double apart = rel_l2_(rig.video_of(split), rig.video_of(one));
  std::printf("[minimax_h3_controlnet] 0.4 + 0.6 against 1: %.5f (the "
              "condition moves it %.4f)\n", apart, moves);
  EXPECT_TRUE(apart < 0.05 * moves);

  // Another condition: the rows negated.
  std::vector<float> rows = g.f32("control_rows");
  for (float& v : rows) { v = -v; }
  const int cols = g.geti("control_cols", 196);
  std::string err;
  SharedBuffer other = rig.model->control_embedding(
      rows.data(), (int)(rows.size() / (std::size_t)cols), cols, &err);
  ASSERT_TRUE(!other.empty());
  // STREAMS APART: the first at 0 beside `other` at 1 is `other` alone,
  // bit for bit (a 0 hint adds exactly) -- a further stream reading the
  // first's condition or stream would not be.
  {
    const std::vector<std::uint16_t> beside =
        rig.forward(true, 0.0f, {{&other, 1.0f}});
    std::swap(rig.ctl, other);
    const std::vector<std::uint16_t> alone = rig.forward(true, 1.0f);
    std::swap(rig.ctl, other);
    std::printf("[minimax_h3_controlnet] the first at 0 beside another at "
                "1, against that one alone: %zu differ\n",
                diff_(beside, alone));
    EXPECT_TRUE(diff_(beside, alone) == 0);
  }
  const std::vector<std::uint16_t> two =
      rig.forward(true, 0.5f, {{&other, 0.5f}});
  // The ORDER swapped: the same sum, to bf16's rounding.
  {
    std::swap(rig.ctl, other);
    const std::vector<std::uint16_t> swapped =
        rig.forward(true, 0.5f, {{&other, 0.5f}});
    std::swap(rig.ctl, other);
    const double d = rel_l2_(rig.video_of(swapped), rig.video_of(two));
    std::printf("[minimax_h3_controlnet] the two in the other order: "
                "%.5f\n", d);
    EXPECT_TRUE(d < 0.05 * moves);
  }
  const double moved = rel_l2_(rig.video_of(two), rig.video_of(one));
  std::printf("[minimax_h3_controlnet] another control beside it moves the "
              "clip %.4f\n", moved);
  EXPECT_TRUE(moved > 0.1 * moves);
  if (rig.L.seq_len >= 256) {
    ::setenv("VPIPE_H3_BAND_ROWS", "128", 1);
    const std::vector<std::uint16_t> banded =
        rig.forward(true, 0.5f, {{&other, 0.5f}});
    ::unsetenv("VPIPE_H3_BAND_ROWS");
    std::printf("[minimax_h3_controlnet] two controls banded: %zu "
                "differ\n", diff_(banded, two));
    EXPECT_TRUE(diff_(banded, two) == 0);
  }
  // What two book: a stream each, the hint and one apart.
  const auto& c = rig.cfg;
  EXPECT_TRUE(MetalMiniMaxH3Transformer::control_scratch_bytes(c, 1000, 2) ==
              2 * MetalMiniMaxH3Transformer::control_scratch_bytes(c, 1000));
}

// NO HINT ON A CONDITION'S ROWS: on a layout whose first latent frame is
// a condition run (as a first frame's anchor lies) and whose soundtrack
// leads with condition rows (a guide's audio), the hint the forward adds
// is zero on every condition row -- the soundtrack's too, though this
// ControlNet applies to the soundtrack -- and not on the clip's own.
TEST(minimax_h3_controlnet, no_hint_on_a_conditions_rows)
{
  Golden g;
  if (!load_golden_(&g)) { return; }
  Rig rig;
  ASSERT_TRUE(rig.load(g, false));
  ASSERT_TRUE(rig.attach(g, false, {}, /*apply_audio=*/true));
  auto& L = rig.L;
  ASSERT_TRUE(L.video_runs.size() == 1 && L.audio_runs.size() == 1);
  const int per = (g.geti("lh", 12) / rig.cfg.patch_h) *
                  (g.geti("lw", 20) / rig.cfg.patch_w);
  const h3t::RowRun v = L.video_runs[0];
  ASSERT_TRUE(v.count > per && L.audio_runs[0].count > 4);
  L.video_runs = {{v.start, per}, {v.start + per, v.count - per}};
  L.video_start = v.start + per;
  L.condition_start = v.start;
  L.num_condition_rows = per;
  L.num_condition_video_rows = per;
  L.num_video_rows -= per;
  L.num_condition_audio_rows = 4;
  ASSERT_TRUE(!rig.forward(true).empty());
  const SharedBuffer& hint = rig.model->control_hint_for_test();
  const int H = rig.cfg.hidden;
  ASSERT_TRUE(hint.byte_size() >= (std::size_t)L.seq_len * H * 2);
  const auto* w = static_cast<const std::uint16_t*>(hint.contents());
  auto zero_rows = [&](int r0, int n) {
    for (std::size_t i = (std::size_t)r0 * H; i < (std::size_t)(r0 + n) * H;
         ++i) {
      if ((w[i] & 0x7fff) != 0) { return false; }
    }
    return true;
  };
  const int a0 = L.audio_runs[0].start;
  const bool cond_video = zero_rows(v.start, per);
  const bool cond_audio = zero_rows(a0, 4);
  const bool clip_video = zero_rows(v.start + per, v.count - per);
  const bool clip_audio = zero_rows(a0 + 4, L.audio_runs[0].count - 4);
  std::printf("[minimax_h3_controlnet] hints zero: condition video %d, "
              "condition audio %d; the clip's video %d, its audio %d\n",
              cond_video, cond_audio, clip_video, clip_audio);
  EXPECT_TRUE(cond_video && cond_audio);
  EXPECT_TRUE(!clip_video && !clip_audio);
}

// What a control forward allocates beyond the plain forward's is what the
// stage books for it: the control stream and its hint (control_scratch_
// bytes) and, streamed, one control block at a time (the file's streamed
// figure less what attach_control holds). The condition's projected rows
// are control_rows_bytes.
TEST(minimax_h3_controlnet, a_control_forward_allocates_what_it_books)
{
  Golden g;
  if (!load_golden_(&g)) { return; }
  const std::string path = env_("VPIPE_MINIMAX_H3_CONTROLNET_PATH");
  auto peak = [](Rig& rig, bool with_control) {
    const std::int64_t d0 =
        (std::int64_t)rig.mc->memory_budget().allocated;
    std::atomic<bool> done{false};
    std::atomic<std::int64_t> dp{d0};
    std::thread sampler([&]() {
      while (!done.load()) {
        const std::int64_t d =
            (std::int64_t)rig.mc->memory_budget().allocated;
        if (d > dp.load()) { dp.store(d); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    const bool ok = !rig.forward(with_control).empty();
    done.store(true);
    sampler.join();
    return ok ? (double)(dp.load() - d0) : -1.0;
  };
  const double MB = 1048576.0;
  for (const bool stream : {false, true}) {
    Rig rig;
    ASSERT_TRUE(rig.load(g, false));
    (void)rig.forward(false);           // the forward's own scratch made
    const double base = peak(rig, false);
    ASSERT_TRUE(rig.attach(g, stream));
    const int seq = rig.L.seq_len;
    const std::size_t rows = MetalMiniMaxH3Transformer::control_rows_bytes(
        rig.cfg, rig.L.num_video_rows);
    EXPECT_TRUE(rig.ctl.byte_size() <= rows);
    const double live = peak(rig, true);
    ASSERT_TRUE(base >= 0.0 && live >= 0.0);
    const std::size_t block =
        stream ? MetalMiniMaxH3Transformer::control_file_bytes(path, true) -
                     rig.model->control_bytes()
               : 0;
    const double booked =
        (double)(MetalMiniMaxH3Transformer::control_scratch_bytes(rig.cfg,
                                                                  seq) +
                 block);
    std::printf("[minimax_h3_controlnet] %s: %d rows, the plain forward "
                "grew %.2f MB, the control forward %.2f -- %.2f more, "
                "booked %.2f (rows %.2f of %.2f booked)\n",
                stream ? "streamed" : "held", seq, base / MB, live / MB,
                (live - base) / MB, booked / MB,
                (double)rig.ctl.byte_size() / MB, (double)rows / MB);
    EXPECT_TRUE(live - base <= booked);
    // And booked by what it needs, not by a margin it never meets.
    EXPECT_TRUE(live - base >= 0.5 * booked);
    // TWO controls: a stream each and a hint apart, as
    // control_scratch_bytes(seq, 2) books them.
    {
      const std::int64_t d0 =
          (std::int64_t)rig.mc->memory_budget().allocated;
      std::atomic<bool> done{false};
      std::atomic<std::int64_t> dp{d0};
      std::thread sampler([&]() {
        while (!done.load()) {
          const std::int64_t d =
              (std::int64_t)rig.mc->memory_budget().allocated;
          if (d > dp.load()) { dp.store(d); }
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
      });
      const bool ok = !rig.forward(true, 0.5f, {{&rig.ctl, 0.5f}}).empty();
      done.store(true);
      sampler.join();
      ASSERT_TRUE(ok);
      // Grown past what the one-control forward left allocated.
      const double more = (double)(dp.load() - d0);
      const double two_booked =
          (double)(MetalMiniMaxH3Transformer::control_scratch_bytes(
                       rig.cfg, seq, 2) -
                   MetalMiniMaxH3Transformer::control_scratch_bytes(
                       rig.cfg, seq, 1));
      std::printf("[minimax_h3_controlnet] %s, two controls: %.2f MB more "
                  "than one, booked %.2f\n", stream ? "streamed" : "held",
                  more / MB, two_booked / MB);
      // (Less the plain forward's own growth, as above.)
      EXPECT_TRUE(more - base <= two_booked + (double)block);
      EXPECT_TRUE(more - base >= 0.5 * two_booked);
      // And a later one-control forward lets the hint apart go.
      const std::size_t before =
          (std::size_t)rig.mc->memory_budget().allocated;
      ASSERT_TRUE(!rig.forward(true).empty());
      const std::size_t after =
          (std::size_t)rig.mc->memory_budget().allocated;
      std::printf("[minimax_h3_controlnet] one control after two: %.2f MB "
                  "let go\n", ((double)before - (double)after) / MB);
      EXPECT_TRUE(after < before);
    }
  }
}

// What the reference refuses, refused here, by name.
TEST(minimax_h3_controlnet, refusals)
{
  Golden g;
  if (!load_golden_(&g)) { return; }
  Rig rig;
  ASSERT_TRUE(rig.load(g, false));
  MetalMiniMaxH3Transformer::ControlConfig cc;
  std::string err;
  const std::string path = env_("VPIPE_MINIMAX_H3_CONTROLNET_PATH");
  // Places past the DiT, or falling.
  cc.places = {0, 2};
  EXPECT_TRUE(!rig.model->attach_control(path, cc, false, &err));
  cc.places = {1, 0};
  EXPECT_TRUE(!rig.model->attach_control(path, cc, false, &err));
  // Not a ControlNet: the DiT's own checkpoint.
  cc.places = {0};
  EXPECT_TRUE(!rig.model->attach_control(
      env_("VPIPE_MINIMAX_H3_TEST_MODEL_PATH"), cc, false, &err));
  std::printf("[minimax_h3_controlnet] %s\n", err.c_str());
  EXPECT_TRUE(!rig.model->has_control());
  // A condition and no ControlNet.
  ASSERT_TRUE(rig.attach(g, false));
  SharedBuffer keep = std::move(rig.ctl);
  rig.model->detach_control();
  rig.ctl = std::move(keep);
  EXPECT_TRUE(rig.forward(true).empty());
  // A condition wider than control_proj_in.
  ASSERT_TRUE(rig.attach(g, false));
  std::vector<float> wide((std::size_t)4 * 197, 0.5f);
  EXPECT_TRUE(
      rig.model->control_embedding(wide.data(), 4, 197, &err).empty());
  // Narrower: padded with zeros, as the reference pads it.
  std::vector<float> narrow((std::size_t)4 * 100, 0.5f);
  std::vector<float> padded((std::size_t)4 * 196, 0.0f);
  for (int r = 0; r < 4; ++r) {
    std::copy(narrow.begin() + r * 100, narrow.begin() + (r + 1) * 100,
              padded.begin() + r * 196);
  }
  SharedBuffer a = rig.model->control_embedding(narrow.data(), 4, 100,
                                                &err);
  SharedBuffer b = rig.model->control_embedding(padded.data(), 4, 196,
                                                &err);
  ASSERT_TRUE(!a.empty() && !b.empty());
  EXPECT_TRUE(std::memcmp(a.contents(), b.contents(), a.byte_size()) == 0);
}

// ---- the host half ----------------------------------------------------

TEST(minimax_h3_controlnet, condition_rows_are_the_references)
{
  const std::string d = env_("VPIPE_MINIMAX_H3_CONTROLNET_ROWS_GOLDEN");
  if (d.empty()) {
    std::printf("[minimax_h3_controlnet] skip: set "
                "VPIPE_MINIMAX_H3_CONTROLNET_ROWS_GOLDEN\n");
    return;
  }
  std::ifstream mf(std::filesystem::path(d) / "rows.json");
  const FlexData man = FlexData::from_json(mf);
  ASSERT_TRUE(man.is_object());
  if (!man.is_object()) { return; }
  const int z = (int)man.as_object().at("z").as_int(0);
  const int cols = (int)man.as_object().at("cols").as_int(0);
  const FlexData cases = man.as_object().at("cases");
  ASSERT_TRUE(cases.is_array() && cases.as_array().size() == 3);
  for (const FlexData& c : cases.as_array()) {
    const auto o = c.as_object();
    const std::string nm(o.at("name").as_string(""));
    auto dims = [&](const char* k) {
      const FlexData a = o.at(k);
      std::vector<int> v;
      for (const FlexData& x : a.as_array()) {
        v.push_back((int)x.as_int(0));
      }
      return v;
    };
    const auto sv = dims("src"), fv = dims("fit"), lv = dims("latent");
    Golden g;
    g.dir = std::filesystem::path(d) / nm;
    const auto src = g.raw<std::uint8_t>("mask_src.u8");
    const auto want = g.raw<std::uint8_t>("mask_fit.u8");
    ASSERT_TRUE(src.size() == (std::size_t)sv[0] * sv[1] * sv[2]);
    // The mask fitted and binarized: bit for bit.
    const std::vector<std::uint8_t> got = h3t::control::fit_mask(
        src.data(), sv[0], sv[1], sv[2], fv[0], fv[1], fv[2]);
    ASSERT_TRUE(got.size() == want.size());
    std::size_t flips = 0;
    for (std::size_t i = 0; i < got.size() && i < want.size(); ++i) {
      flips += got[i] != want[i];
    }
    // Its visibility map: torch's trilinear sums eight corners at once,
    // this one axis by axis (~1e-7 apart).
    const std::vector<float> vis = h3t::control::visibility_map(
        want.data(), fv[0], fv[1], fv[2], lv[0], lv[1], lv[2]);
    const std::vector<float> vwant = g.f32("visibility");
    double vmax = 0.0;
    for (std::size_t i = 0; i < vis.size() && i < vwant.size(); ++i) {
      vmax = std::max(vmax, (double)std::fabs(vis[i] - vwant[i]));
    }
    // The rows, every part a copy: bit for bit, control and inpaint
    // alone and together.
    const std::vector<float> ctl = g.f32("control");
    const std::vector<float> mlat = g.f32("masked_latent");
    std::vector<float> inp(vwant);
    inp.insert(inp.end(), mlat.begin(), mlat.end());
    auto rows_of = [&](const float* cp, const float* ip) {
      std::vector<float> r;
      std::string err;
      const bool ok = h3t::control::build_rows(cp, ip, z, lv[0], lv[1],
                                               lv[2], 2, 2, cols, &r, &err);
      return ok ? r : std::vector<float>();
    };
    const auto both = rows_of(ctl.data(), inp.data());
    const auto conly = rows_of(ctl.data(), nullptr);
    const auto ionly = rows_of(nullptr, inp.data());
    auto same = [](const std::vector<float>& a,
                   const std::vector<float>& b) {
      return !a.empty() && a.size() == b.size() &&
             std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    };
    const bool b_ok = same(both, g.f32("rows_both"));
    const bool c_ok = same(conly, g.f32("rows_control"));
    const bool i_ok = same(ionly, g.f32("rows_inpaint"));
    std::printf("[minimax_h3_controlnet] rows %s: mask %d/%d/%d -> "
                "%d/%d/%d, %zu of %zu flipped; visibility max %.3g; rows "
                "both %s control %s inpaint %s\n",
                nm.c_str(), sv[0], sv[1], sv[2], fv[0], fv[1], fv[2], flips,
                got.size(), vmax, b_ok ? "same" : "DIFFER",
                c_ok ? "same" : "DIFFER", i_ok ? "same" : "DIFFER");
    EXPECT_TRUE(flips == 0);
    EXPECT_TRUE(vis.size() == vwant.size() && vmax < 1e-6);
    EXPECT_TRUE(b_ok && c_ok && i_ok);
  }
}

TEST(minimax_h3_controlnet, condition_rows_refuse_what_cannot_be_read)
{
  const int z = 24, lt = 2, lh = 4, lw = 6;
  const std::vector<float> ctl((std::size_t)z * lt * lh * lw, 1.0f);
  const std::vector<float> inp((std::size_t)(1 + z) * lt * lh * lw, 2.0f);
  std::vector<float> r;
  std::string err;
  namespace c = h3t::control;
  // Neither part.
  EXPECT_TRUE(!c::build_rows(nullptr, nullptr, z, lt, lh, lw, 2, 2, 196,
                             &r, &err));
  // A grid that does not divide into patches.
  EXPECT_TRUE(!c::build_rows(ctl.data(), nullptr, z, lt, 5, lw, 2, 2, 196,
                             &r, &err));
  // An inpaint condition on a checkpoint without the mask channels.
  EXPECT_TRUE(!c::build_rows(ctl.data(), inp.data(), z, lt, lh, lw, 2, 2,
                             96, &r, &err));
  std::printf("[minimax_h3_controlnet] %s\n", err.c_str());
  // Fewer columns than a latent.
  EXPECT_TRUE(!c::build_rows(ctl.data(), nullptr, z, lt, lh, lw, 2, 2, 64,
                             &r, &err));
  // Control alone on the mask checkpoint: the mask columns zero.
  ASSERT_TRUE(c::build_rows(ctl.data(), nullptr, z, lt, lh, lw, 2, 2, 196,
                            &r, &err));
  const std::size_t n = (std::size_t)lt * (lh / 2) * (lw / 2);
  ASSERT_TRUE(r.size() == n * 196);
  bool ok = true;
  for (std::size_t i = 0; i < n && ok; ++i) {
    for (int k = 0; k < 196; ++k) {
      ok = ok && r[i * 196 + k] == (k < 96 ? 1.0f : 0.0f);
    }
  }
  EXPECT_TRUE(ok);
  // An inpaint condition alone: the control columns zero, visibility in
  // columns 96..99, the masked latent after.
  ASSERT_TRUE(c::build_rows(nullptr, inp.data(), z, lt, lh, lw, 2, 2, 196,
                            &r, &err));
  ok = true;
  for (std::size_t i = 0; i < n && ok; ++i) {
    for (int k = 0; k < 196; ++k) {
      ok = ok && r[i * 196 + k] == (k < 96 ? 0.0f : 2.0f);
    }
  }
  EXPECT_TRUE(ok);
  // A mask of the clip's size comes back as given; empty inputs empty.
  const std::vector<std::uint8_t> m = {0, 1, 1, 0, 1, 0};
  EXPECT_TRUE(c::fit_mask(m.data(), 1, 2, 3, 1, 2, 3) == m);
  EXPECT_TRUE(c::fit_mask(nullptr, 1, 2, 3, 1, 2, 3).empty());
  EXPECT_TRUE(c::visibility_map(m.data(), 1, 2, 3, 0, 1, 1).empty());
}

// Beside a request's conditions: a framed run copies its clip frame's
// rows, a reference's run is zeros, the clip's rows follow; a frame past
// the clip or a run that is not one frame's rows is refused. A guide's
// pixel frame maps to the latent it starts on (1 + 4 + 4 + 4 + 4).
TEST(minimax_h3_controlnet, condition_rows_beside_the_requests)
{
  namespace c = h3t::control;
  const int cols = 3, lt = 3, per = 2;
  std::vector<float> clip((std::size_t)lt * per * cols);
  for (std::size_t i = 0; i < clip.size(); ++i) {
    clip[i] = (float)(1 + i / ((std::size_t)per * cols));  // frame + 1
  }
  std::vector<float> r;
  std::string err;
  // [a reference of 5 rows | first frame | last frame | clip].
  ASSERT_TRUE(c::lay_beside_conditions(
      clip, cols, lt, {{5, -1}, {per, 0}, {per, lt - 1}}, &r, &err));
  ASSERT_TRUE(r.size() == (5 + 2 * per + lt * per) * (std::size_t)cols);
  auto row = [&](int k) { return r[(std::size_t)k * cols]; };
  bool ok = true;
  for (int k = 0; k < 5; ++k) { ok = ok && row(k) == 0.0f; }
  for (int k = 5; k < 5 + per; ++k) { ok = ok && row(k) == 1.0f; }
  for (int k = 5 + per; k < 5 + 2 * per; ++k) {
    ok = ok && row(k) == (float)lt;
  }
  for (int k = 0; k < lt * per; ++k) {
    ok = ok && row(5 + 2 * per + k) == (float)(1 + k / per);
  }
  EXPECT_TRUE(ok);
  // No runs: the clip's rows as they were.
  ASSERT_TRUE(c::lay_beside_conditions(clip, cols, lt, {}, &r, &err));
  EXPECT_TRUE(r == clip);
  // A frame past the clip; a framed run of other than a frame's rows.
  EXPECT_TRUE(!c::lay_beside_conditions(clip, cols, lt, {{per, lt}}, &r,
                                        &err));
  EXPECT_TRUE(!c::lay_beside_conditions(clip, cols, lt, {{per + 1, 0}},
                                        &r, &err));
  std::printf("[minimax_h3_controlnet] %s\n", err.c_str());
  EXPECT_TRUE(c::latent_of_pixel_frame(0) == 0);
  EXPECT_TRUE(c::latent_of_pixel_frame(1) == 1);
  EXPECT_TRUE(c::latent_of_pixel_frame(4) == 1);
  EXPECT_TRUE(c::latent_of_pixel_frame(5) == 2);
  EXPECT_TRUE(c::latent_of_pixel_frame(17) == 5);
  EXPECT_TRUE(c::latent_of_pixel_frame(18) == 6);
  EXPECT_TRUE(c::latent_of_pixel_frame(22) == 7);
  EXPECT_TRUE(std::string_view(
                  VPIPE_FEATURE_MINIMAX_H3_CONTROL_BESIDE_CONDITIONS) ==
              "minimax-h3-control-beside-conditions/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-control-beside-conditions/1"));
}

// ---- vae-encode's inpaint condition ------------------------------------
//
// The `mask` port through MiniMax-H3's VAE (VPIPE_MINIMAX_H3_TEST_MODEL_PATH:
// a root with its video VAE): the beat is [1 + z, T, h, w] with the
// sideband key, its channel 0 the visibility map of the mask as the host
// half fits it, BIT FOR BIT; an all-visible mask leaves the latent the
// plain encode's, bit for bit (nothing zeroed, the mode either way); a
// mask moves only... the masked latent, toward the clip with its holes at
// the dataset's mean colour.

namespace {

class ClipAndMask : public TypedStage<ClipAndMask> {
public:
  static constexpr const char* kTypeName = "ut-h3cn-source";
  using TypedStage::TypedStage;
  std::unique_ptr<TensorBeatPayload> clip, mask;

  Job
  process(RuntimeContext& ctx) override
  {
    if (!clip) { ctx.signal_done(); co_return; }
    co_await ctx.write(0, std::move(clip));
    if (mask) { co_await ctx.write(1, std::move(mask)); }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)},
      {.name = "mask", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class LatentSink : public TypedStage<LatentSink> {
public:
  static constexpr const char* kTypeName = "ut-h3cn-sink";
  using TypedStage::TypedStage;
  std::vector<std::int64_t> shape;
  std::vector<float> data;
  bool inpaint = false;
  std::string recipe;

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      shape = tb->shape;
      data.assign(tb->as_f32(), tb->as_f32() + tb->element_count());
      inpaint = tb->sideband.is_object() &&
                tb->sideband.as_object().contains(
                    h3t::control::kInpaintConditionKey);
      if (inpaint &&
          tb->sideband.as_object().contains(h3t::control::kMaskedPixelsKey)) {
        recipe = tb->sideband.as_object()
                     .at(h3t::control::kMaskedPixelsKey)
                     .as_string();
      }
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "latent", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

struct Encoded {
  std::vector<std::int64_t> shape;
  std::vector<float> data;
  bool inpaint = false;
  std::string recipe;
};

// `masked_pixels`: vae-encode's key, unset when empty.
Encoded
encode_clip_(const std::string& root, std::unique_ptr<TensorBeatPayload> clip,
             std::unique_ptr<TensorBeatPayload> mask,
             const std::string& masked_pixels = {})
{
  Encoded e;
  Session sess;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  const bool masked = mask != nullptr;
  auto src_u = std::make_unique<ClipAndMask>(&sess, "src",
                                             std::vector<InEdge>{},
                                             FlexData::make_object());
  src_u->clip = std::move(clip);
  src_u->mask = std::move(mask);
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(root));
  cfg.as_object().insert_or_assign("autotune", FlexData::make_bool(false));
  if (!masked_pixels.empty()) {
    cfg.as_object().insert_or_assign("masked_pixels",
                                     FlexData::make_string(masked_pixels));
  }
  std::vector<InEdge> ins = {{src, 0}};
  if (masked) {
    ins.resize(3, InEdge{nullptr, 0});
    ins.push_back({src, 1});
  }
  auto* enc = pl->insert_stage(
      std::make_unique<VaeEncodeStage>(&sess, "venc", ins, cfg));
  auto* sink = static_cast<LatentSink*>(pl->insert_stage(
      std::make_unique<LatentSink>(&sess, "sink",
                                   std::vector<InEdge>{{enc, 0}},
                                   FlexData::make_object())));
  PipelineRuntime rt(pl.get(), &sess);
  if (rt.launch()) {
    rt.wait_idle();
    rt.stop();
  }
  e.shape = sink->shape;
  e.data = sink->data;
  e.inpaint = sink->inpaint;
  e.recipe = sink->recipe;
  return e;
}

std::unique_ptr<TensorBeatPayload>
u8_clip_(int f, int c, int h, int w, std::uint8_t (*px)(int, int, int, int))
{
  auto b = std::make_unique<TensorBeatPayload>();
  b->dtype = TensorBeat::DType::U8;
  b->shape = {f, c, h, w};
  b->resize_contiguous((std::size_t)f * c * h * w);
  std::uint8_t* p = b->as_u8();
  for (int i = 0; i < f; ++i) {
    for (int k = 0; k < c; ++k) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          *p++ = px(i, k, y, x);
        }
      }
    }
  }
  return b;
}

std::uint8_t
scene_(int f, int c, int y, int x)
{
  return (std::uint8_t)(64 + 40 * c + ((x * 3 + y * 5 + f * 7) % 96));
}

// The rectangle to regenerate, at the clip's size.
std::uint8_t
hole_(int, int, int y, int x)
{
  return (y >= 16 && y < 48 && x >= 32 && x < 80) ? 255 : 0;
}

std::uint8_t
none_(int, int, int, int) { return 0; }

// The same rectangle drawn at half the size, two frames.
std::uint8_t
small_hole_(int, int, int y, int x)
{
  return (y >= 8 && y < 24 && x >= 16 && x < 40) ? 255 : 0;
}

// The clip with its holes black: what `pre_norm` makes of them.
std::uint8_t
scene_black_(int f, int c, int y, int x)
{
  return hole_(f, c, y, x) != 0 ? 0 : scene_(f, c, y, x);
}

// The clip with its holes at the pixel nearest ImageNet's mean colour.
std::uint8_t
scene_at_mean_(int f, int c, int y, int x)
{
  static const std::uint8_t mean[3] = {124, 116, 104};
  return hole_(f, c, y, x) != 0 ? mean[c] : scene_(f, c, y, x);
}

}  // namespace

TEST(minimax_h3_controlnet, vae_encode_writes_the_inpaint_condition)
{
  const std::string root = env_("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  std::error_code ec;
  const bool has_vae =
      !root.empty() &&
      (std::filesystem::is_directory(root + "/video_vae", ec) ||
       std::filesystem::is_directory(root + "/vae", ec));
  if (!has_vae) {
    std::printf("[minimax_h3_controlnet] skip: "
                "VPIPE_MINIMAX_H3_TEST_MODEL_PATH is not a root with its "
                "video VAE (the forward tests' two-block cut has none)\n");
    return;
  }
  constexpr int F = 5, H = 64, W = 96;
  const Encoded plain = encode_clip_(root, u8_clip_(F, 3, H, W, scene_),
                                     nullptr);
  ASSERT_TRUE(plain.shape.size() == 4 && !plain.inpaint);
  if (plain.shape.size() != 4) { return; }
  const int z = (int)plain.shape[0], lt = (int)plain.shape[1];
  const int lh = (int)plain.shape[2], lw = (int)plain.shape[3];
  const std::size_t vox = (std::size_t)lt * lh * lw;
  auto check = [&](const char* name, const Encoded& e,
                   const std::vector<std::uint8_t>& fitted,
                   const std::vector<float>* lat_want, bool exact) {
    const bool shaped = e.shape.size() == 4 && e.shape[0] == 1 + z &&
                        e.shape[1] == lt && e.shape[2] == lh &&
                        e.shape[3] == lw && e.data.size() == (1 + z) * vox;
    EXPECT_TRUE(shaped && e.inpaint);
    if (!shaped) { return; }
    const std::vector<float> vis = h3t::control::visibility_map(
        fitted.data(), F, H, W, lt, lh, lw);
    const bool vis_same =
        vis.size() == vox &&
        std::memcmp(vis.data(), e.data.data(), vox * 4) == 0;
    const std::vector<float> lat(e.data.begin() + (std::ptrdiff_t)vox,
                                 e.data.end());
    const double d_want = rel_l2_(lat, *lat_want);
    const double d_plain = rel_l2_(lat, plain.data);
    std::printf("[minimax_h3_controlnet] vae-encode %s: [%d, %d, %d, %d], "
                "visibility %s, latent %.3g from the reference clip, %.3g "
                "from the plain encode\n", name, (int)e.shape[0], lt, lh,
                lw, vis_same ? "the host half's" : "DIFFERENT", d_want,
                d_plain);
    EXPECT_TRUE(vis_same);
    EXPECT_TRUE(exact ? d_want == 0.0 : d_want < 2e-2);
    if (!exact) { EXPECT_TRUE(d_plain > 10 * d_want); }
  };
  // Every pixel visible: the plain encode's latent, the visibility ones.
  {
    const Encoded e = encode_clip_(root, u8_clip_(F, 3, H, W, scene_),
                                   u8_clip_(F, 1, H, W, none_));
    check("all visible", e, std::vector<std::uint8_t>((std::size_t)F * H * W,
                                                      0),
          &plain.data, true);
  }
  // A hole, at the clip's size and as one 3-channel picture's frames.
  const Encoded at_mean = encode_clip_(
      root, u8_clip_(F, 3, H, W, scene_at_mean_), nullptr);
  std::vector<std::uint8_t> rect((std::size_t)F * H * W);
  for (int f = 0; f < F; ++f) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        rect[((std::size_t)f * H + y) * W + x] = hole_(f, 0, y, x) ? 1 : 0;
      }
    }
  }
  {
    const Encoded e = encode_clip_(root, u8_clip_(F, 3, H, W, scene_),
                                   u8_clip_(F, 3, H, W, hole_));
    check("hole", e, rect, &at_mean.data, false);
    EXPECT_TRUE(e.recipe == "post_norm");
  }
  // The first release's recipe: the holes black BEFORE the
  // normalization, which is exactly the clip with its holes painted 0 --
  // so the masked latent is that clip's encode to the bit.
  {
    const Encoded black = encode_clip_(
        root, u8_clip_(F, 3, H, W, scene_black_), nullptr);
    const Encoded e = encode_clip_(root, u8_clip_(F, 3, H, W, scene_),
                                   u8_clip_(F, 3, H, W, hole_), "pre_norm");
    check("hole, pre_norm", e, rect, &black.data, true);
    EXPECT_TRUE(e.recipe == "pre_norm");
  }
  // At half the size and two frames: fitted (the last frame repeated,
  // resized and binarized again) -- the same rectangle.
  {
    std::vector<std::uint8_t> small((std::size_t)2 * (H / 2) * (W / 2));
    for (int f = 0; f < 2; ++f) {
      for (int y = 0; y < H / 2; ++y) {
        for (int x = 0; x < W / 2; ++x) {
          small[((std::size_t)f * (H / 2) + y) * (W / 2) + x] =
              small_hole_(f, 0, y, x) ? 1 : 0;
        }
      }
    }
    const std::vector<std::uint8_t> fitted = h3t::control::fit_mask(
        small.data(), 2, H / 2, W / 2, F, H, W);
    const Encoded e = encode_clip_(root, u8_clip_(F, 3, H, W, scene_),
                                   u8_clip_(2, 1, H / 2, W / 2,
                                            small_hole_));
    check("half size", e, fitted, &at_mean.data, false);
  }
}

// model-detect tags the release's file and its folder (the license and
// readme beside it) by their tensor names, and not the DiT they ride on.
TEST(minimax_h3_controlnet, the_release_is_detected_as_a_controlnet)
{
  const std::string path = env_("VPIPE_MINIMAX_H3_CONTROLNET_PATH");
  if (path.empty()) {
    std::printf("[minimax_h3_controlnet] skip: set "
                "VPIPE_MINIMAX_H3_CONTROLNET_PATH\n");
    return;
  }
  const std::string file = MetalMiniMaxH3Transformer::control_file_of(path);
  ASSERT_TRUE(!file.empty());
  const std::string dir =
      std::filesystem::path(file).parent_path().string();
  const DetectedModel f = detect_model_dir(file);
  const DetectedModel d = detect_model_dir(dir);
  std::printf("[minimax_h3_controlnet] detect: file %s (%s), folder %s "
              "(%s)\n", f.model_type.c_str(), f.detected_by.c_str(),
              d.model_type.c_str(), d.detected_by.c_str());
  EXPECT_TRUE(f.model_type == "minimax-h3-controlnet");
  EXPECT_TRUE(d.model_type == "minimax-h3-controlnet");
  const std::string dit = env_("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (!dit.empty()) {
    const DetectedModel b = detect_model_dir(dit);
    std::printf("[minimax_h3_controlnet] detect: the DiT's root %s\n",
                b.model_type.c_str());
    EXPECT_TRUE(b.model_type != "minimax-h3-controlnet");
  }
}
