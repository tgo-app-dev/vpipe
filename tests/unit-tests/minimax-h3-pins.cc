// MiniMax-H3 PICTURES PINNED at frames of a clip (generate-video iport 18,
// `pin_frames` / `pin_steps`) and a SOUNDTRACK GIVEN (iport 19), through
// the denoise loop on a synthetic DiT: no checkpoint, so these always run.
//
// The claim `pin_steps` makes is exact: once a pin is let go, the steps
// left are the request without it. So a run released at step k is held
// against the same run stopped at k and carried on from its state on the
// unpinned layout over the rest of the sigmas -- bit for bit.

#include "minitest.h"
#include "minimax-h3-synthetic.h"
#include "common/session.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-denoise.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "plugin/plugin-abi.h"
#include "plugin/plugin-context.h"
#include "stages/generate-video-stage.h"

#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using vpipe::metal_compute::MetalCompute;
using vpipe::metal_compute::SharedBuffer;
namespace h3p = vpipe::genai::minimax_h3;

namespace {

namespace fs = std::filesystem;

std::vector<float>
noise_(std::size_t n, std::uint64_t seed)
{
  std::vector<float> v(n);
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (float& x : v) { x = nd(g); }
  return v;
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& b)
{
  double d = 0.0, n = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    d += (double)(a[i] - b[i]) * (double)(a[i] - b[i]);
    n += (double)b[i] * (double)b[i];
  }
  return n > 0.0 ? std::sqrt(d / n) : 0.0;
}

const int kLt = 7, kLh = 8, kLw = 8;   // 22 frames of 4 x 4 cells
const int kRpf = (kLh / 2) * (kLw / 2);

struct Rig {
  Session sess;
  MetalCompute* mc = nullptr;
  fs::path file;
  MetalMiniMaxH3Transformer::Config cfg;
  std::unique_ptr<MetalMiniMaxH3Transformer> model;
  SharedBuffer text;
  int naud = 0;
  std::vector<float> vnoise, anoise, pics, ref, sound;

  bool
  load()
  {
    mc = sess.metal_compute();
    if (mc == nullptr) { return false; }
    file = fs::temp_directory_path() /
           ("vpipe-h3-pins-" + std::to_string(::getpid()) + ".safetensors");
    std::string err;
    if (!h3_synthetic::write_synthetic_(file) ||
        !MetalMiniMaxH3Transformer::config_from_json(file.string(), cfg,
                                                     &err)) {
      std::printf("  %s\n", err.c_str());
      return false;
    }
    model = MetalMiniMaxH3Transformer::load(file.string(), mc, cfg, false,
                                            {});
    if (model == nullptr) { return false; }
    model->set_gemm_route(MetalMiniMaxH3Transformer::GemmRoute::kSteelBm32);
    naud = h3p::audio_latent_num_frames(22);
    const int PE = cfg.video_patch_elems(), AC = cfg.audio_channels;
    text = mc->make_shared_buffer((std::size_t)8 * cfg.text_dim * 2);
    const auto t = noise_((std::size_t)8 * cfg.text_dim, 1);
    for (std::size_t i = 0; i < t.size(); ++i) {
      static_cast<std::uint16_t*>(text.contents())[i] =
          genai::train::f32_to_bf16(t[i]);
    }
    vnoise = noise_((std::size_t)kLt * kRpf * PE, 2);
    anoise = noise_((std::size_t)2 * naud * AC, 3);
    pics = noise_((std::size_t)3 * kRpf * PE, 4);
    ref = noise_((std::size_t)kRpf * PE, 5);
    sound = noise_((std::size_t)2 * naud * AC, 6);
    return true;
  }
  ~Rig()
  {
    std::error_code ec;
    fs::remove(file, ec);
  }

  // One picture reference, then the pictures `pins` (by index into
  // `pics`) at their frames.
  struct Pin { int pic, frame; };
  h3p::PackedLayout
  layout(const std::vector<Pin>& pins) const
  {
    h3p::Reference r;
    r.kind = h3p::Reference::Kind::kImage;
    r.num_latent_frames = 1;
    r.latent_height = kLh;
    r.latent_width = kLw;
    std::vector<h3p::Guide> gs;
    for (const Pin& p : pins) { gs.push_back({p.frame, 1, 0}); }
    h3p::PackedLayout L;
    if (!h3p::build_ref2va_packed_sequence(
            std::vector<int>(8, h3p::kTextTag), {r}, kLt, kLh, kLw, naud, 2,
            2, h3p::kAudioChannels, &L, {}, gs)) {
      std::printf("  a layout did not pack\n");
      return {};
    }
    return L;
  }
  std::vector<float>
  video(const std::vector<Pin>& pins, const std::vector<float>& tail) const
  {
    const std::size_t f = (std::size_t)kRpf * cfg.video_patch_elems();
    std::vector<float> v = ref;
    for (const Pin& p : pins) {
      v.insert(v.end(), pics.begin() + (std::ptrdiff_t)(p.pic * f),
               pics.begin() + (std::ptrdiff_t)((p.pic + 1) * f));
    }
    v.insert(v.end(), tail.begin(), tail.end());
    return v;
  }
  bool
  run(const h3p::PackedLayout& L, std::vector<float>* v,
      std::vector<float>* a, const std::vector<double>& sig,
      const std::vector<double>& asig, bool hold = false,
      std::vector<LayoutChange> changes = {}, int stop = 0,
      std::string* err = nullptr)
  {
    DenoiseRequest q;
    q.dit = model.get();
    q.layout = &L;
    q.layout_changes = std::move(changes);
    q.text = &text;
    q.video = v->data();
    q.audio = a->data();
    q.video_grid_h = kLh / 2;
    q.video_grid_w = kLw / 2;
    q.video_sigmas = sig;
    q.audio_sigmas = asig;
    q.num_steps = (int)sig.size() - 1;
    q.hold_audio = hold;
    if (stop > 0) {
      q.progress = [stop](int s, int) { return s < stop; };
    }
    std::string e;
    const bool ok = denoise(q, &e);
    if (err != nullptr) { *err = e; }
    else if (!ok) { std::printf("  %s\n", e.c_str()); }
    return ok;
  }
};

std::vector<float>
tail_(const std::vector<float>& v, std::size_t n)
{
  return std::vector<float>(v.end() - (std::ptrdiff_t)n, v.end());
}

}  // namespace

TEST(minimax_h3_pins, it_is_listed)
{
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_PINS) ==
              "minimax-h3-pins/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-pins/1"));
}

TEST(minimax_h3_pins, frames_and_steps_read_as_written)
{
  std::vector<int> v;
  std::string bad;
  EXPECT_TRUE(GenerateVideoStage::parse_int_list("0, 48,-1", &v, &bad));
  EXPECT_TRUE(v == (std::vector<int>{0, 48, -1}));
  EXPECT_TRUE(GenerateVideoStage::parse_int_list("[4 0]", &v, &bad));
  EXPECT_TRUE(v == (std::vector<int>{4, 0}));
  EXPECT_TRUE(GenerateVideoStage::parse_int_list("", &v, &bad) && v.empty());
  EXPECT_FALSE(GenerateVideoStage::parse_int_list("1,2.5", &v, &bad));
  EXPECT_TRUE(bad == "2.5");
}

TEST(minimax_h3_pins, rows_are_cut_in_place)
{
  std::vector<int> v = {0, 1, 2, 3, 4, 5, 6, 7};
  std::size_t n = drop_rows(v.data(), sizeof(int), v.size(),
                            {{1, 2}, {5, 1}});
  v.resize(n);
  EXPECT_TRUE(v == (std::vector<int>{0, 3, 4, 6, 7}));
  n = drop_rows(v.data(), sizeof(int), v.size(), {{0, 2}, {4, 1}});
  v.resize(n);
  EXPECT_TRUE(v == (std::vector<int>{4, 6}));
  EXPECT_TRUE(drop_rows(v.data(), sizeof(int), 2, {}) == 2);
}

// A pin's rows move none of the request's others: the generated rows and
// the reference lie where they lay without it -- which is what lets them
// go mid-run -- and the pin at its frame on the clip's own clock.
TEST(minimax_h3_pins, a_pin_moves_no_other_row)
{
  Rig r;
  r.naud = h3p::audio_latent_num_frames(22);
  const h3p::PackedLayout with = r.layout({{0, 9}, {1, 21}});
  const h3p::PackedLayout none = r.layout({});
  EXPECT_TRUE(with.seq_len == none.seq_len + 2 * kRpf);
  auto P = [](const h3p::PackedLayout& L, int row, int a) {
    return L.position_ids[(std::size_t)row * 3 + (std::size_t)a];
  };
  bool same = true;
  const int nv = none.num_video_rows + none.num_audio_rows;
  for (int i = 1; i <= nv; ++i) {
    for (int a = 0; a < 3; ++a) {
      same = same && P(with, with.seq_len - i, a) ==
                         P(none, none.seq_len - i, a);
    }
  }
  EXPECT_TRUE(same);
  const double t0 = P(with, with.video_start, 0);
  const int at = with.video_indices[(std::size_t)kRpf];
  EXPECT_TRUE(std::fabs(P(with, at, 0) - (t0 + 9.0 * 5.0 / 3.0)) < 1e-9);
  const int at2 = with.video_indices[(std::size_t)(2 * kRpf)];
  EXPECT_TRUE(std::fabs(P(with, at2, 0) - (t0 + 21.0 * 5.0 / 3.0)) < 1e-9);
}

// The stage's releases, beside everything else that conditions a clip --
// references, both anchors, a guide of its own with sound -- in either
// packing: the rows each change drops leave exactly the next layout's.
TEST(minimax_h3_pins, releases_drop_the_pins_own_rows)
{
  const int naud = h3p::audio_latent_num_frames(22);
  const std::vector<int> text(8, h3p::kTextTag);
  const std::vector<h3p::Anchor> ends = {h3p::Anchor::kFirst,
                                         h3p::Anchor::kLast};
  h3p::Reference r;
  r.kind = h3p::Reference::Kind::kImage;
  r.num_latent_frames = 1;
  r.latent_height = kLh;
  r.latent_width = kLw;
  const std::vector<h3p::Guide> own = {{0, 2, 5}};
  // Out of order on purpose: in frames and in steps.
  const std::vector<PinHold> pins = {{9, 3}, {21, 1}, {3, 0}, {15, 3},
                                     {12, 2}};
  for (const bool refs : {true, false}) {
    const PackGuides pack = [&](const std::vector<h3p::Guide>& gs,
                                h3p::PackedLayout* to) {
      return refs ? h3p::build_ref2va_packed_sequence(
                        text, {r}, kLt, kLh, kLw, naud, 2, 2,
                        h3p::kAudioChannels, to, ends, gs)
                  : h3p::build_packed_sequence(text, kLt, kLh, kLw, naud, 2,
                                               2, h3p::kAudioChannels, ends,
                                               to, gs);
    };
    std::vector<h3p::Guide> all = own;
    for (const PinHold& p : pins) { all.push_back({p.frame, 1, 0}); }
    h3p::PackedLayout first;
    ASSERT_TRUE(pack(all, &first));
    std::vector<h3p::PackedLayout> layouts;
    std::vector<LayoutChange> changes;
    ASSERT_TRUE(plan_pin_releases(pins, own, kRpf, first, pack, &layouts,
                                  &changes));
    ASSERT_TRUE(changes.size() == 3);
    // Each video row as where it lies; a pin at another frame lies
    // elsewhere, so a row cut in another's place shows.
    auto where = [](const h3p::PackedLayout& L) {
      std::vector<double> w;
      for (int i : L.video_indices) {
        for (int a = 0; a < 3; ++a) {
          w.push_back(L.position_ids[(std::size_t)i * 3 + (std::size_t)a]);
        }
      }
      return w;
    };
    std::vector<double> rows = where(first);
    const int steps[] = {1, 2, 3};
    for (std::size_t k = 0; k < changes.size(); ++k) {
      EXPECT_TRUE(changes[k].step == steps[k]);
      EXPECT_TRUE(changes[k].layout == &layouts[k]);
      const std::size_t n =
          drop_rows(rows.data(), 3 * sizeof(double), rows.size() / 3,
                    changes[k].drop);
      rows.resize(n * 3);
      EXPECT_TRUE(rows == where(layouts[k]));
    }
    // The one held to the end is left, and the guide and the rest.
    EXPECT_TRUE(first.num_condition_video_rows -
                    layouts.back().num_condition_video_rows ==
                4 * kRpf);
  }
}

TEST(minimax_h3_pins, a_pin_let_go_leaves_the_request_without_it)
{
  Rig r;
  ASSERT_TRUE(r.load());
  const std::size_t f = (std::size_t)kRpf * r.cfg.video_patch_elems();
  const std::size_t nv = r.vnoise.size();
  const std::vector<double> sv = {1.0, 0.9, 0.6, 0.3, 0.0};
  const std::vector<double> sa = {1.0, 0.8, 0.5, 0.2, 0.0};
  const h3p::PackedLayout three = r.layout({{0, 0}, {1, 9}, {2, 21}});
  const h3p::PackedLayout one = r.layout({{1, 9}});
  const h3p::PackedLayout none = r.layout({});

  // The first and last pictures for one step, the middle for three.
  std::vector<float> v = r.video({{0, 0}, {1, 9}, {2, 21}}, r.vnoise);
  const std::vector<float> v0 = v;
  std::vector<float> a = r.anoise;
  ASSERT_TRUE(r.run(three, &v, &a, sv, sa, false,
                    {{1, &one, {{kRpf, kRpf}, {3 * kRpf, kRpf}}},
                     {3, &none, {{kRpf, kRpf}}}}));
  // The caller's conditioning rows stay as they were.
  EXPECT_TRUE(std::memcmp(v.data(), v0.data(), 4 * f * sizeof(float)) == 0);

  // The same in three runs, each stopped where the pins change and
  // carried on from its state on the next layout. A schedule run from its
  // middle is the same steps on the same sigmas.
  std::vector<float> x = v0, b = r.anoise;
  ASSERT_TRUE(r.run(three, &x, &b, sv, sa, false, {}, 1));
  std::vector<float> y = r.video({{1, 9}}, tail_(x, nv));
  ASSERT_TRUE(r.run(one, &y, &b, {0.9, 0.6, 0.3, 0.0}, {0.8, 0.5, 0.2, 0.0},
                    false, {}, 2));
  std::vector<float> z = r.video({}, tail_(y, nv));
  ASSERT_TRUE(r.run(none, &z, &b, {0.3, 0.0}, {0.2, 0.0}));
  EXPECT_TRUE(tail_(v, nv) == tail_(z, nv));
  EXPECT_TRUE(a == b);

  // ...and neither the run that keeps them nor the one without them.
  std::vector<float> k = v0, ka = r.anoise;
  ASSERT_TRUE(r.run(three, &k, &ka, sv, sa));
  std::vector<float> n = r.video({}, r.vnoise), na = r.anoise;
  ASSERT_TRUE(r.run(none, &n, &na, sv, sa));
  const double held = rel_l2_(tail_(k, nv), tail_(v, nv));
  const double plain = rel_l2_(tail_(n, nv), tail_(v, nv));
  std::printf("[minimax_h3_pins] let go against held %.3e, against never "
              "pinned %.3e\n", held, plain);
  EXPECT_TRUE(held > 1e-4 && plain > 1e-4);

  // Refused: rows that are not conditioning, a layout that is not the one
  // before it less them, steps out of order.
  std::string err;
  for (const std::vector<LayoutChange>& bad :
       {std::vector<LayoutChange>{{1, &one, {{4 * kRpf, 2 * kRpf}}}},
        std::vector<LayoutChange>{{1, &none, {{kRpf, kRpf}}}},
        std::vector<LayoutChange>{{0, &one, {{kRpf, 2 * kRpf}}}},
        std::vector<LayoutChange>{{2, &one, {{kRpf, 2 * kRpf}}},
                                  {2, &none, {{kRpf, kRpf}}}}}) {
    std::vector<float> w = v0, wa = r.anoise;
    EXPECT_FALSE(r.run(three, &w, &wa, sv, sa, false, bad, 0, &err));
    EXPECT_TRUE(err.find("layout") != std::string::npos);
  }
}

// A SOUNDTRACK GIVEN comes back as it went in, the picture made to it, and
// the audio's own sigmas are nobody's.
TEST(minimax_h3_pins, a_given_soundtrack_is_held_and_heard)
{
  Rig r;
  ASSERT_TRUE(r.load());
  const h3p::PackedLayout L = r.layout({});
  const std::size_t nv = r.vnoise.size();
  const std::vector<double> sv = {1.0, 0.7, 0.4, 0.0};
  std::vector<float> made = r.video({}, r.vnoise), ma = r.anoise;
  std::vector<float> held = made, ha = r.sound;
  std::vector<float> other = made, oa = r.anoise;
  ASSERT_TRUE(r.run(L, &made, &ma, sv, {}));
  ASSERT_TRUE(r.run(L, &held, &ha, sv, {1.0, 0.0}, true));
  ASSERT_TRUE(r.run(L, &other, &oa, sv, {}, true));
  EXPECT_TRUE(ha == r.sound);
  EXPECT_TRUE(oa == r.anoise);
  EXPECT_FALSE(ma == r.anoise);
  const double to = rel_l2_(tail_(held, nv), tail_(other, nv));
  std::printf("[minimax_h3_pins] another soundtrack moves the picture "
              "%.3e\n", to);
  EXPECT_TRUE(to > 1e-4);
}

// A SECOND PASS is the rest of a schedule: a clip stopped at step k and
// handed to a refine on the sigmas left, its soundtrack stepped with it
// (refine_audio), is the clip that was never stopped -- the audio on its
// own shift's clock, what is held clean through both. On the reference
// layout (a reference and a pin) and on the keyframe one (a first frame,
// and a first and a last).
TEST(minimax_h3_pins, a_second_pass_is_the_rest_of_the_schedule)
{
  Rig r;
  ASSERT_TRUE(r.load());
  const std::vector<double> all = {1.0, 0.85, 0.6, 0.3, 0.0};
  const std::vector<double> left = {0.6, 0.3, 0.0};
  auto refine = [&](const h3p::PackedLayout& L, bool audio,
                    std::vector<float>* rv, std::vector<float>* ra) {
    DenoiseRequest q;
    q.dit = r.model.get();
    q.layout = &L;
    q.text = &r.text;
    q.video = rv->data();
    q.audio = ra->data();
    q.video_grid_h = kLh / 2;
    q.video_grid_w = kLw / 2;
    q.refine_sigmas = left;
    q.refine_audio = audio;
    q.num_steps = (int)left.size() - 1;
    std::string e;
    const bool ok = denoise(q, &e);
    if (!ok) { std::printf("  %s\n", e.c_str()); }
    return ok;
  };
  auto keyframes = [&](const std::vector<h3p::Anchor>& ends) {
    h3p::PackedLayout L;
    EXPECT_TRUE(h3p::build_packed_sequence(
        std::vector<int>(8, h3p::kTextTag), kLt, kLh, kLw, r.naud, 2, 2,
        h3p::kAudioChannels, ends, &L));
    return L;
  };
  const std::size_t f = (std::size_t)kRpf * r.cfg.video_patch_elems();
  const std::vector<float> one(r.pics.begin(),
                               r.pics.begin() + (std::ptrdiff_t)f);
  const std::vector<float> two(r.pics.begin(),
                               r.pics.begin() + (std::ptrdiff_t)(2 * f));
  struct Case {
    const char* name;
    h3p::PackedLayout L;
    std::vector<float> held;
  };
  const Case cases[] = {
      {"a reference and a pin", r.layout({{0, 9}}), r.video({{0, 9}}, {})},
      {"a first frame", keyframes({h3p::Anchor::kFirst}), one},
      {"a first and a last", keyframes({h3p::Anchor::kFirst,
                                        h3p::Anchor::kLast}), two},
  };
  for (const Case& c : cases) {
    std::vector<float> start = c.held;
    start.insert(start.end(), r.vnoise.begin(), r.vnoise.end());
    ASSERT_TRUE(start.size() == c.L.video_indices.size() *
                                    r.cfg.video_patch_elems());
    std::vector<float> whole = start, wa = r.anoise;
    ASSERT_TRUE(r.run(c.L, &whole, &wa, all, {}));
    std::vector<float> v = start, a = r.anoise;
    std::string why;
    r.run(c.L, &v, &a, all, {}, false, {}, 2, &why);
    std::vector<float> hv = v, ha = a;
    const std::vector<float> a2 = a;
    ASSERT_TRUE(refine(c.L, true, &v, &a));
    ASSERT_TRUE(refine(c.L, false, &hv, &ha));
    std::printf("[minimax_h3_pins] second pass against the whole, %s: "
                "picture %.3e, sound %.3e; the sound moved %.3e\n", c.name,
                rel_l2_(v, whole), rel_l2_(a, wa), rel_l2_(a, a2));
    EXPECT_TRUE(rel_l2_(v, whole) < 1e-5);
    EXPECT_TRUE(rel_l2_(a, wa) < 1e-5);
    EXPECT_TRUE(rel_l2_(a, a2) > 1e-2);
    EXPECT_TRUE(std::vector<float>(
                    v.begin(), v.begin() + (std::ptrdiff_t)c.held.size()) ==
                c.held);
    EXPECT_TRUE(ha == a2);
  }
}

// A PER-FRAME STRENGTH on a refine (DenoiseRequest::frame_strength,
// generate-video iport 21): 1 everywhere is the plain refine bit for bit;
// a frame at 0 comes back as its clean latent; at 0.5 between; a
// re-noising update is refused.
TEST(minimax_h3_pins, a_per_frame_strength_holds_its_frames)
{
  Rig r;
  ASSERT_TRUE(r.load());
  h3p::PackedLayout L;
  ASSERT_TRUE(h3p::build_packed_sequence(
      std::vector<int>(8, h3p::kTextTag), kLt, kLh, kLw, r.naud, 2, 2,
      h3p::kAudioChannels, {}, &L));
  const std::vector<double> sig = {0.8, 0.55, 0.3, 0.0};
  const auto clean = noise_(r.vnoise.size(), 7);
  std::vector<float> start(clean.size());
  for (std::size_t k = 0; k < start.size(); ++k) {
    start[k] = (float)(1.0 - sig[0]) * clean[k] +
               (float)sig[0] * r.vnoise[k];
  }
  auto refine = [&](std::vector<float> strength, std::vector<float>* v,
                    StepUpdate up = StepUpdate::kAuto,
                    std::string* err = nullptr) {
    std::vector<float> a = r.anoise;
    DenoiseRequest q;
    q.dit = r.model.get();
    q.layout = &L;
    q.text = &r.text;
    q.video = v->data();
    q.audio = a.data();
    q.video_grid_h = kLh / 2;
    q.video_grid_w = kLw / 2;
    q.refine_sigmas = sig;
    q.num_steps = (int)sig.size() - 1;
    q.update = up;
    q.frame_strength = std::move(strength);
    q.refine_clean = clean.data();
    q.refine_noise = r.vnoise.data();
    std::string e;
    const bool ok = denoise(q, &e);
    if (err != nullptr) { *err = e; }
    else if (!ok) { std::printf("  %s\n", e.c_str()); }
    return ok;
  };
  const std::size_t f = (std::size_t)kRpf * r.cfg.video_patch_elems();
  auto frame = [&](const std::vector<float>& v, int t) {
    return std::vector<float>(v.begin() + (std::ptrdiff_t)(t * f),
                              v.begin() + (std::ptrdiff_t)((t + 1) * f));
  };
  std::vector<float> plain = start;
  ASSERT_TRUE(refine({}, &plain));
  std::vector<float> ones = start;
  ASSERT_TRUE(refine(std::vector<float>(kLt, 1.0f), &ones));
  const bool same = std::memcmp(plain.data(), ones.data(),
                                plain.size() * sizeof(float)) == 0;
  std::vector<float> mixed = start;
  std::vector<float> s(kLt, 1.0f);
  s[0] = s[1] = 0.0f;
  s[4] = 0.5f;
  ASSERT_TRUE(refine(s, &mixed));
  const double held0 = rel_l2_(frame(mixed, 0), frame(clean, 0));
  const double held1 = rel_l2_(frame(mixed, 1), frame(clean, 1));
  const double free5 = rel_l2_(frame(mixed, 5), frame(clean, 5));
  const double half = rel_l2_(frame(mixed, 4), frame(clean, 4));
  const double full4 = rel_l2_(frame(plain, 4), frame(clean, 4));
  std::string why;
  std::vector<float> rn = start;
  const bool refused = !refine(s, &rn, StepUpdate::kRenoise, &why);
  std::printf("[minimax_h3_pins] per-frame strength: ones == plain %s; "
              "frames at 0 %.2e / %.2e from clean, at 0.5 %.3f, at 1 "
              "%.3f (plain's frame 4 %.3f); renoise %s\n",
              same ? "yes" : "NO", held0, held1, half, free5, full4,
              refused ? why.c_str() : "ACCEPTED");
  EXPECT_TRUE(same);
  EXPECT_TRUE(held0 < 1e-5 && held1 < 1e-5);
  EXPECT_TRUE(free5 > 0.05);
  EXPECT_TRUE(half > 1e-3 && half < 0.8 * full4);
  EXPECT_TRUE(refused);
  // er_sde (the reference workflow's sampler): runs beside a strength,
  // frames at 0 land on their clean latent, and it is not the Euler run.
  std::vector<float> er = start;
  ASSERT_TRUE(refine(s, &er, StepUpdate::kErSde));
  const double er0 = rel_l2_(frame(er, 0), frame(clean, 0));
  const double er_vs = rel_l2_(er, mixed);
  std::printf("[minimax_h3_pins] er_sde with a strength: frame 0 %.2e "
              "from clean, %.3f from the Euler run\n", er0, er_vs);
  EXPECT_TRUE(er0 < 1e-5);
  EXPECT_TRUE(er_vs > 1e-3);
}
