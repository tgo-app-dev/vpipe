// The shot-detect stage's arithmetic (stages/vision/shot-detect.h,
// camera-motion.h)
// on frames made for it: a texture of sines, so a pan, a zoom, a cut, a
// flash, a dissolve and a fade are exactly what the test says they are.

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/shot-detect-stage.h"

#include "stages/vision/camera-motion.h"
#include "stages/vision/scene-cut.h"
#include "stages/vision/shot-detect.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace vpipe;

// minitest's EXPECT_TRUE is a bare `if`; these stay statements, and
// REQUIRE ends the test (minitest's ASSERT_TRUE does not).
#define CHECK(cond)                                                     \
  do {                                                                  \
    EXPECT_TRUE(cond);                                                  \
  } while (0)
#define REQUIRE(cond)                                                   \
  do {                                                                  \
    const bool ok_ = static_cast<bool>(cond);                           \
    EXPECT_TRUE(ok_ && #cond);                                          \
    if (!ok_) {                                                         \
      return;                                                           \
    }                                                                   \
  } while (0)
#define SKIP(why)                                                       \
  do {                                                                  \
    std::printf("SKIP: %s\n", why);                                     \
    return;                                                             \
  } while (0)

namespace {

constexpr int kW = 192;
constexpr int kH = 108;

using Frame = std::vector<std::uint8_t>;

// A place: a texture of sines in its own colours, seen through a camera
// at (ox, oy), zoomed by `s` about the frame's middle, turned by `turn`.
struct Place {
  std::array<double, 6> fx, fy, ph, amp;
  std::array<double, 3> tint;
};

Place
place(int seed)
{
  Place p{};
  std::uint32_t r = 2166136261U ^ static_cast<std::uint32_t>(seed);
  const auto next = [&r] {
    r = r * 1664525U + 1013904223U;
    return static_cast<double>(r >> 8) / 16777216.0;
  };
  for (int k = 0; k < 6; ++k) {
    // Two broad waves -- light and shade across the frame, as a picture
    // has -- and four fine ones, texture to follow.
    const double f = k < 2 ? 0.01 + 0.02 * next() : 0.05 + 0.25 * next();
    p.fx[k] = f * (next() < 0.5 ? 1 : -1);
    p.fy[k] = 0.01 + (k < 2 ? 0.02 : 0.25) * next();
    p.ph[k] = 6.28 * next();
    p.amp[k] = k < 2 ? 0.12 + 0.08 * next() : 0.04 + 0.05 * next();
  }
  for (auto& t : p.tint) {
    t = 0.4 + 0.6 * next();
  }
  return p;
}

double
texture(const Place& p, double x, double y)
{
  double v = 0.5;
  for (int k = 0; k < 6; ++k) {
    v += p.amp[k] * std::sin(p.fx[k] * x + p.fy[k] * y + p.ph[k]);
  }
  return std::clamp(v, 0.0, 1.0);
}

Frame
shoot(const Place& p, double ox, double oy, double s = 1, double turn = 0,
      double gain = 1)
{
  Frame f(static_cast<std::size_t>(3) * kW * kH);
  const std::size_t plane = static_cast<std::size_t>(kW) * kH;
  const double c = std::cos(turn), sn = std::sin(turn);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      // The frame's point back into the place: un-zoomed, un-turned.
      const double u = (x - kW / 2.0) / s;
      const double v = (y - kH / 2.0) / s;
      const double tx = c * u + sn * v + ox;
      const double ty = -sn * u + c * v + oy;
      const double t = texture(p, tx, ty) * gain;
      for (int ch = 0; ch < 3; ++ch) {
        f[ch * plane + static_cast<std::size_t>(y) * kW + x] =
            static_cast<std::uint8_t>(std::clamp(
                t * p.tint[ch] * 255.0 + 0.5, 0.0, 255.0));
      }
    }
  }
  return f;
}

Frame
blend(const Frame& a, const Frame& b, double k)
{
  Frame o(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    o[i] = static_cast<std::uint8_t>(std::lround(a[i] * (1 - k) + b[i] * k));
  }
  return o;
}

shots::FrameMotion
motion(const Frame& a, const Frame& b)
{
  return shots::estimate_motion(shots::gray_of(a.data(), kH, kW),
                                 shots::gray_of(b.data(), kH, kW));
}

}

// One frame to the next: the similarity the flow fits is the camera's
// move, in the Gray's pixels (the frame is 160 across: 192 scaled 5/6).
TEST(shot_detect, the_flow_tells_a_pan_a_zoom_and_a_roll)
{
  const Place p = place(1);
  const double k = 160.0 / kW;
  // The camera moved 3 pixels right: the picture 3 left.
  const auto pan = motion(shoot(p, 0, 0), shoot(p, 3, 0));
  CHECK(pan.valid);
  CHECK(std::abs(pan.tx + 3 * k) < 0.15);
  CHECK(std::abs(pan.ty) < 0.15);
  CHECK(std::abs(pan.scale - 1) < 0.005);
  // Tilted: the picture moved down.
  const auto tilt = motion(shoot(p, 0, 0), shoot(p, 0, -2));
  CHECK(tilt.valid && std::abs(tilt.ty - 2 * k) < 0.15);
  // Zoomed in 3%.
  const auto zoom = motion(shoot(p, 0, 0), shoot(p, 0, 0, 1.03));
  CHECK(zoom.valid && std::abs(zoom.scale - 1.03) < 0.004);
  CHECK(std::abs(zoom.tx) < 0.2 && std::abs(zoom.ty) < 0.2);
  // The camera turned a degree and a half: the picture counter-clockwise
  // (in image coordinates, y down, a negative angle).
  const auto roll = motion(shoot(p, 0, 0), shoot(p, 0, 0, 1, -0.026));
  CHECK(roll.valid && std::abs(roll.roll + 0.026) < 0.003);
  // Nothing moved.
  const auto still = motion(shoot(p, 5, 5), shoot(p, 5, 5));
  CHECK(still.valid && !shots::camera_moving(still));
  CHECK(shots::camera_moving(pan));
  // Two places: no fit.
  CHECK(!shots::camera_moving(motion(shoot(p, 0, 0), shoot(place(9), 0, 0))));
}

// A shot's frames summed and told in the planner's words.
TEST(shot_detect, a_shots_camera_is_told_in_the_planners_words)
{
  const Place p = place(2);
  const auto shot = [&](auto at, int n) {
    std::vector<shots::FrameMotion> ms;
    Frame prev = at(0);
    for (int i = 1; i < n; ++i) {
      Frame f = at(i);
      ms.push_back(motion(prev, f));
      prev = std::move(f);
    }
    return shots::shot_motion(ms, 24);
  };
  // Panned right a fifth of the frame and more.
  const auto right = shot([&](int i) { return shoot(p, 2.0 * i, 0); }, 24);
  CHECK(right.words.size() >= 1 && right.words.front() == "pan right");
  CHECK(right.pan > 0.2 && right.pan < 0.3);
  const auto left = shot([&](int i) { return shoot(p, -2.0 * i, 0); }, 24);
  CHECK(left.words.front() == "pan left");
  // Tilted up: the picture moving down the frame.
  const auto up = shot([&](int i) { return shoot(p, 0, -1.5 * i); }, 24);
  CHECK(up.words.front() == "tilt up");
  // Zoomed in 1% a frame: no parallax, a zoom.
  const auto in = shot(
      [&](int i) { return shoot(p, 0, 0, std::pow(1.01, i)); }, 20);
  CHECK(in.words.front() == "zoom in");
  CHECK(in.zoom > 0.15);
  const auto out = shot(
      [&](int i) { return shoot(p, 0, 0, std::pow(0.99, i)); }, 20);
  CHECK(out.words.front() == "zoom out");
  // Still.
  const auto still = shot([&](int) { return shoot(p, 4, 4); }, 12);
  CHECK(still.words == (std::vector<std::string>{"static"}));
  // A hand holding it: a pixel or two this way and that, going nowhere.
  const auto hand = shot([&](int i) {
    return shoot(p, 2.0 * std::sin(i * 2.1), 1.6 * std::cos(i * 1.7));
  }, 30);
  CHECK(hand.words == (std::vector<std::string>{"handheld"}));
  CHECK(hand.shake > still.shake);
}

namespace {

// The detector fed `frames`, each with whether the camera moves into it.
std::vector<shots::ShotBoundary>
detected(const std::vector<Frame>& frames)
{
  shots::ShotDetector det;
  std::vector<shots::ShotBoundary> out;
  shots::Gray prev;
  for (std::size_t i = 0; i < frames.size(); ++i) {
    shots::Gray g = shots::gray_of(frames[i].data(), kH, kW);
    const shots::FrameMotion m =
        prev.w > 0 ? shots::estimate_motion(prev, g) : shots::FrameMotion{};
    const shots::FrameCue cue = shots::frame_cue(m, g);
    prev = std::move(g);
    for (const auto& b : det.next(
             shots::signature(frames[i].data(), kH, kW), cue)) {
      out.push_back(b);
    }
  }
  for (const auto& b : det.finish()) {
    out.push_back(b);
  }
  return out;
}

}

// Cuts, a flash, a dissolve, a fade -- and a pan and a thing crossing the
// frame that are neither.
TEST(shot_detect, shots_begin_at_cuts_dissolves_and_fades)
{
  using K = shots::ShotBoundary::Kind;
  const Place a = place(3), b = place(4), c = place(5), d = place(6);
  std::vector<Frame> fs;
  // Shot A, panning: 30 frames.
  for (int i = 0; i < 30; ++i) {
    fs.push_back(shoot(a, 1.5 * i, 0));
  }
  // A cut to B (frame 30), still -- with a frame of white at 40.
  for (int i = 0; i < 30; ++i) {
    Frame f = shoot(b, 0, 0);
    if (i == 10) {
      std::fill(f.begin(), f.end(), 250);
    }
    fs.push_back(std::move(f));
  }
  // B dissolving into C over 16 frames (60-75), then C.
  const Frame bb = shoot(b, 0, 0), cc = shoot(c, 0, 0);
  for (int i = 0; i < 16; ++i) {
    fs.push_back(blend(bb, cc, (i + 1) / 17.0));
  }
  for (int i = 0; i < 24; ++i) {
    fs.push_back(cc);
  }
  // C fading to black and up into D over 20 frames (100-119), then D.
  for (int i = 0; i < 10; ++i) {
    fs.push_back(shoot(c, 0, 0, 1, 0, 1.0 - (i + 1) / 10.0));
  }
  for (int i = 0; i < 10; ++i) {
    fs.push_back(shoot(d, 0, 0, 1, 0, (i + 1) / 10.0));
  }
  // D: a bright square crossing it, the camera still.
  for (int i = 0; i < 30; ++i) {
    Frame f = shoot(d, 0, 0);
    const std::size_t plane = static_cast<std::size_t>(kW) * kH;
    for (int y = 40; y < 64; ++y) {
      for (int x = 4 * i; x < 4 * i + 24 && x < kW; ++x) {
        for (int ch = 0; ch < 3; ++ch) {
          f[ch * plane + static_cast<std::size_t>(y) * kW + x] = 240;
        }
      }
    }
    fs.push_back(std::move(f));
  }
  const auto got = detected(fs);
  CHECK(got.size() == 3);
  if (got.size() == 3) {
    CHECK(got[0].kind == K::Cut && got[0].frame == 30);
    CHECK(got[1].kind == K::Dissolve);
    CHECK(got[1].frame >= 64 && got[1].frame <= 71);
    CHECK(got[1].from >= 59 && got[1].to <= 77);
    CHECK(got[2].kind == K::Fade);
    CHECK(got[2].frame >= 104 && got[2].frame <= 116);
  }
  // White for a quarter of a second between two shots, no coming back:
  // a dip to white -- one boundary, a fade, in its middle.
  shots::ShotDetector det;
  std::vector<shots::ShotBoundary> cuts;
  Frame white(static_cast<std::size_t>(3) * kW * kH, 250);
  for (int i = 0; i < 24; ++i) {
    const Frame& f = i < 12 ? bb : (i < 18 ? white : cc);
    for (const auto& x : det.next(shots::signature(f.data(), kH, kW),
                                  false)) {
      cuts.push_back(x);
    }
  }
  for (const auto& x : det.finish()) {
    cuts.push_back(x);
  }
  REQUIRE(cuts.size() == 1);
  CHECK(cuts[0].kind == K::Fade && cuts[0].frame == 15);
}

// What only one rule decides: a dip through black between two panning
// shots (the camera moving through most of any window: the dip rule
// alone sees it), a slow change of exposure (each window a blend of its
// ends, but no more local than the windows around it: no transition), and
// a picture brightened in big steps (a cut's size, a gain's shape: no
// cut).
TEST(shot_detect, a_dip_an_exposure_and_a_flash_of_light)
{
  using K = shots::ShotBoundary::Kind;
  const Place a = place(7), b = place(8);
  std::vector<Frame> fs;
  for (int i = 0; i < 40; ++i) {
    fs.push_back(shoot(a, 2.0 * i, 0, 1, 0, i < 36 ? 1.0 : (40 - i) / 5.0));
  }
  for (int i = 0; i < 6; ++i) {
    fs.push_back(Frame(static_cast<std::size_t>(3) * kW * kH, 0));
  }
  for (int i = 0; i < 40; ++i) {
    fs.push_back(shoot(b, 2.0 * i, 0, 1, 0, i < 4 ? (i + 1) / 5.0 : 1.0));
  }
  auto got = detected(fs);
  REQUIRE(got.size() == 1);
  CHECK(got[0].kind == K::Fade);
  CHECK(got[0].frame >= 41 && got[0].frame <= 45);

  // A dip to WHITE between two still shots: a fade too (no black in it).
  fs.clear();
  const Frame aa = shoot(a, 0, 0), bw = shoot(b, 0, 0);
  const Frame white(static_cast<std::size_t>(3) * kW * kH, 255);
  for (int i = 0; i < 30; ++i) {
    fs.push_back(aa);
  }
  for (int i = 0; i < 8; ++i) {
    fs.push_back(blend(aa, white, (i + 1) / 8.0));
  }
  for (int i = 0; i < 8; ++i) {
    fs.push_back(blend(white, bw, (i + 1) / 8.0));
  }
  for (int i = 0; i < 30; ++i) {
    fs.push_back(bw);
  }
  got = detected(fs);
  REQUIRE(got.size() == 1);
  CHECK(got[0].kind == K::Fade);
  CHECK(got[0].frame >= 33 && got[0].frame <= 42);

  // A dissolve over four frames between a dim place and a bright one: its
  // first step a cut's size, the ones after as large -- still a dissolve.
  fs.clear();
  const Frame dim = shoot(a, 0, 0, 1, 0, 0.35), lit = shoot(b, 0, 0);
  for (int i = 0; i < 30; ++i) {
    fs.push_back(dim);
  }
  for (int i = 0; i < 4; ++i) {
    fs.push_back(blend(dim, lit, (i + 1) / 5.0));
  }
  for (int i = 0; i < 30; ++i) {
    fs.push_back(lit);
  }
  got = detected(fs);
  REQUIRE(got.size() == 1);
  CHECK(got[0].kind == K::Dissolve);
  CHECK(got[0].frame >= 30 && got[0].frame <= 34);

  // The light coming up over five seconds: no shot begins.
  fs.clear();
  for (int i = 0; i < 160; ++i) {
    fs.push_back(shoot(a, 0, 0, 1, 0, 0.45 + 0.5 * i / 159.0));
  }
  CHECK(detected(fs).empty());

  // Brightened in three big steps, the picture the same: no cut.
  fs.clear();
  for (int i = 0; i < 30; ++i) {
    const double g = i < 12 ? 0.5 : i < 15 ? 0.5 + 0.5 * (i - 11) / 3.0 : 1;
    fs.push_back(shoot(b, 0, 0, 1, 0, g));
  }
  for (const auto& x : detected(fs)) {
    CHECK(x.kind != K::Cut);
  }
}

// What a frame costs (VPIPE_SHOT_BENCH=1): its grey picture, its flow
// from the one before, its signature -- at the size the engine feeds.
TEST(shot_detect, bench_a_frames_cost)
{
  if (!std::getenv("VPIPE_SHOT_BENCH")) {
    SKIP("VPIPE_SHOT_BENCH unset");
  }
  const Place a = place(3);
  std::vector<Frame> fs;
  for (int i = 0; i < 120; ++i) {
    fs.push_back(shoot(a, 1.5 * i, 0.3 * i, 1 + 0.002 * i));
  }
  using clk = std::chrono::steady_clock;
  double tg = 0, tf = 0, ts = 0;
  shots::Gray prev;
  for (const auto& f : fs) {
    auto t0 = clk::now();
    shots::Gray g = shots::gray_of(f.data(), kH, kW, 160);
    auto t1 = clk::now();
    if (prev.w > 0) {
      (void)shots::estimate_motion(prev, g);
    }
    auto t2 = clk::now();
    (void)shots::signature(f.data(), kH, kW);
    auto t3 = clk::now();
    tg += std::chrono::duration<double, std::milli>(t1 - t0).count();
    tf += std::chrono::duration<double, std::milli>(t2 - t1).count();
    ts += std::chrono::duration<double, std::milli>(t3 - t2).count();
    prev = std::move(g);
  }
  const double n = static_cast<double>(fs.size());
  std::printf("bench: grey %.3f ms, flow %.3f ms, signature %.3f ms a "
              "frame (%dx%d)\n", tg / n, tf / n, ts / n, kW, kH);
}

namespace {

// A scene of two depths: the far half (top) a place seen at `far` of the
// camera's move, the near half (bottom) another at `near` of it.
Frame
layered(const Place& top, const Place& bottom, double ox, double far,
        double near)
{
  Frame f(static_cast<std::size_t>(3) * kW * kH);
  const std::size_t plane = static_cast<std::size_t>(kW) * kH;
  for (int y = 0; y < kH; ++y) {
    const bool low = y >= kH / 2;
    const Place& p = low ? bottom : top;
    const double k = low ? near : far;
    for (int x = 0; x < kW; ++x) {
      const double t = texture(p, x + ox * k, y);
      for (int ch = 0; ch < 3; ++ch) {
        f[ch * plane + static_cast<std::size_t>(y) * kW + x] =
            static_cast<std::uint8_t>(std::clamp(
                t * p.tint[ch] * 255.0 + 0.5, 0.0, 255.0));
      }
    }
  }
  return f;
}

// A frame smeared across by a box `r` pixels wide: a fast move's blur.
Frame
smeared(const Frame& f, int r)
{
  Frame o(f.size());
  for (int ch = 0; ch < 3; ++ch) {
    for (int y = 0; y < kH; ++y) {
      for (int x = 0; x < kW; ++x) {
        int sum = 0, n = 0;
        for (int k = -r; k <= r; ++k) {
          const int u = std::clamp(x + k, 0, kW - 1);
          sum += f[(static_cast<std::size_t>(ch) * kH + y) * kW + u];
          ++n;
        }
        o[(static_cast<std::size_t>(ch) * kH + y) * kW + x] =
            static_cast<std::uint8_t>(sum / n);
      }
    }
  }
  return o;
}

std::vector<shots::FrameMotion>
motions(const std::vector<Frame>& fs, const std::vector<shots::Box>& m = {})
{
  std::vector<shots::FrameMotion> out;
  for (std::size_t i = 1; i < fs.size(); ++i) {
    out.push_back(shots::estimate_motion(
        shots::gray_of(fs[i - 1].data(), kH, kW),
        shots::gray_of(fs[i].data(), kH, kW), m));
  }
  return out;
}

}

// A camera turning flows every point alike; one moving through a scene
// flows near points further than far ones: a pan is not a truck, a tilt
// not a pedestal.
TEST(shot_detect, parallax_tells_a_truck_from_a_pan)
{
  const Place far = place(11), near = place(12);
  std::vector<Frame> pan, truck;
  for (int i = 0; i < 48; ++i) {
    pan.push_back(layered(far, near, 2.0 * i, 1, 1));
    truck.push_back(layered(far, near, 2.0 * i, 0.5, 1.5));
  }
  const auto pm = motions(pan);
  const auto tm = motions(truck);
  CHECK(pm[10].parallax >= 0 && pm[10].parallax < 0.15);
  CHECK(tm[10].parallax > 0.4);
  const auto ps = shots::shot_motion(pm, 24);
  const auto ts = shots::shot_motion(tm, 24);
  REQUIRE(!ps.words.empty() && !ts.words.empty());
  CHECK(ps.words.front() == "pan right");
  CHECK(ts.words.front() == "truck right");
}

// A pan, then the camera held: two phases, told apart.
TEST(shot_detect, a_shots_camera_is_told_in_phases)
{
  const Place p = place(13);
  std::vector<Frame> fs;
  for (int i = 0; i < 36; ++i) {
    fs.push_back(shoot(p, 3.0 * i, 0));
  }
  for (int i = 0; i < 36; ++i) {
    fs.push_back(shoot(p, 3.0 * 35, 0));
  }
  const auto ph = shots::camera_phases(motions(fs), 24);
  REQUIRE(ph.size() == 2);
  CHECK(ph[0].motion.words.front() == "pan right");
  CHECK(ph[1].motion.words.front() == "static");
  CHECK(ph[0].first == 0 && ph[1].last == 70);
  CHECK(ph[1].first >= 30 && ph[1].first <= 40);
  // A stop of a few frames inside a pan is no phase: joined into it.
  std::vector<Frame> held;
  double x = 0;
  for (int i = 0; i < 60; ++i) {
    x += i >= 26 && i < 34 ? 0.0 : 3.0;
    held.push_back(shoot(p, x, 0));
  }
  const auto h = shots::camera_phases(motions(held), 24);
  REQUIRE(h.size() == 1);
  CHECK(h[0].motion.words.front() == "pan right");
  // One move throughout: one phase.
  std::vector<Frame> one;
  for (int i = 0; i < 48; ++i) {
    one.push_back(shoot(p, 0, 0, 1 + 0.004 * i));
  }
  const auto o = shots::camera_phases(motions(one), 24);
  REQUIRE(o.size() == 1);
  CHECK(o[0].motion.words.front() == "zoom in");
}

// A person filling most of the frame, walking across a still scene: with
// their box left out, the camera is still; without, it walks with them.
TEST(shot_detect, a_persons_box_is_left_out_of_the_camera)
{
  const Place bg = place(14), body = place(14);
  const shots::Box box{0.1, 0.0, 0.75, 1.0};
  std::vector<Frame> fs;
  for (int i = 0; i < 6; ++i) {
    Frame f = shoot(bg, 0, 0);
    const Frame b = shoot(body, 400 - 3.0 * i, 90);
    for (std::size_t k = 0; k < f.size(); ++k) {
      const int x = static_cast<int>(k % kW);
      if (x >= box.x1 * kW && x < box.x2 * kW) {
        f[k] = b[k];
      }
    }
    fs.push_back(std::move(f));
  }
  const auto blind = motions(fs);
  const auto masked = motions(fs, {box});
  CHECK(blind[2].valid && shots::camera_moving(blind[2]));
  CHECK(masked[2].valid && !shots::camera_moving(masked[2]));
  // A box over what moves with the camera: the fit on every point
  // stands (refit on the rest alone only where the fit followed a box).
  std::vector<Frame> pan;
  for (int i = 0; i < 6; ++i) {
    pan.push_back(shoot(bg, 3.0 * i, 0));
  }
  const auto all = motions(pan);
  const auto boxed = motions(pan, {box});
  REQUIRE(all[2].valid && boxed[2].valid);
  CHECK(std::abs(boxed[2].tx - all[2].tx) < 0.05);
  CHECK(boxed[2].tracked >= all[2].tracked - 0.02);
}

// A wipe: the second shot drawn in from the left over 12 frames; a whip
// pan: six smeared frames crossed fast between two shots. Each one
// boundary of its own kind.
TEST(shot_detect, wipes_and_whip_pans)
{
  using K = shots::ShotBoundary::Kind;
  const Place a = place(16), b = place(17);
  const Frame fa = shoot(a, 0, 0), fb = shoot(b, 0, 0);
  std::vector<Frame> fs;
  for (int i = 0; i < 40; ++i) {
    fs.push_back(fa);
  }
  for (int k = 1; k <= 12; ++k) {
    Frame f = fa;
    const int edge = kW * k / 12;
    for (std::size_t i = 0; i < f.size(); ++i) {
      if (static_cast<int>(i % kW) < edge) {
        f[i] = fb[i];
      }
    }
    fs.push_back(std::move(f));
  }
  for (int i = 0; i < 40; ++i) {
    fs.push_back(fb);
  }
  auto got = detected(fs);
  REQUIRE(got.size() == 1);
  CHECK(got[0].kind == K::Wipe);
  CHECK(got[0].frame >= 42 && got[0].frame <= 50);

  fs.clear();
  for (int i = 0; i < 40; ++i) {
    fs.push_back(shoot(a, 1.0 * i, 0));
  }
  for (int i = 0; i < 3; ++i) {
    fs.push_back(smeared(shoot(a, 40.0 + 30 * i, 0), 24));
  }
  for (int i = 0; i < 3; ++i) {
    fs.push_back(smeared(shoot(b, 30.0 * i, 0), 24));
  }
  for (int i = 0; i < 40; ++i) {
    fs.push_back(shoot(b, 90.0 + 1.0 * i, 0));
  }
  got = detected(fs);
  REQUIRE(got.size() == 1);
  CHECK(got[0].kind == K::Whip);
  CHECK(got[0].frame >= 41 && got[0].frame <= 45);
}

// A camera HELD (camera_held): from a frame half a second back, many
// points across the frame not moved at all. A deck still under a
// drifting sky is held; a slow zoom over the whole frame is not (points
// move but about its middle); one small still thing -- what the camera
// follows -- is not either (it lies across too little of the frame).
TEST(shot_detect, a_camera_held_is_told_by_what_did_not_move)
{
  const Place p = place(3);
  const Frame a = shoot(p, 0, 0);
  // The whole frame zoomed in 1.5% (a 6%-in-two-seconds zoom's half
  // second): not held.
  const auto zoom = motion(a, shoot(p, 0, 0, 1.015));
  CHECK(!shots::camera_held(zoom));
  // The lower half as it was, the upper zoomed: held.
  Frame deck = shoot(p, 0, 0, 1.015);
  const std::size_t plane = static_cast<std::size_t>(kW) * kH;
  for (int c = 0; c < 3; ++c) {
    for (int y = kH / 2; y < kH; ++y) {
      for (int x = 0; x < kW; ++x) {
        const std::size_t i = c * plane + static_cast<std::size_t>(y) * kW +
                              x;
        deck[i] = a[i];
      }
    }
  }
  const auto held = motion(a, deck);
  CHECK(shots::camera_held(held));
  CHECK(held.still_spread >= 0.8);
  // ...but not where what stood still is a person (their box): someone
  // standing still is no camera held.
  const auto person = shots::estimate_motion(
      shots::gray_of(a.data(), kH, kW), shots::gray_of(deck.data(), kH, kW),
      {{0.0, 0.5, 1.0, 1.0}});
  CHECK(!shots::camera_held(person));
  // Panned, but a column a sixth of the frame wide as it was (a subject
  // the camera follows): not held.
  Frame follow = shoot(p, 6, 0);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < kH; ++y) {
      for (int x = kW / 2; x < kW / 2 + kW / 6; ++x) {
        const std::size_t i = c * plane + static_cast<std::size_t>(y) * kW +
                              x;
        follow[i] = a[i];
      }
    }
  }
  const auto pan = motion(a, follow);
  CHECK(!shots::camera_held(pan));
  // Seconds back, a deck a ship has rolled under -- shifted under a
  // pixel -- still held; half a second back it would not be.
  const auto rolled = motion(a, shoot(p, 0.5, 0.3));
  CHECK(shots::camera_held(rolled, true));
  CHECK(!shots::camera_held(rolled));
}

namespace {

// Frames in (each padded or cut into bars as asked), one person record a
// frame beside them.
class ShotSource : public TypedStage<ShotSource> {
public:
  static constexpr const char* kTypeName = "ut-shot-source";
  using TypedStage::TypedStage;
  std::vector<Frame> frames;
  int pad = 0;        // elements past each row (a strided beat)
  int bars = 0;       // black rows above and below the picture
  bool people = false;
  std::size_t next = 0;

  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= frames.size()) {
      ctx.signal_done();
      co_return;
    }
    const Frame& f = frames[next];
    const int h = kH + 2 * bars;
    const std::int64_t rs = kW + pad;
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, h, kW};
    b->resize_contiguous(static_cast<std::size_t>(3 * h * rs));
    std::fill(b->data.begin(), b->data.end(), std::uint8_t{0});
    if (pad != 0) {
      b->strides = {h * rs, rs, 1};
    }
    const std::size_t plane = static_cast<std::size_t>(kW) * kH;
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < kH; ++y) {
        std::copy_n(f.data() + c * plane + static_cast<std::size_t>(y) * kW,
                    kW,
                    b->data.data() + (c * h + y + bars) * rs);
      }
    }
    FlexData sb = FlexData::make_object();
    sb.as_object().insert(
        sideband::kPtsUs,
        FlexData::make_uint(static_cast<std::uint64_t>(next) * 40000));
    b->sideband = std::move(sb);
    co_await ctx.write(0, std::move(b));
    if (people) {
      // One person, named 7, in the left quarter; a dog never named.
      FlexData rec = FlexData::make_object();
      auto o = rec.as_object();
      o.insert("frame_width", FlexData::make_uint(kW));
      o.insert("frame_height", FlexData::make_uint(h));
      FlexData list = FlexData::make_array();
      auto add = [&](double x1, double x2, std::int64_t id, int cls) {
        FlexData e = FlexData::make_object();
        auto eo = e.as_object();
        eo.insert("x1", FlexData::make_real(x1));
        eo.insert("y1", FlexData::make_real(bars + 10.0));
        eo.insert("x2", FlexData::make_real(x2));
        eo.insert("y2", FlexData::make_real(bars + kH - 10.0));
        eo.insert("score", FlexData::make_real(0.9));
        eo.insert("class_id", FlexData::make_int(cls));
        if (id >= 0) {
          eo.insert("person_id", FlexData::make_int(id));
        }
        list.as_array().push_back(std::move(e));
      };
      add(4, 48, 7, 0);
      add(120, 170, -1, 16);
      o.insert("detections", std::move(list));
      co_await ctx.write(1, make_payload<FlexDataPayload>(std::move(rec)));
    }
    ++next;
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "frames", .doc = "", .type = &typeid(TensorBeatPayload)},
      {.name = "people", .doc = "", .type = &typeid(FlexDataPayload)}};
    static const StageSpec sp = {.type_name = kTypeName, .doc = "",
                                 .display_name = "", .oports = op};
    return sp;
  }
};

class ShotSink : public TypedStage<ShotSink> {
public:
  static constexpr const char* kTypeName = "ut-shot-sink";
  using TypedStage::TypedStage;
  std::vector<FlexData> beats;

  void reset_run_state() override { beats.clear(); }

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    if (const auto* fd = dynamic_cast<const FlexDataPayload*>(in.get())) {
      beats.push_back(fd->data);
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec sp = {.type_name = kTypeName, .doc = "",
                                 .display_name = "", .iports = ip};
    return sp;
  }
};

struct Run {
  bool ok = false;
  std::vector<FlexData> shots;  // kind: shot
  int progress = 0;             // kind: progress
  // The most the stage held (frames of history) and booked, what that
  // history needs, and the booking once the clip ended.
  std::size_t peak_held = 0;
  std::uint64_t peak_booked = 0, needed = 0, after = 1;
};

Run
run_stage(const std::vector<Frame>& fs, int pad, int bars, bool people,
          FlexData cfg)
{
  Session sess;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<ShotSource>(&sess, "src",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  src_u->frames = fs;
  src_u->pad = pad;
  src_u->bars = bars;
  src_u->people = people;
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  std::vector<InEdge> in = {{src, 0}};
  if (people) {
    in.push_back({src, 1});
  }
  auto* st = pl->insert_stage(std::make_unique<ShotDetectStage>(
      &sess, "shots", std::move(in), std::move(cfg)));
  auto* sink = static_cast<ShotSink*>(pl->insert_stage(
      std::make_unique<ShotSink>(&sess, "sink", std::vector<InEdge>{{st, 0}},
                                 FlexData::make_object())));
  const auto* stage = static_cast<const ShotDetectStage*>(st);
  Run r;
  {
    PipelineRuntime rt(pl.get(), &sess);
    r.ok = rt.launch();
    if (r.ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  for (std::size_t i = 0; i < sink->beats.size(); ++i) {
    const FlexData& b = sink->beats[i];
    const std::string kind(
        b.as_object().at(shot_keys::kKind).as_string(""));
    if (kind == shot_keys::kKindShot) {
      r.shots.push_back(b);
    } else if (kind == shot_keys::kKindProgress) {
      ++r.progress;
    }
  }
  auto* mgr = sess.services()->generative_model_manager();
  r.after = mgr ? mgr->declared_scratch("shot-detect:shots") : 0;
  r.peak_held = stage->peak_held_frames();
  r.peak_booked = stage->peak_booked();
  r.needed = stage->run_bytes(kW, kH + 2 * bars,
                              static_cast<std::int64_t>(r.peak_held),
                              people ? 2 : 0);
  return r;
}

std::uint64_t
first_frame(const FlexData& b)
{
  return b.as_object().at(shot_keys::kFirstFrame).as_uint(0);
}

}  // namespace

// The stage in a pipeline: a pan, a cut, a dissolve. Its shots begin
// where the detector's boundaries are (driven by hand on the same
// frames), at their frames' times; a strided beat, a letterboxed picture
// with its area named, and a person record beside the frames leave the
// shots where they are.
TEST(shot_detect, the_stage_tells_the_detectors_shots)
{
  const Place a = place(11), b = place(12), c = place(13);
  std::vector<Frame> fs;
  for (int i = 0; i < 40; ++i) {
    fs.push_back(shoot(a, 1.5 * i, 0));
  }
  for (int i = 0; i < 40; ++i) {
    fs.push_back(shoot(b, 0, 0));
  }
  const Frame bb = shoot(b, 0, 0), cc = shoot(c, 0, 0);
  for (int i = 0; i < 16; ++i) {
    fs.push_back(blend(bb, cc, (i + 1) / 17.0));
  }
  for (int i = 0; i < 40; ++i) {
    fs.push_back(cc);
  }
  const auto want = detected(fs);
  REQUIRE(want.size() == 2);

  const Run plain = run_stage(fs, 0, 0, false, FlexData::make_object());
  REQUIRE(plain.ok);
  REQUIRE(plain.shots.size() == 3);
  CHECK(plain.progress == static_cast<int>((fs.size() - 1) / 48));
  CHECK(first_frame(plain.shots[0]) == 0);
  for (std::size_t i = 0; i < want.size(); ++i) {
    const auto o = plain.shots[i + 1].as_object();
    CHECK(first_frame(plain.shots[i + 1]) ==
          static_cast<std::uint64_t>(want[i].frame));
    CHECK(std::fabs(o.at(shot_keys::kStart).as_real(-1) -
                    want[i].frame * 0.04) < 1e-9);
    CHECK(o.at(shot_keys::kIndex).as_uint(9) == i + 1);
  }
  CHECK(plain.shots[1].as_object().at(shot_keys::kTransition).as_string("")
        == "cut");
  CHECK(plain.shots[2].as_object().at(shot_keys::kTransition).as_string("")
        == "dissolve");
  // The pan is told in the first shot's camera.
  const FlexData cam0 = plain.shots[0].as_object().at(shot_keys::kCamera);
  CHECK(cam0.as_object().at("pan").as_real(0) != 0);

  const std::string json = [&] {
    std::string j;
    for (const auto& s : plain.shots) {
      j += s.to_json();
    }
    return j;
  }();
  // Padded rows: the very same beats.
  const Run strided = run_stage(fs, 24, 0, false, FlexData::make_object());
  REQUIRE(strided.ok);
  std::string sj;
  for (const auto& s : strided.shots) {
    sj += s.to_json();
  }
  CHECK(sj == json);

  // Letterboxed, the area named: the same shots.
  FlexData area = FlexData::make_object();
  const double bar = 12.0 / (kH + 24);
  area.as_object().insert(shot_keys::kAreaY0, FlexData::make_real(bar));
  area.as_object().insert(shot_keys::kAreaY1, FlexData::make_real(1 - bar));
  const Run boxed = run_stage(fs, 0, 12, false, std::move(area));
  REQUIRE(boxed.ok);
  REQUIRE(boxed.shots.size() == plain.shots.size());
  for (std::size_t i = 0; i < plain.shots.size(); ++i) {
    CHECK(first_frame(boxed.shots[i]) == first_frame(plain.shots[i]));
  }

  // A person record a frame: the same shots, and person 7 in each.
  const Run seen = run_stage(fs, 0, 0, true, FlexData::make_object());
  REQUIRE(seen.ok);
  REQUIRE(seen.shots.size() == plain.shots.size());
  for (std::size_t i = 0; i < plain.shots.size(); ++i) {
    CHECK(first_frame(seen.shots[i]) == first_frame(plain.shots[i]));
    const FlexData people = seen.shots[i].as_object().at(shot_keys::kPeople);
    const auto arr = people.as_array();
    REQUIRE(arr.size() == 1);
    const FlexData who = arr.at(0);
    CHECK(who.as_object().at("id").as_int(-1) == 7);
  }

  // Booked: at least what the most history held needs, nothing once
  // the clip ended.
  for (const Run* r : {&plain, &strided, &boxed, &seen}) {
    CHECK(r->peak_booked >= r->needed);
    CHECK(r->after == 0);
  }
  // The history held is the open shot's, not the clip's: the scenes six
  // times over, each shot followed by the detector's look-ahead at most.
  std::vector<Frame> longer;
  for (int k = 0; k < 6; ++k) {
    longer.insert(longer.end(), fs.begin(), fs.end());
  }
  const Run lr = run_stage(longer, 0, 0, true, FlexData::make_object());
  REQUIRE(lr.ok);
  std::uint64_t longest = 0;
  for (const auto& sh : lr.shots) {
    longest = std::max(longest,
                       sh.as_object().at(shot_keys::kFrames).as_uint(0));
  }
  std::fprintf(stderr, "  %zu shots in %zu frames: held at most %zu "
               "(longest shot %llu); booked %llu B, needs %llu\n",
               lr.shots.size(), longer.size(), lr.peak_held,
               static_cast<unsigned long long>(longest),
               static_cast<unsigned long long>(lr.peak_booked),
               static_cast<unsigned long long>(lr.needed));
  CHECK(lr.shots.size() == 6 * plain.shots.size());
  CHECK(lr.peak_held < longer.size() / 2);
  CHECK(lr.peak_booked >= lr.needed);
  CHECK(lr.after == 0);
}
