// face-track's geometry (stages/vision/face-track.h):
//
//   plan_matches_the_reference   VPIPE_FACE_TRACK_GOLDEN: boxes, canvas,
//                                kept frames, face rects, weights, shots
//                                and the first crops against
//                                tools/dump_face_track_golden.py (a
//                                restatement of ComfyUI-H3-FaceRefine's
//                                H3FaceTrackCrop)
//   the_subject_is_chosen        no env: by identity (named, the largest
//                                face), by continuity without ids, a head
//                                standing in for a turned face
//   smoothing_never_crosses_a_cut  no env
//   stitch_matches_the_reference  VPIPE_FACE_TRACK_GOLDEN: the refined
//                                crop composited (rect / ellipse / full
//                                crop; colour match; weights) against the
//                                restated H3FaceStitch

#include "minitest.h"
#include <mach/mach.h>
#include "heap-peak.h"

#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/apple-face-detect.h"
#include "stages/vision/face-stitch-stage.h"
#include "stages/vision/face-stitch.h"
#include "stages/vision/face-track-stage.h"
#include "stages/vision/pose-record.h"
#include "stages/vision/face-track.h"

#include <atomic>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace vpipe;

#define REQUIRE(cond)                                                   \
  do {                                                                  \
    const bool ok_ = static_cast<bool>(cond);                           \
    EXPECT_TRUE(ok_ && #cond);                                          \
    if (!ok_) {                                                         \
      return;                                                           \
    }                                                                   \
  } while (0)

namespace {

std::vector<double>
reals(const FlexData& a)
{
  std::vector<double> out;
  const auto arr = a.as_array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const FlexData v = arr.at(i);
    out.push_back(v.is_real() ? v.as_real(0)
                              : static_cast<double>(v.as_int(0)));
  }
  return out;
}

std::vector<bool>
bools(const FlexData& a)
{
  std::vector<bool> out;
  const auto arr = a.as_array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    out.push_back(arr.at(i).as_bool(false));
  }
  return out;
}

template <typename T>
std::vector<T>
read_raw(const std::string& path)
{
  std::ifstream f(path, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
  std::vector<T> out(b.size() / sizeof(T));
  std::memcpy(out.data(), b.data(), out.size() * sizeof(T));
  return out;
}

// One identity a frame: its face where seen, its head where only that.
face::Observations
observe(const std::vector<double>& cx, const std::vector<double>& cy,
        const std::vector<double>& h, const std::vector<double>& w,
        const std::vector<bool>& valid, const std::vector<bool>& via)
{
  face::Observations obs(cx.size());
  for (std::size_t i = 0; i < cx.size(); ++i) {
    face::Candidate c;
    c.id = 0;
    if (valid[i]) {
      c.face = true;
      c.cx = cx[i];
      c.cy = cy[i];
      c.h = h[i];
      c.w = w[i];
    } else if (via[i]) {
      c.head = true;
      c.hx = cx[i];
      c.hy = cy[i];
    } else {
      continue;  // nothing of it this frame
    }
    obs[i].push_back(c);
  }
  return obs;
}

}  // namespace

TEST(face_track, plan_matches_the_reference)
{
  const char* root = std::getenv("VPIPE_FACE_TRACK_GOLDEN");
  if (root == nullptr) {
    std::printf("SKIP: VPIPE_FACE_TRACK_GOLDEN unset\n");
    return;
  }
  int cases = 0;
  for (const char* name : {"plain", "cuts", "absent", "short", "edge"}) {
    const std::string dir = std::string(root) + "/" + name;
    std::ifstream mf(dir + "/meta.json");
    if (!mf) {
      continue;
    }
    std::stringstream ss;
    ss << mf.rdbuf();
    const FlexData meta = FlexData::from_json(ss.str());
    const auto m = meta.as_object();
    const int W = (int)m.at("width").as_int(0);
    const int H = (int)m.at("height").as_int(0);
    const FlexData pj = m.at("params");
    const auto po = pj.as_object();
    face::Params p;
    p.crop_factor = po.at("crop_factor").as_real(0);
    const std::string canvas(po.at("canvas").as_string(""));
    p.canvas = canvas == "manual" ? face::Canvas::kManual
               : canvas == "auto" ? face::Canvas::kAuto
                                  : face::Canvas::kAutoCapped768;
    p.canvas_w = (int)po.at("canvas_w").as_int(0);
    p.canvas_h = (int)po.at("canvas_h").as_int(0);
    p.smooth_window = (int)po.at("smooth_window").as_int(0);
    p.size_smooth_window = (int)po.at("size_smooth_window").as_int(0);
    p.method = std::string(po.at("method").as_string("")) == "gaussian"
                   ? face::Smooth::kGaussian
                   : face::Smooth::kMovingAverage;
    p.size_of_clip = po.at("size_of_clip").as_bool(false);
    const auto absent = bools(m.at("absent"));
    p.drop_absent = std::find(absent.begin(), absent.end(), true) !=
                    absent.end();
    std::vector<int> cuts;
    for (double c : reals(m.at("cuts"))) {
      cuts.push_back((int)c);
    }
    const auto obs = observe(reals(m.at("cx")), reals(m.at("cy")),
                             reals(m.at("h")), reals(m.at("w")),
                             bools(m.at("valid")), bools(m.at("via")));
    const face::Plan got = face::plan(obs, cuts, W, H, p);

    const FlexData want = m.at("plan");
    const auto wo = want.as_object();
    const auto canvas_wh = reals(wo.at("canvas"));
    bool same = got.canvas_w == (int)canvas_wh[0] &&
                got.canvas_h == (int)canvas_wh[1];
    const auto src = reals(wo.at("source"));
    same = same && got.source.size() == src.size();
    double box_off = 0, rect_off = 0, weight_off = 0;
    const FlexData boxes_d = wo.at("boxes");
    const FlexData rects_d = wo.at("face_rect");
    const auto boxes = boxes_d.as_array();
    const auto rects = rects_d.as_array();
    const auto weights = reals(wo.at("weights"));
    for (std::size_t k = 0; same && k < src.size(); ++k) {
      same = same && got.source[k] == (int)src[k];
      const auto b = reals(boxes.at(k));
      const auto r = reals(rects.at(k));
      const face::Box& gb = got.boxes[k];
      const face::Box& gr = got.face_rect[k];
      box_off = std::max({box_off, std::fabs(gb.x - b[0]),
                          std::fabs(gb.y - b[1]), std::fabs(gb.w - b[2]),
                          std::fabs(gb.h - b[3])});
      rect_off = std::max({rect_off, std::fabs(gr.x - r[0]),
                           std::fabs(gr.y - r[1]), std::fabs(gr.w - r[2]),
                           std::fabs(gr.h - r[3])});
      weight_off = std::max(weight_off, std::fabs(got.weights[k] -
                                                  weights[k]));
    }
    const FlexData segs_d = wo.at("segments");
    const auto segs = segs_d.as_array();
    same = same && segs.size() == got.segments.size();
    for (std::size_t s = 0; same && s < segs.size(); ++s) {
      const auto ab = reals(segs.at(s));
      same = got.segments[s].first == (int)ab[0] &&
             got.segments[s].second == (int)ab[1];
    }
    // The first crops, sampled from the case's picture.
    const auto img = read_raw<std::uint8_t>(dir + "/image.u8");
    const auto crops = read_raw<float>(dir + "/crops.f32");
    const std::size_t plane = (std::size_t)got.canvas_w * got.canvas_h;
    double crop_off = 0;
    std::vector<float> mine(3 * plane);
    for (std::size_t k = 0; k < 3 && k < got.boxes.size() &&
                            (k + 1) * 3 * plane <= crops.size(); ++k) {
      face::crop_f32(img.data(), W, H, (std::int64_t)W * H, W, got.boxes[k],
                     got.canvas_w, got.canvas_h, mine.data());
      for (std::size_t i = 0; i < 3 * plane; ++i) {
        crop_off = std::max<double>(
            crop_off, std::fabs(mine[i] - crops[k * 3 * plane + i]));
      }
    }
    std::fprintf(stderr, "  %s: %zu of %d frames kept, canvas %dx%d, box "
                 "%.2e px, face rect %.2e px, weights %.2e, crop %.2e "
                 "(of 1), %s\n", name, got.source.size(),
                 got.source_frames, got.canvas_w, got.canvas_h, box_off,
                 rect_off, weight_off, crop_off,
                 same ? "same frames / canvas / shots" : "DIFFERENT");
    // The per-frame strength, both arms.
    double str_off = 0;
    {
      face::Plan sp = got;
      const FlexData sd = wo.at("strength"), ad = wo.at("strength_arms");
      for (const char* arm : {"default", "relative"}) {
        const FlexData a = ad.as_object().at(arm);
        face::StrengthParams q;
        q.small_face = bag::real(a, "small");
        q.large_face = bag::real(a, "large");
        q.face_px_small = bag::real(a, "px_small");
        q.face_px_large = bag::real(a, "px_large");
        q.gamma = bag::real(a, "gamma");
        q.smooth = (int)bag::integer(a, "smooth");
        q.relative = bag::flag(a, "relative");
        const auto want_s = reals(sd.as_object().at(arm));
        const auto got_s = face::strength(sp, q);
        if (want_s.size() != got_s.size()) {
          str_off = 1e9;
          continue;
        }
        for (std::size_t k = 0; k < want_s.size(); ++k) {
          str_off = std::max(str_off, std::fabs(want_s[k] - got_s[k]));
        }
      }
    }
    std::fprintf(stderr, "  %s: strength %.2e off\n", name, str_off);
    EXPECT_TRUE(str_off < 1e-9);
    EXPECT_TRUE(same);
    EXPECT_TRUE(box_off < 1e-6);
    EXPECT_TRUE(rect_off < 1e-6);
    EXPECT_TRUE(weight_off < 1e-9);
    // float sampling, as torch's: a few float ulps of a level.
    EXPECT_TRUE(crop_off < 1e-4);
    ++cases;
  }
  EXPECT_TRUE(cases == 5);
}

TEST(face_track, the_subject_is_chosen)
{
  // Two people: id 3 large on the left, id 5 small on the right; frames
  // 10-14 id 3 turned away (head only).
  const int B = 30;
  face::Observations obs(B);
  for (int i = 0; i < B; ++i) {
    face::Candidate a;
    a.id = 3;
    if (i >= 10 && i < 15) {
      a.head = true;
      a.hx = 300 + i;
      a.hy = 200;
    } else {
      a.face = true;
      a.cx = 300 + i;
      a.cy = 200;
      a.h = 120;
      a.w = 100;
    }
    face::Candidate b;
    b.id = 5;
    b.face = true;
    b.cx = 900;
    b.cy = 250;
    b.h = 60;
    b.w = 50;
    obs[i] = {b, a};
  }
  face::Params p;
  face::Plan auto_pick = face::plan(obs, {}, 1280, 720, p);
  EXPECT_TRUE(auto_pick.subject == 3);
  EXPECT_TRUE(auto_pick.seen == 25 && auto_pick.via_head == 5);
  // The crop follows the head through the turn: centred near x 312.
  const face::Box& b12 = auto_pick.boxes[12];
  EXPECT_TRUE(std::fabs(b12.x + b12.w / 2 - 312) < 6);
  EXPECT_TRUE(!auto_pick.detected[12] && auto_pick.detected[20]);
  EXPECT_TRUE(auto_pick.weights[12] < auto_pick.weights[25]);

  p.target = 5;
  face::Plan named = face::plan(obs, {}, 1280, 720, p);
  EXPECT_TRUE(named.subject == 5);
  EXPECT_TRUE(std::fabs(named.boxes[0].x + named.boxes[0].w / 2 - 900) < 1);

  // No identities: the largest face at the shot's start, followed by
  // continuity -- here the large face moving right, a small one still.
  for (auto& f : obs) {
    for (auto& c : f) {
      c.id = -1;
    }
  }
  p.target = -1;
  face::Plan cont = face::plan(obs, {}, 1280, 720, p);
  EXPECT_TRUE(cont.subject == -1);
  EXPECT_TRUE(std::fabs(cont.boxes[25].x + cont.boxes[25].w / 2 - 325) < 3);
  // (no face in frames 10-14 for the subject, but another face is in
  // the frame: no head stands in, they are filled.)
  EXPECT_TRUE(cont.via_head == 0 && cont.filled == 5);
}

TEST(face_track, smoothing_never_crosses_a_cut)
{
  // A step at the cut stays a step; without the cut it is smoothed.
  std::vector<double> v(40, 100.0);
  for (int i = 20; i < 40; ++i) {
    v[i] = 500.0;
  }
  const auto segs = face::segments(40, {20});
  const auto cut = face::smooth_seg(v, 21, face::Smooth::kGaussian, segs);
  const auto whole = face::smooth(v, 21, face::Smooth::kGaussian);
  EXPECT_TRUE(std::fabs(cut[19] - 100.0) < 1e-9);
  EXPECT_TRUE(std::fabs(cut[20] - 500.0) < 1e-9);
  EXPECT_TRUE(whole[19] > 150.0 && whole[20] < 450.0);
  // interpolation per shot: a gap at a shot's end is held, not drawn
  // toward the next shot.
  std::vector<double> x = {1, 2, 0, 0, 10, 11};
  std::vector<bool> ok = {true, true, false, false, true, true};
  const auto f = face::interp_gaps_seg(x, ok, face::segments(6, {4}));
  EXPECT_TRUE(f[2] == 2.0 && f[3] == 2.0);
  const auto g = face::interp_gaps(x, ok);
  EXPECT_TRUE(std::fabs(g[2] - 4.6666666666666667) < 1e-12);
}

namespace {

constexpr int kSW = 320, kSH = 180;

// A person's whole-body keypoints: a face of height `fh` (brows to chin
// 1 / 1.35 of it) centred at (cx, cy), or -- `turned` -- only the head
// points scored.
pose::Person
person_at(double cx, double cy, double fh, std::int64_t id, bool turned)
{
  pose::Person p;
  p.keypoints.assign(133, pose::Keypoint{0, 0, 0.0f});
  const double span = fh / 1.35;
  const double top = cy - fh / 2, brow = top + 0.35 * span;
  const double chin = brow + span;
  for (int k = 0; k < 5; ++k) {
    p.keypoints[k] = {(float)(cx + (k - 2) * 3), (float)(brow + span / 3),
                      0.9f};
  }
  if (!turned) {
    for (int j = 0; j < 68; ++j) {
      // jaw 0-16 across the width, brows 17-26 on the brow line, the
      // rest between.
      const double t = (j % 17) / 16.0;
      double x = cx - fh * 0.4 + t * fh * 0.8, y = 0.5 * (brow + chin);
      if (j < 17) {
        y = brow + span * (0.3 + 0.7 * std::sin(t * 3.14159));
      } else if (j < 27) {
        x = cx - fh * 0.3 + (j - 17) / 9.0 * fh * 0.6;
        y = brow;
      }
      p.keypoints[23 + j] = {(float)x, (float)y, 0.9f};
    }
    p.keypoints[23 + 8] = {(float)cx, (float)chin, 0.9f};
  }
  p.box = {(float)(cx - fh), (float)(cy - fh), (float)(cx + fh),
           (float)(cy + 3 * fh)};
  p.extra = FlexData::make_object();
  bag::set(p.extra, "person_id", FlexData::make_int(id));
  return p;
}

class FaceSource : public TypedStage<FaceSource> {
public:
  static constexpr const char* kTypeName = "ut-face-source";
  using TypedStage::TypedStage;
  int frames = 40;
  int pad = 0;
  std::size_t next = 0;

  static std::vector<std::uint8_t>
  picture(std::size_t n)
  {
    std::vector<std::uint8_t> f(3 * kSW * kSH);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < kSH; ++y) {
        for (int x = 0; x < kSW; ++x) {
          f[(c * kSH + y) * kSW + x] = (std::uint8_t)(
              (x * (c + 1) + y * 3 + (int)n * 5) & 255);
        }
      }
    }
    return f;
  }

  static FlexData
  record(std::size_t n)
  {
    pose::Record r;
    r.frame_width = kSW;
    r.frame_height = kSH;
    r.skeleton = pose::layout_named("coco_wholebody");
    // Person 4: large, drifting right, turned away in frames 15-19;
    // person 9: small, still.
    r.persons.push_back(person_at(90 + 2.0 * n, 80, 50, 4,
                                  n >= 15 && n < 20));
    r.persons.push_back(person_at(260, 70, 24, 9, false));
    return pose::to_flex(r);
  }

  Job
  process(RuntimeContext& ctx) override
  {
    if ((int)next >= frames) {
      ctx.signal_done();
      co_return;
    }
    const auto f = picture(next);
    const std::int64_t rs = kSW + pad;
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, kSH, kSW};
    b->resize_contiguous((std::size_t)(3 * kSH * rs));
    if (pad != 0) {
      b->strides = {kSH * rs, rs, 1};
    }
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < kSH; ++y) {
        std::memcpy(b->data.data() + (c * kSH + y) * rs,
                    f.data() + (c * kSH + y) * kSW, kSW);
      }
    }
    FlexData sb = FlexData::make_object();
    bag::set(sb, "tag", FlexData::make_int((std::int64_t)(100 + next)));
    b->sideband = std::move(sb);
    co_await ctx.write(0, std::move(b));
    co_await ctx.write(1, make_payload<FlexDataPayload>(record(next)));
    ++next;
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "frames", .doc = "", .type = &typeid(TensorBeatPayload)},
      {.name = "poses", .doc = "", .type = &typeid(FlexDataPayload)}};
    static const StageSpec sp = {.type_name = kTypeName, .doc = "",
                                 .display_name = "", .oports = op};
    return sp;
  }
};

class FaceSink : public TypedStage<FaceSink> {
public:
  static constexpr const char* kTypeName = "ut-face-sink";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> crops;
  std::vector<std::int64_t> frame, tag;
  std::vector<std::int64_t> shape;
  FlexData record;
  std::vector<float> strength;

  void reset_run_state() override { crops.clear(); }

  Job
  process(RuntimeContext& ctx) override
  {
    auto t = co_await ctx.read(1);
    if (t) {
      if (const auto* fd = dynamic_cast<const FlexDataPayload*>(t.get())) {
        record = fd->data;
      }
    }
    if (ctx.iport_connected(2)) {
      if (auto sb = co_await ctx.read(2)) {
        const auto* tb = dynamic_cast<const TensorBeatPayload*>(sb.get());
        if (tb != nullptr && tb->dtype == TensorBeat::DType::F32) {
          strength.assign(tb->as_f32(), tb->as_f32() + tb->element_count());
        }
      }
    }
    for (;;) {
      auto in = co_await ctx.read(0);
      if (!in) {
        break;
      }
      const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
      if (tb == nullptr) {
        continue;
      }
      shape.assign(tb->shape.begin(), tb->shape.end());
      crops.emplace_back(tb->as_u8(), tb->as_u8() + tb->element_count());
      frame.push_back(bag::integer(tb->sideband, "frame", -1));
      tag.push_back(bag::integer(tb->sideband, "tag", -1));
    }
    ctx.signal_done();
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "crops", .doc = "", .type = nullptr},
      {.name = "transform", .doc = "", .type = nullptr},
      {.name = "strength", .doc = "", .type = nullptr}};
    static const StageSpec sp = {.type_name = kTypeName, .doc = "",
                                 .display_name = "", .iports = ip};
    return sp;
  }
};

}  // namespace

// The stage in a pipeline: its transform is the plan of its own
// candidates, its crops face::crop of its frames; a strided beat gives
// the same; the booking goes at the end.
TEST(face_track, the_stage_crops_as_the_library)
{
  // The candidates a record gives: person 4's face box from its keypoints
  // (height 50 back from brows-to-chin), its head only when turned.
  const auto c0 = FaceTrackStage::candidates_of(FaceSource::record(0), 0.3);
  EXPECT_TRUE(c0.size() == 2);
  if (c0.size() != 2) {
    return;
  }
  EXPECT_TRUE(c0[0].id == 4 && c0[0].face && std::fabs(c0[0].h - 50) < 1e-3);
  EXPECT_TRUE(std::fabs(c0[0].cy - 80) < 1e-3);
  const auto c16 = FaceTrackStage::candidates_of(FaceSource::record(16),
                                                 0.3);
  EXPECT_TRUE(!c16[0].face && c16[0].head);

  for (int pad : {0, 24}) {
    Session sess;
    auto* mgr = sess.services()->generative_model_manager();
    FlexData cfg = FlexData::make_object();
    bag::set(cfg, "canvas_width", FlexData::make_int(128));
    bag::set(cfg, "canvas_height", FlexData::make_int(96));
    bag::set(cfg, "smooth_window", FlexData::make_int(9));
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<FaceSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->pad = pad;
    src_u->allocate_oports(2);
    auto* src = pl->insert_stage(std::move(src_u));
    auto* st = pl->insert_stage(std::make_unique<FaceTrackStage>(
        &sess, "ft", std::vector<InEdge>{{src, 0}, {src, 1}},
        std::move(cfg)));
    auto* sink = static_cast<FaceSink*>(pl->insert_stage(
        std::make_unique<FaceSink>(&sess, "sink",
                                   std::vector<InEdge>{{st, 0}, {st, 1},
                                                       {st, 2}},
                                   FlexData::make_object())));
    bool ok = false;
    {
      PipelineRuntime rt(pl.get(), &sess);
      ok = rt.launch();
      if (ok) {
        rt.wait_idle();
        rt.stop();
      }
    }
    REQUIRE(ok);
    face::Plan got;
    std::string why;
    REQUIRE(FaceTrackStage::plan_of(sink->record, &got, &why));
    // The library's plan of the same candidates.
    face::Observations obs;
    for (int n = 0; n < 40; ++n) {
      obs.push_back(FaceTrackStage::candidates_of(FaceSource::record(n),
                                                  0.3));
    }
    face::Params p;
    p.canvas_w = 128;
    p.canvas_h = 96;
    p.smooth_window = 9;
    const face::Plan want = face::plan(obs, {}, kSW, kSH, p);
    bool same = got.subject == 4 && got.source == want.source &&
                got.canvas_w == 128 && got.canvas_h == 96;
    double off = 0;
    for (std::size_t k = 0; same && k < want.boxes.size(); ++k) {
      // (the record carries the box as doubles: exact)
      off = std::max({off, std::fabs(got.boxes[k].x - want.boxes[k].x),
                      std::fabs(got.boxes[k].h - want.boxes[k].h)});
    }
    std::size_t bytes_off = 0;
    REQUIRE(sink->crops.size() == want.source.size());
    std::vector<std::uint8_t> mine(3 * 128 * 96);
    for (std::size_t k = 0; k < want.source.size(); ++k) {
      const auto f = FaceSource::picture((std::size_t)want.source[k]);
      face::crop(f.data(), kSW, kSH, kSW * kSH, kSW, want.boxes[k], 128, 96,
                 mine.data());
      for (std::size_t i = 0; i < mine.size(); ++i) {
        bytes_off += mine[i] != sink->crops[k][i];
      }
      same = same && sink->frame[k] == want.source[k] &&
             sink->tag[k] == 100 + want.source[k];
    }
    const std::size_t after = mgr->declared_scratch("face-track:ft");
    std::fprintf(stderr, "  pad %d: %zu crops, boxes %.1e px off, %zu "
                 "bytes off, followed person %lld (head only in %d), "
                 "booked after %zu\n", pad, sink->crops.size(), off,
                 bytes_off, (long long)got.subject, want.via_head, after);
    EXPECT_TRUE(same);
    EXPECT_TRUE(off == 0);
    EXPECT_TRUE(bytes_off == 0);
    EXPECT_TRUE(want.via_head == 5);
    EXPECT_TRUE(after == 0);
    // The strength: the library's at the defaults, as f32.
    const auto ws = face::strength(want, face::StrengthParams{});
    bool str_same = sink->strength.size() == ws.size();
    for (std::size_t k = 0; str_same && k < ws.size(); ++k) {
      str_same = sink->strength[k] == (float)ws[k];
    }
    EXPECT_TRUE(str_same);
  }
}

TEST(face_track, stitch_matches_the_reference)
{
  const char* root = std::getenv("VPIPE_FACE_TRACK_GOLDEN");
  if (root == nullptr) {
    std::printf("SKIP: VPIPE_FACE_TRACK_GOLDEN unset\n");
    return;
  }
  int arms = 0;
  for (const char* name : {"plain", "cuts", "absent", "short", "edge"}) {
    const std::string dir = std::string(root) + "/" + name;
    std::ifstream mf(dir + "/meta.json");
    if (!mf) {
      continue;
    }
    std::stringstream ss;
    ss << mf.rdbuf();
    const FlexData meta = FlexData::from_json(ss.str());
    const auto m = meta.as_object();
    if (!m.contains("stitch")) {
      continue;
    }
    // The plan as the reference wrote it (record_of's shape).
    const FlexData pj = m.at("plan");
    const auto po = pj.as_object();
    face::Plan pl;
    pl.src_w = (int)m.at("width").as_int(0);
    pl.src_h = (int)m.at("height").as_int(0);
    const auto cv = reals(po.at("canvas"));
    pl.canvas_w = (int)cv[0];
    pl.canvas_h = (int)cv[1];
    const FlexData boxes_d = po.at("boxes"), rects_d = po.at("face_rect");
    const auto valid = bools(m.at("valid"));
    const auto src = reals(po.at("source"));
    const auto weights = reals(po.at("weights"));
    for (std::size_t k = 0; k < src.size(); ++k) {
      const auto b = reals(boxes_d.as_array().at(k));
      const auto r = reals(rects_d.as_array().at(k));
      pl.source.push_back((int)src[k]);
      pl.boxes.push_back({b[0], b[1], b[2], b[3]});
      pl.face_rect.push_back({r[0], r[1], r[2], r[3]});
      pl.weights.push_back(weights[k]);
      pl.detected.push_back(valid[(std::size_t)src[k]]);
    }
    const auto img = read_raw<std::uint8_t>(dir + "/image.u8");
    const auto refined = read_raw<float>(dir + "/refined.f32");
    const std::size_t plane = (std::size_t)pl.src_w * pl.src_h;
    const FlexData arms_d = m.at("stitch");
    const auto ao = arms_d.as_object();
    for (const char* arm_name : {"rect", "ellipse", "full"}) {
      const FlexData a = ao.at(arm_name);
      face::StitchParams sp;
      const std::string reg(bag::text(a, "region"));
      sp.region = reg == "face_only"      ? face::Region::kFaceRect
                  : reg == "face_ellipse" ? face::Region::kFaceEllipse
                                          : face::Region::kFullCrop;
      sp.dilation = (int)bag::integer(a, "dilation");
      sp.feather = (int)bag::integer(a, "feather");
      sp.colour_match = bag::real(a, "colour_match");
      sp.blend = bag::real(a, "blend");
      const std::string und(bag::text(a, "undetected"));
      sp.undetected = und == "fade_out" ? face::Undetected::kFadeOut
                      : und == "skip"   ? face::Undetected::kSkip
                                        : face::Undetected::kCompositeAnyway;
      const auto want =
          read_raw<float>(dir + "/stitch-" + arm_name + ".f32");
      double off = 0, moved = 0;
      for (int k = 0; k < 2 && k < (int)pl.source.size(); ++k) {
        std::vector<float> base(3 * plane);
        for (std::size_t i = 0; i < 3 * plane; ++i) {
          base[i] = img[i] / 255.0f;
        }
        face::composite(pl, k, sp, refined.data(), base.data());
        for (std::size_t i = 0; i < 3 * plane; ++i) {
          off = std::max<double>(off,
                                 std::fabs(base[i] - want[k * 3 * plane + i]));
          moved = std::max<double>(moved, std::fabs(want[k * 3 * plane + i] -
                                                    img[i] / 255.0f));
        }
      }
      std::fprintf(stderr, "  %s / %s: %.2e off the reference (it moves "
                   "the frame up to %.2f)\n", name, arm_name, off, moved);
      EXPECT_TRUE(off < 1e-4);
      EXPECT_TRUE(moved > 0.05 || std::string(arm_name) == "ellipse");
      ++arms;
    }
    // SAM masks given: prepared (binarized, empty -> the face rect),
    // averaged over the reference's window, then the mask path.
    if (ao.contains("sam")) {
      const FlexData a = ao.at("sam");
      face::StitchParams sp;
      sp.dilation = (int)bag::integer(a, "dilation");
      sp.feather = (int)bag::integer(a, "feather");
      sp.colour_match = bag::real(a, "colour_match");
      sp.blend = bag::real(a, "blend");
      const int smooth = (int)bag::integer(a, "mask_smooth");
      std::vector<float> raw = read_raw<float>(dir + "/masks.f32");
      const int B = (int)pl.source.size();
      const std::size_t cn = (std::size_t)pl.canvas_w * pl.canvas_h;
      REQUIRE(raw.size() == (std::size_t)B * cn);
      int own = 0;
      for (int k = 0; k < B; ++k) {
        own += face::prepare_mask(pl, k, raw.data() + k * cn) ? 1 : 0;
      }
      const int w = face::mask_smooth_window(B, smooth);
      const auto want = read_raw<float>(dir + "/stitch-sam.f32");
      double off = 0, moved = 0;
      for (int k = 0; k < 2 && k < B; ++k) {
        std::vector<float> sm(cn, 0.0f);
        if (w > 0) {
          const float inv = 1.0f / (float)w;
          for (int j = -w / 2; j <= w / 2; ++j) {
            const int q = std::clamp(k + j, 0, B - 1);
            for (std::size_t i = 0; i < cn; ++i) {
              sm[i] += raw[q * cn + i] * inv;
            }
          }
        } else {
          std::copy(raw.begin() + k * cn, raw.begin() + (k + 1) * cn,
                    sm.begin());
        }
        std::vector<float> base(3 * plane);
        for (std::size_t i = 0; i < 3 * plane; ++i) {
          base[i] = img[i] / 255.0f;
        }
        face::composite(pl, k, sp, refined.data(), base.data(), sm.data());
        for (std::size_t i = 0; i < 3 * plane; ++i) {
          off = std::max<double>(off,
                                 std::fabs(base[i] - want[k * 3 * plane + i]));
          moved = std::max<double>(moved, std::fabs(want[k * 3 * plane + i] -
                                                    img[i] / 255.0f));
        }
      }
      std::fprintf(stderr, "  %s / sam: %d of %d masks the model's, window "
                   "%d; %.2e off the reference (moves up to %.2f)\n", name,
                   own, B, w, off, moved);
      EXPECT_TRUE(off < 1e-4);
      EXPECT_TRUE(moved > 0.05);
      EXPECT_TRUE(own < B);
      ++arms;
    }
  }
  EXPECT_TRUE(arms == 20);
}

namespace {

// The refine's stand-in: each crop inverted.
class FaceInvert : public TypedStage<FaceInvert> {
public:
  static constexpr const char* kTypeName = "ut-face-invert";
  using TypedStage::TypedStage;
  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::U8;
    out->shape = tb->shape;
    out->resize_contiguous(tb->element_count());
    for (std::size_t i = 0; i < tb->element_count(); ++i) {
      out->data[i] = (std::uint8_t)(255 - tb->as_u8()[i]);
    }
    co_await ctx.write(0, std::move(out));
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const PortSpec op[] = {
      {.name = "out", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec sp = {.type_name = kTypeName, .doc = "",
                                 .display_name = "", .iports = ip,
                                 .oports = op};
    return sp;
  }
};

// SAM 3's stand-in: a mask a crop, an ellipse in the box its sideband
// `objects` prompts (face-track's), every fourth one empty.
std::vector<std::uint8_t>
stub_mask(const FlexData& sb, int cw, int ch, int n)
{
  std::vector<std::uint8_t> m((std::size_t)cw * ch, 0);
  if (n % 4 == 3 || !sb.is_object() || !bag::has(sb, "objects")) {
    return m;
  }
  const FlexData objs = sb.as_object().at("objects");
  const FlexData o = objs.as_array().at(0);
  const auto b = reals(o.as_object().at("box"));
  const double cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
  const double rx = (b[2] - b[0]) * 0.45, ry = (b[3] - b[1]) * 0.55;
  for (int y = 0; y < ch; ++y) {
    for (int x = 0; x < cw; ++x) {
      const double dx = (x - cx) / rx, dy = (y - cy) / ry;
      m[(std::size_t)y * cw + x] = dx * dx + dy * dy <= 1.0 ? 255 : 0;
    }
  }
  return m;
}

class FaceMaskStub : public TypedStage<FaceMaskStub> {
public:
  static constexpr const char* kTypeName = "ut-face-mask-stub";
  using TypedStage::TypedStage;
  int n = 0;
  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    const int ch = (int)tb->shape[1], cw = (int)tb->shape[2];
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::U8;
    out->shape = {1, ch, cw};
    const auto m = stub_mask(tb->sideband, cw, ch, n++);
    out->resize_contiguous(m.size());
    std::memcpy(out->data.data(), m.data(), m.size());
    co_await ctx.write(0, std::move(out));
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const PortSpec op[] = {
      {.name = "out", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec sp = {.type_name = kTypeName, .doc = "",
                                 .display_name = "", .iports = ip,
                                 .oports = op};
    return sp;
  }
};

class FrameSink : public TypedStage<FrameSink> {
public:
  static constexpr const char* kTypeName = "ut-face-frame-sink";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> frames;
  std::vector<std::int64_t> tag;
  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    frames.emplace_back(tb->as_u8(), tb->as_u8() + tb->element_count());
    tag.push_back(bag::integer(tb->sideband, "tag", -1));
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

}  // namespace

// track -> (inverted, standing in for a refine) -> stitch, one source
// feeding both: every frame comes back, each the library's composite of
// the inverted crop; the frames outside the crops untouched; both
// bookings released.
TEST(face_track, the_stitch_stage_puts_the_crops_back)
{
  Session sess;
  auto* mgr = sess.services()->generative_model_manager();
  FlexData tcfg = FlexData::make_object();
  bag::set(tcfg, "canvas_width", FlexData::make_int(128));
  bag::set(tcfg, "canvas_height", FlexData::make_int(96));
  bag::set(tcfg, "smooth_window", FlexData::make_int(9));
  FlexData scfg = FlexData::make_object();
  bag::set(scfg, "feather", FlexData::make_int(4));
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<FaceSource>(&sess, "src",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  src_u->frames = 300;  // past a port's default queue, held by both
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  auto* ft = pl->insert_stage(std::make_unique<FaceTrackStage>(
      &sess, "ft", std::vector<InEdge>{{src, 0}, {src, 1}},
      std::move(tcfg)));
  auto inv_u = std::make_unique<FaceInvert>(
      &sess, "inv", std::vector<InEdge>{{ft, 0}}, FlexData::make_object());
  inv_u->allocate_oports(1);
  auto* inv = pl->insert_stage(std::move(inv_u));
  auto* fs = pl->insert_stage(std::make_unique<FaceStitchStage>(
      &sess, "fs", std::vector<InEdge>{{src, 0}, {inv, 0}, {ft, 1}},
      std::move(scfg)));
  auto* sink = static_cast<FrameSink*>(pl->insert_stage(
      std::make_unique<FrameSink>(&sess, "sink",
                                  std::vector<InEdge>{{fs, 0}},
                                  FlexData::make_object())));
  bool ok = false;
  {
    PipelineRuntime rt(pl.get(), &sess);
    ok = rt.launch();
    if (ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  REQUIRE(ok);
  REQUIRE(sink->frames.size() == 300);
  // The library's composite, by hand.
  face::Observations obs;
  for (int n = 0; n < 300; ++n) {
    obs.push_back(FaceTrackStage::candidates_of(FaceSource::record(n),
                                                0.3));
  }
  face::Params p;
  p.canvas_w = 128;
  p.canvas_h = 96;
  p.smooth_window = 9;
  const face::Plan plan = face::plan(obs, {}, kSW, kSH, p);
  face::StitchParams sp;
  sp.feather = 4;
  const std::size_t plane = (std::size_t)kSW * kSH;
  std::size_t off = 0, changed = 0, outside_changed = 0;
  bool tags = true;
  std::vector<std::uint8_t> crop(3 * 128 * 96);
  std::vector<float> patch(crop.size()), base(3 * plane);
  for (std::size_t k = 0; k < plan.source.size(); ++k) {
    const int i = plan.source[k];
    const auto f = FaceSource::picture((std::size_t)i);
    face::crop(f.data(), kSW, kSH, kSW * kSH, kSW, plan.boxes[k], 128, 96,
               crop.data());
    for (std::size_t j = 0; j < crop.size(); ++j) {
      patch[j] = (255 - crop[j]) / 255.0f;
    }
    for (std::size_t j = 0; j < 3 * plane; ++j) {
      base[j] = f[j] / 255.0f;
    }
    face::composite(plan, (int)k, sp, patch.data(), base.data());
    const face::Box& b = plan.boxes[k];
    for (std::size_t j = 0; j < 3 * plane; ++j) {
      const auto want = (std::uint8_t)std::clamp(
          std::lround(base[j] * 255.0f), 0L, 255L);
      off += want != sink->frames[(std::size_t)i][j];
      const bool moved = sink->frames[(std::size_t)i][j] != f[j];
      changed += moved;
      const int x = (int)(j % kSW), y = (int)((j / kSW) % kSH);
      outside_changed += moved && (x < b.x - 2 || x > b.x + b.w + 2 ||
                                   y < b.y - 2 || y > b.y + b.h + 2);
    }
    tags = tags && sink->tag[(std::size_t)i] == 100 + i;
  }
  const std::size_t after_t = mgr->declared_scratch("face-track:ft");
  const std::size_t after_s = mgr->declared_scratch("face-stitch:fs");
  std::fprintf(stderr, "  300 frames: %zu bytes off the library, %zu "
               "changed (%zu outside the crops), booked after %zu / %zu\n",
               off, changed, outside_changed, after_t, after_s);
  EXPECT_TRUE(off == 0);
  EXPECT_TRUE(changed > 10000);
  EXPECT_TRUE(outside_changed == 0);
  EXPECT_TRUE(tags);
  EXPECT_TRUE(after_t == 0 && after_s == 0);
}

// The same with masks given (a stand-in for segment's SAM 3 masks, read
// off the crops' sideband prompts): every frame the library's composite
// through the prepared, smoothed mask; every fourth mask empty (the face
// rect stands in); nothing outside the crops; bookings released.
TEST(face_track, the_stitch_stage_pastes_through_masks)
{
  Session sess;
  auto* mgr = sess.services()->generative_model_manager();
  FlexData tcfg = FlexData::make_object();
  bag::set(tcfg, "canvas_width", FlexData::make_int(128));
  bag::set(tcfg, "canvas_height", FlexData::make_int(96));
  bag::set(tcfg, "smooth_window", FlexData::make_int(9));
  FlexData scfg = FlexData::make_object();
  bag::set(scfg, "feather", FlexData::make_int(3));
  bag::set(scfg, "mask_dilation", FlexData::make_int(2));
  bag::set(scfg, "mask_smooth", FlexData::make_int(5));
  const int N = 120;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<FaceSource>(&sess, "src",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  src_u->frames = N;
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  auto* ft = pl->insert_stage(std::make_unique<FaceTrackStage>(
      &sess, "ft", std::vector<InEdge>{{src, 0}, {src, 1}},
      std::move(tcfg)));
  auto inv_u = std::make_unique<FaceInvert>(
      &sess, "inv", std::vector<InEdge>{{ft, 0}}, FlexData::make_object());
  inv_u->allocate_oports(1);
  auto* inv = pl->insert_stage(std::move(inv_u));
  auto mk_u = std::make_unique<FaceMaskStub>(
      &sess, "mk", std::vector<InEdge>{{ft, 0}}, FlexData::make_object());
  mk_u->allocate_oports(1);
  auto* mk = pl->insert_stage(std::move(mk_u));
  auto* fs = pl->insert_stage(std::make_unique<FaceStitchStage>(
      &sess, "fs",
      std::vector<InEdge>{{src, 0}, {inv, 0}, {ft, 1}, {mk, 0}},
      std::move(scfg)));
  auto* sink = static_cast<FrameSink*>(pl->insert_stage(
      std::make_unique<FrameSink>(&sess, "sink",
                                  std::vector<InEdge>{{fs, 0}},
                                  FlexData::make_object())));
  bool ok = false;
  // The heap over the run against the two stages' bookings (their most,
  // sampled beside it) and what the test's own stages hold: every frame
  // the sink keeps, the source's beats in flight (each frame to both
  // readers), the stand-ins' crops and masks in flight.
  std::atomic<bool> run_done{false};
  std::atomic<std::size_t> booked_ft{0}, booked_fs{0};
  std::thread watch([&] {
    while (!run_done.load()) {
      booked_ft.store(std::max(booked_ft.load(),
                               mgr->declared_scratch("face-track:ft")));
      booked_fs.store(std::max(booked_fs.load(),
                               mgr->declared_scratch("face-stitch:fs")));
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  const std::size_t grew = test::heap_peak_growth([&] {
    PipelineRuntime rt(pl.get(), &sess);
    ok = rt.launch();
    if (ok) {
      rt.wait_idle();
      rt.stop();
    }
  });
  run_done.store(true);
  watch.join();
  REQUIRE(ok);
  REQUIRE(sink->frames.size() == (std::size_t)N);
  {
    const std::size_t frame = 3 * (std::size_t)kSW * kSH;
    const std::size_t crop = 3 * 128 * 96;
    const std::size_t tests_own = (std::size_t)N * frame * 3 +
                                  (std::size_t)N * (2 * crop + crop / 3);
    // At this run's sizes, as each stage revises to once it knows them.
    const std::size_t at_ft = FaceTrackStage::run_bytes(kSW, kSH, N, 128,
                                                        96);
    const std::size_t at_fs = FaceStitchStage::run_bytes(kSW, kSH, N, 128,
                                                         96, 5);
    std::fprintf(stderr, "  heap grew %.1f MB; booked at these sizes "
                 "face-track %.1f + face-stitch %.1f MB (at launch %.0f + "
                 "%.0f), the test's own stages at most %.1f MB\n",
                 grew / 1048576.0, at_ft / 1048576.0, at_fs / 1048576.0,
                 booked_ft.load() / 1048576.0, booked_fs.load() / 1048576.0,
                 tests_own / 1048576.0);
    EXPECT_TRUE(grew <= at_ft + at_fs + tests_own);
    // The launch plan books the mask window where masks are wired, and
    // only there: a twin stage without iport 3 books less, by the masks'
    // term at the plan's sizes.
    FlexData c2 = FlexData::make_object();
    bag::set(c2, "mask_smooth", FlexData::make_int(5));
    FaceStitchStage bare(&sess, "fs2",
                         std::vector<InEdge>{{src, 0}, {inv, 0}, {ft, 1}},
                         c2);
    FaceStitchStage masked(&sess, "fs3",
                           std::vector<InEdge>{{src, 0}, {inv, 0}, {ft, 1},
                                               {mk, 0}},
                           c2);
    const auto b0 = bare.declare_memory().scratch;
    const auto b1 = masked.declare_memory().scratch;
    std::fprintf(stderr, "  launch plan: %.1f MB, %.1f with masks wired\n",
                 b0 / 1048576.0, b1 / 1048576.0);
    EXPECT_TRUE(b1 > b0);
  }
  face::Observations obs;
  for (int n = 0; n < N; ++n) {
    obs.push_back(FaceTrackStage::candidates_of(FaceSource::record(n),
                                                0.3));
  }
  face::Params p;
  p.canvas_w = 128;
  p.canvas_h = 96;
  p.smooth_window = 9;
  const face::Plan plan = face::plan(obs, {}, kSW, kSH, p);
  face::StitchParams sp;
  sp.feather = 3;
  sp.dilation = 2;
  const int B = (int)plan.source.size();
  const std::size_t cn = 128 * 96;
  // The masks as the stub drew them from the stage's own prompts.
  const FlexData rec = FaceTrackStage::record_of(plan);
  (void)rec;
  std::vector<std::vector<float>> masks((std::size_t)B);
  for (int k = 0; k < B; ++k) {
    FlexData sb = FlexData::make_object();
    const face::Box& r = plan.face_rect[(std::size_t)k];
    FlexData box = FlexData::make_array(), obj = FlexData::make_object();
    FlexData objs = FlexData::make_array();
    for (double v : {std::max(0.0, r.x), std::max(0.0, r.y),
                     std::min(128.0, r.x + r.w), std::min(96.0, r.y + r.h)}) {
      box.as_array().push_back(v);
    }
    bag::set(obj, "box", std::move(box));
    objs.as_array().push_back(std::move(obj));
    bag::set(sb, "objects", std::move(objs));
    const auto m8 = stub_mask(sb, 128, 96, k);
    masks[(std::size_t)k].resize(cn);
    for (std::size_t i = 0; i < cn; ++i) {
      masks[(std::size_t)k][i] = m8[i] / 255.0f;
    }
    face::prepare_mask(plan, k, masks[(std::size_t)k].data());
  }
  const int w = face::mask_smooth_window(B, 5);
  const std::size_t plane = (std::size_t)kSW * kSH;
  std::size_t off = 0, changed = 0, outside = 0, unlike_rect = 0;
  std::vector<std::uint8_t> crop(3 * cn);
  std::vector<float> patch(crop.size()), base(3 * plane), sm(cn),
      rbase(3 * plane);
  for (int k = 0; k < B; ++k) {
    const int i = plan.source[(std::size_t)k];
    const auto f = FaceSource::picture((std::size_t)i);
    face::crop(f.data(), kSW, kSH, kSW * kSH, kSW,
               plan.boxes[(std::size_t)k], 128, 96, crop.data());
    for (std::size_t j = 0; j < crop.size(); ++j) {
      patch[j] = (255 - crop[j]) / 255.0f;
    }
    std::fill(sm.begin(), sm.end(), 0.0f);
    for (int d = -w / 2; d <= w / 2; ++d) {
      const int q = std::clamp(k + d, 0, B - 1);
      for (std::size_t j = 0; j < cn; ++j) {
        sm[j] += masks[(std::size_t)q][j] * (1.0f / (float)w);
      }
    }
    for (std::size_t j = 0; j < 3 * plane; ++j) {
      base[j] = rbase[j] = f[j] / 255.0f;
    }
    face::composite(plan, k, sp, patch.data(), base.data(), sm.data());
    face::composite(plan, k, sp, patch.data(), rbase.data());
    const face::Box& b = plan.boxes[(std::size_t)k];
    for (std::size_t j = 0; j < 3 * plane; ++j) {
      const auto want = (std::uint8_t)std::clamp(
          std::lround(base[j] * 255.0f), 0L, 255L);
      const auto rect = (std::uint8_t)std::clamp(
          std::lround(rbase[j] * 255.0f), 0L, 255L);
      const auto got = sink->frames[(std::size_t)i][j];
      off += want != got;
      unlike_rect += rect != got;
      const bool moved = got != f[j];
      changed += moved;
      const int x = (int)(j % kSW), y = (int)((j / kSW) % kSH);
      outside += moved && (x < b.x - 2 || x > b.x + b.w + 2 ||
                           y < b.y - 2 || y > b.y + b.h + 2);
    }
  }
  const std::size_t after = mgr->declared_scratch("face-stitch:fs");
  std::fprintf(stderr, "  %d frames through masks (window %d): %zu bytes "
               "off the library, %zu changed, %zu outside, %zu unlike "
               "the rect's; booked after %zu\n", N, w, off, changed,
               outside, unlike_rect, after);
  EXPECT_TRUE(off == 0);
  EXPECT_TRUE(changed > 5000);
  EXPECT_TRUE(outside == 0);
  EXPECT_TRUE(unlike_rect > 1000);
  EXPECT_TRUE(after == 0);
}

std::size_t
footprint_bytes_()
{
  task_vm_info_data_t vi{};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) ==
                 KERN_SUCCESS
             ? (std::size_t)vi.phys_footprint
             : 0;
}

// The OS's face detector (face-track's fallback) on real frames: one face
// a frame where RTMW's keypoints put it (VPIPE_FACE_DETECT_GOLDEN: three
// frames of a clip and the keypoint face boxes face-track drew). Its box
// is a detector's, as crop_factor assumes: within a quarter of a face of
// the keypoints' centre, its height 0.6..1.6 of theirs.
TEST(face_track, the_face_detector_finds_the_face)
{
  const char* root = std::getenv("VPIPE_FACE_DETECT_GOLDEN");
  if (root == nullptr) {
    std::printf("SKIP: VPIPE_FACE_DETECT_GOLDEN unset\n");
    return;
  }
  std::ifstream mf(std::string(root) + "/meta.json");
  REQUIRE(mf.good());
  std::stringstream ss;
  ss << mf.rdbuf();
  const FlexData meta = FlexData::from_json(ss.str());
  const int W = (int)bag::integer(meta, "width");
  const int H = (int)bag::integer(meta, "height");
  const FlexData frames = meta.as_object().at("frames");
  int checked = 0;
  for (const char* name : {"f0", "f20", "f38"}) {
    const auto g = read_raw<std::uint8_t>(std::string(root) + "/" + name +
                                          ".gbrp");
    const std::size_t plane = (std::size_t)W * H;
    REQUIRE(g.size() == 3 * plane);
    std::vector<std::uint8_t> rgb(3 * plane);  // G, B, R -> R, G, B
    std::memcpy(rgb.data(), g.data() + 2 * plane, plane);
    std::memcpy(rgb.data() + plane, g.data(), plane);
    std::memcpy(rgb.data() + 2 * plane, g.data() + plane, plane);
    std::vector<face::DetectedFace> dets;
    std::string why;
    // What a detection holds beyond the BGRA copy face-track books: the
    // heap's peak over the call and the process footprint it leaves.
    const std::size_t fp0 = footprint_bytes_();
    bool det_ok = false;
    const std::size_t grew = test::heap_peak_growth(
        [&] { det_ok = face::detect_faces(rgb.data(), W, H, &dets, &why); });
    const std::ptrdiff_t left = (std::ptrdiff_t)footprint_bytes_() -
                                (std::ptrdiff_t)fp0;
    std::fprintf(stderr, "  %s: detection heap peak +%.1f MB (BGRA copy "
                 "%.1f MB booked), footprint left %+.1f MB\n", name,
                 grew / 1048576.0, 4.0 * W * H / 1048576.0,
                 left / 1048576.0);
    REQUIRE(det_ok);
    const auto k = reals(frames.as_object().at(name));
    const double kx = k[0] + k[2] / 2, ky = k[1] + k[3] / 2;
    int near = -1;
    double nd = 1e9;
    for (std::size_t j = 0; j < dets.size(); ++j) {
      const double d = std::hypot(dets[j].x + dets[j].w / 2 - kx,
                                  dets[j].y + dets[j].h / 2 - ky);
      if (d < nd) {
        nd = d;
        near = (int)j;
      }
    }
    REQUIRE(near >= 0);
    const auto& d = dets[(std::size_t)near];
    std::fprintf(stderr, "  %s: %zu face(s); nearest at (%.0f, %.0f) "
                 "%.0fx%.0f conf %.2f against the keypoints' (%.0f, %.0f) "
                 "%.0fx%.0f: %.2f faces off, height x%.2f\n", name,
                 dets.size(), d.x, d.y, d.w, d.h, d.confidence, k[0], k[1],
                 k[2], k[3], nd / k[3], d.h / k[3]);
    EXPECT_TRUE(dets.size() == 1);
    EXPECT_TRUE(nd < 0.25 * k[3]);
    EXPECT_TRUE(d.h > 0.6 * k[3] && d.h < 1.6 * k[3]);
    ++checked;
  }
  // At 4K (frame 0 enlarged): Vision scales a picture down itself, so
  // its own part should not grow with the frame.
  {
    const int W4 = 3840, H4 = 2160;
    const auto g = read_raw<std::uint8_t>(std::string(root) + "/f0.gbrp");
    const std::size_t plane = (std::size_t)W * H, p4 = (std::size_t)W4 * H4;
    std::vector<std::uint8_t> big(3 * p4);
    const int map[3] = {2, 0, 1};
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < H4; ++y) {
        for (int x = 0; x < W4; ++x) {
          big[c * p4 + (std::size_t)y * W4 + x] =
              g[map[c] * plane + (std::size_t)(y * H / H4) * W + x * W / W4];
        }
      }
    }
    std::vector<face::DetectedFace> dets;
    bool ok4 = false;
    const std::size_t grew = test::heap_peak_growth(
        [&] { ok4 = face::detect_faces(big.data(), W4, H4, &dets); });
    std::fprintf(stderr, "  4K: %zu face(s), detection heap peak +%.1f MB\n",
                 dets.size(), grew / 1048576.0);
    EXPECT_TRUE(ok4 && dets.size() == 1);
    EXPECT_TRUE(grew < FaceTrackStage::kDetectorBytes);
  }
  EXPECT_TRUE(checked == 3);
}
