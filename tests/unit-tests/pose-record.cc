// The pose record (stages/vision/pose-record.h), its conversion between
// layouts, the renderer (pose-render.h) against OpenCV, and the
// skeleton-to-video stage.
//
// Env: VPIPE_POSE_RENDER_GOLDEN -> a dir written by
// tools/dump_pose_render_golden.py (OpenCV 4.x / 5.x); without it the
// renderer's golden test skips.

#include "minitest.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/pose/pose-skeleton.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/pose-record.h"
#include "stages/vision/pose-render.h"
#include "stages/vision/skeleton-to-video-stage.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace vpipe;
namespace sk = vpipe::genai::pose;

namespace {

pose::Person
person_(const sk::Skeleton& s, float base)
{
  pose::Person p;
  p.box = {10.0f + base, 20.0f, 110.0f + base, 220.0f};
  p.box_score = 0.875f;
  for (int i = 0; i < s.count; ++i) {
    p.keypoints.push_back({base + (float)i * 1.25f, 30.0f + (float)i,
                           (float)((i * 7) % 10) / 10.0f + 0.05f});
  }
  return p;
}

int
index_(const sk::Skeleton& s, const char* name)
{
  for (int i = 0; i < s.count; ++i) {
    if (std::string(s.keypoints[i].name) == name) { return i; }
  }
  return -1;
}

}  // namespace

// THE RECORD: what to_flex writes from_flex reads back -- every value bit
// for bit, a track id only where there is one, a family's own keys at both
// levels, the sideband -- and a skeleton no table knows travels with its
// names and links and comes back as itself.
TEST(pose_record, a_record_round_trips)
{
  const sk::Skeleton* g = sk::skeleton_named("goliath");
  ASSERT_TRUE(g != nullptr);
  if (g == nullptr) { return; }
  pose::Record r;
  r.frame_width = 640;
  r.frame_height = 480;
  r.skeleton = g;
  r.persons.push_back(person_(*g, 3.5f));
  r.persons.push_back(person_(*g, 7.25f));
  r.persons[1].track_id = 42;
  r.persons[1].extra = FlexData::make_object();
  bag::set_real(r.persons[1].extra, "root_depth", 2.5);
  bag::set_integer(r.persons[1].extra, "score", 99);   // a schema key
  r.extra = FlexData::make_object();
  bag::set_text(r.extra, "camera", "pinhole");
  r.sideband = FlexData::make_object();
  bag::set_integer(r.sideband, "fps_num", 24);
  const FlexData d = pose::to_flex(r);
  EXPECT_TRUE(std::string(bag::text(d, "format", "")) == pose::kRecordFormat);
  EXPECT_TRUE(std::string(bag::text(d, "skeleton", "")) == "goliath");
  EXPECT_TRUE(!d.as_object().contains("keypoint_names"));
  pose::Record b;
  std::string err;
  EXPECT_TRUE(pose::from_flex(d, &b, &err));
  EXPECT_TRUE(b.skeleton == g);
  EXPECT_TRUE(b.frame_width == 640 && b.frame_height == 480);
  EXPECT_TRUE(b.persons.size() == 2);
  if (b.persons.size() != 2) { return; }
  std::size_t off = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    const pose::Person &x = r.persons[i], &y = b.persons[i];
    off += x.box.x1 != y.box.x1 || x.box.y2 != y.box.y2;
    off += x.box_score != y.box_score || x.track_id != y.track_id;
    off += x.keypoints.size() != y.keypoints.size();
    for (std::size_t j = 0; j < x.keypoints.size(); ++j) {
      off += x.keypoints[j].x != y.keypoints[j].x ||
             x.keypoints[j].y != y.keypoints[j].y ||
             x.keypoints[j].score != y.keypoints[j].score;
    }
  }
  std::printf("[pose_record]   %zu values off\n", off);
  EXPECT_TRUE(off == 0);
  const FlexData pd = d.as_object().at("persons");
  const FlexData p0 = pd.as_array().at(0), p1 = pd.as_array().at(1);
  EXPECT_TRUE(!p0.as_object().contains("track_id"));
  EXPECT_TRUE(bag::integer(p1, "track_id", -1) == 42);
  // The family's key carried; its "score" never over the schema's.
  EXPECT_TRUE(bag::real(b.persons[1].extra, "root_depth", 0) == 2.5);
  EXPECT_TRUE(bag::real(p1, "score", 0) != 99.0);
  EXPECT_TRUE(std::string(bag::text(b.extra, "camera", "")) == "pinhole");
  EXPECT_TRUE(bag::integer(b.sideband, "fps_num", 0) == 24);

  // A skeleton of its own: names and links in the record.
  auto own = pose::make_owned_skeleton(
      "my_rig", {"head", "chest", "hips"}, {{0, 1}, {1, 2}});
  pose::Record c;
  c.frame_width = 100;
  c.frame_height = 100;
  c.owned = own;
  c.skeleton = &own->view;
  c.persons.push_back(person_(own->view, 1.0f));
  const FlexData cd = pose::to_flex(c);
  EXPECT_TRUE(cd.as_object().contains("keypoint_names"));
  EXPECT_TRUE(cd.as_object().contains("links"));
  pose::Record cb;
  EXPECT_TRUE(pose::from_flex(cd, &cb, &err));
  EXPECT_TRUE(cb.skeleton != nullptr && cb.skeleton->count == 3);
  if (cb.skeleton != nullptr && cb.skeleton->count == 3) {
    EXPECT_TRUE(std::string(cb.skeleton->keypoints[2].name) == "hips");
    EXPECT_TRUE(cb.skeleton->links == 2 && cb.skeleton->link[1].a == 1 &&
                cb.skeleton->link[1].b == 2);
  }

  // Refusals: another format, a keypoint array of the wrong length.
  FlexData bad = d;
  bad.as_object().insert_or_assign("format", FlexData::make_string("other/1"));
  EXPECT_TRUE(!pose::from_flex(bad, &cb, &err));
  FlexData shortk = cd;
  {
    FlexData ps = shortk.as_object().at("persons");
    FlexData q = ps.as_array().at(0);
    q.as_object().insert_or_assign("keypoints", FlexData::make_array());
    FlexData arr = FlexData::make_array();
    arr.as_array().push_back(q);
    shortk.as_object().insert_or_assign("persons", arr);
  }
  EXPECT_TRUE(!pose::from_flex(shortk, &cb, &err));
  std::printf("[pose_record]   refusal: %s\n", err.c_str());
}

// CONVERSION by keypoint name: Goliath's to COCO-WholeBody (every one of
// the 133 there: the hands' roots are the wrists), to DWPose's 134 (all
// but the face's contour, which Goliath does not have, and the neck made
// from the shoulders), and COCO's 17 to OpenPose's 18.
TEST(pose_record, layouts_convert_by_name)
{
  const sk::Skeleton* g = sk::skeleton_named("goliath");
  const sk::Skeleton* cw = sk::skeleton_named("coco_wholebody");
  const sk::Skeleton* co = sk::skeleton_named("coco");
  const sk::Skeleton* op = sk::skeleton_named("openpose");
  const sk::Skeleton* ow = sk::skeleton_named("openpose_wholebody");
  ASSERT_TRUE(g && cw && co && op && ow);
  if (!(g && cw && co && op && ow)) { return; }
  const int g_cw = pose::convert_coverage(*g, *cw);
  const int g_ow = pose::convert_coverage(*g, *ow);
  const int co_op = pose::convert_coverage(*co, *op);
  std::printf("[pose_record]   goliath -> coco_wholebody %d / %d, -> "
              "openpose_wholebody %d / %d, coco -> openpose %d / %d\n",
              g_cw, cw->count, g_ow, ow->count, co_op, op->count);
  EXPECT_TRUE(co_op == 18);     // 17 by name + the neck
  EXPECT_TRUE(g_ow >= 18 + 42);
  pose::Record r;
  r.frame_width = 200;
  r.frame_height = 300;
  r.skeleton = g;
  r.persons.push_back(person_(*g, 5.0f));
  const pose::Person& src = r.persons[0];
  const pose::Record c = pose::convert(r, *ow);
  EXPECT_TRUE(c.skeleton == ow && c.persons.size() == 1);
  if (c.persons.size() != 1) { return; }
  const auto& k = c.persons[0].keypoints;
  EXPECT_TRUE((int)k.size() == ow->count);
  // Every target keypoint of the same name is the source's.
  int same = 0, named = 0;
  for (int i = 0; i < ow->count; ++i) {
    const int j = index_(*g, ow->keypoints[i].name);
    // The neck is the shoulders' (below), whatever Goliath's says.
    if (j < 0 || std::string(ow->keypoints[i].name) == "neck") { continue; }
    ++named;
    same += k[(std::size_t)i].x == src.keypoints[(std::size_t)j].x &&
            k[(std::size_t)i].score == src.keypoints[(std::size_t)j].score;
  }
  EXPECT_TRUE(named > 0 && same == named);
  // The hand's root is the wrist.
  const int lw = index_(*g, "left_wrist");
  const int lr = index_(*ow, "left_hand_root");
  EXPECT_TRUE(lw >= 0 && lr >= 0);
  if (lw >= 0 && lr >= 0) {
    EXPECT_TRUE(k[(std::size_t)lr].x == src.keypoints[(std::size_t)lw].x);
  }
  // The neck: the shoulders' mean, seen when both are over 0.3.
  const int ls = index_(*g, "left_shoulder"), rs = index_(*g, "right_shoulder");
  const int nk = index_(*ow, "neck");
  if (ls >= 0 && rs >= 0 && nk >= 0) {
    const auto &a = src.keypoints[(std::size_t)ls],
               &b = src.keypoints[(std::size_t)rs];
    EXPECT_TRUE(k[(std::size_t)nk].x == (a.x + b.x) / 2.0f);
    const float want = (a.score > 0.3f && b.score > 0.3f) ? 1.0f : 0.0f;
    EXPECT_TRUE(k[(std::size_t)nk].score == want);
  }
  // A face point Goliath does not have: there, unseen.
  const int f0 = index_(*ow, "face-0");
  EXPECT_TRUE(f0 >= 0 && k[(std::size_t)f0].score == 0.0f);
  // Box, track id and score carried.
  EXPECT_TRUE(c.persons[0].box.x2 == src.box.x2 &&
              c.persons[0].box_score == src.box_score);
}

// THE RENDERER against OpenCV: every primitive (lines of widths 1-7 with
// ends inside and outside the picture, filled and outlined circles,
// ellipse2Poly and fillConvexPoly) and DWPose's whole drawing of persons
// in its 134-keypoint layout, BYTE FOR BYTE.
TEST(pose_render, opencv_draws_the_same)
{
  const char* dir = std::getenv("VPIPE_POSE_RENDER_GOLDEN");
  if (dir == nullptr || *dir == 0) {
    std::printf("[pose_render]   VPIPE_POSE_RENDER_GOLDEN unset: skipped\n");
    return;
  }
  std::ifstream js(std::string(dir) + "/cases.json");
  ASSERT_TRUE(js.good());
  if (!js.good()) { return; }
  const FlexData all = FlexData::from_json(js);
  const FlexData cases = all.as_object().at("cases");
  const sk::Skeleton* ow = sk::skeleton_named("openpose_wholebody");
  int ran = 0, bad = 0, poly_bad = 0;
  std::size_t worst = 0;
  std::string worst_name;
  for (std::size_t n = 0; n < cases.as_array().size(); ++n) {
    const FlexData cs = cases.as_array().at(n);
    const std::string name = std::string(bag::text(cs, "name", ""));
    const std::string kind = std::string(bag::text(cs, "kind", ""));
    const int w = (int)bag::integer(cs, "width", 0);
    const int h = (int)bag::integer(cs, "height", 0);
    const std::size_t hw = (std::size_t)w * h;
    std::vector<std::uint8_t> gold(3 * hw);
    {
      std::ifstream f(std::string(dir) + "/" + name + ".rgb",
                      std::ios::binary);
      f.read((char*)gold.data(), (std::streamsize)gold.size());
      if (!f) { ++bad; continue; }
    }
    std::vector<std::uint8_t> px(3 * hw, 0);
    pose::draw::Image img{px.data(), w, h};
    if (kind == "primitive") {
      const FlexData ops = cs.as_object().at("ops");
      for (std::size_t i = 0; i < ops.as_array().size(); ++i) {
        const FlexData op = ops.as_array().at(i);
        const std::string k = std::string(bag::text(op, "kind", ""));
        const FlexData col = op.as_object().at("color");
        std::uint8_t c[3];
        for (int j = 0; j < 3; ++j) {
          c[j] = (std::uint8_t)col.as_array().at(j).as_int();
        }
        auto pt = [&](const char* key) {
          const FlexData a = op.as_object().at(key);
          return pose::draw::Point{a.as_array().at(0).as_int(),
                                   a.as_array().at(1).as_int()};
        };
        if (k == "line") {
          pose::draw::line(img, pt("a"), pt("b"), c,
                           (int)bag::integer(op, "thickness", 1));
        } else if (k == "disc") {
          pose::draw::disc(img, pt("c"), (int)bag::integer(op, "radius", 0),
                           c);
        } else if (k == "circle") {
          pose::draw::circle(img, pt("c"),
                             (int)bag::integer(op, "radius", 0), c);
        } else {
          const FlexData ax = op.as_object().at("axes");
          const auto poly = pose::draw::ellipse2poly(
              pt("c"), (int)ax.as_array().at(0).as_int(),
              (int)ax.as_array().at(1).as_int(),
              (int)bag::integer(op, "angle", 0), 0, 360, 1);
          const FlexData gp = op.as_object().at("poly");
          bool same = gp.as_array().size() == 2 * poly.size();
          for (std::size_t q = 0; same && q < poly.size(); ++q) {
            same = gp.as_array().at(2 * q).as_int() == poly[q].x &&
                   gp.as_array().at(2 * q + 1).as_int() == poly[q].y;
          }
          if (!same && poly_bad < 3) {
            std::printf("poly %s: ours %zu pts (%lld,%lld) (%lld,%lld), "
                        "gold %zu (%lld,%lld) (%lld,%lld)\n", name.c_str(),
                        poly.size(), (long long)poly[0].x,
                        (long long)poly[0].y, (long long)poly[1].x,
                        (long long)poly[1].y, gp.as_array().size() / 2,
                        (long long)gp.as_array().at(0).as_int(),
                        (long long)gp.as_array().at(1).as_int(),
                        (long long)gp.as_array().at(2).as_int(),
                        (long long)gp.as_array().at(3).as_int());
          }
          poly_bad += !same;
          pose::draw::fill_convex_poly(img, poly, c);
        }
      }
    } else {
      pose::Record r;
      r.frame_width = w;
      r.frame_height = h;
      r.skeleton = ow;
      const FlexData ps = cs.as_object().at("persons");
      for (std::size_t i = 0; i < ps.as_array().size(); ++i) {
        const FlexData kp = ps.as_array().at(i);
        pose::Person p;
        for (std::size_t j = 0; j < kp.as_array().size(); ++j) {
          const FlexData v = kp.as_array().at(j);
          p.keypoints.push_back({(float)v.as_array().at(0).as_real(),
                                 (float)v.as_array().at(1).as_real(),
                                 (float)v.as_array().at(2).as_real()});
        }
        r.persons.push_back(std::move(p));
      }
      pose::RenderOptions o;
      pose::render(r, o, img);
    }
    std::size_t off = 0;
    for (std::size_t i = 0; i < hw; ++i) {
      for (int k = 0; k < 3; ++k) {
        off += px[(std::size_t)k * hw + i] != gold[3 * i + (std::size_t)k];
      }
    }
    ++ran;
    if (off != 0) {
      ++bad;
      if (off > worst) {
        worst = off;
        worst_name = name;
      }
    }
  }
  std::printf("[pose_render]   %d cases (OpenCV %s): %d differ (worst %s, "
              "%zu bytes), %d polygons differ\n", ran,
              std::string(bag::text(all, "opencv", "?")).c_str(), bad,
              worst_name.c_str(), worst, poly_bad);
  EXPECT_TRUE(ran == (int)cases.as_array().size());
  EXPECT_TRUE(bad == 0);
  EXPECT_TRUE(poly_bad == 0);
}

namespace {

// A pose record a beat (and a picture, port 1, when `picture`).
class RecordSource : public TypedStage<RecordSource> {
public:
  static constexpr const char* kTypeName = "ut-pose-record-src";
  using TypedStage::TypedStage;
  std::vector<FlexData> records;
  std::vector<std::uint8_t> picture;
  int h = 0, w = 0;
  std::size_t next = 0;
  void reset_run_state() override { next = 0; }
  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= records.size()) {
      ctx.signal_done();
      co_return;
    }
    co_await ctx.write(0, make_payload<FlexDataPayload>(records[next]));
    if (ctx.has_consumers(1)) {
      auto b = std::make_unique<TensorBeatPayload>();
      b->dtype = TensorBeat::DType::U8;
      b->shape = {3, h, w};
      b->resize_contiguous(picture.size());
      std::memcpy(b->as_u8(), picture.data(), picture.size());
      co_await ctx.write(1, std::move(b));
    }
    ++next;
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "poses", .doc = "", .type = &typeid(FlexDataPayload)},
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class FrameSink : public TypedStage<FrameSink> {
public:
  static constexpr const char* kTypeName = "ut-pose-frame-sink";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> frames;
  std::vector<std::vector<std::int64_t>> shapes;
  std::vector<std::int64_t> fps;
  void reset_run_state() override
  {
    frames.clear();
    shapes.clear();
    fps.clear();
  }
  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    if (tb == nullptr) { co_return; }
    shapes.emplace_back(tb->shape.begin(), tb->shape.end());
    std::size_t n = 1;
    for (auto d : tb->shape) { n *= (std::size_t)d; }
    frames.emplace_back(tb->as_u8(), tb->as_u8() + n);
    fps.push_back(bag::integer(tb->sideband, "fps_num", -1));
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

struct FrameRun {
  bool ok = false;
  std::vector<std::vector<std::uint8_t>> frames;
  std::vector<std::vector<std::int64_t>> shapes;
  std::vector<std::int64_t> fps;
};

FrameRun
run_skeleton_stage_(const std::vector<FlexData>& records, FlexData cfg,
                    const std::vector<std::uint8_t>* picture = nullptr,
                    int h = 0, int w = 0)
{
  FrameRun r;
  Session sess;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<RecordSource>(
      &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
  src_u->records = records;
  if (picture != nullptr) {
    src_u->picture = *picture;
    src_u->h = h;
    src_u->w = w;
  }
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  std::vector<InEdge> ins{{src, 0}};
  if (picture != nullptr) { ins.push_back({src, 1}); }
  auto* st = pl->insert_stage(std::make_unique<SkeletonToVideoStage>(
      &sess, "s2v", ins, std::move(cfg)));
  auto* sink = static_cast<FrameSink*>(pl->insert_stage(
      std::make_unique<FrameSink>(&sess, "sink",
                                  std::vector<InEdge>{{st, 0}},
                                  FlexData::make_object())));
  {
    PipelineRuntime rt(pl.get(), &sess);
    r.ok = rt.launch();
    if (r.ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  r.frames = sink->frames;
  r.shapes = sink->shapes;
  r.fps = sink->fps;
  return r;
}

FlexData
cfg_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

}  // namespace

// THE STAGE: one frame a record, the record's sideband on it, each frame
// the renderer's own drawing of the record BIT FOR BIT -- at the record's
// size on the background colour, at a size asked (the poses scaled), and
// on a wired picture -- and a beat that is no record skipped.
TEST(skeleton_to_video, a_frame_a_record_as_the_renderer_draws)
{
  const sk::Skeleton* g = sk::skeleton_named("goliath");
  ASSERT_TRUE(g != nullptr);
  if (g == nullptr) { return; }
  std::vector<FlexData> recs;
  std::vector<pose::Record> want;
  for (int n = 0; n < 3; ++n) {
    pose::Record r;
    r.frame_width = 160;
    r.frame_height = 120;
    r.skeleton = g;
    pose::Person p = person_(*g, 0.0f);
    for (std::size_t i = 0; i < p.keypoints.size(); ++i) {
      p.keypoints[i].x = 20.0f + (float)((i * 37 + n * 11) % 120);
      p.keypoints[i].y = 10.0f + (float)((i * 53 + n * 7) % 100);
      p.keypoints[i].score = 0.9f;
    }
    r.persons.push_back(p);
    r.sideband = FlexData::make_object();
    bag::set_integer(r.sideband, "fps_num", 30 + n);
    recs.push_back(pose::to_flex(r));
    want.push_back(r);
  }
  FlexData junk = FlexData::make_object();
  bag::set_text(junk, "hello", "world");
  std::vector<FlexData> with_junk = recs;
  with_junk.insert(with_junk.begin() + 1, junk);

  auto drawn = [&](const pose::Record& r, int w, int h, std::uint8_t bg,
                   pose::Style style) {
    std::vector<std::uint8_t> px((std::size_t)3 * w * h, bg);
    pose::draw::Image img{px.data(), w, h};
    pose::RenderOptions o;
    o.style = style;
    pose::render(r, o, img);
    return px;
  };

  // The record's size, OpenPose style, black.
  FrameRun a = run_skeleton_stage_(with_junk, FlexData::make_object());
  EXPECT_TRUE(a.ok && a.frames.size() == 3);
  int same = 0, lit = 0;
  for (std::size_t n = 0; n < a.frames.size() && n < 3; ++n) {
    EXPECT_TRUE(a.shapes[n] == (std::vector<std::int64_t>{3, 120, 160}));
    EXPECT_TRUE(a.fps[n] == 30 + (std::int64_t)n);
    const auto px = drawn(want[n], 160, 120, 0, pose::Style::kOpenPose);
    same += a.frames[n] == px;
    for (auto v : px) { lit += v != 0; }
  }
  std::printf("[skeleton_to_video]   record size: %d / 3 the renderer's, "
              "%d bytes lit\n", same, lit);
  EXPECT_TRUE(same == 3 && lit > 1000);

  // A size asked and a background: the poses scaled.
  FrameRun b = run_skeleton_stage_(
      recs, cfg_({{"width", FlexData::make_int(320)},
                  {"height", FlexData::make_int(240)},
                  {"background", FlexData::make_string("#202020")},
                  {"style", FlexData::make_string("skeleton")}}));
  EXPECT_TRUE(b.ok && b.frames.size() == 3);
  same = 0;
  for (std::size_t n = 0; n < b.frames.size() && n < 3; ++n) {
    EXPECT_TRUE(b.shapes[n] == (std::vector<std::int64_t>{3, 240, 320}));
    same += b.frames[n] == drawn(want[n], 320, 240, 0x20,
                                 pose::Style::kSkeleton);
  }
  EXPECT_TRUE(same == 3);

  // On a picture.
  std::vector<std::uint8_t> pic((std::size_t)3 * 90 * 70);
  for (std::size_t i = 0; i < pic.size(); ++i) {
    pic[i] = (std::uint8_t)(i * 13);
  }
  FrameRun c = run_skeleton_stage_(recs, FlexData::make_object(), &pic, 70,
                                   90);
  EXPECT_TRUE(c.ok && c.frames.size() == 3);
  same = 0;
  for (std::size_t n = 0; n < c.frames.size() && n < 3; ++n) {
    std::vector<std::uint8_t> px = pic;
    pose::draw::Image img{px.data(), 90, 70};
    pose::render(want[n], pose::RenderOptions{}, img);
    same += c.frames[n] == px && px != pic;
  }
  EXPECT_TRUE(same == 3);
}

TEST(skeleton_to_video, the_stage_checks_its_config)
{
  Session sess;
  auto make = [&](FlexData cfg) {
    SkeletonToVideoStage st(&sess, "s", std::vector<InEdge>{},
                            std::move(cfg));
    return st.config_error().empty();
  };
  EXPECT_TRUE(make(FlexData::make_object()));
  EXPECT_TRUE(!make(cfg_({{"style", FlexData::make_string("dots")}})));
  EXPECT_TRUE(!make(cfg_({{"background", FlexData::make_string("red")}})));
  EXPECT_TRUE(!make(cfg_({{"width", FlexData::make_int(64)}})));
  EXPECT_TRUE(!make(cfg_({{"line_scale", FlexData::make_real(0.0)}})));
  EXPECT_TRUE(make(cfg_({{"background", FlexData::make_string("#a0B0c0")},
                         {"style", FlexData::make_string("skeleton")}})));
}
