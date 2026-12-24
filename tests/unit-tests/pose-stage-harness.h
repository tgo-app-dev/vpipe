// The pose-estimate stage in a pipeline for the pose families' tests
// (sapiens-pose.cc, rtmw-pose.cc): a picture source, a sink, the run, and
// a record compared with a family's runner value for value.
#ifndef VPIPE_TESTS_POSE_STAGE_HARNESS_H
#define VPIPE_TESTS_POSE_STAGE_HARNESS_H

#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/pose-estimate-stage.h"
#include "stages/vision/pose-record.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::pose_test {


// A picture a beat (planar u8, rows `row_pitch` apart when set), and its
// boxes record when wired.
class PoseSource : public TypedStage<PoseSource> {
public:
  static constexpr const char* kTypeName = "ut-pose-src";
  using TypedStage::TypedStage;
  std::vector<std::uint8_t> px;
  int h = 0, w = 0, beats = 1, row_pitch = 0;
  FlexData boxes;
  // Each beat's sideband `prompt` where set (beat i the i-th, the last
  // after).
  std::vector<std::string> prompts;
  int next = 0;

  void reset_run_state() override { next = 0; }

  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= beats) {
      ctx.signal_done();
      co_return;
    }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, h, w};
    if (row_pitch > 0) {
      b->resize_contiguous((std::size_t)3 * h * row_pitch);
      std::memset(b->as_u8(), 0xA5, (std::size_t)3 * h * row_pitch);
      for (int r = 0; r < 3 * h; ++r) {
        std::memcpy(b->as_u8() + (std::size_t)r * row_pitch,
                    px.data() + (std::size_t)r * w, (std::size_t)w);
      }
      b->strides = {(std::int64_t)h * row_pitch, row_pitch, 1};
    } else {
      b->resize_contiguous(px.size());
      std::memcpy(b->as_u8(), px.data(), px.size());
    }
    FlexData sb = FlexData::make_object();
    bag::set_integer(sb, "tag", (std::int64_t)(100 + next));
    if (!prompts.empty()) {
      const std::string& pr =
          prompts[std::min<std::size_t>((std::size_t)next,
                                        prompts.size() - 1)];
      if (!pr.empty()) { bag::set_text(sb, "prompt", pr); }
    }
    b->sideband = std::move(sb);
    co_await ctx.write(0, std::move(b));
    if (ctx.has_consumers(1)) {
      co_await ctx.write(1, make_payload<FlexDataPayload>(boxes));
    }
    ++next;
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)},
      {.name = "boxes", .doc = "", .type = &typeid(FlexDataPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class PoseSink : public TypedStage<PoseSink> {
public:
  static constexpr const char* kTypeName = "ut-pose-sink";
  using TypedStage::TypedStage;
  std::vector<FlexData> records;
  std::vector<std::vector<std::int64_t>> shapes;
  std::vector<std::int64_t> tags;
  std::string label;
  std::size_t booked = 0;

  void reset_run_state() override
  {
    records.clear();
    shapes.clear();
    tags.clear();
  }

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* fd = dynamic_cast<const FlexDataPayload*>(in.get())) {
      records.push_back(fd->data);
    } else if (const auto* tb =
                   dynamic_cast<const TensorBeatPayload*>(in.get())) {
      shapes.emplace_back(tb->shape.begin(), tb->shape.end());
      tags.push_back(bag::integer(tb->sideband, "tag", -1));
    }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = mgr->declared_scratch(label);
    }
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

struct PoseRun {
  bool ok = false;
  std::vector<FlexData> records;
  std::vector<std::vector<std::int64_t>> overlay_shapes;
  std::vector<std::int64_t> overlay_tags;
  std::size_t booked = 0, after = 0;
  std::uint64_t run_bytes = 0;
  int loads = 0;
};

inline FlexData
cfg_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

// The stage over `beats` copies of a picture; `boxes` (an object) wired
// when given; a CfgStage model-config source (a family's) with
// `model_cfg`'s keys when it is an object (triggered: one a picture).
template <class CfgStage>
PoseRun
run_pose_stage_(const std::vector<std::uint8_t>& px, int h, int w,
                FlexData cfg, FlexData boxes, FlexData model_cfg,
                bool triggered = false, int row_pitch = 0, int beats = 2)
{
  PoseRun r;
  Session sess;
  if (sess.metal_compute() == nullptr) { return r; }
  auto* mgr = sess.services()->generative_model_manager();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<PoseSource>(&sess, "src",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  src_u->px = px;
  src_u->h = h;
  src_u->w = w;
  src_u->beats = beats;
  src_u->row_pitch = row_pitch;
  src_u->boxes = boxes;
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  std::vector<InEdge> ins{{src, 0}};
  ins.push_back(boxes.is_object() ? InEdge{src, 1} : InEdge{nullptr, 0});
  if (model_cfg.is_object()) {
    std::vector<InEdge> trig;
    if (triggered) { trig.push_back({src, 0}); }
    auto* mcs = pl->insert_stage(
        std::make_unique<CfgStage>(&sess, "mc-cfg", std::move(trig),
                                   std::move(model_cfg)));
    ins.push_back({mcs, 0});
  }
  auto* st = static_cast<PoseEstimateStage*>(pl->insert_stage(
      std::make_unique<PoseEstimateStage>(&sess, "pe", ins,
                                          std::move(cfg))));
  PoseSink* sinks[2];
  for (unsigned o = 0; o < 2; ++o) {
    sinks[o] = static_cast<PoseSink*>(pl->insert_stage(
        std::make_unique<PoseSink>(&sess, fmt("sink{}", o)(),
                                   std::vector<InEdge>{{st, o}},
                                   FlexData::make_object())));
    sinks[o]->label = "pose-estimate:pe";
  }
  {
    PipelineRuntime rt(pl.get(), &sess);
    r.ok = rt.launch();
    if (r.ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  r.records = sinks[0]->records;
  r.overlay_shapes = sinks[1]->shapes;
  r.overlay_tags = sinks[1]->tags;
  r.booked = sinks[0]->booked;
  r.after = mgr->declared_scratch("pose-estimate:pe");
  r.loads = st->loads();
  r.run_bytes = st->run_bytes(h, w);
  return r;
}

// A record's persons against the library's, every value bit for bit.
inline std::size_t
poses_off_(const FlexData& rec, const std::vector<pose::Person>& want)
{
  std::size_t off = 0;
  const FlexData pd = rec.as_object().at("persons");
  const auto ps = pd.as_array();
  if (ps.size() != want.size()) { return 1000000; }
  for (std::size_t i = 0; i < want.size(); ++i) {
    const FlexData e = ps.at(i);
    const auto o = e.as_object();
    const pose::Person& p = want[i];
    off += (float)o.at("x1").as_real() != p.box.x1;
    off += (float)o.at("y1").as_real() != p.box.y1;
    off += (float)o.at("x2").as_real() != p.box.x2;
    off += (float)o.at("y2").as_real() != p.box.y2;
    off += (p.track_id >= 0) != o.contains("track_id");
    if (p.track_id >= 0 && o.contains("track_id")) {
      off += o.at("track_id").as_int() != p.track_id;
    }
    const FlexData kd = o.at("keypoints");
    const auto k = kd.as_array();
    if (k.size() != 3 * p.keypoints.size()) { return 1000000; }
    for (std::size_t j = 0; j < p.keypoints.size(); ++j) {
      off += (float)k.at(3 * j).as_real() != p.keypoints[j].x;
      off += (float)k.at(3 * j + 1).as_real() != p.keypoints[j].y;
      off += (float)k.at(3 * j + 2).as_real() != p.keypoints[j].score;
    }
  }
  return off;
}


}  // namespace vpipe::pose_test

#endif
