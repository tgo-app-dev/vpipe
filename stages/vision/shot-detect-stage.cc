// shot-detect: a clip's SHOTS -- where each begins, how the camera moves
// in it -- from every frame, small (shot-detect-stage.h).
//
// Neither needs a model: a frame's signature (scene-cut.h), its steps
// (shot-detect.h) and the optical flow between two frames
// (camera-motion.h) are plain arithmetic on the CPU, a few milliseconds a
// frame at ~256 pixels.

#include "stages/vision/shot-detect-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory.h"
#include "stages/vision/scene-cut.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

using namespace shots;

namespace {

const PortSpec kIports[] = {
  {.name = "frames",
   .doc = "planar u8 RGB [3, H, W], every frame, sideband pts_us",
   .type = &typeid(TensorBeatPayload)},
  {.name = "people",
   .doc = "optional, one record a frame in step with the frames "
          "(yolo-detection's, byte-track's, person-reid's or a "
          "vpipe.pose/1 record): their boxes left out of the camera; "
          "person-reid's person_id says who is in each shot",
   .type = &typeid(FlexDataPayload), .tags = "detections"},
};
const PortSpec kOports[] = {
  {.name = "shots",
   .doc = "a FlexData beat a shot {kind: shot, index, start, end, "
          "first_frame, frames, transition, transition_frames, strength, "
          "camera}, and {kind: progress, end} now and then",
   .type = &typeid(FlexDataPayload)},
};

const ConfigKey kAttrs[] = {
  {.key = shot_keys::kCutThreshold, .type = ConfigType::Real,
   .doc = "a cut's step between two frames at least (0..1)",
   .def_real = 0.08},
  {.key = shot_keys::kMinShotFrames, .type = ConfigType::Uint,
   .doc = "frames between two boundaries at least", .def_uint = 5},
  {.key = shot_keys::kFlowWidth, .type = ConfigType::Uint,
   .doc = "the optical flow's frame width (pixels)", .def_uint = 160},
  {.key = shot_keys::kAreaX0, .type = ConfigType::Real,
   .doc = "the picture's left edge, a share of the frame (bars left out)",
   .def_real = 0.0},
  {.key = shot_keys::kAreaY0, .type = ConfigType::Real,
   .doc = "the picture's top edge", .def_real = 0.0},
  {.key = shot_keys::kAreaX1, .type = ConfigType::Real,
   .doc = "the picture's right edge", .def_real = 1.0},
  {.key = shot_keys::kAreaY1, .type = ConfigType::Real,
   .doc = "the picture's bottom edge", .def_real = 1.0},
};

const StageSpec kSpec = {
  .type_name = ShotDetectStage::kTypeName,
  .doc = "Shots: where a clip cuts, dissolves or fades from one shot to "
         "the next, and how the camera moves in each (pan, tilt, zoom, "
         "roll, handheld) by optical flow -- no model.",
  .display_name = "Shot Detection",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

using Seen = ShotDetectStage::Seen;

// The launch's booking: a 1080p clip, a shot of two minutes at 24 fps,
// eight boxes a frame -- revised from the first frame on.
constexpr int kPlanW = 1920, kPlanH = 1080;
constexpr std::int64_t kPlanHeld = 2880, kPlanPeople = 8;
// The detector's look-ahead, frames (shot-detect.h: 72 at most).
constexpr std::int64_t kLookAhead = 128;

std::uint64_t
heap_pages_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

// A number however it was written (an int's as_real is its default).
double
num(const FlexData& v, double def = 0)
{
  if (v.is_real()) {
    return v.as_real(def);
  }
  if (v.is_int()) {
    return static_cast<double>(v.as_int(0));
  }
  if (v.is_uint()) {
    return static_cast<double>(v.as_uint(0));
  }
  return def;
}

std::vector<Seen>
people_of(const FlexData& rec)
{
  std::vector<Seen> out;
  if (!rec.is_object()) {
    return out;
  }
  const auto o = rec.as_object();
  const double w = o.contains("frame_width") ? num(o.at("frame_width")) : 0;
  const double h =
      o.contains("frame_height") ? num(o.at("frame_height")) : 0;
  const char* key = o.contains("persons") ? "persons" : "detections";
  if (w <= 0 || h <= 0 || !o.contains(key) || !o.at(key).is_array()) {
    return out;
  }
  const FlexData list = o.at(key);  // held: the view below is into it
  const auto arr = list.as_array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const FlexData e = arr.at(i);
    if (!e.is_object()) {
      continue;
    }
    const auto d = e.as_object();
    if (!d.contains("x1") || !d.contains("y2")) {
      continue;
    }
    // COCO's class 0, or named so.
    const bool person =
        d.contains("class_name")
            ? d.at("class_name").as_string("") == "person"
            : !d.contains("class_id") || num(d.at("class_id"), -1) == 0;
    Seen s;
    s.box = {num(d.at("x1")) / w, num(d.at("y1")) / h,
             num(d.at("x2")) / w, num(d.at("y2")) / h};
    const char* sk = d.contains("box_score") ? "box_score" : "score";
    s.score = d.contains(sk) ? num(d.at(sk), 1.0) : 1.0;
    if (person && d.contains("person_id")) {
      s.id = static_cast<std::int64_t>(num(d.at("person_id"), -1));
    }
    if (s.score >= 0.3 && s.box.x2 > s.box.x1 && s.box.y2 > s.box.y1) {
      out.push_back(s);
    }
  }
  return out;
}

// A beat's time in the clip, else its place at 24 a second.
double
time_of(const TensorBeatPayload& tb, std::int64_t n)
{
  if (tb.sideband.is_object() &&
      tb.sideband.as_object().contains(sideband::kPtsUs)) {
    return static_cast<double>(tb.sideband.as_object()
                                   .at(sideband::kPtsUs)
                                   .as_uint(0)) * 1e-6;
  }
  return static_cast<double>(n) / 24.0;
}

}  // namespace

ShotDetectStage::ShotDetectStage(const SessionContextIntf* s, std::string id,
                                 std::vector<InEdge> iports,
                                 FlexData config)
  : TypedStage<ShotDetectStage>(s, std::move(id), std::move(iports),
                                std::move(config))
{
  allocate_oports(1);
  _params.hard = std::clamp(attr_real(shot_keys::kCutThreshold), 0.01, 1.0);
  _params.min_shot = static_cast<int>(
      std::clamp<std::uint64_t>(attr_uint(shot_keys::kMinShotFrames), 1, 240));
  _flow = static_cast<int>(
      std::clamp<std::uint64_t>(attr_uint(shot_keys::kFlowWidth), 48, 640));
  _area = {std::clamp(attr_real(shot_keys::kAreaX0), 0.0, 1.0),
           std::clamp(attr_real(shot_keys::kAreaY0), 0.0, 1.0),
           std::clamp(attr_real(shot_keys::kAreaX1), 0.0, 1.0),
           std::clamp(attr_real(shot_keys::kAreaY1), 0.0, 1.0)};
  if (_area.x2 - _area.x1 < 0.2 || _area.y2 - _area.y1 < 0.2) {
    _area = {0, 0, 1, 1};
  }
}

const StageSpec&
ShotDetectStage::spec() const noexcept
{
  return kSpec;
}

std::string
ShotDetectStage::scratch_label_() const
{
  return fmt("shot-detect:{}", this->id())();
}

std::uint64_t
ShotDetectStage::run_bytes(int w, int h, std::int64_t held,
                           std::int64_t people) const
{
  const std::uint64_t px = 3ull * (std::uint64_t)w * (std::uint64_t)h;
  // A grey frame is at most _flow across, the frame's aspect kept.
  const std::uint64_t gw = (std::uint64_t)std::min(w, _flow);
  const std::uint64_t gh = w > 0 ? (std::uint64_t)h * gw / w + 1 : 0;
  const std::uint64_t gray = gw * gh * sizeof(float);
  // The frame before, the frame held, this frame, and half a second's.
  const std::uint64_t grays = (kHeldBack + 3) * gray;
  // A frame of the open shot: its time, motion, boxes -- and close_()'s
  // copy of its motion.
  const std::uint64_t frame = sizeof(double) +
                              2 * sizeof(FrameMotion) +
                              sizeof(std::vector<Seen>) +
                              (std::uint64_t)people * sizeof(Seen);
  const std::uint64_t look = (std::uint64_t)kLookAhead *
                             (sizeof(FrameSignature) + 64);
  // A strided beat packed, then cut to its area.
  return heap_pages_(px) + heap_pages_(px) + heap_pages_(grays) +
         heap_pages_(look) +
         heap_pages_((std::uint64_t)std::max<std::int64_t>(held, 1) *
                     frame);
}

std::vector<ResourceClaim>
ShotDetectStage::declare_resources() const
{
  return model_memory::scratch_claims(
      scratch_label_(), run_bytes(kPlanW, kPlanH, kPlanHeld, kPlanPeople),
      std::string_view());
}

StageMemory
ShotDetectStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _scratch_stated > 0
                  ? _scratch_stated
                  : run_bytes(kPlanW, kPlanH, kPlanHeld, kPlanPeople);
  return m;
}

void
ShotDetectStage::revise_scratch_(int w, int h, std::int64_t people)
{
  const auto held = static_cast<std::int64_t>(_times.size());
  if (w == _stated_w && h == _stated_h && held <= _stated_held &&
      people <= _stated_people) {
    return;
  }
  // Ahead of the history, doubling, so a long shot revises rarely.
  _stated_w = w;
  _stated_h = h;
  _stated_held = std::max({held, 2 * _stated_held, kPlanHeld});
  _stated_people = std::max({people, _stated_people, kPlanPeople});
  const std::uint64_t bytes = run_bytes(w, h, _stated_held,
                                        _stated_people);
  if (bytes == _scratch_stated) {
    return;
  }
  _scratch_stated = bytes;
  if (session() != nullptr && session()->services() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(scratch_label_(), bytes);
    }
  }
  revise_memory(declare_memory());
}

void
ShotDetectStage::release_()
{
  if (_scratch_stated > 0 && session() != nullptr &&
      session()->services() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(scratch_label_(), 0);
    }
  }
  _scratch_stated = 0;
  _stated_w = _stated_h = 0;
  _stated_held = _stated_people = 0;
  revise_memory(StageMemory{});
}

void
ShotDetectStage::reset_run_state()
{
  _scratch_stated = 0;
  _stated_w = _stated_h = 0;
  _stated_held = _stated_people = 0;
  _peak_held = 0;
  _peak_booked = 0;
  _det = ShotDetector(_params);
  _times.clear();
  _motions.clear();
  _seen.clear();
  _base = 0;
  _frames = 0;
  _steps.clear();
  _nsteps = 0;
  _fps = 24;
  _prev = {};
  _back.clear();
  _anchor = {};
  _anchor_at = 0;
  _held_at = 0;
  _start = 0;
  _transition = "start";
  _transition_frames = 0;
  _strength = 0;
  _skip_to = 0;
  _index = 0;
}

Job
ShotDetectStage::process(RuntimeContext& ctx)
{
  auto beat = ctx.stop_requested() ? nullptr : co_await ctx.read(0);
  if (!beat) {
    if (!ctx.stop_requested()) {
      for (const auto& b : _det.finish()) {
        co_await boundary_(ctx, b);
      }
      if (_frames > 0) {
        co_await close_(ctx, _frames, end_time_());
      }
    }
    // The clip is done: what it held goes, and its booking with it.
    _times = {};
    _motions = {};
    _seen = {};
    _back.clear();
    _prev = {};
    _anchor = {};
    _crop = {};
    _packed = {};
    release_();
    ctx.signal_done();
    co_return;
  }
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(
      beat.get());
  if (!tb || tb->dtype != TensorBeat::DType::U8 ||
      tb->shape.size() != 3 || tb->shape[0] != 3) {
    if (!_warned) {
      _warned = true;
      session()->warn(fmt(
          "{}('{}'): a beat that is not planar u8 RGB [3, H, W] -- "
          "passed over", kTypeName, this->id()));
    }
    co_return;
  }
  int h = static_cast<int>(tb->shape[1]);
  int w = static_cast<int>(tb->shape[2]);
  const int frame_h = h, frame_w = w;
  const std::uint8_t* rgb = tb->as_u8();
  // A strided beat (padded rows, a slice) read where it lies, packed.
  if (!tb->is_contiguous()) {
    const std::size_t d = tb->strides.size();
    const std::int64_t sc = tb->strides[d - 3];
    const std::int64_t sy = tb->strides[d - 2];
    const std::int64_t sx = tb->strides[d - 1];
    _packed.resize(static_cast<std::size_t>(3) * h * w);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        const std::uint8_t* row = rgb + c * sc + std::int64_t{y} * sy;
        std::uint8_t* o =
            _packed.data() + (static_cast<std::size_t>(c) * h + y) * w;
        for (int x = 0; x < w; ++x) {
          o[x] = row[std::int64_t{x} * sx];
        }
      }
    }
    rgb = _packed.data();
  }
  // The picture alone, its bars cut off.
  const int x0 = static_cast<int>(std::lround(_area.x1 * w));
  const int y0 = static_cast<int>(std::lround(_area.y1 * h));
  const int cw = static_cast<int>(std::lround(_area.x2 * w)) - x0;
  const int ch = static_cast<int>(std::lround(_area.y2 * h)) - y0;
  if (cw >= 16 && ch >= 16 && (cw < w || ch < h)) {
    _crop.resize(static_cast<std::size_t>(3 * cw * ch));
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < ch; ++y) {
        std::copy_n(rgb + (static_cast<std::size_t>(c) * h + y0 + y) * w +
                        x0,
                    cw,
                    _crop.data() +
                        (static_cast<std::size_t>(c) * ch + y) * cw);
      }
    }
    rgb = _crop.data();
    w = cw;
    h = ch;
  }
  const std::int64_t n = _frames++;
  const double t = time_of(*tb, n);
  if (n > 0) {
    // The step from the frame before, counted for fps_()'s median.
    ++_steps[t - _times.back()];
    ++_nsteps;
    _fps = median_fps_();
  }
  _times.push_back(t);
  // Its people, from the record beside it (one a frame, in order).
  std::vector<Seen> seen;
  if (ctx.iport_connected(1)) {
    auto rec = co_await ctx.read(1);
    if (const auto* fd = dynamic_cast<const FlexDataPayload*>(
            rec.get())) {
      seen = people_of(fd->data);
      if (std::getenv("VPIPE_SHOT_TRACE")) {
        session()->log_normal(fmt(
            "{}: f{} people {}: {}", kTypeName, n, seen.size(),
            fd->data.to_json().substr(0, 300)));
      }
    } else if (std::getenv("VPIPE_SHOT_TRACE")) {
      session()->log_normal(fmt("{}: f{} no person record",
                                       kTypeName, n));
    }
  }
  Gray g = gray_of(rgb, h, w, _flow);
  // The camera from what no person covers, here or in the frame before
  // (the grid's points are the frame before's).
  std::vector<Box> masked;
  for (const auto* v : {&seen, _seen.empty() ? nullptr : &_seen.back()}) {
    if (v) {
      // (In the picture's own shares: the flow's frame is it.)
      const double aw = _area.x2 - _area.x1, ah = _area.y2 - _area.y1;
      for (const auto& s : *v) {
        masked.push_back({(s.box.x1 - _area.x1) / aw,
                          (s.box.y1 - _area.y1) / ah,
                          (s.box.x2 - _area.x1) / aw,
                          (s.box.y2 - _area.y1) / ah});
      }
    }
  }
  FrameMotion m =
      _prev.w > 0 ? estimate_motion(_prev, g, masked) : FrameMotion{};
  // A camera HELD: this frame against the last one found held -- for
  // up to six seconds, people crossing close may hide all that stands
  // still meanwhile -- else against the frame half a second back, the
  // people of both left out. Found where it was, the camera did not
  // move between them: those frames' fits -- the sea, the sky, people
  // walking past, a fraction of a pixel each -- are no camera move
  // (camera_held), and are zeroed, back to the earlier frame.
  const std::int64_t here = n;
  if (_anchor.w > 0 &&
      here - _anchor_at > static_cast<std::int64_t>(6 * fps_() + 0.5)) {
    _anchor = {};
  }
  {
    // Against the frame held (bridging people crossing close), then --
    // over seconds a ship's roll shifts even a deck a little -- the
    // frame half a second back, which becomes the frame held.
    const auto test = [&](const Gray& ref, const std::vector<Box>& at) {
      std::vector<Box> both = masked;
      both.insert(both.end(), at.begin(), at.end());
      return estimate_motion(ref, g, both);
    };
    bool held = false;
    FrameMotion over;
    if (_anchor.w > 0) {
      over = test(_anchor, _anchor_boxes);
      held = camera_held(over, true);
    }
    if (!held && _back.size() >= kHeldBack) {
      over = test(_back.front().first, _back.front().second);
      held = camera_held(over);
      if (held) {
        const std::int64_t from =
            here - static_cast<std::int64_t>(_back.size());
        if (_anchor.w <= 0 || from > _held_at) {
          _held_at = std::max(_held_at, from);
        }
        _anchor = _back.front().first;
        _anchor_boxes = _back.front().second;
      }
    }
    if (held) {
      _anchor_at = here;
      // (Frames before _base are a closed shot's: nothing reads them.)
      for (std::int64_t k = std::max<std::int64_t>(_held_at + 1, _base);
           k < here; ++k) {
        auto& f = _motions[at_(k)];
        f.tx = f.ty = f.roll = 0;
        f.scale = 1;
      }
      _held_at = here;
      m.tx = m.ty = m.roll = 0;
      m.scale = 1;
    }
    if (std::getenv("VPIPE_SHOT_TRACE") && _back.size() >= kHeldBack) {
      session()->log_normal(fmt(
          "{}: f{} held={} still={} across {:.2f}", kTypeName, n, held,
          over.still_points, over.still_spread));
    }
  }
  if (_back.size() >= kHeldBack) {
    _back.pop_front();
  }
  _back.emplace_back(g, masked);
  _motions.push_back(m);
  const FrameCue cue = frame_cue(m, g);
  _prev = std::move(g);
  const auto npeople = static_cast<std::int64_t>(seen.size());
  _seen.push_back(std::move(seen));
  revise_scratch_(frame_w, frame_h, npeople);
  _peak_held = std::max(_peak_held, _times.size());
  _peak_booked = std::max(_peak_booked, _scratch_stated);
  const FrameSignature sig = signature(rgb, h, w);
  if (std::getenv("VPIPE_SHOT_TRACE")) {
    session()->log_normal(fmt(
        "{}: f{} t={:.3f} moving={} tx={:.2f} ty={:.2f} s={:.4f} "
        "trk={:.2f} res={:.2f} bright={:.3f}", kTypeName, n,
        _times.back(), camera_moving(m), m.tx, m.ty, m.scale, m.tracked,
        m.residual, brightness(sig)));
  }
  for (const auto& b : _det.next(sig, cue)) {
    co_await boundary_(ctx, b);
  }
  // How far it has read, a couple of seconds at a time.
  if (n > 0 && n % 48 == 0) {
    FlexData out = FlexData::make_object();
    auto o = out.as_object();
    o.insert(shot_keys::kKind, FlexData::make_string(shot_keys::kKindProgress));
    o.insert(shot_keys::kEnd, FlexData::make_real(_times.back()));
    co_await ctx.write(0, make_payload<FlexDataPayload>(
                              std::move(out)));
  }
}

// The median of every step so far -- the step at sorted index
// _nsteps / 2 (the upper one of two middles) -- from their counts: a
// clip's steps take a handful of values, so this walks a handful.
double
ShotDetectStage::median_fps_() const
{
  const std::int64_t want = _nsteps / 2;
  std::int64_t seen = 0;
  double step = 0;
  for (const auto& [d, c] : _steps) {
    seen += c;
    if (seen > want) {
      step = d;
      break;
    }
  }
  return step > 1e-4 ? 1.0 / step : 24;
}

double
ShotDetectStage::fps_() const
{
  return _fps;
}

std::size_t
ShotDetectStage::at_(std::int64_t frame) const
{
  return static_cast<std::size_t>(frame - _base);
}

double
ShotDetectStage::t_(std::int64_t frame) const
{
  return _times[at_(frame)];
}

double
ShotDetectStage::end_time_() const
{
  return _times.back() + 1.0 / fps_();
}

Job
ShotDetectStage::boundary_(RuntimeContext& ctx, const ShotBoundary& b)
{
  if (b.frame <= _start || b.frame >= _frames) {
    co_return;
  }
  // The shot before ends where the transition began; the transition's
  // own frames are neither shot's camera.
  co_await close_(ctx, b.frame,
                  t_(b.frame),
                  b.from);
  _transition = kind_name(b.kind);
  _transition_frames = static_cast<int>(b.to - b.from);
  _strength = b.strength;
  _skip_to = b.to;
}

Job
ShotDetectStage::close_(RuntimeContext& ctx, std::int64_t end,
                        double until, std::int64_t own_end)
{
  if (end <= _start) {
    co_return;
  }
  if (own_end < 0) {
    own_end = end;
  }
  std::vector<FrameMotion> own;
  // A frame's motion is the step INTO it: the shot's first is the cut.
  const std::int64_t first_own = std::max(_start + 1, _skip_to);
  for (std::int64_t i = first_own; i < std::min(own_end, end); ++i) {
    own.push_back(_motions[at_(i)]);
  }
  const ShotMotion sm = shot_motion(own, fps_());
  // Its phases, where there are two or more: each with its times.
  FlexData phases = FlexData::make_array();
  const auto ph = camera_phases(own, fps_());
  if (ph.size() >= 2) {
    for (const auto& p : ph) {
      const std::int64_t a = first_own + p.first;
      const std::int64_t b = first_own + p.last + 1;
      FlexData e = FlexData::make_object();
      auto eo = e.as_object();
      eo.insert(shot_keys::kStart, FlexData::make_real(
                                p.first == 0 ? t_(_start) : t_(a)));
      eo.insert(shot_keys::kEnd, FlexData::make_real(
                              b < _frames ? t_(b) : until));
      FlexData words = FlexData::make_array();
      for (const auto& w : p.motion.words) {
        words.as_array().push_back(FlexData::make_string(w));
      }
      eo.insert("words", std::move(words));
      phases.as_array().push_back(std::move(e));
    }
  }
  // Who is in it: each identity's frames, and its largest box.
  struct Who {
    std::int64_t frames = 0;
    double       area = 0;
    Box          box;
    double       at = 0;
    double       cover = 0;  // its box's share of the picture, summed
    std::vector<std::pair<std::int64_t, Box>> seen;  // frame, box
  };
  std::map<std::int64_t, Who> who;
  // A box's share of the PICTURE (its bars none of it).
  const double aw = _area.x2 - _area.x1, ah = _area.y2 - _area.y1;
  const auto in_picture = [&](const Box& b) {
    const double w = std::min(b.x2, _area.x2) - std::max(b.x1, _area.x1);
    const double h = std::min(b.y2, _area.y2) - std::max(b.y1, _area.y1);
    return w > 0 && h > 0 ? w * h / (aw * ah) : 0.0;
  };
  // Its own frames: a transition's are another shot's people too.
  const std::int64_t own_to = std::min(own_end, end);
  const std::int64_t own_from = std::min(std::max(_start, _skip_to),
                                         own_to);
  for (std::int64_t i = own_from; i < own_to; ++i) {
    for (const auto& s : _seen[at_(i)]) {
      if (s.id < 0) {
        continue;
      }
      Who& x = who[s.id];
      ++x.frames;
      x.cover += in_picture(s.box);
      x.seen.emplace_back(i, s.box);
      const double a = (s.box.x2 - s.box.x1) * (s.box.y2 - s.box.y1) *
                       s.score;
      if (a > x.area) {
        x.area = a;
        x.box = s.box;
        x.at = t_(i);
      }
    }
  }
  std::vector<std::pair<std::int64_t, Who>> ranked(who.begin(), who.end());
  std::ranges::stable_sort(ranked, [](const auto& a, const auto& b) {
    return a.second.frames > b.second.frames;
  });
  FlexData people = FlexData::make_array();
  const auto len = static_cast<double>(std::max<std::int64_t>(
      1, own_to - own_from));
  for (const auto& [id, x] : ranked) {
    // A glimpse is no one in the shot.
    if (x.frames < 3 || x.frames < 0.15 * len) {
      continue;
    }
    FlexData e = FlexData::make_object();
    auto eo = e.as_object();
    eo.insert("id", FlexData::make_int(id));
    eo.insert(shot_keys::kFrames, FlexData::make_uint(
                               static_cast<std::uint64_t>(x.frames)));
    eo.insert("share", FlexData::make_real(x.frames / len));
    eo.insert("at", FlexData::make_real(x.at));
    FlexData box = FlexData::make_array();
    for (double v : {x.box.x1, x.box.y1, x.box.x2, x.box.y2}) {
      box.as_array().push_back(
          FlexData::make_real(std::clamp(v, 0.0, 1.0)));
    }
    eo.insert("box", std::move(box));
    // How much of the picture they fill, on average over the shot: a
    // lead fills it, an extra in a crowd a corner.
    eo.insert("cover", FlexData::make_real(x.cover / len));
    // VIEWS to choose their picture from (the core looks for a face in
    // each): the shot in six spans, in each the frame of their largest
    // box -- one cut by the picture's edge only where none is whole.
    FlexData views = FlexData::make_array();
    constexpr int kViews = 6;
    const auto nseen = static_cast<std::int64_t>(x.seen.size());
    for (int v = 0; v < kViews && v < nseen; ++v) {
      const auto lo = nseen * v / kViews, hi = nseen * (v + 1) / kViews;
      double best = -1;
      std::pair<std::int64_t, Box> pick{-1, {}};
      for (auto k = lo; k < hi; ++k) {
        const auto& [f, bx] = x.seen[static_cast<std::size_t>(k)];
        const bool whole = bx.x1 > _area.x1 + 0.01 &&
                           bx.x2 < _area.x2 - 0.01 &&
                           bx.y1 > _area.y1 + 0.01;
        const double sc = in_picture(bx) * (whole ? 1.0 : 0.5);
        if (sc > best) {
          best = sc;
          pick = {f, bx};
        }
      }
      if (pick.first < 0) {
        continue;
      }
      FlexData vw = FlexData::make_object();
      auto vo = vw.as_object();
      vo.insert("at", FlexData::make_real(
                          t_(pick.first)));
      FlexData vb = FlexData::make_array();
      for (double c : {pick.second.x1, pick.second.y1, pick.second.x2,
                       pick.second.y2}) {
        vb.as_array().push_back(
            FlexData::make_real(std::clamp(c, 0.0, 1.0)));
      }
      vo.insert("box", std::move(vb));
      views.as_array().push_back(std::move(vw));
    }
    eo.insert("views", std::move(views));
    people.as_array().push_back(std::move(e));
  }
  FlexData cam = FlexData::make_object();
  {
    auto c = cam.as_object();
    FlexData words = FlexData::make_array();
    for (const auto& w : sm.words) {
      words.as_array().push_back(FlexData::make_string(w));
    }
    c.insert("words", std::move(words));
    c.insert("pan", FlexData::make_real(sm.pan));
    c.insert("tilt", FlexData::make_real(sm.tilt));
    c.insert("zoom", FlexData::make_real(sm.zoom));
    c.insert("roll", FlexData::make_real(sm.roll));
    c.insert("shake", FlexData::make_real(sm.shake));
    c.insert("local", FlexData::make_real(sm.local));
    c.insert("parallax", FlexData::make_real(sm.parallax));
    c.insert("measured", FlexData::make_real(sm.measured));
  }
  FlexData out = FlexData::make_object();
  {
    auto o = out.as_object();
    o.insert(shot_keys::kKind, FlexData::make_string(shot_keys::kKindShot));
    o.insert(shot_keys::kIndex, FlexData::make_uint(_index));
    o.insert(shot_keys::kStart,
             FlexData::make_real(t_(_start)));
    o.insert(shot_keys::kEnd, FlexData::make_real(until));
    o.insert(shot_keys::kFirstFrame,
             FlexData::make_uint(static_cast<std::uint64_t>(_start)));
    o.insert(shot_keys::kFrames,
             FlexData::make_uint(static_cast<std::uint64_t>(end - _start)));
    o.insert(shot_keys::kTransition, FlexData::make_string(_transition));
    o.insert(shot_keys::kTransitionFrames,
             FlexData::make_uint(static_cast<std::uint64_t>(
                 std::max(0, _transition_frames))));
    o.insert(shot_keys::kStrength, FlexData::make_real(_strength));
    o.insert(shot_keys::kCamera, std::move(cam));
    o.insert(shot_keys::kPhases, std::move(phases));
    o.insert(shot_keys::kPeople, std::move(people));
  }
  session()->log_normal(fmt(
      "{}('{}'): shot {} {:.2f}-{:.2f} s ({}) {}", kTypeName, this->id(),
      _index, t_(_start), until, _transition,
      sm.words.empty() ? std::string("-") : sm.words.front()));
  if (std::getenv("VPIPE_SHOT_TRACE")) {
    session()->log_normal(fmt("{}: beat {}", kTypeName,
                                     out.to_json().substr(0, 600)));
  }
  ++_index;
  _start = end;
  // What lies before the next shot is never read again: let it go, so a
  // stream holds one shot's frames, not the clip's (the last frame kept,
  // the next frame's people's mask).
  const std::int64_t drop = std::min(_start, _frames - 1) - _base;
  if (drop > 0) {
    const auto d = static_cast<std::ptrdiff_t>(drop);
    _times.erase(_times.begin(), _times.begin() + d);
    _motions.erase(_motions.begin(), _motions.begin() + d);
    _seen.erase(_seen.begin(), _seen.begin() + d);
    _base += drop;
  }
  co_await ctx.write(0, make_payload<FlexDataPayload>(
                            std::move(out)));
}

VPIPE_REGISTER_STAGE(ShotDetectStage)
VPIPE_REGISTER_SPEC(ShotDetectStage, kSpec)

}  // namespace vpipe
