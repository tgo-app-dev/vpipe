#include "stages/vision/face-track-stage.h"
#include "stages/vision/apple-face-detect.h"

#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/pose/pose-skeleton.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory.h"
#include "stages/vision/pose-record.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace vpipe {

namespace {

// COCO-WholeBody: the body's head points, and the 68 face points from 23
// (0-16 the jaw, 8 the chin; 17-26 the brows).
constexpr int kNose = 0, kEyeL = 1, kEyeR = 2, kEarL = 3, kEarR = 4;
constexpr int kFace0 = 23, kFaceN = 68, kChin = kFace0 + 8;
constexpr int kBrow0 = kFace0 + 17, kBrowN = 10;
constexpr int kFaceMin = 20;      // face points scored, at least
constexpr double kForehead = 0.35;  // brows-to-chin, added above

// The launch's booking: 10 s of 1080p at 24 fps onto a 768 canvas.
constexpr int kPlanW = 1920, kPlanH = 1080, kPlanCanvas = 768;
constexpr std::int64_t kPlanFrames = 241;

constexpr SpecExtra kCanvas[] = {
  {spec_key::kChoices, "manual,auto,auto_capped_768"},
};
constexpr SpecExtra kMethod[] = {
  {spec_key::kChoices, "gaussian,moving_average"},
};
constexpr SpecExtra kSizeMode[] = {
  {spec_key::kChoices, "per_frame,max_of_clip"},
};
constexpr SpecExtra kDetectorModes[] = {
  {spec_key::kChoices, "auto,always,off"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "person_id", .type = ConfigType::Int, .required = false,
   .doc = "the identity to follow (person-reid's person_id, else a "
          "tracker's track_id); -1 (default): the one whose face is "
          "largest over the clip, or -- with no identities in the records "
          "-- the largest face at each shot's start, followed by "
          "continuity",
   .def_int = -1},
  {.key = "crop_factor", .type = ConfigType::Real, .required = false,
   .doc = "the crop's height in face heights (context around the face "
          "for the refine). Default 2.5",
   .def_real = 2.5},
  {.key = "canvas", .type = ConfigType::String, .required = false,
   .doc = "the crops' size: 'manual' (default: canvas_width x "
          "canvas_height), 'auto' (the largest crop's height rounded up "
          "to 32, 512..1344: no frame downscaled) or 'auto_capped_768'",
   .def_str = "manual", .extra = kCanvas},
  {.key = "canvas_width", .type = ConfigType::Int, .required = false,
   .doc = "manual canvas width (multiple of 32). Default 768",
   .def_int = 768},
  {.key = "canvas_height", .type = ConfigType::Int, .required = false,
   .doc = "manual canvas height (multiple of 32). Default 768",
   .def_int = 768},
  {.key = "smooth_window", .type = ConfigType::Int, .required = false,
   .doc = "frames the crop's centre is smoothed over, within a shot. "
          "Default 21",
   .def_int = 21},
  {.key = "size_smooth_window", .type = ConfigType::Int, .required = false,
   .doc = "frames the crop's size is smoothed over. Default 51",
   .def_int = 51},
  {.key = "smooth_method", .type = ConfigType::String, .required = false,
   .doc = "'gaussian' (default: sigma window / 6) or 'moving_average'",
   .def_str = "gaussian", .extra = kMethod},
  {.key = "size_mode", .type = ConfigType::String, .required = false,
   .doc = "'per_frame' (default) or 'max_of_clip': one crop size for the "
          "clip, its largest",
   .def_str = "per_frame", .extra = kSizeMode},
  {.key = "drop_absent", .type = ConfigType::Bool, .required = false,
   .doc = "shots the followed identity is never in are left out of the "
          "crops (but for frames enough to land on H3's 17k + 5). Default "
          "false",
   .def_bool = false},
  {.key = "strength_small_face", .type = ConfigType::Real,
   .required = false,
   .doc = "the `strength` output where the face is smallest: how hard a "
          "refine reworks it, 0..1 (a share of the refine's own "
          "strength). Default 1",
   .def_real = 1.0},
  {.key = "strength_large_face", .type = ConfigType::Real,
   .required = false,
   .doc = "...where it is largest: its detail is real, so gently. "
          "Default 0.35",
   .def_real = 0.35},
  {.key = "face_px_small", .type = ConfigType::Real, .required = false,
   .doc = "a face this tall (source pixels) or less takes "
          "strength_small_face. Default 30",
   .def_real = 30.0},
  {.key = "face_px_large", .type = ConfigType::Real, .required = false,
   .doc = "a face this tall or more takes strength_large_face. Default "
          "120",
   .def_real = 120.0},
  {.key = "strength_relative", .type = ConfigType::Bool,
   .required = false,
   .doc = "scale between the clip's own smallest and largest face in "
          "place of face_px_small / face_px_large. Default false",
   .def_bool = false},
  {.key = "strength_gamma", .type = ConfigType::Real, .required = false,
   .doc = "the ramp's curve: over 1 keeps the strength high until the "
          "face is large. Default 1",
   .def_real = 1.0},
  {.key = "strength_smooth", .type = ConfigType::Int, .required = false,
   .doc = "frames the strength is smoothed over, within a shot (a jump "
          "shows as a texture pop). Default 9",
   .def_int = 9},
  {.key = "face_detector", .type = ConfigType::String, .required = false,
   .doc = "the operating system's face detector (Apple Vision; no model "
          "to fetch) as a fallback: 'auto' (default: on frames where the "
          "pose record locates no face -- a turned or covered head, no "
          "COCO-WholeBody face keypoints -- and on every frame when no "
          "poses are wired), 'always' (its boxes in place of the "
          "keypoints' on every frame) or 'off'. A detected face joins the "
          "pose person whose head lies in it, else stands as a face of "
          "its own (followed by the continuity rule)",
   .def_str = "auto", .extra = kDetectorModes},
  {.key = "face_detector_min_confidence", .type = ConfigType::Real,
   .required = false,
   .doc = "a detected face counts at this confidence or more. Default 0.5",
   .def_real = 0.5},
  {.key = "min_keypoint_score", .type = ConfigType::Real,
   .required = false,
   .doc = "a keypoint counts at this score or more. Default 0.3",
   .def_real = 0.3},
};

const PortSpec kIports[] = {
  {.name = "frames", .doc = "planar u8 RGB [3, H, W], every frame",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames"},
  {.name = "poses",
   .doc = "a vpipe.pose/1 record a frame, in step with the frames "
          "(pose-estimate's; person_id from person-reid upstream)",
   .type = &typeid(FlexDataPayload)},
  {.name = "shots",
   .doc = "optional: shot-detect's beats -- the cuts the trajectory is "
          "smoothed between",
   .type = &typeid(FlexDataPayload)},
};
const PortSpec kOports[] = {
  {.name = "crops",
   .doc = "u8 [3, canvas_height, canvas_width] a kept frame, the source "
          "frame's sideband with `frame` (its index) and `objects` (the "
          "face's box and centre as a SAM 3 prompt for segment, which "
          "makes face-stitch's `masks`)",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames"},
  {.name = "transform",
   .doc = "one vpipe.face-crop/1 record: each crop's box in its frame, "
          "the face within the canvas, fade weights, shots -- what "
          "face-stitch puts the refined crops back with",
   .type = &typeid(FlexDataPayload)},  {.name = "strength",
   .doc = "f32 [kept frames]: how hard a refine should work each crop, "
          "by its face's size (ComfyUI-H3-FaceRefine's per-frame "
          "denoise) -- generate-video's `frame_strength`",
   .type = &typeid(TensorBeatPayload)},
};
const StageSpec kSpec = {
  .type_name = FaceTrackStage::kTypeName,
  .doc = "Follows one face through a clip from its pose records and crops "
         "it, a frame at a time, onto a canvas for a refine -- smoothed "
         "within each shot, sized from the clip -- with the transform "
         "face-stitch puts the refined crops back by.",
  .display_name = "Face Track + Crop",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

std::uint64_t
heap_pages_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

FlexData
reals_(std::initializer_list<double> v)
{
  FlexData a = FlexData::make_array();
  for (double x : v) {
    a.as_array().push_back(FlexData::make_real(x));
  }
  return a;
}

std::vector<double>
numbers_(const FlexData& a)
{
  std::vector<double> out;
  if (!a.is_array()) {
    return out;
  }
  const auto arr = a.as_array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const FlexData v = arr.at(i);
    out.push_back(v.is_real()  ? v.as_real(0)
                  : v.is_uint() ? (double)v.as_uint(0)
                               : (double)v.as_int(0));
  }
  return out;
}

}  // namespace

FaceTrackStage::FaceTrackStage(const SessionContextIntf* s, std::string id,
                               std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<FaceTrackStage>(s, std::move(id), std::move(ip),
                               std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _p.target = attr_int("person_id");
  _p.crop_factor = attr_real("crop_factor");
  const std::string canvas = attr_str("canvas");
  _p.canvas = canvas == "auto"            ? face::Canvas::kAuto
              : canvas == "auto_capped_768" ? face::Canvas::kAutoCapped768
                                            : face::Canvas::kManual;
  _p.canvas_w = (int)attr_int("canvas_width");
  _p.canvas_h = (int)attr_int("canvas_height");
  _p.smooth_window = (int)attr_int("smooth_window");
  _p.size_smooth_window = (int)attr_int("size_smooth_window");
  _p.method = attr_str("smooth_method") == "moving_average"
                  ? face::Smooth::kMovingAverage
                  : face::Smooth::kGaussian;
  _p.size_of_clip = attr_str("size_mode") == "max_of_clip";
  _p.drop_absent = attr_bool("drop_absent");
  _min_score = attr_real("min_keypoint_score");
  {
    const std::string d = attr_str("face_detector");
    _detector = d == "off" ? 0 : d == "always" ? 2 : 1;
    if (!d.empty() && d != "off" && d != "always" && d != "auto") {
      fail_config(fmt("FaceTrackStage('{}'): face_detector must be auto, "
                      "always or off", this->id()));
    }
    _detector_min = attr_real("face_detector_min_confidence");
  }
  _sp.small_face = attr_real("strength_small_face");
  _sp.large_face = attr_real("strength_large_face");
  _sp.face_px_small = attr_real("face_px_small");
  _sp.face_px_large = attr_real("face_px_large");
  _sp.relative = attr_bool("strength_relative");
  _sp.gamma = attr_real("strength_gamma");
  _sp.smooth = (int)attr_int("strength_smooth");
  if (_sp.small_face < 0 || _sp.small_face > 1 || _sp.large_face < 0 ||
      _sp.large_face > 1 || _sp.gamma <= 0 || _sp.smooth < 1 ||
      _sp.face_px_small <= 0 || _sp.face_px_large <= 0) {
    fail_config(fmt("FaceTrackStage('{}'): the strength keys are out of "
                    "range (strengths 0..1, gamma > 0, smooth >= 1, face "
                    "sizes > 0)", this->id()));
  }
  if (canvas != "manual" && canvas != "auto" &&
      canvas != "auto_capped_768") {
    fail_config(fmt("FaceTrackStage('{}'): canvas '{}' is not manual, "
                    "auto or auto_capped_768", this->id(), canvas));
  }
  if (_p.crop_factor < 1.0 || _p.crop_factor > 16.0) {
    fail_config(fmt("FaceTrackStage('{}'): crop_factor {} is outside "
                    "1..16", this->id(), _p.crop_factor));
  }
  if (_p.canvas == face::Canvas::kManual &&
      (_p.canvas_w < 64 || _p.canvas_h < 64 || _p.canvas_w % 32 != 0 ||
       _p.canvas_h % 32 != 0 || _p.canvas_w > 4096 ||
       _p.canvas_h > 4096)) {
    fail_config(fmt("FaceTrackStage('{}'): a manual canvas of {}x{} is "
                    "not a multiple of 32 within 64..4096", this->id(),
                    _p.canvas_w, _p.canvas_h));
  }
}

const StageSpec&
FaceTrackStage::spec() const noexcept
{
  return kSpec;
}

std::string
FaceTrackStage::scratch_label_() const
{
  return fmt("face-track:{}", this->id())();
}

std::uint64_t
FaceTrackStage::run_bytes(int w, int h, std::int64_t frames, int cw,
                          int ch, bool detector)
{
  const std::uint64_t n = (std::uint64_t)std::max<std::int64_t>(frames, 1);
  const std::uint64_t frame = 3ull * (std::uint64_t)w * (std::uint64_t)h;
  // Every frame held (each its own allocation), one crop at a time, the
  // observations and the plan (a few hundred bytes a frame).
  // The face detector: its BGRA copy of a frame (an IOSurface) and what
  // Vision holds itself.
  return n * heap_pages_(frame) +
         heap_pages_(3ull * (std::uint64_t)cw * (std::uint64_t)ch) +
         heap_pages_(n * 512) +
         (detector ? heap_pages_(4ull * (std::uint64_t)w * (std::uint64_t)h) +
                         kDetectorBytes
                   : 0);
}

std::vector<ResourceClaim>
FaceTrackStage::declare_resources() const
{
  const int c = _p.canvas == face::Canvas::kManual
                    ? std::max(_p.canvas_w, _p.canvas_h)
                    : 1344;
  return model_memory::scratch_claims(
      scratch_label_(),
      run_bytes(kPlanW, kPlanH, kPlanFrames, std::max(c, kPlanCanvas),
                std::max(c, kPlanCanvas), _detector != 0),
      std::string_view());
}

StageMemory
FaceTrackStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _scratch_stated > 0
                  ? _scratch_stated
                  : run_bytes(kPlanW, kPlanH, kPlanFrames, kPlanCanvas,
                              kPlanCanvas, _detector != 0);
  return m;
}

void
FaceTrackStage::revise_scratch_(std::uint64_t bytes)
{
  if (bytes == _scratch_stated) {
    return;
  }
  _scratch_stated = bytes;
  if (session() != nullptr && session()->services() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(scratch_label_(), bytes);
    }
  }
  revise_memory(bytes > 0 ? declare_memory() : StageMemory{});
}

void
FaceTrackStage::reset_run_state()
{
  _w = _h = 0;
  _frames.clear();
  _sidebands.clear();
  _obs.clear();
  _det_run = _det_faces = _det_joined = 0;
  _scratch_stated = 0;
  _stated_frames = 0;
  _warned_shape = false;
  _warned_pose = false;
}

std::vector<face::Candidate>
FaceTrackStage::candidates_of(const FlexData& record, double min_score)
{
  std::vector<face::Candidate> out;
  pose::Record rec;
  std::string why;
  if (!pose::from_flex(record, &rec, &why) || rec.skeleton == nullptr) {
    return out;
  }
  static const genai::pose::Skeleton* const kWb =
      pose::layout_named("coco_wholebody");
  if (kWb == nullptr) {
    return out;
  }
  if (std::string(rec.skeleton->name) != kWb->name) {
    rec = pose::convert(rec, *kWb);
  }
  for (const auto& p : rec.persons) {
    if ((int)p.keypoints.size() < kFace0 + kFaceN) {
      continue;
    }
    face::Candidate c;
    c.id = bag::integer(p.extra, "person_id", -1);
    if (c.id < 0) {
      c.id = p.track_id;
    }
    const auto ok = [&](int k) {
      return p.keypoints[k].score >= min_score;
    };
    int scored = 0;
    double x0 = 1e30, x1 = -1e30, brow = 1e30;
    for (int k = kFace0; k < kFace0 + kFaceN; ++k) {
      if (!ok(k)) {
        continue;
      }
      ++scored;
      x0 = std::min<double>(x0, p.keypoints[k].x);
      x1 = std::max<double>(x1, p.keypoints[k].x);
    }
    bool any_brow = false;
    for (int k = kBrow0; k < kBrow0 + kBrowN; ++k) {
      if (ok(k)) {
        brow = std::min<double>(brow, p.keypoints[k].y);
        any_brow = true;
      }
    }
    if (scored >= kFaceMin && any_brow && ok(kChin) &&
        p.keypoints[kChin].y > brow) {
      const double chin = p.keypoints[kChin].y;
      const double span = chin - brow;
      const double top = brow - kForehead * span;
      c.face = true;
      c.h = chin - top;
      c.w = std::max(x1 - x0, 1.0);
      c.cx = 0.5 * (x0 + x1);
      c.cy = 0.5 * (top + chin);
    }
    double hx = 0, hy = 0;
    int nh = 0;
    for (int k : {kNose, kEyeL, kEyeR, kEarL, kEarR}) {
      if (ok(k)) {
        hx += p.keypoints[k].x;
        hy += p.keypoints[k].y;
        ++nh;
      }
    }
    if (nh > 0) {
      c.head = true;
      c.hx = hx / nh;
      c.hy = hy / nh;
    }
    if (c.face || c.head) {
      out.push_back(c);
    }
  }
  return out;
}

FlexData
FaceTrackStage::record_of(const face::Plan& pl)
{
  FlexData r = FlexData::make_object();
  auto o = r.as_object();
  o.insert("format", FlexData::make_string("vpipe.face-crop/1"));
  o.insert("src_width", FlexData::make_int(pl.src_w));
  o.insert("src_height", FlexData::make_int(pl.src_h));
  o.insert("canvas_width", FlexData::make_int(pl.canvas_w));
  o.insert("canvas_height", FlexData::make_int(pl.canvas_h));
  o.insert("frames", FlexData::make_int((std::int64_t)pl.source.size()));
  o.insert("source_frames", FlexData::make_int(pl.source_frames));
  o.insert("subject", FlexData::make_int(pl.subject));
  o.insert("crop_factor", FlexData::make_real(pl.crop_factor));
  FlexData src = FlexData::make_array(), boxes = FlexData::make_array(),
           rects = FlexData::make_array(), w = FlexData::make_array(),
           det = FlexData::make_array(), abs = FlexData::make_array(),
           segs = FlexData::make_array();
  for (std::size_t k = 0; k < pl.source.size(); ++k) {
    src.as_array().push_back(FlexData::make_int(pl.source[k]));
    const auto& b = pl.boxes[k];
    const auto& f = pl.face_rect[k];
    boxes.as_array().push_back(reals_({b.x, b.y, b.w, b.h}));
    rects.as_array().push_back(reals_({f.x, f.y, f.w, f.h}));
    w.as_array().push_back(FlexData::make_real(pl.weights[k]));
    det.as_array().push_back(FlexData::make_bool(pl.detected[k]));
    abs.as_array().push_back(FlexData::make_bool(pl.absent[k]));
  }
  for (const auto& [a, b] : pl.segments) {
    FlexData s = FlexData::make_array();
    s.as_array().push_back(FlexData::make_int(a));
    s.as_array().push_back(FlexData::make_int(b));
    segs.as_array().push_back(std::move(s));
  }
  o.insert("source", std::move(src));
  o.insert("boxes", std::move(boxes));
  o.insert("face_rect", std::move(rects));
  o.insert("weights", std::move(w));
  o.insert("detected", std::move(det));
  o.insert("absent", std::move(abs));
  o.insert("segments", std::move(segs));
  return r;
}

bool
FaceTrackStage::plan_of(const FlexData& r, face::Plan* out,
                        std::string* why)
{
  const auto fail = [&](const char* m) {
    if (why != nullptr) {
      *why = m;
    }
    return false;
  };
  if (!r.is_object() || bag::text(r, "format") != "vpipe.face-crop/1") {
    return fail("not a vpipe.face-crop/1 record");
  }
  face::Plan p;
  p.src_w = (int)bag::integer(r, "src_width");
  p.src_h = (int)bag::integer(r, "src_height");
  p.canvas_w = (int)bag::integer(r, "canvas_width");
  p.canvas_h = (int)bag::integer(r, "canvas_height");
  p.source_frames = (int)bag::integer(r, "source_frames");
  p.subject = bag::integer(r, "subject", -1);
  p.crop_factor = bag::real(r, "crop_factor", 2.5);
  for (double v : numbers_(bag::value(r, "source"))) {
    p.source.push_back((int)v);
  }
  const std::size_t k = p.source.size();
  const FlexData boxes = bag::value(r, "boxes");
  const FlexData rects = bag::value(r, "face_rect");
  if (!boxes.is_array() || !rects.is_array() ||
      boxes.as_array().size() != k || rects.as_array().size() != k) {
    return fail("its boxes or face_rect do not match its frames");
  }
  for (std::size_t i = 0; i < k; ++i) {
    const auto b = numbers_(boxes.as_array().at(i));
    const auto f = numbers_(rects.as_array().at(i));
    if (b.size() != 4 || f.size() != 4) {
      return fail("a box or face_rect is not [x, y, w, h]");
    }
    p.boxes.push_back({b[0], b[1], b[2], b[3]});
    p.face_rect.push_back({f[0], f[1], f[2], f[3]});
  }
  p.weights = numbers_(bag::value(r, "weights"));
  const auto bits = [](const FlexData& a) {
    std::vector<bool> v;
    if (a.is_array()) {
      const auto arr = a.as_array();
      for (std::size_t i = 0; i < arr.size(); ++i) {
        v.push_back(arr.at(i).as_bool(false));
      }
    }
    return v;
  };
  p.detected = bits(bag::value(r, "detected"));
  p.absent = bits(bag::value(r, "absent"));
  if (p.weights.size() != k || p.detected.size() != k ||
      p.absent.size() != k) {
    return fail("its weights, detected or absent do not match its frames");
  }
  const FlexData segs = bag::value(r, "segments");
  if (segs.is_array()) {
    const auto arr = segs.as_array();
    for (std::size_t i = 0; i < arr.size(); ++i) {
      const auto ab = numbers_(arr.at(i));
      if (ab.size() == 2) {
        p.segments.emplace_back((int)ab[0], (int)ab[1]);
      }
    }
  }
  if (p.src_w <= 0 || p.src_h <= 0 || p.canvas_w <= 0 || p.canvas_h <= 0) {
    return fail("its sizes are not positive");
  }
  *out = std::move(p);
  return true;
}

void
FaceTrackStage::detect_(const std::vector<std::uint8_t>& frame,
                        std::vector<face::Candidate>* cands, bool poses)
{
  if (_detector == 0) {
    return;
  }
  bool any_face = false;
  for (const face::Candidate& c : *cands) {
    any_face = any_face || c.face;
  }
  if (_detector == 1 && poses && any_face) {
    return;
  }
  std::vector<face::DetectedFace> dets;
  std::string why;
  if (!face::detect_faces(frame.data(), _w, _h, &dets, &why)) {
    if (!_warned_detector) {
      _warned_detector = true;
      session()->warn(fmt("FaceTrackStage('{}'): the face detector did not "
                          "run ({}) -- faces from the poses alone",
                          this->id(), why));
    }
    return;
  }
  ++_det_run;
  if (_detector == 2) {
    for (face::Candidate& c : *cands) {
      c.face = false;
    }
  }
  std::vector<bool> taken(cands->size(), false);
  for (const face::DetectedFace& d : dets) {
    if (d.confidence < _detector_min || d.w <= 0 || d.h <= 0) {
      continue;
    }
    ++_det_faces;
    const double cx = d.x + d.w / 2.0, cy = d.y + d.h / 2.0;
    // The pose person whose head lies in the box (grown by half), the
    // nearest; one detection a person.
    int best = -1;
    double best_d = 0;
    for (std::size_t j = 0; j < cands->size(); ++j) {
      const face::Candidate& c = (*cands)[j];
      if (taken[j] || c.face) {
        continue;
      }
      double hx = c.hx, hy = c.hy;
      if (!c.head) {
        continue;
      }
      if (hx < d.x - d.w / 2 || hx > d.x + 1.5 * d.w ||
          hy < d.y - d.h / 2 || hy > d.y + 1.5 * d.h) {
        continue;
      }
      const double dd = std::hypot(hx - cx, hy - cy);
      if (best < 0 || dd < best_d) {
        best = (int)j;
        best_d = dd;
      }
    }
    face::Candidate* c = nullptr;
    if (best >= 0) {
      taken[(std::size_t)best] = true;
      c = &(*cands)[(std::size_t)best];
      ++_det_joined;
    } else {
      cands->push_back(face::Candidate{});
      taken.push_back(true);
      c = &cands->back();
    }
    c->face = true;
    c->cx = cx;
    c->cy = cy;
    c->w = d.w;
    c->h = d.h;
  }
}

Job
FaceTrackStage::process(RuntimeContext& ctx)
{
  auto beat = ctx.stop_requested() ? nullptr : co_await ctx.read(0);
  if (!beat) {
    if (!ctx.stop_requested() && !_frames.empty()) {
      co_await finish_(ctx);
    }
    _frames = {};
    _sidebands = {};
    _obs = {};
    revise_scratch_(0);
    ctx.signal_done();
    co_return;
  }
  const bool poses = ctx.num_iports() > 1 && ctx.iport_connected(1);
  auto pose = poses ? co_await ctx.read(1) : nullptr;
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(beat.get());
  if (tb == nullptr || tb->dtype != TensorBeat::DType::U8 ||
      tb->shape.size() != 3 || tb->shape[0] < 3) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt("FaceTrackStage('{}'): a beat that is not "
                          "planar u8 RGB [3, H, W] -- passed over",
                          this->id()));
    }
    co_return;
  }
  const int h = (int)tb->shape[1], w = (int)tb->shape[2];
  if (_frames.empty()) {
    _w = w;
    _h = h;
  } else if (w != _w || h != _h) {
    // error() throws: what is held goes first.
    const std::string why =
        fmt("FaceTrackStage('{}'): frame {} is {}x{}, the clip's are "
            "{}x{}", this->id(), _frames.size(), w, h, _w, _h)();
    _frames = {};
    _sidebands = {};
    _obs = {};
    revise_scratch_(0);
    session()->error(fmt("{}", why));
  }
  // The frame packed, read where it lies (a strided beat row by row).
  std::int64_t sc = (std::int64_t)h * w, sy = w, sx = 1;
  if (!tb->strides.empty()) {
    sc = tb->strides[0];
    sy = tb->strides[1];
    sx = tb->strides[2];
  }
  std::vector<std::uint8_t> f((std::size_t)3 * h * w);
  const std::uint8_t* src = tb->as_u8();
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      const std::uint8_t* row = src + c * sc + (std::int64_t)y * sy;
      std::uint8_t* o = f.data() + ((std::size_t)c * h + y) * w;
      if (sx == 1) {
        std::memcpy(o, row, (std::size_t)w);
      } else {
        for (int x = 0; x < w; ++x) {
          o[x] = row[(std::int64_t)x * sx];
        }
      }
    }
  }
  _frames.push_back(std::move(f));
  _sidebands.push_back(tb->sideband);
  std::vector<face::Candidate> cands;
  if (const auto* fd = dynamic_cast<const FlexDataPayload*>(pose.get())) {
    cands = candidates_of(fd->data, _min_score);
  } else if (poses && !_warned_pose) {
    _warned_pose = true;
    session()->warn(fmt("FaceTrackStage('{}'): frame {} has no pose "
                        "record beside it -- no face there", this->id(),
                        _frames.size() - 1));
  }
  detect_(_frames.back(), &cands, poses);
  _obs.push_back(std::move(cands));
  // Booked ahead of what is held, doubling.
  const auto n = (std::int64_t)_frames.size();
  if (n > _stated_frames) {
    _stated_frames = std::max<std::int64_t>(2 * _stated_frames,
                                            std::max(n, kPlanFrames));
    const int c = _p.canvas == face::Canvas::kManual
                      ? std::max(_p.canvas_w, _p.canvas_h)
                      : 1344;
    revise_scratch_(run_bytes(_w, _h, _stated_frames, c, c,
                              _detector != 0));
  }
}

Job
FaceTrackStage::finish_(RuntimeContext& ctx)
{
  // The cuts: every shot's first frame but the clip's.
  std::vector<int> cuts;
  if (ctx.iport_connected(2)) {
    for (;;) {
      auto s = co_await ctx.read(2);
      if (!s) {
        break;
      }
      if (const auto* fd = dynamic_cast<const FlexDataPayload*>(s.get())) {
        if (bag::text(fd->data, "kind") == "shot") {
          const auto first = bag::integer(fd->data, "first_frame", 0);
          if (first > 0) {
            cuts.push_back((int)first);
          }
        }
      }
    }
  }
  const face::Plan pl = face::plan(_obs, cuts, _w, _h, _p);
  if (pl.seen == 0) {
    session()->warn(fmt("FaceTrackStage('{}'): no face of {} in {} "
                        "frames -- nothing to crop", this->id(),
                        _p.target >= 0 ? fmt("person {}", _p.target)()
                                       : std::string("anyone"),
                        _frames.size()));
    co_return;
  }
  session()->log_normal(fmt(
      "FaceTrackStage('{}'): followed {} through {} frame(s), {} shot(s): "
      "face seen in {}, its head only in {}, filled in {}; {} kept on a "
      "{}x{} canvas; jitter {:.2f} -> {:.2f} px", this->id(),
      pl.subject >= 0 ? fmt("person {}", pl.subject)()
                      : std::string("the largest face"),
      pl.source_frames, pl.segments.size(), pl.seen, pl.via_head,
      pl.filled, pl.source.size(), pl.canvas_w, pl.canvas_h,
      pl.jitter_before, pl.jitter_after));
  if (_det_run > 0) {
    session()->info(fmt(
        "FaceTrackStage('{}'): the face detector ran on {} frame(s): {} "
        "face(s), {} joined to a pose person", this->id(), _det_run,
        _det_faces, _det_joined));
  }
  co_await ctx.write(1, make_payload<FlexDataPayload>(record_of(pl)));
  {
    const auto st = face::strength(pl, _sp);
    auto sb = std::make_unique<TensorBeatPayload>();
    sb->dtype = TensorBeat::DType::F32;
    sb->shape = {(std::int64_t)st.size()};
    sb->resize_contiguous(st.size());
    float* d = sb->as_f32();
    for (std::size_t k = 0; k < st.size(); ++k) {
      d[k] = (float)st[k];
    }
    co_await ctx.write(2, std::move(sb));
  }
  for (std::size_t k = 0; k < pl.source.size(); ++k) {
    if (ctx.stop_requested()) {
      co_return;
    }
    const int i = pl.source[k];
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::U8;
    out->shape = {3, pl.canvas_h, pl.canvas_w};
    out->resize_contiguous((std::size_t)3 * pl.canvas_w * pl.canvas_h);
    face::crop(_frames[i].data(), _w, _h, (std::int64_t)_w * _h, _w,
               pl.boxes[k], pl.canvas_w, pl.canvas_h, out->data.data());
    FlexData sb = _sidebands[i].is_object() ? _sidebands[i]
                                            : FlexData::make_object();
    bag::set(sb, "frame", FlexData::make_int(i));
    // The face, as a SAM 3 prompt on this crop (segment's `objects`): its
    // box in canvas pixels and its centre as a "this" point -- what the
    // reference's H3FaceMaskSAM prompts SAM with.
    {
      const face::Box& r = pl.face_rect[k];
      FlexData box = FlexData::make_array(), pt = FlexData::make_array();
      FlexData pts = FlexData::make_array(), obj = FlexData::make_object();
      FlexData objs = FlexData::make_array();
      for (double v : {std::max(0.0, r.x), std::max(0.0, r.y),
                       std::min((double)pl.canvas_w, r.x + r.w),
                       std::min((double)pl.canvas_h, r.y + r.h)}) {
        box.as_array().push_back(v);
      }
      pt.as_array().push_back(r.x + r.w / 2.0);
      pt.as_array().push_back(r.y + r.h / 2.0);
      pts.as_array().push_back(std::move(pt));
      bag::set(obj, "id", FlexData::make_int(1));
      bag::set(obj, "box", std::move(box));
      bag::set(obj, "points", std::move(pts));
      objs.as_array().push_back(std::move(obj));
      bag::set(sb, "objects", std::move(objs));
    }
    out->sideband = std::move(sb);
    co_await ctx.write(0, std::move(out));
  }
}

VPIPE_REGISTER_STAGE(FaceTrackStage)
VPIPE_REGISTER_SPEC(FaceTrackStage, kSpec)

}  // namespace vpipe
