#include "stages/vision/pose-estimate-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/host-report.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/stream-sizing.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-config-source.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"
#include "stages/vision/pose-render.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

constexpr unsigned kBoxesPort = 1;
constexpr unsigned kModelCfgPort = 2;

// Booked until the first picture says.
constexpr int kPlanH = 1080, kPlanW = 1920;

constexpr SpecExtra kOverlayStyles[] = {
  {spec_key::kChoices, "skeleton,openpose"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the pose model: a models-DB key or the path of its folder or "
          "checkpoint: Sapiens pose (facebook/sapiens-pose-0.3b, -0.6b, "
          "-1b, and the 2B; Sapiens 2: facebook/sapiens2-pose-0.4b, -0.8b, "
          "-1b, -5b) or RTMW (akore/rtmw-m-256x192, -l-, -x-, "
          "-x-384x288, ...); its own parameters come from its family's "
          "model-config source (sapiens-pose-model-config, "
          "rtmw-pose-model-config) on the model_config iport",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "sapiens-pose,rtmw"},
  {.key = "min_box_score", .type = ConfigType::Real, .required = false,
   .doc = "a person's box from the boxes iport is used at this score or "
          "more. Default 0.3",
   .def_real = 0.3},
  {.key = "person_class", .type = ConfigType::Int, .required = false,
   .doc = "the boxes' class_id of a person, where a detection carries no "
          "class_name (\"person\" otherwise). Default 0 (COCO's)",
   .def_int = 0},
  {.key = "max_persons", .type = ConfigType::Int, .required = false,
   .doc = "at most this many persons a picture, the highest-scoring "
          "boxes first. 0 (default): every one",
   .def_int = 0},
  {.key = "min_keypoint_score", .type = ConfigType::Real, .required = false,
   .doc = "the overlay draws a keypoint, and a link between two, at this "
          "score or more. Default 0.3 (mmpose's kpt_thr)",
   .def_real = 0.3},
  {.key = "radius", .type = ConfigType::Int, .required = false,
   .doc = "the overlay's keypoint radius in pixels. 0 (default): by the "
          "picture's size",
   .def_int = 0},
  {.key = "thickness", .type = ConfigType::Int, .required = false,
   .doc = "the overlay's link width in pixels. 0 (default): by the "
          "picture's size",
   .def_int = 0},
  {.key = "draw_boxes", .type = ConfigType::Bool, .required = false,
   .doc = "the overlay draws each person's box. Default true",
   .def_bool = true},
  {.key = "overlay_style", .type = ConfigType::String, .required = false,
   .doc = "how the overlay draws: 'skeleton' (default) the model's own "
          "skeleton in its colours; 'openpose' DWPose's drawing, as "
          "ControlNet's pose conditioning was trained on (skeleton-to-video "
          "draws the same on a plain background)",
   .def_str = "skeleton", .extra = kOverlayStyles},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the backbone's block projections -- "
          "q|k|v, the attention's output, the MLP's two -- on the int8 "
          "GEMM tiers (Sapiens; RTMW takes none); the patch embedding and "
          "the head stay f16. Matrix "
          "cores only (M5 and later): elsewhere it does nothing. Env "
          "VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs: 'accurate' (default) quantizes each "
          "f16 weight per call at groups of 64; 'fast' and 'token' HOLD "
          "the projections int8 (about half their bytes) at a rotated "
          "group or per channel; 'token_plain' the same unrotated",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK on the matrix "
          "cores for every block's attention (3072 tokens a crop; "
          "Sapiens). Matrix "
          "cores only (M5 and later): elsewhere it does nothing",
   .def_bool = false},
  {.key = "sage_pv8", .type = ConfigType::Bool, .required = false,
   .doc = "with sage_attn: the P*V in int8 too",
   .def_bool = false},
  {.key = "autotune", .type = ConfigType::Bool, .required = false,
   .doc = "whether the int8 accurate tier's split-K tuner MEASURES: false "
          "takes the choice believed fastest, timing nothing, so a run "
          "repeats bit for bit. Default true",
   .def_bool = true},
};

const PortSpec kIports[] = {
  {.name = "image",
   .doc = "a picture or video frame a beat: planar RGB TensorBeat "
          "[3, H, W] (RGBA [4, H, W]: its colour planes), u8, or f16 / "
          "f32 in [0, 1]",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
  {.name = "boxes",
   .doc = "OPTIONAL: yolo-detection's (or byte-track's, or "
          "person-reid's) record, one a picture: its persons are the "
          "boxes posed, each box's other keys (person_id, ...) carried "
          "onto its person. Unwired: the whole picture is one person",
   .type = &typeid(FlexDataPayload), .tags = "detections",
   .clock_group = 0},
  {.name = "model_config",
   .doc = "OPTIONAL: the model's own parameters from its family's "
          "model-config source (sapiens-pose-model-config, "
          "rtmw-pose-model-config). Load-time: the "
          "first beat configures the model; a later beat that differs is "
          "reported and not applied. Unwired: the release's defaults",
   .type = &typeid(FlexDataPayload), .tags = "model-config",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "poses",
   .doc = "FlexData {frame_width, frame_height, skeleton, keypoint_count, "
          "persons: [{x1, y1, x2, y2, box_score, track_id?, score, "
          "keypoints: [x, y, score, ...]}], sideband} with format "
          "'vpipe.pose/1' (docs/POSE-ESTIMATE.md): each person's "
          "keypoints in the picture's pixels",
   .type = &typeid(FlexDataPayload), .tags = "poses", .clock_group = 0},
  {.name = "overlay",
   .doc = "u8 [3, H, W]: the picture with each person's skeleton drawn",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "pose-estimate",
  .doc = "Human pose: each person's keypoints in a picture, the persons "
         "from a detector's boxes (or the whole picture). The model is "
         "chosen by hf_dir (Sapiens pose: 308 Goliath, 133 "
         "COCO-WholeBody or 17 COCO keypoints; RTMW: 133 COCO-WholeBody) "
         "and configured by its "
         "family's model-config source on the model_config iport.",
  .display_name = "Pose Estimate",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

// A planar u8 RGB copy of a picture's colour planes (f16 / f32 in [0, 1]
// rounded as cv2 rounds a float picture to bytes).
template <typename T>
void
to_u8_(const T* src, std::size_t n, std::uint8_t* dst)
{
  for (std::size_t i = 0; i < n; ++i) {
    const float v = (float)src[i] * 255.0f;
    dst[i] = (std::uint8_t)std::lrintf(std::min(std::max(v, 0.0f), 255.0f));
  }
}

}  // namespace

PoseEstimateStage::PoseEstimateStage(const SessionContextIntf* s,
                                     std::string id, std::vector<InEdge> ip,
                                     FlexData cfg)
  : TypedStage<PoseEstimateStage>(s, std::move(id), std::move(ip),
                                  std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  _min_box_score = attr_real("min_box_score");
  _person_class = (int)attr_int("person_class");
  _max_persons = (int)attr_int("max_persons");
  _min_kpt_score = attr_real("min_keypoint_score");
  _radius = (int)attr_int("radius");
  _thickness = (int)attr_int("thickness");
  _draw_boxes = attr_bool("draw_boxes");
  if (!pose::parse_style(attr_str("overlay_style"), &_overlay_style)) {
    fail_config(fmt("PoseEstimateStage('{}'): overlay_style '{}' is "
                    "neither 'skeleton' nor 'openpose'", this->id(),
                    attr_str("overlay_style")));
  }
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      fail_config(fmt("PoseEstimateStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
  if (_hf_dir.empty()) {
    fail_config(fmt("PoseEstimateStage('{}'): `hf_dir` must name the pose "
                    "model (facebook/sapiens-pose-1b, "
                    "akore/rtmw-x-384x288, ...)",
                    this->id()));
    return;
  }
  if (_max_persons < 0 || _radius < 0 || _thickness < 0 ||
      _radius > 64 || _thickness > 64) {
    fail_config(fmt("PoseEstimateStage('{}'): max_persons, radius and "
                    "thickness must be 0 or more (radius and thickness at "
                    "most 64)", this->id()));
    return;
  }
}

PoseEstimateStage::~PoseEstimateStage() = default;

const StageSpec&
PoseEstimateStage::spec() const noexcept
{
  return kSpec;
}

std::string
PoseEstimateStage::path_() const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  return rm.dir.empty() ? _hf_dir : rm.dir;
}

std::string
PoseEstimateStage::scratch_label_() const
{
  return fmt("pose-estimate:{}", this->id())();
}

pose::Accel
PoseEstimateStage::accel_() const
{
  auto* mc = session()->services()->metal_compute();
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  pose::Accel a;
  a.i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  a.autotune = _autotune;
  a.sage_attn = _sage_attn && mx;
  a.sage_pv8 = _sage_pv8 && mx;
  return a;
}

bool
PoseEstimateStage::plan_(pose::Plan* out, std::string* err) const
{
  const std::string path = path_();
  const pose::Family* f = pose::family_for(path);
  if (f == nullptr) {
    if (err != nullptr) {
      *err = "no pose family knows this checkpoint (Sapiens pose today)";
    }
    return false;
  }
  return f->plan(path, _p_note.empty() ? _model_cfg : FlexData{}, accel_(),
                 out, err);
}

std::uint64_t
PoseEstimateStage::run_bytes(int h, int w) const
{
  pose::Plan p;
  if (!plan_(&p, nullptr) || !p.run_bytes) { return 0; }
  const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
  // The stage's: a packed or byte copy of the picture, the overlay.
  return p.run_bytes(h, w) + hw * 3u * 4u + hw * 3u;
}

std::vector<ResourceClaim>
PoseEstimateStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  pose::Plan p;
  if (!plan_(&p, nullptr)) { return out; }
  for (const auto& [file, held] : p.weights) {
    for (auto& c : model_memory::weight_claims({file})) {
      bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                       (std::int64_t)held);
      out.push_back(std::move(c));
    }
  }
  // At a launch the picture's size is not known: booked at 1920 x 1080,
  // revised at the first picture.
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(), run_bytes(kPlanH, kPlanW), {})) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
PoseEstimateStage::declare_memory() const
{
  StageMemory m;
  if (_runner) {
    for (const auto& [file, held] : _runner->holdings()) {
      m.hold(file, held);
    }
  } else {
    pose::Plan p;
    if (!plan_(&p, nullptr)) { return m; }
    for (const auto& [file, held] : p.weights) { m.hold(file, held); }
  }
  m.scratch = _scratch_stated > 0 ? _scratch_stated
                                  : run_bytes(kPlanH, kPlanW);
  return m;
}

void
PoseEstimateStage::revise_scratch_(int h, int w)
{
  if (!_runner || (h == _stated_h && w == _stated_w)) { return; }
  _stated_h = h;
  _stated_w = w;
  const std::uint64_t bytes = run_bytes(h, w);
  if (bytes == 0 || bytes == _scratch_stated) { return; }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(scratch_label_(), bytes);
  }
  revise_memory(declare_memory());
}

bool
PoseEstimateStage::fits_(int h, int w, std::string* why)
{
  auto* mc = session()->services()->metal_compute();
  const std::uint64_t run = run_bytes(h, w);
  if (mc == nullptr || run == 0) { return true; }
  const auto mb = mc->memory_budget();
  if (mb.recommended == 0) { return true; }
  const std::size_t ws = genai::stream_gpu_working_set(mb.recommended);
  const std::size_t have = ws > mb.allocated ? ws - mb.allocated : 0;
  const std::size_t want = (std::size_t)((double)run / 0.95);
  const bool ws_ok = want <= have;
  const bool ph_ok = mb.available_physical == 0 ||
                     want <= mb.available_physical;
  if (ws_ok && ph_ok) { return true; }
  const std::size_t room =
      mb.available_physical == 0
          ? have
          : std::min(have, (std::size_t)mb.available_physical);
  FlexData d = FlexData::make_object();
  auto o = d.as_object();
  o.insert("stage", FlexData::make_string(this->id()));
  o.insert("step", FlexData::make_string("pose"));
  o.insert("width", FlexData::make_uint((std::uint64_t)w));
  o.insert("height", FlexData::make_uint((std::uint64_t)h));
  o.insert("need", FlexData::make_uint(run));
  o.insert("have", FlexData::make_uint(room));
  host_report(session(), "memory", std::move(d));
  *why = fmt("a {}x{} picture needs {:.1f} GB to pose where {:.1f} GB is "
             "left", w, h, run / 1073741824.0, room / 1073741824.0)();
  return false;
}

bool
PoseEstimateStage::load_()
{
  if (_runner) { return true; }
  if (!_p_err.empty()) {
    session()->error(fmt("PoseEstimateStage('{}'): the model config: {}",
                         this->id(), _p_err));
    return false;
  }
  if (!_p_note.empty()) {
    session()->warn(fmt("PoseEstimateStage('{}'): {}", this->id(),
                        _p_note));
  }
  const std::string path = path_();
  _family = pose::family_for(path);
  if (_family == nullptr) {
    session()->error(fmt("PoseEstimateStage('{}'): '{}' is no pose model "
                         "this stage knows (Sapiens pose: "
                         "facebook/sapiens-pose-1b, ...; RTMW: "
                         "akore/rtmw-x-384x288, ...)", this->id(),
                         _hf_dir));
    return false;
  }
  const FlexData cfg = _p_note.empty() ? _model_cfg : FlexData{};
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  auto r = _family->load(session(), path, cfg, accel_(), &err);
  if (!r) {
    session()->error(fmt("PoseEstimateStage('{}'): '{}': {}", this->id(),
                         path, err));
    return false;
  }
  _held.clear();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    for (const auto& [file, held] : r->holdings()) {
      mgr->revise_declaration(file, held);
      _held.push_back(file);
    }
  } else {
    for (const auto& [file, held] : r->holdings()) { _held.push_back(file); }
  }
  session()->info(fmt(
      "PoseEstimateStage('{}'): {}; loaded in {:.1f} s",
      this->id(), r->describe(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count()));
  const pose::Accel a = accel_();
  if (!r->takes_accel() && (_i8_tier >= 0 || _sage_attn)) {
    session()->info(fmt("PoseEstimateStage('{}'): {} takes neither "
                        "i8_gemm nor sage_attn; they do nothing here",
                        this->id(), _family->name()));
  } else if (_i8_tier >= 0 && a.i8_tier < 0) {
    session()->info(fmt("PoseEstimateStage('{}'): i8_gemm asks for the "
                        "matrix cores' int8 pipe, which this GPU does not "
                        "have; the GEMMs stay f16", this->id()));
  }
  if (r->takes_accel() && _sage_attn && !a.sage_attn) {
    session()->info(fmt("PoseEstimateStage('{}'): sage_attn asks for the "
                        "matrix cores' attention, which this GPU does not "
                        "have; attention stays f16", this->id()));
  }
  _runner = std::move(r);
  _run_flops0 = _runner->flops_counted();
  _run_s = 0.0;
  _run_persons = 0;
  ++_loads;
  return true;
}

void
PoseEstimateStage::report_run_()
{
  if (!_runner || _run_persons == 0) { return; }
  const std::uint64_t f = _runner->flops_counted() - _run_flops0;
  if (f == 0) { return; }
  session()->info(fmt(
      "PoseEstimateStage('{}'): {} picture(s), {} person(s) posed in "
      "{:.2f} s: {:.3f} TFLOP, {:.2f} TFLOP/s", this->id(), _emitted,
      _run_persons, _run_s, f * 1e-12,
      _run_s > 0 ? f * 1e-12 / _run_s : 0.0));
}

void
PoseEstimateStage::release_()
{
  if (!_runner) { return; }
  report_run_();
  _runner.reset();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    for (const std::string& f : _held) {
      mgr->drop_weights(f);
      mgr->revise_declaration(f, 0);
    }
    mgr->revise_scratch(scratch_label_(), 0);
  }
  _held.clear();
  _scratch_stated = 0;
  _stated_h = _stated_w = 0;
  revise_memory(StageMemory{});
}

Job
PoseEstimateStage::initialize(RuntimeContext& ctx)
{
  if (ctx.num_iports() > kModelCfgPort &&
      ctx.iport_connected(kModelCfgPort) && !_cfg_constant) {
    co_return;
  }
  load_();
  co_return;
}

void
PoseEstimateStage::reset_run_state()
{
  _emitted = 0;
  _scratch_stated = 0;
  _stated_h = _stated_w = 0;
  _warned_shape = false;
  _warned_boxes = false;
  // The launch's constant model config (delivered before this reset);
  // else "no opinion" again.
  _cfg_constant = !_model_cfg_launch.is_null();
  take_model_config_(_model_cfg_launch);
  _model_cfg_launch = FlexData{};
  _cfg_taken = false;
  _cfg_warned = false;
}

void
PoseEstimateStage::apply_constant(unsigned iport, const FlexData& beat)
{
  if (iport != kModelCfgPort) { return; }
  _model_cfg_launch = beat;
  _cfg_constant = true;
  take_model_config_(beat);
}

void
PoseEstimateStage::take_model_config_(const FlexData& beat)
{
  _model_cfg = beat;
  _p_err.clear();
  _p_note.clear();
  if (beat.is_null()) { return; }
  const pose::Family* f = pose::family_for(path_());
  if (f == nullptr) { return; }   // the load says why
  const std::string fam = model_config::family_of(beat);
  if (!fam.empty() && fam != f->tag()) {
    _p_note = fmt("the model config is for '{}', and this model is {} "
                  "('{}'); its keys are not applied", fam, f->name(),
                  f->tag())();
    return;
  }
  f->check_config(beat, &_p_err);
}

Job
PoseEstimateStage::drain_model_config_(RuntimeContext& ctx)
{
  if (ctx.num_iports() <= kModelCfgPort ||
      !ctx.iport_connected(kModelCfgPort)) {
    co_return;
  }
  auto differs = [&](const FlexData& d) {
    if (d.to_json() != _model_cfg.to_json() && !_cfg_warned) {
      _cfg_warned = true;
      session()->warn(fmt("PoseEstimateStage('{}'): a model config beat "
                          "differs from the one the model loaded with; it "
                          "is load-time and is not applied", this->id()));
    }
  };
  if (!_cfg_taken) {
    _cfg_taken = true;
    auto b = co_await ctx.read(kModelCfgPort);
    const auto* fd = dynamic_cast<const FlexDataPayload*>(b.get());
    if (fd != nullptr && !_runner) {
      take_model_config_(fd->data);
    } else if (fd != nullptr) {
      differs(fd->data);
    }
    if (!_runner) { load_(); }
  }
  while (ctx.backlog(kModelCfgPort) > 0) {
    auto b = co_await ctx.read(kModelCfgPort);
    if (!b) { break; }
    if (const auto* fd = dynamic_cast<const FlexDataPayload*>(b.get())) {
      differs(fd->data);
    }
  }
}

std::vector<pose::Person>
PoseEstimateStage::persons_(const FlexData& rec, int w, int h) const
{
  std::vector<pose::Person> out;
  if (!rec.is_object()) { return out; }
  auto root = rec.as_object();
  // Boxes of another frame size (a detector run on a resized copy) are
  // scaled onto this picture.
  double sx = 1.0, sy = 1.0;
  if (root.contains("frame_width") && root.contains("frame_height")) {
    const double fw = root.at("frame_width").as_real(0.0);
    const double fh = root.at("frame_height").as_real(0.0);
    if (fw > 0.0 && fh > 0.0) {
      sx = (double)w / fw;
      sy = (double)h / fh;
    }
  }
  if (!root.contains("detections")) { return out; }
  const FlexData dets = root.at("detections");
  if (!dets.is_array()) { return out; }
  auto av = dets.as_array();
  for (std::size_t i = 0; i < av.size(); ++i) {
    const FlexData e = av.at(i);
    if (!e.is_object()) { continue; }
    auto d = e.as_object();
    if (!d.contains("x1") || !d.contains("y1") || !d.contains("x2") ||
        !d.contains("y2")) {
      continue;
    }
    bool person;
    if (d.contains("class_name")) {
      person = d.at("class_name").as_string("") == "person";
    } else if (d.contains("class_id")) {
      person = d.at("class_id").as_int(-1) == _person_class;
    } else {
      person = true;   // a box with no class: taken as a person
    }
    if (!person) { continue; }
    const double score =
        d.contains("score") ? d.at("score").as_real(0.0) : 1.0;
    if (score < _min_box_score) { continue; }
    pose::Person p;
    p.box.x1 = (float)(d.at("x1").as_real(0.0) * sx);
    p.box.y1 = (float)(d.at("y1").as_real(0.0) * sy);
    p.box.x2 = (float)(d.at("x2").as_real(0.0) * sx);
    p.box.y2 = (float)(d.at("y2").as_real(0.0) * sy);
    if (!(p.box.x2 > p.box.x1) || !(p.box.y2 > p.box.y1)) { continue; }
    p.box_score = (float)score;
    p.track_id = d.contains("track_id") ? d.at("track_id").as_int(-1) : -1;
    // Every other key of the box rides on to the person: an upstream
    // stage's (person-reid's person_id, reid_similarity, embedding, ...).
    for (const auto& [key, v] : d) {
      if (key == "x1" || key == "y1" || key == "x2" || key == "y2" ||
          key == "score" || key == "class_id" || key == "class_name" ||
          key == "track_id") {
        continue;
      }
      if (!p.extra.is_object()) { p.extra = FlexData::make_object(); }
      p.extra.as_object().insert_or_assign(key, v);
    }
    out.push_back(std::move(p));
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const pose::Person& a, const pose::Person& b) {
                     return a.box_score > b.box_score;
                   });
  if (_max_persons > 0 && (int)out.size() > _max_persons) {
    out.resize((std::size_t)_max_persons);
  }
  return out;
}

Job
PoseEstimateStage::process(RuntimeContext& ctx)
{
  co_await drain_model_config_(ctx);
  auto p = co_await ctx.read(0);
  if (!p) {
    release_();
    ctx.signal_done();
    co_return;
  }
  // The picture's boxes, paired one for one when wired.
  const bool boxed = ctx.iport_connected(kBoxesPort);
  FlexData rec;
  if (boxed) {
    if (auto bp = co_await ctx.read(kBoxesPort)) {
      if (const auto* fd = dynamic_cast<const FlexDataPayload*>(bp.get())) {
        rec = fd->data;
      }
    }
  }
  if (!_runner) { co_return; }    // its error was at launch
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(p.get());
  if (tb == nullptr || tb->shape.size() != 3 ||
      (tb->shape[0] != 3 && tb->shape[0] != 4) || tb->shape[1] <= 0 ||
      tb->shape[2] <= 0 ||
      (!tb->strides.empty() && tb->strides.back() != 1) ||
      (tb->dtype != TensorBeat::DType::U8 &&
       tb->dtype != TensorBeat::DType::F32 &&
       tb->dtype != TensorBeat::DType::F16)) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt(
          "PoseEstimateStage('{}'): expected one planar RGB picture a beat "
          "-- [3, H, W] or [4, H, W], u8, f16 or f32; got {}; skipping",
          this->id(), tb != nullptr ? tb->describe() : p->describe()));
    }
    co_return;
  }
  const int h = (int)tb->shape[1], w = (int)tb->shape[2];
  const std::size_t hw = (std::size_t)h * (std::size_t)w;
  if (h != _stated_h || w != _stated_w) {
    std::string why;
    if (!fits_(h, w, &why)) {
      session()->warn(fmt("PoseEstimateStage('{}'): {}; the picture is "
                          "dropped", this->id(), why));
      co_return;
    }
  }
  revise_scratch_(h, w);
  // The picture as planar bytes: in place where it is already, else a
  // copy (packed, or rounded from floats).
  AlignedVector<std::uint8_t> packed;
  const std::uint8_t* src = nullptr;
  std::vector<std::uint8_t> bytes;
  if (!tb->is_contiguous()) {
    packed = tb->materialize_contiguous();
  }
  const void* raw = packed.empty() ? (const void*)tb->as_u8()
                                   : (const void*)packed.data();
  if (tb->dtype == TensorBeat::DType::U8) {
    src = (const std::uint8_t*)raw;
  } else {
    bytes.resize(3 * hw);
    if (tb->dtype == TensorBeat::DType::F32) {
      to_u8_((const float*)raw, 3 * hw, bytes.data());
    } else {
      to_u8_((const _Float16*)raw, 3 * hw, bytes.data());
    }
    src = bytes.data();
  }
  std::vector<pose::Person> persons;
  if (boxed) {
    persons = persons_(rec, w, h);
    if (!rec.is_object() && !_warned_boxes) {
      _warned_boxes = true;
      session()->warn(fmt("PoseEstimateStage('{}'): a boxes beat is not a "
                          "detection record; no person posed",
                          this->id()));
    }
  } else {
    pose::Person whole;
    whole.box = {0.0f, 0.0f, (float)w, (float)h};
    persons.push_back(std::move(whole));
  }
  std::string err;
  const auto te = std::chrono::steady_clock::now();
  if (!persons.empty() &&
      !_runner->estimate(src, w, h, (std::size_t)w, &persons, &err)) {
    if (!ctx.stop_requested()) {
      session()->warn(fmt("PoseEstimateStage('{}'): {}; the picture is "
                          "dropped", this->id(), err));
    }
    co_return;
  }
  _run_s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          te).count();
  _run_persons += persons.size();
  const genai::pose::Skeleton& sk = _runner->skeleton();
  if (ctx.has_consumers(1)) {
    auto ov = std::make_unique<TensorBeatPayload>();
    ov->dtype = TensorBeat::DType::U8;
    ov->shape = {3, h, w};
    ov->resize_contiguous(3 * hw);
    ov->sideband = tb->sideband;
    std::uint8_t* o = ov->as_u8();
    std::copy(src, src + 3 * hw, o);
    pose::Record rec;
    rec.frame_width = w;
    rec.frame_height = h;
    rec.skeleton = &sk;
    rec.persons = persons;
    pose::RenderOptions ro;
    ro.style = _overlay_style;
    ro.min_score = (float)_min_kpt_score;
    ro.thickness = _thickness;
    ro.radius = _radius;
    ro.boxes = _draw_boxes && boxed;
    pose::draw::Image img{o, w, h};
    pose::render(rec, ro, img);
    co_await ctx.write(1, std::move(ov));
  }
  if (ctx.has_consumers(0)) {
    pose::Record rec;
    rec.frame_width = w;
    rec.frame_height = h;
    rec.skeleton = &sk;
    rec.persons = std::move(persons);
    rec.sideband = tb->sideband;
    FlexData out = pose::to_flex(rec);
    co_await ctx.write(0, std::make_unique<FlexDataPayload>(std::move(out)));
  }
  ++_emitted;
}

VPIPE_REGISTER_STAGE(PoseEstimateStage)
VPIPE_REGISTER_SPEC(PoseEstimateStage, kSpec)

}  // namespace vpipe
