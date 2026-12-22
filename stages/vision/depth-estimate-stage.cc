#include "stages/vision/depth-estimate-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/host-report.h"
#include "common/vpipe-format.h"
#include "generative-models/depth-pro-2/depth-pro2-stream.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/stream-sizing.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory-host.h"
#include "stages/model-config-source.h"
#include "stages/model-memory.h"
#include "stages/camera-record.h"
#include "stages/model-registry.h"
#include "stages/vision/turbo-colormap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

namespace fs = std::filesystem;
using genai::DepthPro2Params;

constexpr unsigned kModelCfgPort = 2;

// Booked until the first picture says.
constexpr int kPlanH = 1080, kPlanW = 1920;
// The colour map's top: the reference's COLOR_HEADROOM over the largest
// inverse depth.
constexpr double kColorHeadroom = 0.2;

constexpr SpecExtra kModeChoices[] = {
  {spec_key::kChoices, "picture,video"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the depth model: a models-DB key or the path of its folder -- "
          "Depth Pro 2 (apple/DepthPro2-S, -B, -L or -H: metric depth) or "
          "Depth Anything 3 (depth-anything/DA3-SMALL .. DA3-GIANT-1.1: "
          "relative depth, with confidence). Its own parameters come from "
          "its family's model-config source on the model_config iport "
          "(depth-pro2-model-config, depth-anything-3-model-config)",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "depth-pro2,depth-anything-3"},
  {.key = "f_px", .type = ConfigType::Real, .required = false,
   .doc = "the focal length in pixels of the input, when known (a "
          "calibrated camera). 0 (default): from the picture's EXIF, else "
          "the model's estimate where it has one",
   .def_real = 0.0},
  {.key = "use_exif", .type = ConfigType::Bool, .required = false,
   .doc = "take the focal length from the metadata iport's EXIF "
          "FocalLengthIn35mmFilm when it carries one. Default true",
   .def_bool = true},
  {.key = "mode", .type = ConfigType::String, .required = false,
   .doc = "\"picture\" (default): every beat on its own, with its own "
          "focal length. \"video\": the beats are one video, read as the "
          "model reads one (Depth Pro 2: in cross-faded clips or a frame "
          "at a time, its model config's video_mode, window and overlap; "
          "Depth Anything 3: clips of window views, each scaled to the "
          "one before), with one focal length",
   .def_str = "picture", .extra = kModeChoices},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the ViT's (and Depth Pro 2's "
          "focal-length estimator's) block projections -- q|k|v, the "
          "attention's output, the MLP's two -- on the int8 GEMM tiers; "
          "the patch embedding and the heads stay f16. Matrix cores only (M5 and "
          "later): elsewhere it does nothing. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs: 'accurate' (default) quantizes each "
          "f16 weight per call at groups of 64 (only projections 1024 or "
          "more deep: on S and B the attention's stay f16); 'fast' and "
          "'token' HOLD the projections int8 (about half their bytes) at a "
          "rotated group or per channel; 'token_plain' the same unrotated",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK on the matrix "
          "cores for every attention of 2048 query rows or more (Q and K "
          "per token, K smoothed by its mean): a picture's blocks from "
          "about 1.5 MP, a clip's or a cache's cross-frame blocks. Matrix "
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
  {.name = "metadata",
   .doc = "OPTIONAL: load-image's metadata, one a picture; its EXIF "
          "FocalLengthIn35mmFilm gives the focal length",
   .type = &typeid(FlexDataPayload), .tags = "image-metadata",
   .clock_group = 0},
  {.name = "model_config",
   .doc = "OPTIONAL: the model's own parameters from its family's "
          "model-config source (depth-pro2-model-config, "
          "depth-anything-3-model-config). Load-time: the "
          "first beat configures the model; a later beat that differs is "
          "reported and not applied. Unwired: the release's defaults",
   .type = &typeid(FlexDataPayload), .tags = "model-config",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "depth",
   .doc = "f32 [1, H, W]: each pixel's depth in metres (infinite where "
          "the model sees none, such as sky); the input's sideband with "
          "focal_length_px and depth_units (\"m\", or \"relative\" when no "
          "focal length is known)",
   .type = &typeid(TensorBeatPayload), .tags = "depth", .clock_group = 0},
  {.name = "inverse_depth",
   .doc = "f32 [1, H, W]: 1 / depth in 1/m, 0 at infinity",
   .type = &typeid(TensorBeatPayload), .tags = "depth", .clock_group = 0},
  {.name = "color",
   .doc = "u8 [3, H, W]: inverse depth through the Turbo colour map, far "
          "dark blue to near dark red, scaled to the picture (a video's "
          "first frame)",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
  {.name = "confidence",
   .doc = "f32 [1, H, W]: each pixel's confidence, higher surer, where "
          "the family gives one (Depth Anything 3); nothing otherwise",
   .type = &typeid(TensorBeatPayload), .tags = "depth", .clock_group = 0},
  {.name = "cameras",
   .doc = "vpipe.cameras/1 {views: [{width, height, intrinsics [9], "
          "extrinsics [16]}]}, one view a frame: the camera the family "
          "estimated (Depth Anything 3), K in the picture's pixels, "
          "world-to-camera row-major in OpenCV's axes, a video's world its "
          "first frame's camera, translations in the depth's units. A "
          "picture whose focal length is given (f_px, or EXIF) carries "
          "that camera instead: K = [f, 0, W/2; 0, f, H/2; 0, 0, 1], the "
          "identity world-to-camera (Depth Anything 3's any-view models "
          "are conditioned on it; the mono / metric models predict no "
          "camera). Nothing where there is no camera",
   .type = &typeid(FlexDataPayload), .tags = "cameras", .clock_group = 0},
  {.name = "sky",
   .doc = "f32 [1, H, W]: each pixel's sky score, sky at 0.3 or more, "
          "where the family gives one (Depth Anything 3's mono / metric "
          "models; their depth there is set to far, as the reference "
          "does); nothing otherwise",
   .type = &typeid(TensorBeatPayload), .tags = "depth", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "depth-estimate",
  .doc = "Depth: a picture's depth at its own size -- in metres (Depth "
         "Pro 2, its focal length from the caller, EXIF or the model's "
         "estimate) or in the model's own scale (Depth Anything 3, with "
         "each pixel's confidence). Single pictures, or a video read as "
         "one. The model is chosen by hf_dir and configured by its "
         "family's model-config source on the model_config iport.",
  .display_name = "Depth Estimate",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

// The reference's fpx_from_f35: a 35mm-equivalent focal length in pixels
// of a w x h picture.
double
fpx_from_f35_(double w, double h, double f_mm)
{
  return f_mm * std::sqrt(w * w + h * h) / std::sqrt(36.0 * 36.0 + 24.0 * 24.0);
}

double
exif_f35_(const FlexData& meta)
{
  if (!meta.is_object() || !meta.as_object().contains("exif")) {
    return 0.0;
  }
  const FlexData ex = meta.as_object().at("exif");
  if (!ex.is_object() ||
      !ex.as_object().contains("FocalLengthIn35mmFilm")) {
    return 0.0;
  }
  const FlexData v = ex.as_object().at("FocalLengthIn35mmFilm");
  return v.is_scalar() ? v.as_real(0.0) : 0.0;
}

std::unique_ptr<TensorBeatPayload>
plane_beat_(int h, int w, const FlexData& sb)
{
  auto t = std::make_unique<TensorBeatPayload>();
  t->dtype = TensorBeat::DType::F32;
  t->shape = {1, h, w};
  t->resize_contiguous((std::size_t)h * w);
  t->sideband = sb;
  return t;
}

}  // namespace

struct DepthEstimateStage::Model {
  std::string path;
  const depth::Family* fam = nullptr;
  depth::Plan plan;
  std::unique_ptr<depth::Runner> runner;
  std::unique_ptr<depth::Stream> stream;
};

DepthEstimateStage::DepthEstimateStage(const SessionContextIntf* s, std::string id,
                               std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<DepthEstimateStage>(s, std::move(id), std::move(ip),
                               std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  _f_px = (float)attr_real("f_px");
  _use_exif = attr_bool("use_exif");
  _mode = attr_str("mode");
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      fail_config(fmt("DepthEstimateStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
  if (_hf_dir.empty()) {
    fail_config(fmt("DepthEstimateStage('{}'): `hf_dir` must name the depth "
                    "model (Depth Pro 2 or Depth Anything 3)", this->id()));
    return;
  }
  if (_mode != "picture" && _mode != "video") {
    fail_config(fmt("DepthEstimateStage('{}'): mode '{}' is not one of "
                    "picture|video{}", this->id(), _mode,
                    _mode == "buffered" || _mode == "unbuffered"
                        ? std::string(" (buffered and unbuffered are Depth "
                                      "Pro 2's video_mode, on "
                                      "depth-pro2-model-config)")
                        : std::string()));
    return;
  }
  if (!(_f_px >= 0.0f)) {
    fail_config(fmt("DepthEstimateStage('{}'): f_px {} is negative", this->id(),
                    _f_px));
    return;
  }
}

DepthEstimateStage::~DepthEstimateStage() = default;

const StageSpec&
DepthEstimateStage::spec() const noexcept
{
  return kSpec;
}

bool
DepthEstimateStage::has_focal_model() const noexcept
{
  return _m && _m->runner && _m->runner->holdings().size() > 1;
}

bool
DepthEstimateStage::resolve_(std::string* path, const depth::Family** fam,
                             std::string* err) const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  *path = rm.dir.empty() ? _hf_dir : rm.dir;
  *fam = depth::family_for(*path);
  if (*fam != nullptr) { return true; }
  if (err != nullptr) {
    *err = "it is not a depth model of a family this stage runs (Depth Pro "
           "2: apple/DepthPro2-S, -B, -L or -H; Depth Anything 3: "
           "depth-anything/DA3-SMALL .. DA3-GIANT-1.1)";
  }
  return false;
}

bool
DepthEstimateStage::matrix_cores_() const
{
  auto* mc = session()->services()->metal_compute();
  return mc != nullptr && mc->supports_matrix_cores();
}

depth::Accel
DepthEstimateStage::accel_() const
{
  const bool mx = matrix_cores_();
  depth::Accel a;
  a.i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  a.autotune = _autotune;
  a.sage_attn = _sage_attn && mx;
  a.sage_pv8 = _sage_pv8 && mx;
  return a;
}

depth::Use
DepthEstimateStage::use_() const
{
  depth::Use u;
  u.video = video_();
  u.focal_given = _f_px > 0.0f;
  return u;
}

bool
DepthEstimateStage::plan_(depth::Plan* out, std::string* err) const
{
  std::string path;
  const depth::Family* fam = nullptr;
  if (!resolve_(&path, &fam, err)) { return false; }
  // A config of another family is not this model's: the defaults.
  const FlexData cfg =
      model_config::family_of(_model_cfg) == fam->tag() ? _model_cfg
                                                        : FlexData{};
  return fam->plan(session(), path, cfg, accel_(), use_(), out, err);
}

std::string
DepthEstimateStage::scratch_label_() const
{
  return fmt("depth-estimate:{}", this->id())();
}

std::uint64_t
DepthEstimateStage::run_bytes(int h, int w) const
{
  depth::Plan pl;
  const depth::Plan* p = &pl;
  if (_m) {
    p = &_m->plan;
  } else if (!plan_(&pl, nullptr)) {
    return 0;
  }
  if (!p->run_bytes) { return 0; }
  const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
  // The family's, and the output beats: depth, inverse depth, the colour
  // map and the confidence where the family gives one.
  return p->run_bytes(h, w) + hw * 4u * 2u + hw * 3u +
         (p->confidence ? hw * 4u : 0u) + (p->sky ? hw * 4u : 0u);
}

std::vector<ResourceClaim>
DepthEstimateStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  depth::Plan pl;
  if (!plan_(&pl, nullptr)) { return out; }
  for (const auto& [dir, bytes] : pl.weights) {
    for (auto& c : model_memory::weight_claims({dir})) {
      bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                       (std::int64_t)bytes);
      out.push_back(std::move(c));
    }
  }
  // At a launch the picture's size is not known: booked at 1920 x 1080,
  // revised at the first picture. Never at the last run's size.
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(), run_bytes(kPlanH, kPlanW), {})) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
DepthEstimateStage::declare_memory() const
{
  StageMemory m;
  if (_m && _m->runner) {
    for (const auto& [dir, bytes] : _m->runner->holdings()) {
      m.hold(dir, bytes);
    }
  } else {
    depth::Plan pl;
    if (!plan_(&pl, nullptr)) { return m; }
    for (const auto& [dir, bytes] : pl.weights) { m.hold(dir, bytes); }
  }
  m.scratch = _scratch_stated > 0 ? _scratch_stated
                                  : run_bytes(kPlanH, kPlanW);
  return m;
}

void
DepthEstimateStage::revise_scratch_(int h, int w)
{
  if (!_m || (h == _stated_h && w == _stated_w)) { return; }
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
DepthEstimateStage::fits_(int h, int w, std::string* why)
{
  auto* mc = session()->services()->metal_compute();
  const std::uint64_t run = run_bytes(h, w);
  if (mc == nullptr || run == 0) { return true; }
  const auto mb = mc->memory_budget();
  if (mb.recommended == 0) { return true; }      // the query unavailable
  // What the GPU's working set has left beside everything allocated, and
  // the RAM that can be had back, 5% kept from each.
  const std::size_t ws = genai::stream_gpu_working_set(mb.recommended);
  const std::size_t have = ws > mb.allocated ? ws - mb.allocated : 0;
  const std::size_t want = (std::size_t)((double)run / 0.95);
  const bool ws_ok = want <= have;
  const bool ph_ok = mb.available_physical == 0 ||
                     want <= mb.available_physical;
  if (ws_ok && ph_ok) { return true; }
  FlexData d = FlexData::make_object();
  auto o = d.as_object();
  o.insert("stage", FlexData::make_string(this->id()));
  o.insert("step", FlexData::make_string("depth"));
  o.insert("width", FlexData::make_uint((std::uint64_t)w));
  o.insert("height", FlexData::make_uint((std::uint64_t)h));
  o.insert("need", FlexData::make_uint(run));
  const std::size_t room =
      mb.available_physical == 0
          ? have
          : std::min(have, (std::size_t)mb.available_physical);
  o.insert("have", FlexData::make_uint(room));
  host_report(session(), "memory", std::move(d));
  // The working set is about linear in the area: what would fit, with a
  // tenth to spare.
  const double px = (double)h * (double)w;
  const double fit = 0.9 * px * (double)room / (double)want;
  *why = fmt("a {}x{} picture needs {:.1f} GB to predict where {:.1f} GB "
             "is left; shrink it first (image-resample fit shrink_to_grid, "
             "max_pixels about {:.0f})", w, h, run / 1073741824.0,
             room / 1073741824.0, fit)();
  return false;
}

bool
DepthEstimateStage::load_()
{
  if (_m && _m->runner) { return true; }
  auto m = std::make_unique<Model>();
  std::string err;
  if (!_p_err.empty()) {
    session()->error(fmt("DepthEstimateStage('{}'): the model config: {}",
                         this->id(), _p_err));
    return false;
  }
  if (!resolve_(&m->path, &m->fam, &err)) {
    session()->error(fmt("DepthEstimateStage('{}'): '{}': {}", this->id(),
                         _hf_dir, err));
    return false;
  }
  if (!_p_note.empty()) {
    session()->warn(fmt("DepthEstimateStage('{}'): {}", this->id(),
                        _p_note));
  }
  const FlexData cfg =
      model_config::family_of(_model_cfg) == m->fam->tag() ? _model_cfg
                                                           : FlexData{};
  if (!_model_cfg.is_null() && cfg.is_null()) {
    session()->warn(fmt("DepthEstimateStage('{}'): the model config is for "
                        "'{}', and this model is {} ('{}'); its keys are "
                        "not applied", this->id(),
                        model_config::family_of(_model_cfg),
                        m->fam->name(), m->fam->tag()));
  }
  if (!m->fam->plan(session(), m->path, cfg, accel_(), use_(), &m->plan,
                    &err)) {
    session()->error(fmt("DepthEstimateStage('{}'): '{}': {}", this->id(),
                         m->path, err));
    return false;
  }
  m->runner = m->fam->load(session(), m->path, cfg, accel_(), use_(), &err);
  if (!m->runner) {
    session()->error(fmt("DepthEstimateStage('{}'): '{}': {}", this->id(),
                         m->path, err));
    return false;
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    for (const auto& [dir, bytes] : m->runner->holdings()) {
      mgr->revise_declaration(dir, bytes);
    }
  }
  session()->info(fmt("DepthEstimateStage('{}'): {}; mode {}", this->id(),
                      m->runner->describe(), _mode));
  if (_i8_tier >= 0 && m->runner->i8_tier() < 0) {
    session()->info(fmt("DepthEstimateStage('{}'): i8_gemm asks for the matrix "
                        "cores' int8 pipe, which this GPU does not have; "
                        "the GEMMs stay f16", this->id()));
  }
  if (_sage_attn && m->runner->sage_mode() == 0) {
    session()->info(fmt("DepthEstimateStage('{}'): sage_attn asks for the "
                        "matrix cores' attention, which this GPU does not "
                        "have; attention stays f16", this->id()));
  }
  _m = std::move(m);
  ++_loads;
  return true;
}

void
DepthEstimateStage::release_()
{
  if (!_m) { return; }
  std::vector<std::string> dirs;
  if (_m->runner) {
    for (const auto& h : _m->runner->holdings()) { dirs.push_back(h.first); }
  }
  _m.reset();
  _sidebands.clear();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    for (const std::string& d : dirs) {
      mgr->drop_weights(d);
      mgr->revise_declaration(d, 0);
    }
    mgr->revise_scratch(scratch_label_(), 0);
  }
  _scratch_stated = 0;
  _stated_h = _stated_w = 0;
  revise_memory(StageMemory{});
}

Job
DepthEstimateStage::initialize(RuntimeContext& ctx)
{
  // A model config that is not a constant arrives with the first beat:
  // the model loads then.
  if (ctx.num_iports() > kModelCfgPort &&
      ctx.iport_connected(kModelCfgPort) && !_cfg_constant) {
    co_return;
  }
  load_();
  co_return;
}

void
DepthEstimateStage::reset_run_state()
{
  _emitted = 0;
  _next_tag = 0;
  _scale = 0.0f;
  _sidebands.clear();
  _scratch_stated = 0;
  _stated_h = _stated_w = 0;
  _warned_shape = false;
  if (_m) { _m->stream.reset(); }
  // The launch's constant model config (delivered before this reset);
  // else "no opinion" again.
  _cfg_constant = !_model_cfg_launch.is_null();
  take_model_config_(_model_cfg_launch);
  _model_cfg_launch = FlexData{};
  _cfg_taken = false;
  _cfg_warned = false;
}

void
DepthEstimateStage::apply_constant(unsigned iport, const FlexData& beat)
{
  if (iport != kModelCfgPort) { return; }
  // Planning sees it now (declare_resources: the estimator, the clip);
  // reset_run_state restores it, since it runs after this.
  _model_cfg_launch = beat;
  _cfg_constant = true;
  take_model_config_(beat);
}

void
DepthEstimateStage::take_model_config_(const FlexData& beat)
{
  _model_cfg = FlexData{};
  _p2 = DepthPro2Params{};
  _p_err.clear();
  _p_note.clear();
  if (beat.is_null()) { return; }
  const std::string fam = model_config::family_of(beat);
  const depth::Family* f = nullptr;
  for (const depth::Family* c : depth::families()) {
    if (fam == c->tag()) { f = c; }
  }
  if (f == nullptr) {
    _p_note = fmt("the model config is for '{}', a family depth-estimate "
                  "does not run; its keys are not applied", fam)();
    return;
  }
  std::string err;
  if (!f->check_config(beat, &err)) {
    _p_err = err;
    return;
  }
  _model_cfg = beat;
  if (fam == DepthPro2Params::kFamily) {
    std::string e;
    if (!DepthPro2Params::from_flex(beat, &_p2, &e)) {
      _p2 = DepthPro2Params{};
    }
  }
}

Job
DepthEstimateStage::drain_model_config_(RuntimeContext& ctx)
{
  if (ctx.num_iports() <= kModelCfgPort ||
      !ctx.iport_connected(kModelCfgPort)) {
    co_return;
  }
  // The first beat configures a model not yet loaded (one from a source
  // that is not a constant); with the model loaded it is the constant
  // already applied.
  if (!_cfg_taken) {
    _cfg_taken = true;
    auto b = co_await ctx.read(kModelCfgPort);
    const auto* fd = dynamic_cast<const FlexDataPayload*>(b.get());
    if (fd != nullptr && !_m) {
      take_model_config_(fd->data);
    } else if (fd != nullptr && fd->data.to_json() != _model_cfg.to_json() &&
               !_cfg_warned) {
      _cfg_warned = true;
      session()->warn(fmt("DepthEstimateStage('{}'): a model config beat "
                          "differs from the one the model loaded with; it "
                          "is load-time and is not applied", this->id()));
    }
    if (!_m) { load_(); }
  }
  // Later beats (a trigger-wired source): read so the source never
  // waits, reported once where they differ.
  while (ctx.backlog(kModelCfgPort) > 0) {
    auto b = co_await ctx.read(kModelCfgPort);
    if (!b) { break; }
    const auto* fd = dynamic_cast<const FlexDataPayload*>(b.get());
    if (fd != nullptr && fd->data.to_json() != _model_cfg.to_json() &&
        !_cfg_warned) {
      _cfg_warned = true;
      session()->warn(fmt("DepthEstimateStage('{}'): a model config beat "
                          "differs from the one the model loaded with; it "
                          "is load-time and is not applied", this->id()));
    }
  }
}

Job
DepthEstimateStage::emit_(RuntimeContext& ctx, depth::Prediction pr)
{
  const int h = _m->stream->h(), w = _m->stream->w();
  const std::size_t hw = (std::size_t)h * w;
  FlexData sb = FlexData::make_object();
  if (auto it = _sidebands.find(pr.tag); it != _sidebands.end()) {
    if (it->second.is_object()) { sb = std::move(it->second); }
    _sidebands.erase(it);
  }
  if (pr.extra.is_object()) {
    for (const auto& [k, v] : pr.extra.as_object()) {
      sb.as_object().insert_or_assign(k, v);
    }
  }
  const bool by_width =
      pr.kind == depth::Prediction::Kind::kInverseOverWidth;
  const float f_px = pr.f_px;
  const bool metric = by_width ? f_px > 0.0f : pr.units == "m";
  sb.as_object().insert_or_assign(
      "depth_units",
      FlexData::make_string(by_width ? (metric ? "m" : "relative")
                                     : pr.units));
  if (f_px > 0.0f) {
    sb.as_object().insert_or_assign("focal_length_px",
                                    FlexData::make_real((double)f_px));
  }
  // Depth Pro 2, as the reference: depth = f_px / (W inv) and the inverse
  // in 1/m = inv (W / f_px), in f32 (infinite and 0 where inv is 0);
  // without a focal length, 1 / inv and inv. A family that predicts depth:
  // the inverse 1 / depth.
  const std::vector<float>& pl = pr.plane;
  const float ws = by_width && metric ? (float)((double)w / (double)f_px)
                                      : 1.0f;
  const float fw = by_width && metric ? f_px / (float)w : 1.0f;
  auto inv_m = plane_beat_(h, w, sb);
  float* im = inv_m->as_f32();
  float hi = 0.0f;
  for (std::size_t i = 0; i < hw; ++i) {
    im[i] = by_width ? pl[i] * ws : (pl[i] > 0.0f ? 1.0f / pl[i] : 0.0f);
    hi = std::max(hi, im[i]);
  }
  if (_scale <= 0.0f || !video_()) {
    // The reference's color_scale, on the first frame.
    _scale = hi > 0.0f ? (float)((double)hi * (1.0 + kColorHeadroom))
                       : 1.0f;
  }
  if (ctx.has_consumers(0)) {
    auto d = plane_beat_(h, w, sb);
    float* dp = d->as_f32();
    for (std::size_t i = 0; i < hw; ++i) {
      if (!by_width) {
        dp[i] = pl[i] > 0.0f ? pl[i]
                             : std::numeric_limits<float>::infinity();
      } else {
        dp[i] = pl[i] > 0.0f ? fw / pl[i]
                             : std::numeric_limits<float>::infinity();
      }
    }
    co_await ctx.write(0, std::move(d));
  }
  std::unique_ptr<TensorBeatPayload> col;
  if (ctx.has_consumers(2)) {
    col = std::make_unique<TensorBeatPayload>();
    col->dtype = TensorBeat::DType::U8;
    col->shape = {3, h, w};
    col->resize_contiguous(3 * hw);
    col->sideband = sb;
    std::uint8_t* c = col->as_u8();
    const float k = (float)(256.0 / (double)_scale);
    for (std::size_t i = 0; i < hw; ++i) {
      const float v = std::min(std::max(im[i] * k, 0.0f), 255.0f);
      const std::uint8_t* rgb = kTurbo[(int)v];
      c[i] = rgb[0];
      c[hw + i] = rgb[1];
      c[2 * hw + i] = rgb[2];
    }
  }
  std::vector<float>().swap(pr.plane);
  std::unique_ptr<TensorBeatPayload> conf;
  if (ctx.num_oports() > 3 && ctx.has_consumers(3) &&
      pr.confidence.size() == hw) {
    conf = plane_beat_(h, w, sb);
    std::copy(pr.confidence.begin(), pr.confidence.end(), conf->as_f32());
  }
  std::vector<float>().swap(pr.confidence);
  if (ctx.has_consumers(1)) { co_await ctx.write(1, std::move(inv_m)); }
  inv_m.reset();
  if (col) { co_await ctx.write(2, std::move(col)); }
  col.reset();
  if (conf) { co_await ctx.write(3, std::move(conf)); }
  conf.reset();
  if (ctx.num_oports() > 5 && ctx.has_consumers(5) && pr.sky.size() == hw) {
    auto sk = plane_beat_(h, w, sb);
    std::copy(pr.sky.begin(), pr.sky.end(), sk->as_f32());
    std::vector<float>().swap(pr.sky);
    co_await ctx.write(5, std::move(sk));
  }
  std::vector<float>().swap(pr.sky);
  if (pr.camera && ctx.num_oports() > 4 && ctx.has_consumers(4)) {
    camera_record::Camera c;
    c.width = w;
    c.height = h;
    c.has_intrinsics = c.has_extrinsics = true;
    std::copy(pr.K.begin(), pr.K.end(), c.K);
    std::copy(pr.w2c.begin(), pr.w2c.end(), c.w2c);
    co_await ctx.write(4, std::make_unique<FlexDataPayload>(
                              camera_record::cameras_to_flex({c})));
  }
  ++_emitted;
}

Job
DepthEstimateStage::finish_stream_(RuntimeContext& ctx)
{
  if (!_m || !_m->stream) { co_return; }
  std::vector<depth::Prediction> out;
  std::string err;
  const bool ok = _m->stream->flush(&out, &err);
  for (auto& p : out) { co_await emit_(ctx, std::move(p)); }
  if (!ok && !ctx.stop_requested()) {
    session()->warn(fmt("DepthEstimateStage('{}'): {}; the video's last frames "
                        "are dropped", this->id(), err));
  }
  _m->stream.reset();
  _sidebands.clear();
  if (_m->runner) { _m->runner->release_scratch(); }
}

Job
DepthEstimateStage::process(RuntimeContext& ctx)
{
  co_await drain_model_config_(ctx);
  auto p = co_await ctx.read(0);
  if (!p) {
    co_await finish_stream_(ctx);
    release_();
    ctx.signal_done();
    co_return;
  }
  // The picture's metadata, paired one for one when wired.
  FlexData meta;
  if (ctx.iport_connected(1)) {
    if (auto mp = co_await ctx.read(1)) {
      if (const auto* fd = dynamic_cast<const FlexDataPayload*>(mp.get())) {
        meta = fd->data;
      }
    }
  }
  if (!_m || !_m->runner) { co_return; }  // its error was at launch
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
          "DepthEstimateStage('{}'): expected one planar RGB picture a beat -- "
          "[3, H, W] or [4, H, W], u8, f16 or f32; got {}; skipping",
          this->id(), tb != nullptr ? tb->describe() : p->describe()));
    }
    co_return;
  }
  const int h = (int)tb->shape[1], w = (int)tb->shape[2];
  // The focal length: the one given, else the EXIF's (a video: the first
  // frame's), else the estimator's.
  float f_px = _f_px;
  if (f_px <= 0.0f && _use_exif) {
    const double f35 = exif_f35_(meta);
    if (f35 > 0.0) { f_px = (float)fpx_from_f35_(w, h, f35); }
  }
  // A video of another size, or a picture: a new stream.
  if (_m->stream && (!video_() || _m->stream->h() != h ||
                     _m->stream->w() != w)) {
    co_await finish_stream_(ctx);
    _scale = 0.0f;
  }
  if (!_m->stream) { _m->stream = _m->runner->open(use_(), f_px); }
  if (h != _stated_h || w != _stated_w) {
    std::string why;
    if (!fits_(h, w, &why)) {
      session()->warn(fmt("DepthEstimateStage('{}'): {}; the picture is "
                          "dropped", this->id(), why));
      if (!video_()) { _m->stream.reset(); }
      co_return;
    }
  }
  revise_scratch_(h, w);
  depth::Frame fr;
  // A frame with padded rows (a decoder's line alignment) is copied packed
  // -- no larger than the f32 frame the plan books a clip holding.
  std::shared_ptr<AlignedVector<std::uint8_t>> packed;
  if (!tb->is_contiguous()) {
    packed = std::make_shared<AlignedVector<std::uint8_t>>(
        tb->materialize_contiguous());
  }
  fr.data = packed ? packed->data() : tb->as_u8();
  fr.kind = tb->dtype == TensorBeat::DType::U8    ? depth::Frame::Kind::kU8
            : tb->dtype == TensorBeat::DType::F16 ? depth::Frame::Kind::kF16
                                                  : depth::Frame::Kind::kF32;
  fr.tag = _next_tag++;
  _sidebands[fr.tag] = tb->sideband;
  // The frame is held as long as a clip may read it.
  if (packed) {
    p.reset();
    fr.keep = std::shared_ptr<const void>(std::move(packed));
  } else {
    fr.keep = std::shared_ptr<const void>(std::move(p));
  }
  std::vector<depth::Prediction> out;
  std::string err;
  bool ok = _m->stream->step(std::move(fr), h, w, &out, &err);
  if (ok && !video_()) { ok = _m->stream->flush(&out, &err); }
  for (auto& pr : out) { co_await emit_(ctx, std::move(pr)); }
  if (!video_()) {
    _m->stream.reset();
    _sidebands.clear();
  }
  if (!ok) {
    if (!ctx.stop_requested()) {
      session()->warn(fmt("DepthEstimateStage('{}'): {}; the frame is dropped",
                          this->id(), err));
    }
    _m->stream.reset();
    _sidebands.clear();
  }
}

VPIPE_REGISTER_STAGE(DepthEstimateStage)
VPIPE_REGISTER_SPEC(DepthEstimateStage, kSpec)

}  // namespace vpipe
