#include "stages/vision/depth-estimate-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/host-report.h"
#include "common/vpipe-format.h"
#include "generative-models/depth-pro-2/depth-pro2-stream.h"
#include "generative-models/depth-pro-2/metal-depth-pro2.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/stream-sizing.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory-host.h"
#include "stages/model-config-source.h"
#include "stages/model-memory.h"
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
using genai::DepthPro2Stream;
using genai::MetalDepthPro2;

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
   .doc = "the depth model: a models-DB key or the path of its folder. "
          "Depth Pro 2 today (apple/DepthPro2-S, -B, -L or -H: S the "
          "fastest, H the most accurate); its own parameters come from a "
          "depth-pro2-model-config source on the model_config iport",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "depth-pro2"},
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
          "at a time, its model config's video_mode, window and overlap), "
          "with one focal length",
   .def_str = "picture", .extra = kModeChoices},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the encoder's (and the focal-length "
          "estimator's) block projections -- q|k|v, the attention's "
          "output, the MLP's two -- on the int8 GEMM tiers; the patch "
          "embedding and the decoder stay f16. Matrix cores only (M5 and "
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
          "model-config source (depth-pro2-model-config). Load-time: the "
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
};
const StageSpec kSpec = {
  .type_name = "depth-estimate",
  .doc = "Metric depth: a picture's depth in metres at its own size, its "
         "focal length from the caller, EXIF or the model's estimate. "
         "Single pictures, or a video read as one. The model is chosen by "
         "hf_dir (Depth Pro 2 today) and configured by its family's "
         "model-config source on the model_config iport.",
  .display_name = "Depth Estimate",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

bool
is_focal_dir_(const std::string& d)
{
  MetalDepthPro2::Config c;
  std::string e;
  return !d.empty() && MetalDepthPro2::config_from_dir(d, &c, &e) &&
         c.kind == MetalDepthPro2::Config::Kind::kFocal;
}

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
  Dirs dirs;
  std::shared_ptr<genai::WeightSet> ws_d, ws_f;
  std::unique_ptr<MetalDepthPro2> depth, focal;
  std::unique_ptr<DepthPro2Stream> stream;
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
                    "model (apple/DepthPro2-S, -B, -L or -H)", this->id()));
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
  return _m && _m->focal != nullptr;
}

bool
DepthEstimateStage::dirs_(Dirs* out, std::string* err) const
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  out->depth = rm.dir.empty() ? _hf_dir : rm.dir;
  MetalDepthPro2::Config c;
  std::string e;
  if (!MetalDepthPro2::config_from_dir(out->depth, &c, &e)) {
    return fail(e);
  }
  if (c.kind != MetalDepthPro2::Config::Kind::kDepth) {
    return fail("it is the focal-length estimator: hf_dir names the depth "
                "model (apple/DepthPro2-S, -B, -L or -H), the model "
                "config's focal_dir the estimator");
  }
  out->focal.clear();
  // Given a focal length, the estimator is never asked.
  if (_p.focal_dir == "none" || _f_px > 0.0f) { return true; }
  if (_p.focal_dir != "auto") {
    const ResolvedModel fm = resolve_model(session(), _p.focal_dir);
    out->focal = fm.dir.empty() ? _p.focal_dir : fm.dir;
    if (!is_focal_dir_(out->focal)) {
      return fail(fmt("focal_dir '{}' is not the Depth Pro 2 focal-length "
                      "estimator (apple/DepthPro2-focal)", _p.focal_dir)());
    }
    return true;
  }
  // "auto": beside the depth model, else the models-DB's.
  const std::string beside =
      (fs::path(out->depth).parent_path() / "DepthPro2-focal").string();
  if (is_focal_dir_(beside)) {
    out->focal = beside;
    return true;
  }
  const ResolvedModel fm = resolve_model(session(), "apple/DepthPro2-focal");
  if (!fm.dir.empty() && is_focal_dir_(fm.dir)) { out->focal = fm.dir; }
  return true;
}

bool
DepthEstimateStage::matrix_cores_() const
{
  auto* mc = session()->services()->metal_compute();
  return mc != nullptr && mc->supports_matrix_cores();
}

void
DepthEstimateStage::accel_(MetalDepthPro2::Config* c) const
{
  const bool mx = matrix_cores_();
  c->i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  c->autotune = _autotune;
  c->sage_attn = _sage_attn && mx;
  c->sage_pv8 = _sage_pv8 && mx;
}

std::string
DepthEstimateStage::scratch_label_() const
{
  return fmt("depth-estimate:{}", this->id())();
}

int
DepthEstimateStage::clip_frames_() const
{
  return buffered_() ? _p.window : 1;
}

std::uint64_t
DepthEstimateStage::run_bytes(int h, int w) const
{
  Dirs d;
  if (!dirs_(&d, nullptr)) { return 0; }
  MetalDepthPro2::Config cd, cf;
  std::string e;
  if (!MetalDepthPro2::config_from_dir(d.depth, &cd, &e)) { return 0; }
  accel_(&cd);
  const bool cached = cached_();
  const int F = clip_frames_();
  const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
  std::uint64_t b = MetalDepthPro2::scratch_bytes(cd, F, h, w, cached,
                                                  _p.window);
  // The estimator reads every clip until its focal length settles.
  if (!d.focal.empty() && MetalDepthPro2::config_from_dir(d.focal, &cf, &e)) {
    accel_(&cf);
    b += MetalDepthPro2::scratch_bytes(cf, F, h, w);
  }
  // The host: the frames a clip holds past their beat (f32 at most), the
  // forward's predictions and those held for the next cross-fade, and the
  // three output beats.
  const std::uint64_t held = buffered_() ? (std::uint64_t)_p.window : 1u;
  b += held * 3u * hw * 4u;
  b += (std::uint64_t)F * hw * 4u + held * hw * 4u;
  b += hw * 4u * 2u + hw * 3u;
  return b;
}

std::vector<ResourceClaim>
DepthEstimateStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  Dirs d;
  if (!dirs_(&d, nullptr)) { return out; }
  std::vector<std::string> dirs = {d.depth};
  if (!d.focal.empty()) { dirs.push_back(d.focal); }
  for (const std::string& dir : dirs) {
    for (auto& c : model_memory::weight_claims({dir})) {
      bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                       (std::int64_t)MetalDepthPro2::weight_bytes(
                           dir, held_tier_()));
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
  Dirs d;
  if (!dirs_(&d, nullptr)) { return m; }
  m.hold(d.depth, _m && _m->depth
                      ? _m->depth->held_bytes()
                      : MetalDepthPro2::weight_bytes(d.depth, held_tier_()));
  if (!d.focal.empty()) {
    m.hold(d.focal, _m && _m->focal ? _m->focal->held_bytes()
                                    : MetalDepthPro2::weight_bytes(
                                          d.focal, held_tier_()));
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
  if (_m && _m->depth) { return true; }
  auto m = std::make_unique<Model>();
  std::string err;
  if (!_p_err.empty()) {
    session()->error(fmt("DepthEstimateStage('{}'): the model config: {}",
                         this->id(), _p_err));
    return false;
  }
  if (!_p_note.empty()) {
    session()->warn(fmt("DepthEstimateStage('{}'): {}", this->id(),
                        _p_note));
  }
  if (!dirs_(&m->dirs, &err)) {
    session()->error(fmt("DepthEstimateStage('{}'): '{}': {}", this->id(),
                         _hf_dir, err));
    return false;
  }
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) {
    session()->error(fmt("DepthEstimateStage('{}'): no metal-compute backend",
                         this->id()));
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto open = [&](const std::string& dir,
                  std::shared_ptr<genai::WeightSet>* ws)
      -> std::unique_ptr<MetalDepthPro2> {
    MetalDepthPro2::Config c;
    if (!MetalDepthPro2::config_from_dir(dir, &c, &err)) { return nullptr; }
    accel_(&c);
    *ws = genai::open_weight_set(dir, session());
    if (!*ws) {
      err = "cannot open its weights";
      return nullptr;
    }
    return MetalDepthPro2::load(*ws, mc, c, &err);
  };
  m->depth = open(m->dirs.depth, &m->ws_d);
  if (!m->depth) {
    session()->error(fmt("DepthEstimateStage('{}'): '{}': {}", this->id(),
                         m->dirs.depth, err));
    return false;
  }
  if (!m->dirs.focal.empty()) {
    m->focal = open(m->dirs.focal, &m->ws_f);
    if (!m->focal) {
      session()->error(fmt("DepthEstimateStage('{}'): '{}': {}", this->id(),
                           m->dirs.focal, err));
      return false;
    }
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(m->dirs.depth, m->depth->held_bytes());
    if (m->focal) {
      mgr->revise_declaration(m->dirs.focal, m->focal->held_bytes());
    }
  }
  const auto& c = m->depth->config();
  static const char* const kTierName[] = {"accurate", "fast", "token",
                                          "token_plain"};
  const int tier = m->depth->i8_tier();
  const std::string accel =
      (tier >= 0 ? fmt(", block projections int8 ({})",
                       kTierName[tier])()
                 : std::string()) +
      (m->depth->sage_mode() == 2   ? ", attention int8 (QK and P*V)"
       : m->depth->sage_mode() == 1 ? ", attention int8 (QK)"
                                    : "");
  session()->info(fmt(
      "DepthEstimateStage('{}'): Depth Pro 2 {} loaded in {:.1f} s -- {} blocks "
      "x {} ({} MB held), {}{}; the focal length {}; mode {}{}", this->id(),
      c.preset.empty() ? std::string("") : c.preset,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      c.depth, c.dim, m->depth->held_bytes() >> 20,
      m->depth->uses_matrix_cores() ? "on the matrix cores"
                                    : "on the steel tiles",
      accel,
      _f_px > 0.0f ? fmt("given ({} px)", _f_px)()
      : m->focal   ? std::string("from EXIF, else estimated")
                   : std::string("from EXIF, else unknown (no estimator: "
                                 "depth relative)"),
      _mode,
      !video_()     ? std::string()
      : buffered_() ? fmt(" (clips of {} overlapping {})", _p.window,
                          _p.overlap)()
                    : fmt(" (a cache of {})", _p.window)()));
  if (_i8_tier >= 0 && tier < 0) {
    session()->info(fmt("DepthEstimateStage('{}'): i8_gemm asks for the matrix "
                        "cores' int8 pipe, which this GPU does not have; "
                        "the GEMMs stay f16", this->id()));
  }
  if (_sage_attn && m->depth->sage_mode() == 0) {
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
  const Dirs d = _m->dirs;
  _m.reset();
  _sidebands.clear();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->drop_weights(d.depth);
    mgr->revise_declaration(d.depth, 0);
    if (!d.focal.empty()) {
      mgr->drop_weights(d.focal);
      mgr->revise_declaration(d.focal, 0);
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
  _model_cfg = beat;
  _p = DepthPro2Params{};
  _p_err.clear();
  _p_note.clear();
  if (beat.is_null()) { return; }
  const std::string fam = model_config::family_of(beat);
  if (!fam.empty() && fam != DepthPro2Params::kFamily) {
    _p_note = fmt("the model config is for '{}', and this model is Depth "
                  "Pro 2 ('{}'); its keys are not applied", fam,
                  DepthPro2Params::kFamily)();
    return;
  }
  if (!DepthPro2Params::from_flex(beat, &_p, &_p_err)) {
    _p = DepthPro2Params{};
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
DepthEstimateStage::emit_(RuntimeContext& ctx, std::vector<float> inv,
                      float f_px, std::uint64_t tag)
{
  const int h = _m->stream->h(), w = _m->stream->w();
  const std::size_t hw = (std::size_t)h * w;
  FlexData sb = FlexData::make_object();
  if (auto it = _sidebands.find(tag); it != _sidebands.end()) {
    if (it->second.is_object()) { sb = std::move(it->second); }
    _sidebands.erase(it);
  }
  const bool metric = f_px > 0.0f;
  sb.as_object().insert_or_assign(
      "depth_units", FlexData::make_string(metric ? "m" : "relative"));
  if (metric) {
    sb.as_object().insert_or_assign("focal_length_px",
                                    FlexData::make_real((double)f_px));
  }
  // As the reference: depth = f_px / (W inv) and the inverse in 1/m =
  // inv (W / f_px), in f32 (infinite and 0 where inv is 0). Without a
  // focal length, 1 / inv and inv.
  const float ws = metric ? (float)((double)w / (double)f_px) : 1.0f;
  const float fw = metric ? f_px / (float)w : 1.0f;
  auto inv_m = plane_beat_(h, w, sb);
  float* im = inv_m->as_f32();
  float hi = 0.0f;
  for (std::size_t i = 0; i < hw; ++i) {
    im[i] = inv[i] * ws;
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
      dp[i] = inv[i] > 0.0f ? fw / inv[i]
                            : std::numeric_limits<float>::infinity();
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
  std::vector<float>().swap(inv);
  if (ctx.has_consumers(1)) { co_await ctx.write(1, std::move(inv_m)); }
  inv_m.reset();
  if (col) { co_await ctx.write(2, std::move(col)); }
  ++_emitted;
}

Job
DepthEstimateStage::finish_stream_(RuntimeContext& ctx)
{
  if (!_m || !_m->stream) { co_return; }
  std::vector<DepthPro2Stream::Prediction> out;
  std::string err;
  const bool ok = _m->stream->flush(&out, &err);
  for (auto& p : out) {
    co_await emit_(ctx, std::move(p.inv), p.f_px, p.tag);
  }
  if (!ok && !ctx.stop_requested()) {
    session()->warn(fmt("DepthEstimateStage('{}'): {}; the video's last frames "
                        "are dropped", this->id(), err));
  }
  _m->stream.reset();
  _sidebands.clear();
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
  if (!_m || !_m->depth) { co_return; }    // its error was at launch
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
  if (!_m->stream) {
    const bool picture = !video_();
    _m->stream = std::make_unique<DepthPro2Stream>(
        _m->depth.get(), _m->focal.get(), picture ? 1 : _p.window,
        picture ? 0 : _p.overlap, f_px, picture || _p.buffered);
  }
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
  DepthPro2Stream::Frame fr;
  // A frame with padded rows (a decoder's line alignment) is copied packed
  // -- no larger than the f32 frame the plan books a clip holding.
  std::shared_ptr<AlignedVector<std::uint8_t>> packed;
  if (!tb->is_contiguous()) {
    packed = std::make_shared<AlignedVector<std::uint8_t>>(
        tb->materialize_contiguous());
  }
  fr.pic.data = packed ? packed->data() : tb->as_u8();
  fr.pic.kind = tb->dtype == TensorBeat::DType::U8
                    ? MetalDepthPro2::Picture::Kind::kU8
                : tb->dtype == TensorBeat::DType::F16
                    ? MetalDepthPro2::Picture::Kind::kF16
                    : MetalDepthPro2::Picture::Kind::kF32;
  fr.tag = _next_tag++;
  _sidebands[fr.tag] = tb->sideband;
  // The frame is held as long as a clip may read it.
  if (packed) {
    p.reset();
    fr.keep = std::shared_ptr<const void>(std::move(packed));
  } else {
    fr.keep = std::shared_ptr<const void>(std::move(p));
  }
  std::vector<DepthPro2Stream::Prediction> out;
  std::string err;
  bool ok = _m->stream->step(std::move(fr), h, w, &out, &err);
  if (ok && !video_()) { ok = _m->stream->flush(&out, &err); }
  for (auto& pr : out) {
    co_await emit_(ctx, std::move(pr.inv), pr.f_px, pr.tag);
  }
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
