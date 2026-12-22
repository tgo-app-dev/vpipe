#include "stages/gaussians/generate-gaussians-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/host-report.h"
#include "common/perf-flops.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/stream-sizing.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/gaussians/gaussians-format.h"
#include "stages/model-config-source.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

constexpr unsigned kMaskPort = 1;
constexpr unsigned kCamerasPort = 2;
constexpr unsigned kModelCfgPort = 3;

// Booked until the first picture says.
constexpr int kPlanH = 1024, kPlanW = 1024;

constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr SpecExtra kSeedSequence[] = {
  {spec_key::kChoices, "increment,keep,randomize"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the model: a models-DB key or the path of its folder: "
          "TripoSplat (VAST-AI/TripoSplat), a Depth Anything 3 Giant "
          "(depth-anything/DA3-GIANT-1.1) or NoPo4D (bralani01/nopo4d: "
          "moving 4-D Gaussians from unposed cameras' videos). Its own "
          "parameters come from its family's model-config source "
          "(triposplat-model-config, depth-anything-3-model-config, "
          "nopo4d-model-config) on the model_config iport",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "triposplat,depth-anything-3,nopo4d"},
  {.key = "seed", .type = ConfigType::Int, .required = false,
   .doc = "the noise's seed (TripoSplat: torch's CPU generator, drawn as "
          "the reference draws it): one picture and seed make one cloud",
   .def_int = 42},
  {.key = "seed_sequence", .type = ConfigType::String, .required = false,
   .doc = "the seed of each cloud when a run makes several (a picture a "
          "beat): \"increment\" (default) `seed`, `seed`+1, ...; \"keep\" "
          "`seed` for every one; \"randomize\" a seed from the clock each "
          "time, logged",
   .def_str = "increment", .extra = kSeedSequence},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the flow model's and the decoder's "
          "block projections on the int8 GEMM tiers. Matrix cores only "
          "(M5 and later): elsewhere it does nothing. Env VPIPE_I8_GEMM "
          "overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs: 'accurate' (default) quantizes each "
          "f16 weight per call at groups of 64; 'fast' and 'token' HOLD "
          "the projections int8 at a rotated group or per channel; "
          "'token_plain' the same unrotated",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK where a "
          "family takes it. Matrix cores only",
   .def_bool = false},
  {.key = "sage_pv8", .type = ConfigType::Bool, .required = false,
   .doc = "with sage_attn: the P*V in int8 too", .def_bool = false},
  {.key = "autotune", .type = ConfigType::Bool, .required = false,
   .doc = "whether the int8 accurate tier's split-K tuner MEASURES: false "
          "takes the choice believed fastest, timing nothing, so a run "
          "repeats bit for bit. Default true",
   .def_bool = true},
};

const PortSpec kIports[] = {
  {.name = "image",
   .doc = "a picture a beat, planar [C, H, W] (C 3 or 4: RGBA's alpha "
          "cuts the object out), or several views [V, C, H, W]; u8, or "
          "f16 / f32 in [0, 1]",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
  {.name = "mask",
   .doc = "OPTIONAL: the object's mask beside the picture, [1, H, W] or "
          "[H, W] (a view each: [V, 1, H, W]), u8 or f16 / f32 in [0, 1]; "
          "it becomes the picture's alpha",
   .type = &typeid(TensorBeatPayload), .tags = "mask", .clock_group = 0},
  {.name = "cameras",
   .doc = "OPTIONAL: each view's camera, vpipe.cameras/1 {views: [{width, "
          "height, intrinsics [9], extrinsics [16]}]} (OpenCV's "
          "conventions), for a family that reads them",
   .type = &typeid(FlexDataPayload), .tags = "cameras", .clock_group = 0},
  {.name = "model_config",
   .doc = "OPTIONAL: the model's own parameters from its family's "
          "model-config source (triposplat-model-config, "
          "depth-anything-3-model-config). Load-time: the "
          "first beat configures the model; a later beat that differs is "
          "reported and not applied. Unwired: the release's defaults",
   .type = &typeid(FlexDataPayload), .tags = "model-config",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "gaussians",
   .doc = "a cloud of 3-D Gaussians, vpipe.gaussians/1 (a tensor list: "
          "positions, scales, rotations, opacities, sh; glTF's frame), for "
          "save-gaussians",
   .type = &typeid(TensorListPayload), .tags = "gaussians",
   .clock_group = 0},
  {.name = "cameras",
   .doc = "vpipe.cameras/1: the cameras the model used or estimated",
   .type = &typeid(FlexDataPayload), .tags = "cameras", .clock_group = 0},
  {.name = "prepared",
   .doc = "u8 [3, h, w] (several views: [V, 3, h, w]): what the model "
          "looked at (TripoSplat: the object's crop on black; Depth "
          "Anything 3: each view resized to its process_res)",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "generate-gaussians",
  .doc = "3-D Gaussians from pictures: a cloud of 3-D Gaussian splats "
         "(save-gaussians writes PLY / .splat) from one cut-out picture "
         "(TripoSplat) or several views of a scene, with or without their "
         "cameras (Depth Anything 3's Giants: a Gaussian a pixel), or a "
         "moving scene from unposed cameras' frames (NoPo4D: 4-D "
         "Gaussians, each with its time and motion). The "
         "model is chosen by hf_dir and configured "
         "by its family's model-config source on the model_config iport.",
  .display_name = "Generate Gaussians",
  .category = StageCategory::Visual,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

// One element of a picture as a byte (floats in [0, 1] rounded).
inline std::uint8_t
byte_at_(const TensorBeat& t, const void* raw, std::size_t i)
{
  switch (t.dtype) {
  case TensorBeat::DType::U8: return ((const std::uint8_t*)raw)[i];
  case TensorBeat::DType::F32: {
    const float v = ((const float*)raw)[i] * 255.0f;
    return (std::uint8_t)std::lrintf(std::clamp(v, 0.0f, 255.0f));
  }
  case TensorBeat::DType::F16: {
    const float v = (float)((const _Float16*)raw)[i] * 255.0f;
    return (std::uint8_t)std::lrintf(std::clamp(v, 0.0f, 255.0f));
  }
  default: return 0;
  }
}

bool
picture_type_(const TensorBeat& t)
{
  return t.dtype == TensorBeat::DType::U8 ||
         t.dtype == TensorBeat::DType::F32 ||
         t.dtype == TensorBeat::DType::F16;
}

}  // namespace

GenerateGaussiansStage::GenerateGaussiansStage(const SessionContextIntf* s,
                                               std::string id,
                                               std::vector<InEdge> ip,
                                               FlexData cfg)
  : TypedStage<GenerateGaussiansStage>(s, std::move(id), std::move(ip),
                                       std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  _seed = (std::uint64_t)attr_int("seed");
  _seed_sequence = attr_str("seed_sequence");
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      fail_config(fmt("GenerateGaussiansStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
  if (_seed_sequence != "increment" && _seed_sequence != "keep" &&
      _seed_sequence != "randomize") {
    fail_config(fmt("GenerateGaussiansStage('{}'): seed_sequence '{}' is "
                    "not increment, keep or randomize", this->id(),
                    _seed_sequence));
    return;
  }
  if (_hf_dir.empty()) {
    fail_config(fmt("GenerateGaussiansStage('{}'): `hf_dir` must name the "
                    "model (VAST-AI/TripoSplat, ...)", this->id()));
  }
}

GenerateGaussiansStage::~GenerateGaussiansStage() = default;

const StageSpec&
GenerateGaussiansStage::spec() const noexcept
{
  return kSpec;
}

std::string
GenerateGaussiansStage::path_() const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  return rm.dir.empty() ? _hf_dir : rm.dir;
}

std::string
GenerateGaussiansStage::scratch_label_() const
{
  return fmt("generate-gaussians:{}", this->id())();
}

FlexData
GenerateGaussiansStage::cfg_() const
{
  return _p_note.empty() ? _model_cfg : FlexData{};
}

gaussians::Accel
GenerateGaussiansStage::accel_() const
{
  auto* mc = session()->services()->metal_compute();
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  gaussians::Accel a;
  a.i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  a.autotune = _autotune;
  a.sage_attn = _sage_attn && mx;
  a.sage_pv8 = _sage_pv8 && mx;
  return a;
}

bool
GenerateGaussiansStage::plan_(gaussians::Plan* out, std::string* err) const
{
  const std::string path = path_();
  const gaussians::Family* f = gaussians::family_for(path);
  if (f == nullptr) {
    if (err != nullptr) {
      *err = "no Gaussians family knows this checkpoint (TripoSplat)";
    }
    return false;
  }
  return f->plan(path, cfg_(), accel_(), out, err);
}

std::uint64_t
GenerateGaussiansStage::run_bytes(int views, int h, int w) const
{
  gaussians::Plan p;
  if (!plan_(&p, nullptr) || !p.run_bytes) { return 0; }
  // The stage's: the views as planar RGBA bytes, and the record it emits
  // (counted inside the family's run as the Gaussians it assembles, then
  // moved into the beat).
  const std::uint64_t px =
      (std::uint64_t)std::max(views, 1) * (std::uint64_t)h * w;
  return p.run_bytes(views, h, w) + px * 4u;
}

std::vector<ResourceClaim>
GenerateGaussiansStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  gaussians::Plan p;
  if (!plan_(&p, nullptr)) { return out; }
  for (const auto& [file, held] : p.weights) {
    for (auto& c : model_memory::weight_claims({file})) {
      bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                       (std::int64_t)held);
      out.push_back(std::move(c));
    }
  }
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(), run_bytes(p.launch_views, kPlanH, kPlanW),
           {})) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
GenerateGaussiansStage::declare_memory() const
{
  StageMemory m;
  if (_runner) {
    for (const auto& [file, held] : _runner->holdings()) {
      m.hold(file, held);
    }
  }
  if (_runner && _scratch_stated > 0) {
    m.scratch = _scratch_stated;
    return m;
  }
  gaussians::Plan p;
  if (!plan_(&p, nullptr)) { return m; }
  if (!_runner) {
    for (const auto& [file, held] : p.weights) { m.hold(file, held); }
  }
  m.scratch = _scratch_stated > 0
                  ? _scratch_stated
                  : run_bytes(p.launch_views, kPlanH, kPlanW);
  return m;
}

void
GenerateGaussiansStage::revise_scratch_(int v, int h, int w)
{
  if (!_runner || (v == _stated_v && h == _stated_h && w == _stated_w)) {
    return;
  }
  _stated_v = v;
  _stated_h = h;
  _stated_w = w;
  const std::uint64_t bytes = run_bytes(v, h, w);
  if (bytes == 0 || bytes == _scratch_stated) { return; }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(scratch_label_(), bytes);
  }
  revise_memory(declare_memory());
}

bool
GenerateGaussiansStage::fits_(int v, int h, int w, std::string* why)
{
  auto* mc = session()->services()->metal_compute();
  const std::uint64_t run = run_bytes(v, h, w);
  if (mc == nullptr || run == 0) { return true; }
  const auto mb = mc->memory_budget();
  if (mb.recommended == 0) { return true; }
  // This stage's own booking is already allocated where it ran before.
  const std::size_t ws = genai::stream_gpu_working_set(mb.recommended);
  const std::size_t mine = (std::size_t)_scratch_stated;
  const std::size_t used = mb.allocated > mine ? mb.allocated - mine : 0;
  const std::size_t have = ws > used ? ws - used : 0;
  const std::size_t want = (std::size_t)((double)run / 0.95);
  const bool ws_ok = want <= have;
  const bool ph_ok = mb.available_physical == 0 ||
                     want <= mb.available_physical + mine;
  if (ws_ok && ph_ok) { return true; }
  const std::size_t room =
      mb.available_physical == 0
          ? have
          : std::min(have, (std::size_t)mb.available_physical + mine);
  FlexData d = FlexData::make_object();
  auto o = d.as_object();
  o.insert("stage", FlexData::make_string(this->id()));
  o.insert("step", FlexData::make_string("gaussians"));
  o.insert("width", FlexData::make_uint((std::uint64_t)w));
  o.insert("height", FlexData::make_uint((std::uint64_t)h));
  o.insert("need", FlexData::make_uint(run));
  o.insert("have", FlexData::make_uint(room));
  host_report(session(), "memory", std::move(d));
  *why = fmt("{} view(s) of {}x{} need {:.1f} GB where {:.1f} GB is left",
             v, w, h, run / 1073741824.0, room / 1073741824.0)();
  return false;
}

bool
GenerateGaussiansStage::load_()
{
  if (_runner) { return true; }
  if (!_p_err.empty()) {
    session()->error(fmt("GenerateGaussiansStage('{}'): the model config: "
                         "{}", this->id(), _p_err));
    return false;
  }
  if (!_p_note.empty()) {
    session()->warn(fmt("GenerateGaussiansStage('{}'): {}", this->id(),
                        _p_note));
  }
  const std::string path = path_();
  _family = gaussians::family_for(path);
  if (_family == nullptr) {
    session()->error(fmt("GenerateGaussiansStage('{}'): '{}' is no model "
                         "this stage knows (TripoSplat: "
                         "VAST-AI/TripoSplat)", this->id(), _hf_dir));
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  auto r = _family->load(session(), path, cfg_(), accel_(), &err);
  if (!r) {
    session()->error(fmt("GenerateGaussiansStage('{}'): '{}': {}",
                         this->id(), path, err));
    return false;
  }
  _held.clear();
  auto* mgr = session()->services()->generative_model_manager();
  for (const auto& [file, held] : r->holdings()) {
    if (mgr != nullptr) { mgr->revise_declaration(file, held); }
    _held.push_back(file);
  }
  session()->info(fmt(
      "GenerateGaussiansStage('{}'): {}; loaded in {:.1f} s", this->id(),
      r->describe(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count()));
  const gaussians::Accel a = accel_();
  if (_i8_tier >= 0 && a.i8_tier < 0) {
    session()->info(fmt("GenerateGaussiansStage('{}'): i8_gemm asks for "
                        "the matrix cores' int8 pipe, which this GPU does "
                        "not have; the GEMMs stay f16", this->id()));
  }
  if (_sage_attn) {
    session()->info(fmt("GenerateGaussiansStage('{}'): sage_attn: {} does "
                        "not take it; its attention stays f16", this->id(),
                        _family->name()));
  }
  _runner = std::move(r);
  ++_loads;
  return true;
}

void
GenerateGaussiansStage::release_()
{
  if (!_runner) { return; }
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
  _stated_v = _stated_h = _stated_w = 0;
  revise_memory(StageMemory{});
}

Job
GenerateGaussiansStage::initialize(RuntimeContext& ctx)
{
  if (ctx.num_iports() > kModelCfgPort &&
      ctx.iport_connected(kModelCfgPort) && !_cfg_constant) {
    co_return;
  }
  load_();
  co_return;
}

void
GenerateGaussiansStage::reset_run_state()
{
  _emitted = 0;
  _generation = 0;
  _scratch_stated = 0;
  _stated_v = _stated_h = _stated_w = 0;
  _warned_shape = false;
  _warned_cams = false;
  // The launch's constant model config (delivered before this reset).
  _cfg_constant = !_model_cfg_launch.is_null();
  take_model_config_(_model_cfg_launch);
  _model_cfg_launch = FlexData{};
  _cfg_taken = false;
  _cfg_warned = false;
}

void
GenerateGaussiansStage::apply_constant(unsigned iport, const FlexData& beat)
{
  if (iport != kModelCfgPort) { return; }
  _model_cfg_launch = beat;
  _cfg_constant = true;
  take_model_config_(beat);
}

void
GenerateGaussiansStage::take_model_config_(const FlexData& beat)
{
  _model_cfg = beat;
  _p_err.clear();
  _p_note.clear();
  if (beat.is_null()) { return; }
  const gaussians::Family* f = gaussians::family_for(path_());
  if (f == nullptr) { return; }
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
GenerateGaussiansStage::drain_model_config_(RuntimeContext& ctx)
{
  if (ctx.num_iports() <= kModelCfgPort ||
      !ctx.iport_connected(kModelCfgPort)) {
    co_return;
  }
  auto differs = [&](const FlexData& d) {
    if (d.to_json() != _model_cfg.to_json() && !_cfg_warned) {
      _cfg_warned = true;
      session()->warn(fmt("GenerateGaussiansStage('{}'): a model config "
                          "beat differs from the one the model loaded "
                          "with; it is load-time and is not applied",
                          this->id()));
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

Job
GenerateGaussiansStage::process(RuntimeContext& ctx)
{
  co_await drain_model_config_(ctx);
  auto p = co_await ctx.read(0);
  if (!p) {
    release_();
    ctx.signal_done();
    co_return;
  }
  // The picture's mask and cameras, paired one for one where wired.
  std::unique_ptr<BeatPayloadIntf> mp;
  FlexData cams_in;
  if (ctx.iport_connected(kMaskPort)) { mp = co_await ctx.read(kMaskPort); }
  if (ctx.iport_connected(kCamerasPort)) {
    if (auto cb = co_await ctx.read(kCamerasPort)) {
      if (const auto* fd = dynamic_cast<const FlexDataPayload*>(cb.get())) {
        cams_in = fd->data;
      }
    }
  }
  if (!_runner) { co_return; }   // its error was at launch
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(p.get());
  const bool multi = tb != nullptr && tb->shape.size() == 4;
  const std::size_t o = multi ? 1 : 0;
  if (tb == nullptr || (tb->shape.size() != 3 && !multi) ||
      !picture_type_(*tb) ||
      (tb->shape[o] != 3 && tb->shape[o] != 4) || tb->shape[o + 1] <= 0 ||
      tb->shape[o + 2] <= 0 || (multi && tb->shape[0] <= 0)) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt(
          "GenerateGaussiansStage('{}'): expected a planar picture "
          "[3|4, H, W] or views [V, 3|4, H, W], u8, f16 or f32; got {}; "
          "skipping", this->id(),
          tb != nullptr ? tb->describe() : p->describe()));
    }
    co_return;
  }
  const int V = multi ? (int)tb->shape[0] : 1;
  const int C = (int)tb->shape[o];
  const int h = (int)tb->shape[o + 1], w = (int)tb->shape[o + 2];
  const std::size_t hw = (std::size_t)h * (std::size_t)w;
  const gaussians::Requirements req = _family->requirements(cfg_());
  if (V < req.min_views || V > req.max_views) {
    session()->warn(fmt("GenerateGaussiansStage('{}'): {} takes {} .. {} "
                        "view(s), got {}; skipping", this->id(),
                        _family->name(), req.min_views, req.max_views, V));
    co_return;
  }
  // The mask: [1, H, W], [H, W] or [V, 1, H, W], at the picture's size.
  const auto* mk = dynamic_cast<const TensorBeatPayload*>(mp.get());
  if (mk != nullptr) {
    const auto& s = mk->shape;
    const bool ok =
        picture_type_(*mk) &&
        ((s.size() == 2 && V == 1 && s[0] == h && s[1] == w) ||
         (s.size() == 3 && V == 1 && s[0] == 1 && s[1] == h && s[2] == w) ||
         (s.size() == 4 && s[0] == V && s[1] == 1 && s[2] == h &&
          s[3] == w));
    if (!ok) {
      session()->warn(fmt("GenerateGaussiansStage('{}'): the mask {} is "
                          "not the picture's size ({} view(s) of {}x{}); "
                          "skipping", this->id(), mk->describe(), V, w, h));
      co_return;
    }
  }
  const bool alpha = C == 4 || mk != nullptr;
  if (req.needs_alpha && !alpha) {
    session()->warn(fmt("GenerateGaussiansStage('{}'): {} needs the object "
                        "cut out -- an RGBA picture, or a mask on the mask "
                        "port (background removal is not part of this "
                        "stage); skipping", this->id(), _family->name()));
    co_return;
  }
  if (h != _stated_h || w != _stated_w || V != _stated_v) {
    std::string why;
    if (!fits_(V, h, w, &why)) {
      session()->warn(fmt("GenerateGaussiansStage('{}'): {}; the picture "
                          "is dropped", this->id(), why));
      co_return;
    }
  }
  revise_scratch_(V, h, w);
  // The views as planar bytes, RGBA where there is alpha.
  const int CO = alpha ? 4 : 3;
  std::vector<std::uint8_t> px((std::size_t)V * CO * hw);
  {
    AlignedVector<std::uint8_t> packed;
    if (!tb->is_contiguous()) { packed = tb->materialize_contiguous(); }
    const void* raw = packed.empty() ? (const void*)tb->as_u8()
                                     : (const void*)packed.data();
    for (int v = 0; v < V; ++v) {
      for (int c = 0; c < C; ++c) {
        const std::size_t si = ((std::size_t)v * C + c) * hw;
        std::uint8_t* d = px.data() + ((std::size_t)v * CO + c) * hw;
        for (std::size_t i = 0; i < hw; ++i) {
          d[i] = byte_at_(*tb, raw, si + i);
        }
      }
    }
    if (mk != nullptr) {
      AlignedVector<std::uint8_t> mpk;
      if (!mk->is_contiguous()) { mpk = mk->materialize_contiguous(); }
      const void* mr = mpk.empty() ? (const void*)mk->as_u8()
                                   : (const void*)mpk.data();
      for (int v = 0; v < V; ++v) {
        std::uint8_t* d = px.data() + ((std::size_t)v * CO + 3) * hw;
        for (std::size_t i = 0; i < hw; ++i) {
          d[i] = byte_at_(*mk, mr, (std::size_t)v * hw + i);
        }
      }
    }
  }
  const FlexData sideband = tb->sideband;
  p.reset();
  mp.reset();
  gaussians::Input in;
  for (int v = 0; v < V; ++v) {
    gaussians::View view;
    view.pixels = px.data() + (std::size_t)v * CO * hw;
    view.channels = CO;
    view.width = w;
    view.height = h;
    in.views.push_back(view);
  }
  if (!cams_in.is_null()) {
    std::string cerr;
    if (!gaussians::cameras_from_flex(cams_in, &in.cameras, &cerr) ||
        (int)in.cameras.size() != V) {
      if (!_warned_cams) {
        _warned_cams = true;
        session()->warn(fmt("GenerateGaussiansStage('{}'): the cameras "
                            "beat is not one camera a view ({}); not used",
                            this->id(),
                            cerr.empty() ? "a count apart" : cerr));
      }
      in.cameras.clear();
    } else if (!req.takes_cameras && !_warned_cams) {
      _warned_cams = true;
      session()->info(fmt("GenerateGaussiansStage('{}'): {} reads no "
                          "cameras; the cameras port does nothing",
                          this->id(), _family->name()));
    }
  }
  if (_seed_sequence == "keep") {
    in.seed = _seed;
  } else if (_seed_sequence == "randomize") {
    in.seed = (std::uint64_t)std::chrono::steady_clock::now()
                  .time_since_epoch()
                  .count() & 0x7fffffffull;
    session()->info(fmt("GenerateGaussiansStage('{}'): seed {}",
                        this->id(), in.seed));
  } else {
    in.seed = _seed + _generation;
  }
  ++_generation;

  UiProgress bar = session()->open_progress("generate gaussians");
  std::uint64_t shown = 0;
  auto on_progress = [&](double f, const char* what) {
    const std::uint64_t v =
        std::max(shown, (std::uint64_t)(std::clamp(f, 0.0, 1.0) * 1000));
    shown = v;
    bar.update(v, 1000, what);
  };
  auto on_stop = [&]() { return ctx.stop_requested(); };
  const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
  const auto t0 = std::chrono::steady_clock::now();
  gaussians::Output out;
  std::string err;
  const bool ok = _runner->generate(in, &out, &err, on_progress, on_stop);
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  bar.finish();
  std::vector<std::uint8_t>().swap(px);
  if (!ok) {
    if (!err.empty() && !ctx.stop_requested()) {
      session()->warn(fmt("GenerateGaussiansStage('{}'): {}; no cloud",
                          this->id(), err));
    }
    co_return;
  }
  const double credited =
      (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops);
  std::string phases;
  double counted = 0;
  for (const auto& ph : out.phases) {
    phases += fmt("{}{} {:.2f} s{}", phases.empty() ? "" : ", ", ph.name,
                  ph.seconds,
                  ph.flops > 0 ? fmt(" ({:.2f} TFLOP, {:.1f} TFLOP/s)",
                                     ph.flops * 1e-12,
                                     ph.seconds > 0
                                         ? ph.flops * 1e-12 / ph.seconds
                                         : 0.0)()
                               : std::string())();
    counted += ph.flops;
  }
  // The cloud: its header carries the family's own and the picture's
  // sideband.
  FlexData extra = FlexData::make_object();
  if (out.extra.is_object()) {
    extra.as_object().insert_or_assign(gaussians::kKeyExtras, out.extra);
  }
  if (!sideband.is_null()) {
    extra.as_object().insert_or_assign("source", sideband);
  }
  const std::size_t n = out.cloud.count();
  TensorListPayload rec = gaussians::make_record(std::move(out.cloud),
                                                 _family->tag(), extra);
  session()->info(fmt("GenerateGaussiansStage('{}'): {} in {:.2f} s ({}); "
                      "{:.2f} TFLOP counted, {:.2f} credited{}",
                      this->id(), gaussians::describe(rec), secs, phases,
                      counted * 1e-12, credited * 1e-12,
                      out.i8_gemms > 0
                          ? fmt(", {} int8 GEMMs", out.i8_gemms)()
                          : std::string()));
  (void)n;
  if (ctx.has_consumers(2) && !out.prepared.empty()) {
    auto pb = std::make_unique<TensorBeatPayload>();
    pb->dtype = TensorBeat::DType::U8;
    const std::int64_t ph = out.prepared_height, pw = out.prepared_width;
    const std::size_t per = (std::size_t)3 * ph * pw;
    if (out.prepared.size() == 1) {
      pb->shape = {3, ph, pw};
    } else {
      pb->shape = {(std::int64_t)out.prepared.size(), 3, ph, pw};
    }
    pb->resize_contiguous(per * out.prepared.size());
    for (std::size_t i = 0; i < out.prepared.size(); ++i) {
      std::copy(out.prepared[i].begin(), out.prepared[i].end(),
                pb->as_u8() + i * per);
    }
    pb->sideband = sideband;
    co_await ctx.write(2, std::move(pb));
  }
  if (ctx.has_consumers(1)) {
    co_await ctx.write(1, std::make_unique<FlexDataPayload>(
                              gaussians::cameras_to_flex(out.cameras)));
  }
  if (ctx.has_consumers(0)) {
    co_await ctx.write(
        0, std::make_unique<TensorListPayload>(std::move(rec)));
  }
  ++_emitted;
}

VPIPE_REGISTER_STAGE(GenerateGaussiansStage)
VPIPE_REGISTER_SPEC(GenerateGaussiansStage, kSpec)

}  // namespace vpipe
