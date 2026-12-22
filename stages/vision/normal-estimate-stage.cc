#include "stages/vision/normal-estimate-stage.h"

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
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

constexpr unsigned kMaskPort = 1;

// Booked until the first picture says.
constexpr int kPlanH = 1080, kPlanW = 1920;

constexpr SpecExtra kBackgrounds[] = {
  {spec_key::kChoices, "black,picture"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the normal model: a models-DB key or the path of its folder or "
          "checkpoint: Sapiens 2 normal (facebook/sapiens2-normal-0.4b, "
          "-0.8b, -1b, -5b)",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "sapiens2-normal"},
  {.key = "background", .type = ConfigType::String, .required = false,
   .doc = "the colour picture where the mask (iport1) says background: "
          "'black' (default, the release's demo) or 'picture' (the "
          "picture's own pixels). The normals keep every pixel",
   .def_str = "black", .extra = kBackgrounds},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the backbone's block projections -- "
          "q|k|v, the attention's output, the MLP's two -- on the int8 "
          "GEMM tiers; the patch embedding and the head stay f16. Matrix "
          "cores only (M5 and later): elsewhere it does nothing. Env "
          "VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs: 'accurate' (default) quantizes each "
          "f16 weight per call at groups of 64; 'fast' and 'token' HOLD "
          "the projections int8 at a rotated group or per channel; "
          "'token_plain' the same unrotated",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK on the matrix "
          "cores for every block's attention (3081 tokens). Matrix cores "
          "only (M5 and later): elsewhere it does nothing",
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
  {.name = "mask",
   .doc = "OPTIONAL: a foreground mask a picture, [H, W] or [C, H, W] "
          "(its first plane), u8 / f16 / f32, foreground above 0 (resized "
          "to the picture where its size differs). Only the colour "
          "picture's background follows it",
   .type = &typeid(TensorBeatPayload), .tags = "mask", .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "normals",
   .doc = "f32 [3, H, W]: each pixel's unit surface normal (x right, y "
          "up, z toward the camera), sideband normal_frame 'camera'",
   .type = &typeid(TensorBeatPayload), .tags = "normals", .clock_group = 0},
  {.name = "color",
   .doc = "u8 [3, H, W]: the normals as a picture, (n + 1) / 2 * 255 -- x "
          "red, y green, z blue",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "normal-estimate",
  .doc = "Surface normals: each pixel's unit normal in the camera's frame, "
         "at the picture's size. The model is chosen by hf_dir (Sapiens 2 "
         "normal).",
  .display_name = "Normal Estimate",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

template <typename T>
void
to_u8_(const T* src, std::size_t n, std::uint8_t* dst)
{
  for (std::size_t i = 0; i < n; ++i) {
    const float v = (float)src[i] * 255.0f;
    dst[i] = (std::uint8_t)std::lrintf(std::min(std::max(v, 0.0f), 255.0f));
  }
}

// A beat's plane `c` of [.., ph, pw], element (y, x) as a float, read
// through the beat's strides.
float
at_(const TensorBeatPayload& t, int c, int y, int x)
{
  const int nd = (int)t.shape.size();
  const std::int64_t pw = t.shape[(std::size_t)nd - 1];
  const std::int64_t ph = t.shape[(std::size_t)nd - 2];
  std::int64_t sx = 1, sy = pw, sc = ph * pw;
  if (!t.strides.empty()) {
    sx = t.strides[(std::size_t)nd - 1];
    sy = t.strides[(std::size_t)nd - 2];
    sc = nd == 3 ? t.strides[0] : 0;
  }
  const std::int64_t i = (nd == 3 ? c * sc : 0) + y * sy + x * sx;
  switch (t.dtype) {
    case TensorBeat::DType::U8: return (float)t.as_u8()[i];
    case TensorBeat::DType::F16:
      return (float)reinterpret_cast<const _Float16*>(t.as_u8())[i];
    case TensorBeat::DType::F32:
      return reinterpret_cast<const float*>(t.as_u8())[i];
    default: return 0.0f;
  }
}

}  // namespace

NormalEstimateStage::NormalEstimateStage(const SessionContextIntf* s,
                                         std::string id,
                                         std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<NormalEstimateStage>(s, std::move(id), std::move(ip),
                                    std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  const std::string bg = attr_str("background");
  if (bg != "black" && bg != "picture" && !bg.empty()) {
    fail_config(fmt("NormalEstimateStage('{}'): background '{}' is neither "
                    "'black' nor 'picture'", this->id(), bg));
    return;
  }
  _bg_picture = bg == "picture";
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      fail_config(fmt("NormalEstimateStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
  if (_hf_dir.empty()) {
    fail_config(fmt("NormalEstimateStage('{}'): `hf_dir` must name the "
                    "normal model (facebook/sapiens2-normal-1b, ...)",
                    this->id()));
  }
}

NormalEstimateStage::~NormalEstimateStage() = default;

const StageSpec&
NormalEstimateStage::spec() const noexcept
{
  return kSpec;
}

std::string
NormalEstimateStage::path_() const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  return rm.dir.empty() ? _hf_dir : rm.dir;
}

std::string
NormalEstimateStage::scratch_label_() const
{
  return fmt("normal-estimate:{}", this->id())();
}

normal::Accel
NormalEstimateStage::accel_() const
{
  auto* mc = session()->services()->metal_compute();
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  normal::Accel a;
  a.i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  a.autotune = _autotune;
  a.sage_attn = _sage_attn && mx;
  a.sage_pv8 = _sage_pv8 && mx;
  return a;
}

bool
NormalEstimateStage::plan_(normal::Plan* out, std::string* err) const
{
  const std::string path = path_();
  const normal::Family* f = normal::family_for(path);
  if (f == nullptr) {
    if (err != nullptr) {
      *err = "no normal family knows this checkpoint (Sapiens 2 today)";
    }
    return false;
  }
  return f->plan(path, accel_(), out, err);
}

std::uint64_t
NormalEstimateStage::run_bytes(int h, int w) const
{
  normal::Plan p;
  if (!plan_(&p, nullptr) || !p.run_bytes) { return 0; }
  const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
  // The stage's: a byte copy of the picture, the mask, the two outputs.
  return p.run_bytes(h, w) + hw * 3u + hw + hw * 3u * 4u + hw * 3u;
}

std::vector<ResourceClaim>
NormalEstimateStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  normal::Plan p;
  if (!plan_(&p, nullptr)) { return out; }
  for (const auto& [file, held] : p.weights) {
    for (auto& c : model_memory::weight_claims({file})) {
      bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                       (std::int64_t)held);
      out.push_back(std::move(c));
    }
  }
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(), run_bytes(kPlanH, kPlanW), {})) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
NormalEstimateStage::declare_memory() const
{
  StageMemory m;
  if (_runner) {
    for (const auto& [file, held] : _runner->holdings()) {
      m.hold(file, held);
    }
  } else {
    normal::Plan p;
    if (!plan_(&p, nullptr)) { return m; }
    for (const auto& [file, held] : p.weights) { m.hold(file, held); }
  }
  m.scratch = _scratch_stated > 0 ? _scratch_stated
                                  : run_bytes(kPlanH, kPlanW);
  return m;
}

void
NormalEstimateStage::revise_scratch_(int h, int w)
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
NormalEstimateStage::fits_(int h, int w, std::string* why)
{
  auto* mc = session()->services()->metal_compute();
  const std::uint64_t run = run_bytes(h, w);
  if (mc == nullptr || run == 0) { return true; }
  const auto mb = mc->memory_budget();
  if (mb.recommended == 0) { return true; }
  // What this stage holds now is its own to reuse.
  const std::size_t mine =
      _runner && _stated_h > 0 ? (std::size_t)_scratch_stated : 0;
  const std::size_t ws = genai::stream_gpu_working_set(mb.recommended);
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
  o.insert("step", FlexData::make_string("normal"));
  o.insert("width", FlexData::make_uint((std::uint64_t)w));
  o.insert("height", FlexData::make_uint((std::uint64_t)h));
  o.insert("need", FlexData::make_uint(run));
  o.insert("have", FlexData::make_uint(room));
  host_report(session(), "memory", std::move(d));
  *why = fmt("a {}x{} picture needs {:.1f} GB where {:.1f} GB is left", w, h,
             run / 1073741824.0, room / 1073741824.0)();
  return false;
}

bool
NormalEstimateStage::load_()
{
  if (_runner) { return true; }
  const std::string path = path_();
  _family = normal::family_for(path);
  if (_family == nullptr) {
    session()->error(fmt("NormalEstimateStage('{}'): '{}' is no normal "
                         "model this stage knows (Sapiens 2 normal: "
                         "facebook/sapiens2-normal-1b, ...)", this->id(),
                         _hf_dir));
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  auto r = _family->load(session(), path, accel_(), &err);
  if (!r) {
    session()->error(fmt("NormalEstimateStage('{}'): '{}': {}", this->id(),
                         path, err));
    return false;
  }
  _held.clear();
  auto* mgr = session()->services()->generative_model_manager();
  for (const auto& [file, held] : r->holdings()) {
    if (mgr != nullptr) { mgr->revise_declaration(file, held); }
    _held.push_back(file);
  }
  session()->info(fmt(
      "NormalEstimateStage('{}'): {}; loaded in {:.1f} s", this->id(),
      r->describe(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count()));
  const normal::Accel a = accel_();
  if (_i8_tier >= 0 && a.i8_tier < 0) {
    session()->info(fmt("NormalEstimateStage('{}'): i8_gemm asks for the "
                        "matrix cores' int8 pipe, which this GPU does not "
                        "have; the GEMMs stay f16", this->id()));
  }
  if (_sage_attn && !a.sage_attn) {
    session()->info(fmt("NormalEstimateStage('{}'): sage_attn asks for the "
                        "matrix cores' attention, which this GPU does not "
                        "have; attention stays f16", this->id()));
  }
  _runner = std::move(r);
  _run_flops0 = _runner->flops_counted();
  _run_s = 0.0;
  ++_loads;
  return true;
}

void
NormalEstimateStage::report_run_()
{
  if (!_runner || _emitted == 0) { return; }
  const std::uint64_t f = _runner->flops_counted() - _run_flops0;
  if (f == 0) { return; }
  session()->info(fmt(
      "NormalEstimateStage('{}'): {} picture(s) in {:.2f} s: {:.3f} TFLOP, "
      "{:.2f} TFLOP/s", this->id(), _emitted, _run_s, f * 1e-12,
      _run_s > 0 ? f * 1e-12 / _run_s : 0.0));
}

void
NormalEstimateStage::release_()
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
NormalEstimateStage::initialize(RuntimeContext&)
{
  load_();
  co_return;
}

void
NormalEstimateStage::reset_run_state()
{
  _emitted = 0;
  _scratch_stated = 0;
  _stated_h = _stated_w = 0;
  _warned_shape = false;
  _warned_mask = false;
}

Job
NormalEstimateStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    release_();
    ctx.signal_done();
    co_return;
  }
  // The picture's mask, paired one for one when wired.
  const bool masked = ctx.iport_connected(kMaskPort);
  decltype(p) mp;
  if (masked) { mp = co_await ctx.read(kMaskPort); }
  if (!_runner) { co_return; }    // its error was at launch
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(p.get());
  if (tb == nullptr || tb->shape.size() != 3 ||
      (tb->shape[0] != 3 && tb->shape[0] != 4) || tb->shape[1] <= 0 ||
      tb->shape[2] <= 0 ||
      (tb->dtype != TensorBeat::DType::U8 &&
       tb->dtype != TensorBeat::DType::F32 &&
       tb->dtype != TensorBeat::DType::F16)) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt(
          "NormalEstimateStage('{}'): expected one planar RGB picture a "
          "beat -- [3, H, W] or [4, H, W], u8, f16 or f32; got {}; "
          "skipping", this->id(),
          tb != nullptr ? tb->describe() : p->describe()));
    }
    co_return;
  }
  const int h = (int)tb->shape[1], w = (int)tb->shape[2];
  const std::size_t hw = (std::size_t)h * (std::size_t)w;
  if (h != _stated_h || w != _stated_w) {
    std::string why;
    if (!fits_(h, w, &why)) {
      session()->warn(fmt("NormalEstimateStage('{}'): {}; the picture is "
                          "dropped", this->id(), why));
      co_return;
    }
  }
  revise_scratch_(h, w);
  // The picture as packed planar bytes, read through its strides (rows
  // padded, a sliced beat, floats rounded as cv2 rounds a float picture).
  std::vector<std::uint8_t> bytes(3 * hw);
  if (tb->dtype == TensorBeat::DType::U8 && tb->is_contiguous()) {
    std::memcpy(bytes.data(), tb->as_u8(), 3 * hw);
  } else {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        std::uint8_t* o = bytes.data() + ((std::size_t)c * h + y) * w;
        if (tb->dtype == TensorBeat::DType::U8) {
          for (int x = 0; x < w; ++x) {
            o[x] = (std::uint8_t)at_(*tb, c, y, x);
          }
        } else {
          for (int x = 0; x < w; ++x) {
            const float v = at_(*tb, c, y, x);
            to_u8_(&v, 1, o + x);
          }
        }
      }
    }
  }
  // The mask, at the picture's size (nearest).
  std::vector<std::uint8_t> fg;
  if (masked) {
    const auto* mb = dynamic_cast<const TensorBeatPayload*>(mp.get());
    const bool shaped =
        mb != nullptr &&
        (mb->shape.size() == 2 || mb->shape.size() == 3) &&
        mb->shape.back() > 0 && mb->shape[mb->shape.size() - 2] > 0 &&
        (mb->dtype == TensorBeat::DType::U8 ||
         mb->dtype == TensorBeat::DType::F16 ||
         mb->dtype == TensorBeat::DType::F32);
    if (shaped) {
      const int mh = (int)mb->shape[mb->shape.size() - 2];
      const int mw = (int)mb->shape.back();
      fg.resize(hw);
      for (int y = 0; y < h; ++y) {
        const int sy = std::min(mh - 1, (int)((std::int64_t)y * mh / h));
        for (int x = 0; x < w; ++x) {
          const int sx = std::min(mw - 1, (int)((std::int64_t)x * mw / w));
          fg[(std::size_t)y * w + x] = at_(*mb, 0, sy, sx) > 0.0f ? 1 : 0;
        }
      }
    } else if (!_warned_mask) {
      _warned_mask = true;
      session()->warn(fmt("NormalEstimateStage('{}'): a mask beat is not "
                          "[H, W] or [C, H, W] u8 / f16 / f32 ({}); the "
                          "picture is taken whole", this->id(),
                          mp ? mp->describe() : std::string("none")));
    }
  }
  const bool want_n = ctx.has_consumers(0);
  const bool want_c = ctx.has_consumers(1);
  auto nb = std::make_unique<TensorBeatPayload>();
  nb->dtype = TensorBeat::DType::F32;
  nb->shape = {3, h, w};
  nb->resize_contiguous(3 * hw);
  std::unique_ptr<TensorBeatPayload> cb;
  if (want_c) {
    cb = std::make_unique<TensorBeatPayload>();
    cb->dtype = TensorBeat::DType::U8;
    cb->shape = {3, h, w};
    cb->resize_contiguous(3 * hw);
  }
  std::string err;
  const auto te = std::chrono::steady_clock::now();
  if (!_runner->estimate(bytes.data(), w, h, (std::size_t)w,
                         reinterpret_cast<float*>(nb->as_u8()),
                         cb ? cb->as_u8() : nullptr, &err)) {
    if (!ctx.stop_requested()) {
      session()->warn(fmt("NormalEstimateStage('{}'): {}; the picture is "
                          "dropped", this->id(), err));
    }
    co_return;
  }
  _run_s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          te).count();
  if (cb && !fg.empty()) {
    std::uint8_t* o = cb->as_u8();
    for (int c = 0; c < 3; ++c) {
      for (std::size_t i = 0; i < hw; ++i) {
        if (fg[i] == 0) {
          o[(std::size_t)c * hw + i] =
              _bg_picture ? bytes[(std::size_t)c * hw + i] : 0;
        }
      }
    }
  }
  if (want_c) {
    cb->sideband = tb->sideband;
    co_await ctx.write(1, std::move(cb));
  }
  if (want_n) {
    FlexData sb = tb->sideband.is_object() ? tb->sideband
                                           : FlexData::make_object();
    bag::set_text(sb, "normal_frame", "camera");
    nb->sideband = std::move(sb);
    co_await ctx.write(0, std::move(nb));
  }
  ++_emitted;
}

VPIPE_REGISTER_STAGE(NormalEstimateStage)
VPIPE_REGISTER_SPEC(NormalEstimateStage, kSpec)

}  // namespace vpipe
