#include "stages/esrgan-upscale-stage.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/host-report.h"
#include "common/perf-flops.h"
#include "common/vpipe-format.h"
#include "generative-models/esrgan/metal-esrgan.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "interfaces/ui-delegate-intf.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

// The picture a launch books before one arrives: a 1024^2 input, as the
// other picture stages book it. The first beat revises it.
constexpr int kPlanSide = 1024;

constexpr SpecExtra kDtypeChoices[] = {
    {spec_key::kChoices, "auto,u8,f32"},
};
constexpr SpecExtra kI8TierChoices[] = {
    {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr ConfigKey kAttrs[] = {
    {.key = "hf_dir", .type = ConfigType::String, .required = true,
     .doc = "an RRDB ESRGAN checkpoint: a models-DB key "
            "(Kim2091/UltraSharp) or the path of its directory or "
            "safetensors file",
     .suggest_db = kModelRegistryDb, .suggest_db_type = "esrgan"},
    {.key = "tile", .type = ConfigType::Int, .required = false,
     .doc = "input pixels on a side of one window, 8 .. 1024. A picture "
            "larger than this is cut into windows. Default 128",
     .def_int = 128},
    {.key = "overlap", .type = ConfigType::Int, .required = false,
     .doc = "input pixels of a window its neighbours share, 0 and less "
            "than half the tile. Blended linearly in the output. Default 16",
     .def_int = 16},
    {.key = "output_dtype", .type = ConfigType::String, .required = false,
     .doc = "\"auto\" (default): u8 out for u8 in, f32 for f16 or f32. "
            "\"u8\" or \"f32\". The picture is clamped to [0, 1]",
     .def_str = "auto", .extra = kDtypeChoices},
    {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
     .doc = "accelerated mode (LOSSY): the 3x3s whose contraction the "
            "tier accepts, on the int8 GEMM. Matrix cores only (M5 and "
            "later): elsewhere the convs stay f16. Default off",
     .def_bool = false},
    {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
     .doc = "which int8 i8_gemm runs: 'accurate' (default; groups of 64, "
            "per call), 'fast', 'token' or 'token_plain'. A width the "
            "held layout cannot take stays on the accurate requant, and "
            "one that cannot take that either stays f16",
     .def_str = "accurate", .extra = kI8TierChoices},
    {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
     .doc = "accepted, and ignored: an RRDB has no attention, so there "
            "is no QK product for SageAttention to quantize",
     .def_bool = false},
    {.key = "sage_pv8", .type = ConfigType::Bool, .required = false,
     .doc = "accepted with sage_attn, and ignored: an RRDB has no P*V "
            "product either",
     .def_bool = false},
    {.key = "autotune", .type = ConfigType::Bool,
     .doc = "whether the int8 accurate tier's split-K tuner measures. "
            "false repeats bit for bit. Default true",
     .def_bool = true},
};

const PortSpec kIports[] = {
    {.name = "image",
     .doc = "a picture a beat: planar RGB [3, H, W] (RGBA [4, H, W] "
            "composited over white), u8, or f16 / f32 in [0, 1]",
     .type = &typeid(TensorBeatPayload),
     .tags = "rgb-frames", .clock_group = 0},
};
const PortSpec kOports[] = {
    {.name = "image",
     .doc = "the upscaled picture, planar RGB [3, sH, sW], one per input, "
            "carrying its input's sideband",
     .type = &typeid(TensorBeatPayload),
     .tags = "rgb-frames", .clock_group = 0},
};
const StageSpec kSpec = {
    .type_name = "esrgan-upscale",
    .doc = "Image upscaling by an RRDB ESRGAN (4x-UltraSharp and the same "
           "nearest-neighbour layout). Pictures in, pictures out; no prompt.",
    .display_name = "ESRGAN",
    .category = StageCategory::Visual,
    .iports = kIports,
    .oports = kOports,
    .attrs = kAttrs,
};

const metal_compute::MetalCompute*
gpu_of_(const SessionContextIntf* s)
{
  return s != nullptr && s->services() != nullptr
             ? s->services()->metal_compute()
             : nullptr;
}

int
asked_tier_(bool on, const std::string& name, bool* bad)
{
  if (!on) { return -1; }
  if (name.empty() || name == "accurate") { return 0; }
  if (name == "fast") { return 1; }
  if (name == "token") { return 2; }
  if (name == "token_plain") { return 3; }
  *bad = true;
  return -1;
}

// Host canvas: the picture, the accumulator, the blend weights, the
// output beat, and one window's input and output.
std::uint64_t
host_bytes_(int h, int w, int scale, int tile, bool f32)
{
  if (h <= 0 || w <= 0 || scale <= 0) { return 0; }
  const std::uint64_t oh = (std::uint64_t)h * (std::uint64_t)scale;
  const std::uint64_t ow = (std::uint64_t)w * (std::uint64_t)scale;
  const std::uint64_t th = std::min<std::uint64_t>(tile, (std::uint64_t)h);
  const std::uint64_t tw = std::min<std::uint64_t>(tile, (std::uint64_t)w);
  std::uint64_t n = 3ull * (std::uint64_t)h * (std::uint64_t)w * 4ull;
  n += 3ull * oh * ow * 4ull;
  n += oh * ow * 4ull;
  n += 3ull * oh * ow * (f32 ? 4ull : 1ull);
  n += 3ull * th * tw * 4ull;
  n += 3ull * th * (std::uint64_t)scale * tw * (std::uint64_t)scale * 4ull;
  return n;
}

std::uint64_t
run_bytes_(const genai::EsrganArch& a, int tile, int h, int w, int tier,
           bool f32)
{
  return (std::uint64_t)genai::MetalEsrgan::plan_scratch_bytes(a, tile, tile,
                                                               tier) +
         host_bytes_(h, w, a.scale, tile, f32);
}

std::vector<int>
starts_(int n, int tile, int step)
{
  std::vector<int> o;
  for (int p = 0; p < n;) {
    o.push_back(p);
    if (p + std::min(tile, n - p) >= n) { break; }
    p += step;
  }
  return o;
}

}  // namespace

struct EsrganUpscaleStage::Model {
  std::string file;
  genai::EsrganArch arch;
  std::unique_ptr<genai::MetalEsrgan> net;
  int tier = -1;
};

EsrganUpscaleStage::EsrganUpscaleStage(const SessionContextIntf* s,
                                       std::string id,
                                       std::vector<InEdge> ip, FlexData cfg)
    : TypedStage<EsrganUpscaleStage>(s, std::move(id), std::move(ip),
                                     std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  _tile = (int)attr_int("tile");
  _overlap = (int)attr_int("overlap");
  _out_dtype = attr_str("output_dtype");
  if (_hf_dir.empty()) {
    fail_config(fmt("EsrganUpscaleStage('{}'): `hf_dir` must name the "
                    "checkpoint (Kim2091/UltraSharp)", this->id()));
    return;
  }
  if (_tile < 8 || _tile > 1024) {
    fail_config(fmt("EsrganUpscaleStage('{}'): tile {} is outside 8 .. 1024",
                    this->id(), _tile));
    return;
  }
  if (_overlap < 0 || _overlap >= _tile / 2) {
    fail_config(fmt("EsrganUpscaleStage('{}'): overlap {} must be >= 0 and "
                    "less than half the tile ({})",
                    this->id(), _overlap, _tile));
    return;
  }
  if (_out_dtype != "auto" && _out_dtype != "u8" && _out_dtype != "f32") {
    fail_config(fmt("EsrganUpscaleStage('{}'): output_dtype '{}' is not "
                    "one of auto|u8|f32", this->id(), _out_dtype));
    return;
  }
  bool bad = false;
  _i8_tier = asked_tier_(attr_bool("i8_gemm"), attr_str("i8_gemm_tier"),
                         &bad);
  if (bad) {
    fail_config(fmt("EsrganUpscaleStage('{}'): i8_gemm_tier must be "
                    "'accurate', 'fast', 'token' or 'token_plain'",
                    this->id()));
    return;
  }
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
}

EsrganUpscaleStage::~EsrganUpscaleStage() = default;

const StageSpec&
EsrganUpscaleStage::spec() const noexcept
{
  return kSpec;
}

std::string
EsrganUpscaleStage::scratch_label_() const
{
  return std::string("esrgan-upscale:") + id();
}

std::string
EsrganUpscaleStage::file_() const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  const std::string root = rm.dir.empty() ? _hf_dir : rm.dir;
  return genai::MetalEsrgan::resolve_file(root);
}

std::vector<ResourceClaim>
EsrganUpscaleStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  const std::string file = file_();
  genai::EsrganArch arch;
  std::string err;
  if (file.empty() || !genai::MetalEsrgan::read_arch(file, &arch, &err)) {
    return out;
  }
  const auto* mc = gpu_of_(session());
  const bool hw = genai::MetalEsrgan::hw_conv_wanted(mc);
  const int tier =
      _i8_tier >= 0 && mc != nullptr && mc->supports_matrix_cores() ? _i8_tier
                                                                    : -1;
  for (auto& c : model_memory::weight_claims({file})) {
    bag::set_integer(
        c.extra, model_memory::kClaimHeldBytes,
        (std::int64_t)genai::MetalEsrgan::weight_bytes(arch, hw, tier));
    out.push_back(std::move(c));
  }
  const int side = std::max(kPlanSide, _tile);
  const bool f32 = _out_dtype != "u8";
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(), run_bytes_(arch, _tile, side, side, tier, f32),
           {})) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
EsrganUpscaleStage::declare_memory() const
{
  StageMemory m;
  const std::string file = _m ? _m->file : file_();
  genai::EsrganArch arch = _m ? _m->arch : genai::EsrganArch{};
  std::string err;
  if (!_m && (file.empty() || !genai::MetalEsrgan::read_arch(file, &arch,
                                                             &err))) {
    return m;
  }
  const auto* mc = gpu_of_(session());
  const bool hw = _m && _m->net ? _m->net->uses_hw_conv()
                                : genai::MetalEsrgan::hw_conv_wanted(mc);
  const int tier = _m && _m->net ? _m->net->effective_i8_tier()
                   : _i8_tier >= 0 && mc != nullptr &&
                           mc->supports_matrix_cores()
                       ? _i8_tier
                       : -1;
  const std::size_t weights =
      _m && _m->net ? _m->net->resident_bytes()
                    : genai::MetalEsrgan::weight_bytes(arch, hw, tier);
  m.hold(file, weights);
  if (_scratch_stated > 0) {
    m.scratch = _scratch_stated;
    return m;
  }
  const int side = std::max(kPlanSide, _tile);
  m.scratch = run_bytes_(arch, _tile, side, side, tier, _out_dtype != "u8");
  return m;
}

void
EsrganUpscaleStage::revise_scratch_(int h, int w, bool f32_out)
{
  if (!_m || !_m->net) { return; }
  const std::uint64_t bytes =
      _m->net->scratch_bytes() +
      host_bytes_(h, w, _m->arch.scale, _tile, f32_out);
  if (bytes == 0 || bytes == _scratch_stated) { return; }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(scratch_label_(), (std::size_t)bytes);
  }
  revise_memory(declare_memory());
}

// The GPU scratch is made at load (one window), so a picture adds only
// its host canvas -- held in RAM, not in the GPU's working set. Refused
// where that is more than the RAM that can be had back, 5% kept, with a
// "memory" report and the input size that would fit.
std::uint64_t
EsrganUpscaleStage::host_bytes(int h, int w, int scale, int tile,
                               bool f32_out)
{
  return host_bytes_(h, w, scale, tile, f32_out);
}

bool
EsrganUpscaleStage::fits_(int h, int w, bool f32_out, std::string* why)
{
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr || !_m) { return true; }
  // The last picture's canvas is freed by now: the whole of it is new.
  const std::uint64_t need = host_bytes_(h, w, _m->arch.scale, _tile,
                                         f32_out);
  const auto mb = mc->memory_budget();
  // The RAM to be had back, never more than the box (VPIPE_RAM_LIMIT_MB
  // lowers total_physical alone, so a small box is simulated here too).
  std::uint64_t room = mb.available_physical;
  if (mb.total_physical > 0 && (room == 0 || mb.total_physical < room)) {
    room = mb.total_physical;
  }
  if (room == 0) { return true; }
  const std::uint64_t want = (std::uint64_t)((double)need / 0.95);
  if (want <= room) { return true; }
  FlexData d = FlexData::make_object();
  auto o = d.as_object();
  o.insert("stage", FlexData::make_string(this->id()));
  o.insert("step", FlexData::make_string("upscale"));
  o.insert("width", FlexData::make_uint((std::uint64_t)w));
  o.insert("height", FlexData::make_uint((std::uint64_t)h));
  o.insert("need", FlexData::make_uint(need));
  o.insert("have", FlexData::make_uint(room));
  host_report(session(), "memory", std::move(d));
  // The canvas is linear in the area.
  const double fit =
      0.9 * (double)h * (double)w * (double)room / (double)want;
  *why = fmt("a {}x{} picture needs {:.1f} GB of canvas at x{} where "
             "{:.1f} GB is left; shrink it first (image-resample, "
             "max_pixels about {:.0f})", w, h, need / 1073741824.0,
             _m->arch.scale, room / 1073741824.0, fit)();
  return false;
}

bool
EsrganUpscaleStage::load_()
{
  if (_m && _m->net) { return true; }
  auto m = std::make_unique<Model>();
  m->file = file_();
  std::string err;
  if (m->file.empty() ||
      !genai::MetalEsrgan::read_arch(m->file, &m->arch, &err)) {
    session()->error(fmt("EsrganUpscaleStage('{}'): '{}': {}", this->id(),
                         _hf_dir,
                         err.empty() ? "not an RRDB checkpoint" : err));
    return false;
  }
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) {
    session()->error(fmt("EsrganUpscaleStage('{}'): no metal-compute "
                         "backend", this->id()));
    return false;
  }
  // Through the manager: one set a checkpoint, seen by the plan. The
  // model keeps it.
  auto ws = genai::open_weight_set(m->file, session());
  if (!ws) {
    session()->error(fmt("EsrganUpscaleStage('{}'): cannot open '{}'",
                         this->id(), m->file));
    return false;
  }
  genai::EsrganAccel accel;
  accel.i8_tier = _i8_tier;
  accel.hw_conv = true;
  accel.sage_attn = _sage_attn;
  accel.sage_pv8 = _sage_pv8;
  accel.autotune = _autotune;
  const auto t0 = std::chrono::steady_clock::now();
  m->net = genai::MetalEsrgan::load(std::move(ws), mc, accel, &err);
  if (!m->net || !m->net->prepare(_tile, _tile, &err)) {
    session()->error(fmt("EsrganUpscaleStage('{}'): '{}': {}", this->id(),
                         _hf_dir, err.empty() ? "cannot load" : err));
    return false;
  }
  m->arch = m->net->arch();
  m->tier = m->net->effective_i8_tier();
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(m->file, m->net->resident_bytes());
  }
  _m = std::move(m);
  const int side = std::max(kPlanSide, _tile);
  revise_scratch_(side, side, _out_dtype != "u8");
  const char* tier =
      _m->tier < 0   ? "f16"
      : _m->tier == 0 ? "int8 accurate"
      : _m->tier == 1 ? "int8 fast"
      : _m->tier == 2 ? "int8 token"
                      : "int8 token_plain";
  session()->info(fmt(
      "EsrganUpscaleStage('{}'): loaded in {:.1f} s -- {} RRDB x{} "
      "(nf {}, gc {}), {} MB, convs on {}{}, tile {} overlap {}",
      this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      _m->arch.blocks, _m->arch.scale, _m->arch.nf, _m->arch.gc,
      _m->net->resident_bytes() >> 20,
      _m->net->uses_hw_conv() ? "the hardware conv" : "the gather conv",
      std::string(", ") + tier, _tile, _overlap));
  if (_i8_tier >= 0 && _m->tier < 0) {
    session()->info(fmt(
        "EsrganUpscaleStage('{}'): i8_gemm asks for the matrix cores' "
        "int8 pipe, which this GPU does not have; the convs stay f16",
        this->id()));
  }
  if (_m->net->uses_nax_i8()) {
    session()->info(fmt(
        "EsrganUpscaleStage('{}'): eligible stride-1 3x3s run as int8 "
        "hardware convs (one scale a channel, folded into the weight)",
        this->id()));
  }
  if (_m->net->sage_asked()) {
    session()->info(fmt(
        "EsrganUpscaleStage('{}'): this network has no QK or P*V "
        "products, so sage_attn and sage_pv8 do not change the forward",
        this->id()));
  }
  ++_loads;
  return true;
}

void
EsrganUpscaleStage::release_()
{
  if (!_m) { return; }
  const std::string file = _m->file;
  _m.reset();
  // Everything this stage booked given back, as the other upscalers do:
  // the weights' declaration and the run's arena withdrawn, so a peer
  // sizing after this stream ends does not count them.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->drop_weights(file);
    mgr->revise_declaration(file, 0);
    mgr->revise_scratch(scratch_label_(), 0);
  }
  _scratch_stated = 0;
  revise_memory(StageMemory{});
}

void
EsrganUpscaleStage::reset_run_state()
{
  _scratch_stated = 0;
  _warned_shape = false;
}

Job
EsrganUpscaleStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  load_();
  co_return;
}

Job
EsrganUpscaleStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    release_();
    ctx.signal_done();
    co_return;
  }
  // Stopped: the pictures still queued are let go, no report opened.
  if (!_m || !_m->net || ctx.stop_requested()) { co_return; }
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
          "EsrganUpscaleStage('{}'): expected one planar RGB picture a "
          "beat -- [3, H, W] or [4, H, W], u8, f16 or f32; skipping",
          this->id()));
    }
    co_return;
  }
  const int ch = (int)tb->shape[0];
  const int H = (int)tb->shape[1], W = (int)tb->shape[2];
  const int scale = _m->arch.scale;
  const bool f32_out =
      _out_dtype == "f32" ||
      (_out_dtype == "auto" && tb->dtype != TensorBeat::DType::U8);
  {
    std::string why;
    if (!fits_(H, W, f32_out, &why)) {
      session()->warn(fmt("EsrganUpscaleStage('{}'): {}; the picture is "
                          "dropped", this->id(), why));
      co_return;
    }
  }
  revise_scratch_(H, W, f32_out);
  const std::size_t plane = (std::size_t)H * W;
  std::vector<float> in(3 * plane);
  auto at = [&](int c, std::size_t i) -> float {
    const std::size_t k = (std::size_t)c * plane + i;
    switch (tb->dtype) {
      case TensorBeat::DType::U8: return (float)tb->as_u8()[k] / 255.0f;
      case TensorBeat::DType::F16:
        return std::min(std::max((float)((const _Float16*)tb->as_u8())[k],
                                 0.0f), 1.0f);
      default:
        return std::min(std::max(tb->as_f32()[k], 0.0f), 1.0f);
    }
  };
  for (std::size_t i = 0; i < plane; ++i) {
    const float a = ch == 4 ? at(3, i) : 1.0f;
    for (int c = 0; c < 3; ++c) {
      in[(std::size_t)c * plane + i] = at(c, i) * a + (1.0f - a);
    }
  }
  const int OH = H * scale, OW = W * scale;
  std::vector<float> acc(3ull * (std::size_t)OH * OW, 0.0f);
  std::vector<float> wgt((std::size_t)OH * OW, 0.0f);
  const int step = _tile - _overlap;
  const int ov = _overlap * scale;
  const auto ys = starts_(H, _tile, step);
  const auto xs = starts_(W, _tile, step);
  const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
  const auto counted0 = _m->net->flops_flushed();
  int n_i8 = 0, n_hw = 0, n_gather = 0;
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  bool ok = true;
  // One report a picture, a window at a time: what a host counts by, and
  // how it tells this from the stages either side.
  UiProgress bar = session()->open_progress("esrgan upscale");
  const std::uint64_t windows = (std::uint64_t)ys.size() * xs.size();
  std::uint64_t done = 0;
  for (int y0 : ys) {
    const int th = std::min(_tile, H - y0);
    for (int x0 : xs) {
      if (ctx.stop_requested()) {
        ok = false;
        break;
      }
      const int tw = std::min(_tile, W - x0);
      std::vector<float> win(3ull * (std::size_t)th * tw);
      for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < th; ++y) {
          std::memcpy(&win[((std::size_t)c * th + y) * tw],
                      &in[((std::size_t)c * H + (y0 + y)) * W + x0],
                      (std::size_t)tw * 4);
        }
      }
      const int oh = th * scale, ow = tw * scale;
      std::vector<float> tile(3ull * (std::size_t)oh * ow);
      if (!_m->net->forward(win.data(), th, tw, tile.data(), &err)) {
        ok = false;
        break;
      }
      n_i8 += _m->net->i8_gemms();
      n_hw += _m->net->hw_convs();
      n_gather += _m->net->gather_convs();
      for (int y = 0; y < oh; ++y) {
        float wy = 1.0f;
        if (ov > 0 && y0 > 0 && y < ov) { wy = (float)y / (float)ov; }
        if (ov > 0 && y0 + th < H && y >= oh - ov) {
          wy = std::min(wy, (float)(oh - y) / (float)ov);
        }
        for (int x = 0; x < ow; ++x) {
          float wx = 1.0f;
          if (ov > 0 && x0 > 0 && x < ov) { wx = (float)x / (float)ov; }
          if (ov > 0 && x0 + tw < W && x >= ow - ov) {
            wx = std::min(wx, (float)(ow - x) / (float)ov);
          }
          const float g = wy * wx;
          const int gy = y0 * scale + y, gx = x0 * scale + x;
          const std::size_t gi = (std::size_t)gy * OW + gx;
          wgt[gi] += g;
          for (int c = 0; c < 3; ++c) {
            acc[(std::size_t)c * OH * OW + gi] +=
                g * tile[((std::size_t)c * oh + y) * ow + x];
          }
        }
      }
      ++done;
      bar.update(done, windows, fmt("tile {} of {}", done, windows)());
    }
    if (!ok) { break; }
  }
  bar.finish();
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  if (!ok) {
    if (!ctx.stop_requested()) {
      session()->warn(fmt("EsrganUpscaleStage('{}'): {}; the picture is "
                          "dropped", this->id(),
                          err.empty() ? "the upscale failed" : err));
    }
    co_return;
  }
  auto t = std::make_unique<TensorBeatPayload>();
  t->dtype = f32_out ? TensorBeat::DType::F32 : TensorBeat::DType::U8;
  t->shape = {3, OH, OW};
  const std::size_t n = 3ull * (std::size_t)OH * OW;
  t->resize_contiguous(n);
  if (f32_out) {
    float* d = t->as_f32();
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t pix = i % ((std::size_t)OH * OW);
      const float v = wgt[pix] > 0.0f ? acc[i] / wgt[pix] : 0.0f;
      d[i] = std::min(std::max(v, 0.0f), 1.0f);
    }
  } else {
    std::uint8_t* d = t->as_u8();
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t pix = i % ((std::size_t)OH * OW);
      const float v = wgt[pix] > 0.0f ? acc[i] / wgt[pix] : 0.0f;
      // To the nearest level: truncated, a picture came out half a level
      // darker.
      const float c = std::min(std::max(v, 0.0f), 1.0f) * 255.0f;
      d[i] = (std::uint8_t)(c + 0.5f);
    }
  }
  t->sideband = tb->sideband.is_object() ? tb->sideband
                                       : FlexData::make_object();
  const double counted =
      (double)(_m->net->flops_flushed() - counted0) / 1.0e12;
  const double meter =
      (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops) /
      1.0e12;
  const double rate = wall > 0.0 ? counted / wall : 0.0;
  const double mrate = wall > 0.0 ? meter / wall : 0.0;
  session()->info(fmt(
      "EsrganUpscaleStage('{}'): {}x{} -> {}x{} (x{}, {} tile(s)) in "
      "{:.2f} s, {:.3f} TFLOP, {:.1f} TFLOP/s counted, meter {:.1f} "
      "TFLOP/s (i8 {} hw {} gather {})",
      this->id(), W, H, OW, OH, scale, (int)(ys.size() * xs.size()), wall,
      counted, rate, mrate, n_i8, n_hw, n_gather));
  co_await ctx.write(0, std::move(t));
}

VPIPE_REGISTER_STAGE(EsrganUpscaleStage)
VPIPE_REGISTER_SPEC(EsrganUpscaleStage, kSpec)

}  // namespace vpipe
