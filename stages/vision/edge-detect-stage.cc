#include "stages/vision/edge-detect-stage.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/host-report.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/shared/stream-sizing.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr int kMaxSide = 32768;
// At a launch the picture's size is not known: booked as a 1920 x 1080
// colour picture, revised at the first one.
constexpr int kPlanW = 1920, kPlanH = 1080, kPlanC = 3;

constexpr SpecExtra kMethods[] = {
  {spec_key::kChoices, "canny"},
};
constexpr SpecExtra kChannels[] = {
  {spec_key::kChoices, "color,luma"},
};
constexpr SpecExtra kApertures[] = {
  {spec_key::kChoices, "3,5"},
};
constexpr SpecExtra kOutChannels[] = {
  {spec_key::kChoices, "1,3"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "method", .type = ConfigType::String, .required = false,
   .doc = "the edge detector. 'canny' (default): OpenCV's cv2.Canny on "
          "the GPU, byte-identical to it",
   .def_str = "canny", .extra = kMethods},
  {.key = "low_threshold", .type = ConfigType::Real, .required = false,
   .doc = "canny: a pixel past this gradient magnitude is an edge when it "
          "joins a strong one (cv2.Canny's threshold1; the two are swapped "
          "when low > high). Default 100",
   .def_real = 100.0},
  {.key = "high_threshold", .type = ConfigType::Real, .required = false,
   .doc = "canny: a pixel past this gradient magnitude is an edge "
          "(threshold2). Default 200",
   .def_real = 200.0},
  {.key = "aperture", .type = ConfigType::Int, .required = false,
   .doc = "canny: the Sobel operator's size, 3 (default) or 5. The "
          "magnitudes grow with it: a 5 wants thresholds about 4-8x a 3's",
   .def_int = 3, .extra = kApertures},
  {.key = "l2_gradient", .type = ConfigType::Bool, .required = false,
   .doc = "canny: the gradient's magnitude as sqrt(dx^2 + dy^2) (true) or "
          "|dx| + |dy| (false, the default -- cv2.Canny's L2gradient)",
   .def_bool = false},
  {.key = "channels", .type = ConfigType::String, .required = false,
   .doc = "canny: how a colour picture is read. 'color' (default): each "
          "pixel's gradient is its channel of largest magnitude, as "
          "cv2.Canny reads a colour picture (ControlNet's canny "
          "annotator); 'luma': its luma, by OpenCV's cvtColor(RGB2GRAY) "
          "arithmetic -- edges between colours of one brightness are lost",
   .def_str = "color", .extra = kChannels},
  {.key = "output_channels", .type = ConfigType::Int, .required = false,
   .doc = "the edges as 3 planes (default: a picture, what a ControlNet "
          "or a video writer takes) or 1",
   .def_int = 3, .extra = kOutChannels},
  {.key = "invert", .type = ConfigType::Bool, .required = false,
   .doc = "black edges on white (true) or white on black (false, default)",
   .def_bool = false},
};

const PortSpec kIports[] = {
  {.name = "image",
   .doc = "a picture a beat: planar [C, H, W] (C 1, 3 or 4 -- alpha is "
          "not read) or [H, W]; u8, f16 or f32 in [0, 1]",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "edges",
   .doc = "u8 [output_channels, H, W]: 255 on an edge, 0 elsewhere (the "
          "other way with invert), the picture's sideband carried",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "edge-detect",
  .doc = "Finds a picture's edges, one edge map a picture: Canny on the "
         "GPU (OpenCV's cv2.Canny to the byte), for edge-conditioned "
         "generation (ControlNet canny) or analysis.",
  .display_name = "Edge Detect",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

inline std::uint8_t
u8_of_(std::uint8_t v)
{
  return v;
}

inline std::uint8_t
u8_of_(float v)
{
  const float x = v * 255.0f;
  return (std::uint8_t)std::lrintf(std::min(std::max(x, 0.0f), 255.0f));
}

inline std::uint8_t
u8_of_(_Float16 v)
{
  return u8_of_((float)v);
}

// The first `planes` planes of a picture [C, H, W] or [H, W] as packed
// bytes, read where they lie: a strided beat (padded rows, a slice) is
// read row by row, never copied whole first.
template <typename T>
void
pack_planes_(const TensorBeat& tb, const T* base, int planes, int h, int w,
             std::uint8_t* dst)
{
  std::int64_t sc = (std::int64_t)h * w, sy = w, sx = 1;
  if (!tb.strides.empty()) {
    const std::size_t d = tb.strides.size();
    sx = tb.strides[d - 1];
    sy = tb.strides[d - 2];
    sc = d == 3 ? tb.strides[0] : 0;
  }
  for (int c = 0; c < planes; ++c) {
    for (int y = 0; y < h; ++y) {
      const T* row = base + c * sc + (std::int64_t)y * sy;
      std::uint8_t* o = dst + ((std::size_t)c * h + y) * (std::size_t)w;
      if (sx == 1) {
        for (int x = 0; x < w; ++x) { o[x] = u8_of_(row[x]); }
      } else {
        for (int x = 0; x < w; ++x) {
          o[x] = u8_of_(row[(std::int64_t)x * sx]);
        }
      }
    }
  }
}

std::uint64_t
heap_pages_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

}  // namespace

EdgeDetectStage::EdgeDetectStage(const SessionContextIntf* s, std::string id,
                                 std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<EdgeDetectStage>(s, std::move(id), std::move(ip),
                                std::move(cfg))
{
  allocate_oports(spec().oports.size());
  if (attr_str("method") != "canny") {
    fail_config(fmt("EdgeDetectStage('{}'): method '{}' is not one this "
                    "stage runs (canny)", this->id(), attr_str("method")));
  }
  _canny.low = attr_real("low_threshold");
  _canny.high = attr_real("high_threshold");
  _canny.aperture = (int)attr_int("aperture");
  _canny.l2 = attr_bool("l2_gradient");
  _canny.out_channels = (int)attr_int("output_channels");
  _canny.invert = attr_bool("invert");
  const std::string ch = attr_str("channels");
  _canny.gray = ch == "luma";
  if (!std::isfinite(_canny.low) || !std::isfinite(_canny.high) ||
      _canny.low < 0.0 || _canny.high < 0.0) {
    fail_config(fmt("EdgeDetectStage('{}'): low_threshold and "
                    "high_threshold are finite and 0 or more", this->id()));
  }
  if (_canny.aperture != 3 && _canny.aperture != 5) {
    fail_config(fmt("EdgeDetectStage('{}'): aperture is 3 or 5, not {}",
                    this->id(), _canny.aperture));
  }
  if (_canny.out_channels != 1 && _canny.out_channels != 3) {
    fail_config(fmt("EdgeDetectStage('{}'): output_channels is 1 or 3, "
                    "not {}", this->id(), _canny.out_channels));
  }
  if (ch != "color" && ch != "luma") {
    fail_config(fmt("EdgeDetectStage('{}'): channels '{}' is neither "
                    "'color' nor 'luma'", this->id(), ch));
  }
}

const StageSpec&
EdgeDetectStage::spec() const noexcept
{
  return kSpec;
}

std::string
EdgeDetectStage::scratch_label_() const
{
  return fmt("edge-detect:{}", this->id())();
}

std::uint64_t
EdgeDetectStage::run_bytes(int c, int w, int h) const
{
  const int cin = c >= 3 ? 3 : 1;
  const std::uint64_t hw = (std::uint64_t)w * (std::uint64_t)h;
  // The GPU's buffers; the picture as packed bytes (a float picture, or
  // one not laid out contiguously); the output beat.
  return edge::CannyGpu::scratch_bytes(cin, w, h, _canny.out_channels) +
         heap_pages_(hw * (std::uint64_t)cin) +
         heap_pages_(hw * (std::uint64_t)_canny.out_channels);
}

std::vector<ResourceClaim>
EdgeDetectStage::declare_resources() const
{
  return model_memory::scratch_claims(scratch_label_(),
                                      run_bytes(kPlanC, kPlanW, kPlanH),
                                      std::string_view());
}

StageMemory
EdgeDetectStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _scratch_stated > 0 ? _scratch_stated
                                  : run_bytes(kPlanC, kPlanW, kPlanH);
  return m;
}

void
EdgeDetectStage::revise_scratch_(int c, int w, int h)
{
  if (c == _stated_c && w == _stated_w && h == _stated_h) { return; }
  _stated_c = c;
  _stated_w = w;
  _stated_h = h;
  const std::uint64_t bytes = run_bytes(c, w, h);
  if (bytes == _scratch_stated) { return; }
  _scratch_stated = bytes;
  if (session() != nullptr && session()->services() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(scratch_label_(), bytes);
    }
  }
  revise_memory(declare_memory());
}

bool
EdgeDetectStage::fits_(int c, int w, int h, std::string* why)
{
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) { return true; }
  const auto mb = mc->memory_budget();
  if (mb.recommended == 0) { return true; }      // the query unavailable
  const std::uint64_t run = run_bytes(c, w, h);
  // This stage's own buffers are replaced by the new picture's.
  const std::size_t held = _gpu ? (std::size_t)_gpu->held_bytes() : 0;
  const std::size_t alloc = mb.allocated > held ? mb.allocated - held : 0;
  // What the GPU's working set has left beside everything else allocated,
  // and the RAM that can be had back, 5% kept from each.
  const std::size_t ws = genai::stream_gpu_working_set(mb.recommended);
  const std::size_t have = ws > alloc ? ws - alloc : 0;
  const std::size_t want = (std::size_t)((double)run / 0.95);
  const std::size_t phys =
      mb.available_physical == 0 ? 0 : mb.available_physical + held;
  const bool ph_ok = phys == 0 || want <= phys;
  if (want <= have && ph_ok) { return true; }
  const std::size_t room = phys == 0 ? have : std::min(have, phys);
  FlexData d = FlexData::make_object();
  auto o = d.as_object();
  o.insert("stage", FlexData::make_string(this->id()));
  o.insert("step", FlexData::make_string("edges"));
  o.insert("width", FlexData::make_uint((std::uint64_t)w));
  o.insert("height", FlexData::make_uint((std::uint64_t)h));
  o.insert("need", FlexData::make_uint(run));
  o.insert("have", FlexData::make_uint(room));
  host_report(session(), "memory", std::move(d));
  // The run is linear in the area: what would fit, with a tenth to spare.
  const double px = (double)w * (double)h;
  const double fit = 0.9 * px * (double)room / (double)want;
  *why = fmt("a {}x{} picture needs {:.2f} GB where {:.2f} GB is left; "
             "shrink it first (image-resample fit shrink_to_grid, "
             "max_pixels about {:.0f})", w, h, run / 1073741824.0,
             room / 1073741824.0, fit)();
  return false;
}

void
EdgeDetectStage::release_()
{
  if (_gpu) { _gpu->release_scratch(); }
  if (_scratch_stated > 0 && session() != nullptr &&
      session()->services() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(scratch_label_(), 0);
    }
  }
  _scratch_stated = 0;
  _stated_c = _stated_w = _stated_h = 0;
  revise_memory(StageMemory{});
}

void
EdgeDetectStage::reset_run_state()
{
  _scratch_stated = 0;
  _stated_c = _stated_w = _stated_h = 0;
  _warned_shape = false;
  _run_pictures = 0;
  _run_s = 0.0;
}

void
EdgeDetectStage::report_run_()
{
  if (_run_pictures == 0) { return; }
  session()->info(fmt("EdgeDetectStage('{}'): {} picture(s) edged in "
                      "{:.3f} s ({:.2f} ms each)", this->id(),
                      _run_pictures, _run_s, 1e3 * _run_s / _run_pictures));
}

Job
EdgeDetectStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    report_run_();
    release_();
    ctx.signal_done();
    co_return;
  }
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(p.get());
  int c = 0, h = 0, w = 0;
  if (tb != nullptr && tb->shape.size() == 3) {
    c = (int)tb->shape[0];
    h = (int)tb->shape[1];
    w = (int)tb->shape[2];
  } else if (tb != nullptr && tb->shape.size() == 2) {
    c = 1;
    h = (int)tb->shape[0];
    w = (int)tb->shape[1];
  }
  if (tb == nullptr || (c != 1 && c != 3 && c != 4) || h <= 0 || w <= 0 ||
      h > kMaxSide || w > kMaxSide ||
      (tb->dtype != TensorBeat::DType::U8 &&
       tb->dtype != TensorBeat::DType::F32 &&
       tb->dtype != TensorBeat::DType::F16)) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt("EdgeDetectStage('{}'): expects a planar picture "
                          "[C, H, W] (C 1, 3 or 4) or [H, W], u8, f16 or "
                          "f32, sides at most {}; got {}; the beat is "
                          "skipped", this->id(), kMaxSide, p->describe()));
    }
    co_return;
  }
  if (!_gpu) {
    auto* mc = session()->services()->metal_compute();
    std::string err;
    _gpu = edge::CannyGpu::create(mc, &err);
    if (!_gpu) {
      release_();
      session()->error(fmt("EdgeDetectStage('{}'): {}", this->id(), err));
      co_return;
    }
  }
  // The colour planes alone (alpha unread); a gray picture as itself.
  const int cin = c >= 3 ? 3 : 1;
  if (cin != _stated_c || w != _stated_w || h != _stated_h) {
    std::string why;
    if (!fits_(cin, w, h, &why)) {
      session()->warn(fmt("EdgeDetectStage('{}'): {}; the picture is "
                          "dropped", this->id(), why));
      co_return;
    }
  }
  revise_scratch_(cin, w, h);
  const std::size_t hw = (std::size_t)w * (std::size_t)h;
  const std::size_t n = hw * (std::size_t)cin;
  // A contiguous u8 picture is read in place; anything else is packed
  // into bytes first (booked: run_bytes' picture term).
  AlignedVector<std::uint8_t> packed;
  const std::uint8_t* src = nullptr;
  if (tb->dtype == TensorBeat::DType::U8 && tb->is_contiguous()) {
    src = tb->as_u8();
  } else {
    packed.resize(n);
    if (tb->dtype == TensorBeat::DType::U8) {
      pack_planes_(*tb, tb->as_u8(), cin, h, w, packed.data());
    } else if (tb->dtype == TensorBeat::DType::F32) {
      pack_planes_(*tb, tb->as_f32(), cin, h, w, packed.data());
    } else {
      pack_planes_(*tb,
                   reinterpret_cast<const _Float16*>(tb->as_f16()), cin,
                   h, w, packed.data());
    }
    src = packed.data();
  }
  edge::CannyParams cp = _canny;
  cp.gray = _canny.gray && cin == 3;
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = TensorBeat::DType::U8;
  if (_canny.out_channels == 1 && tb->shape.size() == 2) {
    out->shape = {h, w};
  } else {
    out->shape = {_canny.out_channels, h, w};
  }
  out->resize_contiguous(hw * (std::size_t)_canny.out_channels);
  out->sideband = tb->sideband;
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  if (!_gpu->run(src, cin, w, h, cp, out->as_u8(), &err)) {
    release_();
    session()->error(fmt("EdgeDetectStage('{}'): {}", this->id(), err));
    co_return;
  }
  _run_s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          t0)
                .count();
  ++_run_pictures;
  packed = AlignedVector<std::uint8_t>{};
  p.reset();
  co_await ctx.write(0, std::move(out));
}

VPIPE_REGISTER_STAGE(EdgeDetectStage)
VPIPE_REGISTER_SPEC(EdgeDetectStage, kSpec)

}  // namespace vpipe
