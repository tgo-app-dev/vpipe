#include "stages/vision/segment-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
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

enum Port : unsigned {
  kMasks = 0,
  kMask = 1,
  kForeground = 2,
  kRgba = 3,
  kSegments = 4,
};

// Booked until the first picture says.
constexpr int kPlanH = 1080, kPlanW = 1920;

constexpr SpecExtra kOutputs[] = {
  {spec_key::kChoices, "auto,probability,binary"},
};
constexpr SpecExtra kColorDtypes[] = {
  {spec_key::kChoices, "u8,f32"},
};
constexpr SpecExtra kTrackChoices[] = {
  {spec_key::kChoices, "auto,video,pictures,off"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr SpecExtra kAneInt8TierChoices[] = {
  {spec_key::kChoices, "token,token_plain"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the segmentation model: a models-DB key or the path of its "
          "folder or checkpoint: Sapiens 2 matting "
          "(facebook/sapiens2-matting-1b) or SAM 3 (facebook/sam3: every "
          "instance of `prompt`)",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "sapiens2-matting,sam3"},
  {.key = "prompt", .type = ConfigType::String, .required = false,
   .doc = "for a prompted model (SAM 3): what to find, a short noun phrase "
          "('child', 'red car', 'yellow school bus'); every instance of it "
          "is a mask. A beat's sideband `prompt` replaces it for that "
          "picture. Unread by Sapiens 2 matting"},
  {.key = "boxes", .type = ConfigType::Array, .required = false,
   .doc = "for SAM 3: exemplar boxes in the picture's pixels, [[x1, y1, "
          "x2, y2], ...] -- a fifth element 0 marks a box as negative "
          "('not this'), 1 (default) positive -- or objects {x1, y1, x2, "
          "y2, positive}; every instance like the positive ones is found. "
          "With `prompt`, both; alone, the release's default text. A "
          "beat's sideband `boxes` replaces them for that picture"},
  {.key = "points", .type = ConfigType::Array, .required = false,
   .doc = "for SAM 3's tracker: ONE object, by points in the picture's "
          "pixels, [[x, y], ...] -- a third element 0 marks a point as "
          "'not this', 1 (default) 'this' -- or objects {x, y, positive}. "
          "The same as `objects` [{id: 1, points: ...}]"},
  {.key = "objects", .type = ConfigType::Array, .required = false,
   .doc = "for SAM 3's tracker: the objects to segment, [{id, points, "
          "box}, ...] -- `points` as in `points`, `box` [x1, y1, x2, y2] "
          "in the picture's pixels, at least one of the two; `id` your "
          "own number (default the entry's position from 1). One mask an "
          "object, in the order they were first prompted, each labelled "
          "'object <id>'. A beat's sideband `objects` (or `points`) "
          "prompts on that picture: in a video, a new id starts an object "
          "there and a known one is prompted again"},
  {.key = "track", .type = ConfigType::String, .required = false,
   .doc = "how objects are segmented: 'video' (the pictures are one "
          "video's frames: the config's objects are prompted on the first "
          "and every object tracked from where it was prompted, its "
          "memories kept until the stream ends; with no objects, the "
          "video is tracked by `prompt` -- every instance it names, found "
          "on any frame, becomes an object with an id of its own, from 0 "
          "in the order found, up to max_instances), 'pictures' (each "
          "picture on its own, every object prompted on it), 'off' (no "
          "tracker: "
          "`prompt` / `boxes` find instances) or 'auto' (default: 'video' "
          "where `points` / `objects` are set, else 'off'). Loads SAM 3's "
          "tracker beside its detector",
   .def_str = "auto", .extra = kTrackChoices},
  {.key = "score_threshold", .type = ConfigType::Real, .required = false,
   .doc = "for a prompted model: an instance is kept when its score (its "
          "match to the prompt times the prompt's presence in the "
          "picture) is above this. Default 0.3, the release's",
   .def_real = 0.3},
  {.key = "max_instances", .type = ConfigType::Int, .required = false,
   .doc = "for a prompted model: at most this many instances a picture, "
          "the best by score (1-200; the plan books this many masks). "
          "Default 16",
   .def_int = 16},
  {.key = "output", .type = ConfigType::String, .required = false,
   .doc = "the masks' form: 'probability' (f32 in [0, 1]), 'binary' (u8 "
          "0 / 255, cut at mask_threshold) or 'auto' (default: "
          "probability for a matting model -- an alpha matte keeps its "
          "soft edges -- binary otherwise)",
   .def_str = "auto", .extra = kOutputs},
  {.key = "mask_threshold", .type = ConfigType::Real, .required = false,
   .doc = "where a binary mask is cut (a pixel is in above it), and where "
          "each object's box is measured. Default 0.5",
   .def_real = 0.5},
  {.key = "color_dtype", .type = ConfigType::String, .required = false,
   .doc = "the foreground and rgba pictures: 'u8' (default) or 'f32' in "
          "[0, 1]",
   .def_str = "u8", .extra = kColorDtypes},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the backbone's block projections on "
          "the int8 GEMM tiers. Matrix cores only (M5 and later): "
          "elsewhere it does nothing. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs: 'accurate' (default) quantizes each "
          "f16 weight per call at groups of 64; 'fast' and 'token' HOLD "
          "the projections int8 at a rotated group or per channel; "
          "'token_plain' the same unrotated",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK on the matrix "
          "cores for the backbone's attention. Matrix cores only (M5 and "
          "later): elsewhere it does nothing",
   .def_bool = false},
  {.key = "sage_pv8", .type = ConfigType::Bool, .required = false,
   .doc = "with sage_attn: the P*V in int8 too",
   .def_bool = false},
  {.key = "ane_ffn", .type = ConfigType::Bool, .required = false,
   .doc = "split the backbone's feed-forward by rows between the GPU and "
          "the Apple Neural Engine, concurrently (SAM 3's ViT: fp16 on the "
          "ANE, the exact GELU, its biases staged with it): one module, "
          "claimed from the resource plan, its weights staged per layer "
          "under the attention. The tier MEASURES both engines and keeps "
          "the GPU alone where that is faster. For an M4-class Mac, whose "
          "GPU has no int8 to offer; a layer an int8 tier holds keeps the "
          "GPU. Other families: nothing",
   .def_bool = false},
  {.key = "ane_qkv", .type = ConfigType::Bool, .required = false,
   .doc = "with ane_ffn: each layer's q, k and v too, as a second module "
          "(one matmul; the biases added on the GPU), split the same way "
          "and booked with it as one claim",
   .def_bool = false},
  {.key = "ane_rows", .type = ConfigType::Real, .required = false,
   .doc = "the ANE's share of each split's rows, rounded down to whole "
          "2048-row chunks; 0 (default) balances from the two engines' "
          "measured times",
   .def_real = 0.0},
  {.key = "ane_int8", .type = ConfigType::Bool, .required = false,
   .doc = "with ane_ffn and ane_qkv: the q / k / v module in INT8 (LOSSY, "
          "W8A8), rotated by ane_int8_tier 'token' (default) or not "
          "('token_plain'). The feed-forward keeps fp16. Needs macOS 26",
   .def_bool = false},
  {.key = "ane_int8_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 ane_int8 runs: 'token' (default; Walsh-Hadamard "
          "rotated per 256) or 'token_plain' (unrotated)",
   .def_str = "token", .extra = kAneInt8TierChoices},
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
};
const PortSpec kOports[] = {
  {.name = "masks",
   .doc = "[N, H, W], one plane an object found: f32 in [0, 1] or u8 0 / "
          "255 (`output`); N may be 0. Sideband `segments`: each object's "
          "label, score and box",
   .type = &typeid(TensorBeatPayload), .tags = "mask-frames,rgb-frames",
   .clock_group = 0},
  {.name = "mask",
   .doc = "[1, H, W]: the union of the masks (each pixel's largest), as "
          "`masks`' dtype -- create-mask's convention",
   .type = &typeid(TensorBeatPayload), .tags = "mask-frames,rgb-frames",
   .clock_group = 0},
  {.name = "foreground",
   .doc = "[3, H, W]: the objects' colour premultiplied by the union (a "
          "matting model's own foreground colour), u8 or f32 "
          "(`color_dtype`)",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
  {.name = "rgba",
   .doc = "[4, H, W]: the straight colour and the union as alpha -- a "
          "cut-out (sideband alpha_mode 'straight'), u8 or f32",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
  {.name = "segments",
   .doc = "FlexData {format 'vpipe.segments/1', frame_width, frame_height, "
          "family, soft, segments: [{index, label, score, x1, y1, x2, y2, "
          "area}], sideband}: each object found, its box in the picture's "
          "pixels (x2 / y2 one past the last), `area` its pixels above "
          "mask_threshold",
   .type = &typeid(FlexDataPayload), .tags = "segments", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "segment",
  .doc = "Segmentation: the masks of what is in a picture, one plane an "
         "object, at the picture's size -- with the union as a mask, the "
         "foreground and a cut-out. The model is chosen by hf_dir "
         "(Sapiens 2 matting: the people as a soft alpha matte; SAM 3: "
         "every instance of what `prompt` names).",
  .display_name = "Segment",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

// A beat's plane `c` of [C, ph, pw], element (y, x) as a float, read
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

std::uint8_t
byte_(float v)
{
  return (std::uint8_t)std::lrintf(std::min(std::max(v, 0.0f), 1.0f) *
                                    255.0f);
}

// A picture beat of `c` planes, u8 or f32.
std::unique_ptr<TensorBeatPayload>
picture_(int c, int h, int w, bool f32)
{
  auto b = std::make_unique<TensorBeatPayload>();
  b->dtype = f32 ? TensorBeat::DType::F32 : TensorBeat::DType::U8;
  b->shape = {c, h, w};
  b->resize_contiguous((std::size_t)c * h * w);
  return b;
}

void
put_(TensorBeatPayload& b, std::size_t i, float v)
{
  if (b.dtype == TensorBeat::DType::F32) {
    reinterpret_cast<float*>(b.as_u8())[i] = v;
  } else {
    b.as_u8()[i] = byte_(v);
  }
}

}  // namespace

SegmentStage::SegmentStage(const SessionContextIntf* s, std::string id,
                           std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<SegmentStage>(s, std::move(id), std::move(ip),
                             std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  const std::string out = attr_str("output");
  if (out == "auto" || out.empty()) {
    _output = Output::kAuto;
  } else if (out == "probability") {
    _output = Output::kProbability;
  } else if (out == "binary") {
    _output = Output::kBinary;
  } else {
    fail_config(fmt("SegmentStage('{}'): output '{}' is none of 'auto', "
                    "'probability', 'binary'", this->id(), out));
    return;
  }
  _mask_threshold = (float)attr_real("mask_threshold");
  if (!(_mask_threshold >= 0.0f && _mask_threshold < 1.0f)) {
    fail_config(fmt("SegmentStage('{}'): mask_threshold must be in [0, 1) "
                    "(got {})", this->id(), _mask_threshold));
    return;
  }
  const std::string cd = attr_str("color_dtype");
  if (cd != "u8" && cd != "f32" && !cd.empty()) {
    fail_config(fmt("SegmentStage('{}'): color_dtype '{}' is neither 'u8' "
                    "nor 'f32'", this->id(), cd));
    return;
  }
  _color_f32 = cd == "f32";
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      fail_config(fmt("SegmentStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  _query.prompt = attr_str("prompt");
  {
    std::string berr;
    if (!segment::parse_boxes(attr("boxes"), &_query.boxes, &berr)) {
      fail_config(fmt("SegmentStage('{}'): {}", this->id(), berr));
      return;
    }
  }
  {
    std::string perr;
    std::vector<segment::Point> pts;
    if (!segment::parse_points(attr("points"), &pts, &perr) ||
        !segment::parse_objects(attr("objects"), &_objects, &perr)) {
      fail_config(fmt("SegmentStage('{}'): {}", this->id(), perr));
      return;
    }
    if (!pts.empty()) {
      if (!_objects.empty()) {
        fail_config(fmt("SegmentStage('{}'): `points` is one object and "
                        "`objects` a list of them; give one of the two",
                        this->id()));
        return;
      }
      segment::ObjectPrompt o;
      o.id = 1;
      o.points = std::move(pts);
      _objects.push_back(std::move(o));
    }
  }
  {
    const std::string tk = attr_str("track");
    if (tk == "video") {
      _query.track = segment::Track::kVideo;
    } else if (tk == "pictures") {
      _query.track = segment::Track::kPictures;
    } else if (tk == "off") {
      _query.track = segment::Track::kOff;
    } else if (tk == "auto" || tk.empty()) {
      _query.track = _objects.empty() ? segment::Track::kOff
                                      : segment::Track::kVideo;
    } else {
      fail_config(fmt("SegmentStage('{}'): track '{}' is none of 'auto', "
                      "'video', 'pictures', 'off'", this->id(), tk));
      return;
    }
    if (_query.track == segment::Track::kOff && !_objects.empty()) {
      fail_config(fmt("SegmentStage('{}'): `points` / `objects` need the "
                      "tracker, and track is 'off'", this->id()));
      return;
    }
    // A video with no objects is tracked by what its prompt names; with
    // neither, the first beat's sideband says which. The plan books the
    // prompt's working set wherever it may be.
    _query.text_track =
        _query.track == segment::Track::kVideo && _objects.empty();
    if (_query.track == segment::Track::kVideo && !_objects.empty() &&
        !_query.prompt.empty()) {
      fail_config(fmt("SegmentStage('{}'): a video is tracked by its "
                      "`objects` / `points` or by its `prompt`; give one "
                      "of the two", this->id()));
      return;
    }
  }
  _query.score_threshold = (float)attr_real("score_threshold");
  if (!(_query.score_threshold >= 0.0f && _query.score_threshold < 1.0f)) {
    fail_config(fmt("SegmentStage('{}'): score_threshold must be in [0, "
                    "1) (got {})", this->id(), _query.score_threshold));
    return;
  }
  const std::int64_t mi = attr_int("max_instances");
  if ((int)_objects.size() > mi) {
    fail_config(fmt("SegmentStage('{}'): {} objects; max_instances ({}) "
                    "caps how many are tracked", this->id(),
                    _objects.size(), mi));
    return;
  }
  if (mi < 1 || mi > 200) {
    fail_config(fmt("SegmentStage('{}'): max_instances must be 1-200 (got "
                    "{})", this->id(), mi));
    return;
  }
  _query.max_instances = (int)mi;
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _ane_ffn = attr_bool("ane_ffn");
  _ane_qkv = _ane_ffn && attr_bool("ane_qkv");
  _ane_int8 = _ane_qkv && attr_bool("ane_int8");
  _ane_rows = (float)std::clamp(attr_real("ane_rows"), 0.0, 1.0);
  {
    const std::string t = attr_str("ane_int8_tier");
    if (!t.empty() && t != "token" && t != "token_plain") {
      fail_config(fmt("SegmentStage('{}'): ane_int8_tier must be 'token' "
                      "or 'token_plain'", this->id()));
    }
    _ane_int8_plain = _ane_int8 && t == "token_plain";
  }
  _autotune = attr_bool("autotune");
  if (_hf_dir.empty()) {
    fail_config(fmt("SegmentStage('{}'): `hf_dir` must name the "
                    "segmentation model (facebook/sapiens2-matting-1b, "
                    "facebook/sam3)",
                    this->id()));
  }
}

SegmentStage::~SegmentStage() = default;

const StageSpec&
SegmentStage::spec() const noexcept
{
  return kSpec;
}

std::string
SegmentStage::path_() const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  return rm.dir.empty() ? _hf_dir : rm.dir;
}

std::string
SegmentStage::scratch_label_() const
{
  return fmt("segment:{}", this->id())();
}

segment::Accel
SegmentStage::accel_() const
{
  auto* mc = session()->services()->metal_compute();
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  segment::Accel a;
  a.i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  a.autotune = _autotune;
  a.sage_attn = _sage_attn && mx;
  a.sage_pv8 = _sage_pv8 && mx;
  a.tracker = _query.track != segment::Track::kOff;
  a.ane_ffn = _ane_ffn && !_ane_denied;
  a.ane_qkv = a.ane_ffn && _ane_qkv;
  a.ane_rows = _ane_rows;
  a.ane_int8 = a.ane_qkv && _ane_int8;
  a.ane_int8_plain = a.ane_int8 && _ane_int8_plain;
  return a;
}

bool
SegmentStage::plan_(segment::Plan* out, std::string* err) const
{
  const std::string path = path_();
  const segment::Family* f = segment::family_for(path);
  if (f == nullptr) {
    if (err != nullptr) {
      *err = "no segmentation family knows this checkpoint (Sapiens 2 "
             "matting, SAM 3)";
    }
    return false;
  }
  return f->plan(path, accel_(), _query, out, err);
}

std::uint64_t
SegmentStage::run_bytes(int h, int w) const
{
  segment::Plan p;
  if (!plan_(&p, nullptr) || !p.run_bytes) { return 0; }
  const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
  // The stage's: a byte copy of the picture; the union as f32 (each
  // pixel's largest mask); the masks and their union as beats (f32 at
  // most); the foreground and the cut-out.
  const std::uint64_t mk = _output == Output::kBinary ? 1u : 4u;
  const std::uint64_t px = _color_f32 ? 4u : 1u;
  return p.run_bytes(h, w) + hw * 3u + hw * 4u +
         hw * mk * (std::uint64_t)(std::max(p.max_masks, 1) + 1) +
         hw * px * 7u;
}

std::vector<ResourceClaim>
SegmentStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  segment::Plan p;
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
  // The ANE's modules, as one unit: CoreML holds their bytes where no
  // other ledger here can see them. Granted at load.
  if (p.coreml > 0) {
    for (auto& c : model_memory::coreml_claims(ane_label_(),
                                               (std::size_t)p.coreml, 1,
                                               {})) {
      out.push_back(std::move(c));
    }
  }
  return out;
}

std::string
SegmentStage::ane_label_() const
{
  return fmt("ane-ffn/{}", this->id())();
}

void
SegmentStage::book_ane_()
{
  if (_ane_booked || !_runner || !_runner->ane_attempted()) { return; }
  _ane_booked = true;
  // What the modules hold at the chunk the first picture built them at, 0
  // where both declined.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch("coreml:" + ane_label_(),
                        _runner->ane_held_bytes());
  }
}

StageMemory
SegmentStage::declare_memory() const
{
  StageMemory m;
  if (_runner) {
    for (const auto& [file, held] : _runner->holdings()) {
      m.hold(file, held);
    }
  } else {
    segment::Plan p;
    if (!plan_(&p, nullptr)) { return m; }
    for (const auto& [file, held] : p.weights) { m.hold(file, held); }
  }
  m.scratch = _scratch_stated > 0 ? _scratch_stated
                                  : run_bytes(kPlanH, kPlanW);
  return m;
}

void
SegmentStage::revise_scratch_(int h, int w)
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
SegmentStage::fits_(int h, int w, std::string* why)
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
  o.insert("step", FlexData::make_string("segment"));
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
SegmentStage::load_()
{
  if (_runner) { return true; }
  const std::string path = path_();
  _family = segment::family_for(path);
  if (_family == nullptr) {
    session()->error(fmt("SegmentStage('{}'): '{}' is no segmentation "
                         "model this stage knows (Sapiens 2 matting: "
                         "facebook/sapiens2-matting-1b; SAM 3: "
                         "facebook/sam3)", this->id(), _hf_dir));
    return false;
  }
  // THE ANE, as the plan granted it (the decision taken here, after
  // every stage has claimed).
  _ane_denied = false;
  if (_ane_ffn && _family->takes_ane()) {
    segment::Plan p;
    const std::uint64_t bytes = plan_(&p, nullptr) ? p.coreml : 0;
    const bool granted =
        bytes > 0 && model_memory::coreml_grant(session(), ane_label_(),
                                                (std::size_t)bytes, 1) > 0;
    if (!granted) {
      session()->info(fmt(
          "SegmentStage('{}'): the ANE was asked for, but {}; the backbone "
          "keeps the GPU", this->id(),
          bytes == 0 ? "the int8 tier holds what it would stage"
                     : fmt("the plan left its modules ({} MB) no room",
                           bytes >> 20)()));
      _ane_denied = true;
    }
  } else if (_ane_ffn) {
    session()->info(fmt("SegmentStage('{}'): {} has no Neural Engine tier; "
                        "ane_ffn does nothing", this->id(),
                        _family->name()));
    _ane_denied = true;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  auto r = _family->load(session(), path, accel_(), &err);
  if (!r) {
    session()->error(fmt("SegmentStage('{}'): '{}': {}", this->id(), path,
                         err));
    return false;
  }
  _held.clear();
  auto* mgr = session()->services()->generative_model_manager();
  for (const auto& [file, held] : r->holdings()) {
    if (mgr != nullptr) { mgr->revise_declaration(file, held); }
    _held.push_back(file);
  }
  session()->info(fmt(
      "SegmentStage('{}'): {}; loaded in {:.1f} s", this->id(),
      r->describe(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count()));
  const segment::Accel a = accel_();
  if (a.tracker && !_family->takes_objects()) {
    session()->error(fmt("SegmentStage('{}'): {} tracks no objects; "
                         "`points` / `objects` / track need SAM 3",
                         this->id(), _family->name()));
    return false;
  }
  if (a.tracker && !_query.text_track &&
      (!_query.prompt.empty() || !_query.boxes.empty())) {
    session()->info(fmt("SegmentStage('{}'): with the tracker on, `prompt` "
                        "and `boxes` are unread", this->id()));
  }
  if (_query.text_track && !_query.boxes.empty()) {
    session()->info(fmt("SegmentStage('{}'): tracking by the prompt, "
                        "`boxes` are unread", this->id()));
  }
  if (!_family->takes_accel()) {
    if (_i8_tier >= 0 || _sage_attn) {
      session()->info(fmt("SegmentStage('{}'): {} runs no int8 or "
                          "SageAttention tier; i8_gemm / sage_attn do "
                          "nothing", this->id(), _family->name()));
    }
  } else if (_i8_tier >= 0 && a.i8_tier < 0) {
    session()->info(fmt("SegmentStage('{}'): i8_gemm asks for the matrix "
                        "cores' int8 pipe, which this GPU does not have; "
                        "the GEMMs stay f16", this->id()));
  }
  if (_sage_attn && !a.sage_attn) {
    session()->info(fmt("SegmentStage('{}'): sage_attn asks for the matrix "
                        "cores' attention, which this GPU does not have; "
                        "attention stays f16", this->id()));
  }
  _runner = std::move(r);
  _run_flops0 = _runner->flops_counted();
  _run_s = 0.0;
  ++_loads;
  return true;
}

void
SegmentStage::report_run_()
{
  if (!_runner || _emitted == 0) { return; }
  const std::uint64_t f = _runner->flops_counted() - _run_flops0;
  if (_ane_ffn && _runner->ane_attempted()) {
    const double all = (double)std::max(_runner->ane_split_rows(), 1L);
    session()->info(fmt(
        "SegmentStage('{}'): the Neural Engine took {:.0f}% of the "
        "backbone's q/k/v rows and {:.0f}% of its feed-forward rows in the "
        "last picture", this->id(), 100.0 * _runner->ane_qkv_rows() / all,
        100.0 * _runner->ane_ffn_rows() / all));
  }
  if (f == 0) { return; }
  session()->info(fmt(
      "SegmentStage('{}'): {} picture(s) in {:.2f} s: {:.3f} TFLOP, "
      "{:.2f} TFLOP/s", this->id(), _emitted, _run_s, f * 1e-12,
      _run_s > 0 ? f * 1e-12 / _run_s : 0.0));
}

void
SegmentStage::release_()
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
    if (_ane_ffn) { mgr->revise_scratch("coreml:" + ane_label_(), 0); }
  }
  _ane_booked = false;
  _held.clear();
  _scratch_stated = 0;
  _stated_h = _stated_w = 0;
  revise_memory(StageMemory{});
}

Job
SegmentStage::initialize(RuntimeContext&)
{
  load_();
  co_return;
}

void
SegmentStage::reset_run_state()
{
  if (_runner) { _runner->end_stream(); }
  _video_prompted = false;
  _video_ids.clear();
  _video_prompt.clear();
  _video_mode = 0;
  _warned_text_sb = false;
  _emitted = 0;
  _scratch_stated = 0;
  _stated_h = _stated_w = 0;
  _warned_shape = false;
}

Job
SegmentStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    if (_runner) { _runner->end_stream(); }
    _video_prompted = false;
    _video_ids.clear();
    _video_prompt.clear();
    _video_mode = 0;
    release_();
    ctx.signal_done();
    co_return;
  }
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
          "SegmentStage('{}'): expected one planar RGB picture a beat -- "
          "[3, H, W] or [4, H, W], u8, f16 or f32; got {}; skipping",
          this->id(), tb != nullptr ? tb->describe() : p->describe()));
    }
    co_return;
  }
  const int h = (int)tb->shape[1], w = (int)tb->shape[2];
  const std::size_t hw = (std::size_t)h * (std::size_t)w;
  // The picture's prompt: its sideband's, else the config's.
  segment::Query q = _query;
  if (tb->sideband.is_object()) {
    const std::string bp = bag::text(tb->sideband, "prompt");
    if (!bp.empty()) { q.prompt = bp; }
    if (bag::has(tb->sideband, "boxes")) {
      std::vector<segment::Box> bx;
      std::string berr;
      const FlexData v = tb->sideband.as_object().at("boxes");
      if (!segment::parse_boxes(v, &bx, &berr)) {
        session()->warn(fmt("SegmentStage('{}'): the beat's sideband {}; "
                            "the picture is dropped", this->id(), berr));
        co_return;
      }
      q.boxes = std::move(bx);
    }
  }
  if (q.text_track && _video_mode == 0) {
    // Neither objects nor a prompt in the config: the first beat's
    // sideband objects track objects, its prompt the prompt.
    const bool sb_objs = tb->sideband.is_object() &&
                         (bag::has(tb->sideband, "objects") ||
                          bag::has(tb->sideband, "points"));
    if (!_query.prompt.empty()) {
      _video_mode = 2;
    } else if (sb_objs) {
      _video_mode = 1;
    } else if (!q.prompt.empty()) {
      _video_mode = 2;
    }
  }
  if (q.text_track && _video_mode == 1) { q.text_track = false; }
  if (q.text_track) {
    // A video tracked by its prompt: the first frame's (the config's, else
    // the beat's sideband's) holds for the stream.
    if (_video_prompt.empty()) { _video_prompt = q.prompt; }
    const bool other = !q.prompt.empty() && q.prompt != _video_prompt;
    const bool objs = tb->sideband.is_object() &&
                      (bag::has(tb->sideband, "objects") ||
                       bag::has(tb->sideband, "points"));
    if ((other || objs) && !_warned_text_sb) {
      _warned_text_sb = true;
      session()->warn(fmt("SegmentStage('{}'): the video is tracked by "
                          "'{}'; a beat's other prompt or its object "
                          "prompts are unread", this->id(), _video_prompt));
    }
    q.prompt = _video_prompt;
    if (q.prompt.empty()) {
      if (!_warned_prompt) {
        _warned_prompt = true;
        session()->warn(fmt("SegmentStage('{}'): track is 'video' and "
                            "nothing says what to track: no objects or "
                            "prompt in the settings or the beat's sideband; "
                            "the picture is dropped", this->id()));
      }
      co_return;
    }
  } else if (q.track != segment::Track::kOff) {
    // This picture's object prompts: in a video the config's on the first
    // frame, then a beat's sideband's; on pictures the sideband's, else
    // the config's.
    std::vector<segment::ObjectPrompt> sb;
    bool has_sb = false;
    if (tb->sideband.is_object()) {
      std::string perr;
      bool ok = true;
      if (bag::has(tb->sideband, "objects")) {
        has_sb = true;
        ok = segment::parse_objects(tb->sideband.as_object().at("objects"),
                                    &sb, &perr);
      } else if (bag::has(tb->sideband, "points")) {
        has_sb = true;
        segment::ObjectPrompt o;
        o.id = 1;
        ok = segment::parse_points(tb->sideband.as_object().at("points"),
                                   &o.points, &perr);
        if (ok && !o.points.empty()) { sb.push_back(std::move(o)); }
      }
      if (!ok) {
        session()->warn(fmt("SegmentStage('{}'): the beat's sideband {}; "
                            "the picture is dropped", this->id(), perr));
        co_return;
      }
    }
    if (q.track == segment::Track::kVideo) {
      q.objects = _video_prompted ? std::vector<segment::ObjectPrompt>{}
                                  : _objects;
      for (segment::ObjectPrompt& o : sb) {
        bool found = false;
        for (segment::ObjectPrompt& e : q.objects) {
          if (e.id == o.id) {
            e = o;
            found = true;
          }
        }
        if (!found) { q.objects.push_back(std::move(o)); }
      }
      for (const segment::ObjectPrompt& o : q.objects) {
        if (std::find(_video_ids.begin(), _video_ids.end(), o.id) ==
            _video_ids.end()) {
          if ((int)_video_ids.size() >= q.max_instances) {
            session()->warn(fmt("SegmentStage('{}'): object {} would be "
                                "the {}th; max_instances caps them; the "
                                "picture is dropped", this->id(), o.id,
                                _video_ids.size() + 1));
            co_return;
          }
          _video_ids.push_back(o.id);
        }
      }
      if (!_video_prompted && q.objects.empty()) {
        if (!_warned_prompt) {
          _warned_prompt = true;
          session()->warn(fmt("SegmentStage('{}'): no object is prompted "
                              "yet (`points` / `objects`, or a beat's "
                              "sideband); the picture is dropped",
                              this->id()));
        }
        co_return;
      }
      _video_prompted = true;
    } else {
      q.objects = has_sb ? std::move(sb) : _objects;
      if ((int)q.objects.size() > q.max_instances) {
        session()->warn(fmt("SegmentStage('{}'): {} objects; max_instances "
                            "({}) caps them; the picture is dropped",
                            this->id(), q.objects.size(), q.max_instances));
        co_return;
      }
      if (q.objects.empty()) {
        if (!_warned_prompt) {
          _warned_prompt = true;
          session()->warn(fmt("SegmentStage('{}'): no object is prompted "
                              "on this picture; it is dropped",
                              this->id()));
        }
        co_return;
      }
    }
  } else if (_family->takes_prompt() && q.empty()) {
    if (!_warned_prompt) {
      _warned_prompt = true;
      session()->warn(fmt("SegmentStage('{}'): {} finds what a prompt "
                          "names, and neither `prompt` / `boxes` nor the "
                          "beat's sideband gives one; the picture is "
                          "dropped",
                          this->id(), _family->name()));
    }
    co_return;
  }
  if (h != _stated_h || w != _stated_w) {
    std::string why;
    if (!fits_(h, w, &why)) {
      session()->warn(fmt("SegmentStage('{}'): {}; the picture is dropped",
                          this->id(), why));
      co_return;
    }
  }
  revise_scratch_(h, w);
  // The picture as packed planar bytes, read through its strides (rows
  // padded, a sliced beat, floats rounded to a byte).
  std::vector<std::uint8_t> bytes(3 * hw);
  if (tb->dtype == TensorBeat::DType::U8 && tb->is_contiguous()) {
    std::memcpy(bytes.data(), tb->as_u8(), 3 * hw);
  } else {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        std::uint8_t* o = bytes.data() + ((std::size_t)c * h + y) * w;
        for (int x = 0; x < w; ++x) {
          const float v = at_(*tb, c, y, x);
          o[x] = tb->dtype == TensorBeat::DType::U8 ? (std::uint8_t)v
                                                     : byte_(v);
        }
      }
    }
  }
  segment::Result r;
  std::string err;
  const auto te = std::chrono::steady_clock::now();
  const bool seg_ok =
      _runner->segment(bytes.data(), w, h, (std::size_t)w, q, &r, &err);
  book_ane_();
  if (!seg_ok) {
    if (!ctx.stop_requested()) {
      session()->warn(fmt("SegmentStage('{}'): {}; the picture is dropped",
                          this->id(), err));
    }
    co_return;
  }
  _run_s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          te).count();
  const bool binary = _output == Output::kBinary ||
                      (_output == Output::kAuto && !r.soft);
  const float thr = _mask_threshold;
  // A mask value as output: the probability, or 0 / 1 cut at thr.
  auto val = [&](float v) {
    return binary ? (v > thr ? 1.0f : 0.0f) : v;
  };
  // The union, each pixel's largest mask value (as output).
  std::vector<float> uni(hw, 0.0f);
  for (int i = 0; i < r.masks; ++i) {
    const float* m = r.mask(i, hw);
    for (std::size_t k = 0; k < hw; ++k) {
      uni[k] = std::max(uni[k], val(m[k]));
    }
  }
  // The record: each object, its box and area.
  FlexData rec = FlexData::make_object();
  {
    FlexData list = FlexData::make_array();
    for (int i = 0; i < r.masks; ++i) {
      const segment::Segment& s = r.segments[(std::size_t)i];
      const float* m = r.mask(i, hw);
      std::uint64_t area = 0;
      for (std::size_t k = 0; k < hw; ++k) { area += m[k] > thr ? 1 : 0; }
      FlexData e = FlexData::make_object();
      auto o = e.as_object();
      o.insert("index", FlexData::make_uint((std::uint64_t)i));
      if (s.id >= 0) { o.insert("id", FlexData::make_int(s.id)); }
      o.insert("label", FlexData::make_string(s.label));
      o.insert("score", FlexData::make_real(s.score));
      o.insert("x1", FlexData::make_int(s.x1));
      o.insert("y1", FlexData::make_int(s.y1));
      o.insert("x2", FlexData::make_int(s.x2));
      o.insert("y2", FlexData::make_int(s.y2));
      o.insert("area", FlexData::make_uint(area));
      list.as_array().push_back(std::move(e));
    }
    auto o = rec.as_object();
    o.insert("format", FlexData::make_string("vpipe.segments/1"));
    o.insert("frame_width", FlexData::make_uint((std::uint64_t)w));
    o.insert("frame_height", FlexData::make_uint((std::uint64_t)h));
    o.insert("family", FlexData::make_string(_family->tag()));
    o.insert("soft", FlexData::make_bool(r.soft && !binary));
    o.insert("segments", std::move(list));
  }
  auto sideband = [&]() {
    return tb->sideband.is_object() ? tb->sideband : FlexData::make_object();
  };
  auto mask_beat = [&](int planes) {
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = binary ? TensorBeat::DType::U8 : TensorBeat::DType::F32;
    b->shape = {planes, h, w};
    b->resize_contiguous((std::size_t)planes * hw);
    return b;
  };
  if (ctx.has_consumers(kMasks)) {
    auto b = mask_beat(r.masks);
    for (int i = 0; i < r.masks; ++i) {
      const float* m = r.mask(i, hw);
      const std::size_t o = (std::size_t)i * hw;
      for (std::size_t k = 0; k < hw; ++k) { put_(*b, o + k, val(m[k])); }
    }
    FlexData sb = sideband();
    sb.as_object().insert("segments", rec.as_object().at("segments"));
    b->sideband = std::move(sb);
    co_await ctx.write(kMasks, std::move(b));
  }
  if (ctx.has_consumers(kMask)) {
    auto b = mask_beat(1);
    for (std::size_t k = 0; k < hw; ++k) { put_(*b, k, uni[k]); }
    b->sideband = sideband();
    co_await ctx.write(kMask, std::move(b));
  }
  // The colour premultiplied by the union, and the straight colour: a
  // matting family's own foreground where it makes one (unpremultiplied
  // by its own alpha, the union of a matte), else the picture's.
  auto premul = [&](int c, std::size_t k) {
    if (r.foreground) { return r.planes[(std::size_t)c * hw + k]; }
    return bytes[(std::size_t)c * hw + k] / 255.0f * uni[k];
  };
  auto straight = [&](int c, std::size_t k) {
    if (!r.foreground) { return bytes[(std::size_t)c * hw + k] / 255.0f; }
    const float a = r.masks > 0 ? r.mask(0, hw)[k] : 0.0f;
    const float f = r.planes[(std::size_t)c * hw + k];
    return a > 1.0f / 1024.0f ? std::min(f / a, 1.0f) : 0.0f;
  };
  if (ctx.has_consumers(kForeground)) {
    auto b = picture_(3, h, w, _color_f32);
    for (int c = 0; c < 3; ++c) {
      for (std::size_t k = 0; k < hw; ++k) {
        put_(*b, (std::size_t)c * hw + k, premul(c, k));
      }
    }
    b->sideband = sideband();
    co_await ctx.write(kForeground, std::move(b));
  }
  if (ctx.has_consumers(kRgba)) {
    auto b = picture_(4, h, w, _color_f32);
    for (int c = 0; c < 3; ++c) {
      for (std::size_t k = 0; k < hw; ++k) {
        put_(*b, (std::size_t)c * hw + k, straight(c, k));
      }
    }
    for (std::size_t k = 0; k < hw; ++k) { put_(*b, 3u * hw + k, uni[k]); }
    FlexData sb = sideband();
    bag::set_text(sb, sideband::kAlphaMode, "straight");
    b->sideband = std::move(sb);
    co_await ctx.write(kRgba, std::move(b));
  }
  if (ctx.has_consumers(kSegments)) {
    auto o = rec.as_object();
    o.insert("sideband", sideband());
    co_await ctx.write(kSegments,
                       std::make_unique<FlexDataPayload>(std::move(rec)));
  }
  ++_emitted;
}

VPIPE_REGISTER_STAGE(SegmentStage)
VPIPE_REGISTER_SPEC(SegmentStage, kSpec)

}  // namespace vpipe
