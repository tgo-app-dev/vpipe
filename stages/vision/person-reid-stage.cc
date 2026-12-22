#include "stages/vision/person-reid-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/host-report.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/personvit/metal-personvit.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/stream-sizing.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"
#include "stages/vision/detection-overlay-font5x7.h"
#include "stages/vision/pose-record.h"
#include "stages/vision/pose-render.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

constexpr unsigned kBoxesPort = 1;

// Booked until the first picture says.
constexpr int kPlanH = 1080, kPlanW = 1920;

constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr SpecExtra kFeatureChoices[] = {
  {spec_key::kChoices, "bnneck,backbone"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the re-identification model: a models-DB key or the path of "
          "its folder or checkpoint -- PersonViT "
          "(lakeAGI/PersonViTReID-msmt-vitb, -msmt-vits, -market-vitb, "
          "...)",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "person-reid"},
  {.key = "feature", .type = ConfigType::String, .required = false,
   .doc = "which feature names a person: 'bnneck' (default) the one after "
          "the model's BNNeck, which separates identities by a fixed "
          "similarity; 'backbone' the one before it, the release's "
          "evaluation feature (fine for ranking, poor for a threshold)",
   .def_str = "bnneck", .extra = kFeatureChoices},
  {.key = "match_threshold", .type = ConfigType::Real, .required = false,
   .doc = "a box's appearance names a known identity at this cosine "
          "similarity or more. 0 (default): the feature's own (0.5 after "
          "the BNNeck, 0.88 before it)",
   .def_real = 0.0},
  {.key = "trust_tracks", .type = ConfigType::Bool, .required = false,
   .doc = "a box whose track id (from byte-track) is already named keeps "
          "that identity without its appearance being asked. Default true",
   .def_bool = true},
  {.key = "switch_threshold", .type = ConfigType::Real, .required = false,
   .doc = "a tracked box keeps its track's identity unless its crop is "
          "good enough to judge and scores under this against it -- then "
          "the tracker has carried the track over to someone else (a cut, "
          "a crossing) and the box is matched afresh. 0 (default): 0.6 x "
          "match_threshold",
   .def_real = 0.0},
  {.key = "bank_size", .type = ConfigType::Int, .required = false,
   .doc = "features an identity remembers (its views: front, back, "
          "side); the oldest leaves when full. Default 16",
   .def_int = 16},
  {.key = "forget_after", .type = ConfigType::Int, .required = false,
   .doc = "an identity unseen for this many frames is forgotten. 0 "
          "(default): never",
   .def_int = 0},
  {.key = "max_identities", .type = ConfigType::Int, .required = false,
   .doc = "identities kept at most; past it the longest unseen leaves. "
          "Default 1024",
   .def_int = 1024},
  {.key = "track_memory", .type = ConfigType::Int, .required = false,
   .doc = "frames a track id's identity is remembered after the track "
          "was last seen. Default 300",
   .def_int = 300},
  {.key = "min_box_height", .type = ConfigType::Real, .required = false,
   .doc = "a box shorter than this many pixels is matched but never "
          "remembered (a new identity, a bank entry): its crop is too "
          "small to describe anyone. Default 64",
   .def_real = 64.0},
  {.key = "update_min_score", .type = ConfigType::Real, .required = false,
   .doc = "a box is remembered only at this detection score or more. "
          "Default 0.5",
   .def_real = 0.5},
  {.key = "max_overlap", .type = ConfigType::Real, .required = false,
   .doc = "a box covered more than this fraction by another person's box "
          "is matched but not remembered (its crop holds two people). "
          "Default 0.5",
   .def_real = 0.5},
  {.key = "require_torso", .type = ConfigType::Bool, .required = false,
   .doc = "with a pose record on the boxes iport: a person is remembered "
          "only with both shoulders and both hips at min_keypoint_score "
          "or more. Default true",
   .def_bool = true},
  {.key = "min_keypoint_score", .type = ConfigType::Real, .required = false,
   .doc = "a keypoint counts as visible at this score or more (with "
          "require_torso). Default 0.3",
   .def_real = 0.3},
  {.key = "min_box_score", .type = ConfigType::Real, .required = false,
   .doc = "a person's box is read at this score or more. Default 0.3",
   .def_real = 0.3},
  {.key = "person_class", .type = ConfigType::Int, .required = false,
   .doc = "the boxes' class_id of a person, where a detection carries no "
          "class_name (\"person\" otherwise). Default 0 (COCO's)",
   .def_int = 0},
  {.key = "max_persons", .type = ConfigType::Int, .required = false,
   .doc = "at most this many persons a picture, the highest-scoring "
          "boxes first. 0 (default): every one",
   .def_int = 0},
  {.key = "flip_test", .type = ConfigType::Bool, .required = false,
   .doc = "each crop and its mirror, the two features averaged (twice "
          "the work; not the release's evaluation). Default false",
   .def_bool = false},
  {.key = "batch", .type = ConfigType::Int, .required = false,
   .doc = "crops a forward, 1 .. 64. Default 16",
   .def_int = 16},
  {.key = "emit_embeddings", .type = ConfigType::Bool, .required = false,
   .doc = "each person in the record carries its feature (`embedding`, "
          "D numbers). Default true",
   .def_bool = true},
  {.key = "gallery_path", .type = ConfigType::String, .required = false,
   .doc = "a JSON file of identities (vpipe.reid-gallery/1): read at the "
          "first picture where it exists, written at the end of the "
          "stream -- so identities carry from one run, or one camera, to "
          "the next. A `name` typed onto an identity there rides its "
          "boxes as person_name",
   .is_path = true},
  {.key = "thickness", .type = ConfigType::Int, .required = false,
   .doc = "the overlay's box width in pixels. 0 (default): by the "
          "picture's size",
   .def_int = 0},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the backbone's block projections on "
          "the int8 GEMM tiers. Matrix cores only (M5 and later): "
          "elsewhere it does nothing. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs: 'accurate' (default; int8 only from "
          "8 crops a forward), 'fast', 'token' or 'token_plain' (the "
          "rotated tiers are as close as the BNNeck feature needs; plain "
          "drifts 2-3x more)",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "autotune", .type = ConfigType::Bool, .required = false,
   .doc = "whether the int8 accurate tier's split-K tuner MEASURES. "
          "Default true",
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
   .doc = "OPTIONAL: yolo-detection's or byte-track's record, or "
          "pose-estimate's (vpipe.pose/1), one a picture: its persons "
          "are the boxes re-identified. Unwired: the whole picture is one "
          "person",
   .type = &typeid(FlexDataPayload), .tags = "detections",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "persons",
   .doc = "the boxes record as it came (unwired: a detection record of "
          "the picture), each person gaining person_id, reid_similarity, "
          "new_person, track_switch (its track was someone else's), "
          "person_name (a named identity) and embedding",
   .type = &typeid(FlexDataPayload), .tags = "detections",
   .clock_group = 0},
  {.name = "embeddings",
   .doc = "f32 [N, D]: the persons' features in the record's order, "
          "sideband person_ids and track_ids",
   .type = &typeid(TensorBeatPayload), .clock_group = 0},
  {.name = "overlay",
   .doc = "u8 [3, H, W]: the picture with each person's box in its "
          "identity's colour and its id",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "person-reid",
  .doc = "Person re-identification: each person's appearance feature and "
         "a persistent identity, kept when they leave and come back or a "
         "tracker loses them. The persons from a detector's or tracker's "
         "boxes, or a pose record (whose keypoints judge each crop); the "
         "record handed on with person_id on each. The model is chosen by "
         "hf_dir (PersonViT).",
  .display_name = "Person Re-ID",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

std::uint8_t u8_of_(std::uint8_t v) { return v; }

template <typename T>
std::uint8_t
u8_of_(T x)
{
  const float v = (float)x * 255.0f;
  return (std::uint8_t)std::lrintf(std::min(std::max(v, 0.0f), 255.0f));
}

// The colour planes of a [C, H, W] beat at element strides (sc, sy, sx),
// as packed planar bytes.
template <typename T>
void
pack_planes_(const T* base, std::int64_t sc, std::int64_t sy,
             std::int64_t sx, int h, int w, std::uint8_t* dst)
{
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      const T* row = base + c * sc + (std::int64_t)y * sy;
      std::uint8_t* o = dst + ((std::size_t)c * h + y) * (std::size_t)w;
      for (int x = 0; x < w; ++x) { o[x] = u8_of_(row[(std::int64_t)x * sx]); }
    }
  }
}

// An identity's colour: hues by the golden angle, bright and saturated.
void
id_color_(std::int64_t id, std::uint8_t out[3])
{
  if (id < 0) {
    out[0] = out[1] = out[2] = 160;
    return;
  }
  const double h = std::fmod((double)id * 0.6180339887498949, 1.0) * 6.0;
  const int i = (int)h;
  const double f = h - i, v = 255.0, s = 0.85;
  const double p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
  double r = v, g = t, b = p;
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
  }
  out[0] = (std::uint8_t)r;
  out[1] = (std::uint8_t)g;
  out[2] = (std::uint8_t)b;
}

void
fill_rect_(pose::draw::Image& img, int x0, int y0, int x1, int y1,
           const std::uint8_t c[3])
{
  x0 = std::max(x0, 0);
  y0 = std::max(y0, 0);
  x1 = std::min(x1, img.w);
  y1 = std::min(y1, img.h);
  const std::size_t plane = (std::size_t)img.w * (std::size_t)img.h;
  for (int y = y0; y < y1; ++y) {
    for (int x = x0; x < x1; ++x) {
      const std::size_t o = (std::size_t)y * img.w + x;
      img.p[o] = c[0];
      img.p[plane + o] = c[1];
      img.p[2 * plane + o] = c[2];
    }
  }
}

// Text in the 5 x 7 font at `scale`, its top-left at (x, y), on a filled
// background.
void
label_(pose::draw::Image& img, int x, int y, const std::string& text,
       int scale, const std::uint8_t bg[3])
{
  const std::uint8_t fg[3] = {0, 0, 0};
  const int pad = scale;
  const int gw = (kFontGlyphW + 1) * scale;
  fill_rect_(img, x, y, x + (int)text.size() * gw + 2 * pad,
             y + kFontGlyphH * scale + 2 * pad, bg);
  for (std::size_t i = 0; i < text.size(); ++i) {
    const unsigned char ch = (unsigned char)text[i];
    const FontGlyph& g = ch >= 0x20 && ch < 0x7F ? kFont5x7[ch - 0x20]
                                                 : kFontMissing;
    for (int r = 0; r < kFontGlyphH; ++r) {
      for (int cidx = 0; cidx < kFontGlyphW; ++cidx) {
        if (((g[(std::size_t)r] >> (4 - cidx)) & 1) == 0) { continue; }
        const int px = x + pad + (int)i * gw + cidx * scale;
        const int py = y + pad + r * scale;
        fill_rect_(img, px, py, px + scale, py + scale, fg);
      }
    }
  }
}

// The keypoint indices of a skeleton's shoulders and hips, -1 each where
// it has none.
std::array<int, 4>
torso_indices_(const genai::pose::Skeleton& sk)
{
  static const char* const kNames[4] = {"left_shoulder", "right_shoulder",
                                        "left_hip", "right_hip"};
  std::array<int, 4> out = {-1, -1, -1, -1};
  for (int k = 0; k < 4; ++k) {
    for (int i = 0; i < sk.count; ++i) {
      if (std::string(sk.keypoints[i].name) == kNames[k]) {
        out[(std::size_t)k] = i;
        break;
      }
    }
  }
  return out;
}

}  // namespace

PersonReidStage::PersonReidStage(const SessionContextIntf* s, std::string id,
                                 std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<PersonReidStage>(s, std::move(id), std::move(ip),
                                std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  const std::string feat = attr_str("feature");
  _bnneck = feat != "backbone";
  if (feat != "bnneck" && feat != "backbone" && !feat.empty()) {
    fail_config(fmt("PersonReidStage('{}'): feature must be 'bnneck' or "
                    "'backbone' (got '{}')", this->id(), feat));
    return;
  }
  _threshold_asked = attr_real("match_threshold");
  _gopt.trust_tracks = attr_bool("trust_tracks");
  _switch_asked = attr_real("switch_threshold");
  _gopt.bank_size = (int)attr_int("bank_size");
  _gopt.forget_after = (int)attr_int("forget_after");
  _gopt.max_identities = (int)attr_int("max_identities");
  _gopt.track_memory = (int)attr_int("track_memory");
  _min_box_height = attr_real("min_box_height");
  _update_min_score = attr_real("update_min_score");
  _max_overlap = attr_real("max_overlap");
  _require_torso = attr_bool("require_torso");
  _min_kpt_score = attr_real("min_keypoint_score");
  _min_box_score = attr_real("min_box_score");
  _person_class = (int)attr_int("person_class");
  _max_persons = (int)attr_int("max_persons");
  _flip_test = attr_bool("flip_test");
  _batch = (int)attr_int("batch");
  _emit_embeddings = attr_bool("emit_embeddings");
  _gallery_path = attr_str("gallery_path");
  _thickness = (int)attr_int("thickness");
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      fail_config(fmt("PersonReidStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  _autotune = attr_bool("autotune");
  if (_hf_dir.empty()) {
    fail_config(fmt("PersonReidStage('{}'): `hf_dir` must name the "
                    "re-identification model "
                    "(lakeAGI/PersonViTReID-msmt-vitb, ...)", this->id()));
    return;
  }
  if (_threshold_asked < 0.0 || _threshold_asked > 1.0 ||
      _switch_asked < 0.0 || _switch_asked > 1.0) {
    fail_config(fmt("PersonReidStage('{}'): match_threshold and "
                    "switch_threshold must be in 0 .. 1 (0: by the "
                    "feature)", this->id()));
    return;
  }
  if (_batch < 1 || _batch > 64 || _gopt.bank_size < 1 ||
      _gopt.bank_size > 256 || _gopt.forget_after < 0 ||
      _gopt.max_identities < 1 || _gopt.track_memory < 0 ||
      _max_persons < 0 || _thickness < 0 || _thickness > 64) {
    fail_config(fmt("PersonReidStage('{}'): batch must be 1 .. 64, "
                    "bank_size 1 .. 256, max_identities 1 or more, "
                    "forget_after / track_memory / max_persons 0 or more, "
                    "thickness 0 .. 64", this->id()));
    return;
  }
  if (_max_overlap < 0.0 || _max_overlap > 1.0 || _min_box_height < 0.0) {
    fail_config(fmt("PersonReidStage('{}'): max_overlap must be in 0 .. 1 "
                    "and min_box_height 0 or more", this->id()));
    return;
  }
}

PersonReidStage::~PersonReidStage() = default;

const StageSpec&
PersonReidStage::spec() const noexcept
{
  return kSpec;
}

std::string
PersonReidStage::path_() const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  return rm.dir.empty() ? _hf_dir : rm.dir;
}

std::string
PersonReidStage::scratch_label_() const
{
  return fmt("person-reid:{}", this->id())();
}

reid::Options
PersonReidStage::options_() const
{
  auto* mc = session()->services()->metal_compute();
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  reid::Options o;
  o.bnneck = _bnneck;
  o.flip_test = _flip_test;
  o.batch = _batch;
  o.i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  o.autotune = _autotune;
  return o;
}

bool
PersonReidStage::plan_(reid::Plan* out, std::string* err) const
{
  const std::string path = path_();
  const reid::Family* f = reid::family_for(path);
  if (f == nullptr) {
    if (err != nullptr) {
      *err = "no re-identification family knows this checkpoint "
             "(PersonViT today)";
    }
    return false;
  }
  return f->plan(path, options_(), out, err);
}

std::uint64_t
PersonReidStage::run_bytes(int h, int w, int persons) const
{
  reid::Plan p;
  if (!plan_(&p, nullptr) || !p.run_bytes) { return 0; }
  const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
  // The picture packed to bytes (a strided or float beat), the overlay.
  std::uint64_t b = p.run_bytes(h, w) + hw * 3u + hw * 3u;
  // Each person's feature: the model's output (4 B a number), the
  // embeddings beat (4), the record's `embedding` (8, a vector of doubles
  // grown by doubling: 16).
  b += (std::uint64_t)std::max(persons, 1) * (std::uint64_t)p.dim * 24u;
  // The gallery at its cap, and while its file is still to be read the
  // parse of it (its text's strings, a little more).
  reid::GalleryOptions g = _gopt;
  b += reid::Gallery::bytes_for(p.dim, g);
  if (!_gallery && !_gallery_path.empty()) {
    std::error_code ec;
    const auto fs = std::filesystem::file_size(_gallery_path, ec);
    if (!ec) { b += (std::uint64_t)fs + (std::uint64_t)fs / 4u + 65536u; }
  }
  return b;
}

std::vector<ResourceClaim>
PersonReidStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  reid::Plan p;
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
PersonReidStage::declare_memory() const
{
  StageMemory m;
  if (_runner) {
    for (const auto& [file, held] : _runner->holdings()) {
      m.hold(file, held);
    }
  } else {
    reid::Plan p;
    if (!plan_(&p, nullptr)) { return m; }
    for (const auto& [file, held] : p.weights) { m.hold(file, held); }
  }
  m.scratch = _scratch_stated > 0 ? _scratch_stated
                                  : run_bytes(kPlanH, kPlanW);
  return m;
}

void
PersonReidStage::revise_scratch_(int h, int w, int persons)
{
  persons = std::max(persons, kPlanPersons);
  if (!_runner ||
      (h == _stated_h && w == _stated_w && persons <= _stated_persons)) {
    return;
  }
  _stated_h = h;
  _stated_w = w;
  _stated_persons = std::max(persons, _stated_persons);
  const std::uint64_t bytes = run_bytes(h, w, _stated_persons);
  if (bytes == 0 || bytes == _scratch_stated) { return; }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(scratch_label_(), bytes);
  }
  revise_memory(declare_memory());
}

bool
PersonReidStage::fits_(int h, int w, int persons, std::string* why)
{
  auto* mc = session()->services()->metal_compute();
  const std::uint64_t run =
      run_bytes(h, w, std::max({persons, kPlanPersons, _stated_persons}));
  if (mc == nullptr || run == 0) { return true; }
  const auto mb = mc->memory_budget();
  if (mb.recommended == 0) { return true; }
  const std::size_t ws = genai::stream_gpu_working_set(mb.recommended);
  const std::size_t have = ws > mb.allocated ? ws - mb.allocated : 0;
  // What this stage already holds is free to it.
  const std::size_t ours = (std::size_t)std::min<std::uint64_t>(
      run, _scratch_stated);
  const std::size_t want =
      (std::size_t)((double)(run > ours ? run - ours : 0) / 0.95);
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
  o.insert("step", FlexData::make_string("reid"));
  o.insert("width", FlexData::make_uint((std::uint64_t)w));
  o.insert("height", FlexData::make_uint((std::uint64_t)h));
  o.insert("need", FlexData::make_uint(run));
  o.insert("have", FlexData::make_uint(room));
  host_report(session(), "memory", std::move(d));
  *why = fmt("a {}x{} picture needs {:.1f} GB to re-identify where {:.1f} "
             "GB is left", w, h, run / 1073741824.0, room / 1073741824.0)();
  return false;
}

bool
PersonReidStage::load_()
{
  if (_runner) { return true; }
  const std::string path = path_();
  _family = reid::family_for(path);
  if (_family == nullptr) {
    std::string why;
    {
      std::string e;
      genai::MetalPersonVit::Config c;
      const std::string f = genai::MetalPersonVit::checkpoint_file(path, &e);
      if (!f.empty()) { genai::MetalPersonVit::config_from_file(f, &c, &e); }
      why = e;
    }
    session()->error(fmt("PersonReidStage('{}'): '{}' is no "
                         "re-identification model this stage knows "
                         "(PersonViT: lakeAGI/PersonViTReID-msmt-vitb, "
                         "...){}", this->id(), _hf_dir,
                         why.empty() ? std::string() : ": " + why));
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  auto r = _family->load(session(), path, options_(), &err);
  if (!r) {
    session()->error(fmt("PersonReidStage('{}'): '{}': {}", this->id(),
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
  _threshold = _threshold_asked > 0.0 ? (float)_threshold_asked
                                      : r->default_threshold();
  session()->info(fmt(
      "PersonReidStage('{}'): {}; identities at cosine {:.2f}; loaded in "
      "{:.1f} s", this->id(), r->describe(), _threshold,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count()));
  if (_i8_tier >= 0 && options_().i8_tier < 0) {
    session()->info(fmt("PersonReidStage('{}'): i8_gemm asks for the "
                        "matrix cores' int8 pipe, which this GPU does not "
                        "have; the GEMMs stay f16", this->id()));
  }
  _runner = std::move(r);
  _run_flops0 = _runner->flops_counted();
  _run_s = 0.0;
  _run_persons = 0;
  ++_loads;
  return true;
}

void
PersonReidStage::report_run_()
{
  if (!_runner || _run_persons == 0) { return; }
  const std::uint64_t f = _runner->flops_counted() - _run_flops0;
  session()->info(fmt(
      "PersonReidStage('{}'): {} picture(s), {} person(s) re-identified in "
      "{:.2f} s ({:.3f} TFLOP, {:.2f} TFLOP/s); {} identities",
      this->id(), _emitted, _run_persons, _run_s, f * 1e-12,
      _run_s > 0 ? f * 1e-12 / _run_s : 0.0,
      _gallery ? _gallery->size() : 0));
}

void
PersonReidStage::release_()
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
  _identities = _gallery ? _gallery->size() : 0;
  _gallery.reset();
  _gallery_path = attr_str("gallery_path");
  std::vector<std::uint8_t>().swap(_packed);
  _scratch_stated = 0;
  _stated_h = _stated_w = _stated_persons = 0;
  revise_memory(StageMemory{});
}

bool
PersonReidStage::ensure_gallery_()
{
  if (_gallery) { return true; }
  if (!_runner) { return false; }
  reid::GalleryOptions g = _gopt;
  g.match_threshold = _threshold;
  g.switch_threshold = _switch_asked > 0.0 ? (float)_switch_asked
                                           : 0.6f * _threshold;
  _gallery = std::make_unique<reid::Gallery>(_runner->dim(), g);
  if (_gallery_path.empty()) { return true; }
  std::error_code ec;
  if (!std::filesystem::exists(_gallery_path, ec)) {
    session()->info(fmt("PersonReidStage('{}'): no gallery at '{}' yet; "
                        "it is written at the end of the stream",
                        this->id(), _gallery_path));
    return true;
  }
  std::ifstream in(_gallery_path);
  std::string err;
  FlexData d;
  try {
    d = FlexData::from_json(in);
  } catch (const std::exception& e) {
    err = e.what();
  }
  if (err.empty()) { _gallery->from_flex(d, &err); }
  if (!err.empty()) {
    session()->warn(fmt("PersonReidStage('{}'): the gallery '{}' is not "
                        "read ({}); starting with none, and it is NOT "
                        "written over", this->id(), _gallery_path, err));
    _gallery_path.clear();   // keep the file as it was
    return true;
  }
  session()->info(fmt("PersonReidStage('{}'): {} identities read from "
                      "'{}'", this->id(), _gallery->size(), _gallery_path));
  return true;
}

void
PersonReidStage::save_gallery_()
{
  if (!_gallery || _gallery_path.empty()) { return; }
  const std::string tmp = _gallery_path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (!_gallery->write_json(out) || !(out.flush())) {
      session()->warn(fmt("PersonReidStage('{}'): the gallery could not be "
                          "written to '{}'", this->id(), tmp));
      return;
    }
  }
  std::error_code ec;
  std::filesystem::rename(tmp, _gallery_path, ec);
  if (ec) {
    session()->warn(fmt("PersonReidStage('{}'): the gallery could not be "
                        "moved into place at '{}': {}", this->id(),
                        _gallery_path, ec.message()));
    return;
  }
  session()->info(fmt("PersonReidStage('{}'): {} identities written to "
                      "'{}'", this->id(), _gallery->size(), _gallery_path));
}

Job
PersonReidStage::initialize(RuntimeContext&)
{
  load_();
  co_return;
}

void
PersonReidStage::reset_run_state()
{
  _emitted = 0;
  _scratch_stated = 0;
  _stated_h = _stated_w = _stated_persons = 0;
  _warned_shape = false;
  _warned_boxes = false;
  _gallery.reset();     // a launch starts from the gallery file, or none
  _gallery_path = attr_str("gallery_path");
}

std::vector<PersonReidStage::Candidate>
PersonReidStage::candidates(const FlexData& rec, int w, int h,
                            std::string* key) const
{
  std::vector<Candidate> out;
  key->clear();
  if (rec.is_null()) {
    Candidate c;
    c.box = {0.0f, 0.0f, (float)w, (float)h};
    out.push_back(c);
    return out;
  }
  if (!rec.is_object()) { return out; }
  auto root = rec.as_object();
  double sx = 1.0, sy = 1.0;
  if (root.contains("frame_width") && root.contains("frame_height")) {
    const double fw = root.at("frame_width").as_real(0.0);
    const double fh = root.at("frame_height").as_real(0.0);
    if (fw > 0.0 && fh > 0.0) {
      sx = (double)w / fw;
      sy = (double)h / fh;
    }
  }
  const bool posed = root.contains("format") &&
                     root.at("format").as_string("") == pose::kRecordFormat;
  *key = posed ? "persons" : "detections";
  if (!root.contains(*key)) { return out; }
  const FlexData arr = root.at(*key);
  if (!arr.is_array()) { return out; }
  // A pose record's skeleton names its torso.
  std::array<int, 4> torso = {-1, -1, -1, -1};
  int kpts = 0;
  if (posed) {
    pose::Record r;
    std::string e;
    if (pose::from_flex(rec, &r, &e) && r.skeleton != nullptr) {
      torso = torso_indices_(*r.skeleton);
      kpts = r.skeleton->count;
    }
  }
  auto av = arr.as_array();
  for (std::size_t i = 0; i < av.size(); ++i) {
    const FlexData e = av.at(i);
    if (!e.is_object()) { continue; }
    auto d = e.as_object();
    if (!d.contains("x1") || !d.contains("y1") || !d.contains("x2") ||
        !d.contains("y2")) {
      continue;
    }
    bool person = true;
    if (!posed) {
      if (d.contains("class_name")) {
        person = d.at("class_name").as_string("") == "person";
      } else if (d.contains("class_id")) {
        person = d.at("class_id").as_int(-1) == _person_class;
      }
    }
    if (!person) { continue; }
    const char* sk = posed ? "box_score" : "score";
    const double score = d.contains(sk) ? d.at(sk).as_real(0.0) : 1.0;
    if (score < _min_box_score) { continue; }
    Candidate c;
    c.index = i;
    c.box.x1 = (float)(d.at("x1").as_real(0.0) * sx);
    c.box.y1 = (float)(d.at("y1").as_real(0.0) * sy);
    c.box.x2 = (float)(d.at("x2").as_real(0.0) * sx);
    c.box.y2 = (float)(d.at("y2").as_real(0.0) * sy);
    int x0, y0, x1, y1;
    if (!reid::crop_rect(c.box, w, h, &x0, &y0, &x1, &y1)) { continue; }
    c.score = (float)score;
    c.track_id = d.contains("track_id") ? d.at("track_id").as_int(-1) : -1;
    if (posed && kpts > 0 && d.contains("keypoints") &&
        torso[0] >= 0 && torso[1] >= 0 && torso[2] >= 0 && torso[3] >= 0) {
      const FlexData kp = d.at("keypoints");
      if (kp.is_array() && (int)kp.as_array().size() == 3 * kpts) {
        auto ka = kp.as_array();
        c.keypoints = true;
        for (int t : torso) {
          if (ka.at((std::size_t)(3 * t + 2)).as_real(0.0) <
              _min_kpt_score) {
            c.torso = false;
          }
        }
      }
    }
    out.push_back(c);
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const Candidate& a, const Candidate& b) {
                     return a.score > b.score;
                   });
  if (_max_persons > 0 && (int)out.size() > _max_persons) {
    out.resize((std::size_t)_max_persons);
  }
  return out;
}

std::vector<bool>
PersonReidStage::rememberable(const std::vector<Candidate>& cs) const
{
  std::vector<bool> ok(cs.size(), true);
  for (std::size_t i = 0; i < cs.size(); ++i) {
    const reid::Box& a = cs[i].box;
    const double area = (double)(a.x2 - a.x1) * (double)(a.y2 - a.y1);
    if ((double)(a.y2 - a.y1) < _min_box_height ||
        cs[i].score < _update_min_score ||
        (_require_torso && cs[i].keypoints && !cs[i].torso)) {
      ok[i] = false;
      continue;
    }
    // Covered by another person's box: the largest share any one covers.
    for (std::size_t j = 0; j < cs.size() && ok[i]; ++j) {
      if (j == i) { continue; }
      const reid::Box& b = cs[j].box;
      const double iw = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
      const double ih = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
      if (iw > 0 && ih > 0 && area > 0 &&
          iw * ih / area > _max_overlap) {
        ok[i] = false;
      }
    }
  }
  return ok;
}

Job
PersonReidStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    save_gallery_();
    release_();
    ctx.signal_done();
    co_return;
  }
  const bool boxed = ctx.iport_connected(kBoxesPort);
  FlexData rec;
  if (boxed) {
    if (auto bp = co_await ctx.read(kBoxesPort)) {
      if (const auto* fd = dynamic_cast<const FlexDataPayload*>(bp.get())) {
        rec = fd->data;
      }
    }
  }
  if (!_runner || !ensure_gallery_()) { co_return; }  // said at launch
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
          "PersonReidStage('{}'): expected one planar RGB picture a beat "
          "-- [3, H, W] or [4, H, W], u8, f16 or f32; got {}; skipping",
          this->id(), tb != nullptr ? tb->describe() : p->describe()));
    }
    co_return;
  }
  const int h = (int)tb->shape[1], w = (int)tb->shape[2];
  const std::size_t hw = (std::size_t)h * (std::size_t)w;
  if (boxed && !rec.is_object()) {
    if (!_warned_boxes) {
      _warned_boxes = true;
      session()->warn(fmt("PersonReidStage('{}'): a boxes beat is not a "
                          "detection or pose record; no person "
                          "re-identified", this->id()));
    }
  }
  std::string key;
  const std::vector<Candidate> cs =
      candidates(boxed ? (rec.is_object() ? rec : FlexData::make_object())
                       : FlexData{},
                 w, h, &key);
  const int persons = (int)cs.size();
  if (h != _stated_h || w != _stated_w || persons > _stated_persons) {
    std::string why;
    if (!fits_(h, w, persons, &why)) {
      session()->warn(fmt("PersonReidStage('{}'): {}; the picture is "
                          "dropped", this->id(), why));
      co_return;
    }
  }
  revise_scratch_(h, w, persons);
  // The picture as planar bytes: read where it lies when it already is
  // (u8, rows packed, planes h rows apart), else packed row by row into
  // one buffer the stage keeps -- never a whole copy of the beat.
  std::int64_t sc = (std::int64_t)h * w, sy = w, sx = 1;
  if (!tb->strides.empty()) {
    sx = tb->strides[2];
    sy = tb->strides[1];
    sc = tb->strides[0];
  }
  const std::uint8_t* src = nullptr;
  if (tb->dtype == TensorBeat::DType::U8 && sx == 1 && sy == w &&
      sc == (std::int64_t)hw) {
    src = tb->as_u8();
  } else {
    _packed.resize(3 * hw);
    if (tb->dtype == TensorBeat::DType::U8) {
      pack_planes_(tb->as_u8(), sc, sy, sx, h, w, _packed.data());
    } else if (tb->dtype == TensorBeat::DType::F32) {
      pack_planes_(tb->as_f32(), sc, sy, sx, h, w, _packed.data());
    } else {
      pack_planes_(reinterpret_cast<const _Float16*>(tb->as_f16()), sc, sy,
                   sx, h, w, _packed.data());
    }
    src = _packed.data();
  }
  std::vector<reid::Box> boxes;
  boxes.reserve(cs.size());
  for (const Candidate& c : cs) { boxes.push_back(c.box); }
  std::vector<float> feats;
  std::string err;
  const auto te = std::chrono::steady_clock::now();
  if (!boxes.empty() &&
      !_runner->embed(src, w, h, (std::size_t)w, boxes, &feats, &err)) {
    if (!ctx.stop_requested()) {
      session()->warn(fmt("PersonReidStage('{}'): {}; the picture is "
                          "dropped", this->id(), err));
    }
    co_return;
  }
  _run_s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          te).count();
  _run_persons += boxes.size();
  const int D = _runner->dim();
  const std::vector<bool> keep = rememberable(cs);
  std::vector<reid::Observation> obs(cs.size());
  for (std::size_t i = 0; i < cs.size(); ++i) {
    obs[i].feat = feats.data() + i * (std::size_t)D;
    obs[i].track_id = cs[i].track_id;
    obs[i].may_update = keep[i];
  }
  const std::vector<reid::Assignment> as = _gallery->assign(obs);

  // The record handed on: the persons read gain their identity.
  FlexData out;
  if (!boxed) {
    out = FlexData::make_object();
    auto o = out.as_object();
    o.insert("frame_width", FlexData::make_int(w));
    o.insert("frame_height", FlexData::make_int(h));
    FlexData dets = FlexData::make_array();
    FlexData d = FlexData::make_object();
    auto dd = d.as_object();
    dd.insert("class_id", FlexData::make_int(_person_class));
    dd.insert("class_name", FlexData::make_string("person"));
    dd.insert("score", FlexData::make_real(1.0));
    dd.insert("x1", FlexData::make_real(0.0));
    dd.insert("y1", FlexData::make_real(0.0));
    dd.insert("x2", FlexData::make_real((double)w));
    dd.insert("y2", FlexData::make_real((double)h));
    dets.as_array().push_back(std::move(d));
    o.insert("detections", std::move(dets));
    o.insert("sideband", tb->sideband);
    key = "detections";
  } else {
    out = rec.is_object() ? rec : FlexData::make_object();
  }
  if (!key.empty() && out.as_object().contains(key)) {
    FlexData arr = out.as_object().at(key);
    auto av = arr.as_array();
    for (std::size_t i = 0; i < cs.size(); ++i) {
      FlexData e = av.at(cs[i].index);
      auto eo = e.as_object();
      if (as[i].person_id >= 0) {
        eo.insert_or_assign("person_id", FlexData::make_int(as[i].person_id));
      }
      eo.insert_or_assign("reid_similarity",
                          FlexData::make_real(as[i].similarity));
      if (as[i].is_new) {
        eo.insert_or_assign("new_person", FlexData::make_bool(true));
      }
      if (as[i].track_broken) {
        eo.insert_or_assign("track_switch", FlexData::make_bool(true));
      }
      if (!as[i].name.empty()) {
        eo.insert_or_assign("person_name", FlexData::make_string(as[i].name));
      }
      if (_emit_embeddings) {
        FlexData v = FlexData::make_array();
        auto va = v.as_array();
        const float* f = obs[i].feat;
        for (int c = 0; c < D; ++c) { va.push_back((double)f[c]); }
        eo.insert_or_assign("embedding", std::move(v));
      }
      av.set(cs[i].index, std::move(e));
    }
    out.as_object().insert_or_assign(key, std::move(arr));
  }

  if (ctx.has_consumers(2)) {
    auto ov = std::make_unique<TensorBeatPayload>();
    ov->dtype = TensorBeat::DType::U8;
    ov->shape = {3, h, w};
    ov->resize_contiguous(3 * hw);
    ov->sideband = tb->sideband;
    std::uint8_t* o = ov->as_u8();
    std::copy(src, src + 3 * hw, o);
    pose::draw::Image img{o, w, h};
    const int t = _thickness > 0
                      ? _thickness
                      : std::max(1, (int)std::lround(std::max(w, h) / 480.0));
    const int scale = std::max(2, 2 * t);
    for (std::size_t i = 0; i < cs.size(); ++i) {
      std::uint8_t col[3];
      id_color_(as[i].person_id, col);
      int x0, y0, x1, y1;
      if (!reid::crop_rect(cs[i].box, w, h, &x0, &y0, &x1, &y1)) { continue; }
      x1 -= 1;
      y1 -= 1;
      const pose::draw::Point a{x0, y0}, b{x1, y0}, c{x1, y1}, d{x0, y1};
      pose::draw::line(img, a, b, col, t);
      pose::draw::line(img, b, c, col, t);
      pose::draw::line(img, c, d, col, t);
      pose::draw::line(img, d, a, col, t);
      std::string text = as[i].person_id >= 0
                             ? std::to_string(as[i].person_id)
                             : std::string("?");
      if (!as[i].name.empty()) { text += " " + as[i].name; }
      label_(img, x0, std::max(0, y0 - (kFontGlyphH + 2) * scale), text,
             scale, col);
    }
    co_await ctx.write(2, std::move(ov));
  }
  if (ctx.has_consumers(1)) {
    auto eb = std::make_unique<TensorBeatPayload>();
    eb->dtype = TensorBeat::DType::F32;
    eb->shape = {(std::int64_t)cs.size(), (std::int64_t)D};
    eb->resize_contiguous(cs.size() * (std::size_t)D);
    if (!feats.empty()) {
      std::copy(feats.begin(), feats.end(), eb->as_f32());
    }
    eb->sideband = tb->sideband.is_object() ? tb->sideband
                                            : FlexData::make_object();
    FlexData ids = FlexData::make_array(), tracks = FlexData::make_array();
    for (std::size_t i = 0; i < cs.size(); ++i) {
      ids.as_array().push_back((std::int64_t)as[i].person_id);
      tracks.as_array().push_back((std::int64_t)cs[i].track_id);
    }
    eb->sideband.as_object().insert_or_assign("person_ids", std::move(ids));
    eb->sideband.as_object().insert_or_assign("track_ids",
                                              std::move(tracks));
    co_await ctx.write(1, std::move(eb));
  }
  if (ctx.has_consumers(0)) {
    co_await ctx.write(0, std::make_unique<FlexDataPayload>(std::move(out)));
  }
  ++_emitted;
}

VPIPE_REGISTER_STAGE(PersonReidStage)
VPIPE_REGISTER_SPEC(PersonReidStage, kSpec)

}  // namespace vpipe
