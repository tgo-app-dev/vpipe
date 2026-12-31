#include "stages/magi2-references-stage.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/media-decode.h"
#include "common/vpipe-format.h"
#include "generative-models/gen-input.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/magi2/magi2-ear.h"
#include "generative-models/magi2/magi2-layout.h"
#include "generative-models/magi2/magi2-references.h"
#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "interfaces/ui-delegate-intf.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

namespace vpipe {
namespace {

namespace R = genai::magi2::refs;

constexpr ConfigKey kAttrs[] = {
    {.key = "hf_dir", .type = ConfigType::String, .required = true,
     .doc = "the MAGI-2 checkpoint (sand-ai/MAGI-2): its Wan2.2 VAE and "
            "EAR VAE are found beside it, as the generator finds them, "
            "unless wan_vae / ear_vae name where they are",
     .is_path = true},
    {.key = "wan_vae", .type = ConfigType::String, .required = false,
     .doc = "where the Wan2.2 VAE is, when not beside the checkpoint: "
            "Wan2.2_VAE.pth, a folder holding it "
            "(Wan-AI/Wan2.2-TI2V-5B), or a registry key. Named, it is read "
            "from there and never searched for; a path holding none is "
            "refused by name. Unset: found beside hf_dir as before",
     .suggest_db = kModelRegistryDb, .is_path = true,
     .path_filter = "*.pth"},
    {.key = "ear_vae", .type = ConfigType::String, .required = false,
     .doc = "where the EAR audio VAE is, when not beside the checkpoint: "
            "ear_vae_44k.pyt, its folder (earlab/EAR_VAE), or a registry "
            "key. Named, it is read from there and never searched for; a "
            "path holding none is refused by name. Unset: found beside "
            "hf_dir as before",
     .suggest_db = kModelRegistryDb, .is_path = true,
     .path_filter = "*.pyt"},
    {.key = "references", .type = ConfigType::String, .required = false,
     .doc = "the reference groups, a JSON list in order: "
            "{\"image_path\": p}, {\"video_path\": v} (optionally with "
            "\"audio_path\": its track, or the clip itself), or "
            "{\"audio_path\": a}. Up to 50 pictures, 10 clips and 10 "
            "standalone soundtracks; each clip and soundtrack 2-30 s, at "
            "most 60 s of either in all. The prompt names them as ref_1, "
            "ref_2, ... in this order. A prompt object's own `references` "
            "wins",
     .def_str = ""},
};

const PortSpec kIports[] = {
    {.name = "prompt",
     .doc = "the prompt: a string, or {text, references}",
     .type = &typeid(FlexDataPayload), .tags = "text", .clock_group = 0},
};
const PortSpec kOports[] = {
    {.name = "prompt",
     .doc = "{text, references}: wire to the diffusion-conditioner's "
            "prompt, which shows the references to the text encoder",
     .type = &typeid(FlexDataPayload), .tags = "text", .clock_group = 0},
    {.name = "references",
     .doc = "the references' latents, a list (each item's "
            "reference_kind: image, video or audio): wire to "
            "generate-video's references",
     .type = &typeid(TensorListPayload), .tags = "latent-list",
     .clock_group = 0},
};
const StageSpec kSpec = {
    .type_name = "magi2-references",
    .doc = "MAGI-2's reference-to-video media: pictures, clips and "
           "soundtracks prepared and encoded as the release does, for the "
           "conditioner and generate-video.",
    .display_name = "MAGI-2 references",
    .category = StageCategory::Generative,
    .iports = kIports,
    .oports = kOports,
    .attrs = kAttrs,
};

std::string
text_of_(const FlexData& d)
{
  if (d.is_string()) { return std::string(d.as_string("")); }
  if (d.is_object()) {
    FlexData c = d;
    auto o = c.as_object();
    if (o.contains(beat::kText)) {
      return std::string(o.at(beat::kText).as_string(""));
    }
  }
  return {};
}

// Grid-whole pixels of a bucket's picture / a clip's frames, by kind.
struct Work {
  std::uint64_t working = 0;   // while it encodes
  std::uint64_t kept = 0;      // its latent, handed on
  int video_rows = 0;          // its rows in the DiT's sequence
  int audio_rows = 0;
};

Work
image_work_(int sh, int sw)
{
  int bw = 0, bh = 0;
  if (sh > 0 && sw > 0) {
    R::select_bucket(sw, sh, &bw, &bh);
  } else {
    bw = 1200;     // the largest bucket by area
    bh = 896;
  }
  Work w;
  const std::uint64_t px = (std::uint64_t)bh * bw;
  w.working = genai::MetalViduS3Vae::encode_scratch_bytes(bh, bw) +
              px * 3 * (1 + 1 + 4) +                      // fit, canvas, f32
              (std::uint64_t)std::max(sh, 0) * std::max(sw, 0) * 3;
  w.kept = (std::uint64_t)48 * (bh / 16) * (bw / 16) * 4;
  w.video_rows = (bh / 16) * (bw / 16);
  return w;
}

Work
video_work_(int width, int height, double seconds)
{
  int w = 896, h = 512;
  if (width > 0 && height > 0) {
    if (!R::area_resize(width, height, R::kVideoPixels, 16, &w, &h)) {
      w = 16;
      h = 16;
    }
  }
  const double sec = seconds > 0.0 ? std::min(seconds, R::kMaxSeconds)
                                   : R::kMaxSeconds;
  int T = (int)std::ceil(sec * R::kVideoFps) + 1;
  T += ((1 - T) % 4 + 4) % 4;
  const int Tz = (T - 1) / 4 + 1;
  const std::uint64_t px = (std::uint64_t)h * w;
  Work r;
  r.working = genai::MetalViduS3Vae::encode_scratch_bytes(h, w) +
              (std::uint64_t)T * px * 3 +                // the clip, u8
              px * 3 * 4 * 4 +                           // a chunk, f32
              (std::uint64_t)48 * (h / 16) * (w / 16) * 4;
  r.kept = (std::uint64_t)48 * Tz * (h / 16) * (w / 16) * 4;
  r.video_rows = Tz * (h / 16) * (w / 16);
  return r;
}

Work
audio_work_(double seconds)
{
  // A clip's own track is padded with silence ahead of a late start and
  // across its gaps, and then runs 30 s -- but never past the file's
  // end, which a clip's 30.1 s limit bounds: the file's length (a second
  // over, for the resampler's tail), at most 31 s.
  const double sec = seconds > 0.0
                         ? std::min(seconds + 1.0, R::kMaxSeconds + 1.0)
                         : R::kMaxSeconds + 1.0;
  const int S = (int)std::ceil(sec * R::kAudioRate);
  Work w;
  // The samples out of the graph (interleaved, then planar), the
  // encoder's working set.
  w.working = genai::magi2::EarEncoder::encode_bytes(S) +
              (std::uint64_t)S * 2 * 4 * 2;
  w.audio_rows = genai::magi2::EarEncoder::encoded_frames(S);
  w.kept = (std::uint64_t)w.audio_rows *
           genai::magi2::EarEncoder::kLatentDim * 4;
  return w;
}

}  // namespace

struct Magi2ReferencesStage::Models {
  Paths paths;
  std::unique_ptr<genai::MetalViduS3Vae> vae;
  std::unique_ptr<genai::magi2::EarEncoder> ear;
};

Magi2ReferencesStage::Magi2ReferencesStage(const SessionContextIntf* s,
                                           std::string id,
                                           std::vector<InEdge> ip,
                                           FlexData cfg)
    : TypedStage<Magi2ReferencesStage>(s, std::move(id), std::move(ip),
                                       std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  if (_hf_dir.empty()) {
    fail_config(fmt("Magi2ReferencesStage('{}'): `hf_dir` must name the "
                    "MAGI-2 checkpoint", this->id()));
    return;
  }
  const std::string refs = attr_str("references");
  if (refs.find_first_not_of(" \t\r\n") != std::string::npos) {
    try {
      _groups = FlexData::from_json(refs);
    } catch (const std::exception& e) {
      fail_config(fmt("Magi2ReferencesStage('{}'): `references` is not "
                      "JSON: {}", this->id(), e.what()));
      return;
    }
    if (!_groups.is_array()) {
      fail_config(fmt("Magi2ReferencesStage('{}'): `references` must be a "
                      "JSON list of groups", this->id()));
      return;
    }
  }
}

Magi2ReferencesStage::~Magi2ReferencesStage() = default;

const StageSpec&
Magi2ReferencesStage::spec() const noexcept
{
  return kSpec;
}

std::string
Magi2ReferencesStage::scratch_label_() const
{
  return std::string("magi2-references:") + id();
}

bool
Magi2ReferencesStage::paths_(Paths* p, std::string* err) const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  const std::string root = rm.dir.empty() ? _hf_dir : rm.dir;
  // The parts named apart (magi2-parts/1): a registry key resolved, a
  // path as it is.
  auto named = [&](const char* k) -> std::string {
    const std::string v = attr_str(k);
    if (v.empty()) { return {}; }
    const std::string r = resolve_model_dir(session(), v);
    return r.empty() ? v : r;
  };
  genai::magi2::BaseParts given;
  given.wan_vae = named(genai::magi2::kWanVaeKey);
  given.ear = named(genai::magi2::kEarVaeKey);
  genai::magi2::BaseLayout L;
  if (!genai::magi2::resolve_base_layout(root, given, &L)) {
    *err = "'" + _hf_dir + "' is not a MAGI-2 checkpoint";
    return false;
  }
  if (const std::string bad = genai::magi2::base_parts_problem(given);
      !bad.empty()) {
    *err = bad;
    return false;
  }
  p->wan_vae = L.wan_vae;
  p->ear = L.ear;
  p->stats = L.stats;
  return true;
}

namespace {

// Every group's work, probed (an unprobeable file at the limits). False
// when the groups do not parse.
bool
works_(const FFmpegLibraries* libs, const FlexData& groups,
       std::vector<Work>* out)
{
  std::vector<R::Group> gs;
  std::string err;
  if (groups.is_null() || !R::parse_groups(libs, groups, &gs, &err)) {
    return false;
  }
  for (const R::Group& g : gs) {
    MediaProbe p;
    auto probe = [&](const std::string& path) {
      std::string perr;
      auto r = probe_media_file(libs, path, &perr);
      p = r ? *r : MediaProbe{};
    };
    if (!g.image.empty()) {
      probe(g.image);
      out->push_back(image_work_(p.height, p.width));
    } else if (!g.video.empty()) {
      probe(g.video);
      int dw = p.width, dh = p.height;
      std::string derr;
      video_display_size(libs, g.video, &dw, &dh, &derr);
      out->push_back(video_work_(dw, dh, p.duration_seconds));
    }
    if (!g.audio.empty()) {
      probe(g.audio);
      out->push_back(audio_work_(p.duration_seconds));
    }
  }
  return true;
}

}  // namespace

std::uint64_t
Magi2ReferencesStage::run_bytes(const FFmpegLibraries* libs,
                                const FlexData& groups)
{
  std::vector<Work> ws;
  if (!works_(libs, groups, &ws)) {
    // Groups that do not parse: one of each at the limits (a launch that
    // runs at all books something).
    if (groups.is_null()) { return 0; }
    const Work a = image_work_(0, 0), b = video_work_(0, 0, 0.0),
               c = audio_work_(0.0);
    return std::max({a.working, b.working, c.working}) + a.kept + b.kept +
           c.kept;
  }
  std::uint64_t widest = 0, kept = 0;
  for (const Work& w : ws) {
    widest = std::max(widest, w.working);
    kept += w.kept;
  }
  return widest + kept;
}

bool
Magi2ReferencesStage::planned_rows(int* video_rows, int* audio_rows) const
{
  *video_rows = 0;
  *audio_rows = 0;
  std::vector<Work> ws;
  if (!works_(session()->services()->ffmpeg_libraries(), _groups, &ws)) {
    return false;
  }
  for (const Work& w : ws) {
    *video_rows += w.video_rows;
    *audio_rows += w.audio_rows;
  }
  return true;
}

// The encoders' holding: what the two loads hold (the Wan2.2 VAE's
// encoder, EAR's encoder), off the files' headers. Booked as an ARENA of
// the condition phase, not a weight claim, on purpose: both files are
// other stages' claims too (vae-encode's first-frame encoder holds the
// Wan2.2 VAE's file, audio-vae-decode EAR's decoder), and the manager
// keeps one figure a checkpoint, the larger -- so a weight claim here
// would count the two halves as one. Both encoders read their weights
// UNCACHED into buffers of their own, so the sets hold nothing of them.
static std::uint64_t
encoders_bytes_(const std::string& wan, const std::string& ear, bool audio)
{
  std::uint64_t b = 0;
  if (!wan.empty()) { b += genai::MetalViduS3Vae::weight_bytes(wan, ""); }
  if (audio && !ear.empty()) {
    auto ws = genai::WeightSet::open(ear, nullptr);
    if (ws) { b += genai::magi2::EarEncoder::held_bytes(ws->src()); }
  }
  return b;
}

std::string
Magi2ReferencesStage::weights_label_() const
{
  return std::string("magi2-references-encoders:") + id();
}

std::vector<ResourceClaim>
Magi2ReferencesStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  Paths p;
  std::string err;
  if (!paths_(&p, &err)) { return out; }
  const FFmpegLibraries* libs = session()->services()->ffmpeg_libraries();
  // The groups the launch can see (the config's); a prompt object's own
  // are re-booked at its beat. No groups known: both encoders (a prompt
  // may bring a soundtrack) and the arena's presence.
  const std::uint64_t run =
      _groups.is_null() ? 0 : run_bytes(libs, _groups);
  bool audio = true;
  if (_groups.is_array()) {
    std::vector<R::Group> gs;
    if (R::parse_groups(libs, _groups, &gs, &err)) {
      audio = false;
      for (const R::Group& g : gs) { audio = audio || !g.audio.empty(); }
    }
  }
  const std::uint64_t enc = encoders_bytes_(p.wan_vae, p.ear, audio);
  for (auto& c : model_memory::scratch_claims(
           weights_label_(),
           enc > 0 ? (std::size_t)enc : model_memory::kUnknownArena,
           model_memory::kPhaseCondition)) {
    out.push_back(std::move(c));
  }
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(),
           run > 0 ? (std::size_t)run : model_memory::kUnknownArena,
           model_memory::kPhaseCondition)) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
Magi2ReferencesStage::declare_memory() const
{
  // Declared apart from the files' own holders (their keys say whose
  // half): the ledger merges holdings by source.
  StageMemory m;
  if (_m) {
    if (_m->vae) {
      m.hold(_m->paths.wan_vae + "#encoder", _m->vae->held_bytes());
    }
    if (_m->ear) {
      m.hold(_m->paths.ear + "#encoder", _m->ear->resident_bytes());
    }
  }
  m.scratch = _scratch_stated;
  return m;
}

bool
Magi2ReferencesStage::load_(bool audio)
{
  if (!_m) {
    _m = std::make_unique<Models>();
    std::string err;
    if (!paths_(&_m->paths, &err)) {
      session()->warn(fmt("Magi2ReferencesStage('{}'): {}", this->id(),
                          err));
      _m.reset();
      return false;
    }
  }
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) { return false; }
  std::string err;
  if (!_m->vae) {
    if (_m->paths.wan_vae.empty()) {
      session()->warn(fmt("Magi2ReferencesStage('{}'): no Wan2.2 VAE "
                          "(vae/Wan2.2_VAE.pth beside the checkpoint, or "
                          "Wan-AI/Wan2.2-TI2V-5B) for the pictures and "
                          "clips", this->id()));
      return false;
    }
    auto ws = genai::open_weight_set(_m->paths.wan_vae, session());
    _m->vae = ws ? genai::MetalViduS3Vae::load(ws, nullptr, mc, &err, true)
                 : nullptr;
    if (!_m->vae) {
      session()->warn(fmt("Magi2ReferencesStage('{}'): the Wan2.2 VAE did "
                          "not load: {}", this->id(), err));
      return false;
    }
    ++_loads;
  }
  if (audio && !_m->ear) {
    if (_m->paths.ear.empty()) {
      session()->warn(fmt("Magi2ReferencesStage('{}'): no EAR VAE "
                          "(earlab/EAR_VAE) for the soundtracks",
                          this->id()));
      return false;
    }
    auto ws = genai::open_weight_set(_m->paths.ear, session());
    _m->ear = ws ? genai::magi2::EarEncoder::load(ws, _m->paths.stats, mc,
                                                  &err)
                 : nullptr;
    if (!_m->ear) {
      session()->warn(fmt("Magi2ReferencesStage('{}'): the EAR encoder did "
                          "not load: {}", this->id(), err));
      return false;
    }
  }
  revise_memory(declare_memory());
  return true;
}

void
Magi2ReferencesStage::release_()
{
  auto* mgr = session()->services()->generative_model_manager();
  std::vector<std::string> files;
  if (_m) { files = {_m->paths.wan_vae, _m->paths.ear}; }
  // The models first: a set is dropped only once nobody borrows it, and
  // a peer still reading one (audio-vae-decode's decoder) keeps it.
  _m.reset();
  if (mgr != nullptr) {
    for (const std::string& f : files) {
      if (!f.empty()) { mgr->drop_weights(f); }
    }
    mgr->revise_scratch(weights_label_(), 0);
    mgr->revise_scratch(scratch_label_(), 0);
  }
  _scratch_stated = 0;
  revise_memory(StageMemory{});
}

void
Magi2ReferencesStage::reset_run_state()
{
  _scratch_stated = 0;
}

Job
Magi2ReferencesStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    release_();
    ctx.signal_done();
    co_return;
  }
  if (ctx.stop_requested()) { co_return; }
  const auto* fp = dynamic_cast<const FlexDataPayload*>(p.get());
  if (fp == nullptr) { co_return; }
  const std::string text = text_of_(fp->data);
  FlexData groups = _groups;
  if (fp->data.is_object()) {
    FlexData d = fp->data;
    auto o = d.as_object();
    if (o.contains(beat::kReferences)) { groups = o.at(beat::kReferences); }
  }
  const FFmpegLibraries* libs = session()->services()->ffmpeg_libraries();
  std::vector<R::Group> gs;
  std::string err;
  if (!R::parse_groups(libs, groups, &gs, &err)) {
    session()->warn(fmt("Magi2ReferencesStage('{}'): {}; the prompt is "
                        "dropped", this->id(), err));
    co_return;
  }
  auto list = std::make_unique<TensorListPayload>();
  const R::Split sp = R::split_groups(gs);
  if (!gs.empty()) {
    // Booked before anything loads: the encoders this prompt needs and
    // what encoding its groups holds.
    const std::uint64_t run = run_bytes(libs, groups);
    if (auto* mgr = session()->services()->generative_model_manager()) {
      Paths ps;
      std::string perr;
      if (paths_(&ps, &perr)) {
        mgr->revise_scratch(
            weights_label_(),
            (std::size_t)encoders_bytes_(ps.wan_vae, ps.ear,
                                         !sp.audios.empty()));
      }
      mgr->revise_scratch(scratch_label_(), (std::size_t)run);
    }
    _scratch_stated = run;
    if (!load_(!sp.audios.empty())) {
      release_();
      co_return;
    }
  }
  // The encoders go on every way out of this prompt (encoded, failed or
  // stopped; each prompt loads them again): they are booked in the
  // condition phase alone, and the next prompt's conditioning runs beside
  // this one's denoise.
  struct ReleaseAtEnd {
    Magi2ReferencesStage* self;
    bool on;
    ~ReleaseAtEnd() {
      if (on) { self->release_(); }
    }
  } release_at_end{this, !gs.empty()};
  const auto t0 = std::chrono::steady_clock::now();
  UiProgress bar = gs.empty() ? UiProgress{}
                              : session()->open_progress("magi2 references");
  const std::uint64_t total =
      sp.images.size() + sp.videos.size() + sp.audios.size();
  std::uint64_t done = 0;
  auto f32_item = [](std::vector<std::int64_t> shape, const float* v,
                     std::size_t n, const char* kind, int parent) {
    TensorBeat t;
    t.dtype = TensorBeat::DType::F32;
    t.shape = std::move(shape);
    t.data.resize(n * sizeof(float));
    std::memcpy(t.data.data(), v, n * sizeof(float));
    bag::set_text(t.sideband, genai::reference::kKind, kind);
    if (parent >= 0) {
      bag::set_integer(t.sideband, genai::reference::kParent, parent);
    }
    return t;
  };
  auto fail = [&](const std::string& path, const std::string& why) {
    session()->warn(fmt("Magi2ReferencesStage('{}'): {}: {}; the prompt is "
                        "dropped", this->id(), path, why));
  };
  // Pictures and clips through the Wan2.2 encoder (f32 statistics, the
  // release's), [-1, 1] from bytes.
  std::vector<float> x;
  for (const std::string& path : sp.images) {
    if (ctx.stop_requested()) { co_return; }
    std::vector<std::uint8_t> rgb;
    int H = 0, W = 0;
    if (!R::prepare_image(libs, path, &rgb, &H, &W, &err)) {
      fail(path, err);
      co_return;
    }
    x.resize(rgb.size());
    for (std::size_t k = 0; k < rgb.size(); ++k) {
      x[k] = rgb[k] / 127.5f - 1.0f;
    }
    const int h = H / 16, w = W / 16;
    std::vector<float> lat((std::size_t)48 * h * w);
    if (!_m->vae->encode_image(x.data(), H, W, lat.data(), &err)) {
      fail(path, err);
      co_return;
    }
    list->items.push_back(
        f32_item({48, 1, h, w}, lat.data(), lat.size(),
                 std::string(genai::reference::kImage).c_str(), -1));
    bar.update(++done, total, path);
  }
  for (const std::string& path : sp.videos) {
    if (ctx.stop_requested()) { co_return; }
    std::vector<std::uint8_t> rgb;
    int T = 0, H = 0, W = 0;
    if (!R::prepare_video(libs, path, &rgb, &T, &H, &W, &err)) {
      fail(path, err);
      co_return;
    }
    const int h = H / 16, w = W / 16, Tz = (T - 1) / 4 + 1;
    const std::size_t plane = (std::size_t)H * W;
    std::vector<float> lat((std::size_t)48 * Tz * h * w);
    std::vector<float> out((std::size_t)48 * h * w);
    bool ok = _m->vae->encode_begin(H, W, &err);
    for (int t0f = 0, z = 0; ok && t0f < T; ++z) {
      const int n = t0f == 0 ? 1 : 4;
      x.assign((std::size_t)3 * n * plane, 0.0f);
      for (int c = 0; c < 3; ++c) {
        for (int f = 0; f < n; ++f) {
          const std::uint8_t* s =
              rgb.data() + ((std::size_t)(t0f + f) * 3 + c) * plane;
          float* q = x.data() + ((std::size_t)c * n + f) * plane;
          for (std::size_t k = 0; k < plane; ++k) {
            q[k] = s[k] / 127.5f - 1.0f;
          }
        }
      }
      ok = _m->vae->encode_chunk(x.data(), n, out.data(), &err);
      for (int c = 0; ok && c < 48; ++c) {
        std::memcpy(lat.data() + ((std::size_t)c * Tz + z) * h * w,
                    out.data() + (std::size_t)c * h * w,
                    (std::size_t)h * w * sizeof(float));
      }
      t0f += n;
    }
    _m->vae->encode_end();
    if (!ok) {
      fail(path, err);
      co_return;
    }
    list->items.push_back(
        f32_item({48, Tz, h, w}, lat.data(), lat.size(),
                 std::string(genai::reference::kVideo).c_str(), -1));
    bar.update(++done, total, path);
  }
  _m && _m->vae ? _m->vae->release_scratch() : void();
  // Soundtracks through the EAR encoder: [n, 64] frame-major.
  for (std::size_t i = 0; i < sp.audios.size(); ++i) {
    if (ctx.stop_requested()) { co_return; }
    const std::string& path = sp.audios[i];
    std::vector<float> pcm;
    int S = 0;
    if (!R::load_audio(libs, path, sp.parents[i] >= 0, &pcm, &S, &err)) {
      fail(path, err);
      co_return;
    }
    std::vector<float> lat;
    if (!_m->ear->encode(pcm.data(), S, &lat, &err)) {
      fail(path, err);
      co_return;
    }
    const int n = (int)(lat.size() / genai::magi2::EarEncoder::kLatentDim);
    list->items.push_back(
        f32_item({n, genai::magi2::EarEncoder::kLatentDim}, lat.data(),
                 lat.size(), std::string(genai::reference::kAudio).c_str(),
                 sp.parents[i]));
    bar.update(++done, total, path);
  }
  if (!gs.empty()) {
    session()->info(fmt(
        "Magi2ReferencesStage('{}'): {} picture(s), {} clip(s), {} "
        "soundtrack(s) encoded in {:.2f} s", this->id(), sp.images.size(),
        sp.videos.size(), sp.audios.size(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count()));
  }
  if (release_at_end.on) {
    release_at_end.on = false;
    release_();
  }
  // The conditioner's prompt: the text and its groups (normalized: a
  // clip's own track dropped where the file has none).
  FlexData pr = FlexData::make_object();
  bag::set_text(pr, beat::kText, text);
  FlexData arr = FlexData::make_array();
  for (const R::Group& g : gs) {
    FlexData o = FlexData::make_object();
    if (!g.image.empty()) { bag::set_text(o, "image_path", g.image); }
    if (!g.video.empty()) { bag::set_text(o, "video_path", g.video); }
    if (!g.audio.empty()) { bag::set_text(o, "audio_path", g.audio); }
    arr.as_array().push_back(std::move(o));
  }
  bag::set(pr, beat::kReferences, std::move(arr));
  // The latents first: generate-video holds them for the clip its
  // conditioning starts.
  co_await ctx.write(1, std::move(list));
  auto out = std::make_unique<FlexDataPayload>();
  out->data = std::move(pr);
  co_await ctx.write(0, std::move(out));
}

VPIPE_REGISTER_STAGE(Magi2ReferencesStage)
VPIPE_REGISTER_SPEC(Magi2ReferencesStage, kSpec)

}  // namespace vpipe
