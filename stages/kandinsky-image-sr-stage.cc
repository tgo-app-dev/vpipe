#include "stages/kandinsky-image-sr-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/flux2/metal-flux2-vae.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/kandinsky-sr/kandinsky-sr.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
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
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

// Booked until the first picture says: a 1024 x 1024 input.
constexpr int kPlanSide = 1024;

constexpr SpecExtra kFactorChoices[] = {
  {spec_key::kChoices, "1,2,4"},
};
constexpr SpecExtra kDtypeChoices[] = {
  {spec_key::kChoices, "auto,u8,f32"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr SpecExtra kAneInt8TierChoices[] = {
  {spec_key::kChoices, "token,token_plain"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the Kandinsky ImageSR model: a models-DB key "
          "(kandinskylab/Kandinsky-ImageSR-2.0) or the path of its "
          "directory -- model_index.json beside transformer/ and vae/",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "kandinsky-image-sr"},
  {.key = "upscale_factor", .type = ConfigType::Int, .required = false,
   .doc = "1, 2 or 4: the output is the input times this. 1 enhances the "
          "picture at its own size (restoration: sharpening, denoising, "
          "detail), 2 and 4 upscale it. Default 4",
   .def_int = 4, .extra = kFactorChoices},
  {.key = "creativity", .type = ConfigType::Int, .required = false,
   .doc = "0 .. 8, the release's calibrated presets: how far the model may "
          "move away from the picture -- low keeps it faithful, high "
          "invents more detail (and can change what is there). Each level "
          "is a timestep the model was baked at, and the levels differ per "
          "factor. 4 (default) is each factor's own default",
   .def_int = 4},
  {.key = "timestep", .type = ConfigType::Real, .required = false,
   .doc = "the raw one-step timestep in (0, 1), in place of `creativity` "
          "-- one of the 26 the model ships baked (0.005 .. 0.38; the "
          "load says which). 0 (default) takes the creativity preset",
   .def_real = 0.0},
  {.key = "overlap", .type = ConfigType::Real, .required = false,
   .doc = "the share of a tile its neighbours overlap, 0 .. 0.9; the "
          "release's is 0.25 (default). More overlap is more tiles to run "
          "and softer seams between them",
   .def_real = 0.25},
  {.key = "output_dtype", .type = ConfigType::String, .required = false,
   .doc = "\"auto\" (default): the input's -- u8 out for u8 in, f32 for "
          "f16 or f32. \"u8\": as the release saves its pictures (x 255, "
          "clamped, truncated). \"f32\": planar f32 in [0, 1]",
   .def_str = "auto", .extra = kDtypeChoices},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the 50 blocks' projections (q, k, v, "
          "out, the feed-forward's two) on the int8 GEMM tiers, while the "
          "embedding and the head stay bf16. Matrix cores only (M5 and "
          "later): elsewhere it does nothing. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm and vae_i8_gemm run, in generate-image's "
          "words: 'accurate' "
          "(default) quantizes each bf16 weight per call at groups of 64; "
          "'fast' and 'token' HOLD the projections int8 (about half the "
          "transformer's 7.9 GB) at a rotated group or per channel; "
          "'token_plain' the same unrotated",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "vae_i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY), apart from i8_gemm: the VAE decoder's "
          "3x3 convs on the hardware int8 convolution at i8_gemm_tier's "
          "tier (the resnets' on 'accurate', every one on the others); the "
          "encode stays f16. ~1.3x the decode, ~7% of a tile. Off by "
          "default as the codec's int8 is everywhere: it is the last step "
          "before the pixels. Measured on the release's golden pictures "
          "with the transformer on int8 too: x2 / x4 still above the "
          "reference's own bf16, a restoration (x1) ~7 dB under the "
          "transformer's int8 alone and ~3 dB under the reference's bf16. "
          "Matrix cores only (M5 and later): elsewhere it does nothing",
   .def_bool = false},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK on the matrix "
          "cores for every block's self-attention (Q and K per token, K "
          "smoothed by its mean). Matrix cores only (M5 and later): "
          "elsewhere it does nothing",
   .def_bool = false},
  {.key = "sage_pv8", .type = ConfigType::Bool, .required = false,
   .doc = "with sage_attn: the P*V in int8 too",
   .def_bool = false},
  {.key = "ane_ffn", .type = ConfigType::Bool, .required = false,
   .doc = "split each block's feed-forward by rows between the GPU and the "
          "Apple Neural Engine, concurrently (fp16 on the ANE, the exact "
          "GELU the model was trained with): one module, claimed from the "
          "resource plan, its weights staged per block under the "
          "attention. The tier MEASURES both engines and keeps the GPU "
          "alone where that is faster. For an M4-class Mac, whose GPU has "
          "no int8 to offer; a block whose feed-forward an int8 tier "
          "holds ('fast' and up) keeps the GPU",
   .def_bool = false},
  {.key = "ane_qkv", .type = ConfigType::Bool, .required = false,
   .doc = "with ane_ffn: each block's q, k and v too, as a second module "
          "beside the feed-forward's (one matmul, the three stacked; their "
          "biases added on the GPU), split the same way and booked with it "
          "as one claim",
   .def_bool = false},
  {.key = "ane_rows", .type = ConfigType::Real, .required = false,
   .doc = "the ANE's share of each split's rows, rounded down to whole "
          "2048-row chunks; 0 (default) balances from the two engines' "
          "measured times",
   .def_real = 0.0},
  {.key = "ane_int8", .type = ConfigType::Bool, .required = false,
   .doc = "with ane_ffn and ane_qkv: the q / k / v module in INT8 (LOSSY, "
          "W8A8): each staged weight row and each input quantized per row "
          "/ per token, rotated by ane_int8_tier 'token' (default) or not "
          "('token_plain'). The GELU feed-forward has no int8 form and "
          "keeps fp16. Needs macOS 26",
   .def_bool = false},
  {.key = "ane_int8_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 ane_int8 runs: 'token' (default; Walsh-Hadamard "
          "rotated per 256) or 'token_plain' (unrotated)",
   .def_str = "token", .extra = kAneInt8TierChoices},
  {.key = "defer_load", .type = ConfigType::Bool, .required = false,
   .doc = "load the models at the first picture rather than at launch, and "
          "book them (and the run's working set) in the CONDITION phase, as "
          "latent-upscale does: for an upscaler standing between a draft "
          "and its refine, whose models must not sit beside the other "
          "stages' before it runs. They go back at the end of the stream "
          "either way. False (default) loads at launch",
   .def_bool = false},
  {.key = "autotune", .type = ConfigType::Bool,
   .doc = "whether the kernel tuners MEASURE (the int8 accurate tier's "
          "split-K, the VAE's conv route and mid-block attention): false "
          "takes the choice believed fastest on this GPU, timing nothing, "
          "so a run repeats bit for bit (accel-keys.h kAutotune). Default "
          "true",
   .def_bool = true},
};

const PortSpec kIports[] = {
  {.name = "image",
   .doc = "a picture a beat: planar RGB TensorBeat [3, H, W] (RGBA "
          "[4, H, W] composited over white), u8, or f16 / f32 in [0, 1]",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "image",
   .doc = "the picture restored (x1) or upscaled (x2, x4), planar RGB "
          "[3, sH, sW], one per input, carrying its input's sideband",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "kandinsky-image-sr",
  .doc       = "Image restoration and 2x / 4x upscaling by Kandinsky "
               "ImageSR 2.0: a one-step 4B DiT over FLUX.1's VAE latent, "
               "run on overlapping 1024 px tiles blended back together. "
               "Pictures in, pictures out; no prompt and no seed.",
  .display_name = "Kandinsky ImageSR",
  .category  = StageCategory::Visual,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

struct KandinskyImageSrStage::Configs {
  genai::kandinsky_sr::Files files;
  genai::kandinsky_sr::Bundle bundle;
  genai::MetalKandinskySrDit::Config dit;
  float t = 0.0f;
  int t_index = -1;
};

struct KandinskyImageSrStage::Model {
  Configs cf;
  std::shared_ptr<genai::WeightSet> ws_dit, ws_vae;
  std::unique_ptr<genai::KandinskySr> sr;
  UiProgress bar;
};

KandinskyImageSrStage::KandinskyImageSrStage(const SessionContextIntf* s,
                                             std::string id,
                                             std::vector<InEdge> ip,
                                             FlexData cfg)
  : TypedStage<KandinskyImageSrStage>(s, std::move(id), std::move(ip),
                                      std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  _factor = (int)attr_int("upscale_factor");
  _creativity = (int)attr_int("creativity");
  _timestep = (float)attr_real("timestep");
  _overlap = (float)attr_real("overlap");
  _out_dtype = attr_str("output_dtype");
  if (_hf_dir.empty()) {
    fail_config(fmt("KandinskyImageSrStage('{}'): `hf_dir` must name the "
                    "model (kandinskylab/Kandinsky-ImageSR-2.0)", this->id()));
    return;
  }
  if (_factor != 1 && _factor != 2 && _factor != 4) {
    fail_config(fmt("KandinskyImageSrStage('{}'): upscale_factor {} is not "
                    "1, 2 or 4", this->id(), _factor));
    return;
  }
  if (_creativity < 0 || _creativity > 8) {
    fail_config(fmt("KandinskyImageSrStage('{}'): creativity {} is outside "
                    "0 .. 8", this->id(), _creativity));
    return;
  }
  if (_timestep < 0.0f || _timestep >= 1.0f) {
    fail_config(fmt("KandinskyImageSrStage('{}'): timestep {} is outside "
                    "(0, 1) (0 takes the creativity preset)", this->id(),
                    _timestep));
    return;
  }
  if (!(_overlap >= 0.0f && _overlap <= 0.9f)) {
    fail_config(fmt("KandinskyImageSrStage('{}'): overlap {} is outside "
                    "0 .. 0.9", this->id(), _overlap));
    return;
  }
  if (_out_dtype != "auto" && _out_dtype != "u8" && _out_dtype != "f32") {
    fail_config(fmt("KandinskyImageSrStage('{}'): output_dtype '{}' is not "
                    "one of auto|u8|f32", this->id(), _out_dtype));
    return;
  }
  if (attr_bool("i8_gemm") || attr_bool("vae_i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    const int tier = t == "accurate" || t.empty() ? 0
                     : t == "fast"               ? 1
                     : t == "token"              ? 2
                     : t == "token_plain"        ? 3
                                                 : -2;
    if (tier == -2) {
      fail_config(fmt("KandinskyImageSrStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
    _i8_tier = attr_bool("i8_gemm") ? tier : -1;
    _vae_i8_tier = attr_bool("vae_i8_gemm") ? tier : -1;
  }
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
  _defer_load = attr_bool("defer_load");
  _ane_ffn = attr_bool("ane_ffn");
  // Only with the feed-forward: the two modules are one booking.
  _ane_qkv = _ane_ffn && attr_bool("ane_qkv");
  _ane_int8 = _ane_qkv && attr_bool("ane_int8");
  _ane_rows = (float)std::clamp(attr_real("ane_rows"), 0.0, 1.0);
  {
    const std::string t = attr_str("ane_int8_tier");
    if (!t.empty() && t != "token" && t != "token_plain") {
      fail_config(fmt("KandinskyImageSrStage('{}'): ane_int8_tier must be "
                      "'token' or 'token_plain' (got '{}')", this->id(), t));
      return;
    }
    _ane_int8_plain = _ane_int8 && t == "token_plain";
  }
}

KandinskyImageSrStage::~KandinskyImageSrStage() = default;

const StageSpec&
KandinskyImageSrStage::spec() const noexcept
{
  return kSpec;
}

bool
KandinskyImageSrStage::configs_(Configs* out, std::string* err) const
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  std::string e;
  if (!genai::kandinsky_sr::resolve(rm.dir.empty() ? _hf_dir : rm.dir,
                                    &out->files, &e) ||
      !genai::kandinsky_sr::read_bundle(out->files.root, &out->bundle, &e) ||
      !genai::KandinskySr::configs(out->files, &out->dit, &e)) {
    return fail(e);
  }
  const auto& fs = out->bundle.factors;
  if (std::find(fs.begin(), fs.end(), _factor) == fs.end()) {
    return fail(fmt("this bundle upscales by {} only, not {}",
                    [&] {
                      std::string s;
                      for (int f : fs) {
                        s += (s.empty() ? "" : ", ") + std::to_string(f);
                      }
                      return s;
                    }(),
                    _factor)());
  }
  if (out->bundle.tile != out->dit.tile * 8) {
    return fail(fmt("model_index.json tiles at {} px where the transformer "
                    "is baked at {} latent cells ({} px)", out->bundle.tile,
                    out->dit.tile, out->dit.tile * 8)());
  }
  // THE TIMESTEP: the raw one asked, else the creativity preset at the
  // factor -- either way one the transformer was baked at.
  float t = _timestep;
  if (t <= 0.0f &&
      !genai::kandinsky_sr::creativity_timestep(out->bundle, _factor,
                                                _creativity, &t)) {
    return fail(fmt("no creativity preset {} at x{}", _creativity,
                    _factor)());
  }
  out->t = t;
  out->t_index = -1;
  for (std::size_t i = 0; i < out->dit.timesteps.size(); ++i) {
    if (std::fabs(out->dit.timesteps[i] - t) <= 1e-6f) {
      out->t_index = (int)i;
    }
  }
  if (out->t_index < 0) {
    std::string have;
    for (float v : out->dit.timesteps) {
      have += (have.empty() ? "" : ", ") + fmt("{}", v)();
    }
    return fail(fmt("timestep {} is not one the model was baked at ({})", t,
                    have)());
  }
  // The acceleration this GPU takes: the int8 tiers and SageAttention live
  // on the matrix cores alone.
  auto* mc = session() != nullptr && session()->services() != nullptr
                 ? session()->services()->metal_compute()
                 : nullptr;
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  out->dit.i8_tier = genai::relayvsr::effective_i8_tier(_i8_tier, mx);
  out->dit.autotune = _autotune;
  out->dit.sage_attn = _sage_attn && mx;
  out->dit.sage_pv8 = _sage_pv8 && mx;
  out->dit.ane_ffn = _ane_ffn;
  out->dit.ane_qkv = _ane_qkv;
  out->dit.ane_rows = _ane_rows;
  out->dit.ane_int8 = _ane_int8;
  out->dit.ane_int8_plain = _ane_int8_plain;
  return true;
}

std::string
KandinskyImageSrStage::ane_label_() const
{
  return fmt("ane-ffn/{}", this->id())();
}

std::string
KandinskyImageSrStage::scratch_label_() const
{
  return fmt("kandinsky-image-sr:{}", this->id())();
}

std::uint64_t
KandinskyImageSrStage::run_bytes_(const Configs& c, int h, int w,
                                  bool f32_out) const
{
  const int T = c.dit.tile * 8;
  const auto p = genai::kandinsky_sr::plan(h, w, _factor, T, _overlap);
  // The output beat, written while the canvas is still held.
  const std::uint64_t out_px =
      (std::uint64_t)p.out_h() * (std::uint64_t)p.out_w();
  const std::uint64_t beat = out_px * 3u * (f32_out ? 4u : 1u);
  return genai::KandinskySr::tile_bytes(c.dit) +
         (std::uint64_t)model_memory::vae_decode_scratch_bytes(c.files.root,
                                                               T, T) +
         genai::kandinsky_sr::host_bytes(p) + beat;
}

std::uint64_t
KandinskyImageSrStage::plan_bytes_(const Configs& c) const
{
  return run_bytes_(c, kPlanSide, kPlanSide, _out_dtype != "u8");
}

std::vector<ResourceClaim>
KandinskyImageSrStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  Configs cf;
  if (!configs_(&cf)) { return out; }
  // The transformer as held -- its projections at the int8 tier's layout
  // where one holds it -- and the VAE (bf16 on disk, f16 held: its size).
  // Deferred (`defer_load`), it is the conditioning phase's: loaded at its
  // first picture, before the refine it feeds, given back after its last.
  const std::string_view phase =
      _defer_load ? model_memory::kPhaseCondition : std::string_view();
  auto weights = [&](const std::string& file) {
    return _defer_load ? model_memory::weight_claims_in_phase({file}, phase)
                       : model_memory::weight_claims({file});
  };
  for (auto& c : weights(cf.files.transformer)) {
    bag::set_integer(
        c.extra, model_memory::kClaimHeldBytes,
        (std::int64_t)genai::MetalKandinskySrDit::weight_bytes(cf.dit));
    out.push_back(std::move(c));
  }
  for (auto& c : weights(cf.files.vae)) {
    out.push_back(std::move(c));
  }
  // At a launch the picture's size is not known: booked at a 1024 x 1024
  // input, revised at each picture. Never at the last run's size -- the
  // plan is collected before reset_run_state().
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(), plan_bytes_(cf), phase)) {
    out.push_back(std::move(c));
  }
  // The ANE's modules, both as one unit: CoreML holds their bytes where no
  // other ledger here can see them. Granted at load. None where an int8
  // tier holds what they would stage (no module is built there).
  const std::uint64_t ane =
      genai::MetalKandinskySrDit::ane_runtime_bytes(cf.dit);
  if (ane > 0) {
    for (auto& c : model_memory::coreml_claims(ane_label_(),
                                               (std::size_t)ane, 1, phase)) {
      out.push_back(std::move(c));
    }
  }
  return out;
}

StageMemory
KandinskyImageSrStage::declare_memory() const
{
  StageMemory m;
  Configs cf;
  if (!configs_(&cf)) { return m; }
  m.hold(cf.files.transformer,
         _m && _m->sr ? _m->sr->dit().held_bytes()
                      : genai::MetalKandinskySrDit::weight_bytes(cf.dit));
  m.hold(cf.files.vae, model_memory::dir_weights_bytes(cf.files.vae));
  m.scratch = _scratch_stated > 0 ? _scratch_stated
                                  : plan_bytes_(cf);
  return m;
}

void
KandinskyImageSrStage::revise_scratch_(int h, int w, bool f32_out)
{
  if (!_m) { return; }
  const std::uint64_t bytes = run_bytes_(_m->cf, h, w, f32_out);
  if (bytes == 0 || bytes == _scratch_stated) { return; }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(scratch_label_(), bytes);
  }
  revise_memory(declare_memory());
}

bool
KandinskyImageSrStage::load_()
{
  if (_m && _m->sr) { return true; }
  auto m = std::make_unique<Model>();
  std::string err;
  if (!configs_(&m->cf, &err)) {
    session()->error(fmt("KandinskyImageSrStage('{}'): '{}': {}", this->id(),
                         _hf_dir, err));
    return false;
  }
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) {
    session()->error(fmt("KandinskyImageSrStage('{}'): no metal-compute "
                         "backend", this->id()));
    return false;
  }
  // THE ANE, as the plan granted it: both modules in the room it left (the
  // decision taken here, after every stage has claimed).
  if (m->cf.dit.ane_ffn) {
    const std::uint64_t bytes =
        genai::MetalKandinskySrDit::ane_runtime_bytes(m->cf.dit);
    const bool granted =
        bytes > 0 && model_memory::coreml_grant(session(), ane_label_(),
                                                (std::size_t)bytes, 1) > 0;
    if (!granted) {
      session()->info(fmt(
          "KandinskyImageSrStage('{}'): the ANE was asked for, but {}; the "
          "blocks keep the GPU", this->id(),
          bytes == 0 ? "the int8 tier holds what it would stage"
                     : fmt("the plan left its modules ({} MB) no room",
                           bytes >> 20)()));
      m->cf.dit.ane_ffn = m->cf.dit.ane_qkv = false;
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  m->ws_dit = genai::open_weight_set(m->cf.files.transformer, session());
  m->ws_vae = genai::open_weight_set(m->cf.files.vae, session());
  if (m->ws_dit && m->ws_vae) {
    m->sr = genai::KandinskySr::load(m->ws_dit, m->ws_vae, mc, m->cf.dit,
                                     _autotune, &err, _vae_i8_tier);
  }
  if (!m->sr) {
    session()->error(fmt("KandinskyImageSrStage('{}'): '{}': {}", this->id(),
                         _hf_dir, err.empty() ? "cannot open" : err));
    return false;
  }
  // What the load settled on (the int8 tier a GPU without matrix cores
  // declines) is what the run books.
  m->cf.dit = m->sr->dit().config();
  const int tier = m->cf.dit.i8_tier;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(m->cf.files.transformer,
                            m->sr->dit().held_bytes());
  }
  _t = m->cf.t;
  session()->info(fmt(
      "KandinskyImageSrStage('{}'): Kandinsky ImageSR loaded in {:.1f} s -- "
      "{} blocks x {} ({} MB held), GEMMs on {}{}{}; x{} at timestep {} "
      "({}), {} px tiles overlapping {}",
      this->id(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      m->cf.dit.blocks, m->cf.dit.dim, m->sr->dit().held_bytes() >> 20,
      m->sr->dit().uses_matrix_cores() ? "the matrix cores"
                                       : "the steel tiles",
      tier < 0 ? std::string()
               : fmt(", int8 {}", tier == 0   ? "accurate"
                                  : tier == 1 ? "fast"
                                  : tier == 2 ? "token"
                                              : "token_plain")(),
      std::string(m->cf.dit.sage_pv8    ? ", attention int8 (QK and P*V)"
                  : m->cf.dit.sage_attn ? ", attention int8 (QK)"
                                        : "") +
          (m->sr->vae().accel_note().empty()
               ? std::string()
               : ", the VAE's " + m->sr->vae().accel_note()) +
          (m->cf.dit.ane_qkv   ? ", q/k/v and feed-forward split with the "
                                 "Neural Engine"
           : m->cf.dit.ane_ffn ? ", the feed-forward split with the "
                                 "Neural Engine"
                               : ""),
      _factor, m->cf.t,
      _timestep > 0.0f ? std::string("as asked")
                       : fmt("creativity {}", _creativity)(),
      m->sr->tile_pixels(), _overlap));
  if (_i8_tier >= 0 && tier < 0) {
    session()->info(fmt("KandinskyImageSrStage('{}'): i8_gemm asks for the "
                        "matrix cores' int8 pipe, which this GPU does not "
                        "have; the GEMMs stay bf16", this->id()));
  }
  if (_vae_i8_tier >= 0 && m->sr->vae().accel_note().empty()) {
    session()->info(fmt("KandinskyImageSrStage('{}'): vae_i8_gemm asks for "
                        "the matrix cores' int8 convolution, which this GPU "
                        "does not have; the VAE stays f16", this->id()));
  }
  if (_sage_attn && !m->cf.dit.sage_attn) {
    session()->info(fmt("KandinskyImageSrStage('{}'): sage_attn asks for "
                        "the matrix cores' attention, which this GPU does "
                        "not have; attention stays bf16", this->id()));
  }
  _m = std::move(m);
  ++_loads;
  return true;
}

void
KandinskyImageSrStage::book_ane_()
{
  if (_ane_booked || !_m || !_m->sr || !_m->cf.dit.ane_ffn) { return; }
  if (!_m->sr->dit().ane_attempted()) { return; }
  _ane_booked = true;
  // What the modules hold at the chunk the first picture built them at, 0
  // where both declined.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch("coreml:" + ane_label_(),
                        _m->sr->dit().ane_held_bytes());
  }
}

// A load at the first picture: whatever it throws -- its own error, a config
// gone unreadable -- what the plan booked for it is given back first.
bool
KandinskyImageSrStage::load_deferred_()
{
  try {
    if (load_()) { return true; }
  } catch (...) {
    release_();
    throw;
  }
  release_();
  return false;
}

void
KandinskyImageSrStage::release_()
{
  // Deferred and never loaded -- no picture came, or the load failed --
  // the plan's bookings still stand.
  std::string dit = _booked_dit, vae = _booked_vae;
  if (_m) {
    dit = _m->cf.files.transformer;
    vae = _m->cf.files.vae;
    _m->bar.finish();
    _m.reset();
  } else if (!_defer_load || dit.empty()) {
    return;
  }
  // Everything this stage booked given back: the weights' declarations
  // and the run's arena withdrawn, so a peer sizing after this stream ends
  // does not count them.
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->drop_weights(dit);
    mgr->drop_weights(vae);
    mgr->revise_declaration(dit, 0);
    mgr->revise_declaration(vae, 0);
    mgr->revise_scratch(scratch_label_(), 0);
    if (_ane_ffn) { mgr->revise_scratch("coreml:" + ane_label_(), 0); }
  }
  _scratch_stated = 0;
  revise_memory(StageMemory{});
}

Job
KandinskyImageSrStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  if (!_defer_load) {
    load_();
    co_return;
  }
  Configs cf;
  if (configs_(&cf)) {
    _booked_dit = cf.files.transformer;
    _booked_vae = cf.files.vae;
  }
  co_return;
}

void
KandinskyImageSrStage::reset_run_state()
{
  _emitted = 0;
  // The ledger was re-declared at this launch's plan: the first picture
  // states the run's figure whatever the last run stated.
  _scratch_stated = 0;
  _warned_shape = false;
  _ane_booked = false;
}

Job
KandinskyImageSrStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    release_();
    ctx.signal_done();
    co_return;
  }
  if (!_m || !_m->sr) {
    // Deferred, the first picture loads it; else its error was at launch.
    if (!_defer_load || !load_deferred_()) { co_return; }
  }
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
          "KandinskyImageSrStage('{}'): expected one planar RGB picture a "
          "beat -- [3, H, W] or [4, H, W], u8, f16 or f32; got {}; "
          "skipping", this->id(),
          tb != nullptr ? std::string(TensorBeat::name_of(tb->dtype))
                        : std::string(p->describe())));
    }
    co_return;
  }
  const int ch = (int)tb->shape[0];
  const int h = (int)tb->shape[1], w = (int)tb->shape[2];
  const bool f32_out =
      _out_dtype == "f32" ||
      (_out_dtype == "auto" && tb->dtype != TensorBeat::DType::U8);
  // The picture as planar f32 in [0, 1] (load-image's u8 / 255, a float
  // picture clamped), an alpha channel composited over white.
  const std::size_t plane = (std::size_t)h * w;
  std::vector<float> in((std::size_t)3 * plane);
  {
    auto at = [&](int c, std::size_t i) -> float {
      const std::size_t k = (std::size_t)c * plane + i;
      switch (tb->dtype) {
        case TensorBeat::DType::U8: return (float)tb->as_u8()[k] / 255.0f;
        case TensorBeat::DType::F16:
          return std::min(std::max(
              (float)((const _Float16*)tb->as_u8())[k], 0.0f), 1.0f);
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
  }
  FlexData sideband = tb->sideband;
  p.reset();                                  // the picture is copied
  const int T = _m->sr->tile_pixels();
  const auto plan = genai::kandinsky_sr::plan(h, w, _factor, T, _overlap);
  revise_scratch_(h, w, f32_out);
  _m->bar = session()->open_progress("kandinsky image sr");
  const auto t0 = std::chrono::steady_clock::now();
  const int blocks = _m->cf.dit.blocks;
  const std::uint64_t total = (std::uint64_t)plan.tiles() * blocks;
  std::string err;
  genai::kandinsky_sr::Canvas canvas;
  const bool ok = genai::kandinsky_sr::upscale(
      in.data(), plan,
      [&](int index, int count, const float* tin, float* tout) {
        return _m->sr->tile(
            tin, tout, _m->cf.t_index, &err, [&](int done, int) {
              _m->bar.update((std::uint64_t)index * blocks + done, total,
                             fmt("tile {} of {}", index + 1, count)());
              return !ctx.stop_requested();
            });
      },
      &canvas);
  _m->bar.finish();
  book_ane_();
  std::vector<float>().swap(in);
  if (!ok) {
    if (!ctx.stop_requested()) {
      session()->warn(fmt("KandinskyImageSrStage('{}'): {}; the picture is "
                          "dropped", this->id(),
                          err.empty() ? "the upscale failed" : err));
    }
    co_return;
  }
  auto t = std::make_unique<TensorBeatPayload>();
  t->dtype = f32_out ? TensorBeat::DType::F32 : TensorBeat::DType::U8;
  t->shape = {3, canvas.h, canvas.w};
  const std::size_t n = (std::size_t)3 * canvas.h * canvas.w;
  t->resize_contiguous(n);
  if (f32_out) {
    std::memcpy(t->as_f32(), canvas.rgb.data(), n * 4);
  } else {
    // As the release saves it: x 255, clamped, truncated to a byte.
    std::uint8_t* d = t->as_u8();
    for (std::size_t i = 0; i < n; ++i) {
      d[i] = (std::uint8_t)std::min(std::max(canvas.rgb[i] * 255.0f, 0.0f),
                                    255.0f);
    }
  }
  std::vector<float>().swap(canvas.rgb);
  t->sideband = sideband.is_object() ? std::move(sideband)
                                     : FlexData::make_object();
  ++_emitted;
  session()->info(fmt(
      "KandinskyImageSrStage('{}'): {}x{} -> {}x{} (x{}, {} tile(s)) in "
      "{:.1f} s", this->id(), w, h, canvas.w, canvas.h, _factor,
      plan.tiles(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count()));
  co_await ctx.write(0, std::move(t));
}

VPIPE_REGISTER_STAGE(KandinskyImageSrStage)
VPIPE_REGISTER_SPEC(KandinskyImageSrStage, kSpec)

}  // namespace vpipe
