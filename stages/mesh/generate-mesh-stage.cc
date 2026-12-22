#include "stages/mesh/generate-mesh-stage.h"
#include "stages/mesh/pixal3d-views.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/perf-flops.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/trellis2/trellis2-pipeline.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "interfaces/ui-delegate-intf.h"
#include "stages/mesh/mesh-format.h"
#include "stages/mesh/mesh-tools.h"
#include "generative-models/trellis2/trellis2-voxels.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

namespace fs = std::filesystem;

// Texels between charts: a texture filtered (bilinear, and down its mip
// chain a few levels) at a chart's edge still reads its own chart.
constexpr int kTexPadding = 4;

constexpr SpecExtra kFamilyChoices[] = {
  {spec_key::kChoices, "auto,trellis2,pixal3d"},
};
constexpr SpecExtra kPipelineChoices[] = {
  {spec_key::kChoices, "auto,1024_cascade,1536_cascade,512"},
};
constexpr SpecExtra kTextureChoices[] = {
  {spec_key::kChoices, "uv,vertex,none"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};

constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "the image-to-3D model: a models-DB key (microsoft/TRELLIS.2-4B, "
          "or TencentARC/Pixal3D for posed views) or its directory "
          "(pipeline.json -- Pixal3D's pipeline_mv.json -- beside ckpts/)",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "trellis2,pixal3d"},
  {.key = "family", .type = ConfigType::String, .required = false,
   .doc = "the model family; auto reads it off the checkpoint (trellis2: "
          "one picture; pixal3d: posed views, see `views`)",
   .def_str = "auto", .extra = kFamilyChoices},
  {.key = "ss_decoder", .type = ConfigType::String, .required = false,
   .doc = "TRELLIS.2's sparse-structure decoder: microsoft/TRELLIS-image-"
          "large (a models-DB key or its directory) or its ckpts/"
          "ss_dec_conv3d_16l8_fp16.safetensors. Empty: Pixal3D's own, else "
          "looked for beside hf_dir in the models tree",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "trellis2-ss-decoder", .is_path = true},
  {.key = "image_encoder", .type = ConfigType::String, .required = false,
   .doc = "the picture's encoder: facebook/dinov3-vitl16-pretrain-lvd1689m "
          "(gated on Hugging Face; the DINOv3 license). Empty: looked for "
          "beside hf_dir in the models tree",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "dinov3",
   .is_path = true},
  {.key = "pipeline", .type = ConfigType::String, .required = false,
   .doc = "auto (the default): the release's -- TRELLIS.2 1024_cascade, "
          "Pixal3D 1536_cascade. 1024_cascade: the shape at 512, then at "
          "1024 on its upsampled structure, a mesh on a 1024^3 grid; "
          "1536_cascade (Pixal3D): the same at up to 1536, stepped down by "
          "128 while the structure holds 49,152 voxels or more; 512 "
          "(TRELLIS.2): one stage, a 512^3 grid -- faster, coarser",
   .def_str = "auto", .extra = kPipelineChoices},
  {.key = "views", .type = ConfigType::String, .required = false,
   .doc = "Pixal3D: the posed views -- a directory holding transforms.json "
          "(camera_angle_x, mesh_scale, frames [{file_path, "
          "transform_matrix}], each matrix camera-to-world in Blender's "
          "axes, the first frame the front view) and the pictures it names, "
          "each with its background cut out (alpha). With the image port "
          "unwired the stage runs once on them and ends",
   .is_path = true},
  {.key = "num_views", .type = ConfigType::Int, .required = false,
   .doc = "Pixal3D: the first this many frames of `views`; 0 (the "
          "default) every frame",
   .def_int = 0},
  {.key = "naf", .type = ConfigType::String, .required = false,
   .doc = "Pixal3D: NAF's upsampler (valeoai/NAF's naf_release.pth, or its "
          "directory). Empty: looked for beside hf_dir in the models tree",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "naf",
   .is_path = true},
  {.key = "texture", .type = ConfigType::String, .required = false,
   .doc = "uv (the default): the mesh simplified, unwrapped (xatlas) and "
          "the texture model's colours, metallic and roughness baked into "
          "textures, as the release exports it; vertex: per-vertex colours "
          "and _METALLIC / _ROUGHNESS attributes, no UVs; none: the shape "
          "alone (the texture model is not run -- a third less time)",
   .def_str = "uv", .extra = kTextureChoices},
  {.key = "faces", .type = ConfigType::Int, .required = false,
   .doc = "simplify the mesh to at most this many triangles "
          "(meshoptimizer). 0 (the default): 1,000,000 with `texture: uv` "
          "(the release's export), every face otherwise; -1: never",
   .def_int = 0},
  {.key = "texture_size", .type = ConfigType::Int, .required = false,
   .doc = "the baked textures' side in texels, 256 .. 8192 (`texture: uv`)",
   .def_int = 2048},
  {.key = "seed", .type = ConfigType::Int, .required = false,
   .doc = "the noise's seed (torch's CPU generator, drawn as the "
          "reference draws it): one picture and seed make one mesh",
   .def_int = 42},
  {.key = "steps", .type = ConfigType::Int, .required = false,
   .doc = "the sampling steps of every flow stage; 0 (the default) takes "
          "the release's (12)",
   .def_int = 0},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the flow models' block projections -- "
          "q|k|v, the attentions' outputs, the cross query, the MLP's two "
          "-- on the int8 GEMM tiers; the condition's projection, the "
          "input / output / time layers, the image encoder and the "
          "decoders stay as they are. Matrix cores only (M5 and later): "
          "elsewhere it does nothing. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 i8_gemm runs: 'accurate' (default) quantizes each "
          "bf16 weight per call at groups of 64; 'fast' and 'token' HOLD "
          "the projections int8 (about half their bytes) at a rotated "
          "group or per channel; 'token_plain' the same unrotated",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK on the flow "
          "models' attention (every call of 4096 query rows or more: the "
          "structure model's 4096 voxels, the shape and texture models' "
          "tokens; Q and K per token, K smoothed by its mean). Matrix cores "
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
   .doc = "the object cut out: planar RGBA [4, H, W] (load-image `alpha: "
          "keep`), u8 or f16 / f32 in [0, 1]; or RGB [3, H, W] with a mask "
          "on iport1. Unwired with Pixal3D: `views` is the input",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
  {.name = "mask",
   .doc = "optional: the alpha of an RGB picture, [1, H, W] or [H, W], a "
          "beat for each picture",
   .type = &typeid(TensorBeatPayload), .tags = "mask", .clock_group = 0},
  {.name = "text",
   .doc = "RESERVED for text-to-3D families: no family takes a prompt yet",
   .type = &typeid(FlexDataPayload), .tags = "text", .clock_group = 1},
};
const PortSpec kOports[] = {
  {.name = "mesh",
   .doc = "a mesh a picture (vpipe.mesh/1): positions and indices; with "
          "`texture: uv` normals, UVs and base-colour / metallic-roughness "
          "textures, with `texture: vertex` colours and _METALLIC / "
          "_ROUGHNESS; glTF's frame",
   .type = &typeid(TensorListPayload), .tags = "mesh", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "generate-mesh",
  .doc       = "Image to 3D: a cut-out picture in, a textured triangle mesh "
               "(vpipe.mesh/1) out -- TRELLIS.2 (a sparse structure, then "
               "shape and texture latents on it, decoded to a dual-grid "
               "mesh), or Pixal3D's TRELLIS.2 on posed views (`views`). "
               "save-mesh writes it as a GLB.",
  .display_name = "Generate Mesh",
  .category  = StageCategory::Visual,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

std::string
resolved_(const SessionContextIntf* s, const std::string& key)
{
  if (key.empty()) { return key; }
  const ResolvedModel rm = resolve_model(s, key);
  return rm.dir.empty() ? key : rm.dir;
}

// Element (c, y, x) of a [C, H, W] picture beat -- or (y, x) of an
// [H, W] / [1, H, W] mask, c 0 -- as a byte, read by its strides (a
// decoder's rows may be padded, a slice offset).
std::uint8_t
byte_(const TensorBeatPayload& t, int c, int y, int x)
{
  const std::vector<std::int64_t> st =
      t.strides.empty() ? t.contiguous_strides() : t.strides;
  const std::size_t d = t.shape.size();
  std::int64_t k = t.storage_offset + (std::int64_t)y * st[d - 2] +
                   (std::int64_t)x * st[d - 1];
  if (d == 3) { k += (std::int64_t)c * st[0]; }
  const std::uint8_t* b = t.bytes_();
  switch (t.dtype) {
    case TensorBeat::DType::U8: return b[k];
    case TensorBeat::DType::F16: {
      const float v = (float)((const _Float16*)b)[k];
      return (std::uint8_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f);
    }
    default:
      return (std::uint8_t)std::lround(
          std::clamp(((const float*)b)[k], 0.0f, 1.0f) * 255.0f);
  }
}

bool
picture_dtype_(const TensorBeatPayload& t)
{
  return t.dtype == TensorBeat::DType::U8 ||
         t.dtype == TensorBeat::DType::F16 ||
         t.dtype == TensorBeat::DType::F32;
}

}  // namespace

struct GenerateMeshStage::Model {
  genai::Trellis2::Paths paths;
  std::unique_ptr<genai::Trellis2> t2;
  UiProgress bar;
};

GenerateMeshStage::GenerateMeshStage(const SessionContextIntf* s,
                                     std::string id,
                                     std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<GenerateMeshStage>(s, std::move(id), std::move(ip),
                                  std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  _family = attr_str("family");
  _ss_dec = attr_str("ss_decoder");
  _encoder = attr_str("image_encoder");
  _pipeline = attr_str("pipeline");
  _views = attr_str("views");
  _num_views = (int)attr_int("num_views");
  _naf = attr_str("naf");
  _texture = attr_str("texture");
  _seed = (std::uint64_t)attr_int("seed");
  _steps = (int)attr_int("steps");
  _sage = attr_bool("sage_attn");
  _sage_pv8 = _sage && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      fail_config(fmt("GenerateMeshStage('{}'): i8_gemm_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' (got "
                      "'{}')", this->id(), t));
      return;
    }
  }
  if (_hf_dir.empty()) {
    fail_config(fmt("GenerateMeshStage('{}'): `hf_dir` must name the model "
                    "(microsoft/TRELLIS.2-4B)", this->id()));
    return;
  }
  if (_family != "auto" && _family != "trellis2" && _family != "pixal3d") {
    fail_config(fmt("GenerateMeshStage('{}'): family '{}' is not one this "
                    "build runs (trellis2, pixal3d)", this->id(), _family));
    return;
  }
  if (_pipeline != "auto" && _pipeline != "1024_cascade" &&
      _pipeline != "1536_cascade" && _pipeline != "512") {
    fail_config(fmt("GenerateMeshStage('{}'): pipeline '{}' is not auto, "
                    "1024_cascade, 1536_cascade or 512", this->id(),
                    _pipeline));
    return;
  }
  if (_num_views < 0) {
    fail_config(fmt("GenerateMeshStage('{}'): num_views {} is negative",
                    this->id(), _num_views));
    return;
  }
  if (_texture != "uv" && _texture != "vertex" && _texture != "none") {
    fail_config(fmt("GenerateMeshStage('{}'): texture '{}' is not uv, "
                    "vertex or none", this->id(), _texture));
    return;
  }
  _faces = attr_int("faces");
  _tex_size = (int)attr_int("texture_size");
  if (_faces < -1) {
    fail_config(fmt("GenerateMeshStage('{}'): faces {} is under -1",
                    this->id(), _faces));
    return;
  }
  if (_tex_size < 256 || _tex_size > 8192) {
    fail_config(fmt("GenerateMeshStage('{}'): texture_size {} is outside "
                    "256 .. 8192", this->id(), _tex_size));
    return;
  }
  if (_steps < 0 || _steps > 100) {
    fail_config(fmt("GenerateMeshStage('{}'): steps {} is outside 0 .. 100",
                    this->id(), _steps));
    return;
  }
}

GenerateMeshStage::~GenerateMeshStage() = default;

const StageSpec&
GenerateMeshStage::spec() const noexcept
{
  return kSpec;
}

std::string
GenerateMeshStage::label_() const
{
  return "generate-mesh:" + id();
}

std::vector<ResourceClaim>
GenerateMeshStage::declare_resources() const
{
  // The weights load one model at a time INSIDE a picture, so the run is
  // ONE arena, weights included -- booked at a typical structure, revised
  // at each picture's before the decode (never at the last run's: the plan
  // is collected before reset_run_state()).
  return model_memory::scratch_claims(label_(), picture_bytes_(0), {});
}

std::size_t
GenerateMeshStage::target_faces_() const
{
  return _faces < 0                ? 0
         : _faces > 0              ? (std::size_t)_faces
         : _texture == "uv"        ? 1000000
                                   : 0;
}

std::uint64_t
GenerateMeshStage::finish_bytes(const Finish& f)
{
  using U = std::uint64_t;
  const U A = f.attrs ? 24 : 0;    // per-vertex attributes, f32 [V, 6]
  const U N = f.uv ? f.voxels : 0;
  // From the run: the mesh, its attributes, the texture's voxels.
  const U h0 = 12 * f.vertices + 12 * f.faces + A * f.vertices + 36 * N;
  U peak = h0 + mesh::orient_bytes(f.faces);
  const bool simp = f.target > 0 && f.faces > f.target;
  const U F2 = f.kept_faces > 0 ? f.kept_faces
               : simp           ? f.target
                                : f.faces;
  const U V2 = f.kept_vertices > 0 ? f.kept_vertices
               : simp ? std::min<U>(f.vertices, F2)
                      : f.vertices;
  if (simp) {
    // meshoptimizer's arrays, then the kept vertices' attributes copied
    // beside the old.
    peak = std::max(peak, h0 + mesh::simplify_bytes(f.vertices, f.faces) +
                              A * V2);
  }
  if (!f.uv) {
    // The output beat: positions, indices, colours, metallic, roughness.
    const U h1 = 12 * V2 + 12 * F2 + A * V2;
    return std::max(peak, h1 + 24 * V2 + 12 * F2);
  }
  // The attributes go (the bake reads the voxels).
  const U h1 = 12 * V2 + 12 * F2 + 36 * N;
  peak = std::max(peak, h1 + mesh::normals_bytes(V2));
  const U hn = h1 + 12 * V2;                     // + the normals
  peak = std::max(peak, hn + mesh::unwrap_bytes((std::size_t)F2));
  const U Vu = f.split_vertices > 0 ? f.split_vertices : F2 * 3 / 2;
  const U h2 = hn + 12 * Vu + 12 * F2;           // + uv, xref, indices
  // The sampler's table built, then the coordinates freed.
  const U tab = genai::trellis2::VoxelSampler::bytes_for(N, 6) - 24 * N;
  peak = std::max(peak, h2 + tab);
  const U h3 = h2 + tab - 12 * N;
  const U S2 = (U)f.tex_size * f.tex_size;
  peak = std::max(peak, h3 + mesh::bake_bytes(f.tex_size, 6));
  // The output beat (positions, normals, uv, indices, both textures)
  // beside the texels and the mask.
  return std::max(peak, h3 + 25 * S2 + 32 * Vu + 12 * F2 + 7 * S2);
}

bool
GenerateMeshStage::matrix_cores_() const
{
  auto* mc = session()->services()->metal_compute();
  return mc != nullptr && mc->supports_matrix_cores();
}

int
GenerateMeshStage::i8_tier_() const
{
  return genai::relayvsr::effective_i8_tier(_i8_tier, matrix_cores_());
}

int
GenerateMeshStage::sage_mode_() const
{
  return !_sage || !matrix_cores_() ? 0 : _sage_pv8 ? 2 : 1;
}

std::uint64_t
GenerateMeshStage::picture_bytes_(std::size_t tokens) const
{
  const bool tex = _texture != "none";
  // The extracted mesh at the run's voxel estimate (400 a token): a
  // vertex a voxel, two faces a vertex (measured 357 / 719 a token), the
  // texture's volume the same voxels.
  const std::size_t vox =
      (tokens > 0 ? tokens : genai::Trellis2::kPlanTokens) * 400;
  Finish f;
  f.vertices = vox;
  f.faces = 2 * vox;
  f.target = target_faces_();
  f.attrs = tex;
  f.uv = _texture == "uv";
  f.tex_size = _tex_size;
  f.voxels = vox;
  // Pixal3D: its condition beside the flows, and the views as read.
  int nv = 0;
  std::uint64_t vb = 0;
  if (pixal3d_()) {
    nv = std::max(1, pixal3d_views_count(_views, _num_views));
    vb = pixal3d_views_bytes(_views, _num_views);
  }
  return vb + std::max(genai::Trellis2::run_bytes(tokens, tex, i8_tier_(),
                                                  _autotune, sage_mode_(),
                                                  nv),
                       finish_bytes(f));
}

bool
GenerateMeshStage::pixal3d_() const
{
  return genai::Trellis2::is_pixal3d(resolved_(session(), _hf_dir));
}

StageMemory
GenerateMeshStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _scratch_stated > 0 ? _scratch_stated : picture_bytes_(0);
  return m;
}

void
GenerateMeshStage::revise_(std::uint64_t bytes)
{
  if (bytes == _scratch_stated) { return; }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(label_(), bytes);
  }
  revise_memory(declare_memory());
}

bool
GenerateMeshStage::open_()
{
  if (_m) { return true; }
  auto m = std::make_unique<Model>();
  std::string err;
  const std::string root = resolved_(session(), _hf_dir);
  const bool p3 = genai::Trellis2::is_pixal3d(root);
  if (!p3 && !fs::exists(fs::path(root) / "pipeline.json")) {
    session()->error(fmt("GenerateMeshStage('{}'): '{}' is no image-to-3D "
                         "model this build knows (no pipeline.json)",
                         this->id(), _hf_dir));
    return false;
  }
  if ((_family == "trellis2" && p3) || (_family == "pixal3d" && !p3)) {
    session()->error(fmt("GenerateMeshStage('{}'): '{}' is {}, not the "
                         "family '{}' asks for", this->id(), _hf_dir,
                         p3 ? "Pixal3D" : "TRELLIS.2", _family));
    return false;
  }
  if (p3 && _views.empty()) {
    session()->error(fmt("GenerateMeshStage('{}'): Pixal3D takes posed "
                         "views: name their transforms.json directory with "
                         "`views`", this->id()));
    return false;
  }
  if (!p3 && !_views.empty()) {
    session()->error(fmt("GenerateMeshStage('{}'): `views` is Pixal3D's; "
                         "'{}' takes one picture on the image port",
                         this->id(), _hf_dir));
    return false;
  }
  if (!genai::Trellis2::resolve(root, resolved_(session(), _ss_dec),
                                resolved_(session(), _encoder), &m->paths,
                                &err, resolved_(session(), _naf))) {
    session()->error(fmt("GenerateMeshStage('{}'): {}", this->id(), err));
    return false;
  }
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) {
    session()->error(fmt("GenerateMeshStage('{}'): no metal-compute backend",
                         this->id()));
    return false;
  }
  // Private sets: the models are transient within a picture, and the run's
  // arena (above) books them.
  m->t2 = genai::Trellis2::open(m->paths, mc, nullptr, &err);
  if (!m->t2) {
    session()->error(fmt("GenerateMeshStage('{}'): {}", this->id(), err));
    return false;
  }
  _m = std::move(m);
  return true;
}

Job
GenerateMeshStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  open_();
  co_return;
}

void
GenerateMeshStage::reset_run_state()
{
  _scratch_stated = 0;
  _ran_views = false;
  _warned_shape = false;
}

Job
GenerateMeshStage::process(RuntimeContext& ctx)
{
  auto end_stream = [&]() {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(label_(), 0);
    }
    _scratch_stated = 0;
    revise_memory(StageMemory{});
    ctx.signal_done();
  };
  const bool p3 = _m && _m->paths.pixal3d;
  const bool wired = ctx.num_iports() > 0 && ctx.iport_connected(0);
  std::vector<std::uint8_t> rgba;
  int h = 0, w = 0;
  std::vector<genai::MetalPixal3dCondition::View> views;
  float mesh_scale = 1;
  FlexData sideband;
  if (!wired) {
    // Pixal3D's views from the config: one run, then the stage is done.
    if (!p3 || _ran_views) {
      end_stream();
      co_return;
    }
    _ran_views = true;
    std::string verr;
    if (!read_pixal3d_views(_views, _num_views, &views, &mesh_scale,
                            &verr)) {
      session()->warn(fmt("GenerateMeshStage('{}'): {}; no mesh", this->id(),
                          verr));
      end_stream();
      co_return;
    }
    sideband = FlexData::make_object();
    sideband.as_object().insert_or_assign("views", FlexData::make_string(_views));
  } else {
  auto p = co_await ctx.read(0);
  if (!p) {
    end_stream();
    co_return;
  }
  decltype(p) mp;
  if (ctx.num_iports() > 1 && ctx.iport_connected(1)) {
    mp = co_await ctx.read(1);
  }
  if (ctx.num_iports() > 2 && ctx.iport_connected(2)) {
    session()->warn(fmt("GenerateMeshStage('{}'): a text prompt is wired, "
                        "and no family takes one yet; it is ignored",
                        this->id()));
  }
  if (!_m) { co_return; }
  if (p3) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt("GenerateMeshStage('{}'): Pixal3D takes posed "
                          "views (`views`), not pictures on the image port: "
                          "leave it unwired; skipping", this->id()));
    }
    co_return;
  }
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(p.get());
  const auto* mk = dynamic_cast<const TensorBeatPayload*>(mp.get());
  const bool shape_ok =
      tb != nullptr && tb->shape.size() == 3 &&
      (tb->shape[0] == 4 || (tb->shape[0] == 3 && mk != nullptr)) &&
      tb->shape[1] > 0 && tb->shape[2] > 0 && picture_dtype_(*tb);
  if (!shape_ok) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt(
          "GenerateMeshStage('{}'): expected a cut-out picture -- planar "
          "RGBA [4, H, W], or RGB [3, H, W] with a mask; got {}; skipping",
          this->id(), tb != nullptr ? tb->describe() : p->describe()));
    }
    co_return;
  }
  h = (int)tb->shape[1];
  w = (int)tb->shape[2];
  const std::size_t n = (std::size_t)h * w;
  rgba.resize(4 * n);
  const int cin = tb->shape[0] == 4 ? 4 : 3;
  for (int c = 0; c < cin; ++c) {
    std::uint8_t* d = rgba.data() + (std::size_t)c * n;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) { *d++ = byte_(*tb, c, y, x); }
    }
  }
  if (cin == 3) {
    const bool ok = picture_dtype_(*mk) && mk->element_count() == n &&
                    (mk->shape.size() == 2 ||
                     (mk->shape.size() == 3 && mk->shape[0] == 1)) &&
                    mk->shape[mk->shape.size() - 2] == h;
    if (!ok) {
      session()->warn(fmt("GenerateMeshStage('{}'): the mask is not the "
                          "picture's size ({}x{}); skipping", this->id(), w,
                          h));
      co_return;
    }
    std::uint8_t* d = rgba.data() + 3 * n;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) { *d++ = byte_(*mk, 0, y, x); }
    }
  }
  sideband = tb->sideband;
  p.reset();
  mp.reset();
  }

  genai::Trellis2::Options o = _m->t2->defaults();
  o.seed = _seed;
  if (_pipeline != "auto") { o.pipeline = _pipeline; }
  o.texture = _texture != "none";
  o.keep_volume = _texture == "uv";
  o.sage = sage_mode_();
  o.i8_tier = i8_tier_();
  o.autotune = _autotune;
  if (_steps > 0) { o.ss.steps = o.shape.steps = o.tex.steps = _steps; }
  // The structure known: the run's booking at it, before the decode.
  o.structure = [&](std::size_t tokens) {
    revise_(picture_bytes_(tokens));
  };
  // PROGRESS: ONE bar a picture -- the model's run, then the finishing
  // (orient, simplify, unwrap, bake), each its share of the time measured
  // on the M4 Pro: with `texture: uv` the finishing is ~9% of a 1024
  // cascade (the unwrap most of it), else ~1%. Never moves backward
  // (xatlas restarts its own count at every packing).
  const bool uv = _texture == "uv";
  const double model_share = uv ? 0.91 : 0.99;
  std::uint64_t shown = 0;
  auto report = [&](double f, const char* what) {
    const std::uint64_t v =
        std::max(shown, (std::uint64_t)(std::clamp(f, 0.0, 1.0) * 1000));
    shown = v;
    _m->bar.update(v, 1000, what);
  };
  if ((_i8_tier >= 0 || _sage) && !matrix_cores_() && !_warned_accel) {
    _warned_accel = true;
    session()->info(fmt("GenerateMeshStage('{}'): i8_gemm / sage_attn ask "
                        "for the matrix cores (an M5 or later); this GPU "
                        "runs without them", this->id()));
  }
  _m->bar = session()->open_progress("generate mesh");
  const auto gpu0 = perf_flops::totals(perf_flops::kGpu);
  const auto t0 = std::chrono::steady_clock::now();
  genai::Trellis2::Result r;
  std::string err;
  auto on_progress = [&](double f, const char* what) {
    report(f * model_share, what);
  };
  auto on_stop = [&]() { return ctx.stop_requested(); };
  const bool ok =
      p3 ? _m->t2->run_views(std::move(views), mesh_scale, o, &r, &err,
                             on_progress, on_stop)
         : _m->t2->run(rgba.data(), h, w, o, &r, &err, on_progress,
                       on_stop);
  const double model_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  const double meter_tf =
      (double)(perf_flops::totals(perf_flops::kGpu).flops - gpu0.flops) /
      1e12;
  std::vector<std::uint8_t>().swap(rgba);
  if (!ok) {
    _m->bar.finish();
    if (!err.empty()) {
      session()->warn(fmt("GenerateMeshStage('{}'): {}; no mesh",
                          this->id(), err));
    }
    co_return;
  }
  // ---- post-processing, in the model's frame ---------------------------
  mesh::Tris t;
  t.positions = std::move(r.mesh.positions);
  t.indices = std::move(r.mesh.indices);
  std::vector<float> va = std::move(r.attrs);   // [V, 6] when textured
  const std::size_t target = target_faces_();
  const std::size_t faces_in = t.faces();
  // The models are gone: the arena is the finishing's now, at the mesh
  // extracted, then at each step's real counts.
  Finish fin;
  fin.vertices = t.vertices();
  fin.faces = faces_in;
  fin.target = target;
  fin.attrs = !va.empty();
  fin.uv = uv;
  fin.tex_size = _tex_size;
  fin.voxels = r.voxel_xyz.size() / 3;
  const std::uint64_t run_booked = _scratch_stated;
  std::uint64_t fin_booked = finish_bytes(fin);
  revise_(fin_booked);
  auto stopped = [&]() {
    if (!ctx.stop_requested()) { return false; }
    _m->bar.finish();
    return true;
  };
  auto post = [&](double f, const char* what) {
    report(model_share + (1.0 - model_share) * f, what);
  };
  using clk = std::chrono::steady_clock;
  auto secs = [](clk::time_point a) {
    return std::chrono::duration<double>(clk::now() - a).count();
  };
  const auto tp0 = clk::now();
  double t_orient = 0, t_simp = 0, t_unwrap = 0, t_bake = 0;
  // The extracted faces' winding disagrees across ~10% of shared edges;
  // every mode wants it consistent (a viewer's normals, the simplifier,
  // the unwrap's clusters).
  post(0.0, "orienting faces");
  mesh::unify_orientation(&t);
  t_orient = secs(tp0);
  if (target > 0 && t.faces() > target) {
    post(0.04, "simplifying");
    std::vector<std::uint32_t> kept;
    mesh::simplify(&t, target, &kept);
    t_simp = secs(tp0) - t_orient;
    if (!va.empty() && !uv) {
      std::vector<float> a(kept.size() * 6);
      for (std::size_t i = 0; i < kept.size(); ++i) {
        std::copy(va.begin() + (std::ptrdiff_t)kept[i] * 6,
                  va.begin() + (std::ptrdiff_t)kept[i] * 6 + 6,
                  a.begin() + (std::ptrdiff_t)i * 6);
      }
      va.swap(a);
    }
  }
  if (uv) { std::vector<float>().swap(va); }   // the bake reads the voxels
  fin.kept_vertices = t.vertices();
  fin.kept_faces = t.faces();
  fin_booked = std::max(fin_booked, finish_bytes(fin));
  revise_(finish_bytes(fin));
  if (stopped()) { co_return; }
  mesh::Unwrapped u;
  std::vector<float> normals, texels;
  std::vector<std::uint8_t> written;
  if (uv) {
    mesh::vertex_normals(t, &normals);
    post(0.12, "unwrapping");
    if (!mesh::unwrap(t, _tex_size, kTexPadding, &u, &err,
                      [&](double f) {
                        post(0.12 + 0.83 * f, "unwrapping");
                        return !ctx.stop_requested();
                      })) {
      _m->bar.finish();
      if (!err.empty()) {
        session()->warn(fmt("GenerateMeshStage('{}'): {}; no mesh",
                            this->id(), err));
      }
      co_return;
    }
    t_unwrap = secs(tp0) - t_orient - t_simp;
    fin.split_vertices = u.xref.size();
    fin_booked = std::max(fin_booked, finish_bytes(fin));
    revise_(finish_bytes(fin));
    if (stopped()) { co_return; }
    post(0.95, "baking textures");
    const genai::trellis2::VoxelSampler vs(
        r.voxel_xyz, std::move(r.voxel_attrs), 6, r.resolution);
    std::vector<std::int32_t>().swap(r.voxel_xyz);
    mesh::bake(t.positions, u, _tex_size, 6,
               [&vs](const float* p3, float* o6) {
                 return vs.sample(p3, o6);
               },
               &texels, &written);
    mesh::dilate(&texels, written, _tex_size, 6, 2 * kTexPadding + 4);
    t_bake = secs(tp0) - t_orient - t_simp - t_unwrap;
    session()->info(fmt(
        "GenerateMeshStage('{}'): {} -> {} faces in {:.1f} s, unwrapped "
        "into {} charts ({:.0f}% of {}^2) in {:.1f} s, baked in {:.1f} s",
        this->id(), faces_in, t.faces(), t_simp, u.charts,
        100.0f * u.utilization, _tex_size, t_unwrap, t_bake));
  }
  post(0.99, "writing the mesh");
  // vpipe.mesh/1, in glTF's frame: TRELLIS.2 is +Z up, so (x, y, z) ->
  // (x, z, -y) -- a rotation, so the winding stays. Pixal3D's voxels are
  // posed by its cameras (the front view on -y of a Z-up world, lifted
  // into the grid as (x, -z, y)), so its frame is +Y up already: its
  // release turns to_glb's output by diag(-1, -1, -1) after a y / z swap,
  // which is (x, y, z) -> (-x, y, -z) from the model's, again a rotation.
  auto rot = [p3](const float* s3, float* d3) {
    if (p3) {
      d3[0] = -s3[0];
      d3[1] = s3[1];
      d3[2] = -s3[2];
      return;
    }
    d3[0] = s3[0];
    d3[1] = s3[2];
    d3[2] = -s3[1];
  };
  auto out = std::make_unique<TensorListPayload>();
  FlexData hx = FlexData::make_object();
  if (sideband.is_object()) {
    hx.as_object().insert_or_assign("source", sideband);
  }
  hx.as_object().insert_or_assign(
      "resolution", FlexData::make_int(r.resolution));
  hx.as_object().insert_or_assign("seed",
                                  FlexData::make_uint(_seed));
  hx.as_object().insert_or_assign(
      "faces_extracted", FlexData::make_uint(faces_in));
  out->sideband = mesh::make_header(p3 ? "pixal3d" : "trellis2");
  out->sideband.as_object().insert_or_assign(mesh::kKeyExtras, hx);
  // Output vertex i is input vertex src(i): the unwrap's seams split them.
  const std::size_t Vin = t.vertices();
  const std::int64_t V = (std::int64_t)(uv ? u.xref.size() : Vin);
  const std::vector<std::uint32_t>& idx_src = uv ? u.indices : t.indices;
  const std::int64_t F = (std::int64_t)(idx_src.size() / 3);
  auto src = [&](std::int64_t i) -> std::size_t {
    return uv ? u.xref[(std::size_t)i] : (std::size_t)i;
  };
  {
    TensorBeat pos = mesh::make_item(mesh::kPositions,
                                     TensorBeat::DType::F32, {V, 3});
    auto* d = (float*)pos.bytes_();
    for (std::int64_t i = 0; i < V; ++i) {
      rot(t.positions.data() + src(i) * 3, d + i * 3);
    }
    mesh::put_item(*out, std::move(pos));
    TensorBeat ix = mesh::make_item(mesh::kIndices, TensorBeat::DType::U32,
                                    {F, 3});
    std::memcpy(ix.bytes_(), idx_src.data(), (std::size_t)F * 12);
    mesh::put_item(*out, std::move(ix));
  }
  if (uv) {
    TensorBeat nb = mesh::make_item(mesh::kNormals, TensorBeat::DType::F32,
                                    {V, 3});
    auto* nd = (float*)nb.bytes_();
    for (std::int64_t i = 0; i < V; ++i) {
      rot(normals.data() + src(i) * 3, nd + i * 3);
    }
    mesh::put_item(*out, std::move(nb));
    TensorBeat ub = mesh::make_item(mesh::kUv, TensorBeat::DType::F32,
                                    {V, 2});
    std::memcpy(ub.bytes_(), u.uv.data(), (std::size_t)V * 8);
    mesh::put_item(*out, std::move(ub));
    // The textures, as the release writes them: base colour sRGB with the
    // alpha beside it, metallic in B and roughness in G (glTF's packing),
    // each value clip(v * 255) truncated.
    const std::int64_t S = _tex_size;
    const std::size_t T = (std::size_t)S * S;
    TensorBeat bc = mesh::make_item(mesh::kBaseColorTexture,
                                    TensorBeat::DType::U8, {4, S, S});
    TensorBeat mr = mesh::make_item(mesh::kMetallicRoughnessTexture,
                                    TensorBeat::DType::U8, {3, S, S});
    std::uint8_t* bp = bc.bytes_();
    std::uint8_t* mp3 = mr.bytes_();
    auto q8 = [](float v) {
      return (std::uint8_t)std::clamp(v * 255.0f, 0.0f, 255.0f);
    };
    for (std::size_t k = 0; k < T; ++k) {
      const float* a6 = texels.data() + k * 6;
      bp[k] = q8(a6[0]);
      bp[T + k] = q8(a6[1]);
      bp[2 * T + k] = q8(a6[2]);
      bp[3 * T + k] = q8(a6[5]);
      mp3[k] = 0;
      mp3[T + k] = q8(a6[4]);
      mp3[2 * T + k] = q8(a6[3]);
    }
    std::vector<float>().swap(texels);
    mesh::put_item(*out, std::move(bc));
    mesh::put_item(*out, std::move(mr));
    FlexData mat = FlexData::make_object();
    mat.as_object().insert_or_assign(mesh::kMatMetallic,
                                     FlexData::make_real(1.0));
    mat.as_object().insert_or_assign(mesh::kMatRoughness,
                                     FlexData::make_real(1.0));
    mat.as_object().insert_or_assign(mesh::kMatDoubleSided,
                                     FlexData::make_bool(true));
    out->sideband.as_object().insert_or_assign(mesh::kKeyMaterial, mat);
    hx.as_object().insert_or_assign("charts", FlexData::make_uint(u.charts));
    out->sideband.as_object().insert_or_assign(mesh::kKeyExtras, hx);
  } else if (!va.empty()) {
    // The base colour is sRGB-encoded (the release bakes it into an sRGB
    // texture); COLOR_0 is linear.
    TensorBeat col = mesh::make_item(mesh::kColors, TensorBeat::DType::U8,
                                     {V, 4});
    TensorBeat met = mesh::make_item("metallic", TensorBeat::DType::F32,
                                     {V});
    TensorBeat rou = mesh::make_item("roughness", TensorBeat::DType::F32,
                                     {V});
    std::uint8_t* c = col.bytes_();
    auto* mp2 = (float*)met.bytes_();
    auto* rp = (float*)rou.bytes_();
    double msum = 0, rsum = 0;
    for (std::int64_t i = 0; i < V; ++i) {
      const float* a = va.data() + i * 6;
      for (int k = 0; k < 3; ++k) {
        const float v = a[k];
        const float lin = v <= 0.04045f
                              ? v / 12.92f
                              : std::pow((v + 0.055f) / 1.055f, 2.4f);
        c[i * 4 + k] = (std::uint8_t)std::lround(lin * 255.0f);
      }
      c[i * 4 + 3] = (std::uint8_t)std::lround(a[5] * 255.0f);
      mp2[i] = a[3];
      rp[i] = a[4];
      msum += a[3];
      rsum += a[4];
    }
    met.sideband.as_object().insert_or_assign(mesh::kItemAttribute,
                                         FlexData::make_bool(true));
    rou.sideband.as_object().insert_or_assign(mesh::kItemAttribute,
                                         FlexData::make_bool(true));
    mesh::put_item(*out, std::move(col));
    mesh::put_item(*out, std::move(met));
    mesh::put_item(*out, std::move(rou));
    // A viewer that ignores the custom attributes still reads the mesh's
    // mean metallic and roughness.
    FlexData mat = FlexData::make_object();
    mat.as_object().insert_or_assign(
        mesh::kMatMetallic, FlexData::make_real(V > 0 ? msum / V : 0.0));
    mat.as_object().insert_or_assign(
        mesh::kMatRoughness, FlexData::make_real(V > 0 ? rsum / V : 1.0));
    out->sideband.as_object().insert_or_assign(mesh::kKeyMaterial, mat);
  }
  out->sideband.as_object().insert_or_assign(mesh::kKeyBounds,
                                             mesh::compute_bounds(*out));
  report(1.0, "done");
  _m->bar.finish();
  ++_emitted;
  // THE METER: each phase's wall seconds (loads included) and the FLOPs
  // its models counted -- the same figures GpuFlopsTally credits the FLOP
  // meter at retire, so the counted total and the meter's credit over the
  // model's run agree (the finishing runs on the CPU and counts nothing).
  const double total_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  session()->info(fmt(
      "GenerateMeshStage('{}'): {} in {:.1f} s ({} tokens at {}^3)",
      this->id(), mesh::describe(*out), total_s, r.tokens, r.resolution));
  for (const auto& ph : r.phases) {
    session()->info(fmt(
        "GenerateMeshStage('{}'):   {:<10} {:7.1f} s {:9.2f} TFLOP {:6.2f} "
        "TFLOP/s", this->id(), ph.name, ph.seconds, ph.flops / 1e12,
        ph.seconds > 0 ? ph.flops / 1e12 / ph.seconds : 0.0));
  }
  session()->info(fmt(
      "GenerateMeshStage('{}'):   {:<10} {:7.1f} s {:9.2f} TFLOP {:6.2f} "
      "TFLOP/s (the meter credited {:.2f} TFLOP)", this->id(), "model",
      model_s, r.flops / 1e12,
      model_s > 0 ? r.flops / 1e12 / model_s : 0.0, meter_tf));
  if (o.i8_tier >= 0 || o.sage > 0 || r.nax_convs > 0) {
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    session()->info(fmt(
        "GenerateMeshStage('{}'):   accelerated: int8 GEMMs {} ({}), "
        "attentions on Sage {} QK / {} QK + P*V, decoder convs on the "
        "matrix cores {}", this->id(), r.i8_gemms,
        o.i8_tier >= 0 ? kTier[o.i8_tier] : "off", r.sage_qk, r.sage_pv8,
        r.nax_convs));
  }
  session()->info(fmt(
      "GenerateMeshStage('{}'):   finishing  orient {:.1f} s, simplify "
      "{:.1f} s, unwrap {:.1f} s, bake {:.1f} s", this->id(), t_orient,
      t_simp, t_unwrap, t_bake));
  session()->info(fmt(
      "GenerateMeshStage('{}'): booked {:.0f} MB through the model's run, "
      "{:.0f} MB through the finishing ({} voxels, {} -> {} vertices)",
      this->id(), run_booked / 1048576.0, fin_booked / 1048576.0,
      fin.voxels, fin.vertices,
      uv ? fin.split_vertices : fin.kept_vertices));
  co_await ctx.write(0, std::move(out));
}

VPIPE_REGISTER_STAGE(GenerateMeshStage)
VPIPE_REGISTER_SPEC(GenerateMeshStage, kSpec)

}  // namespace vpipe
