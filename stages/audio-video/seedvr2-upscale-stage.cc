#include "stages/audio-video/seedvr2-upscale-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/fs-scan.h"
#include "common/host-report.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/pil-resize.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/seedvr2/metal-seedvr2-dit.h"
#include "generative-models/seedvr2/metal-seedvr2-vae.h"
#include "generative-models/seedvr2/seedvr2-stream.h"
#include "generative-models/shared/stream-sizing.h"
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
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace fs = std::filesystem;
using genai::MetalSeedVr2Dit;
using genai::MetalSeedVr2Vae;
using genai::Seedvr2Stream;

namespace {

// Booked until the first frame says, where no output size is given.
constexpr int kPlanOutH = 2160, kPlanOutW = 3840;

constexpr SpecExtra kVariantChoices[] = {
  {spec_key::kChoices, "3b,7b,7b_sharp"},
};
constexpr SpecExtra kFormatChoices[] = {
  {spec_key::kChoices, "auto,fp16,int8_convrot"},
};
constexpr SpecExtra kModeChoices[] = {
  {spec_key::kChoices, "video,pictures"},
};
constexpr SpecExtra kColorChoices[] = {
  {spec_key::kChoices, "none,wavelet,adain"},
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
   .doc = "the SeedVR2 model: a models-DB key (Comfy-Org/SeedVR2-3B, "
          "-3B-int8, -7B, -7B-int8, -7B-sharp, -7B-sharp-int8), ComfyUI's "
          "repo root (diffusion_models/ beside vae/; `variant` and "
          "`dit_format` pick the file), or a DiT FILE (its VAE in the "
          "sibling vae/)",
   .suggest_db = kModelRegistryDb, .suggest_db_type = "seedvr2"},
  {.key = "variant", .type = ConfigType::String, .required = false,
   .doc = "where `hf_dir` is the repo root: '3b' (default), '7b' or "
          "'7b_sharp' (the 7B tuned for sharper detail)",
   .def_str = "3b", .extra = kVariantChoices},
  {.key = "dit_format", .type = ConfigType::String, .required = false,
   .doc = "where `hf_dir` is the repo root: 'fp16', 'int8_convrot' "
          "(ComfyUI's int8 repack: half the bytes, widened per GEMM -- or "
          "run as stored on an M5's token tiers), or 'auto' (default: "
          "fp16 where it is there, else int8). The repo's fp8, MXFP8 and "
          "NVFP4 files are not read",
   .def_str = "auto", .extra = kFormatChoices},
  {.key = "scale", .type = ConfigType::Real, .required = false,
   .doc = "the resize before restoration (Pillow's Lanczos, as ComfyUI's "
          "'scale by multiplier'; the size Python's round of the side "
          "times this): 2 (default; the video template's), 4 the image "
          "template's. SeedVR2 restores the resized frames, it does not "
          "enlarge them itself. 0.25 .. 8",
   .def_real = 2.0},
  {.key = "output_width", .type = ConfigType::Int, .required = false,
   .doc = "optional, with output_height: resize every frame to exactly "
          "this size instead of by `scale` (and the resource plan books "
          "it). 0 (default): by scale",
   .def_int = 0},
  {.key = "output_height", .type = ConfigType::Int, .required = false,
   .doc = "optional: see output_width", .def_int = 0},
  {.key = "mode", .type = ConfigType::String, .required = false,
   .doc = "'video' (default): every beat a frame of one clip, restored "
          "together a chunk at a time. 'pictures': every beat a picture of "
          "its own (sizes may differ), restored alone",
   .def_str = "video", .extra = kModeChoices},
  {.key = "chunk_frames", .type = ConfigType::Int, .required = false,
   .doc = "video: frames restored together (1 + 4n: 1, 5, 9, 13, ...), as "
          "ComfyUI's SeedVR2TemporalChunk 'manual'. 0 (default) 'auto': "
          "the most whose working set fits this Mac's GPU working set "
          "beside the weights (a property of the device and the frame "
          "size, the same every run). A longer clip is cut into chunks",
   .def_int = 0},
  {.key = "temporal_overlap", .type = ConfigType::Int, .required = false,
   .doc = "video: latent frames (4 frames each) shared by adjacent chunks "
          "and cross-faded (a Hann fade over the middle third), as "
          "SeedVR2TemporalChunk's; 0 (default) joins them end to end",
   .def_int = 0},
  {.key = "vae_tile", .type = ConfigType::Int, .required = false,
   .doc = "the VAE's spatial tiles, as ComfyUI's tiled VAE (tiles of this "
          "many pixels overlapping by 64, blended by cosine ramps; a "
          "multiple of 16, 128 .. 4096): what it falls back to where a "
          "whole frame does not fit. 0 (default) 'auto': the whole frame "
          "(the reference's result) where its working set fits this Mac's "
          "GPU working set beside the weights, else 512-pixel tiles. -1: "
          "always the whole frame. The VAE holds ~12 KB a pixel of a whole "
          "frame: a 2048 x 2048 picture ~50 GB, 512-pixel tiles ~3 GB",
   .def_int = 0},
  {.key = "seed", .type = ConfigType::Int, .required = false,
   .doc = "the one step's noise: torch's CPU normal draw at this seed, "
          "drawn per chunk at its shape as ComfyUI's KSampler draws it. "
          "959948902156062 (default) is the template's",
   .def_int = (std::int64_t)959948902156062ll},
  {.key = "color_correction", .type = ConfigType::String, .required = false,
   .doc = "SeedVR2PostProcessing's: 'none' (default, the templates'), "
          "'wavelet' (the restored frame's detail over the input's low "
          "frequencies) or 'adain' (each channel's mean and spread moved "
          "to the input's)",
   .def_str = "none", .extra = kColorChoices},
  {.key = "output_dtype", .type = ConfigType::String, .required = false,
   .doc = "'auto' (default): u8 for u8 in, f32 for f32 / f16. 'u8': as "
          "ComfyUI saves it, 255 x clamped and truncated. 'f32': planar "
          "0..1",
   .def_str = "auto", .extra = kDtypeChoices},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): the DiT's block projections on the "
          "int8 GEMM tiers. Matrix cores only (M5 and later)",
   .def_bool = false},
  {.key = "i8_gemm_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8: 'accurate' (default; per call, groups of 64), "
          "'fast' / 'token' (held int8, rotated), 'token_plain'. An int8 "
          "ConvRot file runs as stored on 'token' and 'token_plain'",
   .def_str = "accurate", .extra = kI8TierChoices},
  {.key = "sage_attn", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): SageAttention's int8 QK in the DiT's "
          "window attention. Matrix cores only",
   .def_bool = false},
  {.key = "sage_pv8", .type = ConfigType::Bool, .required = false,
   .doc = "with sage_attn: the P*V in int8 too", .def_bool = false},
  {.key = "autotune", .type = ConfigType::Bool,
   .doc = "whether the int8 accurate tier's split-K tuner measures; false "
          "repeats a run bit for bit (accel-keys.h kAutotune). Default "
          "true",
   .def_bool = true},
  {.key = "ane_ffn", .type = ConfigType::Bool, .required = false,
   .doc = "split each block's VIDEO feed-forward by rows between the GPU "
          "and the Apple Neural Engine, concurrently (fp16 on the ANE: the "
          "3B's SwiGLU, the 7B's GELU with its biases): one module, "
          "claimed from the resource plan, its weights staged per block "
          "under the attention. The tier MEASURES both engines and keeps "
          "the GPU alone where that is faster. For an M4-class Mac; a "
          "block whose feed-forward an int8 tier holds ('fast' and up) "
          "keeps the GPU",
   .def_bool = false},
  {.key = "ane_qkv", .type = ConfigType::Bool, .required = false,
   .doc = "with ane_ffn: each block's video q|k|v too, as a second module "
          "(one matmul), split the same way and booked with it as one "
          "claim",
   .def_bool = false},
  {.key = "ane_rows", .type = ConfigType::Real, .required = false,
   .doc = "the ANE's share of each split's rows, rounded down to whole "
          "2048-row chunks; 0 (default) balances from the two engines' "
          "measured times",
   .def_real = 0.0},
  {.key = "ane_int8", .type = ConfigType::Bool, .required = false,
   .doc = "with ane_ffn and ane_qkv: the q|k|v module in INT8 (LOSSY, "
          "W8A8), rotated by ane_int8_tier 'token' (default) or not "
          "('token_plain'). The feed-forward keeps fp16. Needs macOS 26",
   .def_bool = false},
  {.key = "ane_int8_tier", .type = ConfigType::String, .required = false,
   .doc = "which int8 ane_int8 runs: 'token' (default; Walsh-Hadamard "
          "rotated per 256) or 'token_plain' (unrotated)",
   .def_str = "token", .extra = kAneInt8TierChoices},
};

const PortSpec kIports[] = {
  {.name = "frames",
   .doc = "planar RGB TensorBeat [3, H, W] per beat: u8, or f32 / f16 in "
          "0..1",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "frames",
   .doc = "the restored frames, planar [3, H', W'] (the resize's size, "
          "even sides), one per frame in and in order, each with its "
          "input's sideband. Video comes out a chunk behind",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 1},
};
const StageSpec kSpec = {
  .type_name = "seedvr2-upscale",
  .doc = "image and video restoration and upscaling by SeedVR2 (3B or 7B, "
         "one step): every frame resized by `scale`, then restored a chunk "
         "of frames at a time through its causal video VAE.",
  .display_name = "SeedVR2 Upscale",
  .category = StageCategory::Visual,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

double
round_half_even_(double v)
{
  return std::nearbyint(v);   // the default mode is to nearest, ties even
}

}  // namespace

struct Seedvr2UpscaleStage::Plan {
  Files files;
  MetalSeedVr2Dit::Config dit;
};

struct Seedvr2UpscaleStage::Model {
  Plan plan;
  std::shared_ptr<genai::WeightSet> ws_dit, ws_vae;
  std::unique_ptr<MetalSeedVr2Dit> dit;
  std::unique_ptr<MetalSeedVr2Vae> vae;
  std::unique_ptr<Seedvr2Stream> stream;
  UiProgress bar;
  // A chunk's step as it goes ("seedvr2 read" / "restore" / "decode"),
  // reopened for each chunk and step: a host follows the one going.
  UiProgress step_bar;
  int step_kind = -1;
  std::int64_t step_first = -1;
  double t0 = 0.0;
  // The plan's word that the box is TIGHT (plan_streaming): the blocks
  // stream either way, but only a tight box declares less than the whole
  // stack. `whole` the stack held, `declared` the figure last revised to.
  bool bounded = false;
  std::uint64_t whole = 0, declared = 0;
};

Seedvr2UpscaleStage::Seedvr2UpscaleStage(const SessionContextIntf* s,
                                         std::string id,
                                         std::vector<InEdge> ip, FlexData cfg)
  : TypedStage<Seedvr2UpscaleStage>(s, std::move(id), std::move(ip),
                                    std::move(cfg))
{
  allocate_oports(spec().oports.size());
  _hf_dir = attr_str("hf_dir");
  _variant = attr_str("variant");
  _format = attr_str("dit_format");
  _scale = attr_real("scale");
  _out_w = (int)attr_int("output_width");
  _out_h = (int)attr_int("output_height");
  _chunk_frames = (int)attr_int("chunk_frames");
  _overlap = (int)attr_int("temporal_overlap");
  _vae_tile = (int)attr_int("vae_tile");
  _seed = (std::uint64_t)attr_int("seed");
  _out_dtype = attr_str("output_dtype");
  const std::string mode = attr_str("mode");
  const std::string col = attr_str("color_correction");
  auto bad = [&](const std::string& m) {
    fail_config(fmt("Seedvr2UpscaleStage('{}'): {}", this->id(), m));
  };
  if (_hf_dir.empty()) { { bad("`hf_dir` must name the model"); return; } }
  if (_variant != "3b" && _variant != "7b" && _variant != "7b_sharp") {
    { bad(fmt("variant '{}' is not 3b, 7b or 7b_sharp", _variant)()); return; }
  }
  if (_format != "auto" && _format != "fp16" && _format != "int8_convrot") {
    { bad(fmt("dit_format '{}' is not auto, fp16 or int8_convrot",
                   _format)()); return; }
  }
  if (!(_scale >= 0.25 && _scale <= 8.0)) {
    { bad(fmt("scale {} is outside 0.25 .. 8", _scale)()); return; }
  }
  if ((_out_w == 0) != (_out_h == 0) ||
      (_out_w != 0 && (_out_w < 16 || _out_h < 16 || _out_w > 16384 ||
                       _out_h > 16384))) {
    { bad(fmt("output_width x output_height {} x {}: both 0, or both "
                   "in 16 .. 16384", _out_w, _out_h)()); return; }
  }
  if (mode != "video" && mode != "pictures") {
    { bad(fmt("mode '{}' is not video or pictures", mode)()); return; }
  }
  _pictures = mode == "pictures";
  if (_chunk_frames < 0 || (_chunk_frames > 0 && (_chunk_frames - 1) % 4)) {
    { bad(fmt("chunk_frames {} is not 0 or 1 + 4n", _chunk_frames)()); return; }
  }
  if (_overlap < 0) { { bad("temporal_overlap is negative"); return; } }
  if (_vae_tile != 0 && _vae_tile != -1 &&
      (_vae_tile < 128 || _vae_tile > 4096 || _vae_tile % 16 != 0)) {
    bad(fmt("vae_tile {} is not 0, -1 or a multiple of 16 in 128 .. 4096",
            _vae_tile)());
    return;
  }
  if (col != "none" && col != "wavelet" && col != "adain") {
    { bad(fmt("color_correction '{}' is not none, wavelet or adain",
                   col)()); return; }
  }
  _color = col == "wavelet" ? 1 : col == "adain" ? 2 : 0;
  if (_out_dtype != "auto" && _out_dtype != "u8" && _out_dtype != "f32") {
    { bad(fmt("output_dtype '{}' is not auto, u8 or f32",
                   _out_dtype)()); return; }
  }
  if (attr_bool("i8_gemm")) {
    const std::string t = attr_str("i8_gemm_tier");
    _i8_tier = t == "accurate" || t.empty() ? 0
               : t == "fast"               ? 1
               : t == "token"              ? 2
               : t == "token_plain"        ? 3
                                           : -2;
    if (_i8_tier == -2) {
      { bad(fmt("i8_gemm_tier '{}' is not accurate, fast, token or "
                     "token_plain", t)()); return; }
    }
  }
  _sage_attn = attr_bool("sage_attn");
  _sage_pv8 = _sage_attn && attr_bool("sage_pv8");
  _autotune = attr_bool("autotune");
  _ane_ffn = attr_bool("ane_ffn");
  // Only with the feed-forward: the two modules are one booking.
  _ane_qkv = _ane_ffn && attr_bool("ane_qkv");
  _ane_int8 = _ane_qkv && attr_bool("ane_int8");
  _ane_rows = (float)std::clamp(attr_real("ane_rows"), 0.0, 1.0);
  {
    const std::string t = attr_str("ane_int8_tier");
    if (!t.empty() && t != "token" && t != "token_plain") {
      bad(fmt("ane_int8_tier must be 'token' or 'token_plain' (got '{}')",
              t)());
      return;
    }
    _ane_int8_plain = _ane_int8 && t == "token_plain";
  }
}

Seedvr2UpscaleStage::~Seedvr2UpscaleStage() = default;

const StageSpec&
Seedvr2UpscaleStage::spec() const noexcept
{
  return kSpec;
}

bool
Seedvr2UpscaleStage::resolve_files(const std::string& dir,
                                   const std::string& variant,
                                   const std::string& format, Files* out,
                                   std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  *out = Files{};
  std::error_code ec;
  const fs::path p(dir);
  auto vae_near = [&](const fs::path& base) -> std::string {
    for (const fs::path& d : {base / "vae", base}) {
      for (const char* n : {"seedvr2_ema_vae_fp16.safetensors",
                            "ema_vae_fp16.safetensors"}) {
        if (fs::is_regular_file(d / n, ec)) { return (d / n).string(); }
      }
    }
    return {};
  };
  if (fs::is_regular_file(p, ec)) {
    out->dit = p.string();
    const fs::path par = p.parent_path();
    out->vae = vae_near(par.filename() == "diffusion_models"
                            ? par.parent_path()
                            : par);
    if (out->vae.empty()) {
      return fail(fmt("seedvr2: no VAE (vae/seedvr2_ema_vae_fp16."
                      "safetensors) beside '{}'", dir)());
    }
    return true;
  }
  if (!fs::is_directory(p, ec)) {
    return fail(fmt("seedvr2: '{}' is neither a file nor a folder", dir)());
  }
  const fs::path dm = fs::is_directory(p / "diffusion_models", ec)
                          ? p / "diffusion_models"
                          : p;
  const std::string stem = "seedvr2_" + variant + "_";
  for (const char* f : {"fp16", "int8_convrot"}) {
    if (format != "auto" && format != f) { continue; }
    const fs::path c = dm / (stem + f + ".safetensors");
    if (fs::is_regular_file(c, ec)) {
      out->dit = c.string();
      break;
    }
  }
  if (out->dit.empty()) {
    return fail(fmt("seedvr2: no {}{} DiT ({}*.safetensors) under '{}'",
                    variant, format == "auto" ? "" : " " + format, stem,
                    dm.string())());
  }
  out->vae = vae_near(p);
  if (out->vae.empty()) {
    return fail(fmt("seedvr2: no VAE (vae/seedvr2_ema_vae_fp16.safetensors)"
                    " under '{}'", dir)());
  }
  return true;
}

void
Seedvr2UpscaleStage::output_size(int h, int w, double scale, int out_w,
                                 int out_h, int* oh, int* ow)
{
  if (out_w > 0 && out_h > 0) {
    *oh = out_h;
    *ow = out_w;
    return;
  }
  *oh = std::max(1, (int)round_half_even_((double)h * scale));
  *ow = std::max(1, (int)round_half_even_((double)w * scale));
}

bool
Seedvr2UpscaleStage::plan_(Plan* out, std::string* err) const
{
  const ResolvedModel rm = resolve_model(session(), _hf_dir);
  if (!resolve_files(rm.dir.empty() ? _hf_dir : rm.dir, _variant, _format,
                     &out->files, err)) {
    return false;
  }
  auto ws = genai::WeightSet::open(out->files.dit, nullptr);
  if (!ws) {
    if (err != nullptr) { *err = "seedvr2: cannot open " + out->files.dit; }
    return false;
  }
  if (!MetalSeedVr2Dit::config_from_weights(ws->src(), &out->dit, err)) {
    return false;
  }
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
Seedvr2UpscaleStage::ane_label_() const
{
  return fmt("ane-ffn/{}", this->id())();
}

// The video rows a forward runs at the planned output size and chunk: the
// ANE modules are booked at it.
int
Seedvr2UpscaleStage::plan_tokens_(const Plan& p) const
{
  const int oh = _out_h > 0 ? _out_h : kPlanOutH;
  const int ow = _out_w > 0 ? _out_w : kPlanOutW;
  int tile = 0, cl = 1;
  shape_(p, oh, ow, &tile, &cl);
  return cl * ((oh + 15) / 16) * ((ow + 15) / 16);
}

// What the ANE's modules hold at the chunk the first forward built them
// at, once (0 where both declined).
void
Seedvr2UpscaleStage::book_ane_()
{
  if (_ane_booked || !_m || !_m->dit || !_m->plan.dit.ane_ffn) { return; }
  if (!_m->dit->ane_attempted()) { return; }
  _ane_booked = true;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch("coreml:" + ane_label_(), _m->dit->ane_held_bytes());
  }
}

std::string
Seedvr2UpscaleStage::scratch_label_() const
{
  return fmt("seedvr2-upscale:{}", this->id())();
}

// What a run at h x w holds beside the models, with the VAE tiled at
// `tile` (0 whole) and chunks of `cl` latents.
std::uint64_t
Seedvr2UpscaleStage::run_bytes_(const Plan& p, int h, int w, int frames,
                                int tile, int cl) const
{
  const auto col = (Seedvr2Stream::Color)_color;
  std::uint64_t b =
      Seedvr2Stream::run_bytes(p.dit, h, w, cl, frames, col, tile, 64);
  // The stage's own: a frame in (its bytes at the source's size and the
  // output's, the floats) and a beat out.
  const std::uint64_t px = (std::uint64_t)3 * h * w;
  b += px * (1 + 1 + 4) + px * 4;
  return b;
}

// THE RUN'S SHAPE at h x w: the VAE whole where its working set fits, else
// ComfyUI's 512-pixel tiles (vae_tile says otherwise when set), and the
// most latents a chunk may hold whose working set fits beside the weights
// (chunk_frames says otherwise when set) -- against the GPU working set
// this Mac gives a process (Metal's recommended size, scaled to the
// believed RAM), 10% kept: a property of the device, the model and the
// frame size, so every run of a graph decides the same (ComfyUI's auto
// reads FREE memory).
void
Seedvr2UpscaleStage::shape_(const Plan& p, int h, int w, int* tile,
                            int* cl) const
{
  auto* mc = session() != nullptr && session()->services() != nullptr
                 ? session()->services()->metal_compute()
                 : nullptr;
  double room = 1e30;
  if (mc != nullptr && mc->memory_budget().recommended != 0) {
    const std::size_t ws =
        genai::stream_gpu_working_set(mc->memory_budget().recommended);
    room = 0.9 * (double)ws -
           (double)(MetalSeedVr2Dit::weight_bytes(p.dit) +
                    MetalSeedVr2Vae::weight_bytes(true, true));
  }
  const int fixed = _pictures ? 1
                    : _chunk_frames > 0 ? (_chunk_frames - 1) / 4 + 1
                                        : 0;
  auto fits = [&](int t, int c) {
    const int frames = _pictures ? 1 : 4 * (c - 1) + 1;
    return (double)run_bytes_(p, h, w, frames, t, c) <= room;
  };
  *tile = _vae_tile > 0 ? _vae_tile : _vae_tile < 0 ? 0
          : fits(0, fixed > 0 ? fixed : 1) ? 0
                                           : 512;
  if (fixed > 0) {
    *cl = fixed;
    return;
  }
  int best = 1;
  for (int c = 2; c <= 64 && fits(*tile, c); ++c) { best = c; }
  *cl = best;
}

std::vector<ResourceClaim>
Seedvr2UpscaleStage::declare_resources() const
{
  std::vector<ResourceClaim> out;
  Plan p;
  if (!plan_(&p)) { return out; }
  // The DiT streams its blocks where the box is tight (decided at load):
  // claimed at every block held, its floor the trunk and a slot pair.
  {
    ResourceClaim c = model_memory::weight_claim_streamable(
        p.files.dit, (std::size_t)MetalSeedVr2Dit::floor_bytes(p.dit));
    bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                     (std::int64_t)MetalSeedVr2Dit::weight_bytes(p.dit));
    out.push_back(std::move(c));
  }
  for (auto& c : model_memory::weight_claims({p.files.vae})) {
    bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                     (std::int64_t)MetalSeedVr2Vae::weight_bytes(true, true));
    out.push_back(std::move(c));
  }
  // The ANE's modules, both as one unit: CoreML holds their bytes where no
  // other ledger here can see them. Granted at load. None where an int8
  // tier holds what they would stage.
  const std::uint64_t ane =
      MetalSeedVr2Dit::ane_runtime_bytes(p.dit, plan_tokens_(p));
  if (ane > 0) {
    for (auto& c : model_memory::coreml_claims(ane_label_(),
                                               (std::size_t)ane, 1, {})) {
      out.push_back(std::move(c));
    }
  }
  // The frame booked: the output size given, else 3840 x 2160 -- never the
  // last run's (the plan is read before reset_run_state()).
  const int oh = _out_h > 0 ? _out_h : kPlanOutH;
  const int ow = _out_w > 0 ? _out_w : kPlanOutW;
  int tile = 0, cl = 1;
  shape_(p, oh, ow, &tile, &cl);
  for (auto& c : model_memory::scratch_claims(
           scratch_label_(),
           run_bytes_(p, oh, ow, _pictures ? 1 : 4 * (cl - 1) + 1, tile,
                      cl) +
               MetalSeedVr2Dit::load_transient_bytes(p.dit),
           {})) {
    out.push_back(std::move(c));
  }
  return out;
}

StageMemory
Seedvr2UpscaleStage::declare_memory() const
{
  StageMemory m;
  Plan p;
  if (!plan_(&p)) { return m; }
  m.hold(p.files.dit, _m && _m->dit ? _m->declared
                                    : MetalSeedVr2Dit::weight_bytes(p.dit));
  m.hold(p.files.vae, _m && _m->vae
                          ? _m->vae->held_bytes()
                          : MetalSeedVr2Vae::weight_bytes(true, true));
  const int oh = _out_h > 0 ? _out_h : kPlanOutH;
  const int ow = _out_w > 0 ? _out_w : kPlanOutW;
  int tile = 0, cl = 1;
  shape_(p, oh, ow, &tile, &cl);
  m.scratch = _scratch_stated != 0
                  ? _scratch_stated
                  : run_bytes_(p, oh, ow, _pictures ? 1 : 4 * (cl - 1) + 1,
                               tile, cl);
  return m;
}

bool
Seedvr2UpscaleStage::load_()
{
  if (_m && _m->dit && _m->vae) { return true; }
  auto m = std::make_unique<Model>();
  std::string err;
  if (!plan_(&m->plan, &err)) {
    session()->error(fmt("Seedvr2UpscaleStage('{}'): {}", this->id(), err));
    return false;
  }
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) {
    session()->error(fmt("Seedvr2UpscaleStage('{}'): no metal-compute "
                         "backend", this->id()));
    return false;
  }
  // STREAM, THEN RETAIN: every block streams through the slot pair and
  // block residency keeps each one the box has room for after it ran
  // (start_stream_ sets its reserve), so a roomy box holds the whole stack
  // after the first forward and a tight one what it really holds.
  // plan_streaming's `stream` (against TOTAL RAM) says only whether the
  // box is tight -- what the load declares. VPIPE_PRELOAD=1 loads every
  // block at once (the A/B); VPIPE_SEEDVR2_RESIDENT_BLOCKS=<n> holds the
  // first n at load (-1 every block), residency keeping more beside them.
  {
    auto& c = m->plan.dit;
    const model_memory::StreamPlan sp = model_memory::plan_streaming(
        session(), m->plan.files.dit, "", model_memory::kStreamHeadroom);
    m->bounded = sp.stream;
    c.resident_blocks = model_memory::stream_blocks_by_default(sp) ? 0 : -1;
    if (const char* e = std::getenv("VPIPE_SEEDVR2_RESIDENT_BLOCKS")) {
      c.resident_blocks = std::atoi(e);
    }
    MetalSeedVr2Dit::Config all = c;
    all.resident_blocks = -1;
    m->whole = MetalSeedVr2Dit::weight_bytes(all);
  }
  // THE ANE, as the plan granted it: both modules in the room it left (the
  // decision taken here, after every stage has claimed).
  if (m->plan.dit.ane_ffn) {
    const std::uint64_t bytes = MetalSeedVr2Dit::ane_runtime_bytes(
        m->plan.dit, plan_tokens_(m->plan));
    const bool granted =
        bytes > 0 && model_memory::coreml_grant(session(), ane_label_(),
                                                (std::size_t)bytes, 1) > 0;
    if (!granted) {
      session()->info(fmt(
          "Seedvr2UpscaleStage('{}'): the ANE was asked for, but {}; the "
          "blocks keep the GPU", this->id(),
          bytes == 0 ? "the int8 tier holds what it would stage"
                     : fmt("the plan left its modules ({} MB) no room",
                           bytes >> 20)()));
      m->plan.dit.ane_ffn = m->plan.dit.ane_qkv = false;
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  m->ws_dit = genai::open_weight_set(m->plan.files.dit, session());
  m->ws_vae = genai::open_weight_set(m->plan.files.vae, session());
  if (m->ws_dit && m->ws_vae) {
    m->dit = MetalSeedVr2Dit::load(m->ws_dit, mc, m->plan.dit, &err);
    if (m->dit) {
      m->vae = MetalSeedVr2Vae::load(m->ws_vae, mc, true, true, &err);
    }
  }
  if (!m->dit || !m->vae) {
    session()->error(fmt("Seedvr2UpscaleStage('{}'): '{}': {}", this->id(),
                         _hf_dir, err.empty() ? "cannot open" : err));
    return false;
  }
  m->plan.dit = m->dit->config();
  // What the load declares: on a tight box what it holds (the trunk and
  // the slot pair, growing as residency keeps blocks -- correct_holding_),
  // on a roomy one the whole stack it is about to keep.
  m->declared = m->bounded && m->dit->streams()
                    ? MetalSeedVr2Dit::weight_bytes(m->dit->config())
                    : std::max<std::uint64_t>(m->whole,
                                              m->dit->held_bytes());
  if (auto* mgr = session()->services()->generative_model_manager()) {
    if (m->bounded && m->dit->streams()) {
      mgr->note_streaming(m->plan.files.dit);
    }
    mgr->revise_declaration(m->plan.files.dit, m->declared);
    mgr->revise_declaration(m->plan.files.vae, m->vae->held_bytes());
  }
  const auto& c = m->plan.dit;
  session()->info(fmt(
      "Seedvr2UpscaleStage('{}'): SeedVR2 {} loaded in {:.1f} s -- {} blocks "
      "x {}, {} ({} MB held), VAE {} MB{}{}", this->id(),
      c.dim == 2560 ? "3B" : "7B",
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      c.blocks, c.dim, c.int8 ? "int8 ConvRot" : "fp16",
      m->dit->held_bytes() >> 20, m->vae->held_bytes() >> 20,
      c.i8_tier < 0 ? std::string()
                    : fmt(", int8 tier {}", c.i8_tier)(),
      c.sage_pv8 ? ", attention int8 (QK and P*V)"
      : c.sage_attn ? ", attention int8 (QK)" : ""));
  if (m->dit->streams()) {
    session()->info(fmt(
        "Seedvr2UpscaleStage('{}'): {} of {} blocks held at load, the rest "
        "streamed through two {} MB slots and kept as the box has room{}",
        this->id(), m->dit->resident_blocks(), c.blocks,
        MetalSeedVr2Dit::slot_bytes(c) >> 20,
        m->bounded ? " (the plan finds the box tight)" : ""));
  }
  if (c.ane_ffn) {
    session()->info(fmt("Seedvr2UpscaleStage('{}'): the video's {} split "
                        "with the ANE", this->id(),
                        c.ane_qkv ? "q|k|v and feed-forward"
                                  : "feed-forward"));
  }
  if (_i8_tier >= 0 && c.i8_tier < 0) {
    session()->info(fmt("Seedvr2UpscaleStage('{}'): i8_gemm asks for the "
                        "matrix cores' int8 pipe, which this GPU does not "
                        "have", this->id()));
  }
  _m = std::move(m);
  ++_loads;
  return true;
}

void
Seedvr2UpscaleStage::release_()
{
  std::string dit, vae;
  if (_m) {
    dit = _m->plan.files.dit;
    vae = _m->plan.files.vae;
    _m->step_bar.finish();
    _m->bar.finish();
    _m.reset();
  }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    if (!dit.empty()) {
      mgr->drop_weights(dit);
      mgr->drop_weights(vae);
      mgr->revise_declaration(dit, 0);
      mgr->revise_declaration(vae, 0);
    }
    mgr->revise_scratch(scratch_label_(), 0);
    if (_ane_ffn) { mgr->revise_scratch("coreml:" + ane_label_(), 0); }
  }
  _scratch_stated = 0;
  _ane_booked = false;
  revise_memory(StageMemory{});
}

Job
Seedvr2UpscaleStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  load_();
  co_return;
}

void
Seedvr2UpscaleStage::reset_run_state()
{
  if (_m) { _m->stream.reset(); }
  _sb.clear();
  _emitted = 0;
  _scratch_stated = 0;
  _f32_out = false;
  _warned_shape = false;
  _stopped = false;
  _in_h = _in_w = 0;
  _cl = 0;
}

// A beat to the resized frame: f32 planar 0..1. ComfyUI's Lanczos goes
// through 8 bits (np.clip(255 x, 0, 255).astype(uint8), Pillow, / 255), so
// a float frame is truncated to bytes first, as it does.
bool
Seedvr2UpscaleStage::frame_in_(const TensorBeatPayload& tb,
                               std::vector<float>* out, int* oh, int* ow)
{
  const int h = (int)tb.shape[1], w = (int)tb.shape[2];
  const std::size_t n = (std::size_t)3 * h * w;
  std::vector<std::uint8_t> u8(n);
  const std::uint8_t* src = tb.as_u8();
  if (tb.dtype == TensorBeat::DType::U8) {
    std::memcpy(u8.data(), src, n);
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      float v;
      if (tb.dtype == TensorBeat::DType::F32) {
        std::memcpy(&v, src + 4 * i, 4);
      } else {
        __fp16 hv;
        std::memcpy(&hv, src + 2 * i, 2);
        v = (float)hv;
      }
      u8[i] = (std::uint8_t)std::clamp(255.0f * v, 0.0f, 255.0f);
    }
  }
  output_size(h, w, _scale, _out_w, _out_h, oh, ow);
  std::vector<std::uint8_t> r((std::size_t)3 * *oh * *ow);
  if (*oh == h && *ow == w) {
    r = std::move(u8);
  } else {
    genai::pil_resize_u8(u8.data(), 3, h, w, r.data(), *oh, *ow,
                         genai::PilFilter::kLanczos);
  }
  out->resize(r.size());
  for (std::size_t i = 0; i < r.size(); ++i) {
    (*out)[i] = (float)r[i] / 255.0f;
  }
  return true;
}

// Whether a stream of h x w frames fits, and its stream started: the
// chunk chosen, the working set booked.
bool
Seedvr2UpscaleStage::start_stream_(int h, int w)
{
  shape_(_m->plan, h, w, &_tile, &_cl);
  const std::uint64_t run = run_bytes_(
      _m->plan, h, w, _pictures ? 1 : 4 * (_cl - 1) + 1, _tile, _cl);
  auto* mc = session()->services()->metal_compute();
  const auto mb = mc->memory_budget();
  if (mb.recommended != 0) {
    const std::size_t ws = genai::stream_gpu_working_set(mb.recommended);
    const std::size_t have = ws > mb.allocated ? ws - mb.allocated : 0;
    if ((double)run / 0.95 > (double)have) {
      FlexData d = FlexData::make_object();
      d.as_object().insert("stage", FlexData::make_string(this->id()));
      d.as_object().insert("step", FlexData::make_string("upscale"));
      d.as_object().insert("width", FlexData::make_uint((std::uint64_t)w));
      d.as_object().insert("height", FlexData::make_uint((std::uint64_t)h));
      d.as_object().insert("need", FlexData::make_uint(run));
      d.as_object().insert("have", FlexData::make_uint(have));
      host_report(session(), "memory", std::move(d));
      const std::string why = fmt(
          "Seedvr2UpscaleStage('{}'): not enough memory to restore {}x{} "
          "frames: a chunk of {} latent frame(s) wants ~{} MB, against ~{} "
          "MB of GPU working set left. Give a smaller `scale` or "
          "output size, or `vae_tile`{}.",
          this->id(), w, h, _cl, run >> 20, have >> 20,
          _pictures || _cl == 1 ? "" : ", or fewer chunk_frames")();
      release_();
      session()->error(fmt("{}", why));   // throws
      return false;
    }
  }
  Seedvr2Stream::Options o;
  o.chunk_latents = _cl;
  o.overlap = _overlap;
  o.seed = _seed;
  o.color = (Seedvr2Stream::Color)_color;
  o.tile = _tile;
  _m->stream = std::make_unique<Seedvr2Stream>(_m->dit.get(), _m->vae.get(),
                                               mc, o);
  _m->step_kind = -1;
  _m->step_first = -1;
  _m->stream->set_progress([this](Seedvr2Stream::Step st, int done,
                                  int total, std::int64_t first,
                                  std::int64_t last) {
    if (!_m) { return; }
    const int kind = (int)st;
    if (kind != _m->step_kind || first != _m->step_first) {
      static constexpr const char* kNames[] = {
          "seedvr2 read", "seedvr2 restore", "seedvr2 decode"};
      _m->step_bar.finish();
      _m->step_bar = session()->open_progress(kNames[kind]);
      _m->step_kind = kind;
      _m->step_first = first;
    }
    // The clip's frames, from 1, as a host words them.
    _m->step_bar.update((std::uint64_t)std::max(0, done),
                        (std::uint64_t)std::max(0, total),
                        total > 0 ? fmt("frames {}-{}", first + 1,
                                        last + 1)()
                                  : fmt("frames {}-", first + 1)());
    if (total > 0 && done >= total) {
      _m->step_bar.finish();
      _m->step_kind = -1;
    }
  });
  // What residency must leave free beside the DiT: this stream's working
  // set (the VAE's encode and decode run between its forwards). The
  // probe sized for several forwards -- a clip's chunks, or the pictures
  // after this one, which find the blocks this one kept.
  if (_m->dit->streams()) {
    _m->dit->set_residency_reserve((std::size_t)run);
    _m->dit->set_residency_schedule(_pictures ? 2 : 8);
  }
  // The VAE's pool keeps the largest picture's buffers: the booking only
  // grows within a run.
  if (run > _scratch_stated) {
    _scratch_stated = run;
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(scratch_label_(), run);
    }
    revise_memory(declare_memory());
  }
  return true;
}

// Where a stream's time went: the DiT's one step a chunk, the VAE's
// encode and decode -- seconds, TFLOP counted, TFLOP/s.
void
Seedvr2UpscaleStage::correct_holding_()
{
  if (!(_m && _m->dit && _m->dit->streams())) { return; }
  // Every block kept: the slot pair is two blocks nothing reads.
  (void)_m->dit->release_idle_slots();
  _kept_bytes = _m->dit->kept_block_bytes();
  const std::uint64_t held = _m->dit->held_bytes();
  const std::uint64_t d = _m->bounded ? held : std::max(held, _m->whole);
  if (d == _m->declared) { return; }
  _m->declared = d;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_declaration(_m->plan.files.dit, d);
  }
  revise_memory(declare_memory());
  session()->log_debug(fmt(
      "Seedvr2UpscaleStage('{}'): the DiT holds {} MB ({} of {} blocks, "
      "{} kept by residency); declared {} MB", this->id(), held >> 20,
      _m->dit->resident_blocks(), _m->dit->config().blocks,
      _m->dit->kept_blocks(), d >> 20));
}

void
Seedvr2UpscaleStage::meter_(const Seedvr2Stream& st)
{
  correct_holding_();
  auto line = [](const char* n, const Seedvr2Stream::Meter& m) {
    return fmt("{} {:.1f} s / {:.2f} TFLOP / {:.1f} TFLOP/s", n, m.s,
               m.gflop * 1e-3, m.s > 0 ? m.gflop * 1e-3 / m.s : 0.0)();
  };
  session()->info(fmt("Seedvr2UpscaleStage('{}'): {} chunk(s): {}; {}; "
                      "{}; {} of {} blocks resident", this->id(),
                      st.chunks(), line("DiT", st.dit_meter()),
                      line("VAE encode", st.encode_meter()),
                      line("VAE decode", st.decode_meter()),
                      _m->dit->resident_blocks(), _m->dit->config().blocks));
}

Job
Seedvr2UpscaleStage::drain_(RuntimeContext& ctx)
{
  Seedvr2Stream::Frame f;
  while (_m && _m->stream && _m->stream->next(&f)) {
    auto t = std::make_unique<TensorBeatPayload>();
    t->shape = {3, f.h, f.w};
    const std::size_t n = (std::size_t)3 * f.h * f.w;
    if (_f32_out) {
      t->dtype = TensorBeat::DType::F32;
      t->data.resize(n * 4);
      std::memcpy(t->data.data(), f.px, n * 4);
    } else {
      t->dtype = TensorBeat::DType::U8;
      t->data.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        t->data[i] = (std::uint8_t)std::clamp(255.0f * f.px[i], 0.0f, 255.0f);
      }
    }
    FlexData sb = FlexData::make_object();
    for (auto it = _sb.begin(); it != _sb.end(); ++it) {
      if (it->first == (_pictures ? (std::int64_t)_emitted : f.index)) {
        if (it->second.is_object()) { sb = std::move(it->second); }
        _sb.erase(it);
        break;
      }
    }
    t->sideband = std::move(sb);
    ++_emitted;
    co_await ctx.write(0, std::move(t));
    _m->bar.update(_emitted, 0,
                   fmt("frame {}, {} chunk(s)", _emitted,
                       _m->stream->chunks())());
  }
}

Job
Seedvr2UpscaleStage::process(RuntimeContext& ctx)
{
  auto stop = [&ctx]() { return ctx.stop_requested(); };
  auto p = co_await ctx.read(0);
  const bool eos = !p;
  if (!(_m && _m->dit)) {
    if (eos) { ctx.signal_done(); }
    co_return;
  }
  // After a stop, a frame still queued is dropped unread.
  if (!eos && _stopped) { co_return; }
  if (!eos) {
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(p.get());
    if (tb == nullptr || tb->shape.size() != 3 || tb->shape[0] != 3 ||
        tb->shape[1] <= 0 || tb->shape[2] <= 0 ||
        (tb->dtype != TensorBeat::DType::U8 &&
         tb->dtype != TensorBeat::DType::F32 &&
         tb->dtype != TensorBeat::DType::F16)) {
      if (!_warned_shape) {
        _warned_shape = true;
        session()->warn(fmt("Seedvr2UpscaleStage('{}'): expected one planar "
                            "RGB frame a beat -- [3, H, W], u8, f32 or f16; "
                            "skipping", this->id()));
      }
      co_return;
    }
    const bool u8in = tb->dtype == TensorBeat::DType::U8;
    std::vector<float> fr;
    int h = 0, w = 0;
    frame_in_(*tb, &fr, &h, &w);
    const std::int64_t idx = _pictures ? (std::int64_t)(_emitted +
                                                        _sb.size())
                                       : (_m->stream
                                              ? _m->stream->frames_in()
                                              : 0);
    _sb.emplace_back(idx, tb->sideband);
    p.reset();
    if (_m->stream && !_pictures && (h != _in_h || w != _in_w)) {
      session()->warn(fmt("Seedvr2UpscaleStage('{}'): a {}x{} frame in a "
                          "{}x{} clip; skipping", this->id(), w, h, _in_w,
                          _in_h));
      _sb.pop_back();
      co_return;
    }
    if (!_m->stream) {
      _f32_out = _out_dtype == "f32" || (_out_dtype == "auto" && !u8in);
      _in_h = h;
      _in_w = w;
      if (!start_stream_(h, w)) { co_return; }
      _m->bar = session()->open_progress("seedvr2 upscale");
      _m->t0 = std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count();
      session()->info(fmt("Seedvr2UpscaleStage('{}'): {}x{} frames{}, "
                          "{} latent frame(s) a chunk, the VAE {}; {} MB "
                          "booked", this->id(), w, h,
                          _pictures ? " (pictures)" : "", _cl,
                          _tile > 0 ? fmt("in {}-pixel tiles", _tile)()
                                    : std::string("whole"),
                          _scratch_stated >> 20));
    }
    std::string err;
    if (!_m->stream->push(fr.data(), h, w, &err, stop)) {
      session()->warn(fmt("Seedvr2UpscaleStage('{}'): {}; the stream "
                          "restarts", this->id(), err));
      _m->stream.reset();
      _sb.clear();
      co_return;
    }
    if (stop()) { _stopped = true; }
    book_ane_();
    correct_holding_();
    if (_pictures) {
      if (!_stopped && !_m->stream->finish(&err, stop)) {
        session()->warn(fmt("Seedvr2UpscaleStage('{}'): {}", this->id(),
                            err));
      }
      co_await drain_(ctx);
      meter_(*_m->stream);
      _m->stream.reset();
      co_return;
    }
    co_await drain_(ctx);
    co_return;
  }
  if (_m->stream) {
    std::string err;
    if (!_stopped && !stop() && !_m->stream->finish(&err, stop) &&
        !err.empty()) {
      session()->warn(fmt("Seedvr2UpscaleStage('{}'): the last chunk: {}",
                          this->id(), err));
    }
    co_await drain_(ctx);
    meter_(*_m->stream);
  }
  if (_m->t0 > 0.0) {
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count() - _m->t0;
    session()->info(fmt("Seedvr2UpscaleStage('{}'): {} frame(s) restored "
                        "in {:.1f} s ({:.2f} s a frame)", this->id(),
                        _emitted, s,
                        _emitted > 0 ? s / (double)_emitted : 0.0));
  }
  release_();
  ctx.signal_done();
}

VPIPE_REGISTER_STAGE(Seedvr2UpscaleStage)
VPIPE_REGISTER_SPEC(Seedvr2UpscaleStage, kSpec)

}  // namespace vpipe
