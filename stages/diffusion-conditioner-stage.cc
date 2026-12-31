#include "stages/diffusion-conditioner-stage.h"
#include "generative-models/flux3/metal-flux3-transformer.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-diffusers-layout.h"
#include "generative-models/gen-input.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/p-h3-image.h"
#include "common/beat-keys.h"
#include <chrono>

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "generative-models/qwen-image/qwen-image21-layout.h"
#include "generative-models/z-image/z-image-layout.h"
#include "generative-models/fibo2/fibo2-layout.h"
#include "generative-models/ideogram46/ideogram46-layout.h"
#include "generative-models/moss-image/metal-moss-image-transformer.h"
#include "generative-models/magi2/magi2-family.h"
#include "generative-models/magi2/magi2-layout.h"
#include "generative-models/magi2/magi2-text.h"
#include "generative-models/magi2/magi2-references.h"
#include "common/perf-scope.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/image-decode.h"
#include "stages/minimax-h3-image-host.h"
#include "stages/model-config-source.h"
#include "stages/model-memory-host.h"
#include "stages/model-registry.h"

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/conditioner-profile.h"
#include "generative-models/content-screen.h"
#include "generative-models/context-manager.h"
#include "generative-models/image-model-registry.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/model-loader.h"
#include "generative-models/qwen3/metal-qwen-encoder-chat.h"
#include "generative-models/video-model-registry.h"
#include "generative-models/vosr/metal-dinov2-encoder.h"
#include "generative-models/vosr/metal-vosr-transformer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#endif

#include <memory>
#include <string>
#include <vector>

namespace vpipe {

namespace {

// The model iport (a model-select source) overrides hf_dir. Inserted after the
// prompt + negative inputs, so it is iport2 (ref_image follows at iport3).
// (Referenced only from the Apple-gated code; maybe_unused for non-Apple.)
[[maybe_unused]] constexpr unsigned kModelPort = 2;

// Closed value sets for the editor's dropdowns. The idle policies are
// model_memory::parse_unload_policy's modern four (it also takes the
// legacy "always" / "never", which this stage's own doc still names);
// the reference modes are the ctor's own three.
constexpr SpecExtra kUnloadChoices[] = {
  {spec_key::kChoices, "auto,destroy,park,keep"},
};
constexpr SpecExtra kReferenceModeChoices[] = {
  {spec_key::kChoices, "auto,latch,per_beat"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "autotune", .type = ConfigType::Bool,
   .doc = "whether the models' kernel tuners MEASURE (int8 split-K, GEMM "
          "routes and tiles, a VAE's conv route and mid-attention, a "
          "backbone's attention sets): false takes the choice believed "
          "fastest on this GPU, timing nothing and reading no kept answer, "
          "so a run repeats (accel-keys.h kAutotune). Default true",
   .def_bool = true},
  {.key = "hf_dir", .type = ConfigType::String, .required = false,
   .doc = "model dir (text_encoder/, transformer/, tokenizer/); the "
          "transformer's _class_name selects the family + encoder. OPTIONAL: a "
          "model-select source on the model iport overrides it",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "krea2,flux2,flux3,qwen-image,qwen-image-edit,"
       "qwen-image-21,boogu-image,boogu-image-edit,fibo2,ideogram46,"
       "wan-t2v,wan-i2v,minimax-h3-fl2va,vosr",
   .model_channel = "diffusion-model"},
  {.key = "encoder_dir", .type = ConfigType::String, .required = false,
   .doc = "the text encoder's WEIGHTS, when they are not hf_dir's own: a "
          "directory, a registry key, or a single file -- a Draw Things "
          ".ckpt (Qwen-Image-2.1's Qwen3-VL-8B, MiniMax-H3's Qwen3-VL-32B), "
          "read under the release's names. The config and tokenizer still "
          "come from hf_dir. For VOSR it is the DINOv2 checkpoint, a "
          "SEPARATE download from the restorer's own weights "
          "(facebook/dinov2-large, or the same tensors converted out of the "
          "reference's torch-hub pickle); unset, `<hf_dir>/dinov2` is tried "
          "and then the registry key",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "dinov2",
   .is_path = true, .path_filter = "*.safetensors,*.ckpt"},
  {.key = "reference_mode", .type = ConfigType::String, .required = false,
   .doc = "how a reference image on the ref_image iports pairs with the "
          "prompts. \"auto\" (the default) is the rule every input of this "
          "stage follows: a picture whose source sends ONE beat and ends is "
          "used for every prompt (one source image, many instructions), "
          "and one that keeps sending is consumed a picture per "
          "conditioning (a folder, each edited by the same instruction). "
          "\"latch\" holds the FIRST picture for the whole run even from "
          "a source that stays open -- a live input that will never end "
          "its stream. \"per_beat\" wants a new picture for EVERY "
          "conditioning and ends the run when they stop, even after one",
   .def_str = "auto", .extra = kReferenceModeChoices},
  {.key = "grounded_negative", .type = ConfigType::Bool, .required = false,
   .doc = "image-aware families only: always emit a negative conditioning on "
          "oport1 -- a GROUNDED encode of the (possibly empty) negative prompt "
          "-- so the DiT can run classifier-free guidance (CFG>1). Matches the "
          "Krea-2 edit deletion recipe (empty grounded negative). Default false "
          "(emit a negative only when a non-empty negative prompt is wired)"},
  {.key = "unload_when_idle", .type = ConfigType::String, .required = false,
   .doc = "drop the text encoder (and vision tower) after each conditioning is "
          "emitted and reload it on the next prompt. The encoder is idle for the "
          "whole denoise, so on a memory-bounded box this is what lets a large "
          "DiT and a large encoder share one machine (a 4-bit Boogu-Image is a "
          "~5.6 GB DiT beside a ~4.7 GB Qwen3-VL mllm). \"auto\" (default) "
          "decides from physical RAM, whether a peer decided to stream, and "
          "the pipeline's weight bytes. Force it with \"destroy\" (free the "
          "bytes; costs a reload per prompt), \"park\" (hand them to the "
          "kernel as purgeable -- reclaimed only if the box needs the RAM, "
          "reused without a reload if not) or \"keep\" (hold them pinned). "
          "Legacy: \"always\" = destroy, \"never\" = keep",
   .def_str = "auto", .extra = kUnloadChoices},
  {.key = "keep_loaded", .type = ConfigType::Real, .required = false,
   .doc = "seconds to keep the text encoder BUILT once this stage lets it "
          "go (after a conditioning, or with its graph), where the box "
          "does not want it destroyed: the next conditioning asking for "
          "the same encoder -- this graph's or the next one's -- is handed "
          "it, no read. A language model reads its weights into its own "
          "buffers, so a park keeps nothing of them; this keeps the model. "
          "Released sooner when a launch that does not use it needs the "
          "room. 0 (the default): as before. The Qwen-family encoders so "
          "far",
   .def_real = 0.0},
};
const PortSpec kIports[] = {
  {.name = "prompt", .doc = "prompt text (FlexData string or {text: ...})",
   .type = &typeid(FlexDataPayload), .tags = "text", .clock_group = 0},
  {.name = "negative", .doc = "OPTIONAL negative prompt (FlexData) for the DiT's "
                              "classifier-free guidance; its conditioning is "
                              "emitted on oport1",
   .type = &typeid(FlexDataPayload), .tags = "text", .clock_group = 0},
  {.name = "model", .doc = "OPTIONAL shared model reference from a model-select "
                           "source; overrides the hf_dir config",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
  {.name = "ref_image", .doc = "OPTIONAL raw reference image, load-image "
                               "format: planar RGB [3,H,W], or RGBA "
                               "[4,H,W] which is composited over white for "
                               "the vision tower (the VAE encoder alongside "
                               "keeps the alpha). U8, or F16 / F32 in 0..1, "
                               "rounded to 8 bits for the tower (the VAE "
                               "keeps them deep). Image-aware families "
                               "(Qwen-Image-Edit) run it through the "
                               "Qwen2.5-VL vision tower; others ignore it. "
                               "On MiniMax-H3 it is the FIRST KEYFRAME, "
                               "shown to Qwen3-VL as \"<Picture 1>: \" "
                               "ahead of the prompt.",
   .type = &typeid(TensorBeatPayload), .clock_group = 0},
  {.name = "ref_image2", .doc = "OPTIONAL SECOND reference image (same format). "
                                "On a multi-reference family "
                                "(Qwen-Image-Edit-2511), or one whose template "
                                "has a per-reference body, the VLM must see "
                                "BOTH pictures (the DiT's ref_latent1 only "
                                "carries the second one's spatial detail). Each "
                                "reference gets its own vision block, mROPE band "
                                "and deepstack run. Krea-2 is single-reference "
                                "by design and ignores it. On MiniMax-H3 it "
                                "is the LAST keyframe.",
   .type = &typeid(TensorBeatPayload), .clock_group = 0},
  {.name = "model_config",
   .doc = "OPTIONAL model-specific parameters from the resident family's own "
          "config source (krea2-model-config, boogu-image-model-config, "
          "qwen-image-edit-model-config, or an out-of-tree family's own). "
          "Today "
          "that means how a REFERENCE IMAGE is prepared for the grounded "
          "encode: each family's reference pipeline bounds it differently "
          "and the numbers are not interchangeable. Unwired, the family's "
          "own numbers apply",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
  {.name = "ref_images",
   .doc = "OPTIONAL reference images as ONE LIST (load-image's `images`, "
          "or tensor-list's `list` of resampled pictures): "
          "as many as the graph has, each in ref_image's format and at its "
          "own size. They follow whatever is on ref_image / ref_image2, in "
          "list order, and an image-aware family sees them all -- one that "
          "takes fewer uses the first and says so. Pair it with vae-encode's "
          "`images` from the same list so the latents line up",
   .type = &typeid(TensorListPayload),
   .tags = "rgb-frames-list", .clock_group = 0},
};
[[maybe_unused]] constexpr unsigned kModelCfgPort = 5;
// The reference LIST, after every older port so a graph written before it
// keeps its port numbers.
[[maybe_unused]] constexpr unsigned kRefListPort = 6;
const PortSpec kOports[] = {
  {.name = "conditioning",
   .doc = "conditioning tensor for the generate-image DiT (family-shaped + typed: "
          "krea2 f16 [n,12,2560]; flux2 f16 [n,3*enc_hidden]; qwen-image-edit "
          "bf16 [n_real,3584] image-aware; a family conditioned through "
          "its conditioning profile, as that profile shapes it)",
   .type = &typeid(TensorBeatPayload), .tags = "conditioning", .clock_group = 0},
  {.name = "neg_conditioning",
   .doc = "conditioning for the negative prompt (same shape/type); emitted only "
          "when a negative prompt is wired",
   .type = &typeid(TensorBeatPayload), .tags = "conditioning", .clock_group = 0},
};
// With MiniMax-H3's part keys (stages/minimax-h3-parts.h).
constexpr auto kAllAttrs = minimax_h3_parts::with_part_keys(kAttrs);

const StageSpec kSpec = {
  .type_name = "diffusion-conditioner",
  .doc       = "Prompt (+ optional reference image) -> conditioning embeddings "
               "for a diffusion DiT. Owns the tokenizer + text encoder + (for "
               "image-aware models) the Qwen2.5-VL vision tower. The encoder "
               "half of the generate-image split; pair it with a generate-image "
               "stage on the same hf_dir. A family whose checkpoint carries "
               "a content-policy classifier on its text encoder has every "
               "prompt (and, for an edit, the source image) screened by it "
               "first -- mandatory, no config key; a refused prompt yields a "
               "blank image instead of a generation. Inputs pair the way "
               "generate-image's do: one "
               "beat and the end of its stream serves every conditioning, a "
               "stream that keeps sending is consumed a beat per "
               "conditioning -- so one prompt over a folder of pictures "
               "conditions each picture.",
  .display_name = "Diffusion Conditioner",
  .category  = StageCategory::Generative,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAllAttrs,
};

#ifdef VPIPE_BUILD_APPLE_SILICON

using metal_compute::SharedBuffer;

inline std::uint16_t f32_to_bf16_(float f)
{
  std::uint32_t u; std::memcpy(&u, &f, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32_(std::uint16_t b)
{
  std::uint32_t u = (std::uint32_t)b << 16;
  float f; std::memcpy(&f, &u, 4); return f;
}

// The token-embedding table in the encoder's compute element (bf16 or
// f16). Its rows are copied STRAIGHT into the encoder's input, so the
// table must already be that element: a release stores it so, but a
// Draw Things .ckpt stores f16, and f16 rows read as bf16 are noise --
// every prompt token garbage, the picture a uniform texture. Converted
// once, into a derived entry.
SharedBuffer
embed_table_(genai::WeightSet& ws, const std::string& nm,
             metal_compute::MetalCompute* mc, bool bf16)
{
  const auto* ti = ws.src().info(nm);
  if (ti == nullptr) { return {}; }
  const std::string want = bf16 ? "BF16" : "F16";
  if (ti->dtype == want) {
    return ws.tensor(nm, mc, genai::WeightSet::Residency::Copied);
  }
  return ws.derived("cond-embed/" + want + "/" + nm, [&]() -> SharedBuffer {
    SharedBuffer raw = ws.read(nm, mc, genai::WeightSet::Residency::Copied);
    std::size_t n = 1;
    for (auto d : ti->shape) { n *= (std::size_t)d; }
    const std::size_t es = ti->dtype == "F32" ? 4 : 2;
    if (raw.empty() || raw.byte_size() < n * es ||
        (ti->dtype != "F32" && ti->dtype != "F16" && ti->dtype != "BF16")) {
      return {};
    }
    SharedBuffer out = mc->make_shared_buffer(n * 2);
    if (out.empty()) { return {}; }
    const auto* src = static_cast<const std::uint8_t*>(raw.contents());
    auto* d = static_cast<std::uint16_t*>(out.contents());
    for (std::size_t i = 0; i < n; ++i) {
      float f;
      if (ti->dtype == "F32") {
        std::memcpy(&f, src + i * 4, 4);
      } else if (ti->dtype == "F16") {
        _Float16 h;
        std::memcpy(&h, src + i * 2, 2);
        f = (float)h;
      } else {
        std::uint16_t b;
        std::memcpy(&b, src + i * 2, 2);
        f = bf16_to_f32_(b);
      }
      if (bf16) {
        d[i] = f32_to_bf16_(f);
      } else {
        const _Float16 h = (_Float16)f;
        std::memcpy(&d[i], &h, 2);
      }
    }
    return out;
  });
}

// Downscale planar U8 RGB [3,H,W] so the longest side <= `cap`, preserving the
// aspect ratio with an area-average box filter (matching the ComfyUI grounded-
// encode node's "area" grounding resize). Writes into `out` + sets *oh/*ow when
// it resizes; leaves `out` empty (no-op, caller keeps the original) when the
// image already fits. The Qwen3-VL tower smart-resizes internally, but its cap
// (~1M px area) is looser than the node's 768 grounding_px default, so bound the
// longest side here to stay in the LoRA's 384-768px training distribution.
// PIL-faithful separable LANCZOS-3 resample of a planar U8 RGB image. The
// reference pipelines that preprocess a VLM conditioning image with
// `resample="lanczos"` (Boogu-Image's BooguImageProcessor) are matched only by
// this filter -- a box/area average differs enough that, once the 36-layer LM
// amplifies it, the image-row conditioning lands ~3x further from the reference
// (measured: rel-L2 0.56 box vs 0.18 lanczos on the same 1024->384 downscale).
//
// Mirrors Pillow's ImagingResample: filterscale = max(1, in/out), support = 3 *
// filterscale, weights lanczos((k + 0.5 - center) / filterscale) normalised to
// sum 1, and -- as Pillow does -- the horizontal pass is CLAMPED BACK TO U8
// before the vertical pass, which is observable in the result.
//
// `bicubic` swaps the filter for Pillow's BICUBIC (a = -0.5, support 2),
// what Image.thumbnail resamples with by default.
void resize_lanczos_(const std::uint8_t* rgb, int H, int W, int nh, int nw,
                     std::vector<std::uint8_t>& out, bool bicubic = false)
{
  auto lanczos = [bicubic](double x) {
    if (x < 0.0) { x = -x; }
    if (bicubic) {
      const double a = -0.5;
      if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
      if (x < 2.0) { return (((x - 5.0) * x + 8.0) * x - 4.0) * a; }
      return 0.0;
    }
    if (x < 1e-9) { return 1.0; }
    if (x >= 3.0) { return 0.0; }
    const double px = M_PI * x;
    return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
  };
  const double kSupport = bicubic ? 2.0 : 3.0;
  // Per-output-pixel weight tables for one axis.
  struct Axis {
    std::vector<int> lo, hi;
    std::vector<std::vector<double>> w;
  };
  auto build = [&](int in, int outn) {
    Axis ax;
    const double scale = (double)in / (double)outn;
    const double fs = scale < 1.0 ? 1.0 : scale;
    const double support = kSupport * fs;
    ax.lo.resize((std::size_t)outn);
    ax.hi.resize((std::size_t)outn);
    ax.w.resize((std::size_t)outn);
    for (int i = 0; i < outn; ++i) {
      const double center = ((double)i + 0.5) * scale;
      int lo = (int)std::floor(center - support);
      int hi = (int)std::ceil(center + support);
      if (lo < 0) { lo = 0; }
      if (hi > in) { hi = in; }
      if (hi <= lo) { lo = in > 0 ? std::min(in - 1, std::max(0, lo)) : 0;
                      hi = lo + 1; }
      std::vector<double> w((std::size_t)(hi - lo));
      double sum = 0.0;
      for (int k = lo; k < hi; ++k) {
        const double t = ((double)k + 0.5 - center) / fs;
        const double v = lanczos(t);
        w[(std::size_t)(k - lo)] = v;
        sum += v;
      }
      if (sum != 0.0) { for (double& v : w) { v /= sum; } }
      ax.lo[(std::size_t)i] = lo;
      ax.hi[(std::size_t)i] = hi;
      ax.w[(std::size_t)i] = std::move(w);
    }
    return ax;
  };
  const Axis axw = build(W, nw);
  const Axis axh = build(H, nh);
  auto clamp8 = [](double v) {
    const double r = std::round(v);
    return (std::uint8_t)(r < 0.0 ? 0.0 : (r > 255.0 ? 255.0 : r));
  };
  out.assign((std::size_t)3 * nh * nw, 0);
  std::vector<std::uint8_t> mid((std::size_t)H * nw);   // one plane, H x nw
  for (int c = 0; c < 3; ++c) {
    const std::uint8_t* src = rgb + (std::size_t)c * H * W;
    for (int y = 0; y < H; ++y) {                       // horizontal pass
      for (int x = 0; x < nw; ++x) {
        const auto& w = axw.w[(std::size_t)x];
        double acc = 0.0;
        for (int k = axw.lo[(std::size_t)x]; k < axw.hi[(std::size_t)x]; ++k) {
          acc += w[(std::size_t)(k - axw.lo[(std::size_t)x])] *
                 (double)src[(std::size_t)y * W + k];
        }
        mid[(std::size_t)y * nw + x] = clamp8(acc);      // U8 between passes
      }
    }
    std::uint8_t* dst = out.data() + (std::size_t)c * nh * nw;
    for (int y = 0; y < nh; ++y) {                       // vertical pass
      const auto& w = axh.w[(std::size_t)y];
      for (int x = 0; x < nw; ++x) {
        double acc = 0.0;
        for (int k = axh.lo[(std::size_t)y]; k < axh.hi[(std::size_t)y]; ++k) {
          acc += w[(std::size_t)(k - axh.lo[(std::size_t)y])] *
                 (double)mid[(std::size_t)k * nw + x];
        }
        dst[(std::size_t)y * nw + x] = clamp8(acc);
      }
    }
  }
}

// `max_pixels` (0 = unbounded) additionally bounds the AREA, and `align`
// (0 = none) floors both dims to a multiple of it -- Boogu's
// BooguImageProcessor.get_new_height_width takes the min of the pixel and
// side-length ratios, clamps to <= 1 (never upscales) and floor-aligns to
// vae_scale_factor 16. `lanczos` picks the filter (see resize_lanczos_);
// false keeps the historical box average.
void cap_longest_side_(const std::uint8_t* rgb, int H, int W, int cap,
                       std::vector<std::uint8_t>& out, int* oh, int* ow,
                       std::size_t max_pixels = 0, int align = 0,
                       bool lanczos = false)
{
  *oh = H; *ow = W;
  if (H <= 0 || W <= 0) { return; }
  const int longest = std::max(H, W);
  double s = 1.0;
  if (cap > 0 && longest > 0) { s = std::min(s, (double)cap / (double)longest); }
  if (max_pixels > 0) {
    const double cur = (double)H * (double)W;
    if (cur > 0.0) {
      s = std::min(s, std::sqrt((double)max_pixels / cur));
    }
  }
  if (s >= 1.0) { return; }                    // never upscale
  int nh, nw;
  if (align > 0) {
    nh = std::max(align, (int)(H * s) / align * align);
    nw = std::max(align, (int)(W * s) / align * align);
  } else {
    nh = std::max(1, (int)std::lround(H * s));
    nw = std::max(1, (int)std::lround(W * s));
  }
  if (nh == H && nw == W) { return; }
  if (lanczos) {
    resize_lanczos_(rgb, H, W, nh, nw, out);
    *oh = nh; *ow = nw;
    return;
  }
  out.assign((std::size_t)3 * nh * nw, 0);
  for (int c = 0; c < 3; ++c) {
    const std::uint8_t* src = rgb + (std::size_t)c * H * W;
    std::uint8_t* dst = out.data() + (std::size_t)c * nh * nw;
    for (int y = 0; y < nh; ++y) {
      const int y0 = (int)((double)y * H / nh);
      const int y1 = std::max(y0 + 1, (int)((double)(y + 1) * H / nh));
      for (int x = 0; x < nw; ++x) {
        const int x0 = (int)((double)x * W / nw);
        const int x1 = std::max(x0 + 1, (int)((double)(x + 1) * W / nw));
        std::uint32_t acc = 0, cnt = 0;
        for (int yy = y0; yy < y1 && yy < H; ++yy) {
          for (int xx = x0; xx < x1 && xx < W; ++xx) {
            acc += src[(std::size_t)yy * W + xx]; ++cnt;
          }
        }
        dst[(std::size_t)y * nw + x] = (std::uint8_t)(cnt ? acc / cnt : 0u);
      }
    }
  }
  *oh = nh; *ow = nw;
}

// Pillow's Image.thumbnail((cap, cap)): never upscales; the size keeps
// the aspect, the free side rounded to whichever integer keeps it best
// (round_aspect); BICUBIC, with no reducing pass below a 4x reduction.
void pil_thumbnail_(const std::uint8_t* rgb, int H, int W, int cap,
                    std::vector<std::uint8_t>& out, int* oh, int* ow)
{
  *oh = H; *ow = W;
  if (H <= 0 || W <= 0 || cap <= 0 || (W <= cap && H <= cap)) { return; }
  const double aspect = (double)W / (double)H;
  int x = cap, y = cap;
  auto round_aspect = [](double v, auto key) {
    const int lo = (int)std::floor(v), hi = (int)std::ceil(v);
    const int pick = key(lo) <= key(hi) ? lo : hi;
    return std::max(pick, 1);
  };
  if ((double)x / (double)y >= aspect) {
    x = round_aspect((double)y * aspect, [&](int n) {
      return std::fabs(aspect - (double)n / (double)y);
    });
  } else {
    y = round_aspect((double)x / aspect, [&](int n) {
      return n == 0 ? 0.0 : std::fabs(aspect - (double)x / (double)n);
    });
  }
  if (x == W && y == H) { return; }
  resize_lanczos_(rgb, H, W, y, x, out, /*bicubic=*/true);
  *oh = y; *ow = x;
}

// ---- Prompt templates (shared with the generate-image stage) ----
constexpr const char* kPrefix =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, "
    "size, texture, quantity, text, spatial relationships of the objects and "
    "background:<|im_end|>\n<|im_start|>user\n";
constexpr const char* kSuffix = "<|im_end|>\n<|im_start|>assistant\n";
// The drop counts are the TOKEN length of each prefix, so they are a
// property of the tokenizer as much as of the string. MEASURED against
// Qwen-Image-2512's own Qwen2Tokenizer, encoded the way encode_with_
// specials_ encodes: kPrefix is exactly 34 ids and kQiePrefix exactly
// 64. A prefix edited without re-counting silently shifts every
// conditioning row by the difference.
constexpr int kDropPrefix = 34;
const int kSelectLayers[12] = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};
const int kFluxTaps[3] = {9, 18, 27};
// FLUX.3 Image Klein: EIGHT Qwen3-VL taps, hidden_states[4, 8, .., 32] in
// HF's counting (the output of layer k-1), concatenated per token into
// [rows, 8 x 2560] = the DiT's joint_attention_dim. The last four layers
// of the 36 are never read.
const int kFlux3Taps[8] = {4, 8, 12, 16, 20, 24, 28, 32};
// The prompt is right-padded to a multiple of 80 with <|endoftext|>, and
// the DiT attends to EVERY row it is given, pads included.
constexpr int kFlux3PadMultiple = 80;
// Fibo 2.0's prompt cap (the pipeline's tokenizer_max_length; truncation
// keeps the first tokens).
constexpr int kFibo2MaxTokens = 4096;

constexpr const char* kQiePrefix =
    "<|im_start|>system\nDescribe the key features of the input image (color, "
    "shape, size, texture, objects, background), then explain how the user's "
    "text instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency with the "
    "original input where appropriate.<|im_end|>\n<|im_start|>user\n";
constexpr const char* kQieSuffix = "<|im_end|>\n<|im_start|>assistant\n";
constexpr int kQieDropPrefix = 64;

// A family conditioned through its profile that names no templates gets
// these two -- the shared Qwen-Image conventions: kPrefix + "{}" + kSuffix
// (drop 34 == kDropPrefix) and kQiePrefix + "{}" + kQieSuffix (drop 64 ==
// kQieDropPrefix). Only the multi-reference body is the family's own: a
// labelled `<label> {j}: <|vision_start|><|image_pad|><|vision_end|>` per
// reference (no separator), then the instruction, the label coming from the
// profile's `ref_label`. Qwen-Image-Edit says "Picture {j}: ", and Boogu uses
// bare unlabelled blocks; ref_blocks_() below renders all three.
// Boogu-Image's two system prompts, verbatim from BooguImagePipeline
// (SYSTEM_PROMPT_4_T2I_UNIFIED / SYSTEM_PROMPT_4_TI2I_UNIFIED -- the latter is
// byte-identical to the Qwen-Image-Edit one above). The pipeline picks between
// them by whether an input image is present. It renders through the stock
// Qwen3-VL chat template WITHOUT a generation prompt (no trailing assistant
// turn), and -- unlike every other family here -- DROPS NOTHING: the whole
// templated sequence, system prompt included, is the conditioning the DiT's
// context_refiner sees.
constexpr const char* kBooguT2I =
    "<|im_start|>system\nYou are a helpful assistant that generates "
    "high-quality images based on user instructions. The instructions are as "
    "follows.<|im_end|>\n<|im_start|>user\n";
constexpr const char* kBooguTi2i =
    "<|im_start|>system\nDescribe the key features of the input image (color, "
    "shape, size, texture, objects, background), then explain how the user's "
    "text instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency with the "
    "original input where appropriate.<|im_end|>\n<|im_start|>user\n";
constexpr const char* kBooguSuffix = "<|im_end|>\n";

// ---- Qwen-Image-2.1 ----------------------------------------------------
//
// ONE system prompt for both tasks -- unlike every other family here,
// where the t2i and edit prompts differ. It is also unlike anything else
// in this tree, so it is spelled out rather than adapted: "Describe the
// image by detailing..." (Krea-2, Qwen-Image-2512) and
// "Describe the key features of the input image" (Qwen-Image-Edit,
// Boogu) are BOTH wrong here, and a wrong system prompt loads, runs and
// conditions the DiT on the wrong thing.
//
// It also keeps the trailing generation prompt (`<|im_start|>assistant`),
// which Boogu drops, and DROPS the leading system turn from the hidden
// states, which Boogu keeps. Neither is guessable from the other.


// ---- multi-reference helpers -------------------------------------------
// One vision block per reference, with the family's own label convention:
// Qwen-Image-Edit says "Picture N: ", a profile family its own `ref_label`,
// Boogu uses bare back-to-back blocks (verified against the reference's
// rendered template).
// `label` nullptr/empty => unlabelled.
std::string
ref_blocks_(int n_ref, const char* label)
{
  static const char* kBlock = "<|vision_start|><|image_pad|><|vision_end|>";
  std::string out;
  for (int i = 0; i < n_ref; ++i) {
    if (label != nullptr && *label != '\0') {
      out += fmt("{} {}: ", label, i + 1)();
    }
    out += kBlock;
  }
  return out;
}

// Expand each <|image_pad|> placeholder -- one per reference, in prompt order --
// to THAT reference's own vision-token count, and report the resulting image
// token RUNS as {row0, rows}. With several references the runs are DISJOINT
// (the labels sit between the blocks), which is why the callers cannot assume
// one contiguous image span.
std::vector<std::pair<int, int>>
expand_pads_(std::vector<std::int32_t>& ids, std::int32_t pad_id,
             const int* tok, int n_ref)
{
  std::vector<std::pair<int, int>> runs;
  std::vector<std::int32_t> out;
  out.reserve(ids.size() + 64);
  int k = 0;
  for (const std::int32_t id : ids) {
    if (id == pad_id && k < n_ref) {
      const int row0 = (int)out.size();
      const int cnt = tok[k] > 0 ? tok[k] : 0;
      for (int j = 0; j < cnt; ++j) { out.push_back(pad_id); }
      runs.push_back({row0, cnt});
      ++k;
    } else {
      out.push_back(id);
    }
  }
  ids.swap(out);
  return runs;
}

// 3-axis mROPE position_ids [3*n] for a text+vision sequence: text advances
// sequentially, each image run gets its OWN 2-D band (t=base, h=base+row,
// w=base+col) and the following text resumes at base + max(mh, mw). Exactly the
// stock Qwen3-VL / Qwen2.5-VL rule, applied per reference.
std::vector<std::int32_t>
mrope_positions_(int n, const std::vector<std::pair<int, int>>& runs,
                 const int* mh, const int* mw)
{
  std::vector<std::int32_t> pos((std::size_t)3 * n, 0);
  int cur = 0;
  std::size_t nr = 0;
  for (int i = 0; i < n;) {
    if (nr < runs.size() && i == runs[nr].first && runs[nr].second > 0) {
      const int base = cur;
      const int w = mw[nr] > 0 ? mw[nr] : 1;
      for (int j = 0; j < runs[nr].second && i < n; ++j, ++i) {
        pos[(std::size_t)i] = base;
        pos[(std::size_t)n + i] = base + j / w;
        pos[(std::size_t)2 * n + i] = base + j % w;
      }
      cur = base + std::max(mh[nr] > 0 ? mh[nr] : 1, w);
      ++nr;
    } else {
      pos[(std::size_t)i] = cur;
      pos[(std::size_t)n + i] = cur;
      pos[(std::size_t)2 * n + i] = cur;
      ++cur; ++i;
    }
  }
  return pos;
}

// Special-token-aware encode: split at the markers, BPE each text run, splice
// the markers' ids (matches the HF fast tokenizer). Includes the Qwen2.5-VL
// vision markers so the QIE image-aware template isolates them.
std::vector<std::int32_t>
encode_with_specials_(const genai::Tokenizer& tok, const std::string& text)
{
  static const char* kMarkers[] = {"<|im_start|>", "<|im_end|>",
                                   "<|vision_start|>", "<|vision_end|>",
                                   "<|image_pad|>", "<think>", "</think>"};
  static const int kN = (int)(sizeof(kMarkers) / sizeof(kMarkers[0]));
  std::vector<std::int32_t> out;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t best = std::string::npos;
    int which = -1;
    for (int mi = 0; mi < kN; ++mi) {
      const std::size_t f = text.find(kMarkers[mi], pos);
      if (f != std::string::npos && (best == std::string::npos || f < best)) {
        best = f; which = mi;
      }
    }
    if (which < 0) {
      const auto seg = tok.encode(text.substr(pos));
      out.insert(out.end(), seg.begin(), seg.end());
      break;
    }
    if (best > pos) {
      const auto seg = tok.encode(text.substr(pos, best - pos));
      out.insert(out.end(), seg.begin(), seg.end());
    }
    const std::int32_t sid = tok.special_token_id(kMarkers[which]);
    if (sid >= 0) { out.push_back(sid); }
    pos = best + std::strlen(kMarkers[which]);
  }
  return out;
}

// ---- Encoder configs (per family) ----
genai::MetalQwenModel::Config encoder_config_krea2_()
{
  genai::MetalQwenModel::Config c;
  c.n_layers = 36; c.hidden = 2560; c.n_heads = 32; c.n_kv_heads = 8;
  c.head_dim = 128; c.ffn_inner = 9728; c.vocab = 151936; c.rope_theta = 5.0e6f;
  c.rms_eps = 1e-6f; c.rotary_dim = 128; c.full_attn_interval = 1;
  c.tie_embeddings = true; c.use_bf16 = true; c.dense = true;
  c.zero_centered_norm = false; c.attn_output_gate = false;
  c.backbone_only = true; c.weight_prefix = "language_model."; c.model_seg = "";
  c.max_seq = 1024; c.page_tokens = 256;
  return c;
}
genai::MetalQwenModel::Config encoder_config_flux2_(const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c = encoder_config_krea2_();
  c.rope_theta = 1.0e6f; c.weight_prefix = "model.";
  namespace fs = std::filesystem;
  std::ifstream in(fs::path(enc_dir) / "config.json");
  if (in) {
    FlexData fd = FlexData::from_json(in);
    if (fd.is_object()) {
      auto o = fd.as_object();
      auto geti = [&](const char* k, int cur) {
        return o.contains(k) ? (int)o.at(k).as_int(cur) : cur; };
      auto getf = [&](const char* k, float cur) {
        return o.contains(k) ? (float)o.at(k).as_real(cur) : cur; };
      c.n_layers = geti("num_hidden_layers", c.n_layers);
      c.hidden = geti("hidden_size", c.hidden);
      c.n_heads = geti("num_attention_heads", c.n_heads);
      c.n_kv_heads = geti("num_key_value_heads", c.n_kv_heads);
      c.head_dim = geti("head_dim",
                        c.n_heads > 0 ? c.hidden / c.n_heads : c.head_dim);
      c.rotary_dim = c.head_dim;
      c.ffn_inner = geti("intermediate_size", c.ffn_inner);
      c.vocab = geti("vocab_size", c.vocab);
      c.rope_theta = getf("rope_theta", c.rope_theta);
      c.rms_eps = getf("rms_norm_eps", c.rms_eps);
      if (o.contains("tie_word_embeddings")) {
        c.tie_embeddings = o.at("tie_word_embeddings").as_bool(c.tie_embeddings);
      }
    }
  }
  return c;
}
// A REGISTERED family's encoder, from its conditioning profile.
//
// The base is the Qwen3-VL every image family here drives; the profile
// supplies only what differs about this checkpoint. Three keys matter
// enough to name:
//
//   weight_prefix   the checkpoint's wrapper, e.g.
//                   "model.language_model." for a
//                   Qwen3VLForConditionalGeneration against a bare
//                   "language_model.". Reading a wrapped checkpoint
//                   without it finds no tensors at all, which is at
//                   least loud.
//   backbone_only   false when something GENERATES on these weights --
//                   a content screen, a captioner -- which needs the
//                   token-embedding muxer and the head. The conditioning
//                   path then takes its embeddings from the same muxer,
//                   binding one embed table rather than keeping a second
//                   copy beside the model's (~780 MB at vocab 151936 x
//                   2560 bf16).
//   max_seq         a page-pool CAP, not a resident allocation. A family
//                   whose screen runs a policy of a few thousand tokens
//                   needs more than its ~100-token prompts imply.
genai::MetalQwenModel::Config
encoder_config_profile_(const FlexData* profile)
{
  namespace c_ = genai::cond;
  genai::MetalQwenModel::Config c = encoder_config_krea2_();
  c.weight_prefix = c_::text(profile, c_::kWeightPrefix,
                             c.weight_prefix.c_str());
  c.backbone_only = c_::flag(profile, c_::kBackboneOnly, c.backbone_only);
  c.max_seq = (int)c_::integer(profile, c_::kMaxSeq, c.max_seq);
  return c;
}
// Boogu-Image's mllm is a stock Qwen3VLForConditionalGeneration -- the 10B
// ships an 8B Qwen3-VL (36L, hidden 4096, 32q/8kv, rope theta 5e6, UNTIED
// embeddings) wrapped as `model.language_model.` / `model.visual.` (the
// Qwen3VLForConditionalGeneration wrapper). Sized from mllm/config.json's
// text_config so one path serves any Boogu size.
genai::MetalQwenModel::Config encoder_config_boogu_(const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c = encoder_config_krea2_();
  c.n_layers = 36; c.hidden = 4096; c.n_heads = 32; c.n_kv_heads = 8;
  c.head_dim = 128; c.rotary_dim = 128; c.ffn_inner = 12288;
  c.rope_theta = 5.0e6f; c.tie_embeddings = false;
  c.weight_prefix = "model.language_model.";
  namespace fs = std::filesystem;
  std::ifstream in(fs::path(enc_dir) / "config.json");
  if (in) {
    FlexData fd = FlexData::from_json(in);
    if (fd.is_object()) {
      auto root = fd.as_object();
      if (root.contains("text_config")) {
        FlexData tc = root.at("text_config");
        if (tc.is_object()) {
          auto o = tc.as_object();
          auto geti = [&](const char* k, int cur) {
            return o.contains(k) ? (int)o.at(k).as_int(cur) : cur; };
          auto getf = [&](const char* k, float cur) {
            return o.contains(k) ? (float)o.at(k).as_real(cur) : cur; };
          c.n_layers = geti("num_hidden_layers", c.n_layers);
          c.hidden = geti("hidden_size", c.hidden);
          c.n_heads = geti("num_attention_heads", c.n_heads);
          c.n_kv_heads = geti("num_key_value_heads", c.n_kv_heads);
          c.head_dim = geti("head_dim",
                            c.n_heads > 0 ? c.hidden / c.n_heads : c.head_dim);
          c.rotary_dim = c.head_dim;
          c.ffn_inner = geti("intermediate_size", c.ffn_inner);
          c.vocab = geti("vocab_size", c.vocab);
          c.rope_theta = getf("rope_theta", c.rope_theta);
          // transformers 5 nests the base under rope_parameters (as
          // Ideogram 4.6's encoder config does).
          if (!o.contains("rope_theta") && o.contains("rope_parameters")) {
            const FlexData rp = o.at("rope_parameters");
            if (rp.is_object() &&
                rp.as_object().contains("rope_theta")) {
              c.rope_theta = (float)rp.as_object().at("rope_theta").as_real(
                  c.rope_theta);
            }
          }
          c.rms_eps = getf("rms_norm_eps", c.rms_eps);
        }
      }
      if (root.contains("tie_word_embeddings")) {
        c.tie_embeddings =
            root.at("tie_word_embeddings").as_bool(c.tie_embeddings);
      }
    }
  }
  return c;
}
// FLUX.3 Image Klein's text encoder is a stock Qwen3-VL-4B-Instruct
// (`Qwen3VLForConditionalGeneration`: 36 layers, hidden 2560, 32q/8kv,
// rope theta 5e6, TIED embeddings) under the same `model.language_model.`
// wrapper Boogu's is -- so Boogu's reader, pointed at text_encoder/. Two
// things differ, both from how FLUX.3 READS it:
//   * only the first 32 layers are ever run (the deepest tap is
//     hidden_states[32]), so the last four are not loaded at all;
//   * its prompts run to thousands of tokens (the reference truncates at
//     its config's max_tokens), so the page pool is allowed to grow.
genai::MetalQwenModel::Config
encoder_config_flux3_(const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c = encoder_config_boogu_(enc_dir);
  int deepest = 0;
  for (int k : kFlux3Taps) { deepest = std::max(deepest, k); }
  c.n_layers = std::min(c.n_layers, deepest);
  c.max_seq = 8192;
  return c;
}

// Fibo 2.0's text encoder is the same stock Qwen3-VL-4B, read the same
// way -- Boogu's reader pointed at text_encoder/ -- and run only as deep
// as its deepest tap (hidden_states[35], the output of layer 34), so the
// last layer is not loaded.
genai::MetalQwenModel::Config
encoder_config_fibo2_(const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c = encoder_config_boogu_(enc_dir);
  int deepest = 0;
  for (const auto& b : genai::fibo2::kBundleLayers) {
    for (int k : b) { deepest = std::max(deepest, k); }
  }
  c.n_layers = std::min(c.n_layers, deepest);
  c.max_seq = 8192;
  return c;
}

// Ideogram 4.6's text encoder is a stock Qwen3-VL-8B (36 layers, hidden
// 4096), read as Qwen-Image-2.1's is, and run to its deepest tap -- the
// output of layer 35, its last, taken before the final norm. Prompts are
// at most 2048 tokens.
genai::MetalQwenModel::Config
encoder_config_ideogram46_(const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c = encoder_config_boogu_(enc_dir);
  int deepest = 0;
  for (int k : genai::ideogram46::kTapLayers) {
    deepest = std::max(deepest, k + 1);
  }
  c.n_layers = std::min(c.n_layers, deepest);
  c.max_seq = genai::ideogram46::kMaxTextTokens;
  // The release saves its encoder as a bare Qwen3VLModel, the stack
  // under `language_model.`; a Qwen3VLForConditionalGeneration (Qwen-
  // Image-2.1's, say) wraps it as `model.language_model.`. Read it off
  // the checkpoint: every read here -- the embedding table, the dense
  // probe, the run's booking -- takes this prefix.
  if (const auto w = genai::MetalLlamaWeights::open_model(enc_dir)) {
    for (const char* p : {"model.language_model.", "language_model."}) {
      if (w->has(std::string(p) + "layers.0.input_layernorm.weight")) {
        c.weight_prefix = p;
        break;
      }
    }
  }
  return c;
}

// The prompt-length cap FLUX.3's checkpoint states for its encoder
// (<root>/config.json text_encoder.max_tokens, 8192 in the published one),
// which diffusers' pipeline also uses. 8192 when the file says nothing.
int
flux3_max_tokens_(const std::string& root)
{
  namespace fs = std::filesystem;
  std::ifstream in(fs::path(root) / "config.json");
  if (!in) { return 8192; }
  try {
    FlexData fd = FlexData::from_json(in);
    if (!fd.is_object()) { return 8192; }
    auto o = fd.as_object();
    if (!o.contains("text_encoder")) { return 8192; }
    const FlexData te = o.at("text_encoder");
    if (!te.is_object()) { return 8192; }
    auto t = te.as_object();
    const int n = t.contains("max_tokens") ? (int)t.at("max_tokens").as_int(0)
                                           : 0;
    return n > 0 ? n : 8192;
  } catch (...) {
    return 8192;
  }
}

// Qwen-Image-2.1's text encoder is the SAME Qwen3-VL 8B Boogu-Image
// drives, under the same `model.language_model.` / `model.visual.`
// wrapper -- 36 layers, hidden 4096, 32q/8kv, head_dim 128, ffn 12288,
// rope theta 5e6, untied. So this is Boogu's reader pointed at
// text_encoder/ rather than mllm/; sized from the file either way, so
// one path serves whatever size Qwen publishes next.
genai::MetalQwenModel::Config
encoder_config_qwen_image21_(const std::string& enc_dir)
{
  return encoder_config_boogu_(enc_dir);
}

// Z-Image's text encoder is a stock DENSE Qwen3-4B -- `Qwen3Model`, 36
// layers, hidden 2560, 32 q-heads GQA kv=8, head_dim 128, ffn 9728,
// rope theta 1e6, TIED embeddings -- under a bare `model.` wrapper and
// with NO vision tower at all. That is the same reader FLUX.2-klein's
// encoder needs, pointed at this checkpoint: a flat config.json rather
// than a nested text_config, and sized from the file either way.
genai::MetalQwenModel::Config
encoder_config_z_image_(const std::string& enc_dir)
{
  return encoder_config_flux2_(enc_dir);
}

// MOSS-Image's text encoder is a stock Qwen3.5-9B -- `Qwen3_5Model`, the
// HYBRID: 24 gated-DeltaNet and 8 gated full-attention layers, hidden
// 4096, zero-centred RMSNorms, a quarter of each head rotated -- under a
// bare `language_model.` wrapper with its vision tower beside it. The
// first hybrid any image family here conditions on, so it is read
// through the LM's OWN config mapping (config_from), which is what knows
// the GDN geometry; this states only how it is READ: no head (it taps),
// bf16, and the reference's 4096-token cap. The norms stay zero-centred
// (raw HF, `1 + w`), folded at load.
genai::MetalQwenModel::Config
encoder_config_moss_image_(const SessionContextIntf* s,
                           const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c;
  genai::ModelLoader loader(s);
  const auto mcfg = loader.load_config(enc_dir);
  if (mcfg.has_value()) { c = genai::MetalQwenModel::config_from(*mcfg); }
  c.use_bf16 = true;
  c.backbone_only = true;
  c.weight_prefix = "language_model.";
  c.model_seg = "";
  c.zero_centered_norm = true;
  c.max_seq = genai::moss_image::kMaxTextTokens + 256;
  c.page_tokens = 256;
  return c;
}

// MAGI-2 (the base model): the chat turn around the prompt -- the rules,
// the labels, the template's markers -- at most this many tokens. MEASURED
// 63 with no references (a 12-token prompt makes a 75-token turn); the
// rest is room for reference labels.
constexpr int kMagi2BaseTurnTokens = 512;

// MAGI-2-preview: Qwen3.5-27B, the VL model's text stack (weights under
// `model.language_model.`, the vision tower beside it unread), read
// through the LM's own config mapping as MOSS-Image's hybrid is; tapped,
// not decoded; the release's 7000-token cap.
genai::MetalQwenModel::Config
encoder_config_magi2_(const SessionContextIntf* s, const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c;
  genai::ModelLoader loader(s);
  const auto mcfg = loader.load_config(enc_dir);
  if (mcfg.has_value()) { c = genai::MetalQwenModel::config_from(*mcfg); }
  c.use_bf16 = true;
  c.backbone_only = true;
  c.weight_prefix = "model.language_model.";
  c.model_seg = "";
  c.zero_centered_norm = true;
  c.max_seq = genai::magi2::kMaxTextTokens + 256;
  c.page_tokens = 256;
  return c;
}

// Whether MAGI-2's encoder dir is a model-quantize pack (its layer 0's
// MLP stored as u32 codes) -- which loads resident, as the slots serve no
// pack of a Qwen3.5 hybrid.
bool
magi2_encoder_packed_(const std::string& enc_dir)
{
  const auto w = genai::MetalLlamaWeights::open_model(enc_dir);
  if (!w.has_value()) { return false; }
  const auto* ti =
      w->info("model.language_model.layers.0.mlp.gate_proj.weight");
  return ti != nullptr && ti->dtype == "U32";
}

// What such a pack holds loaded resident: every tensor under the language
// model's prefix as stored -- the layers the backbone load keeps and the
// embedding table this stage reads beside them -- and none of the head or
// the vision tower, which a backbone load never reads. The directory's
// size counted both: 3303 MB over the 27103 MB a w8 pack holds.
std::size_t
magi2_encoder_resident_bytes_(const std::string& enc_dir,
                              const std::string& prefix)
{
  const auto w = genai::MetalLlamaWeights::open_model(enc_dir);
  if (!w.has_value()) { return 0; }
  std::size_t t = 0;
  for (const std::string& nm : w->tensor_names()) {
    if (nm.rfind(prefix, 0) != 0) { continue; }
    if (const auto* ti = w->info(nm)) { t += (std::size_t)ti->nbytes; }
  }
  return t;
}

// MAGI-2 (the base model): the same encoder as the preview's
// (Qwen3.5-27B, hidden_states[-3]), its prompt one chat turn of up to
// 16384 prompt tokens behind the release's fixed rules and labels.
genai::MetalQwenModel::Config
encoder_config_magi2_base_(const SessionContextIntf* s,
                           const std::string& enc_dir)
{
  genai::MetalQwenModel::Config c = encoder_config_magi2_(s, enc_dir);
  c.max_seq = genai::magi2::kBaseMaxPromptTokens + kMagi2BaseTurnTokens;
  return c;
}

genai::MetalQwenModel::Config encoder_config_qie_()
{
  genai::MetalQwenModel::Config c;
  c.n_layers = 28; c.hidden = 3584; c.n_heads = 28; c.n_kv_heads = 4;
  c.head_dim = 128; c.ffn_inner = 18944; c.vocab = 152064; c.rope_theta = 1.0e6f;
  c.rms_eps = 1e-6f; c.rotary_dim = 128; c.full_attn_interval = 1;
  c.tie_embeddings = false; c.use_bf16 = true; c.dense = true;
  c.zero_centered_norm = false; c.attn_output_gate = false;
  c.qk_norm = false; c.attention_bias = true; c.backbone_only = true;
  c.weight_prefix = ""; c.model_seg = "model."; c.max_seq = 1024;
  c.page_tokens = 256;
  return c;
}

// <transformer_dir>/config.json's `_class_name`, or empty when there is
// none to read.
std::string
transformer_class_(const std::string& transformer_dir)
{
  namespace fs = std::filesystem;
  std::ifstream in(fs::path(transformer_dir) / "config.json");
  if (!in) { return {}; }
  FlexData fd = FlexData::from_json(in);
  if (!fd.is_object()) { return {}; }
  auto obj = fd.as_object();
  if (!obj.contains("_class_name")) { return {}; }
  return std::string(obj.at("_class_name").as_string(""));
}

// The transformer family from <root>/transformer/config.json `_class_name`.
std::string family_(const std::string& transformer_dir)
{
  namespace fs = std::filesystem;
  std::ifstream in(fs::path(transformer_dir) / "config.json");
  if (in) {
    FlexData fd = FlexData::from_json(in);
    if (fd.is_object()) {
      auto obj = fd.as_object();
      if (obj.contains("_class_name")) {
        const std::string cls(obj.at("_class_name").as_string(""));
        if (cls == "Flux2Transformer2DModel") { return "flux2"; }
        // FLUX.3 Image Klein. Named because its encoder is a Qwen3-VL the
        // "krea2" default would happily load -- and condition with
        // Krea-2's 12 taps and system prompt instead of FLUX.3's eight
        // taps of a bare user turn.
        if (cls == "Flux3Transformer2DModel") { return "flux3"; }
        if (cls == "QwenImageTransformer2DModel") { return "qwen-image-edit"; }
        // Qwen-Image-2.1 -- a different network from the two above, and
        // a different conditioning recipe. Named explicitly because it
        // rides the SAME Qwen3-VL the other families use, so an
        // unrecognized repo would load and silently condition it with
        // somebody else's system prompt.
        if (cls == "QwenImage21Transformer2DModel") { return "qwen-image-21"; }
        // Z-Image. Named for the same reason the others are: its text
        // encoder is a stock Qwen3-4B, so an unrecognized repo would
        // load and silently condition it with Krea-2's 12-tap stack
        // and system prompt instead of one un-normed tap of a bare
        // user turn.
        if (cls == "ZImageTransformer2DModel") { return "z-image"; }
        // MOSS-Image. Its encoder is a Qwen3.5 HYBRID, which the "krea2"
        // default would refuse to read as a dense Qwen3-VL -- and its
        // recipe is the final norm over a templated user turn.
        if (cls == "MOSSImageTransformer") { return "moss-image"; }
        // Fibo 2.0. Its encoder is a stock Qwen3-VL-4B that the "krea2"
        // default would load -- and condition with Krea-2's 12 taps and
        // system prompt instead of fifteen normalized taps in six bundles.
        if (cls == "BriaFibo2Transformer2DModel") { return "fibo2"; }
        // Ideogram 4.6. Its encoder is a stock Qwen3-VL-8B that the
        // "krea2" default would load -- and condition with Krea-2's 12
        // normed taps and system prompt instead of thirteen raw layer
        // outputs stacked channel by channel.
        if (cls == "Ideogram46Transformer2DModel") { return "ideogram46"; }
        // Boogu-Image. The t2i and edit repos ship the SAME transformer config
        // (only the weights differ), so there is one family string; the edit
        // path turns on when a reference image is wired, the way a profile
        // family switches templates.
        if (cls == "BooguImageTransformer2DModel") { return "boogu-image"; }
        // Wan video. Its tower is a umT5-XXL ENCODER rather than a
        // decoder-only LM, so this must be named explicitly -- falling
        // through to the "krea2" default would try to load a Qwen3-VL out
        // of a T5 checkpoint and fail late and confusingly.
        if (cls == "WanTransformer3DModel") { return "wan"; }
        // MiniMax-H3. Its tower IS a Qwen3-VL, but tapped at layer 50 of
        // 64 rather than run to the last hidden state, so it cannot go
        // through the shared Qwen encoder path -- that would condition
        // the DiT on a tensor 14 layers further along than the one it
        // was trained against.
        if (cls == "MiniMaxH3DiTModel") { return "minimax-h3"; }
        // The same DiT in the diffusers naming, as MiniMaxAI's repository
        // root ships it. The H3 probe below would also find it; named here
        // so the family is not first read as the "krea2" default.
        if (cls == genai::minimax_h3::kDiffusersDitClass) {
          return "minimax-h3";
        }
      }
    }
  }
  return "krea2";
}

// Which of the TWO Qwen-Image recipes a checkpoint takes.
//
// Qwen publishes one architecture as two diffusers pipelines --
// QwenImagePipeline (text-to-image: Qwen-Image, Qwen-Image-2512) and
// QwenImageEditPlusPipeline (Qwen-Image-Edit-2511) -- and they condition
// through DIFFERENT system prompts. The weights cannot tell them apart:
// 2512 and Edit-2511 are identical tensor for tensor, names, dtypes and
// shapes alike, so `_class_name` in transformer/config.json says
// QwenImageTransformer2DModel for both.
//
// So the recipe is READ, never inferred from whether a reference image
// happens to be wired. Boogu-Image does infer it that way and is right
// to: ITS pipeline picks the system prompt by whether an input image is
// present. Qwen's picks by which pipeline you called, and the same
// checkpoint run text-only still uses its own template -- which is why
// the edit model's text-only golden exists and must keep passing.
//
// Two signals, in order of authority: what the registry recorded when
// the model was fetched (the catalogue's model_type, which is explicit),
// then the pipeline the checkpoint itself declares in model_index.json.
// Neither present -- a bare directory of weights -- keeps the edit
// answer, which is the only one this tree had before and the only one
// any existing graph can be relying on.
bool
qwen_image_is_t2i_(const std::string& root, const std::string& model_type)
{
  if (model_type == "qwen-image") { return true; }
  if (model_type == "qwen-image-edit") { return false; }
  namespace fs = std::filesystem;
  std::ifstream in(fs::path(root) / "model_index.json");
  if (!in) { return false; }
  FlexData fd = FlexData::from_json(in);
  if (!fd.is_object()) { return false; }
  auto obj = fd.as_object();
  if (!obj.contains("_class_name")) { return false; }
  return std::string(obj.at("_class_name").as_string("")) ==
         "QwenImagePipeline";
}

// Extract prompt text from a FlexData beat (string or {text: ...}).
std::string flex_text_(const FlexData& fd)
{
  if (fd.is_string()) { return std::string(fd.as_string("")); }
  if (fd.is_object()) {
    auto o = fd.as_object();
    if (o.contains(beat::kText)) {
      return std::string(o.at(beat::kText).as_string(""));
    }
  }
  return "";
}

// A bool on a prompt object ({text, batch, allow_empty}); false for a bare
// string or an absent key.
bool flex_flag_(const FlexData& fd, std::string_view key)
{
  if (!fd.is_object()) { return false; }
  auto o = fd.as_object();
  return o.contains(key) && o.at(key).as_bool(false);
}

#endif  // VPIPE_BUILD_APPLE_SILICON

}  // namespace

DiffusionConditionerStage::DiffusionConditionerStage(
    const SessionContextIntf* s, std::string id, std::vector<InEdge> iports,
    FlexData config)
  : TypedStage<DiffusionConditionerStage>(s, std::move(id), std::move(iports),
                                          std::move(config))
{
  // hf_dir is OPTIONAL: a model-select source on the model iport can supply it
  // instead, so "no model at all" is reported at initialize()/process() time
  // (when iport connectivity is known), not at construction.
  _hf_dir    = attr_str("hf_dir");
  _venc_dir  = attr_str("encoder_dir");
  _h3_parts  = {attr_str(minimax_h3_parts::kTextEncoderDir),
                attr_str(minimax_h3_parts::kVideoVaeDir),
                attr_str(minimax_h3_parts::kAudioVaeDir)};
  _autotune  = attr_bool("autotune");
  if (const char* e = std::getenv("VPIPE_COND_BATCH")) {
    _batch_max = std::max(1, std::atoi(e));
  }
  _grounded_negative = attr_bool("grounded_negative");
  {
    using Mode = GenerationInput::Mode;
    const std::string rm = attr_str("reference_mode");
    if (rm == "latch")         { _ref_mode = Mode::kLatch; }
    else if (rm == "per_beat") { _ref_mode = Mode::kFresh; }
    else if (rm.empty() || rm == "auto") { _ref_mode = Mode::kAuto; }
    else {
      // Deferred-validated config: warn and take the default.
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): reference_mode '{}' is not "
          "auto|latch|per_beat; using auto", this->id(), rm));
    }
    for (GenerationInput& in : _ref_port_in) { in.set_mode(_ref_mode); }
    _ref_list_in.set_mode(_ref_mode);
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  {
    bool bad = false;
    _unload_cfg = model_memory::parse_unload_policy(
        attr_str("unload_when_idle"), &bad);
    if (bad) {
      // Deferred-validated config: warn and take the default rather than throw.
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): unload_when_idle '{}' is not "
          "auto|always|never; using auto", this->id(),
          attr_str("unload_when_idle")));
    }
  }
#endif
  _keep_loaded = attr_real("keep_loaded");
  allocate_oports(spec().oports.size());
}

DiffusionConditionerStage::~DiffusionConditionerStage()
{
  keep_encoder_warm_();
}

namespace {

// A Qwen-family encoder kept warm: the model, the set its tensors came
// from, its embedding table, its width -- what load_encoder_ builds.
struct WarmEncoder {
  std::shared_ptr<genai::WeightSet>      ws;
  std::unique_ptr<genai::MetalQwenModel> encoder;
  metal_compute::SharedBuffer            embed;
  int                                    hidden = 0;
};
constexpr const char* kWarmEncoderKind = "qwen-text-encoder";

}  // namespace

// The encoder handed to the manager to be kept warm (`keep_loaded`)
// instead of let go -- not where the box wants it destroyed (a peer
// streams, or encoder and DiT do not fit together), and never from a
// BATCH: its encoder goes whatever the policy says (what follows a
// dataset's encode is a trainer running for hours beside it), and the
// swap to a resident build mid-batch would only keep the streamed one.
void
DiffusionConditionerStage::keep_encoder_warm_()
{
  if (_keep_loaded <= 0 || !_encoder || _enc_warm_key.empty() || _batch ||
      _idle_action == model_memory::UnloadPolicy::kDestroy ||
      session() == nullptr) {
    return;
  }
  auto* mgr = session()->services()->generative_model_manager();
  if (mgr == nullptr) { return; }
  // What the hold keeps, for the next launch's fit test: the layers it
  // built or kept and its embedding table. A slot pair with nothing left
  // to serve goes first.
  (void)_encoder->release_idle_slots();
  const std::size_t bytes =
      (std::size_t)_encoder->resident_bytes() + _embed.byte_size();
  auto w = std::make_shared<WarmEncoder>();
  w->ws = _enc_ws;
  w->encoder = std::move(_encoder);
  w->embed = std::move(_embed);
  w->hidden = _enc_hidden;
  session()->log_debug(fmt(
      "DiffusionConditionerStage('{}'): the text encoder kept warm for "
      "{:.0f} s ({} MB)", this->id(), _keep_loaded, bytes >> 20));
  mgr->keep_model_warm(kWarmEncoderKind, _enc_dir, _enc_warm_key,
                       std::move(w), bytes, _keep_loaded);
}

void
DiffusionConditionerStage::size_encoder_residency_(int passes)
{
  const bool qwen = _encoder && _encoder->streams_decode();
  const bool h3 = _h3_enc && _h3_enc->streams_resident_set();
  if (!qwen && !h3) { return; }
  // What must stay clear: the arenas of the phases that are not this
  // one, which may allocate while the set is held -- an earlier prompt's
  // denoise and decode run beside this one's conditioning, and an
  // encoder that outlives its beat sits beside this prompt's.
  const std::size_t reserve = model_memory::residency_reserve_beside(
      session(), model_memory::kPhaseCondition);
  // How many forwards are coming: this prompt's passes, and -- for an
  // encoder that outlives its beat (a batch until its end, `keep`, a
  // warm hold) -- the prompts after it. A schedule tells one pass from
  // several: a single pass reuses nothing it keeps, so it admits a layer
  // a forward rather than paying a copy per layer for nothing.
  const bool outlives =
      _batch || _idle_action == model_memory::UnloadPolicy::kKeep ||
      (_keep_loaded > 0 &&
       _idle_action != model_memory::UnloadPolicy::kDestroy);
  const int forwards = outlives ? std::max(passes, 1) * 4 : passes;
  int kept = 0;
  if (qwen) {
    _encoder->set_residency_reserve(reserve);
    _encoder->set_residency_schedule(forwards);
    kept = _encoder->resident_layer_count();
  } else {
    _h3_enc->set_residency_reserve(reserve);
    _h3_enc->set_residency_schedule(forwards);
    kept = _h3_enc->resident_layer_count();
  }
  _enc_resident_at_prompt = kept;
  session()->log_debug(fmt(
      "DiffusionConditionerStage('{}'): encoder residency -- {} MB kept "
      "clear for the other phases' arenas, {} pass{} this prompt{}, {} "
      "layers resident before it", this->id(), reserve >> 20, passes,
      passes == 1 ? "" : "es",
      outlives ? ", and the encoder outlives it" : "", kept));
}

const StageSpec&
DiffusionConditionerStage::spec() const noexcept
{
  return kSpec;
}

void
DiffusionConditionerStage::apply_constant(unsigned iport, const FlexData& beat)
{
  // Pre-launch twin of the runtime latch in process(): the same
  // beat and the same parse, early enough that declare_resources()
  // sees the model. Bookkeeping only -- nothing loads here; the
  // pipeline is not assembled yet (see Stage::apply_constant).
  if (iport != kModelPort) { return; }
  apply_model_select_beat(beat, _hf_dir);
}

#ifndef VPIPE_BUILD_APPLE_SILICON
Job DiffusionConditionerStage::initialize(RuntimeContext&) { co_return; }
Job DiffusionConditionerStage::process(RuntimeContext&) { co_return; }
#else

bool
DiffusionConditionerStage::load_dinov2_(metal_compute::MetalCompute* mc,
                                        const std::string& root)
{
  namespace fs = std::filesystem;
  // Three places to look, in the order an operator would expect: what
  // the graph named, a copy beside the restorer, and the catalogue entry
  // model-fetch writes. The tower is a SEPARATE download -- the VOSR
  // release ships its own weights and lets torch.hub fetch DINOv2 -- so
  // there is no fourth place where it might be hiding.
  // A registry MISS RETURNS THE REFERENCE UNCHANGED, because a plain
  // filesystem path has to keep working (see resolve_model). So a key
  // that is not registered comes back looking like an answer, and taking
  // it as a directory is how a missing tower reported "no readable
  // DINOv2 config.json in 'facebook/dinov2-large'" and then failed to
  // open it -- two messages about a path that was never a path, instead
  // of the one below that says what to do. Accept a resolution only when
  // the registry knew it or the directory is really there.
  auto resolved_dir = [this](const std::string& ref) -> std::string {
    const ResolvedModel rm = resolve_model(session(), ref);
    std::error_code rec;
    if (rm.from_registry || fs::is_directory(fs::path(rm.dir), rec)) {
      return rm.dir;
    }
    return std::string();
  };
  std::string dir;
  if (!_venc_dir.empty()) {
    dir = resolved_dir(_venc_dir);
    if (dir.empty()) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): encoder_dir '{}' is neither a "
          "registered model nor a directory", this->id(), _venc_dir));
      return false;
    }
  }
  std::error_code ec;
  if (dir.empty() && fs::is_directory(fs::path(root) / "dinov2", ec)) {
    dir = (fs::path(root) / "dinov2").string();
  }
  if (dir.empty()) {
    dir = resolved_dir("facebook/dinov2-large");
  }
  if (dir.empty()) {
    session()->error(fmt(
        "DiffusionConditionerStage('{}'): VOSR needs a DINOv2 checkpoint and "
        "none was found. It is a SEPARATE download -- the restorer's own repo "
        "ships the tower only as a torch.hub pickle -- so fetch "
        "facebook/dinov2-large with model-fetch (the prepare-vosr-2 recipe "
        "fetches it beside the restorer), or point encoder_dir at a copy",
        this->id()));
    return false;
  }
  _venc_dir = dir;

  genai::MetalDinov2Encoder::Config dcfg;
  if (!genai::MetalDinov2Encoder::read_config(dir, &dcfg)) {
    session()->warn(fmt(
        "DiffusionConditionerStage('{}'): no readable DINOv2 config.json in "
        "'{}'; assuming ViT-L/14", this->id(), dir));
  }
  // WHICH LAYER is the restorer's business, not the tower's: the
  // checkpoint was trained against one intermediate layer and reading
  // any other is a silently different conditioning. The blocks past it
  // are then never built.
  genai::MetalVosrTransformer::Config vcfg;
  if (genai::MetalVosrTransformer::read_config(root, &vcfg, nullptr)) {
    dcfg.out_layer = vcfg.enc_layer;
    _dino_size = vcfg.dinov2_size;
    if (vcfg.enc_dim != dcfg.hidden) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): the restorer wants a {}-wide "
          "vision encoder and '{}' is {} wide", this->id(), vcfg.enc_dim,
          dir, dcfg.hidden));
      return false;
    }
  }
  _enc_ws = genai::open_weight_set(dir, session());
  if (!_enc_ws) {
    session()->error(fmt(
        "DiffusionConditionerStage('{}'): cannot open the DINOv2 checkpoint: "
        "{}", this->id(), dir));
    return false;
  }
  _dinov2 = genai::MetalDinov2Encoder::load(_enc_ws, mc, dcfg);
  if (!_dinov2) { return false; }
  _enc_hidden = dcfg.hidden;
  return true;
}

genai::magi2::BaseParts
DiffusionConditionerStage::magi2_parts_(const std::string& root) const
{
  genai::magi2::BaseParts p;
  if (_h3_parts.text_encoder.empty() || !genai::magi2::is_base_root(root)) {
    return p;
  }
  const std::string r = resolve_model_dir(session(), _h3_parts.text_encoder);
  p.text_encoder = r.empty() ? _h3_parts.text_encoder : r;
  return p;
}

bool
DiffusionConditionerStage::load_encoder_(metal_compute::MetalCompute* mc)
{
  if (_family == "wan") {
    genai::MetalUmt5Encoder::Config ucfg;
    std::string uerr;
    if (!genai::MetalUmt5Encoder::config_from_json(_enc_cfg_dir, ucfg,
                                                   &uerr)) {
      session()->error(fmt("DiffusionConditionerStage('{}'): {}",
                           this->id(), uerr));
      return false;
    }
    _enc_hidden = ucfg.d_model;
    _enc_ws = genai::open_weight_set(_enc_dir, session());
    if (!_enc_ws) {
      session()->error(fmt("DiffusionConditionerStage('{}'): cannot open text "
                           "encoder checkpoint: {}", this->id(), _enc_dir));
      return false;
    }
    _umt5 = genai::MetalUmt5Encoder::load(_enc_ws, mc, ucfg);
    if (!_umt5) {
      session()->error(fmt("DiffusionConditionerStage('{}'): umT5 encoder load "
                           "failed: {}", this->id(), _enc_dir));
      return false;
    }
    // No separate embedding table to cache: umT5 gathers from its own
    // `shared.weight`, which the encoder already holds.
    return true;
  }
  if (_family == "minimax-h3") {
    genai::MiniMaxH3TextEncoder::Config h3cfg;
    std::string h3err;
    if (!genai::MiniMaxH3TextEncoder::config_from_json(_enc_cfg_dir, h3cfg,
                                                       &h3err)) {
      session()->error(fmt("DiffusionConditionerStage('{}'): {}", this->id(),
                           h3err));
      return false;
    }
    _enc_hidden = h3cfg.text_dim;
    // Weights named apart from the config (`encoder_dir`): read there.
    if (_enc_dir != _enc_cfg_dir) { h3cfg.weights = _enc_dir; }
    // MiniMax-H3-Image reads the prompt at most 4096 tokens long.
    if (genai::h3i::is_root(resolve_model_dir(session(), _hf_dir))) {
      h3cfg.bare_picture_labels = true;
      h3cfg.max_tokens = genai::h3i::kMaxSequenceLength;
    }
    // The Qwen3-VL-32B backbone is ~48 GB bf16 (~26 GB at w8) for the 50
    // tapped layers, so on a small box it cannot be resident -- and it
    // only ever PREFILLS, which is exactly what layer streaming serves.
    // Same rule the DiTs use, with the encoder as the streamed component
    // and everything else the graph declared as what stays resident.
    {
      // Size the COMPONENT, not what the config happened to name: a
      // Comfy-Org repo root holds the 66 GB DiT beside the encoder, and
      // summing the tree would decide to stream on the DiT's bytes.
      const std::string ed =
          _enc_dir != _enc_cfg_dir
              ? _enc_dir
              : genai::MiniMaxH3TextEncoder::resolve_encoder_dir(_enc_dir);
      // kPhaseCondition, not the default: this encoder runs in the
      // CONDITION phase and is gone by denoise, so asking in denoise
      // sizes it against a phase it is not in -- and drops its own
      // bytes from the verdict. See plan_streaming's `phase`.
      const auto plan = model_memory::plan_streaming(
          session(), ed, std::string(), model_memory::kStreamHeadroom,
          0, model_memory::kPhaseCondition);
      // ALWAYS STREAM -- see StreamPlan::stream. This encoder prefills
      // once per prompt (twice with a negative) and is dropped. Its
      // Qwen3-VL stack is one the raw-source path serves, so it streams
      // through a slot pair and keeps what free memory allows
      // (size_encoder_residency_ before every prompt); the plan's
      // pin_frac is read only where the loader cannot take that path (a
      // pack of another width) and pins a prefix instead.
      h3cfg.lm.stream_layers = true;
      h3cfg.lm.stream_decode = true;
      h3cfg.lm.pin_frac      = plan.pin_frac;
      if (const char* e = std::getenv("VPIPE_ENC_RESIDENCY")) {
        h3cfg.lm.stream_decode = std::atoi(e) != 0;
      }
      if (const char* e = std::getenv("VPIPE_H3_ENC_STREAM")) {
        if (std::atoi(e) == 0) {
          h3cfg.lm.stream_layers = false;
          h3cfg.lm.stream_decode = false;
          h3cfg.lm.pin_frac = 0.0;
        }
      }
      session()->log_debug(fmt(
          "DiffusionConditionerStage('{}'): MiniMax-H3 encoder footprint "
          "{} GB (others {} GB) -> {}",
          this->id(), plan.footprint >> 30, plan.others >> 30,
          h3cfg.lm.stream_layers ? "STREAM layers" : "PRELOAD"));
    }
    h3cfg.lm.autotune = _autotune;
    // The model root's tokenizer ahead of the encoder's own, when the
    // encoder sits apart (`text_encoder_dir`).
    h3cfg.tokenizer = minimax_h3_parts::root_tokenizer(
        _h3_parts, resolve_model_dir(session(), _hf_dir),
        resolve_model(session(), _hf_dir).model_type);
    _h3_enc_cfg = h3cfg;
    _h3_enc = genai::MiniMaxH3TextEncoder::load(_enc_cfg_dir, mc,
                                                const_cast<SessionContextIntf*>(
                                                    session()), h3cfg);
    if (!_h3_enc) {
      session()->error(fmt("DiffusionConditionerStage('{}'): MiniMax-H3 text "
                           "encoder load failed: {}", this->id(), _enc_dir));
      return false;
    }
    if (_h3_enc->streams_resident_set()) {
      session()->info(fmt(
          "DiffusionConditionerStage('{}'): MiniMax-H3 encoder streams its "
          "{} layers through a slot pair, the next read under this layer's "
          "GPU work; the layers it keeps grow into free memory as it runs",
          this->id(), h3cfg.tap));
    } else if (_h3_enc->streaming()) {
      session()->info(fmt(
          "DiffusionConditionerStage('{}'): MiniMax-H3 encoder streams its "
          "layers ({} of {} pinned) -- ~one layer resident instead of the "
          "stack, at one command buffer per layer per prompt",
          this->id(), _h3_enc->pinned_layers(), h3cfg.tap));
    }
    // Deliberately NOT revising the manager declaration: unlike a DiT, an
    // LM reads its tensors UNCACHED into its own buffers, so the weight
    // set's stats report a fraction of what the model holds and would
    // revise to a number that is wrong in the unsafe direction; and the
    // layers residency keeps come out of measured free memory and leave
    // with the encoder (see the Qwen families' load below).
    // The encoder owns its tokenizer and embedding table; nothing else
    // to bind here.
    return true;
  }
  genai::MetalQwenModel::Config ecfg =
      _family == "flux2" ? encoder_config_flux2_(_enc_cfg_dir)
      : _family == "flux3" ? encoder_config_flux3_(_enc_cfg_dir)
      : _family == "fibo2" ? encoder_config_fibo2_(_enc_cfg_dir)
      : _family == "ideogram46" ? encoder_config_ideogram46_(_enc_cfg_dir)
      : _family == "qwen-image-edit" ? encoder_config_qie_()
      : _family == "boogu-image" ? encoder_config_boogu_(_enc_cfg_dir)
      : _family == "qwen-image-21"
          ? encoder_config_qwen_image21_(_enc_cfg_dir)
      : _family == "z-image" ? encoder_config_z_image_(_enc_cfg_dir)
      : _family == "moss-image"
          ? encoder_config_moss_image_(session(), _enc_cfg_dir)
      : _family == "magi2"
          ? encoder_config_magi2_(session(), _enc_cfg_dir)
      : _family == "magi2-base"
          ? encoder_config_magi2_base_(session(), _enc_cfg_dir)
      : _profile != nullptr ? encoder_config_profile_(_profile)
      : encoder_config_krea2_();
  // A family with a content screen GENERATES on these weights, so the
  // head is loaded whatever its profile says: a screen that cannot
  // generate can only refuse, which would block every prompt.
  if (_screen != nullptr) { ecfg.backbone_only = false; }
  ecfg.autotune = _autotune;
  _enc_hidden = ecfg.hidden;
  // The encoder may be affine-quantized (model-quantize target=text_encoder).
  // The loader auto-detects quantized-vs-dense weights but needs the bit-width
  // to pick the w4g64 vs w8g64 kernel, so read it from the encoder's
  // config.json quantization block (absent => dense bf16, quant_bits unused).
  {
    std::ifstream in(std::filesystem::path(_enc_cfg_dir) / "config.json");
    if (in) {
      FlexData fd = FlexData::from_json(in);
      if (fd.is_object()) {
        auto o = fd.as_object();
        if (o.contains("quantization")) {
          FlexData q = o.at("quantization");
          if (q.is_object()) {
            auto qo = q.as_object();
            const int b = qo.contains("bits") ? (int)qo.at("bits").as_int(0) : 0;
            if (b == 4 || b == 8) { ecfg.quant_bits = b; }
          }
        }
      }
    }
  }
  // LAYER STREAMING, on the same rule the DiTs use.
  //
  // declare_resources() puts this encoder on the books with a FLOOR --
  // what it holds if it streams -- and that floor is what the resource
  // phase judges the graph against. Until this decision existed the
  // floor was a promise nothing kept: the encoder loaded resident
  // whatever the box, so a graph could be admitted on the strength of a
  // reduction that never happened. This is the other half of that
  // claim.
  //
  // BACKBONE-ONLY ONLY, which is not a limitation so much as the
  // mechanism's definition: a streamed layer is built inside the
  // PREFILL and freed after it, so decode would re-read the stack per
  // token. Every conditioning encoder here taps hidden states and never
  // decodes -- except a family with a content screen, which generates
  // its verdict through the lm_head. MetalQwenModel::load refuses the
  // combination anyway; asking only when it can be served keeps a
  // warning off a path that is behaving correctly.
  // One set for this checkpoint, shared with the vision tower and the
  // embedding table below and with anything else naming the same dir.
  // Opened FIRST: how the encoder streams is read off its tensors.
  _enc_ws = genai::open_weight_set(_enc_dir, session());
  if (!_enc_ws) {
    session()->error(fmt("DiffusionConditionerStage('{}'): cannot open text "
                         "encoder checkpoint: {}", this->id(), _enc_dir));
    return false;
  }
  if (ecfg.backbone_only) {
    // kPhaseCondition, not the default. This encoder is resident during
    // CONDITIONING and dropped before the denoise -- decide_resources()
    // says so by claiming it in that phase -- so the default denoise
    // view excludes its own 16.7 GB and the verdict came out PRELOAD on
    // a 16 GB box. MEASURED on Qwen-Image-2.1: footprint read 1288 MB
    // against an unphased 18010 MB, and the run put 9 GB into swap.
    const auto plan = model_memory::plan_streaming(
        session(), _enc_dir, std::string(), model_memory::kStreamHeadroom,
        0, model_memory::kPhaseCondition);
    // ALWAYS STREAM, rather than taking plan.stream.
    //
    // `backbone_only` IS the prefill-only guarantee -- MetalQwenModel::
    // load refuses stream_layers without it, because "decode re-reading
    // the stack per token" is the case that makes streaming wrong. So
    // this encoder runs one pass per prompt (two with a negative), and
    // what streaming costs it is those passes.
    //
    // Against that: preload is an IRREVERSIBLE decision taken from an
    // on-disk size, and that size is wrong exactly when a loader
    // converts -- an F32 checkpoint narrowed to bf16, MiniMax-H3's
    // AdaLN bake. Streaming also starts the GPU after the first LAYER
    // instead of after the whole read: 16.7 GB at ~4.5 GB/s is seconds
    // of dead time before any work.
    //
    // HOW it streams is the checkpoint's. Where the raw-source path
    // serves it (MetalQwenModel::streams_raw: a Qwen3 / Qwen3-VL stack,
    // float or a uniform w8 pack, or a Qwen3.5 hybrid in float -- every
    // family here but one) each
    // layer is read through a slot pair, the next under this one's GPU
    // work, and the RESIDENT SET GROWS BY MEASUREMENT: a layer is kept
    // while free memory allows and given back when the box takes pages
    // back, so the second pass (the negative, or the next prompt of an
    // encoder that outlives its beat) reads only what was not kept.
    // size_encoder_residency_() tells it how much to leave clear and how
    // many passes are coming. Elsewhere -- Qwen2.5-VL's attention biases
    // (Qwen-Image-Edit), a pack of another width -- each layer is built
    // inside the prefill and freed, with a leading prefix pinned at the
    // plan's pin_frac.
    ecfg.stream_layers = true;
    ecfg.stream_decode = true;
    // VPIPE_ENC_RESIDENCY=0 is the A/B: the prefill path and its prefix
    // wherever this encoder streams.
    if (const char* e = std::getenv("VPIPE_ENC_RESIDENCY")) {
      ecfg.stream_decode = std::atoi(e) != 0;
    }
    if (!genai::MetalQwenModel::streams_raw(_enc_ws->src(), ecfg)) {
      ecfg.stream_decode = false;
      ecfg.pin_frac = plan.pin_frac;
      // MAGI-2's Qwen3.5 hybrid, QUANTIZED (model-quantize target
      // text_encoder): the slots serve no pack of a hybrid, and the
      // pinned prefix is retired, so the pack loads RESIDENT -- claimed
      // at what it holds (magi2_encoder_resident_bytes_).
      if (_family == "magi2" || _family == "magi2-base") {
        ecfg.stream_layers = false;
        ecfg.pin_frac = 0.0;
        session()->info(fmt(
            "DiffusionConditionerStage('{}'): the text encoder is a "
            "{}-bit pack, which the layer slots cannot stream: it loads "
            "resident", this->id(), ecfg.quant_bits));
      }
    }
    // A BATCH is the exception to "one pass per prompt": a dataset's
    // captions prefill hundreds or thousands of times in a row, and a
    // streamed encoder re-reads its stack for every one of them. Where
    // the box holds the encoder whole, the batch loads it resident.
    if (_resident_for_batch) {
      ecfg.stream_layers = false;
      ecfg.stream_decode = false;
      ecfg.pin_frac = 0.0;
    }
    if (const char* e = std::getenv("VPIPE_ENC_STREAM")) {
      if (std::atoi(e) == 0) {
        ecfg.stream_layers = false;
        ecfg.stream_decode = false;
        ecfg.pin_frac = 0.0;
      }
    }
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): text encoder footprint {} MB "
        "(others {} MB) -> {}", this->id(), plan.footprint >> 20,
        plan.others >> 20,
        ecfg.stream_decode
            ? std::string("STREAM layers, residency grows the kept set")
        : ecfg.stream_layers
            ? fmt("STREAM layers, {:.0f}% of RAM for a pinned prefix",
                  ecfg.pin_frac * 100.0)()
            : std::string("PRELOAD")));
  }
  // Kept warm by an earlier conditioning (keep_encoder_warm_), under
  // what decides the build: the family's profile, the weights, a screen
  // (which loads the head), a batch (resident) -- and how it streams. A
  // resident set grown by measurement is no part of the key: it carries
  // nothing this launch's plan sized, and size_encoder_residency_() sets
  // the reserve again before every prompt. A pinned prefix IS: sized by
  // THIS launch's plan, one pinned for a roomier box would hold more
  // than this plan admitted.
  // Whether its tuners measured: a tuned encoder kept warm is not handed
  // to a run that must repeat.
  _enc_warm_key = fmt("{}|{}|{}|screen {}|batch {}|stream {} {} pin {}|"
                      "tune {}",
                      _family, _enc_dir, _enc_cfg_dir,
                      _screen != nullptr ? 1 : 0, _resident_for_batch ? 1 : 0,
                      ecfg.stream_layers ? 1 : 0,
                      ecfg.stream_decode ? "resident-set" : "prefill",
                      genai::MetalQwenModel::pinned_layer_count(
                          _enc_ws->src(), ecfg),
                      ecfg.autotune ? 1 : 0)();
  if (_keep_loaded > 0) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      if (auto w = mgr->take_warm<WarmEncoder>(kWarmEncoderKind, _enc_dir,
                                               _enc_warm_key)) {
        _enc_ws = std::move(w->ws);
        _encoder = std::move(w->encoder);
        _embed = std::move(w->embed);
        _enc_hidden = w->hidden;
        _enc_taken_warm = true;
        session()->log_debug(fmt(
            "DiffusionConditionerStage('{}'): the text encoder kept warm "
            "is taken back", this->id()));
        return true;
      }
    }
  }
  _encoder = genai::MetalQwenModel::load(_enc_ws, mc, ecfg);
  if (!_encoder) {
    session()->error(fmt("DiffusionConditionerStage('{}'): text encoder load "
                         "failed: {}", this->id(), _enc_dir));
    return false;
  }
  if (_encoder->streams_decode()) {
    session()->info(fmt(
        "DiffusionConditionerStage('{}'): text encoder streams its layers "
        "through a slot pair, the next read under this layer's GPU work; "
        "the layers it keeps grow into free memory as it runs", this->id()));
  } else if (_encoder->streaming_layers()) {
    session()->info(fmt(
        "DiffusionConditionerStage('{}'): text encoder streams its layers -- "
        "~one layer resident instead of the stack, rebuilt inside each "
        "prefill ({} leading layers pinned)", this->id(),
        _encoder->pinned_layers()));
  }
  // Deliberately NOT revising the manager declaration, either way. An LM
  // reads its tensors UNCACHED into its own buffers, so the weight set's
  // stats report a fraction of what the model holds and a revision down
  // would move the declared figure in the unsafe direction. The
  // streamable claim declare_resources() made already says what this
  // reduces to. And the layers residency keeps are taken from MEASURED
  // free memory, less the reserve the plan's other phases book, and go
  // with the encoder at the end of its beat or back to the box under
  // pressure -- what a plan has to count is the floor it can fall to.
  // A family whose profile asked for the OUTPUT HEAD takes its
  // embeddings from the model's own muxer, so there is no second table
  // to load here -- which is the point of asking for the head at all.
  // Probe it once: an encoder that cannot gather a token embedding can
  // neither condition nor run whatever it wanted the head for.
  if ((_profile != nullptr &&
       !genai::cond::flag(_profile, genai::cond::kBackboneOnly, true)) ||
      _screen != nullptr) {
    if (_encoder->embed_text_buf(std::vector<std::int32_t>{0}).empty()) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): the '{}' encoder has no usable "
          "token-embedding table -- it can neither condition nor generate "
          "on these weights; inert", this->id(), _family));
      return false;
    }
    return true;
  }
  // The embedding table's name follows the checkpoint's WRAPPER, and
  // the wrappers in this tree are three: a bare `language_model.`
  // (Krea-2), a bare `model.` (FLUX.2, Qwen-Image-Edit, Z-Image), and
  // both at once (Boogu-Image and Qwen-Image-2.1, whose Qwen3-VL is
  // wrapped twice).
  //
  // PROBED IN ORDER rather than selected by family, because the
  // selection used to be a ternary whose fall-through was
  // `language_model.` -- so a family added without a row of its own got
  // a name that is simply absent from its checkpoint, and the stage
  // reported "encoder/embeds load failed; inert" on every run. That is
  // loud, but it is loud at RUN time and says nothing about which name
  // was wanted; Qwen-Image-2.1 shipped with exactly that gap. A
  // checkpoint carries one of these and never two, so the order is
  // tidiness rather than precedence.
  static const char* const kEmbedNames[] = {
      "model.language_model.embed_tokens.weight",
      "model.embed_tokens.weight",
      "language_model.embed_tokens.weight",
  };
  for (const char* nm : kEmbedNames) {
    if (_enc_ws->src().info(nm) == nullptr) { continue; }
    _embed = embed_table_(*_enc_ws, nm, mc, ecfg.use_bf16);
    if (!_embed.empty()) {
      session()->log_debug(fmt(
          "DiffusionConditionerStage('{}'): token embeddings from '{}'",
          this->id(), nm));
      return true;
    }
  }
  session()->error(fmt(
      "DiffusionConditionerStage('{}'): no token-embedding table in '{}' "
      "under any known wrapper (tried model.language_model., model., "
      "language_model.)", this->id(), _enc_dir));
  return false;
}

void
DiffusionConditionerStage::reset_run_state()
{
  // Per-launch reset: the stage survives a stop/relaunch, and the
  // select sources upstream re-emit on every launch. Without this the
  // re-emitted beat is never latched and this stage keeps the previous
  // run's selection.
  _model_latched    = false;
  _model_cfg        = FlexData{};
  _magi2_groups     = FlexData{};
  // Every generation input starts over, and so does what it held: a
  // relaunched graph with no negative wired must not inherit the last
  // run's negative prompt.
  _cfg_in.reset();
  _prompt_in.reset();
  _batch = false;
  _batch_checked = false;
  _allow_empty = false;
  _prompt.clear();
  _negative_in.reset();
  _negative_prompt.clear();
  // Re-decided next launch: peers may differ.
  _unload_resolved  = false;
  // Same for the cached reference images: a latched input is not read
  // again, so a relaunch would never consume the new reference and would
  // re-encode the previous run's picture instead.
  for (int i = 0; i < kRefPorts; ++i) {
    _ref_port[i] = RefImage{};
    _ref_port_in[i].reset();
  }
  _ref_list.clear();
  _ref_list_in.reset();
  _ref_rgb.clear();
  _ref_rgb_h.clear();
  _ref_rgb_w.clear();
  _n_ref = 0;

}

// The encoder and DiT directories this stage's model resolves to.
//
// Shared by both planning passes so they cannot disagree about which
// checkpoint is being talked about: the declare pass puts them on the
// books and the decide pass refines one of them, keyed by path.
void
DiffusionConditionerStage::resolve_component_dirs_(std::string* enc_out,
                                                   std::string* dit_out) const
{
  namespace fs = std::filesystem;
  const std::string root = resolve_model_dir(session(), _hf_dir);
  // Boogu names its text encoder `mllm/`; every other family uses
  // text_encoder/. Detected from the filesystem rather than by parsing
  // the family, so this stays a cheap pre-init query -- and declaring a
  // directory that turns out to be empty is harmless (0 bytes).
  const std::string mllm = (fs::path(root) / "mllm").string();
  std::error_code ec;
  std::string enc = fs::exists(mllm, ec)
                        ? mllm
                        : (fs::path(root) / "text_encoder").string();
  std::string dit = (fs::path(root) / "transformer").string();
  // A Comfy-Org repack spells neither of those. Resolving both here is not
  // cosmetic: this claim is what the resource-planning phase sizes every
  // peer against, and a component that resolves to nothing is declared as
  // 0 bytes -- the silent under-count the phase exists to prevent.
  if (!fs::exists(enc, ec)) {
    const std::string e =
        genai::MiniMaxH3TextEncoder::resolve_encoder_dir(root);
    if (!e.empty() && e != root) { enc = e; }
  }
  // MAGI-2's (the base model) is found beside its transformer or in the
  // models directory.
  if (genai::magi2::is_base_root(root)) {
    genai::magi2::BaseLayout bl;
    if (genai::magi2::resolve_base_layout(root, magi2_parts_(root), &bl)) {
      enc = bl.text_encoder;
    }
  }
  // MiniMax-H3-Image's is MiniMax-H3's, outside its root -- claimed where
  // it is, or the plan counts a 62 GB encoder as nothing.
  const bool h3i_root = genai::h3i::is_root(root);
  // MiniMax-H3's named apart (`text_encoder_dir`) is claimed THERE and
  // the root's copy not at all; "" when the path holds none, which the
  // load refuses by name. Probed only when the key is set, and only on
  // an H3 root: the loader reads it nowhere else.
  const bool h3_named =
      minimax_h3_parts::text_encoder_named(_h3_parts, root) &&
      (h3i_root || [&] {
        genai::MetalMiniMaxH3Transformer::Config probe;
        return genai::MetalMiniMaxH3Transformer::config_from_json(
            root, probe, nullptr);
      }());
  if (h3_named) {
    enc = minimax_h3_parts::text_encoder_at(
        minimax_h3_parts::text_encoder_root(session(), _h3_parts, root));
    // MiniMax-H3-Image's, as its load finds it (the same resolver).
    if (h3i_root && !enc.empty()) {
      enc = minimax_h3_image_encoder_dir(session(), root,
                                         _h3_parts.text_encoder);
    }
  } else if (h3i_root) {
    const std::string e =
        minimax_h3_image_encoder_dir(session(), root, _venc_dir);
    if (!e.empty()) { enc = e; }
  }
  // And on MiniMaxAI's repository root `transformer/` is one PARTITION's
  // DiT in the diffusers naming, beside the released partitions whose
  // copy generate-video loads -- so it is named through the same resolver
  // and partition, or the plan carries a second 63 GB DiT nothing loads.
  if (!fs::exists(dit, ec) ||
      genai::minimax_h3::is_diffusers_pipeline_root(root)) {
    const std::string d = genai::MetalMiniMaxH3Transformer::resolve_dit_dir(
        root, genai::MetalMiniMaxH3Transformer::partition_of_model_type(
                  resolve_model(session(), _hf_dir).model_type));
    if (!d.empty() && d != root) { dit = d; }
  }
  // Weights named apart from the release (`encoder_dir`: a Draw Things
  // .ckpt, a directory) are what loads, so they are what is claimed.
  // VOSR's own reading of the key (a DINOv2 checkpoint) follows.
  if (!_venc_dir.empty() && !h3i_root) {
    const std::string w = resolve_model_dir(session(), _venc_dir);
    if (!w.empty() && fs::exists(w, ec)) { enc = w; }
  }
  // VOSR is the family whose ENCODER is not under `root` at all: DINOv2
  // is a separate download, so the text_encoder path above resolves to
  // nothing and the claim would be 0 bytes -- exactly the under-count
  // this function exists to prevent, and here it hides the whole
  // conditioner rather than part of it.
  {
    genai::MetalVosrTransformer::Config vc;
    if (genai::MetalVosrTransformer::read_config(root, &vc, nullptr)) {
      const std::string w = genai::MetalVosrTransformer::weights_dir(root);
      if (!w.empty()) { dit = w; }
      std::string venc = _venc_dir;
      if (venc.empty() && fs::is_directory(fs::path(root) / "dinov2", ec)) {
        venc = (fs::path(root) / "dinov2").string();
      }
      if (venc.empty()) {
        venc = resolve_model_dir(session(), "facebook/dinov2-large");
      } else {
        venc = resolve_model_dir(session(), venc);
      }
      if (!venc.empty()) { enc = venc; }
    }
  }
  if (enc_out != nullptr) { *enc_out = std::move(enc); }
  if (dit_out != nullptr) { *dit_out = std::move(dit); }
}

std::vector<ResourceClaim>
DiffusionConditionerStage::declare_resources() const
{
  if (_hf_dir.empty()) { return {}; }
  std::string enc, dit;
  resolve_component_dirs_(&enc, &dit);
  // Both, unconditionally. Whether the encoder is phase-limited is a
  // DECISION and belongs in decide_resources() below -- taken here it
  // would read a half-built picture, and a graph would size itself
  // differently depending on where the flattener put this stage.
  //
  // The encoder's FLOOR, though, is not a decision: it is a fact about
  // the checkpoint -- what it holds if it streams its layers -- and it
  // is the term that decides the peak of a generation graph, because the
  // conditioning phase carries the encoder at whatever size it is
  // counted at. A 48 GB encoder with no floor makes every such graph
  // report a requirement it does not have.
  std::vector<ResourceClaim> out;
  // MAGI-2's encoder as a pack loads resident (see init): claimed at what
  // it holds, its floor the same.
  const bool magi2_base =
      !enc.empty() &&
      genai::magi2::is_base_root(resolve_model_dir(session(), _hf_dir));
  const bool magi2_root =
      magi2_base ||
      (!enc.empty() &&
       genai::magi2::is_root(resolve_model_dir(session(), _hf_dir)));
  const std::size_t magi2_pack =
      magi2_root && magi2_encoder_packed_(enc)
          ? magi2_encoder_resident_bytes_(
                enc, encoder_config_magi2_(session(), enc).weight_prefix)
          : 0;
  if (magi2_pack > 0) {
    ResourceClaim cl = model_memory::weight_claim_streamable(
        enc, magi2_pack);
    bag::set_integer(cl.extra, model_memory::kClaimHeldBytes,
                     (std::int64_t)magi2_pack);
    out.push_back(std::move(cl));
  } else if (!enc.empty()) {
    out.push_back(model_memory::weight_claim_streamable(
        enc, genai::MiniMaxH3TextEncoder::streaming_floor_bytes(enc)));
  }
  // P-H3-Image's connector, held whole beside the encoder (f32, 256 MB)
  // -- and with it: decide_resources phases it, unload_encoder_ lets go.
  if (const std::string cd =
          genai::ph3::connector_dir(resolve_model_dir(session(), _hf_dir));
      !cd.empty()) {
    for (auto& c : model_memory::weight_claims({cd})) {
      out.push_back(std::move(c));
    }
  }
  // MiniMax-H3 KEYFRAMES on a ref_image port: the vision tower runs on
  // each before the prompt is encoded (h3_keyframes_). Its weights are
  // in the floor above; its working set is booked here, in the
  // condition phase, at the largest canvas H3 generates on (1920 x
  // 1088) -- a keyframe is put on the canvas before it arrives.
  // Pictures are encoded one at a time.
  if (!enc.empty() && h3_keyframe_wired_()) {
    genai::MetalMiniMaxH3Transformer::Config probe;
    genai::MiniMaxH3TextEncoder::Config ec;
    if (genai::MetalMiniMaxH3Transformer::config_from_json(
            resolve_model_dir(session(), _hf_dir), probe, nullptr) &&
        genai::MiniMaxH3TextEncoder::config_from_json(enc, ec, nullptr)) {
      const std::size_t vb = genai::MetalQwenVisionEncoder::
          encode_scratch_bytes(ec.vision, kH3KeyframeBookPixels);
      for (auto& c : model_memory::scratch_claims(
               "vision:" + this->id(), vb, model_memory::kPhaseCondition)) {
        out.push_back(std::move(c));
      }
    }
  }
  // MAGI-2-PREVIEW'S ENCODER RUN: a Qwen3.5-27B prefill of up to its
  // 7000-token prompt (each prompt, and the negative, one after the
  // other in one context) -- the activations of the one piece, the K/V
  // of its full-attention layers, the hybrid's recurrent state, the
  // embedded rows, and the tap with the picture's token beside it. Its
  // weights stream (the floor above) -- a pack's are held resident -- and
  // this is what it runs in, booked in the condition phase.
  if (magi2_root) {
    const genai::MetalQwenModel::Config ec =
        encoder_config_magi2_(session(), enc);
    const auto w = genai::MetalLlamaWeights::open_model(enc);
    auto* svc = session() != nullptr ? session()->services() : nullptr;
    auto* mc = svc != nullptr ? svc->metal_compute() : nullptr;
    const bool mma = mc != nullptr && mc->supports_matrix_cores();
    // MAGI-2's turn (the base model): the prompt at its cap behind the
    // rules; the preview's: its 7000 tokens.
    const std::int64_t n =
        magi2_base
            ? genai::magi2::kBaseMaxPromptTokens + kMagi2BaseTurnTokens
            : genai::magi2::kMaxTextTokens;
    const bool dense =
        w.has_value() && genai::MetalQwenModel::dense_checkpoint(
                             *w, ec.weight_prefix + "layers.");
    const std::size_t rb =
        genai::MetalQwenModel::run_bytes(ec, n, 1, /*one_pass=*/true,
                                         /*plain_mlp=*/true, mma, n,
                                         dense) +
        2 * (std::size_t)(n + 1) * (std::size_t)ec.hidden * 2;
    for (auto& c : model_memory::scratch_claims(
             "magi2-text:" + this->id(), rb,
             model_memory::kPhaseCondition)) {
      out.push_back(std::move(c));
    }
  }
  // IDEOGRAM 4.6'S ENCODER RUN: a Qwen3-VL-8B prefill of up to its
  // 2048-token prompt, the thirteen taps it returns and the stack built
  // from them -- [rows, 13 x 4096] bf16 each, 218 MB at the cap, beside
  // the prefill's own working set. The weights stream (the floor above);
  // this is what the encode runs in, booked in the condition phase.
  if (!dit.empty() && !enc.empty() && family_(dit) == "ideogram46") {
    const genai::MetalQwenModel::Config ec = encoder_config_ideogram46_(enc);
    const auto w = genai::MetalLlamaWeights::open_model(enc);
    auto* svc = session() != nullptr ? session()->services() : nullptr;
    auto* mc = svc != nullptr ? svc->metal_compute() : nullptr;
    const bool mma = mc != nullptr && mc->supports_matrix_cores();
    const std::int64_t n = genai::ideogram46::kMaxTextTokens;
    const bool dense =
        w.has_value() && genai::MetalQwenModel::dense_checkpoint(
                             *w, ec.weight_prefix + "layers.");
    const std::size_t row = (std::size_t)ec.hidden * 2;
    const std::size_t rb =
        genai::MetalQwenModel::run_bytes(ec, n, 1, /*one_pass=*/true,
                                         /*plain_mlp=*/true, mma, n,
                                         dense) +
        (std::size_t)n * row +                                  // embeds
        2 * (std::size_t)genai::ideogram46::kNumTaps * n * row; // taps, out
    for (auto& c : model_memory::scratch_claims(
             "ideogram46-text:" + this->id(), rb,
             model_memory::kPhaseCondition)) {
      out.push_back(std::move(c));
    }
  }
  // NOT THE DiT. The stage that loads it declares the one it loads --
  // generate-image's `dit_dir`, generate-video's partition -- and naming
  // the release's `transformer/` here as well put a DiT nothing loads in
  // the plan whenever the graph loads another (a quantized pack, a Draw
  // Things .ckpt): 13.6 GB of bf16 beside a 4 GB w4 pack, MEASURED on
  // Qwen-Image-2.1. Every sizing below asks the manager, which holds the
  // generator's declaration by then.
  (void)dit;
  return out;
}

StageMemory
DiffusionConditionerStage::declare_memory() const
{
  StageMemory m;
  if (_hf_dir.empty()) { return m; }
  std::string enc, dit;
  resolve_component_dirs_(&enc, &dit);
  if (enc.empty()) { return m; }
  // MAGI-2's encoder as a pack: resident, at what it holds.
  const std::size_t magi2_pack =
      (genai::magi2::is_root(resolve_model_dir(session(), _hf_dir)) ||
       genai::magi2::is_base_root(resolve_model_dir(session(), _hf_dir))) &&
              magi2_encoder_packed_(enc)
          ? magi2_encoder_resident_bytes_(
                enc, encoder_config_magi2_(session(), enc).weight_prefix)
          : 0;
  m.hold(enc,
         magi2_pack > 0 ? magi2_pack : model_memory::dir_weights_bytes(enc),
         magi2_pack > 0
             ? magi2_pack
             : genai::MiniMaxH3TextEncoder::streaming_floor_bytes(enc),
         // `destroy` only, for the reason decide_resources gives.
         _unload_cfg == model_memory::UnloadPolicy::kDestroy,
         _unload_cfg == model_memory::UnloadPolicy::kAuto);
  // The conditioning it emits is deliberately NOT declared here.
  //
  // Its shape is built per beat from the prompt -- rows are tokens, and
  // an image reference adds its own -- so there is no honest plan-time
  // figure, and it is ~10 MB at any plausible caption length against a
  // peak measured in gigabytes. Declaring a guess would put a number in
  // the plan that nothing checks; leaving it out leaves the plan short
  // by an amount smaller than its own rounding. The revise path is
  // where this belongs once declare_memory has one.
  return m;
}

bool
DiffusionConditionerStage::h3_keyframe_wired_() const
{
  for (unsigned p : {3u, 4u}) {
    if (iport_edges().size() > p && iport_edges()[p].v != nullptr) {
      return true;
    }
  }
  return false;
}

std::vector<ResourceClaim>
DiffusionConditionerStage::decide_resources() const
{
  if (_hf_dir.empty()) { return {}; }
  std::string enc, dit;
  resolve_component_dirs_(&enc, &dit);
  if (enc.empty()) { return {}; }

  // The ENCODER is claimed for the CONDITION phase when this stage will
  // certainly let go of it, and left persistent when it might not.
  //
  // Why it has to be said in the PLAN rather than at unload time: a DiT
  // takes its block-streaming decision, which is irreversible, on the
  // first conditioning beat. That is after this stage has produced its
  // output and before it has dropped the encoder, so an announcement at
  // unload arrives one decision too late. MEASURED on a 64 GB box with
  // the bf16 MiniMax-H3: the DiT streamed against a footprint of 57 GB,
  // of which 20 GB was an encoder that no longer existed by the first
  // denoise step, and the verdict turned on 1 GB.
  //
  // ONLY `destroy` counts, and `auto` only when it will resolve to
  // destroy. `park` releases NOTHING here: park_weights() walks a weight
  // set's CACHED entries, and every text encoder in this stage reads
  // uncached into the model's own members -- so it parks 0 bytes and the
  // encoder stays entirely resident. A peer that subtracted it would be
  // short by the encoder's whole size and would preload into a box that
  // cannot hold it.
  //
  // bounded() is unphased on purpose, and by this point it is also
  // COMPLETE: every stage has declared, and no refinement from this pass
  // has been applied yet, so every stage deciding gets the same answer.
  const bool releases =
      _unload_cfg == model_memory::UnloadPolicy::kDestroy ||
      (_unload_cfg == model_memory::UnloadPolicy::kAuto &&
       model_memory::bounded(session(), {enc}, model_memory::kHeadroom));
  if (!releases) { return {}; }
  std::vector<std::string> dirs{enc};
  // P-H3-Image's connector goes with the encoder that holds it.
  if (const std::string cd =
          genai::ph3::connector_dir(resolve_model_dir(session(), _hf_dir));
      !cd.empty()) {
    dirs.push_back(cd);
  }
  return model_memory::weight_claims_in_phase(
      dirs, model_memory::kPhaseCondition);
}

Job
DiffusionConditionerStage::initialize(RuntimeContext& ctx)
{
  // If a previous run left the weights UNLOADED (the idle-unload
  // policy drops them between beats), let this launch load them again:
  // ensure_loaded_'s once-only guard is per-Stage, not per-launch, so
  // without this the stage stays inert for the whole run. When the
  // weights are still held we deliberately leave the guard set --
  // reloading on top of a resident copy is exactly what doubles peak
  // memory.
  if (!_encoder) {
    _load_attempted = false;
    _unloaded       = false;
  }

  // Defer the encoder load when a model-select source feeds the model iport
  // (its beat only arrives after the init barrier, in process()). Otherwise
  // load now from the config hf_dir, as before.
  const bool model_from_iport =
      ctx.num_iports() > kModelPort && ctx.iport_connected(kModelPort);
  if (!model_from_iport) { ensure_loaded_(); }
  co_return;
}

// Re-seed the grounded-encode parameters for the family that is now
// resident and overlay whatever the config beat set. Both directions of
// one question, run on every change to either, because a config beat and
// a model reference arrive on different ports and either can be first.
void
DiffusionConditionerStage::apply_model_config_()
{
  // The FAMILY's numbers first, ALWAYS -- not merged onto whatever was
  // there. A previous family's bounds surviving a checkpoint change is
  // the failure this ordering exists to prevent, and it would be
  // invisible: the encode succeeds either way, just at a resolution the
  // model was not trained against.
  _ground = genai::GroundedEncodeParams::for_family(_family);
  // ...then a REGISTERED family's own numbers, which the table above
  // cannot hold because they arrived with the plugin. Applied over the
  // table's defaults rather than instead of them, so a profile that
  // states only a long edge keeps sensible bounds for the rest.
  if (_profile != nullptr) {
    namespace c_ = genai::cond;
    _ground.long_edge =
        (int)c_::integer(_profile, c_::kGroundedLongEdge, _ground.long_edge);
    _ground.min_pixels = (std::size_t)c_::integer(
        _profile, c_::kGroundedMinPixels, (long long)_ground.min_pixels);
    _ground.max_pixels = (std::size_t)c_::integer(
        _profile, c_::kGroundedMaxPixels, (long long)_ground.max_pixels);
  }
  const std::string want = model_config::family_of(_model_cfg);
  // WAIT until the family is settled before calling a beat a mismatch.
  //
  // A config beat and a model reference arrive on different ports and
  // either can be first, so this runs once with `_family` still at its
  // default -- and warning then reports a mismatch against a family
  // nothing has chosen. The beat is re-applied when the checkpoint is
  // resolved, which is where a REAL mismatch is worth saying.
  if (!want.empty() && want != _family && !_family_settled) { return; }
  if (!want.empty() && want != _family) {
    session()->warn(fmt(
        "DiffusionConditionerStage('{}'): the model_config beat is for the "
        "'{}' family but the resident checkpoint is '{}'; IGNORING it and "
        "using the family's own numbers. Wire the config stage that matches "
        "the checkpoint", this->id(), want, _family));
    return;
  }
  std::string perr;
  _ground.merge_flex(_model_cfg, &perr);
  if (!perr.empty() && !_model_cfg.is_null()) {
    session()->warn(fmt("DiffusionConditionerStage('{}'): model_config: {}",
                        this->id(), perr));
  }
}

void
DiffusionConditionerStage::ensure_loaded_()
{
  if (_load_attempted) { return; }   // idempotent: load at most once
  _load_attempted = true;
  if (_hf_dir.empty()) {
    session()->error(fmt("DiffusionConditionerStage('{}'): no model -- set "
        "config.hf_dir or wire a model-select source to the model iport; "
        "inert", this->id()));
    return;
  }
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) {
    session()->error(fmt(
        "DiffusionConditionerStage('{}'): no metal-compute backend; inert",
        this->id()));
    return;
  }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  // FLUX.3 in BFL's own single-file layout has no transformer/ to name
  // its family, so family_() would answer "krea2" and the prompt would
  // be encoded as Krea-2's. Refused by name instead.
  if (genai::flux3::is_bfl_root_layout(root)) {
    session()->error(fmt("DiffusionConditionerStage('{}'): {}; inert",
                         this->id(),
                         genai::flux3::bfl_root_layout_message(root)));
    return;
  }
  // What the models DB recorded, for the registry probe below. It is the
  // only thing that can identify a bare weights directory, and it is
  // read here rather than there so the lookup happens once.
  _model_type = resolve_model(session(), _hf_dir).model_type;
  _family = family_((std::filesystem::path(root) / "transformer").string());
  _qie_t2i = (_family == "qwen-image-edit")
             && qwen_image_is_t2i_(root, _model_type);
  // Seeded here and again below: the H3 probe can still change the
  // family, and `_ground` has to describe whichever one wins.
  apply_model_config_();
  // `transformer/` is the DIFFUSERS spelling, and MiniMax-H3 also ships as
  // a Comfy-Org repack whose DiT is one .safetensors under
  // `diffusion_models/` (or, after model-quantize, a directory checkpoint
  // there). On such a root the read above finds nothing and falls through
  // to the "krea2" default, which then looks for a Qwen3-VL 4B that is not
  // there. Ask H3's own reader, which resolves every layout and refuses a
  // checkpoint that is not H3.
  if (_family != "minimax-h3") {
    genai::MetalMiniMaxH3Transformer::Config probe;
    if (genai::MetalMiniMaxH3Transformer::config_from_json(root, probe,
                                                           nullptr)) {
      _family = "minimax-h3";
      apply_model_config_();
    }
  }
  // P-H3-Image, by its manifest: an H3 image model whose root may carry
  // no DiT at all (FL2VA and PrunaAI's adapter run in its place), and
  // whose stock Qwen3-VL-4B encoder the "krea2" default would load and
  // condition with Krea-2's recipe -- where it conditions through the
  // connector beside it (MiniMaxH3TextEncoder::Config::taps).
  if (_family != "minimax-h3" && genai::ph3::is_root(root)) {
    _family = "minimax-h3";
    apply_model_config_();
  }
  // VOSR, on the same terms: it ships no diffusers tree at all -- an
  // args.json beside a `checkpoints/` directory -- so nothing above can
  // see it, and its own reader is the only thing that can. It refuses a
  // checkpoint that is not the one-step VOSR 2.0, which matters here
  // more than usual: the multi-step and 0.5B variants would load
  // through the same names and compute the wrong answer.
  if (_family == "krea2") {
    genai::MetalVosrTransformer::Config vprobe;
    if (genai::MetalVosrTransformer::read_config(root, &vprobe, nullptr)) {
      _family = "vosr";
      _dino_size = vprobe.dinov2_size;
      apply_model_config_();
    }
  }
  // A REGISTERED family, asked LAST and only when everything above fell
  // through to the "krea2" default.
  //
  // Two things make this the right place for it. A checkpoint whose
  // `_class_name` the chain above READ has answered for itself, and an
  // out-of-tree family must not be able to take it away. And the
  // fall-through is the case that needs help: a family published as a
  // single file, or as a ComfyUI repack, has no transformer config at
  // all -- so the only thing that can identify it is the family that
  // knows how to read it, which is exactly what `claims` is.
  //
  // Asked with `root` rather than the transformer path because a
  // family's `claims` looks at the checkpoint the way it is published,
  // which for most new models is not a diffusers subdirectory.
  if (_family == "krea2") {
    const std::string mt = _model_type;
    std::string tag;
    if (genai::ImageModelFamily* f =
            genai::ImageModelRegistry::get().claim_for(session(), root, mt)) {
      tag = std::string(f->tag());
    } else if (genai::VideoModelFamily* v =
                   genai::VideoModelRegistry::get().claim_for(session(), root,
                                                              mt)) {
      tag = std::string(v->tag());
    }
    if (!tag.empty()) {
      _family = tag;
      session()->log_debug(fmt(
          "DiffusionConditionerStage('{}'): '{}' has no readable transformer "
          "config; the registered '{}' family claimed it", this->id(), root,
          _family));
      apply_model_config_();
    }
  }
  // A TRANSFORMER CLASS NOTHING HERE KNOWS, and no registered family
  // claimed it. Refused rather than conditioned: the fall-through is
  // "krea2", whose encoder is a Qwen3-VL several other families share,
  // so an unknown checkpoint would LOAD and be conditioned with Krea-2's
  // 12-tap stack and system prompt -- a different model at full cost.
  // The usual cause is a family that lives in a plugin nobody loaded.
  if (_family == "krea2") {
    const std::string cls = transformer_class_(
        (std::filesystem::path(root) / "transformer").string());
    if (!cls.empty() && cls != "Krea2Transformer2DModel") {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): '{}' is a '{}' checkpoint, which "
          "no built-in family conditions and no loaded plugin claims -- load "
          "the plugin that provides it (vpipe --plugin <path>). The stage is "
          "inert rather than conditioning it as a different model",
          this->id(), root, cls));
      return;
    }
  }
  // The family's own conditioning profile, if a plugin registered one.
  // Null for every built-in family, which is what the host's own
  // defaults below serve. See generative-models/conditioner-profile.h.
  _family_settled = true;
  _profile = genai::cond::find(_family);
  // ...and its content screen, if its model family provides one. Built-in
  // families never do; a registered family hands it out by extension id.
  // See generative-models/content-screen.h.
  _screen = nullptr;
  if (genai::ImageModelFamily* f =
          genai::ImageModelRegistry::get().find(_family)) {
    _screen = static_cast<genai::screen::ContentScreen*>(
        f->query_extension(genai::screen::kExtension));
  } else if (genai::VideoModelFamily* v =
                 genai::VideoModelRegistry::get().find(_family)) {
    _screen = static_cast<genai::screen::ContentScreen*>(
        v->query_extension(genai::screen::kExtension));
  }
  if (_screen != nullptr) {
    session()->log_normal(fmt(
        "DiffusionConditionerStage('{}'): the '{}' family screens every "
        "prompt with its own content policy", this->id(), _family));
  }
  if (_profile != nullptr) {
    // WHAT THIS HOST DOES NOT IMPLEMENT, said once and out loud.
    //
    // The bag is open by design, so a profile can legitimately carry a
    // key this build has never heard of -- that costs nothing, and
    // ignoring it is correct. What is NOT correct is silently ignoring a
    // key it does know and cannot honour: a family that asked for a
    // multi-layer tap and got the last hidden state is conditioned on
    // the wrong tensor, and nothing downstream can tell.
    namespace c_ = genai::cond;
    const std::string kind = c_::text(_profile, c_::kEncoderKind, "qwen3-vl");
    if (kind != "qwen3-vl") {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): the '{}' profile asks for a '{}' "
          "encoder, which the profile path does not drive -- running the "
          "Qwen3-VL path. A family needing another encoder ships its own "
          "conditioner stage", this->id(), _family, kind));
    }
    const std::string tap = c_::text(_profile, c_::kHiddenTap, "last");
    if (tap != "last") {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): the '{}' profile asks for a '{}' "
          "hidden tap; the profile path taps the LAST hidden state only, so "
          "the conditioning would come from the wrong layer",
          this->id(), _family, tap));
    }
    const std::string pos = c_::text(_profile, c_::kPositions, "sequential");
    if (pos != "sequential") {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): the '{}' profile asks for '{}' "
          "positions; the profile path runs plain sequential ones",
          this->id(), _family, pos));
    }
  }
  // Boogu names its text encoder `mllm/` (it is a full multimodal LLM, not a
  // text_encoder in the diffusers sense); every other family uses
  // text_encoder/.
  {
    // A profile names its own subdirectory; Boogu says "mllm" and
    // everything else "text_encoder".
    const std::string sub =
        _profile != nullptr
            ? genai::cond::text(_profile, genai::cond::kEncoderSubdir,
                                "text_encoder")
            : (_family == "boogu-image" ? "mllm" : "text_encoder");
    _enc_dir = (std::filesystem::path(root) / sub).string();
    // ...and a ComfyUI repack spells it PLURAL, with one freely-named
    // file inside. Probed rather than configured because the two
    // spellings are the same component, and a family should not have to
    // know which packing an operator fetched.
    std::error_code sec;
    if (!std::filesystem::is_directory(_enc_dir, sec)) {
      const std::filesystem::path alt =
          std::filesystem::path(root) / (sub + "s");
      if (std::filesystem::is_directory(alt, sec)) {
        _enc_dir = alt.string();
      }
    }
  }
  // MiniMax-H3-Image's encoder is MiniMax-H3's, outside its repository
  // (minimax-h3-image-host.h): `encoder_dir` names WHERE it is, config,
  // tokenizer and weights alike, rather than weights apart.
  const bool h3i_root = genai::h3i::is_root(root);
  // MiniMax-H3's parts from folders of their own (minimax-h3-parts.h):
  // a text_encoder_dir that holds no encoder is refused here, never
  // answered from the root's copy.
  if (_family == "minimax-h3") {
    const std::string bad = minimax_h3_parts::problem(
        session(), _h3_parts, root, minimax_h3_parts::kTextEncoder);
    if (!bad.empty()) {
      session()->error(fmt("DiffusionConditionerStage('{}'): {}; inert",
                           this->id(), bad));
      return;
    }
    if (const std::string n = minimax_h3_parts::passed_over(_h3_parts, root);
        !n.empty()) {
      session()->log_debug(fmt("DiffusionConditionerStage('{}'): {}",
                               this->id(), n));
    }
  }
  if (_family == "minimax-h3" && h3i_root) {
    // `text_encoder_dir` names it as `encoder_dir` does here, and wins.
    const std::string enc = minimax_h3_image_encoder_dir(
        session(), root,
        _h3_parts.text_encoder.empty() ? _venc_dir : _h3_parts.text_encoder);
    if (enc.empty()) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): MiniMax-H3-Image conditions on "
          "MiniMax-H3's text encoder, which '{}' does not carry and no "
          "local copy answers for: fetch MiniMaxAI/MiniMax-H3-text-encoder "
          "(or MiniMax-H3 itself), or name its text_encoder/ in "
          "text_encoder_dir or encoder_dir; inert", this->id(), root));
      return;
    }
    _enc_dir = enc;
  } else if (_family == "minimax-h3") {
    // `text_encoders/` on a repack, `text_encoder/` on a diffusers tree,
    // and a directory checkpoint in either once quantized -- one resolver
    // for all of them. Over the root, or over `text_encoder_dir` when it
    // names the encoder apart (checked above to hold one).
    const std::string from =
        minimax_h3_parts::text_encoder_root(session(), _h3_parts, root);
    const std::string enc =
        genai::MiniMaxH3TextEncoder::resolve_encoder_dir(from);
    if (!enc.empty() && enc != root) { _enc_dir = enc; }
  }
  // MAGI-2 (the base model): its encoder is Qwen3.5-27B, beside the
  // transformer's directory or in the models directory
  // (magi2::resolve_base_layout); a tokenizer alone does not count.
  if (_family == "magi2-base") {
    genai::magi2::BaseLayout bl;
    const genai::magi2::BaseParts given = magi2_parts_(root);
    if (!given.text_encoder.empty() &&
        (!genai::magi2::resolve_base_layout(root, given, &bl) ||
         bl.text_encoder.empty())) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): text_encoder_dir '{}' holds no "
          "Qwen3.5-27B (a folder with model.safetensors.index.json); "
          "inert", this->id(), given.text_encoder));
      return;
    }
    if (!genai::magi2::resolve_base_layout(root, given, &bl) ||
        bl.text_encoder.empty()) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): MAGI-2 conditions on "
          "Qwen3.5-27B, which is neither beside '{}' (text_encoder/) nor "
          "in the models directory (Qwen/Qwen3.5-27B, with its weights); "
          "fetch it or name its folder in text_encoder_dir; inert",
          this->id(), root));
      return;
    }
    _enc_dir = bl.text_encoder;
  }
  // The config and tokenizer are the release's; the WEIGHTS may be named
  // apart (`encoder_dir`) -- a Draw Things .ckpt, presented under the
  // release's names by MetalLlamaWeights. Not VOSR's, whose encoder_dir
  // is a whole DINOv2 checkpoint and is resolved below.
  _enc_cfg_dir = _enc_dir;
  if (!_venc_dir.empty() && _family != "vosr" &&
      !(_family == "minimax-h3" && h3i_root)) {
    const std::string w = resolve_model_dir(session(), _venc_dir);
    std::error_code wec;
    if (w.empty() || !std::filesystem::exists(w, wec)) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): encoder_dir '{}' is neither a "
          "registered model nor a file or directory; inert", this->id(),
          _venc_dir));
      return;
    }
    _enc_dir = w;
    session()->info(fmt(
        "DiffusionConditionerStage('{}'): the text encoder's weights from "
        "'{}', its config and tokenizer from '{}'", this->id(), _enc_dir,
        _enc_cfg_dir));
  }
  // NOTE: the encoder's phase claim is made in declare_resources(),
  // which is where it belongs and where the planning phase can see it.
  // It used to be repeated here as well, because declare_resources()
  // returned nothing for a graph whose `hf_dir` arrives on the model
  // iport from `model-select` -- which is how the shipped pipelines are
  // written. Stage::apply_constant now delivers that choice before
  // planning, so the declaration is real and this second site is gone.
  // Do not restore it: two places stating one intent means only one of
  // them is exercised by any given graph shape.

  // ---- VOSR: a vision tower and nothing else --------------------------
  //
  // Short-circuits everything below. There is no prompt on this path, so
  // there is no tokenizer to load and no text encoder to configure --
  // the conditioning IS the DINOv2 feature grid, and the blocks of the
  // restorer cross-attend to it exactly where another family's blocks
  // cross-attend to text.
  if (_family == "vosr") {
    if (!load_dinov2_(mc, root)) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): DINOv2 load failed; inert",
          this->id()));
      return;
    }
    _root_dir  = root;
    _enc_dir   = _venc_dir;
    _enc_cfg_dir = _venc_dir;
    // The DiT is the generator's declaration, which the manager holds.
    _peer_dirs = {_venc_dir};
    session()->info(fmt(
        "DiffusionConditionerStage('{}'): family vosr encoder (DINOv2 "
        "ViT-L/14 at {}px, layer {}), hidden {} -- vision only, no prompt",
        this->id(), _dino_size, _dinov2->config().out_layer, _enc_hidden));
    return;
  }

  namespace fs = std::filesystem;
  std::string tok_path = (fs::path(root) / "tokenizer" / "tokenizer.json").string();
  if (!fs::exists(tok_path)) {
    tok_path = (fs::path(root) / "processor" / "tokenizer.json").string();
  }
  if (!fs::exists(tok_path)) {
    // A checkpoint may ship no separate tokenizer/ or processor/ dir --
    // a Qwen3-VL text encoder keeps its tokenizer and processor configs
    // beside the weights.
    tok_path = (fs::path(_enc_cfg_dir) / "tokenizer.json").string();
  }
  _tokenizer = genai::Tokenizer::from_huggingface_json(tok_path, session());
  if (!_tokenizer) {
    session()->error(fmt(
        "DiffusionConditionerStage('{}'): tokenizer load failed: {}; inert",
        this->id(), tok_path));
    return;
  }
  if (!load_encoder_(mc)) {
    session()->error(fmt(
        "DiffusionConditionerStage('{}'): encoder/embeds load failed; inert",
        this->id()));
    return;
  }
  session()->info(fmt(
      "DiffusionConditionerStage('{}'): family {} encoder ({}), hidden {}",
      this->id(), _family,
      _family == "flux2" ? "Qwen3 dense"
      : _family == "flux3" ? "Qwen3-VL, 8 taps"
      : _family == "fibo2" ? "Qwen3-VL, 15 taps in 6 bundles"
      : _family == "ideogram46" ? "Qwen3-VL, 13 raw layer outputs"
      : _family == "qwen-image-edit" ? "Qwen2.5-VL"
      : _family == "boogu-image" ? "Qwen3-VL (mllm)"
      : _family == "wan" ? "umT5-XXL"
      : _family == "z-image" ? "Qwen3 dense"
      : _family == "moss-image" ? "Qwen3.5 hybrid, final norm"
      : _family == "magi2" ? "Qwen3.5 hybrid, hidden_states[-3]"
      : _family == "magi2-base"
          ? "Qwen3.5 hybrid, hidden_states[-3], the prompt's rows"
      : _family == "minimax-h3"
          ? (_h3_enc && _h3_enc->has_connector()
                 ? "Qwen3-VL, 5 taps through P-H3-Image's connector"
                 : "Qwen3-VL-32B (layer-50 tap)")
          : "Qwen3-VL",
      _enc_hidden));

  // The component dirs the idle-unload decision sizes against. The
  // DECISION itself is deferred to the first process() -- see
  // resolve_unload_policy_().
  _root_dir  = root;
  // Only the encoder. The DiT is counted from its generator's own
  // declaration, which the manager holds by now -- weight_footprint()
  // adds a named directory only when nothing declared it, so naming the
  // release's `transformer/` here was a no-op when the generator loads
  // it and a second, phantom DiT whenever the generator loads another
  // (`dit_dir`: a quantized pack, a Draw Things .ckpt).
  _peer_dirs = {_enc_dir};
}

// Decided at the FIRST process(), not at load, because process() runs
// strictly after the init barrier -- by which point every stage in the
// graph has finished loading. Two things are only true then:
//
//   * every peer's weights exist, so nothing is missed. Declarations
//     (Stage::declare_resources) already cover peers this stage cannot see
//     from its own config, but a declaration is an ESTIMATE from the
//     files on disk.
//   * what each model is really holding is authoritative, and is often
//     far less. A streaming DiT holds only its pinned prefix, so sizing
//     against its full on-disk bytes would drop this stage's encoder
//     after every prompt to make room for weights that were never
//     resident.
//
// Unlike block streaming this decision is cheap to defer: it is a
// per-beat behaviour flag, not a constructor argument, so getting it
// right on the first beat costs nothing.
void
DiffusionConditionerStage::resolve_unload_policy_()
{
  if (_unload_resolved) { return; }
  _unload_resolved = true;
  switch (_unload_cfg) {
    case model_memory::UnloadPolicy::kDestroy:
    case model_memory::UnloadPolicy::kPark:
    case model_memory::UnloadPolicy::kKeep:
      _idle_action = _unload_cfg;
      break;
    default: {
      // Two independent reasons to let go, and they want DIFFERENT
      // answers.
      //
      // A peer that decided to stream is the harder of the two. It is
      // already paying per-step disk reads for want of RAM, and the
      // only thing that gives it room deterministically is DESTROYING
      // this encoder: parked bytes are still held bytes as far as
      // weight_footprint() and the manager's accounting are concerned,
      // and they only come back to the box if the kernel gets round to
      // reclaiming them. A DiT that has to decide, this step, whether to
      // keep a block cannot wait on that.
      //
      // Absent a streaming peer, the box is merely tight-ish, and PARK
      // is the better trade: the second prompt reuses the encoder for
      // free if the pages survived, and the kernel takes them if
      // something genuinely needs the RAM. Keeping it pinned is the one
      // answer that is never right here -- unreclaimable read-only
      // weights just push the pressure onto the compressor, which pays
      // to put them back.
      const bool streaming = model_memory::peer_streams(session());
      const bool tight     = model_memory::bounded(session(), _peer_dirs,
                                                   model_memory::kHeadroom);
      _idle_action = streaming ? model_memory::UnloadPolicy::kDestroy
                   : tight     ? model_memory::UnloadPolicy::kDestroy
                               : model_memory::UnloadPolicy::kPark;
      break;
    }
  }
  session()->log_debug(fmt(
      "DiffusionConditionerStage('{}'): encoder + DiT footprint {} MB + {} MB "
      "headroom vs {} MB RAM, a peer streams={}, unload_when_idle={} -> {}",
      this->id(),
      model_memory::weight_footprint(session(), _peer_dirs) >> 20,
      model_memory::kHeadroom >> 20, model_memory::phys_ram() >> 20,
      model_memory::peer_streams(session()) ? "yes" : "no",
      model_memory::unload_policy_name(_unload_cfg),
      model_memory::unload_policy_name(_idle_action)));
  if (_idle_action == model_memory::UnloadPolicy::kDestroy) {
    session()->info(fmt(
        "DiffusionConditionerStage('{}'): memory-bounded -- the encoder is "
        "dropped after each conditioning and reloaded on the next prompt",
        this->id()));
  } else if (_idle_action == model_memory::UnloadPolicy::kPark) {
    session()->info(fmt(
        "DiffusionConditionerStage('{}'): the encoder is parked after each "
        "conditioning -- reclaimable if the box needs the RAM, and reused "
        "without a reload if it does not", this->id()));
  }
}

// Park rather than destroy: the weights go purgeable and the next
// prompt reactivates them, re-reading from disk only if the kernel
// actually took the pages.
//
// Parking walks the weight SET's cached tensors, so what this reports
// is a property of the loader, not of the box: a model that reads its
// weights uncached (every LM does -- see WeightSet::read) holds them in
// its own members, which the registry cannot see, and parks 0. That is
// logged rather than hidden, because a park that frees nothing looks
// exactly like a park that worked until someone measures the box.
void
DiffusionConditionerStage::park_encoder_()
{
  if (_enc_dir.empty()) { return; }
  auto* mgr = session()->services()->generative_model_manager();
  if (mgr == nullptr) { return; }
  // THE BORROW HAS TO END FIRST, and that is why this drops the models
  // rather than parking around them. The manager owns the checkpoint and
  // refuses to park one anything is still borrowing -- it cannot know a
  // live model is idle, and a park under one hands its reader pages the
  // kernel may discard. This stage parking its own encoder while holding
  // it was exactly that case: the embedding table is a cached tensor,
  // held here across the park and read on the next prompt.
  //
  // So `park` and `destroy` differ in what the MANAGER does with the
  // bytes, not in what this stage does with its models. Both let go;
  // park keeps them (purgeable, reactivated on the next read), destroy
  // hands them back.
  unload_encoder_();
  const std::size_t got = mgr->park_weights(_enc_dir);
  session()->log_debug(fmt(
      "DiffusionConditionerStage('{}'): parked {} MB of the encoder{}",
      this->id(), got >> 20,
      got == 0 ? " -- nothing parkable; its loader reads uncached, so the "
                 "bytes live in the model, not the weight set"
               : ""));
}

void
DiffusionConditionerStage::release_encoder_when_idle_()
{
  switch (_idle_action) {
    case model_memory::UnloadPolicy::kDestroy: unload_encoder_(); break;
    case model_memory::UnloadPolicy::kPark:    park_encoder_();   break;
    default: break;                            // kKeep: hold it pinned
  }
}

void
DiffusionConditionerStage::unload_encoder_()
{
  if (!_encoder && !_umt5 && !_h3_enc && !_dinov2) { return; }
  // Kept warm rather than let go, where it may be (keep_loaded).
  keep_encoder_warm_();
  // Everything weight-sized: the LM (or the wan family's umT5 tower),
  // either vision tower, and the embedding table. The tokenizer stays
  // (kilobytes, and it is pure CPU state).
  // SETTLED when the policy is `auto`. The manager owns the checkpoint,
  // so dropping these models only ends this stage's borrow; what the
  // call does is ask for it to be settled now -- parked if nobody else
  // is borrowing it, left alone if someone is. The order against the
  // resets below no longer matters (it did when the manager's reference
  // was weak and there was nothing left to pool afterwards).
  //
  // The encoder is the checkpoint a relaunch most wants back -- it is
  // the largest thing this graph loads and is dropped after every
  // conditioning by design. `destroy` is the caller asking for the bytes
  // now, so it keeps dropping them.
  _encoder.reset();
  _umt5.reset();
  _h3_enc.reset();
  _dinov2.reset();
  _vision.reset();
  _vision3.reset();
  _embed = metal_compute::SharedBuffer{};
  _ds_feats.clear();
  // AND THE BORROW ITSELF. Keeping `_enc_ws` across an unload used to be
  // harmless bookkeeping; with the manager owning the checkpoint it is
  // the difference between released and not, because a set this stage
  // still holds is one the manager will not park or drop. It is
  // reopened by load_encoder_() on the next prompt, which is where it
  // came from.
  _enc_ws.reset();
  _unloaded = true;
  // SETTLE IT NOW rather than at whatever unrelated moment the manager
  // is next doing work. `destroy` is the caller asking for the bytes
  // back, which parking does not do; anything else keeps the checkpoint
  // for the next prompt, purgeable.
  // P-H3-Image's connector is the encoder's (its set went with _h3_enc),
  // so it is settled, revised and released with it.
  const std::string conn =
      genai::ph3::connector_dir(resolve_model_dir(session(), _hf_dir));
  if (!_enc_dir.empty()) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      for (const std::string& d : {_enc_dir, conn}) {
        if (d.empty()) { continue; }
        if (_unload_cfg == model_memory::UnloadPolicy::kDestroy) {
          mgr->drop_weights(d);
        } else {
          mgr->pool_weights(d);
        }
      }
    }
  }

  // SAY SO to the manager, which is what makes this a memory decision
  // rather than a private one.
  //
  // A declaration PERSISTS for the run at max(held, estimate) -- on
  // purpose, so a peer never sizes against weights that are merely
  // between uses. Destroying is the case that rule cannot see: the bytes
  // are gone and will not come back until the next prompt, but the claim
  // still reads as this stage's full encoder, and every peer sizing
  // after this point adds it.
  //
  // That matters most for the one decision that cannot be revisited. A
  // DiT takes its block-streaming decision at construction, on the first
  // conditioning beat -- i.e. strictly AFTER this -- and it counts the
  // encoder as a coexisting peer. So an encoder this stage has already
  // released can push a DiT into streaming for RAM that is free, and
  // nothing later can undo it. Revising to 0 is how the encoder stops
  // being the DiT's constraint. Reloading needs no matching call: it
  // opens the weight set again, and the manager counts what it holds.
  if (!_enc_dir.empty() && session() != nullptr &&
      session()->services() != nullptr) {
    auto* mgr = session()->services()->generative_model_manager();
    if (mgr != nullptr) {
      mgr->revise_declaration(_enc_dir, 0);
      // And redeem the promise the phase claim made. A claim whose
      // release never arrives is warned about at the end of the run --
      // see GenerativeModelManager::clear_declarations -- because a DiT
      // has already spent an irreversible decision on it.
      mgr->note_phase_released(_enc_dir);
      if (!conn.empty()) {
        mgr->revise_declaration(conn, 0);
        mgr->note_phase_released(conn);
      }
    }
  }
  session()->log_debug(fmt(
      "DiffusionConditionerStage('{}'): encoder unloaded (idle), declaration "
      "revised to 0", this->id()));
}

bool
DiffusionConditionerStage::reload_encoder_()
{
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  if (mc == nullptr || _enc_dir.empty()) { return false; }
  if (_family == "vosr") {
    if (!load_dinov2_(mc, _root_dir)) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): DINOv2 reload failed: {}",
          this->id(), _enc_dir));
      return false;
    }
    _unloaded = false;
    return true;
  }
  if (!load_encoder_(mc)) {
    session()->error(fmt(
        "DiffusionConditionerStage('{}'): encoder reload failed: {}",
        this->id(), _enc_dir));
    return false;
  }
  _unloaded = false;
  session()->log_debug(fmt(
      "DiffusionConditionerStage('{}'): encoder reloaded for a new prompt",
      this->id()));
  return true;
}

// True for the families whose conditioning is a SINGLE tap
// [n_real, hidden] (bf16), as opposed to krea2's 12-tap stack or flux2's
// 3-tap concat. WHICH tap is per family and not implied by being here:
// most take the post-final-norm last hidden, Qwen-Image-2.1 takes the
// last layer un-normed, and Z-Image takes the SECOND to last.
//
// A family conditioned through its PROFILE is single-tap too: the profile
// path taps the last hidden state only (see conditioner-profile.h).
static bool
single_tap_(const std::string& family, const FlexData* profile)
{
  return profile != nullptr || family == "qwen-image-edit" ||
         family == "boogu-image" || family == "wan" ||
         family == "minimax-h3" || family == "qwen-image-21" ||
         family == "z-image" || family == "moss-image" ||
         family == "magi2" || family == "magi2-base";
}

// MAGI-2's references for the text encoder (magi2-references.h): every
// visual group prepared as Qwen3.5's processor would and run through the
// vision tower (loaded at the first reference, kept with the encoder).
bool
DiffusionConditionerStage::magi2_references_(
    metal_compute::MetalCompute* mc,
    std::vector<genai::magi2::BaseReference>* refs,
    std::vector<genai::MetalQwenVisionEncoder::Result>* vis) const
{
  namespace R = genai::magi2::refs;
  using K = genai::magi2::BaseReference::Kind;
  if (_magi2_groups.is_null()) { return true; }
  const FFmpegLibraries* libs = session()->services()->ffmpeg_libraries();
  std::vector<R::Group> groups;
  std::string err;
  if (!R::parse_groups(libs, _magi2_groups, &groups, &err)) {
    session()->warn(fmt("DiffusionConditionerStage('{}'): {}", this->id(),
                        err));
    return false;
  }
  if (groups.empty()) { return true; }
  if (!_vision3) {
    genai::ModelLoader loader(session());
    const auto mcfg = loader.load_config(_enc_cfg_dir);
    if (!mcfg.has_value()) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): MAGI-2's text "
                          "encoder config did not parse; references need "
                          "its vision tower", this->id()));
      return false;
    }
    auto vcfg = genai::MetalQwenVisionEncoder::config_from(*mcfg);
    vcfg.weight_prefix = "model.visual.";
    vcfg.use_bf16 = true;    // the release runs the encoder bf16
    _vision3 = genai::MetalQwenVisionEncoder::load(_enc_dir, mc, vcfg);
    if (!_vision3) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): MAGI-2's "
                          "vision tower failed to load", this->id()));
      return false;
    }
    _vision3->set_session(session());
  }
  const auto& vc = _vision3->config();
  const int factor = vc.patch_size * vc.spatial_merge;
  vis->resize(groups.size());
  for (std::size_t i = 0; i < groups.size(); ++i) {
    const R::Group& g = groups[i];
    genai::magi2::BaseReference b;
    if (g.image.empty() && g.video.empty()) {
      b.kind = K::kAudio;
      refs->push_back(b);
      continue;
    }
    std::vector<std::uint8_t> rgb;
    int H = 0, W = 0, F = 1;
    double fps = 0.0;
    const bool ok =
        !g.image.empty()
            ? R::qwen_image(libs, g.image, factor, vc.min_pixels,
                            vc.max_pixels, &rgb, &H, &W, &err)
            : R::qwen_video_frames(libs, g.video, factor, vc.temporal_patch,
                                   vc.video_min_pixels, vc.video_max_pixels,
                                   &rgb, &F, &H, &W, &fps, &err);
    if (!ok) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): reference {}: "
                          "{}", this->id(), i + 1, err));
      return false;
    }
    auto r = !g.image.empty() ? _vision3->encode(rgb.data(), H, W)
                              : _vision3->encode_video(rgb.data(), F, H, W);
    if (r.n_tokens <= 0) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): reference {} "
                          "failed in the vision tower", this->id(), i + 1));
      return false;
    }
    b.kind = !g.image.empty() ? K::kImage : K::kVideo;
    b.mh = r.grid_h / vc.spatial_merge;     // the patches' grid, merged
    b.mw = r.grid_w / vc.spatial_merge;
    b.cells = r.grid_t;
    if (b.kind == K::kVideo) {
      b.cell_seconds = genai::magi2::base_cell_seconds(F, fps);
    }
    (*vis)[i] = std::move(r);
    refs->push_back(b);
  }
  return true;
}

SharedBuffer
DiffusionConditionerStage::vision_tokens_(metal_compute::MetalCompute* mc,
                                          int& n_img) const
{
  n_img = 0;
  _img_n = 0;
  _img_mh.assign((std::size_t)std::max(_n_ref, 0), 0);
  _img_mw.assign((std::size_t)std::max(_n_ref, 0), 0);
  _img_tok.assign((std::size_t)std::max(_n_ref, 0), 0);
  if (_n_ref <= 0 || _ref_rgb.empty() || _ref_rgb[0].empty()) { return {}; }

  // Qwen-Image-Edit: Qwen2.5-VL tower -> bf16 [n_img_total, 3584]. QIE-2511 is
  // a MULTI-reference edit model, so every wired picture is encoded and the
  // rows are CONCATENATED in prompt order; encode_ then splices them over the
  // pad rows of the per-reference "Picture N: " blocks in that same order.
  // (Qwen2.5-VL has no deepstack, so multi-reference needs nothing else here.)
  if (_family == "qwen-image-edit") {
    if (!_vision) {
      genai::MetalQwen25Vision::Config vcfg;
      _vision = genai::MetalQwen25Vision::load(_enc_ws, mc, vcfg);
      if (!_vision) {
        session()->warn(fmt("DiffusionConditionerStage('{}'): vision tower load "
                            "failed; text-only conditioning", this->id()));
        return {};
      }
    }
    std::vector<SharedBuffer> per;
    int total = 0;
    const int mm = _vision->config().merge;
    for (int i = 0; i < _n_ref; ++i) {
      int vgh = 0, vgw = 0;
      // Qwen2.5-VL takes the pixel budget directly and smart-resizes from
      // it, so this family has no separate long-edge cap. A budget of 0
      // would mean "no image at all" rather than "unbounded", so the
      // family's own number stands in -- 0 here is a config mistake, not
      // a mode.
      const std::size_t budget = _ground.pixel_budget > 0
                                     ? _ground.pixel_budget
                                     : (std::size_t)384 * 384;
      SharedBuffer vt = _vision->encode_rgb(_ref_rgb[i].data(), _ref_rgb_h[i],
                                            _ref_rgb_w[i], budget, vgh, vgw);
      if (vt.empty()) { return {}; }
      const int tok = (vgh / mm) * (vgw / mm);
      _img_mh[i] = vgh / mm; _img_mw[i] = vgw / mm; _img_tok[i] = tok;
      total += tok;
      per.push_back(std::move(vt));
      session()->info(fmt(
          "DiffusionConditionerStage('{}'): reference {} -> {} vision tokens "
          "(grid {}x{})", this->id(), i, tok, vgh, vgw));
    }
    _img_n = (int)per.size();
    n_img = total;
    if (per.size() == 1) { return std::move(per[0]); }
    SharedBuffer all =
        mc->make_shared_buffer((std::size_t)total * _enc_hidden * 2);
    if (all.empty()) { return {}; }
    std::size_t off = 0;
    for (int i = 0; i < _img_n; ++i) {
      const std::size_t nb = (std::size_t)_img_tok[i] * _enc_hidden * 2;
      std::memcpy(static_cast<std::uint8_t*>(all.contents()) + off,
                  per[(std::size_t)i].contents(), nb);
      off += nb;
    }
    return all;
  }

  // Krea-2 edit (identity-edit LoRA): Qwen3-VL tower -> f16 [n_img, 2560]. The
  // instruction is encoded WITH the source image (training-matched grounded
  // encode); the raw source RGB comes through the ref_image iport. The 315
  // visual.* tower tensors ship inside text_encoder/, so it loads from _enc_dir.
  // A profile family rides the SAME Qwen3-VL tower + deepstack path as
  // krea2; only the checkpoint prefix ("model.visual." vs "visual."), the
  // conditioning long-edge cap and the processor's min_pixels differ.
  if (_family == "krea2" || _family == "boogu-image" ||
      _family == "qwen-image-21" || _family == "fibo2" ||
      _profile != nullptr) {
    // Boogu's mllm is a wrapped checkpoint ("model.visual.") with a bf16
    // pipeline dtype and preprocessor bounds (shortest_edge 65536), and
    // its pipeline caps the VLM conditioning image at 384x384 pixels -- so
    // it takes the same branch.
    // Whether the tower's tensors carry the
    // Qwen3VLForConditionalGeneration wrapper ("model.visual.") or sit
    // bare ("visual."). Boogu's mllm is wrapped; a registered family
    // says so in its profile.
    const bool wrapped =
        _family == "boogu-image" || _family == "qwen-image-21" ||
        _family == "fibo2" ||
        (_profile != nullptr &&
         genai::cond::text(_profile, genai::cond::kVisionPrefix,
                           "visual.") == "model.visual.");
    if (!_vision3) {
      genai::ModelLoader loader(session());
      const auto mcfg = loader.load_config(_enc_cfg_dir);
      if (!mcfg.has_value()) {
        session()->warn(fmt("DiffusionConditionerStage('{}'): Qwen3-VL config "
                            "parse failed; text-only conditioning", this->id()));
        return {};
      }
      auto vcfg = genai::MetalQwenVisionEncoder::config_from(*mcfg);
      vcfg.weight_prefix = wrapped ? "model.visual." : "visual.";
      // A wrapped checkpoint's pipeline casts its whole text encoder -- the
      // Qwen3-VL tower included -- to bf16, so the conditioning it was
      // tuned against carries bf16 tower numerics. Match that here. (f16
      // is the more ACCURATE tower, ~3x closer to an fp32 oracle; this is
      // fidelity to the reference, which is what the goldens measure and
      // what the DiT was trained alongside.) Krea-2 stays f16 -- its own
      // verified state.
      vcfg.use_bf16 = wrapped;
      // The processor bounds, from the model layer rather than from
      // literals here. `min_pixels` is what makes a small or very wide
      // reference get UPSCALED before patching: past ~2.25:1 aspect a
      // 384-capped image falls under a 65536 min_pixels and the Qwen
      // default of 3136 would silently skip that upscale. 0 means the
      // family did not set one, so the tower's CLASSIC default stands --
      // not the encoder checkpoint's processor bounds config_from now
      // reads (16.7 MP on a Qwen3-VL repo): a family's grounding was
      // verified at the bounds its profile names, and one that names none
      // (Krea-2's edit) at 3136 .. 1003520.
      const genai::MetalQwenVisionEncoder::Config classic;
      vcfg.min_pixels = _ground.min_pixels > 0 ? (int)_ground.min_pixels
                                               : classic.min_pixels;
      vcfg.max_pixels = _ground.max_pixels > 0 ? (int)_ground.max_pixels
                                               : classic.max_pixels;
      // Qwen3-VL normalizes images to [-1,1] (mean/std 0.5), NOT the OpenAI-CLIP
      // defaults the loader assumes when the repo ships no preprocessor_config.
      // With CLIP normalization the vision tokens -- hence the grounded image
      // conditioning -- are wrong, and the edit mis-targets (removes the
      // foreground subject instead of the background). Qwen3-VL's official
      // preprocessor_config uses 0.5/0.5.
      for (int i = 0; i < 3; ++i) {
        vcfg.image_mean[i] = 0.5f;
        vcfg.image_std[i] = 0.5f;
      }
      _vision3 = genai::MetalQwenVisionEncoder::load(_enc_dir, mc, vcfg);
      if (!_vision3) {
        session()->warn(fmt("DiffusionConditionerStage('{}'): Qwen3-VL vision "
                            "tower load failed; text-only conditioning",
                            this->id()));
        return {};
      }
      _vision3->set_session(session());
    }
    // Krea-2 is single-reference by design (the ComfyUI-Krea2Edit node takes
    // one source image); the others encode every wired picture.
    const int use_refs = (_family == "krea2") ? 1 : _n_ref;
    if (_family == "krea2" && _n_ref > 1) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): Krea-2 grounded encode is "
          "single-reference; ignoring {} extra reference image(s)",
          this->id(), _n_ref - 1));
    }
    std::vector<SharedBuffer> per_emb;
    std::vector<std::vector<SharedBuffer>> per_ds;
    int total = 0;
    for (int ri = 0; ri < use_refs; ++ri) {
    std::vector<std::uint8_t> capped;
    int rh = _ref_rgb_h[ri], rw = _ref_rgb_w[ri];
    // A family may cap the VL conditioning image's long edge well below
    // the output (a profile's `grounded_long_edge`, e.g. 384, from its
    // training preprocessing); the VAE reference path keeps the full
    // target resolution. krea2's grounding node uses 768.
    // The GEOMETRY comes from the model layer (_ground); the FILTER and
    // the alignment stay per-family code. That split is deliberate: a
    // bound is a number someone might reasonably tune for a fine-tune,
    // while "LANCZOS, floor-aligned to 16" is Boogu's algorithm, and
    // matching the filter matters as much as the geometry -- a box
    // average leaves the image-row conditioning ~3x further from the
    // reference after LM amplification.
    if (_family == "boogu-image") {
      cap_longest_side_(_ref_rgb[ri].data(), _ref_rgb_h[ri], _ref_rgb_w[ri],
                        _ground.long_edge, capped, &rh, &rw,
                        _ground.pixel_budget, 16, /*lanczos=*/true);
    } else if (_family == "fibo2") {
      // Pillow's thumbnail: Qwen3-VL sees each picture to edit at most
      // `long_edge` (768) a side, bicubic -- BriaFibo2ImageProcessor's
      // `text_encoder_image.thumbnail(...)`. The VAE takes the full crop.
      pil_thumbnail_(_ref_rgb[ri].data(), _ref_rgb_h[ri], _ref_rgb_w[ri],
                     _ground.long_edge, capped, &rh, &rw);
    } else if (_family == "qwen-image-21") {
      // LANCZOS (diffusers' VaeImageProcessor.resize defaults to it) and
      // aligned to 32, which is what calculate_dimensions rounds to.
      // The alignment is load-bearing rather than tidy: the same pixels
      // go to the VAE, and the DiT requires the tower's merged grid to
      // be exactly half the VAE's latent grid.
      cap_longest_side_(_ref_rgb[ri].data(), _ref_rgb_h[ri], _ref_rgb_w[ri],
                        _ground.long_edge, capped, &rh, &rw,
                        _ground.pixel_budget, 32, /*lanczos=*/true);
    } else {
      cap_longest_side_(_ref_rgb[ri].data(), _ref_rgb_h[ri], _ref_rgb_w[ri],
                        _ground.long_edge, capped, &rh, &rw,
                        _ground.pixel_budget);
    }
    const std::uint8_t* rgb = capped.empty() ? _ref_rgb[ri].data()
                                             : capped.data();
    auto r = _vision3->encode(rgb, rh, rw);
    if (r.embeddings.empty() || r.n_tokens <= 0) { return {}; }
    // Per-reference merged grid (mh, mw) for the 2-D mROPE band. The encoder
    // returns the PATCH grid; the LM tokens are the S x S-merged set in merger
    // (row-major mh x mw) order.
    const int S = _vision3->config().spatial_merge > 0
                      ? _vision3->config().spatial_merge : 2;
    _img_mh[ri] = r.grid_h / S;
    _img_mw[ri] = r.grid_w / S;
    _img_tok[ri] = r.n_tokens;
    total += r.n_tokens;
    // Deepstack features (f16 [n_img, EH]) -> bf16 (the encoder residual dtype),
    // for injection into the text encoder at layers 0.. (see encode_).
    std::vector<SharedBuffer> ds_this;
    for (auto& df : r.deepstack) {
      if (df.empty()) { continue; }
      const std::size_t ne = (std::size_t)r.n_tokens * _enc_hidden;
      SharedBuffer b = mc->make_shared_buffer(ne * 2);
      if (b.empty()) { _ds_feats.clear(); break; }
      // The tower's element type is its own business (bf16 for a wrapped
      // checkpoint, f16 for Krea-2); the encoder residual is bf16 either
      // way. When they
      // already agree this is a straight copy.
      const auto* s = static_cast<const std::uint16_t*>(df.contents());
      auto* d = static_cast<std::uint16_t*>(b.contents());
      if (_vision3->is_bf16()) {
        std::memcpy(d, s, ne * 2);
      } else {
        for (std::size_t i = 0; i < ne; ++i) {
          _Float16 h; std::memcpy(&h, &s[i], 2);
          d[i] = f32_to_bf16_((float)h);
        }
      }
      ds_this.push_back(std::move(b));
    }
    session()->info(fmt(
        "DiffusionConditionerStage('{}'): reference {} -> {} vision tokens "
        "(grid {}x{}), {} deepstack", this->id(), ri, r.n_tokens,
        r.grid_h, r.grid_w, ds_this.size()));
    per_emb.push_back(std::move(r.embeddings));
    per_ds.push_back(std::move(ds_this));
    }   // for ri
    _img_n = (int)per_emb.size();
    if (_img_n == 0) { return {}; }
    n_img = total;
    // Concatenate the references' tower rows (and each deepstack level) in
    // prompt order; encode_ splices them over the pad rows in the same order,
    // and the deepstack Segs address the per-reference runs.
    const bool bf = _vision3->is_bf16();
    _ds_feats.clear();
    const std::size_t nlev = per_ds.empty() ? 0 : per_ds[0].size();
    for (std::size_t l = 0; l < nlev; ++l) {
      SharedBuffer b =
          mc->make_shared_buffer((std::size_t)total * _enc_hidden * 2);
      if (b.empty()) { _ds_feats.clear(); break; }
      std::size_t off = 0;
      bool ok = true;
      for (int i = 0; i < _img_n; ++i) {
        if (l >= per_ds[(std::size_t)i].size()) { ok = false; break; }
        const std::size_t nb = (std::size_t)_img_tok[i] * _enc_hidden * 2;
        std::memcpy(static_cast<std::uint8_t*>(b.contents()) + off,
                    per_ds[(std::size_t)i][l].contents(), nb);
        off += nb;
      }
      if (!ok) { _ds_feats.clear(); break; }
      _ds_feats.push_back(std::move(b));
    }
    if (_img_n == 1) { return std::move(per_emb[0]); }
    const std::size_t esz = bf ? 2u : 2u;   // both f16 and bf16 are 2 bytes
    SharedBuffer all =
        mc->make_shared_buffer((std::size_t)total * _enc_hidden * esz);
    if (all.empty()) { return {}; }
    std::size_t off = 0;
    for (int i = 0; i < _img_n; ++i) {
      const std::size_t nb = (std::size_t)_img_tok[i] * _enc_hidden * esz;
      std::memcpy(static_cast<std::uint8_t*>(all.contents()) + off,
                  per_emb[(std::size_t)i].contents(), nb);
      off += nb;
    }
    return all;
  }

  return {};   // flux2 etc.: text-only
}

bool
DiffusionConditionerStage::qi21_ids_(const std::string& text, int nref,
                                     std::vector<std::int32_t>* ids,
                                     int* drop) const
{
  // An EMPTY prompt is read as one space, as the reference reads it --
  // the case a grounded negative of no instruction lands in.
  const std::string tmpl =
      genai::qi21::prompt_template(nref, text.empty() ? " " : text);
  *ids = encode_with_specials_(*_tokenizer, tmpl);
  if (ids->empty()) { return false; }
  // How many leading tokens the reference drops. It derives the count
  // by tokenizing the SYSTEM TURN ALONE rather than hardcoding it, so
  // that it tracks the template; this does the same, against the same
  // prefix string, rather than assuming a number.
  const std::vector<std::int32_t> sys_ids =
      encode_with_specials_(*_tokenizer, genai::qi21::system_prefix());
  *drop = (int)sys_ids.size();
  if (*drop <= 0 || *drop >= (int)ids->size()) {
    session()->warn(fmt(
        "DiffusionConditionerStage('{}'): the system prefix tokenized to "
        "{} of {} tokens, which cannot be right; dropping beat",
        this->id(), *drop, (int)ids->size()));
    return false;
  }
  return true;
}

SharedBuffer
DiffusionConditionerStage::embed_rows_(
    const std::vector<std::int32_t>& ids) const
{
  auto* mc = session()->services()->metal_compute();
  const int EH = _enc_hidden;
  const int n = (int)ids.size();
  SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
  if (x.empty()) { return {}; }
  const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
  auto* xb = static_cast<std::uint8_t*>(x.contents());
  const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
  for (int i = 0; i < n; ++i) {
    const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
    if (id >= vocab) { return {}; }
    std::memcpy(xb + (std::size_t)i * EH * 2, tbl + (std::size_t)id * EH * 2,
                (std::size_t)EH * 2);
  }
  return x;
}

FlexData
DiffusionConditionerStage::qi21_sideband_(
    const std::vector<std::uint8_t>& slots, int nref,
    const std::vector<int>& grid_h, const std::vector<int>& grid_w)
{
  FlexData sb = FlexData::make_object();
  auto o = sb.as_object();
  FlexData sl = FlexData::make_array();
  {
    auto a = sl.as_array();
    for (std::uint8_t v : slots) {
      a.push_back(FlexData::make_int(v != 0 ? 1 : 0));
    }
  }
  o.insert_or_assign(genai::cond_sideband::kImgSlots, std::move(sl));
  // Per reference, the DiT's LATENT grid -- twice the tower's merged
  // grid, because one slot is a 2x2 group of latent tokens.
  FlexData gh = FlexData::make_array(), gw = FlexData::make_array();
  {
    auto ah = gh.as_array();
    auto aw = gw.as_array();
    for (int i = 0; i < nref && i < (int)grid_h.size(); ++i) {
      ah.push_back(FlexData::make_int(grid_h[(std::size_t)i]));
      aw.push_back(FlexData::make_int(grid_w[(std::size_t)i]));
    }
  }
  o.insert_or_assign(genai::cond_sideband::kRefGridH, std::move(gh));
  o.insert_or_assign(genai::cond_sideband::kRefGridW, std::move(gw));
  return sb;
}

FlexData
DiffusionConditionerStage::qi21_beat_sideband_(int rows) const
{
  if (_family != "qwen-image-21" || (int)_qi21_slots.size() != rows) {
    return FlexData{};
  }
  return qi21_sideband_(_qi21_slots, _qi21_nref, _qi21_grid_h, _qi21_grid_w);
}

bool
DiffusionConditionerStage::batchable_() const
{
  // Text-only Qwen-Image-2.1 on an encoder that streams its layers: the
  // case where one prompt at a time re-reads the whole stack per prompt.
  // A resident encoder gains nothing from it.
  return _batch && _family == "qwen-image-21" && _encoder != nullptr &&
         _encoder->streaming_layers() && _ref_rgb.empty() &&
         _negative_prompt.empty() && !_grounded_negative;
}

SharedBuffer
DiffusionConditionerStage::h3_keyframes_(const std::string& text,
                                         int* n_tokens,
                                         std::string* err) const
{
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr || !_h3_enc) {
    if (err != nullptr) { *err = "no encoder"; }
    return {};
  }
  // The tower over the encoder's own checkpoint, loaded at the first
  // keyframe (a text-only graph never builds it) and dropped with the
  // encoder. Its weights are inside the encoder's streaming floor --
  // everything outside the decoder layers -- so the claim already holds
  // them.
  if (!_vision3) {
    std::string verr;
    _vision3 = genai::MiniMaxH3TextEncoder::load_vision(_enc_cfg_dir, mc,
                                                        _h3_enc_cfg, &verr);
    if (!_vision3) {
      if (err != nullptr) {
        *err = "the vision tower failed to load (" + verr +
               "); the keyframes cannot be shown to the conditioner";
      }
      return {};
    }
    _vision3->set_session(session());
  }
  // The pictures as the graph sized them (on the canvas, as the
  // references resize their keyframes before the processor), at the
  // processor's own bounds.
  std::vector<genai::MetalQwenVisionEncoder::Result> res((std::size_t)_n_ref);
  for (int i = 0; i < _n_ref; ++i) {
    res[(std::size_t)i] = _vision3->encode(_ref_rgb[(std::size_t)i].data(),
                                           _ref_rgb_h[(std::size_t)i],
                                           _ref_rgb_w[(std::size_t)i]);
    if (res[(std::size_t)i].embeddings.empty()) {
      if (err != nullptr) {
        *err = "the vision tower produced nothing for keyframe " +
               std::to_string(i + 1);
      }
      return {};
    }
  }
  std::vector<genai::MiniMaxH3TextEncoder::Reference> refs;
  refs.reserve(res.size());
  for (const auto& r : res) {
    genai::MiniMaxH3TextEncoder::Reference p;
    p.kind = genai::MiniMaxH3TextEncoder::Reference::Kind::kImage;
    p.vision = &r;
    refs.push_back(std::move(p));
  }
  SharedBuffer h = _h3_enc->encode_references(refs, text, &_h3_tags,
                                              n_tokens, err);
  int vis = 0;
  for (int t : _h3_tags) { vis += t != genai::minimax_h3::kTextTag; }
  session()->info(fmt(
      "DiffusionConditionerStage('{}'): MiniMax-H3 presentation -- {} "
      "keyframe{} shown to the conditioner (\"<Picture i>: \" + {} vision "
      "rows) ahead of the prompt, {} rows in all", this->id(), _n_ref,
      _n_ref == 1 ? "" : "s", vis, n_tokens != nullptr ? *n_tokens : 0));
  return h;
}

SharedBuffer
DiffusionConditionerStage::encode_(const std::string& text, const char* which,
                                   int& n_real_out,
                                   const SharedBuffer& vtok, int n_img,
                                   bool as_given) const
{
  auto* mc = session()->services()->metal_compute();
  const int EH = _enc_hidden;
  (void)mc;

  if (_family == "wan") {
    // Wan tokenizes to a FIXED 512-token window and pads with the T5 pad
    // token, and the encoder zeroes every row past the real tokens -- so
    // what the DiT cross-attends to beyond the prompt is zero, not the
    // encoder's opinion of padding. That zero tail is part of the
    // conditioning contract (see MetalUmt5Encoder::encode), which is why
    // the full 512 rows are emitted rather than only the real ones.
    if (!_umt5) { return {}; }
    // The reference cleans the prompt before tokenizing (diffusers
    // WanPipeline.prompt_clean, and transformers' own T5 preprocessing
    // does the same): every whitespace run collapses to one space and
    // the ends are stripped. Not cosmetic -- a trailing space becomes a
    // real extra token and a tab or newline becomes UNKNOWN, since the
    // metaspace substitution only knows about ' '.
    auto ids = _tokenizer->encode(genai::Tokenizer::whitespace_clean(text));
    const std::int32_t eos = _tokenizer->special_token_id("</s>");
    if (eos >= 0) { ids.push_back(eos); }
    const int kWanMaxSeq = 512;
    if ((int)ids.size() > kWanMaxSeq) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): {} prompt is {} tokens; Wan's "
          "text window is {} -- truncating", this->id(), which, ids.size(),
          kWanMaxSeq));
      ids.resize((std::size_t)kWanMaxSeq);
    }
    const int n_real = (int)ids.size();
    std::int32_t pad = _tokenizer->special_token_id("<pad>");
    if (pad < 0) { pad = 0; }
    ids.resize((std::size_t)kWanMaxSeq, pad);
    n_real_out = kWanMaxSeq;
    std::string eerr;
    SharedBuffer h = _umt5->encode(ids, n_real, &eerr);
    if (h.empty()) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): umT5 {} encode: {}",
                          this->id(), which, eerr));
    }
    return h;
  }

  if (_family == "minimax-h3") {
    // VERBATIM: no chat template, no BOS/EOS, no padding to a window.
    // Every other family here wraps the prompt in something, so the
    // wrong default is a live hazard rather than a hypothetical one --
    // and a template's tokens would land in the conditioning as real
    // rows the DiT attends to.
    if (!_h3_enc) { return {}; }
    int n = 0;
    std::string eerr;
    _h3_tags.clear();
    // KEYFRAMES on the ref_image ports: FL2VA's presentation shows each
    // to Qwen3-VL ahead of the prompt -- diffusers' FL2VA text encoder
    // and ComfyUI's tokenize(prompt, images=...) both do. Without a
    // picture the presentation is the prompt alone, as before.
    SharedBuffer h = _n_ref > 0 ? h3_keyframes_(text, &n, &eerr)
                                : _h3_enc->encode(text, &n, &eerr);
    if (h.empty()) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): MiniMax-H3 {} "
                          "encode: {}", this->id(), which, eerr));
      return h;
    }
    n_real_out = n;
    return h;
  }

  if (_family == "flux3") {
    // BFL's TextEncoder.encode, which diffusers' pipeline reproduces: a
    // bare user turn with the generation prompt -- no system message and
    // no <think> block (Qwen3-VL-Instruct's template has none) -- right-
    // padded with <|endoftext|> to a multiple of 80.
    const std::string tmpl = std::string("<|im_start|>user\n") + text +
                             "<|im_end|>\n<|im_start|>assistant\n";
    auto ids = encode_with_specials_(*_tokenizer, tmpl);
    if (ids.empty()) { return {}; }
    const int max_tokens = flux3_max_tokens_(_root_dir);
    // truncation=True keeps the FIRST max_length tokens.
    if ((int)ids.size() > max_tokens) { ids.resize((std::size_t)max_tokens); }
    const int real_n = (int)ids.size();
    const int n = std::min(
        (real_n + kFlux3PadMultiple - 1) / kFlux3PadMultiple *
            kFlux3PadMultiple,
        max_tokens);
    {
      std::int32_t pad = _tokenizer->special_token_id("<|endoftext|>");
      if (pad < 0) { pad = 151643; }
      ids.resize((std::size_t)n, pad);
    }
    SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (x.empty()) { return {}; }
    const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
    auto* xb = static_cast<std::uint8_t*>(x.contents());
    const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
    for (int i = 0; i < n; ++i) {
      const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
      if (id >= vocab) { return {}; }
      std::memcpy(xb + (std::size_t)i * EH * 2,
                  tbl + (std::size_t)id * EH * 2, (std::size_t)EH * 2);
    }
    // THE PAD ROWS SIT AT POSITION 1, not at their row: the reference
    // forms its positions as cumsum(mask) - 1 with the pads filled with 1.
    // With all three mRoPE axes equal, Qwen3-VL's interleaved sections
    // reduce to plain RoPE at that position.
    std::vector<std::int32_t> pos((std::size_t)3 * n);
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < n; ++i) {
        pos[(std::size_t)a * n + i] = i < real_n ? i : 1;
      }
    }
    std::vector<int> taps_l;
    for (int k : kFlux3Taps) { taps_l.push_back(k - 1); }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    // key_valid_len = real_n: HF's attention_mask over a right-padded
    // prompt. A real row attends causally; a pad row attends to the real
    // rows ONLY -- not to itself or another pad -- which, with every pad
    // at the same position on the same token, makes all of them equal.
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = _encoder->forward_embeddings_taps_mrope(cid, x, n, pos, taps_l,
                                                     real_n);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    // [tap][row][hidden] -> [row][tap * hidden + h], bf16 as it came.
    const int NT = (int)taps_l.size();
    SharedBuffer ctxb =
        mc->make_shared_buffer((std::size_t)n * NT * EH * 2);
    if (ctxb.empty()) { return {}; }
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    auto* cp = static_cast<std::uint16_t*>(ctxb.contents());
    for (int p = 0; p < n; ++p) {
      for (int j = 0; j < NT; ++j) {
        std::memcpy(cp + ((std::size_t)p * NT + j) * EH,
                    tp + ((std::size_t)j * n + p) * EH,
                    (std::size_t)EH * 2);
      }
    }
    n_real_out = n;
    session()->log_debug(fmt("DiffusionConditionerStage('{}'): [{}] flux3 -> "
                             "[{}, {}] bf16 ({} real tokens)", this->id(),
                             which, n, NT * EH, real_n));
    return ctxb;
  }

  if (_family == "flux2") {
    const int JD = 3 * EH;
    // Match diffusers Flux2Klein encode_prompt: apply_chat_template with
    // enable_thinking=False appends the Qwen3 empty thinking block after the
    // assistant turn. Omitting its 4 tokens (the causal encoder's most-
    // contextualized) drifts the conditioning -> degraded edits.
    const std::string tmpl = std::string("<|im_start|>user\n") + text +
                             "<|im_end|>\n<|im_start|>assistant\n"
                             "<think>\n\n</think>\n\n";
    auto ids = encode_with_specials_(*_tokenizer, tmpl);
    if (ids.empty()) { return {}; }
    const int real_n = (int)ids.size();   // real tokens, before padding
    // diffusers Flux2Klein tokenizes with padding="max_length", max_length=512
    // (pad id <|endoftext|>) and feeds ALL 512 Qwen3 hidden states to the DiT
    // (the DiT does NOT mask the conditioning). Under right-padding + causal
    // attention the 19 real tokens are unaffected; the padding positions carry
    // their own position-dependent hidden states that the DiT still attends to.
    // Emitting only the real tokens (the old behavior) fed the DiT a 19-token
    // conditioning where the reference feeds 512 -> a per-step attention bias
    // that compounds over the trajectory (color cast + composition drift).
    {
      const int kFluxMaxSeq = 512;
      std::int32_t pad = _tokenizer->special_token_id("<|endoftext|>");
      if (pad < 0) { pad = 151643; }
      if ((int)ids.size() > kFluxMaxSeq) { ids.resize(kFluxMaxSeq); }
      else { ids.resize(kFluxMaxSeq, pad); }
    }
    const int n = (int)ids.size();
    SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (x.empty()) { return {}; }
    const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
    auto* xb = static_cast<std::uint8_t*>(x.contents());
    const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
    for (int i = 0; i < n; ++i) {
      const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
      if (id >= vocab) { return {}; }
      std::memcpy(xb + (std::size_t)i * EH * 2, tbl + (std::size_t)id * EH * 2,
                  (std::size_t)EH * 2);
    }
    std::vector<int> taps_l; for (int k : kFluxTaps) { taps_l.push_back(k - 1); }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    // key_valid_len = real_n: the padding tokens attend ONLY to the real
    // prefix (HF attention_mask semantics), matching diffusers' 512-token
    // conditioning exactly (vs plain causal, where padding attends to padding).
    const auto _enc_t0 = std::chrono::steady_clock::now();
    // LLM-lane perf event (perf-visualizer): the DiT text-conditioning encoder
    // prefill; value = the padded conditioning length.
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = _encoder->forward_embeddings_taps(cid, x, n, taps_l, real_n);
    }
    if (std::getenv("VPIPE_COND_PROFILE")) {
      const double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - _enc_t0).count();
      session()->log_normal(fmt("DiffusionConditionerStage: encoder prefill "
                                "n={} real={} -> {:.1f} ms", n, real_n, ms));
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    // The FLUX.2 DiT consumes f16 context ([n, 3*EH]); convert bf16 taps to
    // _Float16 here (byte-identical to the old inline encode path).
    SharedBuffer ctxb = mc->make_shared_buffer((std::size_t)n * JD * 2);
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    auto* cp = static_cast<_Float16*>(ctxb.contents());
    for (int p = 0; p < n; ++p) {
      for (int j = 0; j < 3; ++j) {
        const std::size_t src = ((std::size_t)j * n + p) * EH;
        const std::size_t dst = (std::size_t)p * JD + (std::size_t)j * EH;
        for (int h = 0; h < EH; ++h) {
          cp[dst + h] = (_Float16)bf16_to_f32_(tp[src + h]);
        }
      }
    }
    n_real_out = n;
    session()->log_debug(fmt("DiffusionConditionerStage('{}'): [{}] flux2 -> "
                             "[{}, {}] f16", this->id(), which, n, JD));
    return ctxb;
  }

  if (_family == "qwen-image-edit") {
    const int TD = EH;   // 3584
    const int NL = 28;
    const bool img_aware = (n_img > 0) && !vtok.empty();
    const std::int32_t pad_id =
        img_aware ? _tokenizer->special_token_id("<|image_pad|>") : -1;
    // QIE-2511 is MULTI-reference: one "Picture N: " labelled block per wired
    // picture, each expanded to its own vision-token count.
    const int nref = (img_aware && pad_id >= 0) ? _img_n : 0;
    // WHICH template, decided by the CHECKPOINT (see qwen_image_is_t2i_)
    // and not by whether a reference is wired. QwenImageEditPlusPipeline
    // opens "Describe the key features of the input image";
    // QwenImagePipeline opens "Describe the image by detailing", which
    // kPrefix already holds for Krea-2. The edit model
    // uses its own template even when it is run text-only -- that is
    // what its text-only golden pins -- so keying this on the reference
    // would have changed an answer that is already verified. Without the
    // distinction, a text-to-image checkpoint (Qwen-Image-2512, whose
    // weights are the edit model's architecture tensor for tensor) would
    // load, run, and condition on a system prompt describing an input
    // image it was never given.
    const bool edit_tmpl = !_qie_t2i;
    // A reference wired to a text-to-image checkpoint has nowhere to go:
    // its template carries no vision block, so the tower's rows would be
    // encoded and then dropped. Said once per generation rather than
    // per encode, and said at all because the alternative is a graph
    // that looks wired and conditions as if it were not.
    if (!edit_tmpl && nref > 0 && std::strcmp(which, "prompt") == 0) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): {} reference image(s) wired to a "
          "TEXT-TO-IMAGE Qwen-Image checkpoint; ignored -- use an edit "
          "checkpoint (Qwen-Image-Edit) to condition on a picture",
          this->id(), nref));
    }
    const int drop = edit_tmpl ? kQieDropPrefix : kDropPrefix;
    std::string tmpl =
        (edit_tmpl ? std::string(kQiePrefix) + ref_blocks_(nref, "Picture")
                   : std::string(kPrefix)) +
        text + (edit_tmpl ? std::string(kQieSuffix) : std::string(kSuffix));
    std::vector<std::int32_t> ids = encode_with_specials_(*_tokenizer, tmpl);
    std::vector<std::pair<int, int>> runs;
    if (nref > 0) {
      runs = expand_pads_(ids, pad_id, _img_tok.data(), nref);
    }
    if ((int)ids.size() <= drop) { return {}; }
    const int n = (int)ids.size();
    const int n_real = n - drop;
    SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (x.empty()) { return {}; }
    {
      const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
      auto* xb = static_cast<std::uint8_t*>(x.contents());
      const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
      for (int i = 0; i < n; ++i) {
        const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
        if (id >= vocab) { return {}; }
        std::memcpy(xb + (std::size_t)i * EH * 2, tbl + (std::size_t)id * EH * 2,
                    (std::size_t)EH * 2);
      }
    }
    if (img_aware && pad_id >= 0) {
      const auto* vt = static_cast<const std::uint16_t*>(vtok.contents());
      auto* xh = static_cast<std::uint16_t*>(x.contents());
      int j = 0;
      for (int i = 0; i < n && j < n_img; ++i) {
        if (ids[(std::size_t)i] == pad_id) {
          std::memcpy(xh + (std::size_t)i * EH, vt + (std::size_t)j * EH,
                      (std::size_t)EH * 2);
          ++j;
        }
      }
    }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {   // LLM-lane perf event: DiT text-conditioning encoder prefill.
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps =
          _encoder->forward_embeddings_taps(cid, x, n, std::vector<int>{NL - 1});
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    // final-RMSNorm weight, applied on the host.
    std::vector<float> fnorm(EH, 1.0f);
    {
      if (_enc_ws) {
        // Through the set: this used to re-open (and re-parse the headers
        // of) the whole checkpoint on EVERY conditioning call to read one
        // vector. Now it is a lookup on a checkpoint already open.
        SharedBuffer nw =
            _enc_ws->tensor("model.norm.weight", mc,
                            genai::WeightSet::Residency::Copied);
        if (!nw.empty()) {
          const auto* p = static_cast<const std::uint16_t*>(nw.contents());
          for (int h = 0; h < EH; ++h) { fnorm[h] = bf16_to_f32_(p[h]); }
        }
      }
    }
    SharedBuffer txt = mc->make_shared_buffer((std::size_t)n_real * TD * 2);
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    auto* op = static_cast<std::uint16_t*>(txt.contents());
    for (int p = 0; p < n_real; ++p) {
      const auto* row = tp + (std::size_t)(p + drop) * EH;
      double ss = 0.0;
      for (int h = 0; h < EH; ++h) { const double v = bf16_to_f32_(row[h]);
                                     ss += v * v; }
      const double inv = 1.0 / std::sqrt(ss / (double)EH + 1e-6);
      for (int h = 0; h < TD; ++h) {
        op[(std::size_t)p * TD + h] =
            f32_to_bf16_((float)(bf16_to_f32_(row[h]) * inv * fnorm[h]));
      }
    }
    n_real_out = n_real;
    session()->log_debug(fmt("DiffusionConditionerStage('{}'): [{}] qie -> "
                             "[{}, {}]{}", this->id(), which, n_real, TD,
                             edit_tmpl
                                 ? (img_aware ? ", image-aware (edit template)"
                                              : " (edit template)")
                                 : " (text-to-image template)"));
    return txt;
  }

  if (_family == "boogu-image") {
    // Boogu conditioning: the mllm's LAST hidden state over the WHOLE templated
    // sequence (no prefix drop -- the DiT's context_refiner is trained on the
    // system prompt too), image-grounded when a reference is wired. The system
    // prompt itself switches on that: t2i vs ti2i, exactly as the pipeline
    // picks it by "are there input images".
    const int NL = _encoder->config().n_layers;
    const bool img_aware = (n_img > 0) && !vtok.empty();
    const std::int32_t pad_id =
        img_aware ? _tokenizer->special_token_id("<|image_pad|>") : -1;
    const bool grounded = img_aware && pad_id >= 0;
    // Boogu renders BARE back-to-back vision blocks (no "Picture N:" label) --
    // verified against the reference's own rendered template.
    const int nref = grounded ? _img_n : 0;
    const std::string tmpl =
        (grounded ? std::string(kBooguTi2i) + ref_blocks_(nref, nullptr)
                  : std::string(kBooguT2I)) +
        text + std::string(kBooguSuffix);
    std::vector<std::int32_t> ids = encode_with_specials_(*_tokenizer, tmpl);
    std::vector<std::pair<int, int>> runs;
    if (nref > 0) { runs = expand_pads_(ids, pad_id, _img_tok.data(), nref); }
    if (ids.empty()) { return {}; }
    const int n = (int)ids.size();
    SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (x.empty()) { return {}; }
    {
      const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
      auto* xb = static_cast<std::uint8_t*>(x.contents());
      const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
      for (int i = 0; i < n; ++i) {
        const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
        if (id >= vocab) { return {}; }
        std::memcpy(xb + (std::size_t)i * EH * 2, tbl + (std::size_t)id * EH * 2,
                    (std::size_t)EH * 2);
      }
    }
    // Splice the tower rows over the image_pad embeddings (the tower runs bf16
    // here, matching the encoder residual -- ask it rather than assume).
    int first_pad = -1;
    if (grounded) {
      const bool vt_bf16 = _vision3 && _vision3->is_bf16();
      const auto* vt = static_cast<const std::uint16_t*>(vtok.contents());
      auto* xh = static_cast<std::uint16_t*>(x.contents());
      int j = 0;
      for (int i = 0; i < n && j < n_img; ++i) {
        if (ids[(std::size_t)i] == pad_id) {
          if (first_pad < 0) { first_pad = i; }
          const std::uint16_t* src = vt + (std::size_t)j * EH;
          if (vt_bf16) {
            std::memcpy(xh + (std::size_t)i * EH, src, (std::size_t)EH * 2);
          } else {
            for (int h = 0; h < EH; ++h) {
              _Float16 hf; std::memcpy(&hf, &src[h], 2);
              xh[(std::size_t)i * EH + h] = f32_to_bf16_((float)hf);
            }
          }
          ++j;
        }
      }
    }
    genai::MetalQwenModel::DeepstackInject ds;
    const bool use_ds = grounded && first_pad >= 0 && !_ds_feats.empty();
    if (use_ds) {
      for (int i = 0; i < (int)_ds_feats.size(); ++i) {
        ds.feats.push_back(&_ds_feats[(std::size_t)i]);
        ds.layers.push_back(i);
      }
      ds.row0 = first_pad;
      ds.rows = n_img;
      if (runs.size() > 1) {
        // Boogu's blocks are adjacent, so one span would still cover them --
        // but be explicit rather than rely on that, since the features are
        // concatenated per reference.
        int feat = 0;
        for (const auto& rn : runs) {
          ds.segs.push_back({rn.first, rn.second, feat});
          feat += rn.second;
        }
      }
    }
    // Boogu calls the STOCK Qwen3-VL forward, so the image rows carry the
    // normal 2-D mROPE grid (t=base, h=base+row, w=base+col; text resumes at
    // base + max(mh,mw)) -- NOT a profile family's flat arange. Each
    // reference gets its OWN band.
    const bool use_mrope = grounded && !runs.empty() && img_mw_(0) > 0;
    std::vector<std::int32_t> pos;
    if (use_mrope) {
      pos = mrope_positions_(n, runs, _img_mh.data(), _img_mw.data());
    }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {   // LLM-lane perf event: DiT text-conditioning encoder prefill.
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = use_mrope
                 ? _encoder->forward_embeddings_taps_mrope(
                       cid, x, n, pos, std::vector<int>{NL - 1},
                       /*key_valid_len=*/0, use_ds ? &ds : nullptr)
                 : _encoder->forward_embeddings_taps(
                       cid, x, n, std::vector<int>{NL - 1},
                       /*key_valid_len=*/0, use_ds ? &ds : nullptr);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    // last_hidden_state is POST the model's final RMSNorm; the tap is the last
    // layer's pre-norm output, so apply it on the host.
    std::vector<float> fnorm((std::size_t)EH, 1.0f);
    {
      if (_enc_ws) {
        // Through the set: this used to re-open (and re-parse the headers
        // of) the whole checkpoint on EVERY conditioning call to read one
        // vector. Now it is a lookup on a checkpoint already open.
        SharedBuffer nw =
            _enc_ws->tensor("model.language_model.norm.weight", mc,
                            genai::WeightSet::Residency::Copied);
        if (!nw.empty()) {
          const auto* p = static_cast<const std::uint16_t*>(nw.contents());
          for (int h = 0; h < EH; ++h) { fnorm[(std::size_t)h] = bf16_to_f32_(p[h]); }
        }
      }
    }
    const float reps = _encoder->config().rms_eps;
    SharedBuffer txt = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (txt.empty()) { return {}; }
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    auto* op = static_cast<std::uint16_t*>(txt.contents());
    for (int p = 0; p < n; ++p) {
      const auto* row = tp + (std::size_t)p * EH;
      double ss = 0.0;
      for (int h = 0; h < EH; ++h) {
        const double v = bf16_to_f32_(row[h]); ss += v * v;
      }
      const double inv = 1.0 / std::sqrt(ss / (double)EH + (double)reps);
      for (int h = 0; h < EH; ++h) {
        op[(std::size_t)p * EH + h] =
            f32_to_bf16_((float)(bf16_to_f32_(row[h]) * inv * fnorm[(std::size_t)h]));
      }
    }
    n_real_out = n;   // Boogu keeps EVERY token
    session()->log_debug(fmt("DiffusionConditionerStage('{}'): [{}] boogu-image "
                             "-> [{}, {}] bf16{}", this->id(), which, n, EH,
                             grounded ? ", image-grounded (edit)" : ""));
    return txt;
  }

  if (_family == "z-image") {
    // Z-Image: HF's `hidden_states[-2]` -- the UN-NORMED output of the
    // second-to-last decoder layer.
    //
    // Two off-by-ones live in that one line and both are silent. The
    // tap the model wants is not the last hidden state, so no final
    // norm is applied here (and the last layer is never run at all --
    // the tap machinery stops after the deepest requested layer). And
    // `forward_embeddings_taps` captures the residual AFTER layer L,
    // which the reference indexes as hidden_states[L+1] -- so
    // hidden_states[-2] == hidden_states[NL-1] is layer NL-2, not
    // NL-1. Either mistake returns a plausible tensor of exactly the
    // right shape.
    //
    // There is no system prompt and nothing is dropped: the whole of
    // the rendered turn conditions the model. See z-image-layout.h.
    const int NL = _encoder->config().n_layers;
    const std::string tmpl = genai::zimage::prompt_template(text);
    std::vector<std::int32_t> ids = encode_with_specials_(*_tokenizer, tmpl);
    if (ids.empty()) { return {}; }
    if ((int)ids.size() > genai::zimage::kMaxCaptionTokens) {
      // The reference TRUNCATES here (tokenizer max_length=512), so a
      // long prompt is shortened rather than refused.
      ids.resize((std::size_t)genai::zimage::kMaxCaptionTokens);
      session()->log_normal(fmt(
          "DiffusionConditionerStage('{}'): prompt truncated to {} tokens, "
          "which is this model's limit", this->id(),
          genai::zimage::kMaxCaptionTokens));
    }
    const int n = (int)ids.size();
    SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (x.empty()) { return {}; }
    {
      const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
      auto* xb = static_cast<std::uint8_t*>(x.contents());
      const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
      for (int i = 0; i < n; ++i) {
        const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
        if (id >= vocab) { return {}; }
        std::memcpy(xb + (std::size_t)i * EH * 2,
                    tbl + (std::size_t)id * EH * 2, (std::size_t)EH * 2);
      }
    }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = _encoder->forward_embeddings_taps(
          cid, x, n, std::vector<int>{NL - 2}, /*key_valid_len=*/0, nullptr);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    n_real_out = n;
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): [{}] z-image -> [{}, {}] bf16 "
        "(tap layer {} of {}, un-normed)", this->id(), which, n, EH,
        NL - 2, NL));
    return taps;
  }

  if (_family == "magi2-base" && !_magi2_refine_encode) {
    // MAGI-2 (the release's inference/model/text_encoder.py, read): one
    // user turn -- its fixed rules, then "User Prompt:\n" and the prompt
    // tokenized apart -- through the whole stack, and the condition is
    // hidden_states[-3] (the UN-NORMED output of the third-to-last
    // layer) at the PROMPT's rows: from the token after the label's "\n"
    // to the turn's end (<|im_end|>\n in).
    // REFERENCES (R2V): each group named on the prompt object, in order
    // -- a picture or a clip shown to Qwen3.5's vision tower as its
    // processor would (a clip a block a pair of frames, each behind its
    // timestamp), a soundtrack named only -- and the turn then runs with
    // the 3-D rotary positions of get_rope_index.
    const int NL = _encoder->config().n_layers;
    std::vector<genai::magi2::BaseReference> refs;
    std::vector<genai::MetalQwenVisionEncoder::Result> vis;
    if (!magi2_references_(mc, &refs, &vis)) { return {}; }
    genai::magi2::BasePrompt bp;
    std::string perr;
    if (!genai::magi2::base_prompt(*_tokenizer, text, refs, &bp, &perr)) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): {}", this->id(),
                          perr));
      return {};
    }
    const int n = (int)bp.ids.size();
    const int p0 = bp.prompt_start;
    if (p0 <= 0 || p0 >= n) { return {}; }
    SharedBuffer x = embed_rows_(bp.ids);
    if (x.empty()) { return {}; }
    // Each cell's rows over its pads.
    for (const auto& sl : bp.slots) {
      const auto& r = vis[(std::size_t)sl.ref];
      if (r.embeddings.empty() || r.out_hidden != EH) { return {}; }
      const auto* vt = static_cast<const std::uint16_t*>(
                           r.embeddings.contents()) +
                       (std::size_t)sl.cell * sl.count * EH;
      auto* xh = static_cast<std::uint16_t*>(x.contents()) +
                 (std::size_t)sl.row0 * EH;
      if (r.is_bf16) {
        std::memcpy(xh, vt, (std::size_t)sl.count * EH * 2);
      } else {
        for (std::size_t k = 0; k < (std::size_t)sl.count * EH; ++k) {
          _Float16 hf;
          std::memcpy(&hf, &vt[k], 2);
          xh[k] = f32_to_bf16_((float)hf);
        }
      }
    }
    vis.clear();
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      const std::vector<int> tap{NL - genai::magi2::kBaseTapFromEnd};
      taps = bp.slots.empty()
                 ? _encoder->forward_embeddings_taps(cid, x, n, tap, 0,
                                                     nullptr)
                 : _encoder->forward_embeddings_taps_mrope(
                       cid, x, n, bp.positions, tap, 0, nullptr);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    const int rows = n - p0;
    SharedBuffer out = mc->make_shared_buffer((std::size_t)rows * EH * 2);
    if (out.empty()) { return {}; }
    std::memcpy(out.contents(),
                static_cast<const std::uint8_t*>(taps.contents()) +
                    (std::size_t)p0 * EH * 2,
                (std::size_t)rows * EH * 2);
    n_real_out = rows;
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): [{}] magi2-base -> [{}, {}] bf16 "
        "(of a {}-token turn; layer {} of {}, un-normed)", this->id(), which,
        rows, EH, n, NL - genai::magi2::kBaseTapFromEnd, NL));
    return out;
  }

  if (_family == "magi2" || _magi2_refine_encode) {
    // MAGI-2-preview (the release's qwen35.py and inference_engine.py,
    // read): the RAW prompt -- a JSON caption turned into its compact
    // markdown -- every CJK character its own pre-token, at most 7000
    // tokens, and the condition is hidden_states[-3]: the UN-NORMED output
    // of the third-to-last layer, every row. Image-to-video (a picture
    // wired) addresses the picture from the prompt ("...reference_layer:
    // The first frame refers to <Figure 1>") and appends its SPECIAL
    // TOKEN: the mean of the condition's rows over the tokens that overlap
    // "<Figure 1>", rounded to bf16 -- the beat's last row, which the
    // sideband counts (magi2::kFigureRows). The negative is the release's
    // fixed prompt, encoded the same way and shown no picture.
    const int NL = _encoder->config().n_layers;
    const bool figure = n_img > 0 && !as_given;
    std::string body = genai::magi2::normalize_prompt(text);
    if (figure) {
      body = genai::magi2::normalize_prompt(
          genai::magi2::with_figure_reference(text));
    }
    std::vector<std::int32_t> ids = genai::magi2::encode(*_tokenizer, body);
    if (ids.empty()) { return {}; }
    if ((int)ids.size() >= genai::magi2::kMaxTextTokens) {
      session()->log_normal(fmt(
          "DiffusionConditionerStage('{}'): prompt truncated to {} tokens, "
          "this model's limit", this->id(), genai::magi2::kMaxTextTokens));
    }
    std::vector<int> span;
    if (figure) {
      span = genai::magi2::target_span(*_tokenizer, ids, body,
                                       genai::magi2::kFigureToken);
      if (span.empty()) {
        session()->warn(fmt(
            "DiffusionConditionerStage('{}'): the prompt's \"{}\" was cut "
            "off by the {}-token limit; image-to-video needs it", this->id(),
            genai::magi2::kFigureToken, genai::magi2::kMaxTextTokens));
        return {};
      }
    }
    const int n = (int)ids.size();
    SharedBuffer x = embed_rows_(ids);
    if (x.empty()) { return {}; }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = _encoder->forward_embeddings_taps(
          cid, x, n, std::vector<int>{NL - genai::magi2::kTapFromEnd},
          /*key_valid_len=*/0, nullptr);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    if (!figure) {
      n_real_out = n;
      session()->log_debug(fmt(
          "DiffusionConditionerStage('{}'): [{}] magi2 -> [{}, {}] bf16 "
          "(layer {} of {}, un-normed)", this->id(), which, n, EH,
          NL - genai::magi2::kTapFromEnd, NL));
      return taps;
    }
    SharedBuffer out = mc->make_shared_buffer((std::size_t)(n + 1) * EH * 2);
    if (out.empty()) { return {}; }
    std::memcpy(out.contents(), taps.contents(), (std::size_t)n * EH * 2);
    {
      const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
      auto* op = static_cast<std::uint16_t*>(out.contents()) +
                 (std::size_t)n * EH;
      for (int h = 0; h < EH; ++h) {
        double acc = 0.0;
        for (int r : span) {
          acc += bf16_to_f32_(tp[(std::size_t)r * EH + h]);
        }
        op[h] = f32_to_bf16_((float)(acc / (double)span.size()));
      }
    }
    n_real_out = n + 1;
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): [{}] magi2 -> [{} + 1 special, {}] "
        "bf16 (layer {} of {}; the picture's token over {} prompt tokens)",
        this->id(), which, n, EH, NL - genai::magi2::kTapFromEnd, NL,
        span.size()));
    return out;
  }

  if (_family == "moss-image") {
    // MOSS-Image: the encoder's `last_hidden_state` -- the FINAL-NORMED
    // output of the last layer -- over the WHOLE templated turn
    //
    //   <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n
    //
    // (apply_chat_template, add_generation_prompt, enable_thinking: the
    // open <think> is part of what conditions the model). Nothing is
    // dropped, there is no system prompt, and the negative is the same
    // turn around an EMPTY prompt.
    //
    // THE FINAL NORM IS ZERO-CENTRED: Qwen3_5RMSNorm multiplies by
    // (1 + w) in f32, then rounds once. `forward_embeddings_taps`
    // returns the un-normed residual after the last layer, so it is
    // applied here.
    const int NL = _encoder->config().n_layers;
    const std::string tmpl = "<|im_start|>user\n" + text +
                             "<|im_end|>\n<|im_start|>assistant\n<think>\n";
    std::vector<std::int32_t> ids = encode_with_specials_(*_tokenizer, tmpl);
    if (ids.empty()) { return {}; }
    if ((int)ids.size() > genai::moss_image::kMaxTextTokens) {
      // The reference TRUNCATES (max_length 4096), so a long prompt is
      // shortened rather than refused.
      ids.resize((std::size_t)genai::moss_image::kMaxTextTokens);
      session()->log_normal(fmt(
          "DiffusionConditionerStage('{}'): prompt truncated to {} tokens, "
          "which is this model's limit", this->id(),
          genai::moss_image::kMaxTextTokens));
    }
    const int n = (int)ids.size();
    SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (x.empty()) { return {}; }
    {
      const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
      auto* xb = static_cast<std::uint8_t*>(x.contents());
      const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
      for (int i = 0; i < n; ++i) {
        const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
        if (id >= vocab) { return {}; }
        std::memcpy(xb + (std::size_t)i * EH * 2,
                    tbl + (std::size_t)id * EH * 2, (std::size_t)EH * 2);
      }
    }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = _encoder->forward_embeddings_taps(
          cid, x, n, std::vector<int>{NL - 1}, /*key_valid_len=*/0, nullptr);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    std::vector<float> fnorm((std::size_t)EH, 1.0f);
    if (_enc_ws) {
      SharedBuffer nw = _enc_ws->tensor("language_model.norm.weight", mc,
                                        genai::WeightSet::Residency::Copied);
      if (nw.byte_size() < (std::size_t)EH * 2) {
        session()->warn(fmt(
            "DiffusionConditionerStage('{}'): no language_model.norm.weight "
            "in '{}' -- MOSS-Image conditions on the final-normed state",
            this->id(), _enc_dir));
        return {};
      }
      const auto* p = static_cast<const std::uint16_t*>(nw.contents());
      for (int h = 0; h < EH; ++h) {
        fnorm[(std::size_t)h] = 1.0f + bf16_to_f32_(p[h]);
      }
    }
    const double eps = (double)_encoder->config().rms_eps;
    SharedBuffer txt = mc->make_shared_buffer((std::size_t)n * EH * 2);
    if (txt.empty()) { return {}; }
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    auto* op = static_cast<std::uint16_t*>(txt.contents());
    for (int r = 0; r < n; ++r) {
      const auto* row = tp + (std::size_t)r * EH;
      double ss = 0.0;
      for (int h = 0; h < EH; ++h) {
        const double v = bf16_to_f32_(row[h]);
        ss += v * v;
      }
      const float inv = (float)(1.0 / std::sqrt(ss / (double)EH + eps));
      for (int h = 0; h < EH; ++h) {
        op[(std::size_t)r * EH + h] = f32_to_bf16_(
            bf16_to_f32_(row[h]) * inv * fnorm[(std::size_t)h]);
      }
    }
    n_real_out = n;
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): [{}] moss-image -> [{}, {}] bf16 "
        "(final-normed last hidden)", this->id(), which, n, EH));
    return txt;
  }

  if (_family == "ideogram46") {
    // Ideogram 4.6 (pipeline_ideogram4_6.py _tokenize / _encode_text):
    // a bare user turn -- and the assistant's opening when no picture is
    // edited -- no system prompt, at most 2048 tokens (more is refused,
    // as there). Thirteen decoder layers' OUTPUTS (0, 3, ..., 33 and the
    // last, 35, before the final norm), stacked CHANNEL by channel: row
    // r's feature h * 13 + j is layer kTapLayers[j]'s channel h. The
    // reference hands the DiT those in f32; they are the encoder's bf16
    // states, so bf16 carries them exactly. The pictures go to the DiT
    // as latents; the encoder never sees them, only whether there are
    // any (the template).
    const std::string body =
        genai::ideogram46::prompt_template(text, n_img > 0);
    std::vector<std::int32_t> ids = encode_with_specials_(*_tokenizer, body);
    if (ids.empty()) { return {}; }
    if ((int)ids.size() > genai::ideogram46::kMaxTextTokens) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): the {} prompt is {} tokens, past "
          "Ideogram 4.6's {}; dropping beat", this->id(), which, ids.size(),
          genai::ideogram46::kMaxTextTokens));
      return {};
    }
    const int n = (int)ids.size();
    SharedBuffer x = embed_rows_(ids);
    if (x.empty()) { return {}; }
    constexpr int NT = genai::ideogram46::kNumTaps;
    const std::vector<int> taps_l(genai::ideogram46::kTapLayers,
                                  genai::ideogram46::kTapLayers + NT);
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = _encoder->forward_embeddings_taps(cid, x, n, taps_l,
                                               /*key_valid_len=*/0, nullptr);
    }
    cm->release(cid);
    if (taps.empty() ||
        taps.byte_size() < (std::size_t)NT * n * EH * 2) {
      return {};
    }
    SharedBuffer out = mc->make_shared_buffer((std::size_t)n * NT * EH * 2);
    if (out.empty()) { return {}; }
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    auto* op = static_cast<std::uint16_t*>(out.contents());
    for (int r = 0; r < n; ++r) {
      std::uint16_t* dst = op + (std::size_t)r * NT * EH;
      for (int j = 0; j < NT; ++j) {
        const std::uint16_t* src = tp + ((std::size_t)j * n + r) * EH;
        for (int h = 0; h < EH; ++h) {
          dst[(std::size_t)h * NT + j] = src[h];
        }
      }
    }
    n_real_out = n;
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): [{}] ideogram46 -> [{}, {}] bf16 "
        "({} taps, {})", this->id(), which, n, NT * EH, NT,
        n_img > 0 ? "an edit" : "text to image"));
    return out;
  }

  if (_family == "fibo2") {
    // Fibo 2.0 (BriaFibo2Pipeline._get_qwen_prompt_embeds): fifteen of
    // Qwen3-VL's hidden states, each scaled to unit RMS per token in f32
    // and narrowed to bf16, bundled three by three into the six text
    // inputs the transformer reads -- [6, rows, 3 x hidden]. Every row is
    // kept: no system turn, no padding, the pictures' rows included.
    //
    // With pictures to edit the prompt is the edit JSON (a vision marker
    // per picture, the result's caption, the instruction); without, a
    // JSON caption in its trained form or the prompt as given. A negative
    // is always text alone, as written (`as_given`).
    const bool img_aware = (n_img > 0) && !vtok.empty() && !as_given;
    const std::int32_t pad_id =
        img_aware ? _tokenizer->special_token_id("<|image_pad|>") : -1;
    const bool grounded = img_aware && pad_id >= 0;
    const int nref = grounded ? _img_n : 0;
    std::string body;
    if (as_given) {
      body = text;
    } else if (nref > 0) {
      std::string perr;
      if (!genai::fibo2::edit_prompt(text, nref, /*text_images=*/false,
                                     &body, &perr)) {
        session()->warn(fmt("DiffusionConditionerStage('{}'): {} prompt: {}",
                            this->id(), which, perr));
        return {};
      }
    } else {
      body = genai::fibo2::generation_prompt(text);
    }
    std::vector<std::int32_t> ids = encode_with_specials_(
        *_tokenizer, genai::fibo2::prompt_template(body));
    if (ids.empty()) { return {}; }
    std::vector<std::pair<int, int>> runs;
    if (nref > 0) {
      runs = expand_pads_(ids, pad_id, _img_tok.data(), nref);
      if ((int)runs.size() != nref) {
        session()->warn(fmt(
            "DiffusionConditionerStage('{}'): the {} prompt placed {} of {} "
            "pictures; dropping beat", this->id(), which, runs.size(), nref));
        return {};
      }
    }
    // truncation=True keeps the FIRST tokens -- which, past the cap, can
    // cut a picture's rows; the reference would then fail its own splice.
    if ((int)ids.size() > kFibo2MaxTokens) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): the {} prompt is {} tokens, past "
          "Fibo 2.0's {}; dropping beat", this->id(), which, ids.size(),
          kFibo2MaxTokens));
      return {};
    }
    const int n = (int)ids.size();
    SharedBuffer x = embed_rows_(ids);
    if (x.empty()) { return {}; }
    // Splice the tower rows over the image_pad embeddings, in prompt order.
    int first_pad = -1;
    if (grounded) {
      const bool vt_bf16 = _vision3 && _vision3->is_bf16();
      const auto* vt = static_cast<const std::uint16_t*>(vtok.contents());
      auto* xh = static_cast<std::uint16_t*>(x.contents());
      int j = 0;
      for (int i = 0; i < n && j < n_img; ++i) {
        if (ids[(std::size_t)i] != pad_id) { continue; }
        if (first_pad < 0) { first_pad = i; }
        const std::uint16_t* src = vt + (std::size_t)j * EH;
        if (vt_bf16) {
          std::memcpy(xh + (std::size_t)i * EH, src, (std::size_t)EH * 2);
        } else {
          for (int h = 0; h < EH; ++h) {
            _Float16 hf; std::memcpy(&hf, &src[h], 2);
            xh[(std::size_t)i * EH + h] = f32_to_bf16_((float)hf);
          }
        }
        ++j;
      }
    }
    genai::MetalQwenModel::DeepstackInject ds;
    const bool use_ds = grounded && first_pad >= 0 && !_ds_feats.empty();
    if (use_ds) {
      for (int i = 0; i < (int)_ds_feats.size(); ++i) {
        ds.feats.push_back(&_ds_feats[(std::size_t)i]);
        ds.layers.push_back(i);
      }
      ds.row0 = first_pad;
      ds.rows = n_img;
      if (runs.size() > 1) {
        int feat = 0;
        for (const auto& rn : runs) {
          ds.segs.push_back({rn.first, rn.second, feat});
          feat += rn.second;
        }
      }
    }
    // The fifteen distinct layers, in HF's counting (hidden_states[k] is
    // the output of layer k - 1), ascending; tap j is layer `uniq[j]`.
    std::vector<int> uniq;
    for (const auto& b : genai::fibo2::kBundleLayers) {
      for (int k : b) { uniq.push_back(k); }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<int> taps_l;
    for (int k : uniq) { taps_l.push_back(k - 1); }
    const bool use_mrope = grounded && !runs.empty() && img_mw_(0) > 0;
    std::vector<std::int32_t> pos;
    if (use_mrope) {
      pos = mrope_positions_(n, runs, _img_mh.data(), _img_mw.data());
    }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = use_mrope
                 ? _encoder->forward_embeddings_taps_mrope(
                       cid, x, n, pos, taps_l, /*key_valid_len=*/0,
                       use_ds ? &ds : nullptr)
                 : _encoder->forward_embeddings_taps(
                       cid, x, n, taps_l, /*key_valid_len=*/0,
                       use_ds ? &ds : nullptr);
    }
    cm->release(cid);
    const int NT = (int)taps_l.size();
    if (taps.empty() ||
        taps.byte_size() < (std::size_t)NT * n * EH * 2) {
      return {};
    }
    // Each tap scaled to unit RMS per token in f32 (eps 1e-6, no weight)
    // and rounded to bf16 ONCE, as the reference's `.to(dtype)`; then
    // each bundle's three side by side.
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    std::vector<std::uint16_t> normed((std::size_t)NT * n * EH);
    for (int j = 0; j < NT; ++j) {
      for (int r = 0; r < n; ++r) {
        const std::uint16_t* src = tp + ((std::size_t)j * n + r) * EH;
        std::uint16_t* dst = normed.data() + ((std::size_t)j * n + r) * EH;
        // The mean wide (torch reduces f32 pairwise, near-exact); the
        // rsqrt and the product in f32, as there.
        double ss = 0.0;
        for (int h = 0; h < EH; ++h) {
          const double v = (double)bf16_to_f32_(src[h]);
          ss += v * v;
        }
        const float inv =
            1.0f / std::sqrt((float)(ss / (double)EH) + 1e-6f);
        for (int h = 0; h < EH; ++h) {
          dst[h] = f32_to_bf16_(bf16_to_f32_(src[h]) * inv);
        }
      }
    }
    const int NB = genai::fibo2::kBundles;
    SharedBuffer out =
        mc->make_shared_buffer((std::size_t)NB * n * 3 * EH * 2);
    if (out.empty()) { return {}; }
    auto* op = static_cast<std::uint16_t*>(out.contents());
    for (int b = 0; b < NB; ++b) {
      for (int part = 0; part < 3; ++part) {
        const int k = genai::fibo2::kBundleLayers[b][part];
        const int j = (int)(std::lower_bound(uniq.begin(), uniq.end(), k) -
                            uniq.begin());
        for (int r = 0; r < n; ++r) {
          std::memcpy(op + (((std::size_t)b * n + r) * 3 + part) * EH,
                      normed.data() + ((std::size_t)j * n + r) * EH,
                      (std::size_t)EH * 2);
        }
      }
    }
    n_real_out = n;
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): [{}] fibo2 -> [{}, {}, {}] bf16 "
        "({} picture(s))", this->id(), which, NB, n, 3 * EH, nref));
    return out;
  }

  if (_family == "qwen-image-21") {
    // Qwen-Image-2.1: the text encoder's LAST DECODER LAYER, taken
    // BEFORE its final RMSNorm.
    //
    // That is the whole reason this branch does not simply borrow
    // Boogu's. The tap `forward_embeddings_taps` returns is already the
    // un-normed residual, and every other family here then applies the
    // final norm on the host to reach HF's `last_hidden_state`. This one
    // must NOT: diffusers hangs a forward hook on the encoder's norm to
    // return its own input, and says in as many words that the normed
    // value is a third of the signal the transformer reads, showing up
    // first in rendered text. So the step to get right is the one that
    // is missing below, not one that is present.
    const int NL = _encoder->config().n_layers;
    const bool img_aware = (n_img > 0) && !vtok.empty();
    const std::int32_t pad_id =
        img_aware ? _tokenizer->special_token_id("<|image_pad|>") : -1;
    const bool grounded = img_aware && pad_id >= 0;
    const int nref = grounded ? _img_n : 0;
    // ONE system prompt for both tasks; only the vision blocks differ.
    // Rendered by the layout module, which is where this model's
    // checkpoint-free facts live and where it is tested against the
    // reference's own rendered string.
    std::vector<std::int32_t> ids;
    int drop = 0;
    if (!qi21_ids_(text, nref, &ids, &drop)) { return {}; }
    std::vector<std::pair<int, int>> runs;
    if (nref > 0) { runs = expand_pads_(ids, pad_id, _img_tok.data(), nref); }
    const int n = (int)ids.size();
    SharedBuffer x = embed_rows_(ids);
    if (x.empty()) { return {}; }
    // Splice the tower rows over the image_pad embeddings.
    int first_pad = -1;
    if (grounded) {
      const bool vt_bf16 = _vision3 && _vision3->is_bf16();
      const auto* vt = static_cast<const std::uint16_t*>(vtok.contents());
      auto* xh = static_cast<std::uint16_t*>(x.contents());
      int j = 0;
      for (int i = 0; i < n && j < n_img; ++i) {
        if (ids[(std::size_t)i] == pad_id) {
          if (first_pad < 0) { first_pad = i; }
          const std::uint16_t* src = vt + (std::size_t)j * EH;
          if (vt_bf16) {
            std::memcpy(xh + (std::size_t)i * EH, src, (std::size_t)EH * 2);
          } else {
            for (int h = 0; h < EH; ++h) {
              _Float16 hf; std::memcpy(&hf, &src[h], 2);
              xh[(std::size_t)i * EH + h] = f32_to_bf16_((float)hf);
            }
          }
          ++j;
        }
      }
    }
    genai::MetalQwenModel::DeepstackInject ds;
    const bool use_ds = grounded && first_pad >= 0 && !_ds_feats.empty();
    if (use_ds) {
      for (int i = 0; i < (int)_ds_feats.size(); ++i) {
        ds.feats.push_back(&_ds_feats[(std::size_t)i]);
        ds.layers.push_back(i);
      }
      ds.row0 = first_pad;
      ds.rows = n_img;
      if (runs.size() > 1) {
        int feat = 0;
        for (const auto& rn : runs) {
          ds.segs.push_back({rn.first, rn.second, feat});
          feat += rn.second;
        }
      }
    }
    const bool use_mrope = grounded && !runs.empty() && img_mw_(0) > 0;
    std::vector<std::int32_t> pos;
    if (use_mrope) {
      pos = mrope_positions_(n, runs, _img_mh.data(), _img_mw.data());
    }
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = use_mrope
                 ? _encoder->forward_embeddings_taps_mrope(
                       cid, x, n, pos, std::vector<int>{NL - 1},
                       /*key_valid_len=*/0, use_ds ? &ds : nullptr)
                 : _encoder->forward_embeddings_taps(
                       cid, x, n, std::vector<int>{NL - 1},
                       /*key_valid_len=*/0, use_ds ? &ds : nullptr);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    // NO FINAL NORM. See the top of this branch.
    const int keep = n - drop;
    SharedBuffer out = mc->make_shared_buffer((std::size_t)keep * EH * 2);
    if (out.empty()) { return {}; }
    std::memcpy(out.contents(),
                static_cast<const std::uint8_t*>(taps.contents()) +
                    (std::size_t)drop * EH * 2,
                (std::size_t)keep * EH * 2);
    // The SLOT MASK, over the rows that survive the drop: 1 where the
    // encoder reserved an image slot. The DiT expands each into four
    // latent rows, and the consumer appends the target's own slots --
    // it knows that geometry and this stage does not. Published because
    // nothing downstream can recover it: an image row's embedding is a
    // tower output, not a token id.
    _qi21_slots.assign((std::size_t)keep, 0);
    if (grounded) {
      for (int i = drop; i < n; ++i) {
        if (ids[(std::size_t)i] == pad_id) {
          _qi21_slots[(std::size_t)(i - drop)] = 1;
        }
      }
    }
    // Each slot is a 2x2 group of latent tokens, so a reference's DiT
    // grid is exactly TWICE the tower's merged grid -- which holds only
    // because one resize feeds both the tower and the VAE. See
    // GroundedEncodeParams::for_family.
    _qi21_nref = nref;
    _qi21_grid_h.assign((std::size_t)std::max(nref, 0), 0);
    _qi21_grid_w.assign((std::size_t)std::max(nref, 0), 0);
    for (int i = 0; i < nref && i < (int)_img_mh.size(); ++i) {
      _qi21_grid_h[(std::size_t)i] = _img_mh[(std::size_t)i] * 2;
      _qi21_grid_w[(std::size_t)i] = _img_mw[(std::size_t)i] * 2;
    }
    n_real_out = keep;
    session()->log_debug(fmt(
        "DiffusionConditionerStage('{}'): [{}] qwen-image-2.1 -> [{}, {}] "
        "bf16 (dropped {} system tokens, {} reference(s), pre-final-norm "
        "tap)", this->id(), which, keep, EH, drop, nref));
    return out;
  }

  // ---- a REGISTERED family, driven by its conditioning profile ------
  //
  // The machinery below is the host's and is shared: the tokenizer, the
  // Qwen3-VL tower, the deepstack injection, the embedding muxer. What
  // the profile supplies is the FACTS -- the chat template, how many
  // leading tokens this checkpoint drops, what it labels its references,
  // whether its positions are a plain arange or the 2-D grid. Those are
  // the things that differ between checkpoints and that a host cannot
  // know about a model published after it.
  //
  // The defaults are the shared Qwen-Image conventions, which is what a
  // profile that says nothing gets.
  if (_profile != nullptr) {
    namespace c_ = genai::cond;
    const int NL = _encoder->config().n_layers;
    const bool img_aware = (n_img > 0) && !vtok.empty();
    const std::int32_t pad_id =
        img_aware ? _tokenizer->special_token_id("<|image_pad|>") : -1;
    const bool grounded = img_aware && pad_id >= 0;
    // The edit template when a reference rides along, the text-only one
    // otherwise -- which is the same distinction the reference pipelines
    // draw between their generate_edits and generate_images calls.
    const int drop =
        grounded
            ? (int)c_::integer(_profile, c_::kEditDrop, kQieDropPrefix)
            : (int)c_::integer(_profile, c_::kDropPrefix, kDropPrefix);
    const std::string label = c_::text(_profile, c_::kRefLabel, "Image");
    const std::string tmpl =
        (grounded ? c_::text(_profile, c_::kEditPrefix, kQiePrefix) +
                        ref_blocks_(_img_n, label.c_str())
                  : c_::text(_profile, c_::kPromptPrefix, kPrefix)) +
        text +
        (grounded ? c_::text(_profile, c_::kEditSuffix, kQieSuffix)
                  : c_::text(_profile, c_::kPromptSuffix, kSuffix));
    std::vector<std::int32_t> ids = encode_with_specials_(*_tokenizer, tmpl);
    std::vector<std::pair<int, int>> runs;
    if (grounded) { runs = expand_pads_(ids, pad_id, _img_tok.data(), _img_n); }
    if ((int)ids.size() <= drop) { return {}; }
    const int n = (int)ids.size();
    const int n_real = n - drop;
    // Gather through the model's embed muxer (the same table, the same rows:
    // a dense gather kernel where the other families memcpy). A profile
    // that asked for the head binds the muxer -- see
    // encoder_config_profile_().
    for (const std::int32_t id : ids) {
      if (id < 0 || id >= _encoder->config().vocab) { return {}; }
    }
    SharedBuffer x = _encoder->embed_text_buf(ids);
    if (x.empty() || x.byte_size() < (std::size_t)n * EH * 2) { return {}; }
    // Splice the tower rows over the image_pad embeddings (f16 tower -> bf16
    // encoder input, as in the krea2 path below).
    int first_pad = -1;
    if (grounded) {
      // Tower rows in the tower's OWN element type -> the encoder's bf16
      // residual. Reading a bf16 tower's buffer as f16 gives values of
      // roughly the right magnitude and entirely the wrong content, so this
      // asks the tower rather than assuming.
      const bool vt_bf16 = _vision3 && _vision3->is_bf16();
      const auto* vt = static_cast<const std::uint16_t*>(vtok.contents());
      auto* xh = static_cast<std::uint16_t*>(x.contents());
      int j = 0;
      for (int i = 0; i < n && j < n_img; ++i) {
        if (ids[(std::size_t)i] == pad_id) {
          if (first_pad < 0) { first_pad = i; }
          const std::uint16_t* src = vt + (std::size_t)j * EH;
          if (vt_bf16) {
            std::memcpy(xh + (std::size_t)i * EH, src, (std::size_t)EH * 2);
          } else {
            for (int h = 0; h < EH; ++h) {
              _Float16 hf; std::memcpy(&hf, &src[h], 2);
              xh[(std::size_t)i * EH + h] = f32_to_bf16_((float)hf);
            }
          }
          ++j;
        }
      }
    }
    genai::MetalQwenModel::DeepstackInject ds;
    const bool use_ds = grounded && first_pad >= 0 && !_ds_feats.empty();
    if (use_ds) {
      for (int i = 0; i < (int)_ds_feats.size(); ++i) {
        ds.feats.push_back(&_ds_feats[(std::size_t)i]);
        ds.layers.push_back(i);
      }
      ds.row0 = first_pad;
      ds.rows = n_img;
      if (runs.size() > 1) {
        // The "Image N: " labels sit BETWEEN the blocks, so the image-token runs
        // are genuinely disjoint here -- one span would inject into the label
        // tokens. Segs address each run against the concatenated features.
        int feat = 0;
        for (const auto& rn : runs) {
          ds.segs.push_back({rn.first, rn.second, feat});
          feat += rn.second;
        }
      }
    }
    // NOTE: SEQUENTIAL positions, NOT the 2-D mROPE grid krea2 uses -- the
    // profile path's only kind. A reference that overrides position_ids
    // with a per-sequence `torch.arange(length)` has the Qwen3-VL text
    // model expand it to three IDENTICAL axes, so the image rows carry
    // plain sequential positions even though the tower is multimodal.
    genai::ContextManager* cm = _encoder->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    SharedBuffer taps;
    {   // LLM-lane perf event: DiT text-conditioning encoder prefill.
      PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                         kPerfLlmDitTextBegin, (std::uint64_t)n);
      taps = _encoder->forward_embeddings_taps(
          cid, x, n, std::vector<int>{NL - 1}, /*key_valid_len=*/0,
          use_ds ? &ds : nullptr);
    }
    cm->release(cid);
    if (taps.empty()) { return {}; }
    // Final RMSNorm on the host (the tap is the last layer's pre-norm output).
    std::vector<float> fnorm(EH, 1.0f);
    {
      if (_enc_ws) {
        // Through the set: this used to re-open (and re-parse the headers
        // of) the whole checkpoint on EVERY conditioning call to read one
        // vector. Now it is a lookup on a checkpoint already open.
        SharedBuffer nw =
            _enc_ws->tensor("model.language_model.norm.weight", mc,
                            genai::WeightSet::Residency::Copied);
        if (!nw.empty()) {
          const auto* p = static_cast<const std::uint16_t*>(nw.contents());
          for (int h = 0; h < EH; ++h) { fnorm[h] = bf16_to_f32_(p[h]); }
        }
      }
    }
    SharedBuffer txt = mc->make_shared_buffer((std::size_t)n_real * EH * 2);
    if (txt.empty()) { return {}; }
    const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
    auto* op = static_cast<std::uint16_t*>(txt.contents());
    for (int p = 0; p < n_real; ++p) {
      const auto* row = tp + (std::size_t)(p + drop) * EH;
      double ss = 0.0;
      for (int h = 0; h < EH; ++h) {
        const double v = bf16_to_f32_(row[h]); ss += v * v;
      }
      const double inv = 1.0 / std::sqrt(ss / (double)EH + 1e-6);
      for (int h = 0; h < EH; ++h) {
        op[(std::size_t)p * EH + h] =
            f32_to_bf16_((float)(bf16_to_f32_(row[h]) * inv * fnorm[h]));
      }
    }
    n_real_out = n_real;
    session()->log_debug(fmt("DiffusionConditionerStage('{}'): [{}] {} "
                             "-> [{}, {}] bf16{}", this->id(), which,
                             _family, n_real, EH,
                             grounded ? ", image-grounded (edit)" : ""));
    return txt;
  }

  // krea2: 12-tap -> [n_real, 12, EH] (the DiT fuses via forward_text). With a
  // reference image (edit / identity-edit LoRA) the instruction is encoded
  // GROUNDED on the source: insert <|vision_start|><|image_pad|><|vision_end|>
  // in the user turn and overwrite the pad positions with the Qwen3-VL vision
  // tokens (training-matched). kPrefix -- hence kDropPrefix -- is unchanged: the
  // vision block sits after the (identical) system prefix, so it survives the
  // prefix drop and joins the retained conditioning.
  const bool img_aware = (n_img > 0) && !vtok.empty();
  const std::int32_t pad_id =
      img_aware ? _tokenizer->special_token_id("<|image_pad|>") : -1;
  const std::string tmpl =
      std::string(kPrefix) +
      (img_aware && pad_id >= 0
           ? "<|vision_start|><|image_pad|><|vision_end|>" : "") +
      text + std::string(kSuffix);
  std::vector<std::int32_t> ids = encode_with_specials_(*_tokenizer, tmpl);
  if (img_aware && pad_id >= 0) {   // expand the single pad id to n_img copies
    std::vector<std::int32_t> ex; ex.reserve(ids.size() + (std::size_t)n_img);
    for (const std::int32_t id : ids) {
      if (id == pad_id) { for (int j = 0; j < n_img; ++j) ex.push_back(pad_id); }
      else { ex.push_back(id); }
    }
    ids.swap(ex);
  }
  if ((int)ids.size() <= kDropPrefix) { return {}; }
  const int n = (int)ids.size();
  const int n_real = n - kDropPrefix;
  const int NL = 12;
  SharedBuffer x = mc->make_shared_buffer((std::size_t)n * EH * 2);
  if (x.empty()) { return {}; }
  {
    const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
    auto* xb = static_cast<std::uint8_t*>(x.contents());
    const std::size_t vocab = _embed.byte_size() / ((std::size_t)EH * 2);
    for (int i = 0; i < n; ++i) {
      const std::uint32_t id = (std::uint32_t)ids[(std::size_t)i];
      if (id >= vocab) { return {}; }
      std::memcpy(xb + (std::size_t)i * EH * 2, tbl + (std::size_t)id * EH * 2,
                  (std::size_t)EH * 2);
    }
  }
  // Splice the vision-tower rows over the image_pad embeddings. The Qwen3-VL
  // tower emits f16; the encoder input is bf16, so convert per element (the QIE
  // tower already emits bf16 and raw-copies -- this is the krea2 difference).
  int first_pad = -1;   // row0 of the contiguous image block (for deepstack)
  if (img_aware && pad_id >= 0) {
    const auto* vt = static_cast<const _Float16*>(vtok.contents());
    auto* xh = static_cast<std::uint16_t*>(x.contents());
    int j = 0;
    for (int i = 0; i < n && j < n_img; ++i) {
      if (ids[(std::size_t)i] == pad_id) {
        if (first_pad < 0) { first_pad = i; }
        for (int h = 0; h < EH; ++h) {
          xh[(std::size_t)i * EH + h] =
              f32_to_bf16_((float)vt[(std::size_t)j * EH + h]);
        }
        ++j;
      }
    }
  }
  std::vector<int> taps_l; for (int k : kSelectLayers) { taps_l.push_back(k - 1); }
  // Qwen3-VL deepstack: after LM layers 0..N-1, ADD the vision deepstack
  // features to the image rows (contiguous from first_pad). Only when grounded
  // and the tower produced deepstack features.
  genai::MetalQwenModel::DeepstackInject ds;
  const bool use_ds = img_aware && first_pad >= 0 && !_ds_feats.empty();
  if (use_ds) {
    for (int i = 0; i < (int)_ds_feats.size(); ++i) {
      ds.feats.push_back(&_ds_feats[(std::size_t)i]);
      ds.layers.push_back(i);
    }
    ds.row0 = first_pad;
    ds.rows = n_img;
  }
  // Qwen3-VL image tokens require 3-axis mROPE: text tokens sequential, the
  // n_img image tokens (contiguous from first_pad, merger row-major order) get
  // 2-D grid positions (t=base, h=base+row, w=base+col); the next text token
  // resumes at base + max(mh, mw). Without this the image rows carry sequential
  // positions and the grounded conditioning collapses (image tokens diverge
  // from the reference). Sequential path kept for the text-only case.
  const bool use_mrope = img_aware && first_pad >= 0
                         && img_mh_(0) > 0 && img_mw_(0) > 0;
  std::vector<std::int32_t> pos;
  if (use_mrope) {
    pos.assign((std::size_t)3 * n, 0);
    int cur = 0;
    for (int i = 0; i < n;) {
      if (i == first_pad) {
        const int base = cur;
        for (int j = 0; j < n_img && i < n; ++j, ++i) {
          pos[(std::size_t)i] = base;                          // T
          pos[(std::size_t)n + i] = base + j / img_mw_(0);     // H
          pos[(std::size_t)2 * n + i] = base + j % img_mw_(0); // W
        }
        cur = base + std::max(img_mh_(0), img_mw_(0));
      } else {
        pos[(std::size_t)i] = cur;
        pos[(std::size_t)n + i] = cur;
        pos[(std::size_t)2 * n + i] = cur;
        ++cur; ++i;
      }
    }
  }
  genai::ContextManager* cm = _encoder->context_manager();
  const genai::ContextId cid = cm->acquire_root();
  SharedBuffer taps;
  {   // LLM-lane perf event: DiT text-conditioning encoder prefill.
    PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                       kPerfLlmDitTextBegin, (std::uint64_t)n);
    taps = use_mrope
               ? _encoder->forward_embeddings_taps_mrope(
                     cid, x, n, pos, taps_l, /*key_valid_len=*/0,
                     use_ds ? &ds : nullptr)
               : _encoder->forward_embeddings_taps(
                     cid, x, n, taps_l, /*key_valid_len=*/0,
                     use_ds ? &ds : nullptr);
  }
  cm->release(cid);
  if (taps.empty()) { return {}; }
  // The Krea-2 DiT's forward_text consumes f16 ([n_real, 12, EH]); convert the
  // bf16 taps to _Float16 here (byte-identical to the old inline encode path).
  SharedBuffer ehs = mc->make_shared_buffer((std::size_t)n_real * NL * EH * 2);
  const auto* tp = static_cast<const std::uint16_t*>(taps.contents());
  auto* ep = static_cast<_Float16*>(ehs.contents());
  for (int p = 0; p < n_real; ++p) {
    for (int j = 0; j < NL; ++j) {
      const std::size_t src = ((std::size_t)j * n + (kDropPrefix + p)) * EH;
      const std::size_t dst = ((std::size_t)p * NL + j) * EH;
      for (int h = 0; h < EH; ++h) {
        ep[dst + h] = (_Float16)bf16_to_f32_(tp[src + h]);
      }
    }
  }
  n_real_out = n_real;
  session()->log_debug(fmt("DiffusionConditionerStage('{}'): [{}] krea2 -> "
                           "[{}, 12, {}] f16{}", this->id(), which, n_real, EH,
                           img_aware ? ", image-grounded" : ""));
  return ehs;
}

// bf16 -> f32 for the opt-in conditioning trace below.
inline float
bf16_to_f32_dbg_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Wrap a 2-byte/elt metal buffer [rows, ...] as a TensorBeatPayload of `shape`.
// `dt` records the element type the paired DiT consumes -- F16 for krea2/flux2
// (forward_text/forward_dit read _Float16), Bf16 for qwen-image-edit.
static std::unique_ptr<TensorBeatPayload>
to_beat_(const SharedBuffer& buf, std::vector<std::int64_t> shape,
         TensorBeat::DType dt)
{
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = dt;
  out->shape = std::move(shape);
  std::size_t n = 1; for (auto d : out->shape) { n *= (std::size_t)d; }
  out->resize_contiguous(n);
  std::memcpy(out->as_u8(), buf.contents(), n * 2);
  return out;
}

// The conditioning beat a BLOCKED prompt gets: a single zero row carrying
// `content_blocked` on its sideband. The DiT never looks at the numbers -- it
// checks the flag, skips the denoise entirely and passes the flag on to
// vae-decode, which emits the blank refusal image. Emitting a beat at all (a
// refusal is still an answer) is what keeps a blocked prompt from stalling a
// pipeline that is blocked on the DiT's iport0.
static std::unique_ptr<TensorBeatPayload>
blocked_beat_(int enc_hidden)
{
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = TensorBeat::DType::Bf16;
  out->shape = {1, enc_hidden};
  out->resize_contiguous((std::size_t)enc_hidden);
  std::memset(out->as_u8(), 0, (std::size_t)enc_hidden * 2);
  FlexData sb = FlexData::make_object();
  sb.as_object().insert_or_assign(sideband::kContentBlocked,
                                  FlexData::make_bool(true));
  out->sideband = std::move(sb);
  return out;
}

genai::screen::Verdict
DiffusionConditionerStage::screen_(const std::string& prompt,
                                   const SharedBuffer& vtok, int n_img) const
{
  // One pass, under the host's guarantees: a screen that throws refuses,
  // and a generation that failed is said out loud whatever the screen
  // made of it.
  auto run = [&](const genai::ChatPicture* pic, int pass, int passes) {
    genai::screen::ScreenInput in;
    in.prompt = prompt;
    in.images = pic != nullptr ? 1 : 0;
    in.pass   = pass;
    in.passes = passes;
    genai::QwenEncoderChat chat(*_encoder, *_tokenizer, pic);
    genai::screen::Verdict v;
    try {
      v = _screen->screen(chat, in);
    } catch (...) {
      v = genai::screen::Verdict{};
      v.reason = "the family's screen threw";
    }
    if (!chat.last_error().empty()) {
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): the content screen's generation "
          "failed ({}){}", this->id(), chat.last_error(),
          v.blocked ? "; the prompt is refused" : ""));
    }
    return v;
  };

  // TEXT ONLY: one pass, no picture.
  if (n_img <= 0 || vtok.empty() || _img_n <= 0) {
    return run(nullptr, 0, 1);
  }

  // ONE PASS PER REFERENCE, each with its own picture: its rows of the
  // tower output, its own merged grid and its own deepstack rows, with
  // the instruction every time -- and the prompt is blocked if ANY pass
  // blocks, so a picture in the second slot cannot pass unscreened.
  // Packing every reference into one image block under the FIRST
  // reference's grid is what this replaced: the token count no longer
  // matched the grid, the position build failed, and every
  // multi-reference prompt was refused.
  //
  // The rows are COPIED into a buffer per pass: the chat reads a buffer
  // from its first row, and a pass costs one reference's rows (a few MB)
  // once per prompt.
  metal_compute::MetalCompute* mc =
      session() != nullptr ? session()->services()->metal_compute() : nullptr;
  const std::size_t row_bytes = (std::size_t)_enc_hidden * 2;
  auto slice = [&](const SharedBuffer& src, std::size_t row0, int rows) {
    SharedBuffer b;
    if (mc == nullptr || rows <= 0 ||
        src.byte_size() < (row0 + (std::size_t)rows) * row_bytes) {
      return b;
    }
    b = mc->make_shared_buffer((std::size_t)rows * row_bytes);
    if (!b.empty()) {
      std::memcpy(b.contents(),
                  static_cast<const std::uint8_t*>(src.contents()) +
                      row0 * row_bytes,
                  (std::size_t)rows * row_bytes);
    }
    return b;
  };

  genai::screen::Verdict last;
  std::size_t row0 = 0;
  for (int i = 0; i < _img_n; ++i) {
    const int tok = i < (int)_img_tok.size() ? _img_tok[(std::size_t)i] : 0;
    SharedBuffer v = slice(vtok, row0, tok);
    std::vector<SharedBuffer> ds;
    bool ok = !v.empty() && row0 + (std::size_t)tok <= (std::size_t)n_img;
    for (const SharedBuffer& f : _ds_feats) {
      if (!ok) { break; }
      ds.push_back(slice(f, row0, tok));
      ok = !ds.back().empty();
    }
    if (!ok) {
      // FAIL-CLOSED, like every other failure the screen can have.
      genai::screen::Verdict blocked;
      blocked.reason = "reference " + std::to_string(i) +
                       " could not be prepared for the screen";
      session()->error(fmt(
          "DiffusionConditionerStage('{}'): content screen: {}; BLOCKING "
          "(fail-closed)", this->id(), blocked.reason));
      return blocked;
    }
    genai::ChatPicture pic;
    pic.vision = &v;
    pic.rows   = tok;
    pic.grid_h = img_mh_((std::size_t)i);
    pic.grid_w = img_mw_((std::size_t)i);
    for (const SharedBuffer& f : ds) { pic.deepstack.push_back(&f); }
    genai::screen::Verdict verdict = run(&pic, i, _img_n);
    if (verdict.blocked) {
      if (_img_n > 1) {
        session()->log_debug(fmt(
            "DiffusionConditionerStage('{}'): content screen blocked on "
            "reference {} of {}", this->id(), i, _img_n));
      }
      return verdict;
    }
    last = std::move(verdict);
    row0 += (std::size_t)tok;
  }
  return last;
}

// The ref_image iports: the first is iport3, the second iport4.
[[maybe_unused]] constexpr unsigned kRefPort = 3;

Job
DiffusionConditionerStage::process_vosr_(RuntimeContext& ctx)
{
  // VOSR conditions on a PICTURE and on nothing else, so this path shares
  // no line with the text one: no prompt, no tokenizer, no negative, no
  // guidance. What it does share is the idle-unload policy, because a
  // 0.6 GB tower sitting resident through a 1.4B restoration is the same
  // waste a text encoder would be.
  if (ctx.num_iports() <= kRefPort || !ctx.iport_connected(kRefPort)) {
    session()->error(fmt(
        "DiffusionConditionerStage('{}'): the vosr family conditions on the "
        "ref_image iport and nothing is wired to it; inert", this->id()));
    ctx.signal_done();
    co_return;
  }
  resolve_unload_policy_();
  if (_dinov2 == nullptr && !_unloaded) {
    // Inert: consume the picture rather than returning at once, or the
    // runtime re-invokes this immediately and the stage spins a core.
    auto drop = co_await ctx.read(kRefPort);
    if (!drop) { ctx.signal_done(); }
    co_return;
  }
  // THE PICTURE IS THE BEAT. Read fresh every time -- a restoration graph
  // hands this stage a different image on each beat, and the latch the
  // text path uses would condition every one of them on the first.
  auto rb = co_await ctx.read(kRefPort);
  if (!rb) { ctx.signal_done(); co_return; }
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(rb.get());
  // DINOv2 reads 8 bits: an F16 / F32 picture (0..1) is rounded to them.
  std::vector<std::uint8_t> bytes;
  if (tb == nullptr || tb->shape.size() != 3 || tb->shape[0] != 3 ||
      tb->shape[1] <= 0 || tb->shape[2] <= 0 ||
      !picture_bytes_u8(*tb, &bytes)) {
    session()->warn(fmt(
        "DiffusionConditionerStage('{}'): expected a planar RGB [3,H,W] "
        "TensorBeat (U8, F16 or F32), got {}; dropping beat", this->id(),
        rb->describe()));
    co_return;
  }
  if (_unloaded && !reload_encoder_()) { co_return; }
  if (_dinov2 == nullptr) { co_return; }

  const int H = (int)tb->shape[1], W = (int)tb->shape[2];
  int n_tok = 0;
  SharedBuffer tokens =
      _dinov2->encode_rgb(bytes.data(), H, W, _dino_size, &n_tok);
  if (tokens.empty() || n_tok <= 0) {
    session()->warn(fmt(
        "DiffusionConditionerStage('{}'): DINOv2 encode failed for a "
        "{}x{} picture; dropping beat", this->id(), W, H));
    co_return;
  }
  session()->log_debug(fmt(
      "DiffusionConditionerStage('{}'): {}x{} -> {} DINOv2 tokens x {}",
      this->id(), W, H, n_tok, _enc_hidden));
  // Let go before the beat is published: the restorer starts the moment
  // it lands, and the tower has nothing left to do until the next
  // picture.
  release_encoder_when_idle_();
  co_await ctx.write(0, to_beat_(tokens, {n_tok, _enc_hidden},
                                 TensorBeat::DType::Bf16));
  ++_emitted;
}

Job
DiffusionConditionerStage::flush_batch_(RuntimeContext& ctx)
{
  auto* mc = session()->services()->metal_compute();
  const int EH = _enc_hidden;
  const int NL = _encoder->config().n_layers;
  const std::size_t B = _pend.size();
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<std::int32_t>> ids(B);
  std::vector<int> drops(B, 0), ns(B, 0);
  std::vector<SharedBuffer> xs(B);
  std::vector<SharedBuffer*> xp;
  std::vector<std::size_t> which;   // the prompts that tokenized
  for (std::size_t i = 0; i < B; ++i) {
    if (!qi21_ids_(_pend[i], 0, &ids[i], &drops[i])) { continue; }
    xs[i] = embed_rows_(ids[i]);
    if (xs[i].empty()) { continue; }
    ns[i] = (int)ids[i].size();
    which.push_back(i);
  }
  std::vector<int> nb;
  for (std::size_t i : which) {
    xp.push_back(&xs[i]);
    nb.push_back(ns[i]);
  }
  std::vector<SharedBuffer> taps;
  if (!xp.empty()) {
    PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmDitText,
                       kPerfLlmDitTextBegin, (std::uint64_t)xp.size());
    taps = _encoder->forward_embeddings_taps_batch(xp, nb,
                                                   std::vector<int>{NL - 1});
  }
  if (taps.size() != which.size()) {
    // The batch did not run: one prompt at a time, so no beat is lost.
    session()->warn(fmt("DiffusionConditionerStage('{}'): a batched encode "
                        "of {} prompts failed; encoding them one at a time",
                        this->id(), B));
    for (const std::string& p : _pend) {
      int n_real = 0;
      SharedBuffer cond = encode_(p, "prompt", n_real, SharedBuffer{}, 0);
      if (cond.empty()) { continue; }
      auto beat = to_beat_(cond, {n_real, EH}, TensorBeat::DType::Bf16);
      beat->sideband = qi21_sideband_(
          std::vector<std::uint8_t>((std::size_t)n_real, 0), 0, {}, {});
      co_await ctx.write(0, std::move(beat));
      ++_emitted;
    }
    _pend.clear();
    co_return;
  }
  // NO FINAL NORM, as in encode_: the last layer's residual, minus the
  // system turn the reference drops.
  for (std::size_t k = 0; k < which.size(); ++k) {
    const std::size_t i = which[k];
    const int keep = ns[i] - drops[i];
    SharedBuffer out = mc->make_shared_buffer((std::size_t)keep * EH * 2);
    if (out.empty()) { continue; }
    std::memcpy(out.contents(),
                static_cast<const std::uint8_t*>(taps[k].contents()) +
                    (std::size_t)drops[i] * EH * 2,
                (std::size_t)keep * EH * 2);
    auto beat = to_beat_(out, {keep, EH}, TensorBeat::DType::Bf16);
    beat->sideband = qi21_sideband_(
        std::vector<std::uint8_t>((std::size_t)keep, 0), 0, {}, {});
    co_await ctx.write(0, std::move(beat));
    ++_emitted;
  }
  session()->info(fmt(
      "DiffusionConditionerStage('{}'): encoded {} prompts in one pass over "
      "the streamed encoder ({:.1f} s)", this->id(), B,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count()));
  _pend.clear();
}

Job
DiffusionConditionerStage::process(RuntimeContext& ctx)
{
  auto* mc = session()->services()->metal_compute();
  if (mc == nullptr) { co_return; }

  // ONE CALL, ONE CONDITIONING. The prompt, the negative, the reference
  // pictures and the model config are generation inputs, paired by the
  // rule in stages/generation-input.h -- the one generate-image pairs its
  // own inputs by, so the conditioning it receives and the latent it
  // denoises against come from the same beats. One beat and the end of
  // its stream serves every conditioning of the run; a stream that keeps
  // sending is consumed a beat per conditioning.
  using Took = GenerationInput::Took;
  GenerationRound round;

  // The model config: a source with no trigger emits once and ends, so
  // its beat serves the whole run, while a trigger-driven one emits a
  // beat per request. Every parameter here is read per encode, so a new
  // beat simply applies.
  if (ctx.num_iports() > kModelCfgPort && ctx.iport_connected(kModelCfgPort) &&
      _cfg_in.wants()) {
    auto gb = co_await ctx.read(kModelCfgPort);
    const Took took = _cfg_in.took(gb != nullptr);
    if (round.note(took)) { ctx.signal_done(); co_return; }
    if (const auto* gfd = took == Took::kFresh
            ? dynamic_cast<const FlexDataPayload*>(gb.get()) : nullptr) {
      _model_cfg = gfd->data;
      // Only once the family is known; otherwise ensure_loaded_ applies
      // it at the moment it becomes known.
      if (_load_attempted) { apply_model_config_(); }
    }
  }
  // Latch the shared model (iport2) once -- a model-select source overrides the
  // hf_dir config -- then lazily load the encoder before we need it.
  if (!_model_latched && ctx.num_iports() > kModelPort &&
      ctx.iport_connected(kModelPort)) {
    auto mb = co_await ctx.read(kModelPort);
    _model_latched = true;
    if (const auto* mfd =
            mb ? dynamic_cast<const FlexDataPayload*>(mb.get()) : nullptr) {
      if (apply_model_select_beat(mfd->data, _hf_dir)) {
        ensure_loaded_();
      }
    }
  }
  // VOSR is driven by the PICTURE, not by a prompt. Everything below
  // blocks on iport0, which a vision-only graph does not wire at all.
  if (_family == "vosr") {
    co_await process_vosr_(ctx);
    co_return;
  }
  // The wan family's tower is _umt5, not _encoder (a umT5 ENCODER rather
  // than a decoder-only LM), so both members have to be consulted --
  // testing only _encoder made a loaded wan conditioner look inert.
  const bool have_enc =
      _encoder != nullptr || _umt5 != nullptr || _h3_enc != nullptr;
  // Post-barrier AND post-load: only here are both `_peer_dirs` and the
  // peers' resident bytes real.
  //
  // This used to run at the top of process(), which read as "after the
  // init barrier, so the footprint is real" and was not: `_peer_dirs` is
  // filled by ensure_loaded_(), which for a model-select graph runs LATER
  // IN THIS SAME CALL. So the first resolution sized against an EMPTY dir
  // list, measured a footprint of ~0, concluded the box was roomy, and
  // latched that answer for the life of the stage. On a 16 GB box running
  // MiniMax-H3 that kept ~8 GB of pinned Qwen3-VL-32B resident through a
  // 33B denoise the encoder takes no part in, and the DiT's forward was
  // refused for want of working set.
  resolve_unload_policy_();
  // NOTE: an unloaded encoder is NOT reloaded here. The reload waits until
  // a prompt has actually been read -- see below. `_unloaded` is what
  // distinguishes "dropped on purpose, reloadable" from genuinely inert,
  // so the gate consults it rather than treating an absent encoder as
  // proof of nothing to do.
  if (!have_enc && !_unloaded) {
    // Inert: consume the prompt rather than returning immediately. A
    // process() that neither blocks nor signals done is re-invoked at
    // once, and the stage then spins a core for the life of the pipeline
    // doing nothing but building and tearing down its own coroutine
    // frame -- which is what this looked like when the gate was wrong.
    auto drop = co_await ctx.read(0);
    if (!drop) { ctx.signal_done(); }
    co_return;
  }

  // The negative prompt (iport1).
  if ((int)ctx.num_iports() > 1 && ctx.iport_connected(1) &&
      _negative_in.wants()) {
    auto nb = co_await ctx.read(1);
    const Took took = _negative_in.took(nb != nullptr);
    if (round.note(took)) { ctx.signal_done(); co_return; }
    if (const auto* fp = took == Took::kFresh
            ? dynamic_cast<const FlexDataPayload*>(nb.get()) : nullptr) {
      _negative_prompt = flex_text_(fp->data);
    }
  }
  // Reference images on iport3 / iport4 and the LIST on iport6, each a
  // generation input in `reference_mode`, then packed into one run -- the
  // two ports first, then the list -- so "reference i" always means the
  // i-th picture the VLM sees even if only the second port was wired. An
  // edit graph sends one source image and many instructions, and it is
  // held; a folder sends a picture per conditioning, and each is used
  // once.
  // One picture into `dst` (empty for anything that is not one).
  auto take_picture = [&](const TensorBeat& tb, RefImage& dst,
                          const std::string& what) {
    dst = RefImage{};
    // THE VISION TOWER READS 8 BITS -- its preprocessing rescales bytes --
    // so an F16 or F32 picture (0..1: a deep or RAW reference, kept deep
    // for the VAE beside it) is rounded to them here, and only here.
    std::vector<std::uint8_t> bytes;
    if (tb.shape.size() != 3 || (tb.shape[0] != 3 && tb.shape[0] != 4) ||
        !picture_bytes_u8(tb, &bytes)) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): {} must be a planar RGB or "
          "RGBA picture (U8, F16 or F32); ignoring it", this->id(), what));
      return;
    }
    const int rh = (int)tb.shape[1], rw = (int)tb.shape[2];
    if (tb.shape[0] == 4) {
      // THE VISION TOWER TAKES RGB, so an RGBA reference is
      // COMPOSITED OVER WHITE here -- and only here. The VAE
      // encoder alongside reads the same file at four channels,
      // which is the split Qwen-Image-2.1 needs: the tower sees a
      // picture, the latent keeps the transparency.
      //
      // Over white rather than truncated for the reason save-image
      // composites: under a transparent pixel the stored colour is
      // arbitrary, and on a generated RGBA image it is usually
      // black, so a truncation would show the tower a dark halo
      // that is not in the picture.
      const std::size_t hw = (std::size_t)rh * rw;
      std::vector<std::uint8_t> flat(3 * hw);
      for (std::size_t px = 0; px < hw; ++px) {
        const int a = bytes[3 * hw + px];
        for (int c = 0; c < 3; ++c) {
          flat[(std::size_t)c * hw + px] = (std::uint8_t)(
              (bytes[(std::size_t)c * hw + px] * a + 255 * (255 - a) +
               127) / 255);
        }
      }
      dst.rgb = std::move(flat);
      session()->log_debug(fmt(
          "DiffusionConditionerStage('{}'): {} arrived RGBA; composited "
          "over white for the vision tower", this->id(), what));
    } else {
      dst.rgb.assign(bytes.begin(), bytes.end());
    }
    dst.h = rh;
    dst.w = rw;
  };
  bool refs_changed = false;
  for (int i = 0; i < kRefPorts; ++i) {
    const unsigned port = 3u + (unsigned)i;
    if ((int)ctx.num_iports() <= (int)port || !ctx.iport_connected(port) ||
        !_ref_port_in[i].wants()) {
      continue;
    }
    // COUNTED whatever arrives -- a bad beat too -- so a malformed
    // picture costs its own conditioning a reference, not the pairing of
    // every later one.
    auto rb = co_await ctx.read(port);
    const Took took = _ref_port_in[i].took(rb != nullptr);
    if (round.note(took)) { ctx.signal_done(); co_return; }
    if (took != Took::kFresh) { continue; }      // held, or never sent
    _ref_port[i] = RefImage{};
    refs_changed = true;
    const auto* tb = rb ? dynamic_cast<const TensorBeatPayload*>(rb.get())
                        : nullptr;
    if (tb != nullptr) {
      take_picture(*tb, _ref_port[i], i == 0 ? "ref_image" : "ref_image2");
    }
  }
  if ((int)ctx.num_iports() > (int)kRefListPort &&
      ctx.iport_connected(kRefListPort) && _ref_list_in.wants()) {
    auto rb = co_await ctx.read(kRefListPort);
    const Took took = _ref_list_in.took(rb != nullptr);
    if (round.note(took)) { ctx.signal_done(); co_return; }
    if (took == Took::kFresh) {
      _ref_list.clear();
      refs_changed = true;
    }
    if (const auto* lp = took == Took::kFresh
            ? dynamic_cast<const TensorListPayload*>(rb.get()) : nullptr) {
      for (std::size_t i = 0; i < lp->items.size(); ++i) {
        RefImage one;
        take_picture(lp->items[i], one,
                     "ref_images[" + std::to_string(i) + "]");
        if (!one.empty()) { _ref_list.push_back(std::move(one)); }
      }
    } else if (took == Took::kFresh) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): ref_images must be a list of "
          "pictures; got {}, ignoring", this->id(), rb->describe()));
    }
  }
  if (refs_changed) {
    _ref_rgb.clear();
    _ref_rgb_h.clear();
    _ref_rgb_w.clear();
    auto add = [&](const RefImage& r) {
      if (r.empty()) { return; }
      _ref_rgb.push_back(r.rgb);
      _ref_rgb_h.push_back(r.h);
      _ref_rgb_w.push_back(r.w);
    };
    for (const RefImage& r : _ref_port) { add(r); }
    for (const RefImage& r : _ref_list) { add(r); }
    _n_ref = (int)_ref_rgb.size();
  }

  // The prompt (iport0). No prompt at all ends the run -- signalled, so
  // the runtime tears the stage down instead of re-invoking process() in
  // a tight end-of-stream loop.
  if (_prompt_in.wants()) {
    auto pb = co_await ctx.read(0);
    const Took took = _prompt_in.took(pb != nullptr);
    if (round.note(took) || took == Took::kNone) {
      // THE END OF A BATCH: the prompts still held back go first; then
      // the encoder goes, whatever the idle policy says. A batch is a
      // dataset's encode phase, and what follows it is a trainer that
      // runs for hours beside whatever this leaves behind -- the policy's
      // "keep it warm for a relaunch" is the wrong trade there. MEASURED
      // on the M5 Pro 24 GB: 2.9 GB left in the GPU working set starved
      // every preview decode of the training run that followed.
      if (!_pend.empty() && _encoder != nullptr) {
        co_await flush_batch_(ctx);
      }
      if (_batch) {
        unload_encoder_();
      } else if (!_unloaded) {
        release_encoder_when_idle_();
      }
      ctx.signal_done();
      co_return;
    }
    if (took == Took::kFresh) {
      const auto* fp = dynamic_cast<const FlexDataPayload*>(pb.get());
      _prompt = fp != nullptr ? flex_text_(fp->data) : std::string();
      // MAGI-2's reference groups ride the prompt object (magi2-references
      // forwards them), read fresh every beat.
      _magi2_groups = FlexData();
      if (fp != nullptr && fp->data.is_object()) {
        FlexData d = fp->data;
        auto o = d.as_object();
        if (o.contains(beat::kReferences)) {
          _magi2_groups = o.at(beat::kReferences);
        }
      }
      _allow_empty =
          fp != nullptr && flex_flag_(fp->data, beat::kAllowEmpty);
      if (fp != nullptr && flex_flag_(fp->data, beat::kBatch)) {
        _batch = true;
      }
    }
  }
  // Nothing new on any input: everything is broadcasting, and this
  // conditioning would repeat the last one exactly.
  if (round.idle()) { ctx.signal_done(); co_return; }
  const std::string prompt = _prompt;
  if (prompt.empty() && !_allow_empty) { co_return; }

  // ONLY NOW is the encoder worth having again.
  //
  // A previous prompt may have dropped it to leave the DiT room. The
  // reload used to sit above the read, which meant the LAST process() of
  // a run -- the one that exists only to observe EOS -- brought the whole
  // encoder back to discover there was nothing to do. On MiniMax-H3 that
  // put a streaming Qwen3-VL-32B (~1.5 GB pinned, and the disk traffic to
  // rebuild it) back alongside a 33B denoise that had just been given
  // room by dropping it. Reading first costs nothing: the beat is already
  // in hand, and a null one returns above without touching the encoder.
  // THE FIRST BEAT OF A BATCH: a streamed encoder re-reads its whole
  // stack per prompt, which a dataset pays once per caption. When the box
  // holds it resident -- the encode phase has nothing else large in it --
  // swap the streamed model for a resident one, once.
  if (_batch && !_batch_checked) {
    _batch_checked = true;
    if (_encoder && _encoder->streaming_layers() &&
        model_memory::dir_weights_bytes(_enc_dir) +
                model_memory::kStreamHeadroom <=
            model_memory::phys_ram()) {
      session()->info(fmt(
          "DiffusionConditionerStage('{}'): a batch of prompts -- loading "
          "the text encoder resident instead of re-reading its layers for "
          "every one", this->id()));
      _resident_for_batch = true;
      unload_encoder_();
    }
  }
  if (_unloaded) { reload_encoder_(); }
  if (_encoder == nullptr && _umt5 == nullptr && _h3_enc == nullptr) {
    session()->warn(fmt(
        "DiffusionConditionerStage('{}'): the encoder could not be reloaded; "
        "dropping this prompt", this->id()));
    co_return;
  }
  // A BATCH ON A STREAMED ENCODER: held back and encoded layer-major,
  // up to _batch_max at a time -- one read of the stack per batch instead
  // of one per prompt. Emitted in arrival order, so nothing downstream
  // can tell, except by the clock.
  if (batchable_()) {
    _pend.push_back(prompt);
    if ((int)_pend.size() >= _batch_max) { co_await flush_batch_(ctx); }
    co_return;
  }

  // Vision tokens (QIE + ref image) -- shared by the positive + negative encode.
  // MAGI-2 runs no vision tower here: a wired picture only says the clip
  // is image-to-video, which changes the prompt (see encode_).
  int n_img = 0;
  SharedBuffer vtok;
  if (_family == "magi2") {
    n_img = (_n_ref > 0 && !_ref_rgb.empty() && !_ref_rgb[0].empty())
                ? _n_ref : 0;
    if (n_img > 1) {
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): MAGI-2 takes one picture; the "
          "first of the {} wired is the clip's", this->id(), n_img));
      n_img = 1;
    }
  } else if (_family == "magi2-base") {
    // MAGI-2's first frame goes to generate-video's ref port (through a
    // vae-encode), never to the text encoder; its REFERENCES (pictures,
    // clips, soundtracks) come as groups on the prompt object, from a
    // magi2-references stage -- a picture on ref_image is not one.
    if (_n_ref > 0 && !_said_magi2_refs) {
      _said_magi2_refs = true;
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): MAGI-2 does not read pictures "
          "on ref_image: a first frame goes through vae-encode to "
          "generate-video's ref port, references through a "
          "magi2-references stage", this->id()));
    }
  } else if (_family == "ideogram46") {
    // Ideogram 4.6 edits from the pictures' LATENTS (vae-encode ->
    // generate-image); the encoder is told only that there are some.
    n_img = (_n_ref > 0 && !_ref_rgb.empty() && !_ref_rgb[0].empty())
                ? _n_ref : 0;
  } else {
    vtok = vision_tokens_(mc, n_img);
  }

  // Shape helper for the family conditioning tensor.
  auto shape_for = [&](int rows) -> std::vector<std::int64_t> {
    if (_family == "krea2") { return {rows, 12, _enc_hidden}; }
    // [bundle, row, 3 x hidden]: the six text inputs, bundle-major as the
    // transformer reads them.
    if (_family == "fibo2") {
      return {genai::fibo2::kBundles, rows, 3 * _enc_hidden};
    }
    if (_family == "flux2") { return {rows, 3 * _enc_hidden}; }
    if (_family == "flux3") { return {rows, 8 * _enc_hidden}; }
    if (_family == "ideogram46") {
      return {rows, genai::ideogram46::kNumTaps * _enc_hidden};
    }
    return {rows, _enc_hidden};   // the single-tap families
  };
  // Element type the paired DiT consumes: krea2/flux2 -> f16, the single-tap
  // families (qwen-image-edit, a profile family, ...) -> bf16. FLUX.3 is a
  // tap STACK and bf16: the reference hands its DiT the taps in bf16, and
  // Qwen3-VL's deep residuals are not guaranteed to sit inside f16's range.
  const TensorBeat::DType cdt =
      (single_tap_(_family, _profile) || _family == "flux3" ||
       _family == "fibo2" || _family == "ideogram46")
          ? TensorBeat::DType::Bf16
          : TensorBeat::DType::F16;

  // MiniMax-H3 conditions on a prompt's tokens VERBATIM (no template), so
  // an EMPTY prompt is no rows at all: [0, text_dim], emitted as such when
  // the source allows an empty prompt (a training dataset's null caption,
  // the only one that asks). Every prompt keeps its beat, so a consumer
  // pairing beats with prompts by order stays in step; H3 is guidance-
  // distilled, so nothing samples against it.
  if (_family == "minimax-h3" && prompt.empty() && n_img == 0) {
    auto beat = std::make_unique<TensorBeatPayload>();
    beat->dtype = TensorBeat::DType::Bf16;
    beat->shape = {0, _enc_hidden};
    co_await ctx.write(0, std::move(beat));
    ++_emitted;
    if (!_batch) { release_encoder_when_idle_(); }
    co_return;
  }

  // ---- MANDATORY content screen ----------------------------------------
  // When the family provides one: on the encoder this stage already owns,
  // on every prompt, with no config key to turn it off -- a model that
  // carries its classifier on its text encoder does so precisely so it
  // cannot be skipped, and a graph that could omit it would be a bypass.
  // FAIL-CLOSED: a verdict refuses unless the screen cleared the prompt.
  if (_screen != nullptr) {
    const genai::screen::Verdict verdict = screen_(prompt, vtok, n_img);
    if (verdict.blocked) {
      ++_blocked;
      // Say THAT it was blocked, not WHICH category tripped: the reference
      // surfaces nothing at all (its refusal banner is deliberately empty)
      // because naming the category turns the gate into an oracle to probe
      // against. The full verdict stays at debug level for diagnosis.
      session()->warn(fmt(
          "DiffusionConditionerStage('{}'): prompt blocked by the '{}' "
          "content policy; emitting a refusal", this->id(), _family));
      std::string cats;
      for (const auto& c : verdict.categories) {
        if (!cats.empty()) { cats += ","; }
        cats += c;
      }
      session()->log_debug(fmt(
          "DiffusionConditionerStage('{}'): content screen verdict: [{}] {}",
          this->id(), cats.empty() ? "-" : cats.c_str(), verdict.reason));
      co_await ctx.write(0, blocked_beat_(_enc_hidden));
      ++_emitted;
      release_encoder_when_idle_();
      co_return;
    }
  }

  // Whether a negative is encoded too (see below): one pass or two.
  // Fibo 2.0's is wanted by a GUIDED graph (Dev), which is the one that
  // wires oport1 -- Edit Turbo runs without, and an unwired port saves
  // the encode.
  const bool fibo2_neg = _family == "fibo2" && ctx.num_oports() > 1 &&
                         ctx.has_consumers(1);
  // Ideogram 4.6 runs without guidance; a graph that asks for it wires
  // oport1, and its negative is text alone (diffusers' pipeline encodes
  // it with no pictures).
  const bool ideo_neg = _family == "ideogram46" && ctx.num_oports() > 1 &&
                        ctx.has_consumers(1);
  // MAGI-2 (the base): oport1 wired is a graph that may REFINE with the
  // preview's refiner, whose conditioning is the preview's -- the raw
  // prompt and the release's negative, encoded the preview's way -- and
  // goes out as one beat, [prompt rows | negative rows]
  // (magi2::kRefineRows on the base beat says where it splits).
  const bool magi2_refine = _family == "magi2-base" &&
                            ctx.num_oports() > 1 && ctx.has_consumers(1);
  const bool emit_neg =
      _family == "fibo2"
          ? fibo2_neg
      : _family == "ideogram46"
          ? ideo_neg
      : _family == "magi2-base"
          ? magi2_refine
          : !_negative_prompt.empty()
                || (_grounded_negative && n_img > 0 && !vtok.empty())
                || _family == "moss-image" || _family == "magi2";
  size_encoder_residency_(magi2_refine ? 3 : emit_neg ? 2 : 1);

  int n_real = 0;
  SharedBuffer cond = encode_(prompt, "prompt", n_real, vtok, n_img);
  if (cond.empty()) {
    session()->warn(fmt("DiffusionConditionerStage('{}'): prompt encode failed",
                        this->id()));
    co_return;
  }
  // Qwen-Image-2.1's slot mask belongs to the encode that made it, so the
  // positive's is taken NOW: the negative's encode below writes its own
  // over it, and published after that, the positive carried the
  // negative's mask -- refused downstream whenever the two prompts
  // differed in length.
  FlexData cond_sb = qi21_beat_sideband_(n_real);
  // Emit the negative conditioning (oport1) BEFORE the positive (oport0): the
  // generate-image stage blocks on iport0, so enqueuing the negative first
  // guarantees its paired beat is already in iport1's FIFO when the positive
  // arrives (a race-free backlog poll on the consumer side).
  // Emit the negative conditioning (oport1) for the DiT's CFG. Normally only
  // when a non-empty negative prompt is wired; the Krea-2 edit deletion recipe
  // instead uses a GROUNDED encode of an EMPTY instruction as the negative
  // (README: "negative (leave empty) -- only used at CFG > 1"), enabled by
  // `grounded_negative` on an image-aware run. encode_("") still splices the
  // vision tokens, so the empty negative stays image-grounded.
  // MOSS-Image's CFG is against the EMPTY prompt by default (its
  // reference encodes '' through the same template), so its negative is
  // emitted whether or not one was wired.
  // FIBO 2.0's negative is the text alone, as written -- the reference's
  // encode_prompt(negative_prompt) is shown no pictures, even for an
  // edit, and cleans nothing -- and defaults to the null caption it was
  // trained with.
  int magi2_refine_rows = 0;
  if (emit_neg && magi2_refine) {
    int n_pos = 0, n_neg = 0;
    _magi2_refine_encode = true;
    SharedBuffer pc = encode_(prompt, "refine prompt", n_pos,
                              SharedBuffer{}, 0);
    SharedBuffer nc =
        pc.empty() ? SharedBuffer{}
                   : encode_(_negative_prompt.empty()
                                 ? genai::magi2::negative_prompt()
                                 : _negative_prompt,
                             "refine negative", n_neg, SharedBuffer{}, 0);
    _magi2_refine_encode = false;
    if (pc.empty() || nc.empty()) {
      session()->warn(fmt("DiffusionConditionerStage('{}'): the refine's "
                          "conditioning failed to encode; the clip cannot "
                          "be refined", this->id()));
    } else {
      const std::size_t row = (std::size_t)_enc_hidden * 2;
      SharedBuffer both =
          mc->make_shared_buffer((std::size_t)(n_pos + n_neg) * row);
      if (!both.empty()) {
        std::memcpy(both.contents(), pc.contents(), (std::size_t)n_pos * row);
        std::memcpy(static_cast<std::uint8_t*>(both.contents()) +
                        (std::size_t)n_pos * row,
                    nc.contents(), (std::size_t)n_neg * row);
        pc = SharedBuffer{};          // only the joined rows go on
        nc = SharedBuffer{};
        auto nb = to_beat_(both, shape_for(n_pos + n_neg), cdt);
        co_await ctx.write(1, std::move(nb));
        magi2_refine_rows = n_pos;
      }
    }
  } else if (emit_neg) {
    int n_neg = 0;
    SharedBuffer nc =
        _family == "fibo2"
            ? encode_(_negative_prompt.empty()
                          ? std::string(genai::fibo2::kNullCaption)
                          : _negative_prompt,
                      "negative", n_neg, SharedBuffer{}, 0,
                      /*as_given=*/true)
            : _family == "ideogram46"
                ? encode_(_negative_prompt, "negative", n_neg, SharedBuffer{},
                          0, /*as_given=*/true)
            : _family == "magi2"
                ? encode_(_negative_prompt.empty()
                              ? genai::magi2::negative_prompt()
                              : _negative_prompt,
                          "negative", n_neg, SharedBuffer{}, 0)
                : encode_(_negative_prompt, "negative", n_neg, vtok, n_img);
    if (!nc.empty()) {
      auto nb = to_beat_(nc, shape_for(n_neg), cdt);
      // The negative is a sequence of its own -- its text a different
      // length, its image slots (the same references, grounded) at
      // other rows -- so it carries its own mask, as the reference's
      // negative_image_pad_mask is its own.
      nb->sideband = qi21_beat_sideband_(n_neg);
      co_await ctx.write(1, std::move(nb));
    }
  }
  // Drop the encoder BEFORE the conditioning is published: the DiT stage starts
  // its denoise as soon as the beat lands, so releasing here is what gives it
  // the working set. It reloads when the next prompt arrives. A BATCH holds
  // it until its end of stream instead: the next beat is certain, and a
  // reload per caption would read the encoder once per sample.
  if (!_batch) { release_encoder_when_idle_(); }
  {
    auto beat = to_beat_(cond, shape_for(n_real), cdt);
    // Qwen-Image-2.1's joint-sequence bookkeeping. This is the ONLY
    // sideband the normal conditioning path carries, and it is here
    // because the DiT cannot reconstruct it: which emitted rows are
    // image slots depends on where the tower's rows were spliced in,
    // and an image row's embedding carries no token id to recover.
    //
    // The TARGET image's slots are not included -- the consumer knows
    // that geometry and this stage does not.
    if (!cond_sb.is_null()) { beat->sideband = std::move(cond_sb); }
    // MAGI-2 (the base): where oport1's refine beat splits.
    if (magi2_refine_rows > 0) {
      if (!beat->sideband.is_object()) {
        beat->sideband = FlexData::make_object();
      }
      beat->sideband.as_object().insert_or_assign(
          genai::magi2::kRefineRows, FlexData::make_int(magi2_refine_rows));
    }
    // MAGI-2: the picture's special token is the beat's last row.
    if (_family == "magi2" && n_img > 0) {
      if (!beat->sideband.is_object()) {
        beat->sideband = FlexData::make_object();
      }
      beat->sideband.as_object().insert_or_assign(
          genai::magi2::kFigureRows, FlexData::make_int(1));
    }
    // MiniMax-H3's per-row modality tags, when the presentation showed
    // the conditioner a keyframe: which rows are a vision block is known
    // only here, and the DiT's layout tags them video.
    if (_family == "minimax-h3" && (int)_h3_tags.size() == n_real) {
      FlexData tags = FlexData::make_array();
      for (int t : _h3_tags) {
        tags.as_array().push_back(FlexData::make_int(t));
      }
      if (!beat->sideband.is_object()) {
        beat->sideband = FlexData::make_object();
      }
      beat->sideband.as_object().insert_or_assign(
          genai::cond_sideband::kTokenTags, std::move(tags));
    }
    // Opt-in trace of the conditioning ITSELF. Two prompts that produce
    // the same downstream generation are ambiguous between "the encoder
    // emitted near-identical embeddings" and "the DiT ignored different
    // ones", and only the tensor at this boundary separates them. The
    // per-row spread is the load-bearing number: a mean-collapsed
    // encoder still has a plausible global RMS.
    if (std::getenv("VPIPE_COND_PROFILE") != nullptr) {
      const std::size_t n = beat->element_count();
      const int rows = n_real > 0 ? n_real : 1;
      const int cols = rows > 0 ? (int)(n / (std::size_t)rows) : 0;
      double s2 = 0.0, s1 = 0.0;
      std::vector<double> rrms((std::size_t)rows, 0.0);
      const auto* p = static_cast<const std::uint16_t*>(
          (const void*)beat->as_u8());
      for (int r = 0; r < rows; ++r) {
        double rs = 0.0;
        for (int c = 0; c < cols; ++c) {
          const std::size_t k = (std::size_t)r * cols + c;
          const float v = (cdt == TensorBeat::DType::Bf16)
                              ? bf16_to_f32_dbg_(p[k])
                              : (float)((const _Float16*)p)[k];
          s2 += (double)v * v;
          s1 += (double)v;
          rs += (double)v * v;
        }
        rrms[(std::size_t)r] = cols > 0 ? std::sqrt(rs / cols) : 0.0;
      }
      const double rms = n > 0 ? std::sqrt(s2 / (double)n) : 0.0;
      double rmin = 1e30, rmax = -1e30, rsum = 0.0;
      for (double v : rrms) {
        rmin = std::min(rmin, v); rmax = std::max(rmax, v); rsum += v;
      }
      const double rmean = rows > 0 ? rsum / rows : 0.0;
      double rvar = 0.0;
      for (double v : rrms) { rvar += (v - rmean) * (v - rmean); }
      rvar = rows > 0 ? std::sqrt(rvar / rows) : 0.0;
      session()->info(fmt(
          "cond-profile rows {} x {}  rms {:.5f}  mean {:+.6f}  "
          "row-rms [{:.4f} .. {:.4f}] sd {:.5f}", rows, cols, rms,
          n > 0 ? s1 / (double)n : 0.0, rmin, rmax, rvar));
    }
    co_await ctx.write(0, std::move(beat));
  }
  ++_emitted;
}

#endif  // VPIPE_BUILD_APPLE_SILICON

VPIPE_REGISTER_STAGE(DiffusionConditionerStage)
VPIPE_REGISTER_SPEC(DiffusionConditionerStage, kSpec)

}  // namespace vpipe
