#include "generative-models/minimax-h3/minimax-h3-text-encoder.h"

#include "generative-models/shared/stream-sizing.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/context-manager.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/p-h3-image.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/shared/comfy-checkpoint.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/fp8-expand.h"
#include "generative-models/shared/fp8-layout.h"
#include "generative-models/shared/fp8.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace vpipe {
namespace genai {

using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

// The Comfy-Org single-file encoder's `__metadata__` key. Unlike the DiT
// and the two VAEs, what it holds is NOT a config -- only
// `{"num_hidden_layers": 50, "output": "unnormalized_hidden_after_layer_50"}`,
// i.e. the tap and nothing else. Every architecture field has to come
// from the TENSOR SHAPES instead (see comfy_config_).
constexpr const char* kComfyKey = "minimax_h3_te";

// bf16 is the conditioner's residual element, so an f16 tower's rows
// have to be narrowed on the way in. Truncating (rather than rounding)
// matches every other splice in the tree.
inline std::uint16_t
f32_to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (std::uint16_t)(u >> 16);
}

// The released Qwen3-VL-32B vision tower, and the two PIXEL BUDGETS
// MiniMax-H3's processors carry.
//
// The budgets are the part worth stating: the tower's own defaults are
// Qwen's generic ones (3136 / 1003520 for images), and H3 ships bounds
// an order of magnitude larger, with a SECOND pair for video. Left at
// the defaults a reference image is downscaled to a fraction of the
// resolution the model was conditioned on -- which produces a perfectly
// ordinary-looking embedding from the wrong pixels.
//
// From processor/preprocessor_config.json and
// processor/video_preprocessor_config.json, alongside the vision_config
// a diffusers checkout also carries (and a Comfy-Org repack does not).
void
h3_vision_defaults_(MetalQwenVisionEncoder::Config& v)
{
  v.depth          = 27;
  v.hidden         = 1152;
  v.n_heads        = 16;         // head_dim 72 -- the bd128 zero-pad path
  v.intermediate   = 4304;
  v.patch_size     = 16;
  v.spatial_merge  = 2;
  v.temporal_patch = 2;
  v.out_hidden     = 5120;       // == the DiT's text_dim
  v.num_pos_embed  = 2304;
  v.deepstack_indexes = {8, 16, 24};
  v.min_pixels       = 65536;
  v.max_pixels       = 16777216;
  v.video_min_pixels = 4096;
  v.video_max_pixels = 25165824;
  // The conditioner runs bf16 end to end, so the tower has to as well:
  // its output is spliced into a bf16 residual stream, and an f16 tower
  // would carry a different rounding into it than the reference's.
  v.use_bf16 = true;
}

// Size a Config from the Comfy-Org encoder's TENSOR SHAPES.
//
// Every other Comfy-Org component here embeds a real config; this one
// embeds only the tap, so the architecture has to be measured. That is
// sound for the fields below -- each is a matrix dimension, so reading
// it wrong would not load -- but NOT for the two constants at the
// bottom, which no shape encodes. They keep the released Qwen3-VL-32B
// values, and a checkpoint that changed either would load and produce
// subtly wrong conditioning rather than fail, so they are named here
// instead of being silently inherited from a default.
//
// The file is also PRUNED to the tap: 50 layers, not 64. So the layer
// count read here is both `total_layers` and `tap` -- there is nothing
// past it to tap at.
// A single file of the encoder ComfyUI's tooling wrote WITHOUT the tap
// in its header -- Comfy-Org's NVFP4 AWQ repack carries no __metadata__
// at all -- told by its tensors: the text stack under "model.", its
// vision tower under "visual.", no config beside it.
bool
comfy_te_by_shape_(const std::string& path)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) ||
      fs::path(path).extension() != ".safetensors" ||
      fs::exists(fs::path(path).parent_path() / "config.json", ec)) {
    return false;
  }
  auto w = MetalLlamaWeights::open(path);
  return w.has_value() && w->has("model.embed_tokens.weight") &&
         w->has("model.layers.0.self_attn.q_proj.weight") &&
         w->has("model.layers.0.self_attn.q_norm.weight") &&
         w->has("visual.patch_embed.proj.weight");
}

bool
comfy_config_(const std::string& file, MiniMaxH3TextEncoder::Config& out,
              std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  auto wts = MetalLlamaWeights::open(file);
  if (!wts) { return fail("cannot open " + file); }
  auto dim = [&](const char* nm, int axis) -> int {
    const auto* i = wts->info(nm);
    if (i == nullptr || (int)i->shape.size() <= axis) { return 0; }
    return (int)i->shape[axis];
  };
  // The weight prefix is "model." here, not the diffusers
  // "model.language_model." -- Comfy-Org's conversion drops the
  // language_model segment. MetalQwenModel re-derives this from the
  // tensor names on its own; it is set explicitly so the probes below
  // and the embedding bind in load() agree with it.
  MetalQwenModel::Config& c = out.lm;
  c.weight_prefix = "model.";
  c.model_seg     = "";

  int layers = 0;
  while (dim(("model.layers." + std::to_string(layers) +
              ".input_layernorm.weight").c_str(), 0) > 0) {
    ++layers;
  }
  if (layers <= 0) { return fail(file + ": no model.layers.N.* tensors"); }
  out.total_layers = layers;
  out.tap          = layers;
  h3_vision_defaults_(out.vision);

  c.vocab     = dim("model.embed_tokens.weight", 0);
  c.hidden    = dim("model.embed_tokens.weight", 1);
  c.head_dim  = dim("model.layers.0.self_attn.q_norm.weight", 0);
  const int q  = dim("model.layers.0.self_attn.q_proj.weight", 0);
  const int kv = dim("model.layers.0.self_attn.k_proj.weight", 0);
  c.ffn_inner = dim("model.layers.0.mlp.gate_proj.weight", 0);
  if (c.hidden <= 0 || c.head_dim <= 0 || q <= 0 || kv <= 0 ||
      c.ffn_inner <= 0 || c.vocab <= 0) {
    return fail(file + ": cannot measure the encoder geometry from its "
                       "tensor shapes");
  }
  c.n_heads    = q / c.head_dim;
  c.n_kv_heads = kv / c.head_dim;
  c.rotary_dim = c.head_dim;
  out.text_dim = c.hidden;
  if (c.n_heads <= 0 || c.n_kv_heads <= 0 ||
      c.n_heads * c.head_dim != q || c.n_kv_heads * c.head_dim != kv) {
    return fail(file + ": q/k projection widths are not a whole number of "
                       "head_dim heads");
  }
  // NOT derivable from any shape. These are the released Qwen3-VL-32B
  // values, which is what this checkpoint is a repack of.
  c.rope_theta = 5.0e6f;
  c.rms_eps    = 1e-6f;
  return true;
}

// P-H3-Image's connector beside the encoder (`text_connector/`, a
// PH3ImageTextConnector): the taps it reads and the width it writes. No
// such directory is no connector -- MiniMax-H3's own conditioning -- and
// true; a connector this encoder cannot feed is false, with `err`.
bool
connector_config_(const std::filesystem::path& cd,
                  MiniMaxH3TextEncoder::Config& out, std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  std::ifstream in(cd / "config.json");
  if (!in) { return true; }
  FlexData cfg;
  try {
    cfg = FlexData::from_json(in);
  } catch (...) {
    return fail("cannot parse " + (cd / "config.json").string());
  }
  if (!cfg.is_object()) { return true; }
  auto o = cfg.as_object();
  {
    const FlexData c =
        o.contains("_class_name") ? o.at("_class_name") : FlexData();
    if (!c.is_string() || c.as_string("") != ph3::kConnectorClass) {
      return true;
    }
  }
  std::vector<int> taps = {13, 19, 25, 31, 36};   // the class's default
  if (o.contains("hidden_state_indices")) {
    FlexData a = o.at("hidden_state_indices");
    if (a.is_array()) {
      taps.clear();
      for (auto e : a.as_array()) { taps.push_back((int)e.as_int(-1)); }
    }
  }
  const int hidden = o.contains("text_hidden_size")
                         ? (int)o.at("text_hidden_size").as_int(0)
                         : out.lm.hidden;
  const int width = o.contains("out_channels")
                        ? (int)o.at("out_channels").as_int(0)
                        : 5120;
  if (taps.empty() || hidden != out.lm.hidden || width <= 0) {
    return fail(cd.string() + ": the connector reads " +
                std::to_string(taps.size()) + " taps of " +
                std::to_string(hidden) + " where the encoder is " +
                std::to_string(out.lm.hidden) + " wide");
  }
  for (std::size_t i = 0; i < taps.size(); ++i) {
    const int t = taps[i];
    // 0 is the embedding output, which the taps forward does not give;
    // the forward takes its layers in order, once each.
    if (i > 0 && t <= taps[i - 1]) {
      return fail(cd.string() + ": the connector's taps are not strictly "
                  "increasing");
    }
    if (t < 1 || t > out.total_layers) {
      return fail(cd.string() + ": tap " + std::to_string(t) +
                  " is outside the encoder's 1 .. " +
                  std::to_string(out.total_layers));
    }
  }
  out.taps      = taps;
  out.tap       = *std::max_element(taps.begin(), taps.end());
  out.text_dim  = width;
  out.connector = cd.string();
  return true;
}

}  // namespace

std::size_t
MiniMaxH3TextEncoder::streaming_floor_bytes(const std::string& enc_dir)
{
  auto wts = MetalLlamaWeights::open_model(enc_dir);
  if (!wts.has_value()) { return 0; }
  // BOTH spellings, for the same reason load() binds the embedding under
  // two names: the diffusers checkpoint nests the text stack under
  // `model.language_model.`, Comfy-Org's conversion drops that segment.
  // A stem that matches nothing yields 0, so trying both cannot
  // mis-measure either layout -- but measuring only the repack's
  // spelling reports NO floor for the RELEASED checkpoint, and a floor
  // of zero is not "unknown", it is "this cannot be reduced".
  //
  // MEASURED on MiniMaxAI/MiniMax-H3 FL2VA: the 63624 MB encoder
  // streams to 5963, and counting it whole put the conditioning phase
  // at 64201 MB -- a peak reported against a graph that then ran to
  // completion, because the encoder had been streaming its layers all
  // along.
  // And a third spelling, the bare `language_model.layers.` of the
  // Qwen3-VL / Qwen3.5 encoders Krea-2 and MOSS-Image ship: matching
  // neither of the above gave both NO floor, so their encoders -- which
  // always stream their layers -- were planned whole (MOSS-Image's 16 GB
  // against a ~2.8 GB floor put a 16 GB box's conditioning phase over
  // its RAM).
  //
  // The floor the LOADER keeps, which depends on how it streams: a stack
  // the raw-source path serves holds a slot pair of sources and products,
  // anything else the prefill path's layer at a time
  // (MetalQwenModel::stream_floor_bytes).
  for (const char* stem : {"model.language_model.layers.",
                           "model.layers.", "language_model.layers."}) {
    const std::size_t f = MetalQwenModel::stream_floor_bytes(*wts, stem);
    if (f > 0) { return f; }
  }
  return 0;
}

std::size_t
MiniMaxH3TextEncoder::presentation_bytes(const Config& c, int n,
                                         int vision_rows, int n_deepstack,
                                         bool matrix_cores, bool dense)
{
  if (n <= 0) { return 0; }
  const std::size_t N = (std::size_t)n, H = (std::size_t)c.lm.hidden;
  const std::size_t taps = std::max<std::size_t>(c.taps.size(), 1);
  std::size_t b = N * H * 2                          // the embedding rows
                  + taps * N * H * 2                 // the taps
                  + 2 * N * (std::size_t)c.lm.rotary_dim * 2;  // cos / sin
  b += (std::size_t)std::max(n_deepstack, 0) *
       (std::size_t)std::max(vision_rows, 0) * H * 2;
  // A taps forward is forward_chunk_ over all n rows (one pass), its K/V
  // in the context's paged pool, the MLP's second buffer (a dense, mixed
  // or k-quant stack's; booked for a pack too -- the config cannot tell
  // a mixed one), the dequant scratch only where the stack is quantized
  // (`dense` says which).
  b += MetalQwenModel::run_bytes(c.lm, n, 1, /*one_pass=*/true,
                                 /*plain_mlp=*/true, matrix_cores, n, dense);
  if (!c.connector.empty()) {
    // [n, text_dim] bf16, and connect()'s 256-row f32 block on the host.
    b += N * (std::size_t)c.text_dim * 2 +
         256 * (taps * H + (std::size_t)c.text_dim) * 4;
  }
  return b;
}

bool
MiniMaxH3TextEncoder::dense_checkpoint(const Config& c,
                                       const std::string& enc_dir)
{
  if (c.lm.load_quant_bits == 8) { return false; }
  auto wts = MetalLlamaWeights::open_model(c.weights.empty() ? enc_dir
                                                             : c.weights);
  if (!wts.has_value()) { return false; }
  // streaming_floor_bytes' spellings: the release, Comfy-Org's repack, the
  // bare Qwen3-VL / Qwen3.5 stacks.
  for (const char* stem : {"model.language_model.layers.",
                           "model.layers.", "language_model.layers."}) {
    const std::string l0 = std::string(stem) + "0.mlp.down_proj";
    if (wts->has(l0 + ".weight") || wts->has(l0 + ".scales")) {
      return MetalQwenModel::dense_checkpoint(*wts, stem);
    }
  }
  return false;
}

std::string
MiniMaxH3TextEncoder::resolve_encoder_dir(const std::string& path)
{
  namespace fs = std::filesystem;
  fs::path p(path);
  {
    const std::string f = comfy::resolve_component(path, "text_encoders",
                                                   kComfyKey, {"qwen3vl"});
    if (!f.empty()) { return f; }
  }
  if (!fs::is_directory(p)) { return path; }
  // A QUANTIZED repack: model-quantize keeps the repack's role subdirs and
  // writes the quantized component as a directory checkpoint inside its own,
  // so `text_encoders/` holds config.json + shards rather than one
  // .safetensors. A source repo has no config.json there, so this and the
  // repack probe above never both match.
  if (fs::exists(p / "text_encoders" / "config.json")) {
    return (p / "text_encoders").string();
  }
  if (fs::exists(p / "config.json") &&
      (fs::exists(p / "model.safetensors.index.json") ||
       fs::exists(p / "model.safetensors"))) {
    return p.string();                                  // already text_encoder
  }
  if (fs::exists(p / "text_encoder" / "config.json")) {
    return (p / "text_encoder").string();               // a partition root
  }
  // EITHER partition's copy of the encoder. MiniMaxAI publishes `FL2VA/`
  // and `Ref2VA/` as complete pipelines, so each ships its own 62 GB
  // Qwen3-VL-32B -- the same encoder, at the same shard count, for both
  // tasks. Which copy answers therefore does not matter; that a Ref2VA-
  // only checkout resolves at all does. Probing FL2VA alone reported no
  // encoder for one, and a conditioner with no encoder is a graph that
  // cannot start.
  //
  // No partition argument for the same reason: unlike the DiT, there is
  // no wrong answer here to protect against.
  for (const char* part : {"FL2VA", "Ref2VA"}) {
    if (fs::exists(p / part / "text_encoder" / "config.json")) {
      return (p / part / "text_encoder").string();
    }
  }
  return path;
}

bool
MiniMaxH3TextEncoder::config_from_json(const std::string& enc_dir, Config& out,
                                       std::string* err)
{
  namespace fs = std::filesystem;
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  const fs::path dir(resolve_encoder_dir(enc_dir));
  // The Comfy-Org single file: no config.json, and its `__metadata__`
  // carries only the tap -- so the geometry is measured off the tensor
  // shapes instead. See comfy_config_.
  if (comfy::is_component(dir.string(), kComfyKey) ||
      comfy_te_by_shape_(dir.string())) {
    MiniMaxH3TextEncoder::Config c;
    if (!comfy_config_(dir.string(), c, err)) { return false; }
    // The invariant fields, shared with the diffusers path below: a
    // stock Qwen3-VL text stack, backbone only, read for an
    // intermediate hidden state rather than for tokens.
    MetalQwenModel::Config& lm = c.lm;
    lm.full_attn_interval = 1;
    lm.dense = true;
    lm.use_bf16 = true;
    lm.qk_norm = true;
    lm.attention_bias = false;
    lm.attn_output_gate = false;
    lm.zero_centered_norm = false;
    lm.tie_embeddings = false;
    lm.backbone_only = true;
    lm.max_seq = 4096;
    lm.page_tokens = 256;
    lm.n_layers = c.tap;
    out = std::move(c);
    return true;
  }
  std::ifstream f(dir / "config.json");
  if (!f) { return fail("cannot open " + (dir / "config.json").string()); }
  FlexData cfg;
  try {
    cfg = FlexData::from_json(f);
  } catch (...) {
    return fail("cannot parse " + (dir / "config.json").string());
  }
  if (!cfg.is_object()) { return fail("encoder config is not a JSON object"); }
  auto root = cfg.as_object();

  MetalQwenModel::Config& c = out.lm;
  // A stock Qwen3-VL text stack: dense SwiGLU, GQA with per-head q/k
  // RMS, no attention bias and no output gate.
  c.full_attn_interval = 1;
  c.dense = true;
  c.use_bf16 = true;
  c.qk_norm = true;
  c.attention_bias = false;
  c.attn_output_gate = false;
  c.zero_centered_norm = false;
  c.tie_embeddings = false;
  // Nothing past the tap runs, so there is no head to load. This is also
  // what lets the layer count below be the TAP rather than the
  // checkpoint's depth.
  c.backbone_only = true;
  c.weight_prefix = "model.language_model.";
  c.model_seg = "";
  c.max_seq = 4096;
  c.page_tokens = 256;
  c.rms_eps = 1e-6f;

  if (!root.contains("text_config")) {
    return fail("no text_config in the encoder config: this does not look "
                "like a Qwen3-VL checkpoint");
  }
  FlexData tcd = root.at("text_config");
  if (!tcd.is_object()) { return fail("text_config is not an object"); }
  auto o = tcd.as_object();
  auto geti = [&](const char* k, int d) {
    return o.contains(k) ? (int)o.at(k).as_int(d) : d;
  };
  auto getf = [&](const char* k, float d) {
    return o.contains(k) ? (float)o.at(k).as_real(d) : d;
  };
  h3_vision_defaults_(out.vision);
  out.total_layers = geti("num_hidden_layers", 64);
  c.hidden      = geti("hidden_size", 5120);
  c.n_heads     = geti("num_attention_heads", 64);
  c.n_kv_heads  = geti("num_key_value_heads", 8);
  c.head_dim    = geti("head_dim", c.n_heads > 0 ? c.hidden / c.n_heads : 128);
  c.rotary_dim  = c.head_dim;
  c.ffn_inner   = geti("intermediate_size", 25600);
  c.vocab       = geti("vocab_size", 151936);
  c.rope_theta  = getf("rope_theta", 5.0e6f);
  c.rms_eps     = getf("rms_norm_eps", c.rms_eps);
  out.text_dim  = c.hidden;
  if (root.contains("tie_word_embeddings")) {
    c.tie_embeddings = root.at("tie_word_embeddings").as_bool(false);
  }
  // A quantized encoder (model-quantize target=text_encoder). The loader
  // auto-detects quantized-vs-dense weights, but it needs the bit width
  // to pick the w4g64 vs w8g64 kernel -- left at the default a 8-bit
  // checkpoint decodes with the 4-bit kernel and returns garbage rather
  // than failing, so read it rather than assuming.
  if (root.contains("quantization")) {
    FlexData q = root.at("quantization");
    if (q.is_object()) {
      auto qo = q.as_object();
      const int b = qo.contains("bits") ? (int)qo.at("bits").as_int(0) : 0;
      if (b == 4 || b == 8) { c.quant_bits = b; out.quantized = true; }
    }
  }
  // P-H3-Image: a connector beside the encoder names its taps (and the
  // width the DiT reads). The encoder is a stock Qwen3-VL either way.
  if (!connector_config_(dir.parent_path() / "text_connector", out, err)) {
    return false;
  }
  if (out.tap <= 0 || out.tap > out.total_layers) {
    return fail("tap layer " + std::to_string(out.tap) + " is outside the "
                "checkpoint's " + std::to_string(out.total_layers) +
                " layers");
  }
  // The vision tower, when the checkpoint describes one. Its defaults
  // are already the released geometry (see h3_vision_defaults_), so a
  // config without a vision_config is not an error -- Comfy-Org's
  // repack has none and still carries all 351 tower tensors.
  if (root.contains("vision_config")) {
    FlexData v = root.at("vision_config");
    if (v.is_object()) {
      auto vo = v.as_object();
      auto vget = [&](const char* k, int d) {
        return vo.contains(k) ? (int)vo.at(k).as_int(d) : d;
      };
      MetalQwenVisionEncoder::Config& vc = out.vision;
      vc.depth          = vget("depth", vc.depth);
      vc.hidden         = vget("hidden_size", vc.hidden);
      vc.n_heads        = vget("num_heads", vc.n_heads);
      vc.patch_size     = vget("patch_size", vc.patch_size);
      vc.spatial_merge  = vget("spatial_merge_size", vc.spatial_merge);
      vc.temporal_patch = vget("temporal_patch_size", vc.temporal_patch);
      vc.out_hidden     = vget("out_hidden_size", vc.out_hidden);
      vc.num_pos_embed  = vget("num_position_embeddings", vc.num_pos_embed);
      vc.intermediate   = vget("intermediate_size", vc.intermediate);
      if (vo.contains("deepstack_visual_indexes")) {
        FlexData di = vo.at("deepstack_visual_indexes");
        if (di.is_array()) {
          std::vector<int> ix;
          for (auto e : di.as_array()) { ix.push_back((int)e.as_int(-1)); }
          if (!ix.empty()) { vc.deepstack_indexes = std::move(ix); }
        }
      }
    }
  }

  // Load exactly as deep as the tap. Layers past it never run.
  c.n_layers = out.tap;
  return true;
}

MiniMaxH3TextEncoder::~MiniMaxH3TextEncoder() = default;

std::unique_ptr<MetalQwenVisionEncoder>
MiniMaxH3TextEncoder::load_vision(const std::string& enc_dir, MetalCompute* mc,
                                  const Config& cfg, std::string* err)
{
  auto fail = [&](std::string m) -> std::unique_ptr<MetalQwenVisionEncoder> {
    if (err != nullptr) { *err = std::move(m); }
    return nullptr;
  };
  if (mc == nullptr) { return fail("no metal compute"); }
  const std::string dir =
      cfg.weights.empty() ? resolve_encoder_dir(enc_dir) : cfg.weights;
  auto ws = WeightSet::open(dir, mc->session());
  if (!ws) { return fail("cannot open " + dir); }

  // Two spellings of the same tower, as everywhere else in this file:
  // the diffusers checkpoint nests it under `model.visual.`, Comfy-Org's
  // conversion drops the `model.` segment. Probed rather than assumed
  // because a wrong prefix loads NOTHING and the tower would come back
  // as a plain load failure with no hint which layout was expected.
  MetalQwenVisionEncoder::Config vc = cfg.vision;
  const char* found = nullptr;
  for (const char* p : {"visual.", "model.visual."}) {
    if (ws->src().info(std::string(p) + "patch_embed.proj.weight") != nullptr) {
      found = p;
      break;
    }
  }
  if (found == nullptr) {
    return fail("no vision tower in " + dir +
                " (looked for visual. and model.visual.)");
  }
  vc.weight_prefix = found;

  auto tower = MetalQwenVisionEncoder::load(std::move(ws), mc, vc);
  if (!tower) { return fail("the vision tower failed to build"); }
  return tower;
}

std::unique_ptr<MiniMaxH3TextEncoder>
MiniMaxH3TextEncoder::load(const std::string& enc_dir, MetalCompute* mc,
                           SessionContextIntf* session, const Config& cfg)
{
  if (mc == nullptr) { return nullptr; }
  const std::string dir = resolve_encoder_dir(enc_dir);
  auto m = std::unique_ptr<MiniMaxH3TextEncoder>(new MiniMaxH3TextEncoder());
  m->_mc = mc;
  m->_cfg = cfg;
  if (m->_cfg.tap <= 0 || m->_cfg.tap > m->_cfg.total_layers) {
    return nullptr;
  }
  m->_cfg.lm.n_layers = m->_cfg.tap;

  m->_ws = open_weight_set(cfg.weights.empty() ? dir : cfg.weights,
                           session);
  if (!m->_ws) { return nullptr; }
  m->_lm = MetalQwenModel::load(m->_ws, mc, m->_cfg.lm);
  if (!m->_lm) { return nullptr; }

  // The embedding table is not part of a backbone-only load, so bind it
  // here. It comes from the same set, so a peer naming this checkpoint
  // shares the bytes rather than mapping a second copy. Two spellings:
  // the diffusers checkpoint nests the text stack under
  // `model.language_model.`, Comfy-Org's conversion drops that segment.
  //
  // Its rows are copied straight into the backbone's bf16 input, so the
  // table must BE bf16: a Draw Things .ckpt stores f16, whose rows read
  // as bf16 are noise. Such a table is converted once (rounded; the f16
  // came from a bf16 original, so this gives that original back).
  for (const char* nm : {"model.language_model.embed_tokens.weight",
                         "model.embed_tokens.weight"}) {
    const auto* ti = m->_ws->src().info(nm);
    if (ti == nullptr) { continue; }
    if (ti->dtype == "BF16") {
      m->_embed = m->_ws->tensor(nm, mc, WeightSet::Residency::Copied);
    } else if (ti->dtype == "I8" || ti->dtype == "U8" ||
               fp8::format_of(ti->dtype) != fp8::Format::kNone) {
      // ComfyUI's int8 table (a record, a scale a row: the NVFP4 AWQ
      // repack's) or FP8: decoded once, to the bf16 a dense conversion of
      // the file holds.
      WeightSet& ws = *m->_ws;
      m->_embed = ws.derived(std::string(kComfyKey) + "/embed-bf16/" + nm,
                             [&]() -> SharedBuffer {
        const std::size_t n = fp8::logical_numel(ws.src(), nm);
        SharedBuffer out = mc->make_shared_buffer(n * 2);
        if (out.empty() ||
            !fp8::decode_tensor_bf16(
                ws.src(), nm, static_cast<std::uint16_t*>(out.contents()), n,
                nullptr)) {
          return {};
        }
        return out;
      });
    } else if (ti->dtype == "F16" || ti->dtype == "F32") {
      WeightSet& ws = *m->_ws;
      m->_embed = ws.derived(std::string(kComfyKey) + "/embed-bf16/" + nm,
                             [&]() -> SharedBuffer {
        SharedBuffer raw = ws.read(nm, mc, WeightSet::Residency::Copied);
        std::size_t n = 1;
        for (auto d : ti->shape) { n *= (std::size_t)d; }
        const bool f32 = ti->dtype == "F32";
        if (raw.empty() || raw.byte_size() < n * (f32 ? 4 : 2)) { return {}; }
        SharedBuffer out = mc->make_shared_buffer(n * 2);
        if (out.empty()) { return {}; }
        const auto* src = static_cast<const std::uint8_t*>(raw.contents());
        auto* d = static_cast<std::uint16_t*>(out.contents());
        for (std::size_t i = 0; i < n; ++i) {
          float f;
          if (f32) {
            std::memcpy(&f, src + i * 4, 4);
          } else {
            _Float16 h;
            std::memcpy(&h, src + i * 2, 2);
            f = (float)h;
          }
          std::uint32_t u;
          std::memcpy(&u, &f, 4);
          d[i] = (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        return out;
      });
    }
    if (!m->_embed.empty()) { break; }
  }
  if (m->_embed.empty()) { return nullptr; }

  // The tokenizer. A diffusers text_encoder/ ships its own; the
  // Comfy-Org repack ships NONE -- it is weights only -- so the search
  // also covers the repo root and a tokenizer/ beside it, which is
  // where a user pairing the repack with MiniMaxAI's tokenizer would
  // put one. Missing, this fails LOUDLY rather than returning a nullptr
  // the caller has to guess the meaning of: encode(prompt) genuinely
  // cannot work, and "no tokenizer" is a fixable setup problem where a
  // bare load failure reads as an unsupported checkpoint.
  namespace fs = std::filesystem;
  const fs::path d(dir);
  const fs::path base = fs::is_directory(d) ? d : d.parent_path();
  const fs::path root = base.parent_path();
  if (!cfg.tokenizer.empty() && fs::exists(cfg.tokenizer)) {
    m->_tok = Tokenizer::from_huggingface_json(cfg.tokenizer, session);
  }
  for (const fs::path& p : {base / "tokenizer.json",
                            base / "tokenizer" / "tokenizer.json",
                            root / "tokenizer.json",
                            root / "tokenizer" / "tokenizer.json"}) {
    if (m->_tok) { break; }
    if (fs::exists(p)) {
      m->_tok = Tokenizer::from_huggingface_json(p.string(), session);
      if (m->_tok) { break; }
    }
  }
  if (!m->_tok) {
    if (session != nullptr) {
      session->warn(fmt(
          "MiniMaxH3TextEncoder: no tokenizer.json for '{}' -- looked in "
          "'{}' and '{}' (and their tokenizer/ subdirs). The Comfy-Org "
          "repack ships weights only; copy MiniMaxAI/MiniMax-H3's "
          "FL2VA/text_encoder/tokenizer.json next to it",
          dir, base.string(), root.string()));
    }
    return nullptr;
  }

  // P-H3-Image's connector, every tensor f32 as stored and cached in the
  // connector's own set (the manager sees them), and the encoder's final
  // norm when a tap is the normed state -- read, not kept as a tensor:
  // the normed tap is a host pass.
  if (!m->_cfg.connector.empty()) {
    const auto& cc = m->_cfg;
    m->_conn_ws = open_weight_set(cc.connector, session);
    if (!m->_conn_ws) { return nullptr; }
    const std::size_t in = cc.taps.size() * (std::size_t)cc.lm.hidden;
    const std::size_t outw = (std::size_t)cc.text_dim;
    auto f32 = [&](const char* nm, std::size_t n) -> SharedBuffer {
      const auto* ti = m->_conn_ws->src().info(nm);
      if (ti == nullptr || ti->dtype != "F32" ||
          (std::size_t)ti->nbytes != n * 4) {
        if (session != nullptr) {
          session->warn(fmt("MiniMaxH3TextEncoder: the connector's '{}' is "
                            "missing or not {} f32 values", nm, n));
        }
        return {};
      }
      return m->_conn_ws->tensor(nm, mc, WeightSet::Residency::Copied);
    };
    m->_in_mean  = f32("input_mean", in);
    m->_in_std   = f32("input_std", in);
    m->_proj     = f32("proj.weight", in * outw);
    m->_out_mean = f32("output_mean", outw);
    m->_out_std  = f32("output_std", outw);
    m->_sink     = f32("sink_embedding", outw);
    if (m->_in_mean.empty() || m->_in_std.empty() || m->_proj.empty() ||
        m->_out_mean.empty() || m->_out_std.empty() || m->_sink.empty()) {
      return nullptr;
    }
    if (std::find(cc.taps.begin(), cc.taps.end(), cc.total_layers) !=
        cc.taps.end()) {
      for (const char* nm : {"model.language_model.norm.weight",
                             "model.norm.weight"}) {
        const auto* ti = m->_ws->src().info(nm);
        if (ti == nullptr) { continue; }
        SharedBuffer raw = m->_ws->read(nm, mc, WeightSet::Residency::Copied);
        const std::size_t H = (std::size_t)cc.lm.hidden;
        if (raw.empty() || ti->dtype != "BF16" || raw.byte_size() < H * 2) {
          break;
        }
        const auto* b = static_cast<const std::uint16_t*>(raw.contents());
        m->_final_norm.resize(H);
        for (std::size_t i = 0; i < H; ++i) {
          const std::uint32_t u = (std::uint32_t)b[i] << 16;
          std::memcpy(&m->_final_norm[i], &u, 4);
        }
        break;
      }
      if (m->_final_norm.empty()) {
        if (session != nullptr) {
          session->warn(fmt("MiniMaxH3TextEncoder: the connector reads the "
                            "normed last state and the encoder has no bf16 "
                            "final norm"));
        }
        return nullptr;
      }
    }
  }

  if (session != nullptr) {
    session->log_debug(
        fmt("MiniMaxH3TextEncoder: Qwen3-VL hidden {} x {} heads ({} kv), "
            "tapped at layer {} of {} -- {} layers loaded",
            m->_cfg.lm.hidden, m->_cfg.lm.n_heads, m->_cfg.lm.n_kv_heads,
            m->_cfg.tap, m->_cfg.total_layers, m->_cfg.lm.n_layers));
  }
  return m;
}

std::vector<std::int32_t>
MiniMaxH3TextEncoder::tokenize(std::string_view prompt) const
{
  if (!_tok) { return {}; }
  // Tokenizer::encode adds no BOS/EOS of its own, which IS the
  // reference's `add_special_tokens=False`.
  std::vector<std::int32_t> ids = _tok->encode(prompt);
  if (_cfg.max_tokens > 0 && (int)ids.size() > _cfg.max_tokens) {
    ids.resize((std::size_t)_cfg.max_tokens);
  }
  return ids;
}

SharedBuffer
MiniMaxH3TextEncoder::encode_ids(const std::vector<std::int32_t>& ids,
                                 std::string* err)
{
  auto fail = [&](std::string m) -> SharedBuffer {
    if (err != nullptr) { *err = std::move(m); }
    return {};
  };
  if (!_lm || _embed.empty()) { return fail("encoder is not loaded"); }
  const int n = (int)ids.size();
  if (n <= 0) { return fail("empty prompt"); }
  if (n > _cfg.lm.max_seq) {
    return fail("prompt is " + std::to_string(n) + " tokens, past the " +
                std::to_string(_cfg.lm.max_seq) + "-token pool");
  }
  const int H = _cfg.lm.hidden;
  const std::size_t vocab = _embed.byte_size() / ((std::size_t)H * 2);

  SharedBuffer x = _mc->make_shared_buffer((std::size_t)n * H * 2);
  if (x.empty()) { return fail("embedding allocation failed"); }
  {
    const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
    auto* xb = static_cast<std::uint8_t*>(x.contents());
    for (int i = 0; i < n; ++i) {
      const std::int32_t id = ids[(std::size_t)i];
      if (id < 0 || (std::size_t)id >= vocab) {
        return fail("token id " + std::to_string(id) + " is outside the "
                    "vocabulary");
      }
      std::memcpy(xb + (std::size_t)i * H * 2,
                  tbl + (std::size_t)id * H * 2, (std::size_t)H * 2);
    }
  }

  // The tap is 0-INDEXED over layers; HF's output_hidden_states[k] is
  // the residual after layer k-1. So conditioning on hidden_states[50]
  // means tapping after 0-indexed layer 49.
  const std::vector<int> taps = tap_layers_();
  ContextManager* cm = _lm->context_manager();
  if (cm == nullptr) { return fail("encoder has no context manager"); }
  const ContextId cid = cm->acquire_root();
  const std::uint64_t t0 = perf_flops::now_ns();
  SharedBuffer h = _lm->forward_embeddings_taps(cid, x, n, taps);
  cm->release(cid);
  if (h.empty()) { return fail("encoder forward failed"); }
  credit_(n, t0);
  return finish_(std::move(h), n, err);
}

std::uint64_t
MiniMaxH3TextEncoder::prefill_flops(const MetalQwenModel::Config& lm,
                                    int layers, int n)
{
  if (layers <= 0 || n <= 0) { return 0; }
  const long long H = lm.hidden, F = lm.ffn_inner;
  const long long qd = (long long)lm.qd() * (lm.attn_output_gate ? 2 : 1);
  const long long kd = lm.kd();
  const std::uint64_t layer =
      gemm_flops(n, qd, H) + 2 * gemm_flops(n, kd, H) +
      gemm_flops(n, H, lm.qd()) + gemm_flops(n, 2 * F, H) +
      gemm_flops(n, H, F) +
      attention_flops(lm.n_heads, causal_pairs(n, 0), lm.head_dim);
  return layer * (std::uint64_t)layers;
}

void
MiniMaxH3TextEncoder::credit_(int n, std::uint64_t t0_ns)
{
  // The forward runs to its deepest tap and no further.
  int layers = 0;
  for (int t : tap_layers_()) { layers = std::max(layers, t + 1); }
  layers = std::min(layers, _cfg.lm.n_layers);
  const std::uint64_t f = prefill_flops(_cfg.lm, layers, n);
  if (f == 0 || !perf_flops::available()) { return; }
  _flops += f;
  perf_flops::credit(perf_flops::kGpu, f, t0_ns, perf_flops::now_ns());
}

std::vector<int>
MiniMaxH3TextEncoder::tap_layers_() const
{
  if (_cfg.taps.empty()) { return {_cfg.tap - 1}; }
  // HF index t is the output of 0-indexed layer t - 1; the normed state
  // (t == total_layers) is the last layer's output, normed afterwards.
  std::vector<int> out;
  for (int t : _cfg.taps) { out.push_back(t - 1); }
  return out;
}

SharedBuffer
MiniMaxH3TextEncoder::finish_(SharedBuffer h, int n, std::string* err) const
{
  if (!has_connector()) { return h; }
  return connect(h, n, err);
}

// PH3ImageTextConnector.forward, in its own precision: the taps (bf16,
// as the encoder emits them) widened to f32 and concatenated per row,
// standardized, projected by one f32 GEMM, destandardized, the first
// row replaced by the sink, rounded to bf16 once -- the reference's
// `.to(text_encoder.dtype)`. The normed tap is the encoder's own
// Qwen3VLTextRMSNorm: f32 statistics, the normed value rounded to bf16,
// times the bf16 weight, rounded again. No FMA contraction anywhere a
// reference op rounds between a multiply and an add.
#pragma clang fp contract(off)
SharedBuffer
MiniMaxH3TextEncoder::connect(const SharedBuffer& taps, int n,
                              std::string* err) const
{
  auto fail = [&](std::string m) -> SharedBuffer {
    if (err != nullptr) { *err = std::move(m); }
    return {};
  };
  if (!has_connector() || _proj.empty()) {
    return fail("this encoder has no connector");
  }
  const std::size_t T = _cfg.taps.size();
  const std::size_t H = (std::size_t)_cfg.lm.hidden;
  const std::size_t IN = T * H, OUT = (std::size_t)_cfg.text_dim;
  if (n <= 0 || taps.byte_size() < T * (std::size_t)n * H * 2) {
    return fail("the taps are smaller than " + std::to_string(T) + " x " +
                std::to_string(n) + " x " + std::to_string(H));
  }
  auto bf = [](std::uint16_t b) {
    const std::uint32_t u = (std::uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  auto rne = [](float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  };
  const auto* src = static_cast<const std::uint16_t*>(taps.contents());
  const float eps = _cfg.lm.rms_eps;
  for (std::size_t t = 0; t < T; ++t) {
    if (_cfg.taps[t] == _cfg.total_layers && _final_norm.size() != H) {
      return fail("the normed tap needs the encoder's final norm");
    }
  }
  SharedBuffer out = _mc->make_shared_buffer((std::size_t)n * OUT * 2);
  if (out.empty()) { return fail("conditioning allocation failed"); }
  const float* mu = static_cast<const float*>(_in_mean.contents());
  const float* sd = static_cast<const float*>(_in_std.contents());
  const float* om = static_cast<const float*>(_out_mean.contents());
  const float* os = static_cast<const float*>(_out_std.contents());
  const float* sk = static_cast<const float*>(_sink.contents());
  auto* d = static_cast<std::uint16_t*>(out.contents());
  // A BLOCK of rows at a time: the concatenated input is 51 KB a row and
  // the projection's output 20 KB, so a whole edit presentation (~10k
  // rows) held at once was ~0.7 GB of host memory no plan books. Rows are
  // independent; the block changes nothing but the footprint.
  constexpr int kBlock = 256;
  std::vector<float> x((std::size_t)kBlock * IN);
  std::vector<float> y((std::size_t)kBlock * OUT);
  for (int r0 = 0; r0 < n; r0 += kBlock) {
    const int nb = std::min(kBlock, n - r0);
    for (std::size_t t = 0; t < T; ++t) {
      const bool normed = _cfg.taps[t] == _cfg.total_layers;
      for (int j = 0; j < nb; ++j) {
        const std::uint16_t* row =
            src + (t * (std::size_t)n + (std::size_t)(r0 + j)) * H;
        float* dst = x.data() + (std::size_t)j * IN + t * H;
        if (!normed) {
          for (std::size_t i = 0; i < H; ++i) { dst[i] = bf(row[i]); }
          continue;
        }
        double ss = 0.0;
        for (std::size_t i = 0; i < H; ++i) {
          const double v = bf(row[i]);
          ss += v * v;
        }
        const float var = (float)(ss / (double)H);
        const float rs = 1.0f / std::sqrt(var + eps);
        for (std::size_t i = 0; i < H; ++i) {
          const float v = bf(rne(bf(row[i]) * rs));
          dst[i] = bf(rne(_final_norm[i] * v));
        }
      }
    }
    for (int j = 0; j < nb; ++j) {
      float* row = x.data() + (std::size_t)j * IN;
      for (std::size_t i = 0; i < IN; ++i) {
        row[i] = (row[i] - mu[i]) / sd[i];
      }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nb, (int)OUT,
                (int)IN, 1.0f, x.data(), (int)IN,
                static_cast<const float*>(_proj.contents()), (int)IN, 0.0f,
                y.data(), (int)OUT);
    for (int j = 0; j < nb; ++j) {
      const int r = r0 + j;
      for (std::size_t o = 0; o < OUT; ++o) {
        const float scaled = y[(std::size_t)j * OUT + o] * os[o];
        const float v = r == 0 ? sk[o] : scaled + om[o];
        d[(std::size_t)r * OUT + o] = rne(v);
      }
    }
  }
  return out;
}
#pragma clang fp contract(on)

std::vector<float>
MiniMaxH3TextEncoder::video_block_seconds(int num_sampled_frames,
                                          float sample_fps, int temporal_patch)
{
  std::vector<float> out;
  if (num_sampled_frames <= 0 || !(sample_fps > 0.0f) || temporal_patch <= 0) {
    return out;
  }
  // The reference pads the timestamp list by REPEATING the last one so
  // it divides, then labels each group with the mean of its members --
  // so a trailing odd frame is labelled with its own time, not with a
  // time no frame is at.
  const int padded = ((num_sampled_frames + temporal_patch - 1) /
                      temporal_patch) * temporal_patch;
  auto stamp = [&](int j) {
    return (float)(std::min(j, num_sampled_frames - 1)) / sample_fps;
  };
  for (int i = 0; i < padded; i += temporal_patch) {
    out.push_back((stamp(i) + stamp(i + temporal_patch - 1)) * 0.5f);
  }
  return out;
}

bool
MiniMaxH3TextEncoder::build_presentation(const std::vector<Reference>& refs,
                                         std::string_view prompt,
                                         Presentation* out,
                                         std::string* err) const
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (out == nullptr) { return fail("null output"); }
  if (!_tok) { return fail("encoder has no tokenizer"); }
  // No references is the prompt-only form, and it needs no special
  // case: the loop below emits nothing, so the presentation is the
  // prompt verbatim, tagged text, on a plain 1-D rotary layout -- which
  // is exactly what encode() tokenizes.

  const std::int32_t vs = _tok->special_token_id("<|vision_start|>");
  const std::int32_t ve = _tok->special_token_id("<|vision_end|>");
  const std::int32_t ip = _tok->special_token_id("<|image_pad|>");
  const std::int32_t vp = _tok->special_token_id("<|video_pad|>");
  if (vs < 0 || ve < 0 || ip < 0 || vp < 0) {
    return fail("this tokenizer has no Qwen3-VL vision markers");
  }

  Presentation P;
  std::vector<std::int32_t>& ids = P.ids;
  std::vector<int>&          tags = P.tags;
  auto emit_text = [&](const std::string& str) {
    // tokenize(): the label or prompt alone, truncated as the encoder's
    // config says (MiniMax-H3-Image: each at most 4096 tokens).
    const std::vector<std::int32_t> t = tokenize(str);
    ids.insert(ids.end(), t.begin(), t.end());
    tags.insert(tags.end(), t.size(), minimax_h3::kTextTag);
  };
  auto emit_vision = [&](std::int32_t pad, int rows,
                         const MetalQwenVisionEncoder::Result* vis, int cell,
                         int mh, int mw) {
    ids.push_back(vs);
    tags.push_back(minimax_h3::kVideoTag);
    Presentation::Run r;
    r.start = (int)ids.size();
    r.rows  = rows;
    r.mh = mh; r.mw = mw; r.cell = cell; r.vision = vis;
    P.runs.push_back(r);
    ids.insert(ids.end(), (std::size_t)rows, pad);
    tags.insert(tags.end(), (std::size_t)rows, minimax_h3::kVideoTag);
    ids.push_back(ve);
    tags.push_back(minimax_h3::kVideoTag);
  };

  int n_image = 0, n_video = 0, n_audio = 0;
  for (const Reference& r : refs) {
    // A video that carries sound is labelled "<Audio j>: " BEFORE its
    // "<Video k>: ", mirroring the order its rows are packed in.
    if (r.has_audio) {
      emit_text("<Audio " + std::to_string(++n_audio) + ">: ");
    }
    if (r.kind == Reference::Kind::kAudio) { continue; }
    if (r.vision == nullptr || r.vision->n_tokens <= 0) {
      return fail("a visual reference has no encoded vision");
    }
    const int S  = _cfg.vision.spatial_merge > 0 ? _cfg.vision.spatial_merge : 1;
    const int mh = r.vision->grid_h / S;
    const int mw = r.vision->grid_w / S;
    const int gt = r.vision->grid_t > 0 ? r.vision->grid_t : 1;
    const int per_cell = r.vision->n_tokens / gt;
    if (per_cell <= 0 || per_cell * gt != r.vision->n_tokens) {
      return fail("the tower's token count is not a whole number of cells");
    }
    if (r.kind == Reference::Kind::kImage) {
      if (gt != 1) { return fail("an image reference has more than one cell"); }
      ++n_image;
      emit_text(_cfg.bare_picture_labels
                    ? "Picture " + std::to_string(n_image) + ": "
                    : "<Picture " + std::to_string(n_image) + ">: ");
      emit_vision(ip, per_cell, r.vision, 0, mh, mw);
    } else {
      if ((int)r.block_seconds.size() != gt) {
        return fail("a video reference has " + std::to_string(gt) +
                    " blocks but " + std::to_string(r.block_seconds.size()) +
                    " timestamps");
      }
      emit_text("<Video " + std::to_string(++n_video) + ">: ");
      for (int cell = 0; cell < gt; ++cell) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "<%.1f seconds>",
                      (double)r.block_seconds[(std::size_t)cell]);
        emit_text(buf);
        emit_vision(vp, per_cell, r.vision, cell, mh, mw);
      }
    }
  }
  emit_text(std::string(prompt));

  const int n = (int)ids.size();
  if (n <= 0) { return fail("the presentation tokenized to nothing"); }

  // The rotary layout. Qwen3-VL derives this itself from the token-type
  // ids; reproduced here because the tap is taken off the backbone
  // directly. Per MODALITY RUN: a text run advances one position per
  // token, a vision run puts every row at the run's base on the t axis
  // and at base + (row, col) on h/w, and the text after it resumes at
  // base + max(mh, mw) -- NOT one past the last vision position.
  //
  // VERIFIED against transformers' own get_rope_index on a presentation
  // of this exact shape (h3ref/probe_presentation_rope.py), including
  // the case that decides it: a video's cells are separated by their
  // timestamp labels, so each cell is its OWN run laid out from its own
  // base rather than one run spanning the clip.
  P.mrope.assign((std::size_t)3 * n, 0);
  {
    int cur = 0;
    std::size_t nr = 0;
    for (int i = 0; i < n;) {
      if (nr < P.runs.size() && i == P.runs[nr].start && P.runs[nr].rows > 0) {
        const Presentation::Run& r = P.runs[nr];
        const int w = r.mw > 0 ? r.mw : 1;
        for (int j = 0; j < r.rows && i < n; ++j, ++i) {
          P.mrope[(std::size_t)i]             = cur;
          P.mrope[(std::size_t)n + i]         = cur + j / w;
          P.mrope[(std::size_t)2 * n + i]     = cur + j % w;
        }
        cur += std::max(r.mh > 0 ? r.mh : 1, w);
        ++nr;
      } else {
        P.mrope[(std::size_t)i]             = cur;
        P.mrope[(std::size_t)n + i]         = cur;
        P.mrope[(std::size_t)2 * n + i]     = cur;
        ++cur;
        ++i;
      }
    }
  }

  *out = std::move(P);
  return true;
}

SharedBuffer
MiniMaxH3TextEncoder::encode_references(const std::vector<Reference>& refs,
                                        std::string_view prompt,
                                        std::vector<int>* token_tags,
                                        int* n_tokens, std::string* err,
                                        std::vector<std::uint8_t>* row_keep)
{
  auto fail = [&](std::string m) -> SharedBuffer {
    if (err != nullptr) { *err = std::move(m); }
    return {};
  };
  if (!_lm || _embed.empty()) { return fail("encoder is not loaded"); }
  if (row_keep != nullptr) { row_keep->clear(); }

  Presentation P;
  if (!build_presentation(refs, prompt, &P, err)) { return {}; }
  // NO VISION BLOCK is plain text, and plain text is what encode_ids()
  // runs: the prompt-only form of a `ref2va` request then conditions
  // BYTE-IDENTICALLY to the `t2va` workflow, rather than to within
  // whatever the 3-axis rotary path rounds differently from the 1-D one
  // when all three axes carry the same position.
  if (P.runs.empty()) {
    SharedBuffer h = encode_ids(P.ids, err);
    if (h.empty()) { return {}; }
    if (token_tags != nullptr) { *token_tags = std::move(P.tags); }
    if (n_tokens != nullptr) { *n_tokens = P.size(); }
    return h;
  }
  const std::vector<std::int32_t>& ids = P.ids;
  const std::vector<Presentation::Run>& runs = P.runs;
  const int n = P.size();
  if (n > _cfg.lm.max_seq) {
    return fail("the presentation is " + std::to_string(n) + " tokens, past "
                "the " + std::to_string(_cfg.lm.max_seq) + "-token pool");
  }

  // ---- 2. the embedding stream ---------------------------------------
  const int H = _cfg.lm.hidden;
  const std::size_t vocab = _embed.byte_size() / ((std::size_t)H * 2);
  SharedBuffer x = _mc->make_shared_buffer((std::size_t)n * H * 2);
  if (x.empty()) { return fail("embedding allocation failed"); }
  {
    const auto* tbl = static_cast<const std::uint8_t*>(_embed.contents());
    auto* xb = static_cast<std::uint8_t*>(x.contents());
    for (int i = 0; i < n; ++i) {
      const std::int32_t id = ids[(std::size_t)i];
      if (id < 0 || (std::size_t)id >= vocab) {
        return fail("token id " + std::to_string(id) + " is outside the "
                    "vocabulary");
      }
      std::memcpy(xb + (std::size_t)i * H * 2,
                  tbl + (std::size_t)id * H * 2, (std::size_t)H * 2);
    }
  }
  // The tower's rows replace the pad embeddings. A video reference's
  // tokens are one contiguous [grid_t * per_cell, out_hidden] block, so
  // a cell reads from its own offset inside it.
  {
    auto* xh = static_cast<std::uint16_t*>(x.contents());
    for (const Presentation::Run& r : runs) {
      if (r.vision->out_hidden != H) {
        return fail("the vision tower emits " +
                    std::to_string(r.vision->out_hidden) + " channels but the "
                    "conditioner is " + std::to_string(H) + " wide");
      }
      const bool vt_bf16 = r.vision->is_bf16;
      const auto* vt = static_cast<const std::uint16_t*>(
          r.vision->embeddings.contents());
      const std::size_t base = (std::size_t)r.cell * r.rows * H;
      for (int j = 0; j < r.rows; ++j) {
        const std::uint16_t* src = vt + base + (std::size_t)j * H;
        std::uint16_t* dst = xh + (std::size_t)(r.start + j) * H;
        if (vt_bf16) {
          std::memcpy(dst, src, (std::size_t)H * 2);
        } else {
          for (int h = 0; h < H; ++h) {
            _Float16 hf;
            std::memcpy(&hf, &src[h], 2);
            dst[h] = f32_to_bf16_((float)hf);
          }
        }
      }
    }
  }

  const std::vector<std::int32_t>& pos = P.mrope;

  // ---- 4. deepstack ----------------------------------------------------
  //
  // The tower's per-layer features are added back at the vision rows
  // after the first few LM layers. The runs are disjoint, so this needs
  // the SEGMENTED form -- and the features of a video reference are one
  // buffer across its cells, so a cell's feature offset is its own.
  MetalQwenModel::DeepstackInject ds;
  std::vector<SharedBuffer> ds_feats;
  const std::size_t n_ds =
      runs.empty() ? 0 : runs[0].vision->deepstack.size();
  bool ds_ok = n_ds > 0;
  for (const Presentation::Run& r : runs) {
    if (r.vision->deepstack.size() != n_ds) { ds_ok = false; }
  }
  if (ds_ok) {
    // One CONCATENATED feature buffer per injected layer, in run order,
    // which is the layout DeepstackInject::Seg indexes with `feat_row`.
    int total = 0;
    for (const Presentation::Run& r : runs) { total += r.rows; }
    for (std::size_t d = 0; d < n_ds && ds_ok; ++d) {
      SharedBuffer f = _mc->make_shared_buffer((std::size_t)total * H * 2);
      if (f.empty()) { ds_ok = false; break; }
      auto* fb = static_cast<std::uint16_t*>(f.contents());
      int row = 0;
      for (const Presentation::Run& r : runs) {
        const auto* src = static_cast<const std::uint16_t*>(
            r.vision->deepstack[d].contents());
        const std::size_t base = (std::size_t)r.cell * r.rows * H;
        for (int j = 0; j < r.rows; ++j, ++row) {
          const std::uint16_t* s = src + base + (std::size_t)j * H;
          std::uint16_t* dst = fb + (std::size_t)row * H;
          if (r.vision->is_bf16) {
            std::memcpy(dst, s, (std::size_t)H * 2);
          } else {
            for (int h = 0; h < H; ++h) {
              _Float16 hf;
              std::memcpy(&hf, &s[h], 2);
              dst[h] = f32_to_bf16_((float)hf);
            }
          }
        }
      }
      ds_feats.push_back(std::move(f));
    }
  }
  if (ds_ok && ds_feats.size() == n_ds) {
    int feat = 0;
    for (const Presentation::Run& r : runs) {
      ds.segs.push_back({r.start, r.rows, feat});
      feat += r.rows;
    }
    ds.row0 = runs.front().start;
    ds.rows = feat;
    for (std::size_t d = 0; d < n_ds; ++d) {
      ds.feats.push_back(&ds_feats[d]);
      ds.layers.push_back((int)d);
    }
  }

  // ---- 4b. codec pruning: the dropped vision rows leave -------------
  //
  // Right before the language model, as the released VLM drop hooks it:
  // the embedding rows, their three rotary axes and the deepstack
  // features are cut together, so every kept row keeps its position and
  // feature. Text rows are never dropped.
  std::vector<std::uint8_t> keep;
  for (const Presentation::Run& r : runs) {
    const Reference* owner = nullptr;
    for (const Reference& ref : refs) {
      if (ref.vision == r.vision) { owner = &ref; break; }
    }
    if (owner == nullptr || owner->vision_keep.empty()) { continue; }
    if (keep.empty()) { keep.assign((std::size_t)n, 1); }
    const std::size_t at = (std::size_t)r.cell * r.rows;
    if (at + (std::size_t)r.rows > owner->vision_keep.size()) {
      return fail("a reference's vision keep covers " +
                  std::to_string(owner->vision_keep.size()) +
                  " tokens, fewer than its vision blocks hold");
    }
    for (int j = 0; j < r.rows; ++j) {
      keep[(std::size_t)r.start + j] = owner->vision_keep[at + j];
    }
  }
  int n_run = n;
  SharedBuffer x_cut;
  const SharedBuffer* x_run = &x;
  std::vector<std::int32_t> pos_kept;
  MetalQwenModel::DeepstackInject ds_kept;
  std::vector<SharedBuffer> ds_kept_feats;
  const std::vector<std::int32_t>* pos_run = &pos;
  const MetalQwenModel::DeepstackInject* ds_run =
      ds.feats.empty() ? nullptr : &ds;
  if (!keep.empty()) {
    std::vector<int> rows;
    rows.reserve((std::size_t)n);
    for (int i = 0; i < n; ++i) {
      if (keep[(std::size_t)i] != 0) { rows.push_back(i); }
    }
    n_run = (int)rows.size();
    x_cut = _mc->make_shared_buffer((std::size_t)n_run * H * 2);
    if (x_cut.empty()) { return fail("embedding allocation failed"); }
    x_run = &x_cut;
    {
      const auto* src = static_cast<const std::uint8_t*>(x.contents());
      auto* dst = static_cast<std::uint8_t*>(x_cut.contents());
      for (int k = 0; k < n_run; ++k) {
        std::memcpy(dst + (std::size_t)k * H * 2,
                    src + (std::size_t)rows[(std::size_t)k] * H * 2,
                    (std::size_t)H * 2);
      }
    }
    pos_kept.resize((std::size_t)3 * n_run);
    for (int a = 0; a < 3; ++a) {
      for (int k = 0; k < n_run; ++k) {
        pos_kept[(std::size_t)a * n_run + k] =
            pos[(std::size_t)a * n + rows[(std::size_t)k]];
      }
    }
    pos_run = &pos_kept;
    if (!ds.feats.empty()) {
      // The features of the kept vision rows, in order, and the kept
      // rows' runs in the cut stream.
      std::vector<int> new_of((std::size_t)n, -1);
      for (int k = 0; k < n_run; ++k) { new_of[(std::size_t)rows[k]] = k; }
      std::vector<int> feat_rows;   // old feature row of each kept one
      int old_feat = 0;
      for (const Presentation::Run& r : runs) {
        for (int j = 0; j < r.rows; ++j, ++old_feat) {
          const int nr = new_of[(std::size_t)r.start + j];
          if (nr < 0) { continue; }
          const int fr = (int)feat_rows.size();
          if (!ds_kept.segs.empty() &&
              ds_kept.segs.back().row0 + ds_kept.segs.back().rows == nr) {
            ds_kept.segs.back().rows += 1;
          } else {
            ds_kept.segs.push_back({nr, 1, fr});
          }
          feat_rows.push_back(old_feat);
        }
      }
      for (std::size_t d = 0; d < ds_feats.size(); ++d) {
        SharedBuffer f = _mc->make_shared_buffer(
            std::max<std::size_t>(feat_rows.size(), 1) * H * 2);
        if (f.empty()) { return fail("deepstack allocation failed"); }
        const auto* src =
            static_cast<const std::uint8_t*>(ds_feats[d].contents());
        auto* dst = static_cast<std::uint8_t*>(f.contents());
        for (std::size_t k = 0; k < feat_rows.size(); ++k) {
          std::memcpy(dst + k * H * 2,
                      src + (std::size_t)feat_rows[k] * H * 2,
                      (std::size_t)H * 2);
        }
        ds_kept_feats.push_back(std::move(f));
      }
      if (!feat_rows.empty()) {
        ds_kept.row0 = ds_kept.segs.front().row0;
        ds_kept.rows = (int)feat_rows.size();
        for (std::size_t d = 0; d < ds_kept_feats.size(); ++d) {
          ds_kept.feats.push_back(&ds_kept_feats[d]);
          ds_kept.layers.push_back(ds.layers[d]);
        }
        ds_run = &ds_kept;
      } else {
        ds_run = nullptr;
      }
    }
  }

  // ---- 5. the tap ------------------------------------------------------
  const std::vector<int> taps = tap_layers_();
  ContextManager* cm = _lm->context_manager();
  if (cm == nullptr) { return fail("encoder has no context manager"); }
  const ContextId cid = cm->acquire_root();
  const std::uint64_t t0 = perf_flops::now_ns();
  SharedBuffer h = _lm->forward_embeddings_taps_mrope(
      cid, *x_run, n_run, *pos_run, taps, /*key_valid_len=*/0, ds_run);
  cm->release(cid);
  if (h.empty()) { return fail("encoder forward failed"); }
  credit_(n_run, t0);
  h = finish_(std::move(h), n_run, err);
  if (h.empty()) { return {}; }

  if (token_tags != nullptr) { *token_tags = std::move(P.tags); }
  if (n_tokens != nullptr) { *n_tokens = n_run; }
  if (row_keep != nullptr && !keep.empty()) { *row_keep = std::move(keep); }
  return h;
}

SharedBuffer
MiniMaxH3TextEncoder::encode(std::string_view prompt, int* n_tokens,
                             std::string* err)
{
  const std::vector<std::int32_t> ids = tokenize(prompt);
  if (ids.empty()) {
    if (err != nullptr) { *err = "prompt tokenized to nothing"; }
    return {};
  }
  SharedBuffer h = encode_ids(ids, err);
  if (!h.empty() && n_tokens != nullptr) { *n_tokens = (int)ids.size(); }
  return h;
}

}  // namespace genai
}  // namespace vpipe
