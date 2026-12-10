#include "generative-models/qwen3/metal-qwen-vision.h"

#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/model-loader.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/weight-set.h"
#include "generative-models/shared/dit-flops.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-bag.h"
#include "common/perf-event.h"
#include "common/perf-scope.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>

namespace vpipe::genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {
// C++ mirror of mlx::steel::AttnParams (steel/attn/params.h) -- the param
// block the vendored steel flash-attention kernel reads. Identical layout
// to the LM's copy in metal-llama-model.cc.
struct SteelAttnParams {
  int B, H, D;
  int qL, kL;
  int gqa_factor;
  float scale;
  int NQ, NK;
  int NQ_aligned, NK_aligned;
  int qL_rem, kL_rem, qL_off;
  std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
};

std::size_t
numel_(const std::vector<std::int64_t>& s)
{
  std::size_t n = 1;
  for (auto d : s) { n *= (std::size_t)d; }
  return n;
}
inline float
bf16_to_f32_(std::uint16_t b)
{
  std::uint32_t bits = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

std::uint16_t
f32_to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// float <-> the tower's 2-byte storage element. `bf16` picks the encoding;
// both dtypes are 2 bytes wide, so every buffer size and stride is the same
// and only the bit pattern differs.
inline std::uint16_t
enc_elt_(float v, bool bf16)
{
  if (bf16) { return f32_to_bf16_(v); }
  const _Float16 h = (_Float16)v;
  std::uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

inline float
dec_elt_(std::uint16_t b, bool bf16)
{
  if (bf16) { return bf16_to_f32_(b); }
  _Float16 h;
  std::memcpy(&h, &b, 2);
  return (float)h;
}
// Qwen2/3-VL smart_resize: edges -> multiples of `factor`, pixels in
// [min_px, max_px], aspect preserved.
void
smart_resize_(int h, int w, int factor, int min_px, int max_px,
              int* oh, int* ow)
{
  int hb = std::max(factor, (int)std::round((double)h / factor) * factor);
  int wb = std::max(factor, (int)std::round((double)w / factor) * factor);
  if ((std::int64_t)hb * wb > max_px) {
    double beta = std::sqrt(((double)h * w) / max_px);
    hb = std::max(factor, (int)std::floor(h / beta / factor) * factor);
    wb = std::max(factor, (int)std::floor(w / beta / factor) * factor);
  } else if ((std::int64_t)hb * wb < min_px) {
    double beta = std::sqrt((double)min_px / ((double)h * w));
    hb = (int)std::ceil(h * beta / factor) * factor;
    wb = (int)std::ceil(w * beta / factor) * factor;
  }
  *oh = hb;
  *ow = wb;
}
// The VIDEO twin, which is not the same function with different bounds.
//
// Qwen3-VL's video processor budgets `t_bar * h_bar * w_bar` against
// max_pixels -- the frame count is IN the budget, so a longer clip is
// resized smaller -- and it rounds the edges before testing rather than
// clamping each one to `factor` afterwards. Reusing the image rule here
// gives a canvas that is merely plausible: it loads, it runs, and every
// vision token is computed from the wrong pixels.
void
smart_resize_video_(int frames, int h, int w, int factor, int temporal_factor,
                    std::int64_t min_px, std::int64_t max_px, int* oh, int* ow)
{
  int hb = (int)std::round((double)h / factor) * factor;
  int wb = (int)std::round((double)w / factor) * factor;
  const int tb =
      ((frames + temporal_factor - 1) / temporal_factor) * temporal_factor;
  const std::int64_t budget = (std::int64_t)tb * hb * wb;
  if (budget > max_px) {
    const double beta = std::sqrt(((double)frames * h * w) / (double)max_px);
    hb = std::max(factor, (int)std::floor(h / beta / factor) * factor);
    wb = std::max(factor, (int)std::floor(w / beta / factor) * factor);
  } else if (budget < min_px) {
    const double beta = std::sqrt((double)min_px / ((double)frames * h * w));
    hb = (int)std::ceil(h * beta / factor) * factor;
    wb = (int)std::ceil(w * beta / factor) * factor;
  }
  *oh = std::max(factor, hb);
  *ow = std::max(factor, wb);
}
// Bilinear resize + per-channel normalize, U8 [3,H,W] -> f32 [3,th,tw].
void
preprocess_(const std::uint8_t* rgb, int H, int W, int th, int tw,
            const float mean[3], const float stdv[3], float* out)
{
  if (H <= 0 || W <= 0) { return; }
  const double sy = (double)H / th, sx = (double)W / tw;
  const int pin = H * W, pout = th * tw;
  for (int c = 0; c < 3; ++c) {
    const std::uint8_t* src = rgb + (std::size_t)c * pin;
    float* dst = out + (std::size_t)c * pout;
    const float inv = 1.0f / (255.0f * stdv[c]);
    const float bias = -mean[c] / stdv[c];
    for (int yy = 0; yy < th; ++yy) {
      double y = (yy + 0.5) * sy - 0.5;
      y = std::min(std::max(y, 0.0), (double)(H - 1));
      int y0 = (int)std::floor(y), y1 = std::min(y0 + 1, H - 1);
      float dy = (float)(y - y0);
      for (int xx = 0; xx < tw; ++xx) {
        double x = (xx + 0.5) * sx - 0.5;
        x = std::min(std::max(x, 0.0), (double)(W - 1));
        int x0 = (int)std::floor(x), x1 = std::min(x0 + 1, W - 1);
        float dx = (float)(x - x0);
        float v00 = src[y0 * W + x0], v01 = src[y0 * W + x1];
        float v10 = src[y1 * W + x0], v11 = src[y1 * W + x1];
        float v0 = v00 * (1 - dx) + v01 * dx;
        float v1 = v10 * (1 - dx) + v11 * dx;
        dst[yy * tw + xx] = (v0 * (1 - dy) + v1 * dy) * inv + bias;
      }
    }
  }
}
}  // namespace

std::unique_ptr<MetalQwenVisionEncoder>
MetalQwenVisionEncoder::load(const std::string& model_dir,
                             metal_compute::MetalCompute* mc, const Config& cfg)
{
  // No session to ask, so this opens a PRIVATE set: correct, just not
  // shared with whatever else has the same checkpoint open. Callers
  // inside a pipeline should pass the manager's set instead.
  if (!cfg.gguf_mmproj.empty()) {
    return load(std::shared_ptr<WeightSet>(), mc, cfg);
  }
  return load(WeightSet::open(model_dir, nullptr), mc, cfg);
}

std::unique_ptr<MetalQwenVisionEncoder>
MetalQwenVisionEncoder::load(std::shared_ptr<WeightSet> ws_in,
                             metal_compute::MetalCompute* mc, const Config& cfg)
{
  if (mc == nullptr || !mc->valid()) { return nullptr; }
  // Weights come either from the safetensors checkpoint (HF tensor names) or,
  // when cfg.gguf_mmproj is set, from an mmproj-*.gguf (llama.cpp CLIP names,
  // BF16/F32 -- same values, just a rename + a split patch-embed conv).
  const bool gguf = !cfg.gguf_mmproj.empty();
  std::optional<GgufFile> gg;
  if (gguf) {
    gg = GgufFile::open(cfg.gguf_mmproj);
    if (!gg) { return nullptr; }
  } else if (ws_in == nullptr) {
    return nullptr;
  }
  WeightSet* wts = gguf ? nullptr : ws_in.get();

  auto m = std::unique_ptr<MetalQwenVisionEncoder>(new MetalQwenVisionEncoder());
  m->_ws = std::move(ws_in);
  m->_cfg = cfg;
  m->_mc = mc;
  m->_feat_dim = cfg.temporal_patch * cfg.patch_size * cfg.patch_size * 3;

  // The bf16 twins are the SAME sources compiled with VPIPE_ELT=bfloat, so
  // the entry-point names below keep their _f16 suffix in both builds.
  m->_bf16 = cfg.use_bf16;
  // A/B overrides (either direction) so the f16-vs-bf16 tower can be measured
  // without rebuilding or touching the caller's config.
  if (std::getenv("VPIPE_QWEN_VISION_BF16") != nullptr) { m->_bf16 = true; }
  if (std::getenv("VPIPE_QWEN_VISION_NO_BF16") != nullptr) { m->_bf16 = false; }
  const char* const sfx = m->_bf16 ? "_bf16" : "";
  auto lib = [&](const char* n) {
    return mc->load_library(std::string(n) + sfx);
  };
  m->_lib_gemm = lib("dense_gemm");
  m->_lib_vis = lib("qwen3_5_vision");
  m->_lib_elt = lib("llm_elementwise");
  m->_lib_sdpa = lib("sdpa");
  // Steel flash-attention (MMA) library, shared with the LM prefill path.
  // Optional: if it (or the bd64 entry point) is unavailable we fall back
  // to the scalar sdpa_full_f16 in encode().
  // attn_steel / attn_steel_nax carry BOTH dtypes as separate ENTRY POINTS in
  // ONE library ("attn_steel_h_bd128" vs "attn_steel_h_bd128_bf16") -- unlike
  // this tower's own kernels, where the dtype selects the library. So the
  // library is loaded either way; what differs is which widths exist per
  // dtype: f16 has bd64 + bd128, bf16 has bd128 (+ the DiT's bd120). A bf16
  // tower therefore has no NATIVE bd64, which is why the head_dim-64 towers
  // still take the matmul2d attention below in bf16.
  m->_lib_attn = mc->load_library("attn_steel");
  m->_attn_params = mc->make_shared_buffer(sizeof(SteelAttnParams));
  m->_fn_gemm = m->_lib_gemm.function("dense_gemm_bias_f16");
  m->_fn_gemm_t = m->_lib_gemm.function("dense_gemm_t_f16");
  m->_fn_ln = m->_lib_vis.function("layer_norm_bias_f16");
  m->_fn_gelu_tanh = m->_lib_vis.function("gelu_tanh_f16");
  m->_fn_gelu_erf = m->_lib_vis.function("gelu_erf_f16");
  m->_fn_vrope = m->_lib_vis.function("vision_rope_f16");
  m->_fn_sdpa_full = m->_lib_sdpa.function("sdpa_full_f16");
  m->_fn_head_slice = m->_lib_elt.function("head_slice_f16");
  m->_fn_transpose = m->_lib_elt.function("transpose_abd_f16");
  m->_fn_residual = m->_lib_elt.function("residual_add_f16");
  // M5-only matrix-core dense GEMM (matmul2d/NAX) -- the same NAX path the
  // LM prefill uses. Gated on supports_matrix_cores() (GPUFamilyApple10+) so
  // M4 / older GPUs never load it and keep the scalar dense_gemm (byte-
  // identical, performance unchanged). VPIPE_QWEN_VISION_NO_MMA2=1 forces the
  // scalar path even on M5 (A/B + safety).
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_QWEN_VISION_NO_MMA2") == nullptr) {
    m->_lib_dense_mma = lib("dense_gemm_mma");
    m->_fn_dense_mma = m->_lib_dense_mma.function("dense_gemm_mma_t_n128_f16");
    m->_fn_dense_mma_deep =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_f16");
    m->_fn_bias_add = m->_lib_elt.function("bias_add_rows_f16");
    m->_use_mma2 = m->_fn_dense_mma.valid() && m->_fn_dense_mma_deep.valid() &&
                   m->_fn_bias_add.valid();
    // OPT-IN matrix-core flash attention (head_dim 64, transpose-free). The
    // steel simdgroup_matrix flash is the faster DEFAULT on M5 at full clocks;
    // this matmul2d path is ~16-26% slower at >=256 tokens (overhead-bound at
    // hd=64: tg staging + barriers + tg-resident softmax). Kept opt-in
    // (VPIPE_QWEN_VISION_MMA2_ATTN=1) for future retuning. NOTE: the throttled
    // bench that originally shipped this as default was a thermal artifact.
    // In bf16 the steel/NAX flash paths are unavailable, so the matmul2d
    // attention becomes the fastest option there and is defaulted ON; in f16
    // it stays opt-in (the steel flash beats it, see above).
    if (cfg.head_dim() == 64 &&
        (m->_bf16 || std::getenv("VPIPE_QWEN_VISION_MMA2_ATTN") != nullptr)) {
      m->_lib_sdpa_mma = lib("sdpa_mma");
      m->_fn_sdpa_mma_d64 = m->_lib_sdpa_mma.function("sdpa_full_mma2_d64_f16");
      m->_use_mma2_attn = m->_fn_sdpa_mma_d64.valid();
    }
    // DEFAULT on M5: MLX's matrix-core (NAX) steel attention -- the kernel MLX
    // itself dispatches on M5 (bq=64/bk=32, register-resident softmax). ~1.2-
    // 1.7x faster than the ALU steel (takes the tower PAST the external mlx-vlm
    // bar at every resolution, 0.72-0.81x) and token-correct vs the ALU steel
    // (0.6% rms, verified by metal_vision_nax_matches_steel) -- PROVIDED the
    // NAX kernels are built with deployment target 26.2 (see metal-compute
    // CMakeLists / VPIPE_NAX_MIN_OS; without it the matmul2d miscompiles ~400%
    // off). VPIPE_QWEN_VISION_NO_NAX_ATTN=1 falls back to the ALU steel.
    // bd64 is f16-only; bd128 exists in both dtypes, so the PADDED path
    // (head_dim != 64, below) reaches NAX in bf16 too.
    if ((cfg.head_dim() == 64 ? !m->_bf16 : cfg.head_dim() < 128) &&
        std::getenv("VPIPE_QWEN_VISION_NO_NAX_ATTN") == nullptr) {
      m->_lib_attn_nax = mc->load_library("attn_steel_nax");
      m->_use_attn_nax = m->_lib_attn_nax.valid();
    }
  }
  // Zero-pad a non-native head_dim out to bd128 so the flash kernels apply at
  // all. Only 64 is served natively (and only in f16); anything else -- 72 for
  // the Qwen3-VL 8B/9B towers -- had no flash kernel and ran the scalar sdpa.
  if (cfg.head_dim() != 64 && cfg.head_dim() < 128 &&
      std::getenv("VPIPE_QWEN_VISION_NO_ATTN_PAD") == nullptr) {
    m->_fn_tr_pad = m->_lib_elt.function("transpose_abd_pad_f16");
    m->_fn_tr_unpad = m->_lib_elt.function("transpose_abd_unpad_f16");
    if (m->_fn_tr_pad.valid() && m->_fn_tr_unpad.valid() &&
        m->_lib_attn.valid()) {
      m->_attn_pad_d = 128;
    }
  }
  if (!m->_fn_gemm.valid() || !m->_fn_ln.valid() || !m->_fn_gelu_tanh.valid() ||
      !m->_fn_gelu_erf.valid() || !m->_fn_vrope.valid() ||
      !m->_fn_sdpa_full.valid() || !m->_fn_head_slice.valid() ||
      !m->_fn_transpose.valid() || !m->_fn_residual.valid()) {
    return nullptr;
  }

  // HF (safetensors) tensor name -> llama.cpp CLIP name. Block / merger /
  // patch-embed-bias / pos-embed are plain renames; patch_embed.proj.weight
  // is handled separately (split + transposed) below.
  auto clip_name = [](const std::string& hf) -> std::string {
    const std::string s = hf.substr(std::string("vision_tower.").size());
    if (s.rfind("blocks.", 0) == 0) {
      const std::size_t d = s.find('.', 7);
      const std::string n = s.substr(7, d - 7), rest = s.substr(d + 1);
      std::string c;
      if (rest.rfind("norm1.", 0) == 0)            c = "ln1." + rest.substr(6);
      else if (rest.rfind("norm2.", 0) == 0)       c = "ln2." + rest.substr(6);
      else if (rest.rfind("attn.qkv.", 0) == 0)    c = "attn_qkv." + rest.substr(9);
      else if (rest.rfind("attn.proj.", 0) == 0)   c = "attn_out." + rest.substr(10);
      else if (rest.rfind("mlp.linear_fc1.", 0) == 0) c = "ffn_up." + rest.substr(15);
      else if (rest.rfind("mlp.linear_fc2.", 0) == 0) c = "ffn_down." + rest.substr(15);
      return "v.blk." + n + "." + c;
    }
    if (s == "patch_embed.proj.bias") { return "v.patch_embd.bias"; }
    if (s == "pos_embed.weight")      { return "v.position_embd.weight"; }
    if (s.rfind("merger.norm.", 0) == 0)       { return "v.post_ln." + s.substr(12); }
    if (s.rfind("merger.linear_fc1.", 0) == 0) { return "mm.0." + s.substr(18); }
    if (s.rfind("merger.linear_fc2.", 0) == 0) { return "mm.2." + s.substr(18); }
    return s;
  };
  // Narrow a GGUF (BF16/F32/F16) tensor into a fresh compute-dtype buffer.
  const bool bf16 = m->_bf16;
  auto gg_f16 = [&](const GgufFile::Tensor* t) -> SharedBuffer {
    if (t == nullptr) { return {}; }
    std::size_t n = 1;
    for (auto d : t->dims) { n *= (std::size_t)d; }
    SharedBuffer out = mc->make_shared_buffer(n * 2);
    auto* o = static_cast<std::uint16_t*>(out.contents());
    if (t->type == GgufFile::kBF16) {
      const auto* s = reinterpret_cast<const std::uint16_t*>(t->data);
      // bf16 target: the checkpoint IS bf16, so copy the bits untouched --
      // a round trip through float would be lossless but pointless.
      if (bf16) { std::memcpy(o, s, n * 2); }
      else {
        for (std::size_t i = 0; i < n; ++i) {
          o[i] = enc_elt_(bf16_to_f32_(s[i]), false);
        }
      }
    } else if (t->type == GgufFile::kF32) {
      const auto* s = reinterpret_cast<const float*>(t->data);
      for (std::size_t i = 0; i < n; ++i) { o[i] = enc_elt_(s[i], bf16); }
    } else if (t->type == GgufFile::kF16) {
      if (!bf16) { std::memcpy(o, t->data, n * 2); }
      else {
        const auto* s = reinterpret_cast<const std::uint16_t*>(t->data);
        for (std::size_t i = 0; i < n; ++i) {
          _Float16 h; std::memcpy(&h, &s[i], 2);
          o[i] = f32_to_bf16_((float)h);
        }
      }
    } else {
      // A quantized projector (Q8_0 and the file's other block types):
      // widened by the file's own dequantizer, then narrowed once.
      std::vector<float> f(n);
      if (!gg->dequant_all_f32(*t, f.data())) { return {}; }
      for (std::size_t i = 0; i < n; ++i) { o[i] = enc_elt_(f[i], bf16); }
    }
    return out;
  };
  // Cache namespace for this tower's DERIVED tensors. The target dtype
  // is part of the key because it changes the bytes: an f16 and a bf16
  // tower over one checkpoint must not pick up each other's conversions.
  const std::string dk =
      std::string("qwen3vl-vit/") + (bf16 ? "bf16/" : "f16/");
  auto to_f16 = [&](const std::string& name) -> SharedBuffer {
    if (gguf) { return gg_f16(gg->tensor(clip_name(name))); }
    const auto* info = wts->src().info(name);
    if (info == nullptr) { return {}; }
    // Already in the target dtype: the checkpoint's own bytes, cached
    // under the tensor's own name. For bf16 that is the COMMON case
    // (Qwen3-VL ships bf16), and it is what makes the bf16 tower carry
    // the checkpoint's exact weight bits, like the reference's
    // .to(torch.bfloat16) no-op on an already-bf16 tensor.
    //
    // Copied, not Mapped, and deliberately: mapping wraps the WHOLE
    // shard, and this tower shares its shard with the LM, which loads
    // by copy. Mapping here would make the entire LM checkpoint
    // resident a second time to save a copy of the ViT.
    if (info->dtype == (bf16 ? "BF16" : "F16")) {
      return wts->tensor(name, mc, WeightSet::Residency::Copied);
    }
    return wts->derived(dk + name, [&]() -> SharedBuffer {
      // Uncached: the raw tensor is consumed by the conversion below and
      // dropped. Caching it would keep the source alive next to the
      // product, for nothing.
      SharedBuffer raw = wts->read(name, mc, WeightSet::Residency::Copied);
      if (raw.empty()) { return {}; }
      const std::size_t n = numel_(info->shape);
      SharedBuffer out = mc->make_shared_buffer(n * 2);
      auto* o = static_cast<std::uint16_t*>(out.contents());
      if (info->dtype == "BF16") {
        const auto* s = static_cast<const std::uint16_t*>(raw.contents());
        for (std::size_t i = 0; i < n; ++i) {
          o[i] = enc_elt_(bf16_to_f32_(s[i]), bf16);
        }
      } else if (info->dtype == "F16") {
        const auto* s = static_cast<const std::uint16_t*>(raw.contents());
        for (std::size_t i = 0; i < n; ++i) {
          _Float16 h; std::memcpy(&h, &s[i], 2);
          o[i] = enc_elt_((float)h, bf16);
        }
      } else if (info->dtype == "F32") {
        const auto* s = static_cast<const float*>(raw.contents());
        for (std::size_t i = 0; i < n; ++i) { o[i] = enc_elt_(s[i], bf16); }
      } else {
        return {};
      }
      return out;
    });
  };
  // Patch-embed conv weight. Safetensors: one [hidden, kT,kH,kW,in_ch] tensor
  // (channels-last per patch). GGUF CLIP splits it per temporal frame into
  // v.patch_embd.weight[.t] each [hidden, in_ch,kH,kW] (channels-first), so
  // rebuild [hidden, (kT,kH,kW,in_ch)] by transposing each frame's
  // (in_ch, kH*kW) -> (kH*kW, in_ch) and concatenating the frames.
  auto patch_embed_gguf = [&]() -> SharedBuffer {
    const int outc = cfg.hidden, kHW = cfg.patch_size * cfg.patch_size;
    const int inch = 3, per_frame = kHW * inch;
    const int feat = cfg.temporal_patch * per_frame;
    SharedBuffer w = mc->make_shared_buffer((std::size_t)outc * feat * 2);
    auto* o = static_cast<std::uint16_t*>(w.contents());
    for (int t = 0; t < cfg.temporal_patch; ++t) {
      const std::string nm = (t == 0)
          ? std::string("v.patch_embd.weight")
          : "v.patch_embd.weight." + std::to_string(t);
      const GgufFile::Tensor* tn = gg->tensor(nm);
      if (tn == nullptr) { return {}; }
      // F32 / F16 / BF16, because WHICH one it is varies with the
      // projector twin: llama.cpp's BF16 mmproj leaves patch_embd at
      // F32, its F16 mmproj narrows it to F16. Reading only F32 made
      // the F16 projector return an empty weight -- a tower that fails
      // to load rather than one that loads wrong, but a failure the
      // catalogue would have walked straight into.
      //
      // Whatever the source, the destination is the 2-byte compute
      // dtype below: no f32 staging buffer is allocated and nothing
      // downstream widens, so an F16 projector in a bf16 run costs one
      // per-element register conversion at LOAD and then runs at
      // 16-bit width exactly like a BF16 one.
      // Any other type (a quantized projector) is widened whole first.
      std::vector<float> wide;
      if (tn->type != GgufFile::kF32 && tn->type != GgufFile::kF16
          && tn->type != GgufFile::kBF16) {
        wide.resize((std::size_t)tn->numel());
        if (!gg->dequant_all_f32(*tn, wide.data())) { return {}; }
      }
      auto elem = [&](std::size_t i) -> float {
        if (!wide.empty()) { return wide[i]; }
        if (tn->type == GgufFile::kF32) {
          return reinterpret_cast<const float*>(tn->data)[i];
        }
        const auto* h =
            reinterpret_cast<const std::uint16_t*>(tn->data);
        if (tn->type == GgufFile::kBF16) { return bf16_to_f32_(h[i]); }
        _Float16 v;
        std::memcpy(&v, &h[i], 2);
        return (float)v;
      };
      for (int oi = 0; oi < outc; ++oi) {
        for (int c = 0; c < inch; ++c) {
          for (int hw = 0; hw < kHW; ++hw) {
            o[(std::size_t)oi * feat + t * per_frame + hw * inch + c] =
                enc_elt_(elem(((std::size_t)oi * inch + c) * kHW + hw),
                         bf16);
          }
        }
      }
    }
    return w;
  };

  // The prefix the caller names -- else, when the checkpoint holds no
  // tower under it, the first known layout that does: MLX's
  // "vision_tower." (its Qwen4 packs' "model.vision_tower."), HF's
  // Qwen3_5ForConditionalGeneration "model.visual." (what a ModelOpt
  // export keeps), a bare Qwen3-VL "visual.".
  std::string r = cfg.weight_prefix;
  if (!gguf && wts->src().info(r + "patch_embed.proj.weight") == nullptr) {
    for (const char* p : {"vision_tower.", "model.vision_tower.",
                          "model.visual.", "visual."}) {
      if (wts->src().info(std::string(p) + "patch_embed.proj.weight") !=
          nullptr) {
        r = p;
        break;
      }
    }
  }
  m->_cfg.weight_prefix = r;
  m->_pe_w = gguf ? patch_embed_gguf() : to_f16(r + "patch_embed.proj.weight");
  if (!gguf && !m->_pe_w.empty()) {
    // The host patchify above emits each patch's features CHANNELS-LAST
    // [T, P, P, C]. Two on-disk layouts occur for patch_embed.proj.weight:
    //   qwen3_vl   (Krea-2 encoder): [hidden, C, T, P, P] (Conv3d, channels-1st)
    //   qwen3_5    (realtime-vqa)  : [hidden, T, P, P, C] (already channels-last)
    // Permute to [hidden, T, P, P, C] ONLY for the channels-first layout (axis 1
    // == in_channels); the channels-last checkpoints are already aligned and MUST
    // be left untouched (permuting them scrambles the projection). Detected from
    // the on-disk tensor shape, so it is per-checkpoint, not per-family. Without
    // the permute the qwen3_vl projection mixes the wrong channel/spatial lanes
    // (~0.4 rel-L2, compounding through the ViT vs HF). GGUF already reorders.
    const int Hh = cfg.hidden, Ci = 3, Tt = cfg.temporal_patch, Pp = cfg.patch_size;
    const auto* pinfo =
        wts ? wts->src().info(r + "patch_embed.proj.weight") : nullptr;
    // (MLX's packs of Qwen4 store it 2-D, [hidden, C T P P]: the Conv3d
    // weight flattened as it lies, channels first.)
    const bool channels_first =
        pinfo != nullptr &&
        ((pinfo->shape.size() == 5 && (int)pinfo->shape[1] == Ci &&
          (int)pinfo->shape[2] == Tt) ||
         (pinfo->shape.size() == 2 &&
          (int)pinfo->shape[1] == Ci * Tt * Pp * Pp));
    if (channels_first &&
        (std::size_t)Hh * Ci * Tt * Pp * Pp * 2 == m->_pe_w.byte_size()) {
      // Cached under its own key: the permute is a pure function of the
      // source tensor, so a second tower over this checkpoint takes the
      // result rather than redoing it. Note the builder reads _pe_w and
      // writes a NEW buffer -- it never edits bytes a peer may be
      // reading through the cached source alias.
      m->_pe_w = wts->derived(dk + "patch_embed.chw_to_hwc", [&]() {
        SharedBuffer re = mc->make_shared_buffer(m->_pe_w.byte_size());
        if (re.empty()) { return re; }
        // A pure permute -- no arithmetic -- so it moves raw 2-byte
        // elements and works for either dtype.
        const auto* s = static_cast<const std::uint16_t*>(m->_pe_w.contents());
        auto* d = static_cast<std::uint16_t*>(re.contents());
        for (int h = 0; h < Hh; ++h) {
          for (int t = 0; t < Tt; ++t) {
            for (int ph = 0; ph < Pp; ++ph) {
              for (int pw = 0; pw < Pp; ++pw) {
                for (int c = 0; c < Ci; ++c) {
                  // [H, C, T, P, P]
                  const std::size_t si =
                      ((((std::size_t)h * Ci + c) * Tt + t) * Pp + ph) * Pp
                      + pw;
                  // [H, T, P, P, C]
                  const std::size_t di =
                      ((((std::size_t)h * Tt + t) * Pp + ph) * Pp + pw) * Ci
                      + c;
                  d[di] = s[si];
                }
              }
            }
          }
        }
        return re;
      });
    }
  }
  m->_pe_b = to_f16(r + "patch_embed.proj.bias");
  m->_pos_w = to_f16(r + "pos_embed.weight");
  bool ok = !m->_pe_w.empty() && !m->_pe_b.empty() && !m->_pos_w.empty();
  m->_blocks.resize(cfg.depth);
  for (int b = 0; b < cfg.depth; ++b) {
    const std::string p = r + "blocks." + std::to_string(b) + ".";
    Block& blk = m->_blocks[b];
    blk.n1w = to_f16(p + "norm1.weight");
    blk.n1b = to_f16(p + "norm1.bias");
    blk.qkvw = to_f16(p + "attn.qkv.weight");
    blk.qkvb = to_f16(p + "attn.qkv.bias");
    blk.ow = to_f16(p + "attn.proj.weight");
    blk.ob = to_f16(p + "attn.proj.bias");
    blk.n2w = to_f16(p + "norm2.weight");
    blk.n2b = to_f16(p + "norm2.bias");
    blk.fc1w = to_f16(p + "mlp.linear_fc1.weight");
    blk.fc1b = to_f16(p + "mlp.linear_fc1.bias");
    blk.fc2w = to_f16(p + "mlp.linear_fc2.weight");
    blk.fc2b = to_f16(p + "mlp.linear_fc2.bias");
    ok = ok && !blk.n1w.empty() && !blk.qkvw.empty() && !blk.qkvb.empty() &&
         !blk.ow.empty() && !blk.fc1w.empty() && !blk.fc2w.empty();
  }
  m->_mnw = to_f16(r + "merger.norm.weight");
  m->_mnb = to_f16(r + "merger.norm.bias");
  m->_mfc1w = to_f16(r + "merger.linear_fc1.weight");
  m->_mfc1b = to_f16(r + "merger.linear_fc1.bias");
  m->_mfc2w = to_f16(r + "merger.linear_fc2.weight");
  m->_mfc2b = to_f16(r + "merger.linear_fc2.bias");
  ok = ok && !m->_mnw.empty() && !m->_mfc1w.empty() && !m->_mfc2w.empty();
  if (!ok) { return nullptr; }

  // Qwen3-VL deepstack mergers (postshuffle norm over S*S*hidden).
  for (std::size_t i = 0; i < cfg.deepstack_indexes.size(); ++i) {
    const std::string p =
        r + "deepstack_merger_list." + std::to_string(i) + ".";
    DsMerger d;
    d.dnw  = to_f16(p + "norm.weight");
    d.dnb  = to_f16(p + "norm.bias");
    d.fc1w = to_f16(p + "linear_fc1.weight");
    d.fc1b = to_f16(p + "linear_fc1.bias");
    d.fc2w = to_f16(p + "linear_fc2.weight");
    d.fc2b = to_f16(p + "linear_fc2.bias");
    if (d.dnw.empty() || d.fc1w.empty() || d.fc2w.empty()) {
      return nullptr;   // config declares deepstack but weights are missing
    }
    m->_ds.push_back(std::move(d));
  }

  const int rope_dim = cfg.head_dim() / 2;
  for (int i = 0; i < rope_dim; i += 2) {
    m->_rope_inv_freq.push_back(
        1.0f / std::pow(10000.0f, (float)i / (float)rope_dim));
  }
  return m;
}

MetalQwenVisionEncoder::Config
MetalQwenVisionEncoder::config_from(const ModelConfig& c)
{
  Config m;
  const auto& v = c.vision;
  m.depth          = v.depth;
  m.hidden         = v.hidden_size;
  m.n_heads        = v.num_heads;
  m.patch_size     = v.patch_size;
  m.spatial_merge  = v.spatial_merge_size;
  m.temporal_patch = v.temporal_patch_size;
  m.out_hidden     = v.out_hidden_size;
  m.num_pos_embed  = v.num_position_embeddings;
  m.intermediate   = v.intermediate_size;
  m.gguf_mmproj    = v.mmproj_path;
  m.deepstack_indexes = v.deepstack_visual_indexes;
  for (int i = 0; i < 3; ++i) {
    m.image_mean[i] = v.image_mean[i];
    m.image_std[i]  = v.image_std[i];
  }
  // The checkpoint's own resize bounds (its processor's), where it states
  // them -- a still picture up to 16.7 MP on a Qwen3-VL repo.
  namespace mk = model_config;
  m.min_pixels = (int)bag::integer(c.extra, mk::kVisionMinPixels,
                                   m.min_pixels);
  m.max_pixels = (int)std::min<long long>(
      bag::integer(c.extra, mk::kVisionMaxPixels, m.max_pixels), INT32_MAX);
  m.video_min_pixels = bag::integer(c.extra, mk::kVisionVideoMinPixels,
                                    m.video_min_pixels);
  m.video_max_pixels = bag::integer(c.extra, mk::kVisionVideoMaxPixels,
                                    m.video_max_pixels);
  return m;
}

namespace {

// encode_()'s allocations for `n` patches whose pixels, resized, number
// `host_px` on the host.
std::size_t
encode_bytes_(const MetalQwenVisionEncoder::Config& c, std::size_t n,
              std::int64_t host_px)
{
  const int P = std::max(1, c.patch_size), S = std::max(1, c.spatial_merge);
  const std::size_t n_im = n / ((std::size_t)S * S);
  const std::size_t hidden = (std::size_t)c.hidden;
  const std::size_t hd = (std::size_t)std::max(1, c.head_dim());
  const std::size_t ahd = hd != 64 && hd < 128 ? 128 : hd;   // the pad
  const std::size_t feat =
      (std::size_t)c.temporal_patch * P * P * 3;
  const std::size_t mdim = (std::size_t)S * S * hidden;
  const std::size_t per_patch =
      feat + hidden + 2 * hd                    // features, pos, cos/sin
      + 2 * hidden + 3 * hidden + 3 * hidden    // x, n1, qkv, q / k / v
      + 2 * hidden                              // roped q / k
      + 4 * (std::size_t)c.n_heads * ahd        // head-major q / k / v / out
      + 3 * hidden                              // att, proj, out2
      + 2 * (std::size_t)c.intermediate;        // the MLP
  std::size_t per_tok = mdim + (std::size_t)c.out_hidden;
  if (!c.deepstack_indexes.empty()) {
    per_tok += c.deepstack_indexes.size() * (std::size_t)c.out_hidden +
               2 * mdim;
  }
  const std::size_t gpu = (n * per_patch + n_im * per_tok) * 2;
  // Host: the resized and the normalized pixels (f32), the patches,
  // positions and RoPE. MEASURED with the real tower (Qwen3.5-4B's): the
  // GPU term within 1% of the device's allocated size at its peak, the
  // host term within 10% of the resident size's growth (2048^2 and 4096^2).
  const std::size_t host = (std::size_t)host_px * 3 * 4 * 2 +
                           n * (feat + hidden + 2 * hd) * 2;
  return gpu + host;
}

}  // namespace

std::size_t
MetalQwenVisionEncoder::encode_scratch_bytes(const Config& c,
                                             std::int64_t max_pixels)
{
  // encode_()'s allocations at the largest grid: a picture of at most
  // `px` pixels is at most px / P^2 patches (smart_resize keeps the area
  // under the bound).
  const std::int64_t px =
      max_pixels > 0 ? std::min<std::int64_t>(max_pixels, c.max_pixels)
                     : (std::int64_t)c.max_pixels;
  const int P = std::max(1, c.patch_size);
  const std::size_t n = (std::size_t)std::max<std::int64_t>(px, 0) /
                        ((std::size_t)P * P);
  return encode_bytes_(c, n, px);
}

std::size_t
MetalQwenVisionEncoder::encode_video_scratch_bytes(const Config& c,
                                                   int n_frames, int H, int W)
{
  if (n_frames <= 0 || H <= 0 || W <= 0) { return 0; }
  const int P = std::max(1, c.patch_size), S = std::max(1, c.spatial_merge);
  const int T = std::max(1, c.temporal_patch);
  int th = 0, tw = 0;
  smart_resize_video_(n_frames, H, W, P * S, T, c.video_min_pixels,
                      c.video_max_pixels, &th, &tw);
  // encode_()'s grid: a cell of the resized frame per T frames, every
  // frame's pixels resized on the host.
  const std::size_t cells = (std::size_t)((n_frames + T - 1) / T);
  const std::size_t n =
      cells * (std::size_t)(th / P) * (std::size_t)(tw / P);
  return encode_bytes_(c, n, (std::int64_t)n_frames * th * tw);
}

std::size_t
MetalQwenVisionEncoder::encode_image_scratch_bytes(const Config& c, int H,
                                                   int W,
                                                   std::int64_t max_pixels)
{
  const Grid g = grid_for(c, 1, H, W, false, max_pixels);
  if (g.tokens <= 0) { return 0; }
  const int P = std::max(1, c.patch_size);
  return encode_bytes_(c, (std::size_t)g.h * g.w,
                       (std::int64_t)g.h * P * g.w * P);
}

MetalQwenVisionEncoder::Grid
MetalQwenVisionEncoder::grid_for(const Config& c, int n_frames, int H, int W,
                                 bool video, std::int64_t max_pixels)
{
  Grid g;
  if (n_frames <= 0 || H <= 0 || W <= 0) { return g; }
  const int P = std::max(1, c.patch_size), S = std::max(1, c.spatial_merge);
  const int T = std::max(1, c.temporal_patch);
  const int factor = P * S;
  int th = 0, tw = 0;
  if (video) {
    smart_resize_video_(n_frames, H, W, factor, T, c.video_min_pixels,
                        c.video_max_pixels, &th, &tw);
  } else {
    // A caller's budget tightens the checkpoint's bound, never loosens it,
    // and never below the smallest picture the bound admits.
    const int hi = max_pixels > 0
        ? (int)std::max<std::int64_t>(
              c.min_pixels, std::min<std::int64_t>(max_pixels, c.max_pixels))
        : c.max_pixels;
    smart_resize_(H, W, factor, c.min_pixels, hi, &th, &tw);
  }
  g.h = th / P;
  g.w = tw / P;
  // An image tiles its one frame across the temporal patch; a clip
  // merges consecutive frames in groups of T, repeating the last one
  // when the count does not divide.
  g.t = video ? (n_frames + T - 1) / T : 1;
  g.tokens = g.t * g.h * g.w / (S * S);
  return g;
}

std::size_t
MetalQwenVisionEncoder::result_bytes(const Config& c, int tokens)
{
  return (std::size_t)std::max(tokens, 0) * (std::size_t)c.out_hidden * 2 *
         (1 + c.deepstack_indexes.size());
}

MetalQwenVisionEncoder::Result
MetalQwenVisionEncoder::encode(const std::uint8_t* rgb, int H, int W)
{
  return encode_(rgb, 1, H, W, false);
}

MetalQwenVisionEncoder::Result
MetalQwenVisionEncoder::encode(const std::uint8_t* rgb, int H, int W,
                               std::int64_t max_pixels)
{
  return encode_(rgb, 1, H, W, false, max_pixels);
}

MetalQwenVisionEncoder::Result
MetalQwenVisionEncoder::encode_video(const std::uint8_t* rgb, int n_frames,
                                     int H, int W)
{
  if (n_frames <= 0) { return {}; }
  return encode_(rgb, n_frames, H, W, true);
}

MetalQwenVisionEncoder::Result
MetalQwenVisionEncoder::encode_(const std::uint8_t* rgb, int n_frames, int H,
                                int W, bool video, std::int64_t max_pixels)
{
  // Record this GPU ViT pass on the profiler's LLM lane (vision-tower
  // category) so it's categorized like the MLX and CoreML towers. When
  // no CoreML model is configured the vision tower runs here on the GPU;
  // without this it was invisible to the profiler. One image per call.
  PerfAuxScope _perf(_session, kPerfLaneLLM, kGvidLlmVision,
                     kPerfLlmVisionBegin, 1);
  using Clock = std::chrono::steady_clock;
  const bool profile = std::getenv("VPIPE_VISION_PROFILE") != nullptr;
  const auto t_enter = Clock::now();
  const Config& c = _cfg;
  const int P = c.patch_size, S = c.spatial_merge, T = c.temporal_patch;
  const int hidden = c.hidden, heads = c.n_heads, hd = c.head_dim();
  const int inter = c.intermediate, outh = c.out_hidden;
  // The patch merger's hidden width is S*S*hidden (the flattened
  // spatial-merge window), NOT the ViT MLP intermediate. They coincide
  // only when S*S*hidden == intermediate (true for the 4B: 4*1024 ==
  // 4096, false for the 9B: 4*1152 == 4608 != 4304). fc1 is [mdim,mdim],
  // fc2 is [out_hidden,mdim].
  const int mdim = S * S * hidden;
  const float eps = c.ln_eps;
  const float scale = 1.0f / std::sqrt((float)hd);
  Result res;

  // The grid, by the rule the memory figures read (grid_for).
  const Grid grid = grid_for(c, n_frames, H, W, video, max_pixels);
  const int grid_h = grid.h, grid_w = grid.w, grid_t = grid.t;
  const int th = grid_h * P, tw = grid_w * P;
  const int mw = grid_w / S;
  const int per_cell = grid_h * grid_w;
  const int n_patches = grid_t * per_cell;
  const int n_im = n_patches / (S * S);
  res.n_tokens = n_im;
  res.grid_h = grid_h;
  res.grid_w = grid_w;
  res.grid_t = grid_t;
  res.is_bf16 = _bf16;

  // Every frame is resized onto the SAME canvas, so the per-frame planes
  // are contiguous and the patchify below indexes them by frame.
  const int n_src = video ? n_frames : 1;
  const int plane = th * tw;
  std::vector<float> px((std::size_t)3 * plane * n_src);
  for (int f = 0; f < n_src; ++f) {
    preprocess_(rgb + (std::size_t)f * 3 * H * W, H, W, th, tw, c.image_mean,
                c.image_std, px.data() + (std::size_t)f * 3 * plane);
  }

  // Patchify in merger order ([grid_t, mh, mw, S, S]) with channels-last
  // [T,P,P,c] inner layout. The temporal cell is the OUTERMOST axis,
  // which is what makes each cell's tokens a contiguous run and so one
  // labelled vision block in the prompt.
  std::vector<std::uint16_t> feat((std::size_t)n_patches * _feat_dim);
  for (int m = 0; m < n_patches; ++m) {
    const int tg = m / per_cell;
    int rem0 = m % per_cell;
    int bi = rem0 / (mw * S * S), rem = rem0 % (mw * S * S);
    int bj = rem / (S * S), rem2 = rem % (S * S);
    int ii = rem2 / S, jj = rem2 % S;
    const int gi = bi * S + ii, gj = bj * S + jj;
    std::uint16_t* fp = feat.data() + (std::size_t)m * _feat_dim;
    int o = 0;
    for (int t = 0; t < T; ++t) {
      // The image path reads its single frame for every t (index 0);
      // the video path reads frame tg*T + t, clamped so an odd count
      // repeats the last rather than running off the end.
      const int f = video ? std::min(tg * T + t, n_frames - 1) : 0;
      const float* fpx = px.data() + (std::size_t)f * 3 * plane;
      for (int ph = 0; ph < P; ++ph) {
        for (int pw = 0; pw < P; ++pw) {
          const int yy = gi * P + ph, xx = gj * P + pw;
          for (int ch = 0; ch < 3; ++ch) {
            fp[o++] = enc_elt_(fpx[(std::size_t)ch * plane + yy * tw + xx],
                               _bf16);
          }
        }
      }
    }
  }

  // Bilinear pos-embed in merger order (host) from the [G*G,hidden] table.
  const int G = (int)std::round(std::sqrt((double)c.num_pos_embed));
  const auto* pos_tab = static_cast<const std::uint16_t*>(_pos_w.contents());
  std::vector<std::uint16_t> pos((std::size_t)n_patches * hidden);
  // 2D-RoPE cos/sin tables in merger order (host).
  std::vector<std::uint16_t> cosb((std::size_t)n_patches * hd),
      sinb((std::size_t)n_patches * hd);
  const int hd4 = hd / 4;
  // Both the position table and the 2D rope are functions of (row, col)
  // ALONE -- Qwen3-VL's ViT gives every temporal cell the same spatial
  // grid and lets full attention carry the time relationship -- so each
  // cell repeats the first cell's values.
  for (int m = 0; m < n_patches; ++m) {
    int rem0 = m % per_cell;
    int bi = rem0 / (mw * S * S), rem = rem0 % (mw * S * S);
    int bj = rem / (S * S), rem2 = rem % (S * S);
    int ii = rem2 / S, jj = rem2 % S;
    const int row = bi * S + ii, col = bj * S + jj;
    // pos embed
    const float hi = (grid_h > 1) ? (float)row * (G - 1) / (grid_h - 1) : 0.0f;
    const float wi = (grid_w > 1) ? (float)col * (G - 1) / (grid_w - 1) : 0.0f;
    int hf = (int)hi, hc = std::min(hf + 1, G - 1);
    int wf = (int)wi, wc = std::min(wf + 1, G - 1);
    float dh = hi - hf, dw = wi - wf;
    const int cidx[4] = {hf * G + wf, hf * G + wc, hc * G + wf, hc * G + wc};
    const float cw[4] = {(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw),
                         dh * dw};
    std::uint16_t* pp = pos.data() + (std::size_t)m * hidden;
    for (int d = 0; d < hidden; ++d) {
      float acc = 0.0f;
      for (int q = 0; q < 4; ++q) {
        acc += cw[q] *
               dec_elt_(pos_tab[(std::size_t)cidx[q] * hidden + d], _bf16);
      }
      pp[d] = enc_elt_(acc, _bf16);
    }
    // rope
    std::uint16_t* cp = cosb.data() + (std::size_t)m * hd;
    std::uint16_t* sp = sinb.data() + (std::size_t)m * hd;
    for (int k = 0; k < hd4; ++k) {
      const float fr = row * _rope_inv_freq[k];
      const float fc = col * _rope_inv_freq[k];
      const float vals[4] = {fr, fc, fr, fc};
      for (int q = 0; q < 4; ++q) {
        cp[q * hd4 + k] = enc_elt_(std::cos(vals[q]), _bf16);
        sp[q * hd4 + k] = enc_elt_(std::sin(vals[q]), _bf16);
      }
    }
  }

  auto buf = [&](std::size_t e) { return _mc->make_shared_buffer(e * 2); };
  SharedBuffer featb = buf((std::size_t)n_patches * _feat_dim);
  SharedBuffer posb = buf((std::size_t)n_patches * hidden);
  SharedBuffer cosbuf = buf((std::size_t)n_patches * hd);
  SharedBuffer sinbuf = buf((std::size_t)n_patches * hd);
  std::memcpy(featb.contents(), feat.data(), feat.size() * 2);
  std::memcpy(posb.contents(), pos.data(), pos.size() * 2);
  std::memcpy(cosbuf.contents(), cosb.data(), cosb.size() * 2);
  std::memcpy(sinbuf.contents(), sinb.data(), sinb.size() * 2);

  SharedBuffer x = buf((std::size_t)n_patches * hidden);
  SharedBuffer n1 = buf((std::size_t)n_patches * hidden);
  SharedBuffer qkv = buf((std::size_t)n_patches * 3 * hidden);
  SharedBuffer q3 = buf((std::size_t)n_patches * hidden),
               k3 = buf((std::size_t)n_patches * hidden),
               v3 = buf((std::size_t)n_patches * hidden);
  // qr/kr (post-rope) and v3 feed the matrix-core attn directly from the
  // [n, hidden] layout (it stages each head's strided tile into threadgroup
  // memory, bounds-checked -- no padding). Only the steel/scalar fallback
  // needs the head-major transposes into qt/kt/vt.
  SharedBuffer qr = buf((std::size_t)n_patches * hidden),
               kr = buf((std::size_t)n_patches * hidden);
  // Head-major scratch is sized at the ATTENTION head width, which is the
  // zero-pad width when the native head_dim has no flash kernel (see
  // _attn_pad_d). att stays at the real width -- the unpad drops the tail.
  const int ahd = _attn_pad_d > 0 ? _attn_pad_d : hd;
  const std::size_t hmaj = (std::size_t)n_patches * heads * ahd;
  SharedBuffer qt = buf(hmaj), kt = buf(hmaj), vt = buf(hmaj);
  SharedBuffer atb = buf(hmaj),
               att = buf((std::size_t)n_patches * hidden);
  SharedBuffer proj = buf((std::size_t)n_patches * hidden);
  SharedBuffer hbuf = buf((std::size_t)n_patches * inter),
               h2 = buf((std::size_t)n_patches * inter);
  SharedBuffer out2 = buf((std::size_t)n_patches * hidden);
  SharedBuffer mg = buf((std::size_t)n_im * mdim);
  SharedBuffer emb = buf((std::size_t)n_im * outh);
  // Deepstack: one output feature [n_im, outh] per merger + shared scratch
  // (postshuffle-norm out [n_im, mdim] + fc1 out [n_im, mdim]).
  std::vector<SharedBuffer> ds_out(_ds.size());
  for (auto& b : ds_out) { b = buf((std::size_t)n_im * outh); }
  SharedBuffer ds_n1 = _ds.empty() ? SharedBuffer{} : buf((std::size_t)n_im * mdim);
  SharedBuffer ds_h  = _ds.empty() ? SharedBuffer{} : buf((std::size_t)n_im * mdim);

  // VPIPE_VIS_TRACE=<dir>: snapshot each op of BLOCK 0 into its own buffer
  // (copy_f16) and write them out after the stream completes. Snapshots are
  // needed because the forward reuses buffers -- `n1` holds norm1 then norm2,
  // and `x` is mutated in place by both residuals.
  const char* trace_dir = std::getenv("VPIPE_VIS_TRACE");
  struct Tap { std::string name; SharedBuffer buf; std::size_t n; };
  std::vector<Tap> taps;
  metal_compute::ComputeFunction fn_copy;
  if (trace_dir != nullptr) { fn_copy = _lib_elt.function("copy_f16"); }

  metal_compute::CommandStream stream = _mc->make_command_stream();
  GpuFlopsTally flops;
  {
    ComputeEncoder enc = stream.begin_compute();
    auto tap = [&](std::string name, const SharedBuffer& src, std::size_t nn) {
      if (trace_dir == nullptr || !fn_copy.valid()) { return; }
      SharedBuffer d = _mc->make_shared_buffer(nn * 2);
      if (d.empty()) { return; }
      enc.set_function(fn_copy);
      enc.set_buffer(0, src);
      enc.set_buffer(1, d);
      enc.set_constant(2, 0);
      enc.set_constant(3, (int)nn);
      enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
      taps.push_back({std::move(name), std::move(d), nn});
    };
    const bool use_mma_gemm = _fn_gemm_t.valid();
    auto gemm = [&](const SharedBuffer& xin, const SharedBuffer& w,
                    const SharedBuffer& bias, const SharedBuffer& y, int M,
                    int N, int Kk) {
      flops.gemm(M, N, Kk);
      if (_use_mma2) {
        // M5 matrix-core matmul2d GEMM y = x @ w^T (no bias), then fold the
        // linear bias over the rows. Same NAX path as the LM prefill; the
        // matmul2d tensor extents clamp M/N tails so M=n_patches and N need
        // not be tile multiples. 128x256 tile for deep K (K>=6144).
        const bool deep = (Kk >= 6144);
        const int BN = deep ? 256 : 128;
        enc.set_function(deep ? _fn_dense_mma_deep : _fn_dense_mma);
        enc.set_buffer(0, xin);
        enc.set_buffer(1, w);
        enc.set_buffer(2, w);     // bias slot unused (has_bias=0)
        enc.set_buffer(3, y);
        enc.set_constant(4, Kk);
        enc.set_constant(5, N);
        enc.set_constant(6, M);
        enc.set_constant(7, 0);
        enc.dispatch({(unsigned)(((N + BN - 1) / BN) * 256),
                      (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
        enc.set_function(_fn_bias_add);
        enc.set_buffer(0, y);
        enc.set_buffer(1, bias);
        enc.set_constant(2, N);
        enc.set_constant(3, M * N);
        enc.dispatch({(unsigned)(M * N), 1, 1}, {256, 1, 1});
      } else if (use_mma_gemm) {
        // Steel MMA GEMM y = x @ w^T + bias (bias folded in the kernel).
        enc.set_function(_fn_gemm_t);
        enc.set_buffer(0, xin);
        enc.set_buffer(1, w);
        enc.set_buffer(2, bias);
        enc.set_buffer(3, y);
        enc.set_constant(4, Kk);
        enc.set_constant(5, N);
        enc.set_constant(6, M);
        enc.set_constant(7, 1);   // has_bias (vision linears all have bias)
        enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                      (unsigned)(((M + 31) / 32) * 2), 2}, {32, 2, 2});
      } else {
        enc.set_function(_fn_gemm);
        enc.set_buffer(0, xin);
        enc.set_buffer(1, w);
        enc.set_buffer(2, bias);
        enc.set_buffer(3, y);
        enc.set_constant(4, M);
        enc.set_constant(5, N);
        enc.set_constant(6, Kk);
        enc.set_constant(7, 1);
        const unsigned gx = (unsigned)(((N + 15) / 16) * 16);
        const unsigned gy = (unsigned)(((M + 15) / 16) * 16);
        enc.dispatch({gx, gy, 1}, {16, 16, 1});
      }
    };
    auto ln = [&](const SharedBuffer& xin, const SharedBuffer& w,
                  const SharedBuffer& b, const SharedBuffer& y, int R, int Hd) {
      enc.set_function(_fn_ln);
      enc.set_buffer(0, xin);
      enc.set_buffer(1, w);
      enc.set_buffer(2, b);
      enc.set_buffer(3, y);
      enc.set_constant(4, Hd);
      enc.set_constant(5, eps);
      enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
    };
    auto gelu = [&](metal_compute::ComputeFunction& fn, const SharedBuffer& xin,
                    const SharedBuffer& y, int nn) {
      enc.set_function(fn);
      enc.set_buffer(0, xin);
      enc.set_buffer(1, y);
      enc.set_constant(2, nn);
      enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
    };
    auto hslice = [&](const SharedBuffer& in, const SharedBuffer& out, int Hh,
                      int Sd, int Wd, int off) {
      enc.set_function(_fn_head_slice);
      enc.set_buffer(0, in);
      enc.set_buffer(1, out);
      enc.set_constant(2, Hh);
      enc.set_constant(3, Sd);
      enc.set_constant(4, Wd);
      enc.set_constant(5, off);
      enc.dispatch({(unsigned)(Hh * Wd), 1, 1}, {256, 1, 1});
    };
    auto vrope = [&](const SharedBuffer& in, const SharedBuffer& out) {
      enc.set_function(_fn_vrope);
      enc.set_buffer(0, in);
      enc.set_buffer(1, cosbuf);
      enc.set_buffer(2, sinbuf);
      enc.set_buffer(3, out);
      enc.set_constant(4, heads);
      enc.set_constant(5, hd);
      enc.dispatch({(unsigned)(n_patches * heads * hd), 1, 1}, {256, 1, 1});
    };
    // [A, Bd, hd] -> [Bd, A, ahd]. With padding on, the tail [hd, ahd) is
    // zero-filled by transpose_abd_pad_f16, which is what makes the widened
    // flash kernel exact rather than merely well-shaped. `pad_d` is cleared
    // below if the flash entry point does not resolve, so the scalar fallback
    // never sees a padded buffer it would misread (the head-major scratch is
    // allocated at the padded width either way -- a harmless superset).
    int pad_d = _attn_pad_d;
    auto transpose = [&](const SharedBuffer& in, std::size_t in_off,
                         const SharedBuffer& out, std::size_t out_off,
                         int A, int Bd) {
      if (pad_d > 0) {
        enc.set_function(_fn_tr_pad);
        enc.set_buffer(0, in, in_off * 2);
        enc.set_buffer(1, out, out_off * 2);
        enc.set_constant(2, A);
        enc.set_constant(3, Bd);
        enc.set_constant(4, hd);
        enc.set_constant(5, pad_d);
        enc.dispatch({(unsigned)pad_d, (unsigned)Bd, (unsigned)A},
                     {(unsigned)pad_d, 1, 1});
        return;
      }
      enc.set_function(_fn_transpose);
      enc.set_buffer(0, in, in_off * 2);
      enc.set_buffer(1, out, out_off * 2);
      enc.set_constant(2, A);
      enc.set_constant(3, Bd);
      enc.set_constant(4, hd);
      enc.dispatch({(unsigned)hd, (unsigned)Bd, (unsigned)A}, {(unsigned)hd, 1, 1});
    };
    // The inverse: [heads, n, ahd] -> [n, heads, hd], dropping the pad tail.
    auto untranspose = [&](const SharedBuffer& in, std::size_t in_off,
                           const SharedBuffer& out, std::size_t out_off,
                           int A, int Bd) {
      if (pad_d > 0) {
        enc.set_function(_fn_tr_unpad);
        enc.set_buffer(0, in, in_off * 2);
        enc.set_buffer(1, out, out_off * 2);
        enc.set_constant(2, A);
        enc.set_constant(3, Bd);
        enc.set_constant(4, hd);
        enc.set_constant(5, pad_d);
        enc.dispatch({(unsigned)hd, (unsigned)Bd, (unsigned)A},
                     {(unsigned)hd, 1, 1});
        return;
      }
      transpose(in, in_off, out, out_off, A, Bd);
    };
    auto residual = [&](const SharedBuffer& a, const SharedBuffer& b,
                        const SharedBuffer& out, int nn) {
      enc.set_function(_fn_residual);
      enc.set_buffer(0, a);
      enc.set_buffer(1, b);
      enc.set_buffer(2, out);
      enc.set_constant(3, nn);
      enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
    };

    // Patch embed + position embed.
    tap("00_feat", featb, (std::size_t)n_patches * _feat_dim);
    gemm(featb, _pe_w, _pe_b, x, n_patches, hidden, _feat_dim);
    tap("01_patch_embed", x, (std::size_t)n_patches * hidden);
    residual(x, posb, x, n_patches * hidden);
    tap("02_pos_added", x, (std::size_t)n_patches * hidden);

    // Steel flash-attention (MMA) setup -- shared across all blocks (same
    // n_patches/heads/hd). Non-causal (do_causal=false) bidirectional ViT
    // attention. ~10x over the scalar sdpa_full_f16 at large grids; falls
    // back to scalar when the bd64 entry point / 64-wide head isn't there.
    // Prefer MLX's matrix-core (NAX) steel attention on M5 (attn_steel_nax,
    // bq=64/bk=32, register-resident softmax) over the ALU steel (attn_steel,
    // bq=32/bk=16). Same AttnParams + func-const contract; only the tiles and
    // the kernel differ.
    const bool attn_nax = _use_attn_nax && _lib_attn_nax.valid();
    const int a_bq = attn_nax ? 64 : 32;
    const int a_bk = attn_nax ? 32 : 16;
    // The ViT's attention does NOT span temporal cells. The reference
    // passes `cu_seqlens = repeat_interleave(h*w, t)`, i.e. one segment
    // per cell, so a clip is `grid_t` independent attentions over
    // `per_cell` patches -- not one attention over all of them. Running
    // it as one produces tokens that look entirely reasonable and are
    // wrong from the second cell on (MEASURED: rel-L2 0.79 vs 0.06 for
    // the same tower on a single cell).
    //
    // Every cell is the same length, so the steel parameter block and
    // the grid below are built ONCE at the segment length and the cells
    // differ only by a buffer offset.
    const int attn_len = per_cell;
    metal_compute::ComputeFunction fn_steel;
    // Every stride below is in the ATTENTION width (ahd): when padding, the
    // head-major buffers really are [heads, n, 128]. Only `scale` keeps the
    // real head_dim -- the padded lanes are zero and must not change it.
    // Which (width, dtype) pairs the flash kernels are actually instantiated
    // at: bd128 in both, bd64 in f16 only. Asking for an entry point that does
    // not exist is pointless work at best, so spell the matrix out rather than
    // relying on the lookup to fail.
    const bool steel_bd_ok = (ahd == 128) || (ahd == 64 && !_bf16);
    if ((attn_nax || _lib_attn.valid()) && steel_bd_ok &&
        !_attn_params.empty()) {
      auto* p = static_cast<SteelAttnParams*>(_attn_params.contents());
      p->B = 1; p->H = heads; p->D = ahd; p->qL = attn_len; p->kL = attn_len;
      p->gqa_factor = 1; p->scale = scale;
      p->NQ = (attn_len + a_bq - 1) / a_bq;
      p->NK = (attn_len + a_bk - 1) / a_bk;
      p->NQ_aligned = attn_len / a_bq; p->NK_aligned = attn_len / a_bk;
      p->qL_rem = attn_len - p->NQ_aligned * a_bq;
      p->kL_rem = attn_len - p->NK_aligned * a_bk;
      p->qL_off = 0;
      p->Q_strides[0] = (std::int64_t)heads * attn_len * ahd;
      p->Q_strides[1] = (std::int64_t)attn_len * ahd; p->Q_strides[2] = ahd;
      p->K_strides[0] = p->Q_strides[0];
      p->K_strides[1] = p->Q_strides[1]; p->K_strides[2] = ahd;
      p->V_strides[0] = p->Q_strides[0];
      p->V_strides[1] = p->Q_strides[1]; p->V_strides[2] = ahd;
      p->O_strides[0] = p->Q_strides[0];
      p->O_strides[1] = p->Q_strides[1]; p->O_strides[2] = ahd;
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, (attn_len % a_bq) == 0)
          .set_bool(201, (attn_len % a_bk) == 0)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false);
      const std::string bd = "_h_bd" + std::to_string(ahd)
                             + (_bf16 ? "_bf16" : "");
      fn_steel = attn_nax
          ? _lib_attn_nax.function("attn_steel_nax" + bd, fc)
          : _lib_attn.function("attn_steel" + bd, fc);
    }
    const bool use_steel = fn_steel.valid();
    if (!use_steel) { pad_d = 0; }   // scalar fallback wants the native width
    // Perf probe only: skip the attention dispatch to isolate its cost (the
    // downstream proj/MLP GPU work is unchanged, so the wall-time delta is the
    // attention kernel). NOT a correct forward -- profiling use only.
    const bool skip_attn = std::getenv("VPIPE_VISION_SKIP_ATTN") != nullptr;
    const unsigned nqb = (unsigned)((attn_len + a_bq - 1) / a_bq);

    for (int b = 0; b < c.depth; ++b) {
      Block& blk = _blocks[b];
      const bool t0 = (b == 0);
      const std::size_t nh = (std::size_t)n_patches * hidden;
      ln(x, blk.n1w, blk.n1b, n1, n_patches, hidden);
      if (t0) { tap("03_norm1", n1, nh); }
      gemm(n1, blk.qkvw, blk.qkvb, qkv, n_patches, 3 * hidden, hidden);
      if (t0) { tap("04_qkv", qkv, nh * 3); }
      hslice(qkv, q3, n_patches, 3 * hidden, hidden, 0);
      hslice(qkv, k3, n_patches, 3 * hidden, hidden, hidden);
      hslice(qkv, v3, n_patches, 3 * hidden, hidden, 2 * hidden);
      vrope(q3, qr);
      vrope(k3, kr);
      if (t0) {
        tap("05_q", q3, nh);
        tap("06_k", k3, nh);
        tap("07_v", v3, nh);
        tap("08_q_rope", qr, nh);
        tap("09_k_rope", kr, nh);
      }
      // The matrix-core attn reads qr/kr/v3 straight from [n,heads,hd] and
      // writes att in the same layout -- only the steel/scalar fallback needs
      // the head-major transposes.
      // One attention per temporal cell. `grid_t == 1` for an image, so
      // this is a single pass and the offsets are all zero.
      for (int cell = 0; cell < grid_t; ++cell) {
        // Token-major buffers (qr/kr/v3/att) advance a whole cell of
        // patches; the head-major scratch is laid out per cell, so each
        // cell's [heads, attn_len, ahd] block is contiguous.
        const std::size_t tok = (std::size_t)cell * attn_len * heads * hd;
        const std::size_t hmj = (std::size_t)cell * heads * attn_len * ahd;
        if (!_use_mma2_attn) {
          // [n,heads,hd] -> [heads,n,ahd], zero-filling [hd, ahd) when
          // padding.
          transpose(qr, tok, qt, hmj, attn_len, heads);
          transpose(kr, tok, kt, hmj, attn_len, heads);
          transpose(v3, tok, vt, hmj, attn_len, heads);
        }
        if (!skip_attn) {
          flops.attention(heads, (long long)attn_len * attn_len, hd);
        }
        if (skip_attn) {
          // probe: leave atb/att untouched (no attention compute)
        } else if (_use_mma2_attn) {
          // Matrix-core (matmul2d) non-causal flash attention, head_dim
          // 64. Reads q/k/v in [n,heads,hd] and writes att in the same
          // layout (no transposes); full MHA (Hkv==Hq).
          enc.set_function(_fn_sdpa_mma_d64);
          enc.set_buffer(0, qr, tok * 2);
          enc.set_buffer(1, kr, tok * 2);
          enc.set_buffer(2, v3, tok * 2);
          enc.set_buffer(3, att, tok * 2);
          enc.set_constant(4, scale);
          enc.set_constant(5, attn_len);   // T_kv
          enc.set_constant(6, hd);         // D (== 64)
          enc.set_constant(7, heads);      // Hq
          enc.set_constant(8, heads);      // Hkv (full MHA)
          enc.set_constant(9, attn_len);   // n_q
          enc.set_constant(10, 0);         // q_offset
          enc.set_constant(11, attn_len);  // (unused)
          enc.dispatch({128, (unsigned)heads,
                        (unsigned)((attn_len + 31) / 32)}, {128, 1, 1});
        } else if (use_steel) {
          // Steel MMA flash attention: Q/K/V/O all [heads, attn_len, hd].
          enc.set_function(fn_steel);
          enc.set_buffer(0, qt, hmj * 2);
          enc.set_buffer(1, kt, hmj * 2);
          enc.set_buffer(2, vt, hmj * 2);
          enc.set_buffer(3, atb, hmj * 2);
          enc.set_buffer(4, _attn_params);
          enc.dispatch({32 * nqb, 4 * (unsigned)heads, 1}, {32, 4, 1});
        } else {
          enc.set_function(_fn_sdpa_full);
          enc.set_buffer(0, qt, hmj * 2);
          enc.set_buffer(1, kt, hmj * 2);
          enc.set_buffer(2, vt, hmj * 2);
          enc.set_buffer(3, atb, hmj * 2);
          enc.set_constant(4, scale);
          enc.set_constant(5, attn_len);   // T_kv
          enc.set_constant(6, hd);
          enc.set_constant(7, heads);
          enc.set_constant(8, heads);
          enc.set_constant(9, attn_len);   // n_q
          enc.set_constant(10, attn_len);  // kv_stride
          enc.dispatch({32, (unsigned)heads, (unsigned)attn_len}, {32, 1, 1});
        }
        // Fallback attn output is head-major [heads,n,hd]; transpose back
        // to [n,heads,hd] for proj. The matrix-core attn already wrote
        // att directly.
        if (!_use_mma2_attn && !skip_attn) {
          untranspose(atb, hmj, att, tok, heads, attn_len);
        }
      }
      if (t0) { tap("10_attn", att, nh); }
      gemm(att, blk.ow, blk.ob, proj, n_patches, hidden, hidden);
      if (t0) { tap("11_attn_proj", proj, nh); }
      residual(x, proj, x, n_patches * hidden);
      if (t0) { tap("12_resid1", x, nh); }
      ln(x, blk.n2w, blk.n2b, n1, n_patches, hidden);
      if (t0) { tap("13_norm2", n1, nh); }
      gemm(n1, blk.fc1w, blk.fc1b, hbuf, n_patches, inter, hidden);
      if (t0) { tap("14_fc1", hbuf, (std::size_t)n_patches * inter); }
      gelu(_fn_gelu_tanh, hbuf, h2, n_patches * inter);
      if (t0) { tap("15_gelu", h2, (std::size_t)n_patches * inter); }
      gemm(h2, blk.fc2w, blk.fc2b, out2, n_patches, hidden, inter);
      if (t0) { tap("16_fc2", out2, nh); }
      residual(x, out2, x, n_patches * hidden);
      if (t0) { tap("17_block0_out", x, nh); }
      // Qwen3-VL deepstack: after a tapped block, merge the CURRENT [n_patches,
      // hidden] residual with the postshuffle-norm merger -> [n_im, outh]. The
      // norm is over the merged window (mdim), so the contiguous x is read as
      // [n_im, mdim] directly (same reshape the main merger uses for fc1).
      for (std::size_t i = 0; i < _cfg.deepstack_indexes.size(); ++i) {
        if (_cfg.deepstack_indexes[i] != b) { continue; }
        const DsMerger& d = _ds[i];
        ln(x, d.dnw, d.dnb, ds_n1, n_im, mdim);        // postshuffle LN over mdim
        gemm(ds_n1, d.fc1w, d.fc1b, ds_h, n_im, mdim, mdim);
        gelu(_fn_gelu_erf, ds_h, ds_h, n_im * mdim);
        gemm(ds_h, d.fc2w, d.fc2b, ds_out[i], n_im, outh, mdim);
        tap(("19_deepstack" + std::to_string(i)).c_str(), ds_out[i],
            (std::size_t)n_im * outh);
      }
    }

    // Patch merger: per-patch LN, then reshape [n_im, S^2*hidden] -> fc1
    // -> GELU(erf) -> fc2.
    ln(x, _mnw, _mnb, n1, n_patches, hidden);
    // Merger fc1 [mdim,mdim] -> GELU -> fc2 [out_hidden,mdim], where the
    // input rows are the [n_im, S*S*hidden] flattened windows (mdim wide).
    gemm(n1, _mfc1w, _mfc1b, mg, n_im, mdim, mdim);
    gelu(_fn_gelu_erf, mg, mg, n_im * mdim);
    gemm(mg, _mfc2w, _mfc2b, emb, n_im, outh, mdim);
    // The tower's FINAL output (what Result::embeddings carries).
    tap("18_tower_out", emb, (std::size_t)n_im * outh);
  }
  const auto t_host = Clock::now();
  flops.flush(stream);
  _flops_counted.fetch_add(flops.flushed(), std::memory_order_relaxed);
  stream.commit().wait();

  // Write the block-0 trace as f32 (decoded from the tower's own dtype), one
  // file per op: <dir>/<name>.f32. The reference dumps the same tap names, so
  // a per-op rel-L2 says WHICH operation diverges rather than "the tower
  // drifted".
  if (trace_dir != nullptr && !taps.empty()) {
    for (const Tap& t : taps) {
      const auto* q = static_cast<const std::uint16_t*>(t.buf.contents());
      std::vector<float> f(t.n);
      for (std::size_t i = 0; i < t.n; ++i) { f[i] = dec_elt_(q[i], _bf16); }
      const std::string sub =
          std::string(trace_dir) + "/" + (_bf16 ? "bf16" : "f16");
      std::error_code _ec;
      std::filesystem::create_directories(sub, _ec);
      const std::string path = sub + "/" + t.name + ".f32";
      std::FILE* fp = std::fopen(path.c_str(), "wb");
      if (fp != nullptr) {
        std::fwrite(f.data(), 4, f.size(), fp);
        std::fclose(fp);
      }
    }
    std::fprintf(stderr, "[vis-trace] wrote %zu block-0 taps to %s/%s "
                 "(n_patches=%d hidden=%d)\n", taps.size(), trace_dir,
                 _bf16 ? "bf16" : "f16", n_patches, hidden);
  }
  const auto t_gpu = Clock::now();
  if (profile) {
    auto ms = [](Clock::duration d) {
      return std::chrono::duration<double, std::milli>(d).count();
    };
    std::printf("MetalQwenVisionEncoder profile: %dx%d -> %d tok (grid "
                "%dx%d) | host-preproc %.2f | gpu %.2f | total %.2f ms\n",
                H, W, res.n_tokens, grid_h, grid_w, ms(t_host - t_enter),
                ms(t_gpu - t_host), ms(t_gpu - t_enter));
  }

  // Native-f16 zero-copy: hand back the GPU f16 buffer directly (no
  // host-f32 readback). The LM splice copies f16 rows straight in.
  res.embeddings = std::move(emb);
  res.out_hidden = outh;
  res.deepstack = std::move(ds_out);
  return res;
}

}  // namespace vpipe::genai
