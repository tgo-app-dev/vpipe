#ifndef VPIPE_GENAI_QUANTIZE_MODEL_QUANTIZER_H
#define VPIPE_GENAI_QUANTIZE_MODEL_QUANTIZER_H

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vpipe::metal_compute {
class MetalCompute;
}

namespace vpipe::genai {

struct QuantizeOptions {
  int   bits  = 8;            // backbone affine bit-width (4 | 8)
  int   group = 64;           // affine group size (32 | 64)
  float clip  = 1.0f;         // 1.0 = plain min/max (AWQ/unsloth clip hook)
  // Linear "leaf" names (the dotted segment just before ".weight") to
  // quantize; every other tensor passes through verbatim. Empty => the
  // default set (standard attention + MLP projections shared by the
  // Llama / Qwen / MOSS backbones). Prefix-agnostic, so it works across
  // checkpoints regardless of the module path. An entry ending in `*`
  // matches every leaf that starts with the rest ("shard_*": Qwen4's
  // n-gram table, shard_0 .. shard_127).
  std::vector<std::string> quant_linears;
  std::uint64_t shard_max_bytes = 5ull << 30;

  // Optional submodule SCOPE: when non-empty, ONLY tensors whose full name
  // contains this substring are eligible to quantize; everything else passes
  // through verbatim. Lets a multi-modal LLM quantize one part in isolation --
  // e.g. scope "language_model." to quantize just the text backbone and leave
  // the (precision-sensitive) vision/audio towers bf16, or scope "visual." to
  // quantize just the vision tower. Empty (default) => the whole model.
  std::string quant_scope;
  // Tensors whose NAME contains any of these substrings are NEVER quantized
  // (they pass through at their source dtype) even when their leaf is in
  // `quant_linears`. Needed when a family reuses one leaf name for both a big
  // block Linear and a small precision-sensitive head -- Boogu-Image's
  // feed_forward.linear_1/2/3 share leaves with its norm_out.linear_1/2 and
  // time_caption_embed.timestep_embedder.linear_1/2, which must stay bf16.
  std::vector<std::string> quant_exclude;
  // Broadened leaf rule for a scoped submodule: when true (with quant_scope
  // set), quantize EVERY 2D fp weight in scope whose leaf is not a norm /
  // embedding (ignore quant_linears). Vision/audio towers name their linears
  // differently (qkv / linear_fc1 / proj / ...), so the standard leaf set
  // misses them; this quantizes the tower wholesale. Off => the leaf set still
  // gates (right for the language backbone, whose leaves are standard).
  bool quant_all_in_scope = false;

  // ADDITIONAL submodules quantized wholesale, alongside the leaf-gated
  // main pass. `quant_scope` + `quant_all_in_scope` describe ONE region
  // and replace the leaf rule; this is for a checkpoint that needs both
  // conventions at once -- a multimodal encoder whose language backbone
  // has standard leaves (so the leaf set is right for it) while its
  // vision tower does not (qkv / linear_fc1 / proj / ...).
  //
  // A tensor whose name contains any of these is quantized under the
  // same wholesale rule as quant_all_in_scope: every 2D fp weight
  // except norms and embeddings. Note what that deliberately excludes
  // besides those -- anything not 2D, which is how a patch-embedding
  // CONVOLUTION (5D) stays out without being named.
  std::vector<std::string> quant_extra_scopes;

  // STACKED tensors quantized along their LAST axis, by leaf: a tensor
  // whose name's last dotted segment is listed here (no `.weight` suffix
  // -- MAGI-2-preview's routed experts, `...moe_mlp.W_gate` [E, 256,
  // 1280]) is read as one [rows, last] matrix (rows the product of the
  // other axes), group-affine quantized at the pass's bits and group, and
  // written UNDER ITS OWN NAME as the codes (U32 [..., last * bits / 32])
  // beside `<name>.scales` / `<name>.biases` ([..., last / group]). Any
  // rank >= 2; a last axis the group does not divide passes through,
  // counted with the leaf set's misses.
  std::vector<std::string> quant_stacks;

  // A source directory with no config.json (MAGI-2-preview's preview/ and
  // refiner/: their shapes are read off the tensors) is written one
  // holding only the `quantization` block (and `_vpipe_component`), not
  // refused.
  bool config_optional = false;

  // Stamped into the OUTPUT config.json as `_vpipe_component` when set.
  // A quantized sub-model is a bare directory: it has left the pipeline
  // that gave it meaning, and its own config says only what
  // ARCHITECTURE it is ("qwen3_vl"), not what ROLE it played. Detection
  // then has nothing to tag it with, so it registers as "type unknown"
  // and no picker offers it. The producer is the last thing that knows,
  // so it writes it down.
  std::string component_tag;

  // Also quantize the token-embedding table + (untied) lm_head, matching the
  // MLX convention (its checkpoints quantize embed/lm_head). Needed so a
  // standard LM (Qwen/Llama) RELOADS for inference -- the affine load path
  // expects them quantized. OFF by default so backbone-only models (MOSS,
  // whose wrapper keeps a bf16 embed for its host-side gather + audio embeds)
  // are unaffected.
  bool quant_embeddings = false;

  // Keep the MTP head (mtp.*) at ANY width. By default it is written only
  // at 4 bits group 64, which the dense Qwen3.5 MTP loader decodes, and
  // dropped otherwise; a hyper-connection model's head (Qwen4, Flash-Next)
  // loads through the same affine reader as its layers, any width.
  bool mtp_any_bits = false;

  // Keep every MoE router (`<layer>.mlp.gate.weight`) in its source dtype
  // instead of the w8 a Qwen3.5 MoE pack holds: the expert picks are
  // near-tie decisions, and a hyper-connection model's loader takes a
  // dense router (llama.cpp's GGUFs keep it F32, the oQ5e pack bf16).
  bool router_dense = false;

  // Scales and biases in BF16, with the codes fit to the ROUNDED pair --
  // what a bf16-compute model holds in memory -- rather than F16. For a
  // model whose forward runs bf16 (every MOSS backbone) an F16 pack's
  // scales are rounded to bf16 at load, after the codes were fit to the
  // unrounded ones: MEASURED on MOSS-TTS-v1.5 that doubles the w8 error
  // against the fp32 reference (rel 0.0109 against 0.0061). Taken only
  // where the in-memory build kernel applies: 8 bits, group 64, a bf16
  // or f32 source and no column fold; anything else stays F16. The layers
  // then come out byte-identical to that model's in-memory w8 build.
  bool bf16_scales = false;

  // THE DTYPE THE PACK WILL RUN IN (model-quantize's `run_dtype`): every
  // quantized tensor's scales and biases written in it -- BF16 or F16 --
  // with the codes fit to that rounded pair (AffineQuantizer::Scales), so
  // the dequant a model of that dtype runs is the one the codes were fit
  // to. kAsBefore keeps the original format: F16, the codes fit to the
  // unrounded scale (or bf16_scales' where that is set); a bf16 model then
  // rounds the F16 pair again at load. Either target supersedes
  // bf16_scales. MLX's affine format takes either dtype.
  enum class RunDtype { kAsBefore, kBf16, kF16 };
  RunDtype run_dtype = RunDtype::kAsBefore;

  // Zero-centered RMSNorm convention (the raw-HF Qwen3.5/3.6 family): the
  // checkpoint stores RMSNorm weights centered at 0 and the model applies
  // (1 + weight). vpipe's RMSNorm kernel multiplies by `weight` directly
  // (correct for MLX-converted checkpoints, which pre-fold the +1), so when
  // quantizing a raw-HF checkpoint we must add 1.0 to the affected norm
  // weights (input_layernorm, post_attention_layernorm, q_norm, k_norm, and
  // the final model norm) on the way out. The GATED GDN norm
  // (linear_attn.norm, ones-init, applied as `weight`) is excluded.
  bool norm_offset = false;

  // SmoothQuant activation-aware smoothing. When enabled, the quantizer runs
  // a LAYER-AWARE pass over <layer_prefix>layers.N: it derives per-input-
  // channel smoothing scales from calibration activation stats (calib_dir) +
  // the weight magnitudes, and folds them fp-equivalently (qkv-input <- norm,
  // gate/up-input <- norm, down-input <- up rows) before quantizing -- moving
  // quant difficulty off the spiky channels. (o/v GQA fold deferred.)
  bool        smoothquant   = false;
  float       smooth_alpha  = 0.5f;
  // AWQ weight clipping (the second half of the AWQ recipe, paired with the
  // scale search). When set (with smoothquant), each group's [min,max] is
  // shrunk toward its midpoint by the per-group clip ratio that minimizes the
  // activation-weighted group-affine reconstruction error -- saturating a
  // group's outliers to tighten the step for its inliers. Host-side (the fold
  // pass already holds f32 weights); the clamped weights quantize at clip=1.
  // OFF by default: on MOSS-v1.5 (+ the small calib) it REGRESSES end drift on
  // top of the scale search (proxy-vs-end divergence; see the
  // awq_reduces_4bit_drift test). Kept opt-in -- standard AWQ, may help other
  // models / larger calibration sets.
  bool        awq_clip      = false;
  std::string calib_dir;            // dir with calib_{qkv,o,gateup,down}.f32
  std::string layer_prefix  = "transformer.layers.";  // arch layer root
  int         n_layers      = 0;    // >0 required when smoothquant

  // unsloth-style mixed precision (sensitivity quant). When enabled, bit
  // width is assigned per-LAYER: every quantizable linear in a layer shares
  // one width (the runtime's mixed path corrupts a layer whose projections
  // carry DIFFERENT widths -- the fused q|k|v and gate|up groups assume a
  // uniform width -- and per-layer assignment is what unsloth / llama.cpp do).
  // Layers are ranked by aggregate sensitivity = sum over the layer's linears
  // of how much promotion base->high helps (the group-affine reconstruction-
  // error drop); the most-sensitive `mixed_frac` fraction of layers is
  // promoted to `high_bits`. The result is a genuine mixed checkpoint (the
  // loader auto-detects per-tensor bits from each weight's packed-column
  // count). The mixed-affine decode kernels are w{4,8}g64 only, so mixed
  // REQUIRES bits=4, high_bits=8, group=64, and n_layers>0 + layer_prefix.
  bool  mixed      = false;
  int   high_bits  = 8;
  float mixed_frac = 0.25f;          // fraction of LAYERS promoted to high_bits

  // Leaves (weight_leaf_ names) to quantize at `high_bits` instead of `bits`,
  // independent of `mixed`. For a precision-sensitive tensor type that is too
  // lossy at 4-bit but fine at 8-bit -- e.g. the Qwen-Image-Edit AdaLN
  // modulation ("1"): body @ w4, modulation @ w8. The loader auto-detects the
  // per-tensor bit width, so a checkpoint mixing widths loads + infers as-is.
  std::vector<std::string> high_bit_leaves;

  // Krea-2 DiT activation-aware weight CLIPPING (the fold-free half of AWQ; the
  // adaLN smoothing fold is obstructed by the shared timestep-dependent
  // time_mod_proj shift). When set, each quantized transformer_blocks.{L}
  // Linear's weight groups are clipped by awq_clip_search using its per-input-
  // channel activation from `calib_dir` (calib_{qkv,o,gateup,down}.f32, produced
  // by collect_dit_calibration) before quantizing at clip=1. Non-block DiT
  // Linears (img_in / txt_in / time_embed / text_fusion / final) quantize plain.
  // Requires calib_dir + n_layers (the main-block count).
  bool  dit_awq    = false;
  // DiT family for the AWQ activation mapping: "" / "krea2" -> the Krea-2
  // calib_{qkv,o,gateup,down}.f32 scheme; "flux2" -> per-group files
  // (dbl_*/sgl_*/emb_* from collect_flux2_calibration) mapped by the FLUX
  // topology (double/single blocks + embedders). Clip-only for flux2 (the
  // exact ff.down<-ff.up fold is Krea-2-specific).
  std::string dit_family;
};

// M0 per-tensor group-affine quantizer. Opens a source safetensors model,
// quantizes the configured linear weights to the MLX-affine layout
// (U32 codes + F16 scales + F16 biases), passes every other tensor through
// byte-for-byte (embeddings, heads, norms, the MOSS local transformer),
// rewrites config.json's top-level `quantization` block, and copies the
// remaining sidecar files (tokenizer, etc.). The output reloads via
// MetalLlamaWeights. Each tensor is processed one at a time, so peak RAM is
// ~one tensor -- already friendly to large models. Calibration / SmoothQuant
// / AWQ / per-layer streaming calibration arrive in later milestones.
class ModelQuantizer {
public:
  explicit ModelQuantizer(metal_compute::MetalCompute* mc) : _mc(mc) {}

  // Quantize in_dir -> out_dir. Returns false and sets *err on any failure.
  // `stop` is polled at the bulk per-tensor / per-layer loop boundaries so a
  // pipeline stop request aborts the (long) quantize cooperatively.
  bool run(const std::string& in_dir, const std::string& out_dir,
           const QuantizeOptions& opt, std::string* err,
           const std::function<bool()>& stop = [] { return false; }) const;

  static std::vector<std::string> default_quant_linears();

private:
  metal_compute::MetalCompute* _mc = nullptr;
};

}  // namespace vpipe::genai

#endif
