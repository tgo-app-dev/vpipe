#ifndef VPIPE_GENERATIVE_MODELS_TRELLIS2_METAL_DINOV3_H
#define VPIPE_GENERATIVE_MODELS_TRELLIS2_METAL_DINOV3_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

namespace relayvsr {
class Ops;
}

// A DINOv3 ViT (facebook/dinov3-vit*16-pretrain-*, transformers'
// DINOv3ViTModel; the DINOv3 license) as an image conditioner: patch-16
// embedding, a class and `registers` register tokens, pre-norm blocks of
// heads of 64 with the 2-D rotary embedding on the patch tokens only (no
// position table), layer-scaled residuals, an exact-GELU MLP. What TRELLIS.2
// takes from it -- extract_features -- is EVERY token of the last block
// layer-normed without the model's own affine. Weights f16, the residual
// stream f32; the reference runs f32.
//
// TRIPOSPLAT (VAST-AI-Research/TripoSplat, MIT) conditions on the ViT-H/16+
// (1280 wide, 20 heads, 32 layers): its MLP GATED (gate_proj, up_proj:
// silu(g) * u), and what it takes is the model's own final norm (affine)
// THEN the plain layer norm -- `gated` and `final_norm`, read off its
// tensors (config_from_weights: a single .safetensors, no config.json).
class MetalDinov3 {
 public:
  struct Config {
    int dim = 1024, layers = 24, heads = 16, ffn = 4096, registers = 4;
    float eps = 1e-5f, rope_theta = 100.0f;
    bool gated = false;        // a SwiGLU MLP (gate_proj, up_proj)
    // The features: the last block's tokens through the model's own norm
    // (affine) before the plain layer norm (TripoSplat), not straight
    // into it (TRELLIS.2).
    bool final_norm = false;
  };
  // config.json in `dir` (gated MLPs refused by name).
  static bool config_from_dir(const std::string& dir, Config* out,
                              std::string* err);
  // ...off the tensors of a transformers DINOv3ViTModel checkpoint (heads
  // of 64; `gated` where its layers carry gate_proj). final_norm false.
  static bool config_from_weights(const WeightSet& ws, Config* out,
                                  std::string* err);
  static std::unique_ptr<MetalDinov3>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);
  ~MetalDinov3();

  // `pixels` f32 [3, size, size] already normalized (ImageNet mean / std);
  // out f32 [1 + registers + (size / 16)^2, dim].
  bool features(const std::vector<float>& pixels, int size,
                std::vector<float>* out, std::string* err);

  std::uint64_t held_bytes() const;
  static std::uint64_t weight_bytes(const Config& cfg);
  static std::uint64_t scratch_bytes(const Config& cfg, int size);
  double flops_counted() const noexcept
  {
    return (double)(_flops.flushed() + _flops.pending());
  }

 private:
  MetalDinov3() = default;
  struct Layer {
    // up: [F, D], or gate | up [2 F, D] when gated.
    metal_compute::SharedBuffer qkv_w, qkv_b, o_w, o_b, up_w, up_b, dn_w,
        dn_b;                                   // f16
    metal_compute::SharedBuffer n1_w, n1_b, n2_w, n2_b, ls1, ls2;   // f32
  };
  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib, _lib_elt, _lib_attn;
  metal_compute::ComputeFunction _fn_ln, _fn_res, _fn_rope, _fn_gelu,
      _fn_swiglu, _fn_ln16;
  metal_compute::SharedBuffer _norm_w, _norm_b;   // f32, final_norm
  metal_compute::ComputeFunction _fn_attn[4];
  bool _nax = false;
  metal_compute::CommandStream _stream;
  std::vector<Layer> _l;
  metal_compute::SharedBuffer _patch_w, _patch_b;   // f16 [dim, 768], f16
  std::vector<float> _cls, _reg;
  mutable GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
