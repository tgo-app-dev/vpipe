#ifndef VPIPE_GENERATIVE_MODELS_TRELLIS2_METAL_TRELLIS2_DIT_H
#define VPIPE_GENERATIVE_MODELS_TRELLIS2_METAL_TRELLIS2_DIT_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/dit-flops.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

// TRELLIS.2's FLOW TRANSFORMER (microsoft/TRELLIS.2, MIT): one class for the
// sparse-structure model (SparseStructureFlowModel: every voxel of a 16^3
// grid) and the structured-latent ones (SLatFlowModel: the voxels the
// structure keeps) -- they are one block over a token list with voxel
// coordinates. 30 blocks of 1536 (12 heads of 128, MLP 8192, GELU tanh),
// a modulation shared from the time step (share_mod: each block's own
// vector plus the model's), self-attention with per-head RMSNorm and a 3-D
// rotary embedding from the coordinates, cross-attention to the picture's
// DINOv3 features (q / k RMSNorm), bf16 as the reference runs the blocks;
// the time embedding, the input and the output layers f32 as it does.
//
// Classifier-free guidance's negative is the ZERO condition: its keys are
// all one row (the bias, normed) and its values the bias, so the softmax is
// uniform and the attention IS that value -- run as one key.
//
// PIXAL3D (TencentARC/Pixal3D, MIT; image_attn_mode "proj") is this block
// with one addition: each block's proj_linear maps a token's own image
// feature (its voxel lifted into the views, generative-models/pixal3d/) to
// the width and adds it to the cross attention's output -- h + (proj +
// cross), the sum rounded once -- and the cross attention reads only the
// pictures' class and register tokens. Its checkpoints are F32: the blocks'
// linears run bf16 (the reference casts them), the norms, the q / k
// gammas and the modulation stay f32 as the reference leaves them.

class MetalTrellis2Dit {
 public:
  struct Config {
    int res = 16, in_ch = 8, out_ch = 8;
    int dim = 1536, blocks = 30, heads = 12, ffn = 8192, cond = 1024;
    // Pixal3D's projected features' width (image_attn_mode "proj"); 0:
    // TRELLIS.2's cross attention alone.
    int proj_in = 0;
    // SageAttention's int8 on the matrix cores (0 off, 1 QK, 2 + P*V) for
    // every attention of 4096 query rows or more (relayvsr::Ops::
    // cross_attention's line) -- the zero condition's one key excepted:
    // the stage sets it only where there are matrix cores.
    int sage = 0;
    // The int8 GEMM tiers on the blocks' projections (q|k|v, the
    // attentions' outputs, the cross query, the MLP's two): -1 off, 0
    // accurate (quantized per call), 1 fast, 2 token, 3 token_plain (held
    // int8) -- relayvsr::effective_i8_tier's answer, matrix cores only.
    // The condition's key / value projection stays bf16 (run once a
    // picture), as do the f32 input, output and time layers.
    int i8_tier = -1;
    bool autotune = true;
  };
  // ckpts/<name>.json beside the .safetensors; anything other than the
  // architecture above (pe_mode rope, share_mod, qk_rms_norm both; the
  // cross or Pixal3D's proj image attention) is refused by name.
  static bool config_from_file(const std::string& file, Config* out,
                               std::string* err);
  static std::unique_ptr<MetalTrellis2Dit>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);
  ~MetalTrellis2Dit();

  // The picture's features f32 [tokens, cond]: every block's cross keys
  // and values, computed once (held until the next set_cond or release).
  bool set_cond(const std::vector<float>& cond, int tokens, std::string* err);
  void release_cond();
  // Pixal3D: each token's projected feature, f32 [tokens, proj_in], for
  // the forwards on those tokens (held until the next set_proj or
  // release). The zero condition reads none (its proj_linear is its
  // bias).
  bool set_proj(const std::vector<float>& feats, int tokens,
                std::string* err);

  // One forward: x f32 [N, in_ch] at voxels xyz [N, 3] and flow time t
  // (0..1) under the condition (`neg`: the zero condition) -> v f32
  // [N, out_ch].
  bool forward(const std::vector<float>& x,
               const std::vector<std::int32_t>& xyz, double t, bool neg,
               std::vector<float>* v, std::string* err);

  std::uint64_t held_bytes() const;
  // What a load holds at cfg.i8_tier (each projection as held).
  static std::uint64_t weight_bytes(const Config& cfg);
  // One forward's working set at `tokens` -- with the int8 context's and
  // Sage's scratch at cfg's tier and mode, the condition at `cond_tokens`
  // -- and the condition's keys and values.
  static std::uint64_t scratch_bytes(const Config& cfg, std::uint64_t tokens,
                                     std::uint64_t cond_tokens = 0);
  static std::uint64_t cond_bytes(const Config& cfg,
                                  std::uint64_t cond_tokens);
  const Config& config() const noexcept { return _cfg; }
  double flops_counted() const noexcept
  {
    return (double)(_flops.flushed() + _flops.pending());
  }
  // Engagement: the tier this load runs (-1 off), the GEMMs since load on
  // the int8 route, and the attentions that ran Sage's int8 (1 the QK
  // alone, 2 with the P*V).
  int i8_tier() const noexcept { return _ops ? _ops->i8_tier() : -1; }
  long i8_gemms() const noexcept { return _ops ? _ops->i8_gemms() : 0; }
  long sage_calls(int mode) const noexcept
  {
    return _ops ? _ops->cross_int8_calls(mode) : 0;
  }
  bool matrix_cores() const noexcept { return _ops && _ops->matrix_cores(); }

 private:
  MetalTrellis2Dit() = default;
  struct Block {
    relayvsr::Proj qkv, so, q, co, m0, m2, pl;   // pl: Pixal3D's proj
    metal_compute::SharedBuffer kv_w, kv_b;               // elt
    metal_compute::SharedBuffer sq_g, sk_g, cq_g, ck_g;   // f32 [H, 128]
    metal_compute::SharedBuffer pl_b;                     // elt [dim]
    metal_compute::SharedBuffer n2_w, n2_b;               // f32
    std::vector<float> mod;                               // bf16 values
    // The condition's keys / values, and the zero condition's one row.
    metal_compute::SharedBuffer ck, cv, nk, nv;
  };
  void ensure_scratch_(int n);
  bool reserve_accel_(int n, std::string* err);

  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib;
  metal_compute::ComputeFunction _fn_ln, _fn_res, _fn_act, _fn_in, _fn_out,
      _fn_qk, _fn_copy, _fn_add;
  metal_compute::CommandStream _stream;
  std::vector<Block> _b;
  std::vector<float> _te0_w, _te0_b, _te2_w, _te2_b, _ada_w, _ada_b;
  metal_compute::SharedBuffer _in_w, _in_b, _out_w, _out_b, _freq;  // f32
  metal_compute::SharedBuffer _mods;            // f32 [blocks, 6, dim]
  int _cond_tokens = 0;
  metal_compute::SharedBuffer _proj;            // elt [tokens, proj_in]
  int _proj_tokens = 0;
  // Scratch, at the most tokens a forward has asked.
  int _cap = 0;
  metal_compute::SharedBuffer _h, _y, _qkv, _q, _k, _v, _a, _o, _t, _xin,
      _coords, _vout, _p;
  mutable GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
