#ifndef VPIPE_GENERATIVE_MODELS_TRIPOSPLAT_METAL_TRIPOSPLAT_FLOW_H
#define VPIPE_GENERATIVE_MODELS_TRIPOSPLAT_METAL_TRIPOSPLAT_FLOW_H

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

// TRIPOSPLAT'S FLOW MODEL (VAST-AI-Research/TripoSplat, MIT;
// LatentSeqMMFlowModel): a latent of 8192 tokens x 16 -- each token at a
// fixed point of a scrambled 3-D Sobol sequence, embedded by its
// coordinates -- and a 5-wide "camera" token are denoised jointly against
// the picture's tokens (DINOv3 ViT-H+ features beside the FLUX.2 VAE's
// latent, 4101 tokens). Two refiner blocks on the latent (modulated) and
// two on the picture (unmodulated, LayerNorms affine) first, then 24 joint
// blocks over [latent | picture | camera] -- 1024 wide, 16 heads of 64, MLP
// 4096 (GELU tanh), a modulation shared from the time step (each block's
// shift_table added), q / k per-head RMSNorm after a ROTARY EMBEDDING
// LEARNED FROM THE CONTENT: each block's RePo layer maps its input (a
// LayerNorm, a gated 1024 -> 128 map, 128 -> 3 a head) to three position
// offsets a head and token, rotating the head's adjacent pairs by offset
// x a learned frequency x pi (20 / 20 / 24 dims to the three axes).
//
// The picture's refiners do not depend on the time step: their output is
// computed once a picture (set_cond) and reused by every forward. The
// guidance's negative is the ZERO condition: every picture token the same
// row, so its refiners run on one row, broadcast.
//
// fp16 as the reference runs it; the time embedding, the input layer and
// the output layers (their modulation folded in) f32.
class MetalTripoSplatFlow {
 public:
  struct Config {
    int tokens = 8192, in_ch = 16, cam_ch = 5;
    int dim = 1024, heads = 16, ffn = 4096;
    int blocks = 24, refiners = 2;
    int cond1 = 1280, cond2 = 128;
    // The int8 GEMM tiers on the blocks' projections (q|k|v, the
    // attention's output, the MLP's two): -1 off, 0 accurate, 1 fast,
    // 2 token, 3 token_plain -- relayvsr::effective_i8_tier's answer,
    // matrix cores only. The RePo maps, the condition's embedders and the
    // f32 layers stay as they are.
    int i8_tier = -1;
    bool autotune = true;
  };
  // Off the tensors (refused by name where they are not this model's).
  static bool config_from_weights(const WeightSet& ws, Config* out,
                                  std::string* err);
  static std::unique_ptr<MetalTripoSplatFlow>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);
  ~MetalTripoSplatFlow();

  // The picture's tokens: f1 f32 [ctx, cond1] (DINOv3) and f2 f32
  // [ctx, cond2] (the VAE's, five zero rows first). Embedded and run
  // through the picture's refiners once; held until release_cond().
  bool set_cond(const std::vector<float>& f1, const std::vector<float>& f2,
                int ctx, std::string* err);
  void release_cond();

  // One forward at flow time t (0..1): x f32 [tokens, in_ch], cam f32
  // [cam_ch] -> v f32 [tokens, in_ch], vc f32 [cam_ch], under the picture
  // (`neg`: the zero condition).
  bool forward(const std::vector<float>& x, const std::vector<float>& cam,
               double t, bool neg, std::vector<float>* v,
               std::vector<float>* vc, std::string* err);

  // The 8192 points the latent's tokens sit at (SobolEngine(3, scramble,
  // seed 123), as torch draws them), f32 [tokens, 3].
  static std::vector<float> sobol_points(int n);

  // Gives the working set back (the next forward makes it again).
  void release_scratch();

  std::uint64_t held_bytes() const;
  static std::uint64_t weight_bytes(const Config& cfg);
  // A forward's working set beside the picture's `ctx` tokens (the held
  // condition, both signs, included), at cfg's tier.
  static std::uint64_t scratch_bytes(const Config& cfg, int ctx);
  const Config& config() const noexcept { return _cfg; }
  double flops_counted() const noexcept
  {
    return (double)(_flops.flushed() + _flops.pending());
  }
  int i8_tier() const noexcept { return _ops ? _ops->i8_tier() : -1; }
  long i8_gemms() const noexcept { return _ops ? _ops->i8_gemms() : 0; }
  bool matrix_cores() const noexcept { return _ops && _ops->matrix_cores(); }

 private:
  MetalTripoSplatFlow() = default;
  struct Repo {
    metal_compute::SharedBuffer nw, nb;      // f32 LayerNorm
    metal_compute::SharedBuffer gc;          // elt [256, dim]: gate|content
    metal_compute::SharedBuffer fm;          // elt [3 H, 128]
    metal_compute::SharedBuffer freq;        // f32 [32]
  };
  struct Block {
    relayvsr::Proj qkv, out, m0, m2;
    metal_compute::SharedBuffer qg, kg;      // f32 [H, 64]
    metal_compute::SharedBuffer n1w, n1b, n2w, n2b;   // f32 (context)
    std::vector<float> shift;                // [6 dim] (modulated)
    Repo repo;
  };
  bool load_block_(WeightSet& w, const std::string& p, bool modulated,
                   const std::string& repo, Block* b, std::string* err);
  void ensure_scratch_(int n);
  // One block over rows [0, n) of _h; `mod` its modulation (f32 [6 dim])
  // or null (the picture's unmodulated refiners).
  void block_(metal_compute::ComputeEncoder& enc, const Block& b, int n,
              const metal_compute::SharedBuffer* mod, std::size_t mod_off);
  bool reserve_accel_(int n, std::string* err);

  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib, _lib_t2, _lib_attn;
  metal_compute::ComputeFunction _fn_qk, _fn_gated, _fn_fill;
  metal_compute::ComputeFunction _fn_ln, _fn_res, _fn_act, _fn_in, _fn_out,
      _fn_add, _fn_copy;
  metal_compute::ComputeFunction _fn_attn[4];
  bool _nax = false;
  metal_compute::CommandStream _stream;
  std::vector<Block> _noise, _ctx, _joint;
  std::vector<float> _te0_w, _te0_b, _te2_w, _te2_b, _ada_w, _ada_b;
  std::vector<float> _shift_tab;             // [2, dim]
  std::vector<float> _out_w, _out_b, _cam_w, _cam_b;   // f32
  std::vector<float> _cr0_w, _cr0_b, _cr2_w, _cr2_b;   // cam_refiner
  metal_compute::SharedBuffer _in_w, _in_b;            // f32
  metal_compute::SharedBuffer _c1_w, _c1_b, _c2_w, _c2_b;   // elt
  metal_compute::SharedBuffer _pe;           // elt [tokens, dim]
  // The picture after its refiners: the condition's rows, the zero
  // condition's one row.
  metal_compute::SharedBuffer _cpos, _cneg;
  int _ctx_tokens = 0;
  // Per forward.
  metal_compute::SharedBuffer _mods;         // f32 [blocks + refiners, 6 D]
  metal_compute::SharedBuffer _ow, _ob, _cw, _cb;   // f32 folded heads
  int _cap = 0;
  metal_compute::SharedBuffer _h, _y, _qkv, _q, _k, _a, _o, _t, _gc, _g,
      _delta, _xin, _vout, _cout;
  mutable GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
