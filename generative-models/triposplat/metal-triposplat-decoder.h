#ifndef VPIPE_GENERATIVE_MODELS_TRIPOSPLAT_METAL_TRIPOSPLAT_DECODER_H
#define VPIPE_GENERATIVE_MODELS_TRIPOSPLAT_METAL_TRIPOSPLAT_DECODER_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/dit-flops.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

// TRIPOSPLAT'S GAUSSIAN DECODER (VAST-AI-Research/TripoSplat, MIT;
// OctreeGaussianDecoder): the latent [8192, 16] to a cloud of N Gaussians,
// in two models over the same latent (each block's cross-attention reads
// it, q / k per-head RMSNorm, heads of 64):
//
//   OCTREE (OctreeProbabilityFixedlenDecoder, 4 cross-only blocks of 1024
//   modulated by the LEVEL): N / 32 points placed down an octree of eight
//   levels -- each occupied cell's eight children given probabilities,
//   the cell's points shared among them by systematic resampling -- and
//   jittered inside their 1/256 cell.
//   GAUSSIANS (ElasticGaussianFixedlenDecoder, 16 blocks: self-attention,
//   cross-attention, MLP): 32 Gaussians a point -- an offset (tanh of the
//   prediction plus a fixed Hammersley perturbation, scaled by a learned
//   softplus), a DC colour, scales (softplus), a rotation, an opacity.
//
// fp16 as the reference runs it; the sampling and the Gaussians' assembly
// on the host in f32.
class MetalTripoSplatDecoder {
 public:
  struct Config {
    int dim = 1024, heads = 16, ffn = 4096, lat_ch = 16;
    int octree_blocks = 4, gs_blocks = 16, levels = 8;
    int per_point = 32;   // Gaussians a point
    // The representation's constants (the reference's GS_DECODER_ARGS).
    float kernel = 0.0009f, scaling_bias = 0.004f, opacity_bias = 0.1f;
    float perturb_size = 1.5f;
    float rot_lr = 0.1f;
    int i8_tier = -1;
    bool autotune = true;
  };
  static bool config_from_weights(const WeightSet& ws, Config* out,
                                  std::string* err);
  static std::unique_ptr<MetalTripoSplatDecoder>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);
  ~MetalTripoSplatDecoder();

  // The latent f32 [tokens, lat_ch]: every block's keys and values,
  // computed once (held until release_latent).
  bool set_latent(const std::vector<float>& lat, int tokens,
                  std::string* err);
  void release_latent();

  // The octree model on `parents` f32 [L, 3] (cell centres in [0, 1]) at
  // level resolution `res` (2, 4, ... 256): logits f32 [L, 8], child c at
  // offset (c & 1, c >> 1 & 1, c >> 2 & 1).
  bool octree_logits(const std::vector<float>& parents, int res,
                     std::vector<float>* logits, std::string* err);
  // The Gaussian decoder on `points` f32 [P, 3] in [0, 1]: features f32
  // [P, 32 x 15] (its out_proj's, f16 rounded).
  bool gaussian_features(const std::vector<float>& points,
                         std::vector<float>* feats, std::string* err);

  // The octree's sampling (OctreeProbabilityFixedlenDecoder.sample,
  // systematic): `points` cells' worth of points, `uniform()` drawing each
  // row's offset (one a row, in row order) and then each point's jitter
  // (three a point). `logits` runs the model at a level (the hook a test
  // replays; null: octree_logits). Points f32 [n, 3] in [0, 1].
  using Uniform = std::function<float()>;
  using LevelProbs = std::function<bool(const std::vector<float>& parents,
                                        int res, std::vector<float>* probs,
                                        std::string* err)>;
  bool sample_points(int n, const Uniform& uniform,
                     std::vector<float>* points, std::string* err,
                     const LevelProbs& probs = {});
  // The systematic resampling of one row: `count` points among the
  // children by `probs` [8] -> counts [8].
  static void systematic(const float* probs, int count, float u,
                         int* counts);

  // The Gaussians of `points` [P, 3] from their features: positions (the
  // reference's frame: the box [-0.5, 0.5]^3, +Z up), linear scales,
  // rotations (w, x, y, z; not normalized), opacities (0..1) and the DC
  // colour's SH coefficient, each [P * 32, k].
  struct Gaussians {
    std::vector<float> xyz, scale, rot, opacity, dc;
    std::size_t count() const noexcept { return opacity.size(); }
  };
  void assemble(const std::vector<float>& points,
                const std::vector<float>& feats, Gaussians* out) const;

  // Gives the working set back (the next forward makes it again).
  void release_scratch();

  std::uint64_t held_bytes() const;
  static std::uint64_t weight_bytes(const Config& cfg);
  // The working set at `points` (and the latent's `tokens`), with the
  // host's points and features.
  static std::uint64_t scratch_bytes(const Config& cfg, int points,
                                     int tokens);
  const Config& config() const noexcept { return _cfg; }
  double flops_counted() const noexcept
  {
    return (double)(_flops.flushed() + _flops.pending());
  }
  long i8_gemms() const noexcept { return _ops ? _ops->i8_gemms() : 0; }

 private:
  MetalTripoSplatDecoder() = default;
  struct Cross {
    relayvsr::Proj q, o;
    metal_compute::SharedBuffer kv_w, kv_b;   // elt [2 D, lat_ch]
    metal_compute::SharedBuffer qg, kg;       // f32 [H, 64]
    metal_compute::SharedBuffer k, v;         // the latent's, elt
  };
  struct OBlock {
    Cross ca;
    relayvsr::Proj m0, m2;
  };
  struct GBlock {
    relayvsr::Proj qkv, so, m0, m2;
    metal_compute::SharedBuffer sqg, skg;     // f32 [H, 64]
    metal_compute::SharedBuffer n2w, n2b;     // f32
    Cross ca;
  };
  bool load_cross_(WeightSet& w, const std::string& p, Cross* c,
                   std::string* err);
  void ensure_scratch_(int n);
  // h = input_layer(in_proj(x) + pe(x)) into _h for points x [n, 3].
  void embed_(metal_compute::ComputeEncoder& enc,
              const std::vector<float>& pts, int n, bool octree);
  void cross_(metal_compute::ComputeEncoder& enc, const Cross& c, int n);
  void attn_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& q, std::size_t q_ld,
             const metal_compute::SharedBuffer& k,
             const metal_compute::SharedBuffer& v, std::size_t v_off,
             std::size_t kv_ld, int n, int kn);

  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib, _lib_t2, _lib_attn;
  metal_compute::ComputeFunction _fn_qk, _fn_ln, _fn_res, _fn_act, _fn_in,
      _fn_out, _fn_add;
  metal_compute::ComputeFunction _fn_attn[4];
  bool _nax = false;
  metal_compute::CommandStream _stream;
  // The octree.
  std::vector<OBlock> _ob;
  relayvsr::Proj _o_input;
  metal_compute::SharedBuffer _o_in_w, _o_in_b;      // f32 [D, 3]
  std::vector<float> _le0_w, _le0_b, _le2_w, _le2_b, _oada_w, _oada_b;
  metal_compute::SharedBuffer _o_out_w, _o_out_b;    // f32 [8, D]
  metal_compute::SharedBuffer _omod;                 // f32 [6 D]
  // The Gaussians.
  std::vector<GBlock> _gb;
  relayvsr::Proj _g_input, _g_out;
  metal_compute::SharedBuffer _g_in_w, _g_in_b;      // f32 [D, 3]
  std::vector<float> _perturb;                       // [32, 3]
  float _base_offset = 0.0f;
  int _lat_tokens = 0;
  int _cap = 0;
  metal_compute::SharedBuffer _h, _y, _qkv, _q, _k, _a, _o, _t, _pe, _xin,
      _lout, _feat;
  mutable GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
