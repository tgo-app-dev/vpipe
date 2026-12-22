#ifndef VPIPE_GENERATIVE_MODELS_TRELLIS2_METAL_TRELLIS2_DECODER_H
#define VPIPE_GENERATIVE_MODELS_TRELLIS2_METAL_TRELLIS2_DECODER_H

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

// TRELLIS.2's DECODERS (microsoft/TRELLIS.2, MIT), fp16 as the reference
// runs them, on one kernel: the submanifold sparse convolution over a
// neighbour map (trellis2.metal's t2_spconv).
//
// THE STRUCTURED-LATENT DECODER (SparseUnetVaeDecoder; the shape decoder,
// FlexiDualGridVaeDecoder, is one with 7 outputs): from_latent (f32), then
// per level ConvNeXt blocks (a 3x3x3 conv, LayerNorm, a 4x SiLU MLP, the
// residual) and a channel-to-space block that splits each voxel into the
// children its subdivision keeps -- the shape decoder PREDICTS the
// subdivision (to_subdiv > 0), the texture decoder is GIVEN the shape's,
// so their voxels line up -- and last a LayerNorm and the output layer
// (f32). Four levels: a 64^3 latent decodes at 1024^3.
//
// THE SPARSE-STRUCTURE DECODER (SparseStructureDecoder,
// microsoft/TRELLIS-image-large's ss_dec_conv3d_16l8): a dense 3-D conv net
// from an [8, 16^3] latent to [64^3] occupancy logits, run here as the same
// sparse conv over every voxel of the grid (padding = absent neighbours);
// its pixel-shuffle upsampling is channel-to-space with every child kept,
// its weights' output channels permuted at load to the sparse order.
class MetalTrellis2Decoder {
 public:
  enum class Kind : int { kShape, kTex, kSs };
  struct Config {
    Kind kind = Kind::kShape;
    std::vector<int> channels;   // per level
    std::vector<int> blocks;     // ConvNeXt (or res) blocks per level
    int latent = 32;
    int out_ch = 7;
  };

  // `file` a ckpts/<name>.safetensors whose <name>.json beside it states
  // the architecture (checked; anything else refused by name).
  static bool config_from_file(const std::string& file, Config* out,
                               std::string* err);
  static std::unique_ptr<MetalTrellis2Decoder>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);
  ~MetalTrellis2Decoder();

  // A structured latent's decode. `xyz` the latent's voxels [N, 3] and
  // `lat` its features f32 [N, latent]. `guide` the subdivisions of each
  // level (the texture decoder's, from the shape's decode; null: the shape
  // decoder predicts its own). `upsample_only` k > 0 stops after the k-th
  // channel-to-space and hands back its voxels alone (the reference's
  // upsample(k), which the cascade quantizes into the next stage's
  // structure); 0 decodes through. Out: the voxels, their features f32
  // [M, out_ch] (a full decode), each level's subdivision mask [N_l, 8].
  struct Result {
    std::vector<std::int32_t> xyz;
    std::vector<float> feats;
    std::vector<std::vector<std::uint8_t>> subs;
  };
  bool decode(const std::vector<std::int32_t>& xyz,
              const std::vector<float>& lat,
              const std::vector<std::vector<std::uint8_t>>* guide,
              int upsample_only, Result* out, std::string* err);

  // The sparse-structure decode: z f32 [8, 16, 16, 16] -> logits f32
  // [64, 64, 64] (x the slowest).
  bool decode_ss(const std::vector<float>& z, std::vector<float>* logits,
                 std::string* err);

  // What a load holds, and a decode's largest working set for a final
  // level of `voxels` (the plan's figures).
  std::uint64_t held_bytes() const;
  static std::uint64_t scratch_bytes(const Config& cfg,
                                     std::uint64_t voxels);
  const Config& config() const noexcept { return _cfg; }
  // Whether the convolutions run on the matrix cores (trellis2_nax: M5
  // and later; VPIPE_TRELLIS2_NO_NAX_CONV=1 keeps the simdgroup kernel),
  // and how many have since load (an engagement check).
  bool conv_on_matrix_cores() const noexcept { return _nax; }
  long nax_convs() const noexcept { return _nax_convs; }
  double flops_counted() const noexcept
  {
    return (double)(_flops.flushed() + _flops.pending());
  }

 private:
  MetalTrellis2Decoder() = default;
  struct Conv {
    metal_compute::SharedBuffer w, b;   // w [Co, 27 Ci] elt, b f32
    int ci = 0, co = 0;
  };
  struct Lin {
    metal_compute::SharedBuffer w, b;   // elt, elt
    int k = 0, n = 0;
  };
  struct Norm {
    metal_compute::SharedBuffer w, b;   // f32
  };
  struct Block {   // ConvNeXt, a dense res block, or a level's C2S block
    Conv conv, conv2;
    Norm norm, norm2;
    Lin mlp0, mlp2, subdiv;
    bool up = false, res = false;
  };
  void conv_(metal_compute::ComputeEncoder& enc, const Conv& c,
             const metal_compute::SharedBuffer& x,
             const metal_compute::SharedBuffer& nb, int n,
             const metal_compute::SharedBuffer& y,
             const metal_compute::SharedBuffer* res);
  void ln_(metal_compute::ComputeEncoder& enc,
           const metal_compute::SharedBuffer& x, const Norm* nm,
           const metal_compute::SharedBuffer& y, int n, int d, float eps,
           bool silu);
  metal_compute::SharedBuffer buf_(std::size_t bytes);
  metal_compute::SharedBuffer upload_i32_(const std::vector<std::int32_t>&);

  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib, _lib_nax;
  metal_compute::ComputeFunction _fn_conv, _fn_c2s, _fn_ln, _fn_res,
      _fn_act, _fn_lin_in, _fn_out, _fn_conv_nax;
  bool _nax = false;
  mutable long _nax_convs = 0;
  metal_compute::CommandStream _stream;
  metal_compute::SharedBuffer _zero_f32;
  std::vector<std::vector<Block>> _levels;   // [level][block]
  Conv _in_conv, _out_conv;                  // sparse-structure only
  Norm _out_norm;
  metal_compute::SharedBuffer _lat_w, _lat_b, _out_w, _out_b;   // f32
  mutable GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
