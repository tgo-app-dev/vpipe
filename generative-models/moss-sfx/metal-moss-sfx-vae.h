#ifndef VPIPE_GENERATIVE_MODELS_MOSS_SFX_METAL_MOSS_SFX_VAE_H
#define VPIPE_GENERATIVE_MODELS_MOSS_SFX_METAL_MOSS_SFX_VAE_H

// MOSS-SoundEffect's DAC decoder (descript-audio-codec, continuous).
//
// vae/vae_128d_48k.pth: post_quant_conv, then decoder.model as
//   0  WNConv1d 128 -> 2048, k=7
//   1..5  DecoderBlock, strides 8, 5, 4, 3, 2 (hop 960)
//   6  Snake1d
//   7  WNConv1d 64 -> 1, k=7
//   8  Tanh
// Each block is Snake, weight-normed ConvTranspose (k = 2 * stride,
// pad ceil(stride / 2), output_padding stride % 2), then three residual
// units at dilations 1, 3, 9. Snake is x + sin(a x)^2 / (a + 1e-9),
// alpha stored as is. Activations are f16; the reference is fp32.
//
// A decode is the WHOLE latent. The stage crops the waveform afterwards.
// Generation does not encode.

#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::metal_compute {
class MetalCompute;
class ComputeEncoder;
}

namespace vpipe::genai {

class WeightSet;

class MetalMossSfxVae {
public:
  static constexpr int kLatentDim = 128;
  static constexpr int kSampleRate = 48000;

  // `ws` is the vae/ directory (its .pth beside config.json).
  static std::unique_ptr<MetalMossSfxVae> load(
      std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
      std::string* err = nullptr);
  ~MetalMossSfxVae();

  int hop() const { return _hop; }
  bool uses_mma() const { return _use_mma; }
  long long mma_gemms() const { return _mma_gemms; }
  std::size_t resident_bytes() const;
  // Scratch a decode of `frames` latent frames allocates, from the
  // published widths. The loader checks the checkpoint matches them.
  static std::size_t plan_scratch_bytes(int frames);
  int natural_length(int frames) const;

  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }

  using ProgressFn = std::function<bool(int done, int total)>;

  // `z` is channel-major [kLatentDim, frames] f32. `pcm` comes back
  // mono f32, tanh'd, of natural_length(frames) samples, then cropped
  // to `samples` when that is in (0, natural].
  bool decode(const float* z, int frames, int samples,
              std::vector<float>* pcm, const ProgressFn& progress = {},
              std::string* err = nullptr);

private:
  MetalMossSfxVae() = default;

  struct Conv {
    metal_compute::SharedBuffer w, b;
    int cin = 0, cout = 0, k = 1, dilation = 1, pad = 0, stride = 1;
    bool empty() const { return w.empty(); }
  };
  struct Snake {
    metal_compute::SharedBuffer ealpha, rbeta;
    int c = 0;
    bool empty() const { return ealpha.empty(); }
  };
  struct ResUnit {
    Snake a1, a2;
    Conv c1, c2;
  };
  struct Block {
    Snake act;
    Conv up;
    ResUnit res[3];
    int rate = 1;
  };

  bool init_(const std::shared_ptr<WeightSet>& ws,
             metal_compute::MetalCompute* mc, std::string* err);
  Conv conv_(WeightSet& ws, const std::string& nm, bool transposed,
             int dilation, int stride);
  Snake snake_(WeightSet& ws, const std::string& nm);
  bool ensure_(int frames);
  bool gemm_mma_(metal_compute::ComputeEncoder& enc,
                 const metal_compute::SharedBuffer& x,
                 const metal_compute::SharedBuffer& w,
                 const metal_compute::SharedBuffer* bias,
                 const metal_compute::SharedBuffer& y, std::size_t ye,
                 int M, int N, int K);
  void gemm_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer* bias,
             const metal_compute::SharedBuffer& y, std::size_t ye,
             int M, int N, int K);
  void conv_run_(metal_compute::ComputeEncoder& enc, const Conv& c,
                 const metal_compute::SharedBuffer& in,
                 const metal_compute::SharedBuffer& out, int T);
  void snake_run_(metal_compute::ComputeEncoder& enc, const Snake& s,
                  const metal_compute::SharedBuffer& in,
                  const metal_compute::SharedBuffer& out, int T);

  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  Conv _post, _conv_in, _conv_out;
  Snake _act_out;
  std::vector<Block> _blocks;
  int _hop = 1;
  int _scratch_T = 0;
  long long _mma_gemms = 0;

  metal_compute::ComputeLibrary _lib_gemm, _lib_elt, _lib_avae, _lib_mma;
  metal_compute::ComputeFunction _fn_gemm, _fn_im2col, _fn_col2im;
  metal_compute::ComputeFunction _fn_snake, _fn_add;
  metal_compute::ComputeFunction _fn_mma, _fn_mma_deep, _fn_bias_rows;
  bool _use_mma = false;
  int _mma_min_m = 64;
  int _mma_min_n = 64;

  metal_compute::SharedBuffer _a, _b, _c, _pre, _col;
  std::size_t _col_cap = 0;
  GpuFlopsTally _flops;
};

}  // namespace vpipe::genai

#endif
