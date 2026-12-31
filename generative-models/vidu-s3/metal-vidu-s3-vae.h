#ifndef VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_VAE_H
#define VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_VAE_H

// INTERNAL to generative-models/: not installed, not exported.

#include "apple-silicon/metal-compute/metal-compute.h"

#include <cstdint>
#include <memory>
#include <string>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

// Vidu-S3's video VAE (the release's engine/video_vae/wvae/wan2_2.py and
// light_wan2_2.py, read as data): Wan2.2's 48-channel CAUSAL ENCODER from
// Wan-AI/Wan2.2-TI2V-5B's Wan2.2_VAE.pth and the LightVAE DECODER
// (GensPI/Vidu-S3 lightvae/decoder.safetensors: a student of Wan2.2's
// decoder pruned to a quarter of its width, 64 at the top, its EMA
// weights), both streamed as the release streams them.
//
// The encoder takes a clip in chunks -- one frame, then four at a time --
// each to one latent frame (4x in time, 16x in space after a 2x2 patch
// fold). The decoder takes one latent frame a call and gives one frame
// for the first, four after. Every causal 3x3x3 convolution carries its
// last two input frames from call to call (zeros before the first), a
// temporal downsample its last frame, a temporal upsample's convolution
// starts at the second latent; so a clip cut into calls is the clip in
// one -- the release's streaming encode / decode exactly.
//
// Latents are WHITENED with Wan2.2's 48 means and stds (as the release
// keeps them, bf16): the encoder's head, its 1x1 conv and the whitening
// fold into one convolution, the decoder's un-whitening into its 1x1
// conv2. f32 activations channel-last; convolutions over half operands
// summed in f32 (vidu_vae.metal).
class MetalViduS3Vae {
 public:
  ~MetalViduS3Vae();

  // `enc`: Wan2.2_VAE.pth (only encoder.* and conv1.* are read); `dec`:
  // the LightVAE decoder.safetensors. Either may be null: a VAE that only
  // encodes or only decodes.
  // `f32_stats`: whiten the encoder's latents with Wan2.2's statistics
  // in f32 (MAGI-2's release runs vae2_2.py in float32) rather than
  // Vidu-S3's bf16.
  static std::unique_ptr<MetalViduS3Vae> load(
      std::shared_ptr<WeightSet> enc, std::shared_ptr<WeightSet> dec,
      metal_compute::MetalCompute* mc, std::string* err,
      bool f32_stats = false);

  static constexpr int kLatent = 48;
  static constexpr int kStride = 16;   // pixels a latent cell

  bool can_encode() const noexcept;
  bool can_decode() const noexcept;

  // An encode session over H x W pictures (multiples of 16). `frames`:
  // planar f32 [3, n, H, W] in [-1, 1], n = 1 for the session's first
  // chunk and 4 after; `out`: the chunk's latent, f32 [48, H/16, W/16].
  bool encode_begin(int H, int W, std::string* err);
  bool encode_chunk(const float* frames, int n, float* out,
                    std::string* err);
  void encode_end();
  // One picture (a session of one chunk) -- the release's
  // encode_single_image, which is the first chunk.
  bool encode_image(const float* rgb, int H, int W, float* out,
                    std::string* err);

  // A decode session over h x w latents. `z`: one latent frame, f32 [48,
  // h, w], whitened; `out`: planar f32 [3, n, 16 h, 16 w] in [-1, 1] --
  // n (*frames) 1 for the session's first latent, 4 after.
  bool decode_begin(int h, int w, std::string* err);
  bool decode_frame(const float* z, float* out, int* frames,
                    std::string* err);
  void decode_end();

  // Bytes the weights hold (half convolutions, f32 biases and norms).
  std::uint64_t held_bytes() const noexcept;
  // The same off the files' headers, before a load (the plan's figure):
  // what load() holds for `enc_file` and `dec_file` (either empty: that
  // half not counted). 0 with *err where a header is not the VAE's.
  static std::uint64_t weight_bytes(const std::string& enc_file,
                                    const std::string& dec_file,
                                    std::string* err = nullptr);
  // Bytes the sessions' working buffers and carried frames hold now.
  std::uint64_t scratch_bytes() const noexcept;
  // What a session at this size holds at most: an encode of 4-frame
  // chunks of H x W, a decode of h x w latents.
  static std::uint64_t encode_scratch_bytes(int H, int W);
  static std::uint64_t decode_scratch_bytes(int h, int w);
  // Gives the working buffers back (the carried frames of an open
  // session are kept).
  void release_scratch();
  // THE FLOP METER: what the encode and decode passes counted and flushed
  // to it since load -- every convolution at 2 outputs cout taps cin
  // (its carried frames' taps in), the mid attention's two products;
  // credited to perf_flops as each pass's buffer retires.
  std::uint64_t flops_counted() const noexcept;
  // Convolutions encoded on the matrix cores since load (0 where the GPU
  // has none, or under VPIPE_VIDU_VAE_NO_NAX).
  long long matrix_core_convs() const noexcept;

  struct Impl;

 private:
  MetalViduS3Vae() = default;
  std::shared_ptr<WeightSet> _enc_ws, _dec_ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<Impl> _p;
};

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_VAE_H
