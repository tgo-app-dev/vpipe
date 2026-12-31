#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_EAR_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_EAR_H
// MAGI-2's soundtrack decoder: earlab/EAR_VAE's 44.1 kHz decoder, as
// SandAI-org/MAGI-2's inference/model/ear_vae.py runs it (read, not run).
// The DiT's audio latents [A, 64] are normalized: the decoder takes them
// back (x std + mean, audio_latent_stats.safetensors of the MAGI-2
// checkpoint), runs a 2-layer rotary transformer over them (width 64, two
// heads of 32, rotary over the whole head, SwiGLU 4x; q, k and v rounded
// to f16 and the attention's output too, as its FlashAttention takes and
// gives them) and an Oobleck decoder (channels 128, c_mults 1 2 4 8 16,
// strides 2 4 4 4 8: 1024 samples a latent, stereo at 44.1 kHz).
//
// The transformer runs on the HOST in f32: two layers over a few hundred
// rows of 64 (a 10 s clip is ~430), a few MFLOP. The decoder is
// MetalOobleckDecoder's, whole (one tile), as the release decodes it.
#include "generative-models/yue2/metal-oobleck-decoder.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
class WeightSet;
class MetalLlamaWeights;
namespace magi2 {

class EarDecoder {
 public:
  static constexpr int kLatentDim = 64;
  static constexpr int kSampleRate = 44100;
  // The Oobleck decoder's shape (the release's model_config.json).
  static MetalOobleckDecoder::Config oobleck_config();
  // `ws` the checkpoint (pretrained_weight/ear_vae_44k.pyt, a torch zip);
  // `stats` audio_latent_stats.safetensors (mean / std [64]).
  static std::unique_ptr<EarDecoder> load(std::shared_ptr<WeightSet> ws,
                                          const std::string& stats,
                                          metal_compute::MetalCompute* mc,
                                          std::string* err = nullptr);
  // What a load HOLDS: the decoder's derived entries
  // (MetalOobleckDecoder::held_bytes) and the transformer's f32 host copy.
  static std::size_t held_bytes(const MetalLlamaWeights& src);
  // Normalized latents [A, 64] -> the transformer's output [A, 64]
  // (denormalized first).
  std::vector<float> transform(const float* lat, int A) const;
  // Normalized latents [A, 64] -> PLANAR [2, A * 1024] f32, unclamped.
  bool decode(const float* lat, int A, std::vector<float>* pcm,
              const MetalOobleckDecoder::ProgressFn& progress = {},
              std::string* err = nullptr);
  std::size_t resident_bytes() const;
  MetalOobleckDecoder& oobleck() { return *_d; }


 private:
  EarDecoder() = default;
  struct Layer {
    std::vector<float> pre_g, pre_b, qkv, out, ff_g, ff_b, up_w, up_b,
        down_w, down_b;
  };
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<MetalOobleckDecoder> _d;
  Layer _l[2];
  std::vector<float> _inv_freq, _mean, _std;
};

// THE ENCODER (a reference soundtrack, R2V): EAR_VAE.encode -- the
// Oobleck encoder's posterior mean -- normalized by the statistics, as the
// release's AudioVAE.encode does: a stereo 44.1 kHz waveform [2, S] PLANAR
// f32 -> [S / 1024, 64] latents, frame-major. Whole, as the release runs it.
//
// ON THE HOST, IN F32 (Accelerate's sgemm over an im2col band, a channel a
// task for the activations). The encoder is CHAOTIC in its precision: every
// block multiplies a rounding error ~10x (SnakeBeta's sin at a learned
// frequency, residual after residual), so with activations rounded to f16
// the latent lands 0.3-0.6 from fp32 (measured: dump_magi2_base_golden.py
// ear-encode). The release runs it in fp32; so does this.
class EarEncoder {
 public:
  static constexpr int kLatentDim = 64;
  // `ws` ear_vae_44k.pyt (its `encoder.` tensors), `stats` the MAGI-2
  // checkpoint's audio_latent_stats.safetensors.
  static std::unique_ptr<EarEncoder> load(std::shared_ptr<WeightSet> ws,
                                          const std::string& stats,
                                          metal_compute::MetalCompute* mc,
                                          std::string* err = nullptr);
  ~EarEncoder();
  // What a load holds: every conv's folded f32 weight and bias, every
  // SnakeBeta's two f32 vectors, the statistics.
  static std::size_t held_bytes(const MetalLlamaWeights& src);
  std::size_t resident_bytes() const;
  // Latent frames `samples` encode to (the strides' floors).
  static int encoded_frames(int samples);
  // What an encode of `samples` allocates: three activations at the widest
  // stage, the im2col band, the posterior and the latents.
  static std::size_t encode_bytes(int samples);
  bool encode(const float* pcm, int samples, std::vector<float>* lat,
              std::string* err = nullptr);

  struct Impl;

 private:
  EarEncoder() = default;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<Impl> _p;
};

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_EAR_H
