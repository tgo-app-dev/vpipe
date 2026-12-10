// Vidu-S3 Avatar Pro's audio conditioning, as the release builds it
// (engine/apps/media.py _build_avatar_audio, engine/audio_vae/dac.py,
// engine/wav2vec/encoder.py, READ): the clip fitted to whole 0.5 s, a
// silent 1/6 s head before it, the release's DAC encoder (audio_vae/) over
// the head and over 25-token windows of the body with 5 tokens of context
// each side, cropped -- 64 normalized latents a 1/50 s -- and
// facebook/wav2vec2-base-960h's last hidden state over [head | body]
// resampled to 16 kHz by the release's windowed sinc, 768 at 50 Hz. Both
// [*, 8 + 50 * duration].
//
// On the HOST, in f32 (Accelerate): the reference runs these in bf16 or
// fp32, and both models are small beside the backbone (DAC ~150 GFLOP a
// second of audio, wav2vec2 ~15). Weights and working buffers are Metal
// shared buffers (UMA), not heap blocks: macOS keeps a freed large heap
// block in the footprint.

#ifndef VPIPE_GENAI_VIDU_S3_AUDIO_H
#define VPIPE_GENAI_VIDU_S3_AUDIO_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace metal_compute {
class MetalCompute;
}
namespace genai {

class WeightSet;

class ViduS3AudioEncoder {
 public:
  static constexpr int kSampleRate = 48000;
  static constexpr int kDacDim = 64;
  static constexpr int kSpeechDim = 768;

  // `dac`: the release's audio_vae/ (config.json read from `dac_dir`);
  // `w2v`: facebook/wav2vec2-base-960h. Either may be null (then that
  // half is not available).
  static std::unique_ptr<ViduS3AudioEncoder>
  load(std::shared_ptr<WeightSet> dac, const std::string& dac_dir,
       std::shared_ptr<WeightSet> w2v, metal_compute::MetalCompute* mc,
       std::string* err);

  ~ViduS3AudioEncoder();

  // The conditioning's length for a clip of `duration` seconds (a whole
  // number of half seconds).
  static int tokens(double duration);

  // `pcm` planar [2, n] at 48 kHz (a mono clip: the same channel twice),
  // `duration` a whole number of half seconds; the clip is cut or padded
  // with silence to it. Out: dac [64, tokens], speech [768, tokens].
  bool encode(const float* pcm, int n, double duration,
              std::vector<float>* dac, std::vector<float>* speech,
              std::string* err);

  // The pieces (tests): the DAC encoder over `n` samples of planar [2, n]
  // (normalized latents [64, n / 960]), wav2vec2 over planar [2, n] at
  // 48 kHz ([768, round(n / 960)]).
  bool dac_encode(const float* pcm, int n, std::vector<float>* out,
                  std::string* err);
  bool speech(const float* pcm, int n, std::vector<float>* out,
              std::string* err);

  // What the weights hold (f32), and the most an encode of `duration`
  // seconds holds besides.
  std::uint64_t held_bytes() const noexcept;
  static std::uint64_t working_bytes(double duration);

  struct Impl;

 private:
  ViduS3AudioEncoder() = default;
  std::shared_ptr<WeightSet> _dac_ws, _w2v_ws;
  std::unique_ptr<Impl> _p;
};

}  // namespace genai
}  // namespace vpipe

#endif
