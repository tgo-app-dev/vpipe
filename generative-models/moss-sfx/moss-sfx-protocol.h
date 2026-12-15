#ifndef VPIPE_GENERATIVE_MODELS_MOSS_SFX_MOSS_SFX_PROTOCOL_H
#define VPIPE_GENERATIVE_MODELS_MOSS_SFX_MOSS_SFX_PROTOCOL_H

// MOSS-SoundEffect-v2.0's sampling protocol, with no weights behind it.
//
// The release is a flow-matching Wan audio DiT (continuous 128-d latents)
// plus a DAC VAE and a Qwen3 text encoder. It always denoises a latent
// of `max_inference_seconds` (30) and crops the waveform to the requested
// length afterwards. The prompt the text encoder sees is the caption
// with " duration: {seconds:.1f}s" appended, then padded to 512 tokens
// of context for the DiT's cross-attention.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vpipe::genai::moss_sfx {

inline constexpr int kSampleRate = 48000;
inline constexpr int kMaxSeconds = 30;
inline constexpr double kDefaultSeconds = 10.0;
inline constexpr int kTextLen = 512;
inline constexpr int kTextDim = 2048;
inline constexpr int kLatentDim = 128;
inline constexpr int kDefaultSteps = 100;
inline constexpr float kDefaultCfg = 4.0f;
inline constexpr float kDefaultShift = 5.0f;
inline constexpr float kSigmaMax = 1.0f;
inline constexpr float kSigmaMin = 0.0f;
inline constexpr int kTrainTimesteps = 1000;
// The published DAC's hop: encoder strides 2, 3, 4, 5, 8. The VAE
// loader checks the checkpoint against this; 30 s is 1500 frames.
inline constexpr int kDefaultHop = 960;

// One decimal place, half to even, as Python's round(x, 1) and an
// f-string "{x:.1f}" agree for the values this protocol formats.
double round_tenth(double seconds);

// The caption the text encoder is given. Whitespace is collapsed the
// way a plain strip-and-join does; ftfy / HTML unescape are not applied.
std::string format_prompt(std::string_view caption, double seconds,
                          bool append_duration = true);

// Samples of the cropped waveform: round(seconds, 1) * sample_rate,
// never past the denoised clip.
int pcm_samples(double seconds, int sample_rate = kSampleRate);

// Latent frames of the FULL clip the DiT denoises. `hop` is the VAE's.
int latent_frames(int hop, int sample_rate = kSampleRate,
                  int max_seconds = kMaxSeconds);

// Requested length, clamped to (0, max_seconds]. 0 selects the default.
double clamp_seconds(double requested);

// FlowMatchScheduler.set_timesteps: extra_one_step linspace in float32
// (torch.linspace's default dtype), then the shift formula, then
// timesteps = sigmas * num_train_timesteps. `sigmas` has `steps` entries;
// the last Euler jump uses sigma 0, which is NOT stored.
struct Schedule {
  std::vector<float> sigmas;
  std::vector<float> timesteps;
};

Schedule make_schedule(int steps, float shift = kDefaultShift,
                       float sigma_min = kSigmaMin,
                       float sigma_max = kSigmaMax);

// One Euler step. `sigma_next` is 0 on the last step.
void euler_step(std::vector<float>* x, const std::vector<float>& pred,
                float sigma, float sigma_next);

// noise_pred = neg + cfg * (pos - neg), in float32.
void apply_cfg(const std::vector<float>& pos, const std::vector<float>& neg,
               float cfg, std::vector<float>* out);

}  // namespace vpipe::genai::moss_sfx

#endif
