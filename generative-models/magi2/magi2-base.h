#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_BASE_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_BASE_H
// MAGI-2's request geometry and sampling, as the release's
// inference/pipeline/pipeline.py does them (read, not run):
//
//   * a size from SIZES[resolution][aspect] (540p / 720p, six aspects),
//     25 or 12.5 fps;
//   * T video latents so that 1 + 4 (T - 1) decoded frames plus the tail
//     (one copy of the last frame at 25 fps, none at 12.5) cover the
//     seconds asked; A audio latents (44100 / 1024 a second) covering
//     that clip;
//   * Euler on torch.linspace(1, 0, steps + 1) in float32, shifted
//     s t / (1 + (s - 1) t) -- 7 for the video, 3 for the audio --
//     every step x <- x - v (t_i - t_i+1), no guidance; the video's t
//     per latent frame (image-to-video holds frame 0 clean at t 0), the
//     audio's one a step;
//   * noise: torch CPU randn, one generator a stream, seeded by the
//     first 8 bytes (little-endian, top bit cleared) of
//     sha256("<seed>:base_video") / "<seed>:base_audio"; video
//     [48, T, h, w], audio [A, 64].
#include "generative-models/magi2/metal-magi2-dit.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace magi2 {
namespace base {

inline constexpr int kSteps = 16;
inline constexpr double kVideoShift = 7.0;
inline constexpr double kAudioShift = 3.0;
inline constexpr int kStride = 4;       // pixel frames a latent frame
inline constexpr int kSpatial = 16;     // pixels a latent cell

// SIZES[resolution][aspect] -> width, height; false for an unknown pair.
bool size_of(const std::string& resolution, const std::string& aspect,
             int* width, int* height);
// Copies of the last decoded frame that end a clip (1 at 25 fps, else 0).
int tail_frames(double fps);
// (video, audio) latent frames of a `seconds` request; false when the
// duration is not positive and finite.
bool latent_lengths(double seconds, double fps, int* video, int* audio);
// The shifted grid: steps + 1 float32 times from 1 to 0.
std::vector<float> grid(int steps, double shift);
// The stream's generator seed: sha256("<seed>:<stream>")'s first 8 bytes
// little-endian, the top bit cleared.
std::uint64_t stream_seed(std::uint64_t seed, const std::string& stream);
// `n` float32 normals of the stream (torch.randn on the host).
std::vector<float> noise(std::uint64_t seed, const std::string& stream,
                         std::size_t n);

// One generation: the release's denoise from its noise.
struct Run {
  int T = 0, h = 0, w = 0, audio_len = 0;
  int steps = kSteps;
  double video_shift = kVideoShift, audio_shift = kAudioShift;
  double fps = 25.0;
  std::uint64_t seed = 0;
  const float* text = nullptr;   // [text_len, text_c]
  int text_len = 0;
  // Image-to-video: the first frame's latent [video_c, 1, h, w], held.
  const float* first_frame = nullptr;
  // REFERENCES (R2V), clean at every step (time 0): pictures and clips
  // [video_c, t, h, w] at their own sizes, soundtracks [n, audio_c]
  // (parent: the clip it is the own track of, or -1). Borrowed.
  std::vector<MetalMagi2Dit::Sample::RefLatent> ref_images, ref_videos;
  std::vector<MetalMagi2Dit::Sample::RefAudio> ref_audios;
  // Called before step i's forward (tests force routes there).
  std::function<void(int step)> before_step;
  // (steps done, steps); false stops (out empty, no error).
  std::function<bool(int, int)> progress;
  // A LIVE PREVIEW, as the preview model's (magi2-preview.h): asked after
  // each step's velocity (one-based `step` of `steps`), and only on a yes
  // handed the step's CLEAN ESTIMATE x0 = x - t v -- [video_c, T, h, w]
  // f32, the result's latent space -- its first frame the held picture
  // under image-to-video; borrowed for the call. Either unset: nothing is
  // built.
  std::function<bool(int step, int total)> preview_wanted;
  std::function<void(int step, int total, const std::vector<float>& x0)>
      preview;
};
// The clip's latents: video [video_c, T, h, w], audio [audio_len,
// audio_c]. False with `err` on a failure; false with `err` empty when
// stopped.
bool run(MetalMagi2Dit& dit, const Run& r, std::vector<float>* video,
         std::vector<float>* audio, std::string* err);

}  // namespace base
}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_BASE_H
