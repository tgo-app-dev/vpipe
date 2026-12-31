#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_REFERENCES_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_REFERENCES_H
// MAGI-2's REFERENCE MEDIA (R2V), as the release prepares them
// (inference/pipeline/references.py and model/text_encoder.py, read, not
// run). A request's references are an ordered list of GROUPS, each one of
//
//   {"image_path": p}                         a still picture
//   {"video_path": v} / + "audio_path": a     a clip, optionally a track
//   {"audio_path": a}                         a standalone soundtrack
//
// The text encoder sees every group in this order; the DiT sees the
// soundtracks, pictures and clips per kind.
//
// Limits: 50 pictures, 10 clips, 10 standalone soundtracks; each clip and
// standalone soundtrack 2-30 s, at most 60 s of either in all (0.1 s of
// slack a file). A clip's audio_path that is the clip itself is dropped
// when the file has no audio stream.
//
// FOR THE DiT:
//   * a picture: its aspect's nearest bucket (14, 1024x1024 .. 512x2048),
//     contained, each side's black pad rounded to whole 16-px cells, the
//     picture Pillow-LANCZOS-resized onto the rest;
//   * a clip: its first 30 s at 12.5 fps from the file's start, scaled
//     (lanczos, the decoder's samples) to the 16-px grid size nearest its
//     displayed aspect within 896 x 512 pixels, its last frame repeated to
//     4k + 1 frames;
//   * a soundtrack: its first 30 s at 44.1 kHz stereo f32 (a clip's own
//     track aligned to its frames: aresample async), scaled down to at
//     most -31 dB RMS.
// FOR THE TEXT ENCODER (Qwen3.5's processor):
//   * a picture as loaded (EXIF orientation applied), resized by the
//     image rule (smart_resize, factor 32, 65,536 .. 16,777,216 pixels)
//     with Pillow's BICUBIC;
//   * a clip's first 30 s at min(2, 767 / seconds) fps, scaled (lanczos)
//     to the video rule's size (smart_resize over its frames, temporal 2,
//     4,096 .. 25,165,824 pixels in all), at most 768 frames, one frame
//     doubled.
//
// Known differences: the release decodes a still with Pillow (libjpeg),
// this with FFmpeg -- a level or two at a pixel; a rotated clip is not
// turned upright (ffmpeg's autorotate).

#include "common/flex-data.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
class FFmpegLibraries;
namespace genai {
namespace magi2 {
namespace refs {

inline constexpr int kMaxImages = 50, kMaxVideos = 10, kMaxAudios = 10;
inline constexpr double kClipMin = 2.0, kClipMax = 30.0;
inline constexpr double kTotalSeconds = 60.0, kSlack = 0.1;
inline constexpr double kMaxSeconds = 30.0;
inline constexpr double kVideoFps = 12.5;
inline constexpr int kVideoPixels = 896 * 512;
inline constexpr int kAudioRate = 44100;
inline constexpr double kQwenFps = 2.0;
inline constexpr int kQwenMaxFrames = 768;

struct Group {
  std::string image, video, audio;   // the paths a group names
};

// A JSON list of groups (or a string holding one), each validated, the
// limits checked (durations probed). False with `err` otherwise.
bool parse_groups(const FFmpegLibraries* libs, const FlexData& value,
                  std::vector<Group>* out, std::string* err);

// Per kind, in order: pictures, clips, soundtracks and each soundtrack's
// clip (its index among the clips) or -1.
struct Split {
  std::vector<std::string> images, videos, audios;
  std::vector<int> parents;
};
Split split_groups(const std::vector<Group>& groups);

// ---- geometry (bit for bit the release's) -----------------------------
void select_bucket(int w, int h, int* bw, int* bh);
// The grid size nearest the aspect within `max_pixels` and the source's
// area. False when the source cannot hold one cell.
bool area_resize(int w, int h, std::int64_t max_pixels, int multiple,
                 int* ow, int* oh);
// Qwen's smart_resize (Python's rounding): the image rule, and the video
// rule over `frames` frames.
void qwen_image_size(int h, int w, int factor, std::int64_t min_px,
                     std::int64_t max_px, int* oh, int* ow);
void qwen_video_size(int frames, int h, int w, int factor, int temporal,
                     std::int64_t min_px, std::int64_t max_px, int* oh,
                     int* ow);

// ---- media ------------------------------------------------------------
// A still as loaded (EXIF orientation applied): planar RGB [3, H, W].
bool load_image(const FFmpegLibraries* libs, const std::string& path,
                std::vector<std::uint8_t>* rgb, int* H, int* W,
                std::string* err);
// The DiT's picture: [3, H, W] on its bucket's canvas.
bool prepare_image(const FFmpegLibraries* libs, const std::string& path,
                   std::vector<std::uint8_t>* rgb, int* H, int* W,
                   std::string* err);
// The same from a picture already loaded (planar RGB [3, sh, sw]).
void prepare_image_pixels(const std::uint8_t* src, int sh, int sw,
                          std::vector<std::uint8_t>* rgb, int* H, int* W);
// The DiT's clip: `T` planar [3, H, W] frames, T = 4k + 1.
bool prepare_video(const FFmpegLibraries* libs, const std::string& path,
                   std::vector<std::uint8_t>* rgb, int* T, int* H, int* W,
                   std::string* err);
// A soundtrack: planar [2, S] f32 at 44.1 kHz.
bool load_audio(const FFmpegLibraries* libs, const std::string& path,
                bool own_track, std::vector<float>* pcm, int* samples,
                std::string* err, double seconds = kMaxSeconds);
// The text encoder's clip: frames at `*fps`, each [3, H, W] at the video
// rule's size (factor patch x merge, temporal patch, the processor's
// pixel bounds).
bool qwen_video_frames(const FFmpegLibraries* libs, const std::string& path,
                       int factor, int temporal, std::int64_t min_px,
                       std::int64_t max_px, std::vector<std::uint8_t>* rgb,
                       int* frames, int* H, int* W, double* fps,
                       std::string* err);
// The text encoder's picture: the image rule's size, Pillow BICUBIC.
bool qwen_image(const FFmpegLibraries* libs, const std::string& path,
                int factor, std::int64_t min_px, std::int64_t max_px,
                std::vector<std::uint8_t>* rgb, int* H, int* W,
                std::string* err);

}  // namespace refs
}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_REFERENCES_H
