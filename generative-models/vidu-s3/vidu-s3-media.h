#ifndef VPIPE_GENERATIVE_MODELS_VIDU_S3_VIDU_S3_MEDIA_H
#define VPIPE_GENERATIVE_MODELS_VIDU_S3_VIDU_S3_MEDIA_H

// INTERNAL to generative-models/: not installed, not exported.
//
// Vidu-S3's media rules, as the release's apps apply them (engine/apps/
// media.py, validate_transformers.py, engine/timeline.py,
// engine/runtime/contracts.py; read as data). Host code, no GPU: the
// sizes a request runs at, the pictures resized as Pillow resizes them
// (8 bits a channel, integer taps), the editing source's frames as torch's
// antialiased bilinear makes them, the 24 fps mapping of ffmpeg's
// fps=24:round=up, the soundtrack resampled to 48 kHz as torch's linear
// interpolation does, the prompt and reference timelines, and the output's
// frame count and soundtrack.

#include "common/flex-data.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {
namespace genai {
namespace vidu_s3 {

// ---- the release's layout --------------------------------------------------

// Whether `dir` is GensPI/Vidu-S3's repository root (its model_index.json
// names ViduS3Pipeline) or one task's folder (ViduS3AvatarTask /
// ViduS3EditingTask); `task` / `variant` filled for a task folder
// ("avatar" | "editing", "pro" | "mini"), left empty for the root.
bool is_vidu_s3(const std::string& dir, std::string* task = nullptr,
                std::string* variant = nullptr);

// ---- sizes ----------------------------------------------------------------

// The release's resolution presets (apps/media.py RESOLUTION_PRESETS):
// "384" / "512" / "768" a side, "360p" 480, "480p" 640, "540p" 720,
// "720p" 960, "1080p" 1440. 0 for a name it does not know.
int resolution_side(const std::string& preset);
// The names, comma-separated (a stage's choices).
const char* resolution_presets();

// Python's round(): to nearest, ties to even.
long long py_round(double x);

// Avatar's backbone grid for a picture of w x h (media.py
// resolve_resolution): the side's area at the picture's aspect, each
// side rounded to 16, at least 16. Pixels.
void avatar_resolution(int side, int w, int h, int* out_h, int* out_w);
// A reference picture's (contracts.py model_resolution): the same area,
// each side rounded to 16, at least 16 -- the rounding of sqrt(side^2 / (w
// h)) taken once for both sides.
void model_resolution(int w, int h, int side, int* out_h, int* out_w);
// Editing's grid for a source of w x h (media.py editing_resolution): the
// side's area at the source's aspect, each side cut DOWN to 16.
void editing_resolution(int side, int w, int h, int* out_h, int* out_w);

// frames_for_duration (media.py): 24 d + 1 for a duration that is a whole,
// positive number of half seconds; 0 otherwise.
int frames_for_duration(double duration);
// Avatar's chunks for a duration: 1 + 2 d (the picture's, then a half
// second each).
int avatar_chunks(double duration);
// Editing's frames for a source of n: at least 9, then up to 1 + 4 k
// (the causal VAE's head frame and groups of four), padded with the last.
int editing_inference_frames(int n);

// The schedule's times (configs/engine/{avatar,editing}_infer.yaml
// timesteps): times[0] the clean time.
std::vector<float> schedule_times(bool avatar);

// ---- pictures -------------------------------------------------------------

enum class PilFilter { kBilinear, kBicubic };

// Pillow's 8-bit resize (libImaging/Resample.c) of planar u8 [C, sh, sw]
// into [C, dh, dw]: a horizontal pass then a vertical one, each output's
// taps the filter's (support 1 / 2, widened by the scale when shrinking),
// normalized in double and rounded to 22-bit integers, summed from half a
// unit, shifted and clipped; a pass the size leaves alone skipped.
void pil_resize_u8(const std::uint8_t* src, int C, int sh, int sw,
                   std::uint8_t* dst, int dh, int dw, PilFilter f);

// u8 to the models' [-1, 1]: v / 127.5 - 1 in f32 (numpy's).
void u8_to_unit(const std::uint8_t* src, std::size_t n, float* dst);

// ImageOps.exif_transpose: the EXIF orientation (1-8) applied to planar u8
// [C, h, w] in place; h, w updated.
void exif_transpose(std::vector<std::uint8_t>* px, int C, int* h, int* w,
                    int orientation);

// An RGBA picture pasted on white with its alpha (Image.paste with the
// alpha as mask): planar [4, h, w] -> [3, h, w], Pillow's rounding.
void composite_on_white(const std::uint8_t* rgba, int h, int w,
                        std::uint8_t* rgb);

// torch.nn.functional.interpolate(mode="bilinear", align_corners=False,
// antialias=True) of a u8 frame [C, sh, sw] widened to f32, into f32 [C,
// dh, dw] then / 127.5 - 1 (validate_transformers.py load_editing_video):
// each output's taps a triangle widened by the scale when shrinking,
// normalized, in f32; width first, then height.
void torch_bilinear_aa(const std::uint8_t* src, int C, int sh, int sw,
                       float* dst, int dh, int dw);

// ---- 24 fps ---------------------------------------------------------------

// ffmpeg's fps=24:round=up over a constant-rate source of `fps` frames a
// second (validate_transformers.py load_editing_video): source frame i
// starts at output slot ceil(24 i / fps), the clip ends at slot ceil(24 n
// / fps), and each slot takes the last frame starting at or before it.
// The source frame of each output frame, at most `limit` (0: no limit).
std::vector<int> fps24_frames(int n, double fps, int limit = 0);

// ---- sound ----------------------------------------------------------------

// The release's load_audio: planar [C, n] at `rate` to stereo (mono
// doubled, past two the first two) at 48 kHz by torch's linear
// interpolation (align_corners False, length round(n 48000 / rate)).
// Planar [2, *out_n].
std::vector<float> resample_to_48k(const float* pcm, int C, std::int64_t n,
                                   int rate, std::int64_t* out_n);

// The soundtrack muxed with an Avatar clip (validate_transformers.py
// save_result): the input cut to the duration, one frame (2000 samples)
// of silence ahead, cut to the clip's frames. Planar [2, frames * 2000].
std::vector<float> avatar_output_audio(const float* pcm48, std::int64_t n,
                                       int frames);

// A decoded frame [3, H, W] in [-1, 1] to u8 (media.py frames_from_video):
// clamped, (v + 1) 127.5, rounded half to even.
void unit_to_u8(const float* src, std::size_t n, std::uint8_t* dst);

// ---- the watermark --------------------------------------------------------

// Where the mark sits and how it looks. The defaults are the release's
// (media.py save_video, runtime/encoder.py watermark_filter): ffmpeg's
// drawtext of 'AI-generated', white at 15%, font size max(18, width / 32)
// px, its box's bottom right 10 px in from the frame's, under it a black
// shadow at 10% one pixel down and right.
struct WatermarkOptions {
  enum class Corner { kBottomRight, kBottomLeft, kTopRight, kTopLeft };
  std::string text = "AI-generated";   // one line, UTF-8
  int size = 0;            // font size in px; 0: max(18, width / 32)
  double opacity = 0.15;   // the text's, (0, 1]; the shadow at 2/3 of it
  Corner corner = Corner::kBottomRight;
  int margin = 10;         // px from the frame's edges to the text's box
};

// "bottom_right" | "bottom_left" | "top_right" | "top_left"; false for
// anything else.
bool parse_watermark_corner(const std::string& s,
                            WatermarkOptions::Corner* out);
const char* watermark_corners();     // the four, comma-separated

// Whether `o` can be drawn at all: text one line of valid UTF-8, not
// blank; size and margin not negative; opacity in (0, 1]. False with
// *err naming the field.
bool watermark_options_valid(const WatermarkOptions& o, std::string* err);

// The mark drawn with CoreText (Helvetica: the release's font is whatever
// fontconfig gives ffmpeg) into planar u8 [3, h, w] in place; the text's
// coverage is rendered once a frame size. A shadow past the frame's edge
// (margin 0 or 1) is cut there, as drawtext cuts it.
class Watermark {
 public:
  Watermark() = default;
  explicit Watermark(WatermarkOptions o) : _o(std::move(o)) {}

  // Replaces the options; the next apply renders the text again.
  void set_options(WatermarkOptions o);
  const WatermarkOptions& options() const noexcept { return _o; }

  // False where the text could not be drawn on an h x w frame (no font,
  // the text's box past the frame), with error() saying which.
  bool apply(std::uint8_t* rgb, int h, int w);
  // Whether apply would draw it on an h x w frame (renders the masks).
  bool fits(int h, int w);
  const std::string& error() const noexcept { return _err; }

 private:
  bool make_(int h, int w);
  WatermarkOptions _o;
  int _h = 0, _w = 0;            // the frame size the masks are for
  bool _ok = false;
  std::string _err;
  int _x0 = 0, _y0 = 0;          // the masks' top left in the frame
  int _mw = 0, _mh = 0;
  int _ta = 38, _sa = 25;        // text / shadow alpha, as drawtext's
  std::vector<std::uint8_t> _text, _shadow;   // coverage [mh, mw]
};

// ---- timelines ------------------------------------------------------------

struct PromptSegment {
  double start = 0.0, end = 0.0;
  std::string prompt;
};

// parse_prompt_timeline (engine/timeline.py): `prompt` a plain text, or
// JSON (text starting with '[' or '{') of [{"start", "end", "prompt"}],
// [{"time_range": [a, b], ...}] (its other fields JSON-encoded as the
// prompt unless "prompt" is the only one), [[a, b, text]] or one such
// object (an object of neither shape is the prompt, JSON-encoded). The
// segments in order, not overlapping; with `duration` > 0 the last one
// reaches it and none passes it. False with *err as the release refuses.
bool parse_prompt_timeline(const std::string& prompt, double duration,
                           std::vector<PromptSegment>* out,
                           std::string* err);
bool parse_prompt_timeline(const FlexData& prompt, double duration,
                           std::vector<PromptSegment>* out,
                           std::string* err);

// json.dumps(v, ensure_ascii=False): Python's separators (", ", ": "),
// floats as repr writes them, keys in order.
std::string python_json(const FlexData& v);

struct ReferenceChange {
  double start = 0.0;
  std::vector<std::string> images;   // absolute paths
};
// load_avatar_reference_timeline (engine/timeline.py): a JSON array of
// {"start", "images": up to 3 paths}, starts nonnegative and increasing,
// those at or past `duration` dropped, paths relative to `base_dir`.
bool parse_reference_timeline(const FlexData& v, const std::string& base_dir,
                              double duration,
                              std::vector<ReferenceChange>* out,
                              std::string* err);

}  // namespace vidu_s3
}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_VIDU_S3_VIDU_S3_MEDIA_H
