#ifndef GENERATIVE_MODELS_IDEOGRAM46_IDEOGRAM46_LAYOUT_H
#define GENERATIVE_MODELS_IDEOGRAM46_IDEOGRAM46_LAYOUT_H

// Ideogram 4.6 dev (ideogram-ai/Ideogram-4.6-dev): the sequence its DiT
// runs over, the rotary table, the token packings, the sizes it takes,
// the chat turn its Qwen3-VL encoder reads and the sampler's schedule.
// Everything here is the reference's (ideogram4's pipeline_ideogram4_6
// .py, modeling_ideogram4_6.py, scheduler.py; diffusers' port agrees)
// restated; tools/dump_ideogram46_golden.py holds the two together.

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace ideogram46 {

// A row's role (the reference's `indicator`).
inline constexpr int kTextIndicator = 3;
inline constexpr int kImageIndicator = 2;
inline constexpr int kReferenceIndicator = 5;

// Image rows sit at (t, h, w) + this on EVERY axis, clear of the text.
inline constexpr int kImagePositionOffset = 65536;

// Qwen3-VL-8B's decoder layers whose OUTPUTS (unnormed) condition the
// DiT, 13 of its 36 -- the reference's QWEN3_VL_ACTIVATION_LAYERS. A
// text row's feature vector is laid HIDDEN-MAJOR: feature h * 13 + tap.
inline constexpr int kNumTaps = 13;
inline constexpr int kTapLayers[kNumTaps] = {0,  3,  6,  9,  12, 15, 18,
                                             21, 24, 27, 30, 33, 35};

// The latent: 32 channels at 1/8 of the picture. An output token is a
// 2x2 patch of it (128 features), a reference token a 4x4 one (512).
inline constexpr int kAeChannels = 32;
inline constexpr int kAeScale = 8;
inline constexpr int kPatch = 2;
inline constexpr int kRefPatch = 4;
inline constexpr int kTokenPixels = kAeScale * kPatch;        // 16
inline constexpr int kRefTokenPixels = kAeScale * kRefPatch;  // 32
inline constexpr int kTokenDim = kAeChannels * kPatch * kPatch;
inline constexpr int kRefTokenDim = kAeChannels * kRefPatch * kRefPatch;

// The pipeline's limits (Ideogram4_6PipelineConfig).
inline constexpr int kMaxTextTokens = 2048;
inline constexpr int kMaxReferenceTokens = 20480;
inline constexpr std::int64_t kMaxReferencePixels = 4096LL * 4096LL;
inline constexpr int kMinImageSide = 256;
inline constexpr int kMaxImageSide = 8192;
inline constexpr std::int64_t kMaxImagePixels = 4096LL * 4096LL;
inline constexpr double kMaxAspectRatio = 6.0;

// The one published sampler preset, V4_6_TURBO_12: CFG-free, 12 steps,
// a logit-normal schedule at mean mu + alpha log(pixels / 512^2).
inline constexpr int kDefaultSteps = 12;
inline constexpr double kDefaultMu = 1.25;
inline constexpr double kDefaultStd = 2.25;
inline constexpr double kDefaultAlpha = 0.25;

// The chat turn a prompt is read in: a bare user turn, and the
// generation prompt only when the prompt has NO reference pictures.
// Tokenized without special tokens added (the markers are in the text).
std::string prompt_template(const std::string& prompt, bool with_references);

// A reference picture's token grid, in reference tokens (32 px each).
struct RefGrid {
  int gh = 0, gw = 0;
};

// One sample's packed sequence:
//
//   [ text | reference latents ... | image ]
//
// (the reference left-pads a batch to a common conditioning length; one
// sample has no pad). Rotary positions (t, h, w) per row: text row p at
// (p, p, p); each reference's (0, h, w) grid placed past the previous
// one's extent and the whole run translated to start at the text's
// length (_reference_position_ids); the image's (0, h, w) + 65536.
struct Layout {
  int text = 0;                  // text rows
  std::vector<RefGrid> refs;
  int ref_rows = 0;              // all references' tokens
  int gh = 0, gw = 0;            // the image's token grid
  int img_rows() const { return gh * gw; }
  int ref0() const { return text; }
  int img0() const { return text + ref_rows; }      // = cond_len
  int rows() const { return text + ref_rows + gh * gw; }
  // [rows][3], (t, h, w).
  std::vector<std::int32_t> pos;
  // [rows], the indicator.
  std::vector<std::int32_t> ind;
};

// False (with *err) on a degenerate geometry. Sizes are NOT checked here
// (check_image_size does that).
bool build_layout(int text, const std::vector<RefGrid>& refs, int gh, int gw,
                  Layout* out, std::string* err);

// The rotary tables for `lay`: cos and sin [rows, head_dim / 2], f32.
// The reference's emb is cat(f, f), so a half table is the whole of it,
// for rotate_half pairs (i, i + head_dim / 2). Frequencies 1, 4, .. take
// the row axis and 2, 5, .. the column axis below 3 x section[1] / [2];
// the rest the t axis. `round_bf16`: each value rounded to bf16 as the
// reference's cos.to(h.dtype) does (held as f32 -- exactly that value).
void mrope_tables(const Layout& lay, int head_dim, double theta,
                  const int section[3], bool round_bf16,
                  std::vector<float>* cos_out, std::vector<float>* sin_out);

// ---- sizes ---------------------------------------------------------------

// Whether a (width, height) is a size the model takes, for the output
// and for each reference (_check_image_size). False with *why.
bool check_image_size(int width, int height, std::string* why);

// A reference picture's size snapped to the reference token grid: both
// sides multiples of 32, scaled down to at most 4096^2 pixels
// (_snap_reference_size: int(side * scale) // 32 * 32, at least 32).
void snap_reference_size(int width, int height, int* out_w, int* out_h);

// ---- the schedule --------------------------------------------------------

// mu + alpha * log(pixels / 512^2) -- get_schedule_for_resolution.
double schedule_mean(int height, int width, double mu, double alpha);

// LogitNormalSchedule(mean, std) at u in [0, 1]: 1 - expit(mean + std *
// probit(u)), clamped to [1 / (1 + e^9), 1 / (1 + e^-7.5)], in float64,
// cast to float32. MODEL TIME: 0 is noise, 1 clean.
float logit_normal_time(double u, double mean, double std);

// The pipeline's loop over make_step_intervals(steps): step i (0-based,
// the order the loop runs them) goes from model time t to s, z += v
// (s - t).
struct Step {
  float t = 0.0f, s = 0.0f;
};
std::vector<Step> schedule(int steps, int height, int width,
                           double mu = kDefaultMu, double std = kDefaultStd,
                           double alpha = kDefaultAlpha);

// The probit (the standard normal's quantile), float64; +-inf at 1 / 0.
double probit(double u);

// ---- packings --------------------------------------------------------------

// Output tokens [gh * gw, 128] (features (py, px, c)) <-> a latent in
// FLUX.2's patchified layout [128, gh, gw] (channel c * 4 + py * 2 +
// px), which is what the VAE stages hand and take. Pure permutations.
void tokens_to_patchified(const float* tokens, int gh, int gw, float* out);
void patchified_to_tokens(const float* lat, int gh, int gw, float* tokens);

// A reference's latent in FLUX.2's patchified layout [128, h2, w2] (2x2
// patches of the whitened 32-channel latent; h2, w2 even) as reference
// tokens [(h2 / 2)(w2 / 2), 512] with features (py, px, c) over the 4x4
// patch -- the reference's view / permute(0, 2, 4, 3, 5, 1).
void patchified_to_ref_tokens(const float* lat, int h2, int w2,
                              float* tokens);

}  // namespace ideogram46
}  // namespace genai
}  // namespace vpipe

#endif
