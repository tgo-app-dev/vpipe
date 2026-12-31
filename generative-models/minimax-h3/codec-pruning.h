// CodecOPSD's codec pruning: which reference tokens a MiniMax-H3
// Ref2VA student is given, from what an H.264 encoder spends on them.
//
// The method (HikariDawn/CodecOPSD-H3-Ref2VA; code Apache-2.0): every
// reference is re-encoded with x264 and read back per 16 x 16
// macroblock -- the largest squared motion vector in whole pixels, the
// sum of |luma residual| as the IDCT writes it (128 + residual,
// clipped; an uncoded block 0), and whether the block was skipped. A
// token (32 x 32 pixels, 2 x 2 macroblocks, in one token frame) is
// kept when its motion or its residual crosses a threshold; a video is
// then cut to a share of its tokens by priority. The text encoder
// reads the reference too, and drops the vision tokens the mask drops.
//
// This file is the POLICY, from those signals on: what a source of
// signals -- the exact reader of an x264 re-encode, or the GPU's
// estimate -- feeds. Every rule is the authors' codec.py restated with
// its arithmetic (float32 where it is float32, numpy's double where it
// is double), so the same signals give the same masks bit for bit.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace codecopsd {

// The two forms a reference is pruned in (codec_pruning.yaml `kinds`).
enum class Kind { kVideo, kImage };

struct Settings {
  // The re-encode.
  const char* preset = "ultrafast";
  int         crf = 33;
  int         gop = 250;
  // The decision: motion in pixels at 480 x 640, mean |residual|.
  double motion_px = 5.0;
  double residual = 1.0;
  // A picture's residual threshold is given at this short side and
  // falls with its square root above it; 0 = the same at every size.
  int residual_short_side = 0;
};
Settings settings_for(Kind k);

// The re-encode's frame rate and x264's fixed parameters (after
// keyint = min-keyint = gop), its thread count one per two macroblock
// rows -- x264's own choice on a machine with many cores, fixed because
// its decisions depend on it.
inline constexpr int kEncodeFps = 16;
inline constexpr const char* kX264Params =
    "scenecut=0:bframes=0:ref=1:aq-mode=0";
int x264_threads(int height);

// MiniMax-H3's token frames: 17-frame clips of one frame then 4 x 4.
// The first pixel frame of every token frame of a `num_frames` clip.
std::vector<int> frame_groups(int num_frames, int step = 4, int clip = 17);

// A reference padded to whole tokens: a side not a multiple of 32 is
// REFLECT-padded at the bottom / right (the edge not repeated), as
// codec.py's to_rgb24 does. `rgb` planar [frames, 3, h, w] u8 in;
// out interleaved [frames, H, W, 3] u8 (the re-encode's input), with
// the padded sides.
void pad_to_tokens(const std::uint8_t* planar, int frames, int h, int w,
                   std::vector<std::uint8_t>* interleaved, int* H, int* W);

// Per macroblock [frames, H / 16, W / 16]: what a reader returns.
struct MacroblockSignals {
  int frames = 0, mb_h = 0, mb_w = 0;
  std::vector<std::int32_t> motion;     // largest squared MV, pixels^2
  std::vector<std::int32_t> residual;   // sum of |luma residual|
  std::vector<std::uint8_t> skip;       // 1 = skipped macroblock
};

// Per token [T', H / 32, W / 32]: the largest motion in pixels and the
// largest per-frame mean |residual| over its frames (a skipped
// macroblock counts as neither).
struct TokenSignals {
  int t = 0, h = 0, w = 0;
  std::vector<float> motion;
  std::vector<float> residual;
};
bool token_signals(const MacroblockSignals& mb, TokenSignals* out,
                   std::string* err = nullptr);

// The threshold decision at both thresholds times `scale`; `h`, `w`
// the PADDED pixel size.
std::vector<std::uint8_t> threshold(const TokenSignals& s,
                                    const Settings& cfg, int h, int w,
                                    double scale = 1.0);

// Priority drop: keep max(1, round((1 - drop) n)) tokens, the highest
// r * (1 + m) first (r, m: percentile ranks of residual and motion
// among the video's tokens, ties at their mean rank; equal priorities:
// the earlier token kept).
std::vector<std::uint8_t> priority_drop(const TokenSignals& s, double drop);

// V1.5's video drop (its training's `video_drop` policy): the share by
// the OUTPUT's area, 0.66 at 480 x 832 up to 0.70 at 768 x 1344,
// saturating at both.
double v15_video_drop(int out_h, int out_w);

struct Masks {
  int t = 0, h = 0, w = 0;
  std::vector<std::uint8_t> keep;       // the DiT's tokens
  std::vector<std::uint8_t> vlm_keep;   // the text encoder's (a superset)
  std::size_t kept() const;
};

// The masks of one reference: the threshold decision; for a video with
// `drop` in (0, 1) the priority drop of that share unless the threshold
// decision already drops more (`select: max`, which V1.5 takes); at
// least one token kept. `vlm_picture_scale` a picture's text-encoder
// thresholds' scale (0.25), its mask that decision OR `keep`; a video's
// text-encoder mask is `keep`. `h`, `w` the padded pixel size.
bool masks_from_signals(const TokenSignals& s, Kind kind, int h, int w,
                        double drop, bool select_max,
                        double vlm_picture_scale, Masks* out,
                        std::string* err = nullptr);

// THE TEXT ENCODER'S VISION TOKENS. One merged vision token covers
// 32 x 32 pixels, as one H3 token does, so a reference's text-encoder
// mask carries over:
//   - a picture: the mask resampled onto the merged grid
//     [grid_h, grid_w], a cell kept when any token it overlaps is kept;
//   - a video, read at `sample_fps` from `fps` and merged in groups of
//     `temporal_patch` frames: a block stands for the pixel frames after
//     the previous block's last sampled frame up to its own last one
//     (block 0 from frame 0), keeping a cell any of their token frames
//     keeps, resampled as a picture.
// Appends the reference's keeps, in its blocks' order, to `out`.
void or_resize(const std::uint8_t* keep, int h, int w, int out_h,
               int out_w, std::uint8_t* out);
bool vision_keep_picture(const Masks& m, int grid_h, int grid_w,
                         std::vector<std::uint8_t>* out,
                         std::string* err = nullptr);
bool vision_keep_video(const Masks& m, int num_frames, double fps,
                       double sample_fps, int temporal_patch, int blocks,
                       int grid_h, int grid_w,
                       std::vector<std::uint8_t>* out,
                       std::string* err = nullptr);

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
