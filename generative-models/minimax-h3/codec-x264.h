// CodecOPSD's re-encode through the FFmpeg the host loaded: libx264 with
// the authors' exact settings, so codec-h264-reader.h reads the
// bitstream their pruning read.
//
// libx264 is GPL and is not part of vpipe: it is there only where the
// loaded FFmpeg was built with it (Homebrew's is; an LGPL build is
// not). `x264_available` asks. MEASURED: x264 core 164 (r3190, the
// authors' macOS wheel) and core 165 (r3222, Homebrew) give the same
// masks bit for bit on every golden; what moves them is the thread
// count, which is pinned to the authors' (one per two macroblock rows).

#pragma once

#include "generative-models/minimax-h3/codec-pruning.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
class FFmpegLibraries;
namespace genai {
namespace codecopsd {

bool x264_available(const FFmpegLibraries& libs);

// `rgb`: interleaved [frames, h, w, 3] u8 (pad_to_tokens's output, so
// whole tokens). The frames are converted to yuv444p as the ffmpeg
// command line converts them (swscale, bicubic) and encoded at the
// kind's preset / crf / gop with codec pruning's x264 parameters, at
// 16 fps. `annexb` receives the elementary stream.
bool encode_x264(const FFmpegLibraries& libs, const std::uint8_t* rgb,
                 int frames, int h, int w, Kind kind,
                 std::vector<std::uint8_t>* annexb,
                 std::string* err = nullptr);

// The conversion alone (testable against the command line's):
// [frames] planes Y, U, V of h * w each, in that order.
bool rgb_to_yuv444(const FFmpegLibraries& libs, const std::uint8_t* rgb,
                   int frames, int h, int w, std::vector<std::uint8_t>* yuv,
                   std::string* err = nullptr);

// Re-encode and read: the per-macroblock signals of `rgb` (padded
// interleaved frames) as the authors' pruning reads them.
bool exact_signals(const FFmpegLibraries& libs, const std::uint8_t* rgb,
                   int frames, int h, int w, Kind kind,
                   MacroblockSignals* out, std::string* err = nullptr);

// What exact_signals holds on the host while it runs, for `frames` of
// h x w (whole tokens): the clip converted to yuv444p, x264's frames --
// a set per frame thread, and the thread count is pinned at one per two
// macroblock rows, so a 2048-row picture runs 64 of them (~2.6 GB at
// 2048 wide) -- and the stream: a figure fitted to measured heap peaks
// (codecopsd.the_exact_route_is_the_authors), not derived from x264's
// sources.
std::size_t exact_scratch_bytes(int frames, int h, int w);

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
