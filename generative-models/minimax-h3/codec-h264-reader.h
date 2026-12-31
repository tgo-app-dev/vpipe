// CodecOPSD's H.264 reader, restated: per-macroblock signals out of the
// x264 re-encode codec pruning makes of a reference.
//
// The authors read their re-encode with a patched FFmpeg 5.1 decoder
// (the codecopsd-codec wheel; its patch ships beside it): the luma IDCT
// writes 128 + residual instead of adding the residual to the
// prediction, a block without coded coefficients writes 128, and a
// skipped macroblock is flagged in the exported motion vectors. Per
// macroblock that gives the largest squared motion vector in whole
// pixels (each component truncated toward zero), the sum of
// |pixel - 128| over the 16 x 16 luma -- the residual, clipped as the
// IDCT clips it -- and the skip flag.
//
// This parses the bitstream itself and computes the same three numbers
// without any prediction or reconstruction: only the residual and the
// motion vectors are needed. It reads what the two settings codec
// pruning encodes with produce, and nothing else: High 4:4:4 (or any
// lower profile), progressive frames, one reference, P and I slices --
// CAVLC either way, CABAC for I slices -- 16 x 16 inter partitions,
// I16x16 / I4x4 / I8x8 intra, flat scaling. Anything else is refused
// by name rather than guessed at.

#pragma once

#include "generative-models/minimax-h3/codec-pruning.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace vpipe {
namespace genai {
namespace codecopsd {

// `annexb`: an H.264 elementary stream (start codes), its frames in
// decoding order without B frames, so also in display order. `frames`,
// `height`, `width`: what the stream must hold (the padded size: whole
// macroblocks, no cropping). Fills `out` [frames, height / 16,
// width / 16].
bool read_h264(const std::uint8_t* annexb, std::size_t n, int frames,
               int height, int width, MacroblockSignals* out,
               std::string* err = nullptr);

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
