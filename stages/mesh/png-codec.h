#ifndef VPIPE_STAGES_MESH_PNG_CODEC_H
#define VPIPE_STAGES_MESH_PNG_CODEC_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vpipe::mesh {

// An EXACT 8-bit PNG codec for textures, on zlib. ImageIO's path draws
// through a premultiplied bitmap and colour-manages, so neither an alpha
// channel nor a data texture (metallic / roughness, normals) survives a
// round trip bit for bit; a glTF texture has to.
//
// Pixels are PLANAR, as every picture in vpipe: C planes of H x W bytes,
// C = 1 (grey), 2 (grey + alpha), 3 (RGB) or 4 (RGBA, alpha straight).

// Encode with a filter chosen per row (the least sum of absolute
// filtered values, libpng's heuristic). `level` is zlib's 0..9.
bool png_encode(const std::uint8_t* planar, int C, int H, int W, int level,
                std::vector<std::uint8_t>* out, std::string* err);

// Decode a PNG whose depth is 8 or 16 (16 rounded to 8), any colour type
// (palette expanded; tRNS read), not interlaced. `C` comes back as the
// file's: 1, 2, 3 or 4 (a palette with transparency gives 4). False with
// `err` for what this codec does not read (Adam7 interlace, bit depths
// under 8 other than a palette's) -- the caller then falls back to
// ImageIO.
bool png_decode(const std::uint8_t* bytes, std::size_t n,
                std::vector<std::uint8_t>* planar, int* C, int* H, int* W,
                std::string* err);

}  // namespace vpipe::mesh

#endif  // VPIPE_STAGES_MESH_PNG_CODEC_H
