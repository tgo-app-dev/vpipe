#pragma once

// Pillow's 8-bit BICUBIC / LANCZOS resize (libImaging/Resample.c), byte
// for byte:
// each output's taps from the filter (a = -0.5, support 2, widened by
// the scale when shrinking), normalized in double, rounded to integers
// of PRECISION_BITS = 22, summed as integers from a half unit and
// shifted back, clipped -- a horizontal pass written to 8 bits, then a
// vertical one, a pass whose size does not change skipped. Integers make
// it exact and the rows independent, so they split over threads.
//
// What `Image.resize(size, Image.Resampling.BICUBIC)` returns for an
// "RGB" / "RGBA" / "L" picture, held planar here: [channels, sh, sw] ->
// [channels, dh, dw]. Pillow resizes RGBA channel by channel too (it
// premultiplies only for "RGBa").

#include <cstdint>

namespace vpipe::genai {

enum class PilFilter { kBicubic, kLanczos, kBilinear };

// `threads` <= 0: up to 8, by the hardware.
void pil_resize_bicubic_u8(const std::uint8_t* src, int channels, int sh,
                           int sw, std::uint8_t* dst, int dh, int dw,
                           int threads = 0);

// The same for any of the filters: LANCZOS is Pillow's sinc-windowed
// sinc of support 3 (Resample.c's lanczos_filter), BILINEAR its triangle
// of support 1 (bilinear_filter; what torchvision's T.Resize does to a PIL
// picture by default), on the same integers.
void pil_resize_u8(const std::uint8_t* src, int channels, int sh, int sw,
                   std::uint8_t* dst, int dh, int dw, PilFilter filter,
                   int threads = 0);

// `Image.resize(size, Image.Resampling.NEAREST)`: Pillow's affine scale
// (Geometry.c ImagingScaleAffine), each output pixel's centre mapped
// back by an accumulated double and truncated.
void pil_resize_nearest_u8(const std::uint8_t* src, int channels, int sh,
                           int sw, std::uint8_t* dst, int dh, int dw);

}  // namespace vpipe::genai
