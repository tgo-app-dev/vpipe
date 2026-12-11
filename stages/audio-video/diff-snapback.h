#ifndef VPIPE_STAGES_DIFF_SNAPBACK_H
#define VPIPE_STAGES_DIFF_SNAPBACK_H

// DIFF SNAPBACK: an edit's untouched pixels taken back from the picture
// it edited. An image model regenerates every pixel of an edit, so even
// where the instruction asked for nothing the output drifts a few
// levels and loses a little detail; this restores those regions from
// the reference and keeps the model's pixels where it changed them.
//
// The rule is Ideogram 4.6's `diff_snapback` (ideogram4/snapback.py, its
// pipeline's default for an edit whose output is its first reference's
// size), restated in the reference's own arithmetic:
//
//   d      = the mean over channels of |out - ref|, then a Gaussian blur
//            (sigma `blur`, OpenCV's 4 sigma radius, reflected borders)
//   core   = d >= `threshold`, or the mask's pixels above 127
//   alpha  = 1 - dist / `feather` clamped to [0, 1], then smoothstep,
//            dist the distance to the core (OpenCV's 5x5 chamfer L2)
//   shade  = where `shade_match` and a ring around the core (the core
//            dilated by an ellipse of 2 feather + 1, less the core) has
//            more than 50 pixels: the output shifted in LAB by the
//            reference's mean less its own over that ring
//   result = ref (1 - alpha) + shaded alpha, truncated to 8 bits
//
// Every step is OpenCV's and numpy's arithmetic, op for op: the blur's
// taps and its fused multiply-adds, the chamfer distance in fixed point,
// cvtColor's LAB both ways (its interpolated 33^3 table forward; its
// vector and scalar arithmetic back, by the pixel's place in its row),
// numpy's pairwise float32 sums for the ring's means.
//
// Pictures are planar 8-bit RGB [3, h, w]; a mask is [h, w].

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vpipe::snapback {

struct Params {
  float threshold   = 15.0f;   // blurred mean difference that is a change
  float blur        = 8.0f;    // Gaussian sigma of the difference
  float feather     = 60.0f;   // the restored edge's width, in pixels
  bool  shade_match = true;    // the LAB shift over the ring
};

// The planes the composite is built from, for a test to compare.
struct Trace {
  std::vector<float>        d, blurred, dist, alpha;    // [h, w]
  std::vector<std::uint8_t> core, ring;                 // [h, w], 0 / 1
  std::vector<std::uint8_t> shaded;                     // [3, h, w]
  float       shift[3]    = {0.0f, 0.0f, 0.0f};
  std::size_t ring_pixels = 0;
  bool        shaded_applied = false;
};

// What a composite did, for a log line.
struct Summary {
  std::size_t core_pixels = 0;   // changed (or masked): the model's
  std::size_t ring_pixels = 0;
  float       shift[3]    = {0.0f, 0.0f, 0.0f};   // L, a, b
  bool        shaded      = false;
};

// `res` receives the composite, planar [3, h, w]; it may not alias the
// inputs. `mask` may be null. `threads` 0 = every core. `change_ref`,
// when given, is what the difference is measured against in place of
// `ref` (the reference's `change_reference`: a picture the output
// should be compared with, such as the reference through the codec),
// while the composite and the shade match still read `ref`.
Summary apply(const std::uint8_t* out, const std::uint8_t* ref,
              const std::uint8_t* mask, int w, int h, const Params& p,
              std::uint8_t* res, Trace* trace = nullptr, int threads = 0,
              const std::uint8_t* change_ref = nullptr);

// diff_snapback's fitting of its inputs to the output's size, as Pillow
// does it: a reference of another size resized with LANCZOS (planar RGB
// [3, rh, rw] -> [3, h, w]); a mask taken to "L" -- c 1 as it is, c 3
// or 4 the luma of its first three channels, an alpha not read -- and
// resized NEAREST ([c, mh, mw] -> [h, w]).
void fit_reference(const std::uint8_t* ref, int rh, int rw, int h, int w,
                   std::uint8_t* out);
void fit_mask(const std::uint8_t* mask, int c, int mh, int mw, int h,
              int w, std::uint8_t* out);

// The most host memory apply() holds at once for a w x h picture with
// `threads` (0 = every core), the result and a trace excluded. Not in
// it: OpenCV's LAB tables, built once for the process (~0.3 MB).
std::size_t work_bytes(int w, int h, const Params& p = Params{},
                       int threads = 0);

// ---- pieces, for tests ---------------------------------------------------

// OpenCV's automatic size for a float picture: round(8 sigma + 1) | 1.
int gaussian_ksize(double sigma);
// getGaussianKernel(n, sigma, CV_32F).
std::vector<float> gaussian_kernel(int n, double sigma);
// GaussianBlur of a float32 plane [h, w] by the separable kernel `k`
// (gaussian_kernel's), BORDER_REFLECT_101, OpenCV's row-then-column
// arithmetic; `tmp` [h, w] holds the row pass; `dst` may be `src`.
// `threads` 0: every core.
void gaussian_blur(const float* src, float* tmp, float* dst, int w, int h,
                   const std::vector<float>& k, int threads = 0);

// One pixel through cvtColor(RGB2LAB) on k / 255.0f, and one back
// through cvtColor(LAB2RGB) -- whose arithmetic depends on where the
// pixel lies in its row: the last width % 8 take a scalar loop.
void rgb_to_lab(const std::uint8_t rgb[3], float lab[3]);
void unit_rgb_to_lab(const float rgb[3], float lab[3]);   // [0, 1] floats
void lab_to_rgb(const float lab[3], float rgb[3], bool row_tail = false);

}  // namespace vpipe::snapback

#endif
