#ifndef VPIPE_STAGES_VISION_CANNY_GPU_H
#define VPIPE_STAGES_VISION_CANNY_GPU_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace vpipe {
namespace metal_compute { class MetalCompute; }

namespace edge {

using metal_compute::MetalCompute;

// CANNY ON THE GPU (image-processing/canny_u8.metal): OpenCV's cv2.Canny
// to the byte -- the same Sobel, magnitude, non-maximum suppression and
// hysteresis -- over a planar u8 picture [C, H, W]. Of a colour picture
// each pixel's gradient is its channel of largest magnitude (OpenCV's rule
// for a multi-channel picture, what cv2.Canny of an RGB picture gives:
// ControlNet's canny annotator); `gray` reads the luma instead, by
// OpenCV's own cvtColor(RGB2GRAY) integer formula.
struct CannyParams {
  double low = 100.0, high = 200.0;   // swapped when low > high
  int aperture = 3;                   // Sobel's, 3 or 5
  bool l2 = false;                    // sqrt(dx^2 + dy^2), else |dx|+|dy|
  bool gray = false;                  // the luma of the first 3 channels
  int out_channels = 3;               // 1 or 3 planes out
  bool invert = false;                // edges 0 on 255
};

class CannyGpu {
public:
  // Null (and `err`) when the kernels do not load.
  static std::unique_ptr<CannyGpu> create(MetalCompute* mc, std::string* err);

  // The edges of `src` (planar u8 [c, h, w], c 1 or >= 3, rows `w`
  // apart) into `out` (planar u8 [p.out_channels, h, w]).
  bool run(const std::uint8_t* src, int c, int w, int h,
           const CannyParams& p, std::uint8_t* out, std::string* err);

  // The device memory a picture of this size holds (each buffer page
  // rounded): input, the edge map, the union-find's parents (4 bytes a
  // pixel) and roots' marks, output.
  static std::uint64_t scratch_bytes(int c, int w, int h, int out_channels);
  // Gives the buffers back (the next picture makes them again).
  void release_scratch();
  // What its buffers hold now (the last picture's scratch_bytes, or 0).
  std::uint64_t held_bytes() const noexcept;

private:
  CannyGpu() = default;
  bool ensure_(metal_compute::SharedBuffer* b, std::uint64_t bytes,
               std::string* err);

  MetalCompute* _mc = nullptr;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib;
  metal_compute::ComputeFunction _fn_grad, _fn_merge, _fn_mark, _fn_out;
  metal_compute::SharedBuffer _in, _state, _labels, _strong, _out;
};

// OpenCV's thresholds as it compares them: swapped when low > high,
// squared for the L2 magnitude (each at most 32767 first), floored.
void canny_thresholds(const CannyParams& p, int* low, int* high);

}  // namespace edge
}  // namespace vpipe

#endif
