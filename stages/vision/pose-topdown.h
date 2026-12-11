#ifndef VPIPE_STAGES_VISION_POSE_TOPDOWN_H
#define VPIPE_STAGES_VISION_POSE_TOPDOWN_H

// The host half of a TOP-DOWN pose estimator, as mmpose runs it: a person's
// box becomes a centre and a scale, the picture is warped into the
// network's input around them, and the network's heatmaps are decoded
// back into the picture's pixels. Everything here restates mmpose (and the
// OpenCV calls it makes) to the bit where it can, so a family that shares
// the recipe -- Sapiens; DWPose and RTMW crop the same way with another
// warp matrix and another decoder -- shares this code.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vpipe::pose {

struct Box {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

// Where a box lands in the network's input.
struct Crop {
  float center[2] = {0, 0};
  float scale[2] = {0, 0};   // the box's extent once padded and fixed to
                             // the input's aspect, in picture pixels
  float warp[6] = {0, 0, 0, 0, 0, 0};   // picture -> input, row-major 2x3
  // The matrix in double where the reference keeps it so
  // (getAffineTransform's): what the warp inverts when set.
  double warp_d[6] = {0, 0, 0, 0, 0, 0};
  bool has_warp_d = false;
  int in_w = 0, in_h = 0;
};

// The picture -> input matrix inverted as cv2.warpAffine inverts it (in
// double), then as float, the form its sampler reads: input pixel (x, y)
// samples the picture at (m0 x + m1 y + m2, m3 x + m4 y + m5).
void inverse_warp(const Crop& crop, float out[6]);

// bbox_xyxy2cs(padding) and TopdownAffine's aspect fix, in float32 as
// mmpose's arrays are; then get_udp_warp_matrix (rotation 0): its scalar
// arithmetic in float64, stored as float32.
Crop udp_crop(const Box& box, int in_w, int in_h, float padding = 1.25f);

// The same centre and scale, then get_warp_matrix (rotation 0, no UDP):
// its three points in float32 as mmpose's arrays are, and
// cv2.getAffineTransform's 6x6 solve restated -- OpenCV's LU in double
// with the multiply-adds fused as the compiler that built its wheel fused
// them (unfused, 396 of 400 boxes landed an ulp off) -- stored as float.
// RTMW's (and DWPose's) crop.
Crop topdown_crop(const Box& box, int in_w, int in_h,
                  float padding = 1.25f);

// cv2.warpAffine(src, crop.warp, (in_w, in_h), INTER_LINEAR,
// BORDER_CONSTANT 0) of a planar u8 picture, one plane at a time (each
// plane's arithmetic is the one OpenCV runs on that channel of an
// interleaved picture): the matrix inverted in double, sampled in float
// with OpenCV's fused multiply-adds, rounded half to even. `src` planes
// `planes` apart, rows `row` apart; `dst` [channels, in_h, in_w].
// `threads` 0: every core.
void warp_linear_u8(const std::uint8_t* src, int w, int h, int channels,
                    std::size_t row, std::size_t planes, const Crop& crop,
                    std::uint8_t* dst, int threads = 0);

// A decoded keypoint, in picture pixels.
struct Keypoint {
  float x = 0, y = 0, score = 0;
};

// UDPHeatmap.decode (the DARK-UDP refinement, blur kernel 11) of one
// person's heatmaps [k, hh, hw], then into the picture through the crop
// (TopdownPoseEstimator.add_pred_to_datasample). `heat` is consumed (it
// holds the blurred, logged maps afterwards). `threads` 0: every core.
std::vector<Keypoint> decode_udp(float* heat, int k, int hh, int hw,
                                 const Crop& crop, int threads = 0);

// What decode_udp holds beside the heatmaps, in bytes.
std::size_t decode_udp_bytes(int k, int hh, int hw, int threads = 0);

}  // namespace vpipe::pose

#endif
