#ifndef VPIPE_STAGES_CAMERA_RECORD_H
#define VPIPE_STAGES_CAMERA_RECORD_H

// A CAMERA RECORD, vpipe.cameras/1: what generate-gaussians takes and
// gives, and what depth-estimate writes -- shared by the stages that
// estimate or use cameras, so neither depends on the other's family.
//
// {format: "vpipe.cameras/1", views: [{width, height, intrinsics: [9],
// extrinsics: [16]}]}, each matrix row-major and optional.

#include "common/flex-data.h"

#include <string>
#include <string_view>
#include <vector>

namespace vpipe::camera_record {

inline constexpr std::string_view kFormat = "vpipe.cameras/1";

// A view's camera, OpenCV's conventions (as Depth Anything 3 and COLMAP
// take them): intrinsics K row-major [3, 3] in the picture's pixels,
// extrinsics world-to-camera row-major [4, 4] (x right, y down, z
// forward). Either may be absent.
struct Camera {
  int width = 0, height = 0;
  bool has_intrinsics = false, has_extrinsics = false;
  float K[9] = {0};
  float w2c[16] = {0};
};

FlexData cameras_to_flex(const std::vector<Camera>& cams);
bool cameras_from_flex(const FlexData& fd, std::vector<Camera>* out,
                       std::string* err);

}  // namespace vpipe::camera_record

#endif
