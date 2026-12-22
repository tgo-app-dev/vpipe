#pragma once

// Pixal3D's posed views (TencentARC/Pixal3D's inference_mv.load_views):
// a directory holding transforms.json -- camera_angle_x (top-level or per
// frame), mesh_scale (default 1) and frames [{file_path,
// transform_matrix}], each matrix camera-to-world in Blender's axes -- and
// the pictures it names. The first frame is the front view. Each picture
// must carry alpha (the reference mattes one without by a background-
// removal model this port does not run).

#include "generative-models/pixal3d/metal-pixal3d-condition.h"

#include <string>
#include <vector>

namespace vpipe {

// `path` the directory or the transforms.json; `num` the first frames to
// take (0: all). False with `err` on anything missing or malformed.
bool read_pixal3d_views(
    const std::string& path, int num,
    std::vector<genai::MetalPixal3dCondition::View>* out,
    float* mesh_scale, std::string* err);

// How many views the reading takes (0 where the file does not read).
int pixal3d_views_count(const std::string& path, int num);

// What reading them holds on the host, from the files' headers alone
// (the decoded RGBA pictures): for the plan.
std::uint64_t pixal3d_views_bytes(const std::string& path, int num);

}  // namespace vpipe
