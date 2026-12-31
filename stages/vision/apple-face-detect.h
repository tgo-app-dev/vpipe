#ifndef VPIPE_STAGES_VISION_APPLE_FACE_DETECT_H
#define VPIPE_STAGES_VISION_APPLE_FACE_DETECT_H

// Faces in a picture by the operating system's own detector (Apple
// Vision's VNDetectFaceRectanglesRequest): no model to fetch, run on the
// Neural Engine where the OS chooses. face-track's fallback where a pose
// record says nothing of a face.

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace face {

struct DetectedFace {
  double x = 0, y = 0, w = 0, h = 0;  // pixels, top-left origin
  double confidence = 0;
  double roll = 0, yaw = 0;           // radians; 0 where not reported
};

// Planar u8 RGB [3, h, w] (rows `w` apart). False where the detector
// could not run (the reason in *why, if given); an empty list is no face.
bool detect_faces(const std::uint8_t* rgb, int w, int h,
                  std::vector<DetectedFace>* out,
                  std::string* why = nullptr);

}  // namespace face
}  // namespace vpipe

#endif
