#ifndef VPIPE_STAGES_VISION_POSE_RENDER_H
#define VPIPE_STAGES_VISION_POSE_RENDER_H

// DRAWING A POSE RECORD onto a planar RGB picture: pose-estimate's
// overlay and skeleton-to-video's frames.
//
// THE PRIMITIVES are OpenCV's own (imgproc/src/drawing.cpp, restated for a
// planar u8 picture; Apache-2.0, THIRD_PARTY_LICENSES): an 8-connected
// line, a thick line (a filled quad in 16-bit fixed point and a disc at
// each end), a filled circle by the midpoint rule, a convex polygon
// filled by scanline, and ellipse2Poly over OpenCV's own sine table --
// so a drawing is BYTE-IDENTICAL to cv2's on the same integer arguments.
//
// TWO STYLES.
//   openpose  DWPose's drawing as ControlNet's pose conditioning was
//             trained on it (VideoX-Fun's Wan / MiniMax-H3 Fun
//             ControlNets, ControlNet's DWPose annotator): the record
//             converted to DWPose's 134-keypoint layout (pose-record.h),
//             then person by person: the body's 17 limbs as filled
//             ellipses 4 px wide in OpenPose's colours at 0.6, its 18
//             keypoints as discs of 4 px, each hand's 20 edges as lines
//             2 px wide in hsv(i / 20) and its 21 keypoints as blue discs,
//             the face's 68 keypoints (and both eyes, when the face is
//             seen) as white discs of 3 px. A keypoint is drawn at a
//             score >= min_score; a hand or face keypoint also needs both
//             coordinates >= 1 (DWPose's eps). Coordinates are truncated
//             to integers as DWPose does (DWPose itself normalizes by the
//             picture's size and multiplies back first, which can move a
//             point by a pixel at a float rounding; this reads the pixels
//             as they are).
//   skeleton  the model's own skeleton in its own colours (the
//             skeleton's table): links as lines `thickness` wide,
//             keypoints as discs of `radius`, optionally the persons'
//             boxes in green.

#include "generative-models/pose/pose-skeleton.h"
#include "stages/vision/pose-record.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace pose {
namespace draw {

// A planar RGB picture of bytes, plane after plane.
struct Image {
  std::uint8_t* p = nullptr;
  int w = 0, h = 0;
  std::size_t plane() const { return (std::size_t)w * (std::size_t)h; }
};

struct Point {
  std::int64_t x = 0, y = 0;
};

// cv2.ellipse2Poly(center, axes, angle, arc_start, arc_end, delta).
std::vector<Point> ellipse2poly(Point center, int axis_w, int axis_h,
                                int angle, int arc_start, int arc_end,
                                int delta);
// cv2.fillConvexPoly(img, pts, color) (LINE_8, shift 0).
void fill_convex_poly(Image& img, const std::vector<Point>& pts,
                      const std::uint8_t color[3]);
// cv2.line(img, a, b, color, thickness) (LINE_8, shift 0).
void line(Image& img, Point a, Point b, const std::uint8_t color[3],
          int thickness);
// cv2.circle(img, c, radius, color, -1) (filled, LINE_8).
void disc(Image& img, Point c, int radius, const std::uint8_t color[3]);
// cv2.circle(img, c, radius, color, 1): the outline.
void circle(Image& img, Point c, int radius, const std::uint8_t color[3]);

}  // namespace draw

enum class Style { kOpenPose, kSkeleton };

struct RenderOptions {
  Style style = Style::kOpenPose;
  float min_score = 0.3f;
  // openpose: which parts (DWPose draws no feet; `feet` adds them as
  // lines in COCO-WholeBody's colours, the hands' width).
  bool body = true, hands = true, face = true, feet = false;
  // openpose: the limbs' half width, the joints', hands' and face's
  // radii, the hands' line width; DWPose's at 1.
  float line_scale = 1.0f;
  // skeleton: line width and keypoint radius (0: by the picture's size,
  // max(1, side / 600) and max(2, side / 400)), the boxes.
  int thickness = 0, radius = 0;
  bool boxes = false;
};

// Draws `rec`'s persons onto `img`, scaled from the record's frame size
// to the picture's when the two differ. Returns the persons drawn.
int render(const Record& rec, const RenderOptions& opt, draw::Image& img);

// "openpose" / "skeleton" (false for another name).
bool parse_style(const std::string& s, Style* out);

}  // namespace pose
}  // namespace vpipe

#endif
