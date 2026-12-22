// A video's cameras in one world from clips that each estimated their own
// (stages/vision/camera-join.h), with known worlds and scales: no model.

#include "minitest.h"

#include "stages/vision/camera-join.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace vpipe::depth;

namespace {

// A rigid transform from a rotation about an axis and a translation.
Pose
rigid_(double ax, double ay, double az, double ang, double tx, double ty,
       double tz)
{
  const double n = std::sqrt(ax * ax + ay * ay + az * az);
  ax /= n;
  ay /= n;
  az /= n;
  const double c = std::cos(ang), s = std::sin(ang), k = 1 - c;
  Pose m{};
  m[0] = c + ax * ax * k;
  m[1] = ax * ay * k - az * s;
  m[2] = ax * az * k + ay * s;
  m[4] = ay * ax * k + az * s;
  m[5] = c + ay * ay * k;
  m[6] = ay * az * k - ax * s;
  m[8] = az * ax * k - ay * s;
  m[9] = az * ay * k + ax * s;
  m[10] = c + az * az * k;
  m[3] = tx;
  m[7] = ty;
  m[11] = tz;
  m[15] = 1;
  return m;
}

// A world-to-camera matrix seen in a world scaled by `scale`: its
// translation scaled.
Pose
scaled_(Pose m, double scale)
{
  for (int i = 0; i < 3; ++i) { m[i * 4 + 3] *= scale; }
  return m;
}

double
diff_(const Pose& a, const Pose& b)
{
  double d = 0;
  for (int i = 0; i < 16; ++i) { d = std::max(d, std::abs(a[i] - b[i])); }
  return d;
}

// The true cameras of a moving shot, world-to-camera.
std::vector<Pose>
truth_(int n)
{
  std::vector<Pose> t;
  for (int k = 0; k < n; ++k) {
    // Turning as it goes forward and to the side.
    const Pose c2w = rigid_(0.2, 1, 0.1, 0.05 * k, 0.3 * k, -0.05 * k,
                            0.8 * k);
    t.push_back(pose_inv(c2w));
  }
  return t;
}

// Clips of `window` frames sharing `overlap`, each in a world of its own
// (a rigid change and a scale), chained as the depth stream chains them:
// each clip's scale s against the video (its depth's), its shared frames
// the clip before's joined cameras. Returns each frame's joined camera
// (the last clip that saw it) and each joined clip's baseline ratio.
std::vector<Pose>
chain_(const std::vector<Pose>& truth, int window, int overlap,
       const std::vector<double>& scales, std::vector<double>* ratios,
       const std::vector<bool>& unposed = {})
{
  const int n = (int)truth.size();
  std::vector<Pose> out((std::size_t)n);
  std::vector<SharedCamera> shared;
  int first = 0, c = 0;
  while (first < n) {
    const int last = std::min(first + window, n);
    // This clip's world: X_clip = scale * (Q X_true).
    const Pose Q = rigid_(1, 0.3, -0.2, 0.4 * (c + 1), 2.0 * c, -1.0,
                          0.5 * c);
    const double sc = scales[(std::size_t)c];
    std::vector<Pose> own;
    for (int k = first; k < last; ++k) {
      own.push_back(scaled_(pose_mul(truth[(std::size_t)k], pose_inv(Q)),
                            sc));
    }
    const bool no_cams = c < (int)unposed.size() && unposed[(std::size_t)c];
    std::vector<Pose> joined;
    double ratio = NAN;
    if (!no_cams) {
      // Its depth is sc times the truth; the video's is scales[0] times.
      joined = join_clip(own, scales[0] / sc, shared, &ratio);
      if (ratios != nullptr && !shared.empty()) { ratios->push_back(ratio); }
    }
    for (int k = first; k < last; ++k) {
      out[(std::size_t)k] = no_cams ? Pose{} : joined[(std::size_t)(k - first)];
    }
    if (last == n) { break; }
    shared.clear();
    for (int k = last - overlap; k < last; ++k) {
      shared.push_back({!no_cams, out[(std::size_t)k]});
    }
    first = last - overlap;
    ++c;
  }
  return out;
}

}  // namespace

// Clips of different scales and worlds come back as the true cameras
// relative to the first frame, in the first clip's units; the shared
// frames' baseline is the same in both clips.
TEST(camera_join, clips_of_their_own_worlds_and_scales_join_into_one)
{
  const std::vector<Pose> truth = truth_(9);
  const std::vector<double> scales = {1.0, 2.5, 0.4, 1.7};
  for (int ov : {1, 2}) {
    std::vector<double> ratios;
    const auto got = chain_(truth, 4, ov, scales, &ratios);
    double worst = 0;
    for (std::size_t k = 0; k < truth.size(); ++k) {
      const Pose want = scaled_(pose_mul(truth[k], pose_inv(truth[0])),
                                scales[0]);
      worst = std::max(worst, diff_(got[k], want));
    }
    EXPECT_TRUE(worst < 1e-9);
    EXPECT_TRUE(!ratios.empty());
    for (double r : ratios) {
      // One shared frame has no baseline; two have it, the same.
      EXPECT_TRUE(ov == 1 ? std::isnan(r) : std::abs(r - 1.0) < 1e-9);
    }
  }
}

// A clip after one with no cameras starts again at its own first frame.
TEST(camera_join, a_clip_after_an_unposed_one_starts_again)
{
  const std::vector<Pose> truth = truth_(7);
  const auto got = chain_(truth, 3, 1, {1.0, 1.0, 1.0}, nullptr,
                          {false, true, false});
  // Clips [0..2], [2..4] (unposed), [4..6]: the third restarts at frame 4.
  Pose id{};
  id[0] = id[5] = id[10] = id[15] = 1;
  EXPECT_TRUE(diff_(got[4], id) < 1e-9);
  const Pose want6 = pose_mul(truth[6], pose_inv(truth[4]));
  EXPECT_TRUE(diff_(got[6], want6) < 1e-9);
  EXPECT_TRUE(got[6][15] == 1.0);
}

// The blend: its ends the two cameras, its middle the centres' midpoint
// with a rotation halfway.
TEST(camera_join, a_shared_frames_camera_is_cross_faded)
{
  const Pose a = pose_inv(rigid_(0, 1, 0, 0.0, 0, 0, 0));
  const Pose b = pose_inv(rigid_(0, 1, 0, 0.6, 2, 0, 4));
  EXPECT_TRUE(diff_(pose_blend(a, b, 0.0), a) < 1e-9);
  EXPECT_TRUE(diff_(pose_blend(a, b, 1.0), b) < 1e-9);
  const Pose m = pose_blend(a, b, 0.5);
  const Pose want = pose_inv(rigid_(0, 1, 0, 0.3, 1, 0, 2));
  EXPECT_TRUE(diff_(m, want) < 1e-9);
}
