#ifndef VPIPE_STAGES_VISION_CAMERA_JOIN_H
#define VPIPE_STAGES_VISION_CAMERA_JOIN_H

// A VIDEO'S CAMERAS IN ONE WORLD, from clips that each estimated their
// own (depth-estimate's Depth Anything 3 family). A clip's cameras are
// world-to-camera matrices in the clip's own world and units; its depth
// was scaled by s to the clip before, and its world goes with it:
// X_cam = R X + t becomes R (s X) + s t, so t scales by s, R unchanged.
// The scaled clip is then carried onto the video's world by
// G = inv(B_a) * A_a, a the last frame both clips share (A_a its camera
// there, B_a here): w2c_video = w2c_clip * G, exact at the anchor. With
// no shared frame that has a camera (the first clip, overlap 0, or a
// clip before that came back unposed) the clip starts again: G =
// inv(B_0), its first frame the identity.
//
// Pure arithmetic in double, so a test can check it with known scales
// and worlds, no model.

#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace vpipe::depth {

using Pose = std::array<double, 16>;   // row-major [4, 4], rigid

inline Pose
pose_of(const std::array<float, 16>& a)
{
  Pose m{};
  for (int i = 0; i < 16; ++i) { m[(std::size_t)i] = a[(std::size_t)i]; }
  return m;
}

inline Pose
pose_mul(const Pose& a, const Pose& b)
{
  Pose c{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) { s += a[i * 4 + k] * b[k * 4 + j]; }
      c[i * 4 + j] = s;
    }
  }
  return c;
}

// A rigid transform's inverse: [R^T | -R^T t].
inline Pose
pose_inv(const Pose& m)
{
  Pose r{};
  for (int i = 0; i < 3; ++i) {
    double t = 0;
    for (int j = 0; j < 3; ++j) {
      r[i * 4 + j] = m[j * 4 + i];
      t += m[j * 4 + i] * m[j * 4 + 3];
    }
    r[i * 4 + 3] = -t;
  }
  r[15] = 1.0;
  return r;
}

// The camera's centre in the world: -R^T t.
inline std::array<double, 3>
pose_centre(const Pose& m)
{
  const Pose c = pose_inv(m);
  return {c[3], c[7], c[11]};
}

namespace detail {

// A rotation's unit quaternion (w, x, y, z), Shepperd's branches.
inline std::array<double, 4>
quat_(const Pose& m)
{
  const double r00 = m[0], r11 = m[5], r22 = m[10];
  const double tr = r00 + r11 + r22;
  std::array<double, 4> q{};
  if (tr > 0) {
    const double s = std::sqrt(tr + 1.0) * 2;
    q = {0.25 * s, (m[9] - m[6]) / s, (m[2] - m[8]) / s, (m[4] - m[1]) / s};
  } else if (r00 > r11 && r00 > r22) {
    const double s = std::sqrt(1.0 + r00 - r11 - r22) * 2;
    q = {(m[9] - m[6]) / s, 0.25 * s, (m[1] + m[4]) / s, (m[2] + m[8]) / s};
  } else if (r11 > r22) {
    const double s = std::sqrt(1.0 + r11 - r00 - r22) * 2;
    q = {(m[2] - m[8]) / s, (m[1] + m[4]) / s, 0.25 * s, (m[6] + m[9]) / s};
  } else {
    const double s = std::sqrt(1.0 + r22 - r00 - r11) * 2;
    q = {(m[4] - m[1]) / s, (m[2] + m[8]) / s, (m[6] + m[9]) / s, 0.25 * s};
  }
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] +
                             q[3] * q[3]);
  for (double& v : q) { v /= n; }
  return q;
}

}  // namespace detail

// Between two cameras, t of the way from a to b: the rotations slerped,
// the centres lerped (a camera's centre, not its t, is where it is).
inline Pose
pose_blend(const Pose& a, const Pose& b, double t)
{
  std::array<double, 4> qa = detail::quat_(a), qb = detail::quat_(b);
  double d = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
  if (d < 0) {
    for (double& v : qb) { v = -v; }
    d = -d;
  }
  std::array<double, 4> q{};
  if (d > 0.9995) {
    for (int i = 0; i < 4; ++i) { q[i] = qa[i] + (qb[i] - qa[i]) * t; }
  } else {
    const double th = std::acos(d), sn = std::sin(th);
    const double wa = std::sin((1 - t) * th) / sn, wb = std::sin(t * th) / sn;
    for (int i = 0; i < 4; ++i) { q[i] = qa[i] * wa + qb[i] * wb; }
  }
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] +
                             q[3] * q[3]);
  for (double& v : q) { v /= n; }
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  Pose m{};
  m[0] = 1 - 2 * (y * y + z * z);
  m[1] = 2 * (x * y - w * z);
  m[2] = 2 * (x * z + w * y);
  m[4] = 2 * (x * y + w * z);
  m[5] = 1 - 2 * (x * x + z * z);
  m[6] = 2 * (y * z - w * x);
  m[8] = 2 * (x * z - w * y);
  m[9] = 2 * (y * z + w * x);
  m[10] = 1 - 2 * (x * x + y * y);
  const std::array<double, 3> ca = pose_centre(a), cb = pose_centre(b);
  double c[3];
  for (int i = 0; i < 3; ++i) { c[i] = ca[i] + (cb[i] - ca[i]) * t; }
  for (int i = 0; i < 3; ++i) {
    m[i * 4 + 3] = -(m[i * 4] * c[0] + m[i * 4 + 1] * c[1] +
                     m[i * 4 + 2] * c[2]);
  }
  m[15] = 1.0;
  return m;
}

// A frame this clip shares with the clip before, as the clip before had
// it in the video's world (posed false: it had no camera).
struct SharedCamera {
  bool posed = false;
  Pose w2c{};
};

// The clip's cameras (its own world) scaled by s and carried onto the
// video's world through `shared` -- the frames it shares with the clip
// before, in order, the first `shared.size()` of the clip. The anchor is
// the last shared frame with a camera; none: the clip starts again at its
// first frame. `baseline_ratio` (when not null): with two shared frames
// that have cameras, the distance between the last two of them here over
// the clip before's -- about 1 when the clip's translations are in its
// depth's units (NaN otherwise).
inline std::vector<Pose>
join_clip(const std::vector<Pose>& clip, double s,
          const std::vector<SharedCamera>& shared,
          double* baseline_ratio = nullptr)
{
  std::vector<Pose> out(clip);
  for (Pose& m : out) {
    for (int i = 0; i < 3; ++i) { m[i * 4 + 3] *= s; }
  }
  if (baseline_ratio != nullptr) {
    *baseline_ratio = std::numeric_limits<double>::quiet_NaN();
  }
  if (out.empty()) { return out; }
  int a = -1;
  for (int j = (int)std::min(shared.size(), out.size()) - 1; j >= 0; --j) {
    if (shared[(std::size_t)j].posed) {
      a = j;
      break;
    }
  }
  const Pose G = a >= 0 ? pose_mul(pose_inv(out[(std::size_t)a]),
                                   shared[(std::size_t)a].w2c)
                        : pose_inv(out[0]);
  for (Pose& m : out) { m = pose_mul(m, G); }
  if (baseline_ratio != nullptr && a >= 1 &&
      shared[(std::size_t)(a - 1)].posed) {
    auto dist = [](const Pose& p, const Pose& q) {
      const auto cp = pose_centre(p), cq = pose_centre(q);
      return std::sqrt((cp[0] - cq[0]) * (cp[0] - cq[0]) +
                       (cp[1] - cq[1]) * (cp[1] - cq[1]) +
                       (cp[2] - cq[2]) * (cp[2] - cq[2]));
    };
    const double before = dist(shared[(std::size_t)(a - 1)].w2c,
                               shared[(std::size_t)a].w2c);
    if (before > 0) {
      *baseline_ratio = dist(out[(std::size_t)(a - 1)],
                             out[(std::size_t)a]) / before;
    }
  }
  return out;
}

}  // namespace vpipe::depth

#endif
