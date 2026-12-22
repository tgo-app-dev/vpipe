#ifndef VPIPE_STAGES_GAUSSIANS_GAUSSIANS_FORMAT_H
#define VPIPE_STAGES_GAUSSIANS_GAUSSIANS_FORMAT_H

#include "apple-silicon/tensor-beat.h"
#include "common/flex-data.h"
#include "stages/camera-record.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vpipe::gaussians {

// vpipe.gaussians/1 -- ONE CLOUD OF 3-D GAUSSIANS A BEAT (3D Gaussian
// Splatting's primitive), what generate-gaussians emits and
// save-gaussians writes.
//
// THE BEAT IS A TensorListPayload, as vpipe.mesh/1's: its `sideband` the
// HEADER, each item one array named by its own sideband's `name`, looked
// up by name; an item a reader does not know is carried.
//
// COORDINATES are glTF's, as a mesh's: right-handed, +Y up, +Z toward the
// viewer, metres. A producer converts once, at its end; a writer converts
// to its file's frame (the 3DGS PLY's convention is OpenCV's -- +Y down,
// +Z away from the viewer -- which is diag(1, -1, -1) of this).
//
// ITEMS -- all required:
//   positions  F32 [N, 3]     centres
//   scales     F32 [N, 3]     standard deviations along the Gaussian's
//                             own axes, LINEAR (a PLY stores their log)
//   rotations  F32 [N, 4]     unit quaternions, (w, x, y, z), local to
//                             world: covariance R diag(s^2) R^T
//   opacities  F32 [N]        0..1 (a PLY stores the logit)
//   sh         F32 [N, K, 3]  the colour's real spherical harmonics, K =
//                             (degree + 1)^2, 3DGS's basis and order:
//                             colour(d) = 0.5 + sum_k C_k Y_k(d) sh[k],
//                             d the viewing direction in this frame
//
// OPTIONAL ITEMS -- a cloud that MOVES (4-D Gaussians, NoPo4D's motion
// model), all present or none, the header's `temporal` true:
//   times                        F32 [N]     each Gaussian's own time, 0..1
//   time_variances               F32 [N]     its temporal variance: at
//                                            time t its opacity is
//                                            o exp(-(t - t_i)^2 / 2 var)
//   velocities_forward           F32 [N, 3]  world velocity used for t >=
//   velocities_backward          F32 [N, 3]  t_i (forward) / t < t_i: at
//                                            t the centre is p + v |t - t_i|
//   angular_velocities_forward   F32 [N, 3]  axis-angle rate in the
//   angular_velocities_backward  F32 [N, 3]  Gaussian's own frame: at t
//                                            its rotation is
//                                            q (x) aa(w |t - t_i|)
//   opacity_sh                   F32 [N, K]  a view-dependent opacity
//                                            offset in the colour's SH
//                                            basis, NO 0.5: opacity(d) =
//                                            clamp(o + sum_k C_k Y_k(d)
//                                            osh[k], 0, 1)
// A static format (PLY, .splat) cannot hold the motion: a writer bakes
// the cloud at a time first (bake_at_time).
//
// HEADER (the list's sideband):
//   format      "vpipe.gaussians/1"                     required
//   sh_degree   0..3                                    required
//   generator   who made it ("triposplat", "load-gaussians", ...)
//   name        the asset's name                        optional
//   bounds      [[min], [max]] of the centres           optional
//   extras      a JSON object                           optional
//   temporal    true where the cloud carries the optional motion items
//   ...         anything else a producer adds is carried along
//
// WHY THESE CHOICES. Linear scales, opacities in 0..1 and unit
// quaternions are what a renderer or an editor reads; the PLY's
// activations' inverses are a property of one file format, applied by
// its writer. Every array is F32 because every consumer and every format
// in circulation is. The SH coefficients keep 3DGS's layout (DC first,
// then degree by degree) so a degree-3 cloud trained elsewhere loads and
// saves without a reordering. glTF's frame, as for a mesh, so a cloud and
// a mesh of one object line up.
inline constexpr std::string_view kFormat = "vpipe.gaussians/1";

inline constexpr const char* kKeyFormat    = "format";
inline constexpr const char* kKeyShDegree  = "sh_degree";
inline constexpr const char* kKeyGenerator = "generator";
inline constexpr const char* kKeyName      = "name";
inline constexpr const char* kKeyBounds    = "bounds";
inline constexpr const char* kKeyExtras    = "extras";
inline constexpr const char* kKeyTemporal  = "temporal";

inline constexpr const char* kPositions = "positions";
inline constexpr const char* kScales    = "scales";
inline constexpr const char* kRotations = "rotations";
inline constexpr const char* kOpacities = "opacities";
inline constexpr const char* kSh        = "sh";
inline constexpr const char* kTimes          = "times";
inline constexpr const char* kTimeVariances  = "time_variances";
inline constexpr const char* kVelocitiesFwd  = "velocities_forward";
inline constexpr const char* kVelocitiesBwd  = "velocities_backward";
inline constexpr const char* kAngularFwd     = "angular_velocities_forward";
inline constexpr const char* kAngularBwd     = "angular_velocities_backward";
inline constexpr const char* kOpacitySh      = "opacity_sh";

// The degree-0 SH constant (1 / (2 sqrt(pi))): colour = 0.5 + kC0 sh[0].
inline constexpr float kC0 = 0.28209479177387814f;
inline constexpr int kMaxShDegree = 3;

// A cloud's arrays on the host (a producer fills them, make_record
// builds the beat; read_ply fills them). sh holds (degree + 1)^2 x 3
// floats a Gaussian.
struct Cloud {
  std::vector<float> positions, scales, rotations, opacities, sh;
  int sh_degree = 0;
  // The motion (empty for a still cloud): times, time variances [N],
  // velocities and angular velocities forward / backward [N, 3], the
  // opacity SH [N, K].
  std::vector<float> times, time_variances, vel_fwd, vel_bwd, omega_fwd,
      omega_bwd, opacity_sh;
  std::size_t count() const noexcept { return opacities.size(); }
  bool temporal() const noexcept { return !times.empty(); }
};

// A moving cloud as it stands at time `t`: each centre moved, each
// rotation turned, each opacity faded by its temporal Gaussian, plus its
// opacity SH's DC term (the view-independent part; the rest of it, which
// depends on where the viewer stands, is what a static file cannot keep),
// clamped to 0..1 -- the reference renderer's arithmetic. Gaussians whose
// opacity falls under `min_opacity` are dropped. The motion items are
// cleared. A still cloud is left as it is.
void bake_at_time(Cloud* c, float t, float min_opacity = 0.0f);
// The same into `out` (a still cloud), `src` left as it is: only the
// still cloud is made, never a copy of the motion.
void bake_at_time(const Cloud& src, float t, float min_opacity,
                  Cloud* out);

// The beat for a cloud (its arrays moved in), the header {format,
// sh_degree, generator, bounds} plus whatever `extra` holds.
TensorListPayload make_record(Cloud c, std::string_view generator,
                              const FlexData& extra = FlexData());
// The cloud a beat carries (its arrays copied out, the motion where it
// has one). False with `err` where the beat is not a valid record.
bool read_record(const TensorListPayload& m, Cloud* out, std::string* err);

// A valid record: the header's format and degree, every item, their
// shapes against N and K. Cheap (no pass over the data).
bool validate(const TensorListPayload& m, std::string* err);
std::int64_t count(const TensorListPayload& m);
int sh_degree(const TensorListPayload& m);

// THE FRAMES a file may be written in. kOpenCv is diag(1, -1, -1) of
// glTF's: positions' y and z negated, a rotation q -> (0, 1, 0, 0) q
// (the 180-degree turn about x), each SH coefficient's sign by its basis
// function's parity in y and z.
enum class Frame { kGltf, kOpenCv };
// Converts a cloud between glTF's frame and `to` (an involution: the
// same call converts back).
void convert_frame(Cloud* c, Frame to);
// The sign the frame change gives SH coefficient k (0..15).
float opencv_sh_sign(int k) noexcept;

// THE 3DGS PLY (binary little-endian): x y z nx ny nz f_dc_0..2
// f_rest_* (channel-major: all of red's higher coefficients, then
// green's, then blue's) opacity (logit) scale_0..2 (log) rot_0..3
// (w x y z). `frame` is the file's: OpenCV's by default, as every 3DGS
// viewer and trainer reads it.
bool write_ply(const Cloud& c, const std::string& path, Frame frame,
               std::string* err);
std::vector<std::uint8_t> ply_bytes(const Cloud& c, Frame frame);
// Reads one (any order of its float properties; the PLY's own frame
// `frame` taken back to glTF's), its quaternions normalized.
bool read_ply(const std::string& path, Frame frame, Cloud* out,
              std::string* err);
bool read_ply_bytes(const std::uint8_t* data, std::size_t n, Frame frame,
                    Cloud* out, std::string* err);

// THE .splat (antimatter15's web viewer): 32 bytes a Gaussian -- position
// and linear scale f32, RGBA bytes (the DC colour clamped, opacity),
// the unit quaternion as bytes (q 128 + 128) -- sorted by opacity times
// the product of the scales, largest first. DC colour only.
std::vector<std::uint8_t> splat_bytes(const Cloud& c, Frame frame);
bool write_splat(const Cloud& c, const std::string& path, Frame frame,
                 std::string* err);

// The bytes a record holds on the host.
std::size_t host_bytes(const TensorListPayload& m);
// "65536 Gaussians, SH degree 0, bounds [-0.5 .. 0.5]".
std::string describe(const TensorListPayload& m);
// A camera record (vpipe.cameras/1, generate-gaussians' `cameras`): the
// header key and its value.
inline constexpr std::string_view kCamerasFormat = camera_record::kFormat;

}  // namespace vpipe::gaussians

#endif
