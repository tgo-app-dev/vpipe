#ifndef VPIPE_STAGES_VISION_FACE_TRACK_H
#define VPIPE_STAGES_VISION_FACE_TRACK_H

// FACE TRACK AND CROP: which face to follow through a clip, where its
// crop lies in every frame, and the crop itself -- the geometry of
// ComfyUI-H3-FaceRefine's H3 Face Track + Crop (Carasibana, MIT, 1.1.3),
// restated. The face-track stage feeds it a clip's observations; the
// face-stitch stage puts the refined crops back through the same plan.
//
// OBSERVATIONS, one list a frame: each a person seen -- an identity (a
// person-reid person_id, else a tracker's track_id, else -1), a FACE BOX
// where its face was seen (centre, height, width in the picture's
// pixels), and a HEAD point where only its body was (the face turned
// away).
//
// THE SUBJECT. A named identity (`target`); else, where observations
// carry identities, the one whose face is largest over the clip (its
// face heights summed); else, with none, the reference's continuity rule
// within each shot: the largest face at the shot's first frame with one,
// followed forward and back to the shot's ends by the cheapest step
// (distance + 2 x the height's change), a step refused past 0.75 face
// heights (+ 0.05 a frame missed, at most 0.25) where the shot ever
// holds two faces.
//
// THE TRAJECTORY, per shot (the kernel never crosses a cut): frames
// without the subject's face filled by linear interpolation (held at a
// shot's ends; a shot without one takes the clip-wide fill), its
// position from its head where only its body was seen (the size always
// from real faces), then smoothed -- a Gaussian of sigma window / 6 over
// reflected edges, `smooth_window` for the centre, `size_smooth_window`
// for the size.
//
// THE CROP: a box of height face x `crop_factor` at the canvas's aspect,
// fitted inside the frame, centred on the face where it can be -- a FLOAT
// box, sampled bilinearly (torch's affine_grid + grid_sample,
// align_corners false, border padding) into the canvas. The canvas is
// `canvas_w` x `canvas_h`, or (auto) the largest crop's height rounded up
// to 32, within 512..1344 (768 at most with `auto_capped_768`).
//
// WEIGHTS: the subject's face seen (1) or not (0), smoothed per shot over
// max(9, smooth_window / 2) frames -- the stitch fades the refined face
// out where there was none to refine.
//
// ABSENT SHOTS (`drop_absent`): a shot the subject is never in gets a
// centred crop and is dropped from the crops, but for as many of its
// frames as it takes to land the count on H3's 17k + 5 grid.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {
namespace face {

struct Candidate {
  std::int64_t id = -1;   // person_id / track_id, -1 for none
  bool   face = false;    // its face seen: cx, cy, h, w
  double cx = 0, cy = 0;  // the face box's centre
  double h = 0, w = 0;    // its height and width
  bool   head = false;    // only its head located (from the body): hx, hy
  double hx = 0, hy = 0;
};

using Observations = std::vector<std::vector<Candidate>>;  // a list a frame

enum class Smooth { kGaussian, kMovingAverage };
enum class Canvas { kManual, kAuto, kAutoCapped768 };

struct Params {
  std::int64_t target = -1;   // the identity to follow; -1: chosen
  double crop_factor = 2.5;
  Canvas canvas = Canvas::kManual;
  int    canvas_w = 768, canvas_h = 768;
  int    smooth_window = 21;
  int    size_smooth_window = 51;
  Smooth method = Smooth::kGaussian;
  bool   size_of_clip = false;  // one size for the clip (its largest)
  bool   drop_absent = false;
};

struct Box {
  double x = 0, y = 0, w = 0, h = 0;
};

struct Plan {
  int src_w = 0, src_h = 0;
  int canvas_w = 0, canvas_h = 0;
  std::int64_t subject = -1;  // the identity followed (-1: by continuity)
  // Per KEPT frame, in crop order.
  std::vector<int>    source;     // the source frame of each crop
  std::vector<Box>    boxes;      // its crop in the source frame
  std::vector<Box>    face_rect;  // the face in canvas pixels, centred
  std::vector<double> weights;    // 0..1
  std::vector<bool>   detected;   // the subject's face seen
  std::vector<bool>   absent;     // a shot the subject is not in
  std::vector<std::pair<int, int>> segments;  // shots, in kept indices
  int source_frames = 0;
  double crop_factor = 2.5;
  // How it went, for the log: frames with the face seen, with only the
  // head, interpolated; frame-to-frame movement before / after smoothing.
  int seen = 0, via_head = 0, filled = 0;
  double jitter_before = 0, jitter_after = 0;
};

// [(start, end), ...] half-open shots of `n` frames, split at `cuts`.
std::vector<std::pair<int, int>>
segments(int n, const std::vector<int>& cuts);

// numpy's interp over the frames `valid` marks, held at the ends; zeros
// where none is.
std::vector<double>
interp_gaps(const std::vector<double>& vals, const std::vector<bool>& valid);
// ...per shot, a shot with none taking the clip-wide fill.
std::vector<double>
interp_gaps_seg(const std::vector<double>& vals,
                const std::vector<bool>& valid,
                const std::vector<std::pair<int, int>>& segs);

// The reference's _smooth: reflected edges, the window clamped to the
// data and made odd; window <= 1 or under 3 frames: unchanged.
std::vector<double>
smooth(const std::vector<double>& vals, int window, Smooth method);
std::vector<double>
smooth_seg(const std::vector<double>& vals, int window, Smooth method,
           const std::vector<std::pair<int, int>>& segs);

// The plan of a clip of `obs.size()` frames of `w` x `h`.
Plan plan(const Observations& obs, const std::vector<int>& cuts, int w,
          int h, const Params& p);

// THE PER-FRAME STRENGTH a refine runs each kept frame at
// (ComfyUI-H3-FaceRefine's H3PerFrameDenoise): the face's height (the
// crop's / crop_factor) against [face_px_small, face_px_large] -- or the
// clip's own range (`relative`) -- t clipped to 0..1 and raised to
// `gamma`, strength small + (large - small) t, smoothed per shot over
// `smooth` frames, 0 in an absent shot. A distant face is rebuilt hard,
// a near one, whose detail is real, gently.
struct StrengthParams {
  double small_face = 1.0, large_face = 0.35;
  double face_px_small = 30, face_px_large = 120;
  double gamma = 1.0;
  int    smooth = 9;
  bool   relative = false;
};
std::vector<double> strength(const Plan& plan, const StrengthParams& p);

// A crop: planar u8 RGB [3, h, w] (row strides in elements: `sy` a row,
// `sc` a plane) sampled through `box` into planar u8 [3, ch, cw], rounded.
void crop(const std::uint8_t* rgb, int w, int h, std::int64_t sc,
          std::int64_t sy, const Box& box, int cw, int ch,
          std::uint8_t* out);
// ...into floats 0..1 (tests, and the stitch's colour match).
void crop_f32(const std::uint8_t* rgb, int w, int h, std::int64_t sc,
              std::int64_t sy, const Box& box, int cw, int ch, float* out);

}  // namespace face
}  // namespace vpipe

#endif
