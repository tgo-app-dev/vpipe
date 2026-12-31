// Where a clip's SHOTS begin, told from EVERY frame (small): the
// shot-detect stage's, on the frame signatures of scene-cut.h.
//
// Each frame is a signature (scene-cut.h: a colour histogram and a 16 x 9
// brightness grid) and each step a distance between two in a row, 0..1.
//
// A CUT is a step at or over `hard` AND `ratio` times the shot's own
// steps (their median over the last `window`): a busy shot's steps are
// larger, a still one's tiny. A step that only makes the picture brighter
// or darker (its grid the last one's times a gain) is a fade's, never a
// cut. A cut is confirmed `flash` frames on -- a step whose picture COMES
// BACK within them (a photographer's flash, a frame of white, a glitch)
// is no cut, nor one whose steps after it stay large (`settle`: the
// first step of a gradual change -- a ramp to white, a fast dissolve --
// is often a cut's size; a cut settles at once into its shot's own), nor
// any step while that change goes on.
//
// A GRADUAL transition -- a dissolve, a fade -- is found in WINDOWS of 6
// to 48 frames: its two ends far apart (`gradual` at least), and that
// change LOCAL -- `local` times what changed over as many frames just
// before it and just after it (a pan, a drift, a thing crossing the frame
// change as much in every window) -- and SPREAD (no one step of it half
// the whole: that is a cut), the camera still through most of it (the
// caller says, frame by frame, from the optical flow: camera-motion.h),
// and its middle frame a BLEND of its ends: a frame's brightness grid is
// linear in its pixels, so a dissolve's middle grid is k * first + (1 -
// k) * last. Of overlapping windows the most local wins.
//
// A DIP -- a run of frames near black, or near white, between two
// pictures `gradual` apart at least (`ramp` frames before it and after it,
// past its ramps -- but never past a cut before it) -- is a fade whatever
// its steps: the
// boundary at its middle, its ramps `ramp` frames either side, any cut
// found on them its. (A clip opening from black, or ending in it, has no
// boundary there; a frame of black or white within a shot -- a flash, a
// glitch -- none at all.)
//
// A WIPE is a gradual window whose middle is no blend: each grid cell
// turns from the first picture to the second in one step of its own, and
// the frames those steps fall on run straight across the frame -- along
// its width, its height or a diagonal (`wiped`).
//
// A WHIP PAN is a burst of 2 to 16 BLURRED frames -- their sharpness under
// `blur` times the shot's, the weaker way (a smear blurs one) -- begun
// with the camera crossing fast (or past the flow's reach), between two
// pictures `gradual` apart: a transition at its middle, any cut on it its
// own.
//
// Boundaries leave in order, `min_shot` frames apart at least, once
// nothing earlier can still be found: a gradual window's look-ahead (3 x
// its largest half, 72 frames) after the frame.

#ifndef VPIPE_STAGES_VISION_SHOT_DETECT_H
#define VPIPE_STAGES_VISION_SHOT_DETECT_H

#include "stages/vision/scene-cut.h"

#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace vpipe::shots {

struct ShotBoundary {
  enum class Kind { Cut, Dissolve, Fade, Wipe, Whip };
  Kind         kind = Kind::Cut;
  // The new shot's first frame (a gradual one's middle), and the frames
  // the transition spans: [from, to) -- a cut's the one frame.
  std::int64_t frame = 0;
  std::int64_t from = 0;
  std::int64_t to = 0;
  double       strength = 0;  // the step (a cut's), or the ends' distance
};

const char* kind_name(ShotBoundary::Kind);

struct ShotParams {
  double hard = 0.08;     // a cut's step at least
  double ratio = 4.0;     // ...and this many times the shot's own steps
  int    window = 30;     // the shot's steps the median is taken of
  int    flash = 3;       // frames a cut must stay away for
  int    min_shot = 5;    // frames between two boundaries at least
  double gradual = 0.12;  // a gradual window's ends this far apart
  double local = 3.0;     // ...and this many times the change around it
  double settle = 0.3;    // a cut's steps after it below this share of it
  int    ramp = 12;       // a dip's ramps either side, frames
  double blur = 0.6;      // a whip's frames this sharp at most, of the shot
  double whip = 0.04;     // ...and the camera this fast (widths a frame)
};

// What the caller knows of a frame besides its signature (camera-motion.h
// and its grey picture).
struct FrameCue {
  bool   moving = false;  // the camera clearly moves into it
  double speed = -1;      // its translation, frame widths; < 0 unknown
  double sharp = -1;      // its mean gradient; < 0 unknown
};

class ShotDetector {
public:
  explicit ShotDetector(ShotParams p = {}) : _p(p) {}

  // The next frame (0, 1, 2, ... in order): its signature, and whether the
  // camera clearly moves into it from the frame before. What it returns
  // are the boundaries made sure of now, in order.
  std::vector<ShotBoundary> next(const FrameSignature& sig, bool moving);
  std::vector<ShotBoundary> next(const FrameSignature& sig,
                                 const FrameCue& cue);

  // The clip is over: what was still to be made sure of.
  std::vector<ShotBoundary> finish();

  double last_distance() const noexcept { return _last; }

  // A gradual window's halves, frames; the largest sets the look-ahead.
  static constexpr int kHalves[] = {3, 6, 12, 24};
  static constexpr int kMostHalf = 24;

private:
  struct Frame {
    FrameSignature sig;
    bool           moving = false;
    double         step = 0;     // from the frame before
    double         bright = 0;
    double         sharp = -1;
  };
  struct Pending {
    std::int64_t   frame;
    FrameSignature before;   // the frame before the cut
    double         step;
    double         after = 1e9;  // the least step since
  };
  struct Gradual {
    ShotBoundary b;
    double       score = 0;
  };

  const Frame& at_(std::int64_t i) const;
  // The best gradual window centred on frame `c` (the clip's frames up to
  // `last` known), if any.
  std::optional<Gradual> window_(std::int64_t c, std::int64_t last) const;
  void found_(std::optional<Gradual> g);
  void settle_gradual_();
  void release_(std::vector<ShotBoundary>& out, std::int64_t upto);
  double level_() const;

  ShotParams                    _p;
  std::int64_t                  _n = 0;       // frames seen
  std::deque<Frame>             _frames;      // the last few
  std::int64_t                  _base = 0;    // _frames.front()'s index
  std::deque<double>            _steps;       // the shot's own
  std::optional<Pending>        _pending;
  std::optional<Gradual>        _gradual;     // overlapping windows' best
  std::int64_t                  _centre = 0;  // the next centre to try
  std::vector<ShotBoundary>     _queue;       // found, not yet released
  std::int64_t                  _boundary = 0;  // the last released
  std::int64_t                  _black_from = -1;  // a dip so far
  std::int64_t                  _black_to = -1;
  // A dip over, waiting for the picture `ramp` frames after it.
  struct Dip {
    std::int64_t   from, to;
    FrameSignature before;
  };
  std::optional<Dip>            _dip;
  std::int64_t                  _last_cut = 0;  // the last cut found
  // A gradual change seen under way: no cut while steps stay this large.
  double                        _changing = 0;
  void dip_(const FrameSignature& after);
  // A whip pan so far, and one over waiting for the picture after it.
  std::int64_t                  _whip_from = -1;
  std::int64_t                  _whip_to = -1;
  std::optional<Dip>            _whip;
  std::deque<double>            _sharps;      // the shot's sharpness
  bool whippy_(const FrameCue& cue) const;
  void whip_(std::int64_t after);
  // A wipe across [a, b]: its own span, [from, to), from its cells' steps.
  bool wiped_(std::int64_t a, std::int64_t b, std::int64_t* from,
              std::int64_t* to) const;
  double                        _last = 0;
};

// The mean of a signature's brightness grid, 0..1.
double brightness(const FrameSignature&);

// A picture's sharpness: the mean of its gradients' sizes over its
// contrast (camera-motion.h's grey picture) -- alike through a fade; < 0
// for a flat picture.
struct Gray;
double sharpness(const Gray&);

// A frame's cue from its flow and its grey picture.
struct FrameMotion;
FrameCue frame_cue(const FrameMotion&, const Gray&);

}

#endif
