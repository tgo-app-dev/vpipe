// How the CAMERA moves between two frames of a shot, from the picture
// alone: classic optical flow, no model.
//
// A frame is made small and grey (`Gray`: ~160 pixels across, Rec. 709's
// weights). Points on a grid where the picture has texture (the structure
// tensor's smaller eigenvalue) are tracked from one frame into the next by
// pyramidal Lucas-Kanade (three levels, a 7 x 7 window) and back again; a
// point whose return misses its start by more than half a pixel is a bad
// track and dropped. What is left is fitted to a SIMILARITY -- x' = a x -
// b y + tx, y' = b x + a y + ty about the frame's middle: a pan / tilt
// (tx, ty), a zoom (sqrt(a^2 + b^2)) and a roll (atan2(b, a)) -- by least
// squares reweighted three times (Huber's weights at a pixel). The
// residual of the points that fit is how much moves by itself (subjects,
// and the parallax a camera moving through a scene makes).
//
// Why a similarity and not a homography: four numbers are what a camera
// move is told in (pan, tilt, push, roll), they fit from few points, and
// a homography's extra freedom fits subject motion as camera motion.
//
// PEOPLE are left out of the fit where their boxes are given (a person
// filling a third of the frame walks the camera with them otherwise),
// unless too few points are left outside them.
//
// PARALLAX tells a camera MOVING from one TURNING: a pan or a tilt turns
// it about its own lens, and every point flows alike; a truck or a
// pedestal moves it through the scene, and near points flow further than
// far ones -- the fit's residual grows WITH the translation (`parallax`:
// the residual a pixel of translation). The same tells a dolly from a
// zoom.
//
// A SHOT's moves are its frames' summed (`ShotMotion`): how far it panned
// (frame widths), tilted (frame heights), zoomed (log scale), rolled
// (degrees), how much of it shook (the translation's frame-to-frame
// wobble about its smoothed path: handheld) -- and told in the planner's
// words (`camera_words`): "pan right" / "truck right", "tilt up" /
// "pedestal up", "zoom in" / "dolly in", "roll left", "handheld",
// "static" -- and its PHASES (`camera_phases`): a pan, then a hold.

#ifndef VPIPE_STAGES_VISION_CAMERA_MOTION_H
#define VPIPE_STAGES_VISION_CAMERA_MOTION_H

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe::shots {

struct Gray {
  int                w = 0;
  int                h = 0;
  std::vector<float> px;  // 0..1, row-major
};

// A planar 8-bit RGB frame [3, h, w], made grey and at most `most`
// pixels across (box-filtered: every source pixel counted).
Gray gray_of(const std::uint8_t* rgb, int h, int w, int most = 160);

// One frame to the next. Image coordinates (y down), in the Gray's
// pixels; tx > 0: the picture moved right (the camera panned LEFT).
struct FrameMotion {
  bool   valid = false;   // enough points tracked and fitted
  double tx = 0;          // pixels
  double ty = 0;
  double scale = 1;       // > 1: the picture grew (zoom / push in)
  double roll = 0;        // radians, > 0: the picture turned clockwise
  double residual = 0;    // mean |flow - fit| of the points, pixels
  double tracked = 0;     // share of the grid's points tracked and fitted
  // The residual a pixel of translation, where it moved a pixel or more
  // (< 0: too little to tell). A pan's ~0.1; a truck's past 0.25.
  double parallax = -1;
  // The points outside people that did not move at all (a third of a
  // pixel), and how widely they lie across the frame (a share of its
  // width): what tells a camera HELD still (camera_held).
  int    still_points = 0;
  double still_spread = 0;
  // The same within a pixel: over seconds, a deck on a rolling ship.
  int    near_points = 0;
  double near_spread = 0;
  int    width = 0;       // the Gray's, for shares of the frame
  int    height = 0;
};

// A box in shares of the frame (0..1, y down): a person's.
struct Box {
  double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

FrameMotion estimate_motion(const Gray& from, const Gray& to,
                            const std::vector<Box>& masked = {});

// True where a frame's motion is a camera's moving, clearly: what tells
// a pan from a dissolve (a dissolve changes the picture without moving
// it).
bool camera_moving(const FrameMotion&);

// True where the motion from a frame some time back (half a second or
// more) to this one shows the camera HELD: many points across the frame
// not moved at all. A camera on a ship's deck with the sea and sky
// drifting, people walking past close: each frame's fit takes their
// fraction of a pixel for a zoom, which adds up over seconds into
// "dolly in" -- the deck, over half a second, has not moved. A real move,
// however slow, has moved every point but those about its centre by then.
// `seconds`: the frame compared is seconds back, not half a second --
// what stands still may have shifted a pixel (a ship's roll) by then.
bool camera_held(const FrameMotion& over_time, bool seconds = false);

struct ShotMotion {
  // Summed over the shot, the CAMERA's way: pan > 0 right, tilt > 0 up,
  // in shares of the frame's width / height; zoom the log of the scale
  // (> 0 in); roll degrees (> 0 the camera rolled right: the picture
  // turned counter-clockwise).
  double pan = 0;
  double tilt = 0;
  double zoom = 0;
  double roll = 0;
  // The translation's wobble about its own path (shares of the width a
  // frame, RMS): a hand holding the camera.
  double shake = 0;
  // The mean residual (shares of the width): things moving by themselves
  // -- and, where the camera moves, parallax.
  double local = 0;
  // The share of the shot's frames whose motion was measured.
  double measured = 0;
  // Its frames' parallax, weighted by how far each moved (< 0 unknown).
  double parallax = -1;
  double seconds = 0;
  std::vector<std::string> words;  // camera_words
};

// A shot's frames' motions summed, its words told. `fps`: the frames'
// rate (for "slow" against "fast"; 0 unknown).
ShotMotion shot_motion(const std::vector<FrameMotion>& frames, double fps);

// The planner's camera words for a shot's moves, the largest first.
std::vector<std::string> camera_words(const ShotMotion&);

// A shot's moves told in PHASES: runs of frames moving one way (or
// holding), half a second at least, each told in words, those told alike
// in a row as one. [first, last] index the frames given.
struct CameraPhase {
  int        first = 0;
  int        last = 0;
  ShotMotion motion;
};
std::vector<CameraPhase> camera_phases(const std::vector<FrameMotion>&,
                                       double fps);

}

#endif
