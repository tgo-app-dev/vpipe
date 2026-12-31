#ifndef VPIPE_STAGES_VISION_SHOT_DETECT_STAGE_H
#define VPIPE_STAGES_VISION_SHOT_DETECT_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/camera-motion.h"
#include "stages/vision/shot-detect.h"

#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

// The stage's config keys and its beats' keys. A host's graph builder
// names them by these constants; the strings never change.
namespace shot_keys {
inline constexpr char kCutThreshold[] = "cut_threshold";
inline constexpr char kMinShotFrames[] = "min_shot_frames";
inline constexpr char kFlowWidth[] = "flow_width";
// The picture's area in shares of the frame (a film's letterbox bars
// left out).
inline constexpr char kAreaX0[] = "area_x0";
inline constexpr char kAreaY0[] = "area_y0";
inline constexpr char kAreaX1[] = "area_x1";
inline constexpr char kAreaY1[] = "area_y1";

inline constexpr char kKind[] = "kind";
inline constexpr char kKindShot[] = "shot";
inline constexpr char kKindProgress[] = "progress";
inline constexpr char kIndex[] = "index";
inline constexpr char kStart[] = "start";
inline constexpr char kEnd[] = "end";
inline constexpr char kFrames[] = "frames";
inline constexpr char kFirstFrame[] = "first_frame";
inline constexpr char kTransition[] = "transition";
inline constexpr char kTransitionFrames[] = "transition_frames";
inline constexpr char kStrength[] = "strength";
inline constexpr char kCamera[] = "camera";
inline constexpr char kPhases[] = "phases";
inline constexpr char kPeople[] = "people";
}  // namespace shot_keys

// SHOTS: where a clip cuts, dissolves, fades, wipes or whips from one
// shot to the next, and how the camera moves in each -- no model.
//
// Each frame: its signature and its grey picture (scene-cut.h,
// camera-motion.h); the optical flow from the frame before; the detector
// (shot-detect.h) told both. A boundary made sure of closes the shot
// before it, which leaves as a beat with its camera's moves summed over
// its own frames (a transition's frames counted in neither shot's).
// Boundaries are certain up to ~72 frames after they happen (the
// detector's look-ahead), so a shot's beat follows its end by that much.
//
//   iport0  frames  planar u8 RGB [3, H, W], every frame; sideband
//                   pts_us (else frame n is at n / 24 s)
//   iport1  people  optional, one record a frame in step with iport0:
//                   yolo-detection's, byte-track's, person-reid's or a
//                   vpipe.pose/1 record -- their boxes left out of the
//                   camera's fit; person-reid's person_id says who is in
//                   each shot
//   oport0  shots   a FlexData beat a shot {kind: shot, index, start,
//                   end, first_frame, frames, transition,
//                   transition_frames, strength, camera {words, pan,
//                   tilt, zoom, roll, shake, local, parallax, measured},
//                   phases [{start, end, words}], people [{id, frames,
//                   share, at, box, cover, views}]}, and {kind: progress,
//                   end} every 48 frames
//
// VPIPE_SHOT_TRACE=1 logs every frame's measurements.
class ShotDetectStage final : public TypedStage<ShotDetectStage>
{
public:
  static constexpr const char* kTypeName = "shot-detect";

  ShotDetectStage(const SessionContextIntf* session, std::string id,
                  std::vector<InEdge> iports, FlexData config);
  ~ShotDetectStage() override = default;

  Job process(RuntimeContext& ctx) override;
  const StageSpec& spec() const noexcept override;
  void reset_run_state() override;
  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  // What the stage holds while it reads a clip of w x h frames: the
  // frame packed or cut to its area, the small grey frames it compares,
  // the detector's look-ahead, and `held` frames of the open shot's
  // history with `people` boxes a frame. Booked as `shot-detect:<id>`:
  // a 1920 x 1080 clip at launch, revised at the first frame and
  // whenever the open shot outgrows what was booked.
  std::uint64_t run_bytes(int w, int h, std::int64_t held,
                          std::int64_t people) const;
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  // Frames of history held now (the open shot's, from its boundary).
  std::size_t held_frames() const noexcept { return _times.size(); }
  // The most it held and booked over the last run (tests).
  std::size_t peak_held_frames() const noexcept { return _peak_held; }
  std::uint64_t peak_booked() const noexcept { return _peak_booked; }

  // A thing found in a frame -- a person, an animal, a car: its box in
  // shares of the frame (left out of the camera, whatever it is), and a
  // person's identity (person-reid's; -1 for anything else, or a person
  // it could not name).
  struct Seen {
    std::int64_t id = -1;
    shots::Box   box;
    double       score = 0;
  };

private:
  // The rate the frames came at: the median step between their times.
  double fps_() const;
  double median_fps_() const;
  double end_time_() const;
  // A frame's place in _times / _motions / _seen (which hold frames from
  // _base on), and its time.
  std::size_t at_(std::int64_t frame) const;
  double t_(std::int64_t frame) const;
  Job boundary_(RuntimeContext& ctx, const shots::ShotBoundary& b);
  // The shot from _start to `end` (exclusive), its time `until`; its own
  // frames for the camera: from where the transition into it ended to
  // where the one out of it begins (`own_end`).
  Job close_(RuntimeContext& ctx, std::int64_t end, double until,
             std::int64_t own_end = -1);
  std::string scratch_label_() const;
  // Revise the booking to cover this frame size and what is held now.
  void revise_scratch_(int w, int h, std::int64_t people);
  void release_();

  shots::ShotParams         _params;
  int                       _flow = 160;
  shots::Box                _area{0, 0, 1, 1};
  // Frames from _base on (the open shot's, from the last boundary);
  // _frames read in all.
  std::int64_t              _base = 0;
  std::int64_t              _frames = 0;
  // Every step between two frames' times, counted by value (fps_()).
  std::map<double, std::int64_t> _steps;
  std::int64_t              _nsteps = 0;
  double                    _fps = 24;
  std::vector<std::uint8_t> _crop;
  std::vector<std::uint8_t> _packed;  // a strided beat, packed
  shots::ShotDetector       _det;
  std::vector<double>       _times;
  std::vector<shots::FrameMotion> _motions;
  std::vector<std::vector<Seen>>  _seen;
  shots::Gray               _prev;
  // The frames half a second back (each with its people's boxes), and
  // the last frame the camera was found held at.
  static constexpr std::size_t kHeldBack = 12;
  std::deque<std::pair<shots::Gray, std::vector<shots::Box>>> _back;
  shots::Gray               _anchor;
  std::vector<shots::Box>   _anchor_boxes;
  std::int64_t              _anchor_at = 0;  // the last frame matching it
  std::int64_t              _held_at = 0;    // zeroed through here
  std::int64_t              _start = 0;
  std::string               _transition = "start";
  int                       _transition_frames = 0;
  double                    _strength = 0;
  std::int64_t              _skip_to = 0;
  std::uint64_t             _index = 0;
  bool                      _warned = false;
  // What is booked, and what it was booked for.
  std::uint64_t             _scratch_stated = 0;
  int                       _stated_w = 0;
  int                       _stated_h = 0;
  std::int64_t              _stated_held = 0;
  std::int64_t              _stated_people = 0;
  std::size_t               _peak_held = 0;
  std::uint64_t             _peak_booked = 0;
};

}  // namespace vpipe

#endif
