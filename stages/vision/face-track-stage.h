#ifndef VPIPE_STAGES_VISION_FACE_TRACK_STAGE_H
#define VPIPE_STAGES_VISION_FACE_TRACK_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/face-track.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {

// FACE TRACK + CROP: a clip's frames and their pose records in, one face
// followed through it, a crop of it a frame out -- ComfyUI-H3-FaceRefine's
// H3 Face Track + Crop on vpipe's chain (face-track.h has the rules).
// The crops go to a refine (vae-encode -> generate-video init_latent);
// face-stitch puts the refined ones back through the transform record.
//
// THE FACE comes from the pose record, not a face detector: its 68 face
// keypoints (COCO-WholeBody's, or any layout converted to it by name --
// RTMW's, Sapiens' Goliath), the box from the jaw's width and from the
// brows to the chin, raised by 35% of that over the forehead (where a
// face detector's box would lie, which crop_factor's default assumes).
// Fewer than 20 of the 68 scored, or no brow or chin: no face; the head
// is then the mean of the nose, eyes and ears that are. The IDENTITY is
// a person's person_id (person-reid's), else its track_id.
//
// The frames are held until the clip ends (the trajectory is smoothed
// over whole shots and the canvas sized from the clip): booked as
// `face-track:<id>`, revised as they come, released at the end.
//
//   iport0  frames     planar u8 RGB [3, H, W], every frame
//   iport1  poses      a vpipe.pose/1 record a frame, in step
//   iport2  shots      optional: shot-detect's beats -- the cuts
//   oport0  crops      u8 [3, canvas_h, canvas_w] a kept frame, the
//                      source frame's sideband with `frame` (its index)
//   oport1  transform  one vpipe.face-crop/1 record (below), before the
//                      crops
//   oport2  strength   f32 [kept frames]: how hard a refine works each
//                      crop, by its face's size (face::strength) --
//                      generate-video's frame_strength
//
// THE TRANSFORM RECORD:
//   {format: "vpipe.face-crop/1", src_width, src_height, canvas_width,
//    canvas_height, frames (kept), source_frames, subject (-1: by
//    continuity), crop_factor,
//    per kept frame: source [frame], boxes [[x, y, w, h]] (source
//    pixels), face_rect [[x, y, w, h]] (canvas pixels), weights [0..1],
//    detected [bool], absent [bool];
//    segments [[a, b]] (shots, in kept indices)}
class FaceTrackStage final : public TypedStage<FaceTrackStage>
{
public:
  static constexpr const char* kTypeName = "face-track";

  FaceTrackStage(const SessionContextIntf* session, std::string id,
                 std::vector<InEdge> iports, FlexData config);
  ~FaceTrackStage() override = default;

  Job process(RuntimeContext& ctx) override;
  const StageSpec& spec() const noexcept override;
  void reset_run_state() override;
  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  // What Apple Vision's face detector holds on the heap and in the
  // footprint beyond the frame copy: ~13 MB from its first call (its
  // model, kept for the process) and ~2 MB a call, whatever the frame's
  // size (MEASURED at 720p and 4K, face_track.the_face_detector_finds_
  // the_face).
  static constexpr std::uint64_t kDetectorBytes = 20ull << 20;

  // What `frames` frames of w x h hold, with the crops of a cw x ch
  // canvas and the plan; with the face detector on, its BGRA copy of a
  // frame and kDetectorBytes.
  static std::uint64_t run_bytes(int w, int h, std::int64_t frames,
                                 int cw, int ch, bool detector = true);
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  const face::Params& params() const noexcept { return _p; }

  // A pose record's persons as candidates (exposed for tests).
  static std::vector<face::Candidate>
  candidates_of(const FlexData& record, double min_score);

  // The plan as a vpipe.face-crop/1 record, and back.
  static FlexData record_of(const face::Plan& plan);
  static bool plan_of(const FlexData& record, face::Plan* out,
                      std::string* why);

private:
  std::string scratch_label_() const;
  void revise_scratch_(std::uint64_t bytes);
  void detect_(const std::vector<std::uint8_t>& frame,
               std::vector<face::Candidate>* cands, bool poses);
  Job finish_(RuntimeContext& ctx);

  face::Params _p;
  face::StrengthParams _sp;
  double _min_score = 0.3;
  // Apple Vision's face detector: 0 off, 1 auto (where the pose record
  // has no face), 2 always (its boxes in place of the keypoints').
  int _detector = 1;
  double _detector_min = 0.5;
  std::int64_t _det_run = 0, _det_faces = 0, _det_joined = 0;
  bool _warned_detector = false;
  int _w = 0, _h = 0;
  std::vector<std::vector<std::uint8_t>> _frames;  // packed [3, H, W]
  std::vector<FlexData> _sidebands;
  face::Observations _obs;
  std::uint64_t _scratch_stated = 0;
  std::int64_t _stated_frames = 0;
  bool _warned_shape = false;
  bool _warned_pose = false;
};

}  // namespace vpipe

#endif
