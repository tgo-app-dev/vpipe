#ifndef VPIPE_STAGES_VISION_FACE_STITCH_STAGE_H
#define VPIPE_STAGES_VISION_FACE_STITCH_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/face-stitch.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {

// FACE STITCH: the refined face crops back into their clip, through the
// transform face-track wrote (face-stitch.h has the rules) -- the second
// half of ComfyUI-H3-FaceRefine's chain.
//
// The ORIGINAL frames are read to their end first and held (booked as
// `face-stitch:<id>`): the crops cannot arrive until face-track has seen
// the whole clip and a refine has run, and a graph usually feeds both
// stages from one decoder, which must not wait on either. Then the
// transform, then the crops in order. Every source frame goes out, a
// kept one composited, the others as they came.
//
//   iport0  frames     the clip's frames, planar u8 RGB [3, H, W]
//   iport1  refined    a refined crop a kept frame, u8 [3, ch, cw] (the
//                      refine's decode; a beat past the transform's
//                      count is dropped)
//   iport2  transform  face-track's vpipe.face-crop/1 record
//   iport3  masks      OPTIONAL a paste mask a crop in canvas pixels
//                      (segment's SAM 3 mask of the face on the INPUT
//                      crops), in place of paste_region
//   oport0  frames     every frame, u8 [3, H, W], its sideband carried
class FaceStitchStage final : public TypedStage<FaceStitchStage>
{
public:
  static constexpr const char* kTypeName = "face-stitch";

  FaceStitchStage(const SessionContextIntf* session, std::string id,
                  std::vector<InEdge> iports, FlexData config);
  ~FaceStitchStage() override = default;

  Job process(RuntimeContext& ctx) override;
  const StageSpec& spec() const noexcept override;
  void reset_run_state() override;
  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  // `frames` frames of w x h held, one composited in floats, a crop;
  // with masks given, `mask_window` masks and the crops waiting on them.
  static std::uint64_t run_bytes(int w, int h, std::int64_t frames,
                                 int cw, int ch, int mask_window = 0);
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }

private:
  std::string scratch_label_() const;
  int plan_mask_window_() const;
  void revise_scratch_(std::uint64_t bytes);
  void drop_();
  Job finish_(RuntimeContext& ctx);

  face::StitchParams _p;
  int _mask_smooth = 5;
  int _w = 0, _h = 0;
  std::vector<std::vector<std::uint8_t>> _frames;
  std::vector<FlexData> _sidebands;
  std::uint64_t _scratch_stated = 0;
  std::int64_t _stated_frames = 0;
  bool _warned_shape = false;
};

}  // namespace vpipe

#endif
