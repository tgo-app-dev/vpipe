#ifndef VPIPE_STAGES_VISION_EDGE_DETECT_STAGE_H
#define VPIPE_STAGES_VISION_EDGE_DETECT_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/canny-gpu.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// EDGES: a picture in, its edge map out, one for one, by the method
// `method` names. The task stage; each method is an algorithm behind it,
// and the keys that only one method reads say so.
//
//   canny  OpenCV's cv2.Canny on the GPU (canny-gpu.h), BYTE-IDENTICAL to
//          it: Sobel (`aperture` 3 or 5), |dx| + |dy| or the L2 magnitude
//          (`l2_gradient`), non-maximum suppression, hysteresis between
//          `low_threshold` and `high_threshold`. `channels: color` (the
//          default) reads a colour picture as cv2.Canny does -- each pixel
//          the channel of largest gradient -- which is what ControlNet's
//          canny annotator hands its model; `luma` reads its luma by
//          OpenCV's cvtColor(RGB2GRAY) arithmetic.
//
//   iport0  image  planar [C, H, W] (C 1, 3 or 4 -- alpha unread) or
//                  [H, W]; u8, f16 or f32 in [0, 1]
//   oport0  edges  u8 [output_channels, H, W]: 255 on an edge (0 with
//                  `invert`), the picture's sideband carried
class EdgeDetectStage final : public TypedStage<EdgeDetectStage>
{
public:
  static constexpr const char* kTypeName = "edge-detect";

  EdgeDetectStage(const SessionContextIntf* session, std::string id,
                  std::vector<InEdge> iports, FlexData config);
  ~EdgeDetectStage() override = default;

  Job process(RuntimeContext& ctx) override;
  const StageSpec& spec() const noexcept override;
  void reset_run_state() override;
  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  // What a picture of this size holds while it is read: the GPU's
  // buffers, the picture as bytes where it arrived otherwise, the edges.
  std::uint64_t run_bytes(int c, int w, int h) const;
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  // The method's parameters as the stage read them.
  const edge::CannyParams& canny_params() const noexcept { return _canny; }

private:
  std::string scratch_label_() const;
  void revise_scratch_(int c, int w, int h);
  // Whether a picture's run fits what the GPU's working set and the RAM
  // have left (what this stage holds now counted as free); else `why`.
  bool fits_(int c, int w, int h, std::string* why);
  void release_();
  void report_run_();

  edge::CannyParams _canny;
  std::unique_ptr<edge::CannyGpu> _gpu;
  std::uint64_t _scratch_stated = 0;
  int _stated_c = 0, _stated_w = 0, _stated_h = 0;
  bool _warned_shape = false;
  // The run, for its last line: pictures and seconds.
  int _run_pictures = 0;
  double _run_s = 0.0;
};

}  // namespace vpipe

#endif
