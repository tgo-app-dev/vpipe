#ifndef VPIPE_STAGES_VISION_NORMAL_ESTIMATE_STAGE_H
#define VPIPE_STAGES_VISION_NORMAL_ESTIMATE_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/normal-family.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// SURFACE NORMALS: a picture in, each pixel's surface normal out -- a
// unit (x, y, z) in the camera's frame -- at the picture's size, on the
// GPU. The stage is the TASK's; the model is a family's
// (stages/vision/normal-family.h), chosen by `hf_dir`.
//
// FAMILIES. Sapiens 2 normal (facebook/sapiens2-normal-{0.4b,0.8b,1b,5b};
// generative-models/sapiens2/): the picture resized into 1024 x 768
// keeping its aspect and padded, a ViT and a head upsampling to the full
// 1024 x 768, the normals cut back and resized to the picture.
//
//   iport0  image    planar RGB [3, H, W] (RGBA: its colour planes), u8,
//                    or f16 / f32 in [0, 1]
//   iport1  mask     OPTIONAL, a foreground mask a picture: [H, W] or
//                    [C, H, W] (its first plane), u8 / f16 / f32, a pixel
//                    foreground where it is above 0 (the release's demo
//                    takes a body-part segmentation this way); at another
//                    size it is resized to the picture (nearest). The
//                    colour picture's background is `background`; the
//                    normals keep every pixel
//   oport0  normals  f32 [3, H, W]: x right, y up, z toward the camera
//                    (sideband: normal_frame "camera")
//   oport1  color    u8 [3, H, W]: (n + 1) / 2 * 255 truncated, x red, y
//                    green, z blue -- the release's visualization
class NormalEstimateStage final : public TypedStage<NormalEstimateStage> {
public:
  static constexpr const char* kTypeName = "normal-estimate";

  NormalEstimateStage(const SessionContextIntf* session, std::string id,
                      std::vector<InEdge> iports, FlexData config);
  ~NormalEstimateStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  const StageSpec& spec() const noexcept override;

  // Test-only.
  int loads() const noexcept { return _loads; }
  std::uint64_t emitted() const noexcept { return _emitted; }
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  // What a picture of h x w holds beside the weights (the family's run
  // and the stage's own copies and outputs).
  std::uint64_t run_bytes(int h, int w) const;

private:
  std::string path_() const;
  std::string scratch_label_() const;
  bool plan_(normal::Plan* out, std::string* err) const;
  normal::Accel accel_() const;
  bool load_();
  void release_();
  void revise_scratch_(int h, int w);
  bool fits_(int h, int w, std::string* why);
  void report_run_();

  std::string _hf_dir;
  bool _bg_picture = false;   // `background` "picture" (else black)
  int _i8_tier = -1;
  bool _sage_attn = false, _sage_pv8 = false, _autotune = true;

  const normal::Family* _family = nullptr;
  std::unique_ptr<normal::Runner> _runner;
  std::vector<std::string> _held;
  int _loads = 0;
  std::uint64_t _emitted = 0;
  double _run_s = 0.0;
  std::uint64_t _run_flops0 = 0;
  std::uint64_t _scratch_stated = 0;
  int _stated_h = 0, _stated_w = 0;
  bool _warned_shape = false, _warned_mask = false;
};

}  // namespace vpipe

#endif
