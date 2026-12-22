#ifndef VPIPE_STAGES_GAUSSIANS_GENERATE_GAUSSIANS_STAGE_H
#define VPIPE_STAGES_GAUSSIANS_GENERATE_GAUSSIANS_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/gaussians/gaussians-family.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// 3-D GAUSSIANS FROM PICTURES: one or more views in, a cloud of 3-D
// Gaussians (vpipe.gaussians/1, glTF's frame) out, on the GPU. The stage
// is the TASK's; the model is a family's (stages/gaussians/
// gaussians-family.h), chosen by `hf_dir` and configured by that family's
// model-config source on the model_config iport, as pose-estimate,
// depth-estimate and generate-image take theirs.
//
// FAMILIES. TripoSplat (VAST-AI/TripoSplat; generative-models/triposplat/;
// `triposplat-model-config`): ONE cut-out picture of an object to a
// sampled cloud of 32,768 .. 262,144 Gaussians, its unseen sides
// generated. Depth Anything 3 (depth-anything/DA3-GIANT-1.1, DA3-GIANT;
// generative-models/depth-anything-3/; `depth-anything-3-model-config`):
// N views of a scene, with or without their cameras, to one Gaussian a
// pixel of each view, in the world of the cameras it estimated (oport1;
// with cameras given, theirs, scaled to their units).
//
//   iport0  image    a picture, planar [C, H, W] (C 3 or 4; RGBA's alpha
//                    cuts the object out), or several views [V, C, H, W];
//                    u8, or f16 / f32 in [0, 1]
//   iport1  mask     OPTIONAL: the object's mask beside an RGB picture,
//                    [1, H, W] / [H, W] (or [V, 1, H, W]), u8 or f16 / f32
//                    in [0, 1] -- create-mask's, a matting model's; it
//                    becomes the picture's alpha
//   iport2  cameras  OPTIONAL: vpipe.cameras/1 {views: [{width, height,
//                    intrinsics [9], extrinsics [16]}]}, OpenCV's
//                    conventions, for a family that reads them
//   iport3  model_config  OPTIONAL: the family's model-config source.
//                    Load-time, as pose-estimate's
//   oport0  gaussians  vpipe.gaussians/1 (a TensorListPayload)
//   oport1  cameras    vpipe.cameras/1: the cameras the model used or
//                    estimated (an empty `views` where it says none)
//   oport2  prepared   u8 [3, h, w] (or [V, 3, h, w]): what the model
//                    looked at -- TripoSplat's crop on black
class GenerateGaussiansStage final
  : public TypedStage<GenerateGaussiansStage> {
public:
  static constexpr const char* kTypeName = "generate-gaussians";

  GenerateGaussiansStage(const SessionContextIntf* session, std::string id,
                         std::vector<InEdge> iports, FlexData config);
  ~GenerateGaussiansStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;
  void apply_constant(unsigned iport, const FlexData& beat) override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  const StageSpec& spec() const noexcept override;

  // Test-only.
  int loads() const noexcept { return _loads; }
  std::uint64_t emitted() const noexcept { return _emitted; }
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  // What `views` pictures of h x w hold beside the weights: the family's
  // run and the stage's own copies and outputs.
  std::uint64_t run_bytes(int views, int h, int w) const;

private:
  std::string path_() const;
  std::string scratch_label_() const;
  bool plan_(gaussians::Plan* out, std::string* err) const;
  gaussians::Accel accel_() const;
  FlexData cfg_() const;
  bool load_();
  void release_();
  void revise_scratch_(int views, int h, int w);
  bool fits_(int views, int h, int w, std::string* why);
  void take_model_config_(const FlexData& beat);
  Job drain_model_config_(RuntimeContext& ctx);

  std::string _hf_dir;
  std::uint64_t _seed = 42;
  std::string _seed_sequence = "increment";
  int _i8_tier = -1;
  bool _sage_attn = false, _sage_pv8 = false, _autotune = true;

  FlexData _model_cfg, _model_cfg_launch;
  bool _cfg_constant = false, _cfg_taken = false, _cfg_warned = false;
  std::string _p_err, _p_note;

  const gaussians::Family* _family = nullptr;
  std::unique_ptr<gaussians::Runner> _runner;
  std::vector<std::string> _held;
  int _loads = 0;
  std::uint64_t _emitted = 0, _generation = 0;
  std::uint64_t _scratch_stated = 0;
  int _stated_v = 0, _stated_h = 0, _stated_w = 0;
  bool _warned_shape = false, _warned_cams = false;
};

}  // namespace vpipe

#endif
