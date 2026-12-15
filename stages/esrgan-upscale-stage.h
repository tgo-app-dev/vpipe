#ifndef VPIPE_STAGES_ESRGAN_UPSCALE_STAGE_H
#define VPIPE_STAGES_ESRGAN_UPSCALE_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// Picture in, picture out, by an RRDB ESRGAN (Kim2091/UltraSharp and any
// checkpoint of that nearest-neighbour layout). The scale is the
// checkpoint's (UltraSharp is 4). Tiles of `tile` input pixels, blended
// across `overlap`. Not generate-image: there is no prompt and no step.
//
//   iport0  image   planar RGB [3, H, W] or RGBA [4, H, W] over white,
//                   u8, or f16 / f32 in [0, 1]
//   oport0  image   planar RGB [3, sH, sW], clamped to [0, 1]
//
// sage_attn and sage_pv8 are accepted and do nothing: this network has
// no QK or P*V. i8_gemm is the conv GEMMs, on the matrix cores only.
class EsrganUpscaleStage final : public TypedStage<EsrganUpscaleStage> {
 public:
  static constexpr const char* kTypeName = "esrgan-upscale";

  EsrganUpscaleStage(const SessionContextIntf* session, std::string id,
                     std::vector<InEdge> iports, FlexData config);
  ~EsrganUpscaleStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  const StageSpec& spec() const noexcept override;

  int loads() const noexcept { return _loads; }
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  // A picture's host canvas at h x w in: the input as f32, the
  // accumulator, the blend weights, the output beat and one window in
  // and out -- what the stage books beside its GPU scratch.
  static std::uint64_t host_bytes(int h, int w, int scale, int tile,
                                  bool f32_out);

 private:
  struct Model;

  std::string file_() const;
  std::string scratch_label_() const;
  bool load_();
  void release_();
  void revise_scratch_(int h, int w, bool f32_out);
  bool fits_(int h, int w, bool f32_out, std::string* why);

  std::string _hf_dir;
  int _tile = 128;
  int _overlap = 16;
  std::string _out_dtype = "auto";
  int _i8_tier = -1;
  bool _sage_attn = false;
  bool _sage_pv8 = false;
  bool _autotune = true;

  std::unique_ptr<Model> _m;
  int _loads = 0;
  std::uint64_t _scratch_stated = 0;
  bool _warned_shape = false;
};

}  // namespace vpipe

#endif
