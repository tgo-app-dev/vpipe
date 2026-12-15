#ifndef VPIPE_STAGES_KANDINSKY_IMAGE_SR_STAGE_H
#define VPIPE_STAGES_KANDINSKY_IMAGE_SR_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// IMAGE RESTORATION AND UPSCALING by Kandinsky ImageSR 2.0 (kandinskylab/
// Kandinsky-ImageSR-2.0; generative-models/kandinsky-sr/): a picture in,
// the same picture enhanced at its own size (x1) or upscaled x2 / x4 out,
// one beat for one beat.
//
// The model is a ONE-STEP 4B Kandinsky 5 DiT over FLUX.1's VAE latent, and
// the stage runs the reference pipeline whole: the picture cut into
// overlapping tiles of 1024 / factor px, each tile bicubic-upsampled to
// 1024, encoded, moved one step by the transformer at the chosen
// "creativity" (a baked timestep: how far the model may depart from the
// picture), decoded, and the tiles blended back under Hanning windows. No
// prompt, no noise, no seed: the same picture and settings give the same
// output. Not generate-image: the tiling is in pixels, with the VAE inside
// each tile, and there is no conditioning to drive a generation.
//
//   iport0  image   TensorBeatPayload, planar RGB [3, H, W] (RGBA [4, H, W]
//                   is composited over white), u8, or f16 / f32 in [0, 1]
//                   -- load-image's. Any size: a picture smaller than one
//                   tile is padded and cut back.
//   oport0  image   planar RGB [3, sH, sW] (s the factor): u8, or f32 in
//                   [0, 1] (`output_dtype`), the input's sideband carried
//                   over.
//
// Acceleration (opt-in). On the matrix cores (an M5): `i8_gemm` /
// `i8_gemm_tier` run the blocks' projections on the int8 tiers,
// `sage_attn` / `sage_pv8` the attention's products in int8. On the
// Neural Engine (an M4's lever): `ane_ffn` splits each block's feed-
// forward by rows with the GPU, `ane_qkv` its q / k / v too, `ane_int8`
// runs the q / k / v module in int8 -- one CoreML claim for both
// modules, granted at load.
//
// Memory: 7.9 GB of transformer weights (bf16) and the VAE, both loaded at
// launch and given back at the end of the stream; beside them one tile's
// working set (the VAE's at 1024 px dominates it) and the picture being
// assembled -- 16 bytes an output pixel (a 4096 x 4096 picture: 268 MB).
// Booked at launch for a 1024 x 1024 input at the factor, revised to each
// picture's size before it is assembled.
class KandinskyImageSrStage final
    : public TypedStage<KandinskyImageSrStage> {
public:
  static constexpr const char* kTypeName = "kandinsky-image-sr";

  KandinskyImageSrStage(const SessionContextIntf* session, std::string id,
                        std::vector<InEdge> iports, FlexData config);
  ~KandinskyImageSrStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  const StageSpec& spec() const noexcept override;

  // Test-only.
  int loads() const noexcept { return _loads; }
  std::uint64_t emitted() const noexcept { return _emitted; }
  // The timestep the run takes (after load), and the scratch it last
  // stated.
  float timestep() const noexcept { return _t; }
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }

private:
  struct Model;
  struct Configs;

  // The bundle `hf_dir` names, its model_index.json, the transformer's
  // config at the acceleration this GPU takes, and the timestep the
  // settings pick. False + *err for a bundle that cannot run them.
  bool configs_(Configs* out, std::string* err = nullptr) const;
  std::string scratch_label_() const;
  std::string ane_label_() const;
  // The ANE modules' booking set to what they hold, once the first picture
  // has built them (or declined).
  void book_ane_();
  // What one picture of h x w holds beside the weights, its output beat
  // f32 or u8.
  std::uint64_t run_bytes_(const Configs& c, int h, int w,
                           bool f32_out) const;
  // ...at a launch, when the input's dtype is not yet known: the beat f32
  // unless `output_dtype` says u8.
  std::uint64_t plan_bytes_(const Configs& c) const;
  bool load_();
  bool load_deferred_();
  void release_();
  void revise_scratch_(int h, int w, bool f32_out);

  std::string _hf_dir;
  int _factor = 4;
  int _creativity = 4;
  float _timestep = 0.0f;        // asked: 0 by creativity
  float _overlap = 0.25f;
  std::string _out_dtype = "auto";
  int _i8_tier = -1;             // asked: -1 off, 0 accurate .. 3
  int _vae_i8_tier = -1;         // the VAE decoder's (vae_i8_gemm), alike
  bool _sage_attn = false;
  bool _sage_pv8 = false;
  bool _autotune = true;
  // `defer_load`: loaded at the first picture, booked in the condition
  // phase.
  bool _defer_load = false;
  // `defer_load`: the files the plan booked, so a load that fails -- its
  // files gone by then too -- still gives the bookings back.
  std::string _booked_dit, _booked_vae;
  bool _ane_ffn = false;
  bool _ane_qkv = false;          // with _ane_ffn
  bool _ane_int8 = false;         // with _ane_ffn
  bool _ane_int8_plain = false;
  float _ane_rows = 0.0f;
  bool _ane_booked = false;

  std::unique_ptr<Model> _m;
  int _loads = 0;
  float _t = 0.0f;
  std::uint64_t _emitted = 0;
  std::uint64_t _scratch_stated = 0;
  bool _warned_shape = false;
};

}  // namespace vpipe

#endif
