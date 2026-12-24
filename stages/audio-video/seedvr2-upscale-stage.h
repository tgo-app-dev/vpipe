#ifndef VPIPE_STAGES_AUDIO_VIDEO_SEEDVR2_UPSCALE_STAGE_H
#define VPIPE_STAGES_AUDIO_VIDEO_SEEDVR2_UPSCALE_STAGE_H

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

class TensorBeatPayload;
namespace genai { class Seedvr2Stream; }

// IMAGE AND VIDEO RESTORATION AND UPSCALING by SeedVR2 (ByteDance-Seed,
// Apache-2.0), as ComfyUI's SeedVR2 workflow runs it from Comfy-Org/SeedVR2
// (the 3B or 7B one-step DiT, fp16 or int8 ConvRot, and its causal video
// VAE; generative-models/seedvr2/): each frame resized by `scale` (Pillow's
// Lanczos, as ComfyUI's "scale by multiplier"), then the clip encoded,
// restored in ONE step a chunk of latents at a time, decoded and cut back.
// The model does not enlarge anything itself: it restores the resized
// frames, so the output is the resize's size (even sides).
//
//   iport0  frames  TensorBeatPayload planar RGB [3, H, W]: u8, or f32 /
//                   f16 in 0..1. `mode` video: every beat a frame of one
//                   clip, one size; `mode` pictures: every beat a picture
//                   of its own, restored alone.
//   oport0  frames  planar RGB [3, H', W'] (u8, or f32 in 0..1 by
//                   `output_dtype`), one for each in, in order, each
//                   carrying its input's sideband.
//
// A video STREAMS: frames are encoded as they come (the VAE is causal), a
// chunk of `chunk_frames` restored once its latents are in, its frames
// decoded and handed on -- so the stage holds a chunk's latents and the
// frames waiting for the next chunk, not the clip.
//
// Memory: the DiT's weights (3B fp16 6.4 GB, int8 3.3; 7B 15.4 / 7.8) and
// the VAE's 0.5, claimed at what they hold; a chunk's working set booked
// at the output size given (output_width / output_height, else 3840 x
// 2160), revised at the first frame. A frame size whose run cannot fit
// the GPU's working set is refused at the first frame.
class Seedvr2UpscaleStage final : public TypedStage<Seedvr2UpscaleStage> {
public:
  static constexpr const char* kTypeName = "seedvr2-upscale";

  Seedvr2UpscaleStage(const SessionContextIntf* session, std::string id,
                      std::vector<InEdge> iports, FlexData config);
  ~Seedvr2UpscaleStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  const StageSpec& spec() const noexcept override;

  // The checkpoint files `hf_dir` / `variant` / `dit_format` name.
  struct Files {
    std::string dit, vae;
  };
  static bool resolve_files(const std::string& dir, const std::string& variant,
                            const std::string& format, Files* out,
                            std::string* err);
  // The output size of an h x w frame at `scale` (Python's round), or the
  // size given.
  static void output_size(int h, int w, double scale, int out_w, int out_h,
                          int* oh, int* ow);
  // Test-only.
  std::uint64_t emitted() const noexcept { return _emitted; }
  int loads() const noexcept { return _loads; }
  // The DiT's blocks kept by residency, at the last holding correction.
  std::uint64_t kept_bytes() const noexcept { return _kept_bytes; }
  int chunk_latents_run() const noexcept { return _cl; }

private:
  struct Model;
  struct Plan;
  bool plan_(Plan* out, std::string* err = nullptr) const;
  std::string scratch_label_() const;
  std::string ane_label_() const;
  void book_ane_();
  int plan_tokens_(const Plan& p) const;
  std::uint64_t run_bytes_(const Plan& p, int h, int w, int frames,
                           int tile, int cl) const;
  void shape_(const Plan& p, int h, int w, int* tile, int* cl) const;
  bool load_();
  void release_();
  bool start_stream_(int h, int w);
  Job drain_(RuntimeContext& ctx);
  void meter_(const genai::Seedvr2Stream& st);
  void correct_holding_();
  bool frame_in_(const TensorBeatPayload& tb, std::vector<float>* out,
                 int* oh, int* ow);

  std::string _hf_dir, _variant, _format;
  double _scale = 2.0;
  int _out_w = 0, _out_h = 0;
  bool _pictures = false;
  int _chunk_frames = 0;
  int _overlap = 0;
  int _vae_tile = 0;              // 0 auto, -1 whole, else pixels
  int _tile = 0;                  // the run's
  std::uint64_t _seed = 959948902156062ull;
  int _color = 0;                 // 0 none, 1 wavelet, 2 adain
  std::string _out_dtype = "auto";
  int _i8_tier = -1;
  bool _sage_attn = false, _sage_pv8 = false, _autotune = true;
  bool _ane_ffn = false, _ane_qkv = false, _ane_int8 = false,
       _ane_int8_plain = false;
  float _ane_rows = 0.0f;
  bool _ane_booked = false;

  std::unique_ptr<Model> _m;
  int _loads = 0;
  std::uint64_t _kept_bytes = 0;
  int _cl = 0;
  std::vector<std::pair<std::int64_t, FlexData>> _sb;
  std::uint64_t _emitted = 0;
  std::uint64_t _scratch_stated = 0;
  bool _f32_out = false;
  bool _warned_shape = false;
  // A stop heard: nothing more pushed or finished (each costs a VAE
  // encode); what was made is still handed out.
  bool _stopped = false;
  int _in_h = 0, _in_w = 0;
};

}  // namespace vpipe

#endif
