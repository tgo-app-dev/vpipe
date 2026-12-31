#ifndef VPIPE_STAGES_VISION_SEGMENT_STAGE_H
#define VPIPE_STAGES_VISION_SEGMENT_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/segment-family.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// SEGMENTATION: a picture in, the masks of what is in it out -- one plane
// an object, at the picture's size -- on the GPU. The stage is the TASK's;
// the model is a family's (stages/vision/segment-family.h), chosen by
// `hf_dir`.
//
// FAMILIES. Sapiens 2 matting (facebook/sapiens2-matting-1b;
// generative-models/sapiens2/): the people in the picture as ONE soft
// alpha matte and their foreground colour, premultiplied by it.
//
//   iport0  image       planar RGB [3, H, W] (RGBA: its colour planes),
//                       u8, or f16 / f32 in [0, 1]
//   oport0  masks       [N, H, W], one plane an object: f32 in [0, 1]
//                       (`output` probability) or u8 0 / 255 (binary, cut
//                       at `mask_threshold`). N = 0 is a picture with
//                       nothing found. Sideband: segments (as oport4's)
//   oport1  mask        [1, H, W]: every mask's union (each pixel's
//                       largest), as oport0's dtype -- create-mask's
//                       convention, for the masked-edit and inpaint graphs
//   oport2  foreground  [3, H, W]: the objects' colour premultiplied by
//                       the union (a matting family's own foreground
//                       colour where it makes one), `color_dtype` u8 or f32
//   oport3  rgba        [4, H, W]: the straight colour and the union as
//                       alpha -- a cut-out (sideband alpha_mode
//                       "straight"), `color_dtype`
//   oport4  segments    FlexData 'vpipe.segments/1' {frame_width,
//                       frame_height, family, soft, segments: [{index,
//                       label, score, x1, y1, x2, y2, area}], sideband}
class SegmentStage final : public TypedStage<SegmentStage> {
public:
  static constexpr const char* kTypeName = "segment";

  SegmentStage(const SessionContextIntf* session, std::string id,
               std::vector<InEdge> iports, FlexData config);
  ~SegmentStage() override;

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
  enum class Output { kAuto, kProbability, kBinary };

  std::string path_() const;
  std::string scratch_label_() const;
  bool plan_(segment::Plan* out, std::string* err) const;
  segment::Accel accel_() const;
  bool load_();
  void release_();
  void revise_scratch_(int h, int w);
  bool fits_(int h, int w, std::string* why);
  void report_run_();

  std::string _hf_dir;
  segment::Query _query;
  Output _output = Output::kAuto;
  float _mask_threshold = 0.5f;
  bool _color_f32 = false;
  int _i8_tier = -1;
  bool _sage_attn = false, _sage_pv8 = false, _autotune = true;
  bool _ane_ffn = false, _ane_qkv = false, _ane_int8 = false;
  bool _ane_int8_plain = false;
  float _ane_rows = 0.0f;
  bool _ane_denied = false;   // asked, but not granted (or no tier)
  bool _ane_booked = false;   // its claim revised to what it built
  std::string ane_label_() const;
  void book_ane_();

  const segment::Family* _family = nullptr;
  std::unique_ptr<segment::Runner> _runner;
  std::vector<std::string> _held;
  int _loads = 0;
  std::uint64_t _emitted = 0;
  double _run_s = 0.0;
  std::uint64_t _run_flops0 = 0;
  std::uint64_t _scratch_stated = 0;
  int _stated_h = 0, _stated_w = 0;
  bool _warned_shape = false;
  bool _warned_prompt = false;
  // The tracker: the config's objects, whether a video has been prompted,
  // the ids it has seen (max_instances caps them).
  std::vector<segment::ObjectPrompt> _objects;
  bool _video_prompted = false;
  std::vector<int> _video_ids;
  std::string _video_prompt;    // a video tracked by its prompt
  int _video_mode = 0;          // 0 undecided, 1 objects, 2 the prompt
  bool _warned_text_sb = false;
};

}  // namespace vpipe

#endif
