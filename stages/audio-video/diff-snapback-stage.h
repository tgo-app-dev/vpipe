#ifndef VPIPE_STAGES_DIFF_SNAPBACK_STAGE_H
#define VPIPE_STAGES_DIFF_SNAPBACK_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/audio-video/diff-snapback.h"
#include "stages/generation-input.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

struct TensorBeat;

// Restores the pixels an edit did not change from the picture it edited
// (stages/audio-video/diff-snapback.h has the rule: Ideogram 4.6's
// `diff_snapback`, in its own OpenCV / numpy / Pillow arithmetic).
//
// iport 0 `image`: the edited picture, planar RGB [3, H, W] -- U8, or
//   F16 / F32 in 0..1 (rounded to 8 bits: the rule is an 8-bit one).
//   It is the clock: one picture out for every picture in.
// iport 1 `reference`: the picture the edit started from, [3, h, w] at
//   any size (U8 / F16 / F32 as above; an alpha channel not read).
// iport 2 `mask`: OPTIONAL, pixels the edit was asked to change whatever
//   the difference says -- create-mask's [1, h, w] / [h, w] (U8, or F32
//   coverage), or an RGB / RGBA picture read as its luma; over 127 is in.
// iport 3 `change_reference`: OPTIONAL, what the difference is measured
//   against in place of `reference` (the composite still takes
//   `reference`'s pixels) -- e.g. the reference through the codec.
// oport 0 `image`: the composite, U8 [3, H, W], the input's sideband.
//   A picture passed on unchanged keeps its shape; a float one is
//   rounded to U8 RGB on the way, so the port carries one format.
//
// The side inputs pair with pictures by the generation rule
// (stages/generation-input.h): one beat then the end of stream is every
// picture's; several, one a generation. A batch's later pictures
// (sideband batch_index > 0) share their generation's. A picture with
// no reference, a stopped batch picture, a content refusal, or a
// picture of another size than its reference under `size_rule:
// same_size` (the reference pipeline's rule) goes out unchanged; `fit`
// resizes such a reference to the picture first. A side input that runs
// out does not end the run: the pictures after it go out unchanged.
class DiffSnapbackStage final : public TypedStage<DiffSnapbackStage> {
public:
  static constexpr const char* kTypeName = "diff-snapback";

  DiffSnapbackStage(const SessionContextIntf* session,
                    std::string               id,
                    std::vector<InEdge>       iports,
                    FlexData                  config);

  const StageSpec& spec() const noexcept override;

  Job process(RuntimeContext& ctx) override;

  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  // A picture or mask as planar 8-bit: U8 read where it lies (the beat
  // kept), F16 / F32 0..1 rounded into a copy of its own.
  struct Plane {
    std::vector<std::uint8_t>        owned;
    std::unique_ptr<BeatPayloadIntf> beat;
    const std::uint8_t* px = nullptr;
    int c = 0, h = 0, w = 0;
    bool ok() const noexcept { return px != nullptr; }
  };
  // `mask` takes [h, w] and [1..4, h, w] (two channels: the first, as
  // Pillow's "LA" -> "L"); a picture [3 | 4, h, w], its first three
  // channels. False, and `out` empty, for anything else.
  static bool read_plane(std::unique_ptr<BeatPayloadIntf> beat, bool mask,
                         Plane* out);

  // One picture: the reference, mask and change reference fitted to the
  // picture as diff_snapback fits them (Pillow's LANCZOS; "L", NEAREST),
  // then the rule; the composite into `res` [3, h, w]. `mask` and
  // `cref` may be null.
  static snapback::Summary snap(const Plane& image, const Plane& ref,
                                const Plane* mask, const Plane* cref,
                                const snapback::Params& p,
                                std::uint8_t* res);

  // What the stage holds on the host for one picture, its side inputs
  // held for the run included: every copy read_plane made (the picture's
  // and each side's), the fitted planes, the composite, and the most of
  // Pillow's resize intermediates or the rule's working set
  // (snapback::work_bytes). The beats it reads in place are their
  // producers'. A dimension of 0 is an input not given.
  struct Dims {
    int c = 0, h = 0, w = 0;
    bool owned = false;   // read_plane converted it
  };
  static std::size_t picture_bytes(int w, int h, bool image_owned,
                                   const Dims& ref, const Dims& mask,
                                   const Dims& cref,
                                   const snapback::Params& p);

private:
  std::string scratch_label_() const;
  void revise_scratch_(std::size_t bytes);

  snapback::Params _p;
  bool             _same_size = true;

  GenerationInput _in[4];           // [1..3] used
  Plane           _side[4];         // [1..3] used
  bool            _ended[4] = {};   // a consumed side input ran out
  bool            _warned[4] = {};  // said once a run
  std::size_t     _scratch_stated = 0;
};

}  // namespace vpipe

#endif
