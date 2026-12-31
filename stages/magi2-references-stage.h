#ifndef VPIPE_STAGES_MAGI2_REFERENCES_STAGE_H
#define VPIPE_STAGES_MAGI2_REFERENCES_STAGE_H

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

class FFmpegLibraries;

// MAGI-2's REFERENCES (R2V): the pictures, clips and soundtracks a prompt
// names, prepared and encoded as the release does
// (generative-models/magi2/magi2-references.h) for the two consumers that
// read them:
//
//   * the text encoder sees every group in order -- the prompt goes on
//     with the groups beside it ({text, references}), and the
//     diffusion-conditioner presents them to Qwen3.5's vision tower;
//   * the DiT sees their latents -- a picture's and a clip's Wan2.2
//     latents f32 [48, t, h, w], a soundtrack's EAR latents f32 [n, 64] --
//     as a list for generate-video's `references` port, each item's
//     `reference_kind` (image / video / audio) and a clip's own track its
//     clip's index (`reference_parent`).
//
// The groups are the config's `references`, or a prompt object's own
// `references` (which wins): a JSON list of {"image_path"} | {"video_path"
// [, "audio_path"]} | {"audio_path"}. No groups: the prompt and an empty
// list go on (a plain text-to-video clip).
//
//   iport0  prompt      a string or {text, references}
//   oport0  prompt      {text, references} for the conditioner
//   oport1  references  the latents, for generate-video
class Magi2ReferencesStage final : public TypedStage<Magi2ReferencesStage> {
 public:
  static constexpr const char* kTypeName = "magi2-references";

  Magi2ReferencesStage(const SessionContextIntf* session, std::string id,
                       std::vector<InEdge> iports, FlexData config);
  ~Magi2ReferencesStage() override;

  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  const StageSpec& spec() const noexcept override;

  // What encoding these groups holds at most beside the weights: the
  // widest reference's working set (its prepared pixels or samples and
  // its encoder's scratch) and every latent it hands on. The groups'
  // media are probed for their sizes; a group that cannot be probed is
  // booked at the limits.
  static std::uint64_t run_bytes(const FFmpegLibraries* libs,
                                 const FlexData& groups);
  // The DiT's rows the CONFIG's groups make (generate-video's plan asks:
  // a launch books its denoise with them, before any beat says). False
  // when the config names none or they do not parse; a prompt object's
  // own groups are known only at its beat (generate-video re-books the
  // denoise then).
  bool planned_rows(int* video_rows, int* audio_rows) const;
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  int loads() const noexcept { return _loads; }

 private:
  struct Models;
  struct Paths {
    std::string wan_vae, ear, stats;
  };

  bool paths_(Paths* p, std::string* err) const;
  bool load_(bool audio);
  void release_();
  std::string scratch_label_() const;
  std::string weights_label_() const;

  std::string _hf_dir;
  FlexData _groups;              // the config's
  std::unique_ptr<Models> _m;
  std::uint64_t _scratch_stated = 0;
  int _loads = 0;
};

}  // namespace vpipe

#endif
