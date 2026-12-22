#ifndef VPIPE_STAGES_GAUSSIANS_SAVE_GAUSSIANS_STAGE_H
#define VPIPE_STAGES_GAUSSIANS_SAVE_GAUSSIANS_STAGE_H

#include "common/flex-data.h"
#include "pipeline/typed-stage.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {

// Sink: writes vpipe.gaussians/1 beats (stages/gaussians/
// gaussians-format.h) as files -- the 3DGS PLY (every 3DGS viewer and
// trainer reads it; SH of any degree) or antimatter15's .splat (32 bytes
// a Gaussian, the DC colour only), by the path's extension or `format`.
// A moving cloud (4-D) is baked at a time first, or written as a
// sequence of `frames` files.
//
//   iport0  gaussians  a TensorListPayload in the Gaussians format.
class SaveGaussiansStage final : public TypedStage<SaveGaussiansStage> {
public:
  static constexpr const char* kTypeName = "save-gaussians";

  SaveGaussiansStage(const SessionContextIntf* session, std::string id,
                     std::vector<InEdge> iports, FlexData config);

  Job process(RuntimeContext& ctx) override;
  const StageSpec& spec() const noexcept override;
  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  void reset_run_state() override;

  // Booked before a cloud is seen: 262,144 Gaussians of SH degree 0, the
  // cloud copied out and its file.
  static constexpr std::uint64_t kPlanBytes = 64ull << 20;
  // What writing `n` Gaussians of `degree` holds beside the beat: the
  // cloud copied out, its frame-converted copy, and the file's bytes.
  // A moving cloud (`temporal`) adds its motion's copy and a frame's
  // baked copy.
  static std::uint64_t write_bytes(std::int64_t n, int degree, bool ply,
                                   bool temporal = false);
  // `x.ply` -> `x-t007.ply` for frame 7 of a moving cloud's sequence.
  static std::string frame_path(const std::string& path, int frame);

  int written() const noexcept { return _written; }
  const std::string& last_path() const noexcept { return _last; }

private:
  std::string _path, _format;
  bool _numbered = false, _opencv = true;
  double _time = 0.0, _min_opacity = 0.004;
  int _frames = 1;
  int _written = 0;
  std::string _last;
  std::uint64_t _scratch_stated = 0;
  bool _revised = false;
  std::string label_() const;
  void revise_(std::uint64_t bytes);
};

}  // namespace vpipe

#endif
