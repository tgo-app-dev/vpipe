#ifndef VPIPE_STAGES_MESH_LOAD_MESH_STAGE_H
#define VPIPE_STAGES_MESH_LOAD_MESH_STAGE_H

#include "common/flex-data.h"
#include "pipeline/typed-stage.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {

// Source: reads glTF 2.0 files (.glb, or .gltf with its buffers) and
// emits each triangle primitive as one vpipe.mesh/1 beat
// (stages/mesh/mesh-format.h), node transforms applied.
//
//   iport0  trigger  optional: each beat reads the next file
//   oport0  mesh     one beat per primitive (or per file with `merge`)
//
// Textures stay ENCODED by default -- the file's PNG / JPEG bytes with a
// mime_type -- so load-mesh -> save-mesh writes them back untouched and
// nothing decodes a picture no stage reads; `decode_textures` turns them
// into planar U8 pictures for stages that work on pixels.
class LoadMeshStage final : public TypedStage<LoadMeshStage> {
public:
  static constexpr const char* kTypeName = "load-mesh";

  LoadMeshStage(const SessionContextIntf* session,
                std::string               id,
                std::vector<InEdge>       iports,
                FlexData                  config);

  Job process(RuntimeContext& ctx) override;

  const StageSpec& spec() const noexcept override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  void reset_run_state() override;

  // The most reading any one of the stage's files takes (gltf_read_bytes).
  std::uint64_t read_bytes() const;

private:
  std::vector<std::string> _paths;
  std::size_t              _next = 0;
  bool                     _decode = false;
  bool                     _merge = false;
  std::uint64_t            _scratch_stated = 0;
  bool                     _revised = false;
  std::string label_() const;
  void revise_(std::uint64_t bytes);
};

}  // namespace vpipe

#endif  // VPIPE_STAGES_MESH_LOAD_MESH_STAGE_H
