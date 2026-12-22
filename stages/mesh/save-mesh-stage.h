#ifndef VPIPE_STAGES_MESH_SAVE_MESH_STAGE_H
#define VPIPE_STAGES_MESH_SAVE_MESH_STAGE_H

#include "common/flex-data.h"
#include "pipeline/typed-stage.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {

// Sink: writes vpipe.mesh/1 beats (stages/mesh/mesh-format.h) as GLB
// files -- glTF 2.0, binary, one mesh a file, textures embedded.
//
//   iport0  mesh  a TensorListPayload in the mesh format.
//
// A mesh's arrays go into the file as they are (they are already in
// glTF's layout); a decoded texture is encoded (`texture_format`), an
// encoded one written as it came. A mesh with no normals gets them
// computed from its faces unless `compute_normals` is off.
class SaveMeshStage final : public TypedStage<SaveMeshStage> {
public:
  static constexpr const char* kTypeName = "save-mesh";

  SaveMeshStage(const SessionContextIntf* session,
                std::string               id,
                std::vector<InEdge>       iports,
                FlexData                  config);

  Job process(RuntimeContext& ctx) override;

  const StageSpec& spec() const noexcept override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  void reset_run_state() override;

  // What the launch books before a mesh is seen: a 1M-face mesh with two
  // 2048^2 textures, written.
  static constexpr std::uint64_t kPlanBytes = 256ull << 20;

  // Test accessor: files written so far, and the last one's path.
  int written() const noexcept { return _written; }
  const std::string& last_path() const noexcept { return _last; }

  // `path` numbered for beat n (from 1): "x.glb" -> "x-000001.glb".
  static std::string numbered_path(const std::string& path, int n);

private:
  std::string _path;
  bool        _numbered = false;
  std::string _texture_format = "png";
  double      _jpeg_quality = 0.9;
  bool        _compute_normals = true;
  int         _written = 0;
  std::uint64_t _scratch_stated = 0;
  bool          _revised = false;
  std::string label_() const;
  void revise_(std::uint64_t bytes);
  std::string _last;
};

}  // namespace vpipe

#endif  // VPIPE_STAGES_MESH_SAVE_MESH_STAGE_H
