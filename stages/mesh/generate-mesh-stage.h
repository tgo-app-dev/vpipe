#ifndef VPIPE_STAGES_MESH_GENERATE_MESH_STAGE_H
#define VPIPE_STAGES_MESH_GENERATE_MESH_STAGE_H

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

// GENERATE A MESH from a picture: an image-to-3D model makes one textured
// triangle mesh a picture, as vpipe.mesh/1 (stages/mesh/mesh-format.h --
// save-mesh writes it as a GLB).
//
// Families (`family`, auto by the checkpoint):
//   trellis2   microsoft/TRELLIS.2-4B (MIT) with its two companions,
//              microsoft/TRELLIS-image-large's sparse-structure decoder
//              and facebook/dinov3-vitl16-pretrain-lvd1689m (gated; the
//              DINOv3 license) -- generative-models/trellis2/.
//   pixal3d    TencentARC/Pixal3D (MIT): TRELLIS.2's cascade on POSED
//              VIEWS -- `views` names a transforms.json directory, the
//              image port is left unwired and the stage runs once on them
//              and ends; NAF's naf_release.pth (valeoai/NAF, Apache-2.0)
//              beside it (`naf`) -- generative-models/pixal3d/.
//
//   iport0  image   TensorBeatPayload: the object CUT OUT -- planar RGBA
//                   [4, H, W] (load-image `alpha: keep`), u8 or f16 / f32
//                   in [0, 1]; or RGB [3, H, W] with a mask on iport1.
//                   A picture with no transparency is refused: background
//                   removal is not part of this stage.
//   iport1  mask    optional, [1, H, W] or [H, W] (create-mask's): the
//                   alpha for an RGB picture, paired a beat for a beat.
//   iport2  text    RESERVED for text-to-3D families; no family takes a
//                   prompt yet, and a beat here is refused.
//   oport0  mesh    TensorListPayload, vpipe.mesh/1: positions, indices,
//                   and with `texture: vertex` per-vertex colours (linear,
//                   the base colour's alpha in A) and `_METALLIC` /
//                   `_ROUGHNESS` attributes. In glTF's frame (+Y up).
//
// Memory: the models load one at a time inside a picture and go after
// their step, so the stage books ONE arena -- weights included -- at what
// a picture holds at its largest: the decode of the last level's voxels
// (~1 KB each, ~340 a token of the 1024 stage) or a flow model beside the
// shape decoder -- or the finishing after it, on the host (orient,
// simplify, unwrap, bake, the output beat: finish_bytes), whichever is
// more. Booked at launch for a typical structure, revised when each
// picture's structure is known (before the decode), then to the
// finishing's figure at the extracted mesh once the models are gone, and
// again at the real counts after the simplification and the unwrap --
// each before the step it covers.
class GenerateMeshStage final : public TypedStage<GenerateMeshStage> {
public:
  static constexpr const char* kTypeName = "generate-mesh";

  GenerateMeshStage(const SessionContextIntf* session, std::string id,
                    std::vector<InEdge> iports, FlexData config);
  ~GenerateMeshStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  const StageSpec& spec() const noexcept override;

  // THE FINISHING: the most a picture holds on the host after the model's
  // run -- the extracted mesh, its attributes and the texture's voxels,
  // then each step's working set (mesh-tools' figures) and what it hands
  // on, the output beat last. Counts a step has not reached yet are
  // estimated (kept faces = the target, kept vertices = as many, split
  // vertices 1.5 a face: measured 0.99-1.43).
  struct Finish {
    std::size_t vertices = 0, faces = 0;   // as extracted
    std::size_t target = 0;                // faces simplified to; 0 none
    bool attrs = false;                    // per-vertex [V, 6] f32
    bool uv = false;                       // unwrapped and baked
    int tex_size = 2048;
    std::size_t voxels = 0;                // the texture's volume (uv)
    std::size_t kept_vertices = 0, kept_faces = 0;   // 0: not yet
    std::size_t split_vertices = 0;                  // 0: not yet
  };
  static std::uint64_t finish_bytes(const Finish& f);

  // Test-only.
  std::uint64_t emitted() const noexcept { return _emitted; }
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }

private:
  struct Model;
  std::string label_() const;
  void revise_(std::uint64_t bytes);
  std::size_t target_faces_() const;
  std::uint64_t picture_bytes_(std::size_t tokens) const;
  bool matrix_cores_() const;
  int i8_tier_() const;
  int sage_mode_() const;
  bool open_();

  std::string _hf_dir, _ss_dec, _encoder, _family, _pipeline, _texture;
  std::string _views, _naf;   // Pixal3D
  int _num_views = 0;
  bool _ran_views = false;    // Pixal3D's one run with the image unwired
  bool pixal3d_() const;
  std::uint64_t _seed = 42;
  int _steps = 0;
  std::int64_t _faces = 0;
  int _tex_size = 2048;
  bool _sage = false, _sage_pv8 = false, _autotune = true;
  int _i8_tier = -1;            // asked: -1 off, 0..3 the tier
  bool _warned_accel = false;
  std::unique_ptr<Model> _m;
  std::uint64_t _emitted = 0;
  std::uint64_t _scratch_stated = 0;
  bool _warned_shape = false;
};

}  // namespace vpipe

#endif
