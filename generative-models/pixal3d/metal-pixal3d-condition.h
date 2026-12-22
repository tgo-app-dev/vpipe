#ifndef VPIPE_GENERATIVE_MODELS_PIXAL3D_METAL_PIXAL3D_CONDITION_H
#define VPIPE_GENERATIVE_MODELS_PIXAL3D_METAL_PIXAL3D_CONDITION_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;      // generative-models/weight-set.h
class MetalDinov3;    // generative-models/trellis2/metal-dinov3.h

namespace relayvsr {
class Ops;
}

// Pixal3D's multi-view image condition (TencentARC/Pixal3D, MIT:
// DinoV3ProjMultiViewFeatureExtractor with "average" fusion), restated.
//
// A stage's condition is the pictures' global tokens (DINOv3's class and
// four registers, averaged over the views) and, for each voxel the stage
// runs on, a feature lifted out of the views: the voxel's centre carried
// into each view's camera (relative to the first view's, which faces the
// object along -y), projected through the view's field of view, and the
// DINOv3 patch map read bilinearly there -- with NAF (valeoai/NAF,
// Apache-2.0), the shape and texture stages also read NAF's upsampled map
// at the same point, concatenated -- summed over the views and divided by
// their count. No visibility test: an occluded view contributes as a
// visible one does, as the reference has it.
//
// What is not the reference's: NAF's upsampled map is never made. Its
// value at a pixel is a 9 x 9 neighbourhood attention over the patch map,
// and a bilinear read needs four pixels, so the four are computed at each
// point (the reference's map at the texture stage is 1024^2 x 1024 f32,
// 4 GiB a view). The same arithmetic in another order.
class MetalPixal3dCondition {
 public:
  // A view as the reference reads it: an RGBA picture (alpha required:
  // the background is cut by it), its camera-to-world matrix (Blender's:
  // Z up, the camera looking down -Z; row-major) and horizontal FOV.
  struct View {
    std::vector<std::uint8_t> rgba;   // planar [4, h, w]
    int w = 0, h = 0;
    std::array<float, 16> c2w{};
    float fov = 0;
  };

  // NAF's checkpoint (naf_release.pth, its image_encoder.* tensors).
  static std::unique_ptr<MetalPixal3dCondition>
  load(std::shared_ptr<WeightSet> naf, metal_compute::MetalCompute* mc,
       std::string* err);
  ~MetalPixal3dCondition();

  // The views (at least one; the first the front) and the mesh scale.
  // Drops what an earlier set cached.
  bool set_views(std::vector<View> views, float mesh_scale, std::string* err);
  int views() const noexcept { return (int)_views.size(); }

  // The view's picture as the reference's to_cond_tensor makes it at
  // `size`: Pillow's LANCZOS resize of the RGBA (premultiplied through,
  // as Pillow resizes "RGBA"), then rgb x alpha in float. [3, size, size].
  static std::vector<float> picture(const View& v, int size);

  // Each voxel's point in a view's picture (pixels at `size`): coords
  // [N, 3] on a `grid`^3 lattice. calc the view's camera relative to the
  // first view's (compute_relative_calc_mat). [N, 2] (x, y).
  static std::vector<float> project(const std::array<float, 16>& calc,
                                    float fov, float mesh_scale, int grid,
                                    int size,
                                    const std::vector<std::int32_t>& coords);
  // compute_relative_calc_mat for every view.
  static std::vector<std::array<float, 16>>
  relative_cameras(const std::vector<View>& views);

  // DINOv3 over each view at `size` (every token, layer-normed), kept
  // for the stages at that size: the encoder can go once both sizes are
  // in.
  bool encode(MetalDinov3& dino, int size, std::string* err);
  // One stage's condition from the tokens encode() kept at `size`: NAF to
  // `target` (0: none), the voxels on a `grid`^3 lattice. global f32
  // [5, 1024], proj f32 [N, 1024 or 2048].
  bool condition(int size, int grid, int target,
                 const std::vector<std::int32_t>& coords,
                 std::vector<float>* global, std::vector<float>* proj,
                 std::string* err);

  // Drops the DINOv3 tokens kept between stages.
  void release_tokens() { _tok.clear(); }

  std::uint64_t held_bytes() const;
  // NAF's weights as held.
  static std::uint64_t weight_bytes();
  // A stage's GPU working set at `size` / `target` over `points` voxels
  // (the encoder's maps, the keys, the patch tokens, the points and the
  // features), and the host's (the pictures, the DINOv3 tokens kept for
  // `views` at both sizes, the condition handed back).
  static std::uint64_t scratch_bytes(int size, int target,
                                     std::uint64_t points);
  static std::uint64_t host_bytes(int views, std::uint64_t points);

  double flops_counted() const noexcept
  {
    return (double)(_flops.flushed() + _flops.pending());
  }

 private:
  MetalPixal3dCondition() = default;
  bool encode_view_(int v, int size, int target, std::string* err);

  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib;
  metal_compute::ComputeFunction _fn_first, _fn_gnp, _fn_gnr, _fn_gns,
      _fn_keys, _fn_sample, _fn_scale;
  metal_compute::CommandStream _stream;
  // The encoders' first convs (f32), each block's GroupNorms (f32) and
  // convs (f16, [128, 128] / tap-major [128, 9 * 128]), the rotary
  // periods.
  metal_compute::SharedBuffer _w1, _b1, _w3, _b3, _periods;
  struct Block {
    metal_compute::SharedBuffer n1w, n1b, n2w, n2b, c1w, c1b, c2w, c2b;
  };
  Block _enc[2], _sem[2];
  std::vector<View> _views;
  float _mesh_scale = 1;
  // DINOv3's tokens a view at a size: [size][view] f32 [T, 1024].
  std::vector<std::pair<int, std::vector<std::vector<float>>>> _tok;
  // Scratch: the encoder's maps, GroupNorm's partials, the keys.
  metal_compute::SharedBuffer _e0, _e1, _p0, _p1, _part, _stats, _keys;
  int _enc_size = 0;
  mutable GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
