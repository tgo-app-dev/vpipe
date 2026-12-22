#ifndef VPIPE_GENERATIVE_MODELS_TRELLIS2_TRELLIS2_VOXELS_H
#define VPIPE_GENERATIVE_MODELS_TRELLIS2_TRELLIS2_VOXELS_H

#include <cstdint>
#include <vector>

namespace vpipe {
namespace genai {
namespace trellis2 {

// TRELLIS.2's host-side voxel work (microsoft/TRELLIS.2, MIT): the sparse
// convolution's neighbour map, a subdivision's children, the dual-grid
// mesh, and the flow sampler's arithmetic. Coordinates are int32 triples
// (x, y, z) in a grid of `res` a side; every function keeps the reference's
// ORDER, since the decoders' later levels and the texture voxels are laid
// out by it.

// [N, 27]: tap t = a * 9 + b * 3 + c holds the index of the voxel at
// coord + (a - 1, b - 1, c - 1), -1 where there is none -- flex_gemm's
// submanifold map, which the checkpoints' [Co, 3, 3, 3, Ci] weights index.
std::vector<std::int32_t> neighbor_map(const std::vector<std::int32_t>& xyz);

// Every voxel of a dense res^3 grid in (x, y, z) row-major order (x the
// slowest): the sparse-structure models' token order.
std::vector<std::int32_t> dense_grid(int res);

// The children a subdivision mask keeps: mask [N, 8] (child s at
// 2 coord + (s & 1, s >> 1 & 1, s >> 2)), in parent order then s order.
// `idx` / `sub` the parent and child index of each (for channel-to-space).
struct Children {
  std::vector<std::int32_t> xyz, idx, sub;
};
Children children(const std::vector<std::int32_t>& xyz,
                  const std::vector<std::uint8_t>& mask);
// ...all eight children of every voxel (the dense decoder's upsampling).
Children all_children(const std::vector<std::int32_t>& xyz);

// The occupied voxels of a dense [res^3] logit volume (> 0), and the same
// pooled by `ratio` (a cell set when any of its children is) -- the
// sparse structure's coords, in argwhere's order.
std::vector<std::int32_t> occupied(const float* logits, int res,
                                   int ratio = 1);

// THE DUAL-GRID MESH (o_voxel's flexible_dual_grid_to_mesh, inference): one
// vertex a voxel at (coord + 2 sigmoid(f[0:3]) - 0.5) / res - 0.5; a quad
// for each set intersection flag (f[3 + axis] > 0) whose four voxels around
// that edge exist, split into two triangles along the diagonal whose split
// weights (softplus(f[6])) multiply to more. `feats` [N, 7] f32. Vertices
// no face uses are KEPT (the reference's vertex count, so a golden compares
// index for index); compact() drops them.
// TRILINEAR SAMPLING OF A SPARSE VOXEL VOLUME, as the release bakes its
// textures (FlexGEMM's grid_sample_3d, trilinear): a point p in the
// mesh's frame ([-0.5, 0.5]^3) is q = (p + 0.5) res in voxel units, the
// voxel centres at integer + 0.5; of its eight neighbours the ones present
// weigh (1 - |q - c|) per axis, renormalized to their sum. A point with no
// neighbour present has nothing.
class VoxelSampler {
 public:
  // `xyz` [N, 3] voxel coordinates in 0..res-1, `feats` [N, C].
  VoxelSampler(const std::vector<std::int32_t>& xyz,
               std::vector<float> feats, int channels, int res);
  bool sample(const float* p, float* out) const;
  int channels() const { return _c; }
  std::size_t bytes() const;
  // What one over `n` voxels of `channels` holds: its hash table and the
  // features (moved in, not copied).
  static std::size_t bytes_for(std::size_t n, int channels);

 private:
  std::uint32_t find_(std::int64_t key) const;
  std::vector<std::int64_t> _keys;
  std::vector<std::uint32_t> _vals;
  std::vector<float> _feats;
  std::size_t _mask = 0;
  int _c = 0, _res = 0;
};

struct Mesh {
  std::vector<float> positions;          // [V, 3]
  std::vector<std::uint32_t> indices;    // [F, 3]
};
Mesh dual_grid_mesh(const std::vector<std::int32_t>& xyz,
                    const float* feats, int res);
// Drops the vertices no face uses; `kept` (when given) the old index of
// each kept vertex.
void compact(Mesh* m, std::vector<std::uint32_t>* kept = nullptr);

// ---- the flow sampler (FlowEulerGuidanceIntervalSampler) -----------------

// The (t, t_prev) pairs of `steps` steps: linspace(1, 0) rescaled by
// rescale_t (t' = r t / (1 + (r - 1) t)), in double as numpy does.
std::vector<double> schedule(int steps, double rescale_t);

struct Guidance {
  float strength = 7.5f, rescale = 0.0f;
  float lo = 0.0f, hi = 1.0f;          // the interval guidance applies in
  float sigma_min = 1e-5f;
  bool active(double t) const { return lo <= t && t <= hi && strength != 1; }
};
// The guided prediction from the conditional and unconditional ones (in
// place over `pos`): strength * pos + (1 - strength) * neg, then where
// `rescale` the x0 it implies rescaled to the conditional x0's standard
// deviation over every element -- torch's std (unbiased) for a dense
// tensor, `population` for a sparse one (SparseTensor.std is
// sqrt(E[x^2] - E[x]^2)).
void guide(const Guidance& g, double t, const float* x_t, float* pos,
           const float* neg, std::size_t n, bool population = false);
// x_{t_prev} = x_t - (t - t_prev) v, in place.
void euler_step(float* x, const float* v, double t, double t_prev,
                std::size_t n);

}  // namespace trellis2
}  // namespace genai
}  // namespace vpipe

#endif
