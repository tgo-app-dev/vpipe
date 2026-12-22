#ifndef VPIPE_STAGES_MESH_MESH_TOOLS_H
#define VPIPE_STAGES_MESH_MESH_TOOLS_H

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vpipe::mesh {

// MESH TOOLS on plain arrays (positions F32 [V, 3], indices U32 [F, 3]):
// simplification (meshoptimizer, MIT), UV unwrapping (xatlas, MIT) and
// texture baking from any 3-D sampler -- the second half of an
// image-to-3D model's export, kept apart from every model.

struct Tris {
  std::vector<float> positions;          // [V, 3]
  std::vector<std::uint32_t> indices;    // [F, 3]
  std::size_t vertices() const { return positions.size() / 3; }
  std::size_t faces() const { return indices.size() / 3; }
};

// Simplify `m` in place toward `target_faces` faces (meshoptimizer's
// edge-collapse simplifier, attribute-free, the border free to move, tiny
// disconnected parts pruned), relaxing the error bound until it gets there
// or stops shrinking. It keeps the topology, so a mesh may stop above the
// target; the sloppy (vertex-clustering) simplifier is never taken -- on a
// voxel-extracted mesh it folds a third of the faces over. Unused
// vertices dropped; `kept`
// (when given) the old index of each kept vertex. Returns the error
// reached, relative to the mesh's extent.
float simplify(Tris* m, std::size_t target_faces,
               std::vector<std::uint32_t>* kept = nullptr);

// Make the faces' winding agree across every manifold edge (each shared
// edge used once in each direction) patch by patch -- each kept in the
// winding most of its area had -- then turn the whole mesh outward (its
// signed volume positive) -- the release's
// unify_face_orientations, which a voxel-extracted mesh needs: ~10% of
// its shared edges come out wound the wrong way. Returns the faces
// flipped.
std::size_t unify_orientation(Tris* m);

// Area-weighted vertex normals [V, 3], unit length (0 where a vertex has
// only degenerate faces): computed before an unwrap splits the seams, so
// both sides of a seam keep one normal.
void vertex_normals(const Tris& m, std::vector<float>* normals);

// THE UNWRAP: xatlas' charts packed into ONE square atlas of `size`
// texels a side with `padding` texels between charts. Vertices split along
// seams: out `uv` [V', 2] in 0..1 with (0, 0) the texture's TOP-LEFT (as
// glTF reads it), `xref` [V'] the input vertex each came from, `indices`
// [F, 3] over V'. False (with `err`) where xatlas refuses the mesh.
// `progress(fraction)` while it works (xatlas's own threads report);
// returning false cancels it -- unwrap then returns false, `err` empty.
struct Unwrapped {
  std::vector<float> uv;
  std::vector<std::uint32_t> xref, indices;
  std::size_t charts = 0;
  float utilization = 0;   // the atlas's texels the charts cover
};
bool unwrap(const Tris& m, int size, int padding, Unwrapped* out,
            std::string* err,
            const std::function<bool(double)>& progress = {});

// THE BAKE: every texel whose centre falls in a triangle of `u` (by the
// top-left rule, so a texel is one triangle's) is given the point on the
// surface under it -- `positions` [V', 3], the unwrapped vertices' -- and
// `sample(xyz, out)` writes its `channels` floats there, returning false
// where it has nothing (that texel stays empty). Out: `texels` f32
// [size * size, channels] row-major from the top-left, `mask` [size *
// size] 1 where written. Rows run across cores.
using Sampler = std::function<bool(const float* xyz, float* out)>;
void bake(const std::vector<float>& positions, const Unwrapped& u, int size,
          int channels, const Sampler& sample, std::vector<float>* texels,
          std::vector<std::uint8_t>* mask);

// Fill the empty texels (mask 0) outward from the written ones, `passes`
// times the mean of their written 8-neighbours (each pass's newly filled
// texels counting as written for the next), the rest the mean of all
// written: a texture filtered across a chart's edge reads its own colour,
// not black. (The release inpaints with OpenCV's Telea method; a texel
// outside every chart is never read at the texture's own size, so only
// the band the padding and mip-mapping reach matters.)
void dilate(std::vector<float>* texels, const std::vector<std::uint8_t>& mask,
            int size, int channels, int passes);

// THE WORKING SETS: the most each step allocates beyond its inputs, its
// outputs included, in bytes -- what a caller books before it runs one.
// MEASURED (the heap's peak sampled through the call, two TRELLIS.2 meshes of
// 10.8 M and 13.2 M faces simplified to 0.43-2.5 M) and booked over it: orient
// 72 B a face (booked 84: the allocator reads over); simplify 113-121 B an
// input face, meshoptimizer's own arrays and the result (booked 110 a vertex +
// 84 a face, its bound for a non-manifold mesh); normals 12-18 B a vertex
// (24); unwrap xatlas' charts and packing, the split vertices and each
// concurrent pack probe (160 MiB + 500 + 4 a probe); bake + dilate the texels,
// the mask and the dilation's two masks.
// mesh_tools.each_step_allocates_what_it_books holds them.
std::uint64_t orient_bytes(std::size_t faces);
std::uint64_t simplify_bytes(std::size_t vertices, std::size_t faces);
std::uint64_t normals_bytes(std::size_t vertices);
std::uint64_t unwrap_bytes(std::size_t faces);

// Candidate packs unwrap's density search runs side by side a round (a
// core each, up to 8; VPIPE_MESH_PACK_PROBES the A/B).
int pack_candidates();
std::uint64_t bake_bytes(int size, int channels);

}  // namespace vpipe::mesh

#endif
