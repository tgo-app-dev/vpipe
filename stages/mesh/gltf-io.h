#ifndef VPIPE_STAGES_MESH_GLTF_IO_H
#define VPIPE_STAGES_MESH_GLTF_IO_H

#include "apple-silicon/tensor-beat.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::mesh {

// glTF 2.0 for vpipe.mesh/1 beats (mesh-format.h): GLB written, GLB and
// .gltf (external or data-URI buffers) read.

struct GlbWriteOptions {
  // How a DECODED texture is stored: "png" (lossless, the default) or
  // "jpeg". An ENCODED texture item is written as it is either way --
  // a loaded asset saved again keeps its own bytes.
  std::string texture_format = "png";
  double      jpeg_quality   = 0.9;   // 0..1
  // Write NORMAL from the faces when the mesh has none: glTF viewers
  // flat-shade a primitive without it, which on a voxel-extracted mesh
  // shows every facet.
  bool        compute_normals = true;
  // 16-bit indices when every index fits, as glTF allows: half the
  // index buffer on a mesh under 65536 vertices.
  bool        narrow_indices = true;
  std::string generator = "vpipe";
};

// Encode `m` (validated first) as one GLB: one scene, one node, one
// mesh, one primitive, one material. False with `err` on a mesh that
// does not validate or a texture that cannot be encoded.
bool write_glb(const TensorListPayload& m, const GlbWriteOptions& opt,
               std::vector<std::uint8_t>* out, std::string* err);

// The same, streamed into `path`: the GLB is never assembled in memory,
// only its binary chunk and JSON. `written` (optional) the file's size.
bool write_glb_file(const TensorListPayload& m, const GlbWriteOptions& opt,
                    const std::string& path, std::size_t* written,
                    std::string* err);

// What write_glb_file allocates at its peak, for booking it.
std::size_t glb_write_bytes(const TensorListPayload& m,
                            const GlbWriteOptions& opt);

// The bytes write_glb would produce, for booking memory before it runs:
// the mesh's own arrays plus the JSON and the index narrowing (a bound:
// decoded textures are counted at their raw size).
std::size_t glb_bytes_bound(const TensorListPayload& m,
                            const GlbWriteOptions& opt);

struct GltfReadOptions {
  // Decode embedded textures into planar U8 pictures. Off (the
  // default) keeps each as its encoded bytes with its mime_type, so a
  // load -> save round trip is lossless and nothing is decoded that no
  // stage reads.
  bool decode_textures = false;
  // Merge every triangle primitive of the scene into ONE mesh. A merge
  // keeps one material, so it is refused when the primitives carry
  // different textures; off (the default) gives one mesh per primitive.
  bool merge = false;
};

// Read a .glb or .gltf file. Each triangle primitive of the default
// scene (or of every root node when the file names none) becomes one
// mesh beat, its node transforms applied, so the positions are in the
// scene's frame. Points, lines and primitives the reader cannot read
// (a sparse accessor, a compression extension) are skipped with a line
// in `warnings`; a file the reader cannot read at all is refused with
// `err` (a required extension it does not know, a broken buffer).
bool read_gltf_file(const std::string& path, const GltfReadOptions& opt,
                    std::vector<std::unique_ptr<TensorListPayload>>* out,
                    std::vector<std::string>* warnings, std::string* err);

// What read_gltf_file allocates at its peak for `path` under `opt` (the
// file, its arrays read and their beats, textures copied or decoded), from
// the file's JSON and image headers alone: for booking it before the read.
std::size_t gltf_read_bytes(const std::string& path,
                            const GltfReadOptions& opt);

// The same from bytes: a GLB, or a .gltf's JSON whose relative buffer
// and image URIs resolve against `base_dir`.
bool read_gltf_bytes(const std::uint8_t* bytes, std::size_t n,
                     const std::string& base_dir, const GltfReadOptions& opt,
                     std::vector<std::unique_ptr<TensorListPayload>>* out,
                     std::vector<std::string>* warnings, std::string* err);

}  // namespace vpipe::mesh

#endif  // VPIPE_STAGES_MESH_GLTF_IO_H
