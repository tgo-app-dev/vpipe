#ifndef VPIPE_STAGES_MESH_MESH_FORMAT_H
#define VPIPE_STAGES_MESH_MESH_FORMAT_H

#include "apple-silicon/tensor-beat.h"
#include "common/flex-data.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vpipe::mesh {

// vpipe.mesh/1 -- ONE TRIANGLE MESH A BEAT, laid out the way glTF 2.0
// stores it, so a GLB writer copies buffers rather than converting them
// and a GLB reader hands them on the same way.
//
// THE BEAT IS A TensorListPayload. Its `sideband` is the HEADER (keys
// below); each item is one array, named by its own sideband's `name`.
// Bulk data stays in tensors (no per-vertex JSON); everything small is
// in the header. Item order does not matter; a reader looks items up by
// name, and an item it does not know is carried, not dropped.
//
// COORDINATES are glTF's: right-handed, +Y up, +Z toward the viewer
// (front), metres. A producer whose model works in another frame
// converts once, at its end (TRELLIS.2 is +Z up: (x, y, z) -> (x, z,
// -y)), so no consumer has to ask which way is up.
//
// ITEMS -- only `positions` and `indices` are required. Everything else
// is optional: a mesh for collision, printing or a depth pass carries
// neither UVs nor textures, and a consumer must not need them.
//
//   positions  F32 [V, 3]      POSITION
//   indices    U32 [F, 3]      triangle list, counter-clockwise = front
//   normals    F32 [V, 3]      NORMAL, unit length
//   uv         F32 [V, 2]      TEXCOORD_0, glTF's: (0, 0) the texture's
//                              TOP-LEFT, v down
//   colors     U8  [V, 4] or F32 [V, 3|4]
//                              COLOR_0, LINEAR (glTF says so); U8 is
//                              normalized, F32 0..1
//   tangents   F32 [V, 4]      TANGENT, w the bitangent's sign
//   any other [V] / [V, k] item whose sideband says `attribute: true`
//              is a custom vertex attribute, written to glTF as
//              "_<NAME>" (upper-cased), e.g. per-vertex metallic.
//
// TEXTURES -- each either DECODED, a vpipe picture (planar U8
// [C, H, W], what load-image emits), or ENCODED, the file's own bytes
// (U8 [N] with sideband `mime_type`: "image/png" | "image/jpeg" |
// "image/webp"), which a GLB round trip passes through untouched.
//
//   base_color_texture          [3|4, H, W] sRGB, alpha straight
//   metallic_roughness_texture  [3, H, W] linear, glTF's packing:
//                               G roughness, B metallic (R unused --
//                               or occlusion, as ORM packs it)
//   normal_texture              [3, H, W] tangent space, linear
//   occlusion_texture           [1|3, H, W] linear, R read
//   emissive_texture            [3, H, W] sRGB
//
// A texture's sampler, when not glTF's default (linear, repeat), is
// on its item's sideband: `mag_filter`, `min_filter`, `wrap_s`,
// `wrap_t` as glTF's enum numbers.
//
// HEADER (the list's sideband):
//   format        "vpipe.mesh/1"                       required
//   name          the asset's name                     optional
//   bounds        [[minx, miny, minz], [maxx, ...]]    optional, a
//                 producer's statement (make_header computes it)
//   material      { base_color_factor [4], metallic_factor,
//                   roughness_factor, emissive_factor [3],
//                   alpha_mode "OPAQUE" | "MASK" | "BLEND",
//                   alpha_cutoff, double_sided, name,
//                   normal_scale, occlusion_strength }
//                 absent = glTF's default material
//   generator     who made it ("trellis2", "load-mesh", ...)
//   extras        a JSON object carried into glTF's `extras`
//   ...           anything else a producer adds is carried along
//
// WHY THESE CHOICES. U32 indices and F32 attributes are what every
// glTF reader takes without a conversion, and a voxel-extracted mesh
// passes 2^16 vertices at once (TRELLIS.2 at 1024^3 makes millions).
// Textures are planar like every other picture in vpipe, so
// image stages (resample, save-image, compare-image) take them as they
// are, OR encoded, so a loaded asset is saved again without a lossy
// decode / encode. glTF's frame and UV origin are adopted outright: a
// format of our own frame would make every producer and every writer
// convert, and get it wrong in one of them.
inline constexpr std::string_view kFormat = "vpipe.mesh/1";

// Header keys.
inline constexpr const char* kKeyFormat    = "format";
inline constexpr const char* kKeyName      = "name";
inline constexpr const char* kKeyBounds    = "bounds";
inline constexpr const char* kKeyMaterial  = "material";
inline constexpr const char* kKeyGenerator = "generator";
inline constexpr const char* kKeyExtras    = "extras";

// Item sideband keys.
inline constexpr const char* kItemName      = "name";
inline constexpr const char* kItemMime      = "mime_type";
inline constexpr const char* kItemAttribute = "attribute";

// Material keys.
inline constexpr const char* kMatBaseColor   = "base_color_factor";
inline constexpr const char* kMatMetallic    = "metallic_factor";
inline constexpr const char* kMatRoughness   = "roughness_factor";
inline constexpr const char* kMatEmissive    = "emissive_factor";
inline constexpr const char* kMatAlphaMode   = "alpha_mode";
inline constexpr const char* kMatAlphaCutoff = "alpha_cutoff";
inline constexpr const char* kMatDoubleSided = "double_sided";
inline constexpr const char* kMatName        = "name";
inline constexpr const char* kMatNormalScale = "normal_scale";
inline constexpr const char* kMatOcclusion   = "occlusion_strength";

// Item names.
inline constexpr const char* kPositions = "positions";
inline constexpr const char* kIndices   = "indices";
inline constexpr const char* kNormals   = "normals";
inline constexpr const char* kUv        = "uv";
inline constexpr const char* kColors    = "colors";
inline constexpr const char* kTangents  = "tangents";
inline constexpr const char* kBaseColorTexture = "base_color_texture";
inline constexpr const char* kMetallicRoughnessTexture =
    "metallic_roughness_texture";
inline constexpr const char* kNormalTexture    = "normal_texture";
inline constexpr const char* kOcclusionTexture = "occlusion_texture";
inline constexpr const char* kEmissiveTexture  = "emissive_texture";

// The texture items, in the order glTF's material names them.
inline constexpr std::array<const char*, 5> kTextureItems = {
  kBaseColorTexture, kMetallicRoughnessTexture, kNormalTexture,
  kOcclusionTexture, kEmissiveTexture,
};
bool is_texture_item(std::string_view name) noexcept;

// An item's name ("" when it has none).
std::string item_name(const TensorBeat& t);

// The item named `name`, or null.
const TensorBeat* find_item(const TensorListPayload& m,
                            std::string_view name);
TensorBeat* find_item(TensorListPayload& m, std::string_view name);

// True when `t` is an encoded texture (U8 [N] with a mime_type); `mime`
// gets the type.
bool texture_is_encoded(const TensorBeat& t, std::string* mime = nullptr);

// A texture's size: [C, H, W] of a decoded one, or {0, 0, 0} for an
// encoded one (unknown until decoded).
std::array<std::int64_t, 3> texture_dims(const TensorBeat& t);

// What a valid mesh looks like, checked: the header's format, the two
// required items and their shapes, every index under V, every optional
// item's shape against V. False with `err` naming the first problem.
// Cheap enough to run on every beat a stage receives (one pass over the
// indices).
bool validate(const TensorListPayload& m, std::string* err);

// Counts, off the items (0 when absent).
std::int64_t vertex_count(const TensorListPayload& m);
std::int64_t face_count(const TensorListPayload& m);

// The positions' bounds, [[min], [max]] (zeros for an empty mesh).
FlexData compute_bounds(const TensorListPayload& m);

// A new item: a tensor named `name` of `dtype` and `shape`, zeroed.
TensorBeat make_item(std::string_view name, TensorBeat::DType dtype,
                     std::vector<std::int64_t> shape);

// An encoded texture item: the file's bytes, typed.
TensorBeat make_encoded_texture(std::string_view name,
                                std::vector<std::uint8_t> bytes,
                                std::string_view mime);

// A header for a mesh about to be built: {format, generator} plus
// whatever `extra` holds.
FlexData make_header(std::string_view generator,
                     const FlexData& extra = FlexData());

// Insert or replace the item named after `t`'s sideband name.
void put_item(TensorListPayload& m, TensorBeat t);

// The bytes a mesh holds on the host (every item's storage + the
// header's JSON), for memory booking.
std::size_t host_bytes(const TensorListPayload& m);

// Per-vertex normals, area-weighted from the faces, for a mesh that has
// none (glTF readers flat-shade a mesh without NORMAL). Unit length; a
// vertex no face touches gets (0, 1, 0).
void compute_vertex_normals(const float* positions, std::int64_t V,
                            const std::uint32_t* indices, std::int64_t F,
                            float* normals);

// A one-line description: "12345 vertices, 24680 triangles, uv,
// normals, base_color 2048x2048 (png)".
std::string describe(const TensorListPayload& m);

}  // namespace vpipe::mesh

#endif  // VPIPE_STAGES_MESH_MESH_FORMAT_H
