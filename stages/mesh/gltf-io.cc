#include "stages/mesh/gltf-io.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "stages/mesh/mesh-format.h"
#include "stages/mesh/png-codec.h"

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "apple-silicon/media/color-tags.h"
#include "apple-silicon/media/image-io.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <utility>

namespace vpipe::mesh {

namespace {

// glTF's numbers.
constexpr std::uint32_t kGlbMagic   = 0x46546C67;   // "glTF"
constexpr std::uint32_t kChunkJson  = 0x4E4F534A;   // "JSON"
constexpr std::uint32_t kChunkBin   = 0x004E4942;   // "BIN\0"
constexpr int kByte = 5120, kUByte = 5121, kShort = 5122, kUShort = 5123;
constexpr int kUInt = 5125, kFloat = 5126;
constexpr int kArrayBuffer = 34962, kElementArrayBuffer = 34963;

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

FlexData
str_(std::string_view s)
{
  return FlexData::make_string(s);
}

FlexData
int_(std::int64_t v)
{
  return FlexData::make_int(v);
}

FlexData
real_(double v)
{
  return FlexData::make_real(v);
}

void
set_(FlexData& o, std::string_view k, FlexData v)
{
  o.as_object().insert_or_assign(k, std::move(v));
}

// The value at `k`, or Null.
FlexData
get_(const FlexData& o, std::string_view k)
{
  if (!o.is_object()) { return FlexData(); }
  auto obj = o.as_object();
  auto it  = obj.find(k);
  return it == obj.end() ? FlexData() : FlexData((*it).second);
}

bool
has_(const FlexData& o, std::string_view k)
{
  return o.is_object() && o.as_object().find(k) != o.as_object().end();
}

// ------------------------------------------------------------------
// Writing
// ------------------------------------------------------------------

struct BinWriter {
  std::vector<std::uint8_t> bin;
  FlexData views     = FlexData::make_array();
  FlexData accessors = FlexData::make_array();

  int
  view(const void* p, std::size_t n, int target)
  {
    while (bin.size() % 4 != 0) { bin.push_back(0); }
    const std::size_t off = bin.size();
    bin.resize(off + n);
    if (n > 0) { std::memcpy(bin.data() + off, p, n); }
    FlexData v = FlexData::make_object();
    set_(v, "buffer", int_(0));
    set_(v, "byteOffset", int_((std::int64_t)off));
    set_(v, "byteLength", int_((std::int64_t)n));
    if (target != 0) { set_(v, "target", int_(target)); }
    views.as_array().push_back(std::move(v));
    return (int)views.as_array().size() - 1;
  }

  int
  accessor(int view, int ctype, std::int64_t count, std::string_view type,
           bool normalized, const FlexData& min = FlexData(),
           const FlexData& max = FlexData())
  {
    FlexData a = FlexData::make_object();
    set_(a, "bufferView", int_(view));
    set_(a, "componentType", int_(ctype));
    set_(a, "count", int_(count));
    set_(a, "type", str_(type));
    if (normalized) { set_(a, "normalized", FlexData::make_bool(true)); }
    if (!min.is_null()) { set_(a, "min", min); }
    if (!max.is_null()) { set_(a, "max", max); }
    accessors.as_array().push_back(std::move(a));
    return (int)accessors.as_array().size() - 1;
  }
};

const char*
type_of_width_(std::int64_t k)
{
  switch (k) {
    case 1: return "SCALAR";
    case 2: return "VEC2";
    case 3: return "VEC3";
    case 4: return "VEC4";
  }
  return nullptr;
}

// The contiguous bytes of item `t` (a view into its storage when it is
// already contiguous, else a copy in `scratch`).
const std::uint8_t*
item_bytes_(const TensorBeat& t, std::vector<std::uint8_t>* scratch,
            std::size_t* n)
{
  *n = t.element_count() * t.element_byte_size();
  if (t.is_contiguous() && !t.external) {
    return t.bytes_() + (std::size_t)t.storage_offset * t.element_byte_size();
  }
  auto v = t.materialize_contiguous();
  scratch->assign(v.begin(), v.end());
  return scratch->data();
}

// Encode a planar U8 texture: PNG by this tree's exact codec (alpha and
// data channels bit for bit), JPEG through ImageIO.
bool
encode_texture_(const TensorBeat& t, bool srgb, const GlbWriteOptions& opt,
                std::vector<std::uint8_t>* out, std::string* mime,
                std::string* err)
{
  const auto d = texture_dims(t);
  const std::int64_t C = d[0], H = d[1], W = d[2];
  std::vector<std::uint8_t> scratch;
  std::size_t n = 0;
  const std::uint8_t* src = item_bytes_(t, &scratch, &n);
  const bool jpeg = (opt.texture_format == "jpeg"
                     || opt.texture_format == "jpg") && C == 3;
  if (!jpeg) {
    if (!png_encode(src, (int)C, (int)H, (int)W, 6, out, err)) {
      return false;
    }
    *mime = "image/png";
    return true;
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  TensorBeat pic;
  pic.dtype = TensorBeat::DType::U8;
  pic.shape = {C, H, W};
  pic.resize_contiguous((std::size_t)(C * H * W));
  std::memcpy(pic.bytes_(), src, (std::size_t)(C * H * W));
  apple_media::StillWriteOptions wo;
  wo.format  = "jpeg";
  wo.quality = opt.jpeg_quality;
  apple_media::ColorTags tags = apple_media::ColorTags::srgb();
  if (!srgb) { tags.transfer = 8; }   // linear: data, not colour
  if (!apple_media::encode_still(pic, tags, wo, out, err)) { return false; }
  *mime = "image/jpeg";
  return true;
#else
  (void)srgb;
  return fail_(err, "this build writes no JPEG");
#endif
}

FlexData
vec_(std::initializer_list<double> v)
{
  FlexData a = FlexData::make_array();
  for (double x : v) { a.as_array().push_back(x); }
  return a;
}

}  // namespace

std::size_t
glb_bytes_bound(const TensorListPayload& m, const GlbWriteOptions& opt)
{
  std::size_t n = host_bytes(m) + 64 * 1024;
  if (opt.compute_normals && find_item(m, kNormals) == nullptr) {
    n += (std::size_t)vertex_count(m) * 12;
  }
  return n;
}

namespace {

// The GLB's JSON (padded) and binary chunk, which write_glb assembles and
// write_glb_file streams. The chunk is reserved at its size up front: grown
// by doubling it had held up to twice itself while it copied.
bool
build_glb_(const TensorListPayload& m, const GlbWriteOptions& opt,
           std::string* json_out, std::vector<std::uint8_t>* bin_out,
           std::string* err)
{
  std::string verr;
  if (!validate(m, &verr)) { return fail_(err, verr); }

  BinWriter bw;
  bw.bin.reserve(glb_bytes_bound(m, opt));
  std::vector<std::uint8_t> scratch;
  std::size_t nb = 0;

  const TensorBeat* pos = find_item(m, kPositions);
  const TensorBeat* idx = find_item(m, kIndices);
  const std::int64_t V = pos->shape[0], F = idx->shape[0];

  FlexData attrs = FlexData::make_object();

  // POSITION, with the min / max glTF requires.
  {
    const auto* p = reinterpret_cast<const float*>(
        item_bytes_(*pos, &scratch, &nb));
    FlexData b = compute_bounds(m);
    FlexData lo = b.as_array()[0], hi = b.as_array()[1];
    const int v = bw.view(p, nb, kArrayBuffer);
    set_(attrs, "POSITION",
         int_(bw.accessor(v, kFloat, V, "VEC3", false, lo, hi)));
  }

  // Indices, narrowed to 16 bits when every index fits.
  int index_accessor = -1;
  {
    const auto* ix = reinterpret_cast<const std::uint32_t*>(
        item_bytes_(*idx, &scratch, &nb));
    if (opt.narrow_indices && V <= 65535) {
      std::vector<std::uint16_t> n16((std::size_t)F * 3);
      for (std::size_t i = 0; i < n16.size(); ++i) {
        n16[i] = (std::uint16_t)ix[i];
      }
      const int v = bw.view(n16.data(), n16.size() * 2, kElementArrayBuffer);
      index_accessor = bw.accessor(v, kUShort, F * 3, "SCALAR", false);
    } else {
      const int v = bw.view(ix, nb, kElementArrayBuffer);
      index_accessor = bw.accessor(v, kUInt, F * 3, "SCALAR", false);
    }
  }

  // NORMAL: the mesh's own, or computed from the faces.
  if (const TensorBeat* nrm = find_item(m, kNormals)) {
    const std::uint8_t* p = item_bytes_(*nrm, &scratch, &nb);
    const int v = bw.view(p, nb, kArrayBuffer);
    set_(attrs, "NORMAL", int_(bw.accessor(v, kFloat, V, "VEC3", false)));
  } else if (opt.compute_normals && V > 0) {
    std::vector<float> n((std::size_t)V * 3);
    std::vector<std::uint8_t> s1, s2;
    std::size_t n1 = 0, n2 = 0;
    compute_vertex_normals(
        reinterpret_cast<const float*>(item_bytes_(*pos, &s1, &n1)), V,
        reinterpret_cast<const std::uint32_t*>(item_bytes_(*idx, &s2, &n2)),
        F, n.data());
    const int v = bw.view(n.data(), n.size() * 4, kArrayBuffer);
    set_(attrs, "NORMAL", int_(bw.accessor(v, kFloat, V, "VEC3", false)));
  }

  if (const TensorBeat* uv = find_item(m, kUv)) {
    const std::uint8_t* p = item_bytes_(*uv, &scratch, &nb);
    const int v = bw.view(p, nb, kArrayBuffer);
    set_(attrs, "TEXCOORD_0",
         int_(bw.accessor(v, kFloat, V, "VEC2", false)));
  }
  if (const TensorBeat* tg = find_item(m, kTangents)) {
    const std::uint8_t* p = item_bytes_(*tg, &scratch, &nb);
    const int v = bw.view(p, nb, kArrayBuffer);
    set_(attrs, "TANGENT", int_(bw.accessor(v, kFloat, V, "VEC4", false)));
  }
  if (const TensorBeat* cl = find_item(m, kColors)) {
    const std::uint8_t* p = item_bytes_(*cl, &scratch, &nb);
    const int v = bw.view(p, nb, kArrayBuffer);
    const bool u8 = cl->dtype == TensorBeat::DType::U8;
    set_(attrs, "COLOR_0",
         int_(bw.accessor(v, u8 ? kUByte : kFloat, V,
                          type_of_width_(cl->shape[1]), u8)));
  }
  // Custom attributes: "_NAME".
  for (const auto& t : m.items) {
    if (!has_(t.sideband, kItemAttribute)) { continue; }
    const std::string n = item_name(t);
    if (n == kPositions || n == kIndices || n == kNormals || n == kUv
        || n == kColors || n == kTangents) {
      continue;
    }
    const std::int64_t k = t.shape.size() == 1 ? 1 : t.shape[1];
    const char* type = type_of_width_(k);
    if (type == nullptr) { continue; }
    int ctype = kFloat;
    bool norm = false;
    if (t.dtype == TensorBeat::DType::U8) { ctype = kUByte; norm = true; }
    if (t.dtype == TensorBeat::DType::U32) { ctype = kUInt; }
    std::string gname = "_";
    for (char c : n) { gname += (char)std::toupper((unsigned char)c); }
    const std::uint8_t* p = item_bytes_(t, &scratch, &nb);
    const int v = bw.view(p, nb, kArrayBuffer);
    set_(attrs, gname, int_(bw.accessor(v, ctype, V, type, norm)));
  }

  // Textures: images by bufferView, one texture each, glTF's default
  // sampler unless the item names its own.
  FlexData images   = FlexData::make_array();
  FlexData textures = FlexData::make_array();
  FlexData samplers = FlexData::make_array();
  std::map<std::string, int> tex_of;   // item name -> texture index
  for (const char* tname : kTextureItems) {
    const TensorBeat* t = find_item(m, tname);
    if (t == nullptr) { continue; }
    std::vector<std::uint8_t> enc;
    std::string mime;
    const std::uint8_t* bytes = nullptr;
    std::size_t len = 0;
    if (texture_is_encoded(*t, &mime)) {
      bytes = item_bytes_(*t, &scratch, &len);
    } else {
      const bool srgb = std::string_view(tname) == kBaseColorTexture
                     || std::string_view(tname) == kEmissiveTexture;
      std::string eerr;
      if (!encode_texture_(*t, srgb, opt, &enc, &mime, &eerr)) {
        return fail_(err, fmt("encoding '{}': {}", tname, eerr)());
      }
      bytes = enc.data();
      len   = enc.size();
    }
    FlexData img = FlexData::make_object();
    set_(img, "bufferView", int_(bw.view(bytes, len, 0)));
    set_(img, "mimeType", str_(mime));
    images.as_array().push_back(std::move(img));
    FlexData tex = FlexData::make_object();
    set_(tex, "source", int_((std::int64_t)images.as_array().size() - 1));
    FlexData smp = FlexData::make_object();
    for (const char* k : {"mag_filter", "min_filter", "wrap_s", "wrap_t"}) {
      if (!has_(t->sideband, k)) { continue; }
      static const std::map<std::string, std::string> kName = {
        {"mag_filter", "magFilter"}, {"min_filter", "minFilter"},
        {"wrap_s", "wrapS"}, {"wrap_t", "wrapT"},
      };
      set_(smp, kName.at(k), int_(get_(t->sideband, k).as_int()));
    }
    if (smp.as_object().size() > 0) {
      samplers.as_array().push_back(std::move(smp));
      set_(tex, "sampler",
           int_((std::int64_t)samplers.as_array().size() - 1));
    }
    textures.as_array().push_back(std::move(tex));
    tex_of[tname] = (int)textures.as_array().size() - 1;
  }

  // Material: the header's, with glTF's defaults where it says nothing.
  const FlexData mh = get_(m.sideband, kKeyMaterial);
  const bool any_material = mh.is_object() || !tex_of.empty();
  FlexData mat = FlexData::make_object();
  if (any_material) {
    FlexData pbr = FlexData::make_object();
    if (has_(mh, kMatBaseColor)) {
      set_(pbr, "baseColorFactor", get_(mh, kMatBaseColor));
    }
    if (has_(mh, kMatMetallic)) {
      set_(pbr, "metallicFactor", real_(get_(mh, kMatMetallic).as_real()));
    }
    if (has_(mh, kMatRoughness)) {
      set_(pbr, "roughnessFactor",
           real_(get_(mh, kMatRoughness).as_real()));
    }
    auto texinfo = [&](const char* item) {
      FlexData ti = FlexData::make_object();
      set_(ti, "index", int_(tex_of.at(item)));
      return ti;
    };
    if (tex_of.count(kBaseColorTexture)) {
      set_(pbr, "baseColorTexture", texinfo(kBaseColorTexture));
    }
    if (tex_of.count(kMetallicRoughnessTexture)) {
      set_(pbr, "metallicRoughnessTexture",
           texinfo(kMetallicRoughnessTexture));
    }
    set_(mat, "pbrMetallicRoughness", std::move(pbr));
    if (tex_of.count(kNormalTexture)) {
      FlexData ti = texinfo(kNormalTexture);
      if (has_(mh, kMatNormalScale)) {
        set_(ti, "scale", real_(get_(mh, kMatNormalScale).as_real()));
      }
      set_(mat, "normalTexture", std::move(ti));
    }
    if (tex_of.count(kOcclusionTexture)) {
      FlexData ti = texinfo(kOcclusionTexture);
      if (has_(mh, kMatOcclusion)) {
        set_(ti, "strength", real_(get_(mh, kMatOcclusion).as_real()));
      }
      set_(mat, "occlusionTexture", std::move(ti));
    }
    if (tex_of.count(kEmissiveTexture)) {
      set_(mat, "emissiveTexture", texinfo(kEmissiveTexture));
      if (!has_(mh, kMatEmissive)) {
        set_(mat, "emissiveFactor", vec_({1.0, 1.0, 1.0}));
      }
    }
    if (has_(mh, kMatEmissive)) {
      set_(mat, "emissiveFactor", get_(mh, kMatEmissive));
    }
    if (has_(mh, kMatAlphaMode)) {
      set_(mat, "alphaMode", str_(get_(mh, kMatAlphaMode).as_string()));
    }
    if (has_(mh, kMatAlphaCutoff)) {
      set_(mat, "alphaCutoff", real_(get_(mh, kMatAlphaCutoff).as_real()));
    }
    if (has_(mh, kMatDoubleSided)) {
      set_(mat, "doubleSided",
           FlexData::make_bool(get_(mh, kMatDoubleSided).as_bool()));
    }
    if (has_(mh, kMatName)) {
      set_(mat, "name", str_(get_(mh, kMatName).as_string()));
    }
  }

  FlexData prim = FlexData::make_object();
  set_(prim, "attributes", std::move(attrs));
  set_(prim, "indices", int_(index_accessor));
  set_(prim, "mode", int_(4));
  if (any_material) { set_(prim, "material", int_(0)); }

  FlexData mesh = FlexData::make_object();
  FlexData prims = FlexData::make_array();
  prims.as_array().push_back(std::move(prim));
  set_(mesh, "primitives", std::move(prims));
  const std::string name(get_(m.sideband, kKeyName).as_string());
  if (!name.empty()) { set_(mesh, "name", str_(name)); }

  FlexData node = FlexData::make_object();
  set_(node, "mesh", int_(0));
  if (!name.empty()) { set_(node, "name", str_(name)); }

  FlexData root = FlexData::make_object();
  {
    FlexData asset = FlexData::make_object();
    set_(asset, "version", str_("2.0"));
    set_(asset, "generator", str_(opt.generator));
    set_(root, "asset", std::move(asset));
  }
  set_(root, "scene", int_(0));
  {
    FlexData scenes = FlexData::make_array();
    FlexData sc = FlexData::make_object();
    FlexData nodes = FlexData::make_array();
    nodes.as_array().push_back(int_(0));
    set_(sc, "nodes", std::move(nodes));
    scenes.as_array().push_back(std::move(sc));
    set_(root, "scenes", std::move(scenes));
  }
  {
    FlexData nodes = FlexData::make_array();
    nodes.as_array().push_back(std::move(node));
    set_(root, "nodes", std::move(nodes));
    FlexData meshes = FlexData::make_array();
    meshes.as_array().push_back(std::move(mesh));
    set_(root, "meshes", std::move(meshes));
  }
  if (any_material) {
    FlexData mats = FlexData::make_array();
    mats.as_array().push_back(std::move(mat));
    set_(root, "materials", std::move(mats));
  }
  if (images.as_array().size() > 0) {
    set_(root, "images", std::move(images));
    set_(root, "textures", std::move(textures));
  }
  if (samplers.as_array().size() > 0) {
    set_(root, "samplers", std::move(samplers));
  }
  const FlexData extras = get_(m.sideband, kKeyExtras);
  if (extras.is_object()) { set_(root, "extras", extras); }
  while (bw.bin.size() % 4 != 0) { bw.bin.push_back(0); }
  {
    FlexData bufs = FlexData::make_array();
    FlexData b = FlexData::make_object();
    set_(b, "byteLength", int_((std::int64_t)bw.bin.size()));
    bufs.as_array().push_back(std::move(b));
    set_(root, "buffers", std::move(bufs));
  }
  set_(root, "bufferViews", std::move(bw.views));
  set_(root, "accessors", std::move(bw.accessors));

  std::string json = root.to_json();
  while (json.size() % 4 != 0) { json.push_back(' '); }

  const std::uint64_t total = 12 + 8 + json.size() + 8 + bw.bin.size();
  if (total > std::numeric_limits<std::uint32_t>::max()) {
    return fail_(err, fmt("the GLB would be {} bytes; the format stops at "
                          "4 GiB", total)());
  }
  *json_out = std::move(json);
  *bin_out = std::move(bw.bin);
  return true;
}

void
glb_header_(std::uint8_t* h, std::size_t json, std::size_t bin)
{
  const std::uint32_t total = (std::uint32_t)(12 + 8 + json + 8 + bin);
  const std::uint32_t w[5] = {kGlbMagic, 2, total, (std::uint32_t)json,
                              kChunkJson};
  std::memcpy(h, w, 20);
}

}  // namespace

bool
write_glb(const TensorListPayload& m, const GlbWriteOptions& opt,
          std::vector<std::uint8_t>* out, std::string* err)
{
  std::string json;
  std::vector<std::uint8_t> bin;
  if (!build_glb_(m, opt, &json, &bin, err)) { return false; }
  const std::size_t total = 12 + 8 + json.size() + 8 + bin.size();
  out->clear();
  out->resize(total);
  glb_header_(out->data(), json.size(), bin.size());
  std::uint8_t* p = out->data() + 20;
  std::memcpy(p, json.data(), json.size());
  p += json.size();
  const std::uint32_t bh[2] = {(std::uint32_t)bin.size(), kChunkBin};
  std::memcpy(p, bh, 8);
  if (!bin.empty()) { std::memcpy(p + 8, bin.data(), bin.size()); }
  return true;
}

bool
write_glb_file(const TensorListPayload& m, const GlbWriteOptions& opt,
               const std::string& path, std::size_t* written,
               std::string* err)
{
  std::string json;
  std::vector<std::uint8_t> bin;
  if (!build_glb_(m, opt, &json, &bin, err)) { return false; }
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    return fail_(err, fmt("cannot open '{}' for writing", path)());
  }
  std::uint8_t h[20];
  glb_header_(h, json.size(), bin.size());
  const std::uint32_t bh[2] = {(std::uint32_t)bin.size(), kChunkBin};
  bool ok = std::fwrite(h, 1, 20, f) == 20
         && std::fwrite(json.data(), 1, json.size(), f) == json.size()
         && std::fwrite(bh, 1, 8, f) == 8
         && (bin.empty()
             || std::fwrite(bin.data(), 1, bin.size(), f) == bin.size());
  ok = std::fclose(f) == 0 && ok;
  if (!ok) { return fail_(err, fmt("writing '{}' failed", path)()); }
  if (written != nullptr) { *written = 20 + json.size() + 8 + bin.size(); }
  return true;
}

std::size_t
glb_write_bytes(const TensorListPayload& m, const GlbWriteOptions& opt)
{
  // The binary chunk (reserved at the bound) and the JSON; beside it the
  // largest transient: computed normals, 16-bit indices, a texture's
  // encode (the filtered rows, zlib's bound and the PNG, each about the
  // raw picture, and zlib's own state).
  std::size_t transient = 0;
  const std::int64_t V = vertex_count(m), F = face_count(m);
  if (opt.compute_normals && find_item(m, kNormals) == nullptr) {
    transient = std::max(transient, (std::size_t)V * 12 * 3);
  }
  if (opt.narrow_indices && V <= 65535) {
    transient = std::max(transient, (std::size_t)F * 6);
  }
  for (const char* tname : kTextureItems) {
    const TensorBeat* t = find_item(m, tname);
    if (t == nullptr || texture_is_encoded(*t)) { continue; }
    const auto d = texture_dims(*t);
    const std::size_t raw = (std::size_t)(d[0] * d[1] * d[2]);
    transient = std::max(transient, 3 * raw + (2u << 20));
  }
  return glb_bytes_bound(m, opt) + transient + (1u << 20);
}

// ------------------------------------------------------------------
// Reading
// ------------------------------------------------------------------

namespace {

std::vector<std::uint8_t>
base64_decode_(std::string_view s, bool* ok)
{
  static const auto table = [] {
    std::array<int, 256> t{};
    t.fill(-1);
    const char* a =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) { t[(unsigned char)a[i]] = i; }
    t[(unsigned char)'-'] = 62;   // base64url too
    t[(unsigned char)'_'] = 63;
    return t;
  }();
  std::vector<std::uint8_t> out;
  out.reserve(s.size() * 3 / 4);
  std::uint32_t acc = 0;
  int bits = 0;
  *ok = true;
  for (char c : s) {
    if (c == '=' || c == '\n' || c == '\r' || c == ' ') { continue; }
    const int v = table[(unsigned char)c];
    if (v < 0) { *ok = false; return {}; }
    acc = (acc << 6) | (std::uint32_t)v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back((std::uint8_t)(acc >> bits));
    }
  }
  return out;
}

bool
read_file_(const std::string& path, std::vector<std::uint8_t>* out)
{
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) { return false; }
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  bool ok = n >= 0;
  if (ok) {
    out->resize((std::size_t)n);
    ok = n == 0 || std::fread(out->data(), 1, (std::size_t)n, f)
                       == (std::size_t)n;
  }
  std::fclose(f);
  return ok;
}

std::string
percent_decode_(std::string_view s)
{
  std::string o;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      o.push_back((char)std::stoi(std::string(s.substr(i + 1, 2)), nullptr,
                                  16));
      i += 2;
    } else {
      o.push_back(s[i]);
    }
  }
  return o;
}

// A file's mime type from its magic, for an image that does not say.
std::string
sniff_mime_(const std::uint8_t* p, std::size_t n)
{
  if (n >= 8 && p[0] == 0x89 && p[1] == 'P' && p[2] == 'N' && p[3] == 'G') {
    return "image/png";
  }
  if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) {
    return "image/jpeg";
  }
  if (n >= 12 && std::memcmp(p, "RIFF", 4) == 0
      && std::memcmp(p + 8, "WEBP", 4) == 0) {
    return "image/webp";
  }
  if (n >= 12 && std::memcmp(p + 4, "ftyp", 4) == 0) {
    return "image/avif";
  }
  return "application/octet-stream";
}

using Mat4 = std::array<double, 16>;   // column-major, as glTF

Mat4
identity_()
{
  return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}

Mat4
mul_(const Mat4& a, const Mat4& b)
{
  Mat4 r{};
  for (int c = 0; c < 4; ++c) {
    for (int rr = 0; rr < 4; ++rr) {
      double s = 0;
      for (int k = 0; k < 4; ++k) { s += a[k * 4 + rr] * b[c * 4 + k]; }
      r[c * 4 + rr] = s;
    }
  }
  return r;
}

class Reader {
public:
  // `glb_bin` / `glb_n`: the GLB's binary chunk where the caller holds
  // it (read in place, never copied).
  Reader(FlexData root, const std::uint8_t* glb_bin, std::size_t glb_n,
         std::string base, const GltfReadOptions& opt,
         std::vector<std::string>* warnings)
    : _root(std::move(root)), _glb_bin(glb_bin), _glb_n(glb_n),
      _base(std::move(base)), _opt(opt), _warn(warnings)
  {}

  bool run(std::vector<std::unique_ptr<TensorListPayload>>* out,
           std::string* err);

private:
  FlexData                  _root;
  const std::uint8_t*       _glb_bin = nullptr;
  std::size_t               _glb_n = 0;
  std::string               _base;
  GltfReadOptions           _opt;
  std::vector<std::string>* _warn;
  struct Buf {
    std::vector<std::uint8_t> own;    // a uri's bytes
    const std::uint8_t* p = nullptr;
    std::size_t n = 0;
  };
  std::map<int, Buf> _buffers;

  void
  warn(std::string m)
  {
    if (_warn != nullptr) { _warn->push_back(std::move(m)); }
  }

  FlexData
  arr(std::string_view k, std::size_t i) const
  {
    const FlexData a = get_(_root, k);
    if (!a.is_array() || i >= a.as_array().size()) { return FlexData(); }
    return a.as_array()[i];
  }

  bool buffer(int i, const Buf** out, std::string* err);
  bool view_bytes(int view, const std::uint8_t** p, std::size_t* n,
                  std::size_t* stride, std::string* err);
  bool uri_bytes(std::string_view uri, std::vector<std::uint8_t>* out,
                 std::string* mime, std::string* err);
  // Read accessor `a` as `comps` floats a row; ints are normalized when
  // the accessor says so, else converted as they are.
  bool accessor_f32(int a, int comps, std::vector<float>* out,
                    std::int64_t* count, std::string* err);
  bool accessor_u32(int a, std::vector<std::uint32_t>* out,
                    std::string* err);
  bool texture_item(int tex_index, const char* item_name,
                    TensorListPayload* m, std::string* err);
  void walk(int node, const Mat4& parent,
            std::vector<std::pair<int, Mat4>>* prims_of_nodes, int depth);
};

bool
Reader::buffer(int i, const Buf** out, std::string* err)
{
  auto it = _buffers.find(i);
  if (it != _buffers.end()) { *out = &it->second; return true; }
  const FlexData b = arr("buffers", (std::size_t)i);
  if (!b.is_object()) {
    return fail_(err, fmt("buffer {} does not exist", i)());
  }
  Buf buf;
  if (!has_(b, "uri")) {
    if (i != 0 || _glb_bin == nullptr) {
      return fail_(err, fmt("buffer {} has no uri and no GLB chunk", i)());
    }
    buf.p = _glb_bin;
    buf.n = _glb_n;
  } else {
    std::string mime;
    if (!uri_bytes(get_(b, "uri").as_string(), &buf.own, &mime, err)) {
      return false;
    }
    buf.p = buf.own.data();
    buf.n = buf.own.size();
  }
  const std::int64_t len = get_(b, "byteLength").as_int(-1);
  if (len < 0 || (std::size_t)len > buf.n) {
    return fail_(err, fmt("buffer {} holds {} bytes, says {}", i, buf.n,
                          len)());
  }
  auto& slot = _buffers[i];
  slot = std::move(buf);
  *out = &slot;
  return true;
}

bool
Reader::uri_bytes(std::string_view uri, std::vector<std::uint8_t>* out,
                  std::string* mime, std::string* err)
{
  if (uri.substr(0, 5) == "data:") {
    const auto comma = uri.find(',');
    if (comma == std::string_view::npos
        || uri.substr(0, comma).find(";base64") == std::string_view::npos) {
      return fail_(err, "a data URI that is not base64");
    }
    const auto semi = uri.find(';');
    *mime = std::string(uri.substr(5, semi - 5));
    bool ok = false;
    *out = base64_decode_(uri.substr(comma + 1), &ok);
    if (!ok) { return fail_(err, "a data URI's base64 is broken"); }
    return true;
  }
  if (uri.find("://") != std::string_view::npos) {
    return fail_(err, fmt("'{}' is not a local file (no fetching here)",
                          std::string(uri))());
  }
  const std::string rel = percent_decode_(uri);
  const std::filesystem::path p =
      std::filesystem::path(_base) / std::filesystem::path(rel);
  if (!read_file_(p.string(), out)) {
    return fail_(err, fmt("cannot read '{}'", p.string())());
  }
  *mime = "";
  return true;
}

bool
Reader::view_bytes(int view, const std::uint8_t** p, std::size_t* n,
                   std::size_t* stride, std::string* err)
{
  const FlexData v = arr("bufferViews", (std::size_t)view);
  if (!v.is_object()) {
    return fail_(err, fmt("bufferView {} does not exist", view)());
  }
  const Buf* buf = nullptr;
  if (!buffer((int)get_(v, "buffer").as_int(), &buf, err)) { return false; }
  const std::int64_t off = get_(v, "byteOffset").as_int(0);
  const std::int64_t len = get_(v, "byteLength").as_int(-1);
  if (off < 0 || len < 0 || (std::size_t)(off + len) > buf->n) {
    return fail_(err, fmt("bufferView {} runs past its buffer", view)());
  }
  *p = buf->p + off;
  *n = (std::size_t)len;
  *stride = (std::size_t)get_(v, "byteStride").as_int(0);
  return true;
}

int
comp_bytes_(int ctype)
{
  switch (ctype) {
    case kByte: case kUByte: return 1;
    case kShort: case kUShort: return 2;
    case kUInt: case kFloat: return 4;
  }
  return 0;
}

int
type_comps_(std::string_view t)
{
  if (t == "SCALAR") { return 1; }
  if (t == "VEC2") { return 2; }
  if (t == "VEC3") { return 3; }
  if (t == "VEC4") { return 4; }
  return 0;   // matrices are not vertex data here
}

double
read_comp_(const std::uint8_t* p, int ctype, bool normalized)
{
  switch (ctype) {
    case kFloat: { float f; std::memcpy(&f, p, 4); return f; }
    case kUByte: return normalized ? p[0] / 255.0 : p[0];
    case kByte: {
      const double v = (std::int8_t)p[0];
      return normalized ? std::max(v / 127.0, -1.0) : v;
    }
    case kUShort: {
      std::uint16_t v; std::memcpy(&v, p, 2);
      return normalized ? v / 65535.0 : v;
    }
    case kShort: {
      std::int16_t v; std::memcpy(&v, p, 2);
      return normalized ? std::max(v / 32767.0, -1.0) : (double)v;
    }
    case kUInt: { std::uint32_t v; std::memcpy(&v, p, 4); return v; }
  }
  return 0.0;
}

bool
Reader::accessor_f32(int a, int comps, std::vector<float>* out,
                     std::int64_t* count, std::string* err)
{
  const FlexData acc = arr("accessors", (std::size_t)a);
  if (!acc.is_object()) {
    return fail_(err, fmt("accessor {} does not exist", a)());
  }
  if (has_(acc, "sparse")) {
    return fail_(err, fmt("accessor {} is sparse, which this reader does "
                          "not read", a)());
  }
  const int ctype = (int)get_(acc, "componentType").as_int();
  const int have = type_comps_(get_(acc, "type").as_string());
  const std::int64_t n = get_(acc, "count").as_int(-1);
  const bool norm = get_(acc, "normalized").as_bool(false);
  if (comp_bytes_(ctype) == 0 || have == 0 || n < 0) {
    return fail_(err, fmt("accessor {} has a type this reader does not "
                          "read", a)());
  }
  if (have != comps && !(comps == 4 && have == 3)) {
    return fail_(err, fmt("accessor {} is {} wide, expected {}", a, have,
                          comps)());
  }
  out->assign((std::size_t)n * comps, comps == 4 ? 1.0f : 0.0f);
  *count = n;
  if (!has_(acc, "bufferView")) { return true; }   // all zeros, per spec
  const std::uint8_t* p = nullptr;
  std::size_t len = 0, stride = 0;
  if (!view_bytes((int)get_(acc, "bufferView").as_int(), &p, &len, &stride,
                  err)) {
    return false;
  }
  const std::size_t esz = (std::size_t)comp_bytes_(ctype) * have;
  if (stride == 0) { stride = esz; }
  const std::size_t off = (std::size_t)get_(acc, "byteOffset").as_int(0);
  if (n > 0 && off + (std::size_t)(n - 1) * stride + esz > len) {
    return fail_(err, fmt("accessor {} runs past its bufferView", a)());
  }
  for (std::int64_t i = 0; i < n; ++i) {
    const std::uint8_t* row = p + off + (std::size_t)i * stride;
    for (int c = 0; c < have; ++c) {
      (*out)[(std::size_t)i * comps + c] = (float)read_comp_(
          row + (std::size_t)c * comp_bytes_(ctype), ctype, norm);
    }
  }
  return true;
}

bool
Reader::accessor_u32(int a, std::vector<std::uint32_t>* out,
                     std::string* err)
{
  const FlexData acc = arr("accessors", (std::size_t)a);
  const int ctype = (int)get_(acc, "componentType").as_int();
  if (ctype != kUByte && ctype != kUShort && ctype != kUInt) {
    return fail_(err, fmt("index accessor {} is not unsigned", a)());
  }
  if (has_(acc, "sparse")) {
    return fail_(err, fmt("index accessor {} is sparse", a)());
  }
  const std::int64_t n = get_(acc, "count").as_int(-1);
  if (n < 0) { return fail_(err, "an index accessor without a count"); }
  const std::uint8_t* p = nullptr;
  std::size_t len = 0, stride = 0;
  if (!view_bytes((int)get_(acc, "bufferView").as_int(), &p, &len, &stride,
                  err)) {
    return false;
  }
  const std::size_t esz = (std::size_t)comp_bytes_(ctype);
  if (stride == 0) { stride = esz; }
  const std::size_t off = (std::size_t)get_(acc, "byteOffset").as_int(0);
  if (n > 0 && off + (std::size_t)(n - 1) * stride + esz > len) {
    return fail_(err, fmt("index accessor {} runs past its bufferView",
                          a)());
  }
  out->resize((std::size_t)n);
  for (std::int64_t i = 0; i < n; ++i) {
    (*out)[(std::size_t)i] = (std::uint32_t)read_comp_(
        p + off + (std::size_t)i * stride, ctype, false);
  }
  return true;
}

bool
Reader::texture_item(int tex_index, const char* item, TensorListPayload* m,
                     std::string* err)
{
  const FlexData tex = arr("textures", (std::size_t)tex_index);
  if (!tex.is_object()) {
    return fail_(err, fmt("texture {} does not exist", tex_index)());
  }
  int src = (int)get_(tex, "source").as_int(-1);
  if (src < 0) {
    // An extension's image (KHR_texture_basisu, EXT_texture_webp, ...)
    // in place of `source`.
    const FlexData ext = get_(tex, "extensions");
    if (ext.is_object()) {
      for (auto e : ext.as_object()) {
        const std::int64_t s = get_(e.second, "source").as_int(-1);
        if (s >= 0) { src = (int)s; break; }
      }
    }
  }
  const FlexData img = arr("images", (std::size_t)src);
  if (!img.is_object()) {
    return fail_(err, fmt("texture {} names no image", tex_index)());
  }
  std::vector<std::uint8_t> bytes;
  std::string mime(get_(img, "mimeType").as_string());
  if (has_(img, "bufferView")) {
    const std::uint8_t* p = nullptr;
    std::size_t n = 0, stride = 0;
    if (!view_bytes((int)get_(img, "bufferView").as_int(), &p, &n, &stride,
                    err)) {
      return false;
    }
    bytes.assign(p, p + n);
  } else {
    std::string umime;
    if (!uri_bytes(get_(img, "uri").as_string(), &bytes, &umime, err)) {
      return false;
    }
    if (mime.empty()) { mime = umime; }
  }
  if (mime.empty()) { mime = sniff_mime_(bytes.data(), bytes.size()); }

  TensorBeat t;
  if (_opt.decode_textures) {
    std::vector<std::uint8_t> px;
    int C = 0, H = 0, W = 0;
    std::string derr;
    bool done = mime == "image/png"
        && png_decode(bytes.data(), bytes.size(), &px, &C, &H, &W, &derr);
#ifdef VPIPE_BUILD_APPLE_SILICON
    if (!done) {
      // JPEG, WebP, an interlaced PNG: ImageIO, alpha kept when the
      // file has it.
      auto pic = apple_media::decode_still_bytes(
          bytes.data(), bytes.size(), TensorBeat::DType::U8,
          /*keep_alpha=*/true, nullptr, &derr);
      if (pic) {
        C = (int)pic->shape[0];
        H = (int)pic->shape[1];
        W = (int)pic->shape[2];
        const auto b = pic->materialize_contiguous();
        px.assign(b.begin(), b.end());
        // An opaque picture drops the alpha ImageIO filled in.
        bool opaque = true;
        const std::size_t plane = (std::size_t)H * W;
        for (std::size_t i = 0; C == 4 && i < plane && opaque; ++i) {
          opaque = px[3 * plane + i] == 255;
        }
        if (C == 4 && opaque) { px.resize(3 * plane); C = 3; }
        done = true;
      }
    }
#endif
    if (!done) {
      return fail_(err, fmt("decoding texture {} ({}): {}", tex_index, mime,
                            derr)());
    }
    // Grey to RGB (and grey + alpha to RGBA): the format's textures are
    // 1 (occlusion), 3 or 4 channels.
    const std::size_t plane = (std::size_t)H * W;
    if (C == 1 && std::string_view(item) != kOcclusionTexture) {
      px.resize(3 * plane);
      std::memcpy(px.data() + plane, px.data(), plane);
      std::memcpy(px.data() + 2 * plane, px.data(), plane);
      C = 3;
    } else if (C == 2) {
      std::vector<std::uint8_t> q(4 * plane);
      for (int c = 0; c < 3; ++c) {
        std::memcpy(q.data() + c * plane, px.data(), plane);
      }
      std::memcpy(q.data() + 3 * plane, px.data() + plane, plane);
      px.swap(q);
      C = 4;
    }
    t = make_item(item, TensorBeat::DType::U8, {C, H, W});
    std::memcpy(t.bytes_(), px.data(), px.size());
  } else {
    t = make_encoded_texture(item, std::move(bytes), mime);
  }
  const int smp = (int)get_(tex, "sampler").as_int(-1);
  if (smp >= 0) {
    const FlexData s = arr("samplers", (std::size_t)smp);
    const std::pair<const char*, const char*> keys[] = {
      {"magFilter", "mag_filter"}, {"minFilter", "min_filter"},
      {"wrapS", "wrap_s"}, {"wrapT", "wrap_t"},
    };
    for (const auto& [g, v] : keys) {
      if (has_(s, g)) { set_(t.sideband, v, int_(get_(s, g).as_int())); }
    }
  }
  put_item(*m, std::move(t));
  return true;
}

void
Reader::walk(int node, const Mat4& parent,
             std::vector<std::pair<int, Mat4>>* out, int depth)
{
  if (depth > 256) { warn("the node hierarchy is deeper than 256"); return; }
  const FlexData n = arr("nodes", (std::size_t)node);
  if (!n.is_object()) { return; }
  Mat4 local = identity_();
  const FlexData mat = get_(n, "matrix");
  if (mat.is_array() && mat.as_array().size() == 16) {
    for (int i = 0; i < 16; ++i) { local[i] = mat.as_array()[i].as_real(); }
  } else {
    double t[3] = {0, 0, 0}, s[3] = {1, 1, 1}, q[4] = {0, 0, 0, 1};
    const FlexData T = get_(n, "translation"), S = get_(n, "scale"),
                   R = get_(n, "rotation");
    if (T.is_array() && T.as_array().size() == 3) {
      for (int i = 0; i < 3; ++i) { t[i] = T.as_array()[i].as_real(); }
    }
    if (S.is_array() && S.as_array().size() == 3) {
      for (int i = 0; i < 3; ++i) { s[i] = S.as_array()[i].as_real(); }
    }
    if (R.is_array() && R.as_array().size() == 4) {
      for (int i = 0; i < 4; ++i) { q[i] = R.as_array()[i].as_real(); }
    }
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double r[9] = {
      1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
      2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
      2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y),
    };
    for (int c = 0; c < 3; ++c) {
      for (int rr = 0; rr < 3; ++rr) {
        local[c * 4 + rr] = r[c * 3 + rr] * s[c];
      }
    }
    local[12] = t[0]; local[13] = t[1]; local[14] = t[2];
  }
  const Mat4 world = mul_(parent, local);
  if (has_(n, "mesh")) {
    out->push_back({(int)get_(n, "mesh").as_int(), world});
  }
  const FlexData kids = get_(n, "children");
  if (kids.is_array()) {
    for (std::size_t i = 0; i < kids.as_array().size(); ++i) {
      walk((int)kids.as_array()[i].as_int(), world, out, depth + 1);
    }
  }
}

// One primitive, read into a host-side mesh before it becomes a beat
// (merging needs the arrays).
struct Prim {
  std::vector<float>         pos, nrm, uv, col, tan;
  std::vector<std::uint32_t> idx;
  int                        material = -1;
  std::string                name;
  FlexData                   source;
};

bool
Reader::run(std::vector<std::unique_ptr<TensorListPayload>>* out,
            std::string* err)
{
  {
    const FlexData asset = get_(_root, "asset");
    const std::string ver(get_(asset, "version").as_string());
    if (ver.empty() || ver[0] != '2') {
      return fail_(err, fmt("glTF version '{}', this reader reads 2.x",
                            ver)());
    }
  }
  // Required extensions this reader does not know make the file
  // unreadable by definition: refuse by name.
  {
    const FlexData req = get_(_root, "extensionsRequired");
    static const char* kKnown[] = {
      "KHR_mesh_quantization", "KHR_texture_transform",
      "KHR_materials_emissive_strength", "KHR_materials_unlit",
    };
    if (req.is_array()) {
      for (std::size_t i = 0; i < req.as_array().size(); ++i) {
        const std::string e(req.as_array()[i].as_string());
        bool known = false;
        for (const char* k : kKnown) { known = known || e == k; }
        if (!known) {
          return fail_(err, fmt("the file requires the extension '{}', "
                                "which this reader does not implement",
                                e)());
        }
        if (e == "KHR_texture_transform") {
          warn("KHR_texture_transform is ignored: textures read with "
               "their UVs as stored");
        }
      }
    }
  }

  std::vector<std::pair<int, Mat4>> mesh_nodes;
  {
    std::vector<int> roots;
    const std::int64_t scene = get_(_root, "scene").as_int(0);
    const FlexData sc = arr("scenes", (std::size_t)scene);
    const FlexData sn = get_(sc, "nodes");
    if (sn.is_array()) {
      for (std::size_t i = 0; i < sn.as_array().size(); ++i) {
        roots.push_back((int)sn.as_array()[i].as_int());
      }
    } else {
      // No scene: every node no other node names as a child.
      const FlexData nodes = get_(_root, "nodes");
      const std::size_t nn = nodes.is_array() ? nodes.as_array().size() : 0;
      std::vector<bool> child(nn, false);
      for (std::size_t i = 0; i < nn; ++i) {
        const FlexData k = get_(nodes.as_array()[i], "children");
        if (!k.is_array()) { continue; }
        for (std::size_t j = 0; j < k.as_array().size(); ++j) {
          const auto c = (std::size_t)k.as_array()[j].as_int();
          if (c < nn) { child[c] = true; }
        }
      }
      for (std::size_t i = 0; i < nn; ++i) {
        if (!child[i]) { roots.push_back((int)i); }
      }
      if (nn == 0 && get_(_root, "meshes").is_array()) {
        // Meshes and no nodes: read each mesh untransformed.
        for (std::size_t i = 0; i < get_(_root, "meshes").as_array().size();
             ++i) {
          mesh_nodes.push_back({(int)i, identity_()});
        }
      }
    }
    for (int r : roots) { walk(r, identity_(), &mesh_nodes, 0); }
  }

  std::vector<Prim> prims;
  for (const auto& [mi, M] : mesh_nodes) {
    const FlexData mesh = arr("meshes", (std::size_t)mi);
    const FlexData ps = get_(mesh, "primitives");
    if (!ps.is_array()) { continue; }
    const std::string mname(get_(mesh, "name").as_string());
    for (std::size_t pi = 0; pi < ps.as_array().size(); ++pi) {
      const FlexData p = ps.as_array()[pi];
      const std::int64_t mode = get_(p, "mode").as_int(4);
      const FlexData ext = get_(p, "extensions");
      if (has_(ext, "KHR_draco_mesh_compression")
          || has_(ext, "EXT_meshopt_compression")) {
        warn(fmt("mesh {} primitive {}: compressed (Draco / meshopt), "
                 "which this reader does not decode; skipped", mi, pi)());
        continue;
      }
      if (mode != 4 && mode != 5 && mode != 6) {
        warn(fmt("mesh {} primitive {}: mode {} is not triangles; "
                 "skipped", mi, pi, mode)());
        continue;
      }
      const FlexData at = get_(p, "attributes");
      if (!has_(at, "POSITION")) {
        warn(fmt("mesh {} primitive {}: no POSITION; skipped", mi, pi)());
        continue;
      }
      Prim pr;
      std::string perr;
      std::int64_t V = 0, n = 0;
      if (!accessor_f32((int)get_(at, "POSITION").as_int(), 3, &pr.pos, &V,
                        &perr)) {
        warn(fmt("mesh {} primitive {}: {}; skipped", mi, pi, perr)());
        continue;
      }
      auto optional = [&](const char* g, int comps, std::vector<float>* v) {
        if (!has_(at, g)) { return true; }
        if (!accessor_f32((int)get_(at, g).as_int(), comps, v, &n, &perr)
            || n != V) {
          warn(fmt("mesh {} primitive {}: {} {}; dropped", mi, pi, g,
                   perr.empty() ? "has the wrong count" : perr)());
          v->clear();
          perr.clear();
        }
        return true;
      };
      optional("NORMAL", 3, &pr.nrm);
      optional("TEXCOORD_0", 2, &pr.uv);
      optional("COLOR_0", 4, &pr.col);
      optional("TANGENT", 4, &pr.tan);
      std::vector<std::uint32_t> raw;
      if (has_(p, "indices")) {
        if (!accessor_u32((int)get_(p, "indices").as_int(), &raw, &perr)) {
          warn(fmt("mesh {} primitive {}: {}; skipped", mi, pi, perr)());
          continue;
        }
      } else {
        raw.resize((std::size_t)V);
        for (std::int64_t i = 0; i < V; ++i) {
          raw[(std::size_t)i] = (std::uint32_t)i;
        }
      }
      // Strips and fans to a list, alternate strip triangles flipped to
      // keep their winding.
      if (mode == 4) {
        raw.resize(raw.size() / 3 * 3);
        pr.idx = std::move(raw);
      } else {
        for (std::size_t i = 2; i < raw.size(); ++i) {
          std::uint32_t a, b, c;
          if (mode == 5) {
            a = raw[i - 2]; b = raw[i - 1]; c = raw[i];
            if (i % 2 == 1) { std::swap(a, b); }
          } else {
            a = raw[0]; b = raw[i - 1]; c = raw[i];
          }
          pr.idx.insert(pr.idx.end(), {a, b, c});
        }
      }
      bool bad = false;
      for (std::uint32_t x : pr.idx) { bad = bad || (std::int64_t)x >= V; }
      if (bad) {
        warn(fmt("mesh {} primitive {}: an index past its {} vertices; "
                 "skipped", mi, pi, V)());
        continue;
      }
      // Into the scene's frame: positions by M, normals by its inverse
      // transpose, tangents by M's linear part; a mirroring transform
      // flips the winding back.
      const double* m = M.data();
      double lin[9] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]};
      const double det =
          lin[0] * (lin[4] * lin[8] - lin[7] * lin[5])
        - lin[3] * (lin[1] * lin[8] - lin[7] * lin[2])
        + lin[6] * (lin[1] * lin[5] - lin[4] * lin[2]);
      bool ident = true;
      const Mat4 I = identity_();
      for (int i = 0; i < 16; ++i) { ident = ident && M[i] == I[i]; }
      if (!ident) {
        for (std::size_t i = 0; i < pr.pos.size(); i += 3) {
          const double x = pr.pos[i], y = pr.pos[i + 1], z = pr.pos[i + 2];
          for (int r = 0; r < 3; ++r) {
            pr.pos[i + r] = (float)(m[r] * x + m[4 + r] * y + m[8 + r] * z
                                    + m[12 + r]);
          }
        }
        // Inverse transpose of the linear part: the cofactor matrix over
        // det (only its sign matters once the normal is renormalized).
        auto A = [&](int r, int c) { return lin[c * 3 + r]; };
        const double C[3][3] = {
          {A(1, 1) * A(2, 2) - A(1, 2) * A(2, 1),
           A(1, 2) * A(2, 0) - A(1, 0) * A(2, 2),
           A(1, 0) * A(2, 1) - A(1, 1) * A(2, 0)},
          {A(0, 2) * A(2, 1) - A(0, 1) * A(2, 2),
           A(0, 0) * A(2, 2) - A(0, 2) * A(2, 0),
           A(0, 1) * A(2, 0) - A(0, 0) * A(2, 1)},
          {A(0, 1) * A(1, 2) - A(0, 2) * A(1, 1),
           A(0, 2) * A(1, 0) - A(0, 0) * A(1, 2),
           A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0)},
        };
        const double sgn = det < 0 ? -1.0 : 1.0;
        for (std::size_t i = 0; i < pr.nrm.size(); i += 3) {
          const double x = pr.nrm[i], y = pr.nrm[i + 1], z = pr.nrm[i + 2];
          double o[3];
          for (int r = 0; r < 3; ++r) {
            o[r] = sgn * (C[r][0] * x + C[r][1] * y + C[r][2] * z);
          }
          const double l = std::sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
          for (int r = 0; r < 3; ++r) {
            pr.nrm[i + r] = (float)(l > 0 ? o[r] / l : o[r]);
          }
        }
        for (std::size_t i = 0; i < pr.tan.size(); i += 4) {
          const double x = pr.tan[i], y = pr.tan[i + 1], z = pr.tan[i + 2];
          double o[3];
          for (int r = 0; r < 3; ++r) {
            o[r] = m[r] * x + m[4 + r] * y + m[8 + r] * z;
          }
          const double l = std::sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
          for (int r = 0; r < 3; ++r) {
            pr.tan[i + r] = (float)(l > 0 ? o[r] / l : o[r]);
          }
        }
        if (det < 0) {
          for (std::size_t i = 0; i < pr.idx.size(); i += 3) {
            std::swap(pr.idx[i + 1], pr.idx[i + 2]);
          }
        }
      }
      pr.material = (int)get_(p, "material").as_int(-1);
      pr.name = mname;
      pr.source = FlexData::make_object();
      set_(pr.source, "mesh", int_(mi));
      set_(pr.source, "primitive", int_((std::int64_t)pi));
      prims.push_back(std::move(pr));
    }
  }
  if (prims.empty()) {
    return fail_(err, "the file holds no triangle primitive this reader "
                      "can read");
  }

  // Merge: one material only (or none), concatenated arrays; an
  // attribute only some primitives carry is dropped.
  if (_opt.merge && prims.size() > 1) {
    const int mat0 = prims[0].material;
    for (const auto& p : prims) {
      if (p.material != mat0) {
        const FlexData a =
            arr("materials", (std::size_t)std::max(0, p.material));
        const FlexData b = arr("materials", (std::size_t)std::max(0, mat0));
        if (p.material < 0 || mat0 < 0 || a.to_json() != b.to_json()) {
          return fail_(err, "merge: the primitives carry different "
                            "materials, and a merged mesh keeps one");
        }
      }
    }
    Prim all;
    all.material = mat0;
    all.name = prims[0].name;
    bool nrm = true, uv = true, col = true, tan = true;
    for (const auto& p : prims) {
      nrm = nrm && !p.nrm.empty(); uv = uv && !p.uv.empty();
      col = col && !p.col.empty(); tan = tan && !p.tan.empty();
    }
    for (auto& p : prims) {
      const auto base = (std::uint32_t)(all.pos.size() / 3);
      all.pos.insert(all.pos.end(), p.pos.begin(), p.pos.end());
      if (nrm) { all.nrm.insert(all.nrm.end(), p.nrm.begin(), p.nrm.end()); }
      if (uv) { all.uv.insert(all.uv.end(), p.uv.begin(), p.uv.end()); }
      if (col) { all.col.insert(all.col.end(), p.col.begin(), p.col.end()); }
      if (tan) { all.tan.insert(all.tan.end(), p.tan.begin(), p.tan.end()); }
      for (std::uint32_t x : p.idx) { all.idx.push_back(x + base); }
    }
    all.source = FlexData::make_object();
    set_(all.source, "merged_primitives", int_((std::int64_t)prims.size()));
    prims.clear();
    prims.push_back(std::move(all));
  }

  for (auto& pr : prims) {
    auto mp = std::make_unique<TensorListPayload>();
    FlexData extra = FlexData::make_object();
    if (!pr.name.empty()) { set_(extra, kKeyName, str_(pr.name)); }
    set_(extra, "source", pr.source);
    mp->sideband = make_header("load-mesh", extra);
    const std::int64_t V = (std::int64_t)pr.pos.size() / 3;
    const std::int64_t F = (std::int64_t)pr.idx.size() / 3;
    auto put_f32 = [&](const char* name, const std::vector<float>& v,
                       std::int64_t k) {
      if (v.empty()) { return; }
      TensorBeat t = make_item(name, TensorBeat::DType::F32, {V, k});
      std::memcpy(t.bytes_(), v.data(), v.size() * 4);
      mp->items.push_back(std::move(t));
    };
    put_f32(kPositions, pr.pos, 3);
    {
      TensorBeat t = make_item(kIndices, TensorBeat::DType::U32, {F, 3});
      if (!pr.idx.empty()) {
        std::memcpy(t.bytes_(), pr.idx.data(), pr.idx.size() * 4);
      }
      mp->items.push_back(std::move(t));
    }
    put_f32(kNormals, pr.nrm, 3);
    put_f32(kUv, pr.uv, 2);
    put_f32(kTangents, pr.tan, 4);
    if (!pr.col.empty()) {
      // COLOR_0 as U8 RGBA: what the format stores most compactly and
      // what every glTF reader takes.
      TensorBeat t = make_item(kColors, TensorBeat::DType::U8, {V, 4});
      for (std::size_t i = 0; i < pr.col.size(); ++i) {
        t.bytes_()[i] = (std::uint8_t)std::lround(
            std::clamp(pr.col[i], 0.0f, 1.0f) * 255.0f);
      }
      mp->items.push_back(std::move(t));
    }

    // The material: factors to the header, textures to items.
    if (pr.material >= 0) {
      const FlexData mat = arr("materials", (std::size_t)pr.material);
      FlexData mh = FlexData::make_object();
      const FlexData pbr = get_(mat, "pbrMetallicRoughness");
      if (has_(pbr, "baseColorFactor")) {
        set_(mh, kMatBaseColor, get_(pbr, "baseColorFactor"));
      }
      if (has_(pbr, "metallicFactor")) {
        set_(mh, kMatMetallic, get_(pbr, "metallicFactor"));
      }
      if (has_(pbr, "roughnessFactor")) {
        set_(mh, kMatRoughness, get_(pbr, "roughnessFactor"));
      }
      if (has_(mat, "emissiveFactor")) {
        set_(mh, kMatEmissive, get_(mat, "emissiveFactor"));
      }
      if (has_(mat, "alphaMode")) {
        set_(mh, kMatAlphaMode, get_(mat, "alphaMode"));
      }
      if (has_(mat, "alphaCutoff")) {
        set_(mh, kMatAlphaCutoff, get_(mat, "alphaCutoff"));
      }
      if (has_(mat, "doubleSided")) {
        set_(mh, kMatDoubleSided, get_(mat, "doubleSided"));
      }
      if (has_(mat, "name")) { set_(mh, kMatName, get_(mat, "name")); }
      const std::pair<FlexData, const char*> texs[] = {
        {get_(pbr, "baseColorTexture"), kBaseColorTexture},
        {get_(pbr, "metallicRoughnessTexture"), kMetallicRoughnessTexture},
        {get_(mat, "normalTexture"), kNormalTexture},
        {get_(mat, "occlusionTexture"), kOcclusionTexture},
        {get_(mat, "emissiveTexture"), kEmissiveTexture},
      };
      for (const auto& [ti, item] : texs) {
        if (!ti.is_object()) { continue; }
        if (get_(ti, "texCoord").as_int(0) != 0) {
          warn(fmt("{} reads TEXCOORD_{}; only TEXCOORD_0 is read, so it "
                   "is dropped", item, get_(ti, "texCoord").as_int())());
          continue;
        }
        std::string terr;
        if (!texture_item((int)get_(ti, "index").as_int(), item, mp.get(),
                          &terr)) {
          warn(fmt("{}: {}; dropped", item, terr)());
        }
        if (std::string_view(item) == kNormalTexture && has_(ti, "scale")) {
          set_(mh, kMatNormalScale, get_(ti, "scale"));
        }
        if (std::string_view(item) == kOcclusionTexture
            && has_(ti, "strength")) {
          set_(mh, kMatOcclusion, get_(ti, "strength"));
        }
      }
      set_(mp->sideband, kKeyMaterial, std::move(mh));
    }
    set_(mp->sideband, kKeyBounds, compute_bounds(*mp));
    std::string verr;
    if (!validate(*mp, &verr)) {
      warn(fmt("a primitive does not validate ({}); skipped", verr)());
      continue;
    }
    out->push_back(std::move(mp));
  }
  if (out->empty()) {
    return fail_(err, "no primitive of the file validates");
  }
  return true;
}

}  // namespace

bool
read_gltf_bytes(const std::uint8_t* bytes, std::size_t n,
                const std::string& base_dir, const GltfReadOptions& opt,
                std::vector<std::unique_ptr<TensorListPayload>>* out,
                std::vector<std::string>* warnings, std::string* err)
{
  auto u32 = [&](std::size_t off) {
    std::uint32_t v = 0;
    std::memcpy(&v, bytes + off, 4);
    return v;
  };
  FlexData root;
  const std::uint8_t* bin = nullptr;
  std::size_t bin_n = 0;
  if (n >= 12 && u32(0) == kGlbMagic) {
    if (u32(4) != 2) {
      return fail_(err, fmt("GLB version {}, this reader reads 2",
                            u32(4))());
    }
    const std::size_t total = std::min<std::size_t>(u32(8), n);
    std::size_t off = 12;
    bool have_json = false;
    while (off + 8 <= total) {
      const std::uint32_t len = u32(off), type = u32(off + 4);
      off += 8;
      if (off + len > total) {
        return fail_(err, "a GLB chunk runs past the file");
      }
      if (type == kChunkJson && !have_json) {
        root = FlexData::from_json(std::string_view(
            reinterpret_cast<const char*>(bytes + off), len));
        have_json = true;
      } else if (type == kChunkBin && bin == nullptr) {
        bin = bytes + off;
        bin_n = len;
      }
      off += (len + 3) & ~std::size_t(3);
    }
    if (!have_json) { return fail_(err, "a GLB without a JSON chunk"); }
  } else {
    root = FlexData::from_json(std::string_view(
        reinterpret_cast<const char*>(bytes), n));
  }
  if (!root.is_object()) {
    return fail_(err, "not glTF: the JSON does not parse to an object");
  }
  Reader r(std::move(root), bin, bin_n, base_dir, opt, warnings);
  return r.run(out, err);
}

bool
read_gltf_file(const std::string& path, const GltfReadOptions& opt,
               std::vector<std::unique_ptr<TensorListPayload>>* out,
               std::vector<std::string>* warnings, std::string* err)
{
  std::vector<std::uint8_t> bytes;
  if (!read_file_(path, &bytes)) {
    return fail_(err, fmt("cannot read '{}'", path)());
  }
  const std::string base =
      std::filesystem::path(path).parent_path().string();
  return read_gltf_bytes(bytes.data(), bytes.size(), base, opt, out,
                         warnings, err);
}

namespace {

std::size_t
file_size_(const std::filesystem::path& p)
{
  std::error_code ec;
  const auto n = std::filesystem::file_size(p, ec);
  return ec ? 0 : (std::size_t)n;
}

// A picture's pixel count from its first bytes: PNG's IHDR or a JPEG's
// frame header. 0 when neither says.
std::size_t
picture_pixels_(const std::uint8_t* b, std::size_t n)
{
  auto be32 = [&](std::size_t o) {
    return (std::uint32_t)b[o] << 24 | (std::uint32_t)b[o + 1] << 16 |
           (std::uint32_t)b[o + 2] << 8 | b[o + 3];
  };
  if (n >= 24 && b[0] == 0x89 && b[1] == 'P' && b[2] == 'N') {
    return (std::size_t)be32(16) * be32(20);
  }
  if (n >= 4 && b[0] == 0xFF && b[1] == 0xD8) {
    std::size_t o = 2;
    while (o + 9 < n && b[o] == 0xFF) {
      const int mk = b[o + 1];
      const std::size_t len = (std::size_t)b[o + 2] << 8 | b[o + 3];
      if ((mk >= 0xC0 && mk <= 0xCF) && mk != 0xC4 && mk != 0xC8 &&
          mk != 0xCC) {
        const std::size_t h = (std::size_t)b[o + 5] << 8 | b[o + 6];
        const std::size_t w = (std::size_t)b[o + 7] << 8 | b[o + 8];
        return h * w;
      }
      o += 2 + len;
    }
  }
  return 0;
}

}  // namespace

std::size_t
gltf_read_bytes(const std::string& path, const GltfReadOptions& opt)
{
  // The file, read whole; the JSON parsed.
  const std::size_t fsz = file_size_(path);
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) { return fsz; }
  std::string json;
  std::size_t bin_off = 0;
  std::uint8_t h[20] = {};
  const std::size_t got = std::fread(h, 1, 20, f);
  std::uint32_t w[5];
  std::memcpy(w, h, 20);
  if (got == 20 && w[0] == kGlbMagic && w[4] == kChunkJson) {
    json.resize(w[3]);
    if (std::fread(json.data(), 1, w[3], f) != w[3]) { json.clear(); }
    bin_off = 20 + (std::size_t)w[3] + 8;
  } else {
    json.resize(fsz);
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(json.data(), 1, fsz, f) != fsz) { json.clear(); }
  }
  const FlexData root = FlexData::from_json(json);
  const std::filesystem::path base =
      std::filesystem::path(path).parent_path();
  std::size_t total = fsz + json.size() * 4;   // the text and its tree
  if (!root.is_object()) {
    std::fclose(f);
    return total;
  }
  // External buffers, read whole.
  const FlexData bufs = get_(root, "buffers");
  if (bufs.is_array()) {
    for (const auto& b : bufs.as_array()) {
      if (has_(b, "uri")) {
        total += (std::size_t)get_(b, "byteLength").as_int(0);
      }
    }
  }
  // Every attribute and index accessor a primitive names: read as a
  // vector of 4-byte components, then copied into its beat (at most 4
  // bytes a component) -- and a merge copies the vectors once more.
  std::size_t arrays = 0;
  const FlexData accs = get_(root, "accessors");
  // A colour or tangent is read four wide whatever the file stores.
  auto acc_bytes = [&](std::int64_t a, int min_k) -> std::size_t {
    if (!accs.is_array() || a < 0 ||
        (std::size_t)a >= accs.as_array().size()) {
      return 0;
    }
    const FlexData acc = accs.as_array()[(std::size_t)a];
    const int k = type_comps_(get_(acc, "type").as_string());
    return (std::size_t)std::max<std::int64_t>(get_(acc, "count").as_int(0),
                                               0) *
           (std::size_t)std::max(k, min_k) * 4;
  };
  const FlexData meshes = get_(root, "meshes");
  int n_prims = 0;
  if (meshes.is_array()) {
    for (const auto& m : meshes.as_array()) {
      const FlexData prims = get_(m, "primitives");
      if (!prims.is_array()) { continue; }
      for (const auto& pr : prims.as_array()) {
        ++n_prims;
        const FlexData at = get_(pr, "attributes");
        if (at.is_object()) {
          for (const auto& kv : at.as_object()) {
            const bool wide = kv.first == "COLOR_0" || kv.first == "TANGENT";
            arrays += acc_bytes(kv.second.as_int(-1), wide ? 4 : 1);
          }
        }
        if (has_(pr, "indices")) {
          // A strip or fan is turned into a list beside the raw indices.
          const std::size_t ib = acc_bytes(get_(pr, "indices").as_int(-1), 1);
          arrays += get_(pr, "mode").as_int(4) == 4 ? ib : 4 * ib;
        }
      }
    }
  }
  total += arrays * (opt.merge && n_prims > 1 ? 3 : 2);
  // Images: the encoded bytes copied out (twice: read, then the item); a
  // decode holds its planes three times (PNG: rows, planes, the item) or
  // four (ImageIO's picture and its copy), at four channels.
  const FlexData imgs = get_(root, "images");
  const FlexData views = get_(root, "bufferViews");
  if (imgs.is_array()) {
    for (const auto& im : imgs.as_array()) {
      std::size_t enc = 0, px = 0;
      std::uint8_t head[65536];
      std::size_t hn = 0;
      if (has_(im, "bufferView") && views.is_array()) {
        const std::int64_t v = get_(im, "bufferView").as_int(-1);
        if (v >= 0 && (std::size_t)v < views.as_array().size()) {
          const FlexData bv = views.as_array()[(std::size_t)v];
          enc = (std::size_t)get_(bv, "byteLength").as_int(0);
          if (opt.decode_textures && bin_off > 0) {
            std::fseek(f, (long)(bin_off + (std::size_t)get_(bv,
                                     "byteOffset").as_int(0)), SEEK_SET);
            hn = std::fread(head, 1, std::min(enc, sizeof(head)), f);
          }
        }
      } else if (has_(im, "uri")) {
        const std::string u(get_(im, "uri").as_string());
        enc = u.rfind("data:", 0) == 0 ? u.size()
                                        : file_size_(base / u);
        if (opt.decode_textures && u.rfind("data:", 0) != 0) {
          if (std::FILE* g = std::fopen((base / u).string().c_str(), "rb")) {
            hn = std::fread(head, 1, sizeof(head), g);
            std::fclose(g);
          }
        }
      }
      total += 2 * enc;
      if (opt.decode_textures) {
        px = picture_pixels_(head, hn);
        const bool png = hn >= 4 && head[0] == 0x89 && head[1] == 'P';
        // Unknown size: a 4096^2 picture's worth.
        total += (png ? 12 : 16) * (px > 0 ? px : (std::size_t)4096 * 4096);
      }
    }
  }
  std::fclose(f);
  return total + (1u << 20);
}

}  // namespace vpipe::mesh
