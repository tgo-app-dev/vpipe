#include "stages/mesh/mesh-format.h"

#include "common/vpipe-format.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace vpipe::mesh {

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

std::string
shape_text_(const TensorBeat& t)
{
  std::string s = "[";
  for (std::size_t i = 0; i < t.shape.size(); ++i) {
    s += (i ? ", " : "") + std::to_string(t.shape[i]);
  }
  return s + "]";
}

// A [V, k] item of one of `dtypes` (k from `ks`), or a [V] one when
// `allow_1d`.
bool
check_vertex_item_(const TensorBeat& t, std::int64_t V,
                   std::initializer_list<TensorBeat::DType> dtypes,
                   std::initializer_list<std::int64_t> ks, bool allow_1d,
                   std::string* err)
{
  const std::string n = item_name(t);
  if (std::find(dtypes.begin(), dtypes.end(), t.dtype) == dtypes.end()) {
    return fail_(err, fmt("'{}' is {}, not a type this item takes", n,
                          t.dtype_name())());
  }
  const bool one = allow_1d && t.shape.size() == 1;
  if (!one && t.shape.size() != 2) {
    return fail_(err, fmt("'{}' is {}, not [V, k]", n, shape_text_(t))());
  }
  if (t.shape[0] != V) {
    return fail_(err, fmt("'{}' has {} rows for {} vertices", n,
                          t.shape[0], V)());
  }
  if (!one && ks.size() > 0
      && std::find(ks.begin(), ks.end(), t.shape[1]) == ks.end()) {
    return fail_(err, fmt("'{}' is {}: the wrong width", n,
                          shape_text_(t))());
  }
  return true;
}

}  // namespace

bool
is_texture_item(std::string_view name) noexcept
{
  for (const char* t : kTextureItems) {
    if (name == t) { return true; }
  }
  return false;
}

std::string
item_name(const TensorBeat& t)
{
  if (!t.sideband.is_object()) { return {}; }
  auto obj = t.sideband.as_object();
  auto it  = obj.find(kItemName);
  if (it == obj.end()) { return {}; }
  return std::string((*it).second.as_string());
}

const TensorBeat*
find_item(const TensorListPayload& m, std::string_view name)
{
  for (const auto& t : m.items) {
    if (item_name(t) == name) { return &t; }
  }
  return nullptr;
}

TensorBeat*
find_item(TensorListPayload& m, std::string_view name)
{
  for (auto& t : m.items) {
    if (item_name(t) == name) { return &t; }
  }
  return nullptr;
}

bool
texture_is_encoded(const TensorBeat& t, std::string* mime)
{
  if (t.dtype != TensorBeat::DType::U8 || t.shape.size() != 1) {
    return false;
  }
  if (!t.sideband.is_object()) { return false; }
  auto obj = t.sideband.as_object();
  auto it  = obj.find(kItemMime);
  if (it == obj.end()) { return false; }
  if (mime != nullptr) { *mime = std::string((*it).second.as_string()); }
  return true;
}

std::array<std::int64_t, 3>
texture_dims(const TensorBeat& t)
{
  if (t.shape.size() == 3) { return {t.shape[0], t.shape[1], t.shape[2]}; }
  return {0, 0, 0};
}

std::int64_t
vertex_count(const TensorListPayload& m)
{
  const TensorBeat* p = find_item(m, kPositions);
  return (p != nullptr && !p->shape.empty()) ? p->shape[0] : 0;
}

std::int64_t
face_count(const TensorListPayload& m)
{
  const TensorBeat* f = find_item(m, kIndices);
  return (f != nullptr && !f->shape.empty()) ? f->shape[0] : 0;
}

bool
validate(const TensorListPayload& m, std::string* err)
{
  if (!m.sideband.is_object()) {
    return fail_(err, "the header (the list's sideband) is not an object");
  }
  {
    auto obj = m.sideband.as_object();
    auto it  = obj.find(kKeyFormat);
    if (it == obj.end() || (*it).second.as_string() != kFormat) {
      return fail_(err, fmt("the header's format is not '{}'", kFormat)());
    }
  }
  const TensorBeat* pos = find_item(m, kPositions);
  const TensorBeat* idx = find_item(m, kIndices);
  if (pos == nullptr) { return fail_(err, "no 'positions' item"); }
  if (idx == nullptr) { return fail_(err, "no 'indices' item"); }
  if (pos->dtype != TensorBeat::DType::F32 || pos->shape.size() != 2
      || pos->shape[1] != 3) {
    return fail_(err, fmt("'positions' is {} {}, not F32 [V, 3]",
                          pos->dtype_name(), shape_text_(*pos))());
  }
  if (idx->dtype != TensorBeat::DType::U32 || idx->shape.size() != 2
      || idx->shape[1] != 3) {
    return fail_(err, fmt("'indices' is {} {}, not U32 [F, 3]",
                          idx->dtype_name(), shape_text_(*idx))());
  }
  if (!pos->is_contiguous() || !idx->is_contiguous()) {
    return fail_(err, "'positions' and 'indices' must be contiguous");
  }
  const std::int64_t V = pos->shape[0];
  if (V > (std::int64_t)std::numeric_limits<std::uint32_t>::max()) {
    return fail_(err, "more vertices than a U32 index can name");
  }
  {
    const auto* ix = reinterpret_cast<const std::uint32_t*>(
        idx->bytes_() + idx->storage_offset * 4);
    const std::size_t n = (std::size_t)idx->shape[0] * 3;
    std::uint32_t hi = 0;
    for (std::size_t i = 0; i < n; ++i) { hi = std::max(hi, ix[i]); }
    if (n > 0 && (std::int64_t)hi >= V) {
      return fail_(err, fmt("an index ({}) is not under the {} vertices",
                            hi, V)());
    }
  }
  using D = TensorBeat::DType;
  for (const auto& t : m.items) {
    const std::string n = item_name(t);
    if (n.empty()) { return fail_(err, "an item has no name"); }
    if (n == kPositions || n == kIndices) { continue; }
    bool ok = true;
    if (n == kNormals) {
      ok = check_vertex_item_(t, V, {D::F32}, {3}, false, err);
    } else if (n == kUv) {
      ok = check_vertex_item_(t, V, {D::F32}, {2}, false, err);
    } else if (n == kColors) {
      if (t.dtype == D::U8) {
        ok = check_vertex_item_(t, V, {D::U8}, {4}, false, err);
      } else {
        ok = check_vertex_item_(t, V, {D::F32}, {3, 4}, false, err);
      }
    } else if (n == kTangents) {
      ok = check_vertex_item_(t, V, {D::F32}, {4}, false, err);
    } else if (is_texture_item(n)) {
      if (texture_is_encoded(t)) { continue; }
      if (t.dtype != D::U8 || t.shape.size() != 3
          || (t.shape[0] != 1 && t.shape[0] != 3 && t.shape[0] != 4)
          || t.shape[1] <= 0 || t.shape[2] <= 0) {
        return fail_(err, fmt("texture '{}' is {} {}: neither planar U8 "
                              "[1|3|4, H, W] nor encoded bytes with a "
                              "mime_type", n, t.dtype_name(),
                              shape_text_(t))());
      }
    } else if (t.sideband.as_object().find(kItemAttribute)
                   != t.sideband.as_object().end()) {
      ok = check_vertex_item_(t, V, {D::F32, D::U8, D::U32}, {}, true,
                              err);
    }
    if (!ok) { return false; }
  }
  return true;
}

FlexData
compute_bounds(const TensorListPayload& m)
{
  float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  const TensorBeat* pos = find_item(m, kPositions);
  if (pos != nullptr && pos->shape.size() == 2 && pos->shape[0] > 0) {
    const float* p = reinterpret_cast<const float*>(
        pos->bytes_() + pos->storage_offset * 4);
    for (int k = 0; k < 3; ++k) { lo[k] = hi[k] = p[k]; }
    for (std::int64_t i = 0; i < pos->shape[0]; ++i) {
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], p[i * 3 + k]);
        hi[k] = std::max(hi[k], p[i * 3 + k]);
      }
    }
  }
  FlexData b = FlexData::make_array();
  for (const float* v : {lo, hi}) {
    FlexData row = FlexData::make_array();
    for (int k = 0; k < 3; ++k) { row.as_array().push_back((double)v[k]); }
    b.as_array().push_back(std::move(row));
  }
  return b;
}

TensorBeat
make_item(std::string_view name, TensorBeat::DType dtype,
          std::vector<std::int64_t> shape)
{
  TensorBeat t;
  t.dtype = dtype;
  t.shape = std::move(shape);
  t.resize_contiguous(t.element_count());
  t.sideband = FlexData::make_object();
  t.sideband.as_object().insert_or_assign(kItemName,
                                          FlexData::make_string(name));
  return t;
}

TensorBeat
make_encoded_texture(std::string_view name, std::vector<std::uint8_t> bytes,
                     std::string_view mime)
{
  TensorBeat t = make_item(name, TensorBeat::DType::U8,
                           {(std::int64_t)bytes.size()});
  if (!bytes.empty()) {
    std::memcpy(t.bytes_(), bytes.data(), bytes.size());
  }
  t.sideband.as_object().insert_or_assign(kItemMime,
                                          FlexData::make_string(mime));
  return t;
}

FlexData
make_header(std::string_view generator, const FlexData& extra)
{
  FlexData h = FlexData::make_object();
  if (extra.is_object()) {
    for (auto e : extra.as_object()) {
      h.as_object().insert_or_assign(std::string(e.first), e.second);
    }
  }
  h.as_object().insert_or_assign(kKeyFormat, FlexData::make_string(kFormat));
  if (!generator.empty()) {
    h.as_object().insert_or_assign(kKeyGenerator,
                                   FlexData::make_string(generator));
  }
  return h;
}

void
put_item(TensorListPayload& m, TensorBeat t)
{
  const std::string n = item_name(t);
  for (auto& x : m.items) {
    if (item_name(x) == n) { x = std::move(t); return; }
  }
  m.items.push_back(std::move(t));
}

std::size_t
host_bytes(const TensorListPayload& m)
{
  std::size_t n = m.sideband.is_null() ? 0 : m.sideband.to_json().size();
  for (const auto& t : m.items) {
    n += t.external ? t.external->byte_size : t.data.size();
  }
  return n;
}

void
compute_vertex_normals(const float* p, std::int64_t V,
                       const std::uint32_t* ix, std::int64_t F, float* n)
{
  std::fill(n, n + V * 3, 0.0f);
  for (std::int64_t f = 0; f < F; ++f) {
    const std::uint32_t a = ix[f * 3], b = ix[f * 3 + 1], c = ix[f * 3 + 2];
    const float e1[3] = {p[b * 3] - p[a * 3], p[b * 3 + 1] - p[a * 3 + 1],
                         p[b * 3 + 2] - p[a * 3 + 2]};
    const float e2[3] = {p[c * 3] - p[a * 3], p[c * 3 + 1] - p[a * 3 + 1],
                         p[c * 3 + 2] - p[a * 3 + 2]};
    // The cross product's length is twice the area: area weighting.
    const float x = e1[1] * e2[2] - e1[2] * e2[1];
    const float y = e1[2] * e2[0] - e1[0] * e2[2];
    const float z = e1[0] * e2[1] - e1[1] * e2[0];
    for (std::uint32_t v : {a, b, c}) {
      n[v * 3] += x; n[v * 3 + 1] += y; n[v * 3 + 2] += z;
    }
  }
  for (std::int64_t v = 0; v < V; ++v) {
    float* q = n + v * 3;
    const float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    if (l > 0.0f) {
      q[0] /= l; q[1] /= l; q[2] /= l;
    } else {
      q[0] = 0.0f; q[1] = 1.0f; q[2] = 0.0f;
    }
  }
}

std::string
describe(const TensorListPayload& m)
{
  std::string s = fmt("{} vertices, {} triangles", vertex_count(m),
                      face_count(m))();
  for (const char* n : {kNormals, kUv, kColors, kTangents}) {
    if (find_item(m, n) != nullptr) { s += ", "; s += n; }
  }
  for (const char* n : kTextureItems) {
    const TensorBeat* t = find_item(m, n);
    if (t == nullptr) { continue; }
    std::string nm(n);
    nm = nm.substr(0, nm.size() - std::string_view("_texture").size());
    std::string mime;
    if (texture_is_encoded(*t, &mime)) {
      s += fmt(", {} ({}, {} bytes)", nm, mime, t->shape[0])();
    } else {
      const auto d = texture_dims(*t);
      s += fmt(", {} {}x{}", nm, d[2], d[1])();
    }
  }
  return s;
}

}  // namespace vpipe::mesh
