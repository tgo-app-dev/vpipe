#include "stages/mesh/pixal3d-views.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "stages/mesh/png-codec.h"

#if defined(__APPLE__)
#include "apple-silicon/media/image-io.h"
#endif

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace vpipe {

namespace fs = std::filesystem;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

bool
read_json_(const std::string& path, fs::path* dir, FlexData* d,
           std::string* err)
{
  fs::path p(path);
  std::error_code ec;
  if (fs::is_directory(p, ec)) { p /= "transforms.json"; }
  std::ifstream f(p);
  if (!f) {
    return fail_(err, fmt("pixal3d: no transforms.json at '{}'", path)());
  }
  std::stringstream ss;
  ss << f.rdbuf();
  *d = FlexData::from_json(ss.str());
  *dir = p.parent_path();
  if (!d->is_object() || !d->as_object().contains("frames") ||
      !d->as_object().at("frames").is_array()) {
    return fail_(err, fmt("pixal3d: '{}' holds no frames", p.string())());
  }
  return true;
}

}  // namespace

bool
read_pixal3d_views(const std::string& path, int num,
                   std::vector<genai::MetalPixal3dCondition::View>* out,
                   float* mesh_scale, std::string* err)
{
  fs::path dir;
  FlexData d;
  if (!read_json_(path, &dir, &d, err)) { return false; }
  const auto& top = d.as_object();
  *mesh_scale = top.contains("mesh_scale")
                    ? (float)top.at("mesh_scale").as_real(1.0) : 1.0f;
  const FlexData frames = top.at("frames");
  const auto& fa = frames.as_array();
  const std::size_t n =
      num > 0 ? std::min<std::size_t>((std::size_t)num, fa.size())
              : fa.size();
  if (n == 0) { return fail_(err, "pixal3d: transforms.json has no frames"); }
  out->clear();
  for (std::size_t i = 0; i < n; ++i) {
    const FlexData fr = fa[i];
    if (!fr.is_object()) { return fail_(err, "pixal3d: a frame is not an "
                                             "object"); }
    const auto& o = fr.as_object();
    genai::MetalPixal3dCondition::View v;
    const FlexData fov = o.contains("camera_angle_x")
                             ? o.at("camera_angle_x")
                             : (top.contains("camera_angle_x")
                                    ? top.at("camera_angle_x") : FlexData());
    v.fov = (float)fov.as_real(0.0);
    if (!o.contains("transform_matrix") || !o.contains("file_path")) {
      return fail_(err, fmt("pixal3d: frame {} has no file_path or "
                            "transform_matrix", i)());
    }
    const FlexData tm = o.at("transform_matrix");
    bool ok = tm.is_array() && tm.as_array().size() == 4;
    for (int r = 0; ok && r < 4; ++r) {
      const FlexData row = tm.as_array()[(std::size_t)r];
      ok = row.is_array() && row.as_array().size() == 4;
      for (int c = 0; ok && c < 4; ++c) {
        v.c2w[(std::size_t)(r * 4 + c)] =
            (float)row.as_array()[(std::size_t)c].as_real(0.0);
      }
    }
    if (!ok) {
      return fail_(err, fmt("pixal3d: frame {}'s transform_matrix is not "
                            "4 x 4", i)());
    }
    const fs::path file = dir / std::string(o.at("file_path").as_string(""));
    // A PNG through the exact codec (ImageIO draws through a premultiplied
    // bitmap, which moves a translucent pixel's colour by a level where
    // Pillow reads it straight); anything else through ImageIO.
    {
      std::ifstream pf(file, std::ios::binary);
      std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(pf)),
                                      std::istreambuf_iterator<char>());
      std::vector<std::uint8_t> px;
      int C = 0, H = 0, W = 0;
      std::string e;
      if (bytes.size() > 8 &&
          mesh::png_decode(bytes.data(), bytes.size(), &px, &C, &H, &W,
                           &e)) {
        if (C != 2 && C != 4) {
          return fail_(err, fmt("pixal3d: '{}' has no alpha: a view's "
                                "background must be cut out (transparent)",
                                file.string())());
        }
        const std::size_t pl = (std::size_t)H * W;
        v.w = W;
        v.h = H;
        if (C == 4) {
          v.rgba = std::move(px);
        } else {
          v.rgba.resize(4 * pl);
          for (int c = 0; c < 3; ++c) {
            std::memcpy(v.rgba.data() + c * pl, px.data(), pl);
          }
          std::memcpy(v.rgba.data() + 3 * pl, px.data() + pl, pl);
        }
        out->push_back(std::move(v));
        continue;
      }
    }
#if defined(__APPLE__)
    apple_media::StillInfo info;
    std::string e;
    if (!apple_media::probe_still(file.string(), &info, &e)) {
      return fail_(err, fmt("pixal3d: frame {}: {}", i, e)());
    }
    if (!info.has_alpha) {
      return fail_(err, fmt("pixal3d: '{}' has no alpha: a view's "
                            "background must be cut out (transparent)",
                            file.string())());
    }
    auto pic = apple_media::read_still(file.string(), TensorBeat::DType::U8,
                                       /*keep_alpha=*/true, nullptr, &e);
    if (!pic) { return fail_(err, fmt("pixal3d: frame {}: {}", i, e)()); }
    v.h = (int)pic->shape[1];
    v.w = (int)pic->shape[2];
    const auto b = pic->materialize_contiguous();
    v.rgba.assign(b.begin(), b.end());
#else
    return fail_(err, "pixal3d: reading views needs ImageIO");
#endif
    out->push_back(std::move(v));
  }
  return true;
}

int
pixal3d_views_count(const std::string& path, int num)
{
  fs::path dir;
  FlexData d;
  std::string err;
  if (!read_json_(path, &dir, &d, &err)) { return 0; }
  const FlexData frames = d.as_object().at("frames");
  const std::size_t n = frames.as_array().size();
  return (int)(num > 0 ? std::min<std::size_t>((std::size_t)num, n) : n);
}

std::uint64_t
pixal3d_views_bytes(const std::string& path, int num)
{
  fs::path dir;
  FlexData d;
  std::string err;
  if (!read_json_(path, &dir, &d, &err)) { return 0; }
  const FlexData frames = d.as_object().at("frames");
  const auto& fa = frames.as_array();
  const std::size_t n =
      num > 0 ? std::min<std::size_t>((std::size_t)num, fa.size())
              : fa.size();
  std::uint64_t s = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const FlexData fr = fa[i];
    if (!fr.is_object() || !fr.as_object().contains("file_path")) {
      continue;
    }
#if defined(__APPLE__)
    apple_media::StillInfo info;
    std::string e;
    const fs::path file =
        dir / std::string(fr.as_object().at("file_path").as_string(""));
    if (apple_media::probe_still(file.string(), &info, &e)) {
      s += (std::uint64_t)info.width * info.height * 4;
    }
#endif
  }
  return s;
}

}  // namespace vpipe
