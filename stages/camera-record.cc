#include "stages/camera-record.h"

#include "common/vpipe-format.h"

#include <utility>

namespace vpipe::camera_record {

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

}  // namespace

FlexData
cameras_to_flex(const std::vector<Camera>& cams)
{
  FlexData fd = FlexData::make_object();
  fd.as_object().insert_or_assign("format",
                                  FlexData::make_string(kFormat));
  FlexData views = FlexData::make_array();
  for (const Camera& c : cams) {
    FlexData v = FlexData::make_object();
    v.as_object().insert_or_assign("width", FlexData::make_int(c.width));
    v.as_object().insert_or_assign("height", FlexData::make_int(c.height));
    auto mat = [](const float* m, int n) {
      FlexData a = FlexData::make_array();
      for (int i = 0; i < n; ++i) {
        a.as_array().push_back(FlexData::make_real(m[i]));
      }
      return a;
    };
    if (c.has_intrinsics) {
      v.as_object().insert_or_assign("intrinsics", mat(c.K, 9));
    }
    if (c.has_extrinsics) {
      v.as_object().insert_or_assign("extrinsics", mat(c.w2c, 16));
    }
    views.as_array().push_back(v);
  }
  fd.as_object().insert_or_assign("views", views);
  return fd;
}

bool
cameras_from_flex(const FlexData& fd, std::vector<Camera>* out,
                  std::string* err)
{
  out->clear();
  if (!fd.is_object() || !fd.as_object().contains("views") ||
      !fd.as_object().at("views").is_array()) {
    return fail_(err, fmt("not a {} record ({{views: [...]}})",
                          kFormat)());
  }
  const FlexData views = fd.as_object().at("views");
  auto av = views.as_array();
  for (std::size_t i = 0; i < av.size(); ++i) {
    const FlexData e = av.at(i);
    if (!e.is_object()) {
      return fail_(err, fmt("camera {} is not an object", i)());
    }
    auto o = e.as_object();
    Camera c;
    c.width = o.contains("width") ? (int)o.at("width").as_int(0) : 0;
    c.height = o.contains("height") ? (int)o.at("height").as_int(0) : 0;
    auto mat = [&](const char* k, float* m, int n, bool* has) {
      if (!o.contains(k)) { return true; }
      const FlexData a = o.at(k);
      if (!a.is_array() || (int)a.as_array().size() != n) {
        return fail_(err, fmt("camera {}'s '{}' is not {} numbers", i, k,
                              n)());
      }
      for (int j = 0; j < n; ++j) {
        m[j] = (float)a.as_array().at((std::size_t)j).as_real(0.0);
      }
      *has = true;
      return true;
    };
    if (!mat("intrinsics", c.K, 9, &c.has_intrinsics) ||
        !mat("extrinsics", c.w2c, 16, &c.has_extrinsics)) {
      return false;
    }
    out->push_back(c);
  }
  return true;
}

}  // namespace vpipe::camera_record
