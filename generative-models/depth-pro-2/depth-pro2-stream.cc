#include "generative-models/depth-pro-2/depth-pro2-stream.h"

#include "common/vpipe-format.h"

#include <utility>

namespace vpipe {
namespace genai {

bool
DepthPro2Params::from_flex(const FlexData& fd, DepthPro2Params* out,
                           std::string* err)
{
  DepthPro2Params p;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (fd.is_null()) {
    *out = p;
    return true;
  }
  if (!fd.is_object()) { return fail("the model config is not an object"); }
  auto o = fd.as_object();
  if (o.contains("focal_dir")) {
    const FlexData v = o.at("focal_dir");
    if (!v.is_string() || v.as_string("").empty()) {
      return fail("focal_dir must name the estimator, \"auto\" or "
                  "\"none\"");
    }
    p.focal_dir = std::string(v.as_string(""));
  }
  if (o.contains("video_mode")) {
    const std::string m(o.at("video_mode").as_string(""));
    if (m != "buffered" && m != "unbuffered") {
      return fail(fmt("video_mode '{}' is not one of buffered|unbuffered",
                      m)());
    }
    p.buffered = m == "buffered";
  }
  if (o.contains("window")) {
    p.window = (int)o.at("window").as_int(0);
    if (p.window < 1 || p.window > 256) {
      return fail(fmt("window {} is outside 1 .. 256", p.window)());
    }
  }
  if (o.contains("overlap")) {
    p.overlap = (int)o.at("overlap").as_int(-1);
  }
  if (p.buffered && (p.overlap < 0 || p.overlap >= p.window)) {
    return fail(fmt("overlap {} must be from 0 to window - 1 = {}",
                    p.overlap, p.window - 1)());
  }
  *out = std::move(p);
  return true;
}

DepthPro2Stream::DepthPro2Stream(MetalDepthPro2* depth,
                                 MetalDepthPro2* focal, int window,
                                 int overlap, float f_px, bool buffered)
  : _depth(depth), _focal(focal), _window(window < 1 ? 1 : window),
    _overlap(buffered ? overlap : 0), _clip(buffered ? _window : 1),
    _f_px(f_px > 0.0f ? f_px : 0.0f)
{
  if (!buffered) {
    _cache = std::make_unique<MetalDepthPro2::Cache>(_window);
  }
  if (_overlap < 0 || _overlap >= _clip) { _overlap = 0; }
}

DepthPro2Stream::~DepthPro2Stream() = default;

bool
DepthPro2Stream::step(Frame f, int h, int w, std::vector<Prediction>* out,
                      std::string* err)
{
  if (!_frames.empty() && (h != _h || w != _w)) {
    if (err != nullptr) {
      *err = fmt("a {}x{} frame after {}x{} ones: a stream is one size",
                 w, h, _w, _h)();
    }
    return false;
  }
  _h = h;
  _w = w;
  _frames.push_back(std::move(f));
  while ((int)_frames.size() > _clip) { _frames.pop_front(); }
  ++_new;
  if ((int)_held.size() + _new < _clip) { return true; }
  return predict_((int)_frames.size(), _overlap, out, err);
}

bool
DepthPro2Stream::flush(std::vector<Prediction>* out, std::string* err)
{
  if (_new == 0) {
    // The frames held come from a full clip: the focal length is set.
    emit_((int)_held.size(), _f_px, out);
    return true;
  }
  // With overlap, the last clip is pulled back to a full window over
  // frames already returned.
  return predict_(_overlap > 0 ? (int)_frames.size() : _new, 0, out, err);
}

bool
DepthPro2Stream::focal_(const std::vector<MetalDepthPro2::Picture>& pics,
                        float* f, std::string* err)
{
  *f = _f_px;
  if (_f_px > 0.0f || _focal == nullptr) { return true; }
  std::vector<std::array<float, 2>> fov;
  if (!_focal->fov(pics, _h, _w, &fov, err)) { return false; }
  _fovs.insert(_fovs.end(), fov.begin(), fov.end());
  *f = MetalDepthPro2::median_focal_px(_fovs, _h, _w);
  if ((int)_fovs.size() >= _window) { _f_px = *f; }
  return true;
}

bool
DepthPro2Stream::predict_(int length, int keep, std::vector<Prediction>* out,
                          std::string* err)
{
  const int n = (int)_frames.size();
  std::vector<MetalDepthPro2::Picture> pics;
  std::vector<std::uint64_t> tags;
  for (int i = n - length; i < n; ++i) {
    pics.push_back(_frames[(std::size_t)i].pic);
    tags.push_back(_frames[(std::size_t)i].tag);
  }
  std::vector<float> inv;
  if (!_depth->predict(pics, _h, _w, _cache.get(), &inv, err)) {
    return false;
  }
  float f = 0.0f;
  if (!focal_(pics, &f, err)) { return false; }
  // Drop the frames already returned.
  const std::size_t hw = (std::size_t)_h * _w;
  const int held = (int)_held.size();
  const int skip = length - held - _new;
  _new = 0;
  if (held > 0) {
    // linspace(1, 0, held + 2)[1:-1], as torch computes it in float32.
    const int steps = held + 2;
    const float stp = -1.0f / (float)(steps - 1);
    for (int k = 0; k < held; ++k) {
      const int i = k + 1;
      const float r = i < steps / 2 ? 1.0f + stp * (float)i
                                    : 0.0f - stp * (float)(steps - 1 - i);
      float* p = _held[(std::size_t)k].inv.data();
      const float* q = inv.data() + (std::size_t)(skip + k) * hw;
      for (std::size_t j = 0; j < hw; ++j) {
        p[j] = r * p[j] + (1.0f - r) * q[j];
      }
    }
  }
  for (int k = skip + held; k < length; ++k) {
    Held hd;
    hd.inv.assign(inv.begin() + (std::ptrdiff_t)((std::size_t)k * hw),
                  inv.begin() + (std::ptrdiff_t)((std::size_t)(k + 1) * hw));
    hd.tag = tags[(std::size_t)k];
    _held.push_back(std::move(hd));
  }
  emit_((int)_held.size() - keep, f, out);
  return true;
}

void
DepthPro2Stream::emit_(int count, float f, std::vector<Prediction>* out)
{
  for (int i = 0; i < count; ++i) {
    Prediction p;
    p.inv = std::move(_held[(std::size_t)i].inv);
    p.tag = _held[(std::size_t)i].tag;
    p.f_px = f;
    out->push_back(std::move(p));
  }
  _held.erase(_held.begin(), _held.begin() + count);
}

}  // namespace genai
}  // namespace vpipe
