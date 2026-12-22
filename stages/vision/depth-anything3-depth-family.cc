// depth-estimate's Depth Anything 3 family (generative-models/
// depth-anything-3/): any DA3 any-view checkpoint (Small .. Giant). A
// picture is one view; a video is read as clips of `window` views (the
// model attends across a clip's frames), each clip's depth scaled to the
// one before on their `overlap` frames and cross-faded there, since every
// clip has a scale of its own. Depth comes out in the model's own scale
// ("relative" units), resized from the processed size to the picture's,
// with the model's confidence and its estimate of the camera.
//
// The MONO / METRIC models (DA3MONO-LARGE, DA3METRIC-LARGE: the DPT head)
// predict depth alone, with a sky score, and no confidence or camera; their
// sky is set to far as the reference does. A GIVEN focal length (the
// stage's f_px or EXIF) is a picture's camera: K = [f, 0, W/2; 0, f, H/2]
// and the identity world-to-camera, reported on the cameras port; an
// any-view model with a camera encoder is CONDITIONED on it, as
// generate-gaussians conditions it on given cameras; DA3METRIC's depth is
// then in metres (f * depth / 300, f in the processed picture's pixels, the
// reference's rule). A video is not conditioned (a focal length is no
// pose), and its frames carry the given intrinsics alone.
//
// The CAMERAS: each frame's intrinsics in the picture's pixels and its
// world-to-camera matrix. The model's world is a clip's reference view;
// here a video's world is its FIRST frame's camera (a picture's camera
// the identity), each later clip carried onto it through the last frame
// it shares with the clip before -- its translations scaled by the clip's
// depth scale, so cameras and depth stay in one unit (camera-join.h). A
// shared frame's camera is cross-faded as its depth is. Clips that share
// no frame (overlap 0), or follow a clip that came back without cameras,
// cannot be joined: each starts again at its first frame. The anchor is
// one frame, so a frame's pose noise there carries on into the clips
// after it (drift over a long video).

#include "stages/vision/depth-family.h"
#include "stages/vision/camera-join.h"

#include "common/vpipe-format.h"
#include "generative-models/depth-anything-3/metal-depth-anything3.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <utility>

namespace vpipe::depth {

namespace {

using genai::DepthAnything3Params;
using genai::MetalDepthAnything3;

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

bool
params_(const FlexData& cfg, DepthAnything3Params* p, std::string* err)
{
  *p = DepthAnything3Params{};
  if (!DepthAnything3Params::from_flex(cfg, p, err)) { return false; }
  if (p->crops()) {
    return fail_(err, "depth-anything-3: depth-estimate's depth covers the "
                      "whole picture: process_res_method must be "
                      "upper_bound_resize or lower_bound_resize");
  }
  return true;
}

// A planar [h, w] plane resized as torch's bilinear (align_corners false,
// the source coordinate clamped at 0).
void
resize_plane_(const float* src, int sh, int sw, float* dst, int dh, int dw)
{
  const float sy = (float)sh / (float)dh, sx = (float)sw / (float)dw;
  std::vector<int> x0(dw), x1(dw);
  std::vector<float> lx(dw);
  for (int x = 0; x < dw; ++x) {
    const float s = std::max(((float)x + 0.5f) * sx - 0.5f, 0.0f);
    const int i = std::min((int)s, sw - 1);
    x0[x] = i;
    x1[x] = std::min(i + 1, sw - 1);
    lx[x] = s - (float)i;
  }
  for (int y = 0; y < dh; ++y) {
    const float s = std::max(((float)y + 0.5f) * sy - 0.5f, 0.0f);
    const int i = std::min((int)s, sh - 1);
    const int j = std::min(i + 1, sh - 1);
    const float ly = s - (float)i;
    const float* a = src + (std::size_t)i * sw;
    const float* b = src + (std::size_t)j * sw;
    float* o = dst + (std::size_t)y * dw;
    for (int x = 0; x < dw; ++x) {
      const float top = a[x0[x]] + (a[x1[x]] - a[x0[x]]) * lx[x];
      const float bot = b[x0[x]] + (b[x1[x]] - b[x0[x]]) * lx[x];
      o[x] = top + (bot - top) * ly;
    }
  }
}

// One frame's colour planes as bytes (a float picture rounded from
// [0, 1]).
void
to_u8_(const Frame& f, int h, int w, std::vector<std::uint8_t>* out)
{
  const std::size_t n = (std::size_t)3 * h * w;
  out->resize(n);
  if (f.kind == Frame::Kind::kU8) {
    const auto* s = static_cast<const std::uint8_t*>(f.data);
    std::copy(s, s + n, out->begin());
    return;
  }
  auto q = [](float v) {
    return (std::uint8_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f);
  };
  if (f.kind == Frame::Kind::kF32) {
    const auto* s = static_cast<const float*>(f.data);
    for (std::size_t i = 0; i < n; ++i) { (*out)[i] = q(s[i]); }
  } else {
    const auto* s = static_cast<const _Float16*>(f.data);
    for (std::size_t i = 0; i < n; ++i) { (*out)[i] = q((float)s[i]); }
  }
}

class Da3Stream final : public Stream {
public:
  Da3Stream(MetalDepthAnything3* m, DepthAnything3Params p, bool video,
            float f_px)
    : _m(m), _p(std::move(p)), _video(video), _f_px(f_px)
  {
    if (!_video) {
      _p.window = 1;
      _p.overlap = 0;
    }
    MetalDepthAnything3::ref_strategy_from(_p.ref_view_strategy, &_strat);
  }
  int h() const override { return _h; }
  int w() const override { return _w; }

  bool step(Frame f, int h, int w, std::vector<Prediction>* out,
            std::string* err) override
  {
    if (_h == 0) {
      _h = h;
      _w = w;
      _p.processed_size(h, w, &_ph, &_pw);
    }
    std::vector<std::uint8_t> rgb;
    to_u8_(f, h, w, &rgb);
    f.keep.reset();
    View v;
    v.tag = f.tag;
    float tr[4];
    _p.prepare(rgb.data(), h, w, &v.px, tr);
    _views.push_back(std::move(v));
    ++_new;
    if ((int)_views.size() < _p.window) { return true; }
    return clip_(false, out, err);
  }

  bool flush(std::vector<Prediction>* out, std::string* err) override
  {
    if (_new > 0) { return clip_(true, out, err); }
    // A video that ended on a clip's overlap: those frames as they are.
    for (std::size_t j = 0; j < _held.size(); ++j) {
      emit_(_held[j].depth, _held[j].conf, _held[j].sky, _held[j].cam,
            _views[j].tag, FlexData{}, out);
    }
    _held.clear();
    _views.clear();
    return true;
  }

private:
  struct View {
    std::uint64_t tag = 0;
    std::vector<std::uint8_t> px;     // [3, ph, pw]
  };
  // A frame's camera: K at the processed size, w2c in the video's world;
  // either may be missing (a clip the model gave no cameras for).
  struct Cam {
    bool has_K = false, posed = false;
    std::array<float, 9> K{};
    Pose w2c{};
  };
  struct Held {
    std::vector<float> depth, conf;   // [ph, pw], already scaled
    std::vector<float> sky;           // [ph, pw] (DPT)
    Cam cam;                          // this clip's, not cross-faded
  };

  // The views buffered (the last clip's overlap first) through the model.
  bool clip_(bool last, std::vector<Prediction>* out, std::string* err)
  {
    const int n = (int)_views.size();
    MetalDepthAnything3::Input in;
    in.h = _ph;
    in.w = _pw;
    in.ref_strategy = _strat;
    for (const View& v : _views) {
      MetalDepthAnything3::Picture pic;
      pic.data = v.px.data();
      in.views.push_back(pic);
    }
    // A given focal length: the camera at the processed size.
    const auto& mc = _m->config();
    const bool dpt = mc.head == MetalDepthAnything3::Config::Head::kDpt;
    const bool given = _f_px > 0.0f;
    std::array<float, 9> gK{};
    if (given) {
      gK = {_f_px * ((float)_pw / (float)_w), 0.0f, 0.5f * (float)_pw,
            0.0f, _f_px * ((float)_ph / (float)_h), 0.5f * (float)_ph,
            0.0f, 0.0f, 1.0f};
    }
    const std::array<float, 16> eye = {1, 0, 0, 0, 0, 1, 0, 0,
                                       0, 0, 1, 0, 0, 0, 0, 1};
    const bool condition = given && !_video && mc.cam_enc;
    if (condition) {
      in.K.assign((std::size_t)n, gK);
      in.w2c.assign((std::size_t)n, eye);
    }
    MetalDepthAnything3::Result r;
    if (!_m->predict(in, &r, err)) { return false; }
    const std::size_t hw = (std::size_t)_ph * _pw;
    if (dpt && mc.metric && given) {
      // DA3METRIC: metres from the focal length (its README).
      const float k = 0.5f * (gK[0] + gK[4]) / 300.0f;
      for (float& d : r.depth) { d *= k; }
    }
    if (given) {
      // The given camera in place of any estimate: a picture's posed at
      // the identity, a video's frames its intrinsics alone.
      r.K.assign((std::size_t)n, gK);
      if (!_video) {
        r.w2c.assign((std::size_t)n, eye);
      } else {
        r.w2c.clear();
      }
    }
    // This clip's scale against the clip before, on their shared frames:
    // the median ratio of depths both see.
    const int O = (int)_held.size();
    double s = 1.0;
    if (O > 0 && !_metric_(given)) {
      std::vector<float> ratio;
      ratio.reserve((std::size_t)O * hw);
      for (int j = 0; j < O; ++j) {
        const float* a = _held[(std::size_t)j].depth.data();
        const float* b = r.depth.data() + (std::size_t)j * hw;
        for (std::size_t i = 0; i < hw; ++i) {
          if (a[i] > 0.0f && b[i] > 0.0f && std::isfinite(a[i]) &&
              std::isfinite(b[i])) {
            ratio.push_back(a[i] / b[i]);
          }
        }
      }
      if (!ratio.empty()) {
        auto mid = ratio.begin() + (std::ptrdiff_t)(ratio.size() / 2);
        std::nth_element(ratio.begin(), mid, ratio.end());
        s = *mid;
      }
    }
    for (float& d : r.depth) { d = (float)(d * s); }
    // The clip's cameras in the video's world (camera-join.h), anchored
    // on the last shared frame that has one.
    const bool posed = (int)r.w2c.size() == n;
    const bool has_K = (int)r.K.size() == n;
    std::vector<Pose> cams;
    double baseline = std::numeric_limits<double>::quiet_NaN();
    if (posed) {
      std::vector<Pose> own;
      for (const auto& e : r.w2c) { own.push_back(pose_of(e)); }
      std::vector<SharedCamera> shared;
      for (const Held& hd : _held) {
        shared.push_back({hd.cam.posed, hd.cam.w2c});
      }
      cams = join_clip(own, s, shared, &baseline);
    }
    // A joined clip says how: its depth scale against the clip before, and
    // the shared frames' baseline here over there (about 1: the cameras in
    // the depth's units).
    FlexData join;
    if (O > 0) {
      join = FlexData::make_object();
      join.as_object().insert_or_assign("clip_scale",
                                        FlexData::make_real(s));
      if (std::isfinite(baseline)) {
        join.as_object().insert_or_assign("baseline_ratio",
                                          FlexData::make_real(baseline));
      }
    }
    auto cam_of = [&](int j) {
      Cam cm;
      if (has_K) {
        cm.has_K = true;
        cm.K = r.K[(std::size_t)j];
      }
      if (posed) {
        cm.posed = true;
        cm.w2c = cams[(std::size_t)j];
      }
      return cm;
    };
    const int keep = last ? 0 : std::min(_p.overlap, n - 1);
    std::vector<Held> next;
    for (int j = 0; j < n; ++j) {
      std::vector<float> d(r.depth.begin() + (std::ptrdiff_t)(j * hw),
                           r.depth.begin() + (std::ptrdiff_t)((j + 1) * hw));
      std::vector<float> c, sk;
      if (!r.conf.empty()) {
        c.assign(r.conf.begin() + (std::ptrdiff_t)(j * hw),
                 r.conf.begin() + (std::ptrdiff_t)((j + 1) * hw));
      }
      if (!r.sky.empty()) {
        sk.assign(r.sky.begin() + (std::ptrdiff_t)(j * hw),
                  r.sky.begin() + (std::ptrdiff_t)((j + 1) * hw));
      }
      if (j < O) {
        // The shared frames cross-faded from the clip before to this one.
        const float t = (float)(j + 1) / (float)(O + 1);
        const Held& p = _held[(std::size_t)j];
        for (std::size_t i = 0; i < hw; ++i) {
          d[i] = p.depth[i] + (d[i] - p.depth[i]) * t;
        }
        for (std::size_t i = 0; i < c.size() && i < p.conf.size(); ++i) {
          c[i] = p.conf[i] + (c[i] - p.conf[i]) * t;
        }
        for (std::size_t i = 0; i < sk.size() && i < p.sky.size(); ++i) {
          sk[i] = p.sky[i] + (sk[i] - p.sky[i]) * t;
        }
      }
      Cam cm = cam_of(j);
      if (j >= n - keep) {
        Held h;
        h.depth = std::move(d);
        h.conf = std::move(c);
        h.sky = std::move(sk);
        h.cam = cm;
        next.push_back(std::move(h));
        continue;
      }
      if (j < O && cm.posed && _held[(std::size_t)j].cam.posed) {
        // Cross-faded as its depth: from the clip before's camera to this
        // one's (the same at the anchor).
        const double t = (double)(j + 1) / (double)(O + 1);
        cm.w2c = pose_blend(_held[(std::size_t)j].cam.w2c, cm.w2c, t);
      }
      emit_(d, c, sk, cm, _views[(std::size_t)j].tag, join, out);
    }
    _held = std::move(next);
    _views.erase(_views.begin(), _views.end() - keep);
    _new = 0;
    return true;
  }

  // DA3METRIC with a focal length: depth in metres, each clip its own
  // (no clip-to-clip scale).
  bool _metric_(bool given) const
  {
    const auto& mc = _m->config();
    return given && mc.metric &&
           mc.head == MetalDepthAnything3::Config::Head::kDpt;
  }

  void emit_(const std::vector<float>& d, const std::vector<float>& c,
             const std::vector<float>& sk, const Cam& cam,
             std::uint64_t tag, const FlexData& join,
             std::vector<Prediction>* out) const
  {
    Prediction p;
    p.tag = tag;
    p.kind = Prediction::Kind::kDepth;
    p.units = _metric_(_f_px > 0.0f) ? "m" : "relative";
    const std::size_t hw = (std::size_t)_h * _w;
    p.plane.resize(hw);
    resize_plane_(d.data(), _ph, _pw, p.plane.data(), _h, _w);
    if (!c.empty()) {
      p.confidence.resize(hw);
      resize_plane_(c.data(), _ph, _pw, p.confidence.data(), _h, _w);
    }
    if (!sk.empty()) {
      p.sky.resize(hw);
      resize_plane_(sk.data(), _ph, _pw, p.sky.data(), _h, _w);
    }
    p.extra = FlexData::make_object();
    if (join.is_object()) {
      p.extra.as_object().insert_or_assign("camera_join", join);
    }
    if (cam.has_K) {
      // The camera it estimated, in the picture's pixels.
      const std::array<float, 9>& K = cam.K;
      const float sx = (float)_w / (float)_pw, sy = (float)_h / (float)_ph;
      FlexData k = FlexData::make_array();
      const float kk[9] = {K[0] * sx, K[1] * sx, K[2] * sx,
                           K[3] * sy, K[4] * sy, K[5] * sy,
                           K[6],      K[7],      K[8]};
      for (float v : kk) { k.as_array().push_back(FlexData::make_real(v)); }
      p.extra.as_object().insert_or_assign("intrinsics", k);
      p.f_px = kk[0];
      if (cam.posed) {
        p.camera = true;
        std::copy(kk, kk + 9, p.K.begin());
        for (int i = 0; i < 16; ++i) {
          p.w2c[(std::size_t)i] = (float)cam.w2c[(std::size_t)i];
        }
      }
    }
    out->push_back(std::move(p));
  }

  MetalDepthAnything3* _m;
  DepthAnything3Params _p;
  bool _video;
  float _f_px = 0.0f;
  MetalDepthAnything3::RefStrategy _strat =
      MetalDepthAnything3::RefStrategy::kSaddleBalanced;
  int _h = 0, _w = 0, _ph = 0, _pw = 0, _new = 0;
  std::deque<View> _views;
  std::vector<Held> _held;
};

class Da3Runner final : public Runner {
public:
  Da3Runner(std::unique_ptr<MetalDepthAnything3> m, DepthAnything3Params p,
            std::string path, double secs, bool video)
    : _m(std::move(m)), _p(std::move(p)), _path(std::move(path)),
      _secs(secs), _video(video)
  {
  }
  std::string describe() const override
  {
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    const auto& c = _m->config();
    std::string acc = _m->uses_matrix_cores() ? "on the matrix cores"
                                              : "on the steel tiles";
    if (_m->i8_tier() >= 0) {
      acc += fmt(", block projections int8 ({})", kTier[_m->i8_tier()])();
    }
    if (c.sage_attn) {
      acc += c.sage_pv8 ? ", attention int8 (QK and P*V)"
                        : ", attention int8 (QK)";
    }
    const bool dpt = c.head == MetalDepthAnything3::Config::Head::kDpt;
    const char* kind = !dpt ? "any-view" : c.metric ? "metric" : "mono";
    const char* units =
        !dpt ? "the model's own scale (relative)"
        : c.metric ? "metres where the focal length is given (f_px or "
                     "EXIF), else relative"
                   : "the model's own scale (relative), sky set to far";
    return fmt("Depth Anything 3 {} ({}, {} blocks x {}) loaded in {:.1f} s "
               "({} MB held), {}; views at {} ({}); depth in {}{}",
               kind, c.net, c.depth, c.dim, _secs, _m->held_bytes() >> 20,
               acc,
               _p.process_res, _p.process_res_method, units,
               _video ? fmt("; clips of {} views overlapping {}",
                            _p.window, _p.overlap)()
                      : std::string())();
  }
  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return {{_path, _m->held_bytes()}};
  }
  std::unique_ptr<Stream> open(const Use& use, float f_px) override
  {
    return std::make_unique<Da3Stream>(_m.get(), _p, use.video, f_px);
  }
  void release_scratch() override { _m->release_scratch(); }
  int i8_tier() const override { return _m->i8_tier(); }
  int sage_mode() const override
  {
    const auto& c = _m->config();
    return !c.sage_attn ? 0 : c.sage_pv8 ? 2 : 1;
  }

private:
  std::unique_ptr<MetalDepthAnything3> _m;
  DepthAnything3Params _p;
  std::string _path;
  double _secs;
  bool _video;
};

class Da3DepthFamily final : public Family {
public:
  const char* tag() const noexcept override
  {
    return DepthAnything3Params::kFamily;
  }
  const char* name() const noexcept override { return "Depth Anything 3"; }
  bool recognizes(const std::string& path) const override
  {
    return MetalDepthAnything3::recognizes(path);
  }
  bool check_config(const FlexData& cfg, std::string* err) const override
  {
    DepthAnything3Params p;
    return params_(cfg, &p, err);
  }
  static bool config_(const std::string& path, const Accel& a,
                      MetalDepthAnything3::Config* c, std::string* err)
  {
    if (!MetalDepthAnything3::config_from_dir(path, c, err)) { return false; }
    c->i8_tier = a.i8_tier;
    c->autotune = a.autotune;
    c->sage_attn = a.sage_attn;
    c->sage_pv8 = a.sage_pv8;
    return true;
  }
  bool plan(const SessionContextIntf*, const std::string& path,
            const FlexData& cfg, const Accel& a, const Use& use, Plan* out,
            std::string* err) const override
  {
    DepthAnything3Params p;
    MetalDepthAnything3::Config c;
    if (!params_(cfg, &p, err) || !config_(path, a, &c, err)) {
      return false;
    }
    const std::uint64_t wb =
        MetalDepthAnything3::weight_bytes(path, a.i8_tier, err);
    if (wb == 0) { return false; }
    out->weights = {{path, wb}};
    out->confidence = c.head_out > 1;
    out->sky = c.sky;
    const std::uint64_t tr =
        MetalDepthAnything3::load_transient_bytes(path, a.i8_tier, nullptr);
    const int V = use.video ? p.window : 1;
    const int O = use.video && p.window > 1 ? p.overlap : 0;
    out->run_bytes = [p, c, V, O, tr](int h, int w) {
      int ph = 0, pw = 0;
      p.processed_size(h, w, &ph, &pw);
      const std::uint64_t pv = (std::uint64_t)ph * pw;
      const std::uint64_t hw = (std::uint64_t)h * w;
      // The model's working set and result; the clip's prepared views; the
      // overlap's held depth and confidence and the next clip's copies of
      // a frame's; a frame's bytes and a resize's intermediate; a clip's
      // predictions at the picture's size (depth and confidence); a load's
      // largest read.
      return MetalDepthAnything3::scratch_bytes(c, V, ph, pw, false) +
             MetalDepthAnything3::result_bytes(c, V, ph, pw, false) +
             (std::uint64_t)V * pv * 3u +
             (std::uint64_t)(O + 1) * pv * 4u * 2u +
             hw * 3u + 3u * std::max(hw, 4u * pv) +
             (std::uint64_t)V * hw * 4u * 2u +
             (c.sky ? (std::uint64_t)V * pv * 4u * 2u : 0u) + tr;
    };
    return true;
  }
  std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& a, const Use& use,
       std::string* err) const override
  {
    DepthAnything3Params p;
    MetalDepthAnything3::Config c;
    if (!params_(cfg, &p, err) || !config_(path, a, &c, err)) {
      return nullptr;
    }
    auto* mc = session != nullptr ? session->services()->metal_compute()
                                  : nullptr;
    if (mc == nullptr) {
      fail_(err, "no metal-compute backend");
      return nullptr;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto m = MetalDepthAnything3::load(genai::open_weight_set(path, session),
                                       mc, c, err);
    if (!m) { return nullptr; }
    const double secs = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    return std::make_unique<Da3Runner>(std::move(m), p, path, secs,
                                       use.video);
  }
};

}  // namespace

const Family&
depth_anything3_family()
{
  static const Da3DepthFamily f;
  return f;
}

const std::vector<const Family*>&
families()
{
  static const std::vector<const Family*> f = {&depth_pro2_family(),
                                               &depth_anything3_family()};
  return f;
}

const Family*
family_for(const std::string& path)
{
  for (const Family* f : families()) {
    if (f->recognizes(path)) { return f; }
  }
  return nullptr;
}

}  // namespace vpipe::depth
