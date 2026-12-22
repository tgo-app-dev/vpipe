// generate-gaussians' Depth Anything 3 family: N views (and, optionally,
// their cameras) to one Gaussian a pixel of each, through the Giant
// models' Gaussian head (generative-models/depth-anything-3/).

#include "stages/gaussians/gaussians-family.h"

#include "common/vpipe-format.h"
#include "generative-models/depth-anything-3/metal-depth-anything3.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace vpipe::gaussians {

namespace {

using genai::DepthAnything3Params;
using genai::MetalDepthAnything3;

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

// torch.quantile's 'linear': the sorted values at q (n - 1), interpolated.
float
quantile_(std::vector<float> v, double q)
{
  if (v.empty()) { return 0.0f; }
  std::sort(v.begin(), v.end());
  const double pos = q * (double)(v.size() - 1);
  const std::size_t lo = (std::size_t)std::floor(pos);
  const std::size_t hi = std::min(lo + 1, v.size() - 1);
  const double t = pos - (double)lo;
  return (float)((double)v[lo] + t * ((double)v[hi] - (double)v[lo]));
}

class Da3Runner final : public Runner {
public:
  Da3Runner(std::unique_ptr<MetalDepthAnything3> m, DepthAnything3Params p,
            std::string path)
    : _m(std::move(m)), _p(std::move(p)), _path(std::move(path))
  {
  }

  std::string describe() const override
  {
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    const auto& c = _m->config();
    std::string acc = _m->uses_matrix_cores() ? "on the matrix cores" : "";
    if (_m->i8_tier() >= 0) {
      acc += fmt("{}int8 {}", acc.empty() ? "" : ", ",
                 kTier[_m->i8_tier()])();
    }
    if (c.sage_attn) {
      acc += fmt("{}SageAttention{}", acc.empty() ? "" : ", ",
                 c.sage_pv8 ? " + int8 P*V" : "")();
    }
    return fmt("Depth Anything 3 ({}, {} blocks): views at {} ({}), "
               "reference view {}, SH degree {}, border {}, depth kept to "
               "the {} quantile; {} MB held{}{}",
               c.net, c.depth, _p.process_res, _p.process_res_method,
               _p.ref_view_strategy, _p.sh_degree,
               _p.prune_border ? "trimmed" : "kept", _p.depth_percentile,
               _m->held_bytes() >> 20, acc.empty() ? "" : "; ", acc)();
  }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return {{_path, _m->held_bytes()}};
  }

  void release_scratch() override { _m->release_scratch(); }

  bool generate(const Input& in, Output* out, std::string* err,
                const Progress& progress, const Stop& stop) override
  {
    const int V = (int)in.views.size();
    if (V < 1) { return fail_(err, "Depth Anything 3: no view"); }
    const int h = in.views[0].height, w = in.views[0].width;
    for (const View& v : in.views) {
      if (v.height != h || v.width != w) {
        return fail_(err, "Depth Anything 3: every view of one size");
      }
    }
    int ph = 0, pw = 0;
    _p.processed_size(h, w, &ph, &pw);
    *out = Output{};
    out->prepared.resize((std::size_t)V);
    out->prepared_width = pw;
    out->prepared_height = ph;
    float tr[4] = {1, 1, 0, 0};
    for (int v = 0; v < V; ++v) {
      // The colour planes (alpha dropped, as PIL's convert("RGB")).
      _p.prepare(in.views[(std::size_t)v].pixels, h, w,
                 &out->prepared[(std::size_t)v], tr);
    }
    MetalDepthAnything3::Input mi;
    mi.h = ph;
    mi.w = pw;
    for (const auto& p : out->prepared) {
      MetalDepthAnything3::Picture pic;
      pic.data = p.data();
      mi.views.push_back(pic);
    }
    MetalDepthAnything3::ref_strategy_from(_p.ref_view_strategy,
                                           &mi.ref_strategy);
    mi.gaussians = true;
    bool posed = _p.use_cameras && (int)in.cameras.size() == V;
    for (const Camera& c : in.cameras) {
      posed = posed && c.has_intrinsics && c.has_extrinsics;
    }
    if (posed) {
      for (const Camera& c : in.cameras) {
        // The camera's own picture size when it says one.
        const float cw = c.width > 0 ? (float)c.width : (float)w;
        const float ch = c.height > 0 ? (float)c.height : (float)h;
        std::array<float, 9> K;
        std::copy(c.K, c.K + 9, K.begin());
        for (int j = 0; j < 3; ++j) {
          K[j] *= (float)w / cw * tr[0];
          K[3 + j] *= (float)h / ch * tr[1];
        }
        K[2] -= tr[2];
        K[5] -= tr[3];
        std::array<float, 16> e;
        std::copy(c.w2c, c.w2c + 16, e.begin());
        mi.K.push_back(K);
        mi.w2c.push_back(e);
      }
    }
    MetalDepthAnything3::Result r;
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t f0 = _m->flops_counted();
    if (!_m->predict(mi, &r, err, progress, stop)) { return false; }
    const double secs = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    build_cloud_(r, &out->cloud);
    for (int v = 0; v < V; ++v) {
      Camera c;
      c.width = pw;
      c.height = ph;
      c.has_intrinsics = c.has_extrinsics = true;
      std::copy(r.K[(std::size_t)v].begin(), r.K[(std::size_t)v].end(),
                c.K);
      std::copy(r.w2c[(std::size_t)v].begin(), r.w2c[(std::size_t)v].end(),
                c.w2c);
      out->cameras.push_back(c);
    }
    FlexData x = FlexData::make_object();
    auto o = x.as_object();
    o.insert_or_assign("da3_views", FlexData::make_int(V));
    o.insert_or_assign("da3_width", FlexData::make_int(pw));
    o.insert_or_assign("da3_height", FlexData::make_int(ph));
    o.insert_or_assign("da3_reference_view",
                       FlexData::make_int(r.ref_view));
    o.insert_or_assign("da3_posed", FlexData::make_bool(posed));
    if (posed) {
      o.insert_or_assign("da3_pose_scale",
                         FlexData::make_real(r.pose_scale));
    }
    out->extra = x;
    out->phases.push_back({"depth-anything-3", secs,
                           (double)(_m->flops_counted() - f0)});
    out->i8_gemms = _m->i8_gemms();
    return true;
  }

private:
  // The reference's export (gsply_helpers.save_gaussian_ply): each view's
  // border trimmed, its farthest Gaussians dropped, every Nth view's
  // kept; the harmonics to the asked degree. The model's means are in the
  // first camera's world, OpenCV's frame; the cloud goes out in glTF's.
  void build_cloud_(const MetalDepthAnything3::Result& r, Cloud* c) const
  {
    const auto& g = r.gaussians;
    const int V = r.views, H = r.h, W = r.w, d_sh = g.d_sh;
    const int deg = std::min(_p.sh_degree, _m->config().sh_degree);
    const int K = (deg + 1) * (deg + 1);
    const std::size_t hw = (std::size_t)H * W;
    const int th = _p.prune_border ? (int)(8.0 / 256.0 * H) : 0;
    const int tw = _p.prune_border ? (int)(8.0 / 256.0 * W) : 0;
    *c = Cloud{};
    c->sh_degree = deg;
    for (int v = 0; v < V; v += _p.views_interval) {
      float lim = INFINITY;
      if (_p.depth_percentile < 1.0) {
        std::vector<float> d(r.depth.begin() + (std::ptrdiff_t)(v * hw),
                             r.depth.begin() +
                                 (std::ptrdiff_t)((v + 1) * hw));
        lim = quantile_(std::move(d), _p.depth_percentile);
      }
      for (int y = th; y < H - th; ++y) {
        for (int x = tw; x < W - tw; ++x) {
          const std::size_t p = (std::size_t)v * hw + (std::size_t)y * W + x;
          if (!(r.depth[p] <= lim)) { continue; }
          for (int k = 0; k < 3; ++k) {
            c->positions.push_back(g.means[p * 3 + k]);
            c->scales.push_back(g.scales[p * 3 + k]);
          }
          // The four numbers as the reference writes them (rot_0..3).
          for (int k = 0; k < 4; ++k) {
            c->rotations.push_back(g.rotations[p * 4 + k]);
          }
          c->opacities.push_back(g.opacities[p]);
          for (int k = 0; k < K; ++k) {
            for (int ch = 0; ch < 3; ++ch) {
              c->sh.push_back(
                  g.sh[(p * 3 + (std::size_t)ch) * (std::size_t)d_sh + k]);
            }
          }
        }
      }
    }
    convert_frame(c, Frame::kOpenCv);
  }

  std::unique_ptr<MetalDepthAnything3> _m;
  DepthAnything3Params _p;
  std::string _path;
};

class Da3Family final : public Family {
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
    return DepthAnything3Params::from_flex(cfg, &p, err);
  }
  Requirements requirements(const FlexData&) const override
  {
    Requirements r;
    r.min_views = 1;
    r.max_views = 256;
    r.takes_cameras = true;
    return r;
  }
  static bool config_(const std::string& path, const Accel& a,
                      MetalDepthAnything3::Config* c, std::string* err)
  {
    if (!MetalDepthAnything3::config_from_dir(path, c, err)) { return false; }
    if (!c->gs) {
      return fail_(err, "Depth Anything 3: this checkpoint has no Gaussian "
                        "head -- only the Giant models (DA3-GIANT, "
                        "DA3-GIANT-1.1) make Gaussians");
    }
    c->i8_tier = a.i8_tier;
    c->autotune = a.autotune;
    c->sage_attn = a.sage_attn;
    c->sage_pv8 = a.sage_pv8;
    return true;
  }
  bool plan(const std::string& path, const FlexData& cfg, const Accel& a,
            Plan* out, std::string* err) const override
  {
    DepthAnything3Params p;
    MetalDepthAnything3::Config c;
    if (!DepthAnything3Params::from_flex(cfg, &p, err) ||
        !config_(path, a, &c, err)) {
      return false;
    }
    const std::uint64_t wb =
        MetalDepthAnything3::weight_bytes(path, a.i8_tier, err);
    if (wb == 0) { return false; }
    out->weights = {{path, wb}};
    // The shipped video graph's group: 12 views a cloud.
    out->launch_views = 12;
    const std::uint64_t tr =
        MetalDepthAnything3::load_transient_bytes(path, a.i8_tier, nullptr);
    out->run_bytes = [p, c, tr](int views, int h, int w) {
      const int V = std::max(views, 1);
      int ph = 0, pw = 0;
      p.processed_size(h, w, &ph, &pw);
      const std::uint64_t pv = (std::uint64_t)V * ph * pw;
      const int K = (c.sh_degree + 1) * (c.sh_degree + 1);
      // The model's working set and result, the prepared views, a
      // resize's intermediate (one view, the source and the larger size),
      // the cloud before the frame change, and a load's largest read.
      return MetalDepthAnything3::scratch_bytes(c, V, ph, pw, true) +
             MetalDepthAnything3::result_bytes(c, V, ph, pw, true) +
             pv * 3u +
             (std::uint64_t)3u * std::max<std::uint64_t>(
                                     (std::uint64_t)h * w, 4u * ph * pw) +
             pv * (3u + 3u + 4u + 1u + 3u * (std::uint64_t)K) * 4u + tr;
    };
    return true;
  }
  std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& a, std::string* err) const override
  {
    DepthAnything3Params p;
    MetalDepthAnything3::Config c;
    if (!DepthAnything3Params::from_flex(cfg, &p, err) ||
        !config_(path, a, &c, err)) {
      return nullptr;
    }
    auto* mc = session != nullptr ? session->services()->metal_compute()
                                  : nullptr;
    if (mc == nullptr) {
      fail_(err, "no Metal device");
      return nullptr;
    }
    auto m = MetalDepthAnything3::load(genai::open_weight_set(path, session),
                                       mc, c, err);
    if (!m) { return nullptr; }
    return std::make_unique<Da3Runner>(std::move(m), p, path);
  }
};

}  // namespace

const Family&
depth_anything3_family()
{
  static const Da3Family f;
  return f;
}

}  // namespace vpipe::gaussians
