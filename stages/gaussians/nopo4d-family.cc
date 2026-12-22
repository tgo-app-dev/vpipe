// generate-gaussians' NoPo4D family: unposed views of a moving scene --
// C cameras x F frames, camera-major -- to 4-D Gaussians (each with its
// own time, temporal extent and motion forward and backward), through
// MetalDepthAnything3's NoPo4D variant (generative-models/depth-anything-
// 3/). One camera's frames make a monocular video's scene; one frame a
// view makes a still scene.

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
using genai::NoPo4DParams;

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

class NoPo4DRunner final : public Runner {
public:
  NoPo4DRunner(std::unique_ptr<MetalDepthAnything3> m, NoPo4DParams p,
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
    return fmt("NoPo4D (DA3-LARGE backbone, a motion encoder of {} block(s) "
               "a tap): views at {} ({}), {} camera(s), {}; Gaussians fused "
               "by {}; {} MB held{}{}",
               c.motion_blocks, _p.process_res, _p.process_res_method,
               _p.cameras,
               _p.still ? "a still scene"
               : _p.timestamps.empty()
                   ? "each camera's frames evenly over 0..1"
                   : "the given timestamps",
               c.voxel_size > 0 ? fmt("voxels of {}", c.voxel_size)()
                                : std::string("none (one a pixel)"),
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
    if (V < 1) { return fail_(err, "NoPo4D: no view"); }
    const int h = in.views[0].height, w = in.views[0].width;
    for (const View& v : in.views) {
      if (v.height != h || v.width != w) {
        return fail_(err, "NoPo4D: every view of one size");
      }
    }
    std::vector<float> ts;
    if (!_p.times(V, &ts, err)) { return false; }
    const DepthAnything3Params rs = _p.resize();
    int ph = 0, pw = 0;
    rs.processed_size(h, w, &ph, &pw);
    *out = Output{};
    out->prepared.resize((std::size_t)V);
    out->prepared_width = pw;
    out->prepared_height = ph;
    float tr[4] = {1, 1, 0, 0};
    for (int v = 0; v < V; ++v) {
      rs.prepare(in.views[(std::size_t)v].pixels, h, w,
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
    mi.timestamps = ts;
    mi.cameras = _p.cameras;
    mi.dynamic = true;
    MetalDepthAnything3::Result r;
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t f0 = _m->flops_counted();
    if (!_m->predict(mi, &r, err, progress, stop)) { return false; }
    const double secs = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    build_cloud_(std::move(r.dynamic), &out->cloud);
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
    o.insert_or_assign("nopo4d_views", FlexData::make_int(V));
    o.insert_or_assign("nopo4d_cameras", FlexData::make_int(_p.cameras));
    o.insert_or_assign("nopo4d_frames", FlexData::make_int(V / _p.cameras));
    o.insert_or_assign("nopo4d_width", FlexData::make_int(pw));
    o.insert_or_assign("nopo4d_height", FlexData::make_int(ph));
    o.insert_or_assign("nopo4d_reference_view",
                       FlexData::make_int(r.ref_view));
    if (!ts.empty()) {
      FlexData t = FlexData::make_array();
      for (float v : ts) { t.as_array().push_back(FlexData::make_real(v)); }
      o.insert_or_assign("nopo4d_timestamps", t);
    }
    out->extra = x;
    out->phases.push_back(
        {"nopo4d", secs, (double)(_m->flops_counted() - f0)});
    out->i8_gemms = _m->i8_gemms();
    return true;
  }

private:
  // The model's Gaussians (its cameras' world, OpenCV's frame; the SH
  // channel-major) as a record's cloud in glTF's frame, the SH cut to
  // the asked degree.
  void build_cloud_(MetalDepthAnything3::Dynamic&& g, Cloud* c) const
  {
    const std::size_t N = g.count();
    const int deg = std::min(_p.sh_degree, _m->config().sh_degree);
    const int K = (deg + 1) * (deg + 1), d = g.d_sh;
    *c = Cloud{};
    c->sh_degree = deg;
    c->positions = std::move(g.means);
    c->scales = std::move(g.scales);
    c->rotations = std::move(g.rotations);
    c->opacities = std::move(g.opacities);
    c->sh.resize(N * (std::size_t)K * 3);
    for (std::size_t i = 0; i < N; ++i) {
      for (int k = 0; k < K; ++k) {
        for (int ch = 0; ch < 3; ++ch) {
          c->sh[(i * K + k) * 3 + ch] = g.sh[(i * 3 + ch) * d + k];
        }
      }
    }
    std::vector<float>().swap(g.sh);
    if (!g.t.empty()) {
      c->times = std::move(g.t);
      c->time_variances = std::move(g.cov_t);
      c->vel_fwd = std::move(g.ms3_fwd);
      c->vel_bwd = std::move(g.ms3_bwd);
      c->omega_fwd = std::move(g.omega_fwd);
      c->omega_bwd = std::move(g.omega_bwd);
      c->opacity_sh.resize(N * (std::size_t)K);
      for (std::size_t i = 0; i < N; ++i) {
        for (int k = 0; k < K; ++k) {
          c->opacity_sh[i * K + k] = g.opacity_sh[i * d + k];
        }
      }
    }
    convert_frame(c, Frame::kOpenCv);
  }

  std::unique_ptr<MetalDepthAnything3> _m;
  NoPo4DParams _p;
  std::string _path;
};

class NoPo4DFamily final : public Family {
public:
  const char* tag() const noexcept override { return NoPo4DParams::kFamily; }
  const char* name() const noexcept override { return "NoPo4D"; }
  bool recognizes(const std::string& path) const override
  {
    return MetalDepthAnything3::recognizes_nopo4d(path);
  }
  bool check_config(const FlexData& cfg, std::string* err) const override
  {
    NoPo4DParams p;
    return NoPo4DParams::from_flex(cfg, &p, err);
  }
  Requirements requirements(const FlexData&) const override
  {
    Requirements r;
    r.min_views = 1;
    r.max_views = 256;
    r.takes_cameras = false;
    return r;
  }
  static bool config_(const std::string& path, const NoPo4DParams& p,
                      const Accel& a, MetalDepthAnything3::Config* c,
                      std::string* err)
  {
    if (!MetalDepthAnything3::config_from_dir(path, c, err)) { return false; }
    if (!c->nopo4d) {
      return fail_(err, "NoPo4D: not a NoPo4D checkpoint");
    }
    if (p.voxel_size >= 0) { c->voxel_size = (float)p.voxel_size; }
    c->i8_tier = a.i8_tier;
    c->autotune = a.autotune;
    c->sage_attn = a.sage_attn;
    c->sage_pv8 = a.sage_pv8;
    return true;
  }
  bool plan(const std::string& path, const FlexData& cfg, const Accel& a,
            Plan* out, std::string* err) const override
  {
    NoPo4DParams p;
    MetalDepthAnything3::Config c;
    if (!NoPo4DParams::from_flex(cfg, &p, err) ||
        !config_(path, p, a, &c, err)) {
      return false;
    }
    const std::uint64_t wb =
        MetalDepthAnything3::weight_bytes(path, a.i8_tier, err);
    if (wb == 0) { return false; }
    out->weights = {{path, wb}};
    // The release's example: 4 cameras x 4 frames.
    out->launch_views = 16;
    const std::uint64_t tr =
        MetalDepthAnything3::load_transient_bytes(path, a.i8_tier, nullptr);
    out->run_bytes = [p, c, tr](int views, int h, int w) {
      const int V = std::max(views, 1);
      const DepthAnything3Params rs = p.resize();
      int ph = 0, pw = 0;
      rs.processed_size(h, w, &ph, &pw);
      const std::uint64_t pv = (std::uint64_t)V * ph * pw;
      const int K = (std::min(p.sh_degree, c.sh_degree) + 1) *
                    (std::min(p.sh_degree, c.sh_degree) + 1);
      // The model's working set and result (its Gaussians and their
      // fusion), the prepared views, a resize's intermediate, the cloud
      // assembled beside the model's arrays, and a load's largest read.
      return MetalDepthAnything3::nopo4d_scratch_bytes(c, V, p.cameras, ph,
                                                       pw) +
             MetalDepthAnything3::nopo4d_result_bytes(c, V, ph, pw) +
             pv * 3u +
             (std::uint64_t)3u * std::max<std::uint64_t>(
                                     (std::uint64_t)h * w, 4u * ph * pw) +
             pv * (3u * (std::uint64_t)K + (std::uint64_t)K) * 4u + tr;
    };
    return true;
  }
  std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& a, std::string* err) const override
  {
    NoPo4DParams p;
    MetalDepthAnything3::Config c;
    if (!NoPo4DParams::from_flex(cfg, &p, err) ||
        !config_(path, p, a, &c, err)) {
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
    return std::make_unique<NoPo4DRunner>(std::move(m), p, path);
  }
};

}  // namespace

const Family&
nopo4d_family()
{
  static const NoPo4DFamily f;
  return f;
}

}  // namespace vpipe::gaussians
