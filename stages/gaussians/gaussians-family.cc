#include "stages/gaussians/gaussians-family.h"

#include "common/vpipe-format.h"
#include "generative-models/triposplat/metal-triposplat-flow.h"
#include "generative-models/triposplat/triposplat-pipeline.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <cmath>
#include <utility>

namespace vpipe::gaussians {

namespace {

using genai::TripoSplat;
using genai::TripoSplatParams;

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

void
triposplat_to_gltf_(genai::MetalTripoSplatDecoder::Gaussians& g, Cloud* c)
{
  triposplat_to_gltf(std::move(g.xyz), std::move(g.scale), std::move(g.rot),
                     std::move(g.opacity), std::move(g.dc), c);
}

class TripoSplatRunner final : public Runner {
public:
  TripoSplatRunner(std::unique_ptr<TripoSplat> m, TripoSplatParams p,
                   Accel a)
    : _m(std::move(m)), _p(std::move(p)), _a(a)
  {
  }

  std::string describe() const override
  {
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    std::uint64_t held = 0;
    for (const auto& h : _m->holdings()) { held += h.second; }
    const auto* f = _m->flow();
    std::string acc = f->matrix_cores() ? "on the matrix cores" : "";
    if (f->i8_tier() >= 0) {
      acc += fmt("{}int8 {}", acc.empty() ? "" : ", ",
                 kTier[f->i8_tier()])();
    }
    return fmt("TripoSplat: {} steps, guidance {}, shift {}, {} Gaussians; "
               "{} MB held{}{}", _p.steps, _p.guidance, _p.shift,
               _p.gaussians, held >> 20, acc.empty() ? "" : ", ", acc)();
  }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return _m->holdings();
  }

  bool takes_accel() const override { return true; }

  bool generate(const Input& in, Output* out, std::string* err,
                const Progress& progress, const Stop& stop) override
  {
    if (in.views.size() != 1) {
      return fail_(err, "TripoSplat takes one picture");
    }
    const View& v = in.views[0];
    if (v.channels != 4) {
      return fail_(err, "TripoSplat needs the object cut out: a picture "
                        "with alpha (RGBA), or a mask on the stage's mask "
                        "port");
    }
    TripoSplat::Options o;
    o.seed = in.seed;
    o.steps = _p.steps;
    o.guidance = _p.guidance;
    o.shift = _p.shift;
    o.gaussians = _p.gaussians;
    o.erode = _p.erode;
    o.i8_tier = _a.i8_tier;
    o.autotune = _a.autotune;
    TripoSplat::Result r;
    if (!_m->run(v.pixels, v.height, v.width, o, &r, err, progress, stop)) {
      return false;
    }
    *out = Output{};
    triposplat_to_gltf_(r.gaussians, &out->cloud);
    out->prepared.push_back(std::move(r.prepared));
    out->prepared_width = out->prepared_height = 1024;
    FlexData x = FlexData::make_object();
    FlexData cam = FlexData::make_array();
    for (float c : r.camera) {
      cam.as_array().push_back(FlexData::make_real(c));
    }
    x.as_object().insert_or_assign("triposplat_camera", cam);
    x.as_object().insert_or_assign("seed",
                                   FlexData::make_uint(in.seed));
    out->extra = x;
    for (const auto& ph : r.phases) {
      out->phases.push_back({ph.name, ph.seconds, ph.flops});
    }
    out->i8_gemms = r.i8_gemms;
    return true;
  }

private:
  std::unique_ptr<TripoSplat> _m;
  TripoSplatParams _p;
  Accel _a;
};

class TripoSplatFamily final : public Family {
public:
  const char* tag() const noexcept override
  {
    return TripoSplatParams::kFamily;
  }
  const char* name() const noexcept override { return "TripoSplat"; }
  bool recognizes(const std::string& path) const override
  {
    return TripoSplat::recognizes(path);
  }
  bool check_config(const FlexData& cfg, std::string* err) const override
  {
    TripoSplatParams p;
    return TripoSplatParams::from_flex(cfg, &p, err);
  }
  Requirements requirements(const FlexData&) const override
  {
    Requirements r;
    r.needs_alpha = true;
    return r;
  }
  bool plan(const std::string& path, const FlexData& cfg, const Accel& a,
            Plan* out, std::string* err) const override
  {
    TripoSplatParams p;
    TripoSplat::Paths paths;
    if (!TripoSplatParams::from_flex(cfg, &p, err) ||
        !TripoSplat::resolve(path, p.image_encoder, p.vae, &paths, err) ||
        !TripoSplat::plan_weights(paths, a.i8_tier, &out->weights, err)) {
      return false;
    }
    const int n = p.gaussians;
    const int tier = a.i8_tier;
    const bool tune = a.autotune;
    out->run_bytes = [n, tier, tune](int views, int h, int w) {
      // The model's, and the picture it is handed (RGBA) with the
      // preprocess's copies at the source size (the RGBa premultiply and
      // the resized picture, both RGBA).
      const std::uint64_t px = (std::uint64_t)std::max(views, 1) *
                               (std::uint64_t)h * (std::uint64_t)w;
      return TripoSplat::run_bytes(n, tier, tune) + px * 4u * 3u;
    };
    return true;
  }
  std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& a, std::string* err) const override
  {
    TripoSplatParams p;
    TripoSplat::Paths paths;
    if (!TripoSplatParams::from_flex(cfg, &p, err) ||
        !TripoSplat::resolve(path, p.image_encoder, p.vae, &paths, err)) {
      return nullptr;
    }
    auto* mc = session != nullptr ? session->services()->metal_compute()
                                  : nullptr;
    if (mc == nullptr) {
      fail_(err, "no Metal device");
      return nullptr;
    }
    auto m = TripoSplat::open(paths, mc, session, a.i8_tier, a.autotune,
                              err);
    if (!m) { return nullptr; }
    return std::make_unique<TripoSplatRunner>(std::move(m), p, a);
  }
};

}  // namespace

// (x, y, z) -> (x, z, -y), a turn of -90 degrees about x, so each rotation
// is that turn times it.
void
triposplat_to_gltf(std::vector<float>&& xyz, std::vector<float>&& scale,
                   std::vector<float>&& rot, std::vector<float>&& opacity,
                   std::vector<float>&& dc, Cloud* c)
{
  const std::size_t N = opacity.size();
  c->sh_degree = 0;
  c->positions = std::move(xyz);
  c->scales = std::move(scale);
  c->opacities = std::move(opacity);
  c->sh = std::move(dc);
  c->rotations = std::move(rot);
  const float h = (float)M_SQRT1_2;
  const float aw = h, ax = -h;   // (cos -45, sin -45, 0, 0)
  for (std::size_t i = 0; i < N; ++i) {
    float* p = c->positions.data() + i * 3;
    const float y = p[1];
    p[1] = p[2];
    p[2] = -y;
    float* q = c->rotations.data() + i * 4;
    float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] +
                        q[3] * q[3]);
    l = l > 0.0f ? 1.0f / l : 0.0f;
    const float bw = q[0] * l, bx = q[1] * l, by = q[2] * l, bz = q[3] * l;
    q[0] = aw * bw - ax * bx;
    q[1] = aw * bx + ax * bw;
    q[2] = aw * by - ax * bz;
    q[3] = aw * bz + ax * by;
  }
}


const Family&
triposplat_family()
{
  static const TripoSplatFamily f;
  return f;
}

const std::vector<const Family*>&
families()
{
  static const std::vector<const Family*> f = {&triposplat_family(),
                                                &nopo4d_family(),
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

}  // namespace vpipe::gaussians
