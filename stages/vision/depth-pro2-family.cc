// depth-estimate's Depth Pro 2 family (generative-models/depth-pro-2/):
// the depth model and, where the caller gives no focal length, its
// focal-length estimator; a picture or a video through DepthPro2Stream.

#include "stages/vision/depth-family.h"

#include "common/vpipe-format.h"
#include "generative-models/depth-pro-2/depth-pro2-stream.h"
#include "generative-models/depth-pro-2/metal-depth-pro2.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-registry.h"

#include <chrono>
#include <filesystem>
#include <utility>

namespace vpipe::depth {

namespace {

namespace fs = std::filesystem;
using genai::DepthPro2Params;
using genai::DepthPro2Stream;
using genai::MetalDepthPro2;

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

bool
is_focal_dir_(const std::string& d)
{
  MetalDepthPro2::Config c;
  std::string e;
  return !d.empty() && MetalDepthPro2::config_from_dir(d, &c, &e) &&
         c.kind == MetalDepthPro2::Config::Kind::kFocal;
}

bool
params_(const FlexData& cfg, DepthPro2Params* p, std::string* err)
{
  *p = DepthPro2Params{};
  if (cfg.is_null()) { return true; }
  return DepthPro2Params::from_flex(cfg, p, err);
}

// The estimator's folder ("" none): never where the caller gives the
// focal length.
bool
focal_dir_(const SessionContextIntf* session, const std::string& depth,
           const DepthPro2Params& p, bool focal_given, std::string* out,
           std::string* err)
{
  out->clear();
  if (p.focal_dir == "none" || focal_given) { return true; }
  if (p.focal_dir != "auto") {
    const ResolvedModel fm = resolve_model(session, p.focal_dir);
    *out = fm.dir.empty() ? p.focal_dir : fm.dir;
    if (!is_focal_dir_(*out)) {
      return fail_(err, fmt("focal_dir '{}' is not the Depth Pro 2 "
                            "focal-length estimator (apple/DepthPro2-focal)",
                            p.focal_dir)());
    }
    return true;
  }
  // "auto": beside the depth model, else the models-DB's.
  const std::string beside =
      (fs::path(depth).parent_path() / "DepthPro2-focal").string();
  if (is_focal_dir_(beside)) {
    *out = beside;
    return true;
  }
  const ResolvedModel fm = resolve_model(session, "apple/DepthPro2-focal");
  if (!fm.dir.empty() && is_focal_dir_(fm.dir)) { *out = fm.dir; }
  return true;
}

void
accel_(const Accel& a, MetalDepthPro2::Config* c)
{
  c->i8_tier = a.i8_tier;
  c->autotune = a.autotune;
  c->sage_attn = a.sage_attn;
  c->sage_pv8 = a.sage_pv8;
}

bool
depth_config_(const std::string& path, MetalDepthPro2::Config* c,
              std::string* err)
{
  if (!MetalDepthPro2::config_from_dir(path, c, err)) { return false; }
  if (c->kind != MetalDepthPro2::Config::Kind::kDepth) {
    return fail_(err, "it is the focal-length estimator: hf_dir names the "
                      "depth model (apple/DepthPro2-S, -B, -L or -H), the "
                      "model config's focal_dir the estimator");
  }
  return true;
}

class Pro2Stream final : public Stream {
public:
  explicit Pro2Stream(std::unique_ptr<DepthPro2Stream> s)
    : _s(std::move(s))
  {
  }
  int h() const override { return _s->h(); }
  int w() const override { return _s->w(); }
  bool step(Frame f, int h, int w, std::vector<Prediction>* out,
            std::string* err) override
  {
    DepthPro2Stream::Frame fr;
    fr.pic.data = f.data;
    fr.pic.kind = f.kind == Frame::Kind::kU8
                      ? MetalDepthPro2::Picture::Kind::kU8
                  : f.kind == Frame::Kind::kF16
                      ? MetalDepthPro2::Picture::Kind::kF16
                      : MetalDepthPro2::Picture::Kind::kF32;
    fr.tag = f.tag;
    fr.keep = std::move(f.keep);
    std::vector<DepthPro2Stream::Prediction> p;
    const bool ok = _s->step(std::move(fr), h, w, &p, err);
    take_(std::move(p), out);
    return ok;
  }
  bool flush(std::vector<Prediction>* out, std::string* err) override
  {
    std::vector<DepthPro2Stream::Prediction> p;
    const bool ok = _s->flush(&p, err);
    take_(std::move(p), out);
    return ok;
  }

private:
  static void take_(std::vector<DepthPro2Stream::Prediction>&& in,
                    std::vector<Prediction>* out)
  {
    for (auto& p : in) {
      Prediction q;
      q.tag = p.tag;
      q.kind = Prediction::Kind::kInverseOverWidth;
      q.plane = std::move(p.inv);
      q.f_px = p.f_px;
      out->push_back(std::move(q));
    }
  }
  std::unique_ptr<DepthPro2Stream> _s;
};

class Pro2Runner final : public Runner {
public:
  Pro2Runner(DepthPro2Params p, std::string depth_dir, std::string focal_dir,
             std::shared_ptr<genai::WeightSet> wd,
             std::shared_ptr<genai::WeightSet> wf,
             std::unique_ptr<MetalDepthPro2> d,
             std::unique_ptr<MetalDepthPro2> f, double seconds, bool video,
             float f_px_given)
    : _p(std::move(p)), _dd(std::move(depth_dir)), _fd(std::move(focal_dir)),
      _wd(std::move(wd)), _wf(std::move(wf)), _d(std::move(d)),
      _f(std::move(f)), _seconds(seconds), _video(video),
      _focal_given(f_px_given)
  {
  }

  std::string describe() const override
  {
    const auto& c = _d->config();
    static const char* const kTierName[] = {"accurate", "fast", "token",
                                            "token_plain"};
    const int tier = _d->i8_tier();
    const std::string accel =
        (tier >= 0 ? fmt(", block projections int8 ({})",
                         kTierName[tier])()
                   : std::string()) +
        (_d->sage_mode() == 2   ? ", attention int8 (QK and P*V)"
         : _d->sage_mode() == 1 ? ", attention int8 (QK)"
                                : "");
    return fmt("Depth Pro 2 {} loaded in {:.1f} s -- {} blocks x {} ({} MB "
               "held), {}{}; the focal length {}{}",
               c.preset, _seconds, c.depth, c.dim, _d->held_bytes() >> 20,
               _d->uses_matrix_cores() ? "on the matrix cores"
                                       : "on the steel tiles",
               accel,
               _focal_given ? std::string("given")
               : _f         ? std::string("from EXIF, else estimated")
                            : std::string("from EXIF, else unknown (no "
                                          "estimator: depth relative)"),
               !_video      ? std::string()
               : _p.buffered ? fmt(" (clips of {} overlapping {})",
                                   _p.window, _p.overlap)()
                             : fmt(" (a cache of {})", _p.window)())();
  }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    std::vector<std::pair<std::string, std::uint64_t>> h = {
        {_dd, _d->held_bytes()}};
    if (_f) { h.emplace_back(_fd, _f->held_bytes()); }
    return h;
  }

  std::unique_ptr<Stream> open(const Use& use, float f_px) override
  {
    const bool picture = !use.video;
    return std::make_unique<Pro2Stream>(std::make_unique<DepthPro2Stream>(
        _d.get(), _f.get(), picture ? 1 : _p.window,
        picture ? 0 : _p.overlap, f_px, picture || _p.buffered));
  }

  int i8_tier() const override { return _d->i8_tier(); }
  int sage_mode() const override { return _d->sage_mode(); }

private:
  DepthPro2Params _p;
  std::string _dd, _fd;
  std::shared_ptr<genai::WeightSet> _wd, _wf;
  std::unique_ptr<MetalDepthPro2> _d, _f;
  double _seconds;
  bool _video, _focal_given;
};

class Pro2Family final : public Family {
public:
  const char* tag() const noexcept override
  {
    return DepthPro2Params::kFamily;
  }
  const char* name() const noexcept override { return "Depth Pro 2"; }
  bool recognizes(const std::string& path) const override
  {
    MetalDepthPro2::Config c;
    std::string e;
    return MetalDepthPro2::config_from_dir(path, &c, &e);
  }
  bool check_config(const FlexData& cfg, std::string* err) const override
  {
    DepthPro2Params p;
    return params_(cfg, &p, err);
  }
  bool plan(const SessionContextIntf* session, const std::string& path,
            const FlexData& cfg, const Accel& a, const Use& use, Plan* out,
            std::string* err) const override
  {
    DepthPro2Params p;
    MetalDepthPro2::Config cd, cf;
    std::string focal;
    if (!params_(cfg, &p, err) || !depth_config_(path, &cd, err) ||
        !focal_dir_(session, path, p, use.focal_given, &focal, err)) {
      return false;
    }
    accel_(a, &cd);
    out->weights = {{path, MetalDepthPro2::weight_bytes(path, a.i8_tier)}};
    bool have_f = false;
    if (!focal.empty() && MetalDepthPro2::config_from_dir(focal, &cf, err)) {
      accel_(a, &cf);
      have_f = true;
      out->weights.emplace_back(focal,
                                MetalDepthPro2::weight_bytes(focal,
                                                             a.i8_tier));
    }
    const bool buffered = use.video && p.buffered;
    const bool cached = use.video && !p.buffered;
    const int F = buffered ? p.window : 1;
    const int window = p.window;
    out->run_bytes = [cd, cf, have_f, buffered, cached, F,
                      window](int h, int w) {
      const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
      std::uint64_t b =
          MetalDepthPro2::scratch_bytes(cd, F, h, w, cached, window);
      // The estimator reads every clip until its focal length settles.
      if (have_f) { b += MetalDepthPro2::scratch_bytes(cf, F, h, w); }
      // The host: the frames a clip holds past their beat (f32 at most),
      // the forward's predictions and those held for the next cross-fade.
      const std::uint64_t held = buffered ? (std::uint64_t)window : 1u;
      b += held * 3u * hw * 4u;
      b += (std::uint64_t)F * hw * 4u + held * hw * 4u;
      return b;
    };
    return true;
  }
  std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& a, const Use& use,
       std::string* err) const override
  {
    DepthPro2Params p;
    MetalDepthPro2::Config cd;
    std::string focal;
    if (!params_(cfg, &p, err) || !depth_config_(path, &cd, err) ||
        !focal_dir_(session, path, p, use.focal_given, &focal, err)) {
      return nullptr;
    }
    auto* mc = session != nullptr ? session->services()->metal_compute()
                                  : nullptr;
    if (mc == nullptr) {
      fail_(err, "no metal-compute backend");
      return nullptr;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto open = [&](const std::string& dir,
                    std::shared_ptr<genai::WeightSet>* ws)
        -> std::unique_ptr<MetalDepthPro2> {
      MetalDepthPro2::Config c;
      if (!MetalDepthPro2::config_from_dir(dir, &c, err)) { return nullptr; }
      accel_(a, &c);
      *ws = genai::open_weight_set(dir, session);
      if (!*ws) {
        fail_(err, "cannot open its weights");
        return nullptr;
      }
      return MetalDepthPro2::load(*ws, mc, c, err);
    };
    std::shared_ptr<genai::WeightSet> wd, wf;
    auto d = open(path, &wd);
    if (!d) {
      if (err != nullptr) { *err = fmt("'{}': {}", path, *err)(); }
      return nullptr;
    }
    std::unique_ptr<MetalDepthPro2> f;
    if (!focal.empty()) {
      f = open(focal, &wf);
      if (!f) {
        if (err != nullptr) { *err = fmt("'{}': {}", focal, *err)(); }
        return nullptr;
      }
    }
    const double secs = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    return std::make_unique<Pro2Runner>(p, path, focal, wd, wf, std::move(d),
                                        std::move(f), secs, use.video,
                                        use.focal_given);
  }
};

}  // namespace

const Family&
depth_pro2_family()
{
  static const Pro2Family f;
  return f;
}

}  // namespace vpipe::depth
