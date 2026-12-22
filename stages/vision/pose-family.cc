#include "stages/vision/pose-family.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/fs-scan.h"
#include "common/vpipe-format.h"
#include "generative-models/rtmw/metal-rtmw.h"
#include "generative-models/sapiens/metal-sapiens-pose.h"
#include "generative-models/sapiens2/metal-sapiens2.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <algorithm>
#include <filesystem>
#include <filesystem>
#include <thread>

namespace vpipe::pose {

namespace {

namespace fs = std::filesystem;
using genai::MetalRtmw;
using genai::MetalSapiens2;
using genai::MetalSapiensPose;
using genai::RtmwPoseParams;
using genai::SapiensPoseParams;

// ---- Sapiens ------------------------------------------------------------

const char*
skeleton_title_(const char* name)
{
  const std::string n = name;
  return n == "goliath"          ? "Goliath"
         : n == "coco_wholebody" ? "COCO-WholeBody"
         : n == "coco"           ? "COCO"
                                 : name;
}

const char*
size_name_(int dim)
{
  return dim == 1024   ? "0.3B"
         : dim == 1280 ? "0.6B"
         : dim == 1536 ? "1B"
         : dim == 1920 ? "2B"
                       : "";
}

// The host's buffers beside the model: a batch's crops and heatmaps, and
// the decode's.
std::uint64_t
sapiens_host_bytes_(int keypoints, int batch)
{
  const std::uint64_t crops = (std::uint64_t)batch * 3u *
                              MetalSapiensPose::kInH * MetalSapiensPose::kInW;
  const std::uint64_t heat = (std::uint64_t)batch * (std::uint64_t)keypoints *
                             MetalSapiensPose::kHeatH *
                             MetalSapiensPose::kHeatW * 4u;
  return crops + heat +
         decode_udp_bytes(keypoints, MetalSapiensPose::kHeatH,
                          MetalSapiensPose::kHeatW);
}

// The two releases' models: Sapiens' (a .pth) and Sapiens 2's (a
// .safetensors), the same crop, heatmaps and decode.
std::string
size_of_(const MetalSapiensPose& m)
{
  return size_name_(m.config().dim);
}

std::string
size_of_(const MetalSapiens2& m)
{
  return fmt("2 {}", MetalSapiens2::size_name(m.config().dim))();
}

static_assert(MetalSapiens2::kInH == MetalSapiensPose::kInH &&
              MetalSapiens2::kInW == MetalSapiensPose::kInW &&
              MetalSapiens2::kHeatH == MetalSapiensPose::kHeatH &&
              MetalSapiens2::kHeatW == MetalSapiensPose::kHeatW,
              "the two releases' crops and heatmaps are one geometry");

template <typename M>
class SapiensRunner final : public Runner {
public:
  SapiensRunner(std::string file, std::shared_ptr<genai::WeightSet> ws,
                std::unique_ptr<M> m, float padding)
    : _file(std::move(file)), _ws(std::move(ws)), _m(std::move(m)),
      _padding(padding)
  {
  }

  std::string describe() const override
  {
    const auto& c = _m->config();
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    const int tier = _m->i8_tier();
    return fmt("Sapiens {} ({}, {} keypoints): {} blocks x {}, {} MB "
               "held, {}{}{}; flip test {}, {} a forward, boxes padded "
               "{}x", size_of_(*_m), skeleton_title_(skeleton().name),
               c.keypoints, c.depth, c.dim, _m->held_bytes() >> 20,
               _m->uses_matrix_cores() ? "on the matrix cores"
                                       : "on the steel tiles",
               tier >= 0 ? fmt(", block projections int8 ({})",
                               kTier[tier])()
                         : std::string(),
               _m->sage_loaded()
                   ? std::string(c.sage_pv8 ? ", attention int8 (QK and "
                                              "P*V)"
                                            : ", attention int8 (QK)")
                   : std::string(),
               c.flip_test ? "on" : "off", c.batch, _padding)();
  }

  const genai::pose::Skeleton& skeleton() const override
  {
    return *genai::pose::skeleton_for(_m->config().keypoints);
  }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return {{_file, _m->held_bytes()}};
  }

  bool estimate(const std::uint8_t* rgb, int w, int h, std::size_t row,
                std::vector<Person>* persons, std::string* err) override
  {
    const auto& c = _m->config();
    const int K = c.keypoints;
    const int B = std::max(1, c.batch);
    const std::size_t plane = (std::size_t)3 * MetalSapiensPose::kInH *
                              MetalSapiensPose::kInW;
    const std::size_t maps = (std::size_t)K * MetalSapiensPose::kHeatH *
                             MetalSapiensPose::kHeatW;
    const std::size_t planes = row * (std::size_t)h;
    for (std::size_t p0 = 0; p0 < persons->size(); p0 += (std::size_t)B) {
      const std::size_t n =
          std::min<std::size_t>((std::size_t)B, persons->size() - p0);
      _crops.resize(n * plane);
      std::vector<Crop> cr(n);
      std::vector<const std::uint8_t*> in(n);
      for (std::size_t i = 0; i < n; ++i) {
        cr[i] = udp_crop((*persons)[p0 + i].box, MetalSapiensPose::kInW,
                         MetalSapiensPose::kInH, _padding);
        warp_linear_u8(rgb, w, h, 3, row, planes, cr[i],
                       _crops.data() + i * plane);
        in[i] = _crops.data() + i * plane;
      }
      _heat.clear();
      if (!_m->heatmaps(in, &_heat, err)) { return false; }
      for (std::size_t i = 0; i < n; ++i) {
        (*persons)[p0 + i].keypoints =
            decode_udp(_heat.data() + i * maps, K, MetalSapiensPose::kHeatH,
                       MetalSapiensPose::kHeatW, cr[i]);
      }
    }
    return true;
  }

  void release_scratch() override
  {
    _m->release_scratch();
    std::vector<std::uint8_t>().swap(_crops);
    std::vector<float>().swap(_heat);
  }

  std::uint64_t flops_counted() const override
  {
    return _m->flops_counted();
  }

private:
  std::string _file;
  std::shared_ptr<genai::WeightSet> _ws;
  std::unique_ptr<M> _m;
  float _padding;
  std::vector<std::uint8_t> _crops;
  std::vector<float> _heat;
};

class SapiensFamily final : public Family {
public:
  const char* tag() const noexcept override
  {
    return SapiensPoseParams::kFamily;
  }
  const char* name() const noexcept override { return "Sapiens pose"; }

  bool recognizes(const std::string& path) const override
  {
    std::string e;
    if (!MetalSapiens2::checkpoint_file(path, MetalSapiens2::Head::kPose, &e)
             .empty()) {
      return true;
    }
    // A folder of several checkpoints is Sapiens' too, whichever the
    // model config names.
    for (const char* k : {"", "goliath", "coco_wholebody", "coco"}) {
      const std::string f = MetalSapiensPose::checkpoint_file(path, k, &e);
      MetalSapiensPose::Config c;
      if (!f.empty() && MetalSapiensPose::config_from_file(f, &c, &e)) {
        return true;
      }
    }
    return false;
  }

  bool check_config(const FlexData& cfg, std::string* err) const override
  {
    SapiensPoseParams p;
    return SapiensPoseParams::from_flex(cfg, &p, err);
  }

  bool plan(const std::string& path, const FlexData& cfg, const Accel& a,
            Plan* out, std::string* err) const override
  {
    SapiensPoseParams p;
    std::string file;
    if (is_v2_(path)) {
      MetalSapiens2::Config c;
      if (!resolve2_(path, cfg, a, &p, &c, &file, err)) { return false; }
      const std::uint64_t held =
          MetalSapiens2::weight_bytes(file, c.i8_tier, err);
      if (held == 0) { return false; }
      out->weights = {{file, held}};
      // A load's largest read and what is built beside it, too: the
      // load runs inside this arena's span.
      const std::uint64_t tr =
          MetalSapiens2::load_transient_bytes(file, c.i8_tier, nullptr);
      out->run_bytes = [c, tr](int, int) {
        return MetalSapiens2::scratch_bytes(c, c.batch) +
               sapiens_host_bytes_(c.keypoints, c.batch) + tr;
      };
      return true;
    }
    MetalSapiensPose::Config c;
    if (!resolve_(path, cfg, a, &p, &c, &file, err)) { return false; }
    const std::uint64_t held =
        MetalSapiensPose::weight_bytes(file, c.i8_tier, err);
    if (held == 0) { return false; }
    out->weights = {{file, held}};
    const std::uint64_t tr =
        MetalSapiensPose::load_transient_bytes(file, c.i8_tier, nullptr);
    out->run_bytes = [c, tr](int, int) {
      return MetalSapiensPose::scratch_bytes(c, c.batch) +
             sapiens_host_bytes_(c.keypoints, c.batch) + tr;
    };
    return true;
  }

  std::unique_ptr<Runner> load(const SessionContextIntf* s,
                               const std::string& path, const FlexData& cfg,
                               const Accel& a,
                               std::string* err) const override
  {
    SapiensPoseParams p;
    std::string file;
    const bool v2 = is_v2_(path);
    MetalSapiensPose::Config c;
    MetalSapiens2::Config c2;
    if (v2 ? !resolve2_(path, cfg, a, &p, &c2, &file, err)
           : !resolve_(path, cfg, a, &p, &c, &file, err)) {
      return nullptr;
    }
    auto* mc = s != nullptr ? s->services()->metal_compute() : nullptr;
    if (mc == nullptr) {
      if (err != nullptr) { *err = "no metal-compute backend"; }
      return nullptr;
    }
    auto ws = genai::open_weight_set(file, s);
    if (!ws) {
      if (err != nullptr) { *err = fmt("cannot open '{}'", file)(); }
      return nullptr;
    }
    if (v2) {
      auto m = MetalSapiens2::load(ws, mc, c2, err);
      if (!m) { return nullptr; }
      return std::make_unique<SapiensRunner<MetalSapiens2>>(
          file, std::move(ws), std::move(m), p.box_padding);
    }
    auto m = MetalSapiensPose::load(ws, mc, c, err);
    if (!m) { return nullptr; }
    return std::make_unique<SapiensRunner<MetalSapiensPose>>(
        file, std::move(ws), std::move(m), p.box_padding);
  }

private:
  // A Sapiens 2 pose checkpoint (a .safetensors, or a folder holding one
  // and no .pth).
  static bool is_v2_(const std::string& path)
  {
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
      MetalSapiens2::Head h;
      return MetalSapiens2::is_checkpoint(path, &h) &&
             h == MetalSapiens2::Head::kPose;
    }
    std::string e;
    return !MetalSapiens2::checkpoint_file(path, MetalSapiens2::Head::kPose,
                                           &e)
                .empty() &&
           files_with_extension(fs::path(path), ".pth").empty();
  }

  static bool resolve2_(const std::string& path, const FlexData& cfg,
                        const Accel& a, SapiensPoseParams* p,
                        MetalSapiens2::Config* c, std::string* file,
                        std::string* err)
  {
    if (!SapiensPoseParams::from_flex(cfg, p, err)) { return false; }
    *file = MetalSapiens2::checkpoint_file(path, MetalSapiens2::Head::kPose,
                                           err);
    if (file->empty()) { return false; }
    if (!MetalSapiens2::config_from_file(*file, c, err)) { return false; }
    if (!p->keypoints.empty() &&
        p->keypoints != MetalSapiensPose::skeleton_of(c->keypoints)) {
      if (err != nullptr) {
        *err = fmt("'{}' is a {}-keypoint checkpoint (Sapiens 2 pose is "
                   "Goliath's), and the model config asks for {}", *file,
                   c->keypoints, p->keypoints)();
      }
      return false;
    }
    c->flip_test = p->flip_test;
    c->batch = p->batch;
    c->i8_tier = a.i8_tier;
    c->autotune = a.autotune;
    c->sage_attn = a.sage_attn;
    c->sage_pv8 = a.sage_pv8;
    return true;
  }

  static bool resolve_(const std::string& path, const FlexData& cfg,
                       const Accel& a, SapiensPoseParams* p,
                       MetalSapiensPose::Config* c, std::string* file,
                       std::string* err)
  {
    if (!SapiensPoseParams::from_flex(cfg, p, err)) { return false; }
    *file = MetalSapiensPose::checkpoint_file(path, p->keypoints, err);
    if (file->empty()) { return false; }
    if (!MetalSapiensPose::config_from_file(*file, c, err)) { return false; }
    if (!p->keypoints.empty() &&
        p->keypoints != MetalSapiensPose::skeleton_of(c->keypoints)) {
      if (err != nullptr) {
        *err = fmt("'{}' is a {}-keypoint checkpoint, and the model config "
                   "asks for {}", *file, c->keypoints, p->keypoints)();
      }
      return false;
    }
    c->flip_test = p->flip_test;
    c->batch = p->batch;
    c->i8_tier = a.i8_tier;
    c->autotune = a.autotune;
    c->sage_attn = a.sage_attn;
    c->sage_pv8 = a.sage_pv8;
    return true;
  }
};

// ---- RTMW -----------------------------------------------------------------

// The host's buffers beside the model: a batch's keypoints and its crop
// matrices (the picture is on the GPU, in the model's working set).
std::uint64_t
rtmw_host_bytes_(int keypoints, int batch)
{
  return (std::uint64_t)batch * ((std::uint64_t)keypoints * 3u * 4u +
                                 sizeof(MetalRtmw::Person));
}

class RtmwRunner final : public Runner {
public:
  RtmwRunner(std::string dir, std::shared_ptr<genai::WeightSet> ws,
             std::unique_ptr<MetalRtmw> m, float padding)
    : _dir(std::move(dir)), _ws(std::move(ws)), _m(std::move(m)),
      _padding(padding)
  {
  }

  std::string describe() const override
  {
    const auto& c = _m->config();
    return fmt("RTMW-{} {}x{} (COCO-WholeBody, {} keypoints, SimCC x{}): "
               "{} MB held, every step on the GPU{}; flip test {}, {} a "
               "forward, boxes padded {}x", c.size_name(), c.in_h, c.in_w,
               c.keypoints, c.split_ratio, _m->held_bytes() >> 20,
               _m->matrix_cores()
                   ? " (convolutions and GEMMs on the matrix cores)"
                   : "",
               c.flip_test ? "on" : "off", c.batch, _padding)();
  }

  const genai::pose::Skeleton& skeleton() const override
  {
    return *genai::pose::skeleton_for(_m->config().keypoints);
  }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return {{_dir, _m->held_bytes()}};
  }

  bool estimate(const std::uint8_t* rgb, int w, int h, std::size_t row,
                std::vector<Person>* persons, std::string* err) override
  {
    const auto& c = _m->config();
    const int K = c.keypoints;
    std::vector<MetalRtmw::Person> in(persons->size());
    for (std::size_t i = 0; i < persons->size(); ++i) {
      const Crop cr = topdown_crop((*persons)[i].box, c.in_w, c.in_h,
                                   _padding);
      inverse_warp(cr, in[i].minv);
      in[i].center[0] = cr.center[0];
      in[i].center[1] = cr.center[1];
      in[i].scale[0] = cr.scale[0];
      in[i].scale[1] = cr.scale[1];
    }
    _kp.clear();
    if (!_m->estimate(rgb, w, h, row, in, &_kp, err)) { return false; }
    for (std::size_t i = 0; i < persons->size(); ++i) {
      auto& k = (*persons)[i].keypoints;
      k.resize((std::size_t)K);
      for (int j = 0; j < K; ++j) {
        const float* v = _kp.data() + (i * (std::size_t)K + j) * 3;
        k[(std::size_t)j] = {v[0], v[1], v[2]};
      }
    }
    return true;
  }

  void release_scratch() override
  {
    _m->release_scratch();
    std::vector<float>().swap(_kp);
  }

  std::uint64_t flops_counted() const override
  {
    return _m->flops_counted();
  }

  bool takes_accel() const override { return false; }

private:
  std::string _dir;
  std::shared_ptr<genai::WeightSet> _ws;
  std::unique_ptr<MetalRtmw> _m;
  float _padding;
  std::vector<float> _kp;
};

class RtmwFamily final : public Family {
public:
  const char* tag() const noexcept override
  {
    return RtmwPoseParams::kFamily;
  }
  const char* name() const noexcept override { return "RTMW"; }

  bool recognizes(const std::string& path) const override
  {
    std::string e;
    const std::string d = MetalRtmw::checkpoint_dir(path, &e);
    MetalRtmw::Config c;
    return !d.empty() && MetalRtmw::config_from_dir(d, &c, &e);
  }

  bool check_config(const FlexData& cfg, std::string* err) const override
  {
    RtmwPoseParams p;
    return RtmwPoseParams::from_flex(cfg, &p, err);
  }

  bool plan(const std::string& path, const FlexData& cfg, const Accel&,
            Plan* out, std::string* err) const override
  {
    RtmwPoseParams p;
    MetalRtmw::Config c;
    std::string dir;
    if (!resolve_(path, cfg, &p, &c, &dir, err)) { return false; }
    const std::uint64_t held = MetalRtmw::weight_bytes(dir, err);
    if (held == 0) { return false; }
    out->weights = {{dir, held}};
    out->run_bytes = [c](int h, int w) {
      return MetalRtmw::scratch_bytes(c, c.batch, w, h) +
             rtmw_host_bytes_(c.keypoints, c.batch);
    };
    return true;
  }

  std::unique_ptr<Runner> load(const SessionContextIntf* s,
                               const std::string& path, const FlexData& cfg,
                               const Accel&, std::string* err) const override
  {
    RtmwPoseParams p;
    MetalRtmw::Config c;
    std::string dir;
    if (!resolve_(path, cfg, &p, &c, &dir, err)) { return nullptr; }
    auto* mc = s != nullptr ? s->services()->metal_compute() : nullptr;
    if (mc == nullptr) {
      if (err != nullptr) { *err = "no metal-compute backend"; }
      return nullptr;
    }
    const genai::pose::Skeleton* sk = genai::pose::skeleton_for(c.keypoints);
    if (sk == nullptr) {
      if (err != nullptr) {
        *err = fmt("rtmw: no skeleton of {} keypoints", c.keypoints)();
      }
      return nullptr;
    }
    auto ws = genai::open_weight_set(dir, s);
    if (!ws) {
      if (err != nullptr) { *err = fmt("cannot open '{}'", dir)(); }
      return nullptr;
    }
    auto m = MetalRtmw::load(ws, mc, c, genai::pose::flip_index(*sk), err);
    if (!m) { return nullptr; }
    return std::make_unique<RtmwRunner>(dir, std::move(ws), std::move(m),
                                        p.box_padding);
  }

private:
  static bool resolve_(const std::string& path, const FlexData& cfg,
                       RtmwPoseParams* p, MetalRtmw::Config* c,
                       std::string* dir, std::string* err)
  {
    if (!RtmwPoseParams::from_flex(cfg, p, err)) { return false; }
    *dir = MetalRtmw::checkpoint_dir(path, err);
    if (dir->empty()) { return false; }
    if (!MetalRtmw::config_from_dir(*dir, c, err)) { return false; }
    c->flip_test = p->flip_test;
    c->batch = p->batch;
    return true;
  }
};

}  // namespace

const Family&
sapiens_pose_family()
{
  static const SapiensFamily f;
  return f;
}

const Family&
rtmw_pose_family()
{
  static const RtmwFamily f;
  return f;
}

const std::vector<const Family*>&
families()
{
  static const std::vector<const Family*> all = {&sapiens_pose_family(),
                                                 &rtmw_pose_family()};
  return all;
}

const Family*
family_for(const std::string& path)
{
  for (const Family* f : families()) {
    if (f->recognizes(path)) { return f; }
  }
  return nullptr;
}

}  // namespace vpipe::pose
