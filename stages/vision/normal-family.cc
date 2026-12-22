#include "stages/vision/normal-family.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"
#include "generative-models/sapiens2/metal-sapiens2.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

namespace vpipe::normal {

namespace {

using genai::MetalSapiens2;

// ---- Sapiens 2 ------------------------------------------------------------

class Sapiens2Runner final : public Runner {
public:
  Sapiens2Runner(std::string file, std::shared_ptr<genai::WeightSet> ws,
                 std::unique_ptr<MetalSapiens2> m)
    : _file(std::move(file)), _ws(std::move(ws)), _m(std::move(m))
  {
  }

  std::string describe() const override
  {
    const auto& c = _m->config();
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    const int tier = _m->i8_tier();
    return fmt("Sapiens 2 {} normal: {} blocks x {}, {} MB held, {}{}{}",
               MetalSapiens2::size_name(c.dim), c.depth, c.dim,
               _m->held_bytes() >> 20,
               _m->uses_matrix_cores() ? "on the matrix cores"
                                       : "on the steel tiles",
               tier >= 0 ? fmt(", block projections int8 ({})",
                               kTier[tier])()
                         : std::string(),
               _m->sage_loaded()
                   ? std::string(c.sage_pv8 ? ", attention int8 (QK and "
                                              "P*V)"
                                            : ", attention int8 (QK)")
                   : std::string())();
  }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return {{_file, _m->held_bytes()}};
  }

  bool estimate(const std::uint8_t* rgb, int w, int h, std::size_t row,
                float* normals, std::uint8_t* color,
                std::string* err) override
  {
    return _m->normals(rgb, w, h, row, normals, color, err);
  }

  void release_scratch() override { _m->release_scratch(); }
  std::uint64_t flops_counted() const override
  {
    return _m->flops_counted();
  }
  int i8_tier() const override { return _m->i8_tier(); }
  bool sage() const override { return _m->sage_loaded(); }

private:
  std::string _file;
  std::shared_ptr<genai::WeightSet> _ws;
  std::unique_ptr<MetalSapiens2> _m;
};

class Sapiens2Family final : public Family {
public:
  const char* tag() const noexcept override { return "sapiens2-normal"; }
  const char* name() const noexcept override { return "Sapiens 2 normal"; }

  bool recognizes(const std::string& path) const override
  {
    std::string e;
    return !MetalSapiens2::checkpoint_file(path, MetalSapiens2::Head::kNormal,
                                           &e)
                .empty();
  }

  bool plan(const std::string& path, const Accel& a, Plan* out,
            std::string* err) const override
  {
    MetalSapiens2::Config c;
    std::string file;
    if (!resolve_(path, a, &c, &file, err)) { return false; }
    const std::uint64_t held = MetalSapiens2::weight_bytes(file, c.i8_tier,
                                                           err);
    if (held == 0) { return false; }
    out->weights = {{file, held}};
    // A load's largest read and what is built beside it, too: the load
    // runs inside this arena's span.
    const std::uint64_t tr =
        MetalSapiens2::load_transient_bytes(file, c.i8_tier, nullptr);
    out->run_bytes = [c, tr](int h, int w) {
      return MetalSapiens2::scratch_bytes(c, 1, h, w) + tr;
    };
    return true;
  }

  std::unique_ptr<Runner> load(const SessionContextIntf* s,
                               const std::string& path, const Accel& a,
                               std::string* err) const override
  {
    MetalSapiens2::Config c;
    std::string file;
    if (!resolve_(path, a, &c, &file, err)) { return nullptr; }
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
    auto m = MetalSapiens2::load(ws, mc, c, err);
    if (!m) { return nullptr; }
    return std::make_unique<Sapiens2Runner>(file, std::move(ws),
                                            std::move(m));
  }

private:
  static bool resolve_(const std::string& path, const Accel& a,
                       MetalSapiens2::Config* c, std::string* file,
                       std::string* err)
  {
    *file = MetalSapiens2::checkpoint_file(path, MetalSapiens2::Head::kNormal,
                                           err);
    if (file->empty()) { return false; }
    if (!MetalSapiens2::config_from_file(*file, c, err)) { return false; }
    c->i8_tier = a.i8_tier;
    c->autotune = a.autotune;
    c->sage_attn = a.sage_attn;
    c->sage_pv8 = a.sage_pv8;
    return true;
  }
};

}  // namespace

const Family&
sapiens2_normal_family()
{
  static const Sapiens2Family f;
  return f;
}

const std::vector<const Family*>&
families()
{
  static const std::vector<const Family*> all = {&sapiens2_normal_family()};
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

}  // namespace vpipe::normal
