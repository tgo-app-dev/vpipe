#include "stages/vision/reid-family.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"
#include "generative-models/personvit/metal-personvit.h"
#include "generative-models/pil-resize.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vpipe::reid {

bool
crop_rect(const Box& b, int w, int h, int* x0, int* y0, int* x1, int* y1)
{
  if (!(std::isfinite(b.x1) && std::isfinite(b.y1) &&
        std::isfinite(b.x2) && std::isfinite(b.y2))) {
    return false;
  }
  auto clampi = [](double v, int hi) {
    return (int)std::min<double>(std::max<double>(v, 0.0), (double)hi);
  };
  *x0 = clampi(std::floor((double)b.x1), w);
  *y0 = clampi(std::floor((double)b.y1), h);
  *x1 = clampi(std::ceil((double)b.x2), w);
  *y1 = clampi(std::ceil((double)b.y2), h);
  return *x1 > *x0 && *y1 > *y0;
}

namespace {

using genai::MetalPersonVit;

constexpr int kCropW = MetalPersonVit::kInW, kCropH = MetalPersonVit::kInH;
constexpr std::size_t kCrop = (std::size_t)3 * kCropW * kCropH;

// The host's buffers beside the model for a picture of h x w: a batch's
// crops, the largest box's region (at most the picture) and the resize's
// horizontal pass, a batch's features.
std::uint64_t
personvit_host_bytes_(int batch, int dim, int h, int w)
{
  const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
  // Pillow's tap tables: [out][ksize] int32 each way, ksize at most
  // 2 ceil(scale) + 1.
  const std::uint64_t taps =
      ((std::uint64_t)kCropW * (2u * ((std::uint64_t)w / kCropW + 1u) + 1u) +
       (std::uint64_t)kCropH * (2u * ((std::uint64_t)h / kCropH + 1u) + 1u)) *
          4u +
      8192u;
  return (std::uint64_t)batch * kCrop + hw * 3u +
         (std::uint64_t)h * kCropW * 3u + taps +
         (std::uint64_t)batch * (std::uint64_t)dim * 4u;
}

class PersonVitRunner final : public Runner {
public:
  PersonVitRunner(std::string file, std::shared_ptr<genai::WeightSet> ws,
                  std::unique_ptr<MetalPersonVit> m, bool bnneck)
    : _file(std::move(file)), _ws(std::move(ws)), _m(std::move(m)),
      _bnneck(bnneck && _m->config().has_bnneck)
  {
  }

  std::string describe() const override
  {
    const auto& c = _m->config();
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    const int tier = _m->i8_tier();
    return fmt("PersonViT {}: {} blocks x {}, {} MB held, {}{}; the {} "
               "feature ({} wide), flip test {}, {} crops a forward",
               MetalPersonVit::arch_name(c.dim), c.depth, c.dim,
               _m->held_bytes() >> 20,
               _m->uses_matrix_cores() ? "on the matrix cores"
                                       : "on the steel tiles",
               tier >= 0 ? fmt(", block projections int8 ({})",
                               kTier[tier])()
                         : std::string(),
               _bnneck ? "BNNeck's" : "backbone's", c.dim,
               c.flip_test ? "on" : "off", c.batch)();
  }

  int dim() const override { return _m->config().dim; }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return {{_file, _m->held_bytes()}};
  }

  bool embed(const std::uint8_t* rgb, int w, int h, std::size_t row,
             const std::vector<Box>& boxes, std::vector<float>* out,
             std::string* err) override
  {
    const int D = dim();
    const int B = std::max(1, _m->config().batch);
    const std::size_t planes = row * (std::size_t)h;
    for (std::size_t p0 = 0; p0 < boxes.size(); p0 += (std::size_t)B) {
      const std::size_t n =
          std::min<std::size_t>((std::size_t)B, boxes.size() - p0);
      _crops.resize(n * kCrop);
      std::vector<const std::uint8_t*> in(n);
      for (std::size_t i = 0; i < n; ++i) {
        std::uint8_t* dst = _crops.data() + i * kCrop;
        in[i] = dst;
        int x0, y0, x1, y1;
        if (!crop_rect(boxes[p0 + i], w, h, &x0, &y0, &x1, &y1)) {
          std::memset(dst, 0, kCrop);   // the stage drops such boxes
          continue;
        }
        // The box's region as a planar picture of its own, then resized
        // as torchvision's T.Resize((256, 128)) resizes a PIL picture.
        const int bw = x1 - x0, bh = y1 - y0;
        _region.resize((std::size_t)3 * bw * bh);
        for (int c = 0; c < 3; ++c) {
          for (int y = 0; y < bh; ++y) {
            std::memcpy(_region.data() + ((std::size_t)c * bh + y) * bw,
                        rgb + c * planes + (std::size_t)(y0 + y) * row + x0,
                        (std::size_t)bw);
          }
        }
        genai::pil_resize_u8(_region.data(), 3, bh, bw, dst, kCropH, kCropW,
                             genai::PilFilter::kBilinear, 1);
      }
      const std::size_t at = out->size();
      if (!_m->features(in, out, err)) { return false; }
      for (std::size_t i = 0; i < n; ++i) {
        _m->finish(out->data() + at + i * (std::size_t)D,
                   _bnneck ? MetalPersonVit::Feature::kBnNeck
                           : MetalPersonVit::Feature::kBackbone,
                   true);
      }
    }
    return true;
  }

  void release_scratch() override
  {
    _m->release_scratch();
    std::vector<std::uint8_t>().swap(_crops);
    std::vector<std::uint8_t>().swap(_region);
  }

  std::uint64_t flops_counted() const override
  {
    return _m->flops_counted();
  }

  // MEASURED (two people and a background crop, both MSMT17 models):
  // after the BNNeck one person's crops 0.77-0.96, different people and
  // the background 0.0-0.20; before it 0.93-0.99 against 0.53-0.79.
  float default_threshold() const override { return _bnneck ? 0.5f : 0.88f; }

private:
  std::string _file;
  std::shared_ptr<genai::WeightSet> _ws;
  std::unique_ptr<MetalPersonVit> _m;
  bool _bnneck;
  std::vector<std::uint8_t> _crops, _region;
};

class PersonVitFamily final : public Family {
public:
  const char* tag() const noexcept override { return "personvit"; }
  const char* name() const noexcept override { return "PersonViT"; }

  bool recognizes(const std::string& path) const override
  {
    std::string e;
    const std::string f = MetalPersonVit::checkpoint_file(path, &e);
    MetalPersonVit::Config c;
    return !f.empty() && MetalPersonVit::config_from_file(f, &c, &e);
  }

  bool plan(const std::string& path, const Options& o, Plan* out,
            std::string* err) const override
  {
    MetalPersonVit::Config c;
    std::string file;
    if (!resolve_(path, o, &c, &file, err)) { return false; }
    const std::uint64_t held =
        MetalPersonVit::weight_bytes(file, c.i8_tier, err);
    if (held == 0) { return false; }
    out->weights = {{file, held}};
    out->dim = c.dim;
    out->run_bytes = [c](int h, int w) {
      return MetalPersonVit::scratch_bytes(c, c.batch) +
             personvit_host_bytes_(c.batch, c.dim, h, w);
    };
    return true;
  }

  std::unique_ptr<Runner> load(const SessionContextIntf* s,
                               const std::string& path, const Options& o,
                               std::string* err) const override
  {
    MetalPersonVit::Config c;
    std::string file;
    if (!resolve_(path, o, &c, &file, err)) { return nullptr; }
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
    auto m = MetalPersonVit::load(ws, mc, c, err);
    if (!m) { return nullptr; }
    return std::make_unique<PersonVitRunner>(file, std::move(ws),
                                             std::move(m), o.bnneck);
  }

private:
  static bool resolve_(const std::string& path, const Options& o,
                       MetalPersonVit::Config* c, std::string* file,
                       std::string* err)
  {
    *file = MetalPersonVit::checkpoint_file(path, err);
    if (file->empty()) { return false; }
    if (!MetalPersonVit::config_from_file(*file, c, err)) { return false; }
    c->flip_test = o.flip_test;
    c->batch = std::max(1, o.batch);
    c->i8_tier = o.i8_tier;
    c->autotune = o.autotune;
    return true;
  }
};

}  // namespace

const Family&
personvit_family()
{
  static const PersonVitFamily f;
  return f;
}

const std::vector<const Family*>&
families()
{
  static const std::vector<const Family*> all = {&personvit_family()};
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

}  // namespace vpipe::reid
