#include "stages/vision/segment-family.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-bag.h"
#include "common/vpipe-format.h"
#include "generative-models/sam3/metal-sam3.h"
#include "generative-models/sapiens2/metal-sapiens2.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <algorithm>
#include <cmath>

namespace vpipe::segment {

namespace {

using genai::MetalSam3;
using genai::MetalSapiens2;

// ---- Sapiens 2 matting ----------------------------------------------------

class Sapiens2MattingRunner final : public Runner {
public:
  Sapiens2MattingRunner(std::string file,
                        std::shared_ptr<genai::WeightSet> ws,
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
    return fmt("Sapiens 2 {} matting: {} blocks x {}, {} MB held, {}{}{}",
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

  bool segment(const std::uint8_t* rgb, int w, int h, std::size_t row,
               const Query&, Result* out, std::string* err) override
  {
    const std::size_t hw = (std::size_t)h * (std::size_t)w;
    out->planes.resize(4u * hw);
    if (!_m->matte(rgb, w, h, row, out->planes.data(), err)) {
      return false;
    }
    out->masks = 1;
    out->foreground = true;
    out->soft = true;
    out->segments.clear();
    Segment s;
    s.label = "person";
    const float* a = out->mask(0, hw);
    float most = 0.0f;
    for (std::size_t i = 0; i < hw; ++i) { most = std::max(most, a[i]); }
    s.score = most;
    if (!mask_box(a, w, h, 0.5f, &s)) { s.x1 = s.y1 = s.x2 = s.y2 = 0; }
    out->segments.push_back(std::move(s));
    return true;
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

class Sapiens2MattingFamily final : public Family {
public:
  const char* tag() const noexcept override { return "sapiens2-matting"; }
  const char* name() const noexcept override
  {
    return "Sapiens 2 matting";
  }

  bool recognizes(const std::string& path) const override
  {
    std::string e;
    return !MetalSapiens2::checkpoint_file(path, MetalSapiens2::Head::kMatte,
                                           &e)
                .empty();
  }

  bool plan(const std::string& path, const Accel& a, const Query&,
            Plan* out, std::string* err) const override
  {
    MetalSapiens2::Config c;
    std::string file;
    if (!resolve_(path, a, &c, &file, err)) { return false; }
    const std::uint64_t held = MetalSapiens2::weight_bytes(file, c.i8_tier,
                                                           err);
    if (held == 0) { return false; }
    out->weights = {{file, held}};
    out->max_masks = 1;
    // A load's largest read and what is built beside it, too: the load
    // runs inside this arena's span. And the Result's four planes.
    const std::uint64_t tr =
        MetalSapiens2::load_transient_bytes(file, c.i8_tier, nullptr);
    out->run_bytes = [c, tr](int h, int w) {
      return MetalSapiens2::scratch_bytes(c, 1, h, w) + tr +
             (std::uint64_t)h * (std::uint64_t)w * 4u * sizeof(float);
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
    return std::make_unique<Sapiens2MattingRunner>(file, std::move(ws),
                                                   std::move(m));
  }

private:
  static bool resolve_(const std::string& path, const Accel& a,
                       MetalSapiens2::Config* c, std::string* file,
                       std::string* err)
  {
    *file = MetalSapiens2::checkpoint_file(path, MetalSapiens2::Head::kMatte,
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

// ---- SAM 3 ----------------------------------------------------------------

class Sam3Runner final : public Runner {
public:
  Sam3Runner(std::string file, std::shared_ptr<genai::WeightSet> ws,
             std::unique_ptr<MetalSam3> m)
    : _file(std::move(file)), _ws(std::move(ws)), _m(std::move(m))
  {
  }

  std::string describe() const override
  {
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    const int tier = _m->i8_tier();
    return fmt("SAM 3 ({}): {} MB held, {}{}{}",
               _m->tracker_loaded()
                   ? "the detector and its tracker"
                   : "the detector, a text prompt's instances",
               _m->held_bytes() >> 20,
               _m->uses_matrix_cores() ? "on the matrix cores"
                                       : "on the steel tiles",
               tier >= 0 ? fmt(", the ViT's projections int8 ({})",
                               kTier[tier])()
                         : std::string(),
               _m->sage_loaded()
                   ? std::string(_m->config().sage_pv8
                                     ? ", attention int8 (QK and P*V)"
                                     : ", attention int8 (QK)")
                   : std::string())();
  }

  std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const override
  {
    return {{_file, _m->held_bytes()}};
  }

  bool segment(const std::uint8_t* rgb, int w, int h, std::size_t row,
               const Query& q, Result* out, std::string* err) override
  {
    if (q.track != Track::kOff) { return track_(rgb, w, h, row, q, out, err); }
    MetalSam3::Output o;
    std::vector<MetalSam3::Box> bx;
    bx.reserve(q.boxes.size());
    for (const Box& b : q.boxes) {
      bx.push_back({b.x1, b.y1, b.x2, b.y2, b.positive});
    }
    if (!_m->segment(rgb, w, h, row, q.prompt, bx, q.score_threshold,
                     q.max_instances, &o, &out->planes, err)) {
      return false;
    }
    out->masks = (int)o.instances.size();
    out->foreground = false;
    out->soft = false;
    out->segments.clear();
    for (const MetalSam3::Instance& in : o.instances) {
      Segment s;
      s.label = q.prompt.empty() ? std::string("visual") : q.prompt;
      s.score = in.score;
      s.x1 = std::clamp((int)std::floor(in.x1), 0, w);
      s.y1 = std::clamp((int)std::floor(in.y1), 0, h);
      s.x2 = std::clamp((int)std::ceil(in.x2), 0, w);
      s.y2 = std::clamp((int)std::ceil(in.y2), 0, h);
      out->segments.push_back(std::move(s));
    }
    if (out->masks == 0) { out->planes.clear(); }
    return true;
  }

  void release_scratch() override { _m->release_scratch(); }
  void end_stream() override { _track.reset(); }
  std::uint64_t flops_counted() const override
  {
    return _m->flops_counted();
  }
  int i8_tier() const override { return _m->i8_tier(); }
  bool sage() const override { return _m->sage_loaded(); }
  bool ane_attempted() const override { return _m->ane_attempted(); }
  std::uint64_t ane_held_bytes() const override
  {
    return _m->ane_held_bytes();
  }
  long ane_qkv_rows() const override { return _m->ane_qkv_rows(); }
  long ane_ffn_rows() const override { return _m->ane_rows(); }
  long ane_split_rows() const override
  {
    return (long)MetalSam3::kTok * 32;   // 32 ViT layers
  }

private:
  // The tracker: a video's objects carried frame to frame, or one
  // picture's prompted alone.
  bool track_(const std::uint8_t* rgb, int w, int h, std::size_t row,
              const Query& q, Result* out, std::string* err)
  {
    if (!_m->tracker_loaded()) {
      if (err != nullptr) { *err = "the tracker was not loaded"; }
      return false;
    }
    if (q.text_track) { return track_text_(rgb, w, h, row, q, out, err); }
    std::vector<std::pair<int, MetalSam3::ObjectPrompt>> pr;
    for (const ObjectPrompt& o : q.objects) {
      MetalSam3::ObjectPrompt p;
      for (const Point& pt : o.points) {
        p.points.push_back({pt.x, pt.y, pt.positive});
      }
      p.has_box = o.has_box;
      p.box = {o.box.x1, o.box.y1, o.box.x2, o.box.y2, true};
      pr.emplace_back(o.id, std::move(p));
    }
    std::unique_ptr<MetalSam3::Track> one;
    MetalSam3::Track* tr = nullptr;
    if (q.track == Track::kPictures) {
      one = MetalSam3::track_begin(1);
      one->remember = false;  // discarded after this picture
      tr = one.get();
    } else {
      if (!_track) { _track = MetalSam3::track_begin(0); }
      tr = _track.get();
    }
    std::vector<MetalSam3::Tracked> res;
    if (!_m->track(*tr, rgb, w, h, row, pr, &res, &out->planes, err)) {
      return false;
    }
    out->masks = (int)res.size();
    out->foreground = false;
    out->soft = false;
    out->segments.clear();
    const std::size_t hw = (std::size_t)w * (std::size_t)h;
    for (int i = 0; i < out->masks; ++i) {
      const MetalSam3::Tracked& t = res[(std::size_t)i];
      Segment s;
      s.id = t.id;
      s.label = fmt("object {}", t.id)();
      s.score = 1.0 / (1.0 + std::exp(-(double)t.score));
      mask_box(out->planes.data() + (std::size_t)i * hw, w, h, 0.5f, &s);
      out->segments.push_back(std::move(s));
    }
    if (out->masks == 0) { out->planes.clear(); }
    return true;
  }

  // A video tracked by its prompt: the instances found become objects.
  bool track_text_(const std::uint8_t* rgb, int w, int h, std::size_t row,
                   const Query& q, Result* out, std::string* err)
  {
    if (!_track) { _track = MetalSam3::track_begin(0); }
    std::vector<MetalSam3::Tracked> res;
    if (!_m->track_text(*_track, rgb, w, h, row, q.prompt,
                        q.max_instances, &res, &out->planes, err)) {
      return false;
    }
    out->masks = (int)res.size();
    out->foreground = false;
    out->soft = false;
    out->segments.clear();
    for (const MetalSam3::Tracked& t : res) {
      Segment s;
      s.id = t.id;
      s.label = q.prompt;
      s.score = t.det_score;
      s.x1 = t.x1;
      s.y1 = t.y1;
      s.x2 = t.x2;
      s.y2 = t.y2;
      out->segments.push_back(std::move(s));
    }
    if (out->masks == 0) { out->planes.clear(); }
    return true;
  }

  std::string _file;
  std::shared_ptr<genai::WeightSet> _ws;
  std::unique_ptr<MetalSam3> _m;
  std::unique_ptr<MetalSam3::Track> _track;
};

class Sam3Family final : public Family {
public:
  const char* tag() const noexcept override { return "sam3"; }
  const char* name() const noexcept override { return "SAM 3"; }
  bool takes_prompt() const noexcept override { return true; }
  bool takes_objects() const noexcept override { return true; }
  bool takes_ane() const noexcept override { return true; }

  bool recognizes(const std::string& path) const override
  {
    MetalSam3::Config c;
    return MetalSam3::resolve(path, &c, nullptr);
  }

  bool plan(const std::string& path, const Accel& a, const Query& q,
            Plan* out, std::string* err) const override
  {
    MetalSam3::Config c;
    if (!resolve_(path, a, &c, err)) { return false; }
    std::uint64_t held = MetalSam3::weight_bytes(c.file, c.i8_tier, err);
    if (held == 0) { return false; }
    if (c.tracker) { held += MetalSam3::tracker_weight_bytes(c.file); }
    out->weights = {{c.file, held}};
    out->coreml = MetalSam3::ane_runtime_bytes(c);
    const int n = std::clamp(q.max_instances, 1, MetalSam3::kQueries);
    out->max_masks = n;
    const std::uint64_t tr =
        MetalSam3::load_transient_bytes(c.file, c.i8_tier);
    if (q.track != Track::kOff) {
      // The detector's scratch for one forward, the tracker's for n
      // objects, each object's memories, the Result's planes, the
      // resize's middle pass.
      // Tracking by the prompt: its host working set too.
      const std::uint64_t txt =
          q.text_track ? MetalSam3::track_text_host_bytes(n) : 0;
      out->run_bytes = [c, n, tr, txt](int h, int w) {
        const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
        return MetalSam3::scratch_bytes(c, 1, h, w) + tr + txt +
               MetalSam3::track_scratch_bytes(n, h, w) +
               (std::uint64_t)n * MetalSam3::track_object_bytes() +
               hw * (std::uint64_t)n * sizeof(float) +
               3u * (std::uint64_t)h * (std::uint64_t)MetalSam3::kIn;
      };
      return true;
    }
    // The working set; a load's largest read beside it; the Result's
    // planes; the resize's middle pass (host).
    out->run_bytes = [c, n, tr](int h, int w) {
      const std::uint64_t hw = (std::uint64_t)h * (std::uint64_t)w;
      return MetalSam3::scratch_bytes(c, n, h, w) + tr +
             hw * (std::uint64_t)n * sizeof(float) +
             3u * (std::uint64_t)h * (std::uint64_t)MetalSam3::kIn;
    };
    return true;
  }

  std::unique_ptr<Runner> load(const SessionContextIntf* s,
                               const std::string& path, const Accel& a,
                               std::string* err) const override
  {
    MetalSam3::Config c;
    if (!resolve_(path, a, &c, err)) { return nullptr; }
    auto* mc = s != nullptr ? s->services()->metal_compute() : nullptr;
    if (mc == nullptr) {
      if (err != nullptr) { *err = "no metal-compute backend"; }
      return nullptr;
    }
    auto ws = genai::open_weight_set(c.file, s);
    if (!ws) {
      if (err != nullptr) { *err = fmt("cannot open '{}'", c.file)(); }
      return nullptr;
    }
    auto m = MetalSam3::load(ws, mc, c, err);
    if (!m) { return nullptr; }
    return std::make_unique<Sam3Runner>(c.file, std::move(ws),
                                        std::move(m));
  }

private:
  static bool resolve_(const std::string& path, const Accel& a,
                       MetalSam3::Config* c, std::string* err)
  {
    if (!MetalSam3::resolve(path, c, err)) { return false; }
    c->i8_tier = a.i8_tier;
    c->autotune = a.autotune;
    c->sage_attn = a.sage_attn;
    c->sage_pv8 = a.sage_pv8;
    c->tracker = a.tracker;
    c->ane_ffn = a.ane_ffn;
    c->ane_qkv = a.ane_ffn && a.ane_qkv;
    c->ane_rows = a.ane_rows;
    c->ane_int8 = c->ane_qkv && a.ane_int8;
    c->ane_int8_plain = c->ane_int8 && a.ane_int8_plain;
    return true;
  }
};

}  // namespace

bool
mask_box(const float* m, int w, int h, float threshold, Segment* out)
{
  int x1 = w, y1 = h, x2 = 0, y2 = 0;
  for (int y = 0; y < h; ++y) {
    const float* r = m + (std::size_t)y * w;
    for (int x = 0; x < w; ++x) {
      if (r[x] > threshold) {
        x1 = std::min(x1, x);
        x2 = std::max(x2, x + 1);
        y1 = std::min(y1, y);
        y2 = std::max(y2, y + 1);
      }
    }
  }
  if (x2 <= x1 || y2 <= y1) { return false; }
  out->x1 = x1;
  out->y1 = y1;
  out->x2 = x2;
  out->y2 = y2;
  return true;
}

bool
parse_boxes(const FlexData& v, std::vector<Box>* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (v.is_null()) { return true; }
  if (!v.is_array()) { return fail("boxes: not a list"); }
  const FlexData::ConstArrayView a = v.as_array();
  for (std::size_t i = 0; i < a.size(); ++i) {
    const FlexData e = a[i];
    Box b;
    bool ok = false;
    if (e.is_array()) {
      const FlexData::ConstArrayView c = e.as_array();
      if (c.size() == 4 || c.size() == 5) {
        b.x1 = (float)c[0].as_real();
        b.y1 = (float)c[1].as_real();
        b.x2 = (float)c[2].as_real();
        b.y2 = (float)c[3].as_real();
        if (c.size() == 5) { b.positive = c[4].as_real(1.0) != 0.0; }
        ok = true;
      }
    } else if (e.is_object()) {
      b.x1 = (float)bag::real(e, "x1");
      b.y1 = (float)bag::real(e, "y1");
      b.x2 = (float)bag::real(e, "x2");
      b.y2 = (float)bag::real(e, "y2");
      b.positive = !bag::has(e, "positive") ||
                   e.as_object().at("positive").as_bool(true);
      ok = bag::has(e, "x1") && bag::has(e, "y1") && bag::has(e, "x2") &&
           bag::has(e, "y2");
    }
    if (!ok) {
      return fail(fmt("boxes: entry {} is not [x1, y1, x2, y2(, label)] "
                      "or {{x1, y1, x2, y2, positive}}", i)());
    }
    if (!(b.x2 > b.x1 && b.y2 > b.y1)) {
      return fail(fmt("boxes: entry {} is empty ({}, {}, {}, {})", i, b.x1,
                      b.y1, b.x2, b.y2)());
    }
    out->push_back(b);
  }
  return true;
}

bool
parse_points(const FlexData& v, std::vector<Point>* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (v.is_null()) { return true; }
  if (!v.is_array()) { return fail("points: not a list"); }
  const FlexData::ConstArrayView a = v.as_array();
  for (std::size_t i = 0; i < a.size(); ++i) {
    const FlexData e = a[i];
    Point p;
    bool ok = false;
    if (e.is_array()) {
      const FlexData::ConstArrayView c = e.as_array();
      if (c.size() == 2 || c.size() == 3) {
        p.x = (float)c[0].as_real();
        p.y = (float)c[1].as_real();
        if (c.size() == 3) { p.positive = c[2].as_real(1.0) != 0.0; }
        ok = true;
      }
    } else if (e.is_object()) {
      p.x = (float)bag::real(e, "x");
      p.y = (float)bag::real(e, "y");
      p.positive = !bag::has(e, "positive") ||
                   e.as_object().at("positive").as_bool(true);
      ok = bag::has(e, "x") && bag::has(e, "y");
    }
    if (!ok || !std::isfinite(p.x) || !std::isfinite(p.y)) {
      return fail(fmt("points: entry {} is not [x, y(, label)] or {{x, y, "
                      "positive}}", i)());
    }
    out->push_back(p);
  }
  return true;
}

bool
parse_objects(const FlexData& v, std::vector<ObjectPrompt>* out,
              std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (v.is_null()) { return true; }
  if (!v.is_array()) { return fail("objects: not a list"); }
  const FlexData::ConstArrayView a = v.as_array();
  const std::size_t first = out->size();
  for (std::size_t i = 0; i < a.size(); ++i) {
    const FlexData e = a[i];
    if (!e.is_object()) {
      return fail(fmt("objects: entry {} is not {{id, points, box}}", i)());
    }
    ObjectPrompt o;
    o.id = (int)i + 1;
    if (bag::has(e, "id")) {
      const double id = bag::real(e, "id");
      if (!(id >= 0 && id <= 2147483647.0) || id != std::floor(id)) {
        return fail(fmt("objects: entry {}'s id is not a non-negative "
                        "integer", i)());
      }
      o.id = (int)id;
    }
    std::string perr;
    if (bag::has(e, "points") &&
        !parse_points(e.as_object().at("points"), &o.points, &perr)) {
      return fail(fmt("objects: entry {}: {}", i, perr)());
    }
    if (bag::has(e, "box")) {
      std::vector<Box> bx;
      FlexData one = FlexData::make_array();
      one.as_array().push_back(e.as_object().at("box"));
      if (!parse_boxes(one, &bx, &perr)) {
        return fail(fmt("objects: entry {}: {}", i, perr)());
      }
      o.has_box = true;
      o.box = bx[0];
    }
    if (o.points.empty() && !o.has_box) {
      return fail(fmt("objects: entry {} has neither points nor a box",
                      i)());
    }
    for (std::size_t k = first; k < out->size(); ++k) {
      if ((*out)[k].id == o.id) {
        return fail(fmt("objects: two entries of id {}", o.id)());
      }
    }
    out->push_back(std::move(o));
  }
  return true;
}

const Family&
sapiens2_matting_family()
{
  static const Sapiens2MattingFamily f;
  return f;
}

const Family&
sam3_family()
{
  static const Sam3Family f;
  return f;
}

const std::vector<const Family*>&
families()
{
  static const std::vector<const Family*> all = {
      &sapiens2_matting_family(), &sam3_family()};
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

}  // namespace vpipe::segment
