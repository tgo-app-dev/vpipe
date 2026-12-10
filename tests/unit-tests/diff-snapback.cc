// diff-snapback: an edit's untouched pixels restored from the picture
// it edited (Ideogram 4.6's diff_snapback).
//
// Against the reference (VPIPE_IDEOGRAM46_GOLDEN, its snapback/ dir from
// tools/dump_ideogram46_golden.py snapback: the reference restated with
// its own OpenCV and numpy calls, every plane written): the blur's taps,
// the difference, the blur, the core, the distance, the alpha and the
// ring to the bit; OpenCV's float LAB both ways; the shaded output and
// the composite. The rest needs no golden: the reference's own unit
// tests (tests/test_snapback.py) restated, and the stage.

#include "minitest.h"

#include "stages/audio-video/diff-snapback.h"
#include "stages/audio-video/diff-snapback-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/pil-resize.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"

#include <malloc/malloc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;

namespace {

namespace fs = std::filesystem;
namespace sb = vpipe::snapback;

fs::path
golden_()
{
  const char* v = std::getenv("VPIPE_IDEOGRAM46_GOLDEN");
  if (v == nullptr || *v == '\0') { return {}; }
  const fs::path p = fs::path(v) / "snapback";
  return fs::exists(p / "manifest.json") ? p : fs::path();
}

template <typename T>
std::vector<T>
read_(const fs::path& p)
{
  std::vector<T> v;
  std::ifstream in(p, std::ios::binary);
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  in.seekg(0, std::ios::beg);
  v.resize((std::size_t)n / sizeof(T));
  in.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

FlexData
manifest_(const fs::path& dir)
{
  std::ifstream in(dir / "manifest.json");
  return FlexData::from_json(in);
}

// A member of an object, null when absent.
FlexData
get_(const FlexData& o, const char* key)
{
  if (!o.is_object()) { return FlexData(); }
  const auto v = o.as_object();
  return v.contains(key) ? v.at(key) : FlexData();
}

// How many of n values differ, and by how much at most.
template <typename T>
void
diff_(const std::vector<T>& got, const std::vector<T>& want,
      std::size_t* n_off, double* worst)
{
  *n_off = 0;
  *worst = 0.0;
  const std::size_t n = std::min(got.size(), want.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (got[i] != want[i]) {
      ++*n_off;
      *worst = std::max(*worst, std::fabs((double)got[i] - (double)want[i]));
    }
  }
  if (got.size() != want.size()) { *n_off += 1u << 30; }
}

}  // namespace

TEST(diff_snapback, the_blur_is_opencvs)
{
  const fs::path dir = golden_();
  if (dir.empty()) {
    std::printf("SKIP: VPIPE_IDEOGRAM46_GOLDEN has no snapback/\n");
    return;
  }
  ASSERT_TRUE(sb::gaussian_ksize(8.0) == 65);
  const auto want = read_<float>(dir / "gauss_kernel.f32");
  const auto got = sb::gaussian_kernel(65, 8.0);
  std::size_t off = 0;
  double worst = 0.0;
  diff_(got, want, &off, &worst);
  std::printf("  taps: %zu of %zu differ (worst %.3g)\n", off, want.size(),
              worst);
  EXPECT_TRUE(off == 0);
}

TEST(diff_snapback, lab_is_opencvs_float_path)
{
  const fs::path dir = golden_();
  if (dir.empty()) {
    std::printf("SKIP: VPIPE_IDEOGRAM46_GOLDEN has no snapback/\n");
    return;
  }
  const auto in = read_<std::uint8_t>(dir / "lab_in.u8");
  const auto lab_want = read_<float>(dir / "lab_out.f32");
  const auto back_want = read_<float>(dir / "lab_back.f32");
  const std::size_t n = in.size() / 3;
  ASSERT_TRUE(n > 0 && lab_want.size() == 3 * n && back_want.size() == 3 * n);
  std::vector<float> lab(3 * n), back(3 * n);
  const float shift[3] = {-1.75f, 0.625f, -0.3125f};
  for (std::size_t i = 0; i < n; ++i) {
    sb::rgb_to_lab(&in[3 * i], &lab[3 * i]);
    float s[3];
    for (int c = 0; c < 3; ++c) { s[c] = lab_want[3 * i + c] + shift[c]; }
    sb::lab_to_rgb(s, &back[3 * i]);
  }
  std::size_t off_f = 0, off_b = 0;
  double worst_f = 0.0, worst_b = 0.0;
  diff_(lab, lab_want, &off_f, &worst_f);
  diff_(back, back_want, &off_b, &worst_b);
  // What the difference does to a shaded pixel: rgb * 255 rounded.
  std::size_t level = 0;
  for (std::size_t i = 0; i < 3 * n; ++i) {
    auto q = [](float v) {
      return std::nearbyint(std::min(std::max(v, 0.0f), 1.0f) * 255.0f);
    };
    level += q(back[i]) != q(back_want[i]) ? 1 : 0;
  }
  // The table's every node (channels at k / 32: no interpolation).
  const auto node_want = read_<float>(dir / "lab_nodes.f32");
  ASSERT_TRUE(node_want.size() == 33u * 33 * 33 * 3);
  std::vector<float> node(node_want.size());
  for (int i = 0; i < 33 * 33 * 33; ++i) {
    const float rgb[3] = {(float)(i / (33 * 33)) / 32.0f,
                          (float)(i / 33 % 33) / 32.0f,
                          (float)(i % 33) / 32.0f};
    sb::unit_rgb_to_lab(rgb, &node[(size_t)i * 3]);
  }
  std::size_t off_n = 0;
  double worst_n = 0.0;
  diff_(node, node_want, &off_n, &worst_n);
  // Back, in rows 61 wide: the last 61 % 8 pixels take the scalar loop.
  const auto tail_want = read_<float>(dir / "lab_back_61.f32");
  ASSERT_TRUE(tail_want.size() == 61u * 71 * 3);
  std::vector<float> tail(tail_want.size());
  std::size_t off_t = 0, off_tt = 0;
  for (std::size_t i = 0; i < 61u * 71; ++i) {
    float s[3];
    for (int c = 0; c < 3; ++c) { s[c] = lab_want[3 * i + c] + shift[c]; }
    const bool row_tail = (i % 61) >= 56;
    sb::lab_to_rgb(s, &tail[3 * i], row_tail);
    for (int c = 0; c < 3; ++c) {
      if (tail[3 * i + c] != tail_want[3 * i + c]) {
        ++off_t;
        off_tt += row_tail ? 1 : 0;
      }
    }
  }
  std::printf("  to LAB: %zu of %zu values differ (worst %.3g), nodes %zu "
              "of %zu (worst %.3g); back: %zu (worst %.3g), %zu a level "
              "apart; rows of 61: %zu differ, %zu in the tails\n", off_f,
              3 * n, worst_f, off_n, node.size(), worst_n, off_b, worst_b,
              level, off_t, off_tt);
  EXPECT_TRUE(off_f == 0);
  EXPECT_TRUE(off_n == 0);
  EXPECT_TRUE(off_b == 0);
  EXPECT_TRUE(off_t == 0);
}

TEST(diff_snapback, matches_the_reference)
{
  const fs::path dir = golden_();
  if (dir.empty()) {
    std::printf("SKIP: VPIPE_IDEOGRAM46_GOLDEN has no snapback/\n");
    return;
  }
  const FlexData man = manifest_(dir);
  const FlexData cases_d = get_(man, "cases");
  ASSERT_TRUE(cases_d.is_array());
  if (!cases_d.is_array()) { return; }
  const auto cases = cases_d.as_array();
  ASSERT_TRUE(cases.size() >= 9);
  bool saw_fit = false;
  for (std::size_t k = 0; k < cases.size(); ++k) {
    const FlexData c = cases[k];
    const std::string name(get_(c, "name").as_string());
    const int w = (int)get_(c, "w").as_int();
    const int h = (int)get_(c, "h").as_int();
    const std::size_t hw = (std::size_t)w * h;
    sb::Params prm;
    prm.threshold = (float)get_(c, "threshold").as_real(15.0);
    prm.blur = (float)get_(c, "blur").as_real(8.0);
    prm.feather = (float)get_(c, "feather").as_real(60.0);
    prm.shade_match = get_(c, "shade_match").as_bool(true);
    // The reference and the mask as given, then fitted to the output
    // the way diff_snapback fits them (Pillow's LANCZOS, "L" + NEAREST).
    const int rw = (int)get_(c, "ref_w").as_int(w);
    const int rh = (int)get_(c, "ref_h").as_int(h);
    auto ref = read_<std::uint8_t>(dir / (name + "_ref.u8"));
    const auto out = read_<std::uint8_t>(dir / (name + "_out.u8"));
    ASSERT_TRUE(ref.size() == (std::size_t)3 * rw * rh &&
                out.size() == 3 * hw);
    if (rw != w || rh != h) {
      std::vector<std::uint8_t> fit(3 * hw);
      sb::fit_reference(ref.data(), rh, rw, h, w, fit.data());
      std::size_t o_f;
      double w_f;
      diff_(fit, read_<std::uint8_t>(dir / (name + "_reffit.u8")), &o_f,
            &w_f);
      std::printf("  %-8s reference %dx%d -> %dx%d (LANCZOS): %zu differ "
                  "(%.0f)\n", name.c_str(), rw, rh, w, h, o_f, w_f);
      EXPECT_TRUE(o_f == 0);
      ref = std::move(fit);
      saw_fit = true;
    }
    std::vector<std::uint8_t> mask;
    if (get_(c, "mask").as_bool()) {
      mask = read_<std::uint8_t>(dir / (name + "_mask.u8"));
      const int mc = (int)get_(c, "mask_c").as_int(1);
      const int mw = (int)get_(c, "mask_w").as_int(w);
      const int mh = (int)get_(c, "mask_h").as_int(h);
      ASSERT_TRUE(mask.size() == (std::size_t)mc * mw * mh);
      if (mc != 1 || mw != w || mh != h) {
        std::vector<std::uint8_t> fit(hw);
        sb::fit_mask(mask.data(), mc, mh, mw, h, w, fit.data());
        std::size_t o_m;
        double w_m;
        diff_(fit, read_<std::uint8_t>(dir / (name + "_maskfit.u8")), &o_m,
              &w_m);
        std::printf("  %-8s mask [%d, %d, %d] -> %dx%d (L, NEAREST): %zu "
                    "differ\n", name.c_str(), mc, mh, mw, w, h, o_m);
        EXPECT_TRUE(o_m == 0);
        mask = std::move(fit);
      }
    }
    std::vector<std::uint8_t> res(3 * hw);
    sb::Trace tr;
    sb::apply(out.data(), ref.data(), mask.empty() ? nullptr : mask.data(),
              w, h, prm, res.data(), &tr);

    std::size_t o_d, o_b, o_c, o_di, o_a, o_r, o_s, o_x;
    double w_d, w_b, w_c, w_di, w_a, w_r, w_s, w_x;
    diff_(tr.d, read_<float>(dir / (name + "_d.f32")), &o_d, &w_d);
    diff_(tr.blurred, read_<float>(dir / (name + "_blurred.f32")), &o_b,
          &w_b);
    diff_(tr.core, read_<std::uint8_t>(dir / (name + "_core.u8")), &o_c,
          &w_c);
    std::vector<float> dist = tr.dist;
    for (float& v : dist) { v = std::min(v, 1e6f); }
    diff_(dist, read_<float>(dir / (name + "_dist.f32")), &o_di, &w_di);
    diff_(tr.alpha, read_<float>(dir / (name + "_alpha.f32")), &o_a, &w_a);
    const bool has_ring = fs::exists(dir / (name + "_ring.u8"));
    if (has_ring) {
      diff_(tr.ring, read_<std::uint8_t>(dir / (name + "_ring.u8")), &o_r,
            &w_r);
    } else {
      o_r = tr.ring.empty() ? 0 : 1;
      w_r = 0;
    }
    diff_(tr.shaded, read_<std::uint8_t>(dir / (name + "_shaded.u8")),
          &o_s, &w_s);
    diff_(res, read_<std::uint8_t>(dir / (name + "_snapped.u8")), &o_x,
          &w_x);
    const FlexData sh_d = get_(c, "shifts");
    double w_shift = 0.0;
    if (sh_d.is_array() && sh_d.as_array().size() == 3) {
      const auto sh = sh_d.as_array();
      for (std::size_t i = 0; i < 3; ++i) {
        w_shift = std::max(w_shift, std::fabs((double)tr.shift[i] -
                                              sh[i].as_real()));
      }
    } else if (tr.shaded_applied) {
      w_shift = 1e9;
    }
    std::printf("  %-8s %dx%d: d %zu, blur %zu (%.3g), core %zu, dist %zu "
                "(%.3g), alpha %zu, ring %zu (%zu px); shift %.3g; shaded "
                "%zu (%.0f), result %zu of %zu differ (%.0f)\n",
                name.c_str(), w, h, o_d, o_b, w_b, o_c, o_di, w_di, o_a, o_r,
                tr.ring_pixels, w_shift, o_s, w_s, o_x, 3 * hw, w_x);
    EXPECT_TRUE(o_d == 0);
    EXPECT_TRUE(o_b == 0);
    EXPECT_TRUE(o_c == 0);
    EXPECT_TRUE(o_di == 0);
    EXPECT_TRUE(o_a == 0);
    EXPECT_TRUE(o_r == 0);
    EXPECT_TRUE(tr.ring_pixels ==
                (std::size_t)get_(c, "ring").as_int());
    EXPECT_TRUE(w_shift == 0.0);
    EXPECT_TRUE(o_s == 0);
    EXPECT_TRUE(o_x == 0);
  }
  EXPECT_TRUE(saw_fit);
}


// ---- the reference's own tests (tests/test_snapback.py), restated -------

namespace {

using Pic = std::vector<std::uint8_t>;   // planar [3, h, w]

// Image.effect_noise(size, sigma).convert("RGB"): grey Gaussian noise
// about 128 (any such noise serves these tests).
Pic
noise_(int w, int h, double sigma, unsigned seed)
{
  std::mt19937 g(seed);
  std::normal_distribution<double> n(128.0, sigma);
  const std::size_t hw = (std::size_t)w * h;
  Pic p(3 * hw);
  for (std::size_t i = 0; i < hw; ++i) {
    const double v = std::min(255.0, std::max(0.0, std::nearbyint(n(g))));
    p[i] = p[hw + i] = p[2 * hw + i] = (std::uint8_t)v;
  }
  return p;
}

Pic
solid_(int w, int h, std::uint8_t v)
{
  return Pic((std::size_t)3 * w * h, v);
}

Pic
snap_(const Pic& out, const Pic& ref, const std::uint8_t* mask, int w,
      int h, const sb::Params& p = sb::Params{},
      const std::uint8_t* cref = nullptr)
{
  Pic res((std::size_t)3 * w * h);
  sb::apply(out.data(), ref.data(), mask, w, h, p, res.data(), nullptr, 0,
            cref);
  return res;
}

}  // namespace

TEST(diff_snapback, unchanged_pixels_come_back_byte_exact)
{
  const int w = 256, h = 256;
  const std::size_t hw = (std::size_t)w * h;
  const Pic ref = noise_(w, h, 40.0, 1);
  // The output drifts everywhere by a few levels and repaints a square.
  Pic out(3 * hw);
  for (std::size_t i = 0; i < 3 * hw; ++i) {
    out[i] = (std::uint8_t)std::min(255, ref[i] + 3);
  }
  for (int c = 0; c < 3; ++c) {
    for (int y = 64; y < 128; ++y) {
      for (int x = 64; x < 128; ++x) {
        out[c * hw + (std::size_t)y * w + x] = 250;
      }
    }
  }
  const Pic res = snap_(out, ref, nullptr, w, h);
  bool exact = true;
  double sum = 0.0;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t i = c * hw + (std::size_t)y * w + x;
        if (y >= 200 && x >= 200 && res[i] != ref[i]) { exact = false; }
        if (y >= 90 && y < 100 && x >= 90 && x < 100) { sum += res[i]; }
      }
    }
  }
  EXPECT_TRUE(exact);
  EXPECT_TRUE(sum / 300.0 > 200.0);
}

TEST(diff_snapback, identical_output_snaps_back_to_the_reference_exactly)
{
  const Pic ref = noise_(128, 96, 50.0, 2);
  EXPECT_TRUE(snap_(ref, ref, nullptr, 128, 96) == ref);
}

TEST(diff_snapback, masked_region_survives_even_without_pixel_change)
{
  const int w = 64, h = 64;
  const Pic ref = solid_(w, h, 0), out = solid_(w, h, 255);
  std::vector<std::uint8_t> mask((std::size_t)w * h, 0);
  for (int y = 0; y < 16; ++y) {
    for (int x = 0; x < 16; ++x) { mask[(std::size_t)y * w + x] = 255; }
  }
  sb::Params p;
  p.threshold = 1e9f;
  p.feather = 0.0f;
  p.shade_match = false;
  const Pic res = snap_(out, ref, mask.data(), w, h, p);
  bool in = true, outside = true;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::uint8_t v = res[(std::size_t)c * w * h + y * w + x];
        if (y < 16 && x < 16 && v != 255) { in = false; }
        if (y >= 16 && x >= 16 && v != 0) { outside = false; }
      }
    }
  }
  EXPECT_TRUE(in);
  EXPECT_TRUE(outside);
}

TEST(diff_snapback, change_reference_decouples_detection_from_the_base)
{
  const int w = 256, h = 256;
  const Pic ref = noise_(w, h, 60.0, 3);
  Pic half((std::size_t)3 * 128 * 128), rt(ref.size());
  vpipe::genai::pil_resize_u8(ref.data(), 3, h, w, half.data(), 128, 128,
                              vpipe::genai::PilFilter::kLanczos);
  vpipe::genai::pil_resize_u8(half.data(), 3, 128, 128, rt.data(), h, w,
                              vpipe::genai::PilFilter::kLanczos);
  EXPECT_TRUE(rt != ref);
  EXPECT_TRUE(snap_(rt, ref, nullptr, w, h, sb::Params{}, rt.data()) ==
              ref);
  // Measured against the reference instead, the round trip's loss is
  // a change somewhere, and the output keeps some of it.
  EXPECT_TRUE(snap_(rt, ref, nullptr, w, h) != ref);
}

// ---- the stage -----------------------------------------------------------

namespace {

using vpipe::DiffSnapbackStage;

// Emits its beats, then the end of the stream.
class ListSource : public TypedStage<ListSource> {
public:
  static constexpr const char* kTypeName = "ut-snapback-src";
  using TypedStage::TypedStage;
  std::vector<TensorBeat> beats;
  Job process(RuntimeContext& ctx) override
  {
    if (_i >= beats.size()) { ctx.signal_done(); co_return; }
    co_await ctx.write(0, make_payload<TensorBeatPayload>(beats[_i++]));
  }
private:
  std::size_t _i = 0;
};

class Sink : public TypedStage<Sink> {
public:
  static constexpr const char* kTypeName = "ut-snapback-sink";
  using TypedStage::TypedStage;
  std::vector<TensorBeat> out;
  Job process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* p = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      std::lock_guard<std::mutex> g(_mu);
      out.push_back(static_cast<const TensorBeat&>(*p));
    }
  }
private:
  std::mutex _mu;
};

TensorBeat
beat_(const std::vector<std::uint8_t>& px, int c, int w, int h,
      TensorBeat::DType dt = TensorBeat::DType::U8, int batch_index = -1,
      bool stopped = false)
{
  TensorBeat tb;
  tb.dtype = dt;
  tb.shape = {c, h, w};
  const std::size_t n = (std::size_t)c * w * h;
  if (dt == TensorBeat::DType::U8) {
    tb.resize_contiguous(n);
    std::memcpy(tb.as_u8(), px.data(), n);
  } else if (dt == TensorBeat::DType::F16) {
    tb.resize_contiguous(n);
    for (std::size_t i = 0; i < n; ++i) {
      const _Float16 v = (_Float16)((float)px[i] / 255.0f);
      std::memcpy(tb.as_f16() + i, &v, 2);
    }
  } else {
    tb.resize_contiguous(n);
    for (std::size_t i = 0; i < n; ++i) {
      tb.as_f32()[i] = (float)px[i] / 255.0f;
    }
  }
  tb.sideband = FlexData::make_object();
  auto o = tb.sideband.as_object();
  o.insert("tag", FlexData::make_int((std::int64_t)n + c));
  if (batch_index >= 0) {
    o.insert(std::string(sideband::kBatchIndex),
             FlexData::make_int(batch_index));
  }
  if (stopped) {
    o.insert(std::string(sideband::kBatchStopped),
             FlexData::make_bool(true));
  }
  return tb;
}

Pic
pixels_(const TensorBeat& tb)
{
  const std::size_t n = tb.element_count();
  return Pic(tb.as_u8(), tb.as_u8() + n);
}

// The pictures through a diff-snapback stage; a null list leaves that
// port unwired.
std::vector<TensorBeat>
run_(Session& sess, const std::vector<TensorBeat>& images,
     const std::vector<TensorBeat>* refs,
     const std::vector<TensorBeat>* masks,
     const std::vector<TensorBeat>* crefs, FlexData cfg)
{
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src = [&](const std::vector<TensorBeat>* b, const char* id)
      -> Stage* {
    if (b == nullptr) { return nullptr; }
    auto s = std::make_unique<ListSource>(&sess, id, std::vector<InEdge>{},
                                          FlexData::make_object());
    s->beats = *b;
    s->allocate_oports(1);
    return pl->insert_stage(std::move(s));
  };
  std::vector<InEdge> edges{{src(&images, "img"), 0}};
  Stage* const side[3] = {src(refs, "ref"), src(masks, "mask"),
                          src(crefs, "cref")};
  for (Stage* s : side) { edges.push_back({s, 0}); }
  auto st = std::make_unique<DiffSnapbackStage>(&sess, "snap",
                                                std::move(edges),
                                                std::move(cfg));
  Stage* snap = pl->insert_stage(std::move(st));
  auto sk = std::make_unique<Sink>(&sess, "sink",
                                   std::vector<InEdge>{{snap, 0}},
                                   FlexData::make_object());
  auto* sink = static_cast<Sink*>(pl->insert_stage(std::move(sk)));
  PipelineRuntime rt(pl.get(), &sess);
  if (!rt.launch()) { return {}; }
  rt.wait_idle();
  rt.stop();
  return sink->out;
}

FlexData
cfg_(const char* rule = nullptr)
{
  FlexData c = FlexData::make_object();
  if (rule != nullptr) {
    c.as_object().insert("size_rule", FlexData::make_string(rule));
  }
  return c;
}

// An edited picture: `ref` drifted a level or two, a patch repainted.
Pic
edit_(const Pic& ref, int w, int h, int x0, int y0, unsigned seed)
{
  std::mt19937 g(seed);
  const std::size_t hw = (std::size_t)w * h;
  Pic out(ref.size());
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = (std::uint8_t)std::min(255, ref[i] + (int)(i / hw) + 1);
  }
  for (int c = 0; c < 3; ++c) {
    for (int y = y0; y < std::min(h, y0 + h / 3); ++y) {
      for (int x = x0; x < std::min(w, x0 + w / 3); ++x) {
        out[c * hw + (std::size_t)y * w + x] = (std::uint8_t)(g() & 255);
      }
    }
  }
  return out;
}

}  // namespace

TEST(diff_snapback, the_stage_is_the_rule)
{
  Session sess;
  const int w = 160, h = 120;
  const Pic ref = noise_(w, h, 30.0, 4);
  const Pic out = edit_(ref, w, h, 40, 30, 5);
  const Pic want = snap_(out, ref, nullptr, w, h);
  // U8 in place, then F16 and F32 pictures and references: the same
  // composite (a level k is k / 255 at either width and comes back).
  for (const auto dt : {TensorBeat::DType::U8, TensorBeat::DType::F16,
                        TensorBeat::DType::F32}) {
    const std::vector<TensorBeat> im{beat_(out, 3, w, h, dt)};
    const std::vector<TensorBeat> rf{beat_(ref, 3, w, h, dt)};
    const auto got = run_(sess, im, &rf, nullptr, nullptr, cfg_());
    ASSERT_TRUE(got.size() == 1);
    if (got.size() != 1) { continue; }
    EXPECT_TRUE(got[0].dtype == TensorBeat::DType::U8);
    EXPECT_TRUE(got[0].shape == (std::vector<std::int64_t>{3, h, w}));
    EXPECT_TRUE(pixels_(got[0]) == want);
    // The picture's sideband travels with it.
    EXPECT_TRUE(got[0].sideband.as_object().at("tag").as_int() ==
                (std::int64_t)3 * w * h + 3);
  }
}

TEST(diff_snapback, side_inputs_pair_by_generation)
{
  Session sess;
  const int w = 96, h = 64;
  const Pic ra = noise_(w, h, 30.0, 6), rb = noise_(w, h, 30.0, 7);
  const Pic oa = edit_(ra, w, h, 10, 10, 8), ob = edit_(rb, w, h, 50, 20, 9);
  // One reference: every picture's.
  {
    const std::vector<TensorBeat> im{beat_(oa, 3, w, h),
                                     beat_(ob, 3, w, h)};
    const std::vector<TensorBeat> rf{beat_(ra, 3, w, h)};
    const auto got = run_(sess, im, &rf, nullptr, nullptr, cfg_());
    ASSERT_TRUE(got.size() == 2);
    if (got.size() == 2) {
      EXPECT_TRUE(pixels_(got[0]) == snap_(oa, ra, nullptr, w, h));
      EXPECT_TRUE(pixels_(got[1]) == snap_(ob, ra, nullptr, w, h));
    }
  }
  // Several: one a generation. A batch's later picture is its first's
  // generation; a stopped one goes out as it came but still takes its
  // generation's reference.
  {
    const std::vector<TensorBeat> im{
        beat_(oa, 3, w, h, TensorBeat::DType::U8, 0),
        beat_(ob, 3, w, h, TensorBeat::DType::U8, 1),
        beat_(ob, 3, w, h, TensorBeat::DType::U8, 0, true),
        beat_(ob, 3, w, h, TensorBeat::DType::U8, 0)};
    const std::vector<TensorBeat> rf{beat_(ra, 3, w, h),
                                     beat_(ra, 3, w, h),
                                     beat_(rb, 3, w, h)};
    const auto got = run_(sess, im, &rf, nullptr, nullptr, cfg_());
    ASSERT_TRUE(got.size() == 4);
    if (got.size() == 4) {
      EXPECT_TRUE(pixels_(got[0]) == snap_(oa, ra, nullptr, w, h));
      EXPECT_TRUE(pixels_(got[1]) == snap_(ob, ra, nullptr, w, h));
      EXPECT_TRUE(pixels_(got[2]) == ob);
      EXPECT_TRUE(pixels_(got[3]) == snap_(ob, rb, nullptr, w, h));
    }
  }
  // A consumed reference that runs out: the rest pass unchanged.
  {
    const std::vector<TensorBeat> im{beat_(oa, 3, w, h),
                                     beat_(ob, 3, w, h),
                                     beat_(oa, 3, w, h)};
    const std::vector<TensorBeat> rf{beat_(ra, 3, w, h),
                                     beat_(rb, 3, w, h)};
    const auto got = run_(sess, im, &rf, nullptr, nullptr, cfg_());
    ASSERT_TRUE(got.size() == 3);
    if (got.size() == 3) {
      EXPECT_TRUE(pixels_(got[1]) == snap_(ob, rb, nullptr, w, h));
      EXPECT_TRUE(pixels_(got[2]) == oa);
    }
  }
}

TEST(diff_snapback, a_reference_of_another_size_follows_the_size_rule)
{
  Session sess;
  const int w = 128, h = 96, rw = 200, rh = 150;
  const Pic big = noise_(rw, rh, 30.0, 10);
  Pic ref((std::size_t)3 * w * h);
  sb::fit_reference(big.data(), rh, rw, h, w, ref.data());
  const Pic out = edit_(ref, w, h, 20, 20, 11);
  const std::vector<TensorBeat> im{beat_(out, 3, w, h)};
  const std::vector<TensorBeat> rf{beat_(big, 3, rw, rh)};
  // same_size, the reference pipeline's rule: not this picture's.
  auto got = run_(sess, im, &rf, nullptr, nullptr, cfg_());
  ASSERT_TRUE(got.size() == 1);
  if (got.size() == 1) { EXPECT_TRUE(pixels_(got[0]) == out); }
  // fit: diff_snapback's own resize, then the rule.
  got = run_(sess, im, &rf, nullptr, nullptr, cfg_("fit"));
  ASSERT_TRUE(got.size() == 1);
  if (got.size() == 1) {
    EXPECT_TRUE(got[0].shape == (std::vector<std::int64_t>{3, h, w}));
    EXPECT_TRUE(pixels_(got[0]) == snap_(out, ref, nullptr, w, h));
  }
}

TEST(diff_snapback, the_mask_and_change_reference_ports)
{
  Session sess;
  const int w = 120, h = 90;
  const Pic ref = noise_(w, h, 30.0, 12);
  const Pic out = edit_(ref, w, h, 60, 40, 13);
  // An RGB mask at another size, read as its luma and resized NEAREST.
  const int mw = 61, mh = 47;
  Pic m((std::size_t)3 * mw * mh, 0);
  for (int y = 5; y < 20; ++y) {
    for (int x = 5; x < 25; ++x) {
      m[(std::size_t)y * mw + x] = 200;                 // luma ~60: out
      m[(std::size_t)mw * mh + y * mw + x] = 220;       // luma ~189: in
    }
  }
  std::vector<std::uint8_t> mfit((std::size_t)w * h);
  sb::fit_mask(m.data(), 3, mh, mw, h, w, mfit.data());
  std::size_t in = 0;
  for (const std::uint8_t v : mfit) { in += v > 127; }
  EXPECT_TRUE(in > 0);
  const Pic cref = edit_(ref, w, h, 0, 0, 14);
  const std::vector<TensorBeat> im{beat_(out, 3, w, h)};
  const std::vector<TensorBeat> rf{beat_(ref, 3, w, h)};
  const std::vector<TensorBeat> mk{beat_(m, 3, mw, mh)};
  const std::vector<TensorBeat> cr{
      beat_(cref, 3, w, h, TensorBeat::DType::F16)};
  const auto got = run_(sess, im, &rf, &mk, &cr, cfg_());
  ASSERT_TRUE(got.size() == 1);
  if (got.size() == 1) {
    const Pic want = snap_(out, ref, mfit.data(), w, h, sb::Params{},
                           cref.data());
    EXPECT_TRUE(pixels_(got[0]) == want);
    // Each port changes the answer, or the test proves nothing.
    EXPECT_TRUE(want != snap_(out, ref, nullptr, w, h, sb::Params{},
                              cref.data()));
    EXPECT_TRUE(want != snap_(out, ref, mfit.data(), w, h));
  }
}

// A PICTURE HOLDS ON THE HOST WHAT THE STAGE BOOKS: the heap's peak
// growth over snap() -- the fitting and the rule -- and the composite,
// against picture_bytes with nothing converted; and read_plane's copies
// at exactly the bytes picture_bytes adds for a converted input (the
// beat it reads is freed as the copy is made: its producer's booking).
// Cached freed blocks drained first (libmalloc serves a request from a
// freed block up to ~2x its size and counts the whole block; see
// kandinsky_image_sr). The booking is an upper bound: the ring's pixel
// list is booked at every pixel, where a ring is a part of the picture,
// so it is held to a floor only where the ring is most of the picture.
TEST(diff_snapback, a_picture_holds_what_the_stage_books)
{
  auto heap = [] {
    malloc_statistics_t st{};
    malloc_zone_statistics(nullptr, &st);
    return (std::size_t)st.size_in_use;
  };
  struct Case {
    int w, h;
    TensorBeat::DType dt;
    int rw, rh, mc, mw, mh;
    bool cref;
    sb::Params p;
    double floor;   // grew / booked at least
  };
  sb::Params hard;
  hard.feather = 0.0f;
  hard.shade_match = false;
  sb::Params wide;
  wide.feather = 300.0f;
  using DT = TensorBeat::DType;
  const Case cases[] = {
      {1024, 768, DT::U8, 1024, 768, 0, 0, 0, false, wide, 0.95},
      {1024, 768, DT::F16, 1500, 1100, 3, 300, 200, true, sb::Params{},
       0.0},
      {700, 500, DT::F32, 700, 500, 1, 700, 500, false, hard, 0.95},
      {1024, 768, DT::U8, 1024, 768, 0, 0, 0, false, sb::Params{}, 0.0},
  };
  using Dims = DiffSnapbackStage::Dims;
  using Plane = DiffSnapbackStage::Plane;
  // The LAB tables are built once a process, at the first shade match:
  // build them before measuring, or the first case counts them.
  {
    const Pic r = noise_(64, 64, 30.0, 23);
    const Pic o = edit_(r, 64, 64, 16, 16, 24);
    (void)snap_(o, r, nullptr, 64, 64);
  }
  for (const Case& c : cases) {
    const Pic ref = noise_(c.rw, c.rh, 30.0, 20);
    Pic rfit((std::size_t)3 * c.w * c.h);
    sb::fit_reference(ref.data(), c.rh, c.rw, c.h, c.w, rfit.data());
    // A patch a ninth of the picture, so a wide feather's ring is most
    // of the rest.
    const Pic out = edit_(rfit, c.w, c.h, c.w / 3, c.h / 3, 21);
    const Pic mpx = c.mc > 0 ? noise_(c.mw, c.mh, 60.0, 22) : Pic();
    auto in_beat = [&](const Pic& px, int ch, int w, int h) {
      return std::unique_ptr<BeatPayloadIntf>(
          make_payload<TensorBeatPayload>(beat_(px, ch, w, h, c.dt)));
    };
    const bool owned = c.dt != DT::U8;
    const Dims rd{3, c.rh, c.rw, false};
    const Dims md = c.mc > 0 ? Dims{c.mc >= 3 ? 3 : 1, c.mh, c.mw, false}
                             : Dims{};
    const Dims cd = c.cref ? Dims{3, c.h, c.w, false} : Dims{};
    const std::size_t booked =
        DiffSnapbackStage::picture_bytes(c.w, c.h, false, rd, md, cd, c.p);
    auto with = [](Dims d, bool o) { d.owned = o && d.c > 0; return d; };
    const std::size_t booked_read =
        DiffSnapbackStage::picture_bytes(c.w, c.h, owned, with(rd, owned),
                                         with(md, owned), with(cd, owned),
                                         c.p) -
        booked;
    Plane im, rf, mk, cr;
    DiffSnapbackStage::read_plane(in_beat(out, 3, c.w, c.h), false, &im);
    DiffSnapbackStage::read_plane(in_beat(ref, 3, c.rw, c.rh), false, &rf);
    if (c.mc > 0) {
      DiffSnapbackStage::read_plane(in_beat(mpx, c.mc, c.mw, c.mh), true,
                                    &mk);
    }
    if (c.cref) {
      DiffSnapbackStage::read_plane(in_beat(out, 3, c.w, c.h), false, &cr);
    }
    const std::size_t copies = im.owned.size() + rf.owned.size() +
                               mk.owned.size() + cr.owned.size();
    EXPECT_TRUE(copies == booked_read);
    EXPECT_TRUE(im.ok() && rf.ok() && (c.mc == 0 || mk.ok()) &&
                (!c.cref || cr.ok()));
    const std::size_t hw = (std::size_t)c.w * c.h;
    std::vector<void*> decoys;
    for (const std::size_t bytes :
         {hw * 3, hw * 4, hw * 5, hw, (std::size_t)3 * c.rw * c.rh,
          (std::size_t)3 * c.rh * c.w, (std::size_t)c.mw * c.mh,
          ((std::size_t)c.w + 4) * ((std::size_t)c.h + 4) * 4}) {
      for (int i = 0; i < 64; ++i) {
        const std::size_t a = heap();
        decoys.push_back(std::malloc(bytes));
        if (heap() - a <= bytes + 16384) { break; }
      }
    }
    const std::size_t base = heap();
    std::atomic<std::size_t> peak{base};
    std::atomic<bool> done{false};
    std::thread sampler([&] {
      while (!done.load()) {
        const std::size_t a = heap();
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    });
    sb::Summary s;
    {
      Pic res(3 * hw);
      s = DiffSnapbackStage::snap(im, rf, mk.ok() ? &mk : nullptr,
                                  cr.ok() ? &cr : nullptr, c.p, res.data());
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    done.store(true);
    sampler.join();
    for (void* d : decoys) { std::free(d); }
    const std::size_t grew = peak.load() - base;
    std::printf("  %dx%d %s, reference %dx%d, mask %d, change ref %d, "
                "feather %.0f: heap peak +%.2f MB against %.2f booked "
                "(%zu changed, ring %zu); copies %.2f MB as booked\n",
                c.w, c.h, c.dt == DT::U8 ? "u8" : c.dt == DT::F16 ? "f16"
                                                                 : "f32",
                c.rw, c.rh, c.mc, (int)c.cref, c.p.feather,
                grew / 1048576.0, booked / 1048576.0, s.core_pixels,
                s.ring_pixels, copies / 1048576.0);
    // The allocator rounds each buffer to its page: a few dozen at most.
    EXPECT_TRUE(grew <= booked + 32u * 16384u);
    EXPECT_TRUE((double)grew >= c.floor * (double)booked);
  }
}
