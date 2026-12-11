// edge-detect and its Canny on the GPU (stages/vision/canny-gpu.h):
//
//   canny_matches_a_cpu_restatement   no env: the GPU against canny.cpp
//                                     restated below, byte for byte, on
//                                     synthetic pictures (colour, luma,
//                                     both apertures, both magnitudes, a
//                                     spiral whose weak edge reaches its
//                                     one strong pixel along one chain)
//   canny_matches_opencv              VPIPE_CANNY_GOLDEN (the dumper's
//                                     --out dir, tools/dump_canny_golden.py):
//                                     every case cv2.Canny's to the byte
//   the_stage_runs_as_the_library     the stage in a pipeline: u8, f32,
//                                     RGBA and [H, W] pictures == the
//                                     library, its booking == run_bytes,
//                                     0 after the stream
//   the_stage_checks_its_config
#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/canny-gpu.h"
#include "stages/vision/edge-detect-stage.h"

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
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using metal_compute::MetalCompute;
namespace fs = std::filesystem;

namespace {

// ---- canny.cpp restated (the scalar path), planar u8 [c, h, w] --------

std::vector<std::uint8_t>
canny_cpu_(const std::uint8_t* src, int c, int w, int h,
           const edge::CannyParams& p)
{
  const std::size_t hw = (std::size_t)w * h;
  std::vector<std::uint8_t> g;
  int nc = c;
  if (p.gray && c >= 3) {
    g.resize(hw);
    for (std::size_t i = 0; i < hw; ++i) {
      g[i] = (std::uint8_t)((src[i] * 4899 + src[hw + i] * 9617 +
                             src[2 * hw + i] * 1868 + 8192) >> 14);
    }
    src = g.data();
    nc = 1;
  }
  int low, high;
  edge::canny_thresholds(p, &low, &high);
  const int d3[3] = {-1, 0, 1}, s3[3] = {1, 2, 1};
  const int d5[5] = {-1, -2, 0, 2, 1}, s5[5] = {1, 4, 6, 4, 1};
  const int ks = p.aperture, r = ks / 2;
  std::vector<int> DX(hw), DY(hw), M(hw, -1);
  for (int ch = 0; ch < nc; ++ch) {
    const std::uint8_t* s = src + (std::size_t)ch * hw;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        int gx = 0, gy = 0;
        for (int i = 0; i < ks; ++i) {
          for (int j = 0; j < ks; ++j) {
            const int yy = std::clamp(y + i - r, 0, h - 1);
            const int xx = std::clamp(x + j - r, 0, w - 1);
            const int v = s[(std::size_t)yy * w + xx];
            const int dj = ks == 3 ? d3[j] : d5[j];
            const int sj = ks == 3 ? s3[j] : s5[j];
            const int di = ks == 3 ? d3[i] : d5[i];
            const int si = ks == 3 ? s3[i] : s5[i];
            gx += dj * si * v;
            gy += sj * di * v;
          }
        }
        const int m = p.l2 ? gx * gx + gy * gy : std::abs(gx) + std::abs(gy);
        const std::size_t k = (std::size_t)y * w + x;
        if (m > M[k]) {
          M[k] = m;
          DX[k] = gx;
          DY[k] = gy;
        }
      }
    }
  }
  auto mag = [&](int y, int x) {
    return (x < 0 || y < 0 || x >= w || y >= h) ? 0
                                                : M[(std::size_t)y * w + x];
  };
  std::vector<std::uint8_t> st(hw, 0);
  std::vector<std::pair<int, int>> stack;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t k = (std::size_t)y * w + x;
      const int m = M[k];
      if (m <= low) { continue; }
      const int xs = DX[k], ys = DY[k];
      const int ax = std::abs(xs), ay = std::abs(ys) << 15;
      const int tg22x = ax * 13573;
      bool ok;
      if (ay < tg22x) {
        ok = m > mag(y, x - 1) && m >= mag(y, x + 1);
      } else if (ay > tg22x + (ax << 16)) {
        ok = m > mag(y - 1, x) && m >= mag(y + 1, x);
      } else {
        const int sg = (xs ^ ys) < 0 ? -1 : 1;
        ok = m > mag(y - 1, x - sg) && m > mag(y + 1, x + sg);
      }
      if (!ok) { continue; }
      st[k] = m > high ? 2 : 1;
      if (st[k] == 2) { stack.push_back({y, x}); }
    }
  }
  while (!stack.empty()) {
    const auto [y, x] = stack.back();
    stack.pop_back();
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const int yy = y + dy, xx = x + dx;
        if (yy < 0 || xx < 0 || yy >= h || xx >= w) { continue; }
        std::uint8_t& v = st[(std::size_t)yy * w + xx];
        if (v == 1) {
          v = 2;
          stack.push_back({yy, xx});
        }
      }
    }
  }
  std::vector<std::uint8_t> out(hw * (std::size_t)p.out_channels);
  for (std::size_t i = 0; i < hw; ++i) {
    std::uint8_t v = st[i] == 2 ? 255 : 0;
    if (p.invert) { v = (std::uint8_t)(255 - v); }
    for (int k = 0; k < p.out_channels; ++k) { out[k * hw + i] = v; }
  }
  return out;
}

// Shapes, a gradient, noise and a hue edge of one brightness.
std::vector<std::uint8_t>
synthetic_(int w, int h, unsigned seed)
{
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> nz(-12, 12);
  const std::size_t hw = (std::size_t)w * h;
  std::vector<std::uint8_t> px(3 * hw);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int rgb[3] = {40 + 60 * x / std::max(1, w - 1), 90, 160};
      const int dx = x - w / 3, dy = y - h / 2, rr = std::min(w, h) / 4;
      if (dx * dx + dy * dy <= rr * rr) {
        rgb[0] = 230;
        rgb[1] = 200;
        rgb[2] = 30;
      }
      if (x >= w / 2 && x < w - 8 && y >= h / 5 && y < h / 2) {
        rgb[0] = 10;
        rgb[1] = 240;
        rgb[2] = 90;
      }
      if (y >= 3 * h / 4 && x < w / 4) {
        rgb[0] = 200, rgb[1] = 30, rgb[2] = 30;
      } else if (y >= 3 * h / 4 && x < w / 2) {
        rgb[0] = 30, rgb[1] = 30, rgb[2] = 200;
      }
      for (int k = 0; k < 3; ++k) {
        px[k * hw + (std::size_t)y * w + x] =
            (std::uint8_t)std::clamp(rgb[k] + nz(rng), 0, 255);
      }
    }
  }
  return px;
}

// A one-pixel spiral of gray 60 on black (a weak edge at low 100 / high
// 600) with one bright pixel at its outer end: its edges are strong only
// because hysteresis carries the bright pixel's strength around every
// turn -- one long chain, across many tiles.
std::vector<std::uint8_t>
spiral_(int n)
{
  std::vector<std::uint8_t> px((std::size_t)n * n, 0);
  int x0 = 2, y0 = 2, x1 = n - 3, y1 = n - 3;
  while (x0 < x1 && y0 < y1) {
    for (int x = x0; x <= x1; ++x) { px[(std::size_t)y0 * n + x] = 60; }
    for (int y = y0; y <= y1; ++y) { px[(std::size_t)y * n + x1] = 60; }
    for (int x = x0; x <= x1; ++x) { px[(std::size_t)y1 * n + x] = 60; }
    for (int y = y0 + 4; y <= y1; ++y) { px[(std::size_t)y * n + x0] = 60; }
    px[(std::size_t)(y0 + 4) * n + x0 + 1] = 60;
    px[(std::size_t)(y0 + 4) * n + x0 + 2] = 60;
    px[(std::size_t)(y0 + 4) * n + x0 + 3] = 60;
    x0 += 4;
    y0 += 4;
    x1 -= 4;
    y1 -= 4;
  }
  px[(std::size_t)2 * n + 2] = 255;
  return px;
}

std::size_t
diff_(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b)
{
  if (a.size() != b.size()) { return (std::size_t)-1; }
  std::size_t n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { n += a[i] != b[i]; }
  return n;
}

// ---- .npy (u1, little-endian, C order) --------------------------------

bool
read_u8_npy_(const fs::path& p, std::vector<int>* shape,
             std::vector<std::uint8_t>* out)
{
  std::ifstream f(p, std::ios::binary);
  if (!f) { return false; }
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { return false; }
  std::uint32_t hl = 0;
  if (magic[6] == 1) {
    std::uint16_t h16 = 0;
    f.read(reinterpret_cast<char*>(&h16), 2);
    hl = h16;
  } else {
    f.read(reinterpret_cast<char*>(&hl), 4);
  }
  std::string hdr(hl, '\0');
  f.read(hdr.data(), hl);
  if (hdr.find("'|u1'") == std::string::npos ||
      hdr.find("'fortran_order': False") == std::string::npos) {
    return false;
  }
  const auto s0 = hdr.find('(', hdr.find("'shape'"));
  const auto s1 = hdr.find(')', s0);
  const std::string sh = hdr.substr(s0 + 1, s1 - s0 - 1);
  shape->clear();
  std::size_t n = 1, pos = 0;
  while (pos < sh.size()) {
    while (pos < sh.size() && (sh[pos] == ' ' || sh[pos] == ',')) { ++pos; }
    if (pos >= sh.size()) { break; }
    shape->push_back(std::atoi(sh.c_str() + pos));
    n *= (std::size_t)shape->back();
    while (pos < sh.size() && sh[pos] != ',') { ++pos; }
  }
  out->resize(n);
  f.read(reinterpret_cast<char*>(out->data()), (std::streamsize)n);
  return (std::size_t)f.gcount() == n;
}

FlexData
read_json_(const fs::path& p)
{
  std::ifstream f(p);
  if (!f) { return FlexData{}; }
  return FlexData::from_json(f);
}

}  // namespace

TEST(edge_detect, canny_matches_a_cpu_restatement)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto g = edge::CannyGpu::create(mc, &err);
  ASSERT_TRUE(g != nullptr);
  if (!g) {
    std::fprintf(stderr, "  %s\n", err.c_str());
    return;
  }
  struct Pic {
    const char* name;
    int c, w, h;
    std::vector<std::uint8_t> px;
  };
  std::vector<Pic> pics;
  pics.push_back({"synth", 3, 257, 131, synthetic_(257, 131, 1)});
  pics.push_back({"synth-odd", 3, 33, 17, synthetic_(33, 17, 2)});
  {
    std::mt19937 rng(3);
    std::vector<std::uint8_t> n(3 * 93 * 67);
    for (auto& v : n) { v = (std::uint8_t)(rng() & 255); }
    pics.push_back({"noise", 3, 93, 67, n});
  }
  pics.push_back({"tiny", 3, 2, 3, synthetic_(2, 3, 4)});
  pics.push_back({"row", 3, 40, 1, synthetic_(40, 1, 5)});
  pics.push_back({"spiral", 1, 301, 301, spiral_(301)});
  const struct {
    double lo, hi;
    int ks;
    bool l2;
  } params[] = {{100, 200, 3, false}, {50, 150, 3, true},
                {200, 100, 5, false}, {300, 600, 5, true},
                {0, 0, 3, false},     {20.7, 60.2, 3, false},
                {100, 600, 3, false}};
  int cases = 0;
  double spiral_ms = 0;
  std::size_t off = 0;
  for (const Pic& pic : pics) {
    for (const auto& pr : params) {
      for (int gray = 0; gray < 2; ++gray) {
        if (gray && pic.c < 3) { continue; }
        for (int oc : {1, 3}) {
          edge::CannyParams p;
          p.low = pr.lo;
          p.high = pr.hi;
          p.aperture = pr.ks;
          p.l2 = pr.l2;
          p.gray = gray != 0;
          p.out_channels = oc;
          p.invert = oc == 1 && pr.ks == 5;
          std::vector<std::uint8_t> out(
              (std::size_t)oc * pic.w * pic.h);
          const bool ok = g->run(pic.px.data(), pic.c, pic.w, pic.h, p,
                                 out.data(), &err);
          ASSERT_TRUE(ok);
          if (!ok) { return; }
          const auto want = canny_cpu_(pic.px.data(), pic.c, pic.w, pic.h,
                                       p);
          const std::size_t d = diff_(out, want);
          if (d != 0) {
            std::fprintf(stderr, "  %s %g/%g k%d %s %s oc%d: %zu off\n",
                         pic.name, pr.lo, pr.hi, pr.ks,
                         pr.l2 ? "l2" : "l1", gray ? "luma" : "color", oc,
                         d);
          }
          off += d;
          ++cases;
          if (std::string(pic.name) == "spiral") {
            const auto t0 = std::chrono::steady_clock::now();
            g->run(pic.px.data(), pic.c, pic.w, pic.h, p, out.data(), &err);
            spiral_ms = std::max(spiral_ms, 1e3 *
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0).count());
          }
        }
      }
    }
  }
  std::fprintf(stderr, "  %d cases, %zu bytes off; the spiral %.2f ms "
               "warm\n", cases, off, spiral_ms);
  EXPECT_TRUE(off == 0);
}

TEST(edge_detect, canny_matches_opencv)
{
  const char* gd = std::getenv("VPIPE_CANNY_GOLDEN");
  if (gd == nullptr || *gd == '\0') { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto g = edge::CannyGpu::create(mc, &err);
  ASSERT_TRUE(g != nullptr);
  if (!g) { return; }
  std::vector<fs::path> dirs;
  for (const auto& e : fs::directory_iterator(gd)) {
    if (e.is_directory() && fs::exists(e.path() / "meta.json")) {
      dirs.push_back(e.path());
    }
  }
  std::sort(dirs.begin(), dirs.end());
  ASSERT_TRUE(!dirs.empty());
  int cases = 0, bad = 0;
  double ms_max = 0;
  std::string ms_case;
  for (const fs::path& d : dirs) {
    std::vector<int> ish, esh;
    std::vector<std::uint8_t> img, edges;
    const bool rd = read_u8_npy_(d / "image.npy", &ish, &img) &&
                    read_u8_npy_(d / "edges.npy", &esh, &edges);
    ASSERT_TRUE(rd);
    if (!rd || ish.size() != 3 || ish[2] != 3) { continue; }
    const FlexData meta = read_json_(d / "meta.json");
    const auto m = meta.as_object();
    edge::CannyParams p;
    p.low = m.at("low").as_real();
    p.high = m.at("high").as_real();
    p.aperture = (int)m.at("aperture").as_int();
    p.l2 = m.at("l2").as_bool();
    p.gray = m.at("color").as_string() == "gray";
    p.out_channels = 1;
    const int h = ish[0], w = ish[1];
    const std::size_t hw = (std::size_t)w * h;
    std::vector<std::uint8_t> planar(3 * hw);
    for (std::size_t i = 0; i < hw; ++i) {
      for (int k = 0; k < 3; ++k) { planar[k * hw + i] = img[3 * i + k]; }
    }
    std::vector<std::uint8_t> out(hw);
    // Timed warm: the second run (the first makes the buffers).
    g->run(planar.data(), 3, w, h, p, out.data(), &err);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = g->run(planar.data(), 3, w, h, p, out.data(), &err);
    const double ms = 1e3 * std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    ASSERT_TRUE(ok);
    if (!ok) { return; }
    if (ms > ms_max) {
      ms_max = ms;
      ms_case = d.filename().string();
    }
    const std::size_t n = diff_(out, edges);
    if (n != 0) {
      ++bad;
      std::fprintf(stderr, "  %s: %zu of %zu off\n",
                   d.filename().c_str(), n, hw);
    }
    ++cases;
  }
  std::fprintf(stderr, "  %d cases against cv2.Canny, %d off; slowest "
               "%.2f ms warm (%s)\n", cases, bad, ms_max, ms_case.c_str());
  EXPECT_TRUE(cases > 0 && bad == 0);
}

namespace {

// A picture a beat, as `dtype`, [c, h, w] or [h, w] (c 0).
class EdgeSource : public TypedStage<EdgeSource> {
public:
  static constexpr const char* kTypeName = "ut-edge-src";
  using TypedStage::TypedStage;
  struct Pic {
    TensorBeat::DType dtype;
    int c, w, h;
    std::vector<std::uint8_t> px;   // the u8 values, [max(c,1), h, w]
    // Laid out strided: `pad` elements past each row, the picture
    // `offset` elements into its storage (a decoder's line alignment, a
    // slice). 0 / 0: contiguous.
    int pad = 0, offset = 0;
  };
  std::vector<Pic> pics;
  std::size_t next = 0;

  void reset_run_state() override { next = 0; }

  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= pics.size()) {
      ctx.signal_done();
      co_return;
    }
    const Pic& p = pics[next];
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = p.dtype;
    if (p.c == 0) {
      b->shape = {p.h, p.w};
    } else {
      b->shape = {p.c, p.h, p.w};
    }
    const int planes = std::max(p.c, 1);
    const std::int64_t rs = p.w + p.pad;
    b->resize_contiguous((std::size_t)(p.offset + planes * p.h * rs));
    if (p.pad != 0 || p.offset != 0) {
      if (p.c == 0) {
        b->strides = {rs, 1};
      } else {
        b->strides = {p.h * rs, rs, 1};
      }
      b->storage_offset = p.offset;
    }
    for (int c = 0; c < planes; ++c) {
      for (int y = 0; y < p.h; ++y) {
        for (int x = 0; x < p.w; ++x) {
          const std::uint8_t v =
              p.px[((std::size_t)c * p.h + y) * (std::size_t)p.w + x];
          const std::size_t at =
              (std::size_t)(p.offset + (c * p.h + y) * rs + x);
          if (p.dtype == TensorBeat::DType::U8) {
            b->data[at] = v;
          } else if (p.dtype == TensorBeat::DType::F32) {
            reinterpret_cast<float*>(b->data.data())[at] = (float)v / 255.0f;
          } else {
            reinterpret_cast<_Float16*>(b->data.data())[at] =
                (_Float16)((float)v / 255.0f);
          }
        }
      }
    }
    FlexData sb = FlexData::make_object();
    bag::set_integer(sb, "tag", (std::int64_t)(100 + next));
    b->sideband = std::move(sb);
    ++next;
    co_await ctx.write(0, std::move(b));
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class EdgeSink : public TypedStage<EdgeSink> {
public:
  static constexpr const char* kTypeName = "ut-edge-sink";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> out;
  std::vector<std::vector<std::int64_t>> shapes;
  std::vector<std::int64_t> tags;
  std::vector<std::size_t> booked;

  void reset_run_state() override
  {
    out.clear();
    shapes.clear();
    tags.clear();
    booked.clear();
  }

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) {
      ctx.signal_done();
      co_return;
    }
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    if (tb == nullptr) { co_return; }
    shapes.emplace_back(tb->shape.begin(), tb->shape.end());
    std::size_t n = 1;
    for (auto s : tb->shape) { n *= (std::size_t)s; }
    out.emplace_back(tb->as_u8(), tb->as_u8() + n);
    tags.push_back(bag::integer(tb->sideband, "tag", -1));
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked.push_back(mgr->declared_scratch("edge-detect:ed"));
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

}  // namespace

TEST(edge_detect, the_stage_runs_as_the_library)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  const int W = 160, H = 97;
  const std::size_t hw = (std::size_t)W * H;
  const auto rgb = synthetic_(W, H, 7);
  std::vector<std::uint8_t> rgba(4 * hw, 128);
  std::memcpy(rgba.data(), rgb.data(), 3 * hw);
  std::vector<std::uint8_t> gray(rgb.begin(), rgb.begin() + (long)hw);
  using DT = TensorBeat::DType;
  std::vector<EdgeSource::Pic> pics = {
      {DT::U8, 3, W, H, rgb},
      {DT::F32, 3, W, H, rgb},
      {DT::U8, 4, W, H, rgba},
      {DT::U8, 0, W, H, gray},
      {DT::U8, 1, W / 2, H / 2, synthetic_(W / 2, H / 2, 8)},
      {DT::F16, 3, W, H, rgb},
      // Strided: padded rows; sliced (offset) float and half pictures.
      {DT::U8, 3, W, H, rgb, 24, 0},
      {DT::U8, 0, W, H, gray, 8, 0},
      {DT::F32, 3, W, H, rgb, 0, 37},
      {DT::F16, 4, W, H, rgba, 16, 5}};
  pics[4].px.resize(hw / 4);
  for (const char* chans : {"color", "luma"}) {
    FlexData cfg = FlexData::make_object();
    auto o = cfg.as_object();
    o.insert_or_assign("low_threshold", FlexData::make_real(60.0));
    o.insert_or_assign("high_threshold", FlexData::make_real(150.0));
    o.insert_or_assign("channels", FlexData::make_string(chans));
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<EdgeSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->pics = pics;
    src_u->allocate_oports(1);
    auto* src = pl->insert_stage(std::move(src_u));
    auto* st = static_cast<EdgeDetectStage*>(pl->insert_stage(
        std::make_unique<EdgeDetectStage>(&sess, "ed",
                                          std::vector<InEdge>{{src, 0}},
                                          std::move(cfg))));
    auto* sink = static_cast<EdgeSink*>(pl->insert_stage(
        std::make_unique<EdgeSink>(&sess, "sink",
                                   std::vector<InEdge>{{st, 0}},
                                   FlexData::make_object())));
    bool ok = false;
    {
      PipelineRuntime rt(pl.get(), &sess);
      ok = rt.launch();
      if (ok) {
        rt.wait_idle();
        rt.stop();
      }
    }
    ASSERT_TRUE(ok);
    ASSERT_TRUE(sink->out.size() == pics.size());
    if (sink->out.size() != pics.size()) { return; }
    std::size_t off = 0, booking_off = 0, released = 0;
    for (std::size_t i = 0; i < pics.size(); ++i) {
      const auto& p = pics[i];
      const int c = std::max(p.c, 1);
      edge::CannyParams cp = st->canny_params();
      cp.gray = cp.gray && c >= 3;
      const auto want = canny_cpu_(p.px.data(), c >= 3 ? 3 : 1, p.w, p.h,
                                   cp);
      off += diff_(sink->out[i], want);
      // output_channels 3 (the default): three planes whatever came in.
      const std::vector<std::int64_t> shape = {3, p.h, p.w};
      off += sink->shapes[i] != shape;
      off += sink->tags[i] != (std::int64_t)(100 + i);
      // The booking the sink saw with this picture: its own figure or a
      // later picture's (the stage reads on while the sink takes this
      // one), or 0 once the stage has ended and given it back -- which
      // happens once, so a 0 is followed by nothing but 0s. Never
      // anything else (the launch's 1080p figure included).
      bool seen = false;
      for (std::size_t j = i; j < pics.size(); ++j) {
        const auto& q = pics[j];
        seen = seen || sink->booked[i] ==
                           st->run_bytes(std::max(q.c, 1) >= 3 ? 3 : 1,
                                         q.w, q.h);
      }
      if (!seen && sink->booked[i] == 0) {
        seen = true;
        for (std::size_t j = i; j < pics.size(); ++j) {
          seen = seen && sink->booked[j] == 0;
        }
      }
      booking_off += !seen;
      released += sink->booked[i] == 0;
    }
    const std::size_t after = mgr->declared_scratch("edge-detect:ed");
    std::fprintf(stderr, "  %s: %zu pictures, %zu bytes / shapes / tags "
                 "off, %zu bookings off (%zu seen after the release), "
                 "%zu booked after\n", chans, pics.size(), off,
                 booking_off, released, after);
    EXPECT_TRUE(off == 0);
    EXPECT_TRUE(booking_off == 0);
    EXPECT_TRUE(after == 0);
  }
}

// What the GPU allocates for a picture is what CannyGpu::scratch_bytes()
// books, to the byte (its buffers page-rounded): the device's allocation
// sampled through each run, from a baseline with the pipelines built and
// the last size's buffers given back.
TEST(edge_detect, canny_allocates_what_it_books)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto g = edge::CannyGpu::create(mc, &err);
  ASSERT_TRUE(g != nullptr);
  if (!g) { return; }
  struct Case {
    int c, w, h, out_c;
    bool gray;
  };
  // Every buffer past MetalCompute's 64 KB small-buffer heap.
  const Case cases[] = {{3, 3840, 2160, 3, false}, {3, 1000, 700, 1, true},
                        {1, 401, 333, 3, false}, {3, 2001, 1501, 1, false}};
  std::vector<std::uint8_t> out;
  int off = 0;
  for (const Case& k : cases) {
    const auto px = synthetic_(k.w, k.h, 11);
    std::vector<std::uint8_t> in(px.begin(),
                                 px.begin() + (long)((std::size_t)k.w *
                                                     k.h * k.c));
    edge::CannyParams cp;
    cp.gray = k.gray;
    cp.out_channels = k.out_c;
    out.resize((std::size_t)k.w * k.h * k.out_c);
    // Pipelines built (a first run), its buffers given back: the baseline.
    g->run(in.data(), k.c, k.w, k.h, cp, out.data(), &err);
    g->release_scratch();
    const std::size_t base = mc->memory_budget_settled().allocated;
    std::atomic<bool> stop{false};
    std::atomic<std::size_t> peak{base};
    std::thread sampler([&] {
      while (!stop.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    const bool ok = g->run(in.data(), k.c, k.w, k.h, cp, out.data(), &err);
    const std::size_t held = mc->memory_budget().allocated;
    stop.store(true);
    sampler.join();
    const std::uint64_t booked =
        edge::CannyGpu::scratch_bytes(k.c, k.w, k.h, k.out_c);
    const std::size_t grew = std::max(held, peak.load()) - base;
    std::fprintf(stderr, "  %dx%dx%d -> %d: grew %.3f MB, booked %.3f MB, "
                 "held %.3f MB\n", k.w, k.h, k.c, k.out_c, grew / 1048576.0,
                 booked / 1048576.0, g->held_bytes() / 1048576.0);
    off += !ok;
    off += grew > booked;
    off += g->held_bytes() != booked;
    g->release_scratch();
  }
  EXPECT_TRUE(off == 0);
}

// A picture whose run does not fit what the box has left is dropped with
// a warning, the stream goes on, and nothing stays booked.
// VPIPE_RAM_LIMIT_MB 512 scales the GPU's working set to a 512 MB box.
TEST(edge_detect, a_picture_that_does_not_fit_is_dropped)
{
  const char* prev = std::getenv("VPIPE_RAM_LIMIT_MB");
  const std::string kept = prev != nullptr ? prev : "";
  setenv("VPIPE_RAM_LIMIT_MB", "512", 1);
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc != nullptr) {
    auto* mgr = sess.services()->generative_model_manager();
    using DT = TensorBeat::DType;
    const int big = 8000;
    std::vector<EdgeSource::Pic> pics = {
        {DT::U8, 0, big, big,
         std::vector<std::uint8_t>((std::size_t)big * big, 0)},
        {DT::U8, 3, 64, 48, synthetic_(64, 48, 3)}};
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<EdgeSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->pics = std::move(pics);
    src_u->allocate_oports(1);
    auto* src = pl->insert_stage(std::move(src_u));
    auto* st = static_cast<EdgeDetectStage*>(pl->insert_stage(
        std::make_unique<EdgeDetectStage>(&sess, "ed",
                                          std::vector<InEdge>{{src, 0}},
                                          FlexData::make_object())));
    auto* sink = static_cast<EdgeSink*>(pl->insert_stage(
        std::make_unique<EdgeSink>(&sess, "sink",
                                   std::vector<InEdge>{{st, 0}},
                                   FlexData::make_object())));
    bool ok = false;
    {
      PipelineRuntime rt(pl.get(), &sess);
      ok = rt.launch();
      if (ok) {
        rt.wait_idle();
        rt.stop();
      }
    }
    ASSERT_TRUE(ok);
    const std::size_t after = mgr->declared_scratch("edge-detect:ed");
    std::fprintf(stderr, "  %zu of 2 pictures out (the %dx%d one needs "
                 "%.0f MB), %zu booked after\n", sink->out.size(), big,
                 big, st->run_bytes(1, big, big) / 1048576.0, after);
    ASSERT_TRUE(sink->out.size() == 1);
    if (sink->out.size() == 1) {
      const std::vector<std::int64_t> shape = {3, 48, 64};
      EXPECT_TRUE(sink->shapes[0] == shape);
    }
    EXPECT_TRUE(after == 0);
  }
  if (prev != nullptr) {
    setenv("VPIPE_RAM_LIMIT_MB", kept.c_str(), 1);
  } else {
    unsetenv("VPIPE_RAM_LIMIT_MB");
  }
}

TEST(edge_detect, the_stage_checks_its_config)
{
  Session sess;
  auto err_of = [&](std::initializer_list<std::pair<const char*, FlexData>>
                        kv) {
    FlexData c = FlexData::make_object();
    for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
    EdgeDetectStage st(&sess, "ed", {}, std::move(c));
    return st.config_error();
  };
  EXPECT_TRUE(err_of({}).empty());
  EXPECT_TRUE(err_of({{"aperture", FlexData::make_int(5)},
                      {"l2_gradient", FlexData::make_bool(true)},
                      {"channels", FlexData::make_string("luma")},
                      {"output_channels", FlexData::make_int(1)}})
                  .empty());
  EXPECT_TRUE(!err_of({{"method", FlexData::make_string("sobel")}}).empty());
  EXPECT_TRUE(!err_of({{"aperture", FlexData::make_int(7)}}).empty());
  EXPECT_TRUE(!err_of({{"output_channels", FlexData::make_int(2)}}).empty());
  EXPECT_TRUE(!err_of({{"channels", FlexData::make_string("rgb")}}).empty());
  EXPECT_TRUE(!err_of({{"low_threshold", FlexData::make_real(-1.0)}}).empty());
}
