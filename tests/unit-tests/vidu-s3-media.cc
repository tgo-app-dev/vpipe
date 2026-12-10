// Vidu-S3's host-side media rules (generative-models/vidu-s3/vidu-s3-
// media.h) against the libraries the release runs them through: Pillow's
// 8-bit resizes, paste and transposes, torch's antialiased bilinear and
// linear resample, ffmpeg's fps=24:round=up, Python's json.dumps -- the
// references written by tools/dump_vidu_s3_golden.py `media`. The sizes and
// the timelines are held to the release's rules restated by hand here; the
// watermark to where ffmpeg's drawtext puts it.
//
// Env: VPIPE_VIDU_S3_GOLDEN (the dumper's output root; `media --out
// <root>/media`). Unset: only the tests that need no reference run.

#include "minitest.h"

#include "common/flex-data.h"
#include "generative-models/vidu-s3/vidu-s3-media.h"
#include "stages/model-detect.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace vpipe;
namespace vs = vpipe::genai::vidu_s3;
namespace fs = std::filesystem;

namespace {

bool
media_dir_(fs::path* out)
{
  const char* g = std::getenv("VPIPE_VIDU_S3_GOLDEN");
  if (g == nullptr || *g == '\0') {
    std::printf("[vidu_s3_media] VPIPE_VIDU_S3_GOLDEN unset: skipped\n");
    return false;
  }
  *out = fs::path(g) / "media";
  if (!fs::exists(*out / "meta.json")) {
    std::printf("[vidu_s3_media] %s has no meta.json: skipped\n",
                out->c_str());
    return false;
  }
  return true;
}

template <typename T>
std::vector<T>
read_(const fs::path& p)
{
  std::ifstream f(p, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
  return v;
}

FlexData
meta_(const fs::path& dir)
{
  std::ifstream f(dir / "meta.json");
  return FlexData::from_json(f);
}

}  // namespace

TEST(vidu_s3_media, sizes_follow_the_release)
{
  EXPECT_TRUE(vs::resolution_side("512") == 512);
  EXPECT_TRUE(vs::resolution_side("720p") == 960);
  EXPECT_TRUE(vs::resolution_side("1080p") == 1440);
  EXPECT_TRUE(vs::resolution_side("640") == 0);
  EXPECT_TRUE(vs::py_round(2.5) == 2 && vs::py_round(3.5) == 4 &&
              vs::py_round(-0.5) == 0 && vs::py_round(2.6) == 3);
  int h = 0, w = 0;
  // resolve_resolution: sqrt(512^2 / (1920 / 1080)) = 384.0 -> 384; 682.67
  // -> round(42.67) = 43 -> 688.
  vs::avatar_resolution(512, 1920, 1080, &h, &w);
  EXPECT_TRUE(h == 384 && w == 688);
  vs::avatar_resolution(512, 1080, 1920, &h, &w);
  EXPECT_TRUE(h == 688 && w == 384);
  // editing_resolution cuts down: 1280 x 720 at 512: s = 0.5333..,
  // 384.0 -> 24 * 16, 682.67 -> 42 * 16 = 672.
  vs::editing_resolution(512, 1280, 720, &h, &w);
  EXPECT_TRUE(h == 384 && w == 672);
  // model_resolution rounds both: 640 x 480 at 512 -> r = 0.9238; 443.4
  // -> 448; 591.2 -> 592.
  vs::model_resolution(640, 480, 512, &h, &w);
  EXPECT_TRUE(h == 448 && w == 592);
  EXPECT_TRUE(vs::frames_for_duration(1.0) == 25);
  EXPECT_TRUE(vs::frames_for_duration(2.5) == 61);
  EXPECT_TRUE(vs::frames_for_duration(0.25) == 0);
  EXPECT_TRUE(vs::frames_for_duration(0.0) == 0);
  EXPECT_TRUE(vs::avatar_chunks(1.0) == 3 && vs::avatar_chunks(5.0) == 11);
  EXPECT_TRUE(vs::editing_inference_frames(1) == 9);
  EXPECT_TRUE(vs::editing_inference_frames(10) == 13);
  EXPECT_TRUE(vs::editing_inference_frames(13) == 13);
  EXPECT_TRUE(vs::editing_inference_frames(14) == 17);
}

TEST(vidu_s3_media, pictures_resize_as_pillow)
{
  fs::path dir;
  if (!media_dir_(&dir)) { return; }
  const FlexData meta = meta_(dir);
  int i = 0;
  const FlexData list_pil = meta.as_object().at("pil");
  for (const FlexData c : list_pil.as_array()) {
    const auto o = c.as_object();
    const int h = (int)o.at("h").as_int(), w = (int)o.at("w").as_int();
    const int dh = (int)o.at("dh").as_int(), dw = (int)o.at("dw").as_int();
    const auto f = o.at("filter").as_string() == "bilinear"
                       ? vs::PilFilter::kBilinear
                       : vs::PilFilter::kBicubic;
    const auto src = read_<std::uint8_t>(dir / ("pil" + std::to_string(i) +
                                                "_src.u8"));
    const auto ref = read_<std::uint8_t>(dir / ("pil" + std::to_string(i) +
                                                "_out.u8"));
    const auto unit = read_<float>(dir / ("pil" + std::to_string(i) +
                                          "_unit.f32"));
    std::vector<std::uint8_t> out((std::size_t)3 * dh * dw);
    vs::pil_resize_u8(src.data(), 3, h, w, out.data(), dh, dw, f);
    std::size_t bad = 0;
    for (std::size_t k = 0; k < out.size(); ++k) {
      bad += out[k] != ref[k];
    }
    std::vector<float> u(out.size());
    vs::u8_to_unit(out.data(), out.size(), u.data());
    std::size_t ubad = 0;
    for (std::size_t k = 0; k < u.size(); ++k) { ubad += u[k] != unit[k]; }
    std::printf("[vidu_s3_media] pil %d %dx%d -> %dx%d: %zu of %zu "
                "differ, unit %zu\n", i, w, h, dw, dh, bad, out.size(),
                ubad);
    EXPECT_TRUE(bad == 0 && ubad == 0);
    ++i;
  }
  EXPECT_TRUE(i == 6);
  // RGBA on white.
  const auto rgba = read_<std::uint8_t>(dir / "rgba_src.u8");
  const auto rgb = read_<std::uint8_t>(dir / "rgba_out.u8");
  std::vector<std::uint8_t> out((std::size_t)3 * 20 * 30);
  vs::composite_on_white(rgba.data(), 20, 30, out.data());
  EXPECT_TRUE(out == rgb);
  // The EXIF transposes.
  const auto tsrc = read_<std::uint8_t>(dir / "tr_src.u8");
  int n = 0;
  const FlexData list_transpose = meta.as_object().at("transpose");
  for (const FlexData c : list_transpose.as_array()) {
    const int o = (int)c.as_object().at("o").as_int();
    std::vector<std::uint8_t> px = tsrc;
    int th = 5, tw = 7;
    vs::exif_transpose(&px, 3, &th, &tw, o);
    const auto ref = read_<std::uint8_t>(dir / ("tr" + std::to_string(o) +
                                                ".u8"));
    const bool ok = px == ref &&
                    th == (int)c.as_object().at("h").as_int() &&
                    tw == (int)c.as_object().at("w").as_int();
    if (!ok) { std::printf("[vidu_s3_media] orientation %d differs\n", o); }
    EXPECT_TRUE(ok);
    ++n;
  }
  EXPECT_TRUE(n == 7);
}

TEST(vidu_s3_media, source_frames_resize_as_torch)
{
  fs::path dir;
  if (!media_dir_(&dir)) { return; }
  const FlexData meta = meta_(dir);
  int i = 0;
  const FlexData list_aa = meta.as_object().at("aa");
  for (const FlexData c : list_aa.as_array()) {
    const auto o = c.as_object();
    const int h = (int)o.at("h").as_int(), w = (int)o.at("w").as_int();
    const int dh = (int)o.at("dh").as_int(), dw = (int)o.at("dw").as_int();
    const auto src = read_<std::uint8_t>(dir / ("aa" + std::to_string(i) +
                                                "_src.u8"));
    const auto ref = read_<float>(dir / ("aa" + std::to_string(i) +
                                         "_out.f32"));
    std::vector<float> out((std::size_t)3 * dh * dw);
    vs::torch_bilinear_aa(src.data(), 3, h, w, out.data(), dh, dw);
    double worst = 0.0;
    std::size_t exact = 0;
    for (std::size_t k = 0; k < out.size(); ++k) {
      worst = std::max(worst, (double)std::fabs(out[k] - ref[k]));
      exact += out[k] == ref[k];
    }
    std::printf("[vidu_s3_media] aa %d %dx%d -> %dx%d: worst %.3g, %zu of "
                "%zu exact\n", i, w, h, dw, dh, worst, exact, out.size());
    // Bit for bit: the taps' mixed precisions and the fused sums are
    // aten's.
    EXPECT_TRUE(worst == 0.0);
    ++i;
  }
  EXPECT_TRUE(i == 5);
}

TEST(vidu_s3_media, sound_resamples_as_torch)
{
  fs::path dir;
  if (!media_dir_(&dir)) { return; }
  const FlexData meta = meta_(dir);
  int i = 0;
  const FlexData list_audio = meta.as_object().at("audio");
  for (const FlexData c : list_audio.as_array()) {
    const auto o = c.as_object();
    const int C = (int)o.at("c").as_int();
    const std::int64_t n = o.at("n").as_int(), m = o.at("m").as_int();
    const int sr = (int)o.at("sr").as_int();
    const auto src = read_<float>(dir / ("au" + std::to_string(i) +
                                         "_src.f32"));
    const auto ref = read_<float>(dir / ("au" + std::to_string(i) +
                                         "_out.f32"));
    std::int64_t got = 0;
    const auto out = vs::resample_to_48k(src.data(), C, n, sr, &got);
    double worst = 0.0;
    for (std::size_t k = 0; k < ref.size() && k < out.size(); ++k) {
      worst = std::max(worst, (double)std::fabs(out[k] - ref[k]));
    }
    std::printf("[vidu_s3_media] audio %d: %d ch %lld at %d -> %lld (ref "
                "%lld), worst %.3g\n", i, C, (long long)n, sr,
                (long long)got, (long long)m, worst);
    EXPECT_TRUE(got == m && out.size() == ref.size() && worst == 0.0);
    ++i;
  }
  EXPECT_TRUE(i == 5);
  // The output soundtrack: a frame of silence, then the input, cut to the
  // frames.
  std::vector<float> pcm((std::size_t)2 * 5000);
  for (std::size_t k = 0; k < pcm.size(); ++k) { pcm[k] = (float)k; }
  const auto o = vs::avatar_output_audio(pcm.data(), 5000, 3);
  EXPECT_TRUE(o.size() == (std::size_t)2 * 6000);
  EXPECT_TRUE(o[0] == 0.0f && o[1999] == 0.0f && o[2000] == 0.0f &&
              o[2001] == 1.0f && o[5999] == 3999.0f);
  EXPECT_TRUE(o[6000 + 2000] == 5000.0f && o[11999] == 8999.0f);
}

TEST(vidu_s3_media, source_frames_map_as_ffmpeg)
{
  fs::path dir;
  if (!media_dir_(&dir)) { return; }
  const FlexData meta = meta_(dir);
  int n = 0;
  const FlexData list_fps = meta.as_object().at("fps");
  for (const FlexData c : list_fps.as_array()) {
    const auto o = c.as_object();
    const double fps =
        (double)o.at("num").as_int() / (double)o.at("den").as_int();
    const auto got = vs::fps24_frames((int)o.at("n").as_int(), fps,
                                      (int)o.at("limit").as_int());
    std::vector<int> ref;
    const FlexData frames = o.at("frames");
    for (const FlexData v : frames.as_array()) {
      ref.push_back((int)v.as_int());
    }
    std::printf("[vidu_s3_media] fps %lld/%lld x %lld: %zu frames, %s\n",
                (long long)o.at("num").as_int(),
                (long long)o.at("den").as_int(),
                (long long)o.at("n").as_int(), got.size(),
                got == ref ? "as ffmpeg" : "DIFFERENT");
    EXPECT_TRUE(got == ref);
    ++n;
  }
  EXPECT_TRUE(n == 8);
}

TEST(vidu_s3_media, captions_encode_as_python)
{
  fs::path dir;
  if (!media_dir_(&dir)) { return; }
  const FlexData meta = meta_(dir);
  int n = 0;
  const FlexData list_json = meta.as_object().at("json");
  for (const FlexData c : list_json.as_array()) {
    const auto o = c.as_object();
    const std::string got =
        vs::python_json(FlexData::from_json(o.at("in").as_string()));
    const std::string ref(o.at("out").as_string());
    if (got != ref) {
      std::printf("[vidu_s3_media] json: %s\n  want %s\n", got.c_str(),
                  ref.c_str());
    }
    EXPECT_TRUE(got == ref);
    ++n;
  }
  EXPECT_TRUE(n == 7);
}

TEST(vidu_s3_media, timelines_parse_as_the_release)
{
  std::vector<vs::PromptSegment> s;
  std::string err;
  // A plain prompt: one segment over the duration, stripped.
  EXPECT_TRUE(vs::parse_prompt_timeline("  a man talks \n", 3.0, &s, &err));
  EXPECT_TRUE(s.size() == 1 && s[0].start == 0.0 && s[0].end == 3.0 &&
              s[0].prompt == "a man talks");
  // No duration: 1 s.
  EXPECT_TRUE(vs::parse_prompt_timeline("hi", 0.0, &s, &err) &&
              s[0].end == 1.0);
  // start / end / prompt; the last reaches the duration, one past it
  // dropped, one ending past it cut.
  EXPECT_TRUE(vs::parse_prompt_timeline(
      R"([{"start": 0, "end": 1.5, "prompt": "a"},
          {"start": 1.5, "end": 2, "prompt": "b"},
          {"start": 4, "end": 5, "prompt": "c"}])",
      3.0, &s, &err));
  EXPECT_TRUE(s.size() == 2 && s[1].prompt == "b" && s[1].end == 2.0);
  EXPECT_TRUE(vs::parse_prompt_timeline(
      R"([[0, 1, "a"], [1, 2.5, "b"]])", 2.0, &s, &err));
  EXPECT_TRUE(s.size() == 2 && s[1].end == 2.0);
  EXPECT_TRUE(vs::parse_prompt_timeline(
      R"([[0, 1, "a"], [1, 1.5, "b"]])", 2.0, &s, &err));
  EXPECT_TRUE(s.size() == 2 && s[1].end == 2.0);
  // time_range: its prompt alone, or the other fields as JSON.
  EXPECT_TRUE(vs::parse_prompt_timeline(
      R"([{"time_range": [0, 2], "prompt": "x"},
          {"time_range": [2, 3], "Style": "warm", "Shot": "wide"}])",
      0.0, &s, &err));
  EXPECT_TRUE(s.size() == 2 && s[0].prompt == "x" &&
              s[1].prompt == R"({"Style": "warm", "Shot": "wide"})");
  // An object of neither shape is the prompt itself.
  EXPECT_TRUE(vs::parse_prompt_timeline(R"({"Style": "warm"})", 2.0, &s,
                                        &err));
  EXPECT_TRUE(s.size() == 1 && s[0].prompt == R"({"Style": "warm"})");
  // One start/end/prompt object.
  EXPECT_TRUE(vs::parse_prompt_timeline(
      R"({"start": 0, "end": 1, "prompt": "solo"})", 2.0, &s, &err));
  EXPECT_TRUE(s.size() == 1 && s[0].end == 2.0 && s[0].prompt == "solo");
  // Refusals.
  EXPECT_TRUE(!vs::parse_prompt_timeline("[1, 2", 1.0, &s, &err) &&
              err == "prompt is not valid timeline JSON");
  EXPECT_TRUE(!vs::parse_prompt_timeline("[]", 1.0, &s, &err));
  EXPECT_TRUE(!vs::parse_prompt_timeline(
      R"([[0, 2, "a"], [1, 3, "b"]])", 0.0, &s, &err));     // overlap
  EXPECT_TRUE(!vs::parse_prompt_timeline(
      R"([[1, 1, "a"]])", 0.0, &s, &err));                  // empty
  EXPECT_TRUE(!vs::parse_prompt_timeline(
      R"([[2, 3, "a"]])", 1.0, &s, &err));                  // past it
  EXPECT_TRUE(!vs::parse_prompt_timeline(
      R"([[0, 1]])", 1.0, &s, &err));                       // shape

  // The reference timeline: paths against the file's folder.
  const fs::path tmp = fs::temp_directory_path() / "vidu_s3_media_refs";
  fs::create_directories(tmp);
  { std::ofstream(tmp / "a.png") << "x"; }
  { std::ofstream(tmp / "b.png") << "x"; }
  std::vector<vs::ReferenceChange> r;
  EXPECT_TRUE(vs::parse_reference_timeline(
      FlexData::from_json(R"([{"start": 0, "images": ["a.png"]},
                              {"start": 1.5, "images": ["a.png", "b.png"]},
                              {"start": 9, "images": []}])"),
      tmp.string(), 3.0, &r, &err));
  EXPECT_TRUE(r.size() == 2 && r[1].images.size() == 2 &&
              r[1].start == 1.5);
  EXPECT_TRUE(!vs::parse_reference_timeline(
      FlexData::from_json(R"([{"start": 1, "images": []},
                              {"start": 1, "images": []}])"),
      tmp.string(), 3.0, &r, &err));                       // not increasing
  EXPECT_TRUE(!vs::parse_reference_timeline(
      FlexData::from_json(R"([{"start": 0, "images": ["c.png"]}])"),
      tmp.string(), 3.0, &r, &err));                       // missing
  EXPECT_TRUE(!vs::parse_reference_timeline(
      FlexData::from_json(R"([{"start": 0, "images": [], "x": 1}])"),
      tmp.string(), 3.0, &r, &err));                       // a key more
  EXPECT_TRUE(!vs::parse_reference_timeline(
      FlexData::from_json(R"([{"start": true, "images": []}])"),
      tmp.string(), 3.0, &r, &err));                       // a bool
  fs::remove_all(tmp);
}

TEST(vidu_s3_media, the_watermark_sits_where_drawtext_puts_it)
{
  const int h = 384, w = 688;
  std::vector<std::uint8_t> px((std::size_t)3 * h * w, 100);
  vs::Watermark wm;
  EXPECT_TRUE(wm.apply(px.data(), h, w));
  // Touched only in the bottom right: the text box ends 10 px in (11 with
  // its shadow), and is font size max(18, 688 / 32) = 21 px tall at most.
  int x0 = w, y0 = h, x1 = -1, y1 = -1;
  bool brighter = false;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::uint8_t v = px[(std::size_t)y * w + x];
      if (v == 100) { continue; }
      x0 = std::min(x0, x);
      y0 = std::min(y0, y);
      x1 = std::max(x1, x);
      y1 = std::max(y1, y);
      brighter = brighter || v > 100;
    }
  }
  std::printf("[vidu_s3_media] watermark box x %d..%d y %d..%d\n", x0, x1,
              y0, y1);
  EXPECT_TRUE(brighter);
  EXPECT_TRUE(x1 <= w - 10 && x1 >= w - 14 && y1 <= h - 9 &&
              y1 >= h - 14);
  EXPECT_TRUE(y1 - y0 <= 22 && x1 - x0 > 60 && x1 - x0 < w / 2);
  // White at 15%: never more than 100 + 0.15 (255 - 100), plus rounding.
  for (const std::uint8_t v : px) { EXPECT_TRUE(v <= 124); }
  // A second frame of the same size is marked the same.
  std::vector<std::uint8_t> q((std::size_t)3 * h * w, 100);
  EXPECT_TRUE(wm.apply(q.data(), h, w) && q == px);
}

namespace {

// What a mark touched on a flat frame of 100s: its box (x0, y0, x1, y1;
// x1 < 0 when nothing) and the brightest value.
struct MarkBox {
  int x0, y0, x1, y1, hi;
};

MarkBox
mark_box_(const std::vector<std::uint8_t>& px, int h, int w)
{
  MarkBox b{w, h, -1, -1, 0};
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::uint8_t v = px[(std::size_t)y * w + x];
      if (v == 100) { continue; }
      b.x0 = std::min(b.x0, x);
      b.y0 = std::min(b.y0, y);
      b.x1 = std::max(b.x1, x);
      b.y1 = std::max(b.y1, y);
      b.hi = std::max(b.hi, (int)v);
    }
  }
  return b;
}

MarkBox
marked_(const vs::WatermarkOptions& o, int h, int w, bool* ok,
        std::vector<std::uint8_t>* out = nullptr)
{
  std::vector<std::uint8_t> px((std::size_t)3 * h * w, 100);
  vs::Watermark wm(o);
  *ok = wm.apply(px.data(), h, w);
  const MarkBox b = mark_box_(px, h, w);
  if (out != nullptr) { *out = std::move(px); }
  return b;
}

}  // namespace

// The stage's watermark_* keys: the defaults ARE the release's mark (the
// options spelled out draw the same pixels), each corner at its margin,
// a larger size taller, a stronger opacity brighter, another text
// narrower, a margin of 0 drawn with its shadow cut at the edge; a mark
// too big for the frame, and options out of range, refused.
TEST(vidu_s3_media, the_watermark_takes_its_options)
{
  const int h = 384, w = 688;
  bool ok = false;
  std::vector<std::uint8_t> def, spelled;
  const MarkBox d = marked_(vs::WatermarkOptions{}, h, w, &ok, &def);
  EXPECT_TRUE(ok);
  {
    vs::WatermarkOptions o;
    o.text = "AI-generated";
    o.size = std::max(18, w / 32);
    o.opacity = 0.15;
    o.corner = vs::WatermarkOptions::Corner::kBottomRight;
    o.margin = 10;
    marked_(o, h, w, &ok, &spelled);
    EXPECT_TRUE(ok && spelled == def);
  }
  using C = vs::WatermarkOptions::Corner;
  auto at = [&](C c, int m) {
    vs::WatermarkOptions o;
    o.corner = c;
    o.margin = m;
    bool k = false;
    const MarkBox b = marked_(o, h, w, &k);
    std::printf("[vidu_s3_media] corner %d margin %d: x %d..%d y %d..%d\n",
                (int)c, m, b.x0, b.x1, b.y0, b.y1);
    EXPECT_TRUE(k);
    return b;
  };
  const MarkBox tl = at(C::kTopLeft, 20);
  EXPECT_TRUE(tl.x0 >= 20 && tl.x0 <= 23 && tl.y0 >= 20 && tl.y0 <= 23 &&
              tl.x1 < w / 2 && tl.y1 < h / 2);
  const MarkBox tr = at(C::kTopRight, 20);
  EXPECT_TRUE(tr.x1 <= w - 20 && tr.x1 >= w - 24 && tr.y0 >= 20 &&
              tr.y0 <= 23 && tr.x0 > w / 2);
  const MarkBox bl = at(C::kBottomLeft, 20);
  EXPECT_TRUE(bl.x0 >= 20 && bl.x0 <= 23 && bl.y1 <= h - 19 &&
              bl.y1 >= h - 24 && bl.y0 > h / 2);
  // Width and height of the box do not depend on the corner.
  EXPECT_TRUE(tl.x1 - tl.x0 == d.x1 - d.x0 && bl.y1 - bl.y0 == d.y1 - d.y0);
  // Margin 0: drawn to the frame's corner, the shadow's last pixel cut.
  const MarkBox z = at(C::kBottomRight, 0);
  EXPECT_TRUE(z.x1 >= w - 3 && z.y1 >= h - 3);
  {
    vs::WatermarkOptions o;
    o.size = 42;
    const MarkBox b = marked_(o, h, w, &ok);
    EXPECT_TRUE(ok && b.y1 - b.y0 > (d.y1 - d.y0) * 3 / 2 &&
                b.x1 - b.x0 > (d.x1 - d.x0) * 3 / 2);
  }
  {
    vs::WatermarkOptions o;
    o.opacity = 0.5;
    const MarkBox b = marked_(o, h, w, &ok);
    // White at 50% over 100: 100 + 0.5 x 155 at full coverage, at most.
    std::printf("[vidu_s3_media] brightest at 0.15 %d, at 0.5 %d\n", d.hi,
                b.hi);
    EXPECT_TRUE(ok && b.hi > d.hi + 30 && b.hi <= 179);
    o.opacity = 1.0;
    EXPECT_TRUE(marked_(o, h, w, &ok).hi >= 250 && ok);
  }
  {
    vs::WatermarkOptions o;
    o.text = "AI";
    const MarkBox b = marked_(o, h, w, &ok);
    EXPECT_TRUE(ok && b.x1 - b.x0 < (d.x1 - d.x0) / 3 && b.x1 == d.x1);
    o.text = "Généré par IA";              // UTF-8 past ASCII
    EXPECT_TRUE(marked_(o, h, w, &ok).x1 > 0 && ok);
  }
  {
    // Too big for the frame: refused, the frame untouched, the reason
    // said.
    vs::WatermarkOptions o;
    o.size = 400;
    std::vector<std::uint8_t> px;
    const MarkBox b = marked_(o, h, w, &ok, &px);
    EXPECT_TRUE(!ok && b.x1 < 0);
    vs::Watermark wm(o);
    EXPECT_FALSE(wm.fits(h, w));
    std::printf("[vidu_s3_media] %s\n", wm.error().c_str());
    EXPECT_TRUE(wm.error().find("does not fit") != std::string::npos);
    // ... and set_options takes the next frame's mark back to the default.
    wm.set_options(vs::WatermarkOptions{});
    std::vector<std::uint8_t> q((std::size_t)3 * h * w, 100);
    EXPECT_TRUE(wm.apply(q.data(), h, w) && q == def);
  }
  // Options out of range.
  auto bad = [](auto edit) {
    vs::WatermarkOptions o;
    edit(o);
    std::string e;
    const bool v = vs::watermark_options_valid(o, &e);
    std::vector<std::uint8_t> px((std::size_t)3 * 64 * 640, 100);
    vs::Watermark wm(o);
    return !v && !e.empty() && !wm.apply(px.data(), 64, 640);
  };
  EXPECT_TRUE(bad([](auto& o) { o.text = ""; }));
  EXPECT_TRUE(bad([](auto& o) { o.text = "  "; }));
  EXPECT_TRUE(bad([](auto& o) { o.text = "two\nlines"; }));
  EXPECT_TRUE(bad([](auto& o) { o.text = "bad \xff utf-8"; }));
  EXPECT_TRUE(bad([](auto& o) { o.opacity = 0.0; }));
  EXPECT_TRUE(bad([](auto& o) { o.opacity = 1.5; }));
  EXPECT_TRUE(bad([](auto& o) { o.size = -1; }));
  EXPECT_TRUE(bad([](auto& o) { o.size = 5000; }));
  EXPECT_TRUE(bad([](auto& o) { o.margin = -1; }));
  vs::WatermarkOptions::Corner c{};
  for (const char* n : {"bottom_right", "bottom_left", "top_right",
                        "top_left"}) {
    EXPECT_TRUE(vs::parse_watermark_corner(n, &c));
  }
  EXPECT_FALSE(vs::parse_watermark_corner("middle", &c));
  EXPECT_TRUE(vs::parse_watermark_corner("top_left", &c) &&
              c == C::kTopLeft);
}

// The release is told by its model_index.json -- the root's names the
// pipeline, a task folder's the task -- and model-detect tags both
// vidu-s3, Editing's folder with its own modalities.
TEST(vidu_s3_media, the_release_is_detected_by_its_index)
{
  const fs::path root =
      fs::temp_directory_path() / "vpipe-vidu-s3-media" / "detect";
  std::error_code ec;
  fs::remove_all(root, ec);
  auto write = [](const fs::path& p, const std::string& json) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << json;
  };
  write(root / "model_index.json",
        "{\"_class_name\": \"ViduS3Pipeline\", \"models\": {}}");
  write(root / "avatar-pro" / "model_index.json",
        "{\"_class_name\": \"ViduS3AvatarTask\", \"task\": \"avatar\", "
        "\"variant\": \"pro\"}");
  write(root / "editing-mini" / "model_index.json",
        "{\"_class_name\": \"ViduS3EditingTask\", \"task\": "
        "\"editing\", \"variant\": \"mini\"}");
  write(root / "other" / "model_index.json",
        "{\"_class_name\": \"KandinskyImageSRPipeline\"}");
  std::string task, variant;
  EXPECT_TRUE(vs::is_vidu_s3(root.string(), &task, &variant) &&
              task.empty() && variant.empty());
  EXPECT_TRUE(vs::is_vidu_s3((root / "avatar-pro").string(), &task,
                             &variant) &&
              task == "avatar" && variant == "pro");
  EXPECT_TRUE(vs::is_vidu_s3((root / "editing-mini").string(), &task,
                             &variant) &&
              task == "editing" && variant == "mini");
  EXPECT_FALSE(vs::is_vidu_s3((root / "other").string()));
  EXPECT_FALSE(vs::is_vidu_s3((root / "none").string()));

  const DetectedModel a = detect_model_dir((root / "avatar-pro").string());
  EXPECT_TRUE(a.model_type == "vidu-s3" &&
              a.detected_by == "vidu-s3-manifest");
  EXPECT_TRUE(std::find(a.outputs.begin(), a.outputs.end(), "audio") !=
              a.outputs.end());
  const DetectedModel e = detect_model_dir((root / "editing-mini").string());
  EXPECT_TRUE(e.model_type == "vidu-s3");
  EXPECT_TRUE(std::find(e.inputs.begin(), e.inputs.end(), "video") !=
                  e.inputs.end() &&
              std::find(e.outputs.begin(), e.outputs.end(), "audio") ==
                  e.outputs.end());
  EXPECT_TRUE(detect_model_dir(root.string()).model_type == "vidu-s3");
  EXPECT_TRUE(detect_model_dir((root / "other").string()).model_type !=
              "vidu-s3");
  fs::remove_all(root, ec);
}

