#include "generative-models/magi2/magi2-references.h"

#include "common/ffmpeg-libraries.h"
#include "common/media-decode.h"
#include "common/vpipe-format.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-vision.h"
#include "generative-models/pil-resize.h"

#ifdef __APPLE__
#include "apple-silicon/media/image-io.h"
#endif

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>

namespace vpipe {
namespace genai {
namespace magi2 {
namespace refs {
namespace {

constexpr int kBuckets[14][2] = {
    {1024, 1024}, {1200, 896}, {896, 1200}, {1248, 832}, {832, 1248},
    {1360, 768},  {768, 1360}, {1440, 720}, {720, 1440}, {1568, 672},
    {1776, 592},  {592, 1776}, {2048, 512}, {512, 2048}};
constexpr int kPadCell = 16;

// Python's round(): half to even.
double
py_round(double x)
{
  return std::nearbyint(x);    // the default mode, FE_TONEAREST
}

bool
probe_(const FFmpegLibraries* libs, const std::string& path, MediaProbe* p,
       std::string* err)
{
  auto r = probe_media_file(libs, path, err);
  if (!r) { return false; }
  *p = *r;
  return true;
}

// A file's length as `ffmpeg -i`'s "Duration:" line gives it (the
// release's media_seconds): to the nearest hundredth of a second
// (libavformat's dump adds 5000 us, then truncates to centiseconds).
double
report_seconds_(double sec)
{
  if (!(sec > 0.0) || !std::isfinite(sec)) { return sec; }
  const long long us = std::llround(sec * 1e6) + 5000;
  return (double)(us / 10000) / 100.0;
}

// The displayed size (`video_size`): SAR-scaled, swapped by a rotation.
bool
display_size_(const FFmpegLibraries* libs, const std::string& path,
              int* w, int* h, std::string* err)
{
  return video_display_size(libs, path, w, h, err);
}

// The EXIF orientation applied (Pillow's exif_transpose), planar RGB.
void
orient_(int o, std::vector<std::uint8_t>* rgb, int* H, int* W)
{
  if (o <= 1 || o > 8) { return; }
  const int h = *H, w = *W;
  const bool swap = o >= 5;
  const int oh = swap ? w : h, ow = swap ? h : w;
  std::vector<std::uint8_t> out((std::size_t)3 * oh * ow);
  for (int c = 0; c < 3; ++c) {
    const std::uint8_t* s = rgb->data() + (std::size_t)c * h * w;
    std::uint8_t* d = out.data() + (std::size_t)c * oh * ow;
    for (int y = 0; y < oh; ++y) {
      for (int x = 0; x < ow; ++x) {
        int sx = 0, sy = 0;
        switch (o) {
          case 2: sx = w - 1 - x; sy = y; break;              // mirror
          case 3: sx = w - 1 - x; sy = h - 1 - y; break;      // 180
          case 4: sx = x; sy = h - 1 - y; break;              // flip
          case 5: sx = y; sy = x; break;                      // transpose
          case 6: sx = y; sy = h - 1 - x; break;              // 90 cw
          case 7: sx = w - 1 - y; sy = h - 1 - x; break;      // transverse
          case 8: sx = w - 1 - y; sy = x; break;              // 90 ccw
          default: sx = x; sy = y; break;
        }
        d[(std::size_t)y * ow + x] = s[(std::size_t)sy * w + sx];
      }
    }
  }
  *rgb = std::move(out);
  *H = oh;
  *W = ow;
}

}  // namespace

bool
parse_groups(const FFmpegLibraries* libs, const FlexData& value,
             std::vector<Group>* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "MAGI-2 references: " + m; }
    return false;
  };
  out->clear();
  FlexData v = value;
  if (v.is_null()) { return true; }
  if (v.is_string()) {
    const std::string text(v.as_string(""));
    if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
      return true;
    }
    try {
      v = FlexData::from_json(text);
    } catch (const std::exception& e) {
      return fail(std::string("not JSON: ") + e.what());
    }
  }
  if (!v.is_array()) { return fail("the groups must be a JSON list"); }
  auto arr = v.as_array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const FlexData g = arr.at(i);
    if (!g.is_object()) {
      return fail(fmt("group {} is not an object", i + 1)());
    }
    auto o = g.as_object();
    Group G;
    auto str = [&](const char* k, std::string* s) -> bool {
      if (!o.contains(k) || o.at(k).is_null()) { return true; }
      if (!o.at(k).is_string()) { return false; }
      *s = std::string(o.at(k).as_string(""));
      return true;
    };
    if (!str("image_path", &G.image) || !str("video_path", &G.video) ||
        !str("audio_path", &G.audio)) {
      return fail(fmt("group {}: paths must be strings", i + 1)());
    }
    const int named = !G.image.empty() + !G.video.empty() +
                      !G.audio.empty();
    if (named == 0 || (!G.image.empty() && named != 1)) {
      return fail(fmt("group {}: expected an image, a video with an "
                      "optional audio, or a standalone audio", i + 1)());
    }
    if (!G.video.empty() && G.audio == G.video) {
      MediaProbe p;
      std::string perr;
      if (!probe_(libs, G.video, &p, &perr)) {
        return fail(G.video + ": " + perr);
      }
      if (!p.has_audio) { G.audio.clear(); }
    }
    out->push_back(std::move(G));
  }
  // The limits.
  const Split s = split_groups(*out);
  std::vector<std::string> errors;
  int standalone = 0;
  for (int p : s.parents) { standalone += p < 0; }
  if ((int)s.images.size() > kMaxImages) {
    errors.push_back(fmt("at most {} reference images, got {}", kMaxImages,
                         s.images.size())());
  }
  if ((int)s.videos.size() > kMaxVideos) {
    errors.push_back(fmt("at most {} reference videos, got {}", kMaxVideos,
                         s.videos.size())());
  }
  if (standalone > kMaxAudios) {
    errors.push_back(fmt("at most {} reference standalone audios, got {}",
                         kMaxAudios, standalone)());
  }
  auto seconds_of = [&](const std::vector<std::string>& paths,
                        const char* name) -> bool {
    double sum = 0.0;
    int n = 0;
    for (const std::string& p : paths) {
      MediaProbe pr;
      std::string perr;
      if (!probe_(libs, p, &pr, &perr)) {
        errors.push_back(p + ": " + perr);
        return false;
      }
      const double sec = report_seconds_(pr.duration_seconds);
      if (!(sec > 0.0)) { continue; }
      if (sec < kClipMin - kSlack || sec > kClipMax + kSlack) {
        errors.push_back(fmt("reference {} run {:g}-{:g} s each, got "
                             "{:.2f} s", name, kClipMin, kClipMax, sec)());
      }
      sum += sec;
      ++n;
    }
    if (sum > kTotalSeconds + kSlack * n) {
      errors.push_back(fmt("reference {} run at most {:g} s in all, got "
                           "{:.2f} s", name, kTotalSeconds, sum)());
    }
    return true;
  };
  std::vector<std::string> alone;
  for (std::size_t i = 0; i < s.audios.size(); ++i) {
    if (s.parents[i] < 0) { alone.push_back(s.audios[i]); }
  }
  seconds_of(s.videos, "videos");
  seconds_of(alone, "standalone audios");
  if (!errors.empty()) {
    std::string m = "references exceed the limits: ";
    for (std::size_t i = 0; i < errors.size(); ++i) {
      m += (i ? "; " : "") + errors[i];
    }
    if (err != nullptr) { *err = "MAGI-2 " + m; }
    return false;
  }
  return true;
}

Split
split_groups(const std::vector<Group>& groups)
{
  Split s;
  for (const Group& g : groups) {
    if (!g.image.empty()) {
      s.images.push_back(g.image);
    } else if (!g.video.empty()) {
      s.videos.push_back(g.video);
    }
    if (!g.audio.empty()) {
      s.audios.push_back(g.audio);
      s.parents.push_back(!g.video.empty() ? (int)s.videos.size() - 1 : -1);
    }
  }
  return s;
}

void
select_bucket(int w, int h, int* bw, int* bh)
{
  double best = 0.0;
  int k = -1;
  const double a = std::log((double)w / (double)h);
  for (int i = 0; i < 14; ++i) {
    const double d = std::fabs(
        a - std::log((double)kBuckets[i][0] / (double)kBuckets[i][1]));
    if (k < 0 || d < best) {
      best = d;
      k = i;
    }
  }
  *bw = kBuckets[k][0];
  *bh = kBuckets[k][1];
}

bool
area_resize(int width, int height, std::int64_t max_pixels, int multiple,
            int* ow, int* oh)
{
  const long long area = (long long)width * height;
  const long long limit = std::min<long long>(area, max_pixels);
  const long long cells = limit / ((long long)multiple * multiple);
  if (cells < 1) { return false; }
  if (width % multiple == 0 && height % multiple == 0 && area <= limit) {
    *ow = width;
    *oh = height;
    return true;
  }
  const double scale = std::sqrt((double)limit / (double)area);
  const double iw = width * scale / multiple, ih = height * scale / multiple;
  if (std::min(iw, ih) < 1.0) {
    if (iw < ih) {
      *ow = multiple;
      *oh = (int)(cells * multiple);
    } else {
      *ow = (int)(cells * multiple);
      *oh = multiple;
    }
    return true;
  }
  std::vector<std::pair<long long, long long>> cand;
  auto add = [&](long long w, long long h) {
    for (const auto& c : cand) {
      if (c.first == w && c.second == h) { return; }
    }
    cand.push_back({w, h});
  };
  const long long fw = std::max(1LL, (long long)std::floor(iw));
  const long long cw = std::max(1LL, (long long)std::ceil(iw));
  const long long fh = std::max(1LL, (long long)std::floor(ih));
  const long long ch = std::max(1LL, (long long)std::ceil(ih));
  for (long long w : {fw, cw}) {
    for (long long h : {fh, ch}) {
      if (w * h <= cells) { add(w, h); }
    }
    if (w <= cells) {
      add(w, std::max(1LL, std::min((long long)std::ceil(ih), cells / w)));
    }
  }
  for (long long h : {fh, ch}) {
    if (h <= cells) {
      add(std::max(1LL, std::min((long long)std::ceil(iw), cells / h)), h);
    }
  }
  // Python's min over a SET: ties go to the set's iteration order, which
  // is not ours -- the key's second term (-area) makes exact ties rare.
  const double aspect = (double)width / (double)height;
  std::size_t best = 0;
  for (std::size_t i = 1; i < cand.size(); ++i) {
    auto key = [&](const std::pair<long long, long long>& c) {
      return std::make_pair(
          std::fabs(std::log(((double)c.first / (double)c.second) / aspect)),
          -c.first * c.second);
    };
    if (key(cand[i]) < key(cand[best])) { best = i; }
  }
  *ow = (int)(cand[best].first * multiple);
  *oh = (int)(cand[best].second * multiple);
  return true;
}

void
qwen_image_size(int h, int w, int factor, std::int64_t min_px,
                std::int64_t max_px, int* oh, int* ow)
{
  long long hb = (long long)py_round((double)h / factor) * factor;
  long long wb = (long long)py_round((double)w / factor) * factor;
  if (hb * wb > max_px) {
    const double beta = std::sqrt((double)h * w / (double)max_px);
    hb = std::max<long long>(factor,
                             (long long)std::floor(h / beta / factor) *
                                 factor);
    wb = std::max<long long>(factor,
                             (long long)std::floor(w / beta / factor) *
                                 factor);
  } else if (hb * wb < min_px) {
    const double beta = std::sqrt((double)min_px / ((double)h * w));
    hb = (long long)std::ceil(h * beta / factor) * factor;
    wb = (long long)std::ceil(w * beta / factor) * factor;
  }
  *oh = (int)hb;
  *ow = (int)wb;
}

void
qwen_video_size(int frames, int h, int w, int factor, int temporal,
                std::int64_t min_px, std::int64_t max_px, int* oh, int* ow)
{
  // transformers' qwen3_vl video smart_resize.
  if (h < factor || w < factor) {
    const double sc = std::max((double)factor / h, (double)factor / w);
    h = (int)(h * sc);
    w = (int)(w * sc);
  }
  long long hb = (long long)py_round((double)h / factor) * factor;
  long long wb = (long long)py_round((double)w / factor) * factor;
  const long long tb =
      (long long)py_round((double)frames / temporal) * temporal;
  if (tb * hb * wb > max_px) {
    const double beta = std::sqrt((double)frames * h * w / (double)max_px);
    hb = std::max<long long>(factor,
                             (long long)std::floor(h / beta / factor) *
                                 factor);
    wb = std::max<long long>(factor,
                             (long long)std::floor(w / beta / factor) *
                                 factor);
  } else if (tb * hb * wb < min_px) {
    const double beta = std::sqrt((double)min_px / ((double)frames * h * w));
    hb = (long long)std::ceil(h * beta / factor) * factor;
    wb = (long long)std::ceil(w * beta / factor) * factor;
  }
  *oh = (int)hb;
  *ow = (int)wb;
}

bool
load_image(const FFmpegLibraries* libs, const std::string& path,
           std::vector<std::uint8_t>* rgb, int* H, int* W, std::string* err)
{
  auto im = decode_image_file(libs, path, err);
  if (!im) { return false; }
  *rgb = std::move(im->rgb);
  *H = im->height;
  *W = im->width;
#ifdef __APPLE__
  apple_media::StillInfo info;
  std::string perr;
  if (apple_media::probe_still(path, &info, &perr)) {
    orient_(info.orientation, rgb, H, W);
  }
#endif
  return true;
}

bool
prepare_image(const FFmpegLibraries* libs, const std::string& path,
              std::vector<std::uint8_t>* rgb, int* H, int* W,
              std::string* err)
{
  std::vector<std::uint8_t> src;
  int sh = 0, sw = 0;
  if (!load_image(libs, path, &src, &sh, &sw, err)) { return false; }
  prepare_image_pixels(src.data(), sh, sw, rgb, H, W);
  return true;
}

void
prepare_image_pixels(const std::uint8_t* src, int sh, int sw,
                     std::vector<std::uint8_t>* rgb, int* H, int* W)
{
  int bw = 0, bh = 0;
  select_bucket(sw, sh, &bw, &bh);
  // _contain_size, Python's round.
  int fw = bw, fh = bh;
  const double a = (double)sw / sh, b = (double)bw / bh;
  if (a > b) {
    fh = (int)py_round((double)sh / sw * bw);
  } else if (a < b) {
    fw = (int)py_round((double)sw / sh * bh);
  }
  const int pw = bw - fw, ph = bh - fh;
  auto cell = [](int p) { return (p + kPadCell / 2) / kPadCell * kPadCell; };
  int left = cell(pw / 2), right = cell(pw - pw / 2);
  int top = cell(ph / 2), bottom = cell(ph - ph / 2);
  int rw = bw - left - right, rh = bh - top - bottom;
  if (std::min(rw, rh) < 1) {
    left = pw / 2;
    top = ph / 2;
    rw = fw;
    rh = fh;
  }
  std::vector<std::uint8_t> fit((std::size_t)3 * rh * rw);
  pil_resize_u8(src, 3, sh, sw, fit.data(), rh, rw, PilFilter::kLanczos);
  rgb->assign((std::size_t)3 * bh * bw, 0);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < rh; ++y) {
      std::memcpy(rgb->data() + ((std::size_t)c * bh + top + y) * bw + left,
                  fit.data() + ((std::size_t)c * rh + y) * rw,
                  (std::size_t)rw);
    }
  }
  *H = bh;
  *W = bw;
}

bool
prepare_video(const FFmpegLibraries* libs, const std::string& path,
              std::vector<std::uint8_t>* rgb, int* T, int* H, int* W,
              std::string* err)
{
  int sw = 0, sh = 0;
  if (!display_size_(libs, path, &sw, &sh, err)) { return false; }
  int w = 0, h = 0;
  if (!area_resize(sw, sh, kVideoPixels, 16, &w, &h)) {
    if (err != nullptr) {
      *err = fmt("{}: its {}x{} cannot fit one 16x16 cell", path, sw,
                 sh)();
    }
    return false;
  }
  const std::string chain =
      fmt("fps={}:start_time=0,scale={}:{}:flags=lanczos", kVideoFps, w,
          h)();
  auto v = decode_video_filtered(libs, path, kMaxSeconds, chain, 0, err);
  if (!v) { return false; }
  const int n = v->num_frames;
  const int pad = ((1 - n) % 4 + 4) % 4;
  const std::size_t plane = (std::size_t)3 * h * w;
  *rgb = std::move(v->rgb);
  rgb->resize(plane * (std::size_t)(n + pad));
  for (int i = 0; i < pad; ++i) {
    std::memcpy(rgb->data() + plane * (std::size_t)(n + i),
                rgb->data() + plane * (std::size_t)(n - 1), plane);
  }
  *T = n + pad;
  *H = h;
  *W = w;
  return true;
}

bool
load_audio(const FFmpegLibraries* libs, const std::string& path,
           bool own_track, std::vector<float>* pcm, int* samples,
           std::string* err, double seconds)
{
  // As the release's ffmpeg line: -t cuts 30 s from the stream's first
  // sample, a clip's own track is padded with silence where it starts
  // later than the frames (and across its timestamps' gaps) by
  // aresample's async mode, the conversion to 44.1 kHz stereo float
  // libavfilter's. Nothing cut afterwards: a late track runs past 30 s.
  auto a = decode_audio_filtered(
      libs, path, seconds, own_track ? "aresample=async=1:first_pts=0" : "",
      kAudioRate, 2, err);
  if (!a) { return false; }
  const std::size_t keep = a->pcm.size() / 2;
  *pcm = std::move(a->pcm);
  if (keep == 0) {
    if (err != nullptr) { *err = path + " has no decodable audio samples"; }
    return false;
  }
  // At most -31 dB RMS: numpy's float32 mean of the squares (summed
  // here in double: the last bits of the gain may differ), the gain in
  // double, applied in float32.
  double sq = 0.0;
  for (float x : *pcm) { sq += (double)x * x; }
  const double rms = std::sqrt((double)(float)(sq / (double)pcm->size()));
  if (rms > 0.0) {
    const float g = (float)std::min(1.0, std::pow(10.0, -31.0 / 20.0) / rms);
    for (float& x : *pcm) { x *= g; }
  }
  *samples = (int)keep;
  return true;
}

bool
qwen_video_frames(const FFmpegLibraries* libs, const std::string& path,
                  int factor, int temporal, std::int64_t min_px,
                  std::int64_t max_px, std::vector<std::uint8_t>* rgb,
                  int* frames, int* H, int* W, double* fps,
                  std::string* err)
{
  MediaProbe p;
  if (!probe_(libs, path, &p, err)) { return false; }
  int sw = 0, sh = 0;
  if (!display_size_(libs, path, &sw, &sh, err)) { return false; }
  double sec = report_seconds_(p.duration_seconds);
  if (!(sec > 0.0) || !std::isfinite(sec)) {
    if (err != nullptr) { *err = "cannot find the duration of " + path; }
    return false;
  }
  sec = std::min(sec, kMaxSeconds);
  const int max_frames = kQwenMaxFrames;
  const double f = std::min(kQwenFps, (max_frames - 1) / sec);
  int h = 0, w = 0;
  qwen_video_size(std::max(2, std::min(max_frames,
                                       (int)std::ceil(sec * f))),
                  sh, sw, factor, temporal, min_px, max_px, &h,
                  &w);
  char rate[64];
  std::snprintf(rate, sizeof(rate), "%.10f", f);
  const std::string chain =
      fmt("fps={},scale={}:{}:flags=lanczos", rate, w, h)();
  auto v = decode_video_filtered(libs, path, kMaxSeconds, chain, max_frames,
                                 err);
  if (!v) { return false; }
  *rgb = std::move(v->rgb);
  int n = v->num_frames;
  if (n == 1) {
    const std::size_t plane = (std::size_t)3 * h * w;
    rgb->resize(plane * 2);
    std::memcpy(rgb->data() + plane, rgb->data(), plane);
    n = 2;
  }
  *frames = n;
  *H = h;
  *W = w;
  *fps = f;
  return true;
}

bool
qwen_image(const FFmpegLibraries* libs, const std::string& path, int factor,
           std::int64_t min_px, std::int64_t max_px,
           std::vector<std::uint8_t>* rgb, int* H, int* W, std::string* err)
{
  std::vector<std::uint8_t> src;
  int sh = 0, sw = 0;
  if (!load_image(libs, path, &src, &sh, &sw, err)) { return false; }
  int h = 0, w = 0;
  qwen_image_size(sh, sw, factor, min_px, max_px, &h, &w);
  rgb->resize((std::size_t)3 * h * w);
  // transformers 5's Qwen2VLImageProcessor runs on torchvision: an
  // antialiased bicubic of the u8 picture.
  MetalMuseGlimmerVisionEncoder::resize_u8(src.data(), sh, sw, rgb->data(),
                                           h, w);
  *H = h;
  *W = w;
  return true;
}

}  // namespace refs
}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
