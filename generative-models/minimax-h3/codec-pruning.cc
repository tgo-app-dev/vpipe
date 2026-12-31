#include "generative-models/minimax-h3/codec-pruning.h"

#include "generative-models/minimax-h3/minimax-h3-reference-encoder.h"

#include <algorithm>
#include <cmath>
#include <numeric>

// The float32 rules are codec.py's numpy / torch float32 arithmetic,
// one rounding a step: no fused multiply-adds.
#pragma clang fp contract(off)

namespace vpipe {
namespace genai {
namespace codecopsd {

namespace {

bool fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

}  // namespace

Settings
settings_for(Kind k)
{
  Settings s;
  if (k == Kind::kImage) {
    s.preset = "superfast";
    s.crf = 35;
    s.gop = 1;
    s.motion_px = 4.0;
    s.residual = 1.5;
    s.residual_short_side = 1024;
  }
  return s;
}

int
x264_threads(int height)
{
  return std::max(1, (height + 15) / 16 / 2);
}

std::vector<int>
frame_groups(int num_frames, int step, int clip)
{
  std::vector<int> starts;
  if (num_frames <= 0) { return starts; }
  const int c = clip > 0 ? clip : num_frames;
  for (int start = 0; start < num_frames; start += c) {
    starts.push_back(start);
    for (int f = start + 1; f < std::min(start + c, num_frames); f += step) {
      starts.push_back(f);
    }
  }
  return starts;
}

void
pad_to_tokens(const std::uint8_t* planar, int frames, int h, int w,
              std::vector<std::uint8_t>* out, int* H, int* W)
{
  const int hp = (h + 31) / 32 * 32;
  const int wp = (w + 31) / 32 * 32;
  // Reflect without repeating the edge: index i past the end reads
  // 2 (n - 1) - i.
  auto src = [](int i, int n) { return i < n ? i : 2 * (n - 1) - i; };
  out->assign((std::size_t)frames * hp * wp * 3, 0);
  const std::size_t plane = (std::size_t)h * w;
  for (int f = 0; f < frames; ++f) {
    const std::uint8_t* fr = planar + (std::size_t)f * 3 * plane;
    std::uint8_t* o = out->data() + (std::size_t)f * hp * wp * 3;
    for (int y = 0; y < hp; ++y) {
      const int sy = src(y, h);
      for (int x = 0; x < wp; ++x) {
        const int sx = src(x, w);
        const std::size_t i = (std::size_t)sy * w + sx;
        std::uint8_t* px = o + ((std::size_t)y * wp + x) * 3;
        px[0] = fr[i];
        px[1] = fr[plane + i];
        px[2] = fr[2 * plane + i];
      }
    }
  }
  *H = hp;
  *W = wp;
}

bool
token_signals(const MacroblockSignals& mb, TokenSignals* out,
              std::string* err)
{
  const int t = mb.frames;
  if (t <= 0 || mb.mb_h <= 0 || mb.mb_w <= 0 || mb.mb_h % 2 != 0 ||
      mb.mb_w % 2 != 0) {
    return fail_(err, "codec pruning: macroblock signals need an even "
                      "macroblock grid (whole 32-pixel tokens)");
  }
  const std::size_t n = (std::size_t)t * mb.mb_h * mb.mb_w;
  if (mb.motion.size() != n || mb.residual.size() != n ||
      mb.skip.size() != n) {
    return fail_(err, "codec pruning: macroblock signals of the wrong size");
  }
  const int th = mb.mb_h / 2, tw = mb.mb_w / 2;
  const std::vector<int> groups = frame_groups(t);
  const int tf = (int)groups.size();
  // Per frame and token first (max of motion, SUM of residual over the
  // 2 x 2 macroblocks, skipped ones zero), then the most of the frames
  // of a token frame -- numpy's maximum.reduceat over `groups`.
  std::vector<std::int64_t> fm((std::size_t)t * th * tw, 0);
  std::vector<std::int64_t> fr((std::size_t)t * th * tw, 0);
  for (int f = 0; f < t; ++f) {
    for (int y = 0; y < mb.mb_h; ++y) {
      for (int x = 0; x < mb.mb_w; ++x) {
        const std::size_t i = ((std::size_t)f * mb.mb_h + y) * mb.mb_w + x;
        const std::size_t o = ((std::size_t)f * th + y / 2) * tw + x / 2;
        const bool coded = mb.skip[i] == 0;
        const std::int64_t m = coded ? mb.motion[i] : 0;
        const std::int64_t r = coded ? mb.residual[i] : 0;
        fm[o] = std::max(fm[o], m);
        fr[o] += r;
      }
    }
  }
  out->t = tf;
  out->h = th;
  out->w = tw;
  const std::size_t per = (std::size_t)th * tw;
  out->motion.assign((std::size_t)tf * per, 0.0f);
  out->residual.assign((std::size_t)tf * per, 0.0f);
  for (int g = 0; g < tf; ++g) {
    const int f0 = groups[(std::size_t)g];
    const int f1 = g + 1 < tf ? groups[(std::size_t)g + 1] : t;
    for (std::size_t k = 0; k < per; ++k) {
      std::int64_t m = fm[(std::size_t)f0 * per + k];
      std::int64_t r = fr[(std::size_t)f0 * per + k];
      for (int f = f0 + 1; f < f1; ++f) {
        m = std::max(m, fm[(std::size_t)f * per + k]);
        r = std::max(r, fr[(std::size_t)f * per + k]);
      }
      // np.sqrt of a float32; the residual float32 over float32(1024).
      out->motion[(std::size_t)g * per + k] = std::sqrt((float)m);
      out->residual[(std::size_t)g * per + k] = (float)r / 1024.0f;
    }
  }
  return true;
}

std::vector<std::uint8_t>
threshold(const TokenSignals& s, const Settings& cfg, int h, int w,
          double scale)
{
  const double motion_px = cfg.motion_px * scale;
  double residual = cfg.residual * scale;
  if (cfg.residual_short_side > 0) {
    const double s0 = cfg.residual_short_side;
    residual *= std::pow(s0 / std::max(s0, (double)std::min(h, w)), 0.5);
  }
  const float tm = (float)(motion_px *
                           std::pow((double)h * w / (480.0 * 640.0), 0.5));
  const float tr = (float)residual;
  std::vector<std::uint8_t> keep(s.motion.size(), 0);
  for (std::size_t i = 0; i < keep.size(); ++i) {
    keep[i] = (s.motion[i] >= tm || s.residual[i] > tr) ? 1 : 0;
  }
  return keep;
}

namespace {

// codec.py's _rank: percentile ranks in [0, 1], ties at their mean
// rank, float32; all zero when the values do not vary.
std::vector<float>
rank_(const std::vector<float>& x)
{
  const std::size_t n = x.size();
  std::vector<float> out(n, 0.0f);
  if (n <= 1) { return out; }
  const auto mm = std::minmax_element(x.begin(), x.end());
  if (*mm.first == *mm.second) { return out; }
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
  const float denom = (float)(n - 1);
  std::size_t i = 0;
  while (i < n) {
    std::size_t j = i;
    while (j + 1 < n && x[order[j + 1]] == x[order[i]]) { ++j; }
    const std::int64_t count = (std::int64_t)(j - i + 1);
    // (cumsum - counts) as float32, plus (counts - 1) / 2.0 in float32.
    const float mean = (float)(std::int64_t)i +
                       (float)(count - 1) / 2.0f;
    const float r = mean / denom;
    for (std::size_t k = i; k <= j; ++k) { out[order[k]] = r; }
    i = j + 1;
  }
  return out;
}

}  // namespace

std::vector<std::uint8_t>
priority_drop(const TokenSignals& s, double drop)
{
  const std::size_t n = s.motion.size();
  const std::vector<float> rr = rank_(s.residual);
  const std::vector<float> rm = rank_(s.motion);
  std::vector<float> score(n);
  for (std::size_t i = 0; i < n; ++i) {
    score[i] = rr[i] * (1.0f + 1.0f * rm[i]);
  }
  // Python's round (half to even) of a double.
  const long long k = std::max(
      1LL, (long long)std::nearbyint((1.0 - drop) * (double)n));
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a,
                                                   std::size_t b) {
    return score[a] > score[b];
  });
  std::vector<std::uint8_t> keep(n, 0);
  for (long long i = 0; i < std::min<long long>(k, (long long)n); ++i) {
    keep[order[(std::size_t)i]] = 1;
  }
  return keep;
}

double
v15_video_drop(int out_h, int out_w)
{
  const double lo = 0.66, hi = 0.70;
  const double small = 399360.0, large = 1032192.0;
  const double area =
      std::min(std::max((double)out_h * out_w, small), large);
  const double t = (area - small) / (large - small);
  return lo * (1 - t) + hi * t;
}

std::size_t
Masks::kept() const
{
  return (std::size_t)std::count(keep.begin(), keep.end(), 1);
}

bool
masks_from_signals(const TokenSignals& s, Kind kind, int h, int w,
                   double drop, bool select_max, double vlm_picture_scale,
                   Masks* out, std::string* err)
{
  if (s.motion.empty() || s.motion.size() != s.residual.size() ||
      s.motion.size() != (std::size_t)s.t * s.h * s.w) {
    return fail_(err, "codec pruning: empty or inconsistent token signals");
  }
  const Settings cfg = settings_for(kind);
  std::vector<std::uint8_t> floor = threshold(s, cfg, h, w);
  std::vector<std::uint8_t> keep = floor;
  if (s.t > 1 && drop > 0.0) {
    if (!(drop < 1.0)) {
      return fail_(err, "codec pruning: a video's drop is a share in (0, 1)");
    }
    // np.mean of the bool mask is a double.
    double kept = 0.0;
    for (std::uint8_t v : floor) { kept += v; }
    const double floor_drop = 1.0 - kept / (double)floor.size();
    if (!(select_max && floor_drop >= drop)) {
      keep = priority_drop(s, drop);
    }
  }
  if (std::find(keep.begin(), keep.end(), 1) == keep.end()) { keep[0] = 1; }
  out->t = s.t;
  out->h = s.h;
  out->w = s.w;
  if (s.t > 1) {
    out->vlm_keep = keep;
  } else {
    out->vlm_keep = threshold(s, cfg, h, w, vlm_picture_scale);
    for (std::size_t i = 0; i < keep.size(); ++i) {
      out->vlm_keep[i] = out->vlm_keep[i] | keep[i];
    }
  }
  out->keep = std::move(keep);
  return true;
}

void
or_resize(const std::uint8_t* keep, int h, int w, int out_h, int out_w,
          std::uint8_t* out)
{
  // Input cells [lo, hi) under output cell i: i n_in / n_out up to
  // max(ceil((i + 1) n_in / n_out), lo + 1).
  auto lo_of = [](int i, int n_out, int n_in) {
    return (int)((long long)i * n_in / n_out);
  };
  auto hi_of = [&](int i, int n_out, int n_in) {
    const long long a = (long long)(i + 1) * n_in;
    const int ceil = (int)((a + n_out - 1) / n_out);
    return std::max(ceil, lo_of(i, n_out, n_in) + 1);
  };
  for (int y = 0; y < out_h; ++y) {
    const int y0 = lo_of(y, out_h, h), y1 = hi_of(y, out_h, h);
    for (int x = 0; x < out_w; ++x) {
      const int x0 = lo_of(x, out_w, w), x1 = hi_of(x, out_w, w);
      std::uint8_t v = 0;
      for (int yy = y0; yy < y1 && v == 0; ++yy) {
        for (int xx = x0; xx < x1; ++xx) {
          if (keep[(std::size_t)yy * w + xx] != 0) {
            v = 1;
            break;
          }
        }
      }
      out[(std::size_t)y * out_w + x] = v;
    }
  }
}

bool
vision_keep_picture(const Masks& m, int grid_h, int grid_w,
                    std::vector<std::uint8_t>* out, std::string* err)
{
  if (m.t != 1 || grid_h <= 0 || grid_w <= 0) {
    return fail_(err, "codec pruning: a picture's vision grid needs one "
                      "token frame and a positive grid");
  }
  const std::size_t at = out->size();
  out->resize(at + (std::size_t)grid_h * grid_w);
  or_resize(m.vlm_keep.data(), m.h, m.w, grid_h, grid_w, out->data() + at);
  return true;
}

bool
vision_keep_video(const Masks& m, int num_frames, double fps,
                  double sample_fps, int temporal_patch, int blocks,
                  int grid_h, int grid_w, std::vector<std::uint8_t>* out,
                  std::string* err)
{
  const std::vector<int> starts = frame_groups(num_frames);
  if ((int)starts.size() != m.t) {
    return fail_(err, "codec pruning: the mask's token frames do not match "
                      "the clip's");
  }
  std::vector<int> picked;
  std::vector<float> secs;
  if (!minimax_h3::condition_frame_indices(num_frames, fps, sample_fps,
                                   temporal_patch, &picked, &secs, err)) {
    return false;
  }
  const int want = ((int)picked.size() + temporal_patch - 1) / temporal_patch;
  if (blocks != want) {
    return fail_(err, "codec pruning: the vision tower made another number "
                      "of video blocks than the clip's sampled frames give");
  }
  std::vector<int> token_frame((std::size_t)num_frames, 0);
  for (int f = 0; f < num_frames; ++f) {
    int c = 0;
    for (int s : starts) { c += s <= f ? 1 : 0; }
    token_frame[(std::size_t)f] = c - 1;
  }
  const std::size_t per = (std::size_t)m.h * m.w;
  std::vector<std::uint8_t> any(per);
  for (int b = 0; b < blocks; ++b) {
    const int first =
        b == 0 ? 0 : picked[(std::size_t)(b * temporal_patch - 1)] + 1;
    const int last = picked[(std::size_t)std::min(
        (b + 1) * temporal_patch, (int)picked.size()) - 1];
    std::fill(any.begin(), any.end(), 0);
    int prev = -1;
    for (int f = first; f <= last; ++f) {
      const int tf = token_frame[(std::size_t)f];
      if (tf == prev) { continue; }
      prev = tf;
      const std::uint8_t* k = m.vlm_keep.data() + (std::size_t)tf * per;
      for (std::size_t i = 0; i < per; ++i) { any[i] |= k[i]; }
    }
    const std::size_t at = out->size();
    out->resize(at + (std::size_t)grid_h * grid_w);
    or_resize(any.data(), m.h, m.w, grid_h, grid_w, out->data() + at);
  }
  return true;
}

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
