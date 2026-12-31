#include "stages/vision/face-track.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>

#include <dispatch/dispatch.h>

namespace vpipe {
namespace face {

namespace {

constexpr double kReach = 0.75;
constexpr double kReachPerFrame = 0.05;
constexpr double kReachGapMax = 0.25;
constexpr int kReachHistory = 12;

double
median_of(std::vector<double> v)
{
  if (v.empty()) {
    return 0;
  }
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Last {
  double cx = 0, cy = 0, h = 0;
};

double
continuity_cost(const Candidate& c, const Last& l)
{
  const double d = std::hypot(c.cx - l.cx, c.cy - l.cy);
  return d + std::fabs(c.h - l.h) * 2.0;
}

bool
within_reach(const Candidate& c, const Last& l, int gap, double height)
{
  const double grow =
      std::min(kReachPerFrame * std::max(gap - 1, 0), kReachGapMax);
  const double reach = (kReach + grow) * std::max({l.h, height, 1.0});
  return std::hypot(c.cx - l.cx, c.cy - l.cy) <= reach;
}

double
typical_height(const std::vector<double>& hs)
{
  std::vector<double> h(hs.end() - std::min<std::ptrdiff_t>(
                                       (std::ptrdiff_t)hs.size(),
                                       kReachHistory),
                        hs.end());
  std::sort(h.begin(), h.end());
  return h.empty() ? 0.0 : h[h.size() / 2];
}

// Continuity from `from` (whose pick is set) towards `to` (exclusive),
// stepping `dir`: each frame's cheapest face within reach, else none.
void
follow(const Observations& obs, std::vector<int>& pick, int from, int to,
       int dir, bool crowd)
{
  const Candidate& q = obs[from][pick[from]];
  Last last{q.cx, q.cy, q.h};
  int last_i = from;
  std::vector<double> heights{q.h};
  for (int i = from + dir; i != to; i += dir) {
    int best = -1;
    double cost = 0;
    for (int j = 0; j < (int)obs[i].size(); ++j) {
      const Candidate& c = obs[i][j];
      if (!c.face) {
        continue;
      }
      if (crowd && !within_reach(c, last, std::abs(i - last_i),
                                 typical_height(heights))) {
        continue;
      }
      const double k = continuity_cost(c, last);
      if (best < 0 || k < cost) {
        best = j;
        cost = k;
      }
    }
    if (best < 0) {
      continue;
    }
    pick[i] = best;
    const Candidate& c = obs[i][best];
    last = {c.cx, c.cy, c.h};
    last_i = i;
    heights.push_back(c.h);
  }
}

// torch's grid_sample, bilinear, border padding, align_corners false, of
// the affine grid through `box` (in float, as torch computes it), into
// u8 (rounded) or floats 0..1 -- whichever is given.
void
sample(const std::uint8_t* rgb, int w, int h, std::int64_t sc,
       std::int64_t sy, const Box& box, int cw, int ch,
       std::uint8_t* out8, float* outf)
{
  // theta, rounded to float as torch.tensor(..., float32) does.
  const float a = (float)(box.w / w);
  const float tx = (float)((2.0 * box.x + box.w) / w - 1.0);
  const float d = (float)(box.h / h);
  const float ty = (float)((2.0 * box.y + box.h) / h - 1.0);
  const float fw = (float)w, fh = (float)h;
  const std::size_t plane = (std::size_t)cw * ch;
  dispatch_apply((std::size_t)ch, DISPATCH_APPLY_AUTO, ^(std::size_t v) {
    // affine_grid's base: linspace(-1, 1, n) * (n - 1) / n.
    const float gy0 = ch > 1 ? -1.0f + 2.0f * (float)v / (float)(ch - 1)
                             : 0.0f;
    const float gy = gy0 * (float)(ch - 1) / (float)ch;
    float py = ((d * gy + ty) + 1.0f) * fh;
    py = std::clamp((py - 1.0f) / 2.0f, 0.0f, fh - 1.0f);
    const int y0 = (int)std::floor(py);
    const int y1 = std::min(y0 + 1, h - 1);
    const float fy = py - (float)y0;
    for (int u = 0; u < cw; ++u) {
      const float gx0 = cw > 1 ? -1.0f + 2.0f * (float)u / (float)(cw - 1)
                               : 0.0f;
      const float gx = gx0 * (float)(cw - 1) / (float)cw;
      float px = ((a * gx + tx) + 1.0f) * fw;
      px = std::clamp((px - 1.0f) / 2.0f, 0.0f, fw - 1.0f);
      const int x0 = (int)std::floor(px);
      const int x1 = std::min(x0 + 1, w - 1);
      const float fx = px - (float)x0;
      for (int c = 0; c < 3; ++c) {
        const std::uint8_t* p = rgb + c * sc;
        const float v00 = p[y0 * sy + x0], v01 = p[y0 * sy + x1];
        const float v10 = p[y1 * sy + x0], v11 = p[y1 * sy + x1];
        const float top = v00 * (1.0f - fx) + v01 * fx;
        const float bot = v10 * (1.0f - fx) + v11 * fx;
        const float val = top * (1.0f - fy) + bot * fy;
        const std::size_t at = c * plane + v * (std::size_t)cw + u;
        if (out8 != nullptr) {
          out8[at] = (std::uint8_t)std::clamp(std::lround(val), 0L, 255L);
        } else {
          outf[at] = val / 255.0f;
        }
      }
    }
  });
}

}  // namespace

std::vector<std::pair<int, int>>
segments(int n, const std::vector<int>& cuts)
{
  std::vector<int> marks;
  for (int c : cuts) {
    if (c > 0 && c < n) {
      marks.push_back(c);
    }
  }
  std::sort(marks.begin(), marks.end());
  marks.erase(std::unique(marks.begin(), marks.end()), marks.end());
  std::vector<std::pair<int, int>> out;
  int a = 0;
  for (int m : marks) {
    out.emplace_back(a, m);
    a = m;
  }
  out.emplace_back(a, n);
  return out;
}

std::vector<double>
interp_gaps(const std::vector<double>& vals, const std::vector<bool>& valid)
{
  const int n = (int)vals.size();
  std::vector<int> xs;
  for (int i = 0; i < n; ++i) {
    if (valid[i]) {
      xs.push_back(i);
    }
  }
  std::vector<double> out(n, 0.0);
  if (xs.empty()) {
    return out;
  }
  std::size_t k = 0;
  for (int i = 0; i < n; ++i) {
    if (i <= xs.front()) {
      out[i] = vals[xs.front()];
    } else if (i >= xs.back()) {
      out[i] = vals[xs.back()];
    } else {
      while (xs[k + 1] < i) {
        ++k;
      }
      const int x0 = xs[k], x1 = xs[k + 1];
      if (i == x1) {
        out[i] = vals[x1];
      } else {
        // numpy: slope * (x - x0) + y0.
        const double slope = (vals[x1] - vals[x0]) / (double)(x1 - x0);
        out[i] = slope * (double)(i - x0) + vals[x0];
      }
    }
  }
  return out;
}

std::vector<double>
interp_gaps_seg(const std::vector<double>& vals,
                const std::vector<bool>& valid,
                const std::vector<std::pair<int, int>>& segs)
{
  if (segs.size() <= 1) {
    return interp_gaps(vals, valid);
  }
  const auto clip = interp_gaps(vals, valid);
  std::vector<double> out = vals;
  for (const auto& [a, b] : segs) {
    std::vector<double> v(vals.begin() + a, vals.begin() + b);
    std::vector<bool> ok(valid.begin() + a, valid.begin() + b);
    const bool any = std::find(ok.begin(), ok.end(), true) != ok.end();
    const auto f = any ? interp_gaps(v, ok)
                       : std::vector<double>(clip.begin() + a,
                                             clip.begin() + b);
    std::copy(f.begin(), f.end(), out.begin() + a);
  }
  return out;
}

std::vector<double>
smooth(const std::vector<double>& vals, int window, Smooth method)
{
  const int n = (int)vals.size();
  if (window <= 1 || n < 3) {
    return vals;
  }
  window = std::min(window, n);
  if (window % 2 == 0) {
    ++window;
  }
  if (window < 3) {
    return vals;
  }
  const int pad = window / 2;
  // np.pad(mode="reflect"): the edge not repeated.
  std::vector<double> padded((std::size_t)(n + 2 * pad));
  for (int i = 0; i < n + 2 * pad; ++i) {
    int j = i - pad;
    if (j < 0) {
      j = -j;
    } else if (j >= n) {
      j = 2 * (n - 1) - j;
    }
    padded[i] = vals[j];
  }
  std::vector<double> kernel((std::size_t)window);
  if (method == Smooth::kGaussian) {
    const double sigma = std::max(window / 6.0, 0.5);
    double sum = 0;
    for (int k = 0; k < window; ++k) {
      const double x = (double)(k - pad);
      kernel[k] = std::exp(-(x * x) / (2.0 * sigma * sigma));
      sum += kernel[k];
    }
    for (auto& v : kernel) {
      v /= sum;
    }
  } else {
    std::fill(kernel.begin(), kernel.end(), 1.0 / window);
  }
  std::vector<double> out((std::size_t)n);
  for (int i = 0; i < n; ++i) {
    double s = 0;
    for (int k = 0; k < window; ++k) {
      s += padded[i + k] * kernel[window - 1 - k];
    }
    out[i] = s;
  }
  return out;
}

std::vector<double>
smooth_seg(const std::vector<double>& vals, int window, Smooth method,
           const std::vector<std::pair<int, int>>& segs)
{
  if (segs.size() <= 1) {
    return smooth(vals, window, method);
  }
  std::vector<double> out = vals;
  for (const auto& [a, b] : segs) {
    const auto s = smooth(
        std::vector<double>(vals.begin() + a, vals.begin() + b), window,
        method);
    std::copy(s.begin(), s.end(), out.begin() + a);
  }
  return out;
}

Plan
plan(const Observations& obs, const std::vector<int>& cuts, int W, int H,
     const Params& p)
{
  const int B = (int)obs.size();
  const auto segs = segments(B, cuts);
  Plan out;
  out.src_w = W;
  out.src_h = H;
  out.source_frames = B;
  out.crop_factor = p.crop_factor;

  // The subject's candidate in each frame (-1: none).
  std::vector<int> pick((std::size_t)B, -1);
  bool ids = false;
  for (const auto& f : obs) {
    for (const auto& c : f) {
      ids = ids || c.id >= 0;
    }
  }
  std::int64_t subj = p.target;
  if (ids && subj < 0) {
    std::map<std::int64_t, double> size;
    for (const auto& f : obs) {
      for (const auto& c : f) {
        if (c.id >= 0 && c.face) {
          size[c.id] += c.h;
        }
      }
    }
    double best = -1;
    for (const auto& [id, s] : size) {
      if (s > best) {
        best = s;
        subj = id;
      }
    }
  }
  const bool by_id = ids && subj >= 0;
  if (by_id) {
    out.subject = subj;
    for (int i = 0; i < B; ++i) {
      for (int j = 0; j < (int)obs[i].size(); ++j) {
        const Candidate& c = obs[i][j];
        if (c.id != subj) {
          continue;
        }
        const int k = pick[i];
        // Two of one identity: the one with a face, the larger.
        if (k < 0 || (c.face && (!obs[i][k].face || c.h > obs[i][k].h))) {
          pick[i] = j;
        }
      }
    }
  } else {
    for (const auto& [a, b] : segs) {
      bool crowd = false;
      int lock = -1;
      for (int i = a; i < b; ++i) {
        int faces = 0, big = -1;
        for (int j = 0; j < (int)obs[i].size(); ++j) {
          if (!obs[i][j].face) {
            continue;
          }
          ++faces;
          if (big < 0 || obs[i][j].h > obs[i][big].h) {
            big = j;
          }
        }
        crowd = crowd || faces > 1;
        if (lock < 0 && big >= 0) {
          lock = i;
          pick[i] = big;
        }
      }
      if (lock >= 0) {
        follow(obs, pick, lock, b, +1, crowd);
        follow(obs, pick, lock, a - 1, -1, crowd);
      }
    }
  }

  std::vector<double> cx(B, 0.0), cy(B, 0.0), sz(B, 0.0), fw(B, 0.0);
  std::vector<bool> valid(B, false), via(B, false), absent(B, false);
  for (int i = 0; i < B; ++i) {
    if (pick[i] >= 0 && obs[i][pick[i]].face) {
      const Candidate& c = obs[i][pick[i]];
      cx[i] = c.cx;
      cy[i] = c.cy;
      sz[i] = c.h;
      fw[i] = c.w;
      valid[i] = true;
    }
  }
  // The head where only the body was seen: the subject's own (by
  // identity), or -- with no face in the frame at all -- the head nearest
  // where the subject is expected.
  const auto sz_seed = interp_gaps_seg(sz, valid, segs);
  const auto cx_seed = interp_gaps_seg(cx, valid, segs);
  const auto cy_seed = interp_gaps_seg(cy, valid, segs);
  for (int i = 0; i < B; ++i) {
    if (valid[i]) {
      continue;
    }
    const Candidate* hd = nullptr;
    if (by_id) {
      if (pick[i] >= 0 && obs[i][pick[i]].head) {
        hd = &obs[i][pick[i]];
      }
    } else {
      bool any_face = false;
      double best = 0;
      for (const auto& c : obs[i]) {
        any_face = any_face || c.face;
      }
      for (const auto& c : obs[i]) {
        if (any_face || !c.head) {
          continue;
        }
        const double d = (c.hx - cx_seed[i]) * (c.hx - cx_seed[i]) +
                         (c.hy - cy_seed[i]) * (c.hy - cy_seed[i]);
        if (hd == nullptr || d < best) {
          hd = &c;
          best = d;
        }
      }
    }
    if (hd != nullptr) {
      cx[i] = hd->hx;
      cy[i] = hd->hy;
      sz[i] = sz_seed[i];
      via[i] = true;
    }
  }
  // Shots the subject is never in (by identity: nothing of it there).
  if (p.drop_absent && by_id) {
    for (const auto& [a, b] : segs) {
      bool in = false;
      for (int i = a; i < b; ++i) {
        in = in || pick[i] >= 0;
      }
      for (int i = a; i < b && !in; ++i) {
        absent[i] = true;
      }
    }
  }

  std::vector<bool> known(B);
  for (int i = 0; i < B; ++i) {
    known[i] = valid[i] || via[i];
    out.seen += valid[i];
    out.via_head += via[i];
    out.filled += !known[i];
  }
  const auto raw_cx = interp_gaps_seg(cx, known, segs);
  const auto raw_cy = interp_gaps_seg(cy, known, segs);
  const auto raw_sz = interp_gaps_seg(sz, valid, segs);
  const auto raw_fw = interp_gaps_seg(fw, valid, segs);
  auto sm_fw = smooth_seg(raw_fw, p.size_smooth_window, p.method, segs);
  cx = smooth_seg(raw_cx, p.smooth_window, p.method, segs);
  cy = smooth_seg(raw_cy, p.smooth_window, p.method, segs);
  sz = smooth_seg(raw_sz, p.size_smooth_window, p.method, segs);
  if (p.size_of_clip && B > 0) {
    const double m = *std::max_element(sz.begin(), sz.end());
    std::fill(sz.begin(), sz.end(), m);
  }
  if (std::find(absent.begin(), absent.end(), true) != absent.end()) {
    std::vector<double> lsz, lfw;
    for (int i = 0; i < B; ++i) {
      if (!absent[i] && valid[i]) {
        lsz.push_back(sz[i]);
        lfw.push_back(sm_fw[i]);
      }
    }
    const double msz = lsz.empty() ? std::min(W, H) / 3.0 : median_of(lsz);
    const double mfw = lsz.empty() ? msz : median_of(lfw);
    for (int i = 0; i < B; ++i) {
      if (absent[i]) {
        cx[i] = W / 2.0;
        cy[i] = H / 2.0;
        sz[i] = msz;
        sm_fw[i] = mfw;
      }
    }
  }
  const auto jit = [](const std::vector<double>& v) {
    double s = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
      s += std::fabs(v[i] - v[i - 1]);
    }
    return v.size() > 1 ? s / (double)(v.size() - 1) : 0.0;
  };
  out.jitter_before = (jit(raw_cx) + jit(raw_cy)) / 2.0;
  out.jitter_after = (jit(cx) + jit(cy)) / 2.0;

  int cw = p.canvas_w, ch = p.canvas_h;
  if (p.canvas != Canvas::kManual && B > 0) {
    const double need =
        std::min(*std::max_element(sz.begin(), sz.end()) * p.crop_factor,
                 (double)H);
    int snapped = (int)(std::ceil(need / 32.0) * 32);
    if (p.canvas == Canvas::kAutoCapped768) {
      snapped = std::min(snapped, 768);
    }
    snapped = std::max(512, std::min(snapped, 1344));
    cw = ch = snapped;
  }
  out.canvas_w = cw;
  out.canvas_h = ch;

  // Absent frames dropped, but for enough to land on 17k + 5.
  std::vector<int> keep;
  for (int i = 0; i < B; ++i) {
    keep.push_back(i);
  }
  std::vector<int> present, spare;
  for (int i = 0; i < B; ++i) {
    (absent[i] ? spare : present).push_back(i);
  }
  if (!spare.empty() && present.size() >= 5) {
    std::size_t need = present.size();
    while (need % 17 != 5) {
      ++need;
    }
    const std::size_t pad = need - present.size();
    if (pad <= spare.size()) {
      keep = present;
      keep.insert(keep.end(), spare.begin(),
                  spare.begin() + (std::ptrdiff_t)pad);
      std::sort(keep.begin(), keep.end());
    }
  }

  const double aspect = cw / (double)ch;
  const auto weights = smooth_seg(
      [&] {
        std::vector<double> v(B);
        for (int i = 0; i < B; ++i) {
          v[i] = valid[i] ? 1.0 : 0.0;
        }
        return v;
      }(),
      std::max(9, p.smooth_window / 2), Smooth::kGaussian, segs);
  std::map<int, int> pos;
  for (int k = 0; k < (int)keep.size(); ++k) {
    const int i = keep[k];
    pos[i] = k;
    double bh = sz[i] * p.crop_factor;
    double bw = bh * aspect;
    if (bw > W) {
      bw = W;
      bh = W / aspect;
    }
    if (bh > H) {
      bh = H;
      bw = H * aspect;
    }
    const double x =
        std::min(std::max(cx[i] - bw / 2.0, 0.0), std::max(0.0, W - bw));
    const double y =
        std::min(std::max(cy[i] - bh / 2.0, 0.0), std::max(0.0, H - bh));
    const Box b{x, y, bw, bh};
    out.source.push_back(i);
    out.boxes.push_back(b);
    const double rw = sm_fw[i] / std::max(b.w, 1e-6) * cw;
    const double rh = sz[i] / std::max(b.h, 1e-6) * ch;
    // Where the face is in the crop. The reference centres it always,
    // which is wrong where the box was clamped at a frame's edge (a face
    // near the top: the rect, and the paste mask, fall below it); off the
    // edges the two are the same.
    const double ux = cx[i] - bw / 2.0, uy = cy[i] - bh / 2.0;
    const double ox = x == ux ? 0.0 : (cx[i] - (x + bw / 2.0)) / bw * cw;
    const double oy = y == uy ? 0.0 : (cy[i] - (y + bh / 2.0)) / bh * ch;
    out.face_rect.push_back({cw * 0.5 - 0.5 * rw + ox,
                             ch * 0.5 - 0.5 * rh + oy, rw, rh});
    out.weights.push_back(std::clamp(weights[i], 0.0, 1.0));
    out.detected.push_back(valid[i]);
    out.absent.push_back(absent[i]);
  }
  for (const auto& [a, b] : segs) {
    int lo = -1, hi = -1;
    for (int f = a; f < b; ++f) {
      const auto it = pos.find(f);
      if (it != pos.end()) {
        lo = lo < 0 ? it->second : std::min(lo, it->second);
        hi = std::max(hi, it->second);
      }
    }
    if (lo >= 0) {
      out.segments.emplace_back(lo, hi + 1);
    }
  }
  if (out.segments.empty()) {
    out.segments.emplace_back(0, (int)keep.size());
  }
  return out;
}

std::vector<double>
strength(const Plan& plan, const StrengthParams& p)
{
  const std::size_t n = plan.boxes.size();
  std::vector<double> out(n, 0.0);
  if (n == 0) {
    return out;
  }
  const double cf = plan.crop_factor > 0 ? plan.crop_factor : 3.0;
  std::vector<double> face(n);
  for (std::size_t k = 0; k < n; ++k) {
    face[k] = plan.boxes[k].h / cf;
  }
  double lo = p.face_px_small, hi = p.face_px_large;
  if (p.relative) {
    lo = *std::min_element(face.begin(), face.end());
    hi = *std::max_element(face.begin(), face.end());
  }
  for (std::size_t k = 0; k < n; ++k) {
    double t = hi - lo < 1e-6
                   ? 0.0
                   : std::clamp((face[k] - lo) / (hi - lo), 0.0, 1.0);
    t = std::pow(std::clamp(t, 0.0, 1.0), p.gamma);
    out[k] = p.small_face + (p.large_face - p.small_face) * t;
  }
  std::vector<std::pair<int, int>> segs;
  for (const auto& [a, b] : plan.segments) {
    if (a < (int)n) {
      segs.emplace_back(a, std::min(b, (int)n));
    }
  }
  if (segs.empty()) {
    segs.emplace_back(0, (int)n);
  }
  out = smooth_seg(out, p.smooth, Smooth::kGaussian, segs);
  for (std::size_t k = 0; k < n; ++k) {
    if (k < plan.absent.size() && plan.absent[k]) {
      out[k] = 0.0;
    }
    out[k] = std::clamp(out[k], 0.0, 1.0);
  }
  return out;
}

void
crop(const std::uint8_t* rgb, int w, int h, std::int64_t sc,
     std::int64_t sy, const Box& box, int cw, int ch, std::uint8_t* out)
{
  sample(rgb, w, h, sc, sy, box, cw, ch, out, nullptr);
}

void
crop_f32(const std::uint8_t* rgb, int w, int h, std::int64_t sc,
         std::int64_t sy, const Box& box, int cw, int ch, float* out)
{
  sample(rgb, w, h, sc, sy, box, cw, ch, nullptr, out);
}

}  // namespace face
}  // namespace vpipe
