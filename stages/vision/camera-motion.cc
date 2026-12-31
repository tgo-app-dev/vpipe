#include "stages/vision/camera-motion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace vpipe::shots {

namespace {

// The pyramid's levels, its window's half-width, the grid's points.
constexpr int kLevels = 3;
constexpr int kHalf = 3;           // a 7 x 7 window
constexpr int kGridX = 16;
constexpr int kGridY = 10;
constexpr int kIterations = 12;
// A point's texture at least: the structure tensor's smaller eigenvalue
// over its window (gradients of a 0..1 picture). A flat sky's ~0; a soft
// edge's 0.01 and up.
constexpr double kTexture = 0.0015;
// A track and its return may miss each other by this much (pixels).
constexpr double kRoundTrip = 0.5;
// A point fits the similarity within this much (pixels): Huber's knee.
constexpr double kFits = 1.0;
// A point that did not move: a third of a pixel at ~160 across.
constexpr double kStill = 0.35;

float
at(const Gray& g, int x, int y)
{
  x = std::clamp(x, 0, g.w - 1);
  y = std::clamp(y, 0, g.h - 1);
  return g.px[static_cast<std::size_t>(y) * g.w + x];
}

float
sample(const Gray& g, double x, double y)
{
  const double fx = std::floor(x);
  const double fy = std::floor(y);
  const int x0 = static_cast<int>(fx);
  const int y0 = static_cast<int>(fy);
  const auto ax = static_cast<float>(x - fx);
  const auto ay = static_cast<float>(y - fy);
  const float a = at(g, x0, y0);
  const float b = at(g, x0 + 1, y0);
  const float c = at(g, x0, y0 + 1);
  const float d = at(g, x0 + 1, y0 + 1);
  return (a + (b - a) * ax) + ((c + (d - c) * ax) - (a + (b - a) * ax)) * ay;
}

Gray
half(const Gray& g)
{
  Gray o;
  o.w = std::max(1, g.w / 2);
  o.h = std::max(1, g.h / 2);
  o.px.resize(static_cast<std::size_t>(o.w) * o.h);
  for (int y = 0; y < o.h; ++y) {
    for (int x = 0; x < o.w; ++x) {
      o.px[static_cast<std::size_t>(y) * o.w + x] =
          0.25F * (at(g, 2 * x, 2 * y) + at(g, 2 * x + 1, 2 * y) +
                   at(g, 2 * x, 2 * y + 1) + at(g, 2 * x + 1, 2 * y + 1));
    }
  }
  return o;
}

using Pyramid = std::array<Gray, kLevels>;

Pyramid
pyramid(const Gray& g)
{
  Pyramid p;
  p[0] = g;
  for (int l = 1; l < kLevels; ++l) {
    p[l] = half(p[l - 1]);
  }
  return p;
}

// The structure tensor's smaller eigenvalue over the window at (x, y).
double
texture(const Gray& g, int x, int y)
{
  double xx = 0, xy = 0, yy = 0;
  for (int j = -kHalf; j <= kHalf; ++j) {
    for (int i = -kHalf; i <= kHalf; ++i) {
      const double ix = 0.5 * (at(g, x + i + 1, y + j) -
                               at(g, x + i - 1, y + j));
      const double iy = 0.5 * (at(g, x + i, y + j + 1) -
                               at(g, x + i, y + j - 1));
      xx += ix * ix;
      xy += ix * iy;
      yy += iy * iy;
    }
  }
  const double tr = 0.5 * (xx + yy);
  const double det = xx * yy - xy * xy;
  return tr - std::sqrt(std::max(0.0, tr * tr - det));
}

// The point (x, y) of `a`'s level 0 tracked into `b`: its displacement,
// or false where it could not be followed.
bool
track(const Pyramid& a, const Pyramid& b, double x, double y, double& dx,
      double& dy)
{
  double gx = 0, gy = 0;  // the guess, in the level's pixels
  constexpr int kWin = (2 * kHalf + 1) * (2 * kHalf + 1);
  std::array<double, kWin> ia{}, ix{}, iy{};
  for (int l = kLevels - 1; l >= 0; --l) {
    const Gray& A = a[l];
    const Gray& B = b[l];
    const double s = 1.0 / static_cast<double>(1 << l);
    const double px = x * s;
    const double py = y * s;
    // The window in A, and its gradients: fixed while d moves.
    double xx = 0, xy = 0, yy = 0;
    int k = 0;
    for (int j = -kHalf; j <= kHalf; ++j) {
      for (int i = -kHalf; i <= kHalf; ++i, ++k) {
        const double qx = px + i;
        const double qy = py + j;
        ia[k] = sample(A, qx, qy);
        ix[k] = 0.5 * (sample(A, qx + 1, qy) - sample(A, qx - 1, qy));
        iy[k] = 0.5 * (sample(A, qx, qy + 1) - sample(A, qx, qy - 1));
        xx += ix[k] * ix[k];
        xy += ix[k] * iy[k];
        yy += iy[k] * iy[k];
      }
    }
    const double det = xx * yy - xy * xy;
    if (det < 1e-12) {
      return false;
    }
    for (int it = 0; it < kIterations; ++it) {
      double bx = 0, by = 0;
      k = 0;
      for (int j = -kHalf; j <= kHalf; ++j) {
        for (int i = -kHalf; i <= kHalf; ++i, ++k) {
          const double e = ia[k] - sample(B, px + i + gx, py + j + gy);
          bx += ix[k] * e;
          by += iy[k] * e;
        }
      }
      const double ux = (yy * bx - xy * by) / det;
      const double uy = (xx * by - xy * bx) / det;
      gx += ux;
      gy += uy;
      if (ux * ux + uy * uy < 1e-4) {
        break;
      }
    }
    if (!std::isfinite(gx) || !std::isfinite(gy)) {
      return false;
    }
    if (l > 0) {
      gx *= 2;
      gy *= 2;
    }
  }
  dx = gx;
  dy = gy;
  // Left the picture: nothing to follow there.
  return x + dx >= 0 && y + dy >= 0 && x + dx <= a[0].w - 1 &&
         y + dy <= a[0].h - 1;
}

struct Pair {
  double x, y;    // about the frame's middle
  double u, v;    // where it went, likewise
};

// Solves the 4 x 4 system m u = r in place (Gaussian elimination with
// pivoting); false where it is singular.
bool
solve4(std::array<std::array<double, 5>, 4>& m, std::array<double, 4>& u)
{
  for (int c = 0; c < 4; ++c) {
    int p = c;
    for (int r = c + 1; r < 4; ++r) {
      if (std::abs(m[r][c]) > std::abs(m[p][c])) {
        p = r;
      }
    }
    if (std::abs(m[p][c]) < 1e-12) {
      return false;
    }
    std::swap(m[c], m[p]);
    for (int r = 0; r < 4; ++r) {
      if (r == c) {
        continue;
      }
      const double f = m[r][c] / m[c][c];
      for (int k = c; k < 5; ++k) {
        m[r][k] -= f * m[c][k];
      }
    }
  }
  for (int c = 0; c < 4; ++c) {
    u[c] = m[c][4] / m[c][c];
  }
  return true;
}

// The similarity fitted to the pairs by weights `w`: {a, b, tx, ty}.
bool
fit(const std::vector<Pair>& ps, const std::vector<double>& w,
    std::array<double, 4>& s)
{
  std::array<std::array<double, 5>, 4> m{};
  for (std::size_t i = 0; i < ps.size(); ++i) {
    const Pair& p = ps[i];
    // Rows: [x, -y, 1, 0] -> u, [y, x, 0, 1] -> v.
    const std::array<std::array<double, 4>, 2> rows = {{
      {p.x, -p.y, 1, 0}, {p.y, p.x, 0, 1}}};
    const std::array<double, 2> rhs = {p.u, p.v};
    for (int r = 0; r < 2; ++r) {
      for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
          m[a][b] += w[i] * rows[r][a] * rows[r][b];
        }
        m[a][4] += w[i] * rows[r][a] * rhs[r];
      }
    }
  }
  return solve4(m, s);
}

// The similarity two pairs make exactly: false where the two points are
// one.
bool
through(const Pair& p, const Pair& q, std::array<double, 4>& s)
{
  // (a + ib)(z) + t = z': two equations in complex numbers.
  const double dx = q.x - p.x, dy = q.y - p.y;
  const double du = q.u - p.u, dv = q.v - p.v;
  const double n = dx * dx + dy * dy;
  if (n < 4.0) {
    return false;
  }
  s[0] = (du * dx + dv * dy) / n;
  s[1] = (dv * dx - du * dy) / n;
  s[2] = p.u - (s[0] * p.x - s[1] * p.y);
  s[3] = p.v - (s[1] * p.x + s[0] * p.y);
  return true;
}

double
miss(const Pair& p, const std::array<double, 4>& s)
{
  const double u = s[0] * p.x - s[1] * p.y + s[2];
  const double v = s[1] * p.x + s[0] * p.y + s[3];
  return std::hypot(u - p.u, v - p.v);
}

}

namespace {

// One line of `n` values made `m` (m <= n) by AREA: each output the mean
// of the input it covers, a partly covered input counted by its share --
// an integer box would sample unevenly and bend the geometry the flow
// measures.
void
shrink_line(const double* in, int n, double* out, int m)
{
  const double step = static_cast<double>(n) / m;
  for (int o = 0; o < m; ++o) {
    const double lo = o * step;
    const double hi = lo + step;
    double sum = 0;
    for (int i = static_cast<int>(lo); i < n && i < hi; ++i) {
      const double cover = std::min(hi, i + 1.0) - std::max(lo, double(i));
      sum += in[i] * cover;
    }
    out[o] = sum / step;
  }
}

}

Gray
gray_of(const std::uint8_t* rgb, int h, int w, int most)
{
  Gray g;
  if (rgb == nullptr || h <= 0 || w <= 0) {
    return g;
  }
  g.w = std::min(w, std::max(8, most));
  g.h = std::clamp(static_cast<int>(std::lround(
                       static_cast<double>(h) * g.w / w)), 1, h);
  const std::size_t plane = static_cast<std::size_t>(h) * w;
  // Grey rows, each shrunk across; then each column shrunk down.
  std::vector<double> line(static_cast<std::size_t>(w));
  std::vector<double> rows(static_cast<std::size_t>(h) * g.w);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * w + x;
      line[static_cast<std::size_t>(x)] =
          (0.2126 * rgb[i] + 0.7152 * rgb[plane + i] +
           0.0722 * rgb[2 * plane + i]) / 255.0;
    }
    shrink_line(line.data(), w, &rows[static_cast<std::size_t>(y) * g.w],
                g.w);
  }
  std::vector<double> col(static_cast<std::size_t>(h));
  std::vector<double> got(static_cast<std::size_t>(g.h));
  g.px.resize(static_cast<std::size_t>(g.w) * g.h);
  for (int x = 0; x < g.w; ++x) {
    for (int y = 0; y < h; ++y) {
      col[static_cast<std::size_t>(y)] =
          rows[static_cast<std::size_t>(y) * g.w + x];
    }
    shrink_line(col.data(), h, got.data(), g.h);
    for (int y = 0; y < g.h; ++y) {
      g.px[static_cast<std::size_t>(y) * g.w + x] =
          static_cast<float>(got[static_cast<std::size_t>(y)]);
    }
  }
  return g;
}

FrameMotion
estimate_motion(const Gray& from, const Gray& to,
                const std::vector<Box>& masked)
{
  FrameMotion m;
  m.width = from.w;
  m.height = from.h;
  if (from.w < 24 || from.h < 16 || from.w != to.w || from.h != to.h) {
    return m;
  }
  // Both frames stretched alike to a mean of 0.5 and a spread of 0.2: a
  // night scene's dark trees have texture to follow too, and the two
  // frames' brightness stays as it was between them (Lucas-Kanade's one
  // assumption).
  double sum = 0, sq = 0;
  for (const Gray* g : {&from, &to}) {
    for (float v : g->px) {
      sum += v;
      sq += static_cast<double>(v) * v;
    }
  }
  const double n = 2.0 * static_cast<double>(from.px.size());
  const double mean = sum / n;
  const double sd = std::sqrt(std::max(0.0, sq / n - mean * mean));
  const auto stretch = [&](const Gray& g) {
    Gray o = g;
    const double k = sd > 1e-3 ? 0.2 / sd : 1.0;
    for (float& v : o.px) {
      v = static_cast<float>(0.5 + (v - mean) * k);
    }
    return o;
  };
  const Gray fs = stretch(from);
  const Gray ts = stretch(to);
  const Pyramid a = pyramid(fs);
  const Pyramid b = pyramid(ts);
  const double cx = 0.5 * (from.w - 1);
  const double cy = 0.5 * (from.h - 1);
  const int margin = kHalf + 2;
  // A person's box, a little larger (their edges, their shadow): no
  // point of the camera's there -- unless a quarter of the grid is all
  // that is left outside them.
  const auto inside = [&](int x, int y) {
    const double u = static_cast<double>(x) / from.w;
    const double v = static_cast<double>(y) / from.h;
    for (const Box& b : masked) {
      const double px = 0.05 * (b.x2 - b.x1);
      const double py = 0.05 * (b.y2 - b.y1);
      if (u >= b.x1 - px && u <= b.x2 + px && v >= b.y1 - py &&
          v <= b.y2 + py) {
        return true;
      }
    }
    return false;
  };
  std::vector<Pair> ps;
  std::vector<bool> in_box;  // each pair's start inside a thing's box
  int asked = 0;
  for (int j = 0; j < kGridY; ++j) {
    for (int i = 0; i < kGridX; ++i) {
      const int x = margin + (from.w - 1 - 2 * margin) * i / (kGridX - 1);
      const int y = margin + (from.h - 1 - 2 * margin) * j / (kGridY - 1);
      ++asked;
      if (texture(fs, x, y) < kTexture) {
        continue;
      }
      double dx = 0, dy = 0;
      if (!track(a, b, x, y, dx, dy)) {
        continue;
      }
      // And back: a track that does not return to where it began
      // followed something else.
      double bx = 0, by = 0;
      if (!track(b, a, x + dx, y + dy, bx, by) ||
          std::hypot(dx + bx, dy + by) > kRoundTrip) {
        continue;
      }
      ps.push_back({x - cx, y - cy, x + dx - cx, y + dy - cy});
      in_box.push_back(!masked.empty() && inside(x, y));
    }
  }
  if (ps.size() < 8) {
    return m;
  }
  // What did not move at all, outside people: a camera held.
  {
    double lo = 1e9, hi = -1e9, nlo = 1e9, nhi = -1e9;
    for (std::size_t i = 0; i < ps.size(); ++i) {
      const auto& p = ps[i];
      const double d = std::hypot(p.u - p.x, p.v - p.y);
      if (in_box[i] || d > kFits) {
        continue;
      }
      ++m.near_points;
      nlo = std::min(nlo, p.x);
      nhi = std::max(nhi, p.x);
      if (d <= kStill) {
        ++m.still_points;
        lo = std::min(lo, p.x);
        hi = std::max(hi, p.x);
      }
    }
    m.still_spread = m.still_points > 1 ? (hi - lo) / from.w : 0.0;
    m.near_spread = m.near_points > 1 ? (nhi - nlo) / from.w : 0.0;
  }
  // RANSAC first: the camera's move is what most points agree on, and a
  // subject crossing the frame -- a third of its points, moving their own
  // way -- would pull a least-squares fit off. Pairs of points drawn by a
  // fixed sequence (the same frames, the same answer), the most inliers
  // within a pixel kept; then least squares on those, reweighted.
  const auto solve = [](const std::vector<Pair>& pts,
                        std::array<double, 4>& s) {
    s = {1, 0, 0, 0};
    std::uint32_t r = 0x9E3779B9U;
    const auto draw = [&r, n = pts.size()] {
      r = r * 1664525U + 1013904223U;
      return static_cast<std::size_t>((r >> 8) % n);
    };
    int best = -1;
    for (int t = 0; t < 96; ++t) {
      std::array<double, 4> c{};
      if (!through(pts[draw()], pts[draw()], c)) {
        continue;
      }
      int in = 0;
      for (const auto& p : pts) {
        in += miss(p, c) <= kFits ? 1 : 0;
      }
      if (in > best) {
        best = in;
        s = c;
      }
    }
    std::vector<double> w(pts.size(), 1.0);
    for (std::size_t i = 0; i < pts.size(); ++i) {
      w[i] = miss(pts[i], s) <= 2 * kFits ? 1.0 : 0.0;
    }
    if (!fit(pts, w, s)) {
      return false;
    }
    for (int it = 0; it < 3; ++it) {
      for (std::size_t i = 0; i < pts.size(); ++i) {
        // Huber's weights within two pixels; past them, none (at three a
        // subject moving a little apart pulled the fit halfway to it).
        const double e = miss(pts[i], s);
        w[i] = e <= kFits ? 1.0 : e <= 2 * kFits ? kFits / e : 0.0;
      }
      if (!fit(pts, w, s)) {
        return false;
      }
    }
    return true;
  };
  std::array<double, 4> s{};
  if (!solve(ps, s)) {
    return m;
  }
  // PEOPLE (things) left out only where the fit followed them: most of
  // what lies outside their boxes disagreeing with it -- a subject
  // filling the frame walks RANSAC with it. Else the fit on every point
  // stands: points on one side alone (a close subject masked) cannot
  // tell a zoom from a pan.
  if (!masked.empty()) {
    std::vector<Pair> out;
    int agree = 0;
    for (std::size_t i = 0; i < ps.size(); ++i) {
      if (!in_box[i]) {
        out.push_back(ps[i]);
        agree += miss(ps[i], s) <= kFits ? 1 : 0;
      }
    }
    std::array<double, 4> t{};
    if (out.size() >= 8 && 2 * agree < static_cast<int>(out.size()) &&
        solve(out, t)) {
      s = t;
      ps = std::move(out);
    }
  }
  int fits = 0;
  double all = 0;
  for (const auto& p : ps) {
    const double r = miss(p, s);
    fits += r <= kFits ? 1 : 0;
    all += std::min(r, 5.0);
  }
  m.tracked = static_cast<double>(fits) / asked;
  m.residual = all / static_cast<double>(ps.size());
  // A fit most points disagree with is not the camera's.
  if (fits < 8 || fits * 10 < static_cast<int>(ps.size()) * 4) {
    return m;
  }
  m.valid = true;
  m.scale = std::hypot(s[0], s[1]);
  m.roll = std::atan2(s[1], s[0]);
  m.tx = s[2];
  m.ty = s[3];
  // Parallax: how far the points spread along the camera's way -- each
  // point's own translation (its flow less the fit's turn and scale)
  // against the fit's, its spread a pixel of it. (Not the residual's
  // size: noise and a subject moving count there too.)
  const double t = std::hypot(m.tx, m.ty);
  if (t >= 1.0) {
    const double ux = m.tx / t, uy = m.ty / t;
    std::vector<double> along;
    for (const auto& p : ps) {
      if (miss(p, s) > 3 * kFits + 0.5 * t) {
        continue;  // a thing moving its own way
      }
      const double fx = p.u - (s[0] * p.x - s[1] * p.y);
      const double fy = p.v - (s[1] * p.x + s[0] * p.y);
      along.push_back(fx * ux + fy * uy);
    }
    if (along.size() >= 8) {
      std::ranges::sort(along);
      const auto q = [&](double f) {
        return along[static_cast<std::size_t>(
            f * static_cast<double>(along.size() - 1))];
      };
      // The middle half: a subject of a quarter of the points moves it not.
      m.parallax = (q(0.75) - q(0.25)) / t;
    }
  }
  return m;
}

bool
camera_held(const FrameMotion& m, bool seconds)
{
  // Twelve of the grid's 160 points (a real move left six at most on the
  // clips measured), across 40% of the frame (not one thing the camera
  // follows).
  return seconds ? m.near_points >= 12 && m.near_spread >= 0.4
                 : m.still_points >= 12 && m.still_spread >= 0.4;
}

bool
camera_moving(const FrameMotion& m)
{
  if (!m.valid || m.width <= 0 || m.height <= 0) {
    return false;
  }
  constexpr double k = 0.003;
  return std::abs(m.tx) / m.width > k || std::abs(m.ty) / m.height > k ||
         std::abs(std::log(m.scale)) > k || std::abs(m.roll) > k;
}

ShotMotion
shot_motion(const std::vector<FrameMotion>& frames, double fps)
{
  ShotMotion s;
  if (frames.empty()) {
    return s;
  }
  std::vector<double> xs, ys;
  double local = 0;
  double pw = 0, pv = 0;
  for (const auto& f : frames) {
    if (!f.valid) {
      continue;
    }
    if (f.parallax >= 0) {
      const double t = std::hypot(f.tx, f.ty);
      pw += t;
      pv += t * f.parallax;
    }
    const double x = -f.tx / f.width;
    const double y = f.ty / f.height;
    s.pan += x;
    s.tilt += y;
    s.zoom += std::log(f.scale);
    s.roll -= f.roll * 180.0 / std::numbers::pi;
    local += f.residual / f.width;
    xs.push_back(x);
    ys.push_back(y);
  }
  const auto n = static_cast<double>(xs.size());
  s.measured = n / static_cast<double>(frames.size());
  s.parallax = pw > 0 ? pv / pw : -1;
  s.seconds = fps > 0 ? static_cast<double>(frames.size()) / fps : 0;
  if (xs.empty()) {
    s.words = camera_words(s);
    return s;
  }
  // Frames not measured moved as the rest did: the sums scaled to the
  // whole shot where most of it was measured.
  if (s.measured >= 0.5 && s.measured < 1) {
    const double k = 1.0 / s.measured;
    s.pan *= k;
    s.tilt *= k;
    s.zoom *= k;
    s.roll *= k;
  }
  s.local = local / n;
  // The wobble: each frame's step against the mean of the nine about it.
  double wob = 0;
  const std::ptrdiff_t m = static_cast<std::ptrdiff_t>(xs.size());
  for (std::ptrdiff_t i = 0; i < m; ++i) {
    const std::ptrdiff_t lo = std::max<std::ptrdiff_t>(0, i - 4);
    const std::ptrdiff_t hi = std::min<std::ptrdiff_t>(m - 1, i + 4);
    double mx = 0, my = 0;
    for (auto k = lo; k <= hi; ++k) {
      mx += xs[static_cast<std::size_t>(k)];
      my += ys[static_cast<std::size_t>(k)];
    }
    const auto c = static_cast<double>(hi - lo + 1);
    const double ex = xs[static_cast<std::size_t>(i)] - mx / c;
    const double ey = ys[static_cast<std::size_t>(i)] - my / c;
    wob += ex * ex + ey * ey;
  }
  s.shake = std::sqrt(wob / n);
  s.words = camera_words(s);
  return s;
}

std::vector<std::string>
camera_words(const ShotMotion& s)
{
  // How far a move goes before it is told: an eighth of the frame panned,
  // a tenth tilted, 6% zoomed (rolled: below).
  constexpr double kPan = 0.12;
  constexpr double kTilt = 0.10;
  const double kZoom = std::log(1.06);
  // Rolled: ten degrees (rare, and a big subject turning in a tracking
  // shot fits as a little of it).
  constexpr double kRoll = 10.0;
  // Handheld: a wobble of a quarter of a percent of the width a frame.
  constexpr double kShake = 0.0025;
  // Parallax beside a push: the residual of a dolly's (a zoom's is ~0).
  constexpr double kParallax = 0.004;
  // ...beside a pan or a tilt: the points' spread a pixel of it -- a
  // truck's, a pedestal's.
  constexpr double kMoving = 0.25;
  const bool through = s.parallax >= kMoving;
  std::vector<std::pair<double, std::string>> moves;
  if (std::abs(s.pan) >= kPan) {
    moves.emplace_back(std::abs(s.pan) / kPan,
                       s.pan > 0 ? (through ? "truck right" : "pan right")
                                 : (through ? "truck left" : "pan left"));
  }
  if (std::abs(s.tilt) >= kTilt) {
    moves.emplace_back(std::abs(s.tilt) / kTilt,
                       s.tilt > 0 ? (through ? "pedestal up" : "tilt up")
                                  : (through ? "pedestal down"
                                             : "tilt down"));
  }
  if (std::abs(s.zoom) >= kZoom) {
    const bool dolly = s.local >= kParallax;
    moves.emplace_back(std::abs(s.zoom) / kZoom,
                       s.zoom > 0 ? (dolly ? "dolly in" : "zoom in")
                                  : (dolly ? "dolly out" : "zoom out"));
  }
  if (std::abs(s.roll) >= kRoll) {
    moves.emplace_back(std::abs(s.roll) / kRoll,
                       s.roll > 0 ? "roll right" : "roll left");
  }
  std::ranges::stable_sort(moves, [](const auto& a, const auto& b) {
    return a.first > b.first;
  });
  std::vector<std::string> out;
  for (auto& m : moves) {
    out.push_back(std::move(m.second));
  }
  if (s.shake >= kShake) {
    out.emplace_back("handheld");
  }
  if (out.empty() && s.measured > 0) {
    out.emplace_back("static");
  }
  return out;
}

std::vector<CameraPhase>
camera_phases(const std::vector<FrameMotion>& frames, double fps)
{
  std::vector<CameraPhase> out;
  const int n = static_cast<int>(frames.size());
  if (n == 0) {
    return out;
  }
  const double rate = fps > 0 ? fps : 24;
  // Each frame's way, from its moves smoothed over the nine about it: a
  // move is under way at an eighth of the frame panned in two seconds (a
  // tenth tilted, 6% zoomed) -- the words' own amounts, as speeds.
  std::vector<std::array<double, 3>> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const auto& f = frames[static_cast<std::size_t>(i)];
    if (f.valid && f.width > 0 && f.height > 0) {
      v[static_cast<std::size_t>(i)] = {-f.tx / f.width, f.ty / f.height,
                                        std::log(f.scale)};
    }
  }
  const std::array<double, 3> speed = {0.12 / (2 * rate),
                                       0.10 / (2 * rate),
                                       std::log(1.06) / (2 * rate)};
  std::vector<int> way(static_cast<std::size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    std::array<double, 3> m{};
    int c = 0;
    for (int k = std::max(0, i - 4); k <= std::min(n - 1, i + 4); ++k) {
      for (int a = 0; a < 3; ++a) {
        m[a] += v[static_cast<std::size_t>(k)][a];
      }
      ++c;
    }
    double most = 1.0;
    for (int a = 0; a < 3; ++a) {
      const double r = std::abs(m[a] / c) / speed[a];
      if (r >= most) {
        most = r;
        way[static_cast<std::size_t>(i)] = (a + 1) * (m[a] > 0 ? 1 : -1);
      }
    }
  }
  // Runs of one way; a run under half a second joins the one before it
  // (the first, the one after).
  struct Run {
    int first, last, way;
  };
  std::vector<Run> runs;
  for (int i = 0; i < n; ++i) {
    const int w = way[static_cast<std::size_t>(i)];
    if (runs.empty() || runs.back().way != w) {
      runs.push_back({i, i, w});
    } else {
      runs.back().last = i;
    }
  }
  const int shortest = std::max(6, static_cast<int>(std::lround(rate / 2)));
  for (bool again = true; again && runs.size() > 1;) {
    again = false;
    for (std::size_t k = 0; k < runs.size(); ++k) {
      if (runs[k].last - runs[k].first + 1 >= shortest) {
        continue;
      }
      if (k > 0) {
        runs[k - 1].last = runs[k].last;
      } else {
        runs[k + 1].first = runs[k].first;
      }
      runs.erase(runs.begin() + static_cast<std::ptrdiff_t>(k));
      // Neighbours of one way now: one run.
      for (std::size_t j = 1; j < runs.size();) {
        if (runs[j].way == runs[j - 1].way) {
          runs[j - 1].last = runs[j].last;
          runs.erase(runs.begin() + static_cast<std::ptrdiff_t>(j));
        } else {
          ++j;
        }
      }
      again = true;
      break;
    }
  }
  for (const Run& r : runs) {
    const std::vector<FrameMotion> part(
        frames.begin() + r.first, frames.begin() + r.last + 1);
    CameraPhase p;
    p.first = r.first;
    p.last = r.last;
    p.motion = shot_motion(part, fps);
    // A run's moves short of the words' amounts are its way's, told.
    if (r.way != 0 && (p.motion.words.empty() ||
                       p.motion.words.front() == "static" ||
                       p.motion.words.front() == "handheld")) {
      const bool through = p.motion.parallax >= 0.25;
      const char* names[3][2] = {
          {through ? "truck left" : "pan left",
           through ? "truck right" : "pan right"},
          {through ? "pedestal down" : "tilt down",
           through ? "pedestal up" : "tilt up"},
          {"zoom out", "zoom in"}};
      const int a = std::abs(r.way) - 1;
      p.motion.words.insert(p.motion.words.begin(),
                            names[a][r.way > 0 ? 1 : 0]);
      std::erase(p.motion.words, std::string("static"));
    }
    if (!out.empty() && out.back().motion.words == p.motion.words) {
      out.back().last = p.last;
      continue;
    }
    out.push_back(std::move(p));
  }
  return out;
}

}
