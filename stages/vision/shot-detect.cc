#include "stages/vision/shot-detect.h"

#include "stages/vision/camera-motion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace vpipe::shots {

namespace {

// How close a cut's frame-after-next must come back to the frame before
// it to be a flash: a fraction of the cut's own step.
constexpr double kBack = 0.35;
// A dissolve's middle as a blend of its ends: what the blend leaves
// unexplained (RMS over the grid) at most, a share of the ends' own
// difference; and the blend's weight within these bounds.
constexpr double kBlendMiss = 0.3;
constexpr double kBlendLo = 0.1;
constexpr double kBlendHi = 0.9;
// A frame this dark (or this bright) on the way: through black, a fade.
constexpr double kBlack = 0.03;
constexpr double kWhite = 0.97;
// No one step of a gradual change this share of the whole or more.
constexpr double kSpread = 0.5;
// The change around a window counted as at least this (a still shot's
// is ~0: any change would be local to it).
constexpr double kQuiet = 0.01;

// The middle frame of a window as a blend of `a` and `b`: true where it
// is one.
bool
blended(const FrameSignature& a, const FrameSignature& m,
        const FrameSignature& b)
{
  double ab = 0, am = 0, all = 0;
  for (std::size_t c = 0; c < a.luma.size(); ++c) {
    const double d = a.luma[c] - b.luma[c];
    ab += d * d;
    am += (a.luma[c] - m.luma[c]) * d;
  }
  if (ab < 1e-9) {
    return false;
  }
  // m = a - k (a - b): k the share of the way from a to b.
  const double k = am / ab;
  if (k < kBlendLo || k > kBlendHi) {
    return false;
  }
  for (std::size_t c = 0; c < a.luma.size(); ++c) {
    const double e = m.luma[c] - (a.luma[c] - k * (a.luma[c] - b.luma[c]));
    all += e * e;
  }
  return std::sqrt(all) <= kBlendMiss * std::sqrt(ab);
}

// `b` is `a` brighter or darker -- its grid `a`'s times a gain other than
// 1, little else changed: a step of a fade, not a cut.
bool
scaled(const FrameSignature& a, const FrameSignature& b)
{
  double aa = 0, ab = 0, diff = 0;
  for (std::size_t c = 0; c < a.luma.size(); ++c) {
    aa += a.luma[c] * a.luma[c];
    ab += a.luma[c] * b.luma[c];
    const double d = a.luma[c] - b.luma[c];
    diff += d * d;
  }
  if (aa < 1e-6 || diff < 1e-9) {
    return false;
  }
  // A grid of one grey cannot tell a gain from another picture: a cut to
  // white stays a cut.
  double mean = 0, var = 0;
  for (float v : a.luma) {
    mean += v;
  }
  mean /= static_cast<double>(a.luma.size());
  for (float v : a.luma) {
    var += (v - mean) * (v - mean);
  }
  // (Relative: a dim picture's spread is as dim.)
  if (mean < 1e-3 ||
      std::sqrt(var / static_cast<double>(a.luma.size())) < 0.05 * mean) {
    return false;
  }
  const double k = ab / aa;
  if (std::abs(k - 1) < 0.03) {
    return false;
  }
  double miss = 0;
  for (std::size_t c = 0; c < a.luma.size(); ++c) {
    const double e = b.luma[c] - k * a.luma[c];
    miss += e * e;
  }
  return miss <= 0.04 * diff;
}

}

const char*
kind_name(ShotBoundary::Kind k)
{
  switch (k) {
    case ShotBoundary::Kind::Cut: return "cut";
    case ShotBoundary::Kind::Dissolve: return "dissolve";
    case ShotBoundary::Kind::Fade: return "fade";
    case ShotBoundary::Kind::Wipe: return "wipe";
    case ShotBoundary::Kind::Whip: return "whip pan";
  }
  return "cut";
}

double
sharpness(const Gray& g)
{
  if (g.w < 3 || g.h < 3) {
    return 0;
  }
  // Its gradients against its own contrast: a fade or a darker frame
  // dims both alike; a blur takes the fine detail and leaves the broad.
  double sum = 0, mean = 0, sq = 0;
  for (float v : g.px) {
    mean += v;
    sq += static_cast<double>(v) * v;
  }
  const double n = static_cast<double>(g.px.size());
  mean /= n;
  const double sd = std::sqrt(std::max(0.0, sq / n - mean * mean));
  if (sd < 0.01) {
    return -1;  // a flat picture: nothing to tell
  }
  // Across and down apart, the weaker kept: a fast move smears one way
  // only, the other keeping its detail.
  double sx = 0, sy = 0;
  for (int y = 1; y < g.h - 1; ++y) {
    for (int x = 1; x < g.w - 1; ++x) {
      const auto i = static_cast<std::size_t>(y) * g.w + x;
      sx += std::abs(g.px[i + 1] - g.px[i - 1]);
      sy += std::abs(g.px[i + g.w] - g.px[i - g.w]);
    }
  }
  sum = std::min(sx, sy);
  return sum / (static_cast<double>(g.w - 2) * (g.h - 2)) / sd;
}

FrameCue
frame_cue(const FrameMotion& m, const Gray& g)
{
  FrameCue c;
  c.moving = camera_moving(m);
  c.speed = m.valid && m.width > 0 ? std::hypot(m.tx, m.ty) / m.width : -1;
  c.sharp = sharpness(g);
  return c;
}

double
brightness(const FrameSignature& s)
{
  double sum = 0;
  for (float v : s.luma) {
    sum += v;
  }
  return sum / static_cast<double>(s.luma.size());
}

const ShotDetector::Frame&
ShotDetector::at_(std::int64_t i) const
{
  return _frames[static_cast<std::size_t>(i - _base)];
}

double
ShotDetector::level_() const
{
  if (_steps.empty()) {
    return 0;
  }
  std::vector<double> v(_steps.begin(), _steps.end());
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

std::optional<ShotDetector::Gradual>
ShotDetector::window_(std::int64_t c, std::int64_t last) const
{
  std::optional<Gradual> best;
  for (const int h : kHalves) {
    const std::int64_t a = c - h;
    const std::int64_t b = c + h;
    if (a < _base || b > last) {
      continue;
    }
    const double apart = distance(at_(a).sig, at_(b).sig);
    if (apart < _p.gradual) {
      continue;
    }
    // Spread: no step of it a cut's.
    double most = 0;
    int moving = 0;
    for (std::int64_t i = a + 1; i <= b; ++i) {
      most = std::max(most, at_(i).step);
      moving += at_(i).moving ? 1 : 0;
    }
    if (most >= kSpread * apart || 2 * moving > b - a) {
      continue;
    }
    // Local: as many frames before it and after it changed far less.
    double around = kQuiet;
    const std::int64_t lo = std::max(_base, a - 2 * h);
    if (lo < a) {
      around = std::max(around, distance(at_(lo).sig, at_(a).sig));
    }
    const std::int64_t hi = std::min(last, b + 2 * h);
    if (hi > b) {
      around = std::max(around, distance(at_(b).sig, at_(hi).sig));
    }
    if (apart < _p.local * around) {
      continue;
    }
    // (Through black or white it is no blend: a dip's, found apart.)
    ShotBoundary::Kind kind = ShotBoundary::Kind::Dissolve;
    std::int64_t from = a, to = b + 1, mid = c;
    if (!blended(at_(a).sig, at_(c).sig, at_(b).sig)) {
      if (!wiped_(a, b, &from, &to)) {
        continue;
      }
      // Its own span, from its cells' steps -- whatever window saw it.
      kind = ShotBoundary::Kind::Wipe;
      mid = (from + to) / 2;
    }
    const double score = apart / around;
    if (!best || score > best->score) {
      Gradual g;
      g.b.kind = kind;
      g.b.frame = mid;
      g.b.from = from;
      g.b.to = to;
      g.b.strength = apart;
      g.score = score;
      best = g;
    }
  }
  return best;
}

void
ShotDetector::found_(std::optional<Gradual> g)
{
  if (!g) {
    return;
  }
  // Overlapping the best so far: one transition, the most local window.
  if (_gradual && g->b.from < _gradual->b.to) {
    if (g->score > _gradual->score) {
      _gradual = g;
    }
    return;
  }
  settle_gradual_();
  _gradual = g;
}

void
ShotDetector::settle_gradual_()
{
  if (!_gradual) {
    return;
  }
  const ShotBoundary b = _gradual->b;
  _gradual.reset();
  // A cut inside it is the transition: a gradual window across a cut is
  // the cut seen from afar.
  for (const auto& q : _queue) {
    if (q.kind == ShotBoundary::Kind::Cut && q.frame >= b.from &&
        q.frame < b.to) {
      return;
    }
  }
  _queue.push_back(b);
}

void
ShotDetector::release_(std::vector<ShotBoundary>& out, std::int64_t upto)
{
  std::ranges::stable_sort(_queue, {}, &ShotBoundary::frame);
  // A dip's ramps are its: another boundary on them is the same one.
  const auto in_dip = [&](const ShotBoundary& b) {
    return std::ranges::any_of(_queue, [&](const ShotBoundary& f) {
      return &f != &b && f.strength < 0 &&
             (f.kind == ShotBoundary::Kind::Fade ||
              f.kind == ShotBoundary::Kind::Whip) &&
             b.frame >= f.from && b.frame < f.to;
    });
  };
  std::size_t k = 0;
  for (; k < _queue.size() && _queue[k].frame <= upto; ++k) {
    const ShotBoundary& b = _queue[k];
    if (b.frame - _boundary < _p.min_shot || in_dip(b)) {
      continue;
    }
    _boundary = b.frame;
    out.push_back(b);
  }
  _queue.erase(_queue.begin(),
               _queue.begin() + static_cast<std::ptrdiff_t>(k));
}

void
ShotDetector::dip_(const FrameSignature& after)
{
  if (!_dip) {
    return;
  }
  const Dip d = std::move(*_dip);
  _dip.reset();
  // The same picture either side: a flash, a frame of black -- no shot.
  if (distance(d.before, after) < _p.gradual) {
    return;
  }
  ShotBoundary b;
  b.kind = ShotBoundary::Kind::Fade;
  b.frame = (d.from + d.to + 1) / 2;
  b.from = std::max<std::int64_t>(0, d.from - _p.ramp);
  b.to = d.to + 1 + _p.ramp;
  b.strength = -1;  // a dip's (no window's distance)
  _queue.push_back(b);
}

bool
ShotDetector::wiped_(std::int64_t a, std::int64_t b, std::int64_t* from,
                     std::int64_t* to) const
{
  constexpr int W = FrameSignature::kGridW;
  constexpr int H = FrameSignature::kGridH;
  const auto& A = at_(a).sig.luma;
  const auto& B = at_(b).sig.luma;
  // Each cell that differs between the ends: the frame of its one step.
  std::vector<std::array<double, 3>> cells;  // x, y, t
  int contrasted = 0;
  for (int c = 0; c < W * H; ++c) {
    const double d = B[c] - A[c];
    if (std::abs(d) < 0.06) {
      continue;
    }
    ++contrasted;
    std::int64_t t = -1;
    double most = 0;
    for (std::int64_t i = a + 1; i <= b; ++i) {
      const double s = std::abs(at_(i).sig.luma[c] -
                                at_(i - 1).sig.luma[c]);
      if (s > most) {
        most = s;
        t = i;
      }
    }
    // One step, from the first picture's value to the second's.
    if (t < 0 ||
        std::abs(at_(t - 1).sig.luma[c] - A[c]) > 0.3 * std::abs(d) ||
        std::abs(at_(t).sig.luma[c] - B[c]) > 0.3 * std::abs(d)) {
      continue;
    }
    cells.push_back({static_cast<double>(c % W),
                     static_cast<double>(c / W), static_cast<double>(t)});
  }
  if (cells.size() < 12 ||
      10 * cells.size() < 6 * static_cast<std::size_t>(contrasted)) {
    return false;
  }
  double lo = 1e18, hi = -1e18;
  for (const auto& e : cells) {
    lo = std::min(lo, e[2]);
    hi = std::max(hi, e[2]);
  }
  if (hi - lo < 3) {
    return false;  // all at once: a cut's
  }
  *from = static_cast<std::int64_t>(lo) - 1;
  *to = static_cast<std::int64_t>(hi) + 1;
  // The steps' frames against a line across the frame.
  const auto r_of = [&](double kx, double ky) {
    double mx = 0, mt = 0;
    for (const auto& e : cells) {
      mx += kx * e[0] + ky * e[1];
      mt += e[2];
    }
    const double n = static_cast<double>(cells.size());
    mx /= n;
    mt /= n;
    double sxt = 0, sxx = 0, stt = 0;
    for (const auto& e : cells) {
      const double x = kx * e[0] + ky * e[1] - mx;
      const double t = e[2] - mt;
      sxt += x * t;
      sxx += x * x;
      stt += t * t;
    }
    return sxx < 1e-9 || stt < 1e-9 ? 0.0 : sxt / std::sqrt(sxx * stt);
  };
  double r = 0;
  for (const auto& [kx, ky] : {std::pair{1.0, 0.0}, std::pair{0.0, 1.0},
                               std::pair{1.0, 1.0}, std::pair{1.0, -1.0}}) {
    r = std::max(r, std::abs(r_of(kx, ky)));
  }
  return r >= 0.85;
}

bool
ShotDetector::whippy_(const FrameCue& cue) const
{
  if (cue.sharp < 0 || _sharps.size() < 5) {
    return false;
  }
  std::vector<double> v(_sharps.begin(), _sharps.end());
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  const double shot = v[v.size() / 2];
  // Begun crossed fast (or past the flow's reach); gone on while blurred:
  // a smear the flow cannot follow reads as any speed.
  return shot > 1e-4 && cue.sharp < _p.blur * shot &&
         (_whip_from >= 0 || cue.speed < 0 || cue.speed >= _p.whip);
}

void
ShotDetector::whip_(std::int64_t i)
{
  if (!_whip) {
    return;
  }
  Dip d = std::move(*_whip);
  _whip.reset();
  // Its blur judged from the first shot's side; on the second's, as
  // blurred against the picture after it (another picture, another
  // sharpness): the burst reaches as far as that.
  const Frame& after = at_(i);
  while (d.to + 1 < i && d.to - d.from < 16 && after.sharp > 0 &&
         at_(d.to + 1).sharp >= 0 &&
         at_(d.to + 1).sharp < _p.blur * after.sharp) {
    ++d.to;
  }
  if (distance(d.before, after.sig) < _p.gradual) {
    return;  // the same picture either side: a fast move within a shot
  }
  ShotBoundary b;
  b.kind = ShotBoundary::Kind::Whip;
  b.frame = (d.from + d.to + 1) / 2;
  b.from = d.from;
  b.to = d.to + 1;
  b.strength = -1;
  _queue.push_back(b);
}

std::vector<ShotBoundary>
ShotDetector::next(const FrameSignature& sig, bool moving)
{
  FrameCue cue;
  cue.moving = moving;
  return next(sig, cue);
}

std::vector<ShotBoundary>
ShotDetector::next(const FrameSignature& sig, const FrameCue& cue)
{
  std::vector<ShotBoundary> out;
  const std::int64_t i = _n++;
  Frame f;
  f.sig = sig;
  f.moving = cue.moving;
  f.sharp = cue.sharp;
  f.bright = brightness(sig);
  if (!_frames.empty()) {
    f.step = distance(_frames.back().sig, sig);
  }
  _last = f.step;
  const FrameSignature* prev = _frames.empty() ? nullptr
                                               : &_frames.back().sig;
  // A cut waiting to be made sure of: undone if the picture came back --
  // and the step back is no cut either.
  bool back = false;
  if (_pending) {
    _pending->after = std::min(_pending->after, f.step);
    if (distance(_pending->before, sig) < kBack * _pending->step) {
      _pending.reset();
      back = true;
    } else if (i - _pending->frame >= _p.flash &&
               _pending->after >= _p.settle * _pending->step) {
      // Still changing as fast: a gradual change begun, the windows'.
      _changing = _p.settle * _pending->step;
      _pending.reset();
    } else if (i - _pending->frame >= _p.flash) {
      ShotBoundary b;
      b.kind = ShotBoundary::Kind::Cut;
      b.frame = _pending->frame;
      b.from = b.frame;
      b.to = b.frame + 1;
      b.strength = _pending->step;
      _pending.reset();
      _queue.push_back(b);
      _last_cut = b.frame;
      _steps.clear();
    }
  }
  if (prev) {
    const double d = f.step;
    // A gradual change going on: its steps none of them a cut.
    if (_changing > 0 && d < _changing) {
      _changing = 0;
    }
    // Brighter or darker alone is a fade's step, however large.
    const bool cut = !back && _changing == 0 && !scaled(*prev, sig) &&
                     d >= _p.hard &&
                     (_steps.size() < 5 || d >= _p.ratio * level_());
    if (cut) {
      if (!_pending) {
        _pending = Pending{i, *prev, d, 1e9};
      }
    } else {
      _steps.push_back(d);
      while (static_cast<int>(_steps.size()) > _p.window) {
        _steps.pop_front();
      }
    }
  }
  _frames.push_back(f);
  // A dip: a run of near-black (or near-white) frames, over once a frame
  // is a picture again -- judged against the picture before it once the
  // picture after its ramp is in.
  if (_dip && i >= _dip->to + _p.ramp) {
    dip_(sig);
  }
  if (f.bright <= kBlack || f.bright >= kWhite) {
    if (_black_from < 0) {
      _black_from = i;
    }
    _black_to = i;
  } else if (_black_from >= 0) {
    if (_black_from > 0 && !_dip) {
      const std::int64_t at = std::max({_base, _black_from - _p.ramp,
                                        _last_cut});
      _dip = Dip{_black_from, _black_to, at_(at).sig};
    }
    _black_from = _black_to = -1;
  }
  // A whip pan: blurred frames crossed fast; judged against the picture
  // before it once the third frame after it is in.
  constexpr int kWhipAfter = 3;
  constexpr int kWhipJudged = 8;
  if (_whip && i >= _whip->to + kWhipJudged) {
    whip_(i);
  }
  if (whippy_(cue)) {
    if (_whip_from < 0) {
      _whip_from = i;
    }
    _whip_to = i;
  } else {
    if (_whip_from >= 0) {
      const std::int64_t len = _whip_to - _whip_from + 1;
      if (len >= 2 && len <= 16 && !_whip) {
        const std::int64_t at = std::max({_base, _whip_from - kWhipAfter,
                                          _last_cut});
        _whip = Dip{_whip_from, _whip_to, at_(at).sig};
      }
      _whip_from = _whip_to = -1;
    }
    if (cue.sharp >= 0) {
      _sharps.push_back(cue.sharp);
      while (static_cast<int>(_sharps.size()) > _p.window) {
        _sharps.pop_front();
      }
    }
  }
  // The gradual windows centred where every half's look-ahead is known.
  constexpr std::int64_t kAhead = 3 * kMostHalf;
  for (; _centre <= i - kAhead; ++_centre) {
    found_(window_(_centre, i));
  }
  // What lies before the oldest window still to be tried is settled.
  if (_gradual && _gradual->b.to <= _centre - kMostHalf) {
    settle_gradual_();
  }
  release_(out, std::min<std::int64_t>(_centre - 2 * kMostHalf,
                                       i - _p.flash - 1));
  while (static_cast<std::int64_t>(_frames.size()) > 6 * kMostHalf + 2) {
    _frames.pop_front();
    ++_base;
  }
  return out;
}

std::vector<ShotBoundary>
ShotDetector::finish()
{
  std::vector<ShotBoundary> out;
  // A cut at the very end, not made sure of: a last frame unlike the
  // rest is a glitch more often than a shot.
  _pending.reset();
  if (_dip && !_frames.empty()) {
    dip_(_frames.back().sig);
  }
  if (_whip && !_frames.empty()) {
    whip_(_n - 1);
  }
  const std::int64_t last = _n - 1;
  for (; _centre <= last; ++_centre) {
    found_(window_(_centre, last));
  }
  settle_gradual_();
  release_(out, _n);
  return out;
}

}
