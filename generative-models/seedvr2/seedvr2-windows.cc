#include "generative-models/seedvr2/seedvr2-windows.h"

#include <algorithm>
#include <climits>
#include <cmath>

namespace vpipe {
namespace genai {
namespace seedvr2 {

namespace {

constexpr double kRefArea = 45.0 * 80.0;
constexpr int kMaxTemporal = 30;

int
ceil_div_d(double a, double b)
{
  return (int)std::ceil(a / b);
}

// Python's round(): half to even (std::nearbyint under the default
// FE_TONEAREST).
int
py_round(double v)
{
  return (int)std::nearbyint(v);
}

struct Sizes {
  int wt, wh, ww;
};

Sizes
window_sizes(int t, int h, int w, int nt, int nh, int nw)
{
  const double s = std::sqrt(kRefArea / ((double)h * (double)w));
  const int rh = py_round((double)h * s), rw = py_round((double)w * s);
  Sizes z;
  z.wh = ceil_div_d(rh, nh);
  z.ww = ceil_div_d(rw, nw);
  z.wt = ceil_div_d(std::min(t, kMaxTemporal), nt);
  return z;
}

}  // namespace

std::vector<Window>
plain_windows(int t, int h, int w, int nt, int nh, int nw)
{
  const Sizes z = window_sizes(t, h, w, nt, nh, nw);
  const int ct = ceil_div_d(t, z.wt), ch = ceil_div_d(h, z.wh),
            cw = ceil_div_d(w, z.ww);
  std::vector<Window> out;
  for (int iw = 0; iw < cw; ++iw) {
    const int w0 = iw * z.ww, w1 = std::min((iw + 1) * z.ww, w);
    if (!(w1 > w0)) { continue; }
    for (int ih = 0; ih < ch; ++ih) {
      const int h0 = ih * z.wh, h1 = std::min((ih + 1) * z.wh, h);
      if (!(h1 > h0)) { continue; }
      for (int it = 0; it < ct; ++it) {
        const int t0 = it * z.wt, t1 = std::min((it + 1) * z.wt, t);
        if (!(t1 > t0)) { continue; }
        out.push_back({t0, t1, h0, h1, w0, w1});
      }
    }
  }
  return out;
}

std::vector<Window>
shifted_windows(int t, int h, int w, int nt, int nh, int nw)
{
  const Sizes z = window_sizes(t, h, w, nt, nh, nw);
  const double st = z.wt < t ? 0.5 : 0.0, sh = z.wh < h ? 0.5 : 0.0,
               sw = z.ww < w ? 0.5 : 0.0;
  int ct = (int)std::ceil(((double)t - st) / z.wt);
  int ch = (int)std::ceil(((double)h - sh) / z.wh);
  int cw = (int)std::ceil(((double)w - sw) / z.ww);
  ct = st > 0 ? ct + 1 : 1;
  ch = sh > 0 ? ch + 1 : 1;
  cw = sw > 0 ? cw + 1 : 1;
  // Python's int() truncates toward zero.
  auto lo = [](int i, double s, int wd) {
    return std::max((int)(((double)i - s) * wd), 0);
  };
  auto hi = [](int i, double s, int wd, int n) {
    return std::min((int)(((double)i - s + 1.0) * wd), n);
  };
  std::vector<Window> out;
  for (int iw = 0; iw < cw; ++iw) {
    const int w0 = lo(iw, sw, z.ww), w1 = hi(iw, sw, z.ww, w);
    if (!(w1 > w0)) { continue; }
    for (int ih = 0; ih < ch; ++ih) {
      const int h0 = lo(ih, sh, z.wh), h1 = hi(ih, sh, z.wh, h);
      if (!(h1 > h0)) { continue; }
      for (int it = 0; it < ct; ++it) {
        const int t0 = lo(it, st, z.wt), t1 = hi(it, st, z.wt, t);
        if (!(t1 > t0)) { continue; }
        out.push_back({t0, t1, h0, h1, w0, w1});
      }
    }
  }
  return out;
}

float
linspace_m11(int n, int i)
{
  if (n <= 1) { return -1.0f; }
  const float start = -1.0f, end = 1.0f;
  const float step = (end - start) / (float)(n - 1);
  const int half = n / 2;
  return i < half ? std::fma(step, (float)i, start)
                  : std::fma(-step, (float)(n - 1 - i), end);
}

Packed
pack(const std::vector<Window>& wins, int t, int h, int w, int text_len,
     bool pixel, int align)
{
  (void)t;
  Packed p;
  p.nwin = (int)wins.size();
  p.row_of.assign((std::size_t)t * h * w, -1);
  p.seg_start.push_back(0);
  // bf16: -1.0e30 (finite: no row's running maximum becomes -inf).
  constexpr std::uint16_t kMasked = 0xf149;
  for (const Window& wd : wins) {
    const int f = wd.t1 - wd.t0, hh = wd.h1 - wd.h0, ww = wd.w1 - wd.w0;
    const int seg = (int)p.meta.size();
    for (int a = 0; a < f; ++a) {
      for (int b = 0; b < hh; ++b) {
        for (int c = 0; c < ww; ++c) {
          const int tok = ((wd.t0 + a) * h + (wd.h0 + b)) * w + (wd.w0 + c);
          p.row_of[(std::size_t)tok] = (int)p.meta.size();
          p.meta.push_back(tok);
          if (pixel) {
            p.pos.insert(p.pos.end(), {linspace_m11(f, a),
                                       linspace_m11(hh, b),
                                       linspace_m11(ww, c), 0.0f});
          } else {
            p.pos.insert(p.pos.end(), {(float)(a + text_len), (float)b,
                                       (float)c, 0.0f});
          }
          p.mask.push_back(0);
        }
      }
    }
    p.seg0.push_back((int)p.meta.size());
    for (int l = 0; l < text_len; ++l) {
      p.meta.push_back(-1 - l);
      p.pos.insert(p.pos.end(), {(float)l, (float)l, (float)l, 0.0f});
      p.mask.push_back(0);
    }
    const long long m = (long long)(f * hh * ww + text_len);
    p.pairs += m * m;
    while (((int)p.meta.size() - seg) % align != 0) {
      p.meta.push_back(INT_MIN);
      p.pos.insert(p.pos.end(), {0.0f, 0.0f, 0.0f, 0.0f});
      p.mask.push_back(kMasked);
    }
    p.seg_start.push_back((int)p.meta.size());
  }
  p.rows = (int)p.meta.size();
  return p;
}

void
spans(const Packed& p, int bq, int bk, std::vector<int>* qb_off,
      std::vector<int>* qb_blocks)
{
  const int nq = (p.rows + bq - 1) / bq;
  qb_off->assign((std::size_t)nq + 1, 0);
  qb_blocks->clear();
  int w = 0;
  for (int qb = 0; qb < nq; ++qb) {
    const int r0 = qb * bq;
    while (w + 1 < p.nwin && p.seg_start[(std::size_t)w + 1] <= r0) { ++w; }
    const int s0 = p.seg_start[(std::size_t)w];
    const int s1 = p.seg_start[(std::size_t)w + 1];
    for (int kb = s0 / bk; kb * bk < s1; ++kb) { qb_blocks->push_back(kb); }
    (*qb_off)[(std::size_t)qb + 1] = (int)qb_blocks->size();
  }
}

}  // namespace seedvr2
}  // namespace genai
}  // namespace vpipe
