#include "stages/vision/pose-render.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cfloat>
#include <utility>

// The drawing is restated from OpenCV's imgproc/src/drawing.cpp (OpenCV
// 4.x / 5.x, Apache-2.0; its file carries the Intel License Agreement's
// notice, kept in THIRD_PARTY_LICENSES): every rounding, every shift and
// every order of OpenCV's own, for a planar picture. No contraction: a
// fused multiply-add would round differently from cv2.
#pragma clang fp contract(off)

namespace vpipe {
namespace pose {
namespace draw {

namespace {

constexpr int kXyShift = 16;
constexpr std::int64_t kXyOne = std::int64_t(1) << kXyShift;

// OpenCV's sine table: sin(k degrees), k = 0 .. 450, to seven digits.
const float kSinTable[] = {
  0.0000000f, 0.0174524f, 0.0348995f, 0.0523360f, 0.0697565f, 0.0871557f,
  0.1045285f, 0.1218693f, 0.1391731f, 0.1564345f, 0.1736482f, 0.1908090f,
  0.2079117f, 0.2249511f, 0.2419219f, 0.2588190f, 0.2756374f, 0.2923717f,
  0.3090170f, 0.3255682f, 0.3420201f, 0.3583679f, 0.3746066f, 0.3907311f,
  0.4067366f, 0.4226183f, 0.4383711f, 0.4539905f, 0.4694716f, 0.4848096f,
  0.5000000f, 0.5150381f, 0.5299193f, 0.5446390f, 0.5591929f, 0.5735764f,
  0.5877853f, 0.6018150f, 0.6156615f, 0.6293204f, 0.6427876f, 0.6560590f,
  0.6691306f, 0.6819984f, 0.6946584f, 0.7071068f, 0.7193398f, 0.7313537f,
  0.7431448f, 0.7547096f, 0.7660444f, 0.7771460f, 0.7880108f, 0.7986355f,
  0.8090170f, 0.8191520f, 0.8290376f, 0.8386706f, 0.8480481f, 0.8571673f,
  0.8660254f, 0.8746197f, 0.8829476f, 0.8910065f, 0.8987940f, 0.9063078f,
  0.9135455f, 0.9205049f, 0.9271839f, 0.9335804f, 0.9396926f, 0.9455186f,
  0.9510565f, 0.9563048f, 0.9612617f, 0.9659258f, 0.9702957f, 0.9743701f,
  0.9781476f, 0.9816272f, 0.9848078f, 0.9876883f, 0.9902681f, 0.9925462f,
  0.9945219f, 0.9961947f, 0.9975641f, 0.9986295f, 0.9993908f, 0.9998477f,
  1.0000000f, 0.9998477f, 0.9993908f, 0.9986295f, 0.9975641f, 0.9961947f,
  0.9945219f, 0.9925462f, 0.9902681f, 0.9876883f, 0.9848078f, 0.9816272f,
  0.9781476f, 0.9743701f, 0.9702957f, 0.9659258f, 0.9612617f, 0.9563048f,
  0.9510565f, 0.9455186f, 0.9396926f, 0.9335804f, 0.9271839f, 0.9205049f,
  0.9135455f, 0.9063078f, 0.8987940f, 0.8910065f, 0.8829476f, 0.8746197f,
  0.8660254f, 0.8571673f, 0.8480481f, 0.8386706f, 0.8290376f, 0.8191520f,
  0.8090170f, 0.7986355f, 0.7880108f, 0.7771460f, 0.7660444f, 0.7547096f,
  0.7431448f, 0.7313537f, 0.7193398f, 0.7071068f, 0.6946584f, 0.6819984f,
  0.6691306f, 0.6560590f, 0.6427876f, 0.6293204f, 0.6156615f, 0.6018150f,
  0.5877853f, 0.5735764f, 0.5591929f, 0.5446390f, 0.5299193f, 0.5150381f,
  0.5000000f, 0.4848096f, 0.4694716f, 0.4539905f, 0.4383711f, 0.4226183f,
  0.4067366f, 0.3907311f, 0.3746066f, 0.3583679f, 0.3420201f, 0.3255682f,
  0.3090170f, 0.2923717f, 0.2756374f, 0.2588190f, 0.2419219f, 0.2249511f,
  0.2079117f, 0.1908090f, 0.1736482f, 0.1564345f, 0.1391731f, 0.1218693f,
  0.1045285f, 0.0871557f, 0.0697565f, 0.0523360f, 0.0348995f, 0.0174524f,
  0.0000000f, -0.0174524f, -0.0348995f, -0.0523360f, -0.0697565f, -0.0871557f,
  -0.1045285f, -0.1218693f, -0.1391731f, -0.1564345f, -0.1736482f, -0.1908090f,
  -0.2079117f, -0.2249511f, -0.2419219f, -0.2588190f, -0.2756374f, -0.2923717f,
  -0.3090170f, -0.3255682f, -0.3420201f, -0.3583679f, -0.3746066f, -0.3907311f,
  -0.4067366f, -0.4226183f, -0.4383711f, -0.4539905f, -0.4694716f, -0.4848096f,
  -0.5000000f, -0.5150381f, -0.5299193f, -0.5446390f, -0.5591929f, -0.5735764f,
  -0.5877853f, -0.6018150f, -0.6156615f, -0.6293204f, -0.6427876f, -0.6560590f,
  -0.6691306f, -0.6819984f, -0.6946584f, -0.7071068f, -0.7193398f, -0.7313537f,
  -0.7431448f, -0.7547096f, -0.7660444f, -0.7771460f, -0.7880108f, -0.7986355f,
  -0.8090170f, -0.8191520f, -0.8290376f, -0.8386706f, -0.8480481f, -0.8571673f,
  -0.8660254f, -0.8746197f, -0.8829476f, -0.8910065f, -0.8987940f, -0.9063078f,
  -0.9135455f, -0.9205049f, -0.9271839f, -0.9335804f, -0.9396926f, -0.9455186f,
  -0.9510565f, -0.9563048f, -0.9612617f, -0.9659258f, -0.9702957f, -0.9743701f,
  -0.9781476f, -0.9816272f, -0.9848078f, -0.9876883f, -0.9902681f, -0.9925462f,
  -0.9945219f, -0.9961947f, -0.9975641f, -0.9986295f, -0.9993908f, -0.9998477f,
  -1.0000000f, -0.9998477f, -0.9993908f, -0.9986295f, -0.9975641f, -0.9961947f,
  -0.9945219f, -0.9925462f, -0.9902681f, -0.9876883f, -0.9848078f, -0.9816272f,
  -0.9781476f, -0.9743701f, -0.9702957f, -0.9659258f, -0.9612617f, -0.9563048f,
  -0.9510565f, -0.9455186f, -0.9396926f, -0.9335804f, -0.9271839f, -0.9205049f,
  -0.9135455f, -0.9063078f, -0.8987940f, -0.8910065f, -0.8829476f, -0.8746197f,
  -0.8660254f, -0.8571673f, -0.8480481f, -0.8386706f, -0.8290376f, -0.8191520f,
  -0.8090170f, -0.7986355f, -0.7880108f, -0.7771460f, -0.7660444f, -0.7547096f,
  -0.7431448f, -0.7313537f, -0.7193398f, -0.7071068f, -0.6946584f, -0.6819984f,
  -0.6691306f, -0.6560590f, -0.6427876f, -0.6293204f, -0.6156615f, -0.6018150f,
  -0.5877853f, -0.5735764f, -0.5591929f, -0.5446390f, -0.5299193f, -0.5150381f,
  -0.5000000f, -0.4848096f, -0.4694716f, -0.4539905f, -0.4383711f, -0.4226183f,
  -0.4067366f, -0.3907311f, -0.3746066f, -0.3583679f, -0.3420201f, -0.3255682f,
  -0.3090170f, -0.2923717f, -0.2756374f, -0.2588190f, -0.2419219f, -0.2249511f,
  -0.2079117f, -0.1908090f, -0.1736482f, -0.1564345f, -0.1391731f, -0.1218693f,
  -0.1045285f, -0.0871557f, -0.0697565f, -0.0523360f, -0.0348995f, -0.0174524f,
  -0.0000000f, 0.0174524f, 0.0348995f, 0.0523360f, 0.0697565f, 0.0871557f,
  0.1045285f, 0.1218693f, 0.1391731f, 0.1564345f, 0.1736482f, 0.1908090f,
  0.2079117f, 0.2249511f, 0.2419219f, 0.2588190f, 0.2756374f, 0.2923717f,
  0.3090170f, 0.3255682f, 0.3420201f, 0.3583679f, 0.3746066f, 0.3907311f,
  0.4067366f, 0.4226183f, 0.4383711f, 0.4539905f, 0.4694716f, 0.4848096f,
  0.5000000f, 0.5150381f, 0.5299193f, 0.5446390f, 0.5591929f, 0.5735764f,
  0.5877853f, 0.6018150f, 0.6156615f, 0.6293204f, 0.6427876f, 0.6560590f,
  0.6691306f, 0.6819984f, 0.6946584f, 0.7071068f, 0.7193398f, 0.7313537f,
  0.7431448f, 0.7547096f, 0.7660444f, 0.7771460f, 0.7880108f, 0.7986355f,
  0.8090170f, 0.8191520f, 0.8290376f, 0.8386706f, 0.8480481f, 0.8571673f,
  0.8660254f, 0.8746197f, 0.8829476f, 0.8910065f, 0.8987940f, 0.9063078f,
  0.9135455f, 0.9205049f, 0.9271839f, 0.9335804f, 0.9396926f, 0.9455186f,
  0.9510565f, 0.9563048f, 0.9612617f, 0.9659258f, 0.9702957f, 0.9743701f,
  0.9781476f, 0.9816272f, 0.9848078f, 0.9876883f, 0.9902681f, 0.9925462f,
  0.9945219f, 0.9961947f, 0.9975641f, 0.9986295f, 0.9993908f, 0.9998477f,
  1.0000000f
};


// cvRound: to nearest, ties to even.
inline std::int64_t
round_(double v)
{
  return (std::int64_t)std::lrint(v);
}

inline void
put_(Image& img, std::int64_t x, std::int64_t y, const std::uint8_t c[3])
{
  if (x < 0 || y < 0 || x >= img.w || y >= img.h) { return; }
  const std::size_t o = (std::size_t)y * (std::size_t)img.w + (std::size_t)x;
  const std::size_t pl = img.plane();
  img.p[o] = c[0];
  img.p[pl + o] = c[1];
  img.p[2 * pl + o] = c[2];
}

// ICV_HLINE: [xl, xr] of row y (both within the picture; none for
// xl > xr).
inline void
hline_(Image& img, std::int64_t y, std::int64_t xl, std::int64_t xr,
       const std::uint8_t c[3])
{
  if (y < 0 || y >= img.h || xl > xr) { return; }
  const std::size_t pl = img.plane();
  std::uint8_t* row = img.p + (std::size_t)y * (std::size_t)img.w;
  for (int k = 0; k < 3; ++k) {
    std::fill(row + k * pl + xl, row + k * pl + xr + 1, c[k]);
  }
}

// clipLine(Size2l, ...).
bool
clip_line_(std::int64_t width, std::int64_t height, Point& p1, Point& p2)
{
  const std::int64_t right = width - 1, bottom = height - 1;
  if (width <= 0 || height <= 0) { return false; }
  std::int64_t &x1 = p1.x, &y1 = p1.y, &x2 = p2.x, &y2 = p2.y;
  int c1 = (x1 < 0) + (x1 > right) * 2 + (y1 < 0) * 4 + (y1 > bottom) * 8;
  int c2 = (x2 < 0) + (x2 > right) * 2 + (y2 < 0) * 4 + (y2 > bottom) * 8;
  if ((c1 & c2) == 0 && (c1 | c2) != 0) {
    std::int64_t a;
    if (c1 & 12) {
      a = c1 < 8 ? 0 : bottom;
      x1 += (std::int64_t)((double)(a - y1) * (x2 - x1) / (y2 - y1));
      y1 = a;
      c1 = (x1 < 0) + (x1 > right) * 2;
    }
    if (c2 & 12) {
      a = c2 < 8 ? 0 : bottom;
      x2 += (std::int64_t)((double)(a - y2) * (x2 - x1) / (y2 - y1));
      y2 = a;
      c2 = (x2 < 0) + (x2 > right) * 2;
    }
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
      if (c1) {
        a = c1 == 1 ? 0 : right;
        y1 += (std::int64_t)((double)(a - x1) * (y2 - y1) / (x2 - x1));
        x1 = a;
        c1 = 0;
      }
      if (c2) {
        a = c2 == 1 ? 0 : right;
        y2 += (std::int64_t)((double)(a - x2) * (y2 - y1) / (x2 - x1));
        x2 = a;
        c2 = 0;
      }
    }
  }
  return (c1 | c2) == 0;
}

// Line(): LineIterator over 8-connected pixels, left to right.
void
line8_(Image& img, Point pt1, Point pt2, const std::uint8_t c[3])
{
  // The iterator works in int: points first narrowed as cv::Point does.
  pt1 = Point{(int)pt1.x, (int)pt1.y};
  pt2 = Point{(int)pt2.x, (int)pt2.y};
  if ((unsigned)pt1.x >= (unsigned)img.w ||
      (unsigned)pt2.x >= (unsigned)img.w ||
      (unsigned)pt1.y >= (unsigned)img.h ||
      (unsigned)pt2.y >= (unsigned)img.h) {
    Point a = pt1, b = pt2;
    if (!clip_line_(img.w, img.h, a, b)) { return; }
    pt1 = Point{(int)a.x, (int)a.y};
    pt2 = Point{(int)b.x, (int)b.y};
  }
  int delta_x = 1, delta_y = 1;
  int dx = (int)(pt2.x - pt1.x);
  int dy = (int)(pt2.y - pt1.y);
  if (dx < 0) {
    dx = -dx;
    dy = -dy;
    pt1 = pt2;
  }
  if (dy < 0) {
    dy = -dy;
    delta_y = -1;
  }
  const bool vert = dy > dx;
  if (vert) {
    std::swap(dx, dy);
    std::swap(delta_x, delta_y);
  }
  int err = dx - (dy + dy);
  const int plus_delta = dx + dx;
  const int minus_delta = -(dy + dy);
  int minus_shift = delta_x, plus_shift = 0;
  int minus_step = 0, plus_step = delta_y;
  const int count = dx + 1;
  if (vert) {
    std::swap(plus_step, plus_shift);
    std::swap(minus_step, minus_shift);
  }
  Point p = pt1;
  for (int i = 0; i < count; ++i) {
    put_(img, p.x, p.y, c);
    const int mask = err < 0 ? -1 : 0;
    err += minus_delta + (plus_delta & mask);
    p.x += minus_shift + (plus_shift & mask);
    p.y += minus_step + (plus_step & mask);
  }
}

// Line2(): a line between two points in 16-bit fixed point.
void
line2_(Image& img, Point pt1, Point pt2, const std::uint8_t c[3])
{
  if (!clip_line_((std::int64_t)img.w << kXyShift,
                  (std::int64_t)img.h << kXyShift, pt1, pt2)) {
    return;
  }
  std::int64_t dx = pt2.x - pt1.x;
  std::int64_t dy = pt2.y - pt1.y;
  std::int64_t j = dx < 0 ? -1 : 0;
  const std::int64_t ax = (dx ^ j) - j;
  std::int64_t i = dy < 0 ? -1 : 0;
  const std::int64_t ay = (dy ^ i) - i;
  std::int64_t x_step, y_step;
  int ecount;
  if (ax > ay) {
    dy = (dy ^ j) - j;
    pt1.x ^= pt2.x & j;
    pt2.x ^= pt1.x & j;
    pt1.x ^= pt2.x & j;
    pt1.y ^= pt2.y & j;
    pt2.y ^= pt1.y & j;
    pt1.y ^= pt2.y & j;
    x_step = kXyOne;
    y_step = dy * (1 << kXyShift) / (ax | 1);
    ecount = (int)((pt2.x - pt1.x) >> kXyShift);
  } else {
    dx = (dx ^ i) - i;
    pt1.x ^= pt2.x & i;
    pt2.x ^= pt1.x & i;
    pt1.x ^= pt2.x & i;
    pt1.y ^= pt2.y & i;
    pt2.y ^= pt1.y & i;
    pt1.y ^= pt2.y & i;
    x_step = dx * (1 << kXyShift) / (ay | 1);
    y_step = kXyOne;
    ecount = (int)((pt2.y - pt1.y) >> kXyShift);
  }
  pt1.x += (kXyOne >> 1);
  pt1.y += (kXyOne >> 1);
  put_(img, (int)((pt2.x + (kXyOne >> 1)) >> kXyShift),
       (int)((pt2.y + (kXyOne >> 1)) >> kXyShift), c);
  if (ax > ay) {
    pt1.x >>= kXyShift;
    while (ecount >= 0) {
      put_(img, (int)pt1.x, (int)(pt1.y >> kXyShift), c);
      pt1.x++;
      pt1.y += y_step;
      ecount--;
    }
  } else {
    pt1.y >>= kXyShift;
    while (ecount >= 0) {
      put_(img, (int)(pt1.x >> kXyShift), (int)pt1.y, c);
      pt1.x += x_step;
      pt1.y++;
      ecount--;
    }
  }
}

// FillConvexPoly(), LINE_8.
void
fill_convex_(Image& img, const Point* v, int npts, const std::uint8_t c[3],
             int shift)
{
  struct {
    int idx, di;
    std::int64_t x, dx;
    int ye;
  } edge[2];
  const int delta = 1 << shift >> 1;
  int i, y, imin = 0;
  int edges = npts;
  std::int64_t xmin, xmax, ymin, ymax;
  const int delta1 = (int)(kXyOne >> 1), delta2 = delta1;
  Point p0 = v[npts - 1];
  p0.x <<= kXyShift - shift;
  p0.y <<= kXyShift - shift;
  xmin = xmax = v[0].x;
  ymin = ymax = v[0].y;
  for (i = 0; i < npts; i++) {
    Point p = v[i];
    if (p.y < ymin) {
      ymin = p.y;
      imin = i;
    }
    ymax = std::max(ymax, p.y);
    xmax = std::max(xmax, p.x);
    xmin = std::min(xmin, p.x);
    p.x <<= kXyShift - shift;
    p.y <<= kXyShift - shift;
    if (shift == 0) {
      line8_(img, Point{(int)(p0.x >> kXyShift), (int)(p0.y >> kXyShift)},
             Point{(int)(p.x >> kXyShift), (int)(p.y >> kXyShift)}, c);
    } else {
      line2_(img, p0, p, c);
    }
    p0 = p;
  }
  xmin = (xmin + delta) >> shift;
  xmax = (xmax + delta) >> shift;
  ymin = (ymin + delta) >> shift;
  ymax = (ymax + delta) >> shift;
  if (npts < 3 || (int)xmax < 0 || (int)ymax < 0 || (int)xmin >= img.w ||
      (int)ymin >= img.h) {
    return;
  }
  ymax = std::min<std::int64_t>(ymax, img.h - 1);
  edge[0].idx = edge[1].idx = imin;
  edge[0].ye = edge[1].ye = y = (int)ymin;
  edge[0].di = 1;
  edge[1].di = npts - 1;
  edge[0].x = edge[1].x = -kXyOne;
  edge[0].dx = edge[1].dx = 0;
  do {
    for (i = 0; i < 2; i++) {
      if (y >= edge[i].ye) {
        int idx0 = edge[i].idx, di = edge[i].di;
        int idx = idx0 + di;
        if (idx >= npts) { idx -= npts; }
        int ty = 0;
        for (; edges-- > 0;) {
          ty = (int)((v[idx].y + delta) >> shift);
          if (ty > y) {
            std::int64_t xs = v[idx0].x;
            std::int64_t xe = v[idx].x;
            if (shift != kXyShift) {
              xs <<= kXyShift - shift;
              xe <<= kXyShift - shift;
            }
            edge[i].ye = ty;
            edge[i].dx = ((xe - xs) * 2 + ((std::int64_t)ty - y)) /
                         (2 * ((std::int64_t)ty - y));
            edge[i].x = xs;
            edge[i].idx = idx;
            break;
          }
          idx0 = idx;
          idx += di;
          if (idx >= npts) { idx -= npts; }
        }
      }
    }
    if (edges < 0) { break; }
    if (y >= 0) {
      int left = 0, right = 1;
      if (edge[0].x > edge[1].x) {
        left = 1;
        right = 0;
      }
      int xx1 = (int)((edge[left].x + delta1) >> kXyShift);
      int xx2 = (int)((edge[right].x + delta2) >> kXyShift);
      if (xx2 >= 0 && xx1 < img.w) {
        if (xx1 < 0) { xx1 = 0; }
        if (xx2 >= img.w) { xx2 = img.w - 1; }
        hline_(img, y, xx1, xx2, c);
      }
    }
    edge[0].x += edge[0].dx;
    edge[1].x += edge[1].dx;
  } while (++y <= (int)ymax);
}

// Circle(): the midpoint rule, filled or its outline.
void
circle_(Image& img, Point center, int radius, const std::uint8_t c[3],
        bool fill)
{
  const std::int64_t width = img.w, height = img.h;
  std::int64_t err = 0, dx = radius, dy = 0, plus = 1,
               minus = ((std::int64_t)radius << 1) - 1;
  const bool inside = center.x >= radius && center.x < width - radius &&
                      center.y >= radius && center.y < height - radius;
  auto row = [&](std::int64_t yy, std::int64_t xa, std::int64_t xb,
                 bool clip_ends) {
    if (fill) {
      hline_(img, yy, xa, xb, c);
    } else {
      if (!clip_ends || xa >= 0) { put_(img, xa, yy, c); }
      if (!clip_ends || xb < width) { put_(img, xb, yy, c); }
    }
  };
  while (dx >= dy) {
    std::int64_t y11 = center.y - dy, y12 = center.y + dy,
                 y21 = center.y - dx, y22 = center.y + dx;
    std::int64_t x11 = center.x - dx, x12 = center.x + dx,
                 x21 = center.x - dy, x22 = center.x + dy;
    if (inside) {
      row(y11, x11, x12, false);
      row(y12, x11, x12, false);
      row(y21, x21, x22, false);
      row(y22, x21, x22, false);
    } else if (x11 < width && x12 >= 0 && y21 < height && y22 >= 0) {
      if (fill) {
        x11 = std::max<std::int64_t>(x11, 0);
        x12 = std::min<std::int64_t>(x12, width - 1);
      }
      if (y11 >= 0 && y11 < height) { row(y11, x11, x12, true); }
      if (y12 >= 0 && y12 < height) { row(y12, x11, x12, true); }
      if (x21 < width && x22 >= 0) {
        if (fill) {
          x21 = std::max<std::int64_t>(x21, 0);
          x22 = std::min<std::int64_t>(x22, width - 1);
        }
        if (y21 >= 0 && y21 < height) { row(y21, x21, x22, true); }
        if (y22 >= 0 && y22 < height) { row(y22, x21, x22, true); }
      }
    }
    dy++;
    err += plus;
    plus += 2;
    const std::int64_t mask = (err <= 0) - 1;
    err -= minus & mask;
    dx += mask;
    minus -= mask & 2;
  }
}

// ThickLine(), LINE_8, shift 0, both ends capped.
void
thick_line_(Image& img, Point p0, Point p1, const std::uint8_t c[3],
            int thickness)
{
  const double inv_xy_one = 1. / (double)kXyOne;
  const bool in0 = p0.x >= 0 && p0.y >= 0 && p0.x < img.w && p0.y < img.h;
  const bool in1 = p1.x >= 0 && p1.y >= 0 && p1.x < img.w && p1.y < img.h;
  if (thickness > 1 && (!in0 || !in1)) {
    const int margin = thickness;
    p0.x += margin;
    p0.y += margin;
    p1.x += margin;
    p1.y += margin;
    clip_line_((std::int64_t)img.w + 2 * margin,
               (std::int64_t)img.h + 2 * margin, p0, p1);
    p0.x -= margin;
    p0.y -= margin;
    p1.x -= margin;
    p1.y -= margin;
  }
  p0.x <<= kXyShift;
  p0.y <<= kXyShift;
  p1.x <<= kXyShift;
  p1.y <<= kXyShift;
  if (thickness <= 1) {
    p0.x = (p0.x + (kXyOne >> 1)) >> kXyShift;
    p0.y = (p0.y + (kXyOne >> 1)) >> kXyShift;
    p1.x = (p1.x + (kXyOne >> 1)) >> kXyShift;
    p1.y = (p1.y + (kXyOne >> 1)) >> kXyShift;
    line8_(img, p0, p1, c);
    return;
  }
  Point pt[4];
  const double dx = (double)(p0.x - p1.x) * inv_xy_one;
  const double dy = (double)(p1.y - p0.y) * inv_xy_one;
  double r = dx * dx + dy * dy;
  const int odd = thickness & 1;
  thickness <<= kXyShift - 1;
  if (std::fabs(r) > DBL_EPSILON) {
    r = (thickness + odd * kXyOne * 0.5) / std::sqrt(r);
    const Point dp{round_(dy * r), round_(dx * r)};
    pt[0] = Point{p0.x + dp.x, p0.y + dp.y};
    pt[1] = Point{p0.x - dp.x, p0.y - dp.y};
    pt[2] = Point{p1.x - dp.x, p1.y - dp.y};
    pt[3] = Point{p1.x + dp.x, p1.y + dp.y};
    fill_convex_(img, pt, 4, c, kXyShift);
  }
  for (int i = 0; i < 2; i++) {
    const Point center{(int)((p0.x + (kXyOne >> 1)) >> kXyShift),
                       (int)((p0.y + (kXyOne >> 1)) >> kXyShift)};
    circle_(img, center, (int)((thickness + (kXyOne >> 1)) >> kXyShift), c,
            true);
    p0 = p1;
  }
}

}  // namespace

std::vector<Point>
ellipse2poly(Point center, int axis_w, int axis_h, int angle, int arc_start,
             int arc_end, int delta)
{
  // The double version, then rounded and deduplicated.
  while (angle < 0) { angle += 360; }
  while (angle > 360) { angle -= 360; }
  if (arc_start > arc_end) { std::swap(arc_start, arc_end); }
  while (arc_start < 0) {
    arc_start += 360;
    arc_end += 360;
  }
  while (arc_end > 360) {
    arc_end -= 360;
    arc_start -= 360;
  }
  if (arc_end - arc_start > 360) {
    arc_start = 0;
    arc_end = 360;
  }
  const int a = angle + (angle < 0 ? 360 : 0);
  const float alpha = kSinTable[450 - a];   // cos
  const float beta = kSinTable[a];          // sin
  const double cx = (double)center.x, cy = (double)center.y;
  std::vector<Point> pts;
  Point prev{INT_MIN, INT_MIN};
  std::size_t raw = 0;
  for (int i = arc_start; i < arc_end + delta; i += delta) {
    int ang = i;
    if (ang > arc_end) { ang = arc_end; }
    if (ang < 0) { ang += 360; }
    const double x = axis_w * (double)kSinTable[450 - ang];
    const double y = axis_h * (double)kSinTable[ang];
    const double px = cx + x * alpha - y * beta;
    const double py = cy + x * beta + y * alpha;
    ++raw;
    const Point pt{round_(px), round_(py)};
    if (pt.x != prev.x || pt.y != prev.y) {
      pts.push_back(pt);
      prev = pt;
    }
  }
  if (raw == 1 || pts.size() == 1) { pts.assign(2, center); }
  return pts;
}

void
fill_convex_poly(Image& img, const std::vector<Point>& pts,
                 const std::uint8_t color[3])
{
  if (pts.empty()) { return; }
  fill_convex_(img, pts.data(), (int)pts.size(), color, 0);
}

void
line(Image& img, Point a, Point b, const std::uint8_t color[3],
     int thickness)
{
  thick_line_(img, a, b, color, std::max(1, thickness));
}

void
disc(Image& img, Point c, int radius, const std::uint8_t color[3])
{
  circle_(img, c, std::max(0, radius), color, true);
}

void
circle(Image& img, Point c, int radius, const std::uint8_t color[3])
{
  circle_(img, c, std::max(0, radius), color, false);
}

}  // namespace draw

namespace sk = genai::pose;

bool
parse_style(const std::string& s, Style* out)
{
  if (s == "openpose") {
    *out = Style::kOpenPose;
    return true;
  }
  if (s == "skeleton") {
    *out = Style::kSkeleton;
    return true;
  }
  return false;
}

namespace {

int
index_of_(const sk::Skeleton& s, const char* name)
{
  for (int i = 0; i < s.count; ++i) {
    if (std::string(s.keypoints[i].name) == name) { return i; }
  }
  return -1;
}

int
scaled_(int base, float scale)
{
  if (scale == 1.0f) { return base; }
  return std::max(1, (int)std::lrint((double)base * (double)scale));
}

// Python's int(): toward zero.
inline draw::Point
trunc_(const Keypoint& k)
{
  return draw::Point{(std::int64_t)k.x, (std::int64_t)k.y};
}

// DWPose's eps: an integer coordinate over 0.01.
inline bool
past_eps_(const draw::Point& p)
{
  return (double)p.x > 0.01 && (double)p.y > 0.01;
}

void
openpose_person_(const Person& p, const sk::Skeleton& op,
                 const RenderOptions& o, draw::Image& img)
{
  static const int kFace = index_of_(op, "face-0");
  static const int kLeft = index_of_(op, "left_hand_root");
  static const int kRight = index_of_(op, "right_hand_root");
  static const int kFoot = index_of_(op, "left_big_toe");
  const auto& k = p.keypoints;
  if ((int)k.size() != op.count) { return; }
  auto seen = [&](int i) { return k[(std::size_t)i].score >= o.min_score; };
  auto part = [](int i, int from, int n) { return i >= from && i < from + n; };
  if (o.body) {
    const int stick = scaled_(4, o.line_scale);
    for (int l = 0; l < op.links; ++l) {
      const auto& lk = op.link[l];
      if (lk.a >= 18 || lk.b >= 18) { continue; }
      if (!seen(lk.a) || !seen(lk.b)) { continue; }
      const Keypoint& a = k[(std::size_t)lk.a];
      const Keypoint& b = k[(std::size_t)lk.b];
      // DWPose names the x coordinates Y and the y coordinates X.
      const double y0 = (double)a.x, y1 = (double)b.x;
      const double x0 = (double)a.y, x1 = (double)b.y;
      const double mx = (x0 + x1) / 2.0, my = (y0 + y1) / 2.0;
      const double length = std::sqrt((x0 - x1) * (x0 - x1) +
                                      (y0 - y1) * (y0 - y1));
      const double angle = std::atan2(x0 - x1, y0 - y1) * (180.0 / M_PI);
      const auto poly = draw::ellipse2poly(
          draw::Point{(std::int64_t)(int)my, (std::int64_t)(int)mx},
          (int)(length / 2), stick, (int)angle, 0, 360, 1);
      std::uint8_t c[3];
      for (int j = 0; j < 3; ++j) {
        c[j] = (std::uint8_t)(int)((double)lk.color[j] * 0.6);
      }
      draw::fill_convex_poly(img, poly, c);
    }
    const int r = scaled_(4, o.line_scale);
    for (int i = 0; i < 18; ++i) {
      if (!seen(i)) { continue; }
      draw::disc(img, trunc_(k[(std::size_t)i]), r, op.keypoints[i].color);
    }
  }
  if (o.feet && kFoot >= 0) {
    const int t = scaled_(2, o.line_scale);
    for (int l = 0; l < op.links; ++l) {
      const auto& lk = op.link[l];
      if (!part(lk.a, kFoot, 6) && !part(lk.b, kFoot, 6)) { continue; }
      if (!seen(lk.a) || !seen(lk.b)) { continue; }
      draw::line(img, trunc_(k[(std::size_t)lk.a]),
                 trunc_(k[(std::size_t)lk.b]), lk.color, t);
    }
    for (int i = kFoot; i < kFoot + 6; ++i) {
      if (!seen(i)) { continue; }
      draw::disc(img, trunc_(k[(std::size_t)i]), scaled_(3, o.line_scale),
                 op.keypoints[i].color);
    }
  }
  if (o.hands) {
    const int t = scaled_(2, o.line_scale);
    const int r = scaled_(4, o.line_scale);
    for (int root : {kLeft, kRight}) {
      if (root < 0) { continue; }
      bool any = false;
      for (int i = root; i < root + 21; ++i) { any = any || seen(i); }
      if (!any) { continue; }
      for (int l = 0; l < op.links; ++l) {
        const auto& lk = op.link[l];
        if (!part(lk.a, root, 21) || !part(lk.b, root, 21)) { continue; }
        if (!seen(lk.a) || !seen(lk.b)) { continue; }
        const draw::Point a = trunc_(k[(std::size_t)lk.a]);
        const draw::Point b = trunc_(k[(std::size_t)lk.b]);
        if (!past_eps_(a) || !past_eps_(b)) { continue; }
        draw::line(img, a, b, lk.color, t);
      }
      for (int i = root; i < root + 21; ++i) {
        if (!seen(i)) { continue; }
        const draw::Point a = trunc_(k[(std::size_t)i]);
        if (!past_eps_(a)) { continue; }
        draw::disc(img, a, r, op.keypoints[i].color);
      }
    }
  }
  if (o.face && kFace >= 0) {
    bool any = false;
    for (int i = kFace; i < kFace + 68; ++i) { any = any || seen(i); }
    if (any) {
      const int r = scaled_(3, o.line_scale);
      static const std::uint8_t kWhite[3] = {255, 255, 255};
      // The face's 68, then both eyes (DWPose pads OpenPose's 70 so).
      std::vector<int> face;
      for (int i = kFace; i < kFace + 68; ++i) { face.push_back(i); }
      face.push_back(14);
      face.push_back(15);
      for (int i : face) {
        if (!seen(i)) { continue; }
        const draw::Point a = trunc_(k[(std::size_t)i]);
        if (!past_eps_(a)) { continue; }
        draw::disc(img, a, r, kWhite);
      }
    }
  }
}

void
skeleton_person_(const Person& p, const sk::Skeleton& s,
                 const RenderOptions& o, int t, int r, draw::Image& img)
{
  static const std::uint8_t kBox[3] = {0, 255, 0};
  if (o.boxes) {
    const draw::Point a{(std::int64_t)p.box.x1, (std::int64_t)p.box.y1};
    const draw::Point b{(std::int64_t)p.box.x2, (std::int64_t)p.box.y1};
    const draw::Point c{(std::int64_t)p.box.x2, (std::int64_t)p.box.y2};
    const draw::Point d{(std::int64_t)p.box.x1, (std::int64_t)p.box.y2};
    draw::line(img, a, b, kBox, t);
    draw::line(img, b, c, kBox, t);
    draw::line(img, c, d, kBox, t);
    draw::line(img, d, a, kBox, t);
  }
  const auto& k = p.keypoints;
  if ((int)k.size() != s.count) { return; }
  for (int l = 0; l < s.links; ++l) {
    const auto& lk = s.link[l];
    if (k[(std::size_t)lk.a].score < o.min_score ||
        k[(std::size_t)lk.b].score < o.min_score) {
      continue;
    }
    draw::line(img, draw::Point{std::lrint(k[(std::size_t)lk.a].x),
                                std::lrint(k[(std::size_t)lk.a].y)},
               draw::Point{std::lrint(k[(std::size_t)lk.b].x),
                           std::lrint(k[(std::size_t)lk.b].y)},
               lk.color, t);
  }
  for (int i = 0; i < s.count; ++i) {
    if (k[(std::size_t)i].score < o.min_score) { continue; }
    draw::disc(img, draw::Point{std::lrint(k[(std::size_t)i].x),
                                std::lrint(k[(std::size_t)i].y)},
               r, s.keypoints[i].color);
  }
}

}  // namespace

int
render(const Record& rec0, const RenderOptions& o, draw::Image& img)
{
  if (rec0.skeleton == nullptr || img.p == nullptr || img.w <= 0 ||
      img.h <= 0) {
    return 0;
  }
  // Onto a picture of another size: every coordinate scaled.
  Record scaled;
  const Record* rec = &rec0;
  if (rec0.frame_width > 0 && rec0.frame_height > 0 &&
      (rec0.frame_width != img.w || rec0.frame_height != img.h)) {
    scaled = rec0;
    const float sx = (float)img.w / (float)rec0.frame_width;
    const float sy = (float)img.h / (float)rec0.frame_height;
    for (Person& p : scaled.persons) {
      p.box.x1 *= sx;
      p.box.x2 *= sx;
      p.box.y1 *= sy;
      p.box.y2 *= sy;
      for (Keypoint& q : p.keypoints) {
        q.x *= sx;
        q.y *= sy;
      }
    }
    scaled.frame_width = img.w;
    scaled.frame_height = img.h;
    rec = &scaled;
  }
  if (o.style == Style::kOpenPose) {
    const sk::Skeleton* op = sk::skeleton_named("openpose_wholebody");
    const Record conv = convert(*rec, *op);
    for (const Person& p : conv.persons) {
      openpose_person_(p, *op, o, img);
    }
    return (int)conv.persons.size();
  }
  const float side = (float)std::max(img.w, img.h);
  const int t = o.thickness > 0
                    ? o.thickness
                    : std::max(1, (int)std::lrint(side / 600.0f));
  const int r = o.radius > 0 ? o.radius
                             : std::max(2, (int)std::lrint(side / 400.0f));
  for (const Person& p : rec->persons) {
    skeleton_person_(p, *rec->skeleton, o, t, r, img);
  }
  return (int)rec->persons.size();
}

}  // namespace pose
}  // namespace vpipe
