// Canny edges on the GPU, OpenCV's cv2.Canny to the byte (canny.cpp,
// its scalar path: the same Sobel, magnitude, non-maximum suppression and
// hysteresis), in four kernels:
//
//   canny_grad_nms  a tile's input into threadgroup memory once
//                   (BORDER_REPLICATE), Sobel dx, dy (3x3 or 5x5) and the
//                   magnitude |dx| + |dy| or dx^2 + dy^2 for the tile and a
//                   one-pixel ring, then non-maximum suppression along the
//                   gradient's octant (tan 22.5 in Q15; magnitudes outside
//                   the picture 0). A picture of several channels keeps,
//                   per pixel, the channel of the largest magnitude (the
//                   first on a tie) -- OpenCV's rule for a colour picture;
//                   `gray` reads the luma instead, by OpenCV's
//                   cvtColor(RGB2GRAY) integer formula. Writes the edge
//                   state (0 none, 1 weak: > low, 2 strong: > high) and
//                   starts the union-find (every pixel its own set).
//   canny_uf_*      hysteresis as connected components by a union-find
//                   (merge, mark, output; see below): three dispatches
//                   whatever the edges' shape -- a flood iterated to a
//                   fixed point needs a pass for every tile the longest
//                   weak chain crosses (1,406 on a spiral).
//
// The picture is planar u8 [C, H, W], rows W apart.

#include <metal_stdlib>
using namespace metal;

struct CannyP {
  int W, H, C;      // the picture
  int gray;         // 1: the luma of its first three channels
  int ks;           // Sobel aperture, 3 or 5
  int l2;           // magnitude dx^2 + dy^2 (else |dx| + |dy|)
  int low, high;    // thresholds as OpenCV floors them (squared for l2)
  int out_c;        // output planes, 1 or 3
  int invert;       // 1: edges 0 on 255
};

constant constexpr int kTile = 16;
// The magnitudes a tile's non-maximum suppression reads: itself and a
// one-pixel ring; the input those need: a further Sobel radius (2 at most).
constant constexpr int kMagT = kTile + 2;
constant constexpr int kInT = kMagT + 4;

// getDerivKernels' taps: the derivative along one axis times the
// smoothing along the other, [i][j] = row i, column j.
constant short kDx3[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
constant short kDy3[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
constant short kDx5[5][5] = {{-1, -2, 0, 2, 1},
                             {-4, -8, 0, 8, 4},
                             {-6, -12, 0, 12, 6},
                             {-4, -8, 0, 8, 4},
                             {-1, -2, 0, 2, 1}};
constant short kDy5[5][5] = {{-1, -4, -6, -4, -1},
                             {-2, -8, -12, -8, -2},
                             {0, 0, 0, 0, 0},
                             {2, 8, 12, 8, 2},
                             {1, 4, 6, 4, 1}};

// The gradient and non-maximum suppression of one 16 x 16 tile: its
// input (BORDER_REPLICATE) into threadgroup memory once, each magnitude of
// the tile and its ring computed once (0 outside the picture, as canny.cpp
// pads them), then each pixel's octant test -- only the edge state
// written. 0 not an edge, 1 weak (> low), 2 strong (> high).
kernel void
canny_grad_nms(device const uchar* src       [[buffer(0)]],
               device uchar* state           [[buffer(1)]],
               constant CannyP& p            [[buffer(2)]],
               device uint* labels           [[buffer(3)]],
               device uchar* strong          [[buffer(4)]],
               uint2 tg                      [[threadgroup_position_in_grid]],
               uint2 lt                      [[thread_position_in_threadgroup]],
               uint li                       [[thread_index_in_threadgroup]])
{
  threadgroup short tin[3][kInT][kInT];
  threadgroup int tm[kMagT][kMagT];
  threadgroup short2 td[kMagT][kMagT];
  const int r = p.ks / 2;
  const int nc = p.gray != 0 ? 1 : p.C;
  const int x0 = (int)tg.x * kTile, y0 = (int)tg.y * kTile;
  // The input tile's origin: one ring and one Sobel radius out.
  const int ix0 = x0 - 1 - r, iy0 = y0 - 1 - r;
  const int iw = kMagT + 2 * r;
  const uint hw = (uint)p.H * (uint)p.W;
  for (int k = (int)li; k < iw * iw; k += kTile * kTile) {
    const int ty = k / iw, tx = k % iw;
    const int yy = clamp(iy0 + ty, 0, p.H - 1);
    const int xx = clamp(ix0 + tx, 0, p.W - 1);
    const uint i = (uint)yy * (uint)p.W + (uint)xx;
    if (p.gray != 0) {
      // cvtColor(RGB2GRAY) on 8 bits: R2Y 4899, G2Y 9617, B2Y 1868, >> 14.
      tin[0][ty][tx] = (short)(((int)src[i] * 4899 + (int)src[hw + i] * 9617 +
                                (int)src[2 * hw + i] * 1868 + (1 << 13)) >>
                               14);
    } else {
      for (int c = 0; c < nc; ++c) {
        tin[c][ty][tx] = (short)src[(uint)c * hw + i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = (int)li; k < kMagT * kMagT; k += kTile * kTile) {
    const int my = k / kMagT, mx = k % kMagT;
    const int gx0 = x0 - 1 + mx, gy0 = y0 - 1 + my;
    int bm = 0, bx = 0, by = 0;
    if (gx0 >= 0 && gy0 >= 0 && gx0 < p.W && gy0 < p.H) {
      bm = -1;
      for (int c = 0; c < nc; ++c) {
        int gx = 0, gy = 0;
        if (p.ks == 3) {
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              const int v = tin[c][my + i][mx + j];
              gx += kDx3[i][j] * v;
              gy += kDy3[i][j] * v;
            }
          }
        } else {
          for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
              const int v = tin[c][my + i][mx + j];
              gx += kDx5[i][j] * v;
              gy += kDy5[i][j] * v;
            }
          }
        }
        const int m = p.l2 != 0 ? gx * gx + gy * gy : abs(gx) + abs(gy);
        if (m > bm) {
          bm = m;
          bx = gx;
          by = gy;
        }
      }
    }
    tm[my][mx] = bm;
    td[my][mx] = short2((short)bx, (short)by);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int x = x0 + (int)lt.x, y = y0 + (int)lt.y;
  if (x >= p.W || y >= p.H) { return; }
  const int ly = (int)lt.y + 1, lx = (int)lt.x + 1;
  const int m = tm[ly][lx];
  uchar s = 0;
  if (m > p.low) {
    const int xs = td[ly][lx].x, ys = td[ly][lx].y;
    const int ax = abs(xs), ay = abs(ys) << 15;
    const int tg22x = ax * 13573;   // tan(22.5) in Q15
    bool ok;
    if (ay < tg22x) {
      ok = m > tm[ly][lx - 1] && m >= tm[ly][lx + 1];
    } else {
      const int tg67x = tg22x + (ax << 16);
      if (ay > tg67x) {
        ok = m > tm[ly - 1][lx] && m >= tm[ly + 1][lx];
      } else {
        const int sg = (xs ^ ys) < 0 ? -1 : 1;
        ok = m > tm[ly - 1][lx - sg] && m > tm[ly + 1][lx + sg];
      }
    }
    if (ok) { s = m > p.high ? 2 : 1; }
  }
  const uint i = (uint)y * (uint)p.W + (uint)x;
  state[i] = s;
  // The union-find's start: every pixel its own set, none strong yet.
  labels[i] = i;
  strong[i] = 0;
}


// Hysteresis as connected components: a weak pixel is an edge exactly
// when its 8-connected set of weak and strong pixels holds a strong one
// (canny.cpp's stack walks that set from each strong pixel). Three passes
// of a union-find over `labels` (a parent index a pixel, a root its own;
// unions link the larger root under the smaller with atomic_min):
//
//   canny_uf_merge   each edge pixel unites with its edge neighbours to
//                    the west, north-west, north and north-east
//   canny_uf_mark    each strong pixel marks its set's root
//   canny_uf_output  an edge pixel whose root is marked -> 255

static inline uint
canny_find_(device atomic_uint* l, uint x)
{
  uint p = atomic_load_explicit(&l[x], memory_order_relaxed);
  while (p != x) {
    x = p;
    p = atomic_load_explicit(&l[x], memory_order_relaxed);
  }
  return x;
}

static inline void
canny_unite_(device atomic_uint* l, uint a, uint b)
{
  for (;;) {
    a = canny_find_(l, a);
    b = canny_find_(l, b);
    if (a == b) { return; }
    // Hang the larger root under the smaller; if it was a root no more,
    // someone linked it meanwhile: follow on from what it now points to.
    const uint hi = max(a, b), lo = min(a, b);
    const uint old = atomic_fetch_min_explicit(&l[hi], lo,
                                               memory_order_relaxed);
    if (old == hi) { return; }
    a = old;
    b = lo;
  }
}

kernel void
canny_uf_merge(device const uchar* state     [[buffer(0)]],
               device atomic_uint* labels    [[buffer(1)]],
               constant CannyP& p            [[buffer(2)]],
               uint2 gid                     [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y;
  if (x >= p.W || y >= p.H) { return; }
  const uint i = (uint)y * (uint)p.W + (uint)x;
  if (state[i] == 0) { return; }
  if (x > 0 && state[i - 1] != 0) { canny_unite_(labels, i, i - 1); }
  if (y > 0) {
    const uint u = i - (uint)p.W;
    if (x > 0 && state[u - 1] != 0) { canny_unite_(labels, i, u - 1); }
    if (state[u] != 0) { canny_unite_(labels, i, u); }
    if (x + 1 < p.W && state[u + 1] != 0) {
      canny_unite_(labels, i, u + 1);
    }
  }
}

kernel void
canny_uf_mark(device const uchar* state      [[buffer(0)]],
              device atomic_uint* labels     [[buffer(1)]],
              device uchar* strong           [[buffer(2)]],
              constant CannyP& p             [[buffer(3)]],
              uint2 gid                      [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y;
  if (x >= p.W || y >= p.H) { return; }
  const uint i = (uint)y * (uint)p.W + (uint)x;
  if (state[i] != 2) { return; }
  strong[canny_find_(labels, i)] = 1;
}

kernel void
canny_uf_output(device const uchar* state    [[buffer(0)]],
                device atomic_uint* labels   [[buffer(1)]],
                device const uchar* strong   [[buffer(2)]],
                device uchar* out            [[buffer(3)]],
                constant CannyP& p           [[buffer(4)]],
                uint2 gid                    [[thread_position_in_grid]])
{
  const int x = (int)gid.x, y = (int)gid.y;
  if (x >= p.W || y >= p.H) { return; }
  const uint hw = (uint)p.H * (uint)p.W;
  const uint i = (uint)y * (uint)p.W + (uint)x;
  uchar v = 0;
  if (state[i] == 2 ||
      (state[i] == 1 && strong[canny_find_(labels, i)] != 0)) {
    v = 255;
  }
  if (p.invert != 0) { v = (uchar)(255 - v); }
  for (int c = 0; c < p.out_c; ++c) { out[(uint)c * hw + i] = v; }
}
