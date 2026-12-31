// CodecOPSD codec pruning's GPU ESTIMATE of an x264 re-encode's per-
// macroblock signals (generative-models/minimax-h3/codec-estimate.h):
// an H.264-shaped encoder of luma alone, integer throughout, so its
// output is the reference restatement's (tools/dump_codecopsd_golden.py
// `estimate`) bit for bit. Frame 0 is intra 16 x 16 (V / H / DC from
// the SOURCE's neighbours); later frames search +-16 whole pixels
// against the previous frame's reconstruction, code the residual with
// x264's quantizer and decimation, probe a skip at the neighbours'
// median vector and keep the cheaper of intra and inter.

#include <metal_stdlib>
using namespace metal;

struct CopsP {
  int W, H;         // padded pixel size (whole macroblocks)
  int MW, MH;       // macroblocks
  int frame;        // the frame this dispatch reads
  int qp;
  int LW, LH;       // low-resolution size (W / 2, H / 2)
  int BW, BH;       // low-resolution 8 x 8 blocks
};

// x264's quant multipliers / dequant scales by qp % 6 and coefficient
// class (0: (even, even), 1: (odd, odd), 2: mixed).
constant int kMF[6][3] = {{13107, 5243, 8066}, {11916, 4660, 7490},
                          {10082, 4194, 6554}, {9362, 3647, 5825},
                          {8192, 3355, 5243},  {7282, 2893, 4559}};
constant int kV[6][3] = {{10, 16, 13}, {11, 18, 14}, {13, 20, 16},
                         {14, 23, 18}, {16, 25, 20}, {18, 29, 23}};
// Zig-zag scan positions (row * 4 + col) and the decimation run scores.
constant int kZZ[16] = {0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14,
                        15};
constant int kDS4[16] = {3, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

inline int cls_(int i, int j)
{
  return ((i & 1) == 0 && (j & 1) == 0) ? 0
         : ((i & 1) == 1 && (j & 1) == 1) ? 1 : 2;
}

// Forward 4 x 4 core transform CF x CF^T, CF = [1 1 1 1; 2 1 -1 -2;
// 1 -1 -1 1; 1 -2 2 -1].
inline void fwd4_(thread int* d)
{
  int t[16];
  for (int r = 0; r < 4; ++r) {
    const int a = d[r * 4 + 0], b = d[r * 4 + 1], c = d[r * 4 + 2],
              e = d[r * 4 + 3];
    // row transform: x CF^T
    t[r * 4 + 0] = a + b + c + e;
    t[r * 4 + 1] = 2 * a + b - c - 2 * e;
    t[r * 4 + 2] = a - b - c + e;
    t[r * 4 + 3] = a - 2 * b + 2 * c - e;
  }
  for (int col = 0; col < 4; ++col) {
    const int a = t[0 * 4 + col], b = t[1 * 4 + col], c = t[2 * 4 + col],
              e = t[3 * 4 + col];
    d[0 * 4 + col] = a + b + c + e;
    d[1 * 4 + col] = 2 * a + b - c - 2 * e;
    d[2 * 4 + col] = a - b - c + e;
    d[3 * 4 + col] = a - 2 * b + 2 * c - e;
  }
}

// H.264's inverse 4 x 4 (>> 1 terms), rows then columns, (x + 32) >> 6.
inline void inv4_(thread int* d)
{
  int t[16];
  for (int r = 0; r < 4; ++r) {
    const int d0 = d[r * 4 + 0], d1 = d[r * 4 + 1], d2 = d[r * 4 + 2],
              d3 = d[r * 4 + 3];
    const int a = d0 + d2, b = d0 - d2, c = (d1 >> 1) - d3,
              e = d1 + (d3 >> 1);
    t[r * 4 + 0] = a + e;
    t[r * 4 + 1] = b + c;
    t[r * 4 + 2] = b - c;
    t[r * 4 + 3] = a - e;
  }
  for (int col = 0; col < 4; ++col) {
    const int d0 = t[0 * 4 + col], d1 = t[1 * 4 + col],
              d2 = t[2 * 4 + col], d3 = t[3 * 4 + col];
    const int a = d0 + d2, b = d0 - d2, c = (d1 >> 1) - d3,
              e = d1 + (d3 >> 1);
    d[0 * 4 + col] = (a + e + 32) >> 6;
    d[1 * 4 + col] = (b + c + 32) >> 6;
    d[2 * 4 + col] = (b - c + 32) >> 6;
    d[3 * 4 + col] = (a - e + 32) >> 6;
  }
}

// floor(|y| mf / 2^qb + dz / 64) with y's sign.
inline int quant_(int y, int mf, int qb, int dz)
{
  const long a = (long)abs(y) * mf + ((long)dz << (qb - 6));
  const int l = (int)(a >> qb);
  return y < 0 ? -l : l;
}

inline int sad4x4_hadamard_(thread const int* b)
{
  int t[16];
  for (int r = 0; r < 4; ++r) {
    const int a = b[r * 4 + 0], c = b[r * 4 + 1], d = b[r * 4 + 2],
              e = b[r * 4 + 3];
    t[r * 4 + 0] = a + c + d + e;
    t[r * 4 + 1] = a - c + d - e;
    t[r * 4 + 2] = a + c - d - e;
    t[r * 4 + 3] = a - c - d + e;
  }
  int s = 0;
  for (int col = 0; col < 4; ++col) {
    const int a = t[0 * 4 + col], c = t[1 * 4 + col], d = t[2 * 4 + col],
              e = t[3 * 4 + col];
    s += abs(a + c + d + e) + abs(a - c + d - e) + abs(a + c - d - e) +
         abs(a - c - d + e);
  }
  return s;
}

// ---- luma and its low-resolution copy ---------------------------------

// rgb interleaved [T, H, W, 3] u8 -> Y [T, H, W] (BT.601 limited).
kernel void cops_luma(device const uchar* rgb [[buffer(0)]],
                      device short* y [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      uint i [[thread_position_in_grid]])
{
  if (i >= n) { return; }
  const int r = rgb[3 * (ulong)i], g = rgb[3 * (ulong)i + 1],
            b = rgb[3 * (ulong)i + 2];
  y[i] = (short)(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
}

// Y [T, H, W] -> lowres [T, H / 2, W / 2]: x264's (rounded) 2 x 2 mean.
kernel void cops_lowres(device const short* y [[buffer(0)]],
                        device short* lo [[buffer(1)]],
                        constant CopsP& p [[buffer(2)]],
                        uint3 g [[thread_position_in_grid]])
{
  if ((int)g.x >= p.LW || (int)g.y >= p.LH) { return; }
  const ulong f = (ulong)g.z * p.H * p.W;
  const int x = 2 * g.x, yy = 2 * g.y;
  const int a00 = y[f + (ulong)yy * p.W + x];
  const int a01 = y[f + (ulong)yy * p.W + x + 1];
  const int a10 = y[f + (ulong)(yy + 1) * p.W + x];
  const int a11 = y[f + (ulong)(yy + 1) * p.W + x + 1];
  const int a = (a00 + a10 + 1) >> 1, b = (a01 + a11 + 1) >> 1;
  lo[(ulong)g.z * p.LH * p.LW + (ulong)g.y * p.LW + g.x] =
      (short)((a + b + 1) >> 1);
}

inline int lo_at_(device const short* lo, constant CopsP& p, int f, int y,
                  int x)
{
  y = clamp(y, 0, p.LH - 1);
  x = clamp(x, 0, p.LW - 1);
  return lo[(ulong)f * p.LH * p.LW + (ulong)y * p.LW + x];
}

// SATD of an 8 x 8 block: the four 4 x 4 Hadamards, halved.
inline int satd8_(thread const int* d)
{
  int s = 0;
  for (int bi = 0; bi < 2; ++bi) {
    for (int bj = 0; bj < 2; ++bj) {
      int b[16];
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          b[r * 4 + c] = d[(bi * 4 + r) * 8 + bj * 4 + c];
        }
      }
      s += sad4x4_hadamard_(b);
    }
  }
  return s >> 1;
}

// A low-resolution 8 x 8 block's cost, the rate model's input: frame 0
// the intra (DC) cost, later frames min(the +-8 search's, intra).
kernel void cops_lowres_cost(device const short* lo [[buffer(0)]],
                             device int* cost [[buffer(1)]],
                             constant CopsP& p [[buffer(2)]],
                             uint3 g [[thread_position_in_grid]])
{
  if ((int)g.x >= p.BW || (int)g.y >= p.BH) { return; }
  const int f = (int)g.z;
  const int x0 = 8 * g.x, y0 = 8 * g.y;
  int X[64];
  int sum = 0;
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c < 8; ++c) {
      X[r * 8 + c] = lo_at_(lo, p, f, y0 + r, x0 + c);
      sum += X[r * 8 + c];
    }
  }
  int d[64];
  const int mean = sum / 64;
  for (int k = 0; k < 64; ++k) { d[k] = X[k] - mean; }
  const int intra = satd8_(d) + 40;
  int best = intra;
  if (f > 0) {
    int me = 0x7fffffff;
    for (int dy = -8; dy <= 8; ++dy) {
      for (int dx = -8; dx <= 8; ++dx) {
        for (int r = 0; r < 8; ++r) {
          for (int c = 0; c < 8; ++c) {
            d[r * 8 + c] =
                X[r * 8 + c] - lo_at_(lo, p, f - 1, y0 + r + dy,
                                      x0 + c + dx);
          }
        }
        me = min(me, satd8_(d) + 4 * (abs(dy) + abs(dx)));
      }
    }
    best = min(me, intra);
  }
  cost[((ulong)f * p.BH + g.y) * p.BW + g.x] = best;
}

// ---- intra 16 x 16 ----------------------------------------------------

inline int y_at_(device const short* y, constant CopsP& p, int yy, int x)
{
  return y[(ulong)p.frame * p.H * p.W + (ulong)yy * p.W + x];
}

// One threadgroup a macroblock, a thread a 4 x 4 block (bi = row * 4 +
// col). Writes the mode cost (SAD), the decoded residual's |sum| and the
// reconstruction (into `irec` [H, W]).
kernel void cops_intra(device const short* y [[buffer(0)]],
                       device int* ci [[buffer(1)]],
                       device int* ires [[buffer(2)]],
                       device uchar* irec [[buffer(3)]],
                       constant CopsP& p [[buffer(4)]],
                       uint2 mb [[threadgroup_position_in_grid]],
                       uint bi [[thread_index_in_threadgroup]])
{
  threadgroup int tg_c[3][16];
  threadgroup int tg_dc[16];
  threadgroup int tg_ldc[16];
  threadgroup int tg_res[16];
  threadgroup int tg_top[16], tg_left[16];
  const int mx = mb.x, my = mb.y;
  const int x0 = 16 * mx, y0 = 16 * my;
  const bool ht = my > 0, hl = mx > 0;
  tg_top[bi] = ht ? y_at_(y, p, y0 - 1, x0 + bi) : 0;
  tg_left[bi] = hl ? y_at_(y, p, y0 + bi, x0 - 1) : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int st = 0, sl = 0;
  for (int k = 0; k < 16; ++k) { st += tg_top[k]; sl += tg_left[k]; }
  const int dc = (ht && hl) ? (st + sl + 16) >> 5
                 : ht ? (st + 8) >> 4 : hl ? (sl + 8) >> 4 : 128;
  const int br = bi / 4, bc = bi % 4;
  int X[16];
  int cv = 0, ch = 0, cd = 0;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      const int yy = 4 * br + r, xx = 4 * bc + c;
      const int v = y_at_(y, p, y0 + yy, x0 + xx);
      X[r * 4 + c] = v;
      cv += abs(v - (ht ? tg_top[xx] : 128));
      ch += abs(v - (hl ? tg_left[yy] : 128));
      cd += abs(v - dc);
    }
  }
  tg_c[0][bi] = cv;
  tg_c[1][bi] = ch;
  tg_c[2][bi] = cd;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long cost[3] = {0, 0, 0};
  for (int k = 0; k < 16; ++k) {
    cost[0] += tg_c[0][k];
    cost[1] += tg_c[1][k];
    cost[2] += tg_c[2][k];
  }
  if (!ht) { cost[0] = 1L << 40; }
  if (!hl) { cost[1] = 1L << 40; }
  int mode = 0;
  if (cost[1] < cost[mode]) { mode = 1; }
  if (cost[2] < cost[mode]) { mode = 2; }
  int pred[16];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      const int yy = 4 * br + r, xx = 4 * bc + c;
      pred[r * 4 + c] = mode == 0 ? tg_top[xx] : mode == 1 ? tg_left[yy]
                                                          : dc;
    }
  }
  int d[16];
  for (int k = 0; k < 16; ++k) { d[k] = X[k] - pred[k]; }
  fwd4_(d);
  tg_dc[bi] = d[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int q6 = p.qp % 6, qd = p.qp / 6;
  // DC: hd @ dc @ hd^T // 2, quantized at qb 16 + qp / 6 (bias 21/64),
  // back through hd and scaled.
  const int hd[4][4] = {{1, 1, 1, 1}, {1, 1, -1, -1}, {1, -1, -1, 1},
                        {1, -1, 1, -1}};
  {
    int s = 0;
    for (int a = 0; a < 4; ++a) {
      for (int b = 0; b < 4; ++b) {
        s += hd[br][a] * tg_dc[a * 4 + b] * hd[bc][b];
      }
    }
    const int d2 = s >= 0 ? s / 2 : -((-s + 1) / 2);  // floor
    const int qb = 16 + qd;
    tg_ldc[bi] = quant_(d2, kMF[q6][0], qb, 21);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int dd = 0;
  for (int a = 0; a < 4; ++a) {
    for (int b = 0; b < 4; ++b) {
      dd += hd[br][a] * tg_ldc[a * 4 + b] * hd[bc][b];
    }
  }
  const int dcd = p.qp >= 12 ? (dd * kV[q6][0] << qd) >> 2 : dd;
  const int qb = 15 + qd;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const int k = i * 4 + j;
      if (k == 0) { continue; }
      const int lv = quant_(d[k], kMF[q6][cls_(i, j)], qb, 21);
      d[k] = (lv * kV[q6][cls_(i, j)]) << qd;
    }
  }
  d[0] = dcd;
  inv4_(d);
  int s = 0;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      const int k = r * 4 + c;
      s += abs(d[k]);
      irec[(ulong)(y0 + 4 * br + r) * p.W + x0 + 4 * bc + c] =
          (uchar)clamp(pred[k] + d[k], 0, 255);
    }
  }
  tg_res[bi] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (bi == 0) {
    int t = 0;
    for (int k = 0; k < 16; ++k) { t += tg_res[k]; }
    const int m = my * p.MW + mx;
    ires[m] = t;
    ci[m] = (int)min(min(cost[0], cost[1]), cost[2]);
  }
}

// ---- motion search ----------------------------------------------------

// One threadgroup of 256 a macroblock: every whole-pixel vector in
// +-16 against `ref` [H, W] (edges repeated), cost SAD + 4 (|dy| +
// |dx|); the first minimum in raster order (dy, then dx) wins.
kernel void cops_motion(device const short* y [[buffer(0)]],
                        device const uchar* ref [[buffer(1)]],
                        device int* mv [[buffer(2)]],
                        device int* cm [[buffer(3)]],
                        constant CopsP& p [[buffer(4)]],
                        uint2 mb [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]])
{
  threadgroup short tg_x[256];
  threadgroup short tg_w[48 * 48];
  threadgroup int tg_bc[256];
  threadgroup int tg_bp[256];
  const int x0 = 16 * mb.x, y0 = 16 * mb.y;
  tg_x[t] = (short)y_at_(y, p, y0 + t / 16, x0 + t % 16);
  for (uint k = t; k < 48 * 48; k += 256) {
    const int wy = clamp(y0 - 16 + (int)(k / 48), 0, p.H - 1);
    const int wx = clamp(x0 - 16 + (int)(k % 48), 0, p.W - 1);
    tg_w[k] = (short)ref[(ulong)wy * p.W + wx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int best = 0x7fffffff, bp = 0x7fffffff;
  for (int q = (int)t; q < 33 * 33; q += 256) {
    const int dy = q / 33 - 16, dx = q % 33 - 16;
    int s = 0;
    for (int r = 0; r < 16; ++r) {
      for (int c = 0; c < 16; ++c) {
        s += abs((int)tg_x[r * 16 + c] -
                 (int)tg_w[(r + 16 + dy) * 48 + c + 16 + dx]);
      }
    }
    s += 4 * (abs(dy) + abs(dx));
    if (s < best) { best = s; bp = q; }
  }
  tg_bc[t] = best;
  tg_bp[t] = bp;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h = 128; h > 0; h >>= 1) {
    if (t < h) {
      const int c2 = tg_bc[t + h], p2 = tg_bp[t + h];
      if (c2 < tg_bc[t] || (c2 == tg_bc[t] && p2 < tg_bp[t])) {
        tg_bc[t] = c2;
        tg_bp[t] = p2;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) {
    const int m = mb.y * p.MW + mb.x;
    mv[2 * m] = tg_bp[0] / 33 - 16;
    mv[2 * m + 1] = tg_bp[0] % 33 - 16;
    cm[m] = tg_bc[0];
  }
}

// ---- inter coding, the skip probe and the decision ---------------------

inline int median3_(int a, int b, int c)
{
  return max(min(a, b), min(max(a, b), c));
}

inline int ref_at_(device const uchar* ref, constant CopsP& p, int yy, int x)
{
  yy = clamp(yy, 0, p.H - 1);
  x = clamp(x, 0, p.W - 1);
  return ref[(ulong)yy * p.W + x];
}

// A thread's 4 x 4 block of the residual against `ref` at (dy, dx),
// coded inter (bias 11/64): the levels and the block's decimation score.
inline int inter_levels_(device const short* y, device const uchar* ref,
                         constant CopsP& p, int x0, int y0, int br, int bc,
                         int dy, int dx, thread int* lv, thread int* pr)
{
  int d[16];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      const int yy = y0 + 4 * br + r, xx = x0 + 4 * bc + c;
      pr[r * 4 + c] = ref_at_(ref, p, yy + dy, xx + dx);
      d[r * 4 + c] = y_at_(y, p, yy, xx) - pr[r * 4 + c];
    }
  }
  fwd4_(d);
  const int q6 = p.qp % 6, qb = 15 + p.qp / 6;
  bool big = false;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const int k = i * 4 + j;
      lv[k] = quant_(d[k], kMF[q6][cls_(i, j)], qb, 11);
      big = big || abs(lv[k]) > 1;
    }
  }
  if (big) { return 9; }
  int s = 0, prev = -1;
  for (int z = 0; z < 16; ++z) {
    if (lv[kZZ[z]] != 0) {
      s += kDS4[z - prev - 1];
      prev = z;
    }
  }
  return s;
}

kernel void cops_inter(device const short* y [[buffer(0)]],
                       device const uchar* ref [[buffer(1)]],
                       device const int* mv [[buffer(2)]],
                       device const int* cm [[buffer(3)]],
                       device const int* ci [[buffer(4)]],
                       device const int* ires [[buffer(5)]],
                       device const uchar* irec [[buffer(6)]],
                       device uchar* rec [[buffer(7)]],
                       device int* motion [[buffer(8)]],
                       device int* residual [[buffer(9)]],
                       device uchar* skip [[buffer(10)]],
                       constant CopsP& p [[buffer(11)]],
                       uint2 mb [[threadgroup_position_in_grid]],
                       uint bi [[thread_index_in_threadgroup]])
{
  threadgroup int tg_s[2][16];
  threadgroup int tg_nz[2][16];
  threadgroup int tg_res[16];
  const int mx = mb.x, my = mb.y, m = my * p.MW + mx;
  const int x0 = 16 * mx, y0 = 16 * my;
  const int br = bi / 4, bc = bi % 4;
  const int dy = mv[2 * m], dx = mv[2 * m + 1];
  // The skip probe's vector: the median of the left, top and top-right
  // macroblocks' searched vectors (0 where there is none).
  int l[2] = {0, 0}, tp[2] = {0, 0}, tr[2] = {0, 0};
  if (mx > 0) { l[0] = mv[2 * (m - 1)]; l[1] = mv[2 * (m - 1) + 1]; }
  if (my > 0) {
    tp[0] = mv[2 * (m - p.MW)];
    tp[1] = mv[2 * (m - p.MW) + 1];
    if (mx + 1 < p.MW) {
      tr[0] = mv[2 * (m - p.MW + 1)];
      tr[1] = mv[2 * (m - p.MW + 1) + 1];
    }
  }
  const int sy = clamp(median3_(l[0], tp[0], tr[0]), -16, 16);
  const int sx = clamp(median3_(l[1], tp[1], tr[1]), -16, 16);
  int lv[16], pr[16], lvs[16], prs[16];
  tg_s[0][bi] = inter_levels_(y, ref, p, x0, y0, br, bc, dy, dx, lv, pr);
  tg_s[1][bi] = inter_levels_(y, ref, p, x0, y0, br, bc, sy, sx, lvs,
                              prs);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int s0 = 0, s1 = 0;
  for (int k = 0; k < 16; ++k) { s0 += tg_s[0][k]; s1 += tg_s[1][k]; }
  const bool keep0 = s0 >= 6, keep1 = s1 >= 6;
  int nz0 = 0, nz1 = 0;
  for (int k = 0; k < 16; ++k) {
    if (!keep0) { lv[k] = 0; }
    if (!keep1) { lvs[k] = 0; }
    nz0 |= lv[k] != 0;
    nz1 |= lvs[k] != 0;
  }
  tg_nz[0][bi] = nz0;
  tg_nz[1][bi] = nz1;
  // The P residual at the searched vector, decoded.
  const int q6 = p.qp % 6, qd = p.qp / 6;
  int d[16];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      d[i * 4 + j] = (lv[i * 4 + j] * kV[q6][cls_(i, j)]) << qd;
    }
  }
  inv4_(d);
  int s = 0;
  for (int k = 0; k < 16; ++k) { s += abs(d[k]); }
  tg_res[bi] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool nzs = false;
  int rp = 0;
  for (int k = 0; k < 16; ++k) {
    nzs = nzs || tg_nz[1][k] != 0;
    rp += tg_res[k];
  }
  const bool sk = !nzs;
  const bool intra = ci[m] < cm[m] && nzs;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      const int k = r * 4 + c;
      const ulong at = (ulong)(y0 + 4 * br + r) * p.W + x0 + 4 * bc + c;
      rec[at] = intra ? irec[at]
                : sk  ? (uchar)prs[k]
                      : (uchar)clamp(pr[k] + d[k], 0, 255);
    }
  }
  if (bi == 0) {
    const ulong o = (ulong)p.frame * p.MH * p.MW + m;
    motion[o] = (intra || sk) ? 0 : dy * dy + dx * dx;
    residual[o] = intra ? ires[m] : rp;
    skip[o] = sk ? 1 : 0;
  }
}
