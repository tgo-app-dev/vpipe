// magi2_experts.h -- MAGI-2-preview's routed experts without matrix cores:
// the STAGED simdgroup kernel's body over a weight policy (the bf16
// weight, or a model-quantize pack's affine codes widened as they are
// read), its constants and swiglu7 -- shared by magi2.metal (the bf16
// kernels) and magi2_q.metal (the packed twins). Include after `elt` is
// defined. The packed twins live in a library of their own: compiled into
// magi2_bf16 they cost every user of it device memory at its first
// dispatch (MEASURED: a turbo decode grew 350.0 MB against 332.7 with
// them there, the library 260 KB against 225).
#ifndef VPIPE_MAGI2_EXPERTS_H
#define VPIPE_MAGI2_EXPERTS_H

// swiglu7: gate clamped above at 7, up to [-7, 7]; gate sigmoid(1.702
// gate) (up + 1).
static inline float
magi2_swiglu7(float g, float u)
{
  g = min(g, 7.0f);
  u = clamp(u, -7.0f, 7.0f);
  return g / (1.0f + exp(-1.702f * g)) * (u + 1.0f);
}

// The expert kernels' tile and the MoE head's width.
constant constexpr int kMagi2Tm = 32;
constant constexpr int kMagi2Dh = 256;
// The staged kernel's hidden chunk and its K staging depths.
constant constexpr int kMagi2Se = 64;     // the hidden chunk
constant constexpr int kMagi2Ska = 32;    // g / u's K staging depth
constant constexpr int kMagi2Skd = 16;    // y's K staging depth

// A weight matrix [rows, cols] (row-major) of one expert, 8 values of a
// row at a time (16 bytes of the element type).
struct Magi2WBf16 {
  const device elt* w;
  int cols;
  inline uint4 load8(long r, int c) const
  {
    return *(const device uint4*)(w + r * cols + c);
  }
};

// The same over affine codes of B bits along the columns (groups of 64),
// each value fma(scale, code, bias) in f32 rounded once to the element
// type: what a dequant to the element type hands the bf16 kernel.
template <int B>
struct Magi2WAff {
  const device uint* q;
  const device elt* s;
  const device elt* z;
  int cols;
  inline uint4 load8(long r, int c) const
  {
    const int wpr = cols * B / 32, gpr = cols / 64;
    const float sv = (float)s[r * gpr + c / 64];
    const float zv = (float)z[r * gpr + c / 64];
    uint w0, w1;
    if (B == 8) {
      w0 = q[r * wpr + c / 4];
      w1 = q[r * wpr + c / 4 + 1];
    } else {
      w0 = q[r * wpr + c / 8];
      w1 = w0 >> 16;
    }
    vec<elt, 4> lo, hi;
    for (short j = 0; j < 4; ++j) {
      const uint a = B == 8 ? (w0 >> (8 * j)) & 0xFFu : (w0 >> (4 * j)) & 0xFu;
      const uint b = B == 8 ? (w1 >> (8 * j)) & 0xFFu : (w1 >> (4 * j)) & 0xFu;
      lo[j] = (elt)fma(sv, (float)a, zv);
      hi[j] = (elt)fma(sv, (float)b, zv);
    }
    const uint2 l = as_type<uint2>(lo), h = as_type<uint2>(hi);
    return uint4(l.x, l.y, h.x, h.y);
  }
};

template <typename WL>
inline void
magi2_expert_tg_body(const device elt* X, const device int* srow,
                     const device int* sdst, const device float* prob,
                     const device int* tile2e, thread const WL& Lg,
                     thread const WL& Lu, thread const WL& Ld,
                     device float* Y, const int I, uint tile, uint lid,
                     uint sg, uint sl, threadgroup elt* As,
                     threadgroup elt* Hs, threadgroup elt* Bs)
{
  constexpr int TM = kMagi2Tm, DH = kMagi2Dh, DE = kMagi2Se;
  constexpr int SKA = kMagi2Ska, SKD = kMagi2Skd;
  constexpr int ALD = SKA + 8, HLD = DE + 8, BLA = DE + 8, BLD = DH + 8;
  constexpr int NT = 256;
  const int e = tile2e[tile];
  if (e < 0) { return; }
  // Bs: g / u's [32 x BLA] slices of Wg and Wu, or y's [16 x BLD] of Wd.
  const int s0 = (int)tile * TM;
  // This thread's share of the gathered rows' K slices: row ar, vector av.
  const device elt* xa = nullptr;
  int ar = 0, av = 0;
  if ((int)lid < TM * (SKA / 8)) {
    ar = (int)lid / (SKA / 8);
    av = (int)lid % (SKA / 8);
    const int row = srow[s0 + ar];
    xa = row >= 0 ? X + (long)row * DH + 8 * av : nullptr;
  }
  // the expert's rows of each weight: Wg / Wu [256, I], Wd [I, 256]
  const long eg = (long)e * DH, ed = (long)e * I;
  // The accumulators' element layout: (row fm, columns fn, fn + 1).
  const short qid = (short)(sl / 4);
  const short fm = (qid & 4) + (short)((sl / 2) % 4);
  const short fn = (qid & 2) * 2 + (short)(sl % 2) * 2;
  const int gr = ((int)sg / 4) * 16, gc = ((int)sg % 4) * 16;
  const int yc = (int)sg * 32;
  simdgroup_matrix<float, 8, 8> y[4][4];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      y[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  for (int c0 = 0; c0 < I; c0 += DE) {
    simdgroup_matrix<float, 8, 8> g[2][2], u[2][2];
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        g[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        u[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }
    for (int k0 = 0; k0 < DH; k0 += SKA) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if ((int)lid < TM * (SKA / 8)) {
        *(threadgroup uint4*)(As + ar * ALD + 8 * av) =
            xa != nullptr ? *(const device uint4*)(xa + k0) : uint4(0);
      }
      // Wg's and Wu's [32 x 64] slices: 2 x 32 rows of 8 vectors.
      for (int i = (int)lid; i < 2 * SKA * (DE / 8); i += NT) {
        const int m = i / (SKA * (DE / 8));
        const int q = i % (SKA * (DE / 8));
        const int r = q / (DE / 8), v = q % (DE / 8);
        *(threadgroup uint4*)(Bs + (m * SKA + r) * BLA + 8 * v) =
            (m == 0 ? Lg : Lu).load8(eg + k0 + r, c0 + 8 * v);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kk = 0; kk < SKA; kk += 8) {
        simdgroup_matrix<elt, 8, 8> a[2], bg[2], bu[2];
        for (int i = 0; i < 2; ++i) {
          simdgroup_load(a[i], As + (gr + 8 * i) * ALD + kk, ALD);
        }
        for (int j = 0; j < 2; ++j) {
          simdgroup_load(bg[j], Bs + kk * BLA + gc + 8 * j, BLA);
          simdgroup_load(bu[j], Bs + (SKA + kk) * BLA + gc + 8 * j, BLA);
        }
        for (int i = 0; i < 2; ++i) {
          for (int j = 0; j < 2; ++j) {
            simdgroup_multiply_accumulate(g[i][j], a[i], bg[j], g[i][j]);
            simdgroup_multiply_accumulate(u[i][j], a[i], bu[j], u[i][j]);
          }
        }
      }
    }
    // swiglu7 on the registers, into this simdgroup's 16 x 16 of h.
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        const thread auto& gv = g[i][j].thread_elements();
        const thread auto& uv = u[i][j].thread_elements();
        threadgroup elt* hr =
            Hs + (gr + 8 * i + fm) * HLD + gc + 8 * j + fn;
        hr[0] = (elt)magi2_swiglu7(gv[0], uv[0]);
        hr[1] = (elt)magi2_swiglu7(gv[1], uv[1]);
      }
    }
    for (int kd0 = 0; kd0 < DE; kd0 += SKD) {
      // (The first barrier also orders every simdgroup's h before reads.)
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = (int)lid; i < SKD * (DH / 8); i += NT) {
        const int r = i / (DH / 8), v = i % (DH / 8);
        *(threadgroup uint4*)(Bs + r * BLD + 8 * v) =
            Ld.load8(ed + c0 + kd0 + r, 8 * v);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kk = 0; kk < SKD; kk += 8) {
        simdgroup_matrix<elt, 8, 8> a[4], b[4];
        for (int i = 0; i < 4; ++i) {
          simdgroup_load(a[i], Hs + (8 * i) * HLD + kd0 + kk, HLD);
        }
        for (int j = 0; j < 4; ++j) {
          simdgroup_load(b[j], Bs + kk * BLD + yc + 8 * j, BLD);
        }
        for (int i = 0; i < 4; ++i) {
          for (int j = 0; j < 4; ++j) {
            simdgroup_multiply_accumulate(y[i][j], a[i], b[j], y[i][j]);
          }
        }
      }
    }
  }
  // Out: y times the pair's prob at the slot's row, f32, from the
  // registers.
  for (int i = 0; i < 4; ++i) {
    const int slot = s0 + 8 * i + fm;
    const int p = sdst[slot];
    if (p < 0) { continue; }
    const float pr = prob[p];
    device float* o = Y + (long)slot * DH + yc + fn;
    for (int j = 0; j < 4; ++j) {
      const thread auto& yv = y[i][j].thread_elements();
      o[8 * j] = yv[0] * pr;
      o[8 * j + 1] = yv[1] * pr;
    }
  }
}

#endif  // VPIPE_MAGI2_EXPERTS_H
