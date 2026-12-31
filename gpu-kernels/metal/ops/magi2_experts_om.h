// magi2_experts_om.h -- MAGI-2's routed experts without matrix cores: the
// staged simdgroup kernel over OUTPUT-MAJOR weights, as sand-ai/MAGI-2
// stores them -- W_gate_up [E, 2f, d] (an expert's f gate rows, then its f
// up rows; each row d inputs) and W_down [E, d, f] -- at a head width DH
// of whole 32s (512 in the release). Include after magi2_experts.h.
//
// One threadgroup a 32-row tile of one expert, DH / 32 simdgroups, each
// owning 32 output columns of y:
//   g, u [32, 64] = x [32, DH] Wg / Wu^T     K staged 32 at a time
//   h = swiglu7(g, u) (the element type)     into Hs
//   y [32, DH] += h Wd^T [64, DH]            K staged 8 at a time
// A weight row's inputs are contiguous: each thread reads 8 of them (16
// bytes) and scatters them into the [k][n] staging the simdgroup loads
// read -- the products and their order the preview's kernel's.
#ifndef VPIPE_MAGI2_EXPERTS_OM_H
#define VPIPE_MAGI2_EXPERTS_OM_H

constant constexpr int kMagi2OmSkd = 8;   // y's K staging depth

template <int DH>
inline void
magi2_expert_om_body(const device elt* X, const device int* srow,
                     const device int* sdst, const device float* prob,
                     const device int* tile2e, const device elt* Wgu,
                     const device elt* Wd, device float* Y, const int I,
                     const int gh, const int oh, uint tile, uint lid, uint sg, uint sl,
                     threadgroup elt* As, threadgroup elt* Hs,
                     threadgroup elt* Bs)
{
  constexpr int TM = kMagi2Tm, DE = kMagi2Se;
  constexpr int SKA = kMagi2Ska, SKD = kMagi2OmSkd;
  constexpr int NSG = DH / 32, NT = 32 * NSG;
  constexpr int NC = NSG / 2;          // g / u's column groups
  constexpr int CW = DE / NC;          // ...each this wide
  constexpr int JB = CW / 8;           // ...in 8-wide blocks
  constexpr int ALD = SKA + 8, HLD = DE + 8, BLA = DE + 8, BLD = DH + 8;
  static_assert(DH % 64 == 0 && NC >= 1 && CW % 8 == 0, "head width");
  const int e = tile2e[tile];
  if (e < 0) { return; }
  const int s0 = (int)tile * TM;
  const device elt* xa = nullptr;
  int ar = 0, av = 0;
  if ((int)lid < TM * (SKA / 8)) {
    ar = (int)lid / (SKA / 8);
    av = (int)lid % (SKA / 8);
    // A pick's row is (token, head of gh); X is (token, head of oh) where
    // a group's heads are some of a token's (oh 0: the same rows).
    const int row = srow[s0 + ar];
    const long xr = oh > 0 ? (long)(row / gh) * oh + row % gh : (long)row;
    xa = row >= 0 ? X + xr * DH + 8 * av : nullptr;
  }
  // The expert's rows: Wgu [2I, DH] (gate rows, then up), Wd [DH, I].
  const device elt* wgu = Wgu + (long)e * 2 * I * DH;
  const device elt* wd = Wd + (long)e * DH * I;
  const short qid = (short)(sl / 4);
  const short fm = (qid & 4) + (short)((sl / 2) % 4);
  const short fn = (qid & 2) * 2 + (short)(sl % 2) * 2;
  const int gr = ((int)sg / NC) * 16, gc = ((int)sg % NC) * CW;
  const int yc = (int)sg * 32;
  simdgroup_matrix<float, 8, 8> y[4][4];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      y[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  for (int c0 = 0; c0 < I; c0 += DE) {
    simdgroup_matrix<float, 8, 8> g[2][JB], u[2][JB];
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < JB; ++j) {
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
      // The gate's and up's 64 rows of this chunk, 32 inputs each: a
      // thread 8 inputs of one row, scattered to Bs[(m SKA + k), c].
      for (int i = (int)lid; i < 2 * DE * (SKA / 8); i += NT) {
        const int rr = i / (SKA / 8), v = i % (SKA / 8);
        const int m = rr / DE, cc = rr % DE;
        const long wr = (long)(m * I + c0 + cc) * DH + k0 + 8 * v;
        const vec<elt, 8> w8 = *(const device vec<elt, 8>*)(wgu + wr);
        threadgroup elt* bp = Bs + (m * SKA + 8 * v) * BLA + cc;
        for (int q = 0; q < 8; ++q) { bp[q * BLA] = w8[q]; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kk = 0; kk < SKA; kk += 8) {
        simdgroup_matrix<elt, 8, 8> a[2], bg[JB], bu[JB];
        for (int i = 0; i < 2; ++i) {
          simdgroup_load(a[i], As + (gr + 8 * i) * ALD + kk, ALD);
        }
        for (int j = 0; j < JB; ++j) {
          simdgroup_load(bg[j], Bs + kk * BLA + gc + 8 * j, BLA);
          simdgroup_load(bu[j], Bs + (SKA + kk) * BLA + gc + 8 * j, BLA);
        }
        for (int i = 0; i < 2; ++i) {
          for (int j = 0; j < JB; ++j) {
            simdgroup_multiply_accumulate(g[i][j], a[i], bg[j], g[i][j]);
            simdgroup_multiply_accumulate(u[i][j], a[i], bu[j], u[i][j]);
          }
        }
      }
    }
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < JB; ++j) {
        const thread auto& gv = g[i][j].thread_elements();
        const thread auto& uv = u[i][j].thread_elements();
        threadgroup elt* hr =
            Hs + (gr + 8 * i + fm) * HLD + gc + 8 * j + fn;
        hr[0] = (elt)magi2_swiglu7(gv[0], uv[0]);
        hr[1] = (elt)magi2_swiglu7(gv[1], uv[1]);
      }
    }
    for (int kd0 = 0; kd0 < DE; kd0 += SKD) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Wd's DH rows, this chunk's 8 inputs each: a thread a row.
      for (int i = (int)lid; i < DH; i += NT) {
        const vec<elt, 8> w8 = *(const device vec<elt, 8>*)(
            wd + (long)i * I + c0 + kd0);
        for (int q = 0; q < 8; ++q) { Bs[q * BLD + i] = w8[q]; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_matrix<elt, 8, 8> a[4], b[4];
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(a[i], Hs + (8 * i) * HLD + kd0, HLD);
      }
      for (int j = 0; j < 4; ++j) {
        simdgroup_load(b[j], Bs + yc + 8 * j, BLD);
      }
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          simdgroup_multiply_accumulate(y[i][j], a[i], b[j], y[i][j]);
        }
      }
    }
  }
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

#endif  // VPIPE_MAGI2_EXPERTS_OM_H
