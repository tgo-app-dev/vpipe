// spark_attn.metal -- Spark-Attn's reblocking, routing and anchor
// summaries (generative-models/shared/spark-attention.h). The attention
// itself is not here: both halves run on the tree's steel flash kernel
// (the exact blocks through has_spans, the anchor summaries through
// has_block_mask + an additive per-key bias), and the two partial
// softmaxes meet in Sol's merge.
//
//   spark_m2           second moments of the other side's samples
//   spark_ridge        + eps * tr / D on their diagonals
//   spark_norm         every segment row's metric norm, squared
//   spark_init         the remainder out (largest norms), the rest in order
//   spark_fit          one node's split direction from 32 landmarks
//   spark_split        one node's rows scored and split at capacity
//   spark_gather       rows into the permuted Q / K / V and the dense Q
//   spark_means        block means of the permuted Q and K (and V)
//   spark_anchor       one representative query a head
//   spark_reweight     the anchor-weighted K, V and log-mass a key block
//   spark_route        top-k key blocks a query block, as steel's CSR
//   spark_scatter      both outputs back to the caller's rows
//
// "Side" s is the order being built: 0 the QUERY order (its rows are q,
// its metric the KEYS' second moment), 1 the KEY order (rows k, metric
// the queries'). Every per-side buffer is [2][H][...].
//
// HEAD BASES ARE 64-BIT: a whole sequence's [H, T, D] passes 2^32
// elements on a long refine (see sol_attn_mma.metal).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif

#define SPARK_BLOCK 64
#define SPARK_MAXD 128
#define SPARK_LMK 32
// Key blocks a routing threadgroup holds scores for (24 KB of keys).
#define SPARK_MAX_NB 6144

// ---- helpers ----------------------------------------------------------

// A float's bits as an unsigned key whose order is the float's.
inline uint
spark_key(float f)
{
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

// Inclusive scan of one uint a thread across the threadgroup; `tg` holds
// at least 32 words. `total` gets the sum.
inline uint
spark_scan(uint x, threadgroup uint* tg, uint lid, uint threads,
           thread uint& total)
{
  const uint lane = lid & 31u, sg = lid >> 5;
  const uint nsg = (threads + 31u) / 32u;
  const uint inc = simd_prefix_inclusive_sum(x);
  if (lane == 31u || lid == threads - 1u) { tg[sg] = inc; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint v = lane < nsg ? tg[lane] : 0u;
    v = simd_prefix_inclusive_sum(v);
    if (lane < nsg) { tg[lane] = v; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = tg[nsg - 1u];
  const uint before = sg > 0 ? tg[sg - 1u] : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return inc + before;
}

// The `want` largest of n keys: returns the threshold key; `need` gets
// how many keys EQUAL to it are among them (the earliest ones).
template <typename KP>
inline uint
spark_select(KP keys, int n, int want, threadgroup atomic_uint* hist,
             threadgroup uint* bcast, uint lid, uint threads,
             thread int& need)
{
  uint prefix = 0u, mask = 0u;
  int remaining = want;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint i = lid; i < 256u; i += threads) {
      atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = (int)lid; i < n; i += (int)threads) {
      const uint kv = keys[i];
      if ((kv & mask) == prefix) {
        atomic_fetch_add_explicit(&hist[(kv >> shift) & 255u], 1u,
                                  memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
      int acc = 0, dsel = 0;
      for (int dgt = 255; dgt >= 0; --dgt) {
        const int c = (int)atomic_load_explicit(&hist[dgt],
                                                memory_order_relaxed);
        if (acc + c >= remaining) { dsel = dgt; break; }
        acc += c;
      }
      bcast[0] = (uint)dsel;
      bcast[1] = (uint)(remaining - acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= bcast[0] << shift;
    mask |= 255u << shift;
    remaining = (int)bcast[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  need = remaining;
  return prefix;
}

// Stable partition of src[0, n) by whether keys[p] is among the `want`
// largest (thr / need from spark_select; ties go to earlier positions):
// selected first when sel_left, last otherwise; each side keeps its
// order. Every thread of the group calls it.
template <typename KP>
inline void
spark_partition(KP keys, const device int* src, device int* dst, int n,
                uint thr, int need, bool sel_left, threadgroup uint* tgs,
                uint lid, uint threads)
{
  const int chunk = (n + (int)threads - 1) / (int)threads;
  const int c0 = min((int)lid * chunk, n);
  const int c1 = min(c0 + chunk, n);
  uint eq = 0u;
  for (int p = c0; p < c1; ++p) { eq += keys[p] == thr ? 1u : 0u; }
  uint tot = 0u;
  const uint eq_before = spark_scan(eq, tgs, lid, threads, tot) - eq;
  uint sel = 0u;
  {
    int r = (int)eq_before;
    for (int p = c0; p < c1; ++p) {
      const uint kv = keys[p];
      const bool s = kv > thr || (kv == thr && r < need);
      if (kv == thr) { ++r; }
      sel += s ? 1u : 0u;
    }
  }
  uint total_sel = 0u;
  const uint sel_before = spark_scan(sel, tgs, lid, threads, total_sel) - sel;
  int r = (int)eq_before;
  int ws = (int)sel_before;
  int wu = c0 - (int)sel_before;
  const int sbase = sel_left ? 0 : n - (int)total_sel;
  const int ubase = sel_left ? (int)total_sel : 0;
  for (int p = c0; p < c1; ++p) {
    const uint kv = keys[p];
    const bool s = kv > thr || (kv == thr && r < need);
    if (kv == thr) { ++r; }
    if (s) { dst[sbase + ws++] = src[p]; }
    else   { dst[ubase + wu++] = src[p]; }
  }
}

// ---- metric ----------------------------------------------------------

// grid (D, H, 2) threadgroups of D threads: m2[s][h][i][j] = mean over the
// samples of x_i x_j, x the OTHER side's rows (s 0: k, s 1: q). The
// samples are segment rows 64 b + 32, b < NB.
kernel void spark_m2(
    const device VPIPE_ELT* q    [[buffer(0)]],
    const device VPIPE_ELT* k    [[buffer(1)]],
    device float*           m2   [[buffer(2)]],
    constant int&           T    [[buffer(3)]],
    constant int&           D    [[buffer(4)]],
    constant int&           seg0 [[buffer(5)]],
    constant int&           NB   [[buffer(6)]],
    constant int&           H    [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  j   [[thread_index_in_threadgroup]])
{
  const int i = (int)tid.x, h = (int)tid.y, s = (int)tid.z;
  if ((int)j >= D) { return; }
  const device VPIPE_ELT* x =
      (s == 0 ? k : q) + (ulong)h * (ulong)T * (ulong)D;
  float acc = 0.0f;
  for (int b = 0; b < NB; ++b) {
    const ulong r = (ulong)(seg0 + b * SPARK_BLOCK + 32) * (ulong)D;
    acc += float(x[r + (ulong)i]) * float(x[r + (ulong)j]);
  }
  m2[(((ulong)s * H + h) * D + i) * D + j] = acc / float(max(NB, 1));
}

// grid (1, H, 2) threadgroups of D threads: + eps * tr(M) / D on the
// diagonal.
kernel void spark_ridge(
    device float*  m2  [[buffer(0)]],
    constant int&  D   [[buffer(1)]],
    constant float& eps [[buffer(2)]],
    constant int&  H   [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  j   [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  threadgroup float part[4];
  const int h = (int)tid.y, s = (int)tid.z;
  device float* m = m2 + ((ulong)s * H + h) * D * D;
  const float dj = (int)j < D ? m[j * D + j] : 0.0f;
  const float ps = simd_sum(dj);
  if (lane == 0) { part[sg] = ps; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tr = 0.0f;
  for (int i = 0; i < (D + 31) / 32; ++i) { tr += part[i]; }
  if ((int)j < D) { m[j * D + j] = dj + eps * tr / float(D); }
}

// grid (ceil(n / 8), H, 2) threadgroups of D threads: n2[s][h][t] =
// x_t^T M x_t for the side's own rows (s 0: q under the keys' metric,
// s 1: k under the queries').
kernel void spark_norm(
    const device VPIPE_ELT* q    [[buffer(0)]],
    const device VPIPE_ELT* k    [[buffer(1)]],
    const device float*     m2   [[buffer(2)]],
    device float*           n2   [[buffer(3)]],
    constant int&           T    [[buffer(4)]],
    constant int&           D    [[buffer(5)]],
    constant int&           seg0 [[buffer(6)]],
    constant int&           n    [[buffer(7)]],
    constant int&           H    [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  j   [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  constexpr int R = 8;
  threadgroup float xs[R][SPARK_MAXD];
  threadgroup float part[4][R];
  const int h = (int)tid.y, s = (int)tid.z;
  const int t0 = (int)tid.x * R;
  const device VPIPE_ELT* x =
      (s == 0 ? q : k) + (ulong)h * (ulong)T * (ulong)D;
  const device float* m = m2 + ((ulong)s * H + h) * D * D;
  for (int r = 0; r < R; ++r) {
    const int t = t0 + r;
    if ((int)j < D) {
      xs[r][j] = t < n ? float(x[(ulong)(seg0 + t) * D + j]) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[R];
  for (int r = 0; r < R; ++r) { acc[r] = 0.0f; }
  if ((int)j < D) {
    for (int i = 0; i < D; ++i) {
      const float mv = m[i * D + j];
      for (int r = 0; r < R; ++r) { acc[r] += mv * xs[r][i]; }
    }
  }
  for (int r = 0; r < R; ++r) {
    const float v = (int)j < D ? acc[r] * xs[r][j] : 0.0f;
    const float ps = simd_sum(v);
    if (lane == 0) { part[sg][r] = ps; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)j < R && t0 + (int)j < n) {
    float tot = 0.0f;
    for (int i = 0; i < (D + 31) / 32; ++i) { tot += part[i][j]; }
    n2[((ulong)s * H + h) * n + t0 + j] = tot;
  }
}

// ---- the reblocking ----------------------------------------------------

// grid (1, H, 2) threadgroups of up to 1024: the side's starting order,
// the segment's rows in raster order with the `R` of largest norm moved
// to the end (ties to the earlier row). `reblock` 0: the identity, the
// remainder the segment's last R rows.
kernel void spark_init(
    const device float* n2      [[buffer(0)]],
    device uint*        keys    [[buffer(1)]],
    device int*         order   [[buffer(2)]],
    device int*         tmp     [[buffer(3)]],
    constant int&       n       [[buffer(4)]],
    constant int&       R       [[buffer(5)]],
    constant int&       reblock [[buffer(6)]],
    constant int&       H       [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]])
{
  const uint threads = tptg.x;
  threadgroup atomic_uint hist[256];
  threadgroup uint bcast[2];
  threadgroup uint tgs[32];
  const int h = (int)tid.y, s = (int)tid.z;
  const ulong base = ((ulong)s * H + h) * (ulong)n;
  device uint* kh = keys + base;
  device int* oh = order + base;
  device int* th = tmp + base;
  if (reblock == 0 || R == 0) {
    for (int t = (int)lid; t < n; t += (int)threads) { oh[t] = t; }
    return;
  }
  for (int t = (int)lid; t < n; t += (int)threads) {
    kh[t] = spark_key(n2[base + t]);
    th[t] = t;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  int need = 0;
  const uint thr = spark_select(kh, n, R, hist, bcast, lid, threads, need);
  spark_partition(kh, th, oh, n, thr, need, /*sel_left=*/false, tgs, lid,
                  threads);
}

struct SparkNode {
  int start;
  int blocks;
  int left;
};

// grid (nodes, H, 2) threadgroups of D threads (D a multiple of 32, at
// most 128): the node's split direction u (in row space; a row's score is
// x.u / ||x||_M), from its 32 landmarks -- the midpoints of 32 equal runs
// of its rows (a node holds at least 128), weighted by run length -- by
// farthest-pair seeds and ITERS capacity-weighted mean updates, all on
// the landmarks' metric Gram matrix G = X M X^T.
//
// EVERY PER-THREAD ARRAY IS INDEXED BY A CONSTANT: the landmark count is
// the kernel's, the loops are unrolled, so P[] and the Gram partials
// stay in registers (indexed by a runtime count they spilled, and this
// kernel ran at ~13x its arithmetic). The two-means runs on one
// simdgroup, a landmark a lane.
kernel void spark_fit(
    const device VPIPE_ELT* q     [[buffer(0)]],
    const device VPIPE_ELT* k     [[buffer(1)]],
    const device float*     m2    [[buffer(2)]],
    const device int*       order [[buffer(3)]],
    const device SparkNode* nodes [[buffer(4)]],
    device float*           u     [[buffer(5)]],
    constant int&           T     [[buffer(6)]],
    constant int&           D     [[buffer(7)]],
    constant int&           seg0  [[buffer(8)]],
    constant int&           n     [[buffer(9)]],
    constant int&           H     [[buffer(10)]],
    constant int&           NODES [[buffer(11)]],
    constant int&           LMK   [[buffer(12)]],
    constant int&           ITERS [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  j   [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  constexpr int L = SPARK_LMK;
  (void)LMK;
  // X first, then (once G is reduced) the Gram matrix in the same words.
  threadgroup float X[L * SPARK_MAXD];
  threadgroup float delta[L];
  const int nd = (int)tid.x, h = (int)tid.y, s = (int)tid.z;
  const SparkNode node = nodes[nd];
  const int len = node.blocks * SPARK_BLOCK;
  const ulong base = ((ulong)s * H + h) * (ulong)n;
  const device VPIPE_ELT* x =
      (s == 0 ? q : k) + (ulong)h * (ulong)T * (ulong)D;
  const device float* m = m2 + ((ulong)s * H + h) * D * D;
  if ((int)j < D) {
    for (int c = 0; c < L; ++c) {
      const long mid = ((long)(2 * c + 1) * len) / (2L * L);
      const int t = order[base + node.start + (int)mid];
      X[c * SPARK_MAXD + j] = float(x[(ulong)(seg0 + t) * D + j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // P = M X^T, this thread's row j (M symmetric: column j read by rows).
  float P[L];
  #pragma unroll
  for (int c = 0; c < L; ++c) { P[c] = 0.0f; }
  if ((int)j < D) {
    for (int i = 0; i < D; ++i) {
      const float mv = m[i * D + j];
      #pragma unroll
      for (int c = 0; c < L; ++c) { P[c] += mv * X[c * SPARK_MAXD + i]; }
    }
  }
  // G[a][c] = sum_j X[a][j] P_j[c]: lane c of each simdgroup keeps its
  // simdgroup's partial of column c for every a.
  float gs[L];
  #pragma unroll
  for (int a = 0; a < L; ++a) {
    const float xa = (int)j < D ? X[a * SPARK_MAXD + j] : 0.0f;
    float mine = 0.0f;
    #pragma unroll
    for (int c = 0; c < L; ++c) {
      const float t = simd_sum(xa * P[c]);
      mine = (int)lane == c ? t : mine;
    }
    gs[a] = mine;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* G = X;   // X is dead
  const int nsg = (D + 31) / 32;
  for (int r = 0; r < nsg; ++r) {
    if ((int)sg == r) {
      #pragma unroll
      for (int a = 0; a < L; ++a) {
        G[a * L + lane] = (r == 0 ? 0.0f : G[a * L + lane]) + gs[a];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // The two-means, lane a = landmark a.
  if (sg == 0) {
    const int a = (int)lane;
    const long lo = (long)a * len / L, hi = (long)(a + 1) * len / L;
    const float w = float(hi - lo);
    const float ga = sqrt(max(G[a * L + a], 1e-30f));
    // Farthest pair by cosine; ties to the first (a, then b) in order.
    float best = -2.0f;
    int bb = 0;
    for (int b = 0; b < L; ++b) {
      const float gb = simd_shuffle(ga, (ushort)b);
      const float dist = 1.0f - G[a * L + b] / (ga * gb);
      if (b > a && dist > best) { best = dist; bb = b; }
    }
    int sa = 0, sb = 1;
    float top = -3.0f;
    for (int r = 0; r < L; ++r) {
      const float br = simd_shuffle(best, (ushort)r);
      const int bbr = simd_shuffle(bb, (ushort)r);
      if (r < L - 1 && br > top) { top = br; sa = r; sb = bbr; }
    }
    float cl = a == sa ? 1.0f : 0.0f;
    float cr = a == sb ? 1.0f : 0.0f;
    const float cap = float(node.left * SPARK_BLOCK);
    float nl = 1.0f, nr = 1.0f;
    for (int it = 0; it <= ITERS; ++it) {
      float gl = 0.0f, gr = 0.0f;
      for (int b = 0; b < L; ++b) {
        const float g = G[a * L + b];
        gl += g * simd_shuffle(cl, (ushort)b);
        gr += g * simd_shuffle(cr, (ushort)b);
      }
      nl = sqrt(max(simd_sum(cl * gl), 1e-30f));
      nr = sqrt(max(simd_sum(cr * gr), 1e-30f));
      if (it == ITERS) { break; }
      const float dif = (gl / nl - gr / nr) / ga;
      // Weight placed before this landmark in a stable descending order.
      float before = 0.0f;
      for (int b = 0; b < L; ++b) {
        const float db = simd_shuffle(dif, (ushort)b);
        const float wb = simd_shuffle(w, (ushort)b);
        if (db > dif || (db == dif && b < a)) { before += wb; }
      }
      const float take = clamp(cap - before, 0.0f, w);
      const float wl = simd_sum(take), wr = simd_sum(w - take);
      cl = wl > 0.0f ? take / wl : 0.0f;
      cr = wr > 0.0f ? (w - take) / wr : 0.0f;
    }
    delta[a] = cl / nl - cr / nr;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)j < D) {
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < L; ++c) { acc += P[c] * delta[c]; }
    u[(((ulong)s * H + h) * NODES + nd) * D + j] = acc;
  }
}

// grid (nodes, H, 2) threadgroups of any multiple of 32 up to 1024: the
// node's rows scored by u and split -- the `left * 64` highest first,
// ties to the earlier position, each child in its parent's order.
kernel void spark_split(
    const device VPIPE_ELT* q     [[buffer(0)]],
    const device VPIPE_ELT* k     [[buffer(1)]],
    const device float*     n2    [[buffer(2)]],
    device int*             order [[buffer(3)]],
    device int*             tmp   [[buffer(4)]],
    device uint*            keys  [[buffer(5)]],
    const device SparkNode* nodes [[buffer(6)]],
    const device float*     u     [[buffer(7)]],
    constant int&           T     [[buffer(8)]],
    constant int&           D     [[buffer(9)]],
    constant int&           seg0  [[buffer(10)]],
    constant int&           n     [[buffer(11)]],
    constant int&           H     [[buffer(12)]],
    constant int&           NODES [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]])
{
  const uint threads = tptg.x;
  threadgroup float us[SPARK_MAXD];
  threadgroup atomic_uint hist[256];
  threadgroup uint bcast[2];
  threadgroup uint tgs[32];
  const int nd = (int)tid.x, h = (int)tid.y, s = (int)tid.z;
  const SparkNode node = nodes[nd];
  const int len = node.blocks * SPARK_BLOCK;
  const ulong base = ((ulong)s * H + h) * (ulong)n + (ulong)node.start;
  device int* oh = order + base;
  device int* th = tmp + base;
  device uint* kh = keys + base;
  const device float* nh = n2 + ((ulong)s * H + h) * (ulong)n;
  const device VPIPE_ELT* x =
      (s == 0 ? q : k) + (ulong)h * (ulong)T * (ulong)D;
  for (int i = (int)lid; i < D; i += (int)threads) {
    us[i] = u[(((ulong)s * H + h) * NODES + nd) * D + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = (int)lid; p < len; p += (int)threads) {
    const int t = oh[p];
    const device VPIPE_ELT* xr = x + (ulong)(seg0 + t) * D;
    float acc = 0.0f;
    for (int i = 0; i < D; ++i) { acc += float(xr[i]) * us[i]; }
    kh[p] = spark_key(acc * rsqrt(max(nh[t], 1e-30f)));
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  int need = 0;
  const uint thr = spark_select(kh, len, node.left * SPARK_BLOCK, hist,
                                bcast, lid, threads, need);
  spark_partition(kh, oh, th, len, thr, need, /*sel_left=*/true, tgs, lid,
                  threads);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (int p = (int)lid; p < len; p += (int)threads) { oh[p] = th[p]; }
}

// ---- the permuted operands -------------------------------------------

// A segment-outside row by its index among them: [0, seg0) then
// [seg0 + n, T).
inline int
spark_outside(int o, int seg0, int n)
{
  return o < seg0 ? o : o + n;
}

// grid (rows, H) threads, one row a thread, D a multiple of 8. MODE 0:
// Qp = the placed queries (rows P). 1: Kp / Vp = the placed keys, then
// every row outside the segment, then the key remainder (P + T - n + R).
// 2: Qd = every row outside the segment, then the query remainder.
kernel void spark_gather(
    const device VPIPE_ELT* a     [[buffer(0)]],
    const device VPIPE_ELT* b     [[buffer(1)]],
    device VPIPE_ELT*       da    [[buffer(2)]],
    device VPIPE_ELT*       db    [[buffer(3)]],
    const device int*       order [[buffer(4)]],
    constant int&           T     [[buffer(5)]],
    constant int&           D     [[buffer(6)]],
    constant int&           seg0  [[buffer(7)]],
    constant int&           n     [[buffer(8)]],
    constant int&           rows  [[buffer(9)]],
    constant int&           mode  [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int i = (int)gid.x, h = (int)gid.y;
  if (i >= rows) { return; }
  const device int* oh = order + (ulong)h * (ulong)n;
  const int P = (n / SPARK_BLOCK) * SPARK_BLOCK;
  const int out = T - n;
  int src;
  if (mode == 0) {
    src = seg0 + oh[i];
  } else if (mode == 1) {
    src = i < P ? seg0 + oh[i]
          : i < P + out ? spark_outside(i - P, seg0, n)
                        : seg0 + oh[P + (i - P - out)];
  } else {
    src = i < out ? spark_outside(i, seg0, n) : seg0 + oh[P + (i - out)];
  }
  const device uint4* sa =
      (const device uint4*)(a + ((ulong)h * T + src) * D);
  device uint4* ta = (device uint4*)(da + ((ulong)h * rows + i) * D);
  const int w = D * (int)sizeof(VPIPE_ELT) / 16;
  for (int c = 0; c < w; ++c) { ta[c] = sa[c]; }
  if (mode == 1) {
    const device uint4* sb =
        (const device uint4*)(b + ((ulong)h * T + src) * D);
    device uint4* tb = (device uint4*)(db + ((ulong)h * rows + i) * D);
    for (int c = 0; c < w; ++c) { tb[c] = sb[c]; }
  }
}

// grid (NB, H) threadgroups of D threads: qc / kc, the block means of the
// placed queries and keys (f32 [H, NB, D]); without reweighting also the
// summaries the plain mean gives (ak = kc, av = the value mean, bias
// log 64).
kernel void spark_means(
    const device VPIPE_ELT* qp   [[buffer(0)]],
    const device VPIPE_ELT* kp   [[buffer(1)]],
    const device VPIPE_ELT* vp   [[buffer(2)]],
    device float*           qc   [[buffer(3)]],
    device float*           kc   [[buffer(4)]],
    device VPIPE_ELT*       ak   [[buffer(5)]],
    device VPIPE_ELT*       av   [[buffer(6)]],
    device VPIPE_ELT*       bias [[buffer(7)]],
    constant int&           D    [[buffer(8)]],
    constant int&           P    [[buffer(9)]],
    constant int&           KR   [[buffer(10)]],
    constant int&           NB   [[buffer(11)]],
    constant int&           plain [[buffer(12)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  c   [[thread_index_in_threadgroup]])
{
  const int b = (int)tid.x, h = (int)tid.y;
  if ((int)c >= D) { return; }
  const ulong qrow = ((ulong)h * P + (ulong)b * SPARK_BLOCK) * D + c;
  const ulong krow = ((ulong)h * KR + (ulong)b * SPARK_BLOCK) * D + c;
  float sq = 0.0f, sk = 0.0f, sv = 0.0f;
  for (int i = 0; i < SPARK_BLOCK; ++i) {
    sq += float(qp[qrow + (ulong)i * D]);
    sk += float(kp[krow + (ulong)i * D]);
    if (plain != 0) { sv += float(vp[krow + (ulong)i * D]); }
  }
  const ulong o = ((ulong)h * NB + b) * D + c;
  qc[o] = sq / SPARK_BLOCK;
  kc[o] = sk / SPARK_BLOCK;
  if (plain != 0) {
    ak[o] = VPIPE_ELT(sk / SPARK_BLOCK);
    av[o] = VPIPE_ELT(sv / SPARK_BLOCK);
    if (c == 0) { bias[(ulong)h * NB + b] = VPIPE_ELT(log(64.0f)); }
  }
}

// grid (1, H) threadgroups of D threads: the anchor, the mean of every
// placed query, rounded to the element type (the release stores it so).
kernel void spark_anchor(
    const device float* qc     [[buffer(0)]],
    device float*       anchor [[buffer(1)]],
    constant int&       D      [[buffer(2)]],
    constant int&       NB     [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  c   [[thread_index_in_threadgroup]])
{
  const int h = (int)tid.y;
  if ((int)c >= D) { return; }
  float acc = 0.0f;
  for (int b = 0; b < NB; ++b) { acc += qc[((ulong)h * NB + b) * D + c]; }
  anchor[(ulong)h * D + c] = float(VPIPE_ELT(acc / float(NB)));
}

// grid (NB, H) threadgroups of 64 threads, a key each: p = softmax over
// the block of scale * a.k; ak = sum p k, av = sum p v (element type);
// bias = logsumexp - scale * a.ak, with ak as stored.
kernel void spark_reweight(
    const device VPIPE_ELT* kp     [[buffer(0)]],
    const device VPIPE_ELT* vp     [[buffer(1)]],
    const device float*     anchor [[buffer(2)]],
    device VPIPE_ELT*       ak     [[buffer(3)]],
    device VPIPE_ELT*       av     [[buffer(4)]],
    device VPIPE_ELT*       bias   [[buffer(5)]],
    constant int&           D      [[buffer(6)]],
    constant int&           KR     [[buffer(7)]],
    constant int&           NB     [[buffer(8)]],
    constant float&         scale  [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  i   [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
  threadgroup float pz[SPARK_BLOCK];
  threadgroup float red[2];
  threadgroup float aks[SPARK_MAXD];
  const int b = (int)tid.x, h = (int)tid.y;
  const device float* a = anchor + (ulong)h * D;
  const ulong row0 = ((ulong)h * KR + (ulong)b * SPARK_BLOCK) * D;
  const device VPIPE_ELT* kr = kp + row0 + (ulong)i * D;
  float z = 0.0f;
  for (int c = 0; c < D; ++c) { z += a[c] * float(kr[c]); }
  z *= scale;
  const float m1 = simd_max(z);
  if (lane == 0) { red[sg] = m1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mx = max(red[0], red[1]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float p = exp(z - mx);
  pz[i] = p;
  const float s1 = simd_sum(p);
  if (lane == 0) { red[sg] = s1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float den = red[0] + red[1];
  const ulong o = ((ulong)h * NB + b) * D;
  for (int c = (int)i; c < D; c += SPARK_BLOCK) {
    float sk = 0.0f, sv = 0.0f;
    for (int t = 0; t < SPARK_BLOCK; ++t) {
      sk += pz[t] * float(kp[row0 + (ulong)t * D + c]);
      sv += pz[t] * float(vp[row0 + (ulong)t * D + c]);
    }
    const VPIPE_ELT ke = VPIPE_ELT(sk / den);
    ak[o + c] = ke;
    av[o + c] = VPIPE_ELT(sv / den);
    aks[c] = float(ke);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dp = 0.0f;
  for (int c = (int)i; c < D; c += SPARK_BLOCK) { dp += a[c] * aks[c]; }
  const float d1 = simd_sum(dp);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) { red[sg] = d1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0) {
    const float dot = red[0] + red[1];
    bias[(ulong)h * NB + b] = VPIPE_ELT(mx + log(den) - scale * dot);
  }
}

// grid (NB, H) threadgroups of 256: query block qb keeps the KK key
// blocks whose means score highest against its mean (ties to the lower
// block), ascending, as steel's block-sparse list: every steel query
// block of it (NSQ of them) visits those blocks' PER steel key blocks
// each, then the sink's [SINK0, SINK1). Row lengths are all LEN, so the
// offsets are closed-form; `flags` ([H, NQS, NB] bytes, nonzero kept)
// masks the kept blocks out of the summary half.
// The routing's body, for a square call (NBQ == NBK == NB: spark_route)
// and a rectangular one (spark_route_rect). Query blocks NBQ, key blocks
// NBK; every array the square kernel indexes by NB is indexed here by the
// side it belongs to.
inline void
spark_route_body(const device float* qc, const device float* kc,
                 device int* qb_off, device int* qb_blk, device uchar* flags,
                 int D, int NBQ, int NBK, int KK, int NSQ, int PER,
                 int SINK0, int SINK1, uint3 tid, uint lid, uint3 tptg,
                 threadgroup uint* tk, threadgroup float* qs,
                 threadgroup atomic_uint* hist, threadgroup uint* bcast,
                 threadgroup uint* tgs)
{
  const uint threads = tptg.x;
  const int qb = (int)tid.x, h = (int)tid.y;
  const int NQS = NBQ * NSQ;
  const int LEN = KK * PER + (SINK1 - SINK0);
  for (int c = (int)lid; c < D; c += (int)threads) {
    qs[c] = qc[((ulong)h * NBQ + qb) * D + c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int b = (int)lid; b < NBK; b += (int)threads) {
    const device float* kr = kc + ((ulong)h * NBK + b) * D;
    float acc = 0.0f;
    for (int c = 0; c < D; ++c) { acc += qs[c] * kr[c]; }
    tk[b] = spark_key(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int need = 0;
  const uint thr = spark_select((threadgroup const uint*)tk, NBK, KK, hist,
                                bcast, lid, threads, need);
  // Which are kept, in block order, by the same rule as the partition.
  const int chunk = (NBK + (int)threads - 1) / (int)threads;
  const int c0 = min((int)lid * chunk, NBK);
  const int c1 = min(c0 + chunk, NBK);
  uint eq = 0u;
  for (int b = c0; b < c1; ++b) { eq += tk[b] == thr ? 1u : 0u; }
  uint tot = 0u;
  const uint eq_before = spark_scan(eq, tgs, lid, threads, tot) - eq;
  uint kept = 0u;
  {
    int r = (int)eq_before;
    for (int b = c0; b < c1; ++b) {
      const uint kv = tk[b];
      const bool s = kv > thr || (kv == thr && r < need);
      if (kv == thr) { ++r; }
      kept += s ? 1u : 0u;
    }
  }
  const uint kept_before = spark_scan(kept, tgs, lid, threads, tot) - kept;
  int r = (int)eq_before;
  int w = (int)kept_before;
  for (int b = c0; b < c1; ++b) {
    const uint kv = tk[b];
    const bool s = kv > thr || (kv == thr && r < need);
    if (kv == thr) { ++r; }
    for (int sq = 0; sq < NSQ; ++sq) {
      const int srow = qb * NSQ + sq;
      flags[((ulong)h * NQS + srow) * NBK + b] = s ? (uchar)1 : (uchar)0;
      if (s) {
        device int* lst = qb_blk + ((ulong)h * NQS + srow) * LEN;
        for (int e = 0; e < PER; ++e) { lst[w * PER + e] = b * PER + e; }
      }
    }
    if (s) { ++w; }
  }
  for (int sq = 0; sq < NSQ; ++sq) {
    const int srow = qb * NSQ + sq;
    device int* lst = qb_blk + ((ulong)h * NQS + srow) * LEN + KK * PER;
    for (int e = (int)lid; e < SINK1 - SINK0; e += (int)threads) {
      lst[e] = SINK0 + e;
    }
    if (lid == 0) {
      qb_off[h * (NQS + 1) + srow] = (h * NQS + srow) * LEN;
      if (srow == NQS - 1) {
        qb_off[h * (NQS + 1) + NQS] = (h * NQS + NQS) * LEN;
      }
    }
  }
}


kernel void spark_route(
    const device float* qc     [[buffer(0)]],
    const device float* kc     [[buffer(1)]],
    device int*         qb_off [[buffer(2)]],
    device int*         qb_blk [[buffer(3)]],
    device uchar*       flags  [[buffer(4)]],
    constant int&       D      [[buffer(5)]],
    constant int&       NB     [[buffer(6)]],
    constant int&       KK     [[buffer(7)]],
    constant int&       NSQ    [[buffer(8)]],
    constant int&       PER    [[buffer(9)]],
    constant int&       SINK0  [[buffer(10)]],
    constant int&       SINK1  [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]])
{
  threadgroup uint tk[SPARK_MAX_NB];
  threadgroup float qs[SPARK_MAXD];
  threadgroup atomic_uint hist[256];
  threadgroup uint bcast[2];
  threadgroup uint tgs[32];
  spark_route_body(qc, kc, qb_off, qb_blk, flags, D, NB, NB, KK, NSQ, PER,
                   SINK0, SINK1, tid, lid, tptg, tk, qs, hist, bcast, tgs);
}

// RECTANGULAR: NBQ query blocks routed over NBK key blocks -- a call
// whose queries are not its keys (MiniMax-H3's video attention map: a
// run of frames against the frames it may attend). The square kernel is
// this one at NBQ == NBK.
kernel void spark_route_rect(
    const device float* qc     [[buffer(0)]],
    const device float* kc     [[buffer(1)]],
    device int*         qb_off [[buffer(2)]],
    device int*         qb_blk [[buffer(3)]],
    device uchar*       flags  [[buffer(4)]],
    constant int&       D      [[buffer(5)]],
    constant int&       NBQ    [[buffer(6)]],
    constant int&       NBK    [[buffer(7)]],
    constant int&       KK     [[buffer(8)]],
    constant int&       NSQ    [[buffer(9)]],
    constant int&       PER    [[buffer(10)]],
    constant int&       SINK0  [[buffer(11)]],
    constant int&       SINK1  [[buffer(12)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]])
{
  threadgroup uint tk[SPARK_MAX_NB];
  threadgroup float qs[SPARK_MAXD];
  threadgroup atomic_uint hist[256];
  threadgroup uint bcast[2];
  threadgroup uint tgs[32];
  spark_route_body(qc, kc, qb_off, qb_blk, flags, D, NBQ, NBK, KK, NSQ,
                   PER, SINK0, SINK1, tid, lid, tptg, tk, qs, hist, bcast,
                   tgs);
}

// The block means of ONE side, for a rectangular call (the square
// spark_means does both sides at one block count): SIDE 0 the query
// centroids qc from qp ([H, P, D], NB blocks); SIDE 1 the key centroids
// kc from kp ([H, KR, D], NB blocks) and, under `plain`, the plain
// summaries ak / av / bias as spark_means writes them.
kernel void spark_means_side(
    const device VPIPE_ELT* xp   [[buffer(0)]],
    const device VPIPE_ELT* vp   [[buffer(1)]],
    device float*           xc   [[buffer(2)]],
    device VPIPE_ELT*       ak   [[buffer(3)]],
    device VPIPE_ELT*       av   [[buffer(4)]],
    device VPIPE_ELT*       bias [[buffer(5)]],
    constant int&           D    [[buffer(6)]],
    constant int&           R    [[buffer(7)]],
    constant int&           NB   [[buffer(8)]],
    constant int&           side [[buffer(9)]],
    constant int&           plain [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint  c   [[thread_index_in_threadgroup]])
{
  const int b = (int)tid.x, h = (int)tid.y;
  if ((int)c >= D) { return; }
  const ulong row = ((ulong)h * R + (ulong)b * SPARK_BLOCK) * D + c;
  const bool pv = side == 1 && plain != 0;
  float sx = 0.0f, sv = 0.0f;
  for (int i = 0; i < SPARK_BLOCK; ++i) {
    sx += float(xp[row + (ulong)i * D]);
    if (pv) { sv += float(vp[row + (ulong)i * D]); }
  }
  const ulong o = ((ulong)h * NB + b) * D + c;
  xc[o] = sx / SPARK_BLOCK;
  if (pv) {
    ak[o] = VPIPE_ELT(sx / SPARK_BLOCK);
    av[o] = VPIPE_ELT(sv / SPARK_BLOCK);
    if (c == 0) { bias[(ulong)h * NB + b] = VPIPE_ELT(log(64.0f)); }
  }
}

// grid (rows, H) threads, a row each: out rows back where they came from.
// MODE 0: rows P of the sparse output, to seg0 + order[i]. 1: the dense
// rows (outside the segment, then the query remainder).
kernel void spark_scatter(
    const device VPIPE_ELT* src   [[buffer(0)]],
    device VPIPE_ELT*       out   [[buffer(1)]],
    const device int*       order [[buffer(2)]],
    constant int&           T     [[buffer(3)]],
    constant int&           D     [[buffer(4)]],
    constant int&           seg0  [[buffer(5)]],
    constant int&           n     [[buffer(6)]],
    constant int&           rows  [[buffer(7)]],
    constant int&           mode  [[buffer(8)]],
    constant int&           OS    [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int i = (int)gid.x, h = (int)gid.y;
  if (i >= rows) { return; }
  const device int* oh = order + (ulong)h * (ulong)n;
  const int P = (n / SPARK_BLOCK) * SPARK_BLOCK;
  const int outn = T - n;
  int dst;
  if (mode == 0) {
    dst = seg0 + oh[i];
  } else {
    dst = i < outn ? spark_outside(i, seg0, n) : seg0 + oh[P + (i - outn)];
  }
  const device uint4* s =
      (const device uint4*)(src + ((ulong)h * rows + i) * D);
  device uint4* t = (device uint4*)(out + ((ulong)h * OS + dst) * D);
  const int w = D * (int)sizeof(VPIPE_ELT) / 16;
  for (int c = 0; c < w; ++c) { t[c] = s[c]; }
}
