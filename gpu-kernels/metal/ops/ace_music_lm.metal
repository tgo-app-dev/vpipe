// ace_music_lm.metal -- the loop boundary of ACE-Music V1 Flash's language
// model (generative-models/ace-music/metal-ace-music-lm.h): what the
// reference does in front of each visit of the looped core (layers 8-15).
//
// The reference (acemusic/backend/pytorch/{loop_boundary,lm_transformers}
// .py) in the element type T, a row at a time:
//   first core visit:  write = T(T(h P^T) * scale), state = table[pos]
//   later visits:      write as the first wrote it,  state = h
//   retained = T(state * decay)
//   c = sum(f32(retained) f32(write)) / (sum(f32(write)^2) + eps)
//   retained = T(f32(retained) - c f32(write))
//   h = T(f32(retained) + f32(write))
// The product h P^T is a GEMM / GEMV beside this kernel (`prod`).

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT half
#endif

// One threadgroup (256 threads) a row; rows from grid y.
//   0:x (the residual rows, rewritten in place; byte offset on the
//     binding) 1:write [n, H] 2:prod [n, H] (first visit: T(h P^T))
//   3:table [context, H] 4:decay [H] 5:scale [H] 6:H 7:first 8:pos0 9:eps
kernel void ace_lm_boundary(device VPIPE_ELT* x            [[buffer(0)]],
                            device VPIPE_ELT* write        [[buffer(1)]],
                            const device VPIPE_ELT* prod   [[buffer(2)]],
                            const device VPIPE_ELT* table  [[buffer(3)]],
                            const device VPIPE_ELT* decay  [[buffer(4)]],
                            const device VPIPE_ELT* scale  [[buffer(5)]],
                            constant int& H                [[buffer(6)]],
                            constant int& first            [[buffer(7)]],
                            constant int& pos0             [[buffer(8)]],
                            constant float& eps            [[buffer(9)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint3 tgp [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]])
{
  const uint row = tgp.y;
  const ulong r = (ulong)row * (ulong)H;
  device VPIPE_ELT* xr = x + r;
  device VPIPE_ELT* wr = write + r;
  const device VPIPE_ELT* st =
      first != 0 ? table + (ulong)(pos0 + (int)row) * (ulong)H : xr;
  // The write (first visit: scaled and kept for the later visits).
  if (first != 0) {
    for (int i = (int)tid; i < H; i += 256) {
      wr[i] = VPIPE_ELT(float(prod[r + (ulong)i]) * float(scale[i]));
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
  float dot = 0.0f, nrm = 0.0f;
  for (int i = (int)tid; i < H; i += 256) {
    const float v = float(VPIPE_ELT(float(st[i]) * float(decay[i])));
    const float a = float(wr[i]);
    dot += v * a;
    nrm += a * a;
  }
  threadgroup float sd[8], sn[8];
  dot = simd_sum(dot);
  nrm = simd_sum(nrm);
  if (lane == 0) {
    sd[sg] = dot;
    sn[sg] = nrm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float td = 0.0f, tn = 0.0f;
  for (int k = 0; k < 8; ++k) {
    td += sd[k];
    tn += sn[k];
  }
  const float c = td / (tn + eps);
  // Every thread read its own elements of `st` above and writes only
  // those below: in place over x is safe.
  for (int i = (int)tid; i < H; i += 256) {
    const float v = float(VPIPE_ELT(float(st[i]) * float(decay[i])));
    const float a = float(wr[i]);
    const float kept = float(VPIPE_ELT(v - c * a));
    xr[i] = VPIPE_ELT(kept + a);
  }
}

// A plain row copy (the visit captures): dst[i] = src[i], i < n.
kernel void ace_lm_copy(const device VPIPE_ELT* src [[buffer(0)]],
                        device VPIPE_ELT* dst       [[buffer(1)]],
                        constant uint& n            [[buffer(2)]],
                        uint gid [[thread_position_in_grid]])
{
  if (gid < n) { dst[gid] = src[gid]; }
}

// A head window's rows [rows, n_in] (the matrix-unit GEMV's) into the
// logits buffer's slots: dst[r * span + c] = src[r * n_in + c], c < n.
// grid (n, rows).
kernel void ace_lm_rows_copy(const device VPIPE_ELT* src [[buffer(0)]],
                             device VPIPE_ELT* dst       [[buffer(1)]],
                             constant uint& n            [[buffer(2)]],
                             constant uint& n_in         [[buffer(3)]],
                             constant uint& span         [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]])
{
  if (gid.x < n) {
    dst[(ulong)gid.y * span + gid.x] = src[(ulong)gid.y * n_in + gid.x];
  }
}

// ======================================================== the DSpark drafter
//
// generative-models/ace-music/metal-ace-music-drafter.h: five Qwen3 layers
// (8 query / 2 K/V heads of 256, no output gate) over the target's tapped
// features, a block of [anchor, mask x (count - 1)] drafted at once. Every
// op rounds to the element type T where the reference (a torch module in
// bf16) does.

// RMSNorm rows, the reference's rule: T(w * T(x rsqrt(mean x^2 + eps))).
// One threadgroup of 256 a row (grid y). Row strides in elements.
//   0:x 1:w [H] 2:y 3:H 4:eps 5:x stride 6:y stride
kernel void ace_ds_rms(const device VPIPE_ELT* x [[buffer(0)]],
                       const device VPIPE_ELT* w [[buffer(1)]],
                       device VPIPE_ELT* y       [[buffer(2)]],
                       constant int& H           [[buffer(3)]],
                       constant float& eps       [[buffer(4)]],
                       constant int& xs          [[buffer(5)]],
                       constant int& ys          [[buffer(6)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint3 tgp [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]])
{
  const device VPIPE_ELT* xr = x + (ulong)tgp.y * (ulong)xs;
  device VPIPE_ELT* yr = y + (ulong)tgp.y * (ulong)ys;
  float ss = 0.0f;
  for (int i = (int)tid; i < H; i += 256) {
    const float v = float(xr[i]);
    ss += v * v;
  }
  threadgroup float part[8];
  ss = simd_sum(ss);
  if (lane == 0) { part[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (int k = 0; k < 8; ++k) { t += part[k]; }
  const float r = rsqrt(t / float(H) + eps);
  for (int i = (int)tid; i < H; i += 256) {
    const float n = float(VPIPE_ELT(float(xr[i]) * r));
    yr[i] = VPIPE_ELT(float(w[i]) * n);
  }
}

// A head's RMSNorm then RoPE over the whole head (256, half split, base
// theta), position pos0 + row: one threadgroup of 256 a (row, head).
//   0:src 1:w [256] 2:dst 3:src stride 4:dst stride (elements a row)
//   5:pos0 6:eps 7:theta
kernel void ace_ds_head_norm_rope(const device VPIPE_ELT* src [[buffer(0)]],
                                  const device VPIPE_ELT* w   [[buffer(1)]],
                                  device VPIPE_ELT* dst       [[buffer(2)]],
                                  constant int& ss            [[buffer(3)]],
                                  constant int& ds            [[buffer(4)]],
                                  constant int& pos0          [[buffer(5)]],
                                  constant float& eps         [[buffer(6)]],
                                  constant float& theta       [[buffer(7)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint3 tgp [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]])
{
  const uint row = tgp.y, head = tgp.z;
  const device VPIPE_ELT* xr =
      src + (ulong)row * (ulong)ss + (ulong)head * 256u;
  device VPIPE_ELT* yr = dst + (ulong)row * (ulong)ds + (ulong)head * 256u;
  const float v = float(xr[tid]);
  threadgroup float part[8];
  threadgroup float xn[256];
  float s2 = simd_sum(v * v);
  if (lane == 0) { part[sg] = s2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (int k = 0; k < 8; ++k) { t += part[k]; }
  const float r = rsqrt(t / 256.0f + eps);
  const float n = float(VPIPE_ELT(float(w[tid]) * float(VPIPE_ELT(v * r))));
  xn[tid] = n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint i = tid & 127u;
  const float inv =
      1.0f / precise::pow(theta, float(2u * i) / 256.0f);
  const float ang = float(pos0 + (int)row) * inv;
  const float c = float(VPIPE_ELT(precise::cos(ang)));
  const float s = float(VPIPE_ELT(precise::sin(ang)));
  const float rot = tid < 128u ? -xn[tid + 128u] : xn[tid - 128u];
  yr[tid] = VPIPE_ELT(float(VPIPE_ELT(n * c)) + float(VPIPE_ELT(rot * s)));
}

// Attention of a block's queries over the first `nk` keys of the cache, no
// mask: one threadgroup (8 simdgroups) a (row, query head); each simdgroup
// a stride of the keys with an online softmax, merged at the end. GQA: a
// K/V head serves `group` query heads.
//   0:q [n, Hq * 256] 1:K [cap, Hkv * 256] 2:V (as K) 3:o [n, Hq * 256]
//   4:nk 5:Hq 6:Hkv 7:scale
kernel void ace_ds_attn(const device VPIPE_ELT* q [[buffer(0)]],
                        const device VPIPE_ELT* K [[buffer(1)]],
                        const device VPIPE_ELT* V [[buffer(2)]],
                        device VPIPE_ELT* o       [[buffer(3)]],
                        constant int& nk          [[buffer(4)]],
                        constant int& Hq          [[buffer(5)]],
                        constant int& Hkv         [[buffer(6)]],
                        constant float& scale     [[buffer(7)]],
                        uint3 tgp [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]])
{
  const uint row = tgp.y, h = tgp.z;
  const uint kvh = h / (uint)(Hq / Hkv);
  const ulong qs = (ulong)Hq * 256u, ks = (ulong)Hkv * 256u;
  const device VPIPE_ELT* qr = q + (ulong)row * qs + (ulong)h * 256u;
  float qv[8], acc[8];
  for (int d = 0; d < 8; ++d) {
    qv[d] = float(qr[lane * 8u + (uint)d]) * scale;
    acc[d] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  for (int j = (int)sg; j < nk; j += 8) {
    const device VPIPE_ELT* kr = K + (ulong)j * ks + (ulong)kvh * 256u;
    float dot = 0.0f;
    for (int d = 0; d < 8; ++d) { dot += qv[d] * float(kr[lane * 8u + d]); }
    const float s = simd_sum(dot);
    const float mn = max(m, s);
    const float a = exp(m - mn), p = exp(s - mn);
    const device VPIPE_ELT* vr = V + (ulong)j * ks + (ulong)kvh * 256u;
    for (int d = 0; d < 8; ++d) {
      acc[d] = acc[d] * a + p * float(vr[lane * 8u + d]);
    }
    l = l * a + p;
    m = mn;
  }
  threadgroup float tm[8], tl[8];
  threadgroup float to[8][256];
  if (lane == 0) {
    tm[sg] = m;
    tl[sg] = l;
  }
  for (int d = 0; d < 8; ++d) { to[sg][lane * 8u + d] = acc[d]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) { return; }
  float M = -INFINITY;
  for (int k = 0; k < 8; ++k) { M = max(M, tm[k]); }
  float L = 0.0f;
  float out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = 0; k < 8; ++k) {
    if (tm[k] == -INFINITY) { continue; }
    const float f = exp(tm[k] - M);
    L += f * tl[k];
    for (int d = 0; d < 8; ++d) { out[d] += f * to[k][lane * 8u + d]; }
  }
  device VPIPE_ELT* orow = o + (ulong)row * qs + (ulong)h * 256u;
  for (int d = 0; d < 8; ++d) { orow[lane * 8u + d] = VPIPE_ELT(out[d] / L); }
}

// ace_ds_attn split over the keys: threadgroup (chunk, row, head) attends
// keys [chunk * C, min(nk, chunk * C + C)) as ace_ds_attn's eight
// simdgroups do and writes its partial -- max, sum, the unnormalized
// output -- to part[(row * Hq + h) * P + chunk] (258 floats); then
// ace_ds_attn_merge (a simdgroup a (row, head)) merges the chunks in
// order. 0-7 as ace_ds_attn, 8:part 9:C 10:P.
kernel void ace_ds_attn_part(const device VPIPE_ELT* q [[buffer(0)]],
                             const device VPIPE_ELT* K [[buffer(1)]],
                             const device VPIPE_ELT* V [[buffer(2)]],
                             constant int& nk          [[buffer(4)]],
                             constant int& Hq          [[buffer(5)]],
                             constant int& Hkv         [[buffer(6)]],
                             constant float& scale     [[buffer(7)]],
                             device float* part        [[buffer(8)]],
                             constant int& C           [[buffer(9)]],
                             constant int& P           [[buffer(10)]],
                             uint3 tgp [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]])
{
  const uint chunk = tgp.x, row = tgp.y, h = tgp.z;
  const uint kvh = h / (uint)(Hq / Hkv);
  const ulong qs = (ulong)Hq * 256u, ks = (ulong)Hkv * 256u;
  const device VPIPE_ELT* qr = q + (ulong)row * qs + (ulong)h * 256u;
  float qv[8], acc[8];
  for (int d = 0; d < 8; ++d) {
    qv[d] = float(qr[lane * 8u + (uint)d]) * scale;
    acc[d] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  const int j0 = (int)chunk * C, j1 = min(nk, j0 + C);
  for (int j = j0 + (int)sg; j < j1; j += 8) {
    const device VPIPE_ELT* kr = K + (ulong)j * ks + (ulong)kvh * 256u;
    float dot = 0.0f;
    for (int d = 0; d < 8; ++d) { dot += qv[d] * float(kr[lane * 8u + d]); }
    const float s = simd_sum(dot);
    const float mn = max(m, s);
    const float a = exp(m - mn), p = exp(s - mn);
    const device VPIPE_ELT* vr = V + (ulong)j * ks + (ulong)kvh * 256u;
    for (int d = 0; d < 8; ++d) {
      acc[d] = acc[d] * a + p * float(vr[lane * 8u + d]);
    }
    l = l * a + p;
    m = mn;
  }
  threadgroup float tm[8], tl[8];
  threadgroup float to[8][256];
  if (lane == 0) {
    tm[sg] = m;
    tl[sg] = l;
  }
  for (int d = 0; d < 8; ++d) { to[sg][lane * 8u + d] = acc[d]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) { return; }
  float M = -INFINITY;
  for (int k = 0; k < 8; ++k) { M = max(M, tm[k]); }
  float L = 0.0f;
  float out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = 0; k < 8; ++k) {
    if (tm[k] == -INFINITY) { continue; }
    const float f = exp(tm[k] - M);
    L += f * tl[k];
    for (int d = 0; d < 8; ++d) { out[d] += f * to[k][lane * 8u + d]; }
  }
  device float* pr =
      part + ((ulong)(row * (uint)Hq + h) * (uint)P + chunk) * 258u;
  if (lane == 0) {
    pr[0] = M;
    pr[1] = L;
  }
  for (int d = 0; d < 8; ++d) { pr[2u + lane * 8u + d] = out[d]; }
}

// The partials of ace_ds_attn_part merged in chunk order: threadgroup
// (row, head) of 32. 3:o 5:Hq 8:part 10:P 11:chunks.
kernel void ace_ds_attn_merge(device VPIPE_ELT* o          [[buffer(3)]],
                              constant int& Hq             [[buffer(5)]],
                              const device float* part     [[buffer(8)]],
                              constant int& P              [[buffer(10)]],
                              constant int& n              [[buffer(11)]],
                              uint3 tgp [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]])
{
  const uint row = tgp.y, h = tgp.z;
  const device float* pr = part + (ulong)(row * (uint)Hq + h) * (uint)P * 258u;
  float M = -INFINITY;
  for (int c = 0; c < n; ++c) { M = max(M, pr[(ulong)c * 258u]); }
  float L = 0.0f;
  float out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int c = 0; c < n; ++c) {
    const device float* p = pr + (ulong)c * 258u;
    if (p[0] == -INFINITY) { continue; }
    const float f = exp(p[0] - M);
    L += f * p[1];
    for (int d = 0; d < 8; ++d) { out[d] += f * p[2u + lane * 8u + d]; }
  }
  device VPIPE_ELT* orow = o + (ulong)row * (ulong)Hq * 256u +
                           (ulong)h * 256u;
  for (int d = 0; d < 8; ++d) { orow[lane * 8u + d] = VPIPE_ELT(out[d] / L); }
}

// y = T(T(silu(g)) * u), elementwise.
kernel void ace_ds_swiglu(const device VPIPE_ELT* g [[buffer(0)]],
                          const device VPIPE_ELT* u [[buffer(1)]],
                          device VPIPE_ELT* y       [[buffer(2)]],
                          constant uint& n          [[buffer(3)]],
                          uint gid [[thread_position_in_grid]])
{
  if (gid >= n) { return; }
  const float a = float(g[gid]);
  const float s = float(VPIPE_ELT(a / (1.0f + exp(-a))));
  y[gid] = VPIPE_ELT(s * float(u[gid]));
}

// x = T(x + y), elementwise.
kernel void ace_ds_add(device VPIPE_ELT* x       [[buffer(0)]],
                       const device VPIPE_ELT* y [[buffer(1)]],
                       constant uint& n          [[buffer(2)]],
                       uint gid [[thread_position_in_grid]])
{
  if (gid < n) { x[gid] = VPIPE_ELT(float(x[gid]) + float(y[gid])); }
}

// One tap into its columns of the packed rows: dst[r, col0 + i] = src[r, i]
// (src rows H wide, dst rows `ld`). Grid (H, rows).
kernel void ace_ds_pack(const device VPIPE_ELT* src [[buffer(0)]],
                        device VPIPE_ELT* dst       [[buffer(1)]],
                        constant int& H             [[buffer(2)]],
                        constant int& ld            [[buffer(3)]],
                        constant int& col0          [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]])
{
  if ((int)gid.x >= H) { return; }
  dst[(ulong)gid.y * (ulong)ld + (ulong)col0 + gid.x] =
      src[(ulong)gid.y * (ulong)H + gid.x];
}

// The Markov head's bias over N rows of w2 (a window's, bound at its first
// row): out[j] = <w2[j], w1[picks[i]]> in f32, rank 256 -- the token before
// slot i is picks[i] (the anchor, then each draft). One simdgroup a row,
// 8 rows a threadgroup.
//   0:w1 [V, 256] 1:w2 rows [N, 256] 2:out f32 [N] 3:picks 4:i 5:N
kernel void ace_ds_markov(const device VPIPE_ELT* w1 [[buffer(0)]],
                          const device VPIPE_ELT* w2 [[buffer(1)]],
                          device float* out          [[buffer(2)]],
                          const device int* picks    [[buffer(3)]],
                          constant int& slot         [[buffer(4)]],
                          constant int& N            [[buffer(5)]],
                          uint3 tgp [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
  const int j = (int)(tgp.x * 8u + sg);
  if (j >= N) { return; }
  const device VPIPE_ELT* a = w1 + (ulong)picks[slot] * 256u;
  const device VPIPE_ELT* b = w2 + (ulong)j * 256u;
  float s = 0.0f;
  for (int d = 0; d < 8; ++d) {
    s += float(a[lane * 8u + d]) * float(b[lane * 8u + d]);
  }
  s = simd_sum(s);
  if (lane == 0) { out[j] = s; }
}

// The windows a head computes (HeadRows), at most three: window w covers
// ids [first[w], first[w] + n[w]) at index at[w] of a slot's span.
struct AceDsWindows {
  int count;
  int first[3];
  int n[3];
  int at[3];
};

// A draft's choice: the most likely id of logits + bias, the window
// penalty applied to that sum (factor f: positive / f, negative * f; 1 for
// an id outside the window), ties to the lowest id. One threadgroup of
// 1024. Writes picks[slot + 1].
//   0:logits (the slot's span) 1:bias f32 [span] 2:factor f32 [span]
//   3:picks 4:slot 5:windows
kernel void ace_ds_pick(const device VPIPE_ELT* logits [[buffer(0)]],
                        const device float* bias       [[buffer(1)]],
                        const device float* factor     [[buffer(2)]],
                        device int* picks              [[buffer(3)]],
                        constant int& slot             [[buffer(4)]],
                        constant AceDsWindows& win     [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]])
{
  float bv = -INFINITY;
  int bid = 0x7fffffff;
  for (int w = 0; w < win.count; ++w) {
    for (int j = (int)tid; j < win.n[w]; j += 1024) {
      const int k = win.at[w] + j;
      float v = float(logits[k]) + bias[k];
      const float f = factor[k];
      v = v < 0.0f ? v * f : v / f;
      const int id = win.first[w] + j;
      if (v > bv || (v == bv && id < bid)) {
        bv = v;
        bid = id;
      }
    }
  }
  for (uint o = 16; o > 0; o >>= 1) {
    const float ov = simd_shuffle_down(bv, o);
    const int oi = simd_shuffle_down(bid, o);
    if (ov > bv || (ov == bv && oi < bid)) {
      bv = ov;
      bid = oi;
    }
  }
  threadgroup float tv[32];
  threadgroup int ti[32];
  if (lane == 0) {
    tv[sg] = bv;
    ti[sg] = bid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) { return; }
  for (int k = 1; k < 32; ++k) {
    if (tv[k] > bv || (tv[k] == bv && ti[k] < bid)) {
      bv = tv[k];
      bid = ti[k];
    }
  }
  picks[slot + 1] = bid;
}

// ---- a draft SAMPLED from its own distribution (the rejection test) ----

struct AceDsSample {
  int hist;     // the history's last tokens in `hist` (<= window)
  int window;   // the penalty's window; 0 none
  int top_k;    // 1 .. kAceDsKMax
  float top_p;
  float inv_t;  // 1 / temperature
  int stride;   // qout's words a slot: 1 + 2 * kAceDsKMax
};

#define kAceDsKMax 1024

static inline int
ace_ds_index_(constant AceDsWindows& win, int id)
{
  for (int w = 0; w < win.count; ++w) {
    if (id >= win.first[w] && id < win.first[w] + win.n[w]) {
      return win.at[w] + id - win.first[w];
    }
  }
  return -1;
}

static inline int
ace_ds_tok_(const device int* hist, const device int* picks, int h, int p)
{
  return p < h ? hist[p] : picks[1 + p - h];
}

// Larger float, larger key; ties broken toward the LOWER id.
static inline ulong
ace_ds_key_(float v, int id)
{
  uint u = as_type<uint>(v);
  u = (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
  return ((ulong)u << 32) | (ulong)(0xffffffffu - (uint)id);
}

static inline float
ace_ds_unkey_(ulong k)
{
  uint u = (uint)(k >> 32);
  u = (u & 0x80000000u) != 0u ? (u & 0x7fffffffu) : ~u;
  return as_type<float>(u);
}

// Slot `slot`'s draft drawn from the stage's recipe over logits + bias:
// the window penalty over the history's tail AND the drafts so far (row i
// sees the last `window` of history + drafts 0 .. i - 1, as the target's
// rows do), the temperature, top-k (exactly k, ties to the lowest id),
// top-p against the top-k mass (the crossing token kept), renormalized --
// the protocol's pick() -- and the draw u * mass. Writes picks[slot + 1]
// and the slot's distribution to qout: [taken, ids[taken], q[taken]],
// q normalized, in the order drawn over. The penalty's factors are set in
// `factor` (all ones between calls) for the slot and put back. One
// threadgroup of 1024.
//   0:logits (the slot's span) 1:bias f32 2:factor f32 (span; ones)
//   3:picks 4:slot 5:windows 6:hist 7:params 8:powtab f32 [window + 1]
//   9:uniforms f32 [kDraftMax] 10:qout
kernel void ace_ds_sample(const device VPIPE_ELT* logits [[buffer(0)]],
                          const device float* bias       [[buffer(1)]],
                          device float* factor           [[buffer(2)]],
                          device int* picks              [[buffer(3)]],
                          constant int& slot             [[buffer(4)]],
                          constant AceDsWindows& win     [[buffer(5)]],
                          const device int* hist         [[buffer(6)]],
                          constant AceDsSample& sp       [[buffer(7)]],
                          const device float* powtab     [[buffer(8)]],
                          const device float* uni        [[buffer(9)]],
                          device int* qout               [[buffer(10)]],
                          uint tid [[thread_index_in_threadgroup]])
{
  const int h = sp.hist;
  const int L = h + slot;
  const int s0 = sp.window > 0 ? max(0, L - sp.window) : L;
  // The penalty: the first occurrence of each visible token sets its
  // factor (penalty ^ count over the visible positions).
  for (int p = s0 + (int)tid; p < L; p += 1024) {
    const int t = ace_ds_tok_(hist, picks, h, p);
    bool first = true;
    int c = 0;
    for (int q = s0; q < L; ++q) {
      const int u = ace_ds_tok_(hist, picks, h, q);
      if (u == t) {
        ++c;
        if (q < p) { first = false; }
      }
    }
    const int k = ace_ds_index_(win, t);
    if (first && k >= 0) { factor[k] = powtab[c]; }
  }
  threadgroup_barrier(mem_flags::mem_device);

  int total = 0;
  for (int w = 0; w < win.count; ++w) { total += win.n[w]; }
  const uint K = (uint)min(min(sp.top_k, kAceDsKMax), total);

  // Radix select of the K largest keys, a byte a pass from the top; done
  // early once the chosen bin is wholly in.
  threadgroup atomic_uint hcnt[256];
  threadgroup ulong sh_prefix;
  threadgroup int sh_bits;
  threadgroup uint sh_need;
  threadgroup bool sh_done;
  if (tid == 0) {
    sh_prefix = 0;
    sh_bits = 0;
    sh_need = K;
    sh_done = false;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int d = 0; d < 8; ++d) {
    if (tid < 256) { atomic_store_explicit(&hcnt[tid], 0u,
                                           memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong prefix = sh_prefix;
    const int bits = sh_bits;
    const int shift = 56 - 8 * d;
    for (int w = 0; w < win.count; ++w) {
      for (int j = (int)tid; j < win.n[w]; j += 1024) {
        const int k = win.at[w] + j;
        float v = float(logits[k]) + bias[k];
        const float f = factor[k];
        v = v < 0.0f ? v * f : v / f;
        const ulong key = ace_ds_key_(v, win.first[w] + j);
        if (bits == 0 || (key >> (64 - bits)) == prefix) {
          atomic_fetch_add_explicit(&hcnt[(key >> shift) & 255ul], 1u,
                                    memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint cum = 0;
      const uint need = sh_need;
      for (int b = 255; b >= 0; --b) {
        const uint c = atomic_load_explicit(&hcnt[b],
                                            memory_order_relaxed);
        if (cum + c >= need) {
          sh_need = need - cum;
          sh_done = c == need - cum;
          sh_prefix = (prefix << 8) | (ulong)b;
          sh_bits = bits + 8;
          break;
        }
        cum += c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh_done) { break; }
  }
  const ulong prefix = sh_prefix;
  const int bits = sh_bits;

  // The K keys, then sorted descending (bitonic over a power of two).
  threadgroup ulong keys[kAceDsKMax];
  threadgroup atomic_uint got;
  if (tid == 0) { atomic_store_explicit(&got, 0u, memory_order_relaxed); }
  keys[tid] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int w = 0; w < win.count; ++w) {
    for (int j = (int)tid; j < win.n[w]; j += 1024) {
      const int k = win.at[w] + j;
      float v = float(logits[k]) + bias[k];
      const float f = factor[k];
      v = v < 0.0f ? v * f : v / f;
      const ulong key = ace_ds_key_(v, win.first[w] + j);
      if ((key >> (64 - bits)) >= prefix) {
        const uint at = atomic_fetch_add_explicit(&got, 1u,
                                                  memory_order_relaxed);
        if (at < (uint)kAceDsKMax) { keys[at] = key; }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  // The factors back to one (every read of them is above).
  for (int p = s0 + (int)tid; p < L; p += 1024) {
    const int k = ace_ds_index_(win, ace_ds_tok_(hist, picks, h, p));
    if (k >= 0) { factor[k] = 1.0f; }
  }
  uint P = 1;
  while (P < K) { P <<= 1; }
  for (uint kk = 2; kk <= P; kk <<= 1) {
    for (uint j = kk >> 1; j > 0; j >>= 1) {
      const uint i = tid, l = tid ^ j;
      if (i < P && l > i) {
        const ulong a = keys[i], b = keys[l];
        const bool desc = (i & kk) == 0;
        if (desc ? a < b : a > b) {
          keys[i] = b;
          keys[l] = a;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  // Probabilities, top-p, the draw: one thread (K <= 1024 values).
  threadgroup float ev[kAceDsKMax];
  if (tid < K) {
    const float vmax = ace_ds_unkey_(keys[0]) * sp.inv_t;
    ev[tid] = exp(ace_ds_unkey_(keys[tid]) * sp.inv_t - vmax);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) { return; }
  float mass = 0.0f;
  for (uint r = 0; r < K; ++r) { mass += ev[r]; }
  const float bound = sp.top_p * mass;
  uint taken = 0;
  float cum = 0.0f;
  for (uint r = 0; r < K; ++r) {
    const float before = cum;
    cum += ev[r];
    if (sp.top_p < 1.0f && !(before < bound) && r != 0) { break; }
    ++taken;
  }
  float ks = 0.0f;
  for (uint r = 0; r < taken; ++r) { ks += ev[r]; }
  const float u = uni[slot] * ks;
  float acc = 0.0f;
  uint chosen = taken - 1;
  for (uint r = 0; r < taken; ++r) {
    acc += ev[r];
    if (u < acc) {
      chosen = r;
      break;
    }
  }
  device int* o = qout + slot * sp.stride;
  device float* oq = (device float*)(o + 1 + kAceDsKMax);
  o[0] = (int)taken;
  for (uint r = 0; r < taken; ++r) {
    o[1 + r] = (int)(0xffffffffu - (uint)(keys[r] & 0xfffffffful));
    oq[r] = ev[r] / ks;
  }
  picks[slot + 1] = (int)(0xffffffffu - (uint)(keys[chosen] & 0xfffffffful));
}
