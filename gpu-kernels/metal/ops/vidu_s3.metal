// vidu_s3.metal -- Vidu-S3 Pro's own small ops (generative-models/vidu-s3/):
// the row RMSNorm times a modulation vector, the gated residual, the
// per-head q / k preparation (RMSNorm, rotary, reference identity), the
// MoE router (sigmoid scores, biased top-k, normalized weights) and the
// combine of the routed experts. The projections are W4A8
// (quant/vidu_w4a8.metal), the dense bf16 GEMMs and the attention shared
// kernels.
//
// Element (storage) type bfloat (-DVPIPE_ELT=bfloat): the release runs
// bf16. Math is f32 throughout, and every op ROUNDS ONCE where the release
// rounds after each step of it -- the port is held to the release's f32
// arithmetic (its fp32 run), not to its bf16 roundings.

#include <metal_stdlib>
using namespace metal;

#ifndef VPIPE_ELT
#define VPIPE_ELT bfloat
#endif
typedef VPIPE_ELT elt;

constant float kViduEps = 1.0e-6f;

// The sum of a row's squares over a threadgroup of 256 threads.
static inline float
vidu_row_ss_(const device elt* x, int h, uint tid, threadgroup float* part,
             uint sgid, uint lane)
{
  float ss = 0.0f;
  for (int c = (int)tid; c < h; c += 256) {
    const float v = (float)x[c];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) { part[sgid] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgid == 0) {
    float a = lane < 8 ? part[lane] : 0.0f;
    a = simd_sum(a);
    if (lane == 0) { part[0] = a; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return part[0];
}

// y[r] = x[r] / rms(x[r]) * s, s f32 [h] (a modulation row: 1 + scale, or
// a norm's weight) -- the release's rms(x) * s, rounded once.
//   0:x 1:s 2:y 3:params   grid (256 * rows), threadgroup 256
struct ViduRowParams {
  int  rows;
  int  h;
  long ldx;
  long ldy;
  // THE REFINER'S SELECTOR: rows from `sel_row0` on read the modulation
  // `s_ld` floats further (its t = 0.5 table; earlier rows the t = 0
  // one). 0 / 0 reads one row for all.
  int  sel_row0;
  long s_ld;
};

kernel void vidu_rms_scale(
    const device elt*   x [[buffer(0)]],
    const device float* s [[buffer(1)]],
    device elt*         y [[buffer(2)]],
    constant ViduRowParams& p [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int r = (int)tg;
  if (r >= p.rows) { return; }
  threadgroup float part[8];
  const device elt* xr = x + (long)r * p.ldx;
  const float ss = vidu_row_ss_(xr, p.h, tid, part, sgid, lane);
  const float inv = rsqrt(ss / (float)p.h + kViduEps);
  device elt* yr = y + (long)r * p.ldy;
  const device float* sr = s + (r >= p.sel_row0 ? p.s_ld : 0);
  for (int c = (int)tid; c < p.h; c += 256) {
    yr[c] = elt(((float)xr[c] * inv) * sr[c]);
  }
}

// x[r] += g * v[r] / rms(v[r]), g f32 [h] (a block's tanh gate) -- the
// release's x + rms(v) * g, rounded once.
//   0:x (in place) 1:v 2:g 3:params(ldx = x's, ldy = v's)
kernel void vidu_gate_res(
    device elt*         x [[buffer(0)]],
    const device elt*   v [[buffer(1)]],
    const device float* g [[buffer(2)]],
    constant ViduRowParams& p [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int r = (int)tg;
  if (r >= p.rows) { return; }
  threadgroup float part[8];
  const device elt* vr = v + (long)r * p.ldy;
  const float ss = vidu_row_ss_(vr, p.h, tid, part, sgid, lane);
  const float inv = rsqrt(ss / (float)p.h + kViduEps);
  device elt* xr = x + (long)r * p.ldx;
  const device float* gr = g + (r >= p.sel_row0 ? p.s_ld : 0);
  for (int c = (int)tid; c < p.h; c += 256) {
    xr[c] = elt((float)xr[c] + ((float)vr[c] * inv) * gr[c]);
  }
}

// THE q / k PREPARATION, per (row, head) of 128: optionally the head's
// RMSNorm times its weight, then optionally the rotary embedding over
// `naxes` axes of widths w0..w2 (each axis rotates pairs (j, j + w / 2) of
// its span with the row's angle column a0 / 2 + j; dims past the axes are
// kept), then optionally a reference identity row added -- the release's
// rms -> rope -> + r_embed[id], in f32 and rounded once. With all three
// off it is a copy (a head's V into the attention's keys). The rotation's
// arithmetic is the release's per caller (`style`): 0 own c + other s in
// f32; 1 fma(own, c, f32(other s)) (its fused spatial rope); 2 both
// products and their sum rounded to the element type (its low-precision
// segment rotation). tab_ld 0 broadcasts the tables' first row.
//   0:src 1:w[128] 2:cos f32 3:sin f32 4:ident [8, 128] 5:ids int[rows]
//   6:dst 7:params   grid (32 * heads, rows), threadgroup (128, 1): a
//   simdgroup a head, a lane four dims.
struct ViduHeadParams {
  int  rows;
  int  heads;
  long src_ld;     // elements
  int  src_hs;     // a head's stride in the source row
  int  src_off;    // the slot within a head (q 0, k 128, v 256 of qkv)
  long dst_ld;
  int  norm;       // 1: RMSNorm times w
  int  naxes;      // 0: no rotary
  int  aw[3];      // axis widths
  int  tab_ld;     // the angle tables' columns a row
  int  ident;      // 0 none, 1 per-row id (ids), 2 `ident_id` for all
  int  ident_id;
  int  style;      // 0 plain, 1 fused, 2 low (see above)
  // A head's stride in the destination, 0 = 128 (a row holds every
  // head). Sol-Attn's keys are written HEAD-MAJOR, [heads, rows, 128]:
  // dst_ld 128 and dst_hs rows * 128. In the struct's padding, so a
  // caller that never sets it reads 0.
  int  dst_hs;
};

kernel void vidu_head_prep(
    const device elt*   src   [[buffer(0)]],
    const device elt*   w     [[buffer(1)]],
    const device float* tcos  [[buffer(2)]],
    const device float* tsin  [[buffer(3)]],
    const device elt*   ident [[buffer(4)]],
    const device int*   ids   [[buffer(5)]],
    device elt*         dst   [[buffer(6)]],
    constant ViduHeadParams& p [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
  threadgroup float hv[4][128];
  const int head = (int)tg.x * 4 + (int)sgid, row = (int)tg.y;
  if (head >= p.heads || row >= p.rows) { return; }
  const device elt* s = src + (long)row * p.src_ld + (long)head * p.src_hs
                        + p.src_off;
  float v[4];
  float ss = 0.0f;
  for (int i = 0; i < 4; ++i) {
    v[i] = (float)s[lane + 32 * i];
    ss += v[i] * v[i];
  }
  if (p.norm) {
    const float inv = rsqrt(simd_sum(ss) / 128.0f + kViduEps);
    for (int i = 0; i < 4; ++i) {
      v[i] = (v[i] * inv) * (float)w[lane + 32 * i];
    }
  }
  threadgroup float* hh = hv[sgid];
  for (int i = 0; i < 4; ++i) { hh[lane + 32 * i] = v[i]; }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  int id = 0;
  if (p.ident == 1) { id = ids[row]; }
  if (p.ident == 2) { id = p.ident_id; }
  device elt* d = dst + (long)row * p.dst_ld +
                  (long)head * (p.dst_hs > 0 ? p.dst_hs : 128);
  for (int i = 0; i < 4; ++i) {
    const int dd = (int)lane + 32 * i;
    float o = v[i];
    int a0 = 0;
    for (int a = 0; a < p.naxes; ++a) {
      const int wa = p.aw[a], half_w = wa / 2;
      if (dd < a0 + wa) {
        const int j = dd - a0;
        const int col = a0 / 2 + (j % half_w);
        const float c = tcos[(long)row * p.tab_ld + col];
        const float sn = tsin[(long)row * p.tab_ld + col];
        const float other = j < half_w ? -hh[dd + half_w]
                                       : hh[dd - half_w];
        if (p.style == 1) {
          o = fma(v[i], c, other * sn);
        } else if (p.style == 2) {
          o = (float)elt(v[i] * c) + (float)elt(other * sn);
        } else {
          o = v[i] * c + other * sn;
        }
        break;
      }
      a0 += wa;
    }
    if (p.ident != 0) { o += (float)ident[id * 128 + dd]; }
    d[dd] = elt(o);
  }
}

// THE ROUTER, a threadgroup a row: the features f = gelu(proj(x)) (the
// rank-concatenated [R * KR] projection output, GELU'd here in f32), each
// expert's logit the sum over the
// R ranks of its f32 dot with the rank's gate rows, score = sigmoid; the
// top-k of score + bias (ties to the lower expert), the weights the picked
// scores normalized -- or, `forced`, the picks given (a test seam: the
// reference's picks).
//   0:feat 1:gate [R, E, KR] 2:bias f32 [E] 3:eid out [rows, K] 4:prob out
//   f32 [rows, K] 5:forced in [rows, K] 6:params   grid (256 * rows), tg 256
struct ViduRouterParams {
  int rows;
  int E;
  int R;
  int KR;
  int K;
  int forced;
};

static inline float
vidu_erf_s_(float x)
{
  const float s = x < 0.0f ? -1.0f : 1.0f;
  const float a = fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * a);
  const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t)
                            + 1.421413741f) * t - 0.284496736f) * t
                          + 0.254829592f) * t * exp(-a * a);
  return s * y;
}

// The top-k of key (ties to the lower expert) -- or the forced picks --
// and the weights, the picked scores normalized. score / key are set and
// a barrier has passed.
METAL_FUNC void vidu_router_pick_(
    threadgroup float* score, threadgroup float* key, threadgroup float* bv,
    threadgroup int* bi, threadgroup int* pick, device int* eid,
    device float* prob, const device int* forced,
    constant ViduRouterParams& p, int r, uint tid, uint sgid, uint lane)
{
  if (p.forced) {
    if (tid < (uint)p.K) { pick[tid] = forced[(long)r * p.K + tid]; }
  } else {
    for (int k = 0; k < p.K; ++k) {
      float bestv = -INFINITY;
      int besti = 1 << 30;
      if ((int)tid < p.E) { bestv = key[tid]; besti = (int)tid; }
      // A simdgroup's best, ties to the lower index.
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bestv, (ushort)o);
        const int oi = simd_shuffle_down(besti, (ushort)o);
        if (ov > bestv || (ov == bestv && oi < besti)) {
          bestv = ov;
          besti = oi;
        }
      }
      if (lane == 0) { bv[sgid] = bestv; bi[sgid] = besti; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float v0 = bv[0];
        int i0 = bi[0];
        for (int s = 1; s < 8; ++s) {
          if (bv[s] > v0 || (bv[s] == v0 && bi[s] < i0)) {
            v0 = bv[s];
            i0 = bi[s];
          }
        }
        pick[k] = i0;
        key[i0] = -INFINITY;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float sum = 0.0f;
    for (int k = 0; k < p.K; ++k) { sum += score[pick[k]]; }
    for (int k = 0; k < p.K; ++k) {
      eid[(long)r * p.K + k] = pick[k];
      prob[(long)r * p.K + k] = score[pick[k]] / sum;
    }
  }
}

kernel void vidu_router(
    const device elt*   feat   [[buffer(0)]],
    const device elt*   gate   [[buffer(1)]],
    const device float* bias   [[buffer(2)]],
    device int*         eid    [[buffer(3)]],
    device float*       prob   [[buffer(4)]],
    const device int*   forced [[buffer(5)]],
    constant ViduRouterParams& p [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int r = (int)tg;
  if (r >= p.rows) { return; }
  threadgroup float f[4096];
  threadgroup float score[256];
  threadgroup float key[256];
  threadgroup float bv[8];
  threadgroup int bi[8];
  threadgroup int pick[16];
  const int F = p.R * p.KR;
  const device elt* fr = feat + (long)r * F;
  for (int c = (int)tid; c < F; c += 256) {
    const float a = (float)fr[c];
    f[c] = 0.5f * a * (1.0f + vidu_erf_s_(a * 0.7071067811865476f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Simdgroup s takes experts s, s + 8, ...; its lanes walk K.
  for (int e = (int)sgid; e < p.E; e += 8) {
    float logit = 0.0f;
    for (int rk = 0; rk < p.R; ++rk) {
      const device elt* g = gate + ((long)rk * p.E + e) * p.KR;
      const threadgroup float* fk = f + rk * p.KR;
      float acc = 0.0f;
      for (int j = (int)lane; j < p.KR; j += 32) {
        acc += fk[j] * (float)g[j];
      }
      logit += simd_sum(acc);
    }
    if (lane == 0) {
      const float sc = 1.0f / (1.0f + exp(-logit));
      score[e] = sc;
      key[e] = sc + bias[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  vidu_router_pick_(score, key, bv, bi, pick, eid, prob, forced, p, r,
                    tid, sgid, lane);
}

// The router's top-k over logits given: [R, rows, E] f32 planes (each
// rank's dot, vidu_router_logits_nax), an expert's logit their sum in
// rank order -- the reference's all-reduced ranks -- then as vidu_router.
//   0:planes 2:bias 3:eid 4:prob 5:forced 6:params (vidu_router's)
//   grid (256 * rows), tg 256
kernel void vidu_router_topk(
    const device float* lg     [[buffer(0)]],
    const device float* bias   [[buffer(2)]],
    device int*         eid    [[buffer(3)]],
    device float*       prob   [[buffer(4)]],
    const device int*   forced [[buffer(5)]],
    constant ViduRouterParams& p [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int r = (int)tg;
  if (r >= p.rows) { return; }
  threadgroup float score[256];
  threadgroup float key[256];
  threadgroup float bv[8];
  threadgroup int bi[8];
  threadgroup int pick[16];
  const int e = (int)tid;
  if (e < p.E) {
    float logit = 0.0f;
    for (int rk = 0; rk < p.R; ++rk) {
      logit += lg[((long)rk * p.rows + r) * p.E + e];
    }
    const float sc = 1.0f / (1.0f + exp(-logit));
    score[e] = sc;
    key[e] = sc + bias[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  vidu_router_pick_(score, key, bv, bi, pick, eid, prob, forced, p, r, tid,
                    sgid, lane);
}

// The router's features split for the matrix cores: f = gelu(x) in f32
// (exact GELU, A&S erf -- vidu_router's), written as three element-type
// parts, hi = elt(f) in place, mid = elt(f - hi), lo = elt(f - hi - mid)
// beside it: hi + mid + lo is the f32 f (the one-kernel router keeps f in
// f32; the reference's bf16 run rounds it to bf16).
//   0:x [n] in / hi out 1:mid | lo, [2 n] 2:n   grid (n)
kernel void vidu_gelu_split(
    device elt*    x  [[buffer(0)]],
    device elt*    lo [[buffer(1)]],
    constant int&  n  [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
  if ((int)i >= n) { return; }
  const float a = (float)x[i];
  const float f = 0.5f * a * (1.0f + vidu_erf_s_(a * 0.7071067811865476f));
  const elt hi = elt(f);
  const float r = f - (float)hi;
  const elt mid = elt(r);
  x[i] = hi;
  lo[i] = mid;
  lo[(long)n + i] = elt(r - (float)mid);
}

// pos[sdst[slot]] = slot over the sorted pairs (the pad slots, -1, skip).
//   0:sdst 1:pos 2:npad   grid (npad)
kernel void vidu_moe_invert(
    const device int* sdst [[buffer(0)]],
    device int*       pos  [[buffer(1)]],
    constant int&     npad [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if ((int)gid >= npad) { return; }
  const int d = sdst[gid];
  if (d >= 0) { pos[d] = (int)gid; }
}

// out[m] = sum over the K picks, in pick order, of prob * Y[pos[m * K + k]]
// -- an f32 fma a pick, rounded once (the release's combine).
//   0:Y [npad, h] 1:pos 2:prob 3:out [rows, ldo] 4:params(rows, h, K, ldo)
//   grid (h / 4, rows)
struct ViduCombineParams {
  int  rows;
  int  h;
  int  K;
  long ldo;
};

kernel void vidu_moe_combine(
    const device elt*   Y    [[buffer(0)]],
    const device int*   pos  [[buffer(1)]],
    const device float* prob [[buffer(2)]],
    device elt*         out  [[buffer(3)]],
    constant ViduCombineParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const int c = (int)gid.x * 4, m = (int)gid.y;
  if (m >= p.rows || c >= p.h) { return; }
  float4 acc = float4(0.0f);
  for (int k = 0; k < p.K; ++k) {
    const long src = (long)pos[(long)m * p.K + k] * p.h + c;
    const float w = prob[(long)m * p.K + k];
    const float4 y = float4((float)Y[src], (float)Y[src + 1],
                            (float)Y[src + 2], (float)Y[src + 3]);
    acc = fma(y, float4(w), acc);
  }
  device elt* o = out + (long)m * p.ldo + c;
  o[0] = elt(acc.x); o[1] = elt(acc.y); o[2] = elt(acc.z); o[3] = elt(acc.w);
}

// ======================================================================
// THE REFINER'S LATENT UPSCALER, around its convolutions (vidu_w4a8.metal
// vidu_conv_*): f32 activations, channel-last [rows, C].

// GroupNorm(groups, C) over every row (the clip's frames and pixels), in
// two passes: partial sums a chunk of rows a channel -- `mode` 0 the
// values, 1 their squared distance from the group's mean -- then each
// group's sum over the chunks and its channels: the mean (mode 0) or
// rsqrt(variance + eps) (mode 1; the biased variance, as torch's).
//   partial: 0:x 1:mean 2:part [nchunk, C] 3:params
//            grid (256 * nchunk), threadgroup 256
//   reduce:  0:part 1:stat [groups] 2:params
//            grid (256 * groups), threadgroup 256
struct ViduGnParams {
  int   rows;
  int   c;
  int   groups;
  int   chunk;     // rows a partial
  int   nchunk;
  int   mode;
  float eps;
};

kernel void vidu_gn_partial(
    const device float* x    [[buffer(0)]],
    const device float* mean [[buffer(1)]],
    device float*       part [[buffer(2)]],
    constant ViduGnParams& p [[buffer(3)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const int r0 = (int)tg * p.chunk;
  const int r1 = min(p.rows, r0 + p.chunk);
  const int cpg = p.c / p.groups;
  for (int ch = (int)tid; ch < p.c; ch += 256) {
    const float mu = p.mode ? mean[ch / cpg] : 0.0f;
    float s = 0.0f;
    for (int r = r0; r < r1; ++r) {
      const float v = x[(long)r * p.c + ch] - mu;
      s += p.mode ? v * v : v;
    }
    part[(long)tg * p.c + ch] = s;
  }
}

kernel void vidu_gn_reduce(
    const device float* part [[buffer(0)]],
    device float*       stat [[buffer(1)]],
    constant ViduGnParams& p [[buffer(2)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  const int g = (int)tg;
  const int cpg = p.c / p.groups;
  float s = 0.0f;
  for (int i = (int)tid; i < p.nchunk * cpg; i += 256) {
    const int ck = i / cpg, ch = g * cpg + i % cpg;
    s += part[(long)ck * p.c + ch];
  }
  threadgroup float red[8];
  s = simd_sum(s);
  if (lane == 0) { red[sgid] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float a = 0.0f;
    for (int i = 0; i < 8; ++i) { a += red[i]; }
    const float n = (float)p.rows * (float)cpg;
    stat[g] = p.mode ? rsqrt(a / n + p.eps) : a / n;
  }
}

// y = silu(gn(x) w + b), or with `res` (mode 1) silu(res + gn(x) w + b):
// an UpscaleBlock's two activations.
//   0:x 1:mean 2:rstd 3:w 4:b 5:res 6:y 7:params   grid (rows * C)
kernel void vidu_gn_apply(
    const device float* x    [[buffer(0)]],
    const device float* mean [[buffer(1)]],
    const device float* rstd [[buffer(2)]],
    const device float* w    [[buffer(3)]],
    const device float* b    [[buffer(4)]],
    const device float* res  [[buffer(5)]],
    device float*       y    [[buffer(6)]],
    constant ViduGnParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
  const long n = (long)p.rows * p.c;
  if ((long)gid >= n) { return; }
  const int ch = (int)(gid % (uint)p.c);
  const int g = ch / (p.c / p.groups);
  float v = (x[gid] - mean[g]) * rstd[g] * w[ch] + b[ch];
  if (p.mode) { v = res[gid] + v; }
  y[gid] = metal::precise::divide(v, 1.0f + metal::precise::exp(-v));
}

// pixel_shuffle(2) of a per-frame [T, H, W, 4 C] map into [T, 2H, 2W, C]:
// output channel c at (2y + i, 2x + j) is input channel 4 c + 2 i + j.
//   0:in 1:out 2:params   grid (T * 2H * 2W * C)
struct ViduMapParams {
  int t, h, w, c;   // the INPUT grid (pixel shuffle: c the output's)
};

kernel void vidu_pixel_shuffle2(
    const device float* in  [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant ViduMapParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  const int H2 = 2 * p.h, W2 = 2 * p.w;
  const long n = (long)p.t * H2 * W2 * p.c;
  if ((long)gid >= n) { return; }
  const int c = (int)(gid % (uint)p.c);
  long r = (long)gid / p.c;
  const int ox = (int)(r % W2);
  r /= W2;
  const int oy = (int)(r % H2);
  const int t = (int)(r / H2);
  const int y = oy / 2, i = oy % 2, x = ox / 2, j = ox % 2;
  out[gid] = in[((long)(t * p.h + y) * p.w + x) * (4 * p.c) + 4 * c + 2 * i
                + j];
}

// Bilinear 2x per frame, torch's F.interpolate(align_corners=False):
// source = (o + 0.5) * 0.5 - 0.5, clamped at 0, the upper neighbour at the
// edge; channel-last [T, H, W, C] into [T, 2H, 2W, C].
//   0:in 1:out 2:params   grid (T * 2H * 2W * C)
kernel void vidu_bilinear2x(
    const device float* in  [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant ViduMapParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  const int H2 = 2 * p.h, W2 = 2 * p.w;
  const long n = (long)p.t * H2 * W2 * p.c;
  if ((long)gid >= n) { return; }
  const int c = (int)(gid % (uint)p.c);
  long r = (long)gid / p.c;
  const int ox = (int)(r % W2);
  r /= W2;
  const int oy = (int)(r % H2);
  const int t = (int)(r / H2);
  const float sy = max(0.5f * ((float)oy + 0.5f) - 0.5f, 0.0f);
  const float sx = max(0.5f * ((float)ox + 0.5f) - 0.5f, 0.0f);
  const int y0 = (int)sy, x0 = (int)sx;
  const int y1 = min(y0 + 1, p.h - 1), x1 = min(x0 + 1, p.w - 1);
  const float ly = sy - (float)y0, lx = sx - (float)x0;
  const device float* f = in + (long)t * p.h * p.w * p.c + c;
  const float a = f[((long)y0 * p.w + x0) * p.c];
  const float bq = f[((long)y0 * p.w + x1) * p.c];
  const float cq = f[((long)y1 * p.w + x0) * p.c];
  const float d = f[((long)y1 * p.w + x1) * p.c];
  out[gid] = (1.0f - ly) * ((1.0f - lx) * a + lx * bq)
             + ly * ((1.0f - lx) * cq + lx * d);
}

// THE REFINER'S STEP around its transformer (models/dense_refiner.py
// infer): the state is the upscaled window with its first `pre` rows (the
// first frame) replaced by the reference and every later row mixed half
// and half with noise; the transformer reads it in the element type.
//   mix: 0:up f32 [rows, C] 1:ref f32 [pre, C] 2:noise f32 [rows - pre, C]
//        3:state f32 4:tok elt 5:params   grid (rows * C)
//   out: 0:state 1:vel elt 2:out f32 [rows, C] 3:params
//        out = state - 0.5 vel past the first `pre` rows, the state
//        itself before them   grid (rows * C)
struct ViduMixParams {
  int rows;
  int c;
  int pre;   // rows the reference replaces
};

kernel void vidu_refine_mix(
    const device float* up    [[buffer(0)]],
    const device float* ref   [[buffer(1)]],
    const device float* noise [[buffer(2)]],
    device float*       state [[buffer(3)]],
    device elt*         tok   [[buffer(4)]],
    constant ViduMixParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  const long n = (long)p.rows * p.c;
  if ((long)gid >= n) { return; }
  const long pre = (long)p.pre * p.c;
  float v;
  if ((long)gid < pre) {
    v = ref[gid];
  } else {
    v = 0.5f * up[gid] + 0.5f * noise[gid - pre];
  }
  state[gid] = v;
  tok[gid] = elt(v);
}

kernel void vidu_refine_out(
    const device float* state [[buffer(0)]],
    const device elt*   vel   [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant ViduMixParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  const long pre = (long)p.pre * p.c;
  const long n = (long)p.rows * p.c;
  if ((long)gid >= n) { return; }
  out[gid] = (long)gid < pre ? state[gid]
                             : state[gid] - 0.5f * (float)vel[gid];
}
