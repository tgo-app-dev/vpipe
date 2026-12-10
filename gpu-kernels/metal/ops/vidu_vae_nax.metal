// vidu_vae_nax.metal -- Vidu-S3's video VAE convolution on the matrix
// cores (M5): vidu_vae.metal's implicit GEMM (the same operand gather into
// threadgroup memory, half operands, f32 sums, bias / addend / interleave
// in f32 at the store), its product by matmul2d over the staged tiles in
// place of steel's simdgroup MMA. A library of its own: only the VAE on a
// GPU with matrix cores loads it.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// vidu_vae.metal's, field for field.
struct ViduVconvParams {
  int ti, hi, wi;
  int to, ho, wo;
  int cin, cout;
  int xs;
  int kt, kh, kw;
  int ts, ss;
  int tp, sp;
  int up;
  int nc;
  int k, kp;
  int m;
  int add;
  int ilv;
  int bias;
};

// Output pixel (ot, oy, ox) reads input frame st = ot * ts + dt - tp, row
// sy = oy * ss + dy - sp, column sx = ox * ss + dx - sp (zero outside; with
// `up` the bounds are the upsampled 2 hi x 2 wi and the pixel (sy / 2,
// sx / 2)); frames below nc from xc (half), the rest from x.
//   0:x 1:xc half 2:w half [cout, kp] 3:b f32 4:add f32 5:y f32 6:params
//   grid (ceil(cout / BN) * 32 NSG, ceil(m / BM)), threadgroup 32 NSG
//
// Each 64-deep block's operands are gathered into registers, stored to
// threadgroup memory, and multiplied there (matmul2d over NSG simdgroups);
// the f32 tile goes out through threadgroup memory. MEASURED on the M5
// Ultra at 1920 x 1088 against two operand stages, a store straight from
// the product's registers, 128-row and 128-column tiles: this one won
// every arm (decode 2.1x, encode 2.3x steel's simdgroup kernel).
template <typename XT, int BM, int BN, int NSG>
struct VconvNax {
  enum : int {
    BK = 64,
    NT = NSG * 32,
    APT = BM * 64 / (NSG * 32),
    ATR = 64 / APT,
    BPT = BN * 64 / (NSG * 32),
    BTR = 64 / BPT,
  };
  static_assert(APT % 4 == 0 && ATR * APT == BK, "operand split");
  static_assert(BPT % 4 == 0 && BTR * BPT == BK, "weight split");

  const device XT* x;
  const device half* xc;
  const device half* w;
  constant ViduVconvParams* pp;
  int a_row, a_col, b_row, b_col, am, bn, at, ay, ax, hl, wl, khw;
  long fstride;
  bool fast;

  // The activation block kb, this thread's APT values.
  void load_x(int kb, thread half4 (&xr)[APT / 4]) const
  {
    constant ViduVconvParams& p = *pp;
    const int k0 = kb * BK + a_col;
    if (fast) {
      bool ok = am < p.m && k0 < p.k;
      const int tap = ok ? k0 / p.cin : 0;
      const int c0 = k0 - tap * p.cin;
      const int dt = tap / khw, r = tap - dt * khw;
      const int dy = r / p.kw, dx = r - dy * p.kw;
      const int st = at * p.ts + dt - p.tp;
      int sy = ay * p.ss + dy - p.sp, sx = ax * p.ss + dx - p.sp;
      ok = ok && st >= 0 && st < p.ti && sy >= 0 && sy < hl && sx >= 0 &&
           sx < wl;
      if (p.up) { sy >>= 1; sx >>= 1; }
      if (!ok) {
        for (int j = 0; j < APT / 4; ++j) { xr[j] = half4(0.0h); }
      } else if (st < p.nc) {
        const device half4* s = reinterpret_cast<const device half4*>(
            xc + (long)st * fstride + ((long)sy * p.wi + sx) * p.xs + c0);
        for (int j = 0; j < APT / 4; ++j) { xr[j] = s[j]; }
      } else {
        using XT4 = vec<XT, 4>;
        const device XT4* s = reinterpret_cast<const device XT4*>(
            x + (long)(st - p.nc) * fstride + ((long)sy * p.wi + sx) * p.xs +
            c0);
        for (int j = 0; j < APT / 4; ++j) { xr[j] = half4(s[j]); }
      }
      return;
    }
    int k = k0;
    int tap = k / p.cin, c = k - tap * p.cin;
    for (int j = 0; j < APT; ++j, ++k) {
      half v = 0.0h;
      if (am < p.m && k < p.k) {
        const int dt = tap / khw, r = tap - dt * khw;
        const int dy = r / p.kw, dx = r - dy * p.kw;
        const int st = at * p.ts + dt - p.tp;
        int sy = ay * p.ss + dy - p.sp, sx = ax * p.ss + dx - p.sp;
        if (st >= 0 && st < p.ti && sy >= 0 && sy < hl && sx >= 0 &&
            sx < wl) {
          if (p.up) { sy >>= 1; sx >>= 1; }
          const long o = ((long)sy * p.wi + sx) * p.xs + c;
          v = st < p.nc ? xc[(long)st * fstride + o]
                        : (half)x[(long)(st - p.nc) * fstride + o];
        }
      }
      xr[j / 4][j % 4] = v;
      if (++c == p.cin) { c = 0; ++tap; }
    }
  }

  // The weight block kb, this thread's BPT values.
  void load_w(int kb, thread half4 (&wr)[BPT / 4]) const
  {
    constant ViduVconvParams& p = *pp;
    if (bn < p.cout) {
      const device half4* wb = reinterpret_cast<const device half4*>(
          w + (long)bn * p.kp + kb * BK + b_col);
      for (int j = 0; j < BPT / 4; ++j) { wr[j] = wb[j]; }
    } else {
      for (int j = 0; j < BPT / 4; ++j) { wr[j] = half4(0.0h); }
    }
  }

  void store(threadgroup half* Xs, threadgroup half* Ws,
             thread const half4 (&xr)[APT / 4],
             thread const half4 (&wr)[BPT / 4]) const
  {
    threadgroup half4* xd =
        reinterpret_cast<threadgroup half4*>(Xs + a_row * BK + a_col);
    for (int j = 0; j < APT / 4; ++j) { xd[j] = xr[j]; }
    threadgroup half4* wd =
        reinterpret_cast<threadgroup half4*>(Ws + b_row * BK + b_col);
    for (int j = 0; j < BPT / 4; ++j) { wd[j] = wr[j]; }
  }
};

// The store: + bias, + addend, the temporal interleave -- f32 throughout.
METAL_FUNC void vidu_vconv_put_(device float* y, const device float* b,
                                const device float* add,
                                constant ViduVconvParams& p, int mm, int nn,
                                float v)
{
  if (mm >= p.m || nn >= p.cout) { return; }
  const int hwo = p.ho * p.wo;
  if (p.bias) { v += b[nn]; }
  long d;
  if (p.ilv) {
    const int half_c = p.cout / 2;
    const int t = mm / hwo, pix = mm - t * hwo;
    const int s = nn / half_c, c = nn - s * half_c;
    d = ((long)(2 * t + s) * hwo + pix) * half_c + c;
  } else {
    d = (long)mm * p.cout + nn;
  }
  if (p.add) { v += add[d]; }
  y[d] = v;
}

template <typename XT, int BM, int BN, int NSG>
METAL_FUNC void vidu_vconv_nax_impl(
    const device XT*    x,
    const device half*  xc,
    const device half*  w,
    const device float* b,
    const device float* add,
    device float*       y,
    constant ViduVconvParams& p,
    threadgroup half*   smem,
    uint3 tgp, uint lid)
{
  using V = VconvNax<XT, BM, BN, NSG>;
  constexpr int BK = V::BK;
  const int m0 = (int)tgp.y * BM, n0 = (int)tgp.x * BN;
  if (m0 >= p.m || n0 >= p.cout) { return; }
  // K blocks to k (kp is the weight row stride: k shortened where a
  // causal convolution skips its dead leading taps).
  const int nkb = (p.k + BK - 1) / BK;
  // Every field is set below: value-initialized first, so no aggregate
  // initializer leaves one out.
  V v{};
  v.x = x;
  v.xc = xc;
  v.w = w;
  v.pp = &p;
  v.a_row = (int)lid / V::ATR;
  v.a_col = ((int)lid % V::ATR) * V::APT;
  v.b_row = (int)lid / V::BTR;
  v.b_col = ((int)lid % V::BTR) * V::BPT;
  v.am = m0 + v.a_row;
  v.bn = n0 + v.b_row;
  const int hwo = p.ho * p.wo;
  v.at = v.am / hwo;
  v.ay = (v.am % hwo) / p.wo;
  v.ax = v.am % p.wo;
  v.hl = p.up ? 2 * p.hi : p.hi;
  v.wl = p.up ? 2 * p.wi : p.wi;
  v.khw = p.kh * p.kw;
  v.fstride = (long)p.hi * p.wi * p.xs;
  // APT columns inside one tap, read four at a time.
  v.fast = (p.cin % V::APT) == 0 && (p.xs % 4) == 0;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, /*transpose_left=*/false, /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  using TT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  auto cT = op.template get_destination_cooperative_tensor<TT, TT, float>();
  for (auto it = cT.begin(); it != cT.end(); ++it) { *it = 0.0f; }

  half4 xr[V::APT / 4], wr[V::BPT / 4];
  for (int kb = 0; kb < nkb; ++kb) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v.load_x(kb, xr);
    v.load_w(kb, wr);
    v.store(smem, smem + BM * BK, xr, wr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TT tX(smem, dextents<int32_t, 2>(BK, BM));
    TT tW(smem + BM * BK, dextents<int32_t, 2>(BK, BN));
    op.run(tX, tW, cT);
  }

  // The f32 tile through threadgroup memory (over the operand tiles).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* Ys = reinterpret_cast<threadgroup float*>(smem);
  using TS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
  TS tYs(Ys, dextents<int32_t, 2>(BN, BM));
  cT.store(tYs);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = (int)lid; e < BM * BN; e += V::NT) {
    const int i = e / BN, j = e - i * BN;
    vidu_vconv_put_(y, b, add, p, m0 + i, n0 + j, Ys[e]);
  }
}

// The threadgroup memory: the operand tiles, then (aliased over them)
// the f32 tile.
#define VIDU_VCONV_NAX(NAME, XT, BM, BN, NSG)                              \
  [[kernel, max_total_threads_per_threadgroup(32 * NSG)]]                  \
  void NAME(                                                               \
      const device XT*    x   [[buffer(0)]],                               \
      const device half*  xc  [[buffer(1)]],                               \
      const device half*  w   [[buffer(2)]],                               \
      const device float* b   [[buffer(3)]],                               \
      const device float* add [[buffer(4)]],                               \
      device float*       y   [[buffer(5)]],                               \
      constant ViduVconvParams& p [[buffer(6)]],                           \
      uint3 tgp [[threadgroup_position_in_grid]],                          \
      uint  lid [[thread_index_in_threadgroup]])                           \
  {                                                                        \
    constexpr int kOps = (BM + BN) * 64, kOut = BM * BN * 2;               \
    threadgroup half smem[kOps > kOut ? kOps : kOut];                      \
    vidu_vconv_nax_impl<XT, BM, BN, NSG>(x, xc, w, b, add, y, p, smem,     \
                                         tgp, lid);                        \
  }

VIDU_VCONV_NAX(vidu_vconv_nax_f32, float, 64, 64, 4)
VIDU_VCONV_NAX(vidu_vconv_nax_h, half, 64, 64, 4)
