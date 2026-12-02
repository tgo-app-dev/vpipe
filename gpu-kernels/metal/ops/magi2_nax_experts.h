// magi2_nax_experts.h -- MAGI-2-preview's routed experts on the matrix
// cores: the kernel body over a weight policy (the bf16 weight, or a
// model-quantize pack's affine codes widened as they are read), shared by
// magi2_nax.metal (the bf16 kernel) and magi2_nax_q.metal (the packed
// twins). Include after `elt` is defined, inside __HAVE_TENSOR__, after
// mlx/backend/metal/kernels/steel/attn/nax.h. The packed twins live in a
// library of their own: compiled into the bf16 one they cost every user
// of it device memory at its first dispatch (MEASURED: +17 MB at a turbo
// decode, the packed staged kernels in magi2_bf16).
#ifndef VPIPE_MAGI2_NAX_EXPERTS_H
#define VPIPE_MAGI2_NAX_EXPERTS_H

namespace {

using mlx::steel::BaseNAXFrag;
using mlx::steel::Int;

constexpr constant int kTm = 32;     // the sort's tile (kMaxm)
constexpr constant int kDh = 256;    // an expert head's width
constexpr constant int kDe = 64;     // the hidden chunk
constexpr constant int kWn = 2;

// magi2.metal's swiglu7: gate clamped above at 7, up to [-7, 7].
inline float
swiglu7_(float g, float u)
{
  g = min(g, 7.0f);
  u = clamp(u, -7.0f, 7.0f);
  return g / (1.0f + exp(-1.702f * g)) * (u + 1.0f);
}

using Fe = BaseNAXFrag::dtype_frag_t<elt>;

// A weight matrix [rows, cols] (row-major) of one expert, read a fragment
// at a time: rows r0 + fm (+ 8), columns c0 + fn .. + 3 (sc = (fn, fm)).
struct WBf16 {
  const device elt* w;
  int cols;
  METAL_FUNC void frag(thread Fe& f, long r0, int c0) const
  {
    BaseNAXFrag::load(f, w + r0 * cols + c0, cols, Int<1>{});
  }
};

// The same over affine codes of B bits along the columns, groups of 64.
template <int B>
struct WAff {
  const device uint* q;
  const device elt* s;
  const device elt* z;
  int cols;
  METAL_FUNC void frag(thread Fe& f, long r0, int c0) const
  {
    const short2 sc = BaseNAXFrag::get_coord();
    const int col = c0 + sc.x;
    const int wpr = cols * B / 32, gpr = cols / 64;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; ++i) {
      const long r = r0 + sc.y + 8 * i;
      const float sv = (float)s[r * gpr + col / 64];
      const float zv = (float)z[r * gpr + col / 64];
      const uint w = B == 8 ? q[r * wpr + col / 4]
                            : q[r * wpr + col / 8] >> (4 * (col % 8));
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        const uint code = B == 8 ? (w >> (8 * c)) & 0xFFu
                                 : (w >> (4 * c)) & 0xFu;
        f[i * 4 + c] = (elt)fma(sv, (float)code, zv);
      }
    }
  }
};

template <typename WL>
METAL_FUNC void
expert_nax_body(const device elt* X, const device int* srow,
                const device int* sdst, const device float* prob,
                const device int* tile2e, thread const WL& Lg,
                thread const WL& Lu, thread const WL& Ld, device float* Y,
                const int I, const device int* items, uint tg, uint sgid,
                threadgroup elt* Hs)
{
  using Frag = BaseNAXFrag;
  using fe = Frag::dtype_frag_t<elt>;
  using ff = Frag::dtype_frag_t<float>;
  const int it = items[tg];
  if (it < 0) { return; }                  // the whole threadgroup alike
  const int t = it >> 2, rows_in = ((it & 3) + 1) * kTm;
  const int e = tile2e[t];
  const int y_row = t * kTm;
  const short wm = (short)(sgid / kWn), wn = (short)(sgid % kWn);
  const int r16 = 16 * wm;                 // this simdgroup's rows
  const bool act = r16 < rows_in && srow[y_row + r16] >= 0;
  const short2 sc = Frag::get_coord();     // (fn, fm)
  // This thread's two rows of the item (fm, fm + 8) and their sources.
  const int s0 = y_row + r16 + sc.y, s1 = s0 + 8;
  const int xr0 = act ? srow[s0] : -1, xr1 = act ? srow[s1] : -1;
  const device elt* x0 = X + (long)max(xr0, 0) * kDh + sc.x;
  const device elt* x1 = X + (long)max(xr1, 0) * kDh + sc.x;
  // the expert's rows of each weight: Wg / Wu [256, I], Wd [I, 256]
  const long eg = (long)e * kDh, ed = (long)e * I;

  ff y[8];
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < 8; ++j) { y[j] = ff(0.0f); }

  for (int c0 = 0; c0 < I; c0 += kDe) {
    if (act) {
      ff g0 = ff(0.0f), g1 = ff(0.0f), u0 = ff(0.0f), u1 = ff(0.0f);
      const int nc = c0 + 32 * wn;         // this simdgroup's 32 columns
      STEEL_PRAGMA_NO_UNROLL
      for (int k = 0; k < kDh; k += 16) {
        fe a;
        const vec<elt, 4> a0 = xr0 >= 0 ? *(const device vec<elt, 4>*)(x0 + k)
                                        : vec<elt, 4>(0);
        const vec<elt, 4> a1 = xr1 >= 0 ? *(const device vec<elt, 4>*)(x1 + k)
                                        : vec<elt, 4>(0);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          a[c] = a0[c];
          a[4 + c] = a1[c];
        }
        fe bg0, bg1, bu0, bu1;
        Lg.frag(bg0, eg + k, nc);
        Lg.frag(bg1, eg + k, nc + 16);
        Lu.frag(bu0, eg + k, nc);
        Lu.frag(bu1, eg + k, nc + 16);
        Frag::template mma<float, elt, elt>(g0, g1, a, metal::false_type{},
                                            bg0, bg1, metal::false_type{});
        Frag::template mma<float, elt, elt>(u0, u1, a, metal::false_type{},
                                            bu0, bu1, metal::false_type{});
      }
      // swiglu7 into h: element i * 4 + c of a fragment sits at row
      // fm + i * 8, column fn + c.
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; ++i) {
        threadgroup elt* hr =
            Hs + (r16 + sc.y + i * 8) * kDe + 32 * wn + sc.x;
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          hr[c] = (elt)swiglu7_(g0[i * 4 + c], u0[i * 4 + c]);
          hr[16 + c] = (elt)swiglu7_(g1[i * 4 + c], u1[i * 4 + c]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      STEEL_PRAGMA_NO_UNROLL
      for (int k = 0; k < kDe; k += 16) {
        fe a;
        Frag::load(a, (const threadgroup elt*)Hs + r16 * kDe + k, kDe,
                   Int<1>{});
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 8; j += 2) {
          fe b0, b1;
          Ld.frag(b0, ed + c0 + k, 128 * wn + 16 * j);
          Ld.frag(b1, ed + c0 + k, 128 * wn + 16 * j + 16);
          Frag::template mma<float, elt, elt>(y[j], y[j + 1], a,
                                              metal::false_type{}, b0, b1,
                                              metal::false_type{});
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!act) { return; }

  // Out: y times the pair's prob at the slot's row, f32.
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const int slot = i == 0 ? s0 : s1;
    const int p = sdst[slot];
    if (p < 0) { continue; }
    const float pr = prob[p];
    device float* o = Y + (long)slot * kDh + 128 * wn + sc.x;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 8; ++j) {
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        o[16 * j + c] = y[j][i * 4 + c] * pr;
      }
    }
  }
}

}  // namespace

#endif  // VPIPE_MAGI2_NAX_EXPERTS_H
