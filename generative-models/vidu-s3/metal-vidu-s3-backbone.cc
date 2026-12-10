#include "generative-models/vidu-s3/metal-vidu-s3-backbone.h"
#include "generative-models/vidu-s3/metal-vidu-s3-refiner.h"
#include "generative-models/vidu-s3/vidu-s3-media.h"
#include "generative-models/vidu-s3/vidu-s3-profile.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/metal-sol-attention.h"
#include "generative-models/shared/tp-cut.h"
#include "generative-models/shared/wired-pool.h"
#include "generative-models/weight-set.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <span>

// The host arithmetic below (the timestep embedding, the AdaLN tables, the
// rotary angles) restates the release's f32 ops one by one: no fused
// multiply-adds.
#pragma clang fp contract(off)

namespace vpipe {
namespace genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::ComputeLibrary;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using vidu_s3::W4A8;

namespace vidu_s3 {

bool
config_from_dir(const std::string& dir, Config* cfg, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  std::ifstream in(dir + "/config.json");
  if (!in) { return fail(fmt("vidu-s3: no config.json in {}", dir)()); }
  const FlexData fd = FlexData::from_json(in);
  if (!fd.is_object()) {
    return fail(fmt("vidu-s3: {}/config.json is not an object", dir)());
  }
  const auto o = fd.as_object();
  auto num = [&](const char* k, double d) {
    return o.contains(k) ? o.at(k).as_real(d) : d;
  };
  auto str = [&](const char* k, const char* d) {
    return o.contains(k) ? std::string(o.at(k).as_string(d))
                         : std::string(d);
  };
  Config c;
  c.task = str("task", "avatar");
  c.hidden = (int)num("hidden_size", c.hidden);
  c.heads = (int)num("num_attention_heads", c.heads);
  c.layers = (int)num("num_layers", c.layers);
  c.ffn = (int)num("ffn_hidden_size", c.ffn);
  c.experts = (int)num("num_experts", c.experts);
  c.expert_ffn = (int)num("expert_hidden_size", c.expert_ffn);
  c.top_k = (int)num("top_k", c.top_k);
  c.cond_ffn = (int)num("condition_ffn_hidden_size", c.cond_ffn);
  c.text_dim = (int)num("text_dim", c.text_dim);
  c.video_ch = (int)num("video_channels", c.video_ch);
  c.dac_ch = (int)num("dac_channels", c.dac_ch);
  c.speech_ch = (int)num("speech_channels", c.speech_ch);
  c.ref_embeddings = (int)num("reference_embeddings", c.ref_embeddings);
  c.rope_interp = num("rope_interpolate_factor", 1.0);
  c.gemm_backend = str("gemm_backend", "");
  if (c.heads <= 0 || c.hidden % c.heads != 0) {
    return fail("vidu-s3: hidden_size is not a whole number of heads");
  }
  c.head_dim = c.hidden / c.heads;
  if (c.task != "avatar" && c.task != "editing") {
    return fail(fmt("vidu-s3: task '{}' is neither avatar nor editing",
                    c.task)());
  }
  if (c.gemm_backend != "w4a8" && c.gemm_backend != "int8") {
    return fail(fmt("vidu-s3: gemm_backend '{}' (the w4a8 and int8 "
                    "checkpoints are read)", c.gemm_backend)());
  }
  if (c.mini()) {
    // Every block dense: no router.
    c.experts = 0;
    c.expert_ffn = 0;
    c.top_k = 0;
    c.cond_ffn = c.ffn;
  }
  // What the kernels are built for: a head of 128, a router of at most
  // 256 experts over a 4096-wide feature, at most 16 picks.
  if (c.head_dim != 128 || c.heads % 4 != 0) {
    return fail("vidu-s3: the kernels take heads of 128, in fours");
  }
  if ((!c.mini() && (c.experts > 256 || c.top_k > 16 || c.top_k <= 0)) ||
      c.hidden > 4096 || c.hidden % 128 != 0) {
    return fail("vidu-s3: the router takes <= 256 experts, <= 16 picks, "
                "a width <= 4096");
  }
  *cfg = c;
  return true;
}

void
rope_angles(const std::vector<float>& pos, int axes,
            const std::vector<int>& widths, std::vector<float>* cos_out,
            std::vector<float>* sin_out, RopeMode mode)
{
  int cols = 0;
  for (const int w : widths) { cols += w / 2; }
  const std::size_t rows = axes > 0 ? pos.size() / (std::size_t)axes : 0;
  cos_out->assign(rows * (std::size_t)cols, 0.0f);
  sin_out->assign(rows * (std::size_t)cols, 0.0f);
  // build_phases ("exp"): freq_i = exp(f32((-2 i) * f32(1 / w)) * ln256)
  // in double, rounded to f32 ("pow": 1 / pow(256, f32((2 i) * f32(1 /
  // w))) in double, rounded; "exp2": exp2(f32((-16 i) * f32(1 / w))) in
  // double, rounded); the angle position * freq in f32; its cos and sin
  // in double, rounded.
  const float ln256 = (float)std::log(256.0);
  std::vector<float> freq;
  std::vector<int> col0;
  int c0 = 0;
  for (const int w : widths) {
    const float inv_w = (float)(1.0 / (double)w);
    col0.push_back(c0);
    for (int i = 0; i < w / 2; ++i) {
      if (mode == RopeMode::kPow) {
        const float e = (2.0f * (float)i) * inv_w;
        freq.push_back((float)(1.0 / std::pow(256.0, (double)e)));
      } else if (mode == RopeMode::kExp2) {
        const float e = (-16.0f * (float)i) * inv_w;
        freq.push_back((float)std::exp2((double)e));
      } else {
        const float e = (-2.0f * (float)i) * inv_w;
        freq.push_back((float)std::exp((double)(e * ln256)));
      }
    }
    c0 += w / 2;
  }
  for (std::size_t r = 0; r < rows; ++r) {
    for (int a = 0; a < (int)widths.size() && a < axes; ++a) {
      const float p = pos[r * (std::size_t)axes + (std::size_t)a];
      for (int i = 0; i < widths[(std::size_t)a] / 2; ++i) {
        const int c = col0[(std::size_t)a] + i;
        const float ang = p * freq[(std::size_t)c];
        (*cos_out)[r * (std::size_t)cols + (std::size_t)c] =
            (float)std::cos((double)ang);
        (*sin_out)[r * (std::size_t)cols + (std::size_t)c] =
            (float)std::sin((double)ang);
      }
    }
  }
}


float
silu(float x)
{
  return (float)((double)x / (1.0 + std::exp(-(double)x)));
}

// y[t][n] = sum_k w[n, k] x[t][k] (+ b[n]), the sum in double and rounded
// to f32 once -- the restatement's x.double() @ w.double().t().
void
host_linear(const relayvsr::RawTensor& w, const std::vector<float>& b,
            const std::vector<std::vector<float>>& xs,
            std::vector<std::vector<float>>* ys)
{
  const int N = (int)w.shape[0], K = (int)w.shape[1];
  const int T = (int)xs.size();
  ys->assign((std::size_t)T, std::vector<float>((std::size_t)N, 0.0f));
  std::vector<double> xd((std::size_t)T * (std::size_t)K);
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < K; ++k) {
      xd[(std::size_t)t * K + k] =
          (double)xs[(std::size_t)t][(std::size_t)k];
    }
  }
  const double* xp = xd.data();
  const relayvsr::RawTensor* wp = &w;
  const float* bp = b.empty() ? nullptr : b.data();
  std::vector<float*> yp((std::size_t)T);
  for (int t = 0; t < T; ++t) {
    yp[(std::size_t)t] = (*ys)[(std::size_t)t].data();
  }
  float* const* ypp = yp.data();
  const std::size_t jobs = ((std::size_t)N + 63) / 64;
  dispatch_apply(
      jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
      ^(std::size_t j) {
#pragma clang fp contract(off)
    const int n0 = (int)j * 64, n1 = std::min(N, n0 + 64);
    const bool bf = wp->kind == relayvsr::RawTensor::Kind::kBF16;
    const auto* w16 = (const std::uint16_t*)wp->buf.contents();
    const auto* w32 = (const float*)wp->buf.contents();
    double acc[16];
    for (int n = n0; n < n1; ++n) {
      for (int t = 0; t < T; ++t) { acc[t] = 0.0; }
      const std::size_t row = (std::size_t)n * (std::size_t)K;
      for (int k = 0; k < K; ++k) {
        double wv;
        if (bf) {
          const std::uint32_t u = (std::uint32_t)w16[row + (std::size_t)k]
                                  << 16;
          float f;
          std::memcpy(&f, &u, 4);
          wv = (double)f;
        } else if (wp->kind == relayvsr::RawTensor::Kind::kF32) {
          wv = (double)w32[row + (std::size_t)k];
        } else {
          wv = (double)wp->at(row + (std::size_t)k);
        }
        for (int t = 0; t < T; ++t) {
          acc[t] +=
              wv * xp[(std::size_t)t * (std::size_t)K + (std::size_t)k];
        }
      }
      for (int t = 0; t < T; ++t) {
        double v = acc[t];
        if (bp != nullptr) { v += (double)bp[n]; }
        ypp[t][n] = (float)v;
      }
    }
  });
}

bool
timestep_embedding(WeightSet& W, MetalCompute* mc,
                   const std::vector<float>& times,
                   std::vector<std::vector<float>>* temb, std::string* err)
{
  relayvsr::RawTensor l1, l2;
  std::vector<float> b1, b2;
  if (!relayvsr::read_raw(W, mc, "timestep_embed.linear1.weight", &l1) ||
      !relayvsr::read_raw(W, mc, "timestep_embed.linear2.weight", &l2) ||
      !relayvsr::read_f32(W, mc, "timestep_embed.linear1.bias", &b1) ||
      !relayvsr::read_f32(W, mc, "timestep_embed.linear2.bias", &b2)) {
    if (err != nullptr) {
      *err = "vidu-s3: the timestep embedding did not read";
    }
    return false;
  }
  const int F = (int)l1.shape[1];   // 256: cos | sin of 128 phases
  std::vector<std::vector<float>> feats;
  const float lnf = (float)(-std::log(10000.0));
  for (const float t : times) {
    // t and t * 1000 in bf16, as the release embeds them.
    const float tb = relayvsr::from_bf16(relayvsr::to_bf16(t));
    const float t1k = relayvsr::from_bf16(relayvsr::to_bf16(tb * 1000.0f));
    std::vector<float> f((std::size_t)F);
    for (int i = 0; i < F / 2; ++i) {
      const float a = (lnf * (float)i) / (float)(F / 2);
      const float freq = (float)std::exp((double)a);
      const float ph = t1k * freq;
      f[(std::size_t)i] = (float)std::cos((double)ph);
      f[(std::size_t)(F / 2 + i)] = (float)std::sin((double)ph);
    }
    feats.push_back(std::move(f));
  }
  std::vector<std::vector<float>> h;
  host_linear(l1, b1, feats, &h);
  for (auto& r : h) {
    for (float& v : r) { v = silu(v); }
  }
  host_linear(l2, b2, h, temb);
  return true;
}

}  // namespace vidu_s3

namespace {

// ---- the kernels' parameter blocks (vidu_w4a8.metal, vidu_s3.metal) ----

struct QuantP {
  int  rows, k, ks, nseg;
  long ldx;
  int  ks_in, gather, grouped, maxm;
  long inv_e, inv_s;
};

struct GemmP {
  int  m, n, ks, nseg, nr;
  long ldy;
  long w_s, w_r, w_e;
  long g_s, g_r, g_e;
  long c_s, c_r, c_e;
  int  grouped, epi;
};

struct RowP {
  int  rows, h;
  long ldx, ldy;
  int  sel_row0 = 0;
  long s_ld = 0;
};

struct HeadP {
  int  rows, heads;
  long src_ld;
  int  src_hs, src_off;
  long dst_ld;
  int  norm, naxes;
  int  aw[3];
  int  tab_ld, ident, ident_id;
  int  style;
  int  dst_hs;     // 0: 128 (see vidu_head_prep)
};

struct RouterP {
  int rows, E, R, KR, K, forced;
};

struct CombineP {
  int  rows, h, K;
  long ldo;
};

// Mini's W8A8 (the refiner's kernels, vidu_w4a8.metal).
struct I8QuantP {
  int  rows, k, g;
  long ldx;
  int  swiglu, f;
};

struct I8GemmP {
  int  m, n, k, g;
  long ldy;
};

constexpr int kVideoWidths[3] = {32, 48, 48};
constexpr int kVideoCols = 64;
constexpr int kAudioWidth = 32;
constexpr int kAudioCols = 16;

}  // namespace

// ---- the model's pieces --------------------------------------------------

// The routed experts as stored: fc1 [R, E, NR1, ks1 / 2] column-split
// (smoothing [E, ks1]), fc2 [R, E, N2, ks2 / 2] row-split per rank
// (smoothing [R, E, ks2]). A RANK of a split holds the release ranks'
// slices [r0, r1) of every part but fc1's smoothing (whole): R is then
// its count of them.
struct Experts {
  static constexpr int kParts = 8;
  int R = 0, E = 0, nr1 = 0, ks1 = 0, n2 = 0, ks2 = 0;
  SharedBuffer w1, g1, c1, i1, w2, g2, c2, i2;
  // The checkpoint's tensors, in the order of part(), and the bytes of
  // each this model reads: [off, off + len) (a rank's slices; the whole
  // tensor otherwise).
  std::string name[kParts];
  std::uint64_t off[kParts] = {};
  std::uint64_t len[kParts] = {};
  std::uint64_t whole[kParts] = {};
  // Streamed: the parts are not held; a slot is bound for each forward.
  bool streamed = false;
  bool valid() const noexcept { return R > 0; }
  SharedBuffer* part(int i) noexcept
  {
    SharedBuffer* p[kParts] = {&w1, &g1, &c1, &i1, &w2, &g2, &c2, &i2};
    return p[i];
  }
  const SharedBuffer* part(int i) const noexcept
  {
    return const_cast<Experts*>(this)->part(i);
  }
  std::uint64_t total() const noexcept
  {
    std::uint64_t t = 0;
    for (const std::uint64_t l : len) { t += l; }
    return t;
  }
  std::uint64_t bytes() const noexcept
  {
    return w1.byte_size() + g1.byte_size() + c1.byte_size() +
           i1.byte_size() + w2.byte_size() + g2.byte_size() +
           c2.byte_size() + i2.byte_size();
  }
};

// The parts' tensor names of a block's experts.
const char* const kExpertParts[Experts::kParts] = {
    "1.weight", "1.group_scale", "1.channel_scale", "1.inv_smooth",
    "2.weight", "2.group_scale", "2.channel_scale", "2.inv_smooth"};
// Whether a part is stored a slice a release rank ([R, ...]): every one
// but fc1's smoothing, which the ranks share.
constexpr bool
expert_part_ranked(int j)
{
  return j != 3;
}

// A part's bytes [off, off + len) into `dst`: the whole tensor through
// the set's stream (its counters), a rank's slices by range.
static bool
read_expert_part(WeightSet& ws, const Experts& x, int j, void* dst)
{
  if (x.off[j] == 0 && x.len[j] == x.whole[j]) {
    return ws.stream_into(x.name[j], dst, (std::size_t)x.len[j]);
  }
  return ws.src().pread_range_into(x.name[j], x.off[j],
                                   (std::size_t)x.len[j], dst);
}

// A projection: Pro's W4A8; Mini's W8A8 (the refiner's format), or, for
// Mini's caption q|k|v and output projection, plain bf16 [n, k] (no bias).
struct Lin {
  W4A8 q4;
  vidu_s3::Int8Linear q8;
  SharedBuffer bf;
  int bn = 0, bk = 0;
  bool valid() const noexcept
  {
    return q4.valid() || q8.valid() || bn > 0;
  }
  int n() const noexcept { return q4.valid() ? q4.n : q8.valid() ? q8.n : bn; }
  int k() const noexcept { return q4.valid() ? q4.k : q8.valid() ? q8.k : bk; }
  std::uint64_t bytes() const noexcept
  {
    return q4.bytes() + q8.bytes() + bf.byte_size();
  }
};

struct MetalViduS3Backbone::Block {
  int layer = 0;
  bool first = false;      // the dense video feed-forward
  bool has_cproj = false;  // the caption's own attention and MLP
  // AdaLN tables, f32 [times][4][hidden]: 1 + scale, tanh(gate),
  // 1 + mscale, tanh(mgate) -- per stream.
  SharedBuffer modx, modc, moda;
  std::vector<float> hx, hc, ha;
  SharedBuffer qn, kn, cqn, ckn, aqn, akn;   // bf16 [128]
  SharedBuffer r_embed;                      // bf16 [refs, 128]
  Lin x_qkv, x_proj, c_qkv, c_proj, a_qkv, a_proj;
  Lin x_fc1, x_fc2, c_fc1, c_fc2, a_fc1, a_fc2;   // Mini: fc1 [gate | up]
  // The router: proj [R * KR, hidden] (ranks concatenated), gate
  // [R, E, KR] bf16, the selection bias f32 [E].
  SharedBuffer r_proj, r_gate, r_bias;
  int r_R = 0, r_KR = 0;
  Experts ex;
  bool moe() const noexcept { return ex.valid(); }
};

namespace {

enum Slot : int {
  kX, kA, kCap, kRt,
  kInV, kInA, kInC, kInR,
  kTin, kQkv, kQ, kAQ, kCQ, kRQ, kK, kV, kAtt, kPo, kHid, kFo,
  kQ8, kRs,
  kFeat, kEid, kProb, kHist, kBoff, kT2e, kCur, kNt, kSrow, kSdst,
  kPos, kH1, kY,
  kCos, kSin, kIds, kOut,
  kS, kSQ, kInS,
  kSolA,
  kSlots
};

}  // namespace

struct MetalViduS3Backbone::Impl {
  MetalCompute* mc = nullptr;
  CommandStream stream;
  ComputeLibrary lib_w, lib_s, lib_elt;
  ComputeFunction quant, g32, g64;
  // Mini's W8A8: the per-group quantizer (row-major scales, or group-
  // major for the matrix-core GEMM), the simdgroup GEMMs and the matrix-
  // core one (vidu_i8_nax_m64, BIT-IDENTICAL to them).
  ComputeFunction i8q, i8qgm, i8g32, i8g64, i8n;
  bool i8nax = false;
  // The matrix-core twins (32 x 128, 64 x 128, 128 x 64 tiles), and how
  // many GEMMs took them.
  ComputeLibrary lib_n;
  ComputeFunction n32, n64, router_lg;
  // The second form (vidu_w4a8_nax2_*: the codes loaded once for two
  // steps, full tiles without row tests -- the same bits; 1.5x the first
  // on the projections' shapes, MEASURED on the M5 Ultra), where a rank's
  // rows are a multiple of 32 and a segment's K of 128.
  // VPIPE_VIDU_W4A8_FIRST=1 the A/B.
  ComputeFunction t32, t64;
  bool two = false;
  bool nax = false;
  bool router_mma = false;
  long nax_gemms = 0;
  // A W4A8 GEMM's kernel and grid: `rows` dense rows, or (`tiles` > 0)
  // the sort's tiles of `bm` rows.
  struct Go {
    const ComputeFunction* fn;
    unsigned gx, gy, tg;
  };
  Go w4a8_go(int n, int rows, int tiles, int bm, int nr, int ks)
  {
    if (!nax) {
      const int b = tiles > 0 ? bm : rows >= 128 ? 64 : 32;
      return {b == 64 ? &g64 : &g32, (unsigned)((n + 63) / 64) * 128u,
              (unsigned)(tiles > 0 ? tiles : (rows + b - 1) / b), 128u};
    }
    ++nax_gemms;
    if (two && nr % 32 == 0 && ks % 128 == 0) {
      // 64 x 64, or 32 x 64 for the sort's 32-row tiles and short GEMMs.
      const int b = tiles > 0 ? bm : rows >= 256 ? 64 : 32;
      const unsigned tg = 32u * (unsigned)(b / 32) * 2u;
      return {b == 64 ? &t64 : &t32, (unsigned)((n + 63) / 64) * tg,
              (unsigned)(tiles > 0 ? tiles : (rows + b - 1) / b), tg};
    }
    const ComputeFunction* f = &n32;
    int wm = 1, wn = 4;
    // 32 x 128 is the fastest tile at every shape the release runs
    // (MEASURED, M5 Ultra: 1.06-1.10x the 128 x 64 and 64 x 128 ones on
    // the projections); 64 x 128 only for the sort's 64-row tiles.
    if (tiles > 0 && bm == 64) { f = &n64; wm = 2; }
    const unsigned tg = 32u * (unsigned)(wm * wn);
    const int bn = 32 * wn, rb = 32 * wm;
    return {f, (unsigned)((n + bn - 1) / bn) * tg,
            (unsigned)(tiles > 0 ? tiles : (rows + rb - 1) / rb), tg};
  }
  ComputeFunction rms_scale, gate_res, head_prep, router, invert, combine;
  // Sol-Attn's output, head-major, back to the projection's rows.
  ComputeFunction transpose;
  ComputeFunction router_topk, gelu;
  ComputeFunction ifill, hist, sort_setup, scatter;
  SharedBuffer dummy;
  std::vector<SharedBuffer> scratch = std::vector<SharedBuffer>(kSlots);
  std::vector<SharedBuffer> forced;   // a forward's forced picks, a call each
  // The streamed experts' two slots, each part in its own buffer.
  SharedBuffer slot[2][Experts::kParts];
  WiredPool wire;
  // Trunk.
  SharedBuffer pe_w, pe_b, pe_n;   // patch embedding (+ RMSNorm weight f32)
  SharedBuffer ae_w, ae_b, ae_n;   // audio embedding
  SharedBuffer cy_w, cy_b;         // caption projection
  SharedBuffer fl_w, fl_b;         // final linear
  SharedBuffer fscale;             // f32 [times][hidden]
  std::vector<float> hfscale;

  // Scratch slots: reserved at the forward's start at their widest
  // (reserve()), so nothing grows mid-forward -- a slot grown inside an
  // open command buffer held the copy it replaced until completion.
  // `regrown` counts a request past the reservation (a bound wrong).
  int regrown = 0;
  SharedBuffer& buf(int slot, std::size_t bytes)
  {
    SharedBuffer& b = scratch[(std::size_t)slot];
    if (b.empty() || b.byte_size() < bytes) {
      if (!b.empty()) { ++regrown; }
      b = mc->make_shared_buffer(std::max<std::size_t>(bytes, 256));
    }
    return b;
  }
  void reserve(int slot, std::size_t bytes)
  {
    SharedBuffer& b = scratch[(std::size_t)slot];
    if (bytes == 0 || (!b.empty() && b.byte_size() >= bytes)) { return; }
    b = SharedBuffer();
    b = mc->make_shared_buffer(std::max<std::size_t>(bytes, 256));
  }
};

namespace {

// A W4A8 projection; a RANK (`c` active, Pro) reads the release ranks'
// slices [r0, r1) of a column or row split -- the column's smoothing
// whole, the row's its slices' -- into buffers of its own (a share is
// never the set's cache), and a dense one whole.
bool
load_w4a8_(WeightSet& ws, MetalCompute* mc, const std::string& nm, W4A8* out,
           std::string* err, const vidu_s3::TpCut& c = {})
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const auto* wi = ws.src().info(nm + ".weight");
  const auto* ii = ws.src().info(nm + ".inv_smooth");
  if (wi == nullptr || ii == nullptr || wi->dtype != "U8" ||
      ii->dtype != "F32") {
    return fail(fmt("vidu-s3: '{}' is not a W4A8 projection", nm)());
  }
  W4A8 p;
  if (wi->shape.size() == 2) {
    p.kind = W4A8::Kind::kDense;
    p.n = (int)wi->shape[0];
    p.nr = p.n;
    p.ks = (int)wi->shape[1] * 2;
  } else if (wi->shape.size() == 3 && ii->shape.size() == 1) {
    p.kind = W4A8::Kind::kColumn;
    p.nr = (int)wi->shape[1];
    p.n = (int)wi->shape[0] * p.nr;
    p.ks = (int)wi->shape[2] * 2;
  } else if (wi->shape.size() == 3 && ii->shape.size() == 2) {
    p.kind = W4A8::Kind::kRow;
    p.nseg = (int)wi->shape[0];
    p.n = (int)wi->shape[1];
    p.nr = p.n;
    p.ks = (int)wi->shape[2] * 2;
    if ((int)ii->shape[0] != p.nseg) {
      return fail(fmt("vidu-s3: '{}' smooths {} slices for {}", nm,
                      ii->shape[0], p.nseg)());
    }
  } else {
    return fail(fmt("vidu-s3: '{}' has a layout this port does not read",
                    nm)());
  }
  if (p.ks % 128 != 0 || (int)ii->shape.back() != p.ks) {
    return fail(fmt("vidu-s3: '{}' smooths {} inputs of {}", nm,
                    ii->shape.back(), p.ks)());
  }
  p.k = p.ks;
  const auto res = WeightSet::Residency::Copied;
  if (c.active && p.kind != W4A8::Kind::kDense) {
    // The release's four ranks: [R, ...] a slice each.
    const int R = (int)wi->shape[0];
    if (R != 4 || c.r0 < 0 || c.r1 > R || c.r0 >= c.r1) {
      return fail(fmt("vidu-s3: '{}' holds {} rank slices, not the "
                      "release's 4", nm, R)());
    }
    const std::vector<std::pair<int, int>> rows{{c.r0, c.r1}};
    auto cut = [&](const std::string& t, const char* dt) {
      SharedBuffer b = tp_read_rows(mc, ws.src(), t, dt, R, rows);
      if (b.empty()) {
        b = tp_cut(mc, ws.read(t, mc, res), R, rows, 0, 0);
      }
      return b;
    };
    p.w = cut(nm + ".weight", "U8");
    p.gs = cut(nm + ".group_scale", "U8");
    p.cs = cut(nm + ".channel_scale", "F32");
    if (p.kind == W4A8::Kind::kColumn) {
      p.n = (c.r1 - c.r0) * p.nr;
      p.inv = ws.tensor(nm + ".inv_smooth", mc, res);
    } else {
      p.nseg = c.r1 - c.r0;
      p.inv = cut(nm + ".inv_smooth", "F32");
    }
  } else {
    p.w = ws.tensor(nm + ".weight", mc, res);
    p.gs = ws.tensor(nm + ".group_scale", mc, res);
    p.cs = ws.tensor(nm + ".channel_scale", mc, res);
    p.inv = ws.tensor(nm + ".inv_smooth", mc, res);
  }
  if (p.w.empty() || p.gs.empty() || p.cs.empty() || p.inv.empty()) {
    return fail(fmt("vidu-s3: '{}' did not read", nm)());
  }
  *out = std::move(p);
  return true;
}

// What load_w4a8_ holds of `nm` off its headers (0: not a W4A8 tensor):
// a rank's slices of a column / row split's parts, the rest whole.
std::uint64_t
w4a8_part_bytes_(const MetalLlamaWeights::TensorInfo& ti,
                 const vidu_s3::TpCut& c)
{
  if (!c.active || ti.shape.size() < 2 || ti.shape[0] != 4) {
    return ti.nbytes;
  }
  return ti.nbytes / 4 * (std::uint64_t)(c.r1 - c.r0);
}

// A bf16 tensor kept as stored.
SharedBuffer
bf16_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
      std::string* err)
{
  const auto* i = ws.src().info(nm);
  if (i == nullptr || i->dtype != "BF16") {
    if (err != nullptr) {
      *err = fmt("vidu-s3: '{}' is missing or not bf16", nm)();
    }
    return SharedBuffer{};
  }
  SharedBuffer b = ws.tensor(nm, mc, WeightSet::Residency::Copied);
  if (b.empty() && err != nullptr) {
    *err = fmt("vidu-s3: '{}' did not read", nm)();
  }
  return b;
}

// A small tensor as an f32 buffer (norm weights, the router's bias).
SharedBuffer
f32_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
     std::string* err)
{
  std::vector<float> v;
  if (!relayvsr::read_f32(ws, mc, nm, &v)) {
    if (err != nullptr) { *err = fmt("vidu-s3: '{}' did not read", nm)(); }
    return SharedBuffer{};
  }
  return relayvsr::upload_f32(mc, v);
}

}  // namespace

MetalViduS3Backbone::~MetalViduS3Backbone()
{
  // The held experts back out of the wired pool: only unwiring gives the
  // pool its bytes back, so a buffer dropped wired would leak them for
  // the rest of the run.
  if (_p && _p->wire.on()) {
    for (auto& Bp : _blocks) {
      Experts& x = Bp->ex;
      if (!x.valid() || x.streamed) { continue; }
      SharedBuffer* bs[Experts::kParts];
      for (int j = 0; j < Experts::kParts; ++j) { bs[j] = x.part(j); }
      _p->wire.note_unwired(_p->wire.wire_set(
          std::span<SharedBuffer* const>(bs, Experts::kParts), false));
    }
  }
}

std::unique_ptr<MetalViduS3Backbone>
MetalViduS3Backbone::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                          const Config& cfg, const Options& opt,
                          std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr && err->empty()) { *err = m; }
    return std::unique_ptr<MetalViduS3Backbone>{};
  };
  if (!ws || mc == nullptr) { return fail("vidu-s3: no weights"); }
  if (opt.times.empty() || opt.times.size() > 16) {
    return fail("vidu-s3: give the schedule's times (1..16)");
  }
  std::unique_ptr<MetalViduS3Backbone> m(new MetalViduS3Backbone());
  m->_cfg = cfg;
  m->_opt = opt;
  if (m->_opt.sink < 0) { m->_opt.sink = cfg.avatar() ? 4 : 1; }
  if (m->_opt.cache < 0) { m->_opt.cache = cfg.avatar() ? 19 : 7; }
  if (m->_opt.chunk_frames < 0) {
    m->_opt.chunk_frames = cfg.avatar() ? 3 : 1;
  }
  // The int8 attention runs on the matrix cores' flash kernel alone.
  if (!mc->supports_matrix_cores()) { m->_opt.sage = 0; }
  m->_opt.sage = std::clamp(m->_opt.sage, 0, 2);
  // A RANK: its heads, and the feed-forward rows (Mini) or the release's
  // ranks (Pro) that follow them.
  if (opt.tp.active()) {
    std::string te;
    if (cfg.head_dim != 128 ||
        !vidu_s3::cut_of(opt.tp, cfg.heads, !cfg.mini(), &m->_cut, &te)) {
      return fail(te.empty() ? "vidu-s3: the backbone's heads are not 128 "
                               "wide: it does not split"
                             : te);
    }
    m->_tp = std::make_unique<vidu_s3::TpLink>(mc);
    if (!m->_tp->valid()) {
      return fail("vidu-s3: the split's exchange kernels did not load");
    }
  }
  const vidu_s3::TpCut& cut = m->_cut;
  m->_ws = ws;
  m->_mc = mc;
  m->_p = std::make_unique<Impl>();
  Impl& P = *m->_p;
  P.mc = mc;
  m->_ops = std::make_unique<relayvsr::Ops>();
  {
    std::string oe;
    if (!m->_ops->load(mc, true, &oe)) { return fail(oe); }
    m->_ops->set_flops(&m->_flops);
  }
  P.lib_w = mc->load_library("vidu_w4a8_bf16");
  P.lib_s = mc->load_library("vidu_s3_bf16");
  P.lib_elt = mc->load_library("llm_elementwise_bf16");
  struct Need {
    ComputeFunction* fn;
    const ComputeLibrary* lib;
    const char* name;
  };
  const Need need[] = {
      {&P.quant, &P.lib_w, "vidu_w4a8_quant"},
      {&P.g32, &P.lib_w, "vidu_w4a8_gemm_m32"},
      {&P.g64, &P.lib_w, "vidu_w4a8_gemm_m64"},
      {&P.rms_scale, &P.lib_s, "vidu_rms_scale"},
      {&P.gate_res, &P.lib_s, "vidu_gate_res"},
      {&P.head_prep, &P.lib_s, "vidu_head_prep"},
      {&P.router, &P.lib_s, "vidu_router"},
      {&P.router_topk, &P.lib_s, "vidu_router_topk"},
      {&P.gelu, &P.lib_s, "vidu_gelu_split"},
      {&P.invert, &P.lib_s, "vidu_moe_invert"},
      {&P.combine, &P.lib_s, "vidu_moe_combine"},
      {&P.ifill, &P.lib_elt, "moe_ifill_i32"},
      {&P.hist, &P.lib_elt, "moe_hist_i32"},
      {&P.sort_setup, &P.lib_elt, "moe_sort_setup_i32"},
      {&P.scatter, &P.lib_elt, "moe_scatter_i32"},
  };
  for (const Need& n : need) {
    *n.fn = n.lib->function(n.name);
    if (!n.fn->valid()) {
      return fail(fmt("vidu-s3: kernel '{}' did not load", n.name)());
    }
  }
  if (cfg.mini()) {
    const Need mn[] = {
        {&P.i8q, &P.lib_w, "vidu_i8_quant"},
        {&P.i8qgm, &P.lib_w, "vidu_i8_quant_gm"},
        {&P.i8g32, &P.lib_w, "vidu_i8_gemm_m32"},
        {&P.i8g64, &P.lib_w, "vidu_i8_gemm_m64"},
    };
    for (const Need& n : mn) {
      *n.fn = n.lib->function(n.name);
      if (!n.fn->valid()) {
        return fail(fmt("vidu-s3: kernel '{}' did not load", n.name)());
      }
    }
  }
  if (mc->supports_matrix_cores()) {
    P.lib_n = mc->load_library("vidu_w4a8_nax_bf16");
    // The router's logits on the matrix cores whatever the W4A8 GEMMs
    // take (matrix_cores is THEIR switch and their A/B); its own A/B is
    // VPIPE_VIDU_ROUTER_GEMV=1, the one-kernel router a row.
    P.router_lg = P.lib_n.function("vidu_router_logits_nax_k1024");
    P.router_mma = P.router_lg.valid() &&
                   std::getenv("VPIPE_VIDU_ROUTER_GEMV") == nullptr;
  }
  if (cfg.mini() && opt.matrix_cores && mc->supports_matrix_cores() &&
      std::getenv("VPIPE_VIDU_NO_NAX") == nullptr) {
    // Mini's W8A8 on the matrix cores (the refiner's GEMM): its scales
    // read group-major, both sides.
    P.i8n = P.lib_n.function("vidu_i8_nax_m64");
    P.i8nax = P.i8n.valid();
    if (!P.i8nax) {
      return fail("vidu-s3: the matrix-core W8A8 kernel did not load");
    }
  } else if (opt.matrix_cores && mc->supports_matrix_cores() &&
             std::getenv("VPIPE_VIDU_NO_NAX") == nullptr) {
    P.n32 = P.lib_n.function("vidu_w4a8_nax_m32");
    P.n64 = P.lib_n.function("vidu_w4a8_nax_m64");
    P.t32 = P.lib_n.function("vidu_w4a8_nax2_m32n64");
    P.t64 = P.lib_n.function("vidu_w4a8_nax2_m64");
    P.nax = P.n32.valid() && P.n64.valid();
    if (!P.nax || !P.t32.valid() || !P.t64.valid()) {
      return fail("vidu-s3: the matrix-core W4A8 kernels did not load");
    }
    P.two = std::getenv("VPIPE_VIDU_W4A8_FIRST") == nullptr;
  }
  if (m->_opt.sol.enabled) {
    std::string se;
    m->_sol = MetalSolAttention::load(mc, true, &se);
    if (!m->_sol) { return fail("vidu-s3: Sol-Attn did not load: " + se); }
    sol::Config& sc = m->_opt.sol;
    if (sc.thresh == sol::Threshold::kExact &&
        !m->_sol->exact_available()) {
      return fail("vidu-s3: this host's Sol-Attn has no 'exact' "
                  "threshold");
    }
    if (sc.key_block <= 0) { sc.key_block = sol::kBlock; }
    if (sc.key_block % m->_sol->key_block_unit() != 0) {
      return fail(fmt("vidu-s3: the Sol key block {} is not a multiple "
                      "of the exact kernel's {}",
                      sc.key_block, m->_sol->key_block_unit())());
    }
    sc.dense_layers = std::max(sc.dense_layers, 0);
    sc.local_radius = std::max(sc.local_radius, 0);
    P.transpose = P.lib_elt.function("transpose_abd_f16");
    if (!P.transpose.valid()) {
      return fail("vidu-s3: kernel 'transpose_abd_f16' did not load");
    }
  }
  P.dummy = mc->make_shared_buffer(256);
  P.stream = mc->make_command_stream();
  WeightSet& W = *ws;
  std::string e;
  // ---- trunk ------------------------------------------------------------
  P.pe_w = bf16_(W, mc, "patch_embed.0.weight", &e);
  P.pe_b = bf16_(W, mc, "patch_embed.0.bias", &e);
  P.pe_n = f32_(W, mc, "patch_embed.1.weight", &e);
  P.cy_w = bf16_(W, mc, "c_embed.y_proj.weight", &e);
  P.cy_b = bf16_(W, mc, "c_embed.y_proj.bias", &e);
  P.fl_w = bf16_(W, mc, "final_layer.linear.weight", &e);
  P.fl_b = bf16_(W, mc, "final_layer.linear.bias", &e);
  if (cfg.avatar()) {
    P.ae_w = bf16_(W, mc, "a_embed.0.weight", &e);
    P.ae_b = bf16_(W, mc, "a_embed.0.bias", &e);
    P.ae_n = f32_(W, mc, "a_embed.1.weight", &e);
  }
  if (!e.empty()) { return fail(e); }
  // ---- the timestep embedding and the final scale, on the host -----------
  const int H = cfg.hidden;
  std::vector<std::vector<float>> temb;
  {
    std::string te;
    if (!vidu_s3::timestep_embedding(W, mc, opt.times, &temb, &te)) {
      return fail(te);
    }
  }
  std::vector<std::vector<float>> stemb = temb;
  for (auto& r : stemb) {
    for (float& v : r) { v = vidu_s3::silu(v); }
  }
  {
    relayvsr::RawTensor fa;
    std::vector<float> fb;
    if (!relayvsr::read_raw(W, mc, "final_layer.adaln_modulation.1.weight",
                            &fa) ||
        !relayvsr::read_f32(W, mc, "final_layer.adaln_modulation.1.bias",
                            &fb)) {
      return fail("vidu-s3: the final layer's modulation did not read");
    }
    std::vector<std::vector<float>> y;
    vidu_s3::host_linear(fa, fb, stemb, &y);
    P.hfscale.clear();
    for (const auto& r : y) {
      for (const float v : r) { P.hfscale.push_back(1.0f + v); }
    }
    P.fscale = relayvsr::upload_f32(mc, P.hfscale);
  }
  // ---- blocks -------------------------------------------------------------
  // The wired pool held experts are admitted through (closed with no
  // session's pool: every block the count asks for is held).
  P.wire.open(mc);
  bool admit = true;
  std::vector<int> layers = opt.layers;
  if (layers.empty()) {
    for (int L = 0; L < cfg.layers; ++L) { layers.push_back(L); }
  }
  for (const int L : layers) {
    if (L < 0 || L >= cfg.layers) {
      return fail(fmt("vidu-s3: no block {}", L)());
    }
    auto B = std::make_unique<Block>();
    B->layer = L;
    const std::string p = fmt("vidu_blocks.{}.", L)();
    const std::string sa = p + "self_attention.";
    B->has_cproj = W.has(sa + "c_proj.weight");
    // The AdaLN tables: modulate_proj(silu(temb)) at every time.
    auto table = [&](const char* s, SharedBuffer* gpu,
                     std::vector<float>* host) {
      const std::string nm = p + s + "_adamod.modulate_proj.";
      relayvsr::RawTensor w;
      std::vector<float> b;
      if (!relayvsr::read_raw(W, mc, nm + "weight", &w) ||
          !relayvsr::read_f32(W, mc, nm + "bias", &b) ||
          w.shape.size() != 2 || (int)w.shape[0] != 4 * H) {
        e = fmt("vidu-s3: '{}weight' did not read", nm)();
        return false;
      }
      std::vector<std::vector<float>> y;
      vidu_s3::host_linear(w, b, stemb, &y);
      host->clear();
      for (const auto& r : y) {
        for (int j = 0; j < 4; ++j) {
          for (int c = 0; c < H; ++c) {
            const float v = r[(std::size_t)(j * H + c)];
            host->push_back(j == 0 || j == 2
                                ? 1.0f + v
                                : (float)std::tanh((double)v));
          }
        }
      }
      *gpu = relayvsr::upload_f32(mc, *host);
      return !gpu->empty();
    };
    if (!table("x", &B->modx, &B->hx) || !table("c", &B->modc, &B->hc)) {
      return fail(e);
    }
    if (cfg.avatar() && !table("a", &B->moda, &B->ha)) { return fail(e); }
    B->qn = bf16_(W, mc, sa + "q_layernorm.weight", &e);
    B->kn = bf16_(W, mc, sa + "k_layernorm.weight", &e);
    B->cqn = bf16_(W, mc, sa + "c_q_layernorm.weight", &e);
    B->ckn = bf16_(W, mc, sa + "c_k_layernorm.weight", &e);
    if (cfg.avatar()) {
      B->r_embed = bf16_(W, mc, sa + "r_embed.weight", &e);
    }
    if (!e.empty()) { return fail(e); }
    if (cfg.avatar()) {
      B->aqn = bf16_(W, mc, sa + "a_q_layernorm.weight", &e);
      B->akn = bf16_(W, mc, sa + "a_k_layernorm.weight", &e);
      if (!e.empty()) { return fail(e); }
    }
    if (cfg.mini()) {
      // Mini: every block dense, W8A8 but the caption's q|k|v and output
      // projection (bf16, no bias); the feed-forwards SwiGLU.
      // A RANK takes its share of each (vidu-s3-tp.h: tp_slice).
      auto i8 = [&](const std::string& nm, Lin* l) {
        if (!cut.active) {
          return vidu_s3::load_int8_linear(W, mc, nm, P.i8nax, &l->q8, &e);
        }
        const auto* wi = W.src().info(nm + ".weight");
        if (wi == nullptr || wi->shape.size() != 2) {
          e = fmt("vidu-s3: '{}' is not an int8 projection", nm)();
          return false;
        }
        const vidu_s3::TpSlice sl = vidu_s3::tp_slice(
            cut, vidu_s3::tp_role_of(nm), (int)wi->shape[0],
            (int)wi->shape[1], vidu_s3::int8_fc2_group(W.src(), nm));
        return vidu_s3::load_int8_linear_cut(W, mc, nm, P.i8nax, sl, &l->q8,
                                             &e);
      };
      // The caption's bf16 q|k|v (a rank: its heads' rows) and output
      // projection (its heads' input columns).
      auto bf = [&](const std::string& nm, Lin* l) {
        const auto* ti = W.src().info(nm);
        if (ti == nullptr || ti->dtype != "BF16" || ti->shape.size() != 2) {
          e = fmt("vidu-s3: '{}' is missing or not a bf16 matrix", nm)();
          return false;
        }
        const int n = (int)ti->shape[0], k = (int)ti->shape[1];
        if (!cut.active) {
          l->bf = bf16_(W, mc, nm, &e);
          l->bn = n;
          l->bk = k;
          return !l->bf.empty();
        }
        const std::string stem = nm.substr(0, nm.rfind(".weight"));
        const vidu_s3::TpSlice sl =
            vidu_s3::tp_slice(cut, vidu_s3::tp_role_of(stem), n, k, 64);
        if (sl.c0 == 0 && sl.c1 == k) {
          l->bf = tp_read_rows(mc, W.src(), nm, "BF16", n, sl.rows);
        }
        if (l->bf.empty()) {
          l->bf = genai::tp_cut(
              mc, W.read(nm, mc, WeightSet::Residency::Copied), n, sl.rows,
              (std::size_t)sl.c0 * 2, (std::size_t)sl.c1 * 2);
        }
        if (l->bf.empty()) {
          e = fmt("vidu-s3: a share of '{}' did not read", nm)();
          return false;
        }
        l->bn = sl.n();
        l->bk = sl.k();
        return true;
      };
      if (!i8(sa + "x_qkv", &B->x_qkv) || !i8(sa + "x_proj", &B->x_proj) ||
          !bf(sa + "c_qkv.weight", &B->c_qkv) ||
          !i8(p + "x_mlp.linear_fc1", &B->x_fc1) ||
          !i8(p + "x_mlp.linear_fc2", &B->x_fc2)) {
        return fail(e);
      }
      if (B->has_cproj &&
          (!bf(sa + "c_proj.weight", &B->c_proj) ||
           !i8(p + "c_mlp.linear_fc1", &B->c_fc1) ||
           !i8(p + "c_mlp.linear_fc2", &B->c_fc2))) {
        return fail(e);
      }
      if (cfg.avatar() &&
          (!i8(sa + "a_qkv", &B->a_qkv) || !i8(sa + "a_proj", &B->a_proj) ||
           !i8(p + "a_mlp.linear_fc1", &B->a_fc1) ||
           !i8(p + "a_mlp.linear_fc2", &B->a_fc2))) {
        return fail(e);
      }
      // The shapes the forward takes: q|k|v 3 x the heads' width, the
      // projections from it to H, a feed-forward [gate | up] whose half
      // is its fc2's input (a rank's share of each).
      const int HA = (cut.active ? cut.heads() : cfg.heads) * 128;
      auto is = [](const Lin& l, int n, int k) {
        return l.n() == n && l.k() == k;
      };
      auto ffn_ok = [&](const Lin& f1, const Lin& f2) {
        return !f1.valid() ||
               (f1.k() == H && f2.n() == H && f1.n() == 2 * f2.k());
      };
      if (!is(B->x_qkv, 3 * HA, H) || !is(B->x_proj, H, HA) ||
          !is(B->c_qkv, 3 * HA, H) ||
          (B->has_cproj && !is(B->c_proj, H, HA)) ||
          (cfg.avatar() &&
           (!is(B->a_qkv, 3 * HA, H) || !is(B->a_proj, H, HA))) ||
          !ffn_ok(B->x_fc1, B->x_fc2) || !ffn_ok(B->c_fc1, B->c_fc2) ||
          !ffn_ok(B->a_fc1, B->a_fc2)) {
        return fail(fmt("vidu-s3: block {} is not the layout this port "
                        "reads", L)());
      }
      B->first = true;
      m->_blocks.push_back(std::move(B));
      continue;
    }
    auto q4 = [&](const std::string& nm, Lin* l) {
      return load_w4a8_(W, mc, nm, &l->q4, &e, cut);
    };
    if (!q4(sa + "x_qkv", &B->x_qkv) || !q4(sa + "x_proj", &B->x_proj) ||
        !q4(sa + "c_qkv", &B->c_qkv)) {
      return fail(e);
    }
    if (B->has_cproj &&
        (!q4(sa + "c_proj", &B->c_proj) ||
         !q4(p + "c_mlp.linear_fc1", &B->c_fc1) ||
         !q4(p + "c_mlp.linear_fc2", &B->c_fc2))) {
      return fail(e);
    }
    if (cfg.avatar()) {
      if (!q4(sa + "a_qkv", &B->a_qkv) || !q4(sa + "a_proj", &B->a_proj) ||
          !q4(p + "a_mlp.linear_fc1", &B->a_fc1) ||
          !q4(p + "a_mlp.linear_fc2", &B->a_fc2)) {
        return fail(e);
      }
    }
    if (W.has(p + "x_mlp.linear_fc1.weight")) {
      B->first = true;
      if (!q4(p + "x_mlp.linear_fc1", &B->x_fc1) ||
          !q4(p + "x_mlp.linear_fc2", &B->x_fc2)) {
        return fail(e);
      }
    }
    // A rank's shapes: q|k|v its heads' (the release's column split,
    // whole ranks of heads), an output projection from them (a row
    // split's slices) or, dense, from every head (gathered first).
    {
      const int HA = (cut.active ? cut.heads() : cfg.heads) * 128;
      auto qkv_ok = [&](const Lin& l) {
        return !l.valid() || l.n() == 3 * HA;
      };
      auto out_ok = [&](const Lin& l) {
        if (!l.valid()) { return true; }
        const W4A8& w = l.q4;
        if (w.kind == W4A8::Kind::kDense) { return w.k == H; }
        return w.kind == W4A8::Kind::kRow && w.nseg * w.ks == HA &&
               w.n == H;
      };
      if (!qkv_ok(B->x_qkv) || !qkv_ok(B->c_qkv) || !qkv_ok(B->a_qkv) ||
          !out_ok(B->x_proj) || !out_ok(B->c_proj) || !out_ok(B->a_proj)) {
        return fail(fmt("vidu-s3: block {}'s attention is not the layout "
                        "this port reads", L)());
      }
    }
    if (!B->first) {
      const std::string mp = p + "x_mlp.";
      B->r_proj = bf16_(W, mc, mp + "router.proj.weight", &e);
      B->r_gate = bf16_(W, mc, mp + "router.gate.weight", &e);
      B->r_bias = f32_(W, mc, mp + "router.expert_bias", &e);
      if (!e.empty()) { return fail(e); }
      const auto* pi = W.src().info(mp + "router.proj.weight");
      const auto* gi = W.src().info(mp + "router.gate.weight");
      if (pi->shape.size() != 3 || gi->shape.size() != 3 ||
          (int)pi->shape[2] != H || (int)gi->shape[1] != cfg.experts ||
          gi->shape[2] != pi->shape[1] || gi->shape[0] != pi->shape[0] ||
          pi->shape[0] * pi->shape[1] > 4096) {
        return fail(fmt("vidu-s3: block {}'s router is not the layout this "
                        "port reads", L)());
      }
      B->r_R = (int)pi->shape[0];
      B->r_KR = (int)pi->shape[1];
      Experts& x = B->ex;
      const std::string ef = mp + "experts.linear_fc";
      const auto* w1 = W.src().info(ef + "1.weight");
      const auto* w2 = W.src().info(ef + "2.weight");
      const auto* i2 = W.src().info(ef + "2.inv_smooth");
      if (w1 == nullptr || w2 == nullptr || i2 == nullptr ||
          w1->shape.size() != 4 || w2->shape.size() != 4) {
        return fail(fmt("vidu-s3: block {}'s experts did not read", L)());
      }
      x.R = (int)w1->shape[0];
      x.E = (int)w1->shape[1];
      x.nr1 = (int)w1->shape[2];
      x.ks1 = (int)w1->shape[3] * 2;
      x.n2 = (int)w2->shape[2];
      x.ks2 = (int)w2->shape[3] * 2;
      if (x.E != cfg.experts || (int)w2->shape[0] != x.R ||
          x.R * x.nr1 != x.R * x.ks2 || x.n2 != H || x.ks1 != H ||
          (int)i2->shape.back() != x.ks2) {
        return fail(fmt("vidu-s3: block {}'s experts are not the layout "
                        "this port reads", L)());
      }
      // A rank reads the release ranks' slices [r0, r1) of each part.
      if (cut.active && x.R != 4) {
        return fail(fmt("vidu-s3: block {}'s experts hold {} rank slices, "
                        "not the release's 4", L, x.R)());
      }
      for (int j = 0; j < Experts::kParts; ++j) {
        x.name[j] = ef + kExpertParts[j];
        const auto* ti = W.src().info(x.name[j]);
        if (ti == nullptr) {
          return fail(fmt("vidu-s3: '{}' is missing", x.name[j])());
        }
        x.whole[j] = ti->nbytes;
        x.len[j] = ti->nbytes;
        if (cut.active && expert_part_ranked(j)) {
          if (ti->shape.empty() || (int)ti->shape[0] != x.R ||
              ti->nbytes % (std::uint64_t)x.R != 0) {
            return fail(fmt("vidu-s3: '{}' is not a slice a rank",
                            x.name[j])());
          }
          const std::uint64_t per = ti->nbytes / (std::uint64_t)x.R;
          x.off[j] = per * (std::uint64_t)cut.r0;
          x.len[j] = per * (std::uint64_t)(cut.r1 - cut.r0);
        }
      }
      if (cut.active) { x.R = cut.r1 - cut.r0; }
      const std::uint64_t eb = x.total();
      if (m->_expert_bytes != 0 && eb != m->_expert_bytes) {
        return fail("vidu-s3: MoE blocks of different expert sizes");
      }
      m->_expert_bytes = eb;
      // HELD while the count asks AND the wired pool admits the block;
      // from the first refusal on every MoE block streams.
      x.streamed = (opt.resident_moe >= 0 &&
                    m->_moe_held >= opt.resident_moe) ||
                   !admit || (P.wire.on() && !P.wire.wirable(eb));
      if (x.streamed) {
        admit = false;
        ++m->_moe_streamed;
      } else {
        // Read once, UNCACHED, into buffers of the model's own: through
        // the shard's mapping every byte would pass the page cache too.
        for (int j = 0; j < Experts::kParts; ++j) {
          SharedBuffer& b = *x.part(j);
          b = mc->make_shared_buffer((std::size_t)x.len[j]);
          if (b.empty() || !read_expert_part(W, x, j, b.contents())) {
            return fail(fmt("vidu-s3: '{}' did not read", x.name[j])());
          }
        }
        if (P.wire.on()) {
          SharedBuffer* bs[Experts::kParts];
          for (int j = 0; j < Experts::kParts; ++j) { bs[j] = x.part(j); }
          const std::size_t got = P.wire.wire_set(
              std::span<SharedBuffer* const>(bs, Experts::kParts), true);
          P.wire.note_wired(mc, got, eb);
          if (got < eb && !P.wire.wirable(eb)) { admit = false; }
        }
        ++m->_moe_held;
      }
    }
    m->_blocks.push_back(std::move(B));
  }
  // The two slots the streamed experts are read into, each part at a
  // block's size.
  if (m->_moe_streamed > 0) {
    const Experts* x0 = nullptr;
    for (const auto& Bp : m->_blocks) {
      if (Bp->ex.streamed) { x0 = &Bp->ex; break; }
    }
    for (int s = 0; s < 2; ++s) {
      for (int j = 0; j < Experts::kParts; ++j) {
        P.slot[s][j] = mc->make_shared_buffer((std::size_t)x0->len[j]);
        if (P.slot[s][j].empty()) {
          return fail("vidu-s3: the expert slots did not allocate");
        }
      }
    }
  }
  return m;
}

std::unique_ptr<MetalViduS3Backbone::Run>
MetalViduS3Backbone::begin() const
{
  auto r = std::make_unique<Run>();
  r->blocks.resize(_blocks.size());
  return r;
}

void
MetalViduS3Backbone::force_routes(std::vector<std::vector<int>> routes)
{
  _forced = std::move(routes);
  _forced_next = 0;
}

std::vector<float>
MetalViduS3Backbone::mod_table(int block, char stream) const
{
  if (block < 0 || block >= (int)_blocks.size()) { return {}; }
  const Block& B = *_blocks[(std::size_t)block];
  return stream == 'x' ? B.hx : stream == 'c' ? B.hc : B.ha;
}

std::vector<float>
MetalViduS3Backbone::final_scale() const
{
  return _p->hfscale;
}

std::uint64_t
MetalViduS3Backbone::resident_bytes() const
{
  const Impl& P = *_p;
  std::uint64_t b = 0;
  for (const SharedBuffer* s :
       {&P.pe_w, &P.pe_b, &P.pe_n, &P.ae_w, &P.ae_b, &P.ae_n, &P.cy_w,
        &P.cy_b, &P.fl_w, &P.fl_b, &P.fscale}) {
    b += s->byte_size();
  }
  for (const auto& Bp : _blocks) {
    const Block& B = *Bp;
    for (const SharedBuffer* s :
         {&B.modx, &B.modc, &B.moda, &B.qn, &B.kn, &B.cqn, &B.ckn, &B.aqn,
          &B.akn, &B.r_embed, &B.r_proj, &B.r_gate, &B.r_bias}) {
      b += s->byte_size();
    }
    for (const Lin* w :
         {&B.x_qkv, &B.x_proj, &B.c_qkv, &B.c_proj, &B.a_qkv, &B.a_proj,
          &B.x_fc1, &B.x_fc2, &B.c_fc1, &B.c_fc2, &B.a_fc1, &B.a_fc2}) {
      b += w->bytes();
    }
    b += B.ex.bytes();
  }
  for (const auto& sl : P.slot) {
    for (const SharedBuffer& x : sl) { b += x.byte_size(); }
  }
  return b;
}

bool
MetalViduS3Backbone::cut_of(const std::string& dir, const TpShare& tp,
                            vidu_s3::TpCut* out, std::string* err)
{
  *out = vidu_s3::TpCut{};
  if (!tp.active()) { return true; }
  Config cfg;
  std::string e;
  if (!vidu_s3::config_from_dir(dir, &cfg, &e)) {
    if (err != nullptr) { *err = e; }
    return false;
  }
  if (cfg.head_dim != 128) {
    if (err != nullptr) {
      *err = "vidu-s3: the backbone's heads are not 128 wide: it does not "
             "split";
    }
    return false;
  }
  return vidu_s3::cut_of(tp, cfg.heads, !cfg.mini(), out, err);
}

std::uint64_t
MetalViduS3Backbone::expert_block_bytes(const std::string& dir,
                                        const TpShare& tp)
{
  auto o = MetalLlamaWeights::open_model(dir);
  if (!o) { return 0; }
  const MetalLlamaWeights& src = *o;
  vidu_s3::TpCut c;
  if (!cut_of(dir, tp, &c, nullptr)) { c = vidu_s3::TpCut{}; }
  for (int L = 0; L < 64; ++L) {
    const std::string ef =
        fmt("vidu_blocks.{}.x_mlp.experts.linear_fc", L)();
    std::uint64_t t = 0;
    bool all = true;
    for (int j = 0; j < Experts::kParts; ++j) {
      const auto* ti = src.info(ef + kExpertParts[j]);
      if (ti == nullptr) { all = false; break; }
      if (c.active && expert_part_ranked(j) && !ti->shape.empty() &&
          ti->shape[0] > 0) {
        t += ti->nbytes / (std::uint64_t)ti->shape[0] *
             (std::uint64_t)(c.r1 - c.r0);
      } else {
        t += ti->nbytes;
      }
    }
    if (all) { return t; }
  }
  return 0;
}

std::uint64_t
MetalViduS3Backbone::trunk_bytes(const std::string& dir, int times,
                                 const TpShare& tp)
{
  auto o = MetalLlamaWeights::open_model(dir);
  if (!o) { return 0; }
  const MetalLlamaWeights& src = *o;
  Config cfg;
  std::string e;
  if (!vidu_s3::config_from_dir(dir, &cfg, &e)) { return 0; }
  if (times <= 0) {
    times = (int)vidu_s3::schedule_times(cfg.avatar()).size();
  }
  // A RANK's share (cut_of; where it does not fit, whole -- the load
  // refuses it).
  vidu_s3::TpCut c;
  if (!cut_of(dir, tp, &c, nullptr)) { c = vidu_s3::TpCut{}; }
  auto ends = [](const std::string& n, const char* x) {
    const std::size_t k = std::strlen(x);
    return n.size() >= k && n.compare(n.size() - k, k, x) == 0;
  };
  const std::uint64_t H = (std::uint64_t)cfg.hidden;
  std::uint64_t t = 0;
  for (const std::string& n : src.tensor_names()) {
    // A rank's share of a block projection: Mini's W8A8 by its role
    // (tp_slice; the scales with the weight) and the caption's bf16 q|k|v
    // rows and output-projection columns, Pro's W4A8 release-rank slices.
    if (c.active && n.rfind("vidu_blocks.", 0) == 0 &&
        n.find("_mlp.experts.") == std::string::npos &&
        n.find(".router.") == std::string::npos) {
      const auto* ti = src.info(n);
      if (ti == nullptr) { continue; }
      if (cfg.mini() && ends(n, ".weight_scale")) { continue; }
      if (cfg.mini() && ends(n, ".weight") && ti->dtype == "I8") {
        t += vidu_s3::int8_linear_cut_bytes(
            src, n.substr(0, n.size() - 7), c);
        continue;
      }
      if (cfg.mini() && ti->dtype == "BF16" && ti->shape.size() == 2 &&
          (ends(n, ".c_qkv.weight") || ends(n, ".c_proj.weight"))) {
        const std::string stem = n.substr(0, n.size() - 7);
        const vidu_s3::TpSlice sl = vidu_s3::tp_slice(
            c, vidu_s3::tp_role_of(stem), (int)ti->shape[0],
            (int)ti->shape[1], 64);
        t += (std::uint64_t)sl.n() * (std::uint64_t)sl.k() * 2;
        continue;
      }
      if (!cfg.mini() && (n.find("self_attention.") != std::string::npos ||
                          n.find("_mlp.linear_fc") != std::string::npos) &&
          (ends(n, ".weight") || ends(n, ".group_scale") ||
           ends(n, ".channel_scale") || ends(n, ".inv_smooth")) &&
          n.find("layernorm") == std::string::npos &&
          n.find("r_embed") == std::string::npos) {
        t += w4a8_part_bytes_(*ti, c);
        continue;
      }
    }
    // The experts (streamed or held apart); what a load consumes into
    // tables (the timestep MLP, the AdaLN projections) or never reads
    // (the null caption's embedding).
    if (n.find("_mlp.experts.") != std::string::npos ||
        n.rfind("timestep_embed.", 0) == 0 || n == "c_embed.y_embedding") {
      continue;
    }
    // A stream's AdaLN table: 4 vectors of H a time, f32; the final
    // layer's scale: one.
    if (n.find("_adamod.modulate_proj.weight") != std::string::npos) {
      t += (std::uint64_t)times * 4 * H * 4;
      continue;
    }
    if (n == "final_layer.adaln_modulation.1.weight") {
      t += (std::uint64_t)times * H * 4;
      continue;
    }
    if (n.find("_adamod.") != std::string::npos ||
        n.find("adaln_modulation") != std::string::npos) {
      continue;
    }
    if (const auto* ti = src.info(n)) { t += ti->nbytes; }
  }
  return t;
}

// ---- what a run holds ----------------------------------------------------

// The headers' shapes run_bytes reads.
struct MetalViduS3Backbone::Dims {
  int blocks = 0, moe = 0;
  int r_R = 0, r_KR = 0;          // the router's
  int xR = 0, nr1 = 0, ks1 = 0, ks2 = 0, n2 = 0;   // the experts'
  // The widest quantized input a W4A8 projection takes (nseg x ks), or a
  // W8A8 one's (k), by the stream that feeds it: video (and references),
  // caption, audio; and a W8A8 input's most scale groups (0: W4A8's 4).
  std::uint64_t kv = 0, kc = 0, ka = 0;
  std::uint64_t gv = 0, gc = 0, ga = 0;
  std::uint64_t f1v = 0, f1c = 0;   // feed-forward hidden widths
};

namespace {

using RunDims = MetalViduS3Backbone::Dims;


// nseg x ks of a W4A8 projection off its smoothing vector's shape.
std::uint64_t
w4a8_cols_(const MetalLlamaWeights::TensorInfo* ii)
{
  if (ii == nullptr || ii->shape.empty()) { return 0; }
  std::uint64_t c = (std::uint64_t)ii->shape.back();
  if (ii->shape.size() >= 2) { c *= (std::uint64_t)ii->shape[0]; }
  return c;
}

RunDims
run_dims_(const MetalLlamaWeights& src, const vidu_s3::Config& cfg,
          const std::vector<int>& layers, const vidu_s3::TpCut& cut = {})
{
  RunDims d;
  std::vector<int> L = layers;
  if (L.empty()) {
    for (int i = 0; i < cfg.layers; ++i) { L.push_back(i); }
  }
  d.blocks = (int)L.size();
  // A Pro rank's W4A8 widths: its release ranks' share of 4.
  auto rel4 = [&](std::uint64_t v) {
    return cut.active ? v / 4 * (std::uint64_t)cut.rel() : v;
  };
  d.f1c = cfg.mini() ? 0 : rel4((std::uint64_t)cfg.cond_ffn);
  for (const int l : L) {
    const std::string p = fmt("vidu_blocks.{}.", l)();
    for (const std::string& n : src.tensor_names()) {
      if (n.compare(0, p.size(), p) != 0) { continue; }
      const std::string wtail = ".weight_scale";
      if (n.size() > wtail.size() &&
          n.compare(n.size() - wtail.size(), wtail.size(), wtail) == 0) {
        // A W8A8 projection: its input k (the weight's) and its groups.
        const auto* si = src.info(n);
        const auto* wi =
            src.info(n.substr(0, n.size() - wtail.size()) + ".weight");
        if (si == nullptr || wi == nullptr || si->shape.size() != 2 ||
            wi->shape.size() != 2) {
          continue;
        }
        // A rank's share (tp_slice): its input columns and their groups,
        // fc1's rows.
        const std::string stem = n.substr(0, n.size() - wtail.size());
        const vidu_s3::TpSlice sl = vidu_s3::tp_slice(
            cut, vidu_s3::tp_role_of(stem), (int)wi->shape[0],
            (int)wi->shape[1], vidu_s3::int8_fc2_group(src, stem));
        const std::uint64_t k = (std::uint64_t)sl.k();
        const std::uint64_t g = (std::uint64_t)si->shape[1] * k /
                                (std::uint64_t)wi->shape[1];
        const std::uint64_t n1 = (std::uint64_t)sl.n();
        const std::string mod = n.substr(p.size());
        auto has = [&](const char* x) {
          return mod.find(x) != std::string::npos;
        };
        const bool fc1 = has("linear_fc1");
        if (has("c_mlp")) {
          d.kc = std::max(d.kc, k);
          d.gc = std::max(d.gc, g);
          if (fc1) { d.f1c = std::max(d.f1c, n1); }
        } else if (has("a_qkv") || has("a_proj") || has("a_mlp")) {
          d.ka = std::max(d.ka, k);
          d.ga = std::max(d.ga, g);
          if (fc1) { d.f1c = std::max(d.f1c, n1); }
        } else {
          d.kv = std::max(d.kv, k);
          d.gv = std::max(d.gv, g);
        }
        continue;
      }
      const std::string tail = ".inv_smooth";
      if (n.size() < tail.size() ||
          n.compare(n.size() - tail.size(), tail.size(), tail) != 0 ||
          n.find(".experts.") != std::string::npos) {
        continue;
      }
      const auto* ii = src.info(n);
      // A row split's [4, ks]: the rank's release ranks of them.
      const std::uint64_t c =
          ii != nullptr && ii->shape.size() >= 2 && cut.active
              ? w4a8_cols_(ii) / (std::uint64_t)ii->shape[0] *
                    (std::uint64_t)cut.rel()
              : w4a8_cols_(ii);
      const std::string mod = n.substr(p.size());
      auto has = [&](const char* k) {
        return mod.find(k) != std::string::npos;
      };
      if (has("c_qkv") || has("c_proj") || has("c_mlp")) {
        d.kc = std::max(d.kc, c);
      } else if (has("a_qkv") || has("a_proj") || has("a_mlp")) {
        d.ka = std::max(d.ka, c);
      } else {
        d.kv = std::max(d.kv, c);
      }
    }
    const std::string mp = p + "x_mlp.";
    if (const auto* f1 = src.info(mp + "linear_fc1.weight")) {
      // Dense: [n, ks / 2] (or column / row layouts: n the leading dims
      // but the last).
      std::uint64_t n = 1;
      for (std::size_t i = 0; i + 1 < f1->shape.size(); ++i) {
        n *= (std::uint64_t)f1->shape[i];
      }
      // A rank's share: Mini's [gate | up] rows (tp_slice), Pro's release
      // ranks of a [4, ...] layout (a dense one whole).
      if (cut.active && cfg.mini() && f1->shape.size() == 2) {
        const std::string stem = mp + "linear_fc1";
        n = (std::uint64_t)vidu_s3::tp_slice(
                cut, vidu_s3::TpRole::kFc1, (int)f1->shape[0],
                (int)f1->shape[1], vidu_s3::int8_fc2_group(src, stem))
                .n();
      } else if (cut.active && f1->shape.size() == 3) {
        n = rel4(n);
      }
      d.f1v = std::max(d.f1v, n);
      continue;
    }
    ++d.moe;
    if (d.xR > 0) { continue; }
    const auto* pi = src.info(mp + "router.proj.weight");
    const auto* w1 = src.info(mp + "experts.linear_fc1.weight");
    const auto* w2 = src.info(mp + "experts.linear_fc2.weight");
    if (pi != nullptr && pi->shape.size() == 3) {
      d.r_R = (int)pi->shape[0];
      d.r_KR = (int)pi->shape[1];
    }
    if (w1 != nullptr && w2 != nullptr && w1->shape.size() == 4 &&
        w2->shape.size() == 4) {
      d.xR = cut.active ? cut.rel() : (int)w1->shape[0];
      d.nr1 = (int)w1->shape[2];
      d.ks1 = (int)w1->shape[3] * 2;
      d.n2 = (int)w2->shape[2];
      d.ks2 = (int)w2->shape[3] * 2;
    }
  }
  if (d.f1v == 0) { d.f1v = (std::uint64_t)cfg.ffn; }
  return d;
}

// The frames a block's history holds at most: the cache past the sink
// (or the sink region's own reach), plus the chunk a commit appends.
int
hist_frames_cap_(const MetalViduS3Backbone::Options& o)
{
  const int Tc = std::max(o.chunk_frames, 1);
  return std::max(o.cache, o.sink + Tc) + Tc;
}

int
hist_rows_(const MetalViduS3Backbone::Options& o, int hw)
{
  return hist_frames_cap_(o) * hw;
}

// Avatar's audio history: the picture's 8 tokens, then 25 a chunk.
int
hist_audio_rows_(const MetalViduS3Backbone::Options& o)
{
  const int Tc = std::max(o.chunk_frames, 1);
  const int f = hist_frames_cap_(o);
  return 8 + (f - 1 + Tc - 1) / Tc * 25;
}

std::uint64_t
page_(std::uint64_t b)
{
  constexpr std::uint64_t kPage = 16384;
  return (std::max<std::uint64_t>(b, 256) + kPage - 1) / kPage * kPage;
}

// SOL-ATTN'S SCRATCH, a call's alone (its summaries, routing, CSR and two
// partial outputs, all dead at the merge that ends it): carved first from
// the fused q|k|v projection's slot -- dead from the last head copy to the
// next block's projection -- then from an arena of its own sized here, at
// the call's geometry (`n` queries over `lt` keys); whichever arm the GPU
// runs (the matrix cores' tiles and partials differ), the larger.
// `left`: what neither lend holds (0 where the arena is right), and Sol's
// own pinned few hundred bytes.
std::uint64_t
sol_arena_bytes_(int heads, std::uint64_t n, std::uint64_t lt, int kb,
                 std::uint64_t lend, std::uint64_t* left = nullptr)
{
  constexpr std::uint64_t kCarveSlack = 32 * 16384;   // a page a buffer
  std::uint64_t a = 0;
  for (const bool nax : {false, true}) {
    a = std::max<std::uint64_t>(
        a, MetalSolAttention::band_private_bytes(
               heads, heads, (int)n, (int)lt, 128, kb, nax,
               (std::size_t)lend, 0));
  }
  if (a > 0) { a += kCarveSlack; }
  if (left != nullptr) {
    std::uint64_t l = 0;
    for (const bool nax : {false, true}) {
      l = std::max<std::uint64_t>(
          l, MetalSolAttention::band_private_bytes(
                 heads, heads, (int)n, (int)lt, 128, kb, nax,
                 (std::size_t)lend, (std::size_t)a));
    }
    *left = l + MetalSolAttention::pinned_bytes();
  }
  return a;
}

int
sol_key_block_(const sol::Config& c)
{
  return c.key_block > 0 ? c.key_block : sol::kBlock;
}

// A rank's heads (Options::tp; every head unsplit), what its attention's
// scratch is as wide as.
int
share_heads_(const vidu_s3::Config& cfg,
             const MetalViduS3Backbone::Options& o)
{
  vidu_s3::TpCut c;
  if (!vidu_s3::cut_of(o.tp, cfg.heads, !cfg.mini(), &c, nullptr) ||
      !c.active) {
    return cfg.heads;
  }
  return c.heads();
}

// Each scratch slot at its widest over a run of this shape: what forward()
// reserves at its start and run_bytes() books.
std::vector<std::uint64_t>
slot_table_(const vidu_s3::Config& cfg,
            const MetalViduS3Backbone::Options& o, const RunDims& d,
            const MetalViduS3Backbone::RunShape& s)
{
  std::vector<std::uint64_t> t((std::size_t)kSlots, 0);
  const bool avatar = cfg.avatar();
  const std::uint64_t H = (std::uint64_t)cfg.hidden, row = H * 2;
  // A row of heads: a rank's (H unsplit).
  const std::uint64_t hrow = (std::uint64_t)share_heads_(cfg, o) * 128 * 2;
  const std::uint64_t hw = (std::uint64_t)s.grid_h * s.grid_w;
  const std::uint64_t Tc = (std::uint64_t)std::max(o.chunk_frames, 1);
  const std::uint64_t N = Tc * hw;
  const std::uint64_t A = avatar ? 25 : 0;
  const std::uint64_t C = (std::uint64_t)std::max(s.caption_tokens, 1);
  const std::uint64_t R = (std::uint64_t)std::max(s.ref_tokens, 0);
  const std::uint64_t R1 = std::max<std::uint64_t>(R, 1);
  const std::uint64_t A1 = std::max<std::uint64_t>(A, 1);
  const std::uint64_t Ns = avatar ? 0 : N;
  const std::uint64_t Hv = (std::uint64_t)hist_rows_(o, (int)hw) - N;
  const std::uint64_t Ha =
      avatar ? (std::uint64_t)hist_audio_rows_(o) - A : 0;
  const std::uint64_t Mv = avatar ? N : 2 * N;
  const std::uint64_t Mmax = std::max({Mv, A, C, R, (std::uint64_t)1});
  const std::uint64_t Lt =
      avatar ? R + Hv + N + Ha + A + C : Hv + N + Ns + R + C;
  const std::uint64_t AC = (std::uint64_t)(cfg.dac_ch + cfg.speech_ch);
  const std::uint64_t vc = (std::uint64_t)cfg.video_ch;
  t[kInV] = N * vc * 2;
  t[kInA] = avatar ? A * AC * 2 : 0;
  t[kInC] = C * (std::uint64_t)cfg.text_dim * 2;
  t[kInS] = Ns * vc * 2;
  t[kInR] = R * vc * 2;
  t[kIds] = R * 4;
  // The rotary tables: 64 columns a video token (the chunk, the history,
  // the references, editing's two segment rows), 16 an audio one.
  const std::uint64_t rot =
      (N + Hv + R + (avatar ? 0 : 2)) * 64 + (A + Ha) * 16;
  t[kCos] = t[kSin] = std::max<std::uint64_t>(rot, 1) * 4;
  t[kX] = N * row;
  t[kA] = A1 * row;
  t[kCap] = C * row;
  t[kRt] = R1 * row;
  t[kTin] = Mmax * row;
  t[kQkv] = Mmax * 3 * hrow;
  t[kQ] = N * hrow;
  t[kAQ] = A1 * hrow;
  t[kCQ] = C * hrow;
  t[kRQ] = R1 * hrow;
  t[kK] = t[kV] = Lt * hrow;
  t[kAtt] = Mmax * hrow;
  t[kPo] = t[kFo] = Mmax * row;
  t[kOut] = N * vc * 2;
  t[kS] = (avatar ? 1 : N) * row;
  t[kSQ] = (avatar ? 1 : N) * hrow;
  // The W4A8 quantizer's codes and row scales, by the rows each stream's
  // projections take (the video's feed-forward over the source too).
  const std::uint64_t Mvr = std::max(Mv, R1);
  std::uint64_t q8 = std::max({Mvr * d.kv, C * d.kc, A * d.ka});
  auto groups = [](std::uint64_t g) {
    return std::max<std::uint64_t>(g, 4);
  };
  std::uint64_t rs = std::max({Mvr * groups(d.gv), C * groups(d.gc),
                               A * groups(d.ga)}) * 4;
  t[kHid] = std::max(Mvr * d.f1v, std::max(C, A) * d.f1c) * 2;
  if (d.moe > 0 && d.xR > 0) {
    const std::uint64_t E = (std::uint64_t)cfg.experts;
    const std::uint64_t np = Mvr * (std::uint64_t)cfg.top_k;
    // Either tile the forward may sort by (32 on the matrix cores, 64
    // past 8192 pairs elsewhere): the most tiles, the most padded rows.
    const std::uint64_t t32 = (np + 31) / 32 + std::min(E, np);
    const std::uint64_t t64 = np >= 8192 ? (np + 63) / 64 + std::min(E, np)
                                         : t32;
    const std::uint64_t tiles = t32;
    const std::uint64_t npad = std::max(t32 * 32, t64 * 64);
    t[kFeat] = Mvr * (std::uint64_t)(d.r_R * d.r_KR) * 2;
    t[kEid] = t[kProb] = t[kPos] = np * 4;
    t[kHist] = t[kBoff] = t[kCur] = E * 4;
    t[kT2e] = tiles * 4;
    t[kNt] = 4;
    t[kSrow] = t[kSdst] = npad * 4;
    t[kH1] = npad * (std::uint64_t)(d.xR * d.nr1) * 2;
    t[kY] = npad * (std::uint64_t)d.n2 * 2;
    q8 = std::max({q8, npad * (std::uint64_t)d.ks1,
                   npad * (std::uint64_t)(d.xR * d.ks2)});
    rs = std::max(rs, npad * (std::uint64_t)d.xR * 4);
  }
  t[kQ8] = q8;
  t[kRs] = rs;
  // Sol-Attn: the video's chunk over every key (sol_arena_bytes_).
  if (o.sol.enabled) {
    t[kSolA] = sol_arena_bytes_(share_heads_(cfg, o), N, Lt,
                                sol_key_block_(o.sol), t[kQkv]);
  }
  return t;
}

// The widest attention SageAttention may take over a run of this shape,
// queries by keys: the video's chunk over every key the history can hold
// (editing's source attends fewer), or one reference picture (at most
// the set) over its own. What the forward reserves and run_bytes books.
std::pair<int, int>
sage_extent_(const vidu_s3::Config& cfg,
             const MetalViduS3Backbone::Options& o,
             const MetalViduS3Backbone::RunShape& s)
{
  const bool avatar = cfg.avatar();
  const long hw = (long)s.grid_h * s.grid_w;
  const long N = (long)std::max(o.chunk_frames, 1) * hw;
  const long A = avatar ? 25 : 0;
  const long C = std::max(s.caption_tokens, 1);
  const long R = std::max(s.ref_tokens, 0);
  const long Ns = avatar ? 0 : N;
  const long Hv = (long)hist_rows_(o, (int)hw) - N;
  const long Ha = avatar ? (long)hist_audio_rows_(o) - A : 0;
  const long Lt = avatar ? R + Hv + N + Ha + A + C : Hv + N + Ns + R + C;
  return {(int)std::max(N, R), (int)Lt};
}

// A rank's exchanges over a run of this shape (bytes; 0 0 unsplit): the
// widest partial it sums (a stream's rows; the video's feed-forward over
// editing's source too) and the widest whole projection's input it
// gathers (Pro's dense W4A8: x_proj, editing's c_proj).
std::pair<std::size_t, std::size_t>
tp_bytes_(const vidu_s3::Config& cfg, const MetalViduS3Backbone::Options& o,
          const MetalViduS3Backbone::RunShape& s)
{
  if (!o.tp.active()) { return {0, 0}; }
  const bool avatar = cfg.avatar();
  const std::size_t row = (std::size_t)cfg.hidden * 2;
  const std::size_t hw = (std::size_t)s.grid_h * s.grid_w;
  const std::size_t N = (std::size_t)std::max(o.chunk_frames, 1) * hw;
  const std::size_t A = avatar ? 25 : 0;
  const std::size_t C = (std::size_t)std::max(s.caption_tokens, 1);
  const std::size_t R = (std::size_t)std::max(s.ref_tokens, 0);
  const std::size_t Mv = avatar ? N : 2 * N;
  const std::size_t reduce = std::max({Mv, A, C, R}) * row;
  const std::size_t gather =
      cfg.mini() ? 0 : std::max({N, R, avatar ? 0 : C}) * row;
  return {reduce, gather};
}

std::uint64_t
run_bytes_(const vidu_s3::Config& cfg, const MetalViduS3Backbone::Options& o,
           const RunDims& d, const MetalViduS3Backbone::RunShape& s)
{
  const bool avatar = cfg.avatar();
  // A row of heads: a rank's (H unsplit).
  const std::uint64_t row = (std::uint64_t)share_heads_(cfg, o) * 128 * 2;
  const std::uint64_t hw = (std::uint64_t)s.grid_h * s.grid_w;
  const std::uint64_t N = (std::uint64_t)std::max(o.chunk_frames, 1) * hw;
  const std::uint64_t C = (std::uint64_t)std::max(s.caption_tokens, 1);
  const std::uint64_t R = (std::uint64_t)std::max(s.ref_tokens, 0);
  // Per block: the history, the caption's and references' keys and
  // values, editing's source keys.
  std::uint64_t per = 2 * page_((std::uint64_t)hist_rows_(o, (int)hw) * row) +
                      2 * page_(C * row);
  if (R > 0) { per += 2 * page_(R * row); }
  if (avatar) {
    per += 2 * page_((std::uint64_t)hist_audio_rows_(o) * row);
  } else {
    per += 2 * page_(N * row);
  }
  std::uint64_t b = (std::uint64_t)d.blocks * per;
  for (const std::uint64_t v : slot_table_(cfg, o, d, s)) {
    if (v > 0) { b += page_(v); }
  }
  // SageAttention's operands, made once at the run's widest call.
  if (o.sage > 0) {
    const auto [qn, kn] = sage_extent_(cfg, o, s);
    b += relayvsr::Ops::cross_int8_bytes(share_heads_(cfg, o), qn, kn,
                                         o.sage);
  }
  // What Sol-Attn's lends leave it to make itself (nothing, where the
  // arena is right) and its pinned bytes.
  if (o.sol.enabled) {
    const std::vector<std::uint64_t> t = slot_table_(cfg, o, d, s);
    const std::uint64_t hw = (std::uint64_t)s.grid_h * s.grid_w;
    const std::uint64_t N = (std::uint64_t)std::max(o.chunk_frames, 1) * hw;
    const auto [qn, kn] = sage_extent_(cfg, o, s);
    (void)qn;
    std::uint64_t left = 0;
    (void)sol_arena_bytes_(share_heads_(cfg, o), N, (std::uint64_t)kn,
                           sol_key_block_(o.sol), t[kQkv], &left);
    b += page_(left);
  }
  // A rank's partial, the others' sum and its gather (TpLink).
  if (o.tp.active()) {
    const auto [red, gat] = tp_bytes_(cfg, o, s);
    b += vidu_s3::TpLink::bytes_for(red, gat);
  }
  return b;
}

}  // namespace

std::uint64_t
MetalViduS3Backbone::run_bytes(const std::string& dir, const Config& cfg,
                               const Options& opt, const RunShape& s)
{
  auto o = MetalLlamaWeights::open_model(dir);
  if (!o) { return 0; }
  Options op = opt;
  if (op.sink < 0) { op.sink = cfg.avatar() ? 4 : 1; }
  if (op.cache < 0) { op.cache = cfg.avatar() ? 19 : 7; }
  if (op.chunk_frames < 0) { op.chunk_frames = cfg.avatar() ? 3 : 1; }
  vidu_s3::TpCut cut;
  if (!vidu_s3::cut_of(op.tp, cfg.heads, !cfg.mini(), &cut, nullptr)) {
    return 0;
  }
  return run_bytes_(cfg, op, run_dims_(*o, cfg, opt.layers, cut), s);
}

std::uint64_t
MetalViduS3Backbone::run_bytes(const RunShape& s) const
{
  return run_bytes_(_cfg, _opt, dims_(), s);
}

MetalViduS3Backbone::Dims
MetalViduS3Backbone::dims_() const
{
  Dims d;
  d.blocks = (int)_blocks.size();
  d.f1c = _cfg.mini() ? 0
          : _cut.active
              ? (std::uint64_t)_cfg.cond_ffn / 4 * (std::uint64_t)_cut.rel()
              : (std::uint64_t)_cfg.cond_ffn;
  // A W4A8 input's nseg x ks, a W8A8 one's k (and its groups); a bf16
  // projection quantizes nothing.
  auto cols = [](const Lin& p) -> std::uint64_t {
    if (p.q4.valid()) { return (std::uint64_t)p.q4.nseg * p.q4.ks; }
    return p.q8.valid() ? (std::uint64_t)p.q8.k : 0;
  };
  auto grp = [](const Lin& p) -> std::uint64_t {
    return p.q8.valid() ? (std::uint64_t)(p.q8.k / p.q8.g) : 0;
  };
  for (const auto& Bp : _blocks) {
    const Block& B = *Bp;
    d.kv = std::max({d.kv, cols(B.x_qkv), cols(B.x_proj), cols(B.x_fc1),
                     cols(B.x_fc2)});
    d.kc = std::max({d.kc, cols(B.c_qkv), cols(B.c_proj), cols(B.c_fc1),
                     cols(B.c_fc2)});
    d.ka = std::max({d.ka, cols(B.a_qkv), cols(B.a_proj), cols(B.a_fc1),
                     cols(B.a_fc2)});
    d.gv = std::max({d.gv, grp(B.x_qkv), grp(B.x_proj), grp(B.x_fc1),
                     grp(B.x_fc2)});
    d.gc = std::max({d.gc, grp(B.c_qkv), grp(B.c_proj), grp(B.c_fc1),
                     grp(B.c_fc2)});
    d.ga = std::max({d.ga, grp(B.a_qkv), grp(B.a_proj), grp(B.a_fc1),
                     grp(B.a_fc2)});
    if (B.x_fc1.valid()) {
      d.f1v = std::max(d.f1v, (std::uint64_t)B.x_fc1.n());
    }
    if (B.c_fc1.valid()) {
      d.f1c = std::max(d.f1c, (std::uint64_t)B.c_fc1.n());
    }
    if (B.a_fc1.valid()) {
      d.f1c = std::max(d.f1c, (std::uint64_t)B.a_fc1.n());
    }
    if (!B.moe()) { continue; }
    ++d.moe;
    if (d.xR == 0) {
      d.r_R = B.r_R;
      d.r_KR = B.r_KR;
      d.xR = B.ex.R;
      d.nr1 = B.ex.nr1;
      d.ks1 = B.ex.ks1;
      d.ks2 = B.ex.ks2;
      d.n2 = B.ex.n2;
    }
  }
  if (d.f1v == 0) { d.f1v = (std::uint64_t)_cfg.ffn; }
  return d;
}

std::uint64_t
MetalViduS3Backbone::run_held(const Run& run) const
{
  std::uint64_t b = 0;
  for (const auto& rb : run.blocks) {
    for (const SharedBuffer* s :
         {&rb.hk, &rb.hv, &rb.hak, &rb.hav, &rb.ck, &rb.cv, &rb.rk, &rb.rv,
          &rb.sk, &rb.sv}) {
      b += s->byte_size();
    }
  }
  for (const SharedBuffer& s : _p->scratch) { b += s.byte_size(); }
  if (_tp) { b += _tp->held(); }
  return b;
}

void
MetalViduS3Backbone::release_scratch()
{
  // Sol's windows hold what was lent (the q|k|v slot and its arena)
  // alive: take the loan back first.
  if (_sol) { _sol->set_arena(SharedBuffer(), SharedBuffer()); }
  for (SharedBuffer& s : _p->scratch) { s = SharedBuffer(); }
  _p->forced.clear();
  if (_tp) { _tp->release(); }
}

void
MetalViduS3Backbone::reserve_(const RunShape& s, int frames)
{
  Options o = _opt;
  o.chunk_frames = std::max(o.chunk_frames, frames);
  const std::vector<std::uint64_t> tab = slot_table_(_cfg, o, dims_(), s);
  // A slot Sol borrows that is about to be replaced: the loan back first,
  // or its windows keep the old one alive beside the new.
  if (_sol) {
    for (const int i : {(int)kQkv, (int)kSolA}) {
      const SharedBuffer& b = _p->scratch[(std::size_t)i];
      if (tab[(std::size_t)i] > 0 &&
          (b.empty() || b.byte_size() < tab[(std::size_t)i])) {
        _sol->set_arena(SharedBuffer(), SharedBuffer());
        break;
      }
    }
  }
  for (int i = 0; i < kSlots; ++i) {
    _p->reserve(i, (std::size_t)tab[(std::size_t)i]);
  }
  // SageAttention's operands at the run's widest call: the calls differ
  // in geometry, and one it was not built for would rebuild it inside the
  // command buffer (a build of the same geometry is a no-op).
  if (o.sage > 0) {
    const auto [qn, kn] = sage_extent_(_cfg, o, s);
    (void)_ops->reserve_cross_int8(share_heads_(_cfg, o), qn, kn, o.sage);
  }
  // A rank's partial, the others' sum and its gather at the run's widest.
  if (_tp) {
    const auto [red, gat] = tp_bytes_(_cfg, o, s);
    (void)_tp->reserve(red, gat);
  }
}

void
MetalViduS3Backbone::reserve_scratch(const RunShape& s)
{
  reserve_(s, 0);
}

int
MetalViduS3Backbone::scratch_regrowths() const noexcept
{
  return _p->regrown;
}

bool
MetalViduS3Backbone::begin_tp_generation(std::shared_ptr<TpChannel> ch,
                                         std::function<bool()> stop,
                                         std::uint64_t first_seq,
                                         std::string* err)
{
  if (!_tp) {
    if (err != nullptr) { *err = "vidu-s3: this backbone is not a rank"; }
    return false;
  }
  return _tp->begin(std::move(ch), std::move(stop), first_seq, err);
}

void
MetalViduS3Backbone::end_tp_generation()
{
  if (_tp) { _tp->end(); }
}

std::uint64_t
MetalViduS3Backbone::tp_seq() const noexcept
{
  return _tp ? _tp->seq() : 0;
}

long
MetalViduS3Backbone::tp_exchanges() const noexcept
{
  return _tp ? _tp->exchanges() : 0;
}

long
MetalViduS3Backbone::matrix_core_gemms() const noexcept
{
  return _p->nax_gemms;
}

long
MetalViduS3Backbone::int8_attentions(int mode) const noexcept
{
  return _ops->cross_int8_calls(mode);
}

int
MetalViduS3Backbone::moe_blocks(const std::string& dir)
{
  auto o = MetalLlamaWeights::open_model(dir);
  if (!o) { return 0; }
  Config cfg;
  std::string e;
  if (!vidu_s3::config_from_dir(dir, &cfg, &e)) { return 0; }
  return run_dims_(*o, cfg, {}).moe;
}

// ---- the forward ---------------------------------------------------------

namespace {

struct HeadOp {
  const SharedBuffer* src = nullptr;
  std::size_t src_off = 0;    // bytes
  long src_ld = 0;
  int src_hs = 128;
  int slot = 0;
  int rows = 0;
  const SharedBuffer* norm = nullptr;
  int naxes = 0;
  int aw[3] = {0, 0, 0};
  std::size_t tab_off = 0;    // floats
  int tab_ld = 0;
  const SharedBuffer* ident = nullptr;
  int ident_mode = 0;
  int ident_id = 0;
  const SharedBuffer* ids = nullptr;
  const SharedBuffer* dst = nullptr;
  std::size_t dst_off = 0;    // bytes
  long dst_ld = 0;
  int dst_hs = 0;             // a head's stride in dst, 0: 128
  int style = 0;              // 0 plain, 1 fused, 2 low
};

}  // namespace

bool
MetalViduS3Backbone::forward(Run& run, const Input& in,
                             std::vector<float>* velocity, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  Impl& P = *_p;
  relayvsr::Ops& ops = *_ops;
  const int sg = _opt.sage;   // the attention's int8 (0 none)
  const Config& cfg = _cfg;
  const int H = cfg.hidden, NH = cfg.heads, E2 = 2;   // bf16
  // A RANK (Options::tp): its NHl heads, HA wide -- every query, key,
  // value and attention output is; the residual streams stay H wide.
  const bool tp = _cut.active;
  const int NHl = tp ? _cut.heads() : NH;
  const int HA = tp ? NHl * 128 : H;
  // A run's caption / reference keys: a buffer kept while it is large
  // enough (a new caption mid-run writes over the old one's).
  auto keep_ = [this](SharedBuffer& b, std::size_t bytes) {
    if (!b.empty() && b.byte_size() >= bytes) { return; }
    b = SharedBuffer();
    b = _mc->make_shared_buffer(std::max<std::size_t>(bytes, 256));
  };
  const int T = in.grid.frames, gh = in.grid.h, gw = in.grid.w;
  const int hw = gh * gw, N = T * hw;
  if (in.video == nullptr || N <= 0) { return fail("vidu-s3: no video"); }
  if (in.step < 0 || in.step >= (int)_opt.times.size()) {
    return fail("vidu-s3: the step is not one of the schedule's");
  }
  if (run.blocks.size() != _blocks.size()) {
    return fail("vidu-s3: the run is another model's");
  }
  if (run.grid_h == 0) {
    run.grid_h = gh;
    run.grid_w = gw;
  } else if (run.grid_h != gh || run.grid_w != gw) {
    return fail("vidu-s3: a run keeps one latent grid");
  }
  const bool avatar = cfg.avatar();
  const int A = avatar ? in.audio_tokens : 0;
  if (avatar && (in.audio == nullptr || A <= 0)) {
    return fail("vidu-s3: an avatar forward takes its audio");
  }
  if (avatar && in.source != nullptr) {
    return fail("vidu-s3: an avatar forward takes no source");
  }
  const bool cap_new = run.caption_tokens == 0;
  if (cap_new && (in.caption == nullptr || in.caption_tokens <= 0)) {
    return fail("vidu-s3: the run's first forward takes the caption");
  }
  const int C = cap_new ? in.caption_tokens : run.caption_tokens;
  // Editing: the static conditions (caption, references) on the run's
  // first forward, a pass of their own; the chunk's source on its first
  // evaluation, its keys kept for the second.
  const bool prefill = !avatar && cap_new;
  if (!avatar && !cap_new && !run.refs_done && !in.refs.empty()) {
    return fail("vidu-s3: an editing run takes its references with its "
                "first forward");
  }
  const bool refs_new = avatar ? !run.refs_done && !in.refs.empty()
                               : prefill && !in.refs.empty();
  const bool src_new = !avatar && in.source != nullptr;
  const int Ns = avatar ? 0 : src_new ? N : run.source_rows;
  if (!avatar && run.source_rows > 0 && Ns != N) {
    return fail("vidu-s3: a source keeps the video's grid");
  }
  int R = run.ref_tokens;
  std::vector<int> rsizes;
  if (refs_new) {
    R = 0;
    for (const auto& r : in.refs) {
      if (r.lat == nullptr || r.grid.tokens() <= 0) {
        return fail("vidu-s3: an empty reference");
      }
      rsizes.push_back(r.grid.tokens());
      R += r.grid.tokens();
    }
  }
  const int Hv = run.hist_frames * hw, Ha = run.hist_audio;
  // The video's keys. Avatar: [refs | history | chunk | audio history |
  // audio | caption] (the audio's are the suffix from its history on).
  // Editing: [history: sink as kept, window re-rotated | chunk | source |
  // refs | caption].
  // UNDER SOL-ATTN the keys are HEAD-MAJOR ([heads, Lt, 128], as it reads
  // them; every reader takes them by stride) and avatar's references
  // follow the chunk -- [history | chunk | refs | audio history | audio |
  // caption] -- so that the conditioning is one run at the end, Sol's
  // exact sink (attention does not see the keys' order, only which value
  // goes with which key). Editing's already is.
  // MINI'S AVATAR keeps its audio history out of the video's keys (Pro's
  // video attends it): [refs | history | chunk | audio | caption | audio
  // history], the video attending all but the last run (Lv keys), the
  // audio the last three (from offK_a). Under Sol, likewise after the
  // chunk: [history | chunk | refs | audio | caption | audio history].
  const bool kvhm = _sol != nullptr;
  const bool mini = cfg.mini();
  const int La = Ha + A + C;
  const int Hs = avatar ? 0 : std::min(run.hist_frames, _opt.sink) * hw;
  int Lt = 0, offK_r = 0, offK_h = 0, offK_v = 0, offK_ha = 0, offK_a = 0;
  int offK_s = 0, offK_c = 0;
  if (avatar && kvhm) {
    Lt = Hv + N + R + Ha + A + C;
    offK_h = 0;
    offK_v = Hv;
    offK_r = Hv + N;
    offK_ha = offK_r + R;
    offK_a = offK_ha + Ha;
    offK_c = offK_a + A;
  } else if (avatar) {
    Lt = R + Hv + N + Ha + A + C;
    offK_h = R;
    offK_v = R + Hv;
    offK_ha = R + Hv + N;
    offK_a = offK_ha + Ha;
    offK_c = offK_a + A;
  } else {
    Lt = Hv + N + Ns + R + C;
    offK_v = Hv;
    offK_s = Hv + N;
    offK_r = offK_s + Ns;
    offK_c = offK_r + R;
  }
  if (avatar && mini) {
    offK_a = offK_ha;
    offK_c = offK_a + A;
    offK_ha = offK_c + C;
  }
  // The video's keys, from row 0; the audio's first key.
  const int Lv = avatar && mini ? Lt - Ha : Lt;
  const int offK_a0 = avatar && mini ? offK_a : offK_ha;
  const int Mmax = std::max({src_new ? 2 * N : N, A, C, R, 1});
  if (tp) {
    if (!_tp || !_tp->open()) {
      return fail("vidu-s3: a rank's forward needs its clip's channel "
                  "(begin_tp_generation)");
    }
    if (!_tp->agree(_cut, _ws->src(), err)) { return false; }
  }
  // Every scratch slot at its widest over a run of this shape, made
  // before anything is encoded (the previous forward has completed);
  // reserve_scratch() made them at the run's widest already.
  {
    RunShape rs;
    rs.grid_h = gh;
    rs.grid_w = gw;
    rs.caption_tokens = C;
    rs.ref_tokens = R;
    reserve_(rs, T);
  }

  // ---- host inputs ------------------------------------------------------
  auto to_bf = [](float v) { return relayvsr::to_bf16(v); };
  {
    auto* d = (std::uint16_t*)P.buf(kInV, (std::size_t)N * cfg.video_ch * 2)
                  .contents();
    for (int c = 0; c < cfg.video_ch; ++c) {
      for (int t = 0; t < N; ++t) {
        d[(std::size_t)t * cfg.video_ch + c] =
            to_bf(in.video[(std::size_t)c * N + t]);
      }
    }
  }
  const int AC = cfg.dac_ch + cfg.speech_ch;
  if (avatar) {
    auto* d = (std::uint16_t*)P.buf(kInA, (std::size_t)A * AC * 2).contents();
    for (int c = 0; c < AC; ++c) {
      for (int t = 0; t < A; ++t) {
        d[(std::size_t)t * AC + c] = to_bf(in.audio[(std::size_t)c * A + t]);
      }
    }
  }
  if (cap_new) {
    const std::size_t n = (std::size_t)C * cfg.text_dim;
    auto* d = (std::uint16_t*)P.buf(kInC, n * 2).contents();
    for (std::size_t i = 0; i < n; ++i) { d[i] = to_bf(in.caption[i]); }
  }
  if (src_new) {
    auto* d = (std::uint16_t*)P.buf(kInS, (std::size_t)N * cfg.video_ch * 2)
                  .contents();
    for (int c = 0; c < cfg.video_ch; ++c) {
      for (int t = 0; t < N; ++t) {
        d[(std::size_t)t * cfg.video_ch + c] =
            to_bf(in.source[(std::size_t)c * N + t]);
      }
    }
  }
  std::vector<int> rids;
  if (refs_new) {
    auto* d = (std::uint16_t*)P.buf(kInR, (std::size_t)R * cfg.video_ch * 2)
                  .contents();
    int o = 0;
    for (std::size_t i = 0; i < in.refs.size(); ++i) {
      const auto& r = in.refs[i];
      const int n = r.grid.tokens();
      for (int c = 0; c < cfg.video_ch; ++c) {
        for (int t = 0; t < n; ++t) {
          d[(std::size_t)(o + t) * cfg.video_ch + c] =
              to_bf(r.lat[(std::size_t)c * n + t]);
        }
      }
      for (int t = 0; t < n; ++t) { rids.push_back((int)i + 1); }
      o += n;
    }
    if (avatar && (int)in.refs.size() >= cfg.ref_embeddings) {
      return fail("vidu-s3: more references than identity rows");
    }
    std::memcpy(P.buf(kIds, (std::size_t)R * 4).contents(), rids.data(),
                (std::size_t)R * 4);
  }
  // The rotary tables: the chunk's video, the history's (avatar: frames
  // from 0; editing: the window past the sink, frames from the sink), the
  // references' (avatar: pinned at frame 0; editing: each from frame 0),
  // the audio's and its history's, and editing's two segment rotations
  // (one row each, 128 wide, stored bf16 as the release's are).
  std::size_t to_v = 0, to_hv = 0, to_r = 0, to_a = 0, to_ha = 0;
  std::size_t to_g1 = 0, to_g2 = 0;
  {
    const vidu_s3::RopeMode rm = !avatar ? vidu_s3::RopeMode::kPow
                                 : mini  ? vidu_s3::RopeMode::kExp2
                                         : vidu_s3::RopeMode::kExp;
    std::vector<float> cs, sn, c1, s1, pos;
    const std::vector<int> vw(kVideoWidths, kVideoWidths + 3);
    auto video_pos = [&](int frames, int h, int w, int t0, bool pinned) {
      for (int t = 0; t < frames; ++t) {
        for (int y = 0; y < h; ++y) {
          for (int x = 0; x < w; ++x) {
            pos.push_back(pinned ? 0.0f : (float)(t0 + t));
            pos.push_back((float)y);
            pos.push_back((float)x);
          }
        }
      }
    };
    auto add = [&](int axes, const std::vector<int>& widths) {
      const std::size_t at = cs.size();
      vidu_s3::rope_angles(pos, axes, widths, &c1, &s1, rm);
      cs.insert(cs.end(), c1.begin(), c1.end());
      sn.insert(sn.end(), s1.begin(), s1.end());
      pos.clear();
      return at;
    };
    video_pos(T, gh, gw, run.hist_frames, false);
    to_v = add(3, vw);
    if (avatar) {
      video_pos(run.hist_frames, gh, gw, 0, false);
    } else {
      video_pos(run.hist_frames - Hs / hw, gh, gw, _opt.sink, false);
    }
    to_hv = add(3, vw);
    if (refs_new) {
      for (const auto& r : in.refs) {
        // Mini pins editing's references at frame 0 too.
        video_pos(r.grid.frames, r.grid.h, r.grid.w, 0, avatar || mini);
      }
    }
    to_r = add(3, vw);
    if (!avatar) {
      auto segment = [&](float position) {
        pos.push_back(position);
        const std::size_t at = add(1, {cfg.head_dim});
        for (std::size_t i = at; i < cs.size(); ++i) {
          cs[i] = relayvsr::from_bf16(relayvsr::to_bf16(cs[i]));
          sn[i] = relayvsr::from_bf16(relayvsr::to_bf16(sn[i]));
        }
        return at;
      };
      to_g1 = segment(1.0f);
      to_g2 = segment(2.0f);
    }
    const float inv = (float)(1.0 / cfg.rope_interp);
    for (int i = 0; i < A; ++i) {
      pos.push_back((float)(run.hist_audio + i) * inv);
    }
    to_a = add(1, {kAudioWidth});
    for (int i = 0; i < Ha; ++i) { pos.push_back((float)i * inv); }
    to_ha = add(1, {kAudioWidth});
    const std::size_t n = std::max<std::size_t>(cs.size(), 1);
    std::memcpy(P.buf(kCos, n * 4).contents(), cs.data(), cs.size() * 4);
    std::memcpy(P.buf(kSin, n * 4).contents(), sn.data(), sn.size() * 4);
  }
  // History capacity for this forward's commit (the GPU writes the raw
  // keys past the rows the forward reads): made ONCE at the bound a run
  // reaches -- the cache (or the sink) plus a chunk -- so a run holds
  // what run_bytes() books, never a grown copy beside it.
  if (in.commit) {
    const int vcap = hist_rows_(_opt, hw);
    const int acap = avatar ? hist_audio_rows_(_opt) : 0;
    for (auto& rb : run.blocks) {
      auto grow = [&](SharedBuffer& b, int have, int need, int cap) {
        const std::size_t want = (std::size_t)need * HA * E2;
        if (!b.empty() && b.byte_size() >= want) { return; }
        SharedBuffer nb = _mc->make_shared_buffer(std::max<std::size_t>(
            (std::size_t)std::max(need, cap) * HA * E2, 256));
        if (!b.empty() && have > 0) {
          std::memcpy(nb.contents(), b.contents(),
                      (std::size_t)have * HA * E2);
        }
        b = std::move(nb);
      };
      grow(rb.hk, Hv, Hv + N, vcap);
      grow(rb.hv, Hv, Hv + N, vcap);
      if (avatar) {
        grow(rb.hak, Ha, Ha + A, acap);
        grow(rb.hav, Ha, Ha + A, acap);
      }
    }
  }
  // ---- scratch ----------------------------------------------------------
  const std::size_t row_b = (std::size_t)H * E2;
  const std::size_t ha_b = (std::size_t)HA * E2;   // a row of heads
  SharedBuffer& X = P.buf(kX, (std::size_t)N * row_b);
  SharedBuffer& Aud = P.buf(kA, (std::size_t)std::max(A, 1) * row_b);
  SharedBuffer& Cap = P.buf(kCap, (std::size_t)C * row_b);
  SharedBuffer& Rt = P.buf(kRt, (std::size_t)std::max(R, 1) * row_b);
  SharedBuffer& Tin = P.buf(kTin, (std::size_t)Mmax * row_b);
  SharedBuffer& Qkv = P.buf(kQkv, (std::size_t)Mmax * 3 * ha_b);
  SharedBuffer& Q = P.buf(kQ, (std::size_t)N * ha_b);
  SharedBuffer& AQ = P.buf(kAQ, (std::size_t)std::max(A, 1) * ha_b);
  SharedBuffer& CQ = P.buf(kCQ, (std::size_t)C * ha_b);
  SharedBuffer& RQ = P.buf(kRQ, (std::size_t)std::max(R, 1) * ha_b);
  SharedBuffer& Kb = P.buf(kK, (std::size_t)Lt * ha_b);
  SharedBuffer& Vb = P.buf(kV, (std::size_t)Lt * ha_b);
  SharedBuffer& Att = P.buf(kAtt, (std::size_t)Mmax * ha_b);
  SharedBuffer& Po = P.buf(kPo, (std::size_t)Mmax * row_b);
  SharedBuffer& Fo = P.buf(kFo, (std::size_t)Mmax * row_b);
  SharedBuffer& Out = P.buf(kOut, (std::size_t)N * cfg.video_ch * E2);
  SharedBuffer& Sx = P.buf(kS, (std::size_t)(src_new ? N : 1) * row_b);
  SharedBuffer& SQ = P.buf(kSQ, (std::size_t)(src_new ? N : 1) * ha_b);

  // ---- the streamed experts ---------------------------------------------
  // The (pass, block) pairs whose feed-forward runs a streamed block's
  // experts this forward, in order -- editing's prefill pass first, where
  // the references run the feed-forward of each block that projects the
  // caption -- read into the two slots: use q into slot q % 2, the first
  // two at once, each later one once the GPU is done with the use before
  // it in that slot, so that it runs under the GPU work in between; each
  // in place before its block is encoded (stream_at).
  std::vector<std::pair<int, int>> uses;
  for (std::size_t bi = 0; prefill && R > 0 && bi < _blocks.size(); ++bi) {
    const Block& B = *_blocks[bi];
    if (B.ex.streamed && B.has_cproj) { uses.push_back({0, (int)bi}); }
  }
  for (std::size_t bi = 0; bi < _blocks.size(); ++bi) {
    if (_blocks[bi]->ex.streamed) { uses.push_back({1, (int)bi}); }
  }
  std::future<bool> reads[2];
  auto issue = [&](std::size_t q) {
    if (q >= uses.size()) { return; }
    const Experts* x = &_blocks[(std::size_t)uses[q].second]->ex;
    SharedBuffer* dst = P.slot[q % 2];
    WeightSet* ws = _ws.get();
    reads[q % 2] = std::async(std::launch::async, [x, dst, ws]() {
      for (int j = 0; j < Experts::kParts; ++j) {
        if (!read_expert_part(*ws, *x, j, dst[j].contents())) {
          return false;
        }
      }
      return true;
    });
  };
  auto join = [&]() {
    bool ok = true;
    for (auto& r : reads) {
      if (r.valid() && !r.get()) { ok = false; }
    }
    return ok;
  };
  issue(0);
  issue(1);
  std::size_t use_next = 0;
  std::string stream_err;

  P.forced.clear();
  _flops.begin();
  if (_sol) {
    _sol->reset_counts();
    _sol_flops.begin();
  }
  ComputeEncoder enc = P.stream.begin_compute();
  const SharedBuffer& D = P.dummy;
  // VPIPE_VIDU_PROFILE (vidu-s3-profile.h): a commit and wait a section.
  enum { kSEmbed, kSNorm, kSKeys, kSQuant, kSQkv, kSProj, kSMlp, kSAttn,
         kSRGemm, kSRoute, kSSort, kSXQuant, kSX1, kSX2, kSComb, kSN };
  static const char* const kSName[kSN] = {
      "embed+head", "norms", "keys", "quant", "gemm-qkv", "gemm-proj",
      "gemm-mlp", "attention", "router-gemm", "router-topk", "moe-sort",
      "moe-quant", "moe-fc1", "moe-fc2", "moe-combine"};
  vidu_s3::SectionProfile prof(kSName, kSN);
  prof.start(_flops);
  auto mark = [&](int b) { prof.mark(b, enc, P.stream, _flops); };

  auto rms_scale = [&](const SharedBuffer& x, std::size_t x_off,
                       const SharedBuffer& s, std::size_t s_off, int rows,
                       const SharedBuffer& y, std::size_t y_off = 0) {
    if (rows <= 0) { return; }
    const RowP rp{rows, H, H, H};
    enc.set_function(P.rms_scale);
    enc.set_buffer(0, x, x_off);
    enc.set_buffer(1, s, s_off);
    enc.set_buffer(2, y, y_off);
    enc.set_constant(3, rp);
    enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
    mark(kSNorm);
  };
  auto gate_res = [&](const SharedBuffer& x, const SharedBuffer& v,
                      const SharedBuffer& g, std::size_t g_off, int rows,
                      std::size_t v_off = 0) {
    if (rows <= 0) { return; }
    const RowP rp{rows, H, H, H};
    enc.set_function(P.gate_res);
    enc.set_buffer(0, x);
    enc.set_buffer(1, v, v_off);
    enc.set_buffer(2, g, g_off);
    enc.set_constant(3, rp);
    enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
    mark(kSNorm);
  };
  auto head = [&](const HeadOp& o) {
    if (o.rows <= 0) { return; }
    HeadP hp{};
    hp.rows = o.rows;
    hp.heads = NHl;
    hp.src_ld = o.src_ld;
    hp.src_hs = o.src_hs;
    hp.src_off = o.slot;
    hp.dst_ld = o.dst_ld;
    hp.norm = o.norm != nullptr ? 1 : 0;
    hp.naxes = o.naxes;
    for (int i = 0; i < 3; ++i) { hp.aw[i] = o.aw[i]; }
    hp.tab_ld = o.tab_ld;
    hp.ident = o.ident != nullptr ? o.ident_mode : 0;
    hp.ident_id = o.ident_id;
    hp.style = o.style;
    hp.dst_hs = o.dst_hs;
    enc.set_function(P.head_prep);
    enc.set_buffer(0, *o.src, o.src_off);
    enc.set_buffer(1, o.norm != nullptr ? *o.norm : D);
    enc.set_buffer(2, P.scratch[kCos], o.tab_off * 4);
    enc.set_buffer(3, P.scratch[kSin], o.tab_off * 4);
    enc.set_buffer(4, o.ident != nullptr ? *o.ident : D);
    enc.set_buffer(5, o.ids != nullptr ? *o.ids : D);
    enc.set_buffer(6, *o.dst, o.dst_off);
    enc.set_constant(7, hp);
    enc.dispatch({32u * (unsigned)NHl, (unsigned)o.rows, 1}, {128, 1, 1});
    mark(kSKeys);
  };
  // A head copy: src's slot (q 0, k 128, v 256 of a fused qkv row) to a
  // [rows, HA] destination.
  auto copy_heads = [&](const SharedBuffer& src, std::size_t src_off,
                        long src_ld, int src_hs, int slot, int rows,
                        const SharedBuffer& dst, std::size_t dst_off) {
    HeadOp o;
    o.src = &src; o.src_off = src_off; o.src_ld = src_ld;
    o.src_hs = src_hs; o.slot = slot; o.rows = rows;
    o.dst = &dst; o.dst_off = dst_off; o.dst_ld = HA;
    head(o);
  };
  // The video's keys and values (Kb, Vb): a destination `row` rows in,
  // token-major or (Sol) head-major.
  auto to_kv = [&](HeadOp& o, const SharedBuffer& dst, int row) {
    o.dst = &dst;
    o.dst_off = (std::size_t)row * (kvhm ? (std::size_t)128 * E2 : ha_b);
    o.dst_ld = kvhm ? 128 : HA;
    o.dst_hs = kvhm ? Lt * 128 : 0;
  };
  auto copy_kv = [&](const SharedBuffer& src, std::size_t src_off,
                     long src_ld, int src_hs, int slot, int rows,
                     const SharedBuffer& dst, int row) {
    HeadOp o;
    o.src = &src; o.src_off = src_off; o.src_ld = src_ld;
    o.src_hs = src_hs; o.slot = slot; o.rows = rows;
    to_kv(o, dst, row);
    head(o);
  };
  // ---- Sol-Attn ----------------------------------------------------------
  // The dense calls over the head-major keys: the queries head-major too
  // (the video's), the output token-major for the projection.
  const relayvsr::Ops::CrossLayout kv_lay{N, Lt, 0};
  const relayvsr::Ops::CrossLayout ka_lay{0, Lt, 0};
  // Sol takes a block from `dense_layers` on (the model's own layer
  // numbers), where its keys make 16 routing blocks (fewer and there is
  // nothing to route among).
  const int sol_kb = _sol ? sol_key_block_(_opt.sol) : sol::kBlock;
  // The step's place in the chunk's denoising (the driver counts
  // Input::step down; a clean forward, step 0, comes last).
  const int sol_ord =
      std::max((int)_opt.times.size() - 1 - in.step, 0);
  const bool sol_step = kvhm && sol_ord >= _opt.sol_dense_steps &&
                        (!in.commit || _opt.sol_route_commits);
  auto sol_takes = [&](const Block& B) {
    return sol_step && B.layer >= _opt.sol.dense_layers &&
           (Lv + sol_kb - 1) / sol_kb >= 16;
  };
  std::string sol_err;
  // The chunk's queries over every key: the history and the chunk routed
  // (the chunk's own blocks exact by the local band, the query's position
  // being the chunk's, Hv), the conditioning [Hv + N, Lt) the exact sink.
  // Sage's int8 on the exact half where the dense call would take it, its
  // prologue at Sol's tiles and with no smoothing (compose()). The output
  // into the projection's slot head-major, then turned into Att.
  SharedBuffer& Po_ = P.scratch[kPo];
  if (kvhm) {
    _sol->set_arena(Qkv, P.buf(kSolA, (std::size_t)sol_arena_bytes_(
                                          NHl, (std::uint64_t)N,
                                          (std::uint64_t)Lt, sol_kb,
                                          Qkv.byte_size())));
  }
  auto sol_attention = [&]() -> bool {
    sol::Config sc = _opt.sol;
    sc.tau = sol::tau_at(sc.tau, _opt.sol_tau_steps, sol_ord);
    sc.sink_start = Hv + N;
    sc.sink_tokens = Lv - (Hv + N);
    MetalSageAttention* s8 =
        sg > 0 && N >= relayvsr::Ops::sage_min_rows() ? ops.cross_sage()
                                                       : nullptr;
    bool sage_ok = false;
    if (s8 != nullptr && _sol->uses_matrix_cores()) {
      sage::Config c;
      c.enabled = true;
      c.pv8 = sg >= 2 && s8->pv8_available();
      c = MetalSolAttention::compose(c);
      const MetalSageAttention::Operand qo{&Q, 0, 128, N * 128};
      const MetalSageAttention::Operand ko{&Kb, 0, 128, Lt * 128};
      const MetalSageAttention::Operand vo{&Vb, 0, 128, Lt * 128};
      std::string serr;
      sage_ok = s8->prepare(enc, qo, ko, NHl, NHl, N, Lv, 128,
                            _sol->query_block(), _sol->key_block_unit(), c,
                            &serr, c.pv8 ? &vo : nullptr) &&
                s8->pv8_for(c) == s8->pv8_ready();
    }
    _sol->set_sage(sage_ok ? s8 : nullptr);
    const MetalSolAttention::Band band{N, Lv, N, Lt, Hv, 0};
    if (!_sol->encode(enc, Q, Kb, Vb, Po_, NHl, NHl, band, 128,
                      1.0f / std::sqrt(128.0f), sc, &sol_err)) {
      return false;
    }
    _flops.add(_sol_flops.routed(
        attention_flops(NHl, (long long)N * Lv, 128),
        _sol->total_blocks()));
    ++_sol_stats.calls;
    if (_sol->sage_engaged()) { ++_sol_stats.sage; }
    _sol_stats.total += _sol->total_blocks();
    {
      const long long bq = _sol->query_block(), bk = _sol->key_block_unit();
      const long long first = (long long)(Hv + N) / bk;
      const long long last = ((long long)Lv + bk - 1) / bk;
      _sol_stats.sink += (long long)NHl * (((long long)N + bq - 1) / bq) *
                         (last - first);
    }
    enc.set_function(P.transpose);
    enc.set_buffer(0, Po_);
    enc.set_buffer(1, Att);
    enc.set_constant(2, NHl);
    enc.set_constant(3, N);
    enc.set_constant(4, 128);
    enc.dispatch({128u, (unsigned)N, (unsigned)NHl}, {128, 1, 1});
    return true;
  };
  // The video axes' rotation (editing's, the fused one).
  auto video_rope = [&](HeadOp& o, std::size_t tab) {
    o.naxes = 3;
    for (int i = 0; i < 3; ++i) { o.aw[i] = kVideoWidths[i]; }
    o.tab_off = tab;
    o.tab_ld = kVideoCols;
    o.style = avatar || mini ? 0 : 1;   // Mini's rotations are plain
  };
  // Editing's segment rotation of a [rows, H] buffer's heads, in place:
  // the whole head turned by one broadcast table row, low precision.
  auto segment_rotate = [&](const SharedBuffer& b, int rows,
                            std::size_t tab) {
    HeadOp o;
    o.src = &b; o.src_ld = HA; o.src_hs = cfg.head_dim; o.rows = rows;
    o.naxes = 1;
    o.aw[0] = cfg.head_dim;
    o.tab_off = tab;
    o.tab_ld = 0;
    o.style = 2;
    o.dst = &b; o.dst_ld = HA;
    head(o);
  };
  auto audio_rope = [&](HeadOp& o, std::size_t tab) {
    o.naxes = 1;
    o.aw[0] = kAudioWidth;
    o.tab_off = tab;
    o.tab_ld = kAudioCols;
  };
  // Mini's W8A8 (the refiner's kernels): the input quantized per (row,
  // group) into the codes / scales slots -- group-major scales for the
  // matrix-core GEMM; `swiglu` reads [gate | up] rows of `f` each -- then
  // the GEMM into y [M, ldy].
  auto i8_quant = [&](const SharedBuffer& x, std::size_t x_off, int M,
                      int k, int g, long ldx, int swiglu, int f) {
    const I8QuantP qp{M, k, g, ldx, swiglu, f};
    SharedBuffer& q8 = P.buf(kQ8, (std::size_t)M * k);
    SharedBuffer& rs = P.buf(kRs, (std::size_t)M * (k / g) * 4);
    enc.set_function(P.i8nax ? P.i8qgm : P.i8q);
    enc.set_buffer(0, x, x_off);
    enc.set_buffer(1, q8);
    enc.set_buffer(2, rs);
    enc.set_constant(3, qp);
    const int ng = k / g;
    enc.dispatch({(unsigned)((ng + 7) / 8) * 256u, (unsigned)M, 1},
                 {256, 1, 1});
    mark(kSQuant);
  };
  auto i8_gemm = [&](const vidu_s3::Int8Linear& p, int M,
                     const SharedBuffer& y, std::size_t y_off, long ldy) {
    const I8GemmP gp{M, p.n, p.k, p.g, ldy};
    _flops.gemm(M, p.n, p.k);
    unsigned gx = (unsigned)((p.n + 63) / 64) * 128u, gy;
    if (P.i8nax) {
      ++P.nax_gemms;
      enc.set_function(P.i8n);
      gy = (unsigned)((M + 63) / 64);
    } else {
      const int bm = M >= 128 ? 64 : 32;
      enc.set_function(bm == 64 ? P.i8g64 : P.i8g32);
      gy = (unsigned)((M + bm - 1) / bm);
    }
    enc.set_buffer(0, P.scratch[kQ8]);
    enc.set_buffer(1, P.scratch[kRs]);
    enc.set_buffer(2, p.w);
    enc.set_buffer(3, p.ws);
    enc.set_buffer(4, y, y_off);
    enc.set_constant(5, gp);
    enc.dispatch({gx, gy, 1}, {128, 1, 1});
    mark(p.n == 3 * HA ? kSQkv : p.n == H && p.k == HA ? kSProj : kSMlp);
  };
  std::string proj_err;
  // A projection: x [M, ldx] (from x_off bytes) -> y [M, ldy]. W4A8 (its
  // `epi` 1 the GELU), Mini's W8A8, or Mini's bf16 (no bias; rows packed).
  auto proj = [&](const Lin& L, const SharedBuffer& x, std::size_t x_off,
                  long ldx, int M, const SharedBuffer& y, std::size_t y_off,
                  long ldy, int epi) {
    if (M <= 0) { return; }
    if (L.q8.valid()) {
      i8_quant(x, x_off, M, L.q8.k, L.q8.g, ldx, 0, 0);
      i8_gemm(L.q8, M, y, y_off, ldy);
      return;
    }
    if (L.bn > 0) {
      if (ldx != L.bk || ldy != L.bn) {
        proj_err = "vidu-s3: a bf16 projection takes packed rows";
        return;
      }
      ops.gemm(enc, x, x_off, L.bf, nullptr, y, y_off, M, L.bn, L.bk);
      mark(L.bn == 3 * HA ? kSQkv : kSProj);
      return;
    }
    const W4A8& p = L.q4;
    const bool row = p.kind == W4A8::Kind::kRow;
    const QuantP qp{M, p.k, p.ks, p.nseg, ldx, p.k, 0, 0, 1, 0,
                    row ? (long)p.ks : 0L};
    SharedBuffer& q8 = P.buf(kQ8, (std::size_t)M * p.nseg * p.ks);
    SharedBuffer& rs = P.buf(kRs, (std::size_t)M * p.nseg * 4);
    enc.set_function(P.quant);
    enc.set_buffer(0, x, x_off);
    enc.set_buffer(1, p.inv);
    enc.set_buffer(2, q8);
    enc.set_buffer(3, rs);
    enc.set_buffer(4, D);
    enc.set_buffer(5, D);
    enc.set_constant(6, qp);
    enc.dispatch({(unsigned)M * 256u, (unsigned)p.nseg, 1}, {256, 1, 1});
    mark(kSQuant);
    // A row split's segments are its depth between them.
    _flops.gemm(M, p.n, row ? (long long)p.nseg * p.k : (long long)p.k);
    GemmP gp{};
    gp.m = M; gp.n = p.n; gp.ks = p.ks; gp.nseg = p.nseg; gp.nr = p.nr;
    gp.ldy = ldy;
    if (p.kind == W4A8::Kind::kColumn) {
      gp.w_r = (long)p.nr * p.ks / 2;
      gp.g_r = (long)p.nr * p.ks / 16;
      gp.c_r = p.nr;
    } else if (row) {
      gp.w_s = (long)p.n * p.ks / 2;
      gp.g_s = (long)p.n * p.ks / 16;
      gp.c_s = p.n;
    }
    gp.grouped = 0;
    gp.epi = epi;
    const Impl::Go go = P.w4a8_go(p.n, M, 0, 0, p.nr, p.ks);
    enc.set_function(*go.fn);
    enc.set_buffer(0, q8);
    enc.set_buffer(1, rs);
    enc.set_buffer(2, p.w);
    enc.set_buffer(3, p.gs);
    enc.set_buffer(4, p.cs);
    enc.set_buffer(5, y, y_off);
    enc.set_buffer(6, D);
    enc.set_constant(7, gp);
    enc.dispatch({go.gx, go.gy, 1}, {go.tg, 1, 1});
    mark(p.n == 3 * HA ? kSQkv
         : p.n == H && (long)p.nseg * p.k == HA ? kSProj
                                                 : kSMlp);
  };
  // A feed-forward: Pro's W4A8 fc1 with the GELU fused, fc2; Mini's
  // SwiGLU -- fc1 [gate | up], silu(gate) * up quantized at fc2's group,
  // fc2.
  auto mlp = [&](const Lin& f1, const Lin& f2, const SharedBuffer& x,
                 int M, const SharedBuffer& y) {
    if (M <= 0) { return; }
    const int n1 = f1.n();
    SharedBuffer& hid = P.buf(kHid, (std::size_t)M * n1 * E2);
    if (f1.q8.valid()) {
      const int F = f2.k();
      proj(f1, x, 0, H, M, hid, 0, n1, 0);
      i8_quant(hid, 0, M, F, f2.q8.g, (long)n1, 1, F);
      i8_gemm(f2.q8, M, y, 0, H);
      return;
    }
    proj(f1, x, 0, H, M, hid, 0, n1, 1);
    proj(f2, hid, 0, n1, M, y, 0, H, 0);
  };
  bool route_err = false;
  // The slot the current streamed block's experts are in (stream_at).
  int cur_slot = -1;
  auto moe = [&](const Block& B, const SharedBuffer& x, int M,
                 const SharedBuffer& y) {
    const Experts& ex = B.ex;
    if (ex.streamed && cur_slot < 0) {
      if (stream_err.empty()) {
        stream_err = "vidu-s3: a streamed block ran with no slot bound";
      }
      return;
    }
    // A streamed block's parts are its slot's.
    auto xpart = [&](int j) -> const SharedBuffer& {
      return ex.streamed ? P.slot[cur_slot][j] : *ex.part(j);
    };
    const SharedBuffer& xw1 = xpart(0);
    const SharedBuffer& xg1 = xpart(1);
    const SharedBuffer& xc1 = xpart(2);
    const SharedBuffer& xi1 = xpart(3);
    const SharedBuffer& xw2 = xpart(4);
    const SharedBuffer& xg2 = xpart(5);
    const SharedBuffer& xc2 = xpart(6);
    const SharedBuffer& xi2 = xpart(7);
    const int E = ex.E, K = cfg.top_k, np = M * K;
    // The sort's tile: 32 rows on the matrix cores (their 32 x 128 tile
    // is the fastest, and the padding half), else 64 past 8192 pairs.
    const int bm = !P.nax && np >= 8192 ? 64 : 32;
    const int maxtiles = (np + bm - 1) / bm + std::min(E, np);
    const int npad = maxtiles * bm;
    SharedBuffer& feat = P.buf(kFeat, (std::size_t)M * B.r_R * B.r_KR * E2);
    SharedBuffer& eid = P.buf(kEid, (std::size_t)np * 4);
    SharedBuffer& prob = P.buf(kProb, (std::size_t)np * 4);
    SharedBuffer& hist = P.buf(kHist, (std::size_t)E * 4);
    SharedBuffer& boff = P.buf(kBoff, (std::size_t)E * 4);
    SharedBuffer& t2e = P.buf(kT2e, (std::size_t)maxtiles * 4);
    SharedBuffer& cur = P.buf(kCur, (std::size_t)E * 4);
    SharedBuffer& nt = P.buf(kNt, 4);
    SharedBuffer& srow = P.buf(kSrow, (std::size_t)npad * 4);
    SharedBuffer& sdst = P.buf(kSdst, (std::size_t)npad * 4);
    SharedBuffer& pos = P.buf(kPos, (std::size_t)np * 4);
    SharedBuffer& h1 = P.buf(kH1, (std::size_t)npad * ex.R * ex.nr1 * E2);
    SharedBuffer& yy = P.buf(kY, (std::size_t)npad * ex.n2 * E2);
    // The router.
    ops.gemm(enc, x, 0, B.r_proj, nullptr, feat, 0, M, B.r_R * B.r_KR, H);
    mark(kSRGemm);
    int forced = 0;
    if (!_forced.empty()) {
      if (_forced_next >= _forced.size() ||
          _forced[_forced_next].size() != (std::size_t)np) {
        route_err = true;
        return;
      }
      // A buffer of its own a call: the host writes it at ENCODE time,
      // and every call of the forward runs after the last write.
      P.forced.push_back(_mc->make_shared_buffer((std::size_t)np * 4));
      std::memcpy(P.forced.back().contents(), _forced[_forced_next].data(),
                  (std::size_t)np * 4);
      ++_forced_next;
      forced = 1;
    }
    const RouterP rp{M, E, B.r_R, B.r_KR, K, forced};
    const int F = B.r_R * B.r_KR;
    _flops.gemm(M, E, F);
    if (P.router_mma && B.r_KR == 1024 && E <= 256 &&
        yy.byte_size() >= (std::size_t)M * F * E2 * 2 +
                              (std::size_t)B.r_R * M * E * 4) {
      // On the matrix cores: the features GELU'd and split hi + mid + lo
      // (hi in place, mid | lo at the head of yy -- yy is written only
      // after the sort), each rank's f32 logits a plane after them, then
      // the top-k summing them in rank order. The one-kernel router below
      // is a GEMV a row.
      const int nf = M * F;
      const std::size_t lg_off = (std::size_t)nf * E2 * 2;
      enc.set_function(P.gelu);
      enc.set_buffer(0, feat);
      enc.set_buffer(1, yy);
      enc.set_constant(2, nf);
      enc.dispatch({(unsigned)nf, 1, 1}, {256, 1, 1});
      enc.set_function(P.router_lg);
      enc.set_buffer(0, feat);
      enc.set_buffer(1, B.r_gate);
      enc.set_buffer(2, yy, lg_off);
      enc.set_constant(3, F);
      enc.set_constant(4, E);
      enc.set_constant(5, M);
      enc.set_buffer(6, yy);
      enc.dispatch({(unsigned)((E + 63) / 64) * 128u,
                    (unsigned)((M + 63) / 64), (unsigned)B.r_R},
                   {128, 1, 1});
      mark(kSRGemm);
      enc.set_function(P.router_topk);
      enc.set_buffer(0, yy, lg_off);
    } else {
      enc.set_function(P.router);
      enc.set_buffer(0, feat);
      enc.set_buffer(1, B.r_gate);
    }
    enc.set_buffer(2, B.r_bias);
    enc.set_buffer(3, eid);
    enc.set_buffer(4, prob);
    enc.set_buffer(5, forced ? P.forced.back() : D);
    enc.set_constant(6, rp);
    enc.dispatch({(unsigned)M * 256u, 1, 1}, {256, 1, 1});
    mark(kSRoute);
    // The pairs sorted by expert into bm-row tiles.
    auto fill = [&](const SharedBuffer& b, int v, int cnt) {
      enc.set_function(P.ifill);
      enc.set_buffer(0, b);
      enc.set_constant(1, v);
      enc.set_constant(2, cnt);
      enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
    };
    fill(hist, 0, E);
    fill(t2e, -1, maxtiles);
    fill(srow, -1, npad);
    fill(sdst, -1, npad);
    enc.set_function(P.hist);
    enc.set_buffer(0, eid);
    enc.set_buffer(1, hist);
    enc.set_constant(2, np);
    enc.dispatch({(unsigned)np, 1, 1}, {256, 1, 1});
    enc.set_function(P.sort_setup);
    enc.set_buffer(0, hist);
    enc.set_buffer(1, boff);
    enc.set_buffer(2, t2e);
    enc.set_buffer(3, cur);
    enc.set_buffer(4, nt);
    enc.set_constant(5, E);
    enc.set_constant(6, bm);
    enc.set_constant(7, maxtiles);
    enc.dispatch({1, 1, 1}, {1, 1, 1});
    enc.set_function(P.scatter);
    enc.set_buffer(0, eid);
    enc.set_buffer(1, boff);
    enc.set_buffer(2, cur);
    enc.set_buffer(3, srow);
    enc.set_buffer(4, sdst);
    enc.set_constant(5, np);
    enc.set_constant(6, K);
    enc.dispatch({(unsigned)np, 1, 1}, {256, 1, 1});
    mark(kSSort);
    // fc1: one quantization of the gathered row with its expert's
    // smoothing, the ranks' rows side by side, the GELU fused.
    const int n1 = ex.R * ex.nr1;
    // Counted at the routed pairs (the sort's padding rows are not work).
    {
      const QuantP qp{npad, ex.ks1, ex.ks1, 1, H, ex.ks1, 1, 1, bm,
                      ex.ks1, 0};
      SharedBuffer& q8 = P.buf(kQ8, (std::size_t)npad * ex.ks1);
      SharedBuffer& rs = P.buf(kRs, (std::size_t)npad * ex.R * 4);
      enc.set_function(P.quant);
      enc.set_buffer(0, x);
      enc.set_buffer(1, xi1);
      enc.set_buffer(2, q8);
      enc.set_buffer(3, rs);
      enc.set_buffer(4, srow);
      enc.set_buffer(5, t2e);
      enc.set_constant(6, qp);
      enc.dispatch({(unsigned)npad * 256u, 1, 1}, {256, 1, 1});
      mark(kSXQuant);
      _flops.gemm(np, n1, ex.ks1);
      GemmP gp{};
      gp.m = npad; gp.n = n1; gp.ks = ex.ks1; gp.nseg = 1; gp.nr = ex.nr1;
      gp.ldy = n1;
      gp.w_r = (long)E * ex.nr1 * ex.ks1 / 2;
      gp.w_e = (long)ex.nr1 * ex.ks1 / 2;
      gp.g_r = (long)E * ex.nr1 * ex.ks1 / 16;
      gp.g_e = (long)ex.nr1 * ex.ks1 / 16;
      gp.c_r = (long)E * ex.nr1;
      gp.c_e = ex.nr1;
      gp.grouped = 1;
      gp.epi = 1;
      const Impl::Go go = P.w4a8_go(n1, npad, maxtiles, bm, ex.nr1,
                                         ex.ks1);
      enc.set_function(*go.fn);
      enc.set_buffer(0, q8);
      enc.set_buffer(1, rs);
      enc.set_buffer(2, xw1);
      enc.set_buffer(3, xg1);
      enc.set_buffer(4, xc1);
      enc.set_buffer(5, h1);
      enc.set_buffer(6, t2e);
      enc.set_constant(7, gp);
      enc.dispatch({go.gx, go.gy, 1}, {go.tg, 1, 1});
      mark(kSX1);
    }
    // fc2: each rank's slice of the hidden quantized with its own
    // smoothing, the four partials summed in f32 before the rounding.
    {
      const QuantP qp{npad, ex.ks2, ex.ks2, ex.R, n1, ex.ks2, 0, 1, bm,
                      ex.ks2, (long)E * ex.ks2};
      SharedBuffer& q8 = P.buf(kQ8, (std::size_t)npad * ex.R * ex.ks2);
      SharedBuffer& rs = P.buf(kRs, (std::size_t)npad * ex.R * 4);
      enc.set_function(P.quant);
      enc.set_buffer(0, h1);
      enc.set_buffer(1, xi2);
      enc.set_buffer(2, q8);
      enc.set_buffer(3, rs);
      enc.set_buffer(4, srow);
      enc.set_buffer(5, t2e);
      enc.set_constant(6, qp);
      enc.dispatch({(unsigned)npad * 256u, (unsigned)ex.R, 1}, {256, 1, 1});
      mark(kSXQuant);
      _flops.gemm(np, ex.n2, (long long)ex.R * ex.ks2);
      GemmP gp{};
      gp.m = npad; gp.n = ex.n2; gp.ks = ex.ks2; gp.nseg = ex.R;
      gp.nr = ex.n2; gp.ldy = ex.n2;
      gp.w_s = (long)E * ex.n2 * ex.ks2 / 2;
      gp.w_e = (long)ex.n2 * ex.ks2 / 2;
      gp.g_s = (long)E * ex.n2 * ex.ks2 / 16;
      gp.g_e = (long)ex.n2 * ex.ks2 / 16;
      gp.c_s = (long)E * ex.n2;
      gp.c_e = ex.n2;
      gp.grouped = 1;
      gp.epi = 0;
      const Impl::Go go = P.w4a8_go(ex.n2, npad, maxtiles, bm, ex.n2,
                                         ex.ks2);
      enc.set_function(*go.fn);
      enc.set_buffer(0, q8);
      enc.set_buffer(1, rs);
      enc.set_buffer(2, xw2);
      enc.set_buffer(3, xg2);
      enc.set_buffer(4, xc2);
      enc.set_buffer(5, yy);
      enc.set_buffer(6, t2e);
      enc.set_constant(7, gp);
      enc.dispatch({go.gx, go.gy, 1}, {go.tg, 1, 1});
      mark(kSX2);
    }
    // The combine: each row's picks in pick order, an f32 fma each.
    enc.set_function(P.invert);
    enc.set_buffer(0, sdst);
    enc.set_buffer(1, pos);
    enc.set_constant(2, npad);
    enc.dispatch({(unsigned)npad, 1, 1}, {256, 1, 1});
    const CombineP cp{M, ex.n2, K, ex.n2};
    enc.set_function(P.combine);
    enc.set_buffer(0, yy);
    enc.set_buffer(1, pos);
    enc.set_buffer(2, prob);
    enc.set_buffer(3, y);
    enc.set_constant(4, cp);
    enc.dispatch({(unsigned)ex.n2 / 4u, (unsigned)M, 1}, {256, 1, 1});
    mark(kSComb);
  };
  auto ffn = [&](const Block& B, const SharedBuffer& x, int M,
                 const SharedBuffer& y) {
    if (B.moe()) {
      moe(B, x, M, y);
    } else {
      mlp(B.x_fc1, B.x_fc2, x, M, y);
    }
  };
  auto mod = [&](int t, int j) {
    return (std::size_t)((t * 4 + j) * H) * 4;
  };
  // ---- a rank's sums ----------------------------------------------------
  // An output projection's or feed-forward's output where it is a
  // partial (a rank): written into the exchange's buffer, then summed
  // with the others' into y.
  std::string tp_err;
  auto summed = [&](int rows, const SharedBuffer& y,
                    const std::function<void(const SharedBuffer&)>& run) {
    if (rows <= 0) { return true; }
    if (!tp) {
      run(y);
      return true;
    }
    const SharedBuffer* part = _tp->partial((std::size_t)rows * row_b);
    if (part == nullptr) {
      tp_err = "vidu-s3: no room for a rank's partial";
      return false;
    }
    run(*part);
    return _tp->reduce(enc, P.stream, _flops, y, 0,
                       (std::size_t)rows * H, &tp_err);
  };
  // Whether a rank holds a share of a projection: every one but Pro's
  // dense W4A8 (x_proj, editing's c_proj, editing's first feed-forward),
  // which it holds whole.
  auto share_of = [&](const Lin& L) {
    return tp && !(L.q4.valid() && L.q4.kind == W4A8::Kind::kDense);
  };
  // The attention's output projection, Att [M, HA] -> Po [M, H]: a
  // share's partial summed, or every rank's heads gathered into Tin (free
  // there) and the whole projection run on each rank.
  auto out_proj = [&](const Lin& L, int M) {
    if (M <= 0) { return true; }
    if (tp && !share_of(L)) {
      if (!_tp->gather(enc, P.stream, _flops, Att, 0, HA, M, HA,
                       _cut.h0 * cfg.head_dim, H, Tin, 0, &tp_err)) {
        return false;
      }
      proj(L, Tin, 0, H, M, Po, 0, H, 0);
      return true;
    }
    return summed(M, Po, [&](const SharedBuffer& y) {
      proj(L, Att, 0, HA, M, y, 0, H, 0);
    });
  };
  // The video's feed-forward over Tin into Fo, and a stream's.
  auto ffn_sum = [&](const Block& B, int M) {
    if (tp && !B.moe() && !share_of(B.x_fc2)) {
      ffn(B, Tin, M, Fo);
      return true;
    }
    return summed(M, Fo, [&](const SharedBuffer& y) { ffn(B, Tin, M, y); });
  };
  auto mlp_sum = [&](const Lin& f1, const Lin& f2, int M) {
    if (tp && !share_of(f2)) {
      mlp(f1, f2, Tin, M, Fo);
      return true;
    }
    return summed(M, Fo,
                  [&](const SharedBuffer& y) { mlp(f1, f2, Tin, M, y); });
  };
  // A failed exchange: what is encoded drained, the error said.
  auto tp_fail = [&]() {
    enc.end();
    (void)join();
    (void)P.stream.commit().wait_ok(nullptr);
    return fail(tp_err);
  };
  // At the start of block `bi` in a pass, if it is the next use of a
  // slot: the work so far is committed, and this use's read waited for
  // under it -- before anything of the block is encoded, since a stream
  // splits a long encode into command buffers it commits on its own --
  // then the commit itself; the GPU is then done with the previous use,
  // so its slot takes the read of the use after this one, which runs
  // under this block's work.
  auto stream_at = [&](int pass, std::size_t bi) {
    if (use_next >= uses.size() ||
        uses[use_next] != std::pair<int, int>{pass, (int)bi}) {
      return;
    }
    const std::size_t q = use_next++;
    enc.end();
    _flops.flush(P.stream);
    auto done = P.stream.commit();
    std::future<bool>& r = reads[q % 2];
    if (r.valid() && !r.get() && stream_err.empty()) {
      stream_err = "vidu-s3: a streamed block's experts did not read";
    }
    std::string ge;
    if (!done.wait_ok(&ge) && stream_err.empty()) {
      stream_err = fmt("vidu-s3: the forward failed: {}", ge)();
    }
    if (q >= 1) { issue(q + 1); }
    enc = P.stream.begin_compute();
    cur_slot = (int)(q % 2);
  };

  // ---- the embeddings -----------------------------------------------------
  ops.gemm(enc, P.scratch[kInV], 0, P.pe_w, &P.pe_b, Tin, 0, N, H,
           cfg.video_ch);
  rms_scale(Tin, 0, P.pe_n, 0, N, X);
  if (avatar) {
    ops.gemm(enc, P.scratch[kInA], 0, P.ae_w, &P.ae_b, Tin, 0, A, H, AC);
    rms_scale(Tin, 0, P.ae_n, 0, A, Aud);
  }
  if (cap_new) {
    ops.gemm(enc, P.scratch[kInC], 0, P.cy_w, &P.cy_b, Cap, 0, C, H,
             cfg.text_dim);
  }
  if (refs_new) {
    ops.gemm(enc, P.scratch[kInR], 0, P.pe_w, &P.pe_b, Tin, 0, R, H,
             cfg.video_ch);
    rms_scale(Tin, 0, P.pe_n, 0, R, Rt);
  }

  const std::size_t qkv_ld = (std::size_t)3 * HA;
  const int hs = 3 * cfg.head_dim;
  mark(kSEmbed);
  // ---- editing's static conditions: every block, before the chunk ------
  // (prefill_editing: the caption's keys; the references' keys, rotated
  // then turned to segment 2, each reference pass attending every
  // reference and the caption; both streams updated where the block has
  // the caption's projection.)
  for (std::size_t bi = 0; prefill && bi < _blocks.size(); ++bi) {
    stream_at(0, bi);
    const Block& B = *_blocks[bi];
    Run::Block& RB = run.blocks[bi];
    rms_scale(Cap, 0, B.modc, mod(0, 0), C, Tin);
    proj(B.c_qkv, Tin, 0, H, C, Qkv, 0, (long)qkv_ld, 0);
    keep_(RB.ck, (std::size_t)C * ha_b);
    keep_(RB.cv, (std::size_t)C * ha_b);
    {
      HeadOp o;
      o.src = &Qkv; o.src_ld = (long)qkv_ld; o.src_hs = hs; o.rows = C;
      o.norm = &B.ckn; o.slot = 128; o.dst = &RB.ck; o.dst_ld = HA;
      head(o);
      copy_heads(Qkv, 0, (long)qkv_ld, hs, 256, C, RB.cv, 0);
      if (B.has_cproj) {
        o.norm = &B.cqn; o.slot = 0; o.dst = &CQ;
        head(o);
      }
    }
    if (R > 0) {
      rms_scale(Rt, 0, B.modx, mod(0, 0), R, Tin);
      proj(B.x_qkv, Tin, 0, H, R, Qkv, 0, (long)qkv_ld, 0);
      keep_(RB.rk, (std::size_t)R * ha_b);
      keep_(RB.rv, (std::size_t)R * ha_b);
      HeadOp o;
      o.src = &Qkv; o.src_ld = (long)qkv_ld; o.src_hs = hs; o.rows = R;
      video_rope(o, to_r);
      o.norm = &B.kn; o.slot = 128; o.dst = &RB.rk; o.dst_ld = HA;
      head(o);
      segment_rotate(RB.rk, R, to_g2);
      copy_heads(Qkv, 0, (long)qkv_ld, hs, 256, R, RB.rv, 0);
      if (B.has_cproj) {
        o.norm = &B.qn; o.slot = 0; o.dst = &RQ;
        head(o);
        segment_rotate(RQ, R, to_g2);
      }
    }
    if (!B.has_cproj) { continue; }
    if (R > 0) {
      copy_heads(RB.rk, 0, HA, 128, 0, R, Kb, 0);
      copy_heads(RB.ck, 0, HA, 128, 0, C, Kb, (std::size_t)R * ha_b);
      copy_heads(RB.rv, 0, HA, 128, 0, R, Vb, 0);
      copy_heads(RB.cv, 0, HA, 128, 0, C, Vb, (std::size_t)R * ha_b);
      ops.cross_attention(enc, RQ, R, Kb, Vb, R + C, Att, NHl);
      mark(kSAttn);
      if (!out_proj(B.x_proj, R)) { return tp_fail(); }
      gate_res(Rt, Po, B.modx, mod(0, 1), R);
      rms_scale(Rt, 0, B.modx, mod(0, 2), R, Tin);
      if (!ffn_sum(B, R)) { return tp_fail(); }
      gate_res(Rt, Fo, B.modx, mod(0, 3), R);
    }
    ops.cross_attention(enc, CQ, C, RB.ck, RB.cv, C, Att, NHl);
    mark(kSAttn);
    if (!out_proj(B.c_proj, C)) { return tp_fail(); }
    gate_res(Cap, Po, B.modc, mod(0, 1), C);
    rms_scale(Cap, 0, B.modc, mod(0, 2), C, Tin);
    if (!mlp_sum(B.c_fc1, B.c_fc2, C)) { return tp_fail(); }
    gate_res(Cap, Fo, B.modc, mod(0, 3), C);
    if (route_err) {
      enc.end();
      (void)join();
      (void)P.stream.commit().wait_ok(nullptr);
      return fail("vidu-s3: the forced routes do not match the calls");
    }
  }
  // The chunk's source frame(s): embedded like the video.
  if (src_new) {
    ops.gemm(enc, P.scratch[kInS], 0, P.pe_w, &P.pe_b, Tin, 0, N, H,
             cfg.video_ch);
    rms_scale(Tin, 0, P.pe_n, 0, N, Sx);
  }
  // Editing keeps the sink's keys as rotated (the run's first `sink`
  // commits), every later key normed only.
  const bool cache_sink = run.commits < _opt.sink;
  for (std::size_t bi = 0; bi < _blocks.size(); ++bi) {
    stream_at(1, bi);
    _flops.flush(P.stream);   // the block before, on the buffer open now
    const Block& B = *_blocks[bi];
    Run::Block& RB = run.blocks[bi];
    const int st = in.step;
    // -- the references (first forward): keys, values, their own pass ----
    if (avatar && refs_new) {
      rms_scale(Rt, 0, B.modx, mod(0, 0), R, Tin);
      proj(B.x_qkv, Tin, 0, H, R, Qkv, 0, (long)qkv_ld, 0);
      keep_(RB.rk, (std::size_t)R * ha_b);
      keep_(RB.rv, (std::size_t)R * ha_b);
      HeadOp o;
      o.src = &Qkv; o.src_ld = (long)qkv_ld; o.src_hs = hs; o.rows = R;
      o.norm = &B.kn; video_rope(o, to_r);
      o.ident = &B.r_embed; o.ident_mode = 1;
      o.ids = &P.scratch[kIds];
      o.slot = 128; o.dst = &RB.rk; o.dst_ld = HA;
      head(o);
      copy_heads(Qkv, 0, (long)qkv_ld, hs, 256, R, RB.rv, 0);
      if (B.has_cproj) {
        o.norm = &B.qn; o.slot = 0; o.dst = &RQ;
        head(o);
      }
    }
    if (R > 0) {
      copy_kv(RB.rk, 0, HA, 128, 0, R, Kb, offK_r);
      copy_kv(RB.rv, 0, HA, 128, 0, R, Vb, offK_r);
    }
    // -- editing's history: the sink as kept, the window rotated ---------
    if (!avatar && Hs > 0) {
      copy_kv(RB.hk, 0, HA, 128, 0, Hs, Kb, 0);
      copy_kv(RB.hv, 0, HA, 128, 0, Hs, Vb, 0);
    }
    if (!avatar && Hv > Hs) {
      HeadOp o;
      o.src = &RB.hk; o.src_off = (std::size_t)Hs * ha_b; o.src_ld = HA;
      o.src_hs = 128; o.rows = Hv - Hs;
      video_rope(o, to_hv);
      to_kv(o, Kb, Hs);
      head(o);
      copy_kv(RB.hv, (std::size_t)Hs * ha_b, HA, 128, 0, Hv - Hs, Vb, Hs);
    }
    // -- the history: raw keys normed and rotated at frames from 0 -------
    if (avatar && Hv > 0) {
      HeadOp o;
      o.src = &RB.hk; o.src_ld = HA; o.src_hs = 128; o.rows = Hv;
      o.norm = &B.kn; video_rope(o, to_hv);
      o.ident = &B.r_embed; o.ident_mode = 2; o.ident_id = 0;
      to_kv(o, Kb, offK_h);
      head(o);
      copy_kv(RB.hv, 0, HA, 128, 0, Hv, Vb, offK_h);
    }
    if (Ha > 0) {
      HeadOp o;
      o.src = &RB.hak; o.src_ld = HA; o.src_hs = 128; o.rows = Ha;
      o.norm = &B.akn; audio_rope(o, to_ha);
      to_kv(o, Kb, offK_ha);
      head(o);
      copy_kv(RB.hav, 0, HA, 128, 0, Ha, Vb, offK_ha);
    }
    // -- the chunk's video ------------------------------------------------
    rms_scale(X, 0, B.modx, mod(st, 0), N, Tin);
    proj(B.x_qkv, Tin, 0, H, N, Qkv, 0, (long)qkv_ld, 0);
    {
      HeadOp o;
      o.src = &Qkv; o.src_ld = (long)qkv_ld; o.src_hs = hs; o.rows = N;
      video_rope(o, to_v);
      if (avatar) {
        o.ident = &B.r_embed; o.ident_mode = 2; o.ident_id = 0;
      }
      // (Sol reads the queries head-major too.)
      o.norm = &B.qn; o.slot = 0; o.dst = &Q;
      o.dst_ld = kvhm ? 128 : HA;
      o.dst_hs = kvhm ? N * 128 : 0;
      head(o);
      o.norm = &B.kn; o.slot = 128;
      to_kv(o, Kb, offK_v);
      head(o);
      copy_kv(Qkv, 0, (long)qkv_ld, hs, 256, N, Vb, offK_v);
      if (in.commit && avatar) {
        copy_heads(Qkv, 0, (long)qkv_ld, hs, 128, N, RB.hk,
                   (std::size_t)Hv * ha_b);
      } else if (in.commit && cache_sink && kvhm) {
        copy_heads(Kb, (std::size_t)offK_v * 128 * E2, 128, Lt * 128, 0, N,
                   RB.hk, (std::size_t)Hv * ha_b);
      } else if (in.commit && cache_sink) {
        copy_heads(Kb, (std::size_t)offK_v * ha_b, HA, 128, 0, N, RB.hk,
                   (std::size_t)Hv * ha_b);
      } else if (in.commit) {
        HeadOp k;
        k.src = &Qkv; k.src_ld = (long)qkv_ld; k.src_hs = hs; k.rows = N;
        k.norm = &B.kn; k.slot = 128;
        k.dst = &RB.hk; k.dst_off = (std::size_t)Hv * ha_b; k.dst_ld = HA;
        head(k);
      }
      if (in.commit) {
        copy_heads(Qkv, 0, (long)qkv_ld, hs, 256, N, RB.hv,
                   (std::size_t)Hv * ha_b);
      }
    }
    // -- editing's source: rotated at the chunk's positions, then turned
    // to segment 1; its keys kept for the chunk's second evaluation ------
    if (src_new) {
      rms_scale(Sx, 0, B.modx, mod(0, 0), N, Tin);
      proj(B.x_qkv, Tin, 0, H, N, Qkv, 0, (long)qkv_ld, 0);
      for (SharedBuffer* b : {&RB.sk, &RB.sv}) {
        if (b->empty() || b->byte_size() < (std::size_t)N * ha_b) {
          *b = _mc->make_shared_buffer((std::size_t)N * ha_b);
        }
      }
      HeadOp o;
      o.src = &Qkv; o.src_ld = (long)qkv_ld; o.src_hs = hs; o.rows = N;
      video_rope(o, to_v);
      o.norm = &B.qn; o.slot = 0; o.dst = &SQ; o.dst_ld = HA;
      head(o);
      segment_rotate(SQ, N, to_g1);
      o.norm = &B.kn; o.slot = 128; o.dst = &RB.sk;
      head(o);
      segment_rotate(RB.sk, N, to_g1);
      copy_heads(Qkv, 0, (long)qkv_ld, hs, 256, N, RB.sv, 0);
    }
    if (Ns > 0) {
      copy_kv(RB.sk, 0, HA, 128, 0, Ns, Kb, offK_s);
      copy_kv(RB.sv, 0, HA, 128, 0, Ns, Vb, offK_s);
    }
    // -- the audio --------------------------------------------------------
    if (avatar) {
      rms_scale(Aud, 0, B.moda, mod(0, 0), A, Tin);
      proj(B.a_qkv, Tin, 0, H, A, Qkv, 0, (long)qkv_ld, 0);
      HeadOp o;
      o.src = &Qkv; o.src_ld = (long)qkv_ld; o.src_hs = hs; o.rows = A;
      audio_rope(o, to_a);
      o.norm = &B.aqn; o.slot = 0; o.dst = &AQ; o.dst_ld = HA;
      head(o);
      o.norm = &B.akn; o.slot = 128;
      to_kv(o, Kb, offK_a);
      head(o);
      copy_kv(Qkv, 0, (long)qkv_ld, hs, 256, A, Vb, offK_a);
      if (in.commit) {
        copy_heads(Qkv, 0, (long)qkv_ld, hs, 128, A, RB.hak,
                   (std::size_t)Ha * ha_b);
        copy_heads(Qkv, 0, (long)qkv_ld, hs, 256, A, RB.hav,
                   (std::size_t)Ha * ha_b);
      }
    }
    // -- the caption (its first forward): keys and values kept ------------
    if (avatar && cap_new) {
      rms_scale(Cap, 0, B.modc, mod(0, 0), C, Tin);
      proj(B.c_qkv, Tin, 0, H, C, Qkv, 0, (long)qkv_ld, 0);
      keep_(RB.ck, (std::size_t)C * ha_b);
      keep_(RB.cv, (std::size_t)C * ha_b);
      HeadOp o;
      o.src = &Qkv; o.src_ld = (long)qkv_ld; o.src_hs = hs; o.rows = C;
      o.norm = &B.ckn; o.slot = 128; o.dst = &RB.ck; o.dst_ld = HA;
      head(o);
      copy_heads(Qkv, 0, (long)qkv_ld, hs, 256, C, RB.cv, 0);
      if (B.has_cproj) {
        o.norm = &B.cqn; o.slot = 0; o.dst = &CQ;
        head(o);
      }
    }
    copy_kv(RB.ck, 0, HA, 128, 0, C, Kb, offK_c);
    copy_kv(RB.cv, 0, HA, 128, 0, C, Vb, offK_c);
    // -- the references' own attention, per picture, and their update ----
    // (before the video's feed-forward: the routed calls' order is refs,
    // then video.)
    if (avatar && refs_new && B.has_cproj) {
      if (mini) {
        // Mini's references attend one joint sequence.
        ops.cross_attention(enc, RQ, R, RB.rk, RB.rv, R, Att, NHl, sg);
        mark(kSAttn);
      }
      int o0 = 0;
      for (const int n : rsizes) {
        if (mini) { break; }
        const std::size_t off = (std::size_t)o0 * ha_b;
        ops.cross_attention(enc, RQ, n, RB.rk, RB.rv, n, Att, NHl, sg, off,
                            off, off);
        mark(kSAttn);
        o0 += n;
      }
      if (!out_proj(B.x_proj, R)) { return tp_fail(); }
      gate_res(Rt, Po, B.modx, mod(0, 1), R);
      rms_scale(Rt, 0, B.modx, mod(0, 2), R, Tin);
      if (!ffn_sum(B, R)) { return tp_fail(); }
      gate_res(Rt, Fo, B.modx, mod(0, 3), R);
    }
    // -- the video: attention over every key, then its feed-forward ------
    if (sol_takes(B)) {
      if (!sol_attention()) {
        enc.end();
        (void)join();
        (void)P.stream.commit().wait_ok(nullptr);
        return fail("vidu-s3: Sol-Attn: " + sol_err);
      }
    } else {
      ops.cross_attention(enc, Q, N, Kb, Vb, Lv, Att, NHl, sg, 0, 0, 0,
                          kvhm ? &kv_lay : nullptr);
    }
    mark(kSAttn);
    if (!out_proj(B.x_proj, N)) { return tp_fail(); }
    gate_res(X, Po, B.modx, mod(st, 1), N);
    if (src_new && B.has_cproj) {
      // Editing's source: its own attention, then its rows beside the
      // video's in ONE feed-forward call (the routed experts' picks are
      // the release's over both).
      ops.cross_attention(enc, SQ, N, RB.sk, RB.sv, N, Att, NHl, sg);
      mark(kSAttn);
      if (!out_proj(B.x_proj, N)) { return tp_fail(); }
      gate_res(Sx, Po, B.modx, mod(0, 1), N);
      rms_scale(X, 0, B.modx, mod(st, 2), N, Tin);
      rms_scale(Sx, 0, B.modx, mod(0, 2), N, Tin, (std::size_t)N * row_b);
      if (!ffn_sum(B, 2 * N)) { return tp_fail(); }
      gate_res(X, Fo, B.modx, mod(st, 3), N);
      gate_res(Sx, Fo, B.modx, mod(0, 3), N, (std::size_t)N * row_b);
    } else {
      rms_scale(X, 0, B.modx, mod(st, 2), N, Tin);
      if (!ffn_sum(B, N)) { return tp_fail(); }
      gate_res(X, Fo, B.modx, mod(st, 3), N);
    }
    // -- the audio: the history's, its own and the caption's keys --------
    if (avatar) {
      ops.cross_attention(
          enc, AQ, A, Kb, Vb, La, Att, NHl, sg, 0,
          (std::size_t)offK_a0 * (kvhm ? (std::size_t)128 * E2 : ha_b), 0,
          kvhm ? &ka_lay : nullptr);
      mark(kSAttn);
      if (!out_proj(B.a_proj, A)) { return tp_fail(); }
      gate_res(Aud, Po, B.moda, mod(0, 1), A);
      rms_scale(Aud, 0, B.moda, mod(0, 2), A, Tin);
      if (!mlp_sum(B.a_fc1, B.a_fc2, A)) { return tp_fail(); }
      gate_res(Aud, Fo, B.moda, mod(0, 3), A);
    }
    // -- the caption (its first forward), every block but the last -------
    if (avatar && cap_new && B.has_cproj) {
      ops.cross_attention(enc, CQ, C, RB.ck, RB.cv, C, Att, NHl, sg);
      mark(kSAttn);
      if (!out_proj(B.c_proj, C)) { return tp_fail(); }
      gate_res(Cap, Po, B.modc, mod(0, 1), C);
      rms_scale(Cap, 0, B.modc, mod(0, 2), C, Tin);
      if (!mlp_sum(B.c_fc1, B.c_fc2, C)) { return tp_fail(); }
      gate_res(Cap, Fo, B.modc, mod(0, 3), C);
    }
    if (route_err) {
      enc.end();
      (void)join();
      (void)P.stream.commit().wait_ok(nullptr);
      return fail("vidu-s3: the forced routes do not match the calls");
    }
  }
  // ---- the head -----------------------------------------------------------
  rms_scale(X, 0, P.fscale, (std::size_t)in.step * H * 4, N, Tin);
  ops.gemm(enc, Tin, 0, P.fl_w, &P.fl_b, Out, 0, N, cfg.video_ch, H);
  mark(kSEmbed);
  enc.end();
  _flops.flush(P.stream);
  if (vidu_s3::SectionProfile::on()) {
    std::fprintf(stderr, "%s\n",
                 prof.line(fmt("vidu-s3 backbone profile: step {} N {} "
                               "keys {} audio {} caption {}",
                               in.step, N, Lt, A, C)()).c_str());
  }
  if (!join() && stream_err.empty()) {
    stream_err = "vidu-s3: a streamed block's experts did not read";
  }
  {
    std::string ge;
    if (!P.stream.commit().wait_ok(&ge)) {
      return fail(fmt("vidu-s3: the forward failed: {}", ge)());
    }
  }
  // Sol's kept blocks, read once the GPU is done: the FLOP meter's ratio
  // (its first forward credited here) and the seam's count.
  if (_sol) {
    const long long kept = _sol->exact_blocks();
    _sol_late += _sol_flops.finish(kept);
    _sol_stats.kept += kept;
  }
  if (!stream_err.empty()) { return fail(stream_err); }
  if (!proj_err.empty()) { return fail(proj_err); }
  if (velocity != nullptr) {
    velocity->assign((std::size_t)N * cfg.video_ch, 0.0f);
    const auto* o = (const std::uint16_t*)Out.contents();
    for (int t = 0; t < N; ++t) {
      for (int c = 0; c < cfg.video_ch; ++c) {
        (*velocity)[(std::size_t)c * N + t] =
            relayvsr::from_bf16(o[(std::size_t)t * cfg.video_ch + c]);
      }
    }
  }
  // ---- the run's state ----------------------------------------------------
  if (cap_new) { run.caption_tokens = C; }
  if (refs_new || prefill) {
    run.ref_tokens = R;
    run.refs_done = true;
  }
  if (src_new) { run.source_rows = N; }
  if (in.commit) {
    ++run.commits;
    run.entries.push_back({T, A});
    run.hist_frames += T;
    run.hist_audio += A;
    // Kept while the total is within the cache, the sink always.
    int total = run.hist_frames, start = 0;
    std::vector<int> keep;
    for (int i = 0; i < (int)run.entries.size(); ++i) {
      const int c = run.entries[(std::size_t)i].frames;
      if (total > _opt.cache && start >= _opt.sink) {
        total -= c;
      } else {
        keep.push_back(i);
      }
      start += c;
    }
    if (keep.size() != run.entries.size()) {
      // Compact the kept entries' rows (the GPU is idle).
      std::vector<Run::Entry> ne;
      for (auto& rb : run.blocks) {
        int sv = 0, sa = 0, dv = 0, da = 0;
        std::size_t ki = 0;
        for (int i = 0; i < (int)run.entries.size(); ++i) {
          const auto& en = run.entries[(std::size_t)i];
          const int nv = en.frames * hw, na = en.audio;
          if (ki < keep.size() && keep[ki] == i) {
            if (dv != sv) {
              for (SharedBuffer* b : {&rb.hk, &rb.hv}) {
                auto* p = (std::uint8_t*)b->contents();
                std::memmove(p + (std::size_t)dv * ha_b,
                             p + (std::size_t)sv * ha_b,
                             (std::size_t)nv * ha_b);
              }
            }
            if (avatar && da != sa) {
              for (SharedBuffer* b : {&rb.hak, &rb.hav}) {
                auto* p = (std::uint8_t*)b->contents();
                std::memmove(p + (std::size_t)da * ha_b,
                             p + (std::size_t)sa * ha_b,
                             (std::size_t)na * ha_b);
              }
            }
            dv += nv;
            da += na;
            ++ki;
          }
          sv += nv;
          sa += na;
        }
      }
      run.hist_frames = 0;
      run.hist_audio = 0;
      for (const int i : keep) {
        ne.push_back(run.entries[(std::size_t)i]);
        run.hist_frames += ne.back().frames;
        run.hist_audio += ne.back().audio;
      }
      run.entries = std::move(ne);
    }
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe
