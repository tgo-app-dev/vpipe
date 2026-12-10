#include "generative-models/vidu-s3/metal-vidu-s3-refiner.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/metal-sol-attention.h"
#include "generative-models/shared/tp-cut.h"
#include "generative-models/vidu-s3/metal-vidu-s3-backbone.h"
#include "generative-models/vidu-s3/vidu-s3-profile.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>

namespace vpipe {
namespace genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::ComputeLibrary;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace vidu_s3 {

bool
refiner_config_from_dir(const std::string& dir, RefinerConfig* cfg,
                        std::string* err)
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
  RefinerConfig c;
  c.task = str("task", "avatar");
  c.hidden = (int)num("hidden_size", c.hidden);
  c.heads = (int)num("num_attention_heads", c.heads);
  c.layers = (int)num("num_layers", c.layers);
  c.ffn = (int)num("ffn_hidden_size", c.ffn);
  c.video_ch = (int)num("video_channels", c.video_ch);
  c.dac_ch = (int)num("dac_channels", c.dac_ch);
  c.up_ch = (int)num("upscaler_channels", c.up_ch);
  c.up_blocks = (int)num("upscaler_blocks", c.up_blocks);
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
  if (c.gemm_backend != "int8") {
    return fail(fmt("vidu-s3: the refiner's gemm_backend '{}' (only the "
                    "int8 checkpoints are read)", c.gemm_backend)());
  }
  if (c.head_dim != 128 || c.heads % 4 != 0 || c.up_ch % 64 != 0 ||
      c.up_ch % 32 != 0 || c.up_ch > 256) {
    return fail("vidu-s3: the refiner's kernels take heads of 128, in "
                "fours, and an upscaler of <= 256 channels in 64s");
  }
  if (c.rope_interp <= 0.0) {
    return fail("vidu-s3: rope_interpolate_factor is not positive");
  }
  *cfg = c;
  return true;
}

}  // namespace vidu_s3

namespace {

// ---- the kernels' parameter blocks (vidu_w4a8.metal, vidu_s3.metal) ----

struct I8QuantP {
  int  rows, k, g;
  long ldx;
  int  swiglu, f;
};

struct I8GemmP {
  int  m, n, k, g;
  long ldy;
};

struct ConvP {
  int t, h, w, cin, cout, kt, k, kp, m, add;
};

struct GnP {
  int   rows, c, groups, chunk, nchunk, mode;
  float eps;
};

struct MapP {
  int t, h, w, c;
};

struct MixP {
  int rows, c, pre;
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

constexpr int kVideoWidths[3] = {32, 48, 48};
constexpr int kVideoCols = 64;
constexpr int kAudioWidth = 32;
constexpr int kAudioCols = 16;
constexpr int kGnGroups = 32;
constexpr int kGnChunk = 64;

std::uint16_t
to_half_(float f)
{
  const _Float16 h = (_Float16)f;
  std::uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

enum Slot : int {
  // the DiT
  kX, kA, kTin, kQkv, kQ, kK, kV, kAtt, kPo, kF1, kFo, kQ8, kQs,
  kTok, kTa, kVel, kVC, kVS, kAC, kAS,
  // the step
  kIn, kRef, kNoise, kState, kOut,
  // the upscaler
  kU0, kUA, kUB, kUC, kUD, kUSk, kUp, kPart, kMean, kRstd,
  kSlots
};

}  // namespace

struct MetalViduS3Refiner::Block {
  int layer = 0;
  // AdaLN tables, f32: video [2 times][4][hidden] (1 + scale, tanh(gate),
  // 1 + mscale, tanh(mgate)); audio [4][hidden] at t = 0.
  SharedBuffer modx, moda;
  std::vector<float> hx, ha;
  SharedBuffer qn, kn, aqn, akn;   // bf16 [128]
  vidu_s3::Int8Linear x_qkv, x_proj, fc1, fc2;
  vidu_s3::Int8Linear a_qkv, a_proj, afc1, afc2;
};

struct MetalViduS3Refiner::Rows {
  int T = 0, H = 0, W = 0;   // the refined (high-resolution) grid
  int sel = 1;
  const float* audio = nullptr;
  int A = 0;
  int N() const noexcept { return T * H * W; }
};

struct MetalViduS3Refiner::Impl {
  MetalCompute* mc = nullptr;
  CommandStream stream;
  ComputeLibrary lib_w, lib_s;
  ComputeFunction i8q, i8qgm, i8g32, i8g64, conv;
  // The W8A8 GEMM's matrix-core twins (32 x 128, 128 x 64 tiles), and how
  // many GEMMs took them.
  ComputeLibrary lib_n;
  ComputeFunction n64;
  bool nax = false;
  long nax_gemms = 0;
  ComputeFunction rms_scale, gate_res, head_prep;
  // Sol-Attn's output, head-major, into the projection's token-major
  // rows.
  ComputeLibrary lib_elt;
  ComputeFunction transpose;
  ComputeFunction gn_part, gn_red, gn_apply, shuffle, bilinear, mix, out;
  SharedBuffer dummy;
  std::vector<SharedBuffer> scratch = std::vector<SharedBuffer>(kSlots);
  // Trunk.
  SharedBuffer pe_w, pe_b, pe_n;   // patch embedding (+ RMSNorm f32)
  SharedBuffer ae_w, ae_b, ae_n;   // audio embedding
  SharedBuffer fl_w, fl_b;         // final linear
  SharedBuffer fscale;             // f32 [2][hidden]
  std::vector<float> hfscale;
  // The upscaler.
  struct Conv {
    int cin = 0, cout = 0, kt = 3, kp = 0;
    SharedBuffer w, b;   // half [cout, kp], f32 [cout]
  };
  struct Norm {
    SharedBuffer w, b;   // f32 [C]
  };
  Conv c_in, c_up, c_out;
  Norm n_in;
  struct UBlock {
    Conv c1, c2;
    Norm n1, n2;
  };
  std::vector<UBlock> pre, post;

  // Reserved at a run's widest window (reserve_scratch()); `regrown`
  // counts a request past it.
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
};

namespace {

// Each scratch slot at its widest over a window of LT low-resolution
// frames at h x w with A audio tokens (refine() and its upscaler).
// A rank's heads' width and the most feed-forward rows its share can take
// (fc2's input group, 64 or 128, decides; the wider booked).
std::uint64_t
share_heads_(const vidu_s3::RefinerConfig& cfg, const vidu_s3::TpCut& c)
{
  return (std::uint64_t)(c.active ? c.heads() : cfg.heads);
}

std::uint64_t
share_ffn_(const vidu_s3::RefinerConfig& cfg, const vidu_s3::TpCut& c)
{
  if (!c.active) { return (std::uint64_t)cfg.ffn; }
  int f = 0;
  for (const int u : {64, 128}) {
    f = std::max(f, c.f_end(cfg.ffn, u) - c.f_first(cfg.ffn, u));
  }
  return (std::uint64_t)f;
}

std::vector<std::uint64_t>
refiner_slots_(const vidu_s3::RefinerConfig& cfg, int LT, int h, int w,
               int A, const vidu_s3::TpCut& cut)
{
  std::vector<std::uint64_t> t((std::size_t)kSlots, 0);
  const std::uint64_t H = (std::uint64_t)cfg.hidden, row = H * 2;
  // The attention's width at this rank's heads; the feed-forward's rows.
  const std::uint64_t HA = share_heads_(cfg, cut) * cfg.head_dim;
  const std::uint64_t arow = HA * 2;
  const std::uint64_t F = share_ffn_(cfg, cut);
  const std::uint64_t Cv = (std::uint64_t)cfg.video_ch;
  const std::uint64_t C = (std::uint64_t)cfg.up_ch;
  const std::uint64_t nl = (std::uint64_t)LT * h * w, nh = 4 * nl;
  const std::uint64_t N = nh;
  const std::uint64_t a = cfg.avatar() ? (std::uint64_t)A : 0;
  const std::uint64_t M = std::max(N, a), L = N + a;
  const std::uint64_t pre = 4 * (std::uint64_t)h * w;
  const std::uint64_t kmax = std::max(H, F);
  t[kX] = N * row;
  t[kA] = std::max<std::uint64_t>(a, 1) * row;
  t[kTin] = t[kPo] = t[kFo] = M * row;
  t[kQkv] = M * 3 * arow;
  t[kQ] = t[kK] = t[kV] = t[kAtt] = L * arow;
  t[kF1] = M * 2 * F * 2;
  t[kQ8] = M * kmax;
  t[kQs] = M * (kmax / 64) * 4;
  t[kTok] = t[kVel] = N * Cv * 2;
  t[kTa] = a * (std::uint64_t)cfg.dac_ch * 2;
  t[kVC] = t[kVS] = N * 64 * 4;
  t[kAC] = t[kAS] = a * 16 * 4;
  t[kRef] = pre * Cv * 4;
  t[kNoise] = (N - std::min(N, pre)) * Cv * 4;
  t[kState] = t[kOut] = N * Cv * 4;
  t[kU0] = nl * Cv * 4;
  t[kUA] = t[kUB] = t[kUC] = nh * C * 4;
  t[kUD] = nl * 4 * C * 4;
  t[kUSk] = t[kUp] = nh * Cv * 4;
  t[kPart] = (nh + kGnChunk - 1) / kGnChunk * C * 4;
  t[kMean] = t[kRstd] = kGnGroups * 4;
  return t;
}

// The widest window a run makes: Avatar's 4 frames (the first: the
// picture and a chunk; later ones the previous frame and a chunk of 3)
// over 27 audio tokens; editing's 2 (the previous frame and one).
void
widest_window_(const vidu_s3::RefinerConfig& cfg, int* LT, int* A)
{
  *LT = cfg.avatar() ? 4 : 2;
  *A = cfg.avatar() ? 27 : 0;
}

std::uint64_t
page_r_(std::uint64_t b)
{
  constexpr std::uint64_t kPage = 16384;
  return (std::max<std::uint64_t>(b, 256) + kPage - 1) / kPage * kPage;
}

// The joint attention's tokens at the widest window: the video's and the
// audio's together.
int
joint_tokens_(const vidu_s3::RefinerConfig& cfg, int h, int w)
{
  int LT = 0, A = 0;
  widest_window_(cfg, &LT, &A);
  return 4 * LT * h * w + (cfg.avatar() ? A : 0);
}

// What Sol-Attn makes itself at the widest window: its band of the
// video's queries over every key, with the q|k|v slot and the SwiGLU's
// hidden slot lent (both dead over the attention), and its pinned bytes.
std::uint64_t
sol_left_(const vidu_s3::RefinerConfig& cfg, int h, int w,
          const sol::Config& sc, const vidu_s3::TpCut& cut)
{
  int LT = 0, A = 0;
  widest_window_(cfg, &LT, &A);
  const std::vector<std::uint64_t> t =
      refiner_slots_(cfg, LT, h, w, A, cut);
  const int nh = (int)share_heads_(cfg, cut);
  const int L = joint_tokens_(cfg, h, w);
  const int N = 4 * LT * h * w;
  const int kb = sc.key_block > 0 ? sc.key_block : sol::kBlock;
  std::uint64_t l = 0;
  for (const bool nax : {false, true}) {
    l = std::max<std::uint64_t>(
        l, MetalSolAttention::band_private_bytes(
               nh, nh, N, L, 128, kb, nax,
               (std::size_t)t[kQkv], (std::size_t)t[kF1]));
  }
  return l + MetalSolAttention::pinned_bytes();
}

// A rank's exchange rows at the widest window: the video's or the
// audio's, whichever is more (each stream sums its own).
std::uint64_t
tp_rows_(const vidu_s3::RefinerConfig& cfg, int h, int w)
{
  int LT = 0, A = 0;
  widest_window_(cfg, &LT, &A);
  return std::max<std::uint64_t>((std::uint64_t)4 * LT * h * w,
                                 cfg.avatar() ? (std::uint64_t)A : 0);
}

}  // namespace

std::uint64_t
MetalViduS3Refiner::run_bytes(const Config& cfg, int h, int w, int sage,
                              const sol::Config& sol,
                              const vidu_s3::TpCut& cut)
{
  int LT = 0, A = 0;
  widest_window_(cfg, &LT, &A);
  std::uint64_t b = 0;
  for (const std::uint64_t v : refiner_slots_(cfg, LT, h, w, A, cut)) {
    if (v > 0) { b += page_r_(v); }
  }
  // SageAttention's operands, made once at the widest window.
  if (sage > 0) {
    const int L = joint_tokens_(cfg, h, w);
    b += relayvsr::Ops::cross_int8_bytes((int)share_heads_(cfg, cut), L, L,
                                         sage);
  }
  if (sol.enabled) { b += page_r_(sol_left_(cfg, h, w, sol, cut)); }
  // A rank's partial and the others' sum.
  if (cut.active) {
    b += vidu_s3::TpLink::bytes_for(
        (std::size_t)(tp_rows_(cfg, h, w) * cfg.hidden * 2));
  }
  return b;
}

void
MetalViduS3Refiner::reserve_scratch(int h, int w)
{
  int LT = 0, A = 0;
  widest_window_(_cfg, &LT, &A);
  const std::vector<std::uint64_t> t =
      refiner_slots_(_cfg, LT, h, w, A, _cut);
  // A slot Sol borrows that is about to be replaced: the loan back first,
  // or its windows keep the old one alive beside the new.
  if (_sol) {
    for (const int i : {(int)kQkv, (int)kF1}) {
      const SharedBuffer& b = _p->scratch[(std::size_t)i];
      if (t[(std::size_t)i] > 0 &&
          (b.empty() || b.byte_size() < t[(std::size_t)i])) {
        _sol->set_arena(SharedBuffer(), SharedBuffer());
        break;
      }
    }
  }
  for (int i = 0; i < kSlots; ++i) {
    SharedBuffer& b = _p->scratch[(std::size_t)i];
    const std::size_t want = (std::size_t)t[(std::size_t)i];
    if (want == 0 || (!b.empty() && b.byte_size() >= want)) { continue; }
    b = SharedBuffer();
    b = _p->mc->make_shared_buffer(std::max<std::size_t>(want, 256));
  }
  // SageAttention's operands at the widest window (a window of fewer
  // frames reads within them).
  if (_opt.sage > 0) {
    const int L = joint_tokens_(_cfg, h, w);
    (void)_ops->reserve_cross_int8((int)share_heads_(_cfg, _cut), L, L,
                                   _opt.sage);
  }
  // A rank's partial and the others' sum at the widest window.
  if (_tp) {
    (void)_tp->reserve(
        (std::size_t)(tp_rows_(_cfg, h, w) * _cfg.hidden * 2));
  }
}

long
MetalViduS3Refiner::matrix_core_gemms() const noexcept
{
  return _p->nax_gemms;
}

long
MetalViduS3Refiner::int8_attentions(int mode) const noexcept
{
  return _ops->cross_int8_calls(mode);
}

void
MetalViduS3Refiner::release_scratch()
{
  // Sol's windows hold what was lent (the q|k|v and hidden slots) alive:
  // take the loan back first.
  if (_sol) { _sol->set_arena(SharedBuffer(), SharedBuffer()); }
  for (SharedBuffer& b : _p->scratch) { b = SharedBuffer(); }
  if (_tp) { _tp->release(); }
}

bool
MetalViduS3Refiner::begin_tp_generation(std::shared_ptr<TpChannel> ch,
                                        std::function<bool()> stop,
                                        std::uint64_t first_seq,
                                        std::string* err)
{
  if (!_tp) {
    if (err != nullptr) { *err = "vidu-s3: this refiner is not a rank"; }
    return false;
  }
  return _tp->begin(std::move(ch), std::move(stop), first_seq, err);
}

void
MetalViduS3Refiner::end_tp_generation()
{
  if (_tp) { _tp->end(); }
}

std::uint64_t
MetalViduS3Refiner::tp_seq() const noexcept
{
  return _tp ? _tp->seq() : 0;
}

long
MetalViduS3Refiner::tp_exchanges() const noexcept
{
  return _tp ? _tp->exchanges() : 0;
}

int
MetalViduS3Refiner::scratch_regrowths() const noexcept
{
  return _p->regrown;
}

namespace {

bool
load_i8_(WeightSet& ws, MetalCompute* mc, const std::string& nm, bool gm,
         vidu_s3::Int8Linear* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const auto* wi = ws.src().info(nm + ".weight");
  const auto* si = ws.src().info(nm + ".weight_scale");
  if (wi == nullptr || si == nullptr || wi->dtype != "I8" ||
      si->dtype != "F32" || wi->shape.size() != 2 ||
      si->shape.size() != 2 || si->shape[0] != wi->shape[0] ||
      si->shape[1] <= 0) {
    return fail(fmt("vidu-s3: '{}' is not an int8 projection", nm)());
  }
  vidu_s3::Int8Linear p;
  p.n = (int)wi->shape[0];
  p.k = (int)wi->shape[1];
  p.g = p.k / (int)si->shape[1];
  if (p.g * (int)si->shape[1] != p.k || p.g % 64 != 0 || p.g > 128) {
    return fail(fmt("vidu-s3: '{}' scales {} inputs in {} groups (the "
                    "kernels take groups of 64 or 128)", nm, p.k,
                    si->shape[1])());
  }
  const auto res = WeightSet::Residency::Copied;
  p.w = ws.tensor(nm + ".weight", mc, res);
  if (!gm) {
    p.ws = ws.tensor(nm + ".weight_scale", mc, res);
  } else {
    // GROUP-MAJOR, [k / g, n]: the matrix-core GEMM's layout (a lane's
    // four columns of one group a float4). The same bytes, transposed.
    const int n = p.n, ng = p.k / p.g;
    p.ws = ws.derived("vidu-s3/i8-scales-group-major/" + nm, [&]() {
      const SharedBuffer src = ws.read(nm + ".weight_scale", mc, res);
      if (src.empty()) { return SharedBuffer{}; }
      SharedBuffer dst = mc->make_shared_buffer(src.byte_size());
      const auto* a = static_cast<const float*>(src.contents());
      auto* b = static_cast<float*>(dst.contents());
      for (int r = 0; r < n; ++r) {
        for (int gi = 0; gi < ng; ++gi) {
          b[(std::size_t)gi * n + r] = a[(std::size_t)r * ng + gi];
        }
      }
      return dst;
    });
  }
  if (p.w.empty() || p.ws.empty()) {
    return fail(fmt("vidu-s3: '{}' did not read", nm)());
  }
  *out = std::move(p);
  return true;
}

// A RANK's share of one (vidu-s3-tp.h): `sl`'s output rows and input
// columns (whole groups), the scales cut alike, read into buffers of the
// model's own -- a share's bytes are never the set's cache, so two models
// of one checkpoint and different shares never meet in it.
bool
load_i8_cut_(WeightSet& ws, MetalCompute* mc, const std::string& nm, bool gm,
             const vidu_s3::TpSlice& sl, vidu_s3::Int8Linear* out,
             std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const auto* wi = ws.src().info(nm + ".weight");
  const auto* si = ws.src().info(nm + ".weight_scale");
  if (wi == nullptr || si == nullptr || wi->dtype != "I8" ||
      si->dtype != "F32" || wi->shape.size() != 2 ||
      si->shape.size() != 2 || si->shape[0] != wi->shape[0] ||
      si->shape[1] <= 0) {
    return fail(fmt("vidu-s3: '{}' is not an int8 projection", nm)());
  }
  const int n = (int)wi->shape[0], k = (int)wi->shape[1];
  const int ng = (int)si->shape[1], g = k / ng;
  if (g * ng != k || g % 64 != 0 || g > 128) {
    return fail(fmt("vidu-s3: '{}' scales {} inputs in {} groups (the "
                    "kernels take groups of 64 or 128)", nm, k, ng)());
  }
  if (sl.c0 < 0 || sl.c1 > k || sl.c0 >= sl.c1 || sl.c0 % g != 0 ||
      sl.c1 % g != 0) {
    return fail(fmt("vidu-s3: a share of '{}' takes its inputs [{}, {}): "
                    "not whole groups of {}", nm, sl.c0, sl.c1, g)());
  }
  for (const auto& [a, b] : sl.rows) {
    if (a < 0 || b > n || a >= b) {
      return fail(fmt("vidu-s3: a share of '{}' takes its rows [{}, {}) "
                      "of {}", nm, a, b, n)());
    }
  }
  const int nl = sl.n(), kl = sl.k(), ngl = kl / g;
  const auto res = WeightSet::Residency::Copied;
  SharedBuffer w;
  if (sl.c0 == 0 && sl.c1 == k) {
    w = tp_read_rows(mc, ws.src(), nm + ".weight", "I8", n, sl.rows);
  }
  if (w.empty()) {
    const SharedBuffer f = ws.read(nm + ".weight", mc, res);
    w = tp_cut(mc, f, n, sl.rows, (std::size_t)sl.c0, (std::size_t)sl.c1);
  }
  SharedBuffer sc;
  {
    const SharedBuffer f = ws.read(nm + ".weight_scale", mc, res);
    sc = tp_cut(mc, f, n, sl.rows, (std::size_t)(sl.c0 / g) * 4,
                (std::size_t)(sl.c1 / g) * 4);
  }
  if (w.empty() || sc.empty()) {
    return fail(fmt("vidu-s3: a share of '{}' did not read", nm)());
  }
  if (gm) {
    // GROUP-MAJOR, [kl / g, nl], as load_i8_'s.
    SharedBuffer dst = mc->make_shared_buffer(sc.byte_size());
    if (dst.empty()) { return fail("vidu-s3: no room for a share"); }
    const auto* a = static_cast<const float*>(sc.contents());
    auto* b = static_cast<float*>(dst.contents());
    for (int r = 0; r < nl; ++r) {
      for (int gi = 0; gi < ngl; ++gi) {
        b[(std::size_t)gi * nl + r] = a[(std::size_t)r * ngl + gi];
      }
    }
    sc = std::move(dst);
  }
  vidu_s3::Int8Linear p;
  p.n = nl;
  p.k = kl;
  p.g = g;
  p.w = std::move(w);
  p.ws = std::move(sc);
  *out = std::move(p);
  return true;
}

SharedBuffer
bf16_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
      std::string* err)
{
  const auto* i = ws.src().info(nm);
  if (i == nullptr || i->dtype != "BF16") {
    if (err != nullptr && err->empty()) {
      *err = fmt("vidu-s3: '{}' is missing or not bf16", nm)();
    }
    return SharedBuffer{};
  }
  SharedBuffer b = ws.tensor(nm, mc, WeightSet::Residency::Copied);
  if (b.empty() && err != nullptr && err->empty()) {
    *err = fmt("vidu-s3: '{}' did not read", nm)();
  }
  return b;
}

SharedBuffer
f32_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
     std::string* err)
{
  std::vector<float> v;
  if (!relayvsr::read_f32(ws, mc, nm, &v)) {
    if (err != nullptr && err->empty()) {
      *err = fmt("vidu-s3: '{}' did not read", nm)();
    }
    return SharedBuffer{};
  }
  return relayvsr::upload_f32(mc, v);
}

// A Conv3d [cout, cin, 3, 3, 3] or Conv2d [cout, cin, 3, 3] weight as the
// implicit GEMM reads it: half [cout, kp], column ((dt * 3 + dy) * 3 + dx)
// * cin + c, zero past k = taps * cin.
bool
load_conv_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
           MetalViduS3Refiner::Impl::Conv* out, std::string* err)
{
  relayvsr::RawTensor t;
  if (!relayvsr::read_raw(ws, mc, nm + ".weight", &t)) {
    if (err != nullptr) { *err = fmt("vidu-s3: '{}' did not read", nm)(); }
    return false;
  }
  const auto& s = t.shape;
  const bool three = s.size() == 5;
  if ((!three && s.size() != 4) || s[s.size() - 1] != 3 ||
      s[s.size() - 2] != 3 || (three && s[2] != 3)) {
    if (err != nullptr) {
      *err = fmt("vidu-s3: '{}' is not a 3x3 convolution", nm)();
    }
    return false;
  }
  MetalViduS3Refiner::Impl::Conv c;
  c.cout = (int)s[0];
  c.cin = (int)s[1];
  c.kt = three ? 3 : 1;
  const int taps = c.kt * 9;
  const int k = taps * c.cin;
  c.kp = (k + 63) / 64 * 64;
  c.w = mc->make_shared_buffer((std::size_t)c.cout * c.kp * 2);
  auto* w = (std::uint16_t*)c.w.contents();
  std::memset(w, 0, (std::size_t)c.cout * c.kp * 2);
  for (int o = 0; o < c.cout; ++o) {
    for (int ci = 0; ci < c.cin; ++ci) {
      for (int tap = 0; tap < taps; ++tap) {
        const std::size_t src =
            ((std::size_t)o * c.cin + (std::size_t)ci) * (std::size_t)taps +
            (std::size_t)tap;
        w[(std::size_t)o * c.kp + (std::size_t)tap * c.cin + ci] =
            to_half_(t.at(src));
      }
    }
  }
  c.b = f32_(ws, mc, nm + ".bias", err);
  if (c.b.empty()) { return false; }
  *out = std::move(c);
  return true;
}

bool
load_norm_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
           MetalViduS3Refiner::Impl::Norm* out, std::string* err)
{
  out->w = f32_(ws, mc, nm + ".weight", err);
  out->b = f32_(ws, mc, nm + ".bias", err);
  return !out->w.empty() && !out->b.empty();
}

// An AdaLN table: modulate_proj(silu(temb[t])) chunked in four -- 1 +
// scale, tanh(gate), 1 + mscale, tanh(mgate) -- f32 [times][4][hidden].
bool
adaln_table_(WeightSet& W, MetalCompute* mc, const std::string& nm, int H,
             const std::vector<std::vector<float>>& stemb,
             std::vector<float>* host, SharedBuffer* gpu, std::string* err)
{
  relayvsr::RawTensor w;
  std::vector<float> b;
  if (!relayvsr::read_raw(W, mc, nm + "weight", &w) ||
      !relayvsr::read_f32(W, mc, nm + "bias", &b) || w.shape.size() != 2 ||
      (int)w.shape[0] != 4 * H) {
    if (err != nullptr) {
      *err = fmt("vidu-s3: '{}weight' did not read", nm)();
    }
    return false;
  }
  std::vector<std::vector<float>> y;
  vidu_s3::host_linear(w, b, stemb, &y);
  host->clear();
  for (const auto& r : y) {
    for (int j = 0; j < 4; ++j) {
      for (int c = 0; c < H; ++c) {
        const float v = r[(std::size_t)(j * H + c)];
        host->push_back(j == 0 || j == 2 ? 1.0f + v
                                         : (float)std::tanh((double)v));
      }
    }
  }
  *gpu = relayvsr::upload_f32(mc, *host);
  return !gpu->empty();
}

}  // namespace

bool
vidu_s3::load_int8_linear(WeightSet& ws, MetalCompute* mc,
                          const std::string& nm, bool group_major,
                          Int8Linear* out, std::string* err)
{
  return load_i8_(ws, mc, nm, group_major, out, err);
}

bool
vidu_s3::load_int8_linear_cut(WeightSet& ws, MetalCompute* mc,
                              const std::string& nm, bool group_major,
                              const TpSlice& sl, Int8Linear* out,
                              std::string* err)
{
  return load_i8_cut_(ws, mc, nm, group_major, sl, out, err);
}

std::uint64_t
vidu_s3::int8_linear_cut_bytes(const MetalLlamaWeights& src,
                               const std::string& nm, const TpCut& c)
{
  const auto* wi = src.info(nm + ".weight");
  const auto* si = src.info(nm + ".weight_scale");
  if (wi == nullptr || si == nullptr || wi->shape.size() != 2 ||
      si->shape.size() != 2 || si->shape[1] <= 0) {
    return 0;
  }
  if (!c.active) { return wi->nbytes + si->nbytes; }
  const int n = (int)wi->shape[0], k = (int)wi->shape[1];
  const int g = k / (int)si->shape[1];
  const TpSlice sl = tp_slice(c, tp_role_of(nm), n, k,
                              int8_fc2_group(src, nm));
  return (std::uint64_t)sl.n() * sl.k() +
         (std::uint64_t)sl.n() * (sl.k() / std::max(g, 1)) * 4;
}

int
vidu_s3::int8_fc2_group(const MetalLlamaWeights& src, const std::string& nm)
{
  // fc1 and fc2 cut at fc2's input group: fc2 named off fc1's stem.
  std::string f2 = nm;
  const std::size_t at = f2.rfind("linear_fc1");
  if (at != std::string::npos) { f2.replace(at, 10, "linear_fc2"); }
  const auto* wi = src.info(f2 + ".weight");
  const auto* si = src.info(f2 + ".weight_scale");
  if (wi == nullptr || si == nullptr || wi->shape.size() != 2 ||
      si->shape.size() != 2 || si->shape[1] <= 0) {
    return 64;
  }
  return (int)(wi->shape[1] / si->shape[1]);
}

MetalViduS3Refiner::~MetalViduS3Refiner() = default;

std::unique_ptr<MetalViduS3Refiner>
MetalViduS3Refiner::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                         const Config& cfg, const Options& opt,
                         std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr && err->empty()) { *err = m; }
    return std::unique_ptr<MetalViduS3Refiner>{};
  };
  if (!ws || mc == nullptr) { return fail("vidu-s3: no weights"); }
  std::unique_ptr<MetalViduS3Refiner> m(new MetalViduS3Refiner());
  m->_cfg = cfg;
  m->_opt = opt;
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
  struct Need {
    ComputeFunction* fn;
    const ComputeLibrary* lib;
    const char* name;
  };
  const Need need[] = {
      {&P.i8q, &P.lib_w, "vidu_i8_quant"},
      {&P.i8qgm, &P.lib_w, "vidu_i8_quant_gm"},
      {&P.i8g32, &P.lib_w, "vidu_i8_gemm_m32"},
      {&P.i8g64, &P.lib_w, "vidu_i8_gemm_m64"},
      {&P.conv, &P.lib_w, "vidu_conv_m64"},
      {&P.rms_scale, &P.lib_s, "vidu_rms_scale"},
      {&P.gate_res, &P.lib_s, "vidu_gate_res"},
      {&P.head_prep, &P.lib_s, "vidu_head_prep"},
      {&P.gn_part, &P.lib_s, "vidu_gn_partial"},
      {&P.gn_red, &P.lib_s, "vidu_gn_reduce"},
      {&P.gn_apply, &P.lib_s, "vidu_gn_apply"},
      {&P.shuffle, &P.lib_s, "vidu_pixel_shuffle2"},
      {&P.bilinear, &P.lib_s, "vidu_bilinear2x"},
      {&P.mix, &P.lib_s, "vidu_refine_mix"},
      {&P.out, &P.lib_s, "vidu_refine_out"},
  };
  for (const Need& n : need) {
    *n.fn = n.lib->function(n.name);
    if (!n.fn->valid()) {
      return fail(fmt("vidu-s3: kernel '{}' did not load", n.name)());
    }
  }
  if (!mc->supports_matrix_cores()) {
    m->_opt.matrix_cores = false;
    m->_opt.sage = 0;
  }
  m->_opt.sage = std::clamp(m->_opt.sage, 0, 2);
  // A RANK: its heads and the feed-forward rows that follow them.
  if (opt.tp.active()) {
    std::string te;
    if (cfg.head_dim != 128 ||
        !vidu_s3::cut_of(opt.tp, cfg.heads, false, &m->_cut, &te)) {
      return fail(te.empty() ? "vidu-s3: the refiner's heads are not 128 "
                               "wide: it does not split"
                             : te);
    }
    m->_tp = std::make_unique<vidu_s3::TpLink>(mc);
    if (!m->_tp->valid()) {
      return fail("vidu-s3: the split's exchange kernels did not load");
    }
  }
  if (m->_opt.matrix_cores && std::getenv("VPIPE_VIDU_NO_NAX") == nullptr) {
    P.lib_n = mc->load_library("vidu_w4a8_nax_bf16");
    P.n64 = P.lib_n.function("vidu_i8_nax_m64");
    P.nax = P.n64.valid();
    if (!P.nax) {
      return fail("vidu-s3: the matrix-core W8A8 kernels did not load");
    }
  }
  if (m->_opt.sol.enabled) {
    std::string se;
    m->_sol = MetalSolAttention::load(mc, true, &se);
    if (!m->_sol) {
      return fail("vidu-s3: the refiner's Sol-Attn did not load: " + se);
    }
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
    P.lib_elt = mc->load_library("llm_elementwise_bf16");
    P.transpose = P.lib_elt.function("transpose_abd_f16");
    if (!P.transpose.valid()) {
      return fail("vidu-s3: kernel 'transpose_abd_f16' did not load");
    }
  }
  P.dummy = mc->make_shared_buffer(256);
  P.stream = mc->make_command_stream();
  WeightSet& W = *ws;
  std::string e;
  const int H = cfg.hidden;
  // ---- trunk ------------------------------------------------------------
  P.pe_w = bf16_(W, mc, "patch_embed.0.weight", &e);
  P.pe_b = bf16_(W, mc, "patch_embed.0.bias", &e);
  P.pe_n = f32_(W, mc, "patch_embed.1.weight", &e);
  P.fl_w = bf16_(W, mc, "final_layer.linear.weight", &e);
  P.fl_b = bf16_(W, mc, "final_layer.linear.bias", &e);
  if (cfg.avatar()) {
    P.ae_w = bf16_(W, mc, "a_embed.0.weight", &e);
    P.ae_b = bf16_(W, mc, "a_embed.0.bias", &e);
    P.ae_n = f32_(W, mc, "a_embed.1.weight", &e);
  }
  if (!e.empty()) { return fail(e); }
  // ---- the two times' embeddings and the final scale, on the host -------
  // (dense_refiner.py precompute_adaln: t = 0 and t = 0.5.)
  std::vector<std::vector<float>> temb;
  if (!vidu_s3::timestep_embedding(W, mc, {0.0f, 0.5f}, &temb, &e)) {
    return fail(e);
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
  std::vector<int> layers = opt.layers;
  if (layers.empty()) {
    for (int L = 0; L < cfg.layers; ++L) { layers.push_back(L); }
  }
  const std::vector<std::vector<float>> stemb0 = {stemb[0]};
  for (const int L : layers) {
    if (L < 0 || L >= cfg.layers) {
      return fail(fmt("vidu-s3: no refiner block {}", L)());
    }
    auto B = std::make_unique<Block>();
    B->layer = L;
    const std::string p = fmt("vidu_blocks.{}.", L)();
    const std::string sa = p + "self_attention.";
    if (!adaln_table_(W, mc, p + "x_adamod.modulate_proj.", H, stemb,
                      &B->hx, &B->modx, &e)) {
      return fail(e);
    }
    B->qn = bf16_(W, mc, sa + "q_layernorm.weight", &e);
    B->kn = bf16_(W, mc, sa + "k_layernorm.weight", &e);
    if (!e.empty()) { return fail(e); }
    // A rank's share of each projection (vidu-s3-tp.h), else the whole.
    auto i8 = [&](const std::string& nm, vidu_s3::Int8Linear* l) {
      if (!m->_cut.active) { return load_i8_(W, mc, nm, P.nax, l, &e); }
      const auto* wi = W.src().info(nm + ".weight");
      if (wi == nullptr || wi->shape.size() != 2) {
        e = fmt("vidu-s3: '{}' is not an int8 projection", nm)();
        return false;
      }
      const vidu_s3::TpSlice sl = vidu_s3::tp_slice(
          m->_cut, vidu_s3::tp_role_of(nm), (int)wi->shape[0],
          (int)wi->shape[1], vidu_s3::int8_fc2_group(W.src(), nm));
      return load_i8_cut_(W, mc, nm, P.nax, sl, l, &e);
    };
    if (!i8(sa + "x_qkv", &B->x_qkv) || !i8(sa + "x_proj", &B->x_proj) ||
        !i8(p + "x_mlp.linear_fc1", &B->fc1) ||
        !i8(p + "x_mlp.linear_fc2", &B->fc2)) {
      return fail(e);
    }
    if (cfg.avatar()) {
      if (!adaln_table_(W, mc, p + "a_adamod.modulate_proj.", H, stemb0,
                        &B->ha, &B->moda, &e)) {
        return fail(e);
      }
      B->aqn = bf16_(W, mc, sa + "a_q_layernorm.weight", &e);
      B->akn = bf16_(W, mc, sa + "a_k_layernorm.weight", &e);
      if (!e.empty()) { return fail(e); }
      if (!i8(sa + "a_qkv", &B->a_qkv) || !i8(sa + "a_proj", &B->a_proj) ||
          !i8(p + "a_mlp.linear_fc1", &B->afc1) ||
          !i8(p + "a_mlp.linear_fc2", &B->afc2)) {
        return fail(e);
      }
    }
    // The shapes the forward assumes: q|k|v 3 x the heads' width, the
    // output projection from it, a feed-forward [gate | up] whose half
    // is its fc2's input (a rank's share of each).
    const int HA = (m->_cut.active ? m->_cut.heads() : cfg.heads) * 128;
    auto ffn_ok = [&](const vidu_s3::Int8Linear& f1,
                      const vidu_s3::Int8Linear& f2) {
      return f1.k == H && f2.n == H && f1.n == 2 * f2.k && f2.k > 0 &&
             (m->_cut.active || f2.k == cfg.ffn);
    };
    auto att_ok = [&](const vidu_s3::Int8Linear& q,
                      const vidu_s3::Int8Linear& o) {
      return q.n == 3 * HA && q.k == H && o.n == H && o.k == HA;
    };
    if (!att_ok(B->x_qkv, B->x_proj) || !ffn_ok(B->fc1, B->fc2) ||
        (cfg.avatar() && (!att_ok(B->a_qkv, B->a_proj) ||
                          !ffn_ok(B->afc1, B->afc2)))) {
      return fail(fmt("vidu-s3: refiner block {} is not shaped as its "
                      "config", L)());
    }
    m->_blocks.push_back(std::move(B));
  }
  // ---- the latent upscaler ------------------------------------------------
  const std::string u = "upscaler.";
  if (!load_conv_(W, mc, u + "initial_conv", &P.c_in, &e) ||
      !load_norm_(W, mc, u + "initial_norm", &P.n_in, &e) ||
      !load_conv_(W, mc, u + "upsampler.conv", &P.c_up, &e) ||
      !load_conv_(W, mc, u + "final_conv", &P.c_out, &e)) {
    return fail(e.empty() ? "vidu-s3: the upscaler did not read" : e);
  }
  for (const char* s : {"res_blocks", "post_upsample_res_blocks"}) {
    auto& v = std::strcmp(s, "res_blocks") == 0 ? P.pre : P.post;
    for (int i = 0; i < cfg.up_blocks; ++i) {
      Impl::UBlock b;
      const std::string n = fmt("{}{}.{}.", u, s, i)();
      if (!load_conv_(W, mc, n + "conv1", &b.c1, &e) ||
          !load_conv_(W, mc, n + "conv2", &b.c2, &e) ||
          !load_norm_(W, mc, n + "norm1", &b.n1, &e) ||
          !load_norm_(W, mc, n + "norm2", &b.n2, &e)) {
        return fail(e.empty() ? "vidu-s3: the upscaler did not read" : e);
      }
      v.push_back(std::move(b));
    }
  }
  const int C = cfg.up_ch;
  if (P.c_in.cin != cfg.video_ch || P.c_in.cout != C || P.c_in.kt != 3 ||
      P.c_up.cin != C || P.c_up.cout != 4 * C || P.c_up.kt != 1 ||
      P.c_out.cin != C || P.c_out.cout != cfg.video_ch) {
    return fail("vidu-s3: the upscaler is not shaped as its config");
  }
  return m;
}

std::vector<float>
MetalViduS3Refiner::mod_table(int block, char stream) const
{
  if (block < 0 || block >= (int)_blocks.size()) { return {}; }
  return stream == 'a' ? _blocks[(std::size_t)block]->ha
                       : _blocks[(std::size_t)block]->hx;
}

std::vector<float>
MetalViduS3Refiner::final_scale() const
{
  return _p->hfscale;
}

std::uint64_t
MetalViduS3Refiner::weight_bytes(const std::string& dir, const Config& cfg,
                                 const vidu_s3::TpCut& cut)
{
  auto o = MetalLlamaWeights::open_model(dir);
  if (!o) { return 0; }
  const MetalLlamaWeights& src = *o;
  const std::uint64_t H = (std::uint64_t)cfg.hidden;
  auto ends = [](const std::string& n, const char* x) {
    const std::size_t k = std::strlen(x);
    return n.size() >= k && n.compare(n.size() - k, k, x) == 0;
  };
  auto numel = [](const MetalLlamaWeights::TensorInfo& ti) {
    std::uint64_t v = 1;
    for (const auto d : ti.shape) { v *= (std::uint64_t)d; }
    return v;
  };
  std::uint64_t t = 0;
  for (const std::string& n : src.tensor_names()) {
    const auto* ti = src.info(n);
    if (ti == nullptr) { continue; }
    // A block's W8A8 projection: its share (counted at its weight).
    if (n.rfind("vidu_blocks.", 0) == 0 && ti->dtype == "I8" &&
        ends(n, ".weight")) {
      t += vidu_s3::int8_linear_cut_bytes(
          src, n.substr(0, n.size() - 7), cut);
      continue;
    }
    if (n.rfind("vidu_blocks.", 0) == 0 && ends(n, ".weight_scale")) {
      continue;
    }
    // The AdaLN tables (4 vectors of H a time, f32: the video's at two
    // times, the audio's at one) and the final scale (two); what the
    // load consumes on the host.
    if (ends(n, "_adamod.modulate_proj.weight")) {
      const bool audio = n.find(".a_adamod.") != std::string::npos;
      t += (audio ? 1 : 2) * 4 * H * 4;
      continue;
    }
    if (n == "final_layer.adaln_modulation.1.weight") {
      t += 2 * H * 4;
      continue;
    }
    if (n.find("_adamod.") != std::string::npos ||
        n.find("adaln_modulation") != std::string::npos ||
        n.rfind("timestep_embed", 0) == 0 ||
        n.rfind("t_embedder", 0) == 0) {
      continue;
    }
    // The upscaler: a 3x3 convolution's weight half [cout, kp] (kp the
    // taps x cin to whole 64s), every other tensor of it f32.
    if (n.rfind("upscaler.", 0) == 0) {
      if (ends(n, ".weight") && (ti->shape.size() == 5 ||
                                 ti->shape.size() == 4)) {
        const std::uint64_t taps =
            ti->shape.size() == 5 ? 27 : 9;
        const std::uint64_t kp =
            (taps * (std::uint64_t)ti->shape[1] + 63) / 64 * 64;
        t += (std::uint64_t)ti->shape[0] * kp * 2;
      } else {
        t += numel(*ti) * 4;
      }
      continue;
    }
    // The embeddings' norms (f32), the rest bf16 as stored.
    if (n == "patch_embed.1.weight" || n == "a_embed.1.weight") {
      t += numel(*ti) * 4;
      continue;
    }
    t += ti->nbytes;
  }
  return t;
}

std::uint64_t
MetalViduS3Refiner::resident_bytes() const
{
  const Impl& P = *_p;
  std::uint64_t b = 0;
  for (const SharedBuffer* s :
       {&P.pe_w, &P.pe_b, &P.pe_n, &P.ae_w, &P.ae_b, &P.ae_n, &P.fl_w,
        &P.fl_b, &P.fscale}) {
    b += s->byte_size();
  }
  for (const auto& Bp : _blocks) {
    const Block& B = *Bp;
    for (const SharedBuffer* s :
         {&B.modx, &B.moda, &B.qn, &B.kn, &B.aqn, &B.akn}) {
      b += s->byte_size();
    }
    for (const vidu_s3::Int8Linear* w :
         {&B.x_qkv, &B.x_proj, &B.fc1, &B.fc2, &B.a_qkv, &B.a_proj,
          &B.afc1, &B.afc2}) {
      b += w->bytes();
    }
  }
  auto conv = [&](const Impl::Conv& c) {
    b += c.w.byte_size() + c.b.byte_size();
  };
  auto norm = [&](const Impl::Norm& n) {
    b += n.w.byte_size() + n.b.byte_size();
  };
  conv(P.c_in);
  conv(P.c_up);
  conv(P.c_out);
  norm(P.n_in);
  for (const auto* v : {&P.pre, &P.post}) {
    for (const auto& ub : *v) {
      conv(ub.c1);
      conv(ub.c2);
      norm(ub.n1);
      norm(ub.n2);
    }
  }
  return b;
}

std::uint64_t
MetalViduS3Refiner::scratch_bytes() const
{
  std::uint64_t b = 0;
  for (const SharedBuffer& s : _p->scratch) { b += s.byte_size(); }
  if (_tp) { b += _tp->held(); }
  return b;
}

// ---- the latent upscaler --------------------------------------------------

namespace {

// [C, T, h, w] -> channel-last [T * h * w, C] f32.
void
to_rows_(const float* src, int C, int n, float* dst)
{
  for (int c = 0; c < C; ++c) {
    const float* s = src + (std::size_t)c * n;
    for (int i = 0; i < n; ++i) { dst[(std::size_t)i * C + c] = s[i]; }
  }
}

void
from_rows_(const float* src, int C, int n, std::vector<float>* dst)
{
  dst->assign((std::size_t)C * n, 0.0f);
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < C; ++c) {
      (*dst)[(std::size_t)c * n + i] = src[(std::size_t)i * C + c];
    }
  }
}

}  // namespace

bool
MetalViduS3Refiner::upscale(const float* lr, int T, int h, int w,
                            std::vector<float>* out, std::string* err)
{
  if (!run_upscaler_(lr, T, h, w, err)) { return false; }
  const int n = T * 4 * h * w;
  if (out != nullptr) {
    from_rows_((const float*)_p->scratch[kUp].contents(), _cfg.video_ch, n,
               out);
  }
  return true;
}

bool
MetalViduS3Refiner::run_upscaler_(const float* lr, int T, int h, int w,
                                  std::string* err)
{
  Impl& P = *_p;
  const int Cv = _cfg.video_ch, C = _cfg.up_ch;
  if (lr == nullptr || T <= 0 || h <= 0 || w <= 0) {
    if (err != nullptr) { *err = "vidu-s3: no latents to upscale"; }
    return false;
  }
  const int nl = T * h * w, nh = 4 * nl;
  SharedBuffer& x0 = P.buf(kU0, (std::size_t)nl * Cv * 4);
  to_rows_(lr, Cv, nl, (float*)x0.contents());
  SharedBuffer& UA = P.buf(kUA, (std::size_t)nh * C * 4);
  SharedBuffer& UB = P.buf(kUB, (std::size_t)nh * C * 4);
  SharedBuffer& UC = P.buf(kUC, (std::size_t)nh * C * 4);
  SharedBuffer& UD = P.buf(kUD, (std::size_t)nl * 4 * C * 4);
  SharedBuffer& Sk = P.buf(kUSk, (std::size_t)nh * Cv * 4);
  SharedBuffer& Up = P.buf(kUp, (std::size_t)nh * Cv * 4);
  const int nchunk = (nh + kGnChunk - 1) / kGnChunk;
  SharedBuffer& Part = P.buf(kPart, (std::size_t)nchunk * C * 4);
  SharedBuffer& Mean = P.buf(kMean, kGnGroups * 4);
  SharedBuffer& Rstd = P.buf(kRstd, kGnGroups * 4);
  const SharedBuffer& D = P.dummy;

  _flops.begin();
  ComputeEncoder enc = P.stream.begin_compute();
  static const char* const kUName[1] = {"upscaler"};
  vidu_s3::SectionProfile prof(kUName, 1);
  prof.start(_flops);
  auto conv = [&](const Impl::Conv& c, const SharedBuffer& x,
                  const SharedBuffer& y, int t, int hh, int ww,
                  const SharedBuffer* add) {
    ConvP cp{t, hh, ww, c.cin, c.cout, c.kt, c.kt * 9 * c.cin, c.kp,
             t * hh * ww, add != nullptr ? 1 : 0};
    // Its LIVE temporal taps (zero frames past either end are not work):
    // a 3-tap conv over t frames reads 3t - 2 of them, 1 alone.
    const long long live = c.kt == 3 ? (t > 1 ? 3LL * t - 2 : 1) : t;
    _flops.gemm(live * hh * ww, c.cout, 9LL * c.cin);
    enc.set_function(P.conv);
    enc.set_buffer(0, x);
    enc.set_buffer(1, c.w);
    enc.set_buffer(2, c.b);
    enc.set_buffer(3, add != nullptr ? *add : D);
    enc.set_buffer(4, y);
    enc.set_constant(5, cp);
    enc.dispatch({(unsigned)((c.cout + 63) / 64) * 128u,
                  (unsigned)((cp.m + 63) / 64), 1},
                 {128, 1, 1});
  };
  // y = silu(gn(x)) or, with `res`, silu(res + gn(x)).
  auto gn = [&](const Impl::Norm& nm, const SharedBuffer& x, int rows,
                const SharedBuffer* res, const SharedBuffer& y) {
    const int nc = (rows + kGnChunk - 1) / kGnChunk;
    for (int mode = 0; mode < 2; ++mode) {
      const GnP gp{rows, C, kGnGroups, kGnChunk, nc, mode, 1.0e-5f};
      enc.set_function(P.gn_part);
      enc.set_buffer(0, x);
      enc.set_buffer(1, Mean);
      enc.set_buffer(2, Part);
      enc.set_constant(3, gp);
      enc.dispatch({(unsigned)nc * 256u, 1, 1}, {256, 1, 1});
      enc.set_function(P.gn_red);
      enc.set_buffer(0, Part);
      enc.set_buffer(1, mode == 0 ? Mean : Rstd);
      enc.set_constant(2, gp);
      enc.dispatch({(unsigned)kGnGroups * 256u, 1, 1}, {256, 1, 1});
    }
    const GnP gp{rows, C, kGnGroups, kGnChunk, nc, res != nullptr ? 1 : 0,
                 1.0e-5f};
    enc.set_function(P.gn_apply);
    enc.set_buffer(0, x);
    enc.set_buffer(1, Mean);
    enc.set_buffer(2, Rstd);
    enc.set_buffer(3, nm.w);
    enc.set_buffer(4, nm.b);
    enc.set_buffer(5, res != nullptr ? *res : D);
    enc.set_buffer(6, y);
    enc.set_constant(7, gp);
    enc.dispatch({(unsigned)rows * (unsigned)C, 1, 1}, {256, 1, 1});
  };
  auto block = [&](const Impl::UBlock& b, int t, int hh, int ww) {
    const int rows = t * hh * ww;
    conv(b.c1, UA, UB, t, hh, ww, nullptr);
    gn(b.n1, UB, rows, nullptr, UB);
    conv(b.c2, UB, UC, t, hh, ww, nullptr);
    gn(b.n2, UC, rows, &UA, UA);
  };
  conv(P.c_in, x0, UA, T, h, w, nullptr);
  gn(P.n_in, UA, nl, nullptr, UA);
  for (const auto& b : P.pre) { block(b, T, h, w); }
  conv(P.c_up, UA, UD, T, h, w, nullptr);
  {
    const MapP mp{T, h, w, C};
    enc.set_function(P.shuffle);
    enc.set_buffer(0, UD);
    enc.set_buffer(1, UA);
    enc.set_constant(2, mp);
    enc.dispatch({(unsigned)nh * (unsigned)C, 1, 1}, {256, 1, 1});
  }
  for (const auto& b : P.post) { block(b, T, 2 * h, 2 * w); }
  {
    const MapP mp{T, h, w, Cv};
    enc.set_function(P.bilinear);
    enc.set_buffer(0, x0);
    enc.set_buffer(1, Sk);
    enc.set_constant(2, mp);
    enc.dispatch({(unsigned)nh * (unsigned)Cv, 1, 1}, {256, 1, 1});
  }
  conv(P.c_out, UA, Up, T, 2 * h, 2 * w, &Sk);
  prof.mark(0, enc, P.stream, _flops);
  enc.end();
  _flops.flush(P.stream);
  if (vidu_s3::SectionProfile::on()) {
    std::fprintf(stderr, "%s\n",
                 prof.line(fmt("vidu-s3 upscaler profile: {} x {} x {}",
                               T, h, w)()).c_str());
  }
  std::string ge;
  if (!P.stream.commit().wait_ok(&ge)) {
    if (err != nullptr) {
      *err = fmt("vidu-s3: the upscaler failed: {}", ge)();
    }
    return false;
  }
  return true;
}

// ---- the DiT --------------------------------------------------------------

bool
MetalViduS3Refiner::transformer_(const Rows& r, std::string* err)
{
  Impl& P = *_p;
  relayvsr::Ops& ops = *_ops;
  const Config& cfg = _cfg;
  // A RANK (Options::tp) runs its heads and its feed-forward rows over
  // every row; the output projections' and fc2's partials are summed
  // with the others' before the gated residual reads them.
  const bool tp = _cut.active;
  const int H = cfg.hidden, NH = tp ? _cut.heads() : cfg.heads;
  const int HA = NH * 128;
  // The feed-forward's hidden rows (a rank's share, the widest).
  int F = tp ? 0 : cfg.ffn;
  if (tp) {
    for (const auto& Bp : _blocks) {
      F = std::max({F, Bp->fc2.k, Bp->afc2.k});
    }
  }
  const int N = r.N(), A = cfg.avatar() ? r.A : 0;
  const int M = std::max(N, A), L = N + A;
  const std::size_t row_b = (std::size_t)H * 2;
  const std::size_t arow_b = (std::size_t)HA * 2;
  if (cfg.avatar() && (A <= 0 || r.audio == nullptr)) {
    if (err != nullptr) { *err = "vidu-s3: the avatar refiner needs audio"; }
    return false;
  }
  if (tp) {
    if (!_tp || !_tp->open()) {
      if (err != nullptr) {
        *err = "vidu-s3: a rank's refine needs its clip's channel "
               "(begin_tp_generation)";
      }
      return false;
    }
    if (!_tp->agree(_cut, _ws->src(), err)) { return false; }
  }
  // Rotary tables: the video's (t, y, x) over the refined grid, the
  // audio's token positions at 1 / rope_interpolate_factor.
  {
    std::vector<float> pos;
    pos.reserve((std::size_t)N * 3);
    for (int t = 0; t < r.T; ++t) {
      for (int y = 0; y < r.H; ++y) {
        for (int x = 0; x < r.W; ++x) {
          pos.push_back((float)t);
          pos.push_back((float)y);
          pos.push_back((float)x);
        }
      }
    }
    std::vector<float> cs, sn;
    vidu_s3::rope_angles(pos, 3, {32, 48, 48}, &cs, &sn);
    std::memcpy(P.buf(kVC, cs.size() * 4).contents(), cs.data(),
                cs.size() * 4);
    std::memcpy(P.buf(kVS, sn.size() * 4).contents(), sn.data(),
                sn.size() * 4);
    if (A > 0) {
      const float inv = (float)(1.0 / cfg.rope_interp);
      std::vector<float> ap((std::size_t)A);
      for (int i = 0; i < A; ++i) { ap[(std::size_t)i] = (float)i * inv; }
      vidu_s3::rope_angles(ap, 1, {kAudioWidth}, &cs, &sn);
      std::memcpy(P.buf(kAC, cs.size() * 4).contents(), cs.data(),
                  cs.size() * 4);
      std::memcpy(P.buf(kAS, sn.size() * 4).contents(), sn.data(),
                  sn.size() * 4);
      // The audio [dac, A] token-major in bf16, as the release reads it.
      auto* ta = (std::uint16_t*)P.buf(kTa, (std::size_t)A * cfg.dac_ch * 2)
                     .contents();
      for (int c = 0; c < cfg.dac_ch; ++c) {
        for (int i = 0; i < A; ++i) {
          ta[(std::size_t)i * cfg.dac_ch + c] = relayvsr::to_bf16(
              r.audio[(std::size_t)c * A + i]);
        }
      }
    }
  }
  int max_k = std::max(H, F), max_g = std::max(H, F) / 64;
  SharedBuffer& X = P.buf(kX, (std::size_t)N * row_b);
  SharedBuffer& Aud = P.buf(kA, (std::size_t)std::max(A, 1) * row_b);
  SharedBuffer& Tin = P.buf(kTin, (std::size_t)M * row_b);
  SharedBuffer& Qkv = P.buf(kQkv, (std::size_t)M * 3 * arow_b);
  SharedBuffer& Q = P.buf(kQ, (std::size_t)L * arow_b);
  SharedBuffer& K = P.buf(kK, (std::size_t)L * arow_b);
  SharedBuffer& V = P.buf(kV, (std::size_t)L * arow_b);
  SharedBuffer& Att = P.buf(kAtt, (std::size_t)L * arow_b);
  SharedBuffer& Po = P.buf(kPo, (std::size_t)M * row_b);
  SharedBuffer& F1 = P.buf(kF1, (std::size_t)M * 2 * F * 2);
  SharedBuffer& Fo = P.buf(kFo, (std::size_t)M * row_b);
  SharedBuffer& Q8 = P.buf(kQ8, (std::size_t)M * max_k);
  SharedBuffer& Qs = P.buf(kQs, (std::size_t)M * max_g * 4);
  SharedBuffer& Tok = P.scratch[kTok];
  SharedBuffer& Vel = P.buf(kVel, (std::size_t)N * cfg.video_ch * 2);
  const SharedBuffer& D = P.dummy;
  // Rows from the selector's frame on take the t = 0.5 tables.
  const int sel_row0 = std::clamp(r.sel, 0, r.T) * r.H * r.W;

  _flops.begin();
  ComputeEncoder enc = P.stream.begin_compute();
  // VPIPE_VIDU_PROFILE (vidu-s3-profile.h): a commit and wait a section.
  enum { kSEmbed, kSNorm, kSHeads, kSQuant, kSQkv, kSProj, kSFc1, kSFc2,
         kSAttn, kSAudio, kSN };
  static const char* const kSName[kSN] = {
      "embed+head", "norms", "heads", "quant", "gemm-qkv", "gemm-proj",
      "gemm-fc1", "gemm-fc2", "attention", "gemm-audio"};
  vidu_s3::SectionProfile prof(kSName, kSN);
  prof.start(_flops);
  auto mark = [&](int b) { prof.mark(b, enc, P.stream, _flops); };
  auto rms_scale = [&](const SharedBuffer& x, std::size_t x_off,
                       const SharedBuffer& s, std::size_t s_off, int rows,
                       const SharedBuffer& y, int sel0, long s_ld) {
    if (rows <= 0) { return; }
    RowP rp{rows, H, H, H};
    rp.sel_row0 = sel0;
    rp.s_ld = s_ld;
    enc.set_function(P.rms_scale);
    enc.set_buffer(0, x, x_off);
    enc.set_buffer(1, s, s_off);
    enc.set_buffer(2, y);
    enc.set_constant(3, rp);
    enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
    mark(kSNorm);
  };
  auto gate_res = [&](const SharedBuffer& x, const SharedBuffer& v,
                      const SharedBuffer& g, std::size_t g_off, int rows,
                      int sel0, long s_ld) {
    if (rows <= 0) { return; }
    RowP rp{rows, H, H, H};
    rp.sel_row0 = sel0;
    rp.s_ld = s_ld;
    enc.set_function(P.gate_res);
    enc.set_buffer(0, x);
    enc.set_buffer(1, v);
    enc.set_buffer(2, g, g_off);
    enc.set_constant(3, rp);
    enc.dispatch({(unsigned)rows * 256u, 1, 1}, {256, 1, 1});
    mark(kSNorm);
  };
  // q / k (normed, rotated) or v (copied) of a fused qkv [rows, 3H]
  // (heads of [q | k | v]) into [*, H] from row `row0` -- or, with
  // `hm_rows`, HEAD-MAJOR into [heads, hm_rows, 128] from row `row0`
  // of each head.
  auto head = [&](int slot, int rows, const SharedBuffer* norm, bool video,
                  const SharedBuffer& dst, int row0, int hm_rows = 0) {
    if (rows <= 0) { return; }
    HeadP hp{};
    hp.rows = rows;
    hp.heads = NH;
    hp.src_ld = 3L * HA;
    hp.src_hs = 3 * cfg.head_dim;
    hp.src_off = slot;
    hp.dst_ld = hm_rows > 0 ? 128 : HA;
    hp.dst_hs = hm_rows > 0 ? hm_rows * 128 : 0;
    hp.norm = norm != nullptr ? 1 : 0;
    const SharedBuffer* tc = &D;
    const SharedBuffer* ts = &D;
    if (norm != nullptr && video) {
      hp.naxes = 3;
      for (int i = 0; i < 3; ++i) { hp.aw[i] = kVideoWidths[i]; }
      hp.tab_ld = kVideoCols;
      tc = &P.scratch[kVC];
      ts = &P.scratch[kVS];
    } else if (norm != nullptr) {
      hp.naxes = 1;
      hp.aw[0] = kAudioWidth;
      hp.tab_ld = kAudioCols;
      tc = &P.scratch[kAC];
      ts = &P.scratch[kAS];
    }
    hp.style = 0;
    enc.set_function(P.head_prep);
    enc.set_buffer(0, Qkv);
    enc.set_buffer(1, norm != nullptr ? *norm : D);
    enc.set_buffer(2, *tc);
    enc.set_buffer(3, *ts);
    enc.set_buffer(4, D);
    enc.set_buffer(5, D);
    enc.set_buffer(6, dst, (std::size_t)row0 *
                               (hm_rows > 0 ? (std::size_t)256 : arow_b));
    enc.set_constant(7, hp);
    enc.dispatch({32u * (unsigned)NH, (unsigned)rows, 1}, {128, 1, 1});
    mark(kSHeads);
  };
  // The W8A8 GEMM of quantized rows (Q8 / Qs) into y.
  auto i8_gemm = [&](const vidu_s3::Int8Linear& p, int rows,
                     const SharedBuffer& y, std::size_t y_off) {
    const I8GemmP gp{rows, p.n, p.k, p.g, (long)p.n};
    _flops.gemm(rows, p.n, p.k);
    if (P.nax) {
      // The matrix-core twin over group-major scales (its comment has
      // the measurements).
      ++P.nax_gemms;
      enc.set_function(P.n64);
      enc.set_buffer(0, Q8);
      enc.set_buffer(1, Qs);
      enc.set_buffer(2, p.w);
      enc.set_buffer(3, p.ws);
      enc.set_buffer(4, y, y_off);
      enc.set_constant(5, gp);
      enc.dispatch({(unsigned)((p.n + 63) / 64) * 128u,
                    (unsigned)((rows + 63) / 64), 1},
                   {128, 1, 1});
      mark(rows < 1024 ? kSAudio
           : p.n == 3 * HA ? kSQkv : p.k == HA && p.n == H ? kSProj
           : p.k == H ? kSFc1 : kSFc2);
      return;
    }
    const int bm = rows >= 128 ? 64 : 32;
    enc.set_function(bm == 64 ? P.i8g64 : P.i8g32);
    enc.set_buffer(0, Q8);
    enc.set_buffer(1, Qs);
    enc.set_buffer(2, p.w);
    enc.set_buffer(3, p.ws);
    enc.set_buffer(4, y, y_off);
    enc.set_constant(5, gp);
    enc.dispatch({(unsigned)((p.n + 63) / 64) * 128u,
                  (unsigned)((rows + bm - 1) / bm), 1},
                 {128, 1, 1});
  };
  auto i8_quant = [&](const SharedBuffer& x, std::size_t x_off, int rows,
                      int k, int g, long ldx, int swiglu, int f) {
    const I8QuantP qp{rows, k, g, ldx, swiglu, f};
    // Group-major scales for the matrix-core GEMM.
    enc.set_function(P.nax ? P.i8qgm : P.i8q);
    enc.set_buffer(0, x, x_off);
    enc.set_buffer(1, Q8);
    enc.set_buffer(2, Qs);
    enc.set_constant(3, qp);
    const int ng = k / g;
    enc.dispatch({(unsigned)((ng + 7) / 8) * 256u, (unsigned)rows, 1},
                 {256, 1, 1});
    mark(kSQuant);
  };
  auto i8 = [&](const vidu_s3::Int8Linear& p, const SharedBuffer& x,
                std::size_t x_off, int rows, const SharedBuffer& y) {
    if (rows <= 0) { return; }
    i8_quant(x, x_off, rows, p.k, p.g, p.k, 0, 0);
    i8_gemm(p, rows, y, 0);
  };
  auto swiglu = [&](const vidu_s3::Int8Linear& f1,
                    const vidu_s3::Int8Linear& f2, const SharedBuffer& x,
                    int rows, const SharedBuffer& y) {
    if (rows <= 0) { return; }
    i8(f1, x, 0, rows, F1);
    i8_quant(F1, 0, rows, f2.k, f2.g, 2L * f2.k, 1, f2.k);
    i8_gemm(f2, rows, y, 0);
  };
  // A projection's output where it is a partial (a rank): written into
  // the exchange's buffer, then summed with the others' into y.
  std::string tp_err;
  auto summed = [&](int rows, const SharedBuffer& y,
                    const std::function<void(const SharedBuffer&)>& run) {
    if (rows <= 0) { return true; }
    if (!tp) {
      run(y);
      return true;
    }
    const std::size_t bytes = (std::size_t)rows * row_b;
    const SharedBuffer* part = _tp->partial(bytes);
    if (part == nullptr) {
      tp_err = "vidu-s3: no room for a rank's partial";
      return false;
    }
    run(*part);
    return _tp->reduce(enc, P.stream, _flops, y, 0,
                       (std::size_t)rows * H, &tp_err);
  };

  // ---- Sol-Attn -----------------------------------------------------------
  // The video's queries HEAD-MAJOR [heads, N, 128] in Q, the audio's
  // token-major after them; the keys and values head-major [heads, L,
  // 128], the audio's ahead of the video's -- so that the exact sink is
  // one run from key 0: the audio, and with sol_exact_reference the
  // window's clean frames after it.
  const bool solm = _sol != nullptr;
  const int sol_kb = solm ? _opt.sol.key_block : sol::kBlock;
  auto sol_takes = [&](const Block& B) {
    return solm && B.layer >= _opt.sol.dense_layers &&
           (L + sol_kb - 1) / sol_kb >= 16;
  };
  const relayvsr::Ops::CrossLayout qv_lay{N, L, 0};
  const relayvsr::Ops::CrossLayout qa_lay{0, L, 0};
  std::string sol_err;
  if (solm) {
    _sol->reset_counts();
    _sol_flops.begin();
    // The q|k|v and hidden slots are dead over the attention.
    _sol->set_arena(Qkv, F1);
  }
  // The video's queries over every key: the history-free window routed
  // (its own blocks exact by the local band, the queries at key position
  // A), the sink exact; Sage's int8 on the exact half where the dense
  // call would take it. Into Po head-major, then turned into Att.
  auto sol_attention = [&]() -> bool {
    sol::Config sc = _opt.sol;
    sc.sink_start = 0;
    sc.sink_tokens = A + (_opt.sol_exact_reference ? sel_row0 : 0);
    const int sg = _opt.sage;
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
      const MetalSageAttention::Operand ko{&K, 0, 128, L * 128};
      const MetalSageAttention::Operand vo{&V, 0, 128, L * 128};
      std::string serr;
      sage_ok = s8->prepare(enc, qo, ko, NH, NH, N, L, 128,
                            _sol->query_block(), _sol->key_block_unit(), c,
                            &serr, c.pv8 ? &vo : nullptr) &&
                s8->pv8_for(c) == s8->pv8_ready();
    }
    _sol->set_sage(sage_ok ? s8 : nullptr);
    const MetalSolAttention::Band band{N, L, N, L, A, 0};
    if (!_sol->encode(enc, Q, K, V, Po, NH, NH, band, 128,
                      1.0f / std::sqrt(128.0f), sc, &sol_err)) {
      return false;
    }
    _flops.add(_sol_flops.routed(
        attention_flops(NH, (long long)N * L, 128), _sol->total_blocks()));
    ++_sol_stats.calls;
    if (_sol->sage_engaged()) { ++_sol_stats.sage; }
    _sol_stats.total += _sol->total_blocks();
    if (sc.sink_tokens > 0) {
      const long long bq = _sol->query_block(), bk = _sol->key_block_unit();
      const long long last = ((long long)sc.sink_tokens + bk - 1) / bk;
      _sol_stats.sink +=
          (long long)NH * (((long long)N + bq - 1) / bq) * last;
    }
    enc.set_function(P.transpose);
    enc.set_buffer(0, Po);
    enc.set_buffer(1, Att);
    enc.set_constant(2, NH);
    enc.set_constant(3, N);
    enc.set_constant(4, 128);
    enc.dispatch({128u, (unsigned)N, (unsigned)NH}, {128, 1, 1});
    return true;
  };

  // ---- embeddings ---------------------------------------------------------
  ops.gemm(enc, Tok, 0, P.pe_w, &P.pe_b, Tin, 0, N, H, cfg.video_ch);
  rms_scale(Tin, 0, P.pe_n, 0, N, X, 0, 0);
  if (A > 0) {
    ops.gemm(enc, P.scratch[kTa], 0, P.ae_w, &P.ae_b, Tin, 0, A, H,
             cfg.dac_ch);
    rms_scale(Tin, 0, P.ae_n, 0, A, Aud, 0, 0);
  }
  mark(kSEmbed);
  // ---- blocks -------------------------------------------------------------
  const long mx = 4L * H;   // the t = 0.5 table, floats past t = 0's
  auto mod = [&](int j) { return (std::size_t)j * H * 4; };
  for (const auto& Bp : _blocks) {
    _flops.flush(P.stream);   // the block before, on the buffer open now
    const Block& B = *Bp;
    rms_scale(X, 0, B.modx, mod(0), N, Tin, sel_row0, mx);
    i8(B.x_qkv, Tin, 0, N, Qkv);
    if (solm) {
      head(0, N, &B.qn, true, Q, 0, N);
      head(128, N, &B.kn, true, K, A, L);
      head(256, N, nullptr, true, V, A, L);
    } else {
      head(0, N, &B.qn, true, Q, 0);
      head(128, N, &B.kn, true, K, 0);
      head(256, N, nullptr, true, V, 0);
    }
    if (A > 0) {
      rms_scale(Aud, 0, B.moda, mod(0), A, Tin, 0, 0);
      i8(B.a_qkv, Tin, 0, A, Qkv);
      head(0, A, &B.aqn, false, Q, N);
      if (solm) {
        head(128, A, &B.akn, false, K, 0, L);
        head(256, A, nullptr, false, V, 0, L);
      } else {
        head(128, A, &B.akn, false, K, N);
        head(256, A, nullptr, false, V, N);
      }
    }
    if (!solm) {
      ops.cross_attention(enc, Q, L, K, V, L, Att, NH, _opt.sage);
    } else {
      if (sol_takes(B)) {
        if (!sol_attention()) {
          enc.end();
          (void)P.stream.commit().wait_ok(nullptr);
          if (err != nullptr) {
            *err = "vidu-s3: the refiner's Sol-Attn: " + sol_err;
          }
          return false;
        }
      } else {
        ops.cross_attention(enc, Q, N, K, V, L, Att, NH, _opt.sage, 0, 0,
                            0, &qv_lay);
      }
      // The audio's queries (token-major, after the video's) over every
      // key, dense.
      if (A > 0) {
        ops.cross_attention(enc, Q, A, K, V, L, Att, NH, _opt.sage,
                            (std::size_t)N * arow_b, 0,
                            (std::size_t)N * arow_b, &qa_lay);
      }
    }
    mark(kSAttn);
    // A failed exchange: what is encoded drained, the error said.
    auto tp_fail = [&]() {
      enc.end();
      (void)P.stream.commit().wait_ok(nullptr);
      if (err != nullptr) { *err = tp_err; }
      return false;
    };
    if (!summed(N, Po, [&](const SharedBuffer& y) {
          i8(B.x_proj, Att, 0, N, y);
        })) {
      return tp_fail();
    }
    gate_res(X, Po, B.modx, mod(1), N, sel_row0, mx);
    rms_scale(X, 0, B.modx, mod(2), N, Tin, sel_row0, mx);
    if (!summed(N, Fo, [&](const SharedBuffer& y) {
          swiglu(B.fc1, B.fc2, Tin, N, y);
        })) {
      return tp_fail();
    }
    gate_res(X, Fo, B.modx, mod(3), N, sel_row0, mx);
    if (A > 0) {
      if (!summed(A, Po, [&](const SharedBuffer& y) {
            i8(B.a_proj, Att, (std::size_t)N * arow_b, A, y);
          })) {
        return tp_fail();
      }
      gate_res(Aud, Po, B.moda, mod(1), A, 0, 0);
      rms_scale(Aud, 0, B.moda, mod(2), A, Tin, 0, 0);
      if (!summed(A, Fo, [&](const SharedBuffer& y) {
            swiglu(B.afc1, B.afc2, Tin, A, y);
          })) {
        return tp_fail();
      }
      gate_res(Aud, Fo, B.moda, mod(3), A, 0, 0);
    }
  }
  // ---- the head -----------------------------------------------------------
  rms_scale(X, 0, P.fscale, 0, N, Tin, sel_row0, H);
  ops.gemm(enc, Tin, 0, P.fl_w, &P.fl_b, Vel, 0, N, cfg.video_ch, H);
  mark(kSEmbed);
  enc.end();
  _flops.flush(P.stream);
  if (vidu_s3::SectionProfile::on()) {
    std::fprintf(stderr, "%s\n",
                 prof.line(fmt("vidu-s3 refiner profile: N {} keys {}",
                               N, L)()).c_str());
  }
  std::string ge;
  if (!P.stream.commit().wait_ok(&ge)) {
    if (err != nullptr) {
      *err = fmt("vidu-s3: the refiner's forward failed: {}", ge)();
    }
    return false;
  }
  // Sol's kept blocks, read once the GPU is done: the FLOP meter's ratio
  // (its first forward credited here) and the seam's count.
  if (_sol) {
    const long long kept = _sol->exact_blocks();
    _sol_late += _sol_flops.finish(kept);
    _sol_stats.kept += kept;
  }
  return true;
}

// ---- a step ---------------------------------------------------------------

bool
MetalViduS3Refiner::velocity(const float* state, int T, int H, int W,
                             const float* audio, int audio_tokens, int sel,
                             std::vector<float>* vel, std::string* err)
{
  Impl& P = *_p;
  const int Cv = _cfg.video_ch, n = T * H * W;
  if (state == nullptr || n <= 0) {
    if (err != nullptr) { *err = "vidu-s3: no state to refine"; }
    return false;
  }
  SharedBuffer& In = P.buf(kIn, (std::size_t)n * Cv * 4);
  to_rows_(state, Cv, n, (float*)In.contents());
  SharedBuffer& St = P.buf(kState, (std::size_t)n * Cv * 4);
  SharedBuffer& Tok = P.buf(kTok, (std::size_t)n * Cv * 2);
  {
    // The state as the transformer reads it: every row "the reference".
    ComputeEncoder enc = P.stream.begin_compute();
    const MixP mp{n, Cv, n};
    enc.set_function(P.mix);
    enc.set_buffer(0, In);
    enc.set_buffer(1, In);
    enc.set_buffer(2, P.dummy);
    enc.set_buffer(3, St);
    enc.set_buffer(4, Tok);
    enc.set_constant(5, mp);
    enc.dispatch({(unsigned)n * (unsigned)Cv, 1, 1}, {256, 1, 1});
    enc.end();
    std::string ge;
    if (!P.stream.commit().wait_ok(&ge)) {
      if (err != nullptr) { *err = ge; }
      return false;
    }
  }
  Rows r;
  r.T = T;
  r.H = H;
  r.W = W;
  r.sel = sel;
  r.audio = audio;
  r.A = audio_tokens;
  if (!transformer_(r, err)) { return false; }
  if (vel != nullptr) {
    vel->assign((std::size_t)n * Cv, 0.0f);
    const auto* o = (const std::uint16_t*)P.scratch[kVel].contents();
    for (int t = 0; t < n; ++t) {
      for (int c = 0; c < Cv; ++c) {
        (*vel)[(std::size_t)c * n + t] =
            relayvsr::from_bf16(o[(std::size_t)t * Cv + c]);
      }
    }
  }
  return true;
}

bool
MetalViduS3Refiner::refine(const Input& in, std::vector<float>* out,
                           std::string* err)
{
  Impl& P = *_p;
  const int Cv = _cfg.video_ch;
  if (in.prefix < 0 || in.prefix > 1 || in.prefix >= in.T ||
      (in.prefix == 1 && in.ref == nullptr) || in.noise == nullptr) {
    if (err != nullptr) {
      *err = "vidu-s3: a refine step takes a window past at most one "
             "reference frame, and its noise";
    }
    return false;
  }
  if (!run_upscaler_(in.lr, in.T, in.h, in.w, err)) { return false; }
  const int H2 = 2 * in.h, W2 = 2 * in.w, hw = H2 * W2;
  const int n = in.T * hw, pre = in.prefix * hw;
  SharedBuffer& Ref = P.buf(kRef, (std::size_t)std::max(pre, 1) * Cv * 4);
  if (pre > 0) { to_rows_(in.ref, Cv, pre, (float*)Ref.contents()); }
  SharedBuffer& Nz = P.buf(kNoise, (std::size_t)(n - pre) * Cv * 4);
  to_rows_(in.noise, Cv, n - pre, (float*)Nz.contents());
  SharedBuffer& St = P.buf(kState, (std::size_t)n * Cv * 4);
  SharedBuffer& Tok = P.buf(kTok, (std::size_t)n * Cv * 2);
  {
    ComputeEncoder enc = P.stream.begin_compute();
    const MixP mp{n, Cv, pre};
    enc.set_function(P.mix);
    enc.set_buffer(0, P.scratch[kUp]);
    enc.set_buffer(1, Ref);
    enc.set_buffer(2, Nz);
    enc.set_buffer(3, St);
    enc.set_buffer(4, Tok);
    enc.set_constant(5, mp);
    enc.dispatch({(unsigned)n * (unsigned)Cv, 1, 1}, {256, 1, 1});
    enc.end();
    std::string ge;
    if (!P.stream.commit().wait_ok(&ge)) {
      if (err != nullptr) { *err = ge; }
      return false;
    }
  }
  Rows r;
  r.T = in.T;
  r.H = H2;
  r.W = W2;
  r.sel = in.sel;
  r.audio = in.audio;
  r.A = in.audio_tokens;
  if (!transformer_(r, err)) { return false; }
  SharedBuffer& Out = P.buf(kOut, (std::size_t)n * Cv * 4);
  {
    ComputeEncoder enc = P.stream.begin_compute();
    const MixP mp{n, Cv, pre};
    enc.set_function(P.out);
    enc.set_buffer(0, St);
    enc.set_buffer(1, P.scratch[kVel]);
    enc.set_buffer(2, Out);
    enc.set_constant(3, mp);
    enc.dispatch({(unsigned)n * (unsigned)Cv, 1, 1}, {256, 1, 1});
    enc.end();
    std::string ge;
    if (!P.stream.commit().wait_ok(&ge)) {
      if (err != nullptr) { *err = ge; }
      return false;
    }
  }
  if (out != nullptr) {
    from_rows_((const float*)Out.contents(), Cv, n, out);
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe
