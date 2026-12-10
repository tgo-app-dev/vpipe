#include "generative-models/ideogram46/metal-ideogram46-transformer.h"

#include "common/flex-data.h"
#include "common/memory-owner.h"
#include "common/perf-scope.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/shared/dit-gpu-progress.h"
#include "generative-models/shared/lora-names.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/mma-tile.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/shared/tp-cut.h"
#include "generative-models/shared/tp-overlap.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

namespace vpipe {
namespace genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

namespace fs = std::filesystem;

// The steel / NAX flash kernels' parameter block (attn_steel.metal's
// AttnParams), token-major operands addressed by stride.
struct SteelAttnParams {
  int B, H, D;
  int qL, kL;
  int gqa_factor;
  float scale;
  int NQ, NK;
  int NQ_aligned, NK_aligned;
  int qL_rem, kL_rem, qL_off;
  std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
};

// The q / k RMSNorm's eps is the module's own, not config.norm_eps.
constexpr float kQkEps = 1e-5f;
// llm_cond_norm and the final LayerNorm.
constexpr float kCondEps = 1e-6f;

inline std::uint16_t
f32_to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) { return 0x7fc0; }
  const std::uint32_t r = (u >> 16) & 1u;
  u += 0x7fffu + r;
  return (std::uint16_t)(u >> 16);
}

inline float
bf16_to_f32_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

bool
narrow_to_bf16_(const void* src, const std::string& dtype, std::size_t n,
                std::uint16_t* dst)
{
  if (dtype == "BF16") {
    std::memcpy(dst, src, n * 2);
    return true;
  }
  if (dtype == "F32") {
    const auto* s = static_cast<const float*>(src);
    for (std::size_t i = 0; i < n; ++i) { dst[i] = f32_to_bf16_(s[i]); }
    return true;
  }
  if (dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(src);
    for (std::size_t i = 0; i < n; ++i) {
      dst[i] = f32_to_bf16_((float)s[i]);
    }
    return true;
  }
  return false;
}

// A float tensor narrowed to bf16 straight from the read buffer (no host
// f32 copy: macOS keeps a freed large heap block in the footprint).
SharedBuffer
to_bf16_(const MetalLlamaWeights& wts, MetalCompute* mc,
         const std::string& nm)
{
  const auto* info = wts.info(nm);
  if (info == nullptr || info->shape.empty()) { return {}; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  if (info->dtype == "BF16") {
    return wts.load(nm, mc);
  }
  SharedBuffer raw = wts.load(nm, mc);
  if (raw.empty()) { return {}; }
  SharedBuffer out = mc->make_shared_buffer(n * 2);
  if (out.empty()) { return {}; }
  if (!narrow_to_bf16_(raw.contents(), info->dtype, n,
                       static_cast<std::uint16_t*>(out.contents()))) {
    return {};
  }
  return out;
}

bool
clone_buf_(MetalCompute* mc, const SharedBuffer& s, SharedBuffer& d,
           bool copy)
{
  if (s.empty()) {
    d = {};
    return true;
  }
  d = mc->make_shared_buffer(s.byte_size());
  if (d.empty()) { return false; }
  if (copy) { std::memcpy(d.contents(), s.contents(), s.byte_size()); }
  return true;
}

constexpr const char* kKey = "ideogram46-dit/";

const char* const kBlockProj[] = {
    "attention.to_q", "attention.to_k", "attention.to_v",
    "attention.to_out.0", "feed_forward.w1", "feed_forward.w3",
    "feed_forward.w2", "adaln_modulation"};

}  // namespace

// ---- config ----------------------------------------------------------

bool
MetalIdeogram46Transformer::Config::read_dims(const std::string& dir,
                                              Config* out)
{
  if (out == nullptr) { return false; }
  fs::path p = fs::path(dir) / "config.json";
  if (!fs::exists(p)) { p = fs::path(dir) / "transformer" / "config.json"; }
  std::ifstream in(p);
  if (!in) { return false; }
  FlexData fd;
  try {
    fd = FlexData::from_json(in);
  } catch (...) {
    return false;
  }
  if (!fd.is_object()) { return false; }
  auto o = fd.as_object();
  if (!o.contains("_class_name")) { return false; }
  const std::string cls(o.at("_class_name").as_string(""));
  if (cls != "Ideogram46Transformer2DModel") { return false; }
  auto geti = [&](const char* k, int d) {
    return o.contains(k) ? (int)o.at(k).as_int(d) : d;
  };
  auto getf = [&](const char* k, float d) {
    return o.contains(k) ? (float)o.at(k).as_real(d) : d;
  };
  out->in_channels = geti("in_channels", out->in_channels);
  out->ref_in_channels = geti("ref_in_channels", out->ref_in_channels);
  out->n_layers = geti("num_layers", out->n_layers);
  out->head_dim = geti("attention_head_dim", out->head_dim);
  out->n_heads = geti("num_attention_heads", out->n_heads);
  out->ffn = geti("intermediate_size", out->ffn);
  out->adaln_dim = geti("adaln_dim", out->adaln_dim);
  out->llm_dim = geti("llm_features_dim", out->llm_dim);
  out->rope_theta = getf("rope_theta", out->rope_theta);
  out->norm_eps = getf("norm_eps", out->norm_eps);
  if (o.contains("mrope_section")) {
    const FlexData a = o.at("mrope_section");
    if (!a.is_array()) { return false; }
    auto arr = a.as_array();
    if (arr.size() != 3) { return false; }
    for (std::size_t i = 0; i < 3; ++i) {
      out->mrope_section[i] = (int)arr.at(i).as_int(out->mrope_section[i]);
    }
  }
  out->hidden = out->n_heads * out->head_dim;
  // The rotary table pairs (i, i + D/2): every frequency belongs to one
  // axis, and the three sections may not claim past the half.
  if ((out->head_dim % 2) != 0 ||
      out->mrope_section[0] + out->mrope_section[1] +
              out->mrope_section[2] > out->head_dim / 2) {
    return false;
  }
  return out->hidden > 0 && out->n_layers > 0 && out->ffn > 0 &&
         out->adaln_dim > 0 && out->llm_dim > 0;
}

// ---- weights ---------------------------------------------------------

MetalIdeogram46Transformer::~MetalIdeogram46Transformer()
{
  end_tp_generation();
  if (_wire.on()) {
    wire_fixed_(false);
    for (Block& b : _blocks) { wire_block_(b, false); }
  }
}

std::string
MetalIdeogram46Transformer::prefix_(int L) const
{
  return "layers." + std::to_string(L) + ".";
}

SharedBuffer
MetalIdeogram46Transformer::to_elt_(WeightSet& ws, const std::string& name,
                                    Retain r)
{
  auto build = [&]() { return to_bf16_(ws.src(), _mc, name); };
  if (r == Retain::Streamed) { return ws.stream_derived(build); }
  return ws.derived(std::string(kKey) + "elt|" + name, build);
}

MetalIdeogram46Transformer::QWeight
MetalIdeogram46Transformer::load_qw_(WeightSet& ws, const std::string& name,
                                     Retain r, bool fast)
{
  QWeight qw;
  const MetalLlamaWeights& wts = ws.src();
  const auto* si = wts.info(name + ".scales");
  const auto* ci = wts.info(name + ".weight");
  if (_quant_bits > 0 && si != nullptr && ci != nullptr &&
      si->shape.size() == 2 && ci->shape.size() == 2) {
    const long K = (long)si->shape[1] * (long)_quant_group;
    const int bits = K > 0 ? (int)((long)ci->shape[1] * 32 / K) : 0;
    qw.bits = (bits == 8) ? 8 : 4;
    // THE FAST / TOKEN TIER (as Z-Image's): a g64 pack's codes
    // dequantized, group-rotated and requantized at the coarse group (or
    // per row on the token tier). A w8 pack's once -- in the builder of
    // the entry a retained block keeps (one buffer, codes then scales),
    // in place in a streamed read with the scales in a buffer the model
    // owns. A w4 pack's per GEMM, into the context's scratch (its layout
    // would be twice its size), unless Config::i8_hold_w4.
    const int fgc0 =
        (fast && _fast && _quant_group == 64) ? _i8->fast_group((int)K) : 0;
    const int fgc =
        fgc0 > 0 && _i8->fast_converts(qw.bits, fgc0) ? fgc0 : 0;
    if (fgc > 0) {
      const std::string cn = name + ".weight", sn = name + ".scales",
                        bn = name + ".biases";
      const int N = (int)ci->shape[0], KK = (int)K, qb = qw.bits;
      const std::size_t cb = (std::size_t)N * KK;
      const std::size_t sb = I8GemmContext::fast_scale_bytes(N, KK, fgc);
      QWeight f;
      f.bits = qb; f.gc = fgc; f.n = N; f.k = KK;
      if (qb == 4 && (r == Retain::Streamed || !_cfg.i8_hold_w4)) {
        f.codes = r == Retain::Streamed
                      ? ws.stream_tensor(cn, _mc,
                                         WeightSet::Residency::Copied)
                      : ws.tensor(cn, _mc, WeightSet::Residency::Copied);
        f.scales = to_elt_(ws, sn, r);
        f.qbias = to_elt_(ws, bn, r);
        f.quantized = !f.codes.empty() && !f.scales.empty() &&
                      !f.qbias.empty();
        f.pc = true;
      } else if (r == Retain::Streamed) {
        f.codes = ws.stream_tensor(cn, _mc, WeightSet::Residency::Copied);
        f.scales = to_elt_(ws, sn, r);
        f.qbias = to_elt_(ws, bn, r);
        f.cscales = _mc->make_shared_buffer(sb);
        f.quantized = !f.codes.empty() && !f.scales.empty() &&
                      !f.qbias.empty() && !f.cscales.empty() && fast_(f);
      } else {
        SharedBuffer both = ws.derived(
            std::string(kKey) + _i8->layout_tag(fgc) + "|" + cn,
            [&]() -> SharedBuffer {
              SharedBuffer c = ws.read(cn, _mc,
                                       WeightSet::Residency::Copied);
              SharedBuffer sc = to_bf16_(ws.src(), _mc, sn);
              SharedBuffer bi = to_bf16_(ws.src(), _mc, bn);
              SharedBuffer out = _mc->make_shared_buffer(cb + sb);
              if (c.empty() || sc.empty() || bi.empty() || out.empty()) {
                return {};
              }
              CommandStream st = _mc->make_command_stream();
              bool ok = false;
              {
                ComputeEncoder e = st.begin_compute();
                ok = _i8->encode_to_fast(e, c, sc, bi, out.subview(0, cb),
                                         out.subview(cb, sb), fgc, N, KK,
                                         qb);
              }
              return ok && st.commit().wait_ok(nullptr) ? std::move(out)
                                                        : SharedBuffer{};
            });
        if (!both.empty()) {
          f.codes = both.subview(0, cb);
          f.cscales = both.subview(cb, sb);
          f.quantized = !f.codes.empty() && !f.cscales.empty();
        }
      }
      if (f.quantized) { return f; }
      // Not convertible: the pack as stored, as if never asked.
    }
    const auto cp = WeightSet::Residency::Copied;
    qw.codes = r == Retain::Streamed ? ws.stream_tensor(name + ".weight",
                                                        _mc, cp)
                                     : ws.tensor(name + ".weight", _mc, cp);
    qw.scales = to_elt_(ws, name + ".scales", r);
    qw.qbias = to_elt_(ws, name + ".biases", r);
    if (!qw.codes.empty() && !qw.scales.empty() && !qw.qbias.empty()) {
      qw.quantized = true;
      return qw;
    }
    qw = QWeight{};
  }
  // THE FAST TIER, a dense checkpoint (bf16, or F32 narrowed on the way
  // in): quantized once into the entry a retained block keeps, which then
  // holds no bf16 copy. A STREAMED one keeps the bf16 as its refill target
  // and quantizes it after every refill (QWeight::ds), so a slot runs what
  // a preloaded block runs. A pack's dense tensor stays dense.
  if (fast && _fast && _quant_bits == 0 && ci != nullptr &&
      ci->shape.size() == 2) {
    const int N = (int)ci->shape[0], KK = (int)ci->shape[1];
    const int fgc = _i8->fast_group(KK);
    const std::size_t cb = (std::size_t)N * KK;
    const std::size_t sb =
        fgc > 0 ? I8GemmContext::fast_scale_bytes(N, KK, fgc) : 0;
    if (fgc > 0 && r == Retain::Streamed) {
      QWeight f;
      f.bits = 8; f.gc = fgc; f.n = N; f.k = KK; f.ds = true;
      f.w = to_elt_(ws, name + ".weight", r);
      f.codes = _mc->make_shared_buffer(cb);
      f.cscales = _mc->make_shared_buffer(sb);
      f.quantized = !f.w.empty() && !f.codes.empty() && !f.cscales.empty();
      if (f.quantized && fast_(f)) { return f; }
    } else if (fgc > 0) {
      const std::string wn = name + ".weight";
      SharedBuffer both = ws.derived(
          std::string(kKey) + _i8->layout_tag(fgc) + "bf|" + wn,
          [&]() -> SharedBuffer {
            SharedBuffer w = to_bf16_(ws.src(), _mc, wn);
            SharedBuffer out = _mc->make_shared_buffer(cb + sb);
            if (w.empty() || out.empty()) { return {}; }
            CommandStream st = _mc->make_command_stream();
            bool ok = false;
            {
              ComputeEncoder e = st.begin_compute();
              ok = _i8->encode_quant_fast(e, w, out.subview(0, cb),
                                          out.subview(cb, sb), fgc, N, KK);
            }
            return ok && st.commit().wait_ok(nullptr) ? std::move(out)
                                                      : SharedBuffer{};
          });
      if (!both.empty()) {
        QWeight f;
        f.bits = 8; f.gc = fgc; f.n = N; f.k = KK;
        f.codes = both.subview(0, cb);
        f.cscales = both.subview(cb, sb);
        f.quantized = !f.codes.empty() && !f.cscales.empty();
        if (f.quantized) { return f; }
      }
    }
  }
  qw.w = to_elt_(ws, name + ".weight", r);
  return qw;
}

bool
MetalIdeogram46Transformer::load_block_(WeightSet& ws, int L, Block& b,
                                        Retain r)
{
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  const std::string p = prefix_(L);
  b.qw = load_qw_(ws, p + "attention.to_q", r, true);
  b.kw = load_qw_(ws, p + "attention.to_k", r, true);
  b.vw = load_qw_(ws, p + "attention.to_v", r, true);
  b.ow = load_qw_(ws, p + "attention.to_out.0", r, true);
  b.nq = to_elt_(ws, p + "attention.norm_q.weight", r);
  b.nk = to_elt_(ws, p + "attention.norm_k.weight", r);
  b.w1 = load_qw_(ws, p + "feed_forward.w1", r, true);
  b.w3 = load_qw_(ws, p + "feed_forward.w3", r, true);
  b.w2 = load_qw_(ws, p + "feed_forward.w2", r, true);
  b.an1 = to_elt_(ws, p + "attention_norm1.weight", r);
  b.an2 = to_elt_(ws, p + "attention_norm2.weight", r);
  b.fn1 = to_elt_(ws, p + "ffn_norm1.weight", r);
  b.fn2 = to_elt_(ws, p + "ffn_norm2.weight", r);
  b.ada = load_qw_(ws, p + "adaln_modulation", r);
  b.ada_b = to_elt_(ws, p + "adaln_modulation.bias", r);
  return !b.qw.empty() && !b.kw.empty() && !b.vw.empty() &&
         !b.ow.empty() && !b.nq.empty() && !b.nk.empty() &&
         !b.w1.empty() && !b.w3.empty() && !b.w2.empty() &&
         !b.an1.empty() && !b.an2.empty() && !b.fn1.empty() &&
         !b.fn2.empty() && !b.ada.empty() && !b.ada_b.empty();
}

// A RANK'S SHARE OF ONE PROJECTION (Config::tp): `rows` of an [N, K]
// weight, or (k1 > 0) each row's columns [k0, k1). An output cut (q / k
// / v, w1 / w3) reads ONLY its rows from disk (tp_read_rows); an input
// cut (to_out.0, w2) reads the tensor whole, as a stream would, and cuts
// it (tp_cut). Then the int8 tier's layout within the share's own
// columns, as load_qw_ makes it for the whole weight: a w8 share
// converted, a w4 one held as stored and converted per GEMM (or its
// layout held, Config::i8_hold_w4), a dense checkpoint's quantized -- a
// width none of the tier's groups divides stays as cut.
MetalIdeogram46Transformer::QWeight
MetalIdeogram46Transformer::tp_qw_(
    WeightSet& ws, const std::string& name, int N,
    const std::vector<std::pair<int, int>>& rows, int k0, int k1,
    std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = name + ": " + why; }
    return QWeight{};
  };
  int n = 0;
  for (const auto& [a, b] : rows) { n += b - a; }
  QWeight l;
  l.n = n;
  bool read = false;
  if (k1 == 0 && std::getenv("VPIPE_TP_WHOLE_READ") == nullptr) {
    const MetalLlamaWeights& src = ws.src();
    // Rows of a float tensor as the model holds it, bf16: read in the
    // dtype stored and narrowed where that is wider or another half.
    auto rows_bf16 = [&](const std::string& nm) -> SharedBuffer {
      const auto* ti = src.info(nm);
      if (ti == nullptr || (ti->dtype != "BF16" && ti->dtype != "F16" &&
                            ti->dtype != "F32")) {
        return {};
      }
      SharedBuffer b =
          tp_read_rows(_mc, src, nm, ti->dtype.c_str(), N, rows);
      if (b.empty() || ti->dtype == "BF16") { return b; }
      const std::size_t es = ti->dtype == "F32" ? 4 : 2;
      const std::size_t cnt = b.byte_size() / es;
      SharedBuffer o = _mc->make_shared_buffer(cnt * 2);
      if (o.empty() ||
          !narrow_to_bf16_(b.contents(), ti->dtype, cnt,
                           static_cast<std::uint16_t*>(o.contents()))) {
        return {};
      }
      return o;
    };
    const auto* ci = src.info(name + ".weight");
    const auto* si = src.info(name + ".scales");
    if (_quant_bits > 0 && ci != nullptr && si != nullptr &&
        ci->shape.size() == 2 && si->shape.size() == 2) {
      const long K = si->shape[1] * (long)_quant_group;
      const long bits = K > 0 ? ci->shape[1] * 32 / K : 0;
      if (bits == 4 || bits == 8) {
        l.codes = tp_read_rows(_mc, src, name + ".weight", "U32", N, rows);
        l.scales = rows_bf16(name + ".scales");
        l.qbias = rows_bf16(name + ".biases");
        if (!l.codes.empty() && !l.scales.empty() && !l.qbias.empty()) {
          l.quantized = true;
          l.bits = (int)bits;
          l.k = (int)K;
          read = true;
        } else {
          l.codes = {}; l.scales = {}; l.qbias = {};
        }
      }
    } else if (si == nullptr && ci != nullptr && ci->shape.size() == 2) {
      l.w = rows_bf16(name + ".weight");
      if (!l.w.empty()) {
        l.k = (int)ci->shape[1];
        read = true;
      }
    }
  }
  if (!read) {
    QWeight w = load_qw_(ws, name, Retain::Streamed, /*fast=*/false);
    if (w.empty()) { return fail("not in the checkpoint"); }
    if (w.gc > 0) {
      return fail("a split DiT reads dense or affine weights only");
    }
    if (w.quantized) {
      const int g = _quant_group;
      if (k1 > 0 && (k0 % g != 0 || k1 % g != 0)) {
        return fail(fmt("its share's columns [{}, {}) are not whole "
                        "groups of {}", k0, k1, g)());
      }
      l.quantized = true;
      l.bits = w.bits;
      // Codes: `32 / bits` columns a word; scales and biases: one a group.
      l.codes = tp_cut(_mc, w.codes, N, rows, (std::size_t)k0 * w.bits / 8,
                       (std::size_t)k1 * w.bits / 8);
      l.scales = tp_cut(_mc, w.scales, N, rows, (std::size_t)k0 / g * 2,
                        (std::size_t)k1 / g * 2);
      l.qbias = tp_cut(_mc, w.qbias, N, rows, (std::size_t)k0 / g * 2,
                       (std::size_t)k1 / g * 2);
      if (l.codes.empty() || l.scales.empty() || l.qbias.empty()) {
        return fail("its share could not be cut");
      }
      l.k = k1 > 0 ? k1 - k0 : (int)(w.codes.byte_size() * 8 /
                                     (std::size_t)N / (std::size_t)w.bits);
    } else {
      l.w = tp_cut(_mc, w.w, N, rows, (std::size_t)k0 * 2,
                   (std::size_t)k1 * 2);
      if (l.w.empty()) { return fail("its share could not be cut"); }
      l.k = k1 > 0 ? k1 - k0
                   : (int)(w.w.byte_size() / 2 / (std::size_t)N);
    }
  }
  if (!_fast || !_i8) { return l; }
  // A pack's dense tensor stays dense, as the whole model keeps it.
  if (!l.quantized && _quant_bits != 0) { return l; }
  // The tier's layout, within the share's own columns.
  const int fgc = _i8->fast_group(l.k);
  if (fgc <= 0) { return l; }
  const std::size_t cb = (std::size_t)l.n * l.k;
  const std::size_t sb = I8GemmContext::fast_scale_bytes(l.n, l.k, fgc);
  if (l.quantized) {
    if (_quant_group != 64 || !_i8->fast_converts(l.bits, fgc)) {
      return l;
    }
    if (l.bits == 4 && !_cfg.i8_hold_w4) {
      // A W4 SHARE IS HELD AS STORED, converted before each GEMM
      // (fast_operand_), as a whole model's w4 block is.
      l.gc = fgc;
      l.pc = true;
      return l;
    }
    QWeight f;
    f.bits = l.bits; f.gc = fgc; f.n = l.n; f.k = l.k;
    f.codes = _mc->make_shared_buffer(cb);
    f.cscales = _mc->make_shared_buffer(sb);
    if (f.codes.empty() || f.cscales.empty()) { return l; }
    CommandStream st = _mc->make_command_stream();
    bool ok = false;
    {
      ComputeEncoder e = st.begin_compute();
      ok = _i8->encode_to_fast(e, l.codes, l.scales, l.qbias, f.codes,
                               f.cscales, fgc, l.n, l.k, l.bits);
    }
    if (!ok || !st.commit().wait_ok(nullptr)) { return l; }
    f.quantized = true;
    return f;
  }
  QWeight f;
  f.bits = 8; f.gc = fgc; f.n = l.n; f.k = l.k;
  f.codes = _mc->make_shared_buffer(cb);
  f.cscales = _mc->make_shared_buffer(sb);
  if (f.codes.empty() || f.cscales.empty()) { return l; }
  CommandStream st = _mc->make_command_stream();
  bool ok = false;
  {
    ComputeEncoder e = st.begin_compute();
    ok = _i8->encode_quant_fast(e, l.w, f.codes, f.cscales, fgc, l.n, l.k);
  }
  if (!ok || !st.commit().wait_ok(nullptr)) { return l; }
  f.quantized = true;
  return f;
}

bool
MetalIdeogram46Transformer::load_tp_block_(WeightSet& ws, int L, Block& b,
                                           Retain r, std::string* err)
{
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  const TpShare& t = _cfg.tp;
  const int H = _cfg.hidden, Hd = _cfg.head_dim, F = _cfg.ffn;
  const int i0 = t.head0 * Hd, i1 = t.head1 * Hd;
  const std::vector<std::pair<int, int>> heads = {{i0, i1}};
  const std::vector<std::pair<int, int>> all = {{0, H}};
  const std::vector<std::pair<int, int>> ff = {{t.ffn0, t.ffn1}};
  const std::string p = prefix_(L);
  struct One {
    QWeight* w;
    const char* leaf;
    int N;
    const std::vector<std::pair<int, int>>* rows;
    int k0, k1;
  };
  // q / k / v are three [H, H] tensors, each head's Hd rows in turn: a
  // head range is one row range of each.
  const One all_of[] = {
      {&b.qw, "attention.to_q", H, &heads, 0, 0},
      {&b.kw, "attention.to_k", H, &heads, 0, 0},
      {&b.vw, "attention.to_v", H, &heads, 0, 0},
      {&b.ow, "attention.to_out.0", H, &all, i0, i1},
      {&b.w1, "feed_forward.w1", F, &ff, 0, 0},
      {&b.w3, "feed_forward.w3", F, &ff, 0, 0},
      {&b.w2, "feed_forward.w2", H, &all, t.ffn0, t.ffn1}};
  for (const One& o : all_of) {
    *o.w = tp_qw_(ws, p + o.leaf, o.N, *o.rows, o.k0, o.k1, err);
    if (o.w->empty()) { return false; }
  }
  // The q / k RMSNorms are a head's own, [head_dim]; the sandwich norms
  // and the modulation read the whole residual stream (and time): whole
  // on every rank.
  b.nq = to_elt_(ws, p + "attention.norm_q.weight", r);
  b.nk = to_elt_(ws, p + "attention.norm_k.weight", r);
  b.an1 = to_elt_(ws, p + "attention_norm1.weight", r);
  b.an2 = to_elt_(ws, p + "attention_norm2.weight", r);
  b.fn1 = to_elt_(ws, p + "ffn_norm1.weight", r);
  b.fn2 = to_elt_(ws, p + "ffn_norm2.weight", r);
  b.ada = load_qw_(ws, p + "adaln_modulation", r);
  b.ada_b = to_elt_(ws, p + "adaln_modulation.bias", r);
  const bool ok = !b.nq.empty() && !b.nk.empty() && !b.an1.empty() &&
                  !b.an2.empty() && !b.fn1.empty() && !b.fn2.empty() &&
                  !b.ada.empty() && !b.ada_b.empty();
  if (!ok && err != nullptr) { *err = p + ": its norms or modulation"; }
  return ok;
}

bool
MetalIdeogram46Transformer::tp_buffer_(SharedBuffer& b, std::size_t bytes)
{
  if (b.byte_size() >= bytes) { return true; }
  if (!b.empty() && _tp_pipe != nullptr) { _tp_pipe->forget(b); }
  b = SharedBuffer{};
  b = _mc->make_shared_buffer(bytes);
  return !b.empty();
}

bool
MetalIdeogram46Transformer::begin_tp_generation(
    std::shared_ptr<TpChannel> ch, std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = "tensor parallel: " + why; }
    return false;
  };
  end_tp_generation();
  if (!_cfg.tp.active()) { return fail("this model is not a rank"); }
  if (!ch) { return fail("no channel to the other ranks"); }
  auto pipe = std::make_unique<TpOverlap>(_mc, ch, 4, TpDType::kBF16);
  if (!pipe->valid()) {
    return fail("no events or thread for the exchanges");
  }
  _tp_ch = std::move(ch);
  _tp_pipe = std::move(pipe);
  _tp_seq = 0;
  try {
    _tp_ch->set_stop(_stream_stop);
  } catch (...) {
  }
  return true;
}

void
MetalIdeogram46Transformer::end_tp_generation()
{
  if (_tp_pipe == nullptr && !_tp_ch) { return; }
  // A forward that ended with exchanges still posted (a stop, a failure)
  // releases the peer's waits: the channel is told to stop first.
  if (_tp_pipe != nullptr && _tp_ch &&
      (_tp_pipe->pending() || _tp_pipe->failed())) {
    try {
      _tp_ch->set_stop([]() { return true; });
    } catch (...) {
    }
  }
  _tp_pipe.reset();
  if (_tp_ch) {
    for (int k = 0; k < 4; ++k) {
      for (const SharedBuffer* b : {&_tp_part[k], &_tp_recv[k]}) {
        if (b->empty()) { continue; }
        try {
          _tp_ch->forget(b->contents(), b->byte_size());
        } catch (...) {
        }
      }
    }
    try {
      _tp_ch->set_stop({});
    } catch (...) {
    }
  }
  _tp_ch.reset();
  _tp_seq = 0;
  for (SharedBuffer& b : _tp_part) { b = SharedBuffer{}; }
  for (SharedBuffer& b : _tp_recv) { b = SharedBuffer{}; }
}

// A RANK'S SHARE OF ITS ADAPTERS: bound at the checkpoint's widths (the
// file's shapes), then cut as the weights are -- a projection cut by its
// output rows keeps its A whole and its B's rows of the share; one cut
// by its input columns keeps its B whole and its A's columns. The
// modulation's and the model-level linears' adapters stay whole: every
// rank runs them whole. A partial's adapter term is its share's
// (B (A_s x_s), summed over the ranks with the partials).
bool
MetalIdeogram46Transformer::tp_cut_lora_(std::string* err)
{
  const TpShare& t = _cfg.tp;
  if (!t.active()) { return true; }
  const int H = _cfg.hidden, F = _cfg.ffn, Hd = _cfg.head_dim;
  const int i0 = t.head0 * Hd, i1 = t.head1 * Hd;
  auto rows = [&](lora::Factors& f, int N, int r0, int r1) {
    if (f.empty()) { return true; }
    if (f.banded()) { return false; }
    SharedBuffer b = tp_cut(_mc, f.b, N, {{r0, r1}}, 0, 0);
    if (b.empty()) { return false; }
    f.b = std::move(b);
    return true;
  };
  auto cols = [&](lora::Factors& f, int c0, int c1) {
    if (f.empty()) { return true; }
    if (f.banded()) { return false; }
    SharedBuffer a = tp_cut(_mc, f.a, f.rank, {{0, f.rank}},
                            (std::size_t)c0 * 2, (std::size_t)c1 * 2);
    if (a.empty()) { return false; }
    f.a = std::move(a);
    return true;
  };
  for (int s = 0; s < _lora_slots; ++s) {
    for (std::size_t L = 0; L < _lora_mod[s].size(); ++L) {
      BlockLora& d = _lora_mod[s][L];
      if (!rows(d.q, H, i0, i1) || !rows(d.k, H, i0, i1) ||
          !rows(d.v, H, i0, i1) || !cols(d.o, i0, i1) ||
          !rows(d.w1, F, t.ffn0, t.ffn1) || !rows(d.w3, F, t.ffn0, t.ffn1) ||
          !cols(d.w2, t.ffn0, t.ffn1)) {
        if (err != nullptr) {
          *err = fmt("adapter slot {}, block {}: its factors could not be "
                     "cut to the share", s, L)();
        }
        return false;
      }
    }
  }
  return true;
}

bool
MetalIdeogram46Transformer::load_fixed_(WeightSet& ws)
{
  const Retain r = Retain::Cached;
  _in_proj = load_qw_(ws, "input_proj", r);
  _in_proj_b = to_elt_(ws, "input_proj.bias", r);
  _ref_proj = load_qw_(ws, "ref_latent_proj", r);
  _ref_proj_b = to_elt_(ws, "ref_latent_proj.bias", r);
  _llm_norm = to_elt_(ws, "llm_cond_norm.weight", r);
  _llm_proj = load_qw_(ws, "llm_cond_proj", r);
  _llm_proj_b = to_elt_(ws, "llm_cond_proj.bias", r);
  _t_in = load_qw_(ws, "t_embedding.mlp_in", r);
  _t_in_b = to_elt_(ws, "t_embedding.mlp_in.bias", r);
  _t_out = load_qw_(ws, "t_embedding.mlp_out", r);
  _t_out_b = to_elt_(ws, "t_embedding.mlp_out.bias", r);
  _ada_proj = load_qw_(ws, "adaln_proj", r);
  _ada_proj_b = to_elt_(ws, "adaln_proj.bias", r);
  _final_ada = load_qw_(ws, "final_layer.adaln_modulation", r);
  _final_ada_b = to_elt_(ws, "final_layer.adaln_modulation.bias", r);
  _final_lin = load_qw_(ws, "final_layer.linear", r);
  _final_lin_b = to_elt_(ws, "final_layer.linear.bias", r);
  _img_ind = to_elt_(ws, "embed_image_indicator.weight", r);
  _ref_ind = to_elt_(ws, "reference_latent_indicator.weight", r);
  return !_in_proj.empty() && !_in_proj_b.empty() && !_ref_proj.empty() &&
         !_ref_proj_b.empty() && !_llm_norm.empty() && !_llm_proj.empty() &&
         !_llm_proj_b.empty() && !_t_in.empty() && !_t_in_b.empty() &&
         !_t_out.empty() && !_t_out_b.empty() && !_ada_proj.empty() &&
         !_ada_proj_b.empty() && !_final_ada.empty() &&
         !_final_ada_b.empty() && !_final_lin.empty() &&
         !_final_lin_b.empty() && !_img_ind.empty() && !_ref_ind.empty();
}

std::size_t
MetalIdeogram46Transformer::qw_bytes_(const QWeight& w)
{
  if (w.quantized) {
    return w.codes.byte_size() + w.scales.byte_size() + w.qbias.byte_size() +
           w.cscales.byte_size() + (w.ds ? w.w.byte_size() : 0);
  }
  return w.w.byte_size();
}

std::size_t
MetalIdeogram46Transformer::block_bytes_(const Block& b)
{
  return qw_bytes_(b.qw) + qw_bytes_(b.kw) + qw_bytes_(b.vw) +
         qw_bytes_(b.ow) + b.nq.byte_size() + b.nk.byte_size() +
         qw_bytes_(b.w1) + qw_bytes_(b.w3) + qw_bytes_(b.w2) +
         b.an1.byte_size() + b.an2.byte_size() + b.fn1.byte_size() +
         b.fn2.byte_size() + qw_bytes_(b.ada) + b.ada_b.byte_size();
}

void
MetalIdeogram46Transformer::each_block_tensor_(
    int L, Block& b, const BlockSlots<Block>::TensorFn& fn) const
{
  const std::string p = prefix_(L);
  auto qw = [&](QWeight& w, const char* nm) {
    if (w.ds) {
      // The dense source only: the layout is its product (post_refill).
      fn(p + nm + ".weight", w.w, Placement::kBf16);
    } else if (w.quantized) {
      fn(p + nm + ".weight", w.codes, Placement::kRaw);
      fn(p + nm + ".scales", w.scales, Placement::kBf16);
      fn(p + nm + ".biases", w.qbias, Placement::kBf16);
    } else {
      fn(p + nm + ".weight", w.w, Placement::kBf16);
    }
  };
  qw(b.qw, "attention.to_q");
  qw(b.kw, "attention.to_k");
  qw(b.vw, "attention.to_v");
  qw(b.ow, "attention.to_out.0");
  fn(p + "attention.norm_q.weight", b.nq, Placement::kBf16);
  fn(p + "attention.norm_k.weight", b.nk, Placement::kBf16);
  qw(b.w1, "feed_forward.w1");
  qw(b.w3, "feed_forward.w3");
  qw(b.w2, "feed_forward.w2");
  fn(p + "attention_norm1.weight", b.an1, Placement::kBf16);
  fn(p + "attention_norm2.weight", b.an2, Placement::kBf16);
  fn(p + "ffn_norm1.weight", b.fn1, Placement::kBf16);
  fn(p + "ffn_norm2.weight", b.fn2, Placement::kBf16);
  qw(b.ada, "adaln_modulation");
  fn(p + "adaln_modulation.bias", b.ada_b, Placement::kBf16);
}

bool
MetalIdeogram46Transformer::clone_block_(const Block& s, Block& d,
                                         bool copy) const
{
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  bool ok = true;
  // A PROMOTION keeps what a preloaded block keeps (kept_block_bytes_):
  // a w4 pack whose layout is held (Config::i8_hold_w4) is converted into
  // it here, all of a block's in one command buffer, by the call the
  // preloaded entry's builder makes.
  CommandStream cs;
  ComputeEncoder ce;
  auto cq = [&](const QWeight& a, QWeight& z) {
    const bool hold = copy && a.pc && _cfg.i8_hold_w4 && _i8 != nullptr;
    z.quantized = a.quantized;
    z.bits = a.bits;
    z.gc = a.gc;
    z.pc = a.pc && !hold;
    z.n = a.n;
    z.k = a.k;
    // A dense source is the slot's refill target, and only a second
    // slot (copy false) keeps one.
    z.ds = a.ds && !copy;
    static const SharedBuffer kNone;
    if (hold) {
      z.codes = _mc->make_shared_buffer((std::size_t)a.n * a.k);
      z.cscales = _mc->make_shared_buffer(
          I8GemmContext::fast_scale_bytes(a.n, a.k, a.gc));
      z.scales = {};
      z.qbias = {};
      if (!cs.valid()) {
        cs = _mc->make_command_stream();
        ce = cs.begin_compute();
      }
      ok = !z.codes.empty() && !z.cscales.empty() && ce.valid() &&
           _i8->encode_to_fast(ce, a.codes, a.scales, a.qbias, z.codes,
                               z.cscales, a.gc, a.n, a.k, a.bits) &&
           ok;
      return;
    }
    ok = clone_buf_(_mc, a.cscales, z.cscales, copy) && ok;
    ok = clone_buf_(_mc, a.ds && copy ? kNone : a.w, z.w, copy) && ok;
    ok = clone_buf_(_mc, a.codes, z.codes, copy) && ok;
    // A weight in its int8 layout (gc > 0, not converted per call) never
    // reads the pack's scales and biases again, so a PROMOTED copy leaves
    // them behind. A second slot (copy false) keeps them: its next
    // refill converts.
    const bool dead = copy && a.gc > 0 && !a.pc;
    ok = clone_buf_(_mc, dead ? kNone : a.scales, z.scales, copy) && ok;
    ok = clone_buf_(_mc, dead ? kNone : a.qbias, z.qbias, copy) && ok;
  };
  cq(s.qw, d.qw); cq(s.kw, d.kw); cq(s.vw, d.vw); cq(s.ow, d.ow);
  cq(s.w1, d.w1); cq(s.w3, d.w3); cq(s.w2, d.w2); cq(s.ada, d.ada);
  for (auto [a, z] : {std::pair{&s.nq, &d.nq}, std::pair{&s.nk, &d.nk},
                      std::pair{&s.an1, &d.an1}, std::pair{&s.an2, &d.an2},
                      std::pair{&s.fn1, &d.fn1}, std::pair{&s.fn2, &d.fn2},
                      std::pair{&s.ada_b, &d.ada_b}}) {
    ok = clone_buf_(_mc, *a, *z, copy) && ok;
  }
  if (cs.valid()) {
    ce.end();
    ok = cs.commit().wait_ok(nullptr) && ok;
  }
  return ok;
}

bool
MetalIdeogram46Transformer::keep_block_(Block& b) const
{
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  const bool hold = _cfg.i8_hold_w4 && _i8 != nullptr;
  CommandStream cs;
  bool ok = true;
  std::vector<std::pair<QWeight*, QWeight>> held;
  {
    ComputeEncoder e;
    for (QWeight* w : {&b.qw, &b.kw, &b.vw, &b.ow, &b.w1, &b.w3, &b.w2}) {
      if (w->ds) {
        w->w = SharedBuffer{};
        w->ds = false;
      }
      if (w->quantized && w->gc > 0 && !w->pc) {
        w->scales = SharedBuffer{};
        w->qbias = SharedBuffer{};
      }
      if (!(w->quantized && w->pc && hold)) { continue; }
      // The w4 pack into the layout the preload holds: the call and the
      // operands its derived entry is built from, so the same bytes.
      QWeight f;
      f.quantized = true; f.bits = w->bits; f.gc = w->gc;
      f.n = w->n; f.k = w->k;
      f.codes = _mc->make_shared_buffer((std::size_t)w->n * w->k);
      f.cscales = _mc->make_shared_buffer(
          I8GemmContext::fast_scale_bytes(w->n, w->k, w->gc));
      if (f.codes.empty() || f.cscales.empty()) {
        ok = false;
        continue;
      }
      if (!cs.valid()) {
        cs = _mc->make_command_stream();
        e = cs.begin_compute();
      }
      if (!e.valid() ||
          !_i8->encode_to_fast(e, w->codes, w->scales, w->qbias, f.codes,
                               f.cscales, w->gc, w->n, w->k, w->bits)) {
        ok = false;
        continue;
      }
      held.emplace_back(w, std::move(f));
    }
  }
  // Swapped in only once the GPU has written them: until then the pack
  // is what the block runs.
  if (cs.valid() && !cs.commit().wait_ok(nullptr)) { return false; }
  for (auto& [w, f] : held) { *w = std::move(f); }
  return ok;
}

std::size_t
MetalIdeogram46Transformer::kept_block_bytes_(const Block& b) const
{
  auto kq = [&](const QWeight& w) -> std::size_t {
    if (w.pc && _cfg.i8_hold_w4 && _i8 != nullptr) {
      return (std::size_t)w.n * w.k +
             I8GemmContext::fast_scale_bytes(w.n, w.k, w.gc);
    }
    if (w.quantized && w.gc > 0 && !w.pc) {
      return w.codes.byte_size() + w.cscales.byte_size();
    }
    return qw_bytes_(w);
  };
  return kq(b.qw) + kq(b.kw) + kq(b.vw) + kq(b.ow) + b.nq.byte_size() +
         b.nk.byte_size() + kq(b.w1) + kq(b.w3) + kq(b.w2) +
         b.an1.byte_size() + b.an2.byte_size() + b.fn1.byte_size() +
         b.fn2.byte_size() + kq(b.ada) + b.ada_b.byte_size();
}

int
MetalIdeogram46Transformer::fast_weights(int bits) const
{
  int n = 0;
  for (const Block& b : _blocks) {
    for (const QWeight* w : {&b.qw, &b.kw, &b.vw, &b.ow, &b.w1, &b.w3,
                             &b.w2}) {
      n += w->quantized && w->gc > 0 && w->bits == bits;
    }
  }
  return n;
}

bool
MetalIdeogram46Transformer::encode_fast_(ComputeEncoder& e,
                                         QWeight& w) const
{
  // A w4 pack kept as stored converts per GEMM (fast_operand_), not here.
  if (w.gc <= 0 || w.pc) { return true; }
  if (!_i8 || w.codes.empty() || w.cscales.empty()) { return false; }
  // A dense source: quantized out of the bf16 the refill landed, by the
  // call the preloaded entry's builder makes.
  if (w.ds) {
    return !w.w.empty() &&
           _i8->encode_quant_fast(e, w.w, w.codes, w.cscales, w.gc, w.n,
                                  w.k);
  }
  if (w.scales.empty() || w.qbias.empty()) { return false; }
  // The slot's codes are the model's own: converted in place, before
  // anything reads the block.
  return _i8->encode_to_fast(e, w.codes, w.scales, w.qbias, w.codes,
                             w.cscales, w.gc, w.n, w.k);
}

bool
MetalIdeogram46Transformer::fast_(QWeight& w) const
{
  if (w.gc <= 0 || w.pc) { return true; }
  CommandStream st = _mc->make_command_stream();
  bool ok = false;
  {
    ComputeEncoder e = st.begin_compute();
    ok = encode_fast_(e, w);
  }
  return ok && st.commit().wait_ok(nullptr);
}

bool
MetalIdeogram46Transformer::fast_operand_(ComputeEncoder& enc,
                                          const QWeight& w,
                                          const SharedBuffer** codes,
                                          const SharedBuffer** scales) const
{
  if (!w.pc) {
    *codes = &w.codes;
    *scales = &w.cscales;
    return true;
  }
  if (!_i8 || !_i8->encode_to_fast_scratch(enc, w.codes, w.scales, w.qbias,
                                           w.gc, w.n, w.k)) {
    return false;
  }
  *codes = &_i8->fast_scratch_codes();
  *scales = &_i8->fast_scratch_scales();
  return true;
}

bool
MetalIdeogram46Transformer::fast_dense_(ComputeEncoder& enc,
                                        const QWeight& w, int N,
                                        int K) const
{
  const std::size_t need = (std::size_t)N * (std::size_t)K * 2;
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
    if (_w_deq.empty()) { return false; }
  }
  const SharedBuffer* c = nullptr;
  const SharedBuffer* cs = nullptr;
  return _i8 != nullptr && fast_operand_(enc, w, &c, &cs) &&
         _i8->encode_dequant_fast(enc, *c, *cs, w.gc, _w_deq, N, K);
}

SharedBuffer
MetalIdeogram46Transformer::rebuild_one_(const std::string& nm,
                                         Placement how)
{
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  if (_ws == nullptr) { return {}; }
  if (how == Placement::kRaw) {
    return _ws->stream_tensor(nm, _mc, WeightSet::Residency::Copied);
  }
  return _ws->stream_derived(
      [&]() { return to_bf16_(_ws->src(), _mc, nm); });
}

bool
MetalIdeogram46Transformer::fill_narrow_(const std::string& nm,
                                         const SharedBuffer& dst)
{
  if (_ws == nullptr || dst.empty()) { return false; }
  const auto* info = _ws->src().info(nm);
  if (info == nullptr || info->shape.empty()) { return false; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  if (dst.byte_size() < n * 2) { return false; }
  const std::size_t need = (std::size_t)info->nbytes;
  if (_narrow_scratch.size() < need) { _narrow_scratch.resize(need); }
  if (!_ws->stream_into(nm, _narrow_scratch.data(), need)) { return false; }
  return narrow_to_bf16_(_narrow_scratch.data(), info->dtype, n,
                         static_cast<std::uint16_t*>(dst.contents()));
}

bool
MetalIdeogram46Transformer::same_layout_(int L, const Block& b) const
{
  if (_quant_bits == 0 || _ws == nullptr) { return true; }
  const std::string p = prefix_(L);
  const QWeight* all[] = {&b.qw, &b.kw, &b.vw, &b.ow,
                          &b.w1, &b.w3, &b.w2, &b.ada};
  for (int i = 0; i < 8; ++i) {
    if (stored_affine_bits(*_ws, p + kBlockProj[i], _quant_group) !=
        (all[i]->quantized ? all[i]->bits : 0)) {
      return false;
    }
  }
  return true;
}

void
MetalIdeogram46Transformer::configure_slots_()
{
  BlockSlots<Block>::Ops ops;
  ops.each = [this](int L, Block& b,
                    const BlockSlots<Block>::TensorFn& fn) {
    each_block_tensor_(L, b, fn);
  };
  ops.rebuild_one = [this](const std::string& nm, Placement how) {
    return rebuild_one_(nm, how);
  };
  ops.fill_unservable = [this](const std::string& nm,
                               const SharedBuffer& d) {
    return fill_narrow_(nm, d);
  };
  // A RANK's block is its share, cut afresh at each read
  // (load_tp_block_): it streams on the per-block path, never a slot (a
  // slot refills a block by its tensors whole).
  ops.build = [this](int L, Block& b) {
    if (_ws == nullptr) { return false; }
    if (!_cfg.tp.active()) {
      return load_block_(*_ws, L, b, Retain::Streamed);
    }
    std::string terr;
    const bool ok = load_tp_block_(*_ws, L, b, Retain::Streamed, &terr);
    if (!ok && _mc->session() != nullptr) {
      _mc->session()->log_normal(fmt(
          "MetalIdeogram46Transformer: block {} of the share did not "
          "load ({})", L, terr));
    }
    return ok;
  };
  ops.clone = [this](const Block& s, Block& d, bool copy) {
    return clone_block_(s, d, copy);
  };
  ops.bytes = [](const Block& b) { return block_bytes_(b); };
  ops.empty = [](const Block& b) { return b.qw.empty(); };
  // A projection in the fast layout just landed RAW (a pack's codes, a
  // dense source): converted here, on the reader thread, under the GPU's
  // work, in ONE command buffer for the block on the reader's own stream.
  ops.post_refill = [this](int, Block& b) {
    QWeight* all[] = {&b.qw, &b.kw, &b.vw, &b.ow, &b.w1, &b.w3, &b.w2};
    bool any = false;
    for (QWeight* w : all) {
      if (w->gc > 0 && !w->pc) { any = true; }
    }
    if (!any) { return true; }
    if (!_cvt_stream.valid()) { _cvt_stream = _mc->make_command_stream(); }
    bool ok = true;
    {
      ComputeEncoder e = _cvt_stream.begin_compute();
      for (QWeight* w : all) { ok = encode_fast_(e, *w) && ok; }
    }
    return _cvt_stream.commit().wait_ok(nullptr) && ok;
  };
  ops.same_layout = [this](int L, const Block& b) {
    return same_layout_(L, b);
  };
  _slots.set_weight_set(_ws.get());
  _slots.configure(_mc, std::move(ops), "MetalIdeogram46Transformer",
                   "VPIPE_IDEOGRAM46_NO_SLOTS");
}

// ---- wiring / residency ----------------------------------------------

std::size_t
MetalIdeogram46Transformer::wire_block_(Block& b, bool on)
{
  std::size_t changed = 0;
  bool stop = false;
  auto one = [&](SharedBuffer& p) {
    if (stop) { return; }
    const std::size_t n = _wire.wire_one(_mc, p, on);
    if (on && n == 0 && p.byte_size() > 0 && !p.is_wired() &&
        _wire.refused(_mc, p)) {
      stop = true;
      return;
    }
    changed += n;
  };
  auto qw = [&](QWeight& w) {
    one(w.w); one(w.codes); one(w.scales); one(w.qbias); one(w.cscales);
  };
  QWeight* q[] = {&b.qw, &b.kw, &b.vw, &b.ow, &b.w1, &b.w3, &b.w2, &b.ada};
  for (QWeight* w : q) { qw(*w); }
  one(b.nq); one(b.nk);
  one(b.an1); one(b.an2); one(b.fn1); one(b.fn2);
  one(b.ada_b);
  return changed;
}

std::size_t
MetalIdeogram46Transformer::wire_fixed_(bool on)
{
  if (!_ws) { return 0; }
  std::size_t changed = 0;
  _ws->for_each_weight([&](SharedBuffer& b) {
    changed += _wire.wire_one(_mc, b, on);
  });
  return changed;
}

std::size_t
MetalIdeogram46Transformer::wire_retry_slack_() const
{
  if (_wire_block_hint > 0) { return _wire_block_hint; }
  if (_resid.count() > 0) {
    return _resid.bytes() / (std::size_t)_resid.count();
  }
  return 0;
}

std::size_t
MetalIdeogram46Transformer::evict_tail_block_()
{
  for (int i = (int)_blocks.size() - 1; i >= 0; --i) {
    Block& b = _blocks[(std::size_t)i];
    const std::size_t n = block_bytes_(b);
    if (n == 0) { continue; }
    _wire.note_unwired(wire_block_(b, false));
    b = Block{};
    return n;
  }
  return 0;
}

void
MetalIdeogram46Transformer::resident_pages_(std::size_t* examined,
                                            std::size_t* incore,
                                            std::size_t* paged_out) const
{
  *examined = 0;
  *incore = 0;
  if (paged_out != nullptr) { *paged_out = 0; }
  auto add = [&](const SharedBuffer& p) {
    if (p.byte_size() == 0 || p.is_wired()) { return; }
    if (!GenerativeModelManager::pool_wirable(p)) { return; }
    const auto r = p.page_residency(64);
    if (!r.valid) { return; }
    *examined += r.examined;
    *incore += r.incore;
    if (paged_out != nullptr) { *paged_out += r.paged_out; }
  };
  auto qw = [&](const QWeight& w) {
    add(w.w); add(w.codes); add(w.scales); add(w.qbias); add(w.cscales);
  };
  for (const Block& b : _blocks) {
    if (block_bytes_(b) == 0) { continue; }
    qw(b.qw); qw(b.kw); qw(b.vw); qw(b.ow);
    qw(b.w1); qw(b.w3); qw(b.w2); qw(b.ada);
    add(b.nq); add(b.nk); add(b.an1); add(b.an2); add(b.fn1); add(b.fn2);
  }
}

std::size_t
MetalIdeogram46Transformer::checkpoint_block_bytes_() const
{
  if (_ws == nullptr) { return 0; }
  // A RANK keeps its share of a block, in its tier's layout.
  if (_cfg.tp.active()) {
    return tp_block_bytes_(_ws->src(), _cfg, _fast ? _i8.get() : nullptr,
                           prefix_(0));
  }
  const MetalLlamaWeights& w = _ws->src();
  const std::string pre = prefix_(0);
  std::size_t n = 0;
  for (const std::string& nm : w.tensor_names()) {
    if (nm.rfind(pre, 0) != 0) { continue; }
    const auto* ti = w.info(nm);
    if (ti != nullptr) { n += (std::size_t)ti->nbytes; }
  }
  if (_src_f32) { n /= 2; }
  return n;
}

void
MetalIdeogram46Transformer::set_residency_schedule(int steps)
{
  const std::size_t blk = checkpoint_block_bytes_();
  _wire_block_hint = blk;
  _wire.new_run();
  _resid.set_schedule(steps, _cfg.n_layers, blk, _wire.on(),
                      _mc != nullptr ? _mc->memory_budget()
                                     : MetalCompute::MemoryBudget{});
}

std::size_t
MetalIdeogram46Transformer::release_resident_blocks(std::size_t bytes)
{
  const std::size_t freed = _resid.release(bytes, [this]() -> std::size_t {
    return evict_tail_block_();
  });
  if (freed > 0 && _mc != nullptr && _mc->session() != nullptr) {
    _mc->session()->log_debug(fmt(
        "MetalIdeogram46Transformer: released {} MB of resident blocks "
        "({} left)", freed >> 20, _resid.count()));
  }
  return freed;
}

std::uint64_t
MetalIdeogram46Transformer::resident_bytes() const
{
  std::uint64_t n = 0;
  for (const QWeight* w : {&_in_proj, &_ref_proj, &_llm_proj, &_t_in,
                           &_t_out, &_ada_proj, &_final_ada,
                           &_final_lin}) {
    n += qw_bytes_(*w);
  }
  for (const SharedBuffer* b :
       {&_in_proj_b, &_ref_proj_b, &_llm_proj_b, &_llm_norm, &_t_in_b,
        &_t_out_b, &_ada_proj_b, &_final_ada_b, &_final_lin_b, &_img_ind,
        &_ref_ind}) {
    n += b->byte_size();
  }
  for (const Block& b : _blocks) { n += block_bytes_(b); }
  n += _slots.held_bytes();
  return n;
}

void
MetalIdeogram46Transformer::release_forward_scratch()
{
  _w_deq = {};
  if (_i8) { _i8->release_scratch(); }
}

// ---- load --------------------------------------------------------------

std::unique_ptr<MetalIdeogram46Transformer>
MetalIdeogram46Transformer::load(const std::string& model_dir,
                                 MetalCompute* mc, const Config& cfg,
                                 bool stream_blocks,
                                 const std::vector<LoraSpec>& loras)
{
  return load(WeightSet::open(model_dir, nullptr), mc, cfg, stream_blocks,
              loras);
}

std::unique_ptr<MetalIdeogram46Transformer>
MetalIdeogram46Transformer::load(std::shared_ptr<WeightSet> ws,
                                 MetalCompute* mc, const Config& cfg,
                                 bool stream_blocks,
                                 const std::vector<LoraSpec>& loras)
{
  if (ws == nullptr || mc == nullptr) { return nullptr; }
  auto refuse = [&](const std::string& why)
      -> std::unique_ptr<MetalIdeogram46Transformer> {
    if (mc->session() != nullptr) {
      mc->session()->error(fmt("MetalIdeogram46Transformer: {}", why));
    }
    return nullptr;
  };
  std::unique_ptr<MetalIdeogram46Transformer> m(
      new MetalIdeogram46Transformer());
  m->_mc = mc;
  m->_cfg = cfg;
  m->_ws = std::move(ws);
  m->_stream_blocks = stream_blocks;
  if (m->_cfg.hidden != m->_cfg.n_heads * m->_cfg.head_dim) {
    return refuse("hidden is not heads x head_dim");
  }

  {
    const MetalLlamaWeights& w = m->_ws->src();
    const std::string p0 = m->prefix_(0);
    const auto* si = w.info(p0 + "attention.to_q.scales");
    const auto* ci = w.info(p0 + "attention.to_q.weight");
    if (si != nullptr && ci != nullptr && si->shape.size() == 2 &&
        ci->shape.size() == 2 && si->shape[1] > 0) {
      m->_quant_group = (int)(m->_cfg.hidden / si->shape[1]);
      if (m->_quant_group <= 0) { m->_quant_group = 64; }
      const long K = (long)si->shape[1] * (long)m->_quant_group;
      m->_quant_bits = K > 0 ? (int)((long)ci->shape[1] * 32 / K) : 0;
      if (m->_quant_bits != 4 && m->_quant_bits != 8) {
        m->_quant_bits = 0;
      }
    }
    if (m->_quant_bits == 0 && ci != nullptr) {
      if (ci->dtype != "BF16" && ci->dtype != "F32" && ci->dtype != "F16") {
        return refuse(fmt("{} is stored {}, which this model does not "
                          "read (bf16, f16, f32 or an affine w4 / w8 "
                          "pack)", p0 + "attention.to_q.weight",
                          ci->dtype)());
      }
      m->_src_f32 = ci->dtype == "F32";
    }
    if (ci == nullptr) {
      return refuse("no " + p0 + "attention.to_q.weight in the "
                    "checkpoint");
    }
  }

  m->_lib_gemm = mc->load_library("dense_gemm_bf16");
  m->_lib_elt = mc->load_library("llm_elementwise_bf16");
  m->_lib_rms = mc->load_library("rms_norm_bf16");
  m->_lib_rope = mc->load_library("rope_bf16");
  m->_lib_attn = mc->load_library("attn_steel");
  m->_lib_mma = mc->load_library("dense_gemm_mma_bf16");
  if (m->_quant_bits > 0) {
    m->_lib_dequant = mc->load_library("affine_dequant_bf16");
    m->_lib_qmm = mc->load_library("affine_qmm_steel_bf16");
  }
  if (mc->supports_matrix_cores()) {
    m->_lib_attn_nax = mc->load_library("attn_steel_nax");
  }
  m->_fn_gemm_t = m->_lib_gemm.function("dense_gemm_t_f16");
  m->_fn_gemm_bias = m->_lib_gemm.function("dense_gemm_bias_f16");
  m->_fn_gemm_bm64 = m->_lib_gemm.function("dense_gemm_t_bm64_f16");
  m->_fn_gemm_bm64bn64 = m->_lib_gemm.function("dense_gemm_t_bm64bn64_f16");
  m->_fn_ln_plain = m->_lib_elt.function("layer_norm_plain_f16");
  m->_fn_adaln = m->_lib_elt.function("adaln_modulate_f16");
  m->_fn_adaln4 = m->_lib_elt.function("adaln_modulate_v4_f16");
  m->_fn_gated_tanh = m->_lib_elt.function("gated_residual_tanh_f16");
  m->_fn_gated_tanh4 = m->_lib_elt.function("gated_residual_tanh_v4_f16");
  m->_fn_swiglu = m->_lib_elt.function("swiglu_f16");
  m->_fn_swiglu4 = m->_lib_elt.function("swiglu_v4_f16");
  m->_fn_residual = m->_lib_elt.function("residual_add_f16");
  m->_fn_residual4 = m->_lib_elt.function("residual_add_v4_f16");
  m->_fn_bias_add = m->_lib_elt.function("bias_add_rows_f16");
  m->_fn_silu = m->_lib_elt.function("mul_sigmoid_f16");
  m->_fn_copy_rows = m->_lib_elt.function("copy_rect_f16");
  m->_fn_rms = m->_lib_rms.function("rms_norm_fast_f16");
  m->_fn_rms_rope = m->_lib_rope.function("rms_rope_half_ftab_tm_f16");
  if (m->_quant_bits > 0) {
    const std::string g = "g" + std::to_string(m->_quant_group);
    m->_fn_dequant4 = m->_lib_dequant.function("affine_dequant_w4" + g);
    m->_fn_dequant8 = m->_lib_dequant.function("affine_dequant_w8" + g);
    m->_fn_qmm4 = m->_lib_qmm.function("affine_qmm_steel_w4" + g);
    m->_fn_qmm8 = m->_lib_qmm.function("affine_qmm_steel_w8" + g);
  }
  m->_fn_gemm_mma = m->_lib_mma.function("dense_gemm_mma_t_n128_f16");
  m->_fn_gemm_mma_deep =
      m->_lib_mma.function("dense_gemm_mma_t_n128x256_f16");
  m->_fn_gemm_mma_tn2 =
      m->_lib_mma.function("dense_gemm_mma_t_n128x256_tn2_f16");
  m->_fn_gemm_mma_b = m->_lib_mma.function("dense_gemm_mma_t_n128_bias_f16");
  m->_fn_gemm_mma_deep_b =
      m->_lib_mma.function("dense_gemm_mma_t_n128x256_bias_f16");

  if (!m->_fn_gemm_t.valid() || !m->_fn_ln_plain.valid() ||
      !m->_fn_adaln.valid() || !m->_fn_gated_tanh.valid() ||
      !m->_fn_swiglu.valid() || !m->_fn_rms.valid() ||
      !m->_fn_rms_rope.valid() || !m->_fn_residual.valid() ||
      !m->_fn_silu.valid() || !m->_fn_copy_rows.valid() ||
      !m->_fn_bias_add.valid() || !m->_fn_gemm_bias.valid()) {
    return refuse("a required kernel did not build");
  }
  if (m->_quant_bits > 0 &&
      (!m->_fn_qmm4.valid() || !m->_fn_qmm8.valid())) {
    return refuse(fmt("no quantized GEMM for group {} -- this checkpoint "
                      "cannot be run (re-quantize at group 64)",
                      m->_quant_group)());
  }
  m->_steel_attn_ok = m->_lib_attn.valid();
  m->_use_attn_nax = m->_lib_attn_nax.valid() &&
                     mc->supports_matrix_cores() &&
                     std::getenv("VPIPE_IDEOGRAM46_NO_NAX_ATTN") == nullptr;
  if (!m->_steel_attn_ok && !m->_use_attn_nax) {
    return refuse("no flash attention kernel loaded");
  }
  m->_use_mma2 = mc->supports_matrix_cores() && m->_fn_gemm_mma.valid() &&
                 std::getenv("VPIPE_IDEOGRAM46_NO_MMA2") == nullptr;
  // SAGE, on the NAX flash kernel at bd256. Its prologue's quantizers
  // stop at head dim 128 on a host whose library predates the 256 pair,
  // and there the attention stays dense, said once.
  {
    if (const char* e = std::getenv("VPIPE_IDEOGRAM46_SAGE")) {
      m->_cfg.sage.enabled = std::atoi(e) != 0;
    }
    bool sage_fatal = false;
    m->_sage = MetalSageAttention::load_for_model(
        mc, /*bf16=*/true, m->_cfg.sage, "MetalIdeogram46Transformer",
        &sage_fatal);
    if (sage_fatal) {
      return refuse("sage_attn was asked for and its kernels did not "
                    "load");
    }
    const char* why = nullptr;
    if (m->_sage && !m->_use_attn_nax) {
      why = "the matrix-core flash entry is unavailable here";
    } else if (m->_sage &&
               m->_cfg.head_dim > m->_sage->max_head_dim()) {
      why = "this host's library predates the head-dim-256 int8 "
            "quantizers";
    }
    if (why != nullptr) {
      if (mc->session() != nullptr) {
        mc->session()->log_normal(fmt(
            "MetalIdeogram46Transformer: sage_attn is off -- {}", why));
      }
      m->_sage.reset();
    }
  }
  if (const char* t = std::getenv("VPIPE_IDEOGRAM46_GEMM_TILE")) {
    m->_gemm_tile = std::atoi(t);
  }
  // THE ANE TIERS (Config::ane_ffn / ane_qkv). Never on a rank: its share
  // is a slice of the checkpoint's widths, the modules are not.
  if (const char* e = std::getenv("VPIPE_IDEOGRAM46_ANE")) {
    m->_cfg.ane_ffn = std::atoi(e) != 0;
  }
  if (const char* e = std::getenv("VPIPE_IDEOGRAM46_ANE_ROWS")) {
    m->_cfg.ane_rows = (float)std::atof(e);
  }
  if (const char* e = std::getenv("VPIPE_IDEOGRAM46_ANE_QKV")) {
    m->_cfg.ane_qkv = std::atoi(e) != 0;
  }
  if (!m->_cfg.ane_ffn || m->_cfg.tp.active()) {
    m->_cfg.ane_ffn = m->_cfg.ane_qkv = false;
    m->_cfg.ane_int8 = m->_cfg.ane_int8_plain = false;
  }
  if (m->_gemm_tile == 2 && !m->_fn_gemm_bm64bn64.valid()) {
    m->_gemm_tile = 1;
  }
  if (m->_gemm_tile == 1 && !m->_fn_gemm_bm64.valid()) {
    m->_gemm_tile = 0;
  }
  {
    auto i8 = std::make_unique<I8GemmContext>(mc, cfg.i8_gemm,
                                              /*bf16=*/true);
    i8->set_tier(cfg.i8_tier >= 2   ? I8GemmContext::Tier::kToken
                 : cfg.i8_tier == 1 ? I8GemmContext::Tier::kFast
                                    : I8GemmContext::Tier::kAccurate);
    i8->set_token_rotation(cfg.i8_tier == 2);
    i8->set_autotune(cfg.autotune);
    if (i8->enabled()) { m->_i8 = std::move(i8); }
  }
  // THE FAST OR TOKEN TIER for the blocks' seven sequence projections:
  // g64 packs (w8, w4, or a mixed one) and dense checkpoints, on the
  // matrix-core route. The modulation (one row) and the model-level
  // linears stay on the accurate route. Not beside the ANE tiers: their
  // stagers read a weight dense or affine, and the held layout is
  // neither (the projections then run the accurate route).
  m->_fast = m->_i8 && m->_use_mma2 &&
             m->_i8->tier() != I8GemmContext::Tier::kAccurate &&
             (m->_quant_bits == 0 || m->_quant_group == 64) &&
             !m->_cfg.ane_ffn &&
             m->_i8->fast_group(m->_cfg.hidden) > 0;
  if (m->_i8 && !m->_fast && m->_cfg.ane_ffn &&
      m->_i8->tier() != I8GemmContext::Tier::kAccurate &&
      mc->session() != nullptr) {
    mc->session()->info(fmt(
        "MetalIdeogram46Transformer: the int8 tier's held layout is off "
        "beside the ANE tiers (their stagers read dense or affine "
        "weights); the projections take the accurate int8 route"));
  }
  if (m->_fast && mc->session() != nullptr) {
    const int fg = m->_i8->fast_group(m->_cfg.hidden);
    mc->session()->info(fmt(
        "MetalIdeogram46Transformer: the blocks' projections take the {}{}",
        fg == I8GemmContext::kTokenGroup
            ? std::string(m->_i8->token_rotated()
                              ? "TOKEN int8 tier (per channel x per token, "
                                "Hadamard-256 rotated"
                              : "TOKEN int8 tier (per channel x per token") +
                  "; " + m->_i8->token_kernel() + " GEMM)"
            : fmt("FAST int8 tier (rotated, group {})", fg)(),
        stream_blocks && m->_quant_bits == 0
            ? "; a streamed dense block is quantized after each refill"
            : ""));
  }

  // A RANK (Config::tp): its share of every block, streamed then kept
  // as the whole model's are; its adapters bound whole and cut alike.
  const bool rank = m->_cfg.tp.active();
  if (rank) {
    const TpShare& t = m->_cfg.tp;
    if (t.n_heads != m->_cfg.n_heads || t.n_ffn != m->_cfg.ffn ||
        t.heads() <= 0 || t.ffn() <= 0) {
      return refuse(fmt("tensor_parallel: a share of {} heads and {} "
                        "feed-forward rows does not fit this model's {} "
                        "and {}", t.n_heads, t.n_ffn, m->_cfg.n_heads,
                        m->_cfg.ffn)());
    }
    if (mc->session() != nullptr) {
      mc->session()->log_normal(fmt(
          "MetalIdeogram46Transformer: rank {} of {}: heads [{}, {}) of "
          "{}, feed-forward rows [{}, {}) of {}{}", t.rank, t.ranks,
          t.head0, t.head1, t.n_heads, t.ffn0, t.ffn1, t.n_ffn,
          stream_blocks ? ", streamed then kept" : ""));
    }
  }
  if (!m->load_fixed_(*m->_ws)) {
    return refuse("the model-level weights are incomplete");
  }
  m->_wire.open(mc);
  const int NL = m->_cfg.n_layers;
  m->_blocks.resize((std::size_t)NL);
  if (stream_blocks) {
    m->configure_slots_();
    if (rank) { m->_slots.disable(); }
  } else {
    for (int L = 0; L < NL; ++L) {
      std::string terr;
      Block& b = m->_blocks[(std::size_t)L];
      const bool ok =
          rank ? m->load_tp_block_(*m->_ws, L, b, Retain::Cached, &terr)
               : m->load_block_(*m->_ws, L, b, Retain::Cached);
      if (!ok) {
        return refuse(fmt("block {} is incomplete{}", L,
                          terr.empty() ? "" : " (" + terr + ")")());
      }
    }
  }
  if (!m->bind_loras_(loras) && mc->session() != nullptr) {
    mc->session()->warn(fmt(
        "MetalIdeogram46Transformer: the LoRA applier did not load; the "
        "adapters are ignored and the base model runs"));
  }
  if (rank) {
    std::string lerr;
    if (!m->tp_cut_lora_(&lerr)) {
      return refuse("tensor_parallel: " + lerr);
    }
  }
  if (mc->session() != nullptr) {
    mc->session()->log_normal(fmt(
        "MetalIdeogram46Transformer: {} blocks, hidden {}, {} heads x {}, "
        "ffn {}, conditioning {} wide, {}{}{}{}{}",
        NL, m->_cfg.hidden, m->_cfg.n_heads, m->_cfg.head_dim,
        m->_cfg.ffn, m->_cfg.llm_dim,
        m->_quant_bits > 0
            ? "w" + std::to_string(m->_quant_bits) + " g" +
                  std::to_string(m->_quant_group)
            : std::string(m->_src_f32 ? "f32 -> bf16" : "bf16"),
        stream_blocks ? ", streaming" : "",
        m->_use_mma2 ? ", matmul2d" : "",
        !m->_use_attn_nax ? ", steel attention"
        : !m->_sage       ? ", NAX attention"
        : m->_sage->pv8_for(m->_cfg.sage)
            ? ", NAX attention, sage (int8 QK + P*V)"
            : ", NAX attention, sage (int8 QK)",
        !m->_i8       ? (cfg.i8_gemm ? ", i8 REQUESTED BUT UNAVAILABLE" : "")
        : m->_fast    ? (m->_i8->tier() == I8GemmContext::Tier::kToken
                             ? (m->_i8->token_rotated() ? ", i8 token"
                                                        : ", i8 token_plain")
                             : ", i8 fast")
                      : ", i8 accurate"));
  }
  return m;
}

// ---- LoRA --------------------------------------------------------------

namespace {

// The adapter modules a file carries: distinct names in front of an A
// factor (`.lora_A` or kohya's `.lora_down`), whatever the prefix.
int
lora_file_modules_(const std::string& path)
{
  auto w = MetalLlamaWeights::open(path);
  if (!w.has_value()) { return 0; }
  std::set<std::string> mods;
  for (const std::string& n : w->tensor_names()) {
    for (const char* m : {".lora_A", ".lora_down"}) {
      const std::size_t at = n.find(m);
      if (at != std::string::npos) {
        mods.insert(n.substr(0, at));
        break;
      }
    }
  }
  return (int)mods.size();
}

}  // namespace

bool
MetalIdeogram46Transformer::bind_loras_(const std::vector<LoraSpec>& loras)
{
  if (loras.empty()) { return true; }
  if (!_lora.init(_mc, _use_mma2) || !_lora.valid()) { return false; }
  const int NL = _cfg.n_layers;
  int slot = 0;
  for (const LoraSpec& spec : loras) {
    if (slot >= kMaxLoraSlots) { break; }
    _lora_mod[slot].clear();
    _lora_bound[slot] = 0;
    _lora_scale[slot] = 0.0f;
    _lora_rank_prefix[slot] = _lora_rank_total;
    if (spec.path.empty()) {
      ++slot;
      continue;
    }
    std::string err;
    auto ad = lora::Adapter::open(spec.path, _mc, &err,
                                  lora::remap_ai_toolkit_module);
    if (ad == nullptr) {
      if (_mc->session() != nullptr) {
        _mc->session()->warn(fmt(
            "MetalIdeogram46Transformer: lora '{}' did not open: {}",
            spec.path, err.empty() ? "unreadable" : err));
      }
      ++slot;
      continue;
    }
    _lora_mod[slot].resize((std::size_t)NL);
    _lora_top[slot] = TopLora{};
    const int H = _cfg.hidden, F = _cfg.ffn, AD = _cfg.adaln_dim;
    // Two spellings of the attention, both published: diffusers' split
    // to_q / to_k / to_v and to_out.0 (its trainer's default targets,
    // with w1 / w2 / w3), and the original repository's FUSED
    // `attention.qkv` (rows [q; k; v], one A) and `attention.o` -- the
    // layout diffusers' own Ideogram converter reads. A fused adapter is
    // bound once at [3H, H] and handed to the three projections as one
    // A and B's three row bands (subviews): x A^T is computed per
    // projection, the product the same.
    int fused = 0;
    for (int L = 0; L < NL; ++L) {
      const std::string p = prefix_(L);
      BlockLora& d = _lora_mod[slot][(std::size_t)L];
      if (!ad->has(p + "attention.to_q") &&
          ad->has(p + "attention.qkv")) {
        lora::Factors f;
        if (ad->bind(p + "attention.qkv", 3 * H, H, &f) && !f.banded()) {
          const std::size_t band =
              (std::size_t)H * (std::size_t)f.rank * 2;
          lora::Factors* dst[3] = {&d.q, &d.k, &d.v};
          for (int i = 0; i < 3; ++i) {
            dst[i]->a = f.a.subview(0, f.a.byte_size());
            dst[i]->b = f.b.subview((std::size_t)i * band, band);
            dst[i]->rank = f.rank;
          }
          ++fused;
        }
      } else {
        ad->bind(p + "attention.to_q", H, H, &d.q);
        ad->bind(p + "attention.to_k", H, H, &d.k);
        ad->bind(p + "attention.to_v", H, H, &d.v);
      }
      if (!ad->bind(p + "attention.to_out.0", H, H, &d.o)) {
        ad->bind(p + "attention.o", H, H, &d.o);
      }
      ad->bind(p + "feed_forward.w1", F, H, &d.w1);
      ad->bind(p + "feed_forward.w3", F, H, &d.w3);
      ad->bind(p + "feed_forward.w2", H, F, &d.w2);
      ad->bind(p + "adaln_modulation", 4 * H, AD, &d.ada);
    }
    TopLora& t = _lora_top[slot];
    ad->bind("llm_cond_proj", H, _cfg.llm_dim, &t.llm);
    ad->bind("ref_latent_proj", H, _cfg.ref_in_channels, &t.ref);
    ad->bind("input_proj", H, _cfg.in_channels, &t.in);
    ad->bind("t_embedding.mlp_in", H, H, &t.t_in);
    ad->bind("t_embedding.mlp_out", H, H, &t.t_out);
    ad->bind("adaln_proj", AD, H, &t.ada_proj);
    ad->bind("final_layer.adaln_modulation", H, AD, &t.fin_ada);
    ad->bind("final_layer.linear", _cfg.in_channels, H, &t.fin_lin);
    _lora_bound[slot] = ad->modules();
    // What the file carries against what bound: a module this family
    // has no projection for would otherwise drop out without a word.
    const int carried = lora_file_modules_(spec.path);
    if (_mc->session() != nullptr && carried > ad->modules() &&
        ad->modules() > 0) {
      _mc->session()->warn(fmt(
          "MetalIdeogram46Transformer: lora '{}' carries {} modules and "
          "{} bound ({} skipped by shape); the rest name projections this "
          "model does not have", spec.path, carried, ad->modules(),
          ad->skipped()));
    }
    if (fused > 0 && _mc->session() != nullptr) {
      _mc->session()->log_normal(fmt(
          "MetalIdeogram46Transformer: lora '{}' -- {} fused attention.qkv "
          "modules split into q / k / v", spec.path, fused));
    }
    _lora_scale[slot] = spec.scale;
    _lora_rank_total += ad->max_rank();
    if (_mc->session() != nullptr) {
      _mc->session()->log_normal(fmt(
          "MetalIdeogram46Transformer: {}",
          ad->summary(spec.path, spec.scale)));
      if (ad->modules() == 0) {
        _mc->session()->warn(fmt(
            "MetalIdeogram46Transformer: lora '{}' bound NO modules -- it "
            "is for a different model, or its names are in a convention "
            "this family does not map yet", spec.path));
      }
    }
    ++slot;
  }
  _lora_slots = slot;
  return true;
}

lora::Stack
MetalIdeogram46Transformer::lora_top_(lora::Factors TopLora::* which) const
{
  lora::Stack st;
  for (int i = 0; i < _lora_slots; ++i) {
    if (_lora_mod[i].empty()) { continue; }
    st.add(_lora_top[i].*which, _lora_scale[i],
           _lora_scratch_rows * (std::size_t)_lora_rank_prefix[i]);
  }
  return st;
}

lora::Stack
MetalIdeogram46Transformer::lora_for_(int L,
                                      lora::Factors BlockLora::* which) const
{
  lora::Stack st;
  for (int i = 0; i < _lora_slots; ++i) {
    const std::vector<BlockLora>& v = _lora_mod[i];
    if (L < 0 || L >= (int)v.size()) { continue; }
    st.add(v[(std::size_t)L].*which, _lora_scale[i],
           _lora_scratch_rows * (std::size_t)_lora_rank_prefix[i]);
  }
  return st;
}

void
MetalIdeogram46Transformer::set_lora_scale(int slot, float s)
{
  if (slot < 0 || slot >= kMaxLoraSlots) { return; }
  _lora_scale[slot] = s;
}

int
MetalIdeogram46Transformer::lora_modules(int slot) const
{
  if (slot < 0 || slot >= kMaxLoraSlots) { return 0; }
  return _lora_bound[slot];
}

// ---- forward -----------------------------------------------------------

std::vector<float>
MetalIdeogram46Transformer::time_proj_(float t) const
{
  // EmbedScalar: bf16(t) in f32, 1e4 * t, then sin | cos over
  // exp(-arange(half) * ln(1e4) / (half - 1)) -- all float32, as torch
  // computes it.
  const int D = _cfg.hidden;
  const int half = D / 2;
  std::vector<float> out((std::size_t)D, 0.0f);
  const float tb = bf16_to_f32_(f32_to_bf16_(t));
  const float scaled = 1e4f * tb;
  const float step = (float)(std::log(1e4) / (double)(half - 1));
  for (int i = 0; i < half; ++i) {
    const float f = std::exp((float)i * -step);
    const float a = scaled * f;
    out[(std::size_t)i] = std::sin(a);
    out[(std::size_t)(half + i)] = std::cos(a);
  }
  return out;
}

bool
MetalIdeogram46Transformer::fast_shared_(ComputeEncoder& enc,
                                         const SharedBuffer& x,
                                         std::size_t xe, int M, int K,
                                         std::initializer_list<FastOut> outs)
{
  if (!_i8 || outs.size() < 2 ||
      std::getenv("VPIPE_IDEOGRAM46_NO_FAST_SHARE") != nullptr) {
    return false;
  }
  const int gc = outs.begin()->w->gc;
  for (const FastOut& o : outs) {
    const QWeight& w = *o.w;
    if (!w.quantized || w.gc <= 0 || w.gc != gc || o.adapted ||
        M > mma_row_band(o.n, K) || !_i8->fast_accepts(M, o.n, K)) {
      return false;
    }
  }
  if (!_i8->quantize_fast(enc, x, xe, M, K, gc)) { return false; }
  for (const FastOut& o : outs) {
    const SharedBuffer* c = nullptr;
    const SharedBuffer* cs = nullptr;
    if (!fast_operand_(enc, *o.w, &c, &cs) ||
        !_i8->gemm_fast_quantized(enc, *c, *cs, gc, SharedBuffer{}, *o.y,
                                  o.ye, M, o.n, K)) {
      // Unreachable after the checks above; a hole would be silent, so
      // the forward reports it.
      _fast_failed = true;
    }
    ++_i8_gemms;
    ++_fast_gemms;
    _flops.gemm(M, o.n, K);
  }
  return true;
}

bool
MetalIdeogram46Transformer::gemm_mma_(ComputeEncoder& enc,
                                      const SharedBuffer& xin,
                                      std::size_t xe, const QWeight& w,
                                      const SharedBuffer& y, std::size_t ye,
                                      int M, int N, int K,
                                      const SharedBuffer* bias) const
{
  if (!_use_mma2 || N < 16) { return false; }
  auto add_bias = [&]() {
    enc.set_function(_fn_bias_add);
    enc.set_buffer(0, y, ye * 2); enc.set_buffer(1, *bias);
    enc.set_constant(2, N); enc.set_constant(3, M * N);
    enc.dispatch({(unsigned)((std::size_t)M * N), 1, 1}, {256, 1, 1});
  };
  if (M > mma_row_band(N, K)) { return false; }
  // THE FAST / TOKEN TIER's GEMM (a weight held in its layout, or a w4
  // pack converted per call), at the int8 route's own floor; below it the
  // weight dequantizes and takes the dense tile.
  if (_i8 && w.quantized && w.gc > 0 && _i8->fast_accepts(M, N, K)) {
    const SharedBuffer* c = nullptr;
    const SharedBuffer* cs = nullptr;
    if (fast_operand_(enc, w, &c, &cs) &&
        _i8->gemm_fast(enc, xin, xe, *c, *cs, w.gc, SharedBuffer{}, y, ye,
                       M, N, K)) {
      ++_i8_gemms;
      ++_fast_gemms;
      if (bias != nullptr) { add_bias(); }
      return true;
    }
  }
  if (M < kMmaMinM) { return false; }
  const SharedBuffer* wdense = &w.w;
  if (w.quantized && w.gc > 0) {
    if (!fast_dense_(enc, w, N, K)) { return false; }
    wdense = &_w_deq;
  } else if (w.quantized) {
    const metal_compute::ComputeFunction& dq =
        (w.bits == 8) ? _fn_dequant8 : _fn_dequant4;
    if (!dq.valid()) { return false; }
    const std::size_t need = (std::size_t)N * K * 2;
    if (_w_deq.empty() || _w_deq.byte_size() < need) {
      _w_deq = _mc->make_shared_buffer(need);
      if (_w_deq.empty()) { return false; }
    }
    enc.set_function(dq);
    enc.set_buffer(0, w.codes); enc.set_buffer(1, w.scales);
    enc.set_buffer(2, w.qbias); enc.set_buffer(3, _w_deq);
    enc.set_constant(4, K); enc.set_constant(5, N);
    const unsigned words = (unsigned)(w.bits == 8 ? (K / 4) : (K / 8));
    enc.dispatch({words, (unsigned)N, 1}, {64, 1, 1});
    wdense = &_w_deq;
  }
  if (_i8 && _i8->gemm(enc, xin, xe, *wdense, y, ye, M, N, K)) {
    ++_i8_gemms;
    if (bias != nullptr) { add_bias(); }
    return true;
  }
  int RN = 256;
  const metal_compute::ComputeFunction* fn = &_fn_gemm_mma_deep;
  if (K < 6144) {
    fn = &_fn_gemm_mma;
    RN = 128;
  } else if (K < 12288 && _fn_gemm_mma_tn2.valid()) {
    fn = &_fn_gemm_mma_tn2;
    RN = 512;
  }
  // A bias rides the tile's f32 destination where a bias twin exists
  // (the 128- and 256-wide tiles; the deep-K split tile takes the 256).
  bool fused = false;
  if (bias != nullptr) {
    const metal_compute::ComputeFunction* fb =
        K < 6144 ? &_fn_gemm_mma_b : &_fn_gemm_mma_deep_b;
    if (fb->valid()) {
      fn = fb;
      RN = K < 6144 ? 128 : 256;
      fused = true;
    }
  }
  if (!fn->valid()) { return false; }
  enc.set_function(*fn);
  enc.set_buffer(0, xin, xe * 2);
  enc.set_buffer(1, *wdense);
  enc.set_buffer(2, fused ? *bias : *wdense);
  enc.set_buffer(3, y, ye * 2);
  enc.set_constant(4, K); enc.set_constant(5, N); enc.set_constant(6, M);
  enc.set_constant(7, fused ? 1 : 0);
  enc.dispatch({(unsigned)(((N + RN - 1) / RN) * 256),
                (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
  if (bias != nullptr && !fused) { add_bias(); }
  return true;
}

SharedBuffer
MetalIdeogram46Transformer::forward(const Request& req, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return SharedBuffer{};
  };
  if (err != nullptr) { err->clear(); }
  if (req.layout == nullptr || req.img == nullptr || req.llm == nullptr) {
    return fail("ideogram46 forward: missing input");
  }
  const ideogram46::Layout& lay = *req.layout;
  // A RANK (Config::tp) runs its share's heads and feed-forward rows: NH
  // and F are its own, HI its heads' width; H stays the model's.
  const bool rank = _cfg.tp.active();
  const int H = _cfg.hidden, Hd = _cfg.head_dim;
  const int NH = rank ? _cfg.tp.heads() : _cfg.n_heads;
  const int HI = NH * Hd;
  const int F = rank ? _cfg.tp.ffn() : _cfg.ffn, NL = _cfg.n_layers;
  const int R = lay.rows(), TXT = lay.text, REF = lay.ref_rows;
  const int IMG = lay.img_rows(), I0 = lay.img0(), RF0 = lay.ref0();
  const int PD = _cfg.in_channels;
  if (R <= 0 || IMG <= 0 || TXT <= 0 ||
      (int)lay.pos.size() != 3 * R) {
    return fail("ideogram46 forward: degenerate layout");
  }
  if (REF > 0 && req.ref == nullptr) {
    return fail("ideogram46 forward: the layout has reference rows and "
                "the request none");
  }
  if (req.llm->byte_size() < (std::size_t)TXT * _cfg.llm_dim * 2 ||
      req.img->byte_size() < (std::size_t)IMG * PD * 2 ||
      (REF > 0 &&
       req.ref->byte_size() < (std::size_t)REF * _cfg.ref_in_channels * 2)) {
    return fail("ideogram46 forward: an input is smaller than its layout");
  }
  if (rank && _tp_pipe == nullptr) {
    return fail("ideogram46 forward: a rank with no channel "
                "(begin_tp_generation)");
  }

  PerfAuxScope _perf(_mc->session(), kPerfLaneLLM, kGvidLlmDit,
                     kPerfLlmDitBegin, (std::uint64_t)R);

  MetalCompute* mc = _mc;
  const float eps = _cfg.norm_eps;
  auto buf = [&](std::size_t elems) {
    return mc->make_shared_buffer(elems * 2);
  };
  SharedBuffer joint = buf((std::size_t)R * H);
  SharedBuffer nrm = buf((std::size_t)R * H);
  SharedBuffer ob = buf((std::size_t)R * H);
  SharedBuffer qb = buf((std::size_t)R * HI);
  SharedBuffer kb = buf((std::size_t)R * HI);
  SharedBuffer vb = buf((std::size_t)R * HI);
  SharedBuffer ao = buf((std::size_t)R * HI);
  SharedBuffer ffg = buf((std::size_t)R * F);
  SharedBuffer ffu = buf((std::size_t)R * F);
  SharedBuffer llmn = buf((std::size_t)TXT * _cfg.llm_dim);
  SharedBuffer tin = buf((std::size_t)H);
  SharedBuffer te1 = buf((std::size_t)H);
  SharedBuffer tcond = buf((std::size_t)H);
  SharedBuffer ada = buf((std::size_t)_cfg.adaln_dim);
  SharedBuffer tsilu = buf((std::size_t)_cfg.adaln_dim);
  SharedBuffer mods = buf((std::size_t)4 * H);
  SharedBuffer outmod = buf((std::size_t)H);
  SharedBuffer zero = buf((std::size_t)H);
  SharedBuffer vel = buf((std::size_t)IMG * PD);
  SharedBuffer rcos, rsin;
  {
    std::vector<float> c, s;
    ideogram46::mrope_tables(lay, Hd, (double)_cfg.rope_theta,
                             _cfg.mrope_section, /*round_bf16=*/true, &c,
                             &s);
    rcos = mc->make_shared_buffer(c.size() * sizeof(float));
    rsin = mc->make_shared_buffer(s.size() * sizeof(float));
    if (!rcos.empty() && !rsin.empty()) {
      std::memcpy(rcos.contents(), c.data(), c.size() * sizeof(float));
      std::memcpy(rsin.contents(), s.data(), s.size() * sizeof(float));
    }
  }
  if (joint.empty() || nrm.empty() || ob.empty() || qb.empty() ||
      kb.empty() || vb.empty() || ao.empty() || ffg.empty() ||
      ffu.empty() || llmn.empty() || tin.empty() || te1.empty() ||
      tcond.empty() || ada.empty() || tsilu.empty() || mods.empty() ||
      outmod.empty() || zero.empty() || vel.empty() || rcos.empty() ||
      rsin.empty()) {
    return fail("ideogram46 forward: scratch allocation failed");
  }
  std::memset(zero.contents(), 0, zero.byte_size());
  {
    const std::vector<float> tp = time_proj_(req.t);
    auto* d = static_cast<std::uint16_t*>(tin.contents());
    for (int i = 0; i < H; ++i) { d[i] = f32_to_bf16_(tp[(std::size_t)i]); }
  }

  // A RANK'S EXCHANGE BUFFERS, grown HERE to this forward's widest band
  // (tp_row_bands; four lanes banded, one whole): a buffer replaced is
  // forgotten first, and forget() waits out the exchanges posted on it.
  // Nothing is pending between forwards.
  int tp_forced = 0, tp_lag = 1;
  const int tp_floor = rank ? tp_band_floor(_cfg.tp) : 0;
  std::string tp_err;
  if (rank) {
    if (const char* e = std::getenv("VPIPE_IDEOGRAM46_TP_BANDS")) {
      tp_forced = std::max(0, std::atoi(e));
    }
    if (const char* e = std::getenv("VPIPE_IDEOGRAM46_TP_LAG")) {
      tp_lag = std::atoi(e) == 0 ? 0 : 1;
    }
    int widest = 0;
    const auto bd = tp_row_bands(R, tp_floor, tp_forced);
    for (const auto& x : bd) { widest = std::max(widest, x.second); }
    const std::size_t pb = (std::size_t)widest * (std::size_t)H * 2;
    const int lanes = bd.size() > 1 ? 4 : 1;
    for (int k = 0; k < lanes; ++k) {
      if (!tp_buffer_(_tp_part[k], pb) || !tp_buffer_(_tp_recv[k], pb)) {
        return fail("ideogram46 forward: tensor parallel: no room for the "
                    "partial sums");
      }
    }
  }

  if (_i8) { _i8->tune_pending(mc); }
  _i8_gemms = 0;
  _fast_gemms = 0;
  _fast_failed = false;
  _ane_splits = 0;
  _ane_qkv_splits = 0;
  CommandStream stream = mc->make_command_stream();
  ComputeEncoder enc = stream.begin_compute();
  if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
  // A RANK'S EXCHANGES LEFT POSTED when the forward ends early -- a stop
  // between blocks, a failure -- their partials in work never committed,
  // would hold the GPU's waits and the worker: abandoned here, before the
  // encoder and stream go (declared after them).
  struct TpEnd {
    TpOverlap* pipe;
    ~TpEnd()
    {
      if (pipe != nullptr && pipe->pending()) {
        pipe->abandon("the forward ended early");
      }
    }
  } tp_end{rank ? _tp_pipe.get() : nullptr};
  _flops.begin();

  const bool prof = [] {
    const char* e = std::getenv("VPIPE_IDEOGRAM46_DIT_PROFILE");
    return e != nullptr && *e != '\0' && std::atoi(e) != 0;
  }();
  struct Bucket { const char* name; double ms; long marks; };
  std::vector<Bucket> pbuckets;
  long pmarks = 0;
  auto pclock = std::chrono::steady_clock::now();
  auto mark = [&](const char* bucket) {
    if (!prof) { return; }
    enc.end();
    _flops.flush(stream);
    std::string ge;
    (void)stream.commit().wait_ok(&ge);
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - pclock).count();
    ++pmarks;
    bool found = false;
    for (auto& b : pbuckets) {
      if (std::strcmp(b.name, bucket) == 0) {
        b.ms += ms;
        ++b.marks;
        found = true;
      }
    }
    if (!found) { pbuckets.push_back(Bucket{bucket, ms, 1}); }
    enc = stream.begin_compute();
    pclock = std::chrono::steady_clock::now();
  };
  // A test's look at an intermediate: commit, wait, hand the bytes over.
  auto tap = [&](const char* name, const SharedBuffer& b, std::size_t off,
                 std::size_t elems) -> bool {
    if (!req.trace) { return true; }
    enc.end();
    _flops.flush(stream);
    std::string ge;
    if (!stream.commit().wait_ok(&ge)) { return false; }
    req.trace(name, static_cast<const std::uint16_t*>(b.contents()) + off,
              elems);
    enc = stream.begin_compute();
    return enc.valid();
  };

  auto bias = [&](const SharedBuffer& b, const SharedBuffer& y,
                  std::size_t ye, int M, int N) {
    enc.set_function(_fn_bias_add);
    enc.set_buffer(0, y, ye * 2); enc.set_buffer(1, b);
    enc.set_constant(2, N); enc.set_constant(3, M * N);
    enc.dispatch({(unsigned)((std::size_t)M * N), 1, 1}, {256, 1, 1});
  };
  // y = x W^T (+ b): `bb` (or null) is the projection's bias, added to
  // the f32 product before its one rounding as the reference's biased
  // linear does -- in the steel tile's epilogue, or the matmul2d bias
  // tile's; a quantized pack's GEMM adds it in a pass after.
  auto lin = [&](const SharedBuffer& x, std::size_t xe, const QWeight& w,
                 const SharedBuffer& y, std::size_t ye, int M, int N, int K,
                 const lora::Stack& lf = lora::Stack{},
                 const SharedBuffer* bb = nullptr) {
    // An adapter's two GEMMs, counted at its rank as they are encoded:
    // t = x A^T (M x r x K), then y += s t B^T (M x N x r).
    auto lora_after = [&]() {
      if (lf.empty()) { return; }
      _lora.apply(enc, x, xe, lf, y, ye, M, N, K, kMmaMinM);
      for (int i = 0; i < lf.n; ++i) {
        const lora::Factors& f = *lf.s[i].f;
        _flops.gemm(M, f.rank, K);
        _flops.gemm(M, N, f.b_rank());
      }
    };
    _flops.gemm(M, N, K);
    if (gemm_mma_(enc, x, xe, w, y, ye, M, N, K, bb)) {
      lora_after();
      return;
    }
    // A fast-layout weight under the matrix tile's row floor: its dense
    // stand-in (the layout dequantized) through the steel tile.
    const bool fd = w.quantized && w.gc > 0;
    if (fd && !fast_dense_(enc, w, N, K)) {
      _fast_failed = true;
      return;
    }
    if (!w.quantized || fd) {
      int bm = 32, bn = 32;
      const metal_compute::ComputeFunction* fn = &_fn_gemm_t;
      if (M >= 128 && _gemm_tile == 1) {
        fn = &_fn_gemm_bm64;
        bm = 64;
      } else if (M >= 128 && _gemm_tile == 2) {
        fn = &_fn_gemm_bm64bn64;
        bm = 64;
        bn = 64;
      }
      const SharedBuffer& wd = fd ? _w_deq : w.w;
      enc.set_function(*fn);
      enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, wd);
      enc.set_buffer(2, bb != nullptr ? *bb : wd);
      enc.set_buffer(3, y, ye * 2);
      enc.set_constant(4, K); enc.set_constant(5, N);
      enc.set_constant(6, M); enc.set_constant(7, bb != nullptr ? 1 : 0);
      enc.dispatch({(unsigned)(((N + bn - 1) / bn) * 32),
                    (unsigned)(((M + bm - 1) / bm) * 2), 2}, {32, 2, 2});
      lora_after();
      return;
    }
    enc.set_function(w.bits == 8 ? _fn_qmm8 : _fn_qmm4);
    enc.set_buffer(0, w.codes); enc.set_buffer(1, w.scales);
    enc.set_buffer(2, w.qbias); enc.set_buffer(3, x, xe * 2);
    enc.set_buffer(4, y, ye * 2);
    enc.set_constant(5, K); enc.set_constant(6, N); enc.set_constant(7, M);
    enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                  (unsigned)(((M + 31) / 32) * 2), 2u}, {32, 2, 2});
    if (bb != nullptr) { bias(*bb, y, ye, M, N); }
    lora_after();
  };
  auto rms = [&](const SharedBuffer& x, std::size_t xe, const SharedBuffer& w,
                 const SharedBuffer& y, std::size_t ye, int rows, int D,
                 float e) {
    enc.set_function(_fn_rms);
    enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, w);
    enc.set_buffer(2, y, ye * 2);
    enc.set_constant(3, D); enc.set_constant(4, e);
    enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
  };
  auto silu = [&](const SharedBuffer& x, const SharedBuffer& y, int n) {
    enc.set_function(_fn_silu);
    enc.set_buffer(0, x); enc.set_buffer(1, x); enc.set_buffer(2, y);
    enc.set_constant(3, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
  };
  // y = x * (1 + scale), scale one [H] row.
  auto modulate = [&](const SharedBuffer& x, std::size_t xe,
                      const SharedBuffer& sc, std::size_t sce,
                      const SharedBuffer& y, std::size_t ye, int rows) {
    if ((H % 4) == 0 && _fn_adaln4.valid()) {
      enc.set_function(_fn_adaln4);
      enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, sc, sce * 2);
      enc.set_buffer(2, zero); enc.set_buffer(3, y, ye * 2);
      enc.set_constant(4, H / 4); enc.set_constant(5, rows);
      enc.dispatch({(unsigned)(H / 4), (unsigned)rows, 1}, {256, 1, 1});
      return;
    }
    enc.set_function(_fn_adaln);
    enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, sc, sce * 2);
    enc.set_buffer(2, zero); enc.set_buffer(3, y, ye * 2);
    enc.set_constant(4, H);
    enc.set_constant(5, (int)((std::size_t)rows * H));
    enc.dispatch({(unsigned)((std::size_t)rows * H), 1, 1}, {256, 1, 1});
  };
  // h += tanh(gate) * sub, gate one [H] row.
  auto gated = [&](const SharedBuffer& h, std::size_t he,
                   const SharedBuffer& gate, std::size_t ge,
                   const SharedBuffer& sub, std::size_t se, int rows) {
    if ((H % 4) == 0 && _fn_gated_tanh4.valid()) {
      enc.set_function(_fn_gated_tanh4);
      enc.set_buffer(0, h, he * 2); enc.set_buffer(1, gate, ge * 2);
      enc.set_buffer(2, sub, se * 2);
      enc.set_constant(3, H / 4); enc.set_constant(4, rows);
      enc.dispatch({(unsigned)(H / 4), (unsigned)rows, 1}, {256, 1, 1});
      return;
    }
    enc.set_function(_fn_gated_tanh);
    enc.set_buffer(0, h, he * 2); enc.set_buffer(1, gate, ge * 2);
    enc.set_buffer(2, sub, se * 2);
    enc.set_constant(3, H);
    enc.set_constant(4, (int)((std::size_t)rows * H));
    enc.dispatch({(unsigned)((std::size_t)rows * H), 1, 1}, {256, 1, 1});
  };
  auto resid = [&](const SharedBuffer& a, std::size_t ae,
                   const SharedBuffer& b, std::size_t be, int n) {
    if ((n % 4) == 0 && _fn_residual4.valid()) {
      enc.set_function(_fn_residual4);
      enc.set_buffer(0, a, ae * 2); enc.set_buffer(1, b, be * 2);
      enc.set_buffer(2, a, ae * 2); enc.set_constant(3, n / 4);
      enc.dispatch({(unsigned)(n / 4), 1, 1}, {256, 1, 1});
      return;
    }
    enc.set_function(_fn_residual);
    enc.set_buffer(0, a, ae * 2); enc.set_buffer(1, b, be * 2);
    enc.set_buffer(2, a, ae * 2); enc.set_constant(3, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
  };
  auto swiglu = [&](const SharedBuffer& g, const SharedBuffer& u,
                    const SharedBuffer& o, int n) {
    if ((n % 4) == 0 && _fn_swiglu4.valid()) {
      enc.set_function(_fn_swiglu4);
      enc.set_buffer(0, g); enc.set_buffer(1, u); enc.set_buffer(2, o);
      enc.set_constant(3, n / 4);
      enc.dispatch({(unsigned)(n / 4), 1, 1}, {256, 1, 1});
      return;
    }
    enc.set_function(_fn_swiglu);
    enc.set_buffer(0, g); enc.set_buffer(1, u); enc.set_buffer(2, o);
    enc.set_constant(3, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
  };
  // Row copies; a source stride of 0 broadcasts one row.
  auto copy_rows = [&](const SharedBuffer& src, std::size_t so,
                       const SharedBuffer& dst, std::size_t do_, int rows,
                       int row_elems, int sstride, int dstride) {
    if (rows <= 0) { return; }
    enc.set_function(_fn_copy_rows);
    enc.set_buffer(0, src); enc.set_buffer(1, dst);
    enc.set_constant(2, (int)so); enc.set_constant(3, (int)do_);
    enc.set_constant(4, rows); enc.set_constant(5, row_elems);
    enc.set_constant(6, sstride); enc.set_constant(7, dstride);
    enc.dispatch({(unsigned)((std::size_t)rows * row_elems), 1, 1},
                 {256, 1, 1});
  };
  auto ln_plain = [&](const SharedBuffer& x, std::size_t xe,
                      const SharedBuffer& y, std::size_t ye, int rows) {
    enc.set_function(_fn_ln_plain);
    enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, y, ye * 2);
    enc.set_constant(2, H);
    enc.set_constant(3, kCondEps);
    enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
  };
  // Per-head RMSNorm then the half-split rotary, in place, token-major.
  auto rms_rope = [&](const SharedBuffer& x, const SharedBuffer& gamma) {
    enc.set_function(_fn_rms_rope);
    enc.set_buffer(0, x);
    enc.set_buffer(1, rcos); enc.set_buffer(2, rsin);
    enc.set_buffer(3, gamma);
    enc.set_constant(4, NH); enc.set_constant(5, R);
    enc.set_constant(6, Hd); enc.set_constant(7, HI);
    enc.set_constant(8, kQkEps);
    enc.dispatch({32, (unsigned)R, (unsigned)NH}, {32, 1, 1});
  };

  // ---- attention: one dense pass over every row, token-major ----
  const bool nax = _use_attn_nax;
  const int A_BQ = nax ? 64 : 32;
  const int A_BK = nax ? 32 : 16;
  SharedBuffer aparams = mc->make_shared_buffer(sizeof(SteelAttnParams));
  if (aparams.empty()) { return fail("ideogram46 forward: no params"); }
  {
    auto* p = static_cast<SteelAttnParams*>(aparams.contents());
    std::memset(p, 0, sizeof(*p));
    p->B = 1; p->H = NH; p->D = Hd; p->qL = R; p->kL = R;
    p->gqa_factor = 1;
    p->scale = 1.0f / std::sqrt((float)Hd);
    p->NQ = (R + A_BQ - 1) / A_BQ; p->NK = (R + A_BK - 1) / A_BK;
    p->NQ_aligned = R / A_BQ; p->NK_aligned = R / A_BK;
    p->qL_rem = R - p->NQ_aligned * A_BQ;
    p->kL_rem = R - p->NK_aligned * A_BK;
    p->qL_off = 0;
    for (std::int64_t* s : {p->Q_strides, p->K_strides, p->V_strides,
                            p->O_strides}) {
      s[0] = (std::int64_t)R * HI;
      s[1] = Hd;
      s[2] = HI;
    }
  }
  // SAGE: every attention from sage.dense_layers on, on the NAX kernel
  // with the int8 QK (306) -- and the int8 P*V (308, 310) where the
  // prologue makes its operands (pv8_for; build from that, not the
  // config, or the function reads operands nobody wrote).
  const bool sage_on = _sage && nax && _cfg.sage.enabled &&
                       R >= kSageMinRows;
  const bool sage_pv8 = sage_on && _sage->pv8_for(_cfg.sage);
  _sage_calls = 0;
  auto attn_fn_for = [&](bool i8) -> const metal_compute::ComputeFunction* {
    const unsigned key = (nax ? 8u : 0u) | (i8 ? 4u : 0u) |
                         (i8 && sage_pv8 ? 16u : 0u) |
                         (((R % A_BQ) == 0) ? 2u : 0u) |
                         (((R % A_BK) == 0) ? 1u : 0u);
    auto it = _attn_fn.find(key);
    if (it == _attn_fn.end()) {
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, (R % A_BQ) == 0).set_bool(201, (R % A_BK) == 0)
          .set_bool(300, false).set_bool(301, false)
          .set_bool(302, false).set_bool(sage::kQkInt8Constant, i8);
      MetalSageAttention::pv8_constants(fc, i8 && sage_pv8);
      metal_compute::ComputeFunction fn =
          nax ? _lib_attn_nax.function("attn_steel_nax_h_bd256_bf16", fc)
              : _lib_attn.function("attn_steel_h_bd256_bf16", fc);
      it = _attn_fn.emplace(key, std::move(fn)).first;
    }
    return it->second.valid() ? &it->second : nullptr;
  };
  const metal_compute::ComputeFunction* attn_fn = attn_fn_for(false);
  if (attn_fn == nullptr) {
    return fail("ideogram46 forward: the head-dim-256 flash attention "
                "kernel did not specialize");
  }
  const metal_compute::ComputeFunction* attn_i8 =
      sage_on ? attn_fn_for(true) : nullptr;
  // The scratch, sized once at this forward's rows: every block's
  // prologue then reuses it (a forward at the same size builds nothing).
  if (attn_i8 != nullptr) {
    std::string rerr;
    if (!_sage->reserve(NH, NH, R, R, Hd, A_BQ, A_BK, sage_pv8, &rerr) &&
        mc->session() != nullptr) {
      mc->session()->log_debug(fmt(
          "ideogram46: sage scratch not reserved at {} rows ({})", R,
          rerr));
    }
  }
  bool sage_said = false;
  auto attention = [&](int L) {
    bool i8_ok = false;
    if (attn_i8 != nullptr && L >= _cfg.sage.dense_layers) {
      // q, k and v read in place, token-major [R, HI]: a head is Hd
      // columns of a row.
      const MetalSageAttention::Operand qo{&qb, 0, HI, Hd};
      const MetalSageAttention::Operand ko{&kb, 0, HI, Hd};
      const MetalSageAttention::Operand vo{&vb, 0, HI, Hd};
      std::string gerr;
      i8_ok = _sage->prepare(enc, qo, ko, NH, NH, R, R, Hd, A_BQ, A_BK,
                             _cfg.sage, &gerr, &vo);
      if (i8_ok && _sage->pv8_ready() != sage_pv8) { i8_ok = false; }
      if (!i8_ok && !sage_said && mc->session() != nullptr) {
        sage_said = true;
        mc->session()->log_debug(fmt(
            "ideogram46: sage declined block {} ({}); dense", L,
            gerr.empty() ? "no operands" : gerr));
      }
    }
    enc.set_function(i8_ok ? *attn_i8 : *attn_fn);
    enc.set_buffer(0, qb); enc.set_buffer(1, kb); enc.set_buffer(2, vb);
    enc.set_buffer(3, ao); enc.set_buffer(4, aparams);
    if (i8_ok) {
      _sage->bind(enc);
      ++_sage_calls;
    }
    enc.dispatch({(unsigned)(32 * ((R + A_BQ - 1) / A_BQ)),
                  (unsigned)(4 * NH), 1}, {32, 4, 1});
    _flops.attention(NH, (long long)R * R, Hd);
  };

  // The adapters' [rows, summed rank] scratch, before the first GEMM
  // that may carry one (the time path and the embedders do too).
  if (_lora_rank_total > 0) {
    _lora_scratch_rows = (std::size_t)R;
    _lora.ensure_scratch(_lora_scratch_rows *
                         (std::size_t)_lora_rank_total);
  }

  // ---- time ----
  // One row each: x W^T + b in f32, rounded once (lin_b), where the
  // weight is held dense -- model-quantize leaves these three dense, so
  // the quantized branch is for a pack written otherwise. An adapter on
  // one of them adds after the rounded output, as peft's does.
  auto lin_b = [&](const SharedBuffer& x, const QWeight& w,
                   const SharedBuffer& b, const SharedBuffer& y, int N,
                   int K, const lora::Stack& lf) {
    if (w.quantized || b.empty()) {
      lin(x, 0, w, y, 0, 1, N, K);
      if (!b.empty()) { bias(b, y, 0, 1, N); }
      if (!lf.empty()) {
        _lora.apply(enc, x, 0, lf, y, 0, 1, N, K, kMmaMinM);
        for (int i = 0; i < lf.n; ++i) {
          _flops.gemm(1, lf.s[i].f->rank, K);
          _flops.gemm(1, N, lf.s[i].f->b_rank());
        }
      }
      return;
    }
    _flops.gemm(1, N, K);
    enc.set_function(_fn_gemm_bias);
    enc.set_buffer(0, x); enc.set_buffer(1, w.w); enc.set_buffer(2, b);
    enc.set_buffer(3, y);
    enc.set_constant(4, 1); enc.set_constant(5, N); enc.set_constant(6, K);
    enc.set_constant(7, 1);
    enc.dispatch({(unsigned)(((N + 15) / 16) * 16), 16, 1}, {16, 16, 1});
    if (!lf.empty()) {
      _lora.apply(enc, x, 0, lf, y, 0, 1, N, K, kMmaMinM);
      for (int i = 0; i < lf.n; ++i) {
        _flops.gemm(1, lf.s[i].f->rank, K);
        _flops.gemm(1, N, lf.s[i].f->b_rank());
      }
    }
  };
  lin_b(tin, _t_in, _t_in_b, te1, H, H, lora_top_(&TopLora::t_in));
  silu(te1, te1, H);
  lin_b(te1, _t_out, _t_out_b, tcond, H, H, lora_top_(&TopLora::t_out));
  lin_b(tcond, _ada_proj, _ada_proj_b, ada, _cfg.adaln_dim, H,
        lora_top_(&TopLora::ada_proj));
  silu(ada, ada, _cfg.adaln_dim);
  silu(ada, tsilu, _cfg.adaln_dim);

  // ---- embed: [text | references | image] ----
  rms(*req.llm, 0, _llm_norm, llmn, 0, TXT, _cfg.llm_dim, kCondEps);
  lin(llmn, 0, _llm_proj, joint, 0, TXT, H, _cfg.llm_dim,
      lora_top_(&TopLora::llm), &_llm_proj_b);
  if (REF > 0) {
    lin(*req.ref, 0, _ref_proj, joint, (std::size_t)RF0 * H, REF, H,
        _cfg.ref_in_channels, lora_top_(&TopLora::ref), &_ref_proj_b);
  }
  lin(*req.img, 0, _in_proj, joint, (std::size_t)I0 * H, IMG, H, PD,
      lora_top_(&TopLora::in), &_in_proj_b);
  // h += image indicator (row 1 on image rows, row 0 elsewhere), then
  // the reference indicator (row 1 on reference rows), each one bf16
  // addition as the reference's two adds.
  copy_rows(_img_ind, 0, ob, 0, I0, H, 0, H);
  copy_rows(_img_ind, (std::size_t)H, ob, (std::size_t)I0 * H, IMG, H, 0,
            H);
  resid(joint, 0, ob, 0, R * H);
  copy_rows(_ref_ind, 0, ob, 0, RF0, H, 0, H);
  copy_rows(_ref_ind, (std::size_t)H, ob, (std::size_t)RF0 * H, REF, H, 0,
            H);
  copy_rows(_ref_ind, 0, ob, (std::size_t)I0 * H, IMG, H, 0, H);
  resid(joint, 0, ob, 0, R * H);
  if (!tap("t_cond", tcond, 0, (std::size_t)H) ||
      !tap("adaln", ada, 0, (std::size_t)_cfg.adaln_dim) ||
      !tap("h0", joint, 0, (std::size_t)R * H)) {
    return fail("ideogram46 forward: GPU failed in the embedding");
  }
  mark("embed");

  // ---- blocks ----
  struct SlotJoin {
    BlockSlots<Block>* s;
    bool on;
    ~SlotJoin() { if (on) { s->join(); } }
  } slot_join{&_slots, _stream_blocks};
  if (_stream_blocks) {
    (void)_slots.release_if_saturated(_blocks);
    _slots.begin_forward();
    if (_wire.on()) {
      if (_wire.retry(_mc, wire_retry_slack_())) {
        _resid.note_landscape_changed();
      }
      wire_fixed_(true);
    }
    const auto mbudget = mc->memory_budget();
    _resid.begin_forward(mbudget, [this]() -> std::size_t {
      return evict_tail_block_();
    });
    bool shortfall = false;
    if (_resid.count() > 0 &&
        _resid.self_compression_grew(mbudget.self_compressed)) {
      std::size_t examined = 0, incore = 0, paged_out = 0;
      resident_pages_(&examined, &incore, &paged_out);
      if (examined > 0 && incore < examined) {
        shortfall = true;
        const std::size_t freed = _resid.note_weight_residency(
            examined, incore,
            [this]() -> std::size_t { return evict_tail_block_(); });
        if (mc->session() != nullptr) {
          mc->session()->log_normal(fmt(
              "MetalIdeogram46Transformer: resident weights are only {}% "
              "in RAM ({} of {} sampled pages paged out, {} MB wired) -- "
              "released {} MB, now {} blocks resident",
              (int)(100.0 * (double)incore / (double)examined), paged_out,
              examined, _wire.wired_bytes() >> 20, freed >> 20,
              _resid.count()));
        }
      }
    }
    if (!shortfall) { _resid.note_healthy_forward(); }
  } else if (_wire.on() && _wire.retry(_mc, 0)) {
    wire_fixed_(true);
    for (Block& b : _blocks) { _wire.note_wired(_mc, wire_block_(b, true),
                                                0); }
  }
  const bool sprof =
      std::getenv("VPIPE_IDEOGRAM46_STREAM_PROFILE") != nullptr;
  double sp_read_ms = 0.0, sp_gpu_ms = 0.0;
  std::size_t sp_read_bytes = 0;
  int sp_blocks = 0;
  auto sp_now = [&]() {
    return sprof ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{};
  };
  auto sp_add = [&](double& acc, std::chrono::steady_clock::time_point t0) {
    if (sprof) {
      acc += std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - t0).count();
    }
  };

  for (int L = 0; L < NL; ++L) {
    if (_stream_stop && _stream_stop()) { return SharedBuffer{}; }
    const bool held = !_blocks[(std::size_t)L].qw.empty();
    const bool streaming = _stream_blocks && !held;
    const Block* b = nullptr;
    if (!streaming) {
      b = &_blocks[(std::size_t)L];
    } else {
      const auto rd0 = sp_now();
      b = _slots.acquire(L);
      if (b == nullptr) {
        return fail("ideogram46 forward: a streamed block did not load");
      }
      sp_add(sp_read_ms, rd0);
      if (sprof) {
        sp_read_bytes += _slots.last_bytes();
        ++sp_blocks;
      }
      mark("stream");
    }

    // THE ANE'S PLAN FOR THIS BLOCK (Config::ane_ffn / ane_qkv), decided
    // before anything is encoded because the staging rides under the
    // attention. Each tier plans independently: where one pays and the
    // other does not, the one that does is kept. (A rank runs neither.)
    AneFeedForward::Plan ane_plan = AneFeedForward::Plan::kGpu;
    if (_cfg.ane_ffn && ane_setup_(R) && ane_eligible_(L, *b)) {
      ane_plan = _ane->plan_block();
    }
    AneFeedForward::Plan qkv_plan = AneFeedForward::Plan::kGpu;
    if (_cfg.ane_qkv && ane_qkv_setup_(R) && ane_qkv_eligible_(L, *b)) {
      qkv_plan = _ane_qkv->plan_block();
    }
    if ((ane_plan != AneFeedForward::Plan::kGpu &&
         (L == 0 || _ane->needs_barrier())) ||
        (qkv_plan != AneFeedForward::Plan::kGpu &&
         (L == 0 || _ane_qkv->needs_barrier()))) {
      // An unsplit block commits nothing mid-block, so the split point's
      // drain would wait for every block queued before it: drain what is
      // queued FIRST. On the same stream (a fresh one is a new queue).
      enc.end();
      _flops.flush(stream);
      std::string ge;
      if (!stream.commit().wait_ok(&ge)) {
        return fail("ideogram46 forward: " + ge);
      }
      enc = stream.begin_compute();
      if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
    }
    // ONE ANE worker stages one job at a time: q/k/v are needed first, so
    // they stage first; the feed-forward's weights follow their join.
    if (qkv_plan == AneFeedForward::Plan::kSplit) {
      ane_qkv_stage_(L, *b);
    } else if (ane_plan == AneFeedForward::Plan::kSplit) {
      ane_stage_(L, *b);
    }

    _flops.flush(stream);
    if (_block_progress) {
      report_block(stream, _block_progress, L, NL);
    }

    lin(ada, 0, b->ada, mods, 0, 1, 4 * H, _cfg.adaln_dim,
        lora_for_(L, &BlockLora::ada), &b->ada_b);
    // attention
    rms(joint, 0, b->an1, nrm, 0, R, H, eps);
    modulate(nrm, 0, mods, 0, nrm, 0, R);
    mark("norm");
    {
      const lora::Stack lq = lora_for_(L, &BlockLora::q);
      const lora::Stack lk = lora_for_(L, &BlockLora::k);
      const lora::Stack lv = lora_for_(L, &BlockLora::v);
      // ---- the q/k/v split point ------------------------------------
      // `nrm` holds the attention input for every row: drain, START THE
      // ANE on the tail rows -- its output columns land in qb / kb / vb
      // at the rows they came from -- and only then encode the GPU's
      // head rows. The attention reads all of q/k/v, so the join comes
      // before it.
      const bool qkv_split = qkv_plan == AneFeedForward::Plan::kSplit;
      const bool qkv_probe = qkv_plan == AneFeedForward::Plan::kProbe;
      int q_rows = 0;
      double q_drain_ms = 0.0;
      if (qkv_split || qkv_probe) {
        enc.end();
        _flops.flush(stream);
        const auto t_d0 = std::chrono::steady_clock::now();
        std::string ge;
        if (!stream.commit().wait_ok(&ge)) {
          return fail("ideogram46 forward: " + ge);
        }
        q_drain_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_d0).count();
        if (qkv_split && _ane_qkv->join_stage(L)) {
          q_rows = _ane_qkv->begin(
              nrm,
              std::vector<AneFeedForward::OutSeg>{
                  {&qb, HI, 0}, {&kb, HI, 0}, {&vb, HI, 0}},
              R);
          if (q_rows > 0) { ++_ane_qkv_splits; }
        } else if (qkv_split && _mc->session() != nullptr) {
          _mc->session()->warn(fmt(
              "ideogram46: staging block {}'s q/k/v for the ANE failed; "
              "it keeps the GPU projections", L));
        }
        enc = stream.begin_compute();
        if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
      }
      const int qg = R - q_rows;
      const auto t_q0 = std::chrono::steady_clock::now();
      if (qg > 0 &&
          !fast_shared_(enc, nrm, 0, qg, H,
                        {{&b->qw, &qb, 0, HI, !lq.empty()},
                         {&b->kw, &kb, 0, HI, !lk.empty()},
                         {&b->vw, &vb, 0, HI, !lv.empty()}})) {
        lin(nrm, 0, b->qw, qb, 0, qg, HI, H, lq);
        lin(nrm, 0, b->kw, kb, 0, qg, HI, H, lk);
        lin(nrm, 0, b->vw, vb, 0, qg, HI, H, lv);
      }
      if (qkv_split || qkv_probe) {
        enc.end();
        _flops.flush(stream);
        std::string ge;
        if (!stream.commit().wait_ok(&ge)) {
          if (q_rows > 0) {
            (void)_ane_qkv->finish(L, R, 0.0, q_drain_ms);
          }
          return fail("ideogram46 forward: " + ge);
        }
        const double t_gpu = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_q0).count();
        if (qkv_probe) { _ane_qkv->note_probe(q_drain_ms, t_gpu); }
        // THE GPU FALLBACK: rows the ANE lost are projected here. `nrm`
        // is only the tier's input, so every row of it is still there.
        int q_lost = -1;
        if (!_ane_qkv->finish(L, R, t_gpu, q_drain_ms) && q_rows > 0) {
          q_lost = _ane_qkv->lost_row0();
          if (q_lost < 0 || q_lost >= R) {
            return fail("ideogram46 forward: the ANE lost block " +
                        std::to_string(L) + "'s q/k/v rows");
          }
        }
        enc = stream.begin_compute();
        if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
        if (q_lost >= 0) {
          const std::size_t xe = (std::size_t)q_lost * H;
          const std::size_t ye = (std::size_t)q_lost * HI;
          const int n = R - q_lost;
          lin(nrm, xe, b->qw, qb, ye, n, HI, H, lq);
          lin(nrm, xe, b->kw, kb, ye, n, HI, H, lk);
          lin(nrm, xe, b->vw, vb, ye, n, HI, H, lv);
        }
      }
      // The worker is free again: the feed-forward's weights now, so
      // they stage under the attention as they would alone.
      if (qkv_split && ane_plan == AneFeedForward::Plan::kSplit) {
        ane_stage_(L, *b);
      }
    }
    mark("gemm.qkv");
    rms_rope(qb, b->nq);
    rms_rope(kb, b->nk);
    mark("rope");
    attention(L);
    mark("attention");
    const lora::Stack lo = lora_for_(L, &BlockLora::o);
    const lora::Stack l1 = lora_for_(L, &BlockLora::w1);
    const lora::Stack l3 = lora_for_(L, &BlockLora::w3);
    const lora::Stack l2 = lora_for_(L, &BlockLora::w2);
    // The feed-forward over rows [r0, r0 + n) of `nrm` (normed and
    // modulated), its output into `out` from element `oe`: `ob` for the
    // whole model, a band's exchange buffer for a RANK. The gate / up
    // scratch is used from its first row whatever r0 is.
    auto gpu_ff = [&](int r0, int n, const SharedBuffer& out,
                      std::size_t oe) {
      const std::size_t e0 = (std::size_t)r0 * H;
      if (!fast_shared_(enc, nrm, e0, n, H,
                        {{&b->w1, &ffg, 0, F, !l1.empty()},
                         {&b->w3, &ffu, 0, F, !l3.empty()}})) {
        lin(nrm, e0, b->w1, ffg, 0, n, F, H, l1);
        lin(nrm, e0, b->w3, ffu, 0, n, F, H, l3);
      }
      // FUSED: the down projection's int8 input quantized straight from
      // gate and up, so the product is never stored -- the codes swiglu +
      // gemm_fast make. Not with an adapter on the down projection (it
      // reads the bf16 product). VPIPE_IDEOGRAM46_NO_SWIGLU_FUSE=1 the A/B.
      const QWeight& dw = b->w2;
      const SharedBuffer* dc = nullptr;
      const SharedBuffer* dcs = nullptr;
      if (_i8 && dw.quantized && dw.gc > 0 && l2.empty() &&
          n <= mma_row_band(H, F) &&
          std::getenv("VPIPE_IDEOGRAM46_NO_SWIGLU_FUSE") == nullptr &&
          _i8->fast_accepts(n, H, F) &&
          fast_operand_(enc, dw, &dc, &dcs) &&
          _i8->gemm_fast_swiglu(enc, ffg, 0, ffu, 0, *dc, *dcs, dw.gc, out,
                                oe, n, H, F)) {
        _flops.gemm(n, H, F);
        ++_i8_gemms;
        ++_fast_gemms;
        return;
      }
      swiglu(ffg, ffu, ffg, n * F);
      lin(ffg, 0, b->w2, out, oe, n, H, F, l2);
    };
    // A RANK'S BLOCK TAIL (Config::tp), from the attention's output on.
    // Its out projection and feed-forward are PARTIAL sums -- its heads'
    // and rows' share of the block's -- and the SANDWICH NORM (an2, fn2)
    // reads a sublayer's whole output, so each partial is completed by
    // the other ranks' sum BEFORE its post-norm and gate: two exchanges a
    // block. The rows are cut into bands (tp_row_bands: one, the block
    // whole, unless the share was given a floor), each band's partial
    // written straight into an EXCHANGE BUFFER and POSTED (TpOverlap):
    // the GPU signals it written, the worker hands it to the channel, and
    // the GPU waits for the others' sum only where it adds it. In GPU
    // order step i runs A(i) -- band i's out projection, posted -- then
    // B(i - 1) -- that band's sum added, normed and gated into the
    // residual, the feed-forward's norm and the feed-forward, posted --
    // then C(i - 2) -- that sum added, normed and gated.
    // VPIPE_IDEOGRAM46_TP_LAG=0 runs the steps band after band: no
    // overlap, the same arithmetic. Lanes 0 / 1 carry the attention's
    // partials, 2 / 3 the feed-forward's (a whole block: lane 0 both).
    auto rank_tail = [&]() -> bool {
      const auto tb = tp_row_bands(R, tp_floor, tp_forced);
      const int nb = (int)tb.size();
      const int la = nb > 1 ? 2 : 1, lf = nb > 1 ? 2 : 0;
      std::vector<std::uint64_t> va((std::size_t)nb), vc((std::size_t)nb);
      auto post = [&](int lane, int n) {
        const TpOverlap::Ticket t =
            _tp_pipe->post(lane, _tp_part[lane], _tp_recv[lane],
                           (std::size_t)n * (std::size_t)H * 2, _tp_seq++);
        // Between encoders, into the open command buffer: the signal
        // after the dispatch that wrote the partial.
        enc.end();
        stream.encode_signal(*t.ready, t.ready_at);
        enc = stream.begin_compute();
        return t.done_at;
      };
      auto await = [&](std::uint64_t v) {
        enc.end();
        stream.encode_wait(_tp_pipe->done(), v);
        enc = stream.begin_compute();
      };
      // The band's sum completed, post-normed and into the residual
      // through its gate (`gc`: the gate's chunk of `mods`).
      auto settle = [&](const SharedBuffer& p, const SharedBuffer& recv,
                        const SharedBuffer& post_norm, std::size_t gc,
                        int r0, int n) {
        resid(p, 0, recv, 0, n * H);
        rms(p, 0, post_norm, p, 0, n, H, eps);
        gated(joint, (std::size_t)r0 * H, mods, gc, p, 0, n);
      };
      auto step_a = [&](int k) {
        const int r0 = tb[(std::size_t)k].first;
        const int n = tb[(std::size_t)k].second;
        lin(ao, (std::size_t)r0 * HI, b->ow, _tp_part[k % la], 0, n, H, HI,
            lo);
        va[(std::size_t)k] = post(k % la, n);
      };
      auto step_b = [&](int k) {
        const int r0 = tb[(std::size_t)k].first;
        const int n = tb[(std::size_t)k].second;
        await(va[(std::size_t)k]);
        settle(_tp_part[k % la], _tp_recv[k % la], b->an2, (std::size_t)H,
               r0, n);
        const std::size_t ne = (std::size_t)r0 * H;
        rms(joint, ne, b->fn1, nrm, ne, n, H, eps);
        modulate(nrm, ne, mods, (std::size_t)2 * H, nrm, ne, n);
        gpu_ff(r0, n, _tp_part[lf + k % la], 0);
        vc[(std::size_t)k] = post(lf + k % la, n);
      };
      auto step_c = [&](int k) {
        const int r0 = tb[(std::size_t)k].first;
        const int n = tb[(std::size_t)k].second;
        await(vc[(std::size_t)k]);
        settle(_tp_part[lf + k % la], _tp_recv[lf + k % la], b->fn2,
               (std::size_t)3 * H, r0, n);
      };
      for (int i = 0; i < nb + 2 * tp_lag; ++i) {
        if (i < nb) { step_a(i); }
        if (i - tp_lag >= 0 && i - tp_lag < nb) { step_b(i - tp_lag); }
        if (i - 2 * tp_lag >= 0 && i - 2 * tp_lag < nb) {
          step_c(i - 2 * tp_lag);
        }
      }
      mark("tp");
      if (_tp_pipe->failed()) {
        tp_err = _tp_pipe->error();
        return false;
      }
      return true;
    };
    if (rank) {
      if (!rank_tail()) {
        if (_stream_stop && _stream_stop()) { return SharedBuffer{}; }
        return fail("ideogram46 forward: tensor parallel: " + tp_err);
      }
    } else {
      lin(ao, 0, b->ow, ob, 0, R, H, H, lo);
      mark("gemm.out");
      rms(ob, 0, b->an2, ob, 0, R, H, eps);
      gated(joint, 0, mods, (std::size_t)H, ob, 0, R);
      // feed-forward
      rms(joint, 0, b->fn1, nrm, 0, R, H, eps);
      modulate(nrm, 0, mods, (std::size_t)2 * H, nrm, 0, R);
      mark("norm");
      // ---- the ANE split point ----------------------------------------
      // `nrm` holds the feed-forward input for every row. THE ORDER IS
      // LOAD-BEARING: drain, START THE ANE on the tail rows, and only then
      // encode the GPU's -- started after the GPU's w1 / w3 were encoded
      // it would have only the down projection to hide behind.
      const bool ane_split = ane_plan == AneFeedForward::Plan::kSplit;
      const bool ane_probe = ane_plan == AneFeedForward::Plan::kProbe;
      int a_rows = 0;
      double a_drain_ms = 0.0;
      if (ane_split || ane_probe) {
        enc.end();
        _flops.flush(stream);
        const auto t_d0 = std::chrono::steady_clock::now();
        std::string ge;
        if (!stream.commit().wait_ok(&ge)) {
          return fail("ideogram46 forward: " + ge);
        }
        a_drain_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_d0).count();
        if (ane_split && _ane->join_stage(L)) {
          a_rows = _ane->begin(nrm, ob, R);
          if (a_rows > 0) { ++_ane_splits; }
        } else if (ane_split && _mc->session() != nullptr) {
          _mc->session()->warn(fmt(
              "ideogram46: staging block {}'s weights for the ANE failed; "
              "it keeps the GPU feed-forward", L));
        }
        enc = stream.begin_compute();
        if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
      }
      // The GPU's share. A probe block takes EVERY row: that is what
      // makes its time comparable with the split's.
      const int g_rows = R - a_rows;
      const auto t_g0 = std::chrono::steady_clock::now();
      if (g_rows > 0) { gpu_ff(0, g_rows, ob, 0); }
      // The GPU's rows DONE before the norm below reads the whole
      // tensor: this commit is the join, its time the balancer's.
      if (ane_split || ane_probe) {
        enc.end();
        _flops.flush(stream);
        std::string ge;
        if (!stream.commit().wait_ok(&ge)) {
          if (a_rows > 0) { (void)_ane->finish(L, R, 0.0, a_drain_ms); }
          return fail("ideogram46 forward: " + ge);
        }
        const double t_gpu = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_g0).count();
        if (ane_probe) { _ane->note_probe(a_drain_ms, t_gpu); }
        // THE GPU FALLBACK: `nrm` is only the tier's input, so the rows
        // it lost run again from it.
        int ff_lost = -1;
        if (!_ane->finish(L, R, t_gpu, a_drain_ms) && a_rows > 0) {
          ff_lost = _ane->lost_row0();
          if (ff_lost < 0 || ff_lost >= R) {
            return fail("ideogram46 forward: the ANE lost block " +
                        std::to_string(L) + "'s feed-forward rows");
          }
        }
        enc = stream.begin_compute();
        if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
        if (ff_lost >= 0) {
          gpu_ff(ff_lost, R - ff_lost, ob, (std::size_t)ff_lost * H);
        }
      }
      mark("gemm.ff");
      rms(ob, 0, b->fn2, ob, 0, R, H, eps);
      gated(joint, 0, mods, (std::size_t)3 * H, ob, 0, R);
      mark("norm");
    }
    if (L == 0 && !tap("h1", joint, 0, (std::size_t)R * H)) {
      return fail("ideogram46 forward: GPU failed in block 0");
    }

    if (streaming) {
      const auto gp0 = sp_now();
      enc.end();
      _flops.flush(stream);
      std::string ge;
      {
        CommandStream::Fence bf = stream.commit();
        int nxt = -1;
        for (int n = L + 1; n < NL; ++n) {
          if (_blocks[(std::size_t)n].qw.empty()) {
            nxt = n;
            break;
          }
        }
        _slots.prefetch(nxt);
        if (!bf.wait_ok(&ge)) { return fail("ideogram46 forward: " + ge); }
      }
      // KEPT bytes, not the slot's: a promotion drops a dense source and
      // dead pack scales, and converts a held w4 layout (clone_block_);
      // without slots (a RANK, or VPIPE_IDEOGRAM46_NO_SLOTS) it MOVES the
      // per-block fallback, so the keep pass runs after it either way.
      const std::size_t nb =
          _slots.last_bytes() > 0 ? kept_block_bytes_(*b) : 0;
      if (nb > 0 && _wire.wirable(nb) && _resid.admit(_mc, nb) &&
          _slots.promote_into(_blocks[(std::size_t)L])) {
        (void)keep_block_(_blocks[(std::size_t)L]);
        _wire.note_wired(_mc, wire_block_(_blocks[(std::size_t)L], true),
                         nb);
        _resid.note_admitted(nb);
      }
      sp_add(sp_gpu_ms, gp0);
      enc = stream.begin_compute();
      if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
    } else if (_stream_stop && kStopDrainBlocks > 0 &&
               ((L + 1) % kStopDrainBlocks) == 0 && L + 1 < NL) {
      enc.end();
      _flops.flush(stream);
      std::string ge;
      if (!stream.commit().wait_ok(&ge)) {
        return fail("ideogram46 forward: " + ge);
      }
      enc = stream.begin_compute();
      if (!enc.valid()) { return fail("ideogram46 forward: no encoder"); }
    }
  }

  // ---- final layer over the image rows ----
  lin(tsilu, 0, _final_ada, outmod, 0, 1, H, _cfg.adaln_dim,
      lora_top_(&TopLora::fin_ada), &_final_ada_b);
  ln_plain(joint, (std::size_t)I0 * H, nrm, 0, IMG);
  modulate(nrm, 0, outmod, 0, nrm, 0, IMG);
  lin(nrm, 0, _final_lin, vel, 0, IMG, PD, H, lora_top_(&TopLora::fin_lin),
      &_final_lin_b);
  enc.end();
  _flops.flush(stream);
  {
    std::string ge;
    if (!stream.commit().wait_ok(&ge)) {
      return fail("ideogram46 forward: " +
                  (ge.empty() ? std::string("GPU failed") : ge));
    }
  }
  // A rank whose exchange failed after its last block was encoded ran
  // on with wrong sums (TpOverlap releases its waits): said here.
  if (rank && _tp_pipe->failed()) {
    if (_stream_stop && _stream_stop()) { return SharedBuffer{}; }
    return fail("ideogram46 forward: tensor parallel: " +
                _tp_pipe->error());
  }
  if (_fast_failed) {
    return fail("ideogram46 forward: a fast-tier GEMM declined after its "
                "input was quantized");
  }
  if (_block_progress) {
    if (std::function<void()> pub = _block_progress(NL, NL)) { pub(); }
  }
  if (prof && mc->session() != nullptr) {
    double tot = 0.0;
    for (const auto& b : pbuckets) { tot += b.ms; }
    std::string line;
    for (const auto& b : pbuckets) {
      line += " | " + std::string(b.name) + " " +
              std::to_string((long)b.ms) + " ms (" +
              std::to_string(tot > 0.0 ? (int)(100.0 * b.ms / tot) : 0) +
              "%, " + std::to_string(b.marks) + " marks)";
    }
    mc->session()->log_normal(fmt(
        "Ideogram 4.6 DiT profile (rows {}, image {}, {} blocks, {}, {} "
        "marks -- each a commit AND a wait): total {} ms{}",
        R, IMG, NL, _use_mma2 ? "matmul2d" : "steel", pmarks, (long)tot,
        line));
  }
  if (sprof && sp_blocks > 0 && mc->session() != nullptr) {
    const double gbs = sp_read_ms > 0.0
        ? (double)sp_read_bytes / (sp_read_ms / 1000.0) / 1e9 : 0.0;
    mc->session()->log_normal(fmt(
        "MetalIdeogram46Transformer: streamed {} of {} blocks -- read {} "
        "ms ({} MB at {:.2f} GB/s), gpu {} ms", sp_blocks, NL,
        (long)sp_read_ms, sp_read_bytes >> 20, gbs, (long)sp_gpu_ms));
  }
  return vel;
}

// ---- memory figures ------------------------------------------------------

std::size_t
MetalIdeogram46Transformer::streaming_floor_bytes(const std::string& dir)
{
  if (dir.empty()) { return 0; }
  auto wts = MetalLlamaWeights::open_model(dir);
  if (!wts.has_value()) { return 0; }
  std::size_t trunk = 0;
  std::vector<std::size_t> blocks;
  bool any_f32 = false;
  const std::string pre = "layers.";
  for (const std::string& nm : wts->tensor_names()) {
    const auto* ti = wts->info(nm);
    const std::size_t nb = ti != nullptr ? (std::size_t)ti->nbytes : 0;
    if (ti != nullptr && ti->dtype == "F32") { any_f32 = true; }
    if (nm.rfind(pre, 0) != 0) {
      trunk += nb;
      continue;
    }
    const std::size_t dot = nm.find('.', pre.size());
    if (dot == std::string::npos) {
      trunk += nb;
      continue;
    }
    const std::size_t idx = (std::size_t)std::atol(
        nm.substr(pre.size(), dot - pre.size()).c_str());
    if (blocks.size() <= idx) { blocks.resize(idx + 1, 0); }
    blocks[idx] += nb;
  }
  std::size_t widest = 0;
  for (std::size_t b : blocks) { widest = std::max(widest, b); }
  if (widest == 0) { return 0; }
  std::size_t floor = trunk + 2 * widest;
  if (any_f32) { floor /= 2; }
  return floor;
}

// A RANK'S BLOCK as load_tp_block_ holds it: its share of the seven
// projections -- the int8 tier's layout where `fast` (the context as
// load() made it) converts it, a pack as stored, else bf16 -- and the
// norms and modulation whole.
std::size_t
MetalIdeogram46Transformer::tp_block_bytes_(const MetalLlamaWeights& src,
                                            const Config& c,
                                            const I8GemmContext* fast,
                                            const std::string& pfx)
{
  const TpShare& t = c.tp;
  const std::size_t H = (std::size_t)c.hidden;
  const std::size_t F = (std::size_t)c.ffn;
  const std::size_t hi = (std::size_t)t.heads() * (std::size_t)c.head_dim;
  const std::size_t f = (std::size_t)t.ffn();
  const bool pack = src.info(pfx + "attention.to_q.scales") != nullptr;
  // [rows] x [cols] of an [N, K] weight.
  auto proj = [&](const std::string& nm, std::size_t N, std::size_t K,
                  std::size_t rows, std::size_t cols) -> std::size_t {
    const auto* ci = src.info(nm + ".weight");
    const auto* si = src.info(nm + ".scales");
    const std::size_t share = rows * cols;
    const int fgc = fast != nullptr ? fast->fast_group((int)cols) : 0;
    const std::size_t layout =
        fgc > 0 ? share + I8GemmContext::fast_scale_bytes(
                              (int)rows, (int)cols, fgc)
                : 0;
    if (ci != nullptr && si != nullptr && si->shape.size() == 2 &&
        si->shape[1] > 0 && N * K > 0) {
      const std::size_t bits = (std::size_t)ci->nbytes * 8 / (N * K);
      const std::size_t g = std::max<std::size_t>(
          K / (std::size_t)si->shape[1], 1);
      const std::size_t as_pack = share * bits / 8 + 2 * (share / g) * 2;
      if (fgc > 0 && g == 64 && fast->fast_converts((int)bits, fgc) &&
          (bits == 8 || c.i8_hold_w4)) {
        return layout;
      }
      return as_pack;
    }
    return fgc > 0 && !pack ? layout : share * 2;
  };
  // A float tensor held bf16, or a pack's as stored.
  auto whole = [&](const std::string& nm) -> std::size_t {
    const auto* ti = src.info(nm);
    if (ti == nullptr) { return 0; }
    std::size_t n = 1;
    for (auto d : ti->shape) { n *= (std::size_t)d; }
    const bool fl = ti->dtype == "F32" || ti->dtype == "F16" ||
                    ti->dtype == "BF16";
    return fl ? n * 2 : (std::size_t)ti->nbytes;
  };
  std::size_t n = proj(pfx + "attention.to_q", H, H, hi, H) +
                  proj(pfx + "attention.to_k", H, H, hi, H) +
                  proj(pfx + "attention.to_v", H, H, hi, H) +
                  proj(pfx + "attention.to_out.0", H, H, H, hi) +
                  proj(pfx + "feed_forward.w1", F, H, f, H) +
                  proj(pfx + "feed_forward.w3", F, H, f, H) +
                  proj(pfx + "feed_forward.w2", H, F, H, f);
  for (const char* nm : {"attention.norm_q.weight", "attention.norm_k.weight",
                         "attention_norm1.weight", "attention_norm2.weight",
                         "ffn_norm1.weight", "ffn_norm2.weight"}) {
    n += whole(pfx + nm);
  }
  const std::string a = pfx + "adaln_modulation";
  n += whole(a + ".weight") + whole(a + ".bias");
  if (src.info(a + ".scales") != nullptr) {
    n += whole(a + ".scales") + whole(a + ".biases");
  }
  return n;
}

std::size_t
MetalIdeogram46Transformer::tp_held_bytes(const std::string& dir,
                                          const Config& c, MetalCompute* mc,
                                          std::size_t* floor)
{
  if (floor != nullptr) { *floor = 0; }
  if (!c.tp.active() || dir.empty()) { return 0; }
  auto wts = MetalLlamaWeights::open_model(dir);
  if (!wts.has_value()) { return 0; }
  // The int8 tier as load() decides it: matrix cores, a tier past
  // accurate, a dense checkpoint or a group-64 pack.
  std::unique_ptr<I8GemmContext> i8;
  if (mc != nullptr && c.i8_gemm && c.i8_tier > 0 &&
      mc->supports_matrix_cores() &&
      std::getenv("VPIPE_IDEOGRAM46_NO_MMA2") == nullptr) {
    i8 = std::make_unique<I8GemmContext>(mc, true, /*bf16=*/true);
    i8->set_tier(c.i8_tier >= 2   ? I8GemmContext::Tier::kToken
                 : c.i8_tier == 1 ? I8GemmContext::Tier::kFast
                                  : I8GemmContext::Tier::kAccurate);
    i8->set_token_rotation(c.i8_tier == 2);
    if (!i8->enabled() || i8->fast_group(c.hidden) <= 0) { i8.reset(); }
  }
  const std::string p0 = "layers.0.";
  if (i8 != nullptr) {
    const auto* si = wts->info(p0 + "attention.to_q.scales");
    if (si != nullptr && si->shape.size() == 2 && si->shape[1] > 0 &&
        c.hidden / (int)si->shape[1] != 64) {
      i8.reset();
    }
  }
  // The trunk: every tensor outside the blocks, bf16 (narrowed from F32
  // or F16) or a pack's codes as stored.
  std::size_t trunk = 0;
  for (const std::string& nm : wts->tensor_names()) {
    if (nm.rfind("layers.", 0) == 0) { continue; }
    const auto* ti = wts->info(nm);
    if (ti == nullptr) { continue; }
    const bool fl = ti->dtype == "F32" || ti->dtype == "F16" ||
                    ti->dtype == "BF16";
    std::size_t n = 1;
    for (auto d : ti->shape) { n *= (std::size_t)d; }
    trunk += fl ? n * 2 : (std::size_t)ti->nbytes;
  }
  std::size_t held = trunk, widest = 0;
  for (int L = 0; L < c.n_layers; ++L) {
    const std::size_t b = tp_block_bytes_(
        *wts, c, i8.get(), "layers." + std::to_string(L) + ".");
    held += b;
    widest = std::max(widest, b);
  }
  if (floor != nullptr) { *floor = trunk + 2 * widest; }
  return held;
}

std::size_t
MetalIdeogram46Transformer::forward_scratch_bytes(const Config& c, int rows,
                                                  int text_rows,
                                                  int img_rows, bool packed,
                                                  bool matrix_cores)
{
  if (rows <= 0) { return 0; }
  // A RANK (c.tp) holds its share's heads and feed-forward rows.
  const bool rank = c.tp.active();
  const int NH = rank ? c.tp.heads() : c.n_heads;
  const std::size_t R = (std::size_t)rows, H = (std::size_t)c.hidden;
  const std::size_t HI = (std::size_t)NH * (std::size_t)c.head_dim;
  const std::size_t F = (std::size_t)(rank ? c.tp.ffn() : c.ffn);
  const std::size_t T = text_rows > 0 ? (std::size_t)text_rows : 0;
  const std::size_t I = img_rows > 0 ? (std::size_t)img_rows : 0;
  const std::size_t half = (std::size_t)c.head_dim / 2;
  // Each buffer as the device allocates it: whole 16 KB pages (a dozen
  // large buffers' rounding is ~0.1 MB, which a summed formula missed).
  auto pg = [](std::size_t b) {
    const std::size_t P = 16384;
    return (b + P - 1) / P * P;
  };
  // joint, nrm, ob, q, k, v, ao; the feed-forward pair; the normed
  // conditioning; the rotary tables (f32); the velocity; nine [H] rows
  // (time, modulation, zero) and two [adaln] rows; the attention params.
  std::size_t n = 3 * pg(R * H * 2) + 4 * pg(R * HI * 2) +
                  2 * pg(R * F * 2) +
                  pg(T * (std::size_t)c.llm_dim * 2) +
                  2 * pg(R * half * 4) +
                  pg(I * (std::size_t)c.in_channels * 2) +
                  5 * pg(H * 2) + pg(4 * H * 2) +
                  2 * pg((std::size_t)c.adaln_dim * 2) + pg(256);
  // A pack's dense stand-in (or a fast-layout weight's, under the int8
  // floor) is the widest projection a GEMM dequantizes.
  // Beside the ANE tiers the held layout is off (load()) and every
  // projection takes the accurate route.
  const bool coarse = c.i8_tier > 0 && !c.ane_ffn;
  const bool fast = matrix_cores && c.i8_gemm && coarse;
  if ((packed || fast) && matrix_cores) {
    n += std::max(F, (std::size_t)c.llm_dim) * H * 2;
  }
  // The int8 context: the accurate tier's per-call requant and split-K
  // planes; the coarse tiers keep only the narrow model-level GEMMs on
  // that route (and a w4 pack's per-call conversion, the weight term).
  if (matrix_cores && c.i8_gemm) {
    n += I8GemmContext::forward_bytes_bound(
        (int)R, (int)std::max(F, (std::size_t)c.llm_dim), (int)F, (int)H,
        !coarse);
  }
  // Sage's prologue scratch at the forward's rows (each of its ten
  // buffers a page at most past its figure).
  if (matrix_cores && c.sage.enabled && rows >= kSageMinRows) {
    n += MetalSageAttention::scratch_bytes(
             NH, NH, rows, rows, c.head_dim,
             MetalSageAttention::nax_query_block(),
             MetalSageAttention::nax_key_block(), c.sage.pv8) +
         10 * 16384;
  }
  // A rank's exchange buffers: a partial and its sum for each lane (four
  // banded, one whole) at the widest band.
  if (rank) {
    const auto bd = tp_row_bands(rows, tp_band_floor(c.tp));
    std::size_t widest = 0;
    for (const auto& x : bd) {
      widest = std::max(widest, (std::size_t)x.second);
    }
    n += (bd.size() > 1 ? 4u : 1u) * 2 * pg(widest * H * 2);
  }
  return n;
}

// ---- the ANE tiers --------------------------------------------------
//
// The feed-forward and q / k / v are row-independent, so the ANE takes
// the LAST rows of a block's projection and the GPU the head rows,
// concurrently -- the same function over disjoint rows of the same
// tensors, so there is no seam to blend. Every row of the joint sequence
// (text, references, picture) goes through one block shape, so a module
// sized at the forward's rows serves every block.
//
// WHERE IT IS FOR: the M4 series, which has no GPU matrix cores, so its
// GEMMs run the tiled path and there is proportionally more for the ANE
// to take. A fanless box shares one power budget between the engines.
int
MetalIdeogram46Transformer::ane_chunk_rows() noexcept
{
  return AneFeedForward::chunk_rows("VPIPE_IDEOGRAM46_ANE_CHUNK");
}

std::size_t
MetalIdeogram46Transformer::ane_runtime_bytes(const Config& c,
                                              int seq) noexcept
{
  if (!c.ane_ffn) { return 0; }
  std::size_t n = AneFeedForward::runtime_bytes(c.hidden, c.ffn, seq,
                                                ane_chunk_rows());
  // The q/k/v module is a second fixed unit, booked: one claimed at zero
  // is memory CoreML holds that no plan can see.
  if (c.ane_qkv) {
    n += AneFeedForward::matmul_runtime_bytes(
        c.hidden, 3 * c.n_heads * c.head_dim, seq, ane_chunk_rows());
  }
  return n;
}

int
MetalIdeogram46Transformer::ane_plan_seq(int width, int height) noexcept
{
  // One row a 16x16 pixel cell (the VAE's 8x times the patch 2), at the
  // text-to-image default where unsized, plus the prompt allowance the
  // plan books the activations at.
  const int w = width > 0 ? width : 2048;
  const int h = height > 0 ? height : 2048;
  return (w / ideogram46::kTokenPixels) * (h / ideogram46::kTokenPixels) +
         512;
}

std::size_t
MetalIdeogram46Transformer::ane_held_bytes(int seq) const noexcept
{
  std::size_t n = 0;
  if (_ane != nullptr) {
    n += AneFeedForward::runtime_bytes(_cfg.hidden, _cfg.ffn, seq,
                                       _ane->chunk());
  }
  if (_ane_qkv != nullptr) {
    n += AneFeedForward::matmul_runtime_bytes(
        _cfg.hidden, 3 * _cfg.n_heads * _cfg.head_dim, seq,
        _ane_qkv->chunk());
  }
  return n;
}

bool
MetalIdeogram46Transformer::ane_setup_(int seq)
{
  if (_ane_tried) { return _ane != nullptr; }
  _ane_tried = true;
  if (_mc == nullptr || _mc->session() == nullptr || seq <= 0) {
    return false;
  }
  AneFeedForward::Options o;
  o.session = _mc->session();
  o.mc = _mc;
  o.tag = "ideogram46";
  o.hidden = _cfg.hidden;
  o.ffn = _cfg.ffn;
  o.seq = seq;
  o.rows = _cfg.ane_rows;
  o.chunk = ane_chunk_rows();
  o.int8 = _cfg.ane_int8;
  o.int8_plain = _cfg.ane_int8_plain;
  o.profile = std::getenv("VPIPE_IDEOGRAM46_ANE_PROFILE") != nullptr;
  _ane = AneFeedForward::create(o);
  return _ane != nullptr;
}

namespace {

// A projection the stager can read: dense, or affine 4 / 8 bits. The
// int8 holding layout (gc > 0) is neither.
template <typename Q>
bool
ane_stageable_(const Q& q)
{
  if (q.empty()) { return false; }
  if (!q.quantized) { return true; }
  return q.gc == 0 && (q.bits == 4 || q.bits == 8) && !q.scales.empty() &&
         !q.qbias.empty();
}

// One projection as the ANE stages it, WITH the runtime adapters on it:
// the module is fed weights per block, so an adapter has to be merged
// into what it stages -- left out, the ANE's rows run the base model
// while the GPU's run the adapted one, a seam in the picture that looks
// like an adapter at part strength.
template <typename Q>
AneFfnSource
ane_src_(const Q& q, const lora::Stack& st)
{
  AneFfnSource s;
  s.w = &q.w;
  s.codes = q.quantized ? &q.codes : nullptr;
  s.scales = q.quantized ? &q.scales : nullptr;
  s.qbias = q.quantized ? &q.qbias : nullptr;
  s.quantized = q.quantized;
  s.bits = q.quantized ? q.bits : 0;
  s.stride = 1;
  s.offset = 0;
  for (int i = 0; i < st.n && s.deltas < AneFfnSource::kMaxDeltas; ++i) {
    AneFfnSource::Delta& d = s.delta[s.deltas++];
    d.a = &st.s[i].f->a;
    d.b = &st.s[i].f->b;
    d.rank = st.s[i].f->b_rank();
    d.group = st.s[i].f->group;
    d.parts = st.s[i].f->parts;
    d.scale = st.s[i].scale;
  }
  return s;
}

}  // namespace

bool
MetalIdeogram46Transformer::ane_eligible_(int L, const Block& b) const
{
  if (_ane == nullptr) { return false; }
  if (_cfg.ane_layers > 0 && L >= _cfg.ane_layers) { return false; }
  return ane_stageable_(b.w1) && ane_stageable_(b.w3) &&
         ane_stageable_(b.w2);
}

void
MetalIdeogram46Transformer::ane_stage_(int L, const Block& b)
{
  if (_ane == nullptr) { return; }
  // The gate (w1) and up (w3) projections are SEPARATE matrices here,
  // each read whole: stride 1, offset 0.
  _ane->stage(L, ane_src_(b.w1, lora_for_(L, &BlockLora::w1)),
              ane_src_(b.w3, lora_for_(L, &BlockLora::w3)),
              ane_src_(b.w2, lora_for_(L, &BlockLora::w2)), _quant_group);
}

// THE q/k/v TIER: one matmul module, hidden -> 3 x (heads x head_dim),
// its one weight slot holding q, k and v stacked by rows, its output
// COLUMNS scattered straight into qb / kb / vb.
bool
MetalIdeogram46Transformer::ane_qkv_setup_(int seq)
{
  if (_ane_qkv_tried) { return _ane_qkv != nullptr; }
  _ane_qkv_tried = true;
  if (_mc == nullptr || _mc->session() == nullptr || seq <= 0) {
    return false;
  }
  AneFeedForward::Options o;
  o.session = _mc->session();
  o.mc = _mc;
  o.tag = "ideogram46-qkv";
  o.hidden = _cfg.hidden;
  o.ffn = 3 * _cfg.n_heads * _cfg.head_dim;   // the matmul's output width
  o.seq = seq;
  o.rows = _cfg.ane_rows;
  o.chunk = ane_chunk_rows();
  o.matmul = true;
  o.int8 = _cfg.ane_int8;
  o.int8_plain = _cfg.ane_int8_plain;
  o.profile = std::getenv("VPIPE_IDEOGRAM46_ANE_PROFILE") != nullptr;
  _ane_qkv = AneFeedForward::create(o);
  return _ane_qkv != nullptr;
}

bool
MetalIdeogram46Transformer::ane_qkv_eligible_(int L, const Block& b) const
{
  if (_ane_qkv == nullptr) { return false; }
  if (_cfg.ane_layers > 0 && L >= _cfg.ane_layers) { return false; }
  return ane_stageable_(b.qw) && ane_stageable_(b.kw) &&
         ane_stageable_(b.vw);
}

void
MetalIdeogram46Transformer::ane_qkv_stage_(int L, const Block& b)
{
  if (_ane_qkv == nullptr) { return; }
  const std::size_t HI = (std::size_t)_cfg.n_heads * _cfg.head_dim;
  // Stacked along the slot's rows in the order the split scatters the
  // output columns: q, then k, then v -- each with its own adapters.
  auto part = [&](const QWeight& q, std::size_t row0,
                  lora::Factors BlockLora::* which) {
    AneFfnSource s = ane_src_(q, lora_for_(L, which));
    s.slot = 0;
    s.slot_row = row0;
    s.rows = HI;
    return s;
  };
  _ane_qkv->stage(L,
                  std::vector<AneFfnSource>{
                      part(b.qw, 0, &BlockLora::q),
                      part(b.kw, HI, &BlockLora::k),
                      part(b.vw, 2 * HI, &BlockLora::v)},
                  _quant_group);
}

}  // namespace genai
}  // namespace vpipe
